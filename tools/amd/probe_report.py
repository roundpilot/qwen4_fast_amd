"""Compile facts from the selftest's gfx1100 disassembly (llvm-objdump -d -C --no-show-raw-insn) into probes.json."""
import argparse
import json
import re
import sys

_HEAD = re.compile(r"^[0-9a-fA-F]+ <(.*)>:\s*$")
_NAME = re.compile(r"(?<!\w)(k_amd_\w+(?:<[^<>()]*>)?)\(")
_DUAL_DOT2ACC = "v_dual_dot2acc_f32_f16"
_DOT2ACC = re.compile(r"v_dot2acc_f32_f16(?:_e32|_e64)?")
# Kernels the format names (Tasks 36 and 37); one absent from the build is listed as null.
EXPECTED = ([f"k_amd_fc_{k}<{c}>" for k in ("sudot4", "lut", "dot2") for c in (1, 2, 4, 8)] + ["k_amd_fc_iu8<4>", "k_amd_fc_iu8<8>"]
            + [f"k_amd_cgemm_{n}" for n in ("i8", "f16", "ring_decode", "ring_mm")])
# Kernels where thread 0 waits with an acquire and the workgroup reads after a barrier.
WAITERS = ("k_amd_handoff", "k_amd_tape_load", "k_amd_tape_mbox", "k_amd_tape_step", "k_amd_touch_read")
_VLOAD = ("global_load_", "flat_load_", "buffer_load_")


def functions(text):
    """Stripped instruction lines per k_amd_ kernel, keyed by its demangled name with template arguments."""
    out, cur = {}, None
    for line in text.splitlines():
        m = _HEAD.match(line)
        if m:
            n = _NAME.search(m.group(1))
            cur = out.setdefault(n.group(1), []) if n else None
        elif cur is not None and line.strip():
            cur.append(line.strip())
    return out


def _mnemonic(s):
    t = s.split()
    return t[0] if t else ""


def _lines(funcs, base):
    """Lines of kernel base and its template instances; None when the build has none."""
    names = [n for n in funcs if n == base or n.startswith(base + "<")]
    return [l for n in names for l in funcs[n]] if names else None


def pair_counts(lines):
    c = {"dual_dot2acc_both": 0, "dual_dot2acc_one": 0, "dot2acc": 0, "dual_any": 0}
    for l in lines:
        m = _mnemonic(l)
        if m.startswith("v_dual_"):
            c["dual_any"] += 1
            n = sum(_mnemonic(h) == _DUAL_DOT2ACC for h in l.split("::"))
            c["dual_dot2acc_both"] += n == 2
            c["dual_dot2acc_one"] += n == 1
        elif _DOT2ACC.fullmatch(m):
            c["dot2acc"] += 1
    return c


def barrier_inv(lines):
    """True when every s_barrier after a wait (s_sleep and buffer_gl0_inv since the last barrier) meets a buffer_gl0_inv before the next vector load, and one does; a wait barrier still pending at the end of the listing counts as not proven."""
    waits, ok, pending, sleep, inv = 0, True, False, False, False
    for l in lines:
        m = _mnemonic(l)
        if m == "s_barrier":
            if sleep and inv:
                waits, pending = waits + 1, True
            sleep = inv = False
        elif m == "s_sleep":
            sleep = True
        elif m == "buffer_gl0_inv":
            inv, pending = True, False
        elif m.startswith(_VLOAD) and pending:
            ok = pending = False
    return waits > 0 and ok and not pending


def report(disasm_text, source):
    funcs = functions(disasm_text)
    kernels = {n: pair_counts(ls) for n, ls in funcs.items() if n.startswith(("k_amd_fc_", "k_amd_cgemm_"))}
    for e in EXPECTED:
        if not any(n == e or n.startswith(e + "<") for n in kernels):
            kernels[e] = None
    nt = _lines(funcs, "k_amd_nt_stream")
    loads = None if nt is None else [l for l in nt if _mnemonic(l).startswith(("global_load_", "flat_load_"))]
    ho = _lines(funcs, "k_amd_handoff")
    hw = _lines(funcs, "k_amd_hwid")
    return {
        "source": source,
        "kernels": dict(sorted(kernels.items())),
        "nt_bits": None if loads is None else sorted({t for l in loads for t in re.split(r"[\s,]+", l)[1:] if t in ("glc", "slc", "dlc")}),
        "nt_loads": None if loads is None else len(loads),
        "handoff_inv": None if ho is None else any(_mnemonic(a) == "buffer_gl1_inv" and _mnemonic(b) == "buffer_gl0_inv"
                                                   for a, b in zip(ho, ho[1:])),
        "hwid_reg": None if hw is None else any(re.search(r"\bHW_REG_HW_ID1\b", l) for l in hw),
        "barrier_inv": {k: None if (ls := _lines(funcs, k)) is None else barrier_inv(ls) for k in WAITERS},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.amd.probe_report")
    ap.add_argument("disasm")
    ap.add_argument("--source", choices=("linux", "windows"), required=True)
    ap.add_argument("--out", default="probes.json")
    a = ap.parse_args(argv)
    with open(a.disasm, encoding="utf-8-sig", errors="replace") as f:
        r = report(f.read(), a.source)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

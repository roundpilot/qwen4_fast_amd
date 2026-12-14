"""Parse gfx1100 code-object notes (llvm-readelf --notes); enforce zero scratch on k_amd_ kernels."""
import argparse
import re
import sys

FIELDS = ("private_segment_fixed_size", "vgpr_count", "sgpr_count", "wavefront_size")
_KEY = re.compile(r"\.([a-z_]+):\s*(\S*)")


def parse_notes(text):
    kernels, indent, cur = [], None, None
    for line in text.splitlines():
        if line.strip() == "amdhsa.kernels:":
            indent, cur = -1, None
            continue
        if indent is None or not line.strip():
            continue
        lead = len(line) - len(line.lstrip())
        if indent == -1 and line.lstrip().startswith("- "):
            indent = lead
        if lead == indent and line.lstrip().startswith("- "):
            cur = dict.fromkeys(("name",) + FIELDS)
            kernels.append(cur)
            body = line.lstrip()[2:]
        elif lead == indent + 2 and cur is not None:
            body = line.lstrip()
        elif lead <= indent:
            indent = None
            continue
        else:
            continue
        m = _KEY.match(body)
        if m and m.group(1) in cur:
            v = m.group(2)
            cur[m.group(1)] = v if m.group(1) == "name" else int(v)
    return kernels


def base_name(sym):
    # Itanium mangling: plain name, _Z<len><name>..., or nested _ZN<len><ns>...<len><name>E...
    if not sym.startswith("_Z"):
        return sym
    nested = sym[2:3] == "N"
    i, last = 2 + nested, sym
    while i < len(sym) and sym[i].isdigit():
        j = i
        while sym[j].isdigit():
            j += 1
        n = int(sym[i:j])
        last, i = sym[j:j + n], j + n
        if not nested:
            break
    return last


def check(kernels, enforce_prefix="k_amd_"):
    return [f"{k['name']}: private segment size {k['private_segment_fixed_size']}" for k in kernels
            if base_name(k["name"] or "").startswith(enforce_prefix) and k["private_segment_fixed_size"] != 0]


def report(kernels, enforce_prefix="k_amd_"):
    rows = ["| kernel | private_segment_fixed_size | vgpr_count | sgpr_count | wavefront_size | enforced |",
            "|---|---|---|---|---|---|"]
    for k in kernels:
        enf = "yes" if base_name(k["name"] or "").startswith(enforce_prefix) else "no"
        rows.append("| " + " | ".join(str(k[f]) for f in ("name",) + FIELDS) + f" | {enf} |")
    return "\n".join(rows) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.amd.spill_check")
    ap.add_argument("notes")
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    with open(a.notes, encoding="utf-8", errors="replace") as f:
        kernels = parse_notes(f.read())
    errs = check(kernels) if kernels else ["no kernels found"]
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(report(kernels) + "".join(f"\nERROR: {e}\n" for e in errs))
    for e in errs:
        print(e)
    print(f"{len(kernels)} kernels, {len(errs)} errors")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

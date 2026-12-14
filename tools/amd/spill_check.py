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


def _name(sym, i):
    # length-prefixed name at i -> (name, next index), or None
    j = i
    while j < len(sym) and sym[j].isdigit():
        j += 1
    if j == i or j + int(sym[i:j]) > len(sym):
        return None
    return sym[j:j + int(sym[i:j])], j + int(sym[i:j])


def _skip_args(sym, i):
    # i is at 'I'; return the index after the matching 'E', or None
    depth = 0
    while i < len(sym):
        c = sym[i]
        if c.isdigit():
            r = _name(sym, i)
            if r is None:
                return None
            i = r[1]
            continue
        depth += c in "INLX"
        depth -= c == "E"
        i += 1
        if depth == 0:
            return i
    return None


def base_name(sym):
    """Last name component of a plain, _Z, _ZL or _ZN[K] symbol; None when it can't be parsed."""
    if not sym.startswith("_Z"):
        return sym
    if sym[2:3] != "N":
        r = _name(sym, 2 + (sym[2:3] == "L"))
        return r[0] if r else None
    i, last = 3 + (sym[3:4] == "K"), None
    while i < len(sym):
        c = sym[i]
        if c == "L":
            i += 1
        elif c.isdigit():
            r = _name(sym, i)
            if r is None:
                return None
            last, i = r
        elif c == "I" and last:
            i = _skip_args(sym, i)
            if i is None:
                return None
        elif c == "E":
            return last
        else:
            return None
    return None


def enforced(sym, prefix="k_amd_"):
    # a name we can't parse still counts when the raw symbol carries the prefix
    base = base_name(sym)
    return base.startswith(prefix) if base is not None else prefix in sym


def check(kernels, enforce_prefix="k_amd_"):
    return [f"{k['name']}: private segment size {k['private_segment_fixed_size']}" for k in kernels
            if enforced(k["name"] or "", enforce_prefix) and k["private_segment_fixed_size"] != 0]


def report(kernels, enforce_prefix="k_amd_"):
    rows = ["| kernel | private_segment_fixed_size | vgpr_count | sgpr_count | wavefront_size | enforced |",
            "|---|---|---|---|---|---|"]
    for k in kernels:
        enf = "yes" if enforced(k["name"] or "", enforce_prefix) else "no"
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

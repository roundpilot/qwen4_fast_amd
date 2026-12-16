"""Step trace and snapshot readers, trace comparison."""
import argparse
import json
import math
import os
import statistics
import struct
import sys

KEYS = ("step", "kind", "pos", "n", "in_ids", "hash")
ALIGN = ("kind", "pos", "n", "in_ids")
WORST, MEDIAN, MARGIN = 0.05, 0.01, 0.1
FNV_OFF, FNV_PRIME, M64 = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1


def fnv1a64(data, h=FNV_OFF):
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & M64
    return h


def read_trace(d):
    out = []
    with open(os.path.join(d, "steps.jsonl"), encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                s = json.loads(line)
            except ValueError as e:
                raise ValueError("steps.jsonl line %d: bad JSON (%s)" % (ln, e))
            if not isinstance(s, dict):
                raise ValueError("steps.jsonl line %d: not an object" % ln)
            miss = [k for k in KEYS if k not in s]
            if miss:
                raise ValueError("steps.jsonl line %d: missing %s" % (ln, ", ".join(miss)))
            out.append(s)
    return out


def read_snapshot_header(path):
    with open(path, "rb") as f:
        hdr = f.read(64)
        if len(hdr) < 64 or hdr[:8] != b"Q4SNAP01":
            raise ValueError("%s: bad snapshot magic" % path)
        ver, kv_mode, cur_pos, max_seq, n = struct.unpack_from("<IIQQI", hdr, 8)
        if ver != 1:
            raise ValueError("%s: unsupported snapshot version %d" % (path, ver))
        if 64 + 48 * n > os.path.getsize(path):
            raise ValueError("%s: section table of %d entries extends past end of file" % (path, n))
        ents = f.read(48 * n)
        if len(ents) < 48 * n:
            raise ValueError("%s: truncated section table" % path)
    secs = {}
    for i in range(n):
        name, off, nb, fnv = struct.unpack_from("<24sQQQ", ents, 48 * i)
        secs[name.rstrip(b"\0").decode()] = (off, nb, fnv)
    return {"kv_mode": kv_mode, "cur_pos": cur_pos, "max_seq": max_seq, "sections": secs}


def verify_snapshot(path):
    errs = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        for name, (off, nb, fnv) in read_snapshot_header(path)["sections"].items():
            if off + nb > size:
                errs.append("%s: section extends past end of file" % name)
                continue
            f.seek(off)
            h, left = FNV_OFF, nb
            while left:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    break
                h, left = fnv1a64(chunk, h), left - len(chunk)
            if h != fnv:
                errs.append("%s: hash mismatch" % name)
    return errs


def _first_diff(r, c):
    for k in ("out_ids", "top64_ids", "top64_logits"):
        if r.get(k) != c.get(k):
            return k
    rh, ch = r.get("hash", {}), c.get("hash", {})
    for k in sorted(set(rh) | set(ch)):
        if rh.get(k) != ch.get(k):
            return "hash." + k
    return None


def _argmax(ids, logits):
    j = max(range(len(logits)), key=logits.__getitem__)
    return ids[j]


def compare(ref, cand, exact):
    res = {"pass": True, "steps": 0}
    n = min(len(ref), len(cand))
    mis = n if len(ref) != len(cand) else None
    for i in range(n):
        if any(ref[i].get(k) != cand[i].get(k) for k in ALIGN):
            mis = i
            break
    if mis is not None:
        res.update({"misaligned_at": mis, "pass": False})
        n = mis
    res["steps"] = n
    if exact:
        for i in range(n):
            f = _first_diff(ref[i], cand[i])
            if f:
                res.update({"first_diff": {"step": i, "field": f}, "pass": False})
                break
        return res
    per_step, missing, checked, adiff, hdiff, rowdiff, nonfinite = [], 0, 0, 0, {}, 0, 0
    overlap, disjoint = [], 0
    for i in range(n):
        r, c = ref[i], cand[i]
        worst = None
        shape = [[len(x) for x in s.get(k, [])] for s in (r, c) for k in ("top64_ids", "top64_logits")]
        if shape[0] != shape[2] or shape[1] != shape[3] or shape[0] != shape[1] or shape[2] != shape[3]:
            rowdiff += 1
        ov = None
        for ri, rl, ci, cl in zip(r.get("top64_ids", []), r.get("top64_logits", []),
                                  c.get("top64_ids", []), c.get("top64_logits", [])):
            if len(ri) != len(rl) or len(ci) != len(cl):
                continue
            if not all(map(math.isfinite, rl + cl)):
                nonfinite += 1
                continue
            cmap = dict(zip(ci, cl))
            rmap = dict(zip(ri, rl))
            top8 = sorted(rmap, key=rmap.get, reverse=True)[:8]
            row_ov = len(set(rmap) & set(cmap))
            ov = row_ov if ov is None else min(ov, row_ov)
            if row_ov == 0 or 2 * sum(k in cmap for k in top8) < len(top8):
                disjoint += 1
            missing += len(set(rmap) ^ set(cmap))
            both = [abs(rmap[k] - cmap[k]) for k in rmap if k in cmap]
            if both:
                worst = max(worst or 0.0, max(both))
            if len(rl) > 1 and cl:
                top = sorted(rl, reverse=True)
                if top[0] - top[1] > MARGIN:
                    checked += 1
                    adiff += _argmax(ri, rl) != _argmax(ci, cl)
        overlap.append(ov)
        if worst is not None:
            per_step.append(worst)
        rh, ch = r.get("hash", {}), c.get("hash", {})
        for k in set(rh) | set(ch):
            if rh.get(k) != ch.get(k):
                hdiff[k] = hdiff.get(k, 0) + 1
    res["worst_abs"] = max(per_step, default=0.0)
    res["median_abs"] = statistics.median(per_step) if per_step else 0.0
    res.update({"row_mismatch": rowdiff, "nonfinite": nonfinite, "missing_ids": missing, "overlap": overlap, "disjoint_rows": disjoint, "argmax_checked": checked, "argmax_diff": adiff,
                "hash_diffs": hdiff})
    if res["worst_abs"] > WORST or res["median_abs"] > MEDIAN or adiff or rowdiff or nonfinite or disjoint:
        res["pass"] = False
    return res


def round_stats(tr):
    acc = [s["accepted"] for s in tr if s.get("kind") == "commit" and "accepted" in s]
    us = [s["u"] for s in tr if s.get("kind") == "verify" and "u" in s]
    hist, nonfinite = [0] * 10, 0
    for s in tr:
        if s.get("kind") == "draft":
            for v in s.get("conf", []):
                if math.isfinite(v):
                    hist[min(9, max(0, int(v * 10)))] += 1
                else:
                    nonfinite += 1
    rr = [s for s in tr if s.get("kind") == "verify" and "rr_hit" in s and "rr_act" in s]
    hit = [sum(col) for col in zip(*(s["rr_hit"] for s in rr))]
    act = [sum(col) for col in zip(*(s["rr_act"] for s in rr))]
    return {"tokens_per_round": statistics.mean(acc) if acc else None,
            "u_mean": [statistics.mean(col) for col in zip(*us)],
            "conf_hist": hist, "conf_nonfinite": nonfinite,
            "router_recall": sum(hit) / sum(act) if sum(act) else None,
            "router_recall_per_layer": [h / a if a else None for h, a in zip(hit, act)]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.amd.trace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--exact", action="store_true")
    c.add_argument("--out", required=True)
    sub.add_parser("stats").add_argument("dir")
    sub.add_parser("verify-snapshot").add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        res = compare(read_trace(a.ref), read_trace(a.cand), a.exact)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res))
        return 0 if res["pass"] else 1
    if a.cmd == "stats":
        print(json.dumps(round_stats(read_trace(a.dir))))
        return 0
    errs = verify_snapshot(a.file)
    for e in errs:
        print(e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

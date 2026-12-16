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


def read_trace(d, keys=KEYS):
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
            miss = [k for k in keys if k not in s]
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


def _path_of(tr):
    ps = {s.get("path") for s in tr}
    return next(iter(ps)) if len(ps) == 1 and None not in ps else None


def compare(ref, cand, exact, allow_same_path=False):
    res = {"pass": True, "steps": 0}
    if not exact:
        rp, cp = _path_of(ref), _path_of(cand)
        legacy = not any("path" in s for s in ref + cand)  # traces from the old reference engine carry no path key
        ok = legacy or (rp in ("ref", "fast") and cp in ("ref", "fast") and (rp != cp or allow_same_path))
        res["paths"] = {"ref": rp, "cand": cp, "ok": ok}
        if legacy:
            res["paths"]["legacy"] = True
        if not ok:
            res["pass"] = False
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


LAYERS, HC_DIM, LAYER_BOUND = 41, 8192, 1e-2
CHUNK = 1 << 20
SEL_LAYERS, SEL_K = 10, 512


def _need_file(path, size=None):
    try:
        n = os.path.getsize(path)
    except OSError as e:
        raise ValueError("%s: %s" % (path, e.strerror or e))
    if size is not None and n != size:
        raise ValueError("%s: size %d, expected %d" % (path, n, size))
    return n


def layers(ref_file, cand_file, B, bound=LAYER_BOUND):
    if not isinstance(B, int) or isinstance(B, bool) or B < 1:
        raise ValueError("B must be a positive integer")
    row = B * HC_DIM * 4
    exp = LAYERS * row
    _need_file(ref_file, exp)
    _need_file(cand_file, exp)
    out, first = [], None
    with open(ref_file, "rb") as fr, open(cand_file, "rb") as fc:
        for l in range(LAYERS):
            mx = sd = sr = 0.0
            left = row
            while left:
                n = min(left, CHUNK)
                br, bc = fr.read(n), fc.read(n)
                if len(br) != n or len(bc) != n:
                    raise ValueError("layers file shrank while reading")
                left -= n
                a = struct.unpack("<%df" % (n // 4), br)
                d = [x - y for x, y in zip(a, struct.unpack("<%df" % (n // 4), bc))]
                dd, rr = sum(x * x for x in d), sum(x * x for x in a)
                if not (math.isfinite(dd) and math.isfinite(rr)):
                    mx = sd = sr = math.inf
                    break
                mx, sd, sr = max(mx, max(map(abs, d))), sd + dd, sr + rr
            rel = math.inf if sr == math.inf else (math.sqrt(sd / sr) if sr else (0.0 if sd == 0 else math.inf))
            out.append({"layer": l, "max_abs": mx, "rel_rms": rel})
            if first is None and not rel <= bound:
                first = l
    return {"pass": first is None, "batch": B, "bound": bound, "first_over": first, "layers": out}


# formats: csrc/engine_iq.cu amd_parts (AMD_SECS); int4 offset-binary, low nibble first: kernels_iq_sm86.cuh k_qsa_qkv_rope_store_kv_iq
# section -> element kind; kv_k and kv_v follow the snapshot's kv_mode
SEC_KIND = {"gdn_state": "f32", "gdn_conv": "f32", "ple_conv": "bf16", "idx_tail": "bf16", "df_k": "bf16",
            "df_v": "bf16", "kv_scale": "f16", "ple_prev": "i64", "ids": "i64", "df_ctx_len": "i32"}
FMT = {"f32": ("f", 4), "f16": ("e", 2), "i64": ("q", 8), "i32": ("i", 4)}


def _vals(kind, b):
    if kind == "bf16":
        w = struct.unpack("<%dH" % (len(b) // 2), b)
        return struct.unpack("<%df" % len(w), struct.pack("<%dI" % len(w), *[x << 16 for x in w]))
    if kind == "i8":
        return struct.unpack("<%db" % len(b), b)
    if kind == "i4":
        return [x - 8 for v in b for x in (v & 15, v >> 4)]
    f, n = FMT[kind]
    return struct.unpack("<%d%s" % (len(b) // n, f), b)


def _esize(kind):
    return {"bf16": 2, "i8": 1, "i4": 1}.get(kind) or FMT[kind][1]


def _seg_diff(fa, fb, kind, nbytes):
    """Return (max_rel, max_q, differing, total) for one run of one element kind."""
    isf = kind in ("f32", "f16", "bf16")
    es = _esize(kind)
    left, mx, scale, ndiff, tot = nbytes, 0, 0.0, 0, 0
    while left:
        n = min(left, CHUNK - CHUNK % 8)
        ba, bb = fa.read(n), fb.read(n)
        if len(ba) != n or len(bb) != n:
            raise ValueError("snapshot shrank while reading")
        left -= n
        va, vb = _vals(kind, ba), _vals(kind, bb)
        tot += len(va)
        if isf:
            fin = [abs(x) for x in va if x - x == 0]
            scale = max(scale, max(fin, default=0.0))
        if ba == bb:
            continue
        for x, y in zip(va, vb):
            if x == y or (isf and x != x and y != y):
                continue
            ndiff += 1
            d = abs(x - y)
            mx = max(mx, d if d == d else math.inf)
    if isf:
        return (0.0 if mx == 0 else (mx / scale if scale and mx != math.inf else math.inf)), None, ndiff, tot
    return None, mx, ndiff, tot


def snapdiff(a, b, max_rel=None, max_q=None):
    ha, hb = read_snapshot_header(a), read_snapshot_header(b)
    for k in ("kv_mode", "cur_pos", "max_seq"):
        if ha[k] != hb[k]:
            raise ValueError("snapshots differ in %s (%d, %d)" % (k, ha[k], hb[k]))
    sa, sb = ha["sections"], hb["sections"]
    if set(sa) != set(sb):
        raise ValueError("snapshots differ in sections: %s" % ", ".join(sorted(set(sa) ^ set(sb))))
    size_a, size_b = _need_file(a), _need_file(b)
    res, bad = {}, []
    with open(a, "rb") as fa, open(b, "rb") as fb:
        for name, (oa, na, _) in sa.items():
            ob, nb, _ = sb[name]
            if na != nb:
                raise ValueError("%s: size differs (%d, %d)" % (name, na, nb))
            if oa + na > size_a or ob + nb > size_b:
                raise ValueError("%s: section extends past end of file" % name)
            kind = SEC_KIND.get(name) or {"kv_k": "i8", "kv_v": "i8"}.get(name)
            if name in ("kv_k", "kv_v"):
                kind = ("bf16", "i8", "i4")[ha["kv_mode"]] if ha["kv_mode"] < 3 else None
            runs = []
            if name == "idx_keys":
                gn = ha["cur_pos"] // 4
                if na != SEL_LAYERS * gn * 132:
                    raise ValueError("idx_keys: size %d, expected %d" % (na, SEL_LAYERS * gn * 132))
                runs = [("i8", gn * 128), ("f32", gn * 4)] * SEL_LAYERS
            elif kind is None:
                raise ValueError("%s: unknown section or kv_mode" % name)
            else:
                if na % _esize(kind):
                    raise ValueError("%s: size %d is not a multiple of %d" % (name, na, _esize(kind)))
                runs = [(kind, na)]
            fa.seek(oa)
            fb.seek(ob)
            rel = q = None
            nd = tot = 0
            for k, nbytes in runs:
                r, qq, d, t = _seg_diff(fa, fb, k, nbytes)
                nd, tot = nd + d, tot + t
                if r is not None:
                    rel = max(rel or 0.0, r)
                if qq is not None:
                    q = max(q or 0, qq)
            res[name] = {"max_rel": rel, "max_q": q, "diff_share": nd / tot if tot else 0.0, "equal": nd == 0}
            if (max_rel is not None and rel is not None and not rel <= max_rel) or \
               (max_q is not None and q is not None and q > max_q):
                bad.append(name)
    return {"pass": not bad, "failed": bad, "sections": res}


def _tf_rows(d):
    out = {}
    for s in read_trace(d, ("kind",)):
        if s["kind"] != "tf":
            continue
        pos = s.get("pos")
        if not isinstance(pos, int) or isinstance(pos, bool):
            raise ValueError("%s: tf record without integer pos" % d)
        if pos in out:
            raise ValueError("%s: two tf records at position %d" % (d, pos))
        out[pos] = (s, json.dumps([s.get(k) for k in ("out_ids", "top64_ids", "top64_logits")]))
    return out


def invariance(dirs):
    if len(dirs) < 2:
        raise ValueError("invariance needs at least two directories")
    rows = [_tf_rows(d) for d in dirs]
    res = {"pass": True, "dirs": list(dirs), "positions": len(rows[0])}
    for d, r in zip(dirs[1:], rows[1:]):
        if set(r) != set(rows[0]):
            res.update({"pass": False, "positions_differ": {"dir": d, "missing": sorted(set(rows[0]) - set(r))[:8],
                                                            "extra": sorted(set(r) - set(rows[0]))[:8]}})
            return res
    for pos in sorted(rows[0]):
        for d, r in zip(dirs[1:], rows[1:]):
            if r[pos][1] != rows[0][pos][1]:
                res.update({"pass": False, "first_diff": {"pos": pos, "dir": d, "window": r[pos][0].get("window"),
                                                          "against": dirs[0], "against_window": rows[0][pos][0].get("window")}})
                return res
    return res


def _sel_blocks(d, pos0):
    out = []
    for s in read_trace(d):
        if "sel_off" in s and s["pos"] >= pos0:
            off, n = s["sel_off"], s["n"]
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in (off, n)) or off < 0 or n < 1:
                raise ValueError("%s: step %s has a bad sel_off or n" % (d, s["step"]))
            out.append((s, off, n))
    return out


def sel_overlap(ref, cand, pos0=0):
    # pos0: records from a snapshot's position on, so a run that loaded it pairs with the reference's later steps
    ba, bb = _sel_blocks(ref, pos0), _sel_blocks(cand, pos0)
    if len(ba) != len(bb):
        raise ValueError("sparse records differ: %d against %d" % (len(ba), len(bb)))
    pa, pb = os.path.join(ref, "sel.bin"), os.path.join(cand, "sel.bin")
    sa, sb = _need_file(pa), _need_file(pb)
    per = [[] for _ in range(SEL_LAYERS)]
    rb = SEL_K * 4
    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        for (r, oa, n), (c, ob, m) in zip(ba, bb):
            if any(r.get(k) != c.get(k) for k in ALIGN) or n != m:
                raise ValueError("step %s: records not aligned" % r["step"])
            if oa + n * SEL_LAYERS * rb > sa or ob + n * SEL_LAYERS * rb > sb:
                raise ValueError("step %s: sel block extends past end of sel.bin" % r["step"])
            for t in range(n):
                for q in range(SEL_LAYERS):
                    pos = (t * SEL_LAYERS + q) * rb
                    fa.seek(oa + pos)
                    fb.seek(ob + pos)
                    x = {v for v in struct.unpack("<%di" % SEL_K, fa.read(rb)) if v >= 0}
                    y = {v for v in struct.unpack("<%di" % SEL_K, fb.read(rb)) if v >= 0}
                    if x:
                        per[q].append(len(x & y) / len(x))
    lay = [{"layer": q, "median": statistics.median(v) if v else None, "min": min(v) if v else None, "n": len(v)}
           for q, v in enumerate(per)]
    allv = [x for v in per for x in v]
    return {"pass": True, "records": len(ba), "layers": lay,
            "median": statistics.median(allv) if allv else None, "min": min(allv) if allv else None}


def _top(ids, vals):
    m = max(vals)
    return min(i for i, v in zip(ids, vals) if v == m)


def argmax(d):
    checked, bad = 0, []
    for s in read_trace(d, ("kind",)):
        ids, lg, out = s.get("top64_ids", []), s.get("top64_logits", []), s.get("out_ids", [])
        if not ids and not lg:
            continue
        ok = len(ids) == len(lg) == len(out) and all(isinstance(r, list) and isinstance(v, list) and r and len(r) == len(v)
                                                      and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)
                                                      for r, v in zip(ids, lg))
        for j in range(len(out) if ok else 0):
            checked += 1
            if out[j] != _top(ids[j], lg[j]):
                bad.append({"step": s.get("step"), "row": j, "out": out[j], "expected": _top(ids[j], lg[j])})
        if not ok:
            bad.append({"step": s.get("step"), "row": None, "error": "malformed rows"})
    return {"pass": not bad, "checked": checked, "bad": bad[:8], "bad_count": len(bad)}


def _draft_rows(s, d):
    try:
        ids, vals = s["df_top16_i"], s["df_top16_v"]
        ok = len(ids) == len(vals) and all(len(a) == len(b) > 1 and all(math.isfinite(x) for x in b) for a, b in zip(ids, vals))
    except (KeyError, TypeError):
        ok = False
    if not ok:
        raise ValueError("%s: draft step %s has no valid df_top16_i and df_top16_v" % (d, s.get("step")))
    return ids, vals


def draft(ref, cand, max_abs=None, min_tree=None):
    ra = [s for s in read_trace(ref) if s["kind"] == "draft"]
    ca = [s for s in read_trace(cand) if s["kind"] == "draft"]
    if len(ra) != len(ca):
        raise ValueError("draft records differ: %d against %d" % (len(ra), len(ca)))
    checked = tdiff = tree_eq = 0
    worst = 0.0
    for r, c in zip(ra, ca):
        if any(r.get(k) != c.get(k) for k in ALIGN):
            raise ValueError("step %s: draft records not aligned" % r["step"])
        (ri, rv), (ci, cv) = _draft_rows(r, ref), _draft_rows(c, cand)
        if len(ri) != len(ci):
            raise ValueError("step %s: draft position counts differ" % r["step"])
        for a, av, b, bv in zip(ri, rv, ci, cv):
            top = sorted(av, reverse=True)
            if top[0] - top[1] > MARGIN:
                checked += 1
                tdiff += _top(a, av) != _top(b, bv)
            cm = dict(zip(b, bv))
            worst = max([worst] + [abs(v - cm[i]) for i, v in zip(a, av) if i in cm])
        tree_eq += r.get("tree") == c.get("tree")
    share = tree_eq / len(ra) if ra else None
    ok = not tdiff and not (max_abs is not None and worst > max_abs) and not (min_tree is not None and (share or 0) < min_tree)
    return {"pass": ok, "drafts": len(ra), "top_checked": checked, "top_diff": tdiff, "worst_abs": worst, "tree_equal_share": share}


def _emit(res, out=None):
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print(json.dumps(res))
    return 0 if res["pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.amd.trace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--exact", action="store_true")
    c.add_argument("--allow-same-path", action="store_true")
    c.add_argument("--out", required=True)
    sub.add_parser("stats").add_argument("dir")
    sub.add_parser("verify-snapshot").add_argument("file")
    p = sub.add_parser("layers")
    p.add_argument("ref")
    p.add_argument("cand")
    p.add_argument("batch", type=int)
    p.add_argument("--bound", type=float, default=LAYER_BOUND)
    p = sub.add_parser("snapdiff")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--max-rel", type=float)
    p.add_argument("--max-q", type=int)
    p = sub.add_parser("invariance")
    p.add_argument("dirs", nargs="+")
    p = sub.add_parser("sel-overlap", aliases=["sel_overlap"])
    p.add_argument("ref")
    p.add_argument("cand")
    sub.add_parser("argmax").add_argument("dir")
    p = sub.add_parser("draft")
    p.add_argument("ref")
    p.add_argument("cand")
    p.add_argument("--max-abs", type=float)
    p.add_argument("--min-tree", type=float)
    for q in {id(x): x for x in list(sub.choices.values())[3:]}.values():
        q.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (ValueError, OSError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2


def _run(a):
    if a.cmd == "compare":
        res = compare(read_trace(a.ref), read_trace(a.cand), a.exact, a.allow_same_path)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res))
        return 0 if res["pass"] else 1
    if a.cmd == "stats":
        print(json.dumps(round_stats(read_trace(a.dir))))
        return 0
    if a.cmd == "layers":
        return _emit(layers(a.ref, a.cand, a.batch, a.bound), a.out)
    if a.cmd == "snapdiff":
        return _emit(snapdiff(a.a, a.b, a.max_rel, a.max_q), a.out)
    if a.cmd == "invariance":
        return _emit(invariance(a.dirs), a.out)
    if a.cmd in ("sel-overlap", "sel_overlap"):
        return _emit(sel_overlap(a.ref, a.cand), a.out)
    if a.cmd == "argmax":
        return _emit(argmax(a.dir), a.out)
    if a.cmd == "draft":
        return _emit(draft(a.ref, a.cand, a.max_abs, a.min_tree), a.out)
    errs = verify_snapshot(a.file)
    for e in errs:
        print(e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

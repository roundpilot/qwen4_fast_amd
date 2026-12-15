"""Offline analysers over home-run logs and dumps; stdlib only."""
import argparse
import heapq
import json
import math
import mmap
import os
import random
import re
import statistics
import struct
import sys
from array import array
from collections import Counter, defaultdict
from operator import mul

from tools.amd import gguf_inspect as G
from tools.amd import tree_oracle as T
from tools.amd import trace as TR

MIN_ROUNDS = T.MIN_ROUNDS
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUDGET = 512
LAYERS, SLOTS = 40, 8
UNION_LAMS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
BASE_MS, PER_EXPERT_MS = 9.20, 0.055
MIN_POS, PQ_KEEP = 245760, 0.10
TEMP, DECAY = 1.25, 0.95
F32_ULPS = 4  # covers the kernel's float32 roundings (about 5 steps) in the dumped scores
LOST_KEEP, OVERLAP_KEEP, UNION_KEEP = 0.0065, 0.90, 0.50
IQ3_TYPE, IQ3_BLOCK, IQ3_DROP = 18, 98, 2.9
ANCHOR_KEEP = {"code": 0.30, "chat": 0.50}
SECTIONS = ("keys", "key_scales", "queries", "query_scales", "scores", "selected")


def _drafted(records):
    return [r for r in records if r["kind"] != "lookup"]


def _folds(records):
    ps = sorted({r["prompt"] for r in records})
    even, odd = [p for p in ps if p % 2 == 0], [p for p in ps if p % 2]
    return [(odd, even), (even, odd)]


def _depths(parent):
    d = [0]
    for i in range(1, len(parent)):
        d.append(d[parent[i]] + 1)
    return d


def _stop(tok, parent, verify):
    cur = 0
    while True:
        nxt = next((c for c in range(cur + 1, len(tok)) if parent[c] == cur and tok[c] == verify[cur]), -1)
        if nxt < 0:
            return cur
        cur = nxt


def _softmax(xs, temp=1.0):
    m = max(xs)
    e = [math.exp((x - m) / temp) for x in xs]
    z = sum(e)
    return [x / z for x in e]


def _row(r, depth):
    ids = r["cand_ids"][depth * 16:depth * 16 + 16]
    pr = [DECAY * p for p in _softmax(r["cand_logits"][depth * 16:depth * 16 + 16], TEMP)]
    first = {}
    for k, (t, p) in enumerate(zip(ids, pr)):
        first.setdefault(t, (k, p))
    return first


# ---------- anchor hits ----------

def anchor_hits(records, ks=(1, 2, 4), domain="code"):
    if domain not in ANCHOR_KEEP:
        raise ValueError(f"domain {domain!r} is not code or chat")
    rounds = _drafted(records)
    hits = {k: 0 for k in ks}
    full = 0
    for r in rounds:
        tok, parent = r["tok"], r["parent"]
        dep = _depths(parent)
        top = max(dep)
        stop = _stop(tok, parent, r["verify"])
        if dep[stop] == top:
            full += 1
            continue
        bonus = r["verify"][stop]
        rows = [_row(r, d) for d in range(top)]
        pp = [1.0]
        for i in range(1, len(tok)):
            pp.append(pp[parent[i]] * rows[dep[parent[i]]].get(tok[i], (0, 0.0))[1])
        kids = defaultdict(set)
        for i in range(1, len(tok)):
            kids[parent[i]].add(tok[i])
        guesses = []
        for i in range(len(tok)):
            if dep[i] < top:
                for t, (k, p) in rows[dep[i]].items():
                    if t not in kids[i]:
                        guesses.append((-pp[i] * p, i, k, t))
        guesses.sort()
        rank = next((j for j, g in enumerate(guesses) if g[1] == stop and g[3] == bonus), None)
        for k in ks:
            hits[k] += rank is not None and rank < k
    n = len(rounds)
    rate = {str(k): hits[k] / n if n else 0.0 for k in ks}
    top_k = str(max(ks))
    keep = ANCHOR_KEEP[domain]
    return {"rounds": n, "hit_rate": rate, "full_accept_share": full / n if n else 0.0,
            "domain": domain, "keep_at": keep,
            "verdict": "no_data" if n < MIN_ROUNDS else "keep" if rate[top_k] >= keep else "drop"}


# ---------- shortlist coverage ----------

def _top64_ids(s):
    t = s.get("top64_ids")
    if t is None:
        return None
    if not isinstance(t, list) or any(not isinstance(row, list) for row in t):
        raise ValueError(f"step {s.get('step')}: top64_ids is not a list of rows")
    out = set()
    for row in t:
        for x in row:
            if type(x) is not int:
                raise ValueError(f"step {s.get('step')}: top64_ids holds a non-integer")
        out.update(row)
    return out


def _step_info(steps):
    prompt, prev, info, ids, first, seen64, short = -1, None, {}, defaultdict(set), {}, False, False
    for s in steps:
        kind = s["kind"]
        if kind == "prefill":
            if s["pos"] == 0:
                prompt, prev = prompt + 1, None
            if prompt < 0:
                raise ValueError("steps.jsonl: a prefill record starts at a position other than 0 before any prompt")
            if any(type(x) is not int for x in s["in_ids"]):
                raise ValueError(f"step {s['step']}: in_ids holds a non-integer")
            ids[prompt].update(s["in_ids"])
            first.setdefault(prompt, set()).update(x for x in s.get("out_ids", []) if type(x) is int)
        if kind in ("prefill", "verify") and prompt >= 0:
            info[(prompt, s["step"])] = prev
            prev = _top64_ids(s)
            seen64 |= prev is not None
            if kind == "verify":
                short |= len(s.get("top64_ids") or ()) < s["n"]
    return info, ids, first, seen64, short


def shortlist_coverage(records, steps, n_static=4096):
    info, pids, first, seen64, short = _step_info(steps)
    st = T.streams(records)
    covered = total = lost = 0
    sizes = []
    for fit, ev in _folds(records):
        cnt = Counter()
        for p in fit:
            cnt.update(st.get(p, ()))
        static = {t for t, _ in cnt.most_common(n_static)}
        seen = {}
        for r in records:
            p = r["prompt"]
            if p not in ev:
                continue
            if p not in pids:
                raise ValueError(f"prompt {p} has no prefill record in steps.jsonl")
            have = seen.setdefault(p, set(pids[p]) | first.get(p, set()))
            if r["kind"] != "lookup":
                if (p, r["step"]) not in info:
                    raise ValueError(f"prompt {p} step {r['step']} has no record in steps.jsonl")
                prev = info[(p, r["step"])] or set()
                acc = r["out_ids"][:-1]
                miss = False
                for t in acc:
                    hit = t in have or t in prev or t in static
                    covered += hit
                    miss |= not hit
                    lost += miss
                total += len(acc)
                sizes.append(len(have | prev | static))
            have.update(r["out_ids"])
    cov = covered / total if total else 0.0
    ok = seen64 and not short and len(sizes) >= MIN_ROUNDS
    share = lost / total if total else 0.0
    return {"rounds": len(sizes), "accepted_tokens": total, "coverage": cov, "lost_share": share,
            "mean_size": sum(sizes) / len(sizes) if sizes else 0.0, "n_static": n_static,
            "verdict": "no_data" if not ok else "keep" if share <= LOST_KEEP else "drop"}


# ---------- union-priced trees ----------

def _flat(ex, i):
    base = i * LAYERS * SLOTS
    return frozenset(L * 256 + ex[base + L * SLOTS + j] for L in range(LAYERS) for j in range(SLOTS))


def _check_ex(r):
    ex = r["ex"]
    if not isinstance(ex, list) or len(ex) != r["n"] * LAYERS * SLOTS:
        raise ValueError(f"prompt {r['prompt']} step {r['step']}: ex length is not n x {LAYERS} x {SLOTS}")
    if any(type(x) is not int or not 0 <= x < 256 for x in ex):
        raise ValueError(f"prompt {r['prompt']} step {r['step']}: ex holds an id outside 0 to 255")


def _paths(tok, parent):
    out = []
    for i in range(len(tok)):
        out.append(((), tok[0]) if i == 0 else (out[parent[i]], tok[i]))
    return out


def build_union(cand_ids, scores, anchor, pred, lam, base, n_nodes=8, temp=TEMP, decay=DECAY, max_width=4,
                mean_added=0.0):
    tok, parent, depth, nkids, cp, used = [anchor], [-1], [0], [0], [None], [set()]
    cp[0] = T._child_probs(1.0, scores(anchor, 0), temp, decay)
    union = set(base)
    while len(tok) < n_nodes:
        best = None
        for i in range(len(tok)):
            if depth[i] >= 7 or nkids[i] >= max_width:
                continue
            for k in range(16):
                if k in used[i]:
                    continue
                new = pred(cand_ids[depth[i] * 16 + k])
                added = len(new - union) / LAYERS if new else mean_added
                p = cp[i][k] / (1 + lam * added)
                if best is None or p > best[0]:
                    best = (p, i, k)
        if best is None:
            break
        _, i, k = best
        used[i].add(k)
        nkids[i] += 1
        t = cand_ids[depth[i] * 16 + k]
        union |= pred(t)
        tok.append(t)
        parent.append(i)
        depth.append(depth[i] + 1)
        nkids.append(0)
        used.append(set())
        cp.append(T._child_probs(cp[i][k], scores(t, depth[-1]), temp, decay)
                  if depth[-1] < 7 else None)
    return tok, parent


def _table(recs):
    cnt = defaultdict(Counter)
    for r, exs in recs:
        for t, s in zip(r["tok"], exs):
            cnt[t].update(s)
    cache = {}

    def pred(t):
        if t not in cache:
            by = defaultdict(list)
            for f, c in cnt.get(t, {}).items():
                by[f // 256].append((-c, f))
            cache[t] = frozenset(f for v in by.values() for _, f in sorted(v)[:SLOTS])
        return cache[t]
    return pred


def _mean_added(recs):
    tot = n = 0
    for _, exs in recs:
        seen = set(exs[0])
        for e in exs[1:]:
            tot += len(e - seen) / LAYERS
            n += 1
            seen |= e
    return tot / n if n else 0.0


def union_sim(records, folds, lams=UNION_LAMS):
    seen = set()
    for fit, ev in folds:
        if set(fit) & set(ev):
            raise ValueError("a fold's fit and eval prompts overlap")
        if seen & set(ev):
            raise ValueError("a prompt is evaluated in two folds")
        seen |= set(ev)
    st = T.streams(records)
    start, rounds = {}, []
    for r in records:
        p = r["prompt"]
        rounds.append((r, start.get(p, 0)))
        start[p] = start.get(p, 0) + r["accepted"]
    exs = {}
    for r in _drafted(records):
        if "ex" in r:
            _check_ex(r)
            exs[id(r)] = [_flat(r["ex"], i) for i in range(r["n"])]
    toks = {lam: [] for lam in lams}
    ms = {lam: [] for lam in lams}
    us = {lam: [] for lam in lams}
    ulog = []
    hit = meas = 0
    for fit, ev in folds:
        fitted = [(r, exs[id(r)]) for r in _drafted(records) if r["prompt"] in fit and id(r) in exs]
        pred, price = _table(fitted), _mean_added(fitted)
        for r, s in rounds:
            if r["prompt"] not in ev or id(r) not in exs:
                continue
            truth = st[r["prompt"]][s:s + 7]
            if len(truth) < 7:
                continue
            ex = exs[id(r)]
            for t, e in zip(r["tok"], ex):
                hit += len(e & pred(t))
                meas += len(e)
            logged = set().union(*ex)
            u_log = len(logged) / LAYERS
            ulog.append(u_log)
            at = dict(zip(_paths(r["tok"], r["parent"]), ex))
            ids, lg = r["cand_ids"], r["cand_logits"]

            def scores(parent_tok, depth, lg=lg):
                return list(lg[depth * 16:depth * 16 + 16])
            for lam in lams:
                tok, parent = build_union(ids, scores, r["tok"][0], pred, lam, ex[0], mean_added=price)
                u = set()
                for p, t in zip(_paths(tok, parent), tok):
                    u |= at.get(p) or pred(t)
                u_new = len(u) / LAYERS
                toks[lam].append(T.accepted_on(tok, parent, truth))
                us[lam].append(u_new)
                ms[lam].append(BASE_MS + PER_EXPERT_MS * (u_new - u_log))
    n = len(ulog)
    rate = {lam: sum(toks[lam]) / sum(ms[lam]) if n else 0.0 for lam in lams}
    cand = [lam for lam in lams if lam != 0]
    best = max(cand, key=lambda lam: rate[lam]) if cand and n else 0.0
    gain = round((rate[best] / rate[0.0] - 1) * 100, 9) if n and rate.get(0.0) else 0.0
    recall = hit / meas if meas else 0.0
    return {"rounds": n, "u_logged": sum(ulog) / n if n else 0.0, "table_recall": recall,
            "tokens_per_ms": {str(lam): rate[lam] for lam in lams},
            "mean_tokens": {str(lam): sum(toks[lam]) / n if n else 0.0 for lam in lams},
            "mean_u": {str(lam): sum(us[lam]) / n if n else 0.0 for lam in lams},
            "best_lam": best, "gain_pct": gain,
            "verdict": "no_data" if n < MIN_ROUNDS else "keep" if gain >= 3 and recall >= 0.5 else "drop"}


# ---------- certified indexer search ----------

def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bin(v, scale):
    return min(255, max(1, int(_f32(v * scale)))) if v > 0 else 0


def bin_select(scores, budget=BUDGET):
    """Float32-exact copy of the reference selection (spec section 1.5):
    1. A query with at most `budget` valid groups selects them all.
    2. gm is the largest score, floored at 0.
    3. scale = 255 / gm in float32, or 0 when gm <= 1e-12.
    4. bin = min(255, max(1, int(v * scale))) for v > 0, else 0.
    5. The threshold bin tb is the highest bin where the count from bin 255 down reaches `budget`, else 0.
    6. Every group in a bin above tb is selected.
    7. Groups in bin tb fill the rest by lowest index; the result is sorted ascending.
    """
    g = len(scores)
    if g <= budget:
        return 0, list(range(g)), 0.0
    gm = max(0.0, max((v for v in scores if v == v), default=0.0))
    scale = _f32(255.0 / gm) if gm > 1e-12 else 0.0
    bins = [_bin(v, scale) for v in scores]
    hist = Counter(bins)
    acc = tb = 0
    for b in range(255, 0, -1):
        acc += hist.get(b, 0)
        if acc >= budget:
            tb = b
            break
    sel = [i for i, b in enumerate(bins) if b > tb]
    sel += [i for i, b in enumerate(bins) if b == tb][:budget - len(sel)]
    return tb, sorted(sel), scale


def exact_top(scores, budget=BUDGET):
    # NaN last, ties to the lower index
    if len(scores) <= budget:
        return list(range(len(scores)))
    if any(x != x for x in scores):
        scores = [x if x == x else -math.inf for x in scores]
    t = heapq.nlargest(budget, scores)[-1]
    above = [i for i, x in enumerate(scores) if x > t]
    return sorted(above + [i for i, x in enumerate(scores) if x == t][:budget - len(above)])


def _up(x):
    return math.nextafter(x, math.inf)


class Dump:
    """One indexer dump read by offset through mmap: only the rows asked for are touched."""

    def __init__(self, jpath):
        self.name = os.path.basename(jpath)
        self.mm = self.f = None
        try:
            with open(jpath, encoding="utf-8") as f:
                j = json.load(f)
        except ValueError as e:
            raise ValueError(f"{self.name}: bad JSON ({e})") from None
        if not isinstance(j, dict):
            raise ValueError(f"{self.name}: not an object")
        g, q, pos = j.get("groups"), j.get("queries"), j.get("pos")
        for k, v, hi in (("groups", g, 1 << 22), ("queries", q, 1 << 12), ("pos", pos, 1 << 40)):
            if type(v) is not int or not 1 <= v <= hi:
                raise ValueError(f"{self.name}: {k} {v!r} is not an integer from 1 to {hi}")
        if (pos + q) // 4 != g:
            raise ValueError(f"{self.name}: groups {g} is not (pos + queries) / 4")
        sec = j.get("sections")
        if not isinstance(sec, dict):
            raise ValueError(f"{self.name}: no sections object")
        want = {"keys": g * 128, "key_scales": 4 * g, "queries": q * 512, "query_scales": 16 * q,
                "scores": 4 * q * g, "selected": 4 * q * BUDGET}
        bpath = jpath[:-5] + ".bin"
        try:
            size = os.path.getsize(bpath)
        except OSError:
            raise ValueError(f"{self.name}: no .bin beside it") from None
        self.off = {}
        for k in SECTIONS:
            s = sec.get(k)
            if not isinstance(s, dict) or any(type(s.get(x)) is not int or s[x] < 0 for x in ("offset", "length")):
                raise ValueError(f"{self.name}: section {k} needs integer offset and length")
            if s["length"] != want[k]:
                raise ValueError(f"{self.name}: section {k} has {s['length']} bytes, expected {want[k]}")
            if s["offset"] + s["length"] > size:
                raise ValueError(f"{self.name}: section {k} extends past the end of the .bin")
            self.off[k] = s["offset"]
        self.groups, self.queries, self.pos = g, q, pos
        self.f = open(bpath, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self):
        if self.mm:
            self.mm.close()
        if self.f:
            self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def valid(self, qi):
        return (self.pos + qi + 1) // 4

    def scores(self, qi):
        v = self.valid(qi)
        a = array("f")
        o = self.off["scores"] + 4 * qi * self.groups
        a.frombytes(self.mm[o:o + 4 * v])
        if sys.byteorder == "big":
            a.byteswap()
        if len(a) != v or any(x < 0 or x == math.inf for x in a):
            raise ValueError(f"{self.name} query {qi}: scores hold a negative or infinite value")
        return a

    def selected(self, qi):
        return list(struct.unpack_from(f"<{BUDGET}i", self.mm, self.off["selected"] + 4 * qi * BUDGET))

    def key(self, gi):
        return struct.unpack_from("<128b", self.mm, self.off["keys"] + gi * 128)

    def _scale(self, k, i):
        x = struct.unpack_from("<f", self.mm, self.off[k] + 4 * i)[0]
        if not math.isfinite(x) or x < 0:
            raise ValueError(f"{self.name}: {k} holds a negative or non-finite value")
        return x

    def key_scale(self, gi):
        return self._scale("key_scales", gi)

    def query(self, qi):
        heads = struct.unpack_from("<512b", self.mm, self.off["queries"] + 512 * qi)
        return [heads[h * 128:h * 128 + 128] for h in range(4)], [self._scale("query_scales", qi * 4 + h) for h in range(4)]


def _spaced(n, m):
    return list(range(n)) if n <= m else sorted({i * n // m for i in range(m)})


def _check_selected(d, qi, sc):
    sel = bin_select(sc)[1]
    if d.selected(qi) != sel + [-1] * (BUDGET - len(sel)):
        raise ValueError(f"{d.name} query {qi}: dumped selection differs from the bin rule")


def _dumps(dump_dir, min_pos):
    if not os.path.isdir(dump_dir):
        raise ValueError(f"{dump_dir}: not a directory")
    for n in sorted(os.listdir(dump_dir)):
        m = re.fullmatch(r"idx_q(\d+)_p\d+\.json", n)
        if m:
            d = Dump(os.path.join(dump_dir, n))
            if d.pos >= min_pos:
                yield int(m.group(1)), d
            else:
                d.close()


def _check_n(**kw):
    for k, v in kw.items():
        if type(v) is not int or v < 1:
            raise ValueError(f"{k} must be an integer of at least 1")


def _f32_up(x, ulps):
    if not math.isfinite(x) or x >= 3.0e38:
        return math.inf
    y = _f32(x)
    bits = struct.unpack("<i", struct.pack("<f", y))[0] + ulps + (y < x)
    return struct.unpack("<f", struct.pack("<i", bits))[0]


def _bound(heads, row, qsc, ksc):
    tot = 0.0
    for h, (qn, dots) in enumerate(heads):
        idot, ext = 0, 0.0
        for m, (c, rho) in enumerate(row):
            idot += dots[m][c]
            ext = _up(ext + _up(qn[m] * rho))
        dot = _up(idot + ext)
        if dot > 0:
            tot = _up(tot + _up(_up(dot * qsc[h]) * ksc))
    return _f32_up(tot, F32_ULPS)


def _pq_dump(d, sample, max_queries, rng):
    g = d.groups
    sub = lambda gi, m: d.key(gi)[m * 32:m * 32 + 32]
    books = [[sub(gi, m) for gi in rng.sample(range(g), min(256, g))] for m in range(4)]
    bn = [[sum(x * x for x in c) for c in b] for b in books]
    grp = rng.sample(range(g), min(sample, g))
    ksc = [d.key_scale(gi) for gi in grp]
    asg = []
    for gi in grp:
        row = []
        for m in range(4):
            k = sub(gi, m)
            c = min(range(len(books[m])), key=lambda c: bn[m][c] - 2 * sum(map(mul, k, books[m][c])))
            rho = _up(math.sqrt(sum((a - b) ** 2 for a, b in zip(k, books[m][c]))))
            row.append((c, rho))
        asg.append(row)
    out, slack = [], math.inf
    for qi in _spaced(d.queries, max_queries):
        if d.valid(qi) <= BUDGET:
            continue
        sc = d.scores(qi)
        _check_selected(d, qi, sc)
        top = heapq.nlargest(BUDGET, (x for x in sc if x == x))
        if len(top) < BUDGET:
            raise ValueError(f"{d.name} query {qi}: fewer than {BUDGET} comparable scores")
        t512 = top[BUDGET - 1]
        qv, qsc = d.query(qi)
        heads = []
        for h in range(4):
            qm = [qv[h][m * 32:m * 32 + 32] for m in range(4)]
            heads.append(([_up(math.sqrt(sum(x * x for x in v))) for v in qm],
                          [[sum(map(mul, qm[m], c)) for c in books[m]] for m in range(4)]))
        reach = n = 0
        for gi, row, ks in zip(grp, asg, ksc):
            if gi >= len(sc):
                continue
            bound = _bound(heads, row, qsc, ks)
            slack = min(slack, bound - sc[gi])
            if bound < sc[gi]:
                raise ValueError(f"{d.name} query {qi} group {gi}: bound {bound} below score {sc[gi]}")
            reach += bound >= t512
            n += 1
        if n:
            out.append({"query": qi, "t512": t512, "fraction": reach / n})
    return out, slack


def pq_fraction(dump_dir, sample=4096, max_queries=64, min_pos=MIN_POS, seed=0):
    _check_n(sample=sample, max_queries=max_queries)
    dumps, slack, by = [], math.inf, defaultdict(list)
    for qsa, d in _dumps(dump_dir, min_pos):
        with d:
            qs, sl = _pq_dump(d, sample, max_queries, random.Random(seed))
            slack = min(slack, sl)
            frac = sum(q["fraction"] for q in qs) / len(qs) if qs else None
            dumps.append({"file": d.name, "qsa": qsa, "pos": d.pos, "groups": d.groups, "queries": qs,
                          "fraction": frac})
            if qs:
                by[qsa].append(frac)
    means = {str(k): sum(v) / len(v) for k, v in sorted(by.items())}
    frac = sum(means.values()) / len(means) if means else 0.0
    return {"dumps": dumps, "by_qsa": means, "min_pos": min_pos, "fraction": frac,
            "min_slack": slack if by else 0.0,
            "note": "random codebooks bound worse than trained ones: a drop is weak, a keep is strong",
            "verdict": "no_data" if not means else "keep" if frac <= PQ_KEEP else "drop"}


def _percentile(vs, p):
    return sorted(vs)[int(p * (len(vs) - 1))]


def rule_overlap(dump_dir, max_queries=64, min_pos=MIN_POS):
    _check_n(max_queries=max_queries)
    ov, share, dumps = [], [], []
    for _, d in _dumps(dump_dir, min_pos):
        with d:
            mine = []
            for qi in _spaced(d.queries, max_queries):
                if d.valid(qi) <= BUDGET:
                    continue
                sc = d.scores(qi)
                tb, sel, scale = bin_select(sc)
                mine.append(len(set(exact_top(sc)) & set(sel)) / BUDGET)
                share.append(sum(_bin(sc[i], scale) == tb for i in sel) / len(sel))
            ov += mine
            dumps.append({"file": d.name, "pos": d.pos, "queries": len(mine)})
    med = statistics.median(ov) if ov else 0.0
    return {"dumps": dumps, "queries": len(ov), "median": med, "p10": _percentile(ov, 0.1) if ov else 0.0,
            "thresh_bin_share": sum(share) / len(share) if share else 0.0,
            "verdict": "no_data" if not ov else "keep" if med >= OVERLAP_KEEP else "drop"}


def kv_union(dump_dir, max_windows=64, min_pos=MIN_POS):
    _check_n(max_windows=max_windows)
    shares, dumps = [], []
    for _, d in _dumps(dump_dir, min_pos):
        with d:
            mine = []
            for w in _spaced(max(0, d.queries - 7), max_windows):
                u = set()
                for qi in range(w, w + 8):
                    u.update(exact_top(d.scores(qi)))
                mine.append(len(u) / (8 * BUDGET))
            shares += mine
            dumps.append({"file": d.name, "pos": d.pos, "windows": len(mine)})
    mean = sum(shares) / len(shares) if shares else 0.0
    return {"dumps": dumps, "windows": len(shares), "union_share": mean,
            "verdict": "no_data" if not shares else "keep" if mean <= UNION_KEEP else "drop"}


# ---------- IQ3_XXS entropy ----------

def _grid():
    with open(os.path.join(ROOT, "csrc", "ggml_iq_tables.cuh"), encoding="utf-8") as f:
        m = re.search(r"iq3xxs_grid\[256\]\s*=\s*\{(.*?)\}", f.read(), re.S)
    vals = re.findall(r"0x[0-9a-fA-F]{8}", m.group(1)) if m else []
    if len(vals) != 256:
        raise ValueError("csrc/ggml_iq_tables.cuh: iq3xxs_grid does not hold 256 words")
    return [int(v, 16) for v in vals]


def _entropy(cnt):
    n = sum(cnt.values())
    return -sum(c / n * math.log2(c / n) for c in cnt.values()) if n else 0.0


def _lanes(cols, n):
    x = [int.from_bytes(c, "little") for c in cols]
    m = lambda b: int.from_bytes(bytes([b]) * n, "little")
    f = [x[0] & m(0x7F),
         ((x[0] >> 7) & m(1)) | ((x[1] & m(0x3F)) << 1),
         ((x[1] >> 6) & m(3)) | ((x[2] & m(0x0F)) << 2),
         ((x[2] >> 4) & m(0x0F)) | ((x[3] & m(7)) << 4)]
    return [v.to_bytes(n, "little") for v in f], ((x[3] >> 4) & m(0x0F)).to_bytes(n, "little")


def iq3_entropy(gguf_path, max_mib=16, max_tensors=64):
    _check_n(max_mib=max_mib, max_tensors=max_tensors)
    info = G.read_gguf(gguf_path)
    ts = [t for t in info["tensors"] if t["type"] == IQ3_TYPE and "_exps" in t["name"]][:max_tensors]
    if not ts:
        return {"verdict": "no_data", "tensors": 0}
    grid = _grid()
    idx, sgn, scl = Counter(), Counter(), Counter()
    used = 0
    chunk = 8192
    with open(gguf_path, "rb") as f:
        for t in ts:
            left = min(max_mib << 20, G._nbytes(t["type"], t["dims"])) // IQ3_BLOCK
            f.seek(info["data_start"] + t["offset"])
            while left:
                n = min(left, chunk)
                b = f.read(n * IQ3_BLOCK)
                if len(b) != n * IQ3_BLOCK:
                    raise ValueError(f"{t['name']}: short read")
                for c in range(2, 66):
                    idx.update(b[c::IQ3_BLOCK])
                for w in range(8):
                    fields, sc = _lanes([b[66 + 4 * w + k::IQ3_BLOCK] for k in range(4)], n)
                    for fl in fields:
                        sgn.update(fl)
                    scl.update(sc)
                left -= n
                used += n
    hi, hs, hc = _entropy(idx), _entropy(sgn), _entropy(scl)
    bpw = (hi * 64 + hs * 32 + hc * 8 + 16) / 256
    total = sum(idx.values())
    m62 = sum(c * sum(((grid[i] >> s) & 255) == 62 for s in (0, 8, 16, 24)) for i, c in idx.items()) / (4 * total)
    return {"tensors": len(ts), "blocks": used, "index_bits": hi, "sign_bits": hs, "scale_bits": hc,
            "bits_per_weight": bpw, "share_62": m62, "verdict": "drop" if bpw > IQ3_DROP else "keep"}


# ---------- tensor classes ----------

def _class(name):
    if name.startswith("per_layer_token_embd"):
        return "per_layer_token_embd"
    if name.startswith("token_embd"):
        return "token_embd"
    if name.startswith("output."):
        return "output"
    if "router" in name:
        return "router"
    return "experts" if "exps" in name else "dense"


def tensor_classes(gguf_path):
    out = {}
    for t in G.read_gguf(gguf_path)["tensors"]:
        e = out.setdefault(_class(t["name"]), {}).setdefault(t["type_name"], {"tensors": 0, "bytes": 0})
        e["tensors"] += 1
        e["bytes"] += G._nbytes(t["type"], t["dims"])
    return {"classes": out, "total_bytes": sum(e["bytes"] for c in out.values() for e in c.values())}


# ---------- CLI ----------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.amd.offline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("anchor", "shortlist", "union", "pq", "entropy", "overlap", "kvunion", "classes"):
        p = sub.add_parser(name)
        p.add_argument("path")
        p.add_argument("--out", required=True)
        if name == "anchor":
            p.add_argument("--domain", choices=sorted(ANCHOR_KEEP), default="code")
        if name == "shortlist":
            p.add_argument("--n-static", type=int, default=4096)
        if name == "pq":
            p.add_argument("--sample", type=int, default=4096)
        if name in ("pq", "overlap"):
            p.add_argument("--max-queries", type=int, default=64)
        if name == "kvunion":
            p.add_argument("--max-windows", type=int, default=64)
        if name in ("pq", "overlap", "kvunion"):
            p.add_argument("--min-pos", type=int, default=MIN_POS)
        if name == "entropy":
            p.add_argument("--max-mib", type=int, default=16)
            p.add_argument("--max-tensors", type=int, default=64)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pq":
            res = pq_fraction(a.path, a.sample, a.max_queries, a.min_pos)
        elif a.cmd == "overlap":
            res = rule_overlap(a.path, a.max_queries, a.min_pos)
        elif a.cmd == "kvunion":
            res = kv_union(a.path, a.max_windows, a.min_pos)
        elif a.cmd == "classes":
            res = tensor_classes(a.path)
        elif a.cmd == "entropy":
            res = iq3_entropy(a.path, a.max_mib, a.max_tensors)
        else:
            recs = T.read_tree(a.path)
            if a.cmd == "anchor":
                res = anchor_hits(recs, domain=a.domain)
            elif a.cmd == "shortlist":
                res = shortlist_coverage(recs, TR.read_trace(a.path), a.n_static)
            else:
                res = union_sim(recs, _folds(recs))
    except (ValueError, OSError, G.GgufError, struct.error) as e:
        print(e, file=sys.stderr)
        return 1
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "dumps"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

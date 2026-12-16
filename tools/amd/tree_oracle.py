import argparse
import json
import math
import os
import sys
from collections import Counter

MIN_ROUNDS = 500
KINDS = ("tree", "linear", "lookup")
KEYS = ("step", "kind", "pos", "n", "prompt", "tok", "parent", "verify", "out_ids", "accepted")
LAMS = (0.5, 1.0, 2.0)


def _check(r):
    for k in KEYS:
        if k not in r:
            raise ValueError(f"missing key {k}")
    n, kind = r["n"], r["kind"]
    if kind not in KINDS:
        raise ValueError(f"bad kind {kind!r}")
    if type(n) is not int or not 2 <= n <= 128:
        raise ValueError(f"n {n!r} outside 2 to 128")
    if kind != "lookup" and n > 8:
        raise ValueError(f"n {n} over 8 on a drafted round")
    for k in ("tok", "parent", "verify"):
        if len(r[k]) != n:
            raise ValueError(f"{k} has {len(r[k])} entries, n is {n}")
    if kind != "lookup":
        for k in ("cand_ids", "cand_logits"):
            if k not in r:
                raise ValueError(f"missing key {k}")
            if len(r[k]) != 112:
                raise ValueError(f"{k} has {len(r[k])} entries, not 112")
        if not all(type(x) in (int, float) and math.isfinite(x) for x in r["cand_logits"]):
            raise ValueError("cand_logits has a non-finite or non-numeric entry")
    if len(r["out_ids"]) != r["accepted"]:
        raise ValueError("out_ids length differs from accepted")
    p = r["parent"]
    if p[0] != -1 or any(type(p[i]) is not int or not 0 <= p[i] < i for i in range(1, n)):
        raise ValueError("bad parent")


def read_tree(d):
    out = []
    with open(os.path.join(d, "tree.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                r = json.loads(line)
                if not isinstance(r, dict):
                    raise ValueError("not an object")
                _check(r)
            except (ValueError, TypeError) as e:
                raise ValueError(f"tree.jsonl line {i}: {e}") from None
            out.append(r)
    return out


def walk(tok, parent, verify):
    out, cur = [], 0
    while True:
        out.append(verify[cur])
        nxt = next((c for c in range(cur + 1, len(tok)) if parent[c] == cur and tok[c] == verify[cur]), -1)
        if nxt < 0:
            return out
        cur = nxt


def streams(records):
    out = {}
    for r in records:
        got = walk(r["tok"], r["parent"], r["verify"])
        if got != r["out_ids"]:
            raise ValueError(f"prompt {r['prompt']} step {r['step']}: replay gives {got}, log says {r['out_ids']}")
        out.setdefault(r["prompt"], []).extend(r["out_ids"])
    return out


def oracle_len(cand_ids, truth):
    n = 1
    for j in range(7):
        if truth[j] not in cand_ids[j * 16:(j + 1) * 16]:
            break
        n += 1
    return n


def fit_bigrams(stream_map):
    pairs, tot = Counter(), Counter()
    for s in stream_map.values():
        for a, b in zip(s, s[1:]):
            pairs[(a, b)] += 1
            tot[a] += 1
    return pairs, tot


def make_scores(ids, logits, bg, lam):
    pairs, tot = bg

    def scores(parent_tok, depth):
        lo, hi = depth * 16, depth * 16 + 16
        if lam == 0:
            return list(logits[lo:hi])
        return [x + lam * math.log((pairs[(parent_tok, c)] + 1) / (tot[parent_tok] + 16))
                for c, x in zip(ids[lo:hi], logits[lo:hi])]
    return scores


def _child_probs(p, sc, temp, decay):
    m = max(sc)
    e = [math.exp((x - m) / temp) for x in sc]
    z = sum(e)
    return [p * decay * x / z for x in e]


def build_tree(cand_ids, scores, anchor, n_nodes=8, temp=1.25, decay=0.95, max_width=4):
    tok, parent, depth, nkids, cp, used = [anchor], [-1], [0], [0], [None], [set()]
    cp[0] = _child_probs(1.0, scores(anchor, 0), temp, decay)
    while len(tok) < n_nodes:
        best = None
        for i in range(len(tok)):
            if depth[i] >= 7 or nkids[i] >= max_width:
                continue
            for k in range(16):
                if k not in used[i] and (best is None or cp[i][k] > best[0]):
                    best = (cp[i][k], i, k)
        if best is None:
            break
        p, i, k = best
        used[i].add(k)
        nkids[i] += 1
        t = cand_ids[depth[i] * 16 + k]
        tok.append(t)
        parent.append(i)
        depth.append(depth[i] + 1)
        nkids.append(0)
        used.append(set())
        cp.append(_child_probs(p, scores(t, depth[-1]), temp, decay) if depth[-1] < 7 else None)
    return tok, parent


def accepted_on(tok, parent, truth):
    cur, n = 0, 1
    for t in truth:
        cur = next((c for c in range(cur + 1, len(tok)) if parent[c] == cur and tok[c] == t), -1)
        if cur < 0:
            break
        n += 1
    return n


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _gain(a, b):
    return round((sum(a) / sum(b) - 1) * 100, 9) if sum(b) else 0.0


def analyse(records, folds, kill_pct=5.0):
    seen = set()
    for fit, ev in folds:
        if set(fit) & set(ev):
            raise ValueError("a fold's fit and eval prompts overlap")
        if seen & set(ev):
            raise ValueError("a prompt is evaluated in two folds")
        seen |= set(ev)
    st = streams(records)
    start, rounds = {}, []
    for r in records:
        p = r["prompt"]
        rounds.append((r, start.get(p, 0)))
        start[p] = start.get(p, 0) + r["accepted"]
    lookup = tail = above = 0
    base, un, bi, orc, hist = [], [], {lam: [] for lam in LAMS}, [], [0] * 8
    for fit, ev in folds:
        bg = fit_bigrams({p: st[p] for p in fit if p in st})
        for r, s in rounds:
            if r["prompt"] not in ev:
                continue
            if r["kind"] == "lookup":
                lookup += 1
                continue
            truth = st[r["prompt"]][s:s + 7]
            if len(truth) < 7:
                tail += 1
                continue
            ids, lg, anchor = r["cand_ids"], r["cand_logits"], r["tok"][0]
            o = oracle_len(ids, truth)
            base.append(r["accepted"])
            orc.append(o)
            above += r["accepted"] > o
            un.append(accepted_on(*build_tree(ids, make_scores(ids, lg, bg, 0), anchor), truth))
            for lam in LAMS:
                bi[lam].append(accepted_on(*build_tree(ids, make_scores(ids, lg, bg, lam), anchor), truth))
            hist[next((j for j in range(7) if truth[j] not in ids[j * 16:(j + 1) * 16]), 7)] += 1
    n = len(base)
    best = max(LAMS, key=lambda lam: sum(bi[lam]))
    og = _gain(orc, base)
    return {
        "rounds": n, "lookup_rounds": lookup, "tail_rounds": tail, "above_oracle_rounds": above,
        "baseline_mean": _mean(base), "unary_mean": _mean(un), "oracle_mean": _mean(orc),
        "bigram_mean": {str(lam): _mean(bi[lam]) for lam in LAMS},
        "oracle_gain_pct": og, "bigram_lam": best, "bigram_gain_pct": _gain(bi[best], base),
        "unary_gain_pct": _gain(un, base),
        "p8": sum(a == 8 for a in base) / n if n else 0.0, "miss_depth_hist": hist,
        "kill_pct": kill_pct,
        "verdict": "no_data" if n < MIN_ROUNDS else "drop" if og < kill_pct else "keep",
    }


def analyse_dir(d, kill_pct=5.0):
    recs = read_tree(d)
    ps = sorted({r["prompt"] for r in recs})
    even, odd = [p for p in ps if p % 2 == 0], [p for p in ps if p % 2]
    return analyse(recs, [(odd, even), (even, odd)], kill_pct)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tools.amd.tree_oracle")
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kill-pct", type=float, default=5.0)
    a = ap.parse_args(argv)
    try:
        res = analyse_dir(a.dir, a.kill_pct)
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())

import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import unittest

from tools.amd import gguf_inspect as G
from tools.amd import offline as O
from tools.amd import tree_oracle as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rec(prompt, step, kind, tok, parent, verify, out_ids, cand_ids=None, cand_logits=None, ex=None):
    r = {"step": step, "kind": kind, "pos": 0, "n": len(tok), "prompt": prompt, "tok": tok,
         "parent": parent, "verify": verify, "out_ids": out_ids, "hash": {},
         "accepted": len(out_ids), "ms": 0}
    if kind != "lookup":
        r["cand_ids"] = cand_ids if cand_ids is not None else [7] * 112
        r["cand_logits"] = cand_logits if cand_logits is not None else [0.0] * 112
    if ex is not None:
        r["ex"] = ex
    return r


def cands(row0=None, row1=None):
    ids = [100 * (j + 1) + k for j in range(7) for k in range(16)]
    lg = [-20.0] * 112
    for j, row in ((0, row0), (1, row1)):
        for k, (t, x) in enumerate(row or []):
            ids[j * 16 + k], lg[j * 16 + k] = t, x
    return ids, lg


def anchor_round(real_stop, row0, row1, verify0):
    ids, lg = cands(row0, row1)
    tok, parent = [1, 10, 11, 12], [-1, 0, 0, 1]
    verify = [verify0, 99, 5, 5] if real_stop == 1 else [verify0, 5, 99, 5]
    out = T.walk(tok, parent, verify)
    return rec(0, 0, "tree", tok, parent, verify, out, ids, lg)


ROW0 = [(10, 3.0), (11, 0.0)]
ROW1 = [(99, 0.0), (12, 0.0)]


class Anchor(unittest.TestCase):
    def test_anchor_hit_when_bonus_is_next_candidate(self):
        res = O.anchor_hits([anchor_round(1, ROW0, ROW1, 10)])
        self.assertEqual(res["hit_rate"], {"1": 1.0, "2": 1.0, "4": 1.0})
        self.assertEqual(res["full_accept_share"], 0.0)

    def test_anchor_full_accept_round_is_a_miss(self):
        r = rec(0, 0, "linear", [1, 10], [-1, 0], [10, 5], [10, 5], *cands([(10, 3.0)]))
        res = O.anchor_hits([r])
        self.assertEqual(res["hit_rate"]["4"], 0.0)
        self.assertEqual(res["full_accept_share"], 1.0)

    def test_anchor_rank_uses_path_probability(self):
        res = O.anchor_hits([anchor_round(2, ROW0, ROW1, 11)])
        self.assertEqual(res["hit_rate"], {"1": 0.0, "2": 1.0, "4": 1.0})

    def test_anchor_uses_temp_and_decay(self):
        r = anchor_round(1, [(10, 0.4), (11, -3.0), (13, -0.3)], [(12, 0.0), (99, 0.0)], 10)
        self.assertEqual(O.anchor_hits([r])["hit_rate"], {"1": 0.0, "2": 1.0, "4": 1.0})

    def test_anchor_no_data_under_500_rounds(self):
        recs = [anchor_round(1, ROW0, ROW1, 10)] * 499
        self.assertEqual(O.anchor_hits(recs)["verdict"], "no_data")
        self.assertEqual(O.anchor_hits(recs + recs[:1])["verdict"], "keep")
        self.assertEqual(O.anchor_hits(recs + recs[:1], domain="chat")["verdict"], "keep")


def prefill(step, pos, in_ids, out_ids=None, top=None):
    s = {"step": step, "kind": "prefill", "pos": pos, "n": len(in_ids), "in_ids": in_ids, "hash": {}}
    if out_ids is not None:
        s["out_ids"] = out_ids
    if top is not None:
        s["top64_ids"] = [top]
    return s


def verify(step, n, top=None):
    s = {"step": step, "kind": "verify", "pos": 0, "n": n, "in_ids": [0] * n, "hash": {}}
    if top is not None:
        s["top64_ids"] = [top] * n
    return s


def row64(first=()):
    return list(first) + [900 + i for i in range(64 - len(first))]


def lin(prompt, step, drafted, bonus):
    tok = [1] + drafted
    ver = drafted + [bonus]
    return rec(prompt, step, "linear", tok, [-1] + list(range(len(drafted))), ver, ver)


class Shortlist(unittest.TestCase):
    def test_shortlist_counts_only_accepted_draft_tokens(self):
        recs = [lin(0, 1, [20, 30], 40)]
        steps = [prefill(0, 0, [1, 2, 3], [7], row64([20])), verify(1, 3, row64([20]))]
        res = O.shortlist_coverage(recs, steps, n_static=0)
        self.assertEqual(res["accepted_tokens"], 2)
        self.assertEqual(res["coverage"], 0.5)
        self.assertEqual(res["verdict"], "no_data")

    def test_shortlist_static_ids_come_from_the_other_fold(self):
        recs = [lin(0, 1, [30], 40), lin(1, 1, [30], 31), lin(1, 2, [30], 31)]
        top = row64()
        steps = [prefill(0, 0, [1], [7], top), verify(1, 2, top),
                 prefill(0, 0, [30], [7], top), verify(1, 2, top), verify(2, 2, top)]
        steps[2]["step"] = 0
        a = O.shortlist_coverage(recs, steps, n_static=0)
        b = O.shortlist_coverage(recs, steps, n_static=1)
        self.assertEqual((a["accepted_tokens"], a["coverage"]), (3, 2 / 3))
        self.assertEqual(b["coverage"], 1.0)

    def test_shortlist_lost_share_counts_tokens_after_a_miss(self):
        top = row64([20, 30])
        recs = [lin(0, i + 1, [20, 1000 + i, 30], 40) for i in range(700)]
        steps = [prefill(0, 0, [1], [7], top)] + [verify(i + 1, 4, top) for i in range(700)]
        res = O.shortlist_coverage(recs, steps, n_static=0)
        self.assertEqual(res["accepted_tokens"], 2100)
        self.assertAlmostEqual(res["lost_share"], 2 / 3)
        self.assertEqual(res["verdict"], "drop")
        recs = [lin(0, i + 1, [20, 30], 40) for i in range(700)]
        res = O.shortlist_coverage(recs, steps, n_static=0)
        self.assertEqual((res["lost_share"], res["verdict"]), (0.0, "keep"))

    def test_shortlist_short_top64_rows_is_no_data(self):
        top = row64([20])
        recs = [lin(0, i + 1, [20], 40) for i in range(600)]
        steps = [prefill(0, 0, [1], [7], top)] + [verify(i + 1, 2, top) for i in range(600)]
        self.assertEqual(O.shortlist_coverage(recs, steps)["verdict"], "keep")
        steps[5]["top64_ids"] = [top]
        self.assertEqual(O.shortlist_coverage(recs, steps)["verdict"], "no_data")

    def test_shortlist_without_top64_is_no_data(self):
        recs = [lin(0, 1, [20], 40)] * 600
        steps = [prefill(0, 0, [1], [7]), verify(1, 2)]
        res = O.shortlist_coverage(recs, steps)
        self.assertEqual(res["verdict"], "no_data")


def ex_for(n, shift=0, base=0):
    return [(base + (i * 3 + L + j + shift)) % 256 for i in range(n) for L in range(40) for j in range(8)]


class Union(unittest.TestCase):
    def test_union_lam_zero_reproduces_logit_tree(self):
        rng = random.Random(3)
        ids = [rng.randrange(1000) for _ in range(112)]
        lg = [rng.uniform(-5, 5) for _ in range(112)]
        sc = lambda pt, d: list(lg[d * 16:d * 16 + 16])
        got = O.build_union(ids, sc, 9, lambda t: frozenset({t % 7}), 0.0, frozenset())
        self.assertEqual(got, T.build_tree(ids, sc, 9))

    def test_union_prefers_node_that_reuses_experts(self):
        ids = list(range(100, 212))
        lg = [-10.0] * 112
        lg[0], lg[1] = 1.0, 0.9
        sc = lambda pt, d: list(lg[d * 16:d * 16 + 16])
        base = frozenset(range(20))
        pred = lambda t: frozenset(range(1000, 1020)) if t == 100 else base if t == 101 else frozenset()
        self.assertEqual(O.build_union(ids, sc, 1, pred, 0.0, base, n_nodes=2)[0], [1, 100])
        self.assertEqual(O.build_union(ids, sc, 1, pred, 1.0, base, n_nodes=2)[0], [1, 101])

    def test_union_added_is_a_per_layer_mean(self):
        ids = list(range(100, 212))
        lg = [-10.0] * 112
        lg[0], lg[1] = 1.0, 0.9
        sc = lambda pt, d: list(lg[d * 16:d * 16 + 16])
        pred = lambda t: frozenset({0, 256}) if t == 100 else frozenset({5}) if t == 101 else frozenset({7})
        self.assertEqual(O.build_union(ids, sc, 1, pred, 1.0, frozenset({5, 7}), n_nodes=2)[0], [1, 100])
        self.assertEqual(O.build_union(ids, sc, 1, pred, 100.0, frozenset({5, 7}), n_nodes=2)[0], [1, 101])

    def test_union_unseen_token_gets_the_mean_price(self):
        ids = list(range(100, 212))
        lg = [-10.0] * 112
        lg[0], lg[1] = 1.0, 0.9
        sc = lambda pt, d: list(lg[d * 16:d * 16 + 16])
        pred = lambda t: frozenset(range(40)) if t == 101 else frozenset()
        free = O.build_union(ids, sc, 1, pred, 1.0, frozenset(), n_nodes=2)
        priced = O.build_union(ids, sc, 1, pred, 1.0, frozenset(), n_nodes=2, mean_added=3.0)
        self.assertEqual((free[0], priced[0]), ([1, 100], [1, 101]))

    def test_union_low_table_recall_is_a_drop(self):
        def log(fit_same):
            recs, ids, lg = [], *cands([(50 + k, 0.0) for k in range(4)] + [(60, -0.5)])
            ex = lambda base: [base + j for _ in range(40) for j in range(8)]
            b1, b50 = (0, 8) if fit_same else (100, 120)
            for k, (t, b) in enumerate(((50, b50), (60, 0))):
                recs.append(rec(1, k, "linear", [1, t], [-1, 0], [t, 5], [t, 5], ids, lg, ex(b1) + ex(b)))
            for s in range(600):
                recs.append(rec(0, s, "linear", [1, 50], [-1, 0], [60, 5], [60], ids, lg, ex(0) + ex(8)))
            return O.union_sim(recs, [([1], [0])])
        low, high = log(False), log(True)
        self.assertGreaterEqual(low["gain_pct"], 3)
        self.assertLess(low["table_recall"], 0.5)
        self.assertEqual(low["verdict"], "drop")
        self.assertGreaterEqual(high["gain_pct"], 3)
        self.assertEqual((high["table_recall"], high["verdict"]), (1.0, "keep"))

    def test_union_without_ex_is_no_data(self):
        recs = [lin(0, 1, [20], 40)] * 3
        res = O.union_sim(recs, [([1], [0])])
        self.assertEqual((res["rounds"], res["verdict"]), (0, "no_data"))

    def test_union_runs_on_a_log_with_ex(self):
        recs, stream = [], list(range(10, 60))
        for s in range(0, 40, 8):
            ids, lg = cands([(stream[s], 2.0), (stream[s] + 1, 1.9)])
            r = rec(0, s, "linear", [1, stream[s]], [-1, 0], [stream[s], 5], [stream[s], 5], ids, lg,
                    ex_for(2, s))
            recs.append(r)
        res = O.union_sim(recs, [([1], [0])])
        self.assertIn("gain_pct", res)
        self.assertEqual(res["verdict"], "no_data")
        self.assertGreater(res["u_logged"], 0)


def make_dump(d, groups, queries, keys=None, qsa=0, seed=1, tamper=False, inflate=1.0, rowfn=None):
    rng = random.Random(seed)
    pos = 4 * groups - queries
    keys = keys or [[rng.randrange(-127, 128) for _ in range(128)] for _ in range(groups)]
    ksc = [rng.uniform(0.5, 1.5) / 127 for _ in range(groups)]
    q = [[[rng.randrange(-127, 128) for _ in range(128)] for _ in range(4)] for _ in range(queries)]
    qsc = [[rng.uniform(0.5, 1.5) / 127 for _ in range(4)] for _ in range(queries)]
    f32 = O._f32
    scores, sel = [], []
    for qi in range(queries):
        v = (pos + qi + 1) // 4
        if rowfn:
            row = [f32(x) for x in rowfn(v)]
        else:
            row = []
            for g in range(v):
                h = [max(0.0, f32(f32(sum(a * b for a, b in zip(q[qi][i], keys[g]))) * qsc[qi][i] * ksc[g]))
                     for i in range(4)]
                row.append(f32(f32(f32(h[0] + h[1]) + f32(h[2] + h[3])) * inflate))
        s = O.bin_select(row)[1]
        sel += (s + [-1] * 512)[:512]
        scores += row + [f32(-1e30)] * (groups - v)
    if tamper:
        sel[0] = (sel[0] + 1) % groups
    parts = [struct.pack(f"<{groups * 128}b", *[x for k in keys for x in k]), struct.pack(f"<{groups}f", *ksc),
             struct.pack(f"<{queries * 512}b", *[x for a in q for h in a for x in h]),
             struct.pack(f"<{queries * 4}f", *[x for a in qsc for x in a]),
             struct.pack(f"<{len(scores)}f", *scores), struct.pack(f"<{len(sel)}i", *sel)]
    off, sec = 0, {}
    for n, p in zip(O.SECTIONS, parts):
        sec[n] = {"offset": off, "length": len(p)}
        off += len(p)
    base = os.path.join(d, f"idx_q{qsa}_p{pos}")
    with open(base + ".bin", "wb") as f:
        f.write(b"".join(parts))
    with open(base + ".json", "w") as f:
        json.dump({"groups": groups, "queries": queries, "pos": pos, "sections": sec}, f)
    return scores


def top512(scores):
    return sorted(scores, reverse=True)[511]


class Pq(unittest.TestCase):
    def test_pq_bound_never_below_score(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 700, 2)
            res = O.pq_fraction(d, sample=300, min_pos=0)
        self.assertGreaterEqual(res["min_slack"], 0.0)
        self.assertEqual(res["dumps"][0]["pos"], 2798)

    def test_pq_threshold_follows_bin_rule(self):
        tb, sel, _ = O.bin_select([1.0] * 600)
        self.assertEqual((tb, sel), (255, list(range(512))))
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 700, 1, tamper=True)
            with self.assertRaises(ValueError):
                O.pq_fraction(d, sample=10, min_pos=0)

    def test_pq_fraction_on_clustered_keys_is_small(self):
        rng = random.Random(5)
        centers = [[rng.randrange(-127, 128) for _ in range(128)] for _ in range(40)]
        keys = [centers[g % 40] for g in range(8000)]
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 8000, 1, keys=keys)
            res = O.pq_fraction(d, sample=800, min_pos=0)
        self.assertLessEqual(res["fraction"], 0.10)
        self.assertEqual(res["verdict"], "keep")

    def test_pq_truncated_bin_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 700, 1)
            p = os.path.join(d, "idx_q0_p2799.bin")
            with open(p, "r+b") as f:
                f.truncate(100)
            with self.assertRaises(ValueError):
                O.pq_fraction(d, min_pos=0)

    def test_pq_threshold_is_exact_top512(self):
        with tempfile.TemporaryDirectory() as d:
            sc = make_dump(d, 600, 1)
            res = O.pq_fraction(d, sample=600, min_pos=0)
        q = res["dumps"][0]["queries"][0]
        self.assertEqual(q["t512"], top512(sc))
        self.assertGreaterEqual(q["fraction"], 512 / 600)

    def test_pq_skips_queries_with_512_or_fewer_groups(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 512, 2)
            res = O.pq_fraction(d, sample=50, min_pos=0)
        self.assertEqual(res["dumps"][0]["queries"], [])
        self.assertEqual(res["verdict"], "no_data")

    def test_pq_bound_rounds_outward_without_slack(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 600, 1, inflate=1000.0)
            with self.assertRaisesRegex(ValueError, "below score"):
                O.pq_fraction(d, sample=100, min_pos=0)

    def test_pq_reads_one_query_row_at_a_time(self):
        g, q = 262144, 64
        pos = 4 * g - q
        want = {"keys": g * 128, "key_scales": 4 * g, "queries": q * 512, "query_scales": 16 * q,
                "scores": 4 * q * g, "selected": 4 * q * 512}
        off, sec = 0, {}
        for n in O.SECTIONS:
            sec[n] = {"offset": off, "length": want[n]}
            off += want[n]
        self.assertEqual(want["scores"], 64 << 20)
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, f"idx_q0_p{pos}")
            with open(base + ".bin", "wb") as f:
                f.truncate(off)
                f.seek(sec["selected"]["offset"])
                f.write(struct.pack("<512i", *range(512)) * q)
            with open(base + ".json", "w") as f:
                json.dump({"groups": g, "queries": q, "pos": pos, "sections": sec}, f)
            tracemalloc.start()
            res = O.pq_fraction(d, sample=8, max_queries=2)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        self.assertEqual(len(res["dumps"][0]["queries"]), 2)
        self.assertLess(peak, 40 << 20)


def rows_of(fn):
    return lambda v: [fn(i) for i in range(v)]


class Overlap(unittest.TestCase):
    def test_rule_overlap_equal_scores(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 600, 1, rowfn=lambda v: [1.0] * v)
            res = O.rule_overlap(d, min_pos=0)
        self.assertEqual((res["median"], res["p10"], res["verdict"]), (1.0, 1.0, "keep"))

    def test_rule_overlap_threshold_bin_by_index(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 600, 1, rowfn=rows_of(lambda i: 100 + i * 0.001))
            res = O.rule_overlap(d, min_pos=0)
        self.assertLess(res["median"], 0.90)
        self.assertGreater(res["thresh_bin_share"], 0.0)
        self.assertEqual(res["verdict"], "drop")

    def test_kv_union_identical_queries_is_one_eighth(self):
        with tempfile.TemporaryDirectory() as d:
            make_dump(d, 600, 8, rowfn=lambda v: [1.0] * v)
            res = O.kv_union(d, min_pos=0)
        self.assertEqual((res["windows"], res["union_share"], res["verdict"]), (1, 0.125, "keep"))


def write_tensors(path, tensors):
    hdr, off = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0), 0
    for name, typ, dims in tensors:
        nm = name.encode()
        hdr += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", typ, off)
        off += -(-G._nbytes(typ, dims) // 32) * 32
    pad = -len(hdr) % 32
    with open(path, "wb") as f:
        f.write(hdr + b"\0" * pad + b"\0" * off)


def write_gguf(path, blocks, name="blk.0.ffn_gate_exps.weight", typ=18):
    nb = len(blocks) // 98
    hdr = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    nm = name.encode()
    hdr += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", 1) + struct.pack("<Q", nb * 256)
    hdr += struct.pack("<IQ", typ, 0)
    pad = -len(hdr) % 32
    with open(path, "wb") as f:
        f.write(hdr + b"\0" * pad + blocks)


def block(idx, tail=b"\0" * 32):
    return b"\0\0" + bytes(idx) + tail


class Entropy(unittest.TestCase):
    def run_on(self, blocks, **kw):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            write_gguf(p, blocks, **kw)
            return O.iq3_entropy(p)

    def test_entropy_of_uniform_bytes_is_8_bits(self):
        blocks = b"".join(block(range(64 * b, 64 * b + 64)) for b in range(4)) * 2
        res = self.run_on(blocks)
        self.assertAlmostEqual(res["index_bits"], 8.0)
        self.assertEqual(res["sign_bits"], 0.0)

    def test_entropy_counts_magnitude_62(self):
        res = self.run_on(block([5] * 64) * 3)
        self.assertAlmostEqual(res["share_62"], 0.25)
        self.assertEqual(res["verdict"], "keep")

    def test_entropy_without_iq3_is_no_data(self):
        self.assertEqual(self.run_on(block([5] * 64), name="blk.0.attn.weight")["verdict"], "no_data")

    def test_entropy_fields_split_correctly(self):
        w = 0x5 << 28 | 3 << 21 | 2 << 14 | 1 << 7 | 0x7F
        res = self.run_on(block([0] * 64, struct.pack("<I", w) * 8))
        self.assertEqual((res["sign_bits"], res["scale_bits"]), (2.0, 0.0))
        res = self.run_on(block([0] * 64, struct.pack("<8I", *[i << 28 for i in range(8)])))
        self.assertEqual((res["sign_bits"], res["scale_bits"]), (0.0, 3.0))

    def test_tensor_classes_by_name(self):
        ts = [("token_embd.weight", 8, [32, 4]), ("output.weight", 8, [32, 2]),
              ("per_layer_token_embd.weight", 20, [32, 2]), ("blk.0.ffn_router.weight", 0, [4, 2]),
              ("blk.0.ffn_gate_exps.weight", 18, [256, 1]), ("blk.1.ffn_up_exps.weight", 18, [256, 2]),
              ("blk.0.attn_q.weight", 8, [32, 1]), ("output_norm.weight", 0, [4])]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            write_tensors(p, ts)
            res = O.tensor_classes(p)
        c = res["classes"]
        self.assertEqual(c["token_embd"], {"Q8_0": {"tensors": 1, "bytes": 136}})
        self.assertEqual(c["output"], {"Q8_0": {"tensors": 1, "bytes": 68}})
        self.assertEqual(c["per_layer_token_embd"], {"IQ4_NL": {"tensors": 1, "bytes": 36}})
        self.assertEqual(c["router"], {"F32": {"tensors": 1, "bytes": 32}})
        self.assertEqual(c["experts"], {"IQ3_XXS": {"tensors": 2, "bytes": 98 * 3}})
        self.assertEqual(c["dense"], {"Q8_0": {"tensors": 1, "bytes": 34}, "F32": {"tensors": 1, "bytes": 16}})
        self.assertEqual(res["total_bytes"], 136 + 68 + 36 + 32 + 294 + 34 + 16)

    def test_cli_exits_zero_on_drop(self):
        blocks = random.Random(1).randbytes(98 * 4096)
        with tempfile.TemporaryDirectory() as d:
            p, out = os.path.join(d, "m.gguf"), os.path.join(d, "r.json")
            write_gguf(p, blocks)
            run = lambda *a: subprocess.run([sys.executable, "-m", "tools.amd.offline", *a],
                                            cwd=ROOT, capture_output=True, text=True)
            c = run("entropy", p, "--out", out)
            self.assertEqual(c.returncode, 0, c.stderr)
            with open(out) as f:
                self.assertEqual(json.load(f)["verdict"], "drop")
            c = run("entropy", os.path.join(d, "none.gguf"), "--out", out)
            self.assertEqual(c.returncode, 1)
            self.assertTrue(c.stderr)


if __name__ == "__main__":
    unittest.main()

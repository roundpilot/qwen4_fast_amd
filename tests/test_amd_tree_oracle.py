import json
import os
import subprocess
import sys
import tempfile
import unittest

from tools.amd import tree_oracle as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAD = list(range(900, 908))


def rec(prompt, step, kind, tok, parent, verify, out_ids, cand_ids=None, cand_logits=None):
    r = {"step": step, "kind": kind, "pos": 0, "n": len(tok), "prompt": prompt, "tok": tok,
         "parent": parent, "verify": verify, "out_ids": out_ids, "hash": {},
         "accepted": len(out_ids), "ms": 0}
    if kind != "lookup":
        r["cand_ids"] = cand_ids if cand_ids is not None else [7] * 112
        r["cand_logits"] = cand_logits if cand_logits is not None else [0.0] * 112
    return r


def rows(truth, m, first=None):
    ids = []
    for j in range(7):
        row = [5000 + 16 * j + k for k in range(16)]
        if j < m:
            row[0] = truth[j]
        ids += row
    return ids


def pad_rec(prompt, step, pad=PAD):
    return rec(prompt, step, "lookup", [1] + pad[:7], [-1, 0, 1, 2, 3, 4, 5, 6], pad, pad)


def prompt_recs(prompt, ms, anchor=1):
    stream = [10 + (s % 50) for s in range(len(ms))] + PAD
    out = []
    for s, m in enumerate(ms):
        out.append(rec(prompt, s, "linear", [anchor, -5], [-1, 0], [stream[s], 0], [stream[s]],
                       rows(stream[s:s + 7], m)))
    out.append(pad_rec(prompt, len(ms)))
    return out


def write(d, recs, raw=None):
    with open(os.path.join(d, "tree.jsonl"), "w", encoding="utf-8") as f:
        f.write(raw if raw is not None else "".join(json.dumps(r) + "\n" for r in recs))


class TreeOracle(unittest.TestCase):
    def read(self, recs, raw=None):
        with tempfile.TemporaryDirectory() as d:
            write(d, recs, raw)
            return T.read_tree(d)

    def test_walk_follows_matching_child(self):
        self.assertEqual(T.walk([10, 11, 12, 13], [-1, 0, 0, 2], [12, 0, 13, 7]), [12, 13, 7])

    def test_walk_stops_without_child(self):
        self.assertEqual(T.walk([10, 11], [-1, 0], [99, 5]), [99])

    def test_replay_mismatch_names_prompt_and_step(self):
        good = prompt_recs(0, [0, 0, 0, 0])
        good[3]["out_ids"] = [999]
        with self.assertRaises(ValueError) as c:
            T.streams(good)
        self.assertIn("prompt 0 step 3", str(c.exception))

    def test_truncated_last_line_names_line(self):
        raw = "".join(json.dumps(r) + "\n" for r in prompt_recs(0, [0, 0])[:3])
        raw += '{"step": 3, "kind": "lin'
        with self.assertRaises(ValueError) as c:
            self.read(None, raw)
        self.assertIn("line 4", str(c.exception))

    def test_wrong_cand_length_rejected(self):
        r = prompt_recs(0, [0])[0]
        r["cand_ids"] = r["cand_ids"][:100]
        with self.assertRaises(ValueError) as c:
            self.read([r])
        self.assertIn("line 1", str(c.exception))

    def test_non_finite_cand_logits_rejected(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            r = prompt_recs(0, [0])[0]
            r["cand_logits"] = [0.0] * 111 + [bad]
            with self.assertRaises(ValueError) as c:
                self.read([r])
            self.assertIn("line 1", str(c.exception))

    def test_bad_parent_rejected(self):
        for bad in ([-1, 0, 2], [0, 0, 1]):
            r = rec(0, 0, "tree", [1, 2, 3], bad, [2, 3, 4], [2])
            with self.assertRaises(ValueError) as c:
                self.read([r])
            self.assertIn("line 1", str(c.exception))

    def test_lookup_record_of_128_nodes_replays(self):
        v = list(range(1000, 1128))
        r = rec(0, 0, "lookup", [1] + v[:127], [-1] + list(range(127)), v, v)
        self.assertEqual(T.streams(self.read([r])), {0: v})

    def test_oracle_len(self):
        truth = [1, 2, 3, 4, 5, 6, 7]
        ids = rows(truth, 2)
        self.assertEqual(T.oracle_len(ids, truth), 3)
        self.assertEqual(T.oracle_len(rows(truth, 7), truth), 8)
        self.assertEqual(T.oracle_len(rows(truth, 0), truth), 1)

    def test_build_tree_width_and_ties(self):
        ids = list(range(112))
        tok, parent = T.build_tree(ids, lambda t, d: [0.0] * 16, 99)
        self.assertEqual(len(tok), 8)
        self.assertEqual(parent[1:5], [0, 0, 0, 0])
        self.assertEqual(tok[1:5], [0, 1, 2, 3])
        self.assertEqual(parent[5:], [1, 1, 1])
        self.assertEqual(tok[5:], [16, 17, 18])

    def test_build_tree_prefers_high_logit(self):
        ids = list(range(112))
        sc = [0.0] * 16
        sc[9] = 5.0
        tok, _ = T.build_tree(ids, lambda t, d: sc, 99)
        self.assertEqual(tok[1], 9)

    def test_bigram_moves_seen_pair_up(self):
        ids = list(range(1, 17)) * 7
        zeros = [0.0] * 112
        bg = T.fit_bigrams({0: [5, 9, 5, 9]})
        tok, _ = T.build_tree(ids, T.make_scores(ids, zeros, bg, 2.0), 5)
        self.assertEqual(tok[1], 9)
        tok, _ = T.build_tree(ids, T.make_scores(ids, zeros, bg, 0.0), 5)
        self.assertEqual(tok[1], 1)

    def test_fit_and_eval_overlap_rejected(self):
        with self.assertRaises(ValueError):
            T.analyse(prompt_recs(0, [0]), [([0], [0])])

    def test_prompt_in_two_eval_sets_rejected(self):
        with self.assertRaises(ValueError):
            T.analyse(prompt_recs(0, [0]), [([1], [0]), ([2], [0])])

    def test_analyse_dir_scores_every_prompt(self):
        recs = []
        for p in range(4):
            # only prompt 0's stream holds the pair (5, 9)
            pad = [5, 9, 1, 2, 3, 4, 6, 8] if p == 0 else list(range(11, 19))
            ids = [20 + k for k in range(16)] + [30 + k for k in range(96)]
            ids[8] = 9
            recs += [rec(p, 0, "linear", [5 if p == 0 else 7, -5], [-1, 0], [9, 0], [9], ids),
                     pad_rec(p, 1, pad)]
        with tempfile.TemporaryDirectory() as d:
            write(d, recs)
            res = T.analyse_dir(d)
        self.assertEqual(res["rounds"], 4)
        self.assertEqual(res["unary_mean"], 1.0)
        self.assertEqual(res["oracle_mean"], 2.0)
        for lam, v in res["bigram_mean"].items():
            self.assertEqual(v, 1.0, lam)

    def test_tail_and_lookup_rounds_counted_not_scored(self):
        recs = prompt_recs(0, [0, 0]) + prompt_recs(1, [0])
        recs = [r for r in recs if not (r["prompt"] == 0 and r["kind"] == "lookup")]
        res = T.analyse(recs, [([1], [0])])
        self.assertEqual((res["rounds"], res["tail_rounds"], res["lookup_rounds"]), (0, 2, 0))
        res = T.analyse(prompt_recs(0, [0, 0]), [([1], [0])])
        self.assertEqual((res["rounds"], res["tail_rounds"], res["lookup_rounds"]), (2, 0, 1))

    def test_baseline_above_oracle_counted(self):
        recs = prompt_recs(0, [0])
        s0 = recs[0]
        s0["tok"], s0["verify"], s0["out_ids"], s0["accepted"] = [1, 9], [9, 3], [9, 3], 2
        res = T.analyse(recs, [([1], [0])])
        self.assertEqual(res["above_oracle_rounds"], 1)
        self.assertEqual(res["baseline_mean"], 2.0)

    def verdict(self, extra):
        recs = prompt_recs(0, [1] * 25 + [0] * 475) + prompt_recs(1, [1] * extra + [0] * (500 - extra))
        with tempfile.TemporaryDirectory() as d:
            write(d, recs)
            return T.analyse_dir(d)

    def test_verdict_threshold(self):
        lo, hi = self.verdict(24), self.verdict(25)
        self.assertEqual((lo["rounds"], lo["oracle_gain_pct"], lo["verdict"]), (1000, 4.9, "drop"))
        self.assertEqual((hi["oracle_gain_pct"], hi["verdict"]), (5.0, "keep"))

    def test_verdict_no_data_under_500_rounds(self):
        res = T.analyse(prompt_recs(0, [0] * 20), [([1], [0])])
        self.assertEqual(res["verdict"], "no_data")

    def test_cli_writes_result_and_exits_zero_on_drop(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, prompt_recs(0, [0] * 300) + prompt_recs(1, [0] * 300))
            out = os.path.join(d, "r.json")
            p = subprocess.run([sys.executable, "-m", "tools.amd.tree_oracle", d, "--out", out],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["verdict"], "drop")
            write(d, None, raw="not json\n")
            p = subprocess.run([sys.executable, "-m", "tools.amd.tree_oracle", d, "--out", out],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(p.returncode, 1)
            self.assertIn("line 1", p.stderr)


if __name__ == "__main__":
    unittest.main()

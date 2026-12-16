import copy
import json
import os
import struct
import tempfile
import unittest

from tools.amd import trace as t

HASHES = ("gdn_state", "gdn_conv", "kv_rows")


def step(i, kind="verify", base=0.0, ids=None, margin=1.0):
    ids = ids or list(range(100, 164))
    logits = [10.0 - j * 0.1 - base for j in range(64)]
    logits[0] += margin - 0.1
    return {"step": i, "kind": kind, "pos": 24 + i, "n": 1, "in_ids": [760 + i],
            "out_ids": [ids[0]], "top64_ids": [list(ids)], "top64_logits": [logits],
            "hash": {h: "%016x" % (i + 1) for h in HASHES}, "accepted": 1, "ms": 5.0}


def trace(n=8):
    return [step(i) for i in range(n)]


def shifted(tr, d, only=None):
    out = copy.deepcopy(tr)
    for s in out:
        if only is None or s["step"] == only:
            s["top64_logits"][0][5] += d
    return out


def snap(path, sections, magic=b"Q4SNAP01"):
    pos = (64 + 48 * len(sections) + 63) // 64 * 64
    ents, body = b"", b""
    for name, data in sections:
        ents += struct.pack("<24sQQQ", name.encode(), pos + len(body), len(data), t.fnv1a64(data))
        body += data + b"\0" * (-len(data) % 64)
    hdr = struct.pack("<8sIIQQI", magic, 1, 2, 100, 4096, len(sections)).ljust(64, b"\0")
    blob = (hdr + ents).ljust(pos, b"\0") + body
    with open(path, "wb") as f:
        f.write(blob)


class Compare(unittest.TestCase):
    def test_exact_equal_traces_pass(self):
        r = t.compare(trace(), trace(), True)
        self.assertTrue(r["pass"])

    def test_exact_reports_first_differing_field(self):
        c = trace()
        c[3]["hash"]["gdn_state"] = "dead"
        c[6]["out_ids"] = [1]
        r = t.compare(trace(), c, True)
        self.assertFalse(r["pass"])
        self.assertEqual(r["first_diff"], {"step": 3, "field": "hash.gdn_state"})

    def test_tolerance_pass_within_bounds(self):
        r = t.compare(trace(), shifted(trace(), 0.004), False)
        self.assertTrue(r["pass"])
        self.assertAlmostEqual(r["worst_abs"], 0.004, places=6)

    def test_tolerance_fail_on_worst(self):
        r = t.compare(trace(), shifted(trace(), 0.06, only=2), False)
        self.assertFalse(r["pass"])

    def test_tolerance_fail_on_median(self):
        r = t.compare(trace(), shifted(trace(), 0.02), False)
        self.assertLessEqual(r["worst_abs"], 0.05)
        self.assertFalse(r["pass"])

    def _swap(self, margin):
        ref = trace()
        ref[4] = step(4, margin=margin)
        c = copy.deepcopy(ref)
        row = c[4]["top64_logits"][0]
        row[0], row[1] = row[1], row[0]
        return ref, c

    def test_argmax_ignored_below_margin(self):
        r = t.compare(*self._swap(0.05), False)
        self.assertEqual(r["argmax_checked"], 7)
        self.assertTrue(r["pass"])

    def test_argmax_counted_above_margin(self):
        r = t.compare(*self._swap(0.2), False)
        self.assertEqual(r["argmax_diff"], 1)
        self.assertFalse(r["pass"])

    def test_missing_ids_counted_not_compared(self):
        c = trace()
        c[1]["top64_ids"][0][63] = 999
        c[1]["top64_logits"][0][63] += 5.0
        r = t.compare(trace(), c, False)
        self.assertEqual(r["missing_ids"], 2)
        self.assertTrue(r["pass"])

    def test_missing_candidate_rows_fail(self):
        c = trace()
        c[2]["top64_ids"], c[2]["top64_logits"] = [], []
        r = t.compare(trace(), c, False)
        self.assertFalse(r["pass"])
        self.assertEqual(r["row_mismatch"], 1)

    def test_extra_candidate_rows_fail(self):
        c = trace()
        c[2]["top64_ids"] *= 2
        c[2]["top64_logits"] *= 2
        r = t.compare(trace(), c, False)
        self.assertFalse(r["pass"])
        self.assertEqual(r["row_mismatch"], 1)

    def test_ids_logits_length_mismatch_fails(self):
        for side in (0, 1):
            for cut in ("row", "rows"):
                ref, c = trace(), trace()
                s = (ref, c)[side][3]
                if cut == "row":
                    s["top64_logits"][0] = s["top64_logits"][0][:-1]
                else:
                    s["top64_logits"] = []
                r = t.compare(ref, c, False)
                self.assertFalse(r["pass"])
                self.assertGreaterEqual(r["row_mismatch"], 1)

    def test_disjoint_top64_fails_and_reports_overlap(self):
        c = trace()
        c[2]["top64_ids"] = [list(range(500, 564))]
        r = t.compare(trace(), c, False)
        self.assertFalse(r["pass"])
        self.assertEqual(r["overlap"][2], 0)
        self.assertEqual(r["overlap"][0], 64)

    def test_ref_top8_mostly_absent_fails(self):
        c = trace()
        ref = dict(zip(c[1]["top64_ids"][0], c[1]["top64_logits"][0]))

        def swap(drop):
            ids = [100] + list(range(101 + drop, 164)) + list(range(900, 900 + drop))
            c[1]["top64_ids"] = [ids]
            c[1]["top64_logits"] = [[ref.get(i, 0.0) for i in ids]]
        swap(5)
        self.assertFalse(t.compare(trace(), c, False)["pass"])
        swap(3)
        self.assertTrue(t.compare(trace(), c, False)["pass"])

    def test_nonfinite_logit_fails(self):
        for side in (0, 1):
            for bad in (float("nan"), float("inf")):
                ref, c = trace(), trace()
                (ref, c)[side][3]["top64_logits"][0][7] = bad
                r = t.compare(ref, c, False)
                self.assertFalse(r["pass"])
                self.assertEqual(r["nonfinite"], 1)

    def test_hash_diff_reported_not_failed(self):
        c = trace()
        c[2]["hash"]["kv_rows"] = "dead"
        r = t.compare(trace(), c, False)
        self.assertTrue(r["pass"])
        self.assertEqual(r["hash_diffs"], {"kv_rows": 1})

    def test_misaligned_kind_stops_compare(self):
        c = trace()
        c[5]["kind"] = "draft"
        c[7]["out_ids"] = [1]
        r = t.compare(trace(), c, True)
        self.assertEqual(r["misaligned_at"], 5)
        self.assertFalse(r["pass"])

    def test_shorter_candidate_is_misaligned(self):
        c = trace()[:6]
        r = t.compare(trace(), c, False)
        self.assertEqual(r["misaligned_at"], 6)
        self.assertFalse(r["pass"])


class Stats(unittest.TestCase):
    def test_round_stats(self):
        tr = []
        for a in (3, 2, 4):
            tr.append({"kind": "commit", "accepted": a})
        tr.append({"kind": "verify", "u": [2] * 40})
        tr.append({"kind": "verify", "u": [4] * 40})
        tr.append({"kind": "verify"})
        tr.append({"kind": "draft", "conf": [0.05, 0.95, 1.0]})
        r = t.round_stats(tr)
        self.assertEqual(r["tokens_per_round"], 3.0)
        self.assertEqual(r["u_mean"], [3.0] * 40)
        self.assertEqual(r["conf_hist"][0], 1)
        self.assertEqual(r["conf_hist"][9], 2)

    def test_router_recall(self):
        tr = [{"kind": "verify", "rr_hit": [8] * 39, "rr_act": [10] * 39},
              {"kind": "verify", "rr_hit": [4] * 39, "rr_act": [10] * 39},
              {"kind": "commit", "accepted": 2}]
        r = t.round_stats(tr)
        self.assertAlmostEqual(r["router_recall"], 0.6)
        self.assertEqual(len(r["router_recall_per_layer"]), 39)
        for v in r["router_recall_per_layer"]:
            self.assertAlmostEqual(v, 0.6)

    def test_router_recall_absent(self):
        r = t.round_stats([{"kind": "verify", "u": [2] * 40}, {"kind": "commit", "accepted": 1}])
        self.assertIsNone(r["router_recall"])
        self.assertEqual(r["router_recall_per_layer"], [])

    def test_round_stats_nonfinite_conf(self):
        r = t.round_stats([{"kind": "draft", "conf": [float("nan"), float("inf"), float("-inf"), 0.5]}])
        self.assertEqual(r["conf_nonfinite"], 3)
        self.assertEqual(sum(r["conf_hist"]), 1)
        self.assertEqual(r["conf_hist"][5], 1)


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.p = os.path.join(self.d.name, "s.snap")

    def test_read_trace_errors_name_line(self):
        with open(os.path.join(self.d.name, "steps.jsonl"), "w") as f:
            f.write(json.dumps(step(0)) + "\n{bad\n")
        with self.assertRaisesRegex(ValueError, "line 2"):
            t.read_trace(self.d.name)
        with open(os.path.join(self.d.name, "steps.jsonl"), "w") as f:
            f.write(json.dumps(step(0)) + "\n" + json.dumps({"step": 1}) + "\n")
        with self.assertRaisesRegex(ValueError, "line 2"):
            t.read_trace(self.d.name)

    def test_snapshot_header_and_hash(self):
        snap(self.p, [("gdn_state", b"a" * 100), ("ids", b"b" * 64)])
        h = t.read_snapshot_header(self.p)
        self.assertEqual((h["kv_mode"], h["cur_pos"], h["max_seq"]), (2, 100, 4096))
        self.assertEqual(h["sections"]["gdn_state"][1], 100)
        self.assertEqual(h["sections"]["ids"][0] % 64, 0)
        self.assertEqual(t.verify_snapshot(self.p), [])
        off = h["sections"]["ids"][0]
        with open(self.p, "r+b") as f:
            f.seek(off)
            f.write(b"X")
        errs = t.verify_snapshot(self.p)
        self.assertEqual(len(errs), 1)
        self.assertIn("ids", errs[0])

    def test_snapshot_huge_section_count_is_value_error(self):
        snap(self.p, [("ids", b"b" * 64)])
        with open(self.p, "r+b") as f:
            f.seek(8 + 4 + 4 + 8 + 8)
            f.write(struct.pack("<I", 1 << 30))
        with self.assertRaisesRegex(ValueError, "section"):
            t.read_snapshot_header(self.p)

    def test_snapshot_bad_magic(self):
        snap(self.p, [("ids", b"b" * 64)], magic=b"BADMAGIC")
        with self.assertRaises(ValueError):
            t.read_snapshot_header(self.p)


if __name__ == "__main__":
    unittest.main()

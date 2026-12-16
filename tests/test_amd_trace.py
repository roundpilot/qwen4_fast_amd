import contextlib
import copy
import io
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


def cmp(ref, c, exact, **kw):
    ref, c = copy.deepcopy(ref), copy.deepcopy(c)
    for s in ref:
        s["path"] = "ref"
    for s in c:
        s["path"] = "fast"
    return t.compare(ref, c, exact, **kw)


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
        r = cmp(trace(), trace(), True)
        self.assertTrue(r["pass"])

    def test_exact_reports_first_differing_field(self):
        c = trace()
        c[3]["hash"]["gdn_state"] = "dead"
        c[6]["out_ids"] = [1]
        r = cmp(trace(), c, True)
        self.assertFalse(r["pass"])
        self.assertEqual(r["first_diff"], {"step": 3, "field": "hash.gdn_state"})

    def test_tolerance_pass_within_bounds(self):
        r = cmp(trace(), shifted(trace(), 0.004), False)
        self.assertTrue(r["pass"])
        self.assertAlmostEqual(r["worst_abs"], 0.004, places=6)

    def test_tolerance_fail_on_worst(self):
        r = cmp(trace(), shifted(trace(), 0.06, only=2), False)
        self.assertFalse(r["pass"])

    def test_tolerance_fail_on_median(self):
        r = cmp(trace(), shifted(trace(), 0.02), False)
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
        r = cmp(*self._swap(0.05), False)
        self.assertEqual(r["argmax_checked"], 7)
        self.assertTrue(r["pass"])

    def test_argmax_counted_above_margin(self):
        r = cmp(*self._swap(0.2), False)
        self.assertEqual(r["argmax_diff"], 1)
        self.assertFalse(r["pass"])

    def test_missing_ids_counted_not_compared(self):
        c = trace()
        c[1]["top64_ids"][0][63] = 999
        c[1]["top64_logits"][0][63] += 5.0
        r = cmp(trace(), c, False)
        self.assertEqual(r["missing_ids"], 2)
        self.assertTrue(r["pass"])

    def test_missing_candidate_rows_fail(self):
        c = trace()
        c[2]["top64_ids"], c[2]["top64_logits"] = [], []
        r = cmp(trace(), c, False)
        self.assertFalse(r["pass"])
        self.assertEqual(r["row_mismatch"], 1)

    def test_extra_candidate_rows_fail(self):
        c = trace()
        c[2]["top64_ids"] *= 2
        c[2]["top64_logits"] *= 2
        r = cmp(trace(), c, False)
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
                r = cmp(ref, c, False)
                self.assertFalse(r["pass"])
                self.assertGreaterEqual(r["row_mismatch"], 1)

    def test_disjoint_top64_fails_and_reports_overlap(self):
        c = trace()
        c[2]["top64_ids"] = [list(range(500, 564))]
        r = cmp(trace(), c, False)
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
        self.assertFalse(cmp(trace(), c, False)["pass"])
        swap(3)
        self.assertTrue(cmp(trace(), c, False)["pass"])

    def test_nonfinite_logit_fails(self):
        for side in (0, 1):
            for bad in (float("nan"), float("inf")):
                ref, c = trace(), trace()
                (ref, c)[side][3]["top64_logits"][0][7] = bad
                r = cmp(ref, c, False)
                self.assertFalse(r["pass"])
                self.assertEqual(r["nonfinite"], 1)

    def test_hash_diff_reported_not_failed(self):
        c = trace()
        c[2]["hash"]["kv_rows"] = "dead"
        r = cmp(trace(), c, False)
        self.assertTrue(r["pass"])
        self.assertEqual(r["hash_diffs"], {"kv_rows": 1})

    def test_misaligned_kind_stops_compare(self):
        c = trace()
        c[5]["kind"] = "draft"
        c[7]["out_ids"] = [1]
        r = cmp(trace(), c, True)
        self.assertEqual(r["misaligned_at"], 5)
        self.assertFalse(r["pass"])

    def test_shorter_candidate_is_misaligned(self):
        c = trace()[:6]
        r = cmp(trace(), c, False)
        self.assertEqual(r["misaligned_at"], 6)
        self.assertFalse(r["pass"])


class Paths(unittest.TestCase):
    def tr(self, p):
        out = trace()
        for s in out:
            if p:
                s["path"] = p
        return out

    def test_compare_refuses_same_path(self):
        r = t.compare(self.tr("fast"), self.tr("fast"), False)
        self.assertFalse(r["pass"])
        self.assertFalse(r["paths"]["ok"])

    def test_compare_allow_same_path(self):
        self.assertTrue(t.compare(self.tr("fast"), self.tr("fast"), False, allow_same_path=True)["pass"])
        self.assertTrue(t.compare(self.tr("ref"), self.tr("fast"), False)["pass"])

    def test_legacy_unlabelled_pair_passes(self):
        r = t.compare(self.tr(None), self.tr(None), False)
        self.assertTrue(r["pass"])
        self.assertEqual(r["paths"], {"ref": None, "cand": None, "ok": True, "legacy": True})
        self.assertTrue(t.compare(self.tr(None), self.tr(None), True)["pass"])

    def test_one_labelled_one_unlabelled_fails(self):
        self.assertFalse(t.compare(self.tr(None), self.tr("fast"), False)["pass"])
        self.assertFalse(t.compare(self.tr("ref"), self.tr(None), False, allow_same_path=True)["pass"])

    def test_ref_against_ref_needs_allow_same_path(self):
        self.assertFalse(t.compare(self.tr("ref"), self.tr("ref"), False)["pass"])
        self.assertTrue(t.compare(self.tr("ref"), self.tr("ref"), False, allow_same_path=True)["pass"])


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


class Tools(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def p(self, *a):
        return os.path.join(self.d.name, *a)

    def jsonl(self, name, recs):
        os.makedirs(self.p(name), exist_ok=True)
        with open(self.p(name, "steps.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return self.p(name)

    def layer_file(self, name, B, bump=None, val=1.0):
        v = [val] * (41 * B * 8192)
        for l, d in (bump or {}).items():
            for i in range(B * 8192):
                v[l * B * 8192 + i] += d
        with open(self.p(name), "wb") as f:
            f.write(struct.pack("<%df" % len(v), *v))
        return self.p(name)

    def test_layers_names_first_bad_layer(self):
        a = self.layer_file("a", 1)
        b = self.layer_file("b", 1, {5: 0.001, 17: 0.05, 20: 0.5})
        r = t.layers(a, b, 1)
        self.assertEqual(r["first_over"], 17)
        self.assertFalse(r["pass"])
        self.assertEqual(len(r["layers"]), 41)
        self.assertAlmostEqual(r["layers"][5]["max_abs"], 0.001, places=5)
        self.assertEqual(r["layers"][0]["rel_rms"], 0.0)
        self.assertTrue(t.layers(a, self.layer_file("c", 1, {5: 0.001}), 1)["pass"])

    def test_layers_rejects_size_mismatch(self):
        a = self.layer_file("a", 1)
        b = self.layer_file("b", 2)
        with self.assertRaisesRegex(ValueError, "size"):
            t.layers(a, b, 1)
        with self.assertRaisesRegex(ValueError, "size"):
            t.layers(a, a, 1 << 40)
        with self.assertRaises(ValueError):
            t.layers(a, a, 0)
        with self.assertRaises(ValueError):
            t.layers(a, self.p("none"), 1)

    def test_layers_nonfinite_fails(self):
        a = self.layer_file("a", 1)
        b = self.layer_file("b", 1, {3: float("nan")})
        self.assertEqual(t.layers(a, b, 1)["first_over"], 3)

    def snaps(self, name, secs, kv_mode=1):
        path = self.p(name)
        snap(path, secs)
        with open(path, "r+b") as f:
            f.seek(12)
            f.write(struct.pack("<I", kv_mode))
        return path

    def test_snapdiff_reports_each_section(self):
        f = lambda *v: struct.pack("<%df" % len(v), *v)
        a = self.snaps("a", [("gdn_state", f(1.0, 2.0, 4.0, 8.0)), ("ids", struct.pack("<2q", 5, 6))])
        b = self.snaps("b", [("gdn_state", f(1.0, 2.0, 4.0, 8.5)), ("ids", struct.pack("<2q", 5, 6))])
        r = t.snapdiff(a, b)
        self.assertTrue(r["pass"])
        g = r["sections"]["gdn_state"]
        self.assertAlmostEqual(g["max_rel"], 0.5 / 8.0)
        self.assertEqual(g["diff_share"], 0.25)
        self.assertFalse(g["equal"])
        self.assertTrue(r["sections"]["ids"]["equal"])
        self.assertIsNone(g["max_q"])

    def test_snapdiff_threshold_names_the_section(self):
        f = lambda *v: struct.pack("<%df" % len(v), *v)
        a = self.snaps("a", [("gdn_state", f(1.0, 2.0)), ("gdn_conv", f(1.0, 2.0))])
        b = self.snaps("b", [("gdn_state", f(1.0, 2.0)), ("gdn_conv", f(1.0, 2.5))])
        r = t.snapdiff(a, b, max_rel=0.1)
        self.assertFalse(r["pass"])
        self.assertEqual(r["failed"], ["gdn_conv"])
        self.assertTrue(t.snapdiff(a, b, max_rel=0.3)["pass"])
        self.assertTrue(t.snapdiff(a, a, max_rel=0.0)["pass"])

    def test_snapdiff_int_sections_use_max_q(self):
        a = self.snaps("a", [("kv_k", bytes([1, 2, 3, 4])), ("gdn_state", struct.pack("<f", 1.0))])
        b = self.snaps("b", [("kv_k", bytes([1, 2, 3, 7])), ("gdn_state", struct.pack("<f", 1.0))])
        r = t.snapdiff(a, b, max_rel=0.0, max_q=2)
        self.assertEqual(r["sections"]["kv_k"]["max_q"], 3)
        self.assertEqual(r["failed"], ["kv_k"])
        self.assertTrue(t.snapdiff(a, b, max_rel=0.0, max_q=3)["pass"])
        a4 = self.snaps("a4", [("kv_k", bytes([0x1F, 0x23]))], kv_mode=2)
        b4 = self.snaps("b4", [("kv_k", bytes([0x1E, 0x23]))], kv_mode=2)
        self.assertEqual(t.snapdiff(a4, b4)["sections"]["kv_k"]["max_q"], 1)
        wa = self.snaps("wa", [("kv_k", bytes([0x07]))], kv_mode=2)
        wb = self.snaps("wb", [("kv_k", bytes([0x09]))], kv_mode=2)
        self.assertEqual(t.snapdiff(wa, wb)["sections"]["kv_k"]["max_q"], 2)

    def test_snapdiff_idx_keys_codes_then_scales_per_layer(self):
        def keys(code_bump=0, scale_bump=0.0):
            out = b""
            for q in range(10):
                codes = bytearray(25 * 128)
                scales = [1.0] * 25
                if q == 3:
                    codes[7] += code_bump
                    scales[2] += scale_bump
                out += bytes(codes) + struct.pack("<25f", *scales)
            return out
        a = self.snaps("a", [("idx_keys", keys())])
        b = self.snaps("b", [("idx_keys", keys(5, 0.5))])
        r = t.snapdiff(a, b, max_rel=1.0, max_q=4)
        k = r["sections"]["idx_keys"]
        self.assertEqual((k["max_q"], k["max_rel"]), (5, 0.5 / 1.0))
        self.assertEqual(r["failed"], ["idx_keys"])
        self.assertTrue(t.snapdiff(a, b, max_rel=0.5, max_q=5)["pass"])
        short = self.snaps("s", [("idx_keys", keys()[:-4])])
        with self.assertRaisesRegex(ValueError, "idx_keys"):
            t.snapdiff(short, short)

    def test_snapdiff_rejects_mismatched_files(self):
        a = self.snaps("a", [("ids", struct.pack("<2q", 5, 6))])
        b = self.snaps("b", [("ids", struct.pack("<3q", 5, 6, 7))])
        c = self.snaps("c", [("ple_prev", struct.pack("<2q", 5, 6))])
        for o in (b, c):
            with self.assertRaises(ValueError):
                t.snapdiff(a, o)

    def tf(self, pos, w, v=0.0):
        return {"kind": "tf", "pos": pos, "window": w, "out_ids": [7], "top64_ids": [[7, 8]], "top64_logits": [[1.5 + v, 1.0]]}

    def test_invariance_names_position_and_window(self):
        a = self.jsonl("a", [self.tf(p, 1) for p in range(4)])
        b = self.jsonl("b", [self.tf(p, 4) for p in range(4)])
        c = self.jsonl("c", [self.tf(p, 8, 0.001 if p == 2 else 0.0) for p in range(4)])
        self.assertTrue(t.invariance([a, b])["pass"])
        r = t.invariance([a, b, c])
        self.assertFalse(r["pass"])
        self.assertEqual((r["first_diff"]["pos"], r["first_diff"]["window"], r["first_diff"]["dir"]), (2, 8, c))

    def test_invariance_needs_equal_positions(self):
        a = self.jsonl("a", [self.tf(p, 1) for p in range(4)])
        b = self.jsonl("b", [self.tf(p, 4) for p in range(3)])
        r = t.invariance([a, b])
        self.assertFalse(r["pass"])
        self.assertEqual(r["positions_differ"]["missing"], [3])
        with self.assertRaises(ValueError):
            t.invariance([a])
        d = self.jsonl("d", [self.tf(0, 1), self.tf(0, 1)])
        with self.assertRaisesRegex(ValueError, "two tf"):
            t.invariance([a, d])

    def sel_dir(self, name, recs, rows):
        d = self.jsonl(name, [dict(step(i, "verify"), n=n, sel_off=o) if o is not None else step(i, "verify")
                              for i, (n, o) in enumerate(recs)])
        with open(os.path.join(d, "sel.bin"), "wb") as f:
            f.write(rows)
        return d

    def block(self, fn, n=1):
        return b"".join(struct.pack("<512i", *fn(q)) for _ in range(n) for q in range(10))

    def test_sel_overlap_reads_sel_bin_and_ignores_dense(self):
        ref = self.block(lambda q: range(512))
        cand = self.block(lambda q: [i + (256 if q == 3 else 0) for i in range(512)])
        a = self.sel_dir("a", [(1, None), (1, 0)], ref)
        b = self.sel_dir("b", [(1, None), (1, 0)], cand)
        r = t.sel_overlap(a, b)
        self.assertEqual(r["records"], 1)
        self.assertEqual(r["layers"][3]["median"], 0.5)
        self.assertEqual(r["layers"][3]["min"], 0.5)
        self.assertEqual(r["layers"][0]["median"], 1.0)
        self.assertEqual(r["min"], 0.5)

    def test_sel_overlap_skips_records_before_pos0(self):
        a = self.sel_dir("a", [(1, 0), (1, 20480)], self.block(lambda q: range(512), 2))
        b = self.sel_dir("b", [(1, None), (1, 0)], self.block(lambda q: range(512)))
        with self.assertRaisesRegex(ValueError, "sparse records differ"):
            t.sel_overlap(a, b)
        r = t.sel_overlap(a, b, pos0=25)
        self.assertEqual((r["records"], r["median"]), (1, 1.0))

    def test_sel_overlap_rejects_bad_offsets(self):
        ref = self.block(lambda q: range(512))
        a = self.sel_dir("a", [(1, 0)], ref)
        b = self.sel_dir("b", [(1, 4)], ref)
        with self.assertRaisesRegex(ValueError, "past end"):
            t.sel_overlap(a, b)

    def test_argmax_catches_a_wrong_id_and_a_tie(self):
        def rec(out, ids, lg):
            return {"kind": "nospec", "step": 0, "out_ids": [out], "top64_ids": [ids], "top64_logits": [lg]}
        ok = self.jsonl("ok", [rec(9, [5, 9, 7], [1.0, 3.0, 2.0]), {"kind": "draft", "step": 1}, rec(4, [8, 4], [2.0, 2.0])])
        r = t.argmax(ok)
        self.assertTrue(r["pass"])
        self.assertEqual(r["checked"], 2)
        wrong = self.jsonl("w", [rec(7, [5, 9, 7], [1.0, 3.0, 2.0])])
        self.assertFalse(t.argmax(wrong)["pass"])
        tie = self.jsonl("t", [rec(8, [8, 4], [2.0, 2.0])])
        r = t.argmax(tie)
        self.assertFalse(r["pass"])
        self.assertEqual(r["bad"][0]["expected"], 4)
        short = self.jsonl("s", [dict(rec(9, [5, 9], [1.0, 3.0]), out_ids=[])])
        self.assertFalse(t.argmax(short)["pass"])

    def test_draft_margin_rule(self):
        def rec(i, ids, vals, tree=(-1, 0, 0, 1, 1, 2, 2, 3)):
            return dict(step(i, "draft"), df_top16_i=[ids], df_top16_v=[vals], tree=list(tree))
        ref = self.jsonl("r", [rec(0, [5, 6, 7], [3.0, 1.0, 0.5]), rec(1, [5, 6, 7], [3.0, 2.95, 0.5])])
        same = self.jsonl("s", [rec(0, [5, 6, 7], [3.02, 1.0, 0.5]), rec(1, [6, 5, 7], [2.95, 3.0, 0.5])])
        r = t.draft(ref, same)
        self.assertEqual((r["top_checked"], r["top_diff"]), (1, 0))
        self.assertAlmostEqual(r["worst_abs"], 0.02, places=5)
        self.assertTrue(r["pass"])
        self.assertEqual(r["tree_equal_share"], 1.0)
        bad = self.jsonl("b", [rec(0, [6, 5, 7], [3.0, 1.0, 0.5], tree=(-1,) + (0,) * 7), rec(1, [5, 6, 7], [3.0, 2.95, 0.5])])
        r = t.draft(ref, bad)
        self.assertEqual(r["top_diff"], 1)
        self.assertFalse(r["pass"])
        self.assertEqual(r["tree_equal_share"], 0.5)
        self.assertFalse(t.draft(ref, same, max_abs=0.01)["pass"])
        self.assertFalse(t.draft(ref, bad, min_tree=0.9)["pass"])
        nofields = self.jsonl("n", [step(0, "draft")])
        with self.assertRaises(ValueError):
            t.draft(nofields, nofields)

    def test_cli_exit_codes(self):
        a = self.layer_file("a", 1)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(t.main(["layers", a, a, "1"]), 0)
            self.assertEqual(t.main(["layers", a, a, "2"]), 2)


if __name__ == "__main__":
    unittest.main()

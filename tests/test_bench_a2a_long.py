import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_a2a_strata as bench  # noqa: E402


class FakeResp:
    def __init__(self, prompt_tokens=125000):
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": 3}
        chunks = [
            {"choices": [{"delta": {"content": "hi"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage},
        ]
        self.lines = [b"data: " + json.dumps(c).encode() + b"\n" for c in chunks] + [b"data: [DONE]\n"]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.lines)


def run_main(argv, urlopen):
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "r.json"
        full = ["bench", "--url", "http://x", "--label", "t", "--model", "m", "--warmup", "0", "--out", str(out)] + argv
        with patch.object(sys, "argv", full), \
                patch.object(bench.urllib.request, "urlopen", urlopen), \
                patch.object(bench, "query_gpu_mem_mib", return_value=0):
            bench.main()
        return json.loads(out.read_text(encoding="utf-8"))


class LongSuite(unittest.TestCase):
    def test_long_prompts_ids_and_categories(self):
        ps = bench.build_long_prompts(["128k", "246k"])
        self.assertEqual([p["id"] for p in ps], ["code_128k", "prose_128k", "code_246k", "prose_246k"])
        self.assertEqual({p["category"] for p in ps}, {"long_128k", "long_246k"})
        self.assertTrue(all(p["max_tokens"] == 1024 for p in ps))

    def test_long_prompts_deterministic(self):
        self.assertEqual(bench.build_long_prompts(["128k"]), bench.build_long_prompts(["128k"]))

    def test_code_and_prose_share_the_codebase(self):
        code, prose = bench.build_long_prompts(["128k"])
        ctx = bench._build_codebase_context(bench.LONG_MODULES["128k"])
        self.assertTrue(code["prompt"].startswith(ctx))
        self.assertTrue(prose["prompt"].startswith(ctx))
        self.assertNotEqual(code["prompt"], prose["prompt"])

    def test_unknown_size_rejected(self):
        with self.assertRaisesRegex(ValueError, "64k"):
            bench.build_long_prompts(["64k"])

    def test_timeout_argument_reaches_request(self):
        seen = []

        def uo(req, timeout=None):
            seen.append(timeout)
            return FakeResp()

        run_main(["--categories", "json", "--timeout-s", "1800"], uo)
        self.assertTrue(seen and all(t == 1800.0 for t in seen))

    def test_timeout_row_marks_incomplete(self):
        calls = []

        def uo(req, timeout=None):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("timed out")
            return FakeResp()

        out = run_main(["--categories", "json"], uo)
        self.assertEqual(len(out["results"]), 2)
        self.assertIn("error", out["results"][0])
        self.assertNotIn("error", out["results"][1])
        self.assertTrue(out["incomplete"])

    def test_summary_skips_error_rows(self):
        good = {"id": "a", "category": "c", "prompt_tokens": 10, "completion_tokens": 5,
                "gen_s": 1.0, "total_s": 2.0, "ttft_s": 0.5, "decode_tps": 4.0}
        bad = {"id": "b", "category": "c", "error": "boom"}
        s = bench.summarize_results([good, bad])
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["overall"]["n"], 1)
        s = bench.summarize_results([bad, {"id": "d", "category": "e", "error": "x"}])
        self.assertEqual(s["errors"], 2)
        self.assertIsNone(s["overall"])
        self.assertIsNone(s["categories"]["c"])

    def test_band_check(self):
        for ptok, ok in ((125000, True), (90000, False)):
            out = run_main(["--long-context", "128k", "--only-long"], lambda r, timeout=None, p=ptok: FakeResp(p))
            self.assertTrue(all(r["band_ok"] is ok for r in out["results"]))

    def test_long_gen_prompt(self):
        out = run_main(["--only-long", "--long-context", "246k", "--long-gen-tokens", "48000"], lambda r, timeout=None: FakeResp(240000))
        row = out["results"][-1]
        self.assertEqual((row["id"], row["category"], row["max_tokens"]), ("longgen_246k", "long_gen_246k", 48000))

    def test_default_run_unchanged(self):
        seen = []

        def uo(req, timeout=None):
            seen.append(timeout)
            return FakeResp()

        out = run_main([], uo)
        self.assertEqual([r["id"] for r in out["results"]], [p["id"] for p in bench.build_16_prompts()])
        self.assertEqual(len(out["results"]), 16)
        self.assertTrue(all(t == 300.0 for t in seen))
        self.assertNotIn("incomplete", out)


if __name__ == "__main__":
    unittest.main()

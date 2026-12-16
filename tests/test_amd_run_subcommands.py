import json
import os
import socket
import struct
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from tests.test_amd_gguf_inspect import make_gguf
from tests.test_amd_run import make_exe
from tests.test_amd_tree_oracle import prompt_recs, write
from tools.amd import offline as O
from tools.amd import run as R

SAME_FILE = R.SAME

HEAD = """\
import json, os, sys
argv = sys.argv[1:]
def arg(k, d=None):
    return argv[argv.index(k) + 1] if k in argv else d
"""

SERVER = """\
import http.server
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
with open(ORDER, "a") as f:
    f.write(TAG + "\\n")
http.server.HTTPServer(("127.0.0.1", PORT), H).serve_forever()
"""

BENCH = """\
label = arg("--label")
eng = "strata" if label.startswith("strata") else "qwen4"
if "--long-gen-tokens" in argv:
    ids = [("longgen_246k", "long_gen_246k")]
elif "--only-long" in argv:
    ids = [(k + "_" + s, "long_" + s) for s in arg("--long-context").split(",") for k in ("code", "prose")]
else:
    ids = [(c + "_" + str(i), c) for c in ("prose", "code", "json", "edit", "long_8k", "long_16k") for i in (1, 2)]
rows = []
for pid, cat in ids:
    dec = DEC[eng] * (DEC_246K_SCALE if "246k" in pid else 1.0)
    pf = PF[eng]
    row = {"id": pid, "category": cat, "prompt_tokens": 1000, "completion_tokens": 101, "gen_s": 100 / dec,
           "ttft_s": 1000 / pf, "decode_tps": dec, "prefill_tps": pf, "gpu_mem_mib": 20000}
    if cat.startswith("long_") and pid[-1] == "k":
        row["band_ok"] = True
    if label == ERR_LABEL and pid == "prose_1":
        row = {"id": pid, "category": cat, "error": "TimeoutError: timed out"}
    rows.append(row)
out = {"label": label, "results": rows}
if any("error" in r for r in rows):
    out["incomplete"] = True
with open(arg("--out"), "w") as f:
    json.dump(out, f)
"""


ORIG_TOKENIZE = R._tokenize

FAKE_EVAL_ACCURACY = """\
class T:
    def encode(self, text, add_special_tokens=False):
        return [len(w) for w in text.split()]
def load_tokenizer(path):
    return T()
def format_chat(tok, msg):
    return "user " + msg
def get_stop_ids(tok):
    return [7]
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        self.root = os.path.join(self.d, "bench")
        for p in (mock.patch.object(R, "collect_env", return_value={}),
                  mock.patch.object(R, "BENCH_DIR", self.root),
                  mock.patch.object(R, "_ps_json", return_value=None),
                  mock.patch.object(R, "query_gpu_mem_mib", return_value=1000),
                  mock.patch.object(R, "_tokenize", self.fake_tokenize),
                  mock.patch.dict(R.TOOLS)):
            p.start()
            self.addCleanup(p.stop)
        self.cfg = {"python": sys.executable, "tokenizer_dir": self.d}
        for k in ("trunk_gguf", "ple_gguf", "dflash", "mixed_trunk_gguf", "gguf_check_exe", "llama_quantize_exe"):
            self.cfg[k] = os.path.join(self.d, k + ".bin")
            open(self.cfg[k], "wb").close()

    def double(self, name, body, **consts):
        path = os.path.join(self.d, name + ".py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(HEAD + "".join(f"{k} = {v!r}\n" for k, v in consts.items()) + textwrap.dedent(body))
        return path

    @staticmethod
    def fake_tokenize(run, cfg, name, texts):
        path = os.path.join(run.dir, name + ".ids")
        with open(path, "w") as f:
            f.writelines("1,2,3\n" for _ in texts)
        return path, [0]

    def run_cmd(self, *argv, **cfg):
        path = os.path.join(self.d, "home.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**self.cfg, **cfg}, f)
        before = set(os.listdir(self.root)) if os.path.isdir(self.root) else set()
        with mock.patch("sys.stderr"):
            rc = R.main(list(argv) + ["--config", path])
        (name,) = set(os.listdir(self.root)) - before
        run_dir = os.path.join(self.root, name)
        with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
            return rc, json.load(f), run_dir


class Tokenize(Base):
    def test_tokenize_writes_ids_file(self):
        repo = os.path.join(self.d, "repo")
        os.makedirs(os.path.join(repo, "tools"))
        with open(os.path.join(repo, "tools", "eval_accuracy.py"), "w") as f:
            f.write(FAKE_EVAL_ACCURACY)
        with mock.patch.object(R, "REPO", repo), R.Run("t", {}, root=self.root) as run:
            path, stops = ORIG_TOKENIZE(run, self.cfg, "tok", ["a bb", "ccc"])
        with open(path) as f:
            self.assertEqual(f.read(), "4,1,2\n4,3\n")
        self.assertEqual(stops, [7])


RC_SELFTEST = """\
if "--list" in argv:
    print("r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12")
    sys.exit(0)
print(json.dumps({"check": "R0", "pass": True, "metrics": {}, "note": ""}))
sys.exit(RC)
"""


class Risk(Base):
    SELFTEST = """\
    checks = arg("--check").split(",")
    for c in checks:
        if c == "r0" and NO_R0:
            continue
        line = {"check": c.upper(), "pass": R0_PASS if c == "r0" else True,
                "metrics": {"longest_kernel_ms": LONGEST.get(c, 1.0)}, "note": ""}
        if c == "r1b":
            line["check"] = "R1b"
            line["metrics"].update(minutes=int(arg("--minutes")), aborts=R1B_ABORTS)
            line["pass"] = R1B_ABORTS == 0
        print(json.dumps(line))
    for c in checks:
        if c in TEARDOWN:
            sys.exit(TEARDOWN[c])
    sys.exit(0 if all(c != "r1b" or R1B_ABORTS == 0 for c in checks) else 1)
    """

    def selftest(self, no_r0=False, aborts=0, r0_pass=True, teardown=None):
        return self.double("selftest", self.SELFTEST, NO_R0=no_r0, R1B_ABORTS=aborts, R0_PASS=r0_pass,
                           TEARDOWN=teardown or {},
                           LONGEST={"r5": 12.5, "r1b": 40.0, "r11": 0.4})

    def test_risk_passes_and_records_metrics(self):
        rc, s, _ = self.run_cmd("risk", "--quick", selftest_exe=self.selftest())
        self.assertEqual((rc, s["status"]), (0, "ok"))
        res = s["results"]
        self.assertEqual(sorted(res["checks"]), ["r0", "r1", "r11", "r1b", "r2", "r3a", "r3b", "r4", "r5"])
        self.assertEqual(res["checks"]["r1b"]["metrics"]["minutes"], 2)
        self.assertEqual(res["checks"]["r5"]["source"], "selftest.log")
        self.assertEqual(res["longest_kernel_ms"], {"value": 40.0, "check": "r1b", "source": "selftest_r1b.log"})

    def test_risk_fails_on_r1b_abort(self):
        rc, s, _ = self.run_cmd("risk", "--quick", selftest_exe=self.selftest(aborts=1))
        self.assertEqual((rc, s["status"]), (1, "failed"))
        self.assertEqual(s["results"]["checks"]["r1b"]["metrics"]["aborts"], 1)

    def test_risk_fails_without_r0(self):
        rc, s, _ = self.run_cmd("risk", "--quick", selftest_exe=self.selftest(no_r0=True))
        self.assertEqual((rc, s["status"]), (1, "failed"))
        self.assertNotIn("r0", s["results"]["checks"])
        self.assertEqual(s["failed_step"], "r0")
        self.assertEqual([x["name"] for x in s["steps"]], ["selftest"])

    def test_risk_unexpected_selftest_exit_code_fails_step(self):
        for code in (2, 3, 139):
            st = self.double("selftest_rc", RC_SELFTEST, RC=code)
            rc, s, _ = self.run_cmd("risk", "--quick", selftest_exe=st)
            self.assertEqual((rc, s["failed_step"]), (1, "selftest"))
            self.assertIn(f"rc {code}", s["error"])

    def test_risk_teardown_exit_with_all_checks_passing_fails_step(self):
        for key, code, step in (("r0", 1, "selftest"), ("r1b", 1, "selftest_r1b"), ("r1b", 2, "selftest_r1b")):
            st = self.selftest(teardown={key: code})
            rc, s, _ = self.run_cmd("risk", "--quick", selftest_exe=st)
            self.assertEqual((rc, s["failed_step"]), (1, step), (key, code))
            self.assertIn(f"rc {code}", s["error"])

    def test_risk_fails_when_r0_does_not_pass(self):
        rc, s, _ = self.run_cmd("risk", "--quick", selftest_exe=self.selftest(r0_pass=False))
        self.assertEqual((rc, s["failed_step"]), (1, "r0"))
        self.assertNotIn("selftest_r1b", [x["name"] for x in s["steps"]])


ENGINE = """\
if "--caps" in argv:
    print("AMD_CAPS " + " ".join(CAPS))
    sys.exit(0)
print("ARGV " + json.dumps(argv))
trace, mode = arg("--trace"), arg("--mode")
if trace:
    os.makedirs(trace, exist_ok=True)
    out = 7 if MISMATCH and os.path.basename(trace) == "d2" else 5
    steps = [{"step": 0, "kind": "nospec", "pos": 3, "n": 1, "in_ids": [1], "out_ids": [out],
              "top64_ids": [[out, 9]], "top64_logits": [[2.0, 1.0]], "hash": {"kv_rows": "ab"}}]
    if mode == "hybrid":
        steps = [{"step": 0, "kind": "draft", "pos": 3, "n": 2, "in_ids": [1], "conf": [0.95, 0.15], "hash": {}},
                 {"step": 1, "kind": "verify", "pos": 3, "n": 2, "in_ids": [1, 5], "u": list(range(40)), "hash": {}},
                 {"step": 2, "kind": "commit", "pos": 3, "n": 2, "in_ids": [1, 5], "accepted": 2, "hash": {}}]
    with open(os.path.join(trace, "steps.jsonl"), "w") as f:
        f.writelines(json.dumps(s) + "\\n" for s in steps)
if arg("--dump-expert-profile"):
    open(arg("--dump-expert-profile"), "wb").close()
if arg("--dump-logits"):
    open(arg("--dump-logits"), "wb").close()
n = sum(1 for l in open(arg("--ids-file")) if l.strip()) if arg("--ids-file") else 1
for i in range(n):
    print("=== PROMPT_IDX %d (3 tokens) ===" % i)
    if mode in ("nospec", "both", "hybrid-both"):
        print("[NOSPEC]  4 tokens | 50.0 tok/s | prefill=900.0 tok/s (ttft=0.003s) | first 16 ids: 5 5 5 5")
        print("ALL_NOSPEC_IDS:5,5,5,5")
    if mode in ("hybrid", "both", "hybrid-both"):
        acc = ACCEPT[i] if ACCEPT else 2.0
        print("[HYBRID] 4 tokens | 90.0 tok/s | avg_accept=%.3f | prefill=900.0 tok/s (ttft=0.003s) | first 16 ids: 5" % acc)
        print("ALL_DFLASH2_IDS:5,5,5,5")
    if mode in ("both", "hybrid-both") and i < PARITY_LINES.get(mode, n):
        print("[PARITY]  4/4 exact match (%s)" % ("DIFF" if mode == DIFF_MODE else "0-DIFF PASS"))
if mode == CRASH_MODE:
    sys.exit(3)
"""

LONGCTX = """\
print("ARGV " + json.dumps(argv))
lengths = arg("--lengths").split(",")
mode = arg("--mode", "both")
for i, L in enumerate(lengths):
    print("--- [%d/%d] Context = %s tokens (needle=1) ---" % (i + 1, len(lengths), L))
    print("  [NOSPEC]  256 tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=1.0s) | first 16 ids: 1" % (60 - 10 * i, 3000 - 500 * i))
    for ms in ((100.0,), (240.0,), (200.0, 230.5))[i]:
        print("[pf-chunk] n=2048 ms=%.1f" % ms)
    if mode in ("both", "hybrid-both"):
        print("[PARITY]  256/256 exact match (0-DIFF PASS)")
print("Needle: %d/%d" % (len(lengths), len(lengths)))
"""


class EngineBase(Base):
    def engine(self, mismatch=False, accept=None, parity_lines=None, diff_mode=None, crash_mode="-", caps=("fast",)):
        return self.double("engine", ENGINE, MISMATCH=mismatch, ACCEPT=accept, PARITY_LINES=parity_lines or {},
                           DIFF_MODE=diff_mode, CRASH_MODE=crash_mode, CAPS=list(caps))

    def setUp(self):
        super().setUp()
        R.TOOLS["eval_longctx"] = self.double("longctx", LONGCTX)


class RefSmoke(EngineBase):
    def test_ref_smoke_determinism_mismatch_fails(self):
        rc, s, _ = self.run_cmd("ref-smoke", engine_exe=self.engine(mismatch=True))
        self.assertEqual((rc, s["status"]), (1, "failed"))
        self.assertFalse(s["results"]["determinism"]["pass"])

    def test_ref_smoke_records_u_and_rates(self):
        rc, s, d = self.run_cmd("ref-smoke", engine_exe=self.engine())
        self.assertEqual((rc, s["status"]), (0, "ok"))
        res = s["results"]
        self.assertTrue(res["determinism"]["pass"])
        self.assertTrue(res["trace_neutral"]["pass"])
        self.assertEqual(res["u_mean"]["value"], [float(x) for x in range(40)])
        self.assertEqual(res["u_mean"]["source"], "d3/steps.jsonl")
        self.assertEqual(res["conf_hist"]["value"][9], 1)
        self.assertEqual(res["reference_rates"]["246k"], {"decode_tok_s": 40.0, "prefill_tok_s": 2000.0,
                                                          "source": "shape.log", "label": "reference, shape only"})
        self.assertEqual(res["longest_kernel_ms"], {"value": 230.5, "source": "shape.log"})
        self.assertTrue(os.path.isfile(os.path.join(d, "heretic_v3.q4ep")))


    def shape_fails(self, body):
        R.TOOLS["eval_longctx"] = self.double("longctx_bad", body)
        rc, s, _ = self.run_cmd("ref-smoke", engine_exe=self.engine())
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "shape"))

    def test_ref_smoke_shape_crash_fails(self):
        self.shape_fails(LONGCTX + "sys.exit(3)\n")

    def test_ref_smoke_shape_missing_rate_fails(self):
        self.shape_fails(LONGCTX.replace("[NOSPEC]", "[OTHER]"))


class R9(EngineBase):
    def r9(self, chat, code):
        rc, s, _ = self.run_cmd("r9", engine_exe=self.engine(accept=[chat] * 4 + [code] * 4 + [4.0]))
        self.assertEqual((rc, s["status"]), (0, "ok"))
        return s["results"]

    def test_r9_trigger_none(self):
        res = self.r9(2.5, 3.4)
        self.assertEqual(res["trigger"], "none")
        self.assertEqual(res["avg_accept"]["chat"], {"value": 2.5, "source": "r9.log"})
        self.assertEqual(res["avg_accept"]["code_128k"]["value"], 4.0)

    def test_r9_trigger_mtp_phase2(self):
        self.assertEqual(self.r9(2.0, 3.4)["trigger"], "mtp_phase2")

    def test_r9_trigger_mtp_primary(self):
        self.assertEqual(self.r9(1.7, 3.4)["trigger"], "mtp_primary")


class GateA(EngineBase):
    def test_gate_a_all_parity_pass(self):
        rc, s, _ = self.run_cmd("gate-a", engine_exe=self.engine())
        self.assertEqual((rc, s["status"]), (0, "ok"))
        par = s["results"]["parity"]
        self.assertEqual(sorted(par), ["long_both", "long_hybrid_both", "short_both", "short_hybrid_both"])
        self.assertEqual(par["short_both"]["expected"], 3)
        self.assertEqual(len(par["long_both"]["lines"]), 3)

    def test_gate_a_one_diff_fails(self):
        rc, s, _ = self.run_cmd("gate-a", engine_exe=self.engine(diff_mode="both"))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "short_both"))

    def test_gate_a_engine_crash_after_parity_fails(self):
        rc, s, _ = self.run_cmd("gate-a", engine_exe=self.engine(crash_mode="both"))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "short_both"))

    def test_gate_a_missing_parity_line_fails(self):
        rc, s, _ = self.run_cmd("gate-a", engine_exe=self.engine(parity_lines={"hybrid-both": 2}))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "short_hybrid_both"))
        self.assertEqual(len(s["results"]["parity"]["short_hybrid_both"]["lines"]), 2)


ACC = """\
print("ARGV " + json.dumps(argv))
kv = "int4" if "int4" in argv else "int8"
track = "mixed" if any("mixed" in a for a in argv) else "base"
he, gsm = COUNTS[track][kv]
print("  => CUSTOM: pass@1 = %d/164 | exact_vs_ref = 164/164 | avg_tps = 1.0 tok/s" % he)
print("  => CUSTOM: accuracy = %d/200 | exact_vs_ref = 200/200 | avg_tps = 1.0 tok/s" % gsm)
"""

KLD = """\
rec = {"label": "mixed", "mean_kld": 0.02, "top1_match_pct": TOP1}
with open(arg("--out"), "w") as f:
    json.dump({"tracks": {"assistant_chat": {"quants": [rec]}, "wikitext2_raw": {"quants": []}}}, f)
"""


class GateB(EngineBase):
    def gate_b(self, counts, *argv, top1=97.1):
        R.TOOLS["eval_accuracy"] = self.double("acc", ACC, COUNTS=counts)
        R.TOOLS["eval_kld"] = self.double("kld", KLD, TOP1=top1)
        return self.run_cmd("gate-b", *argv, engine_exe=self.engine())

    def test_gate_b_int4_within_two(self):
        rc, s, _ = self.gate_b({"base": {"int8": (150, 180), "int4": (148, 180)}})
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertEqual(s["results"]["solved"]["int4"]["humaneval"], {"solved": 148, "total": 164, "source": "acc_int4.log"})
        rc, s, _ = self.gate_b({"base": {"int8": (150, 180), "int4": (147, 180)}})
        self.assertEqual((rc, s["status"]), (1, "failed"))
        self.assertFalse(s["results"]["int4_vs_int8"]["humaneval"]["pass"])

    def mixed(self, fewer, top1=97.1):
        base = {"int8": (150, 180), "int4": (150, 180)}
        _, _, bdir = self.gate_b({"base": base})
        mixed = {"int8": (150 - fewer, 180), "int4": (150 - fewer, 180)}
        return self.gate_b({"base": base, "mixed": mixed}, "--track", "mixed", "--baseline", bdir, top1=top1)

    def test_gate_b_failed_agreement_fails_run(self):
        rc, s, _ = self.mixed(0, top1=90.0)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "agreement"))
        self.assertFalse(s["results"]["agreement"]["pass"])
        self.assertEqual(s["results"]["agreement_status"], "proposal")

    def test_gate_b_mixed_four_of_364(self):
        rc, s, _ = self.mixed(4)
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertEqual(s["results"]["lighter_vs_baseline"]["int4"]["fewer"], 4)
        rc, s, _ = self.mixed(5)
        self.assertEqual((rc, s["status"]), (1, "failed"))

    def test_gate_b_agreement_marked_proposal(self):
        rc, s, d = self.mixed(0)
        res = s["results"]
        self.assertEqual(res["agreement_status"], "proposal")
        self.assertEqual(res["agreement"]["top1_match_pct"], 97.1)
        self.assertEqual(res["agreement"]["source"], "kld.json")
        self.assertTrue(res["agreement"]["pass"])
        self.assertTrue(os.path.isfile(os.path.join(d, "logits_mixed.q4lg")))

    def test_gate_b_missing_baseline_stops_before_run(self):
        os.makedirs(self.root)
        path = os.path.join(self.d, "home.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**self.cfg, "engine_exe": self.engine()}, f)
        with mock.patch("sys.stderr"):
            rc = R.main(["gate-b", "--config", path, "--track", "mixed", "--baseline", os.path.join(self.d, "nope")])
        self.assertEqual(rc, 2)
        self.assertEqual(os.listdir(self.root), [])


SERVE = """\
PORT = int(arg("--port"))
with open(CMDS, "a") as f:
    f.write(arg("--engine-cmd") + (" NOGUARD" if "--no-thinking-loop-guard" in argv else "") + "\\n")
""" + SERVER


STDV1 = """\
with open(arg("--out"), "w") as f:
    json.dump({"performance": {"x": 1}, "sanity": {"y": 2}}, f)
"""

LLAMA = """\
import http.server
PORT = int(arg("--port"))
COUNT = [0]
class H(http.server.BaseHTTPRequestHandler):
    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self._send({})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self._send({"tokens": TOKENS[COUNT[0] % len(TOKENS)]})
        COUNT[0] += 1
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", PORT), H).serve_forever()
"""


class H2H(Base):
    LIGHT = "mixed 3-bit, 16 layers"

    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.runs = tempfile.TemporaryDirectory(), {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def h2h(self, s_dec=200.0, scale_246k=0.9, err_label="", track=SAME_FILE, corpus=False, strata_only=False,
            llama=None):
        # one run per scenario, shared by the tests that read it
        key = (s_dec, scale_246k, err_label, track, corpus, strata_only, repr(llama))
        if key not in self.runs:
            self.d = os.path.join(self.tmp.name, str(len(self.runs)))
            self.root = os.path.join(self.d, "bench")
            os.makedirs(self.d)
            sp, qp = free_port(), free_port()
            order, cmds = os.path.join(self.d, "order.txt"), os.path.join(self.d, "cmds.txt")
            launch = self.double("strata_launch", SERVER, ORDER=order, TAG="S", PORT=sp)
            R.TOOLS["serve"] = self.double("serve", SERVE, ORDER=order, TAG="Q", CMDS=cmds)
            R.TOOLS["bench_a2a_strata"] = self.double("bench", BENCH, DEC={"strata": s_dec, "qwen4": 400.0},
                                                      PF={"strata": 2200.0, "qwen4": 5000.0},
                                                      DEC_246K_SCALE=scale_246k, ERR_LABEL=err_label)
            R.TOOLS["bench_standard_v1_a2a"] = self.double("stdv1", STDV1)
            extra, cfg = [], {}
            if corpus:
                cfg["standard_v1_corpus"] = os.path.join(self.d, "corpus")
                os.makedirs(cfg["standard_v1_corpus"])
                open(os.path.join(cfg["standard_v1_corpus"], "MANIFEST.sha256"), "w").close()
            if strata_only:
                extra.append("--strata-only")
            if llama is not None:
                extra.append("--sanity-llama")
                cfg["llama_server_exe"] = self.double("llama", LLAMA, TOKENS=llama)
            engine = self.double("engine", ENGINE, MISMATCH=False, ACCEPT=None, PARITY_LINES={}, DIFF_MODE=None, CRASH_MODE="-") \
                if llama is not None else self.double("engine", "")
            with mock.patch.object(R, "BENCH_DIR", self.root), mock.patch.object(R, "POLL_S", 0.05):
                rc, s, d = self.run_cmd("h2h", "--track", track, *extra, engine_exe=engine,
                                        strata_launch_script=launch, strata_url=f"http://127.0.0.1:{sp}",
                                        qwen4_url=f"http://127.0.0.1:{qp}", **cfg)
            read = lambda path: open(path).read() if os.path.exists(path) else ""
            self.runs[key] = (rc, s, d, read(order).split(), read(cmds).splitlines(), launch)
        return self.runs[key]

    def test_h2h_alternates_engines(self):
        rc, s, _, order, _, _ = self.h2h()
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertEqual(order[:8], ["S", "Q"] * 4)
        self.assertEqual(s["results"]["start_order"], ["strata", "qwen4"] * 6)

    def test_h2h_no_multiple_when_strata_row_errors(self):
        rc, s, *_ = self.h2h(err_label="strata_greedy_2")
        self.assertEqual(rc, 0)
        fig = s["results"]["judged"]["chat_decode"]["short"]
        self.assertFalse(fig["strata"]["complete"])
        self.assertIsNone(fig["multiple"]["qwen4"])
        self.assertIsNotNone(s["results"]["judged"]["coding_decode"]["short"]["multiple"]["qwen4"])
        self.assertIsNone(s["results"]["claim"]["qwen4"])

    def test_h2h_strata_out_of_range_flagged(self):
        rc, s, *_ = self.h2h(s_dec=150.0, track=self.LIGHT)
        self.assertFalse(s["results"]["strata_in_range"]["pass"])
        self.assertIn("chat_decode.short", s["results"]["strata_in_range"]["out_of_range"])
        self.assertEqual(s["results"]["claim"], {"qwen4": None, "qwen4_same": None})

    def test_h2h_lighter_track_runs_same_file_beside(self):
        rc, s, _, _, cmds, _ = self.h2h(s_dec=150.0, track=self.LIGHT)
        self.assertEqual(s["results"]["start_order"][:3], ["strata", "qwen4", "qwen4_same"])
        fig = s["results"]["judged"]["chat_decode"]["short"]
        self.assertEqual((fig["qwen4"]["track"], fig["qwen4_same"]["track"]), (self.LIGHT, SAME_FILE))
        self.assertEqual(len(cmds), 11)  # serve starts only: Q and C alternate, C skips the long generation
        self.assertTrue(all("mixed_trunk_gguf.bin" in c and "524288" in c for c in cmds[0::2]))
        self.assertTrue(all("mixed_trunk" not in c and "262144" in c for c in cmds[1::2]))
        self.assertEqual([c.endswith("NOGUARD") for c in cmds].count(True), 1)
        self.assertTrue(cmds[-1].endswith("NOGUARD"))
        self.assertIsNone(s["results"]["judged"]["coding_decode"]["246k_long_gen"]["multiple"]["qwen4_same"])

    def test_h2h_copies_launch_script(self):
        rc, s, d, _, _, launch = self.h2h()
        with open(os.path.join(d, "strata_launch.py"), encoding="utf-8") as a, open(launch, encoding="utf-8") as b:
            self.assertEqual(a.read(), b.read())

    def test_h2h_bands_not_blended(self):
        rc, s, *_ = self.h2h()
        j = s["results"]["judged"]
        self.assertEqual(j["chat_decode"]["short"]["qwen4"]["median"], 400.0)
        self.assertEqual(j["chat_decode"]["246k"]["qwen4"]["median"], 360.0)
        self.assertEqual(j["chat_decode"]["short"]["qwen4"]["track"], "same file")
        self.assertEqual(j["prefill"]["246k"]["strata"]["median"], 2200.0)
        self.assertEqual(j["chat_decode"]["246k"]["multiple"]["qwen4"], 2.0)
        self.assertEqual(s["results"]["claim"]["qwen4"], "decode 2.00x, track same file")

    def test_h2h_strata_only_runs_one_engine(self):
        rc, s, _, order, cmds, _ = self.h2h(strata_only=True)
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertEqual(list(s["results"]["engines"]), ["strata"])
        self.assertEqual(set(s["results"]["start_order"]), {"strata"})
        self.assertEqual((set(order), cmds), ({"S"}, []))
        self.assertEqual(s["results"]["claim"], {})

    def test_h2h_standard_v1_with_corpus(self):
        rc, s, d, *_ = self.h2h(strata_only=True, corpus=True)
        self.assertEqual(rc, 0)
        sv = s["results"]["engines"]["strata"]["standard_v1"]
        self.assertEqual(sv, {"performance": {"x": 1}, "sanity": {"y": 2}, "source": "strata_standard_v1.json"})
        self.assertIn("strata_standard_v1", [x["name"] for x in s["steps"]])

    def test_h2h_standard_v1_skipped_without_corpus(self):
        rc, s, *_ = self.h2h(strata_only=True)
        self.assertEqual(s["results"]["engines"]["strata"]["standard_v1"], "skipped: no corpus")
        self.assertNotIn("strata_standard_v1", [x["name"] for x in s["steps"]])

    def test_h2h_sanity_llama_reports_divergence_and_length_mismatch(self):
        tokens = [[5, 5, 5, 5], [5, 5, 9, 5], [5, 5, 5, 5, 6], []]
        rc, s, *_ = self.h2h(strata_only=True, llama=tokens)
        self.assertEqual((rc, s["status"]), (0, "ok"))
        got = s["results"]["sanity_llama"]
        self.assertEqual(got["label"], "sanity only")
        rows = got["prompts"][:4]
        self.assertEqual([r["first_divergence"] for r in rows], [None, 2, 4, 0])
        self.assertEqual([(r["n_reference"], r["n_llama"]) for r in rows], [(4, 4), (4, 4), (4, 5), (4, 0)])


class MixedPlan(Base):
    def files(self, dst_type=18):
        def exps(t, nb):
            return [(f"blk.1.ffn_{k}_exps.weight", t, [256, 2], nb) for k in ("gate", "up", "down")]
        paths = {n: os.path.join(self.d, n + ".gguf") for n in ("src", "dst", "ple")}
        make_gguf(paths["src"], exps(23, 272))
        make_gguf(paths["dst"], exps(dst_type, 196 if dst_type == 18 else 272))
        make_gguf(paths["ple"], [("per_layer_token_embd.weight", 20, [128, 4], 72 * 4)])
        lay = os.path.join(self.d, "layers.json")
        with open(lay, "w") as f:
            json.dump([1], f)
        return paths, lay

    def plan(self, share):
        paths, _ = self.files()
        prof = os.path.join(self.d, "p.q4ep")
        with open(prof, "wb") as f:
            f.write(struct.pack("<I", 0x50453451) + struct.pack("<10240I", *range(10240)))
        return self.run_cmd("mixed-plan", "--profile", prof, "--share", share, trunk_gguf=paths["src"])

    def test_plan_records_layers_and_one_line_command(self):
        with mock.patch("sys.stdout"):
            rc, s, _ = self.plan("0.25")
        self.assertEqual((rc, s["status"]), (0, "ok"))
        res = s["results"]
        self.assertEqual(len(res["layers"]["value"]), 10)
        cmd = res["quantize_command"]["value"]
        self.assertNotIn("\n", cmd)
        self.assertIn("--tensor-type", cmd)
        self.assertEqual(res["quantize_argv"][-1], "COPY")

    def test_plan_bad_share_fails_plan_step(self):
        rc, s, _ = self.plan("0.9")
        self.assertEqual((rc, s["failed_step"]), (1, "plan"))

    def verify(self, load_rc=0, dst_type=18):
        paths, lay = self.files(dst_type)
        engine = self.double("engine", f"""\
        print("Experts resident: 10/10")
        print("VRAM used: 10.0 / 24.0 GiB (14.0 GiB free)")
        sys.exit({load_rc})
        """)
        return self.run_cmd("mixed-plan", "--verify", "--layers", lay, engine_exe=engine, trunk_gguf=paths["src"],
                            mixed_trunk_gguf=paths["dst"], ple_gguf=paths["ple"],
                            gguf_check_exe=make_exe(os.path.join(self.d, "chk"), 0))

    def test_verify_passes(self):
        rc, s, _ = self.verify()
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertTrue(s["results"]["verify"]["pass"])
        self.assertEqual(s["results"]["experts_resident"]["value"], [10, 10])

    def test_verify_load_failure_fails(self):
        rc, s, _ = self.verify(load_rc=3)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "load"))

    def test_verify_wrong_output_type_fails_verify(self):
        rc, s, _ = self.verify(dst_type=23)
        self.assertEqual((rc, s["failed_step"]), (1, "verify"))


class Replay(Base):
    def trace_dir(self, name, out=5, path="fast"):
        d = os.path.join(self.d, name)
        os.makedirs(d)
        step = {"step": 0, "kind": "nospec", "pos": 3, "n": 1, "in_ids": [1], "out_ids": [out],
                "top64_ids": [[out, 9]], "top64_logits": [[2.0, 1.0]], "hash": {"kv_rows": "ab"}, "path": path}
        with open(os.path.join(d, "steps.jsonl"), "w") as f:
            f.write(json.dumps(step) + "\n")
        return d

    def test_replay_equal_traces_pass(self):
        a, b = self.trace_dir("a", path="ref"), self.trace_dir("b")
        rc, s, _ = self.run_cmd("replay", a, b)
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertEqual((s["results"]["ref"], s["results"]["cand"]), (a, b))

    def test_replay_difference_fails_compare(self):
        rc, s, _ = self.run_cmd("replay", self.trace_dir("a", path="ref"), self.trace_dir("b", out=6))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "compare"))
        self.assertFalse(s["results"]["pass"])


CAPS = ["trace-tree", "trace-router", "pf-elide-last", "pf-head", "tree-experts", "dump-idx"]

P1B_ENGINE = """\
import shutil, struct
if "--caps" in argv:
    if CAPS is None:
        print("ERROR: cannot open model")
        sys.exit(1)
    print("AMD_CAPS " + " ".join(CAPS))
    sys.exit(0)
print("ARGV " + json.dumps(argv))
mode, tree, trace = arg("--mode"), arg("--trace-tree"), arg("--trace")
if tree and TREE:
    shutil.copy(TREE, os.path.join(tree, "tree.jsonl"))
if trace:
    o = N5.get(os.path.basename(trace), {})
    if "--trace-router" in argv:
        steps = [{"step": i, "kind": "verify", "pos": 3, "n": 2, "in_ids": [1, 5], "hash": {}, **RR} for i in range(3)]
    else:
        last = {"step": 1, "kind": "prefill", "pos": 2048, "n": 3, "in_ids": [1, 2, 3], "hash": {"kv": "bb"}}
        if o.get("head", True):
            last.update(out_ids=[5], top64_ids=[[5, 9]], top64_logits=o.get("logits", [[2.0, 1.0]]))
        steps = [{"step": 0, "kind": "prefill", "pos": 0, "n": 2048, "in_ids": [1], "hash": {"kv": "aa"}}, last,
                 {"step": 2, "kind": "nospec", "pos": 2051, "n": 1, "in_ids": [5], "out_ids": [o.get("out", 5)],
                  "hash": {}}]
    with open(os.path.join(trace, "steps.jsonl"), "w") as f:
        f.writelines(json.dumps(s) + "\\n" for s in steps)
    if arg("--snap-save"):
        prompt = open(arg("--ids-file")).readline().strip().split(",")
        if int(arg("--snap-at")) != len(prompt):
            print("snap-at %s is not the prompt length %d" % (arg("--snap-at"), len(prompt)))
            sys.exit(4)
        with open(arg("--snap-save"), "wb") as f:
            f.write((b"Q4SNAP01" + struct.pack("<IIQQI", 1, 0, 2051, 65536, 1)).ljust(64, b"\\0"))
            f.write(struct.pack("<24sQQQ", b"kv", 112, 0, o.get("snap", 1)))
if arg("--dump-idx") and DUMP:
    for q in (0, 9):
        for p in arg("--dump-idx-at").split(","):
            with open(os.path.join(arg("--dump-idx"), "idx_q%d_p%s.json" % (q, p)), "w") as f:
                f.write("{}")
n = sum(1 for l in open(arg("--ids-file")) if l.strip()) if arg("--ids-file") else 1
for i in range(n):
    if mode == "both" and i < PARITY:
        print("[PARITY]  4/4 exact match (%s)" % ("DIFF" if DIFF else "0-DIFF PASS"))
if CRASH in argv:
    sys.exit(3)
"""

TREE_ACC = """\
import shutil
print("ARGV " + json.dumps(argv))
eng, it = [], iter(argv)
for x in it:
    if x.startswith("--engine-arg="):
        eng.append(x.split("=", 1)[1])
    elif x == "--engine-arg":
        eng.append(next(it))
if TREE:
    shutil.copy(TREE, os.path.join(eng[eng.index("--trace-tree") + 1], "tree.jsonl"))
if "--trace" in eng:
    with open(os.path.join(eng[eng.index("--trace") + 1], "steps.jsonl"), "w") as f:
        f.write(json.dumps({"step": 0, "kind": "prefill", "pos": 0, "n": 1, "in_ids": [1], "hash": {}}) + "\\n")
print("  => CUSTOM: pass@1 = %d/%s | exact_vs_ref = 1/1 | avg_tps = 1.0 tok/s" % (SOLVED, arg("--he-limit", "164")))
"""

SELFTEST_P1B = """\
if "--list" in argv:
    print(" ".join(c for c in "r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12".split() if c not in OMIT))
    sys.exit(0)
print("ARGV " + json.dumps(argv))
checks = arg("--check").split(",")
for c in checks:
    if c in NO_LINE:
        continue
    m = {"longest_kernel_ms": 1.0, **METRICS.get(c, {})}
    if c == "r1m":
        m["minutes"] = int(arg("--minutes"))
    print(json.dumps({"check": "R" + c[1:], "pass": PASS.get(c, True), "metrics": m, "note": ""}))
for c in checks:
    if c in TEARDOWN:
        sys.exit(TEARDOWN[c])
sys.exit(0 if all(PASS.get(c, True) for c in checks) else 1)
"""

MET = {"r5n": {"meets_1p6x": False, "meets_15pct": True}, "r11c": {"within_rate": True},
       "r12": {"meets_25pct": True, "meets_touch_1p3x": True}, "r1m": {"meets_100us": True}}
RR = {"rr_hit": [9] * 39, "rr_act": [10] * 39}


def has_run(seq, sub):
    return any(seq[i:i + len(sub)] == sub for i in range(len(seq)))


class P1BBase(EngineBase):
    def p1b_engine(self, caps=CAPS, tree=None, parity=4, diff=False, n5=None, rr=RR, crash="-", dump=True):
        return self.double("p1b_engine", P1B_ENGINE, CAPS=caps, TREE=tree, PARITY=parity, DIFF=diff, N5=n5 or {},
                           RR=rr, CRASH=crash, DUMP=dump)

    @staticmethod
    def argv(run_dir, step):
        (ln,) = R._grep(os.path.join(run_dir, step + ".log"), "ARGV ")
        return json.loads(ln[5:])

    @staticmethod
    def names(s):
        return [x["name"] for x in s["steps"]]


class TreeLog(P1BBase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.fix = tempfile.TemporaryDirectory(), {}
        keep = [1] * 25 + [0] * 475
        for name, recs, raw in (("keep", prompt_recs(0, keep) + prompt_recs(1, keep), None),
                                ("drop", prompt_recs(0, [0] * 500) + prompt_recs(1, [0] * 500), None),
                                ("short", prompt_recs(0, [0] * 3), None), ("corrupt", None, "not json\n")):
            d = os.path.join(cls.tmp.name, name)
            os.makedirs(d)
            write(d, recs, raw)
            cls.fix[name] = os.path.join(d, "tree.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tree_log(self, *argv, code="keep", chat="short", **eng):
        R.TOOLS["eval_accuracy"] = self.double("acc_tree", TREE_ACC, TREE=self.fix.get(code), SOLVED=17)
        return self.run_cmd("tree-log", *argv, engine_exe=self.p1b_engine(tree=self.fix.get(chat), **eng))

    def test_tree_log_reports_both_sets(self):
        rc, s, d = self.tree_log()
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual((res["code"]["verdict"], res["verdict"]), ("keep", "keep"))
        self.assertEqual(res["code"]["source"], "tree_code/tree.jsonl")
        self.assertEqual(res["chat"]["source"], "tree_chat/tree.jsonl")
        self.assertEqual(res["humaneval_solved"], {"solved": 17, "total": 164, "source": "code.log"})
        self.assertEqual((res["parity"]["expected"], len(res["parity"]["lines"]), res["parity"]["pass"]), (4, 4, True))
        self.assertEqual(self.names(s), ["caps_engine", "caps", "code", "chat", "oracle_code", "oracle_chat"])
        chat = self.argv(d, "chat")
        for sub in (["--max-new", "1024"], ["--mode", "both"], ["--max-seq", "65536"], ["--stop-ids", "0"],
                    ["--trace-tree", os.path.join(d, "tree_chat")]):
            self.assertTrue(has_run(chat, sub), sub)
        code = self.argv(d, "code")
        for sub in (["--suite", "humaneval"], ["--mode", "dflash2"], ["--engine-arg=--trace-tree"]):
            self.assertTrue(has_run(code, sub), sub)
        self.assertNotIn("--he-limit", code)

    def test_tree_log_drop_is_not_a_failure(self):
        rc, s, _ = self.tree_log(code="drop")
        self.assertEqual((rc, s["status"], s["results"]["verdict"]), (0, "ok", "drop"))

    def test_tree_log_no_data_is_not_a_failure(self):
        rc, s, _ = self.tree_log(chat="short")
        self.assertEqual((rc, s["status"], s["results"]["chat"]["verdict"]), (0, "ok", "no_data"))
        self.assertEqual(s["results"]["chat"]["rounds"], 3)

    def test_tree_log_old_engine_fails_at_caps(self):
        for caps in (None, ["trace-router"]):
            rc, s, _ = self.tree_log(caps=caps)
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "caps"))
            self.assertIn("engine_exe", s["error"])
            self.assertIn("trace-tree", s["error"])
            self.assertNotIn("code", self.names(s))

    def test_tree_log_missing_tree_file_fails_at_code(self):
        rc, s, _ = self.tree_log(code=None)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "code"))
        self.assertNotIn("chat", self.names(s))

    def test_tree_log_replay_error_fails_oracle(self):
        rc, s, _ = self.tree_log(code="corrupt")
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "oracle_code"))
        self.assertIn("line 1", s["error"])

    def test_tree_log_chat_parity_diff_fails(self):
        rc, s, _ = self.tree_log(diff=True)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "chat"))
        self.assertFalse(s["results"]["parity"]["pass"])

    def test_tree_log_three_parity_lines_fail(self):
        rc, s, _ = self.tree_log(parity=3)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "chat"))
        self.assertEqual(len(s["results"]["parity"]["lines"]), 3)

    def test_tree_log_quick_limits_humaneval(self):
        rc, s, d = self.tree_log("--quick")
        self.assertEqual(rc, 0)
        self.assertTrue(has_run(self.argv(d, "code"), ["--he-limit", "20"]))
        self.assertEqual(s["results"]["humaneval_solved"]["total"], 20)

    def test_tree_log_eval_output_stays_in_run_dir(self):
        rc, s, d = self.tree_log()
        code = self.argv(d, "code")
        out = code[code.index("--out-prefix") + 1]
        self.assertEqual(os.path.dirname(os.path.abspath(out)), os.path.abspath(d))


class Experiments(P1BBase):
    def experiments(self, *argv, omit=(), no_line=(), passes=None, metrics=None, teardown=None, **eng):
        st = self.double("selftest_p1b", SELFTEST_P1B, OMIT=list(omit), NO_LINE=list(no_line), PASS=passes or {},
                         METRICS=metrics or MET, TEARDOWN=teardown or {})
        return self.run_cmd("experiments", *argv, engine_exe=self.p1b_engine(**eng), selftest_exe=st)

    def test_experiments_records_checks_and_verdicts(self):
        rc, s, d = self.experiments()
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(res["verdicts"], {k: "keep" for k in ("n5", "n1_expert", "n1_tape", "n1_touch", "n2", "n4", "n8")})
        self.assertEqual(res["errors"], {})
        self.assertEqual(sorted(res["checks"]), ["r0", "r11c", "r12", "r1m", "r5n"])
        self.assertEqual(res["checks"]["r1m"]["source"], "selftest_r1m.log")
        self.assertEqual(res["checks"]["r1m"]["metrics"]["minutes"], 30)
        n5 = {k: res["n5"][k] for k in ("equal", "first_diff", "snapshot_equal", "first_token_equal")}
        self.assertEqual(n5, {"equal": True, "first_diff": None, "snapshot_equal": True, "first_token_equal": True})
        self.assertEqual((res["router"]["recall"], res["router"]["rounds"]), (0.9, 3))
        self.assertEqual(res["router"]["per_layer"], [0.9] * 39)
        self.assertEqual(self.names(s)[:4], ["caps_engine", "caps_selftest", "caps", "selftest"])
        self.assertEqual(self.names(s)[-1], "selftest_r1m")
        ref, elide, router = (self.argv(d, k) for k in ("n5_ref", "n5_elide", "router"))
        for sub in (["--mode", "nospec"], ["--max-new", "8"], ["--pf-chunk", "2048"], ["--snap-at", "3"],
                    ["--max-seq", "65536"]):
            self.assertTrue(has_run(ref, sub) and has_run(elide, sub), sub)
        self.assertEqual(("--pf-elide-last" in ref, "--pf-elide-last" in elide), (False, True))
        for sub in (["--mode", "dflash2"], ["--max-new", "128"], ["--trace-u", "--trace-router"]):
            self.assertTrue(has_run(router, sub), sub)

    def test_experiments_old_selftest_fails_at_caps(self):
        rc, s, _ = self.experiments(omit=("r12", "r1m"))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "caps"))
        for word in ("selftest_exe", "r12", "r1m"):
            self.assertIn(word, s["error"])
        self.assertNotIn("engine_exe", s["error"])
        self.assertNotIn("selftest", self.names(s))

    def test_experiments_old_engine_fails_at_caps(self):
        rc, s, _ = self.experiments(caps=CAPS[:3])
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "caps"))
        self.assertIn("pf-head", s["error"])
        self.assertNotIn("pf-elide-last", s["error"])
        self.assertNotIn("n5_ref", self.names(s))

    def test_experiments_both_old_binaries_named(self):
        rc, s, _ = self.experiments(caps=None, omit=("r1m",))
        self.assertEqual(s["failed_step"], "caps")
        for word in ("engine_exe", "trace-router", "pf-head", "selftest_exe", "r1m"):
            self.assertIn(word, s["error"])

    def test_experiments_stops_without_r0(self):
        rc, s, _ = self.experiments(no_line=("r0",))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "r0"))
        self.assertNotIn("n5_ref", self.names(s))

    def test_experiments_r0_false_stops(self):
        rc, s, _ = self.experiments(passes={"r0": False})
        self.assertEqual((rc, s["failed_step"]), (1, "r0"))
        self.assertEqual(self.names(s)[-1], "selftest")

    def test_experiments_n5_mismatch_is_a_drop(self):
        rc, s, _ = self.experiments(n5={"n5_elide": {"out": 7}})
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["n5"]), (0, "ok", "drop"))
        n5 = s["results"]["n5"]
        self.assertEqual((n5["equal"], n5["first_diff"], n5["snapshot_equal"]),
                         (False, {"step": 2, "field": "out_ids"}, True))
        rc, s, _ = self.experiments(n5={"n5_elide": {"snap": 2}})
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["n5"]), (0, "ok", "drop"))
        self.assertEqual((s["results"]["n5"]["equal"], s["results"]["n5"]["snapshot_equal"]), (True, False))

    def test_experiments_n5_first_token_diff_is_a_drop(self):
        rc, s, _ = self.experiments(n5={"n5_elide": {"logits": [[2.0, 0.5]]}})
        n5 = s["results"]["n5"]
        self.assertEqual((n5["snapshot_equal"], n5["first_token_equal"]), (True, False))
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["n5"]), (0, "ok", "drop"))

    def test_experiments_n5_without_head_rows_is_an_error(self):
        rc, s, _ = self.experiments(n5={"n5_elide": {"head": False}})
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "n5_compare"))
        self.assertIn("no first-token rows in n5_elide/steps.jsonl", s["results"]["errors"]["n5"])
        self.assertEqual(s["results"]["verdicts"]["n5"], "no_data")
        self.assertEqual(s["results"]["verdicts"]["n1_expert"], "keep")

    def test_experiments_router_below_80_is_a_drop(self):
        rc, s, _ = self.experiments(rr={"rr_hit": [7] * 39, "rr_act": [10] * 39})
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["n1_expert"]), (0, "ok", "drop"))
        self.assertEqual(s["results"]["router"]["recall"], 0.7)

    def test_experiments_router_fields_missing_is_no_data(self):
        rc, s, _ = self.experiments(rr={})
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "router"))
        self.assertIn("rr_hit", s["results"]["errors"]["router"])
        self.assertEqual(s["results"]["verdicts"]["n1_expert"], "no_data")

    def test_experiments_missed_targets_are_drops(self):
        met = {c: {k: False for k in m} for c, m in MET.items()}
        rc, s, _ = self.experiments(metrics=met)
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        v = s["results"]["verdicts"]
        self.assertEqual([v[k] for k in ("n1_tape", "n2", "n4", "n8")], ["drop"] * 4)
        self.assertEqual((v["n5"], v["n1_expert"]), ("keep", "keep"))

    def test_experiments_missing_target_metric_is_no_data(self):
        rc, s, _ = self.experiments(metrics={**MET, "r5n": {}})
        self.assertEqual((rc, s["failed_step"], s["results"]["verdicts"]["n4"]), (1, "selftest", "no_data"))
        self.assertIn("no meets_15pct", s["results"]["errors"]["r5n"])

    def test_experiments_n4_reads_meets_15pct(self):
        rc, s, _ = self.experiments(metrics={**MET, "r5n": {"meets_1p6x": False, "meets_15pct": True}})
        self.assertEqual((rc, s["results"]["verdicts"]["n4"]), (0, "keep"))

    def test_experiments_n4_old_selftest_is_no_data(self):
        rc, s, _ = self.experiments(metrics={**MET, "r5n": {"meets_1p6x": True}})
        self.assertEqual((rc, s["results"]["verdicts"]["n4"]), (1, "no_data"))
        self.assertIn("no meets_15pct", s["results"]["errors"]["r5n"])

    def test_experiments_unexpected_selftest_exit_code_fails_step(self):
        for code in (2, 3):
            st = self.double("selftest_rc", RC_SELFTEST, RC=code)
            rc, s, _ = self.run_cmd("experiments", engine_exe=self.p1b_engine(), selftest_exe=st)
            self.assertEqual((rc, s["failed_step"]), (1, "selftest"))
            self.assertIn(f"rc {code}", s["error"])

    def test_experiments_teardown_exit_with_all_checks_passing_fails_step(self):
        rc, s, _ = self.experiments(teardown={"r0": 1})
        self.assertEqual((rc, s["failed_step"]), (1, "selftest"))
        self.assertIn("rc 1", s["error"])

    def test_experiments_unexpected_r1m_exit_code_records_error(self):
        for code in (1, 2):
            rc, s, _ = self.experiments(teardown={"r1m": code})
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "selftest_r1m"), code)
            self.assertIn(f"rc {code}", s["results"]["errors"]["r1m"])
            self.assertEqual(s["results"]["verdicts"]["n2"], "no_data")

    def test_experiments_continues_after_one_crash(self):
        rc, s, _ = self.experiments(crash="--trace-router")
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "router"))
        self.assertIn("rc 3", s["results"]["errors"]["router"])
        self.assertIn("selftest_r1m", self.names(s))
        v = s["results"]["verdicts"]
        self.assertEqual((v["n1_expert"], v["n5"], v["n2"]), ("no_data", "keep", "keep"))

    def test_experiments_quick_runs_r1m_two_minutes(self):
        rc, s, d = self.experiments("--quick")
        self.assertEqual(rc, 0)
        self.assertEqual(s["results"]["checks"]["r1m"]["metrics"]["minutes"], 2)

    def test_experiments_check_false_fails(self):
        rc, s, _ = self.experiments(passes={"r12": False})
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "selftest"))
        v = s["results"]["verdicts"]
        self.assertEqual((v["n1_tape"], v["n5"], v["n2"]), ("no_data", "keep", "keep"))

    def test_experiments_r1m_missing_fails_at_its_step(self):
        rc, s, _ = self.experiments(no_line=("r1m",))
        self.assertEqual((rc, s["failed_step"], s["results"]["verdicts"]["n2"]), (1, "selftest_r1m", "no_data"))

    def test_experiments_r1m_gets_the_ple_table(self):
        rc, s, d = self.experiments()
        r1m = self.argv(d, "selftest_r1m")
        self.assertTrue(has_run(r1m, ["--table", self.cfg["ple_gguf"]]), r1m)
        self.assertTrue(has_run(r1m, ["--hold-mib", "8192"]), r1m)

    def test_experiments_reads_touch_target(self):
        rc, s, _ = self.experiments(metrics={**MET, "r12": {"meets_25pct": True, "meets_touch_1p3x": False}})
        v = s["results"]["verdicts"]
        self.assertEqual((rc, v["n1_touch"], v["n1_tape"]), (0, "drop", "keep"))
        rc, s, _ = self.experiments(metrics={**MET, "r12": {"meets_25pct": True}})
        self.assertEqual((rc, s["failed_step"], s["results"]["verdicts"]["n1_touch"]), (1, "selftest", "no_data"))
        self.assertIn("no meets_touch_1p3x", s["results"]["errors"]["r12"])


SELFTEST_DAY1 = """\
NAMES = "r0 r1 r1b r1m r2 r3a r3b r4 r5 r5n r11 r11c r12 dot2 cgemm primeq handoff ntload phase iu4ord hwid paging"
if "--list" in argv:
    print(" ".join(c for c in NAMES.split() if c not in OMIT))
    sys.exit(0)
print("ARGV " + json.dumps(argv))
checks = arg("--check").split(",")
for c in checks:
    if c in NO_LINE:
        continue
    ok, note = PASS.get(c, True), NOTE.get(c, "")
    if c == "paging" and "--allow-overcommit" not in argv:
        ok, note = False, "needs --allow-overcommit"
    m = {"longest_kernel_ms": 1.0, **METRICS.get(c, {})}
    print(json.dumps({"check": "R" + c[1:] if c[0] == "r" else c, "pass": ok, "metrics": m, "note": note}))
sys.exit(0 if all(PASS.get(c, True) for c in checks) else 1)
"""

DAY1_MET = {
    "r5": {"meets_93tflops": True},
    "cgemm": {"meets_79tflops": True, "meets_74tflops": True, "meets_68tflops": True, "meets_f16_1p10": True,
              "meets_ring_1p10": True, "nongemm_budget_pct": 15.04},
    "dot2": {"has_fdot2": True, "meets_6p4": True, "lut_beats_reg": True, "dot2_beats_sudot4": True},
    "primeq": {"has_fdot2": True, "f16_exact": True, "dot2_exact": True},
    "handoff": {"acq_clean": True, "sees_stale": True, "meets_acq_1p1x": True, "fresh_beats_acq": True},
    "ntload": {"meets_1p3x": True, "meets_weights_ok": True},
    "phase": {"meets_5pct": True},
    "iu4ord": {"pair_of": list(range(16)), "pairs_same_position": True},
    "hwid": {"meets_readable": True, "has_setprio": True},
    "paging": {"meets_512k": True, "meets_1m": True},
}
PROBES = {"source": "linux", "kernels": {"k_amd_fc_dot2<4>": {"dual_dot2acc_both": 6, "dual_dot2acc_one": 0,
                                                              "dot2acc": 0, "dual_any": 14}},
          "nt_bits": ["slc"], "nt_loads": 4, "handoff_inv": True, "hwid_reg": True}
DAY1_VERDICTS = ("wmma_peak", "gemm_go", "gemm_go_10", "gemm_floor", "f16_arm", "ring", "fewcol", "lut", "dot2acc",
                 "k9_f16", "k9_dot2", "handoff", "fresh", "ntload", "phase", "affinity", "setprio", "paging",
                 "paging_1m")


def met(**over):
    return {c: {**m, **over.get(c, {})} for c, m in DAY1_MET.items()}


class DayOne(P1BBase):
    def day_one(self, *argv, metrics=None, passes=None, notes=None, omit=(), no_line=(), probes=PROBES):
        if probes is not None:
            with open(os.path.join(self.d, "probes.json"), "w") as f:
                json.dump(probes, f)
        st = self.double("selftest_day1", SELFTEST_DAY1, OMIT=list(omit), NO_LINE=list(no_line), PASS=passes or {},
                         NOTE=notes or {}, METRICS=metrics or DAY1_MET)
        return self.run_cmd("day-one", *argv, selftest_exe=st)

    def test_day_one_all_keep(self):
        rc, s, d = self.day_one()
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(res["verdicts"], {v: "keep" for v in DAY1_VERDICTS})
        self.assertEqual(res["exact_prefill_goal"], "stretch")
        self.assertEqual(res["nongemm_budget_pct"], {"value": 15.04, "source": "selftest.log"})
        self.assertEqual(res["iu4_pairing"], {"pair_of": list(range(16)), "pairs_same_position": True,
                                              "source": "selftest.log"})
        self.assertEqual((res["probes"], res["errors"]), (PROBES, {}))
        self.assertEqual((res["checks"]["cgemm"]["source"], res["checks"]["paging"]["source"]),
                         ("selftest.log", "paging.log"))
        self.assertTrue(has_run(self.argv(d, "selftest"),
                                ["--check", "r0,r5,cgemm,primeq,dot2,handoff,ntload,phase,iu4ord,hwid"]))

    def test_day_one_old_selftest_fails_at_caps(self):
        rc, s, _ = self.day_one(omit=("primeq",))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "caps"))
        for word in ("selftest_exe", "primeq"):
            self.assertIn(word, s["error"])
        self.assertNotIn("selftest", self.names(s))

    def test_day_one_r0_false_stops_before_paging(self):
        for kw in ({"passes": {"r0": False}}, {"no_line": ("r0",)}):
            rc, s, _ = self.day_one(**kw)
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "r0"), kw)
            self.assertNotIn("paging", self.names(s))

    def test_day_one_stub_is_no_data(self):
        rc, s, _ = self.day_one(passes={"cgemm": False}, notes={"cgemm": "not built"}, metrics={**DAY1_MET, "cgemm": {}})
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "selftest"))
        v = s["results"]["verdicts"]
        self.assertEqual([v[k] for k in ("gemm_go", "gemm_go_10", "gemm_floor", "f16_arm", "ring")], ["no_data"] * 5)
        self.assertEqual((v["wmma_peak"], v["paging"]), ("keep", "keep"))
        self.assertEqual(s["results"]["exact_prefill_goal"], "no_data")
        self.assertIn("cgemm", s["results"]["errors"])
        self.assertIn("paging", self.names(s))

    def test_day_one_missed_targets_are_drops(self):
        off = {c: {k: False for k, x in m.items() if x is True} for c, m in DAY1_MET.items()}
        off["handoff"].update(acq_clean=True, sees_stale=True)
        off["dot2"]["has_fdot2"] = off["primeq"]["has_fdot2"] = True
        rc, s, _ = self.day_one(metrics=met(**off))
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        self.assertEqual(s["results"]["verdicts"], {v: "drop" for v in DAY1_VERDICTS})
        self.assertEqual((s["results"]["exact_prefill_goal"], s["results"]["errors"]), ("stop", {}))

    def test_day_one_goal_short_between_68_and_79(self):
        rc, s, _ = self.day_one(metrics=met(cgemm={"meets_79tflops": False, "meets_74tflops": False}))
        v = s["results"]["verdicts"]
        self.assertEqual((rc, v["gemm_go"], v["gemm_go_10"], v["gemm_floor"]), (0, "drop", "drop", "keep"))
        self.assertEqual(s["results"]["exact_prefill_goal"], "short")
        self.assertEqual(s["results"]["errors"], {"exact_prefill_goal": "cgemm is a lower bound (untuned decode)"})

    def test_day_one_goal_under_68_is_short_not_stop(self):
        off = {"meets_79tflops": False, "meets_74tflops": False, "meets_68tflops": False}
        rc, s, _ = self.day_one(metrics=met(cgemm=off))
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["gemm_floor"]), (0, "ok", "drop"))
        self.assertEqual(s["results"]["exact_prefill_goal"], "short")
        self.assertIn("lower bound", s["results"]["errors"]["exact_prefill_goal"])

    def test_day_one_goal_stop_on_wmma_peak(self):
        for cg in ({}, {"meets_79tflops": False, "meets_74tflops": False, "meets_68tflops": False}):
            rc, s, _ = self.day_one(metrics=met(r5={"meets_93tflops": False}, cgemm=cg))
            self.assertEqual((rc, s["results"]["verdicts"]["wmma_peak"]), (0, "drop"))
            self.assertEqual(s["results"]["exact_prefill_goal"], "stop")
            self.assertNotIn("exact_prefill_goal", s["results"]["errors"])

    def test_day_one_missing_target_metric_is_no_data(self):
        rc, s, _ = self.day_one(metrics=met(r5={"meets_93tflops": None}))
        self.assertEqual((rc, s["failed_step"], s["results"]["verdicts"]["wmma_peak"]), (1, "selftest", "no_data"))
        self.assertEqual(s["results"]["exact_prefill_goal"], "no_data")
        self.assertIn("no meets_93tflops", s["results"]["errors"]["r5"])

    def test_day_one_handoff_blind_is_no_data(self):
        rc, s, _ = self.day_one(metrics=met(handoff={"acq_clean": True, "sees_stale": False}))
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["handoff"]), (0, "ok", "no_data"))
        self.assertIn("blind", s["results"]["errors"]["handoff"])
        self.assertEqual((s["results"]["verdicts"]["fresh"], s["results"]["verdicts"]["ntload"]), ("no_data", "keep"))
        rc, s, _ = self.day_one(metrics=met(handoff={"acq_clean": False, "sees_stale": False}))
        v = s["results"]["verdicts"]
        self.assertEqual((rc, v["handoff"], v["fresh"]), (0, "no_data", "no_data"))

    def test_day_one_handoff_stale_behind_acquire_is_drop(self):
        rc, s, _ = self.day_one(metrics=met(handoff={"acq_clean": False, "meets_acq_1p1x": True}))
        self.assertEqual((rc, s["status"], s["results"]["verdicts"]["handoff"]), (0, "ok", "drop"))
        self.assertEqual(s["results"]["verdicts"]["fresh"], "keep")

    def test_day_one_ntload_without_policy_is_drop(self):
        rc, s, _ = self.day_one(probes={**PROBES, "nt_bits": []})
        self.assertEqual((rc, s["results"]["verdicts"]["ntload"]), (0, "drop"))
        rc, s, _ = self.day_one(probes={**PROBES, "nt_bits": None})
        self.assertEqual((rc, s["results"]["verdicts"]["ntload"]), (0, "no_data"))

    def test_day_one_ntload_needs_weights_ok(self):
        rc, s, _ = self.day_one(metrics=met(ntload={"meets_1p3x": True, "meets_weights_ok": False}))
        self.assertEqual((rc, s["results"]["verdicts"]["ntload"]), (0, "drop"))

    def test_day_one_pair_count_zero_does_not_kill_dot2acc(self):
        probes = {**PROBES, "kernels": {"k_amd_fc_dot2<4>": {**PROBES["kernels"]["k_amd_fc_dot2<4>"],
                                                             "dual_dot2acc_both": 0}}}
        rc, s, _ = self.day_one(probes=probes)
        self.assertEqual((rc, s["results"]["verdicts"]["dot2acc"]), (0, "keep"))
        self.assertEqual(s["results"]["probes"], probes)

    def test_day_one_missing_probes_fails_at_probes(self):
        rc, s, _ = self.day_one(probes=None)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "probes"))
        res = s["results"]
        self.assertEqual(res["probes"], {"source": "missing"})
        self.assertEqual(res["verdicts"], {v: "no_data" if v == "ntload" else "keep" for v in DAY1_VERDICTS})
        self.assertEqual(res["exact_prefill_goal"], "stretch")
        self.assertIn("paging", self.names(s))

    def test_day_one_missing_builtin_is_a_drop(self):
        rc, s, _ = self.day_one(metrics=met(dot2={"has_fdot2": False, "dot2_beats_sudot4": False},
                                            primeq={"has_fdot2": False, "dot2_exact": False}))
        self.assertEqual((rc, s["status"]), (0, "ok"))
        v = s["results"]["verdicts"]
        self.assertEqual((v["dot2acc"], v["k9_dot2"], v["k9_f16"], v["fewcol"]), ("drop", "drop", "keep", "keep"))

    def test_day_one_paging_runs_last_with_flag(self):
        rc, s, d = self.day_one()
        self.assertEqual(self.names(s)[-1], "paging")
        self.assertTrue(has_run(self.argv(d, "paging"), ["--check", "paging", "--allow-overcommit"]))
        rc, s, _ = self.day_one(passes={"paging": False})
        self.assertEqual((rc, s["failed_step"], s["results"]["verdicts"]["paging"]), (1, "paging", "no_data"))

    def test_day_one_no_paging_skips_it(self):
        rc, s, _ = self.day_one("--no-paging")
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertNotIn("paging", self.names(s))
        v = s["results"]["verdicts"]
        self.assertEqual((v["paging"], v["paging_1m"], v["gemm_go"]), ("no_data", "no_data", "keep"))

    def test_day_one_loads_no_model(self):
        rc, s, _ = self.day_one()
        self.assertEqual(self.names(s), ["caps_selftest", "caps", "selftest", "probes", "paging"])


class Offline(P1BBase):
    FNS = ("anchor_hits", "shortlist_coverage", "union_sim", "pq_fraction", "rule_overlap", "kv_union", "iq3_entropy",
           "tensor_classes")
    SETS = [a + "_" + k for k in ("code", "chat") for a in ("anchor", "shortlist", "union")]

    @staticmethod
    def fake_tokenize(run, cfg, name, texts):
        if name != "idx_tok":
            return Base.fake_tokenize(run, cfg, name, texts)
        path = os.path.join(run.dir, name + ".ids")
        with open(path, "w") as f:
            f.write(",".join(map(str, range(260000))) + "\n")
        return path, [0]

    def offline(self, *argv, verdicts=None, raises=(), code=True, iq3=None, **eng):
        tree = os.path.join(self.d, "fixture", "tree.jsonl")
        os.makedirs(os.path.dirname(tree), exist_ok=True)
        write(os.path.dirname(tree), prompt_recs(0, [0] * 3))
        R.TOOLS["eval_accuracy"] = self.double("acc_tree", TREE_ACC, TREE=tree if code else None, SOLVED=17)
        self.calls = {}
        for n in self.FNS:
            p = mock.patch.object(O, n, self.fake(n, (verdicts or {}).get(n, "keep"), n in raises))
            p.start()
            self.addCleanup(p.stop)
        cfg = {"iq3_gguf": iq3} if iq3 else {}
        return self.run_cmd("offline", *argv, engine_exe=self.p1b_engine(tree=tree, **eng), **cfg)

    def fake(self, name, verdict, boom):
        def f(*a, **k):
            self.calls.setdefault(name, []).append((a, k))
            if boom:
                raise ValueError(name + " broke")
            return {"classes": {}} if name == "tensor_classes" else {"verdict": verdict}
        return f

    def test_offline_reports_all_analyses(self):
        rc, s, d = self.offline()
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(res["verdicts"], {n: "keep" for n in self.SETS + ["pq", "overlap", "kvunion", "entropy"]})
        self.assertEqual(res["errors"], {})
        self.assertEqual((res["anchor_code"]["source"], res["union_chat"]["source"]),
                         ("trace_code/tree.jsonl", "trace_chat/tree.jsonl"))
        self.assertEqual(res["shortlist_code"]["source"], ["trace_code/tree.jsonl", "trace_code/steps.jsonl"])
        self.assertEqual((res["pq"]["source"], res["kvunion"]["source"]), ("dump_idx", "dump_idx"))
        self.assertEqual((res["entropy"]["source"], res["classes"]["source"]), (self.cfg["trunk_gguf"],) * 2)
        self.assertEqual(res["classes"]["classes"], {})
        self.assertEqual([k["domain"] for _, k in self.calls["anchor_hits"]], ["code", "chat"])
        self.assertEqual(len(self.calls["shortlist_coverage"][0][0][0]), 4)
        self.assertEqual(self.calls["pq_fraction"][0][0], (os.path.join(d, "dump_idx"),))
        self.assertEqual(self.calls["iq3_entropy"][0][0], (self.cfg["trunk_gguf"],))
        code = self.argv(d, "code")
        for sub in (["--suite", "humaneval"], ["--mode", "dflash2"], ["--engine-arg", "65536"],
                    ["--engine-arg=--trace-tree", "--engine-arg", os.path.join(d, "trace_code"),
                     "--engine-arg=--trace", "--engine-arg", os.path.join(d, "trace_code"),
                     "--engine-arg=--trace-u", "--engine-arg=--trace-tree-experts"]):
            self.assertTrue(has_run(code, sub), sub)
        self.assertNotIn("--he-limit", code)

    def test_offline_entropy_reads_iq3_gguf_when_set(self):
        rc, s, _ = self.offline(iq3=self.cfg["mixed_trunk_gguf"])
        self.assertEqual(self.calls["iq3_entropy"][0][0], (self.cfg["mixed_trunk_gguf"],))
        self.assertEqual(self.calls["tensor_classes"][0][0], (self.cfg["trunk_gguf"],))

    def test_offline_old_engine_fails_at_caps(self):
        rc, s, _ = self.offline(caps=[c for c in CAPS if c != "dump-idx"])
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "caps"))
        self.assertIn("dump-idx", s["error"])
        self.assertNotIn("tree-experts", s["error"])
        self.assertNotIn("code", self.names(s))

    def test_offline_chat_runs_dflash2(self):
        rc, s, d = self.offline()
        chat, t = self.argv(d, "chat"), os.path.join(d, "trace_chat")
        for sub in (["--mode", "dflash2"], ["--max-seq", "65536"], ["--max-new", "1024"], ["--stop-ids", "0"],
                    ["--trace-tree", t, "--trace", t, "--trace-u", "--trace-tree-experts"]):
            self.assertTrue(has_run(chat, sub), sub)

    def test_offline_idx_prompt_fits_256k(self):
        rc, s, d = self.offline()
        idx = self.argv(d, "idx")
        for sub in (["--max-seq", "262144"], ["--mode", "nospec"], ["--max-new", "8"],
                    ["--dump-idx", os.path.join(d, "dump_idx"), "--dump-idx-at", "65536,245760"]):
            self.assertTrue(has_run(idx, sub), sub)
        with open(idx[idx.index("--ids-file") + 1]) as f:
            ids = f.read().split(",")
        self.assertEqual((len(ids), ids[0], ids[-1].strip()), (250000, "0", "259999"))

    def test_offline_quick_skips_idx(self):
        rc, s, d = self.offline("--quick")
        self.assertEqual((rc, s["status"]), (0, "ok"))
        self.assertNotIn("idx", self.names(s))
        res = s["results"]
        self.assertEqual([res["verdicts"][k] for k in ("pq", "overlap", "kvunion")], ["no_data"] * 3)
        self.assertEqual((res["pq"], res["errors"]), (None, {}))
        self.assertTrue(has_run(self.argv(d, "code"), ["--he-limit", "20"]))

    def test_offline_idx_failure_keeps_other_results(self):
        for eng in ({"crash": "--dump-idx"}, {"dump": False}):
            rc, s, _ = self.offline(**eng)
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "idx"), eng)
            res = s["results"]
            self.assertEqual([res["verdicts"][k] for k in ("pq", "overlap", "kvunion")], ["no_data"] * 3)
            self.assertEqual([res["verdicts"][k] for k in self.SETS + ["entropy"]], ["keep"] * 7)
            self.assertIn("idx", res["errors"])
        self.assertIn("dump_idx/idx_q0_p65536.json", res["errors"]["idx"])

    def test_offline_drop_is_not_a_failure(self):
        rc, s, _ = self.offline(verdicts={"anchor_hits": "drop", "pq_fraction": "no_data", "iq3_entropy": "drop"})
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        v = s["results"]["verdicts"]
        self.assertEqual((v["anchor_code"], v["anchor_chat"], v["pq"], v["entropy"]), ("drop", "drop", "no_data", "drop"))

    def test_offline_analyser_error_fails_and_others_run(self):
        rc, s, _ = self.offline(raises=("union_sim",))
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "union_code"))
        res = s["results"]
        self.assertIn("union_sim broke", res["errors"]["union_code"])
        self.assertEqual((res["verdicts"]["union_code"], res["verdicts"]["union_chat"], res["verdicts"]["pq"]),
                         ("no_data", "no_data", "keep"))

    def test_offline_missing_tree_log_fails_at_code(self):
        rc, s, _ = self.offline(code=False)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "code"))
        res = s["results"]
        self.assertIn("trace_code/tree.jsonl", res["errors"]["code"])
        self.assertEqual([res["verdicts"][k] for k in self.SETS], ["no_data"] * 3 + ["keep"] * 3)
        self.assertEqual([k["domain"] for _, k in self.calls["anchor_hits"]], ["chat"])


FAST_CAPS = CAPS + ["fast"]

# the engine of Task 62 as the plan gives it: --amd-path, --amd-follow, --amd-window, --amd-tree, --amd-sel-from
FAST_ENGINE = """\
import struct
if "--caps" in argv:
    print("AMD_CAPS " + " ".join(CAPS))
    sys.exit(0)
print("ARGV " + json.dumps(argv))
fast = arg("--amd-path") == "fast"
path = "fast" if fast and not SAME_PATH else "ref"
trace, chunk, new, at = arg("--trace"), int(arg("--pf-chunk")), int(arg("--max-new")), arg("--snap-at")
follow, load, window = arg("--amd-follow"), arg("--snap-load"), arg("--amd-window")
L = len(open(arg("--ids-file")).readline().split(","))
start = struct.unpack_from("<IIQQI", open(load, "rb").read(64), 8)[2] if load else 0
if fast:
    print("[fast] vram_need_mib=20000 vram_budget_mib=22000 budget_src=dxgi kv=1 kv_reason=flag")
    print("[fast] vram_used_mib=%d stages_per_step=418" % (20000 + VRAM_OVER))

def rec(kind, pos, n, rows=0, **kw):
    r = {"kind": kind, "pos": pos, "n": n, "in_ids": [5] * min(n, 8), "hash": {}, "path": path, "ms": 4.0, **kw}
    if rows:
        r.update(out_ids=[9 if fast and ARGMAX_BAD else 5] * rows, top64_ids=[[5, 9]] * rows,
                 top64_logits=[[2.0, 1.0]] * rows)
    return r

if follow:
    src = [s for s in map(json.loads, open(os.path.join(follow, "steps.jsonl"))) if s["pos"] >= start]
    if window:
        recs = [rec("tf", p, 1, 1, window=int(window)) for s in src for p in range(s["pos"], s["pos"] + s["n"])]
        if int(window) == INV_DIFF:
            recs[0]["top64_logits"] = [[2.0, 1.5]]
    else:
        keep = ("df_top16_i", "df_top16_v", "tree", "accepted")
        recs = [rec(s["kind"], s["pos"], s["n"], len(s.get("out_ids", [])), **{k: s[k] for k in keep if k in s})
                for s in src]
        for r in recs:
            if r["kind"] == "draft" and DRAFT_BAD:
                r["df_top16_i"] = [[9, 5]] * 7
else:
    recs = [rec("prefill", p, min(chunk, L - p), int(p + chunk >= L)) for p in range(0, L, chunk)]
    if arg("--mode") == "nospec":
        recs += [rec("nospec", L + j, 1, 1) for j in range(new - 1)]
    else:
        for i in range(ROUNDS):
            recs += [rec("draft", L + 8 * i, 1, df_top16_i=[[5, 9]] * 7, df_top16_v=[[2.0, 1.0]] * 7,
                         tree=list(range(-1, 7))), rec("verify", L + 8 * i, 8, 8), rec("commit", L + 8 * i, 8, accepted=8)]
# sel blocks on the first two sparse decode records only, to keep the files small
sel = []
for r in recs:
    if "--trace-sel" in argv and r["kind"] in ("nospec", "verify") and r["pos"] + r["n"] > 2051 and len(sel) < 2:
        r["sel_off"] = sum(map(len, sel))
        shift = 256 if fast and OWN_SEL and not arg("--amd-sel-from") else 0
        sel.append(struct.pack("<%di" % (r["n"] * 5120), *[i % 512 + shift for i in range(r["n"] * 5120)]))
if trace:
    os.makedirs(trace, exist_ok=True)
    with open(os.path.join(trace, "steps.jsonl"), "w") as f:
        f.writelines(json.dumps({"step": i, **r}) + "\\n" for i, r in enumerate(recs))
    if sel:
        with open(os.path.join(trace, "sel.bin"), "wb") as f:
            f.write(b"".join(sel))
    step = arg("--trace-layers-step")
    if step is not None:
        if int(step) != next(i for i, r in enumerate(recs) if r["kind"] != "prefill"):
            print("layers step %s is not the first decode step" % step)
            sys.exit(5)
        with open(os.path.join(trace, "layers_%s.f32" % step), "wb") as f:
            for l in range(41):
                f.write(struct.pack("<8192f", *[2.0 if fast and l == FIRST_OVER else 1.0] * 8192))
if arg("--snap-save"):
    if not follow and arg("--mode") == "nospec" and not L <= int(at) <= L + new - 1:
        print("ERROR: no snapshot written for --snap-at %s" % at)
        sys.exit(1)
    with open(arg("--snap-save"), "wb") as f:
        f.write((b"Q4SNAP01" + struct.pack("<IIQQI", 1, 1, int(at), int(arg("--max-seq")), 1)).ljust(64, b"\\0"))
        f.write(struct.pack("<24sQQQ", b"gdn_state", 112, 16, 0))
        f.write(struct.pack("<4f", 1.0, 2.0, 3.0, 4.5 if fast and SNAP_BAD else 4.0))
if fast and not follow and not load:
    for p in range(0, L, chunk):
        print("[fast] nongemm_ms=%s" % NONGEMM)
if fast:
    print("[fast] max_launch_ms=%s" % LAUNCH)
"""

FAST_SELFTEST = """\
if "--list" in argv:
    print(" ".join(c for c in "r0 r1 r5 fpk frames".split() if c not in OMIT))
    sys.exit(0)
print("ARGV " + json.dumps(argv))
def line(c, ok, m, note=""):
    print(json.dumps({"check": c, "pass": ok, "metrics": m, "note": note}))
line("R0", True, {})
for k, m in KINDS.items():
    line("fpk." + k, m.pop("pass", True), m, "" if m["built"] else "not built")
line("fpk", True, {"kinds": len(KINDS), "built": 2, "failed": []})
line("frames", True, {"dropped": [0] * 6, "late": [0] * 6, "safe_ms": 33.0, "max_launch_ms": FRAMES_MS})
"""

KIND_OK = {"built": True, "t": [1, 2], "max_ulp": 0, "ulp_bound": 0, "max_q": 0, "q_bound": 0, "q_flips": 0,
           "invariant": True, "max_launch_ms": 2.5, "stage_us": 4.1}
KINDS = {"embed": {**KIND_OK, "tmac_s": [0.5, 0.9]}, "hc_down": {"built": False, "stub_abort": True},
         "gdn_core": {**KIND_OK, "gdn_core_ms": [1.0, 2.0, 3.0]}}
FAST_RUNS = ("fast-kernels", "fast-smoke", "fast-invariance", "fast-replay", "fast-prefill")


class Fast(P1BBase):
    @staticmethod
    def fake_tokenize(run, cfg, name, texts):
        # cut prompts need their length; 250,000 ids cover the 246K cut
        if name == "tok_short" or not name.startswith("tok_"):
            return Base.fake_tokenize(run, cfg, name, texts)
        path = os.path.join(run.dir, name + ".ids")
        with open(path, "w") as f:
            f.write(",".join(map(str, range(250000))) + "\n")
        return path, [0]

    def fast(self, sub, *argv, caps=FAST_CAPS, kinds=None, frames_ms=150.2, **eng):
        consts = {"CAPS": caps, "SAME_PATH": False, "ARGMAX_BAD": False, "FIRST_OVER": -1, "SNAP_BAD": False,
                  "VRAM_OVER": 0, "LAUNCH": 12.5, "INV_DIFF": 0, "ROUNDS": 140, "DRAFT_BAD": False, "OWN_SEL": False,
                  "NONGEMM": 20.0, **{k.upper(): v for k, v in eng.items()}}
        st = self.double("fast_selftest", FAST_SELFTEST, OMIT=[], KINDS=kinds or KINDS, FRAMES_MS=frames_ms)
        return self.run_cmd(sub, *argv, engine_exe=self.double("fast_engine", FAST_ENGINE, **consts), selftest_exe=st)

    def test_fast_runs_fail_at_caps_on_old_engine(self):
        for sub in FAST_RUNS:
            rc, s, _ = self.fast(sub, "--quick", caps=CAPS)
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "caps"), sub)
            self.assertIn("engine_exe predates this addendum: no fast", s["error"])
            self.assertTrue(set(self.names(s)) <= {"caps_engine", "caps_selftest", "caps"}, self.names(s))

    def test_fast_smoke_passes_follow_snapshot_and_sel_from(self):
        rc, s, d = self.fast("fast-smoke")
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(self.names(s)[:2], ["caps_engine", "caps"])
        self.assertEqual({k: v["steps"] for k, v in res["compare"].items()}, {"short": 4, "2k": 4, "8k": 4})
        self.assertEqual(res["compare"]["8k"]["paths"], {"ref": "ref", "cand": "fast", "ok": True})
        self.assertEqual({k: v["first_over"] for k, v in res["layers"].items()}, {"short": None, "2k": None, "8k": None})
        self.assertTrue(all(v["pass"] for v in res["snapdiff"].values()))
        self.assertEqual(res["vram"]["8k"], {"need_mib": 20000.0, "used_mib": 20000.0, "over_mib": 0.0,
                                             "source": "fast_8k.log"})
        self.assertEqual(res["ms_per_token"]["8k"]["value"], 4.0)
        self.assertEqual(res["ms_per_token"]["8k"]["against"], 5.62)
        self.assertEqual(res["max_launch_ms"]["fast_8k"], 12.5)
        ref_a, ref_b = os.path.join(d, "ref_a_8k"), os.path.join(d, "ref_b_8k")
        fast = self.argv(d, "fast_8k")
        for sub in (["--amd-path", "fast"], ["--snap-load", os.path.join(ref_a, "snapshot.q4snap")],
                    ["--amd-follow", ref_a], ["--amd-sel-from", ref_a], ["--max-new", "4"], ["--mode", "nospec"],
                    ["--trace-layers-step", "0"], ["--snap-at", "8196"], ["--kv", "int8"], ["--trace-sel"]):
            self.assertTrue(has_run(fast, sub), sub)
        ref = self.argv(d, "ref_a_8k")
        for sub in (["--max-new", "5"], ["--snap-at", "8192"], ["--trace-layers-step", "4"], ["--trace-sel"],
                    ["--kv", "int8"], ["--pf-chunk", "2048"]):
            self.assertTrue(has_run(ref, sub), sub)
        self.assertNotIn("--amd-path", ref)
        self.assertTrue(has_run(self.argv(d, "ref_b_8k"), ["--snap-at", "8196"]))
        self.assertTrue(has_run(self.argv(d, "ref_a_short"), ["--trace-layers-step", "1"]))
        self.assertTrue(os.path.isfile(os.path.join(ref_b, "snapshot.q4snap")))

    def test_fast_smoke_fails_on_first_over(self):
        rc, s, _ = self.fast("fast-smoke", first_over=17)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "layers"))
        self.assertEqual(s["results"]["layers"]["8k"]["first_over"], 17)
        self.assertIn("8k", s["results"]["errors"]["layers"])

    def test_fast_smoke_fails_on_snapdiff_section(self):
        rc, s, _ = self.fast("fast-smoke", snap_bad=True)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "snapdiff"))
        self.assertEqual(s["results"]["snapdiff"]["short"]["failed"], ["gdn_state"])
        self.assertEqual(s["results"]["snapdiff_bound"], {"max_rel": 0.01, "max_q": 1, "status": "proposal"})

    def test_fast_smoke_fails_on_vram_over_plan(self):
        rc, s, _ = self.fast("fast-smoke", vram_over=256)
        self.assertEqual((rc, s["status"]), (0, "ok"))
        rc, s, _ = self.fast("fast-smoke", vram_over=257)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "fast_short"))
        self.assertIn("vram_used_mib 20257", s["results"]["errors"]["fast_short"])
        self.assertEqual(s["results"]["vram"]["8k"]["over_mib"], 257.0)

    def test_fast_smoke_fails_on_same_path(self):
        rc, s, _ = self.fast("fast-smoke", same_path=True)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "compare"))
        self.assertEqual(s["results"]["compare"]["short"]["paths"], {"ref": "ref", "cand": "ref", "ok": False})

    def test_fast_runs_fail_on_argmax_mismatch(self):
        for sub in FAST_RUNS[1:]:
            rc, s, _ = self.fast(sub, "--quick", argmax_bad=True)
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "argmax"), sub)
            self.assertTrue(any(not v["pass"] for v in s["results"]["argmax"].values()), sub)

    def test_fast_runs_fail_over_250ms(self):
        for sub in FAST_RUNS[1:]:
            rc, s, _ = self.fast(sub, "--quick", launch=250.5)
            self.assertEqual((rc, s["status"]), (1, "failed"), sub)
            self.assertIn("max_launch_ms 250.5 over 250", s["results"]["errors"][s["failed_step"]], sub)
        rc, s, _ = self.fast("fast-smoke", launch=250.0)
        self.assertEqual((rc, s["status"]), (0, "ok"))

    def test_fast_invariance_runs_five_windows_trees_and_both_starts(self):
        rc, s, d = self.fast("fast-invariance")
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        for start, n in (("below", 1920), ("across", 2020)):
            ref = os.path.join(d, "ref_" + start)
            self.assertTrue(has_run(self.argv(d, "ref_" + start), ["--max-new", "65"]))
            self.assertTrue(has_run(self.argv(d, "ref_" + start), ["--snap-at", str(n)]))
            for w in (1, 2, 4, 8, 16):
                a = self.argv(d, f"w{w}_{start}")
                for sub in (["--amd-window", str(w)], ["--snap-load", os.path.join(ref, "snapshot.q4snap")],
                            ["--amd-follow", ref], ["--amd-path", "fast"]):
                    self.assertTrue(has_run(a, sub), (w, sub))
            self.assertTrue(has_run(self.argv(d, "w1_again_" + start), ["--amd-window", "1"]))
            trees = [self.argv(d, f"tree_{t}_{start}") for t in "abc"]
            self.assertTrue(all(has_run(a, ["--amd-window", "8"]) for a in trees))
            self.assertEqual(len({a[a.index("--amd-tree") + 1] for a in trees}), 3)
            inv = s["results"]["invariance"][start]
            self.assertEqual((inv["all"]["positions"], len(inv["all"]["dirs"]), inv["determinism"]["pass"]), (64, 9, True))
        rc, s, _ = self.fast("fast-invariance", inv_diff=4)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "invariance"))
        diff = s["results"]["invariance"]["below"]["all"]["first_diff"]
        self.assertEqual((diff["pos"], diff["window"]), (1920, 4))

    def test_fast_replay_needs_2000_steps(self):
        rc, s, _ = self.fast("fast-replay", rounds=100)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "compare"))
        self.assertEqual(s["results"]["steps"], {"value": 1500, "min": 2000})
        self.assertIn("1500 steps", s["results"]["errors"]["compare"])

    def test_fast_replay_quick_skips_long_snapshots(self):
        rc, s, d = self.fast("fast-replay", "--quick")
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        self.assertEqual(sorted(s["results"]["compare"]), ["10k", "20k", "short"])
        self.assertEqual(s["results"]["steps"], {"value": 1260, "min": 200})
        self.assertFalse([n for n in self.names(s) if "128k" in n or "246k" in n or n.startswith("own_")])
        ref_a = os.path.join(d, "ref_a_10k")
        fast = self.argv(d, "fast_10k")
        for sub in (["--mode", "dflash2"], ["--max-new", "256"], ["--trace-sel", "--trace-draft"],
                    ["--amd-sel-from", ref_a], ["--amd-follow", ref_a], ["--snap-at", str(10240 + 240)]):
            self.assertTrue(has_run(fast, sub), sub)
        self.assertTrue(has_run(self.argv(d, "ref_b_10k"), ["--snap-at", str(10240 + 240)]))
        self.assertNotIn("--trace-sel", self.argv(d, "ref_b_10k"))
        self.assertTrue(has_run(self.argv(d, "ref_a_10k"), ["--trace-sel", "--trace-draft"]))
        self.assertTrue(s["results"]["draft"]["10k"]["pass"])

    def test_fast_replay_reports_overlap_without_judging_it(self):
        rc, s, d = self.fast("fast-replay", own_sel=True)
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(res["steps"], {"value": 2100, "min": 2000})
        self.assertEqual(sorted(res["sel_overlap"]), ["128k", "246k"])
        self.assertEqual((res["sel_overlap"]["128k"]["median"], res["sel_overlap"]["128k"]["records"]), (0.5, 2))
        self.assertTrue(res["own_compare"]["246k"]["pass"])
        own = self.argv(d, "own_246k")
        self.assertNotIn("--amd-sel-from", own)
        self.assertTrue(has_run(own, ["--max-seq", "262144"]))
        self.assertTrue(has_run(self.argv(d, "ref_a_246k"), ["--snap-at", "246000"]))

    def test_fast_replay_fails_on_draft(self):
        rc, s, _ = self.fast("fast-replay", "--quick", draft_bad=True)
        self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "draft"))
        self.assertEqual(s["results"]["draft"]["short"]["top_diff"], 140 * 7)

    def test_fast_kernels_stub_kind_is_reported_not_failed(self):
        rc, s, d = self.fast("fast-kernels", "--quick")
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(self.names(s), ["caps_engine", "caps_selftest", "caps", "selftest"])
        self.assertTrue(has_run(self.argv(d, "selftest"), ["--check", "r0,fpk,frames", "--quick"]))
        self.assertEqual(res["kinds"]["hc_down"], "not built")
        self.assertEqual(res["kinds"]["embed"]["tmac_s"], [0.5, 0.9])
        self.assertEqual(res["kinds"]["gdn_core"]["gdn_core_ms"], [1.0, 2.0, 3.0])
        self.assertEqual(res["kinds"]["gdn_core"]["stage_us"], 4.1)
        self.assertEqual(res["safe_ms"], {"value": 33.0, "source": "selftest.log"})
        rc, s, _ = self.fast("fast-kernels", kinds={**KINDS, "hc_down": {"built": False, "stub_abort": False,
                                                                           "pass": False}})
        self.assertEqual((rc, s["failed_step"]), (1, "selftest"))
        self.assertIn("fpk.hc_down", s["results"]["errors"])

    def test_fast_kernels_fails_over_250ms(self):
        for kinds, frames_ms, bad in (({**KINDS, "gdn_core": {**KIND_OK, "max_launch_ms": 250.5}}, 150.2, "fpk.gdn_core"),
                                      (KINDS, 250.5, "frames")):
            rc, s, _ = self.fast("fast-kernels", kinds=kinds, frames_ms=frames_ms)
            self.assertEqual((rc, s["status"], s["failed_step"]), (1, "failed", "selftest"))
            self.assertIn("max_launch_ms", s["results"]["errors"][bad])
        for over in ({"max_ulp": 1}, {"q_flips": 3}, {"invariant": False}):
            rc, s, _ = self.fast("fast-kernels", kinds={**KINDS, "embed": {**KIND_OK, **over}})
            self.assertEqual((rc, s["failed_step"]), (1, "selftest"), over)
            self.assertIn(next(iter(over)), s["results"]["errors"]["fpk.embed"])
        rc, s, _ = self.fast("fast-kernels", kinds={**KINDS, "embed": {**KIND_OK, "invariant": None}})
        self.assertEqual((rc, s["results"]["kinds"]["embed"]["invariant"]), (0, None))

    def test_fast_prefill_allows_same_path(self):
        rc, s, d = self.fast("fast-prefill", "--quick")
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(res["compare"]["2k"]["paths"], {"ref": "fast", "cand": "fast", "ok": True})
        self.assertEqual(sorted(res["snapdiff"]), ["2k"])
        self.assertFalse([n for n in self.names(s) if "20k" in n])
        pf, tf = self.argv(d, "pf_2k"), self.argv(d, "tf_2k")
        for sub in (["--pf-chunk", "2048"], ["--max-new", "1"], ["--snap-at", "2048"], ["--amd-path", "fast"]):
            self.assertTrue(has_run(pf, sub) and has_run(tf, sub), sub)
        self.assertTrue(has_run(tf, ["--amd-follow", os.path.join(d, "pf_2k"), "--amd-window", "1"]))
        self.assertNotIn("--amd-follow", pf)
        self.assertNotIn("--amd-path", self.argv(d, "ref_2k"))

    def test_fast_prefill_reports_nongemm_budget_and_ref_drift(self):
        rc, s, _ = self.fast("fast-prefill", nongemm=30.0)
        self.assertEqual((rc, s["status"], s["failed_step"]), (0, "ok", None))
        res = s["results"]
        self.assertEqual(sorted(res["compare"]), ["20k", "2k"])
        self.assertEqual(res["nongemm_2k"], {"value": 30.0, "against": 25.5, "meets_25p5": False, "source": "pf_2k.log"})
        self.assertEqual(res["nongemm_ms"]["20k"]["chunks"], [30.0] * 10)
        self.assertEqual(res["prefill_tok_s"]["2k"]["value"], 512000.0)
        self.assertEqual(res["prefill_tok_s"]["2k"]["against"], 12069)
        self.assertEqual(res["drift"]["snapdiff"]["sections"]["gdn_state"]["equal"], True)
        self.assertEqual(res["drift"]["compare"]["paths"], {"ref": "ref", "cand": "fast", "ok": True})

    def gate(self, sub, *argv, caps=("fast",)):
        R.TOOLS["eval_accuracy"] = self.double("acc", ACC, COUNTS={"base": {"int8": (150, 180), "int4": (149, 180)}})
        return self.run_cmd(sub, *argv, engine_exe=self.engine(caps=caps))

    def test_gate_a_path_fast_adds_flag_and_caps(self):
        rc, s, d = self.gate("gate-a", "--path", "fast")
        self.assertEqual((rc, s["status"], s["results"]["path"]), (0, "ok", "fast"))
        self.assertEqual(self.names(s)[:2], ["caps_engine", "caps"])
        for k in ("short_both", "short_hybrid_both", "long_both", "long_hybrid_both"):
            self.assertTrue(has_run(self.argv(d, k), ["--amd-path", "fast"]), k)
        rc, s, _ = self.gate("gate-a", "--path", "fast", caps=())
        self.assertEqual((rc, s["failed_step"]), (1, "caps"))
        self.assertIn("no fast", s["error"])
        rc, s, d = self.gate("gate-a")
        self.assertEqual((rc, s["results"]["path"]), (0, "ref"))
        self.assertNotIn("caps", self.names(s))
        self.assertNotIn("--amd-path", self.argv(d, "short_both"))

    def test_gate_b_path_fast_adds_flag_and_caps(self):
        rc, s, d = self.gate("gate-b", "--path", "fast")
        self.assertEqual((rc, s["status"], s["results"]["path"]), (0, "ok", "fast"))
        self.assertEqual(self.names(s)[:2], ["caps_engine", "caps"])
        for k in ("acc_int8", "acc_int4"):
            self.assertTrue(has_run(self.argv(d, k), ["--engine-arg=--amd-path", "--engine-arg", "fast"]), k)
        self.assertTrue(has_run(self.argv(d, "needle"), ["--amd-path", "fast"]))
        rc, s, _ = self.gate("gate-b", "--path", "fast", caps=())
        self.assertEqual((rc, s["failed_step"]), (1, "caps"))

    def test_path_is_only_for_gates(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            R.main(["r9", "--path", "fast", "--config", os.path.join(self.d, "none.json")])


class Preflight(Base):
    def stops(self, argv, drop=(), **cfg):
        path = os.path.join(self.d, "home.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**{k: v for k, v in self.cfg.items() if k not in drop}, **cfg}, f)
        with mock.patch.object(R, "BENCH_DIR", self.root), mock.patch("sys.stderr"):
            self.assertEqual(R.main(argv + ["--config", path]), 2)
        self.assertFalse(os.path.exists(self.root))

    def h2h_cfg(self, **kw):
        return {"engine_exe": self.double("engine", ""), "strata_launch_script": self.double("launch", ""),
                "strata_url": "http://127.0.0.1:1", "qwen4_url": "http://127.0.0.1:2", **kw}

    def test_h2h_bad_urls_stop_before_run(self):
        self.stops(["h2h"], **self.h2h_cfg(strata_url="https://127.0.0.1:1"))
        self.stops(["h2h"], **self.h2h_cfg(qwen4_url="http://localhost:2"))

    def test_mixed_plan_missing_output_path_stops_before_run(self):
        prof = os.path.join(self.d, "p.q4ep")
        open(prof, "wb").close()
        self.stops(["mixed-plan", "--profile", prof, "--share", "0.25"], drop=("mixed_trunk_gguf",))

    def test_h2h_non_string_url_stops_before_run(self):
        self.stops(["h2h"], **self.h2h_cfg(strata_url=5))

    def test_mixed_verify_bool_layers_stop_before_run(self):
        lay = os.path.join(self.d, "bool.json")
        with open(lay, "w") as f:
            json.dump([True], f)
        self.stops(["mixed-plan", "--verify", "--layers", lay], engine_exe=self.double("engine", ""))

    def test_mixed_verify_bad_layers_stop_before_run(self):
        for lay in (os.path.join(self.d, "none.json"), self.cfg["trunk_gguf"]):
            self.stops(["mixed-plan", "--verify", "--layers", lay], engine_exe=self.double("engine", ""))

    def test_experiments_without_ple_path_stops_before_run(self):
        self.stops(["experiments"], drop=("ple_gguf",), engine_exe=self.double("engine", ""),
                   selftest_exe=self.double("selftest", ""))

    def test_replay_missing_trace_dir_stops_before_run(self):
        self.stops(["replay", os.path.join(self.d, "a"), os.path.join(self.d, "b")])


if __name__ == "__main__":
    unittest.main()

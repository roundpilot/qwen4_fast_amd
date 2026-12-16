import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from tests.test_amd_gguf_inspect import make_gguf
from tools.amd import run as R


ORIG_COLLECT_ENV = R.collect_env


def child(code):
    return [sys.executable, "-c", code]


def make_exe(path, rc):
    if sys.platform == "win32":
        path += ".cmd"
        text = f"@exit /b {rc}\r\n"
    else:
        text = f"#!/bin/sh\nexit {rc}\n"
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


class ServeArgv(unittest.TestCase):
    def test_engine_cmd_round_trips_through_serve_parser(self):
        from tests.test_serve_amd_greedy import run_main
        for name in ("My Dir", "o'brien", "it's a 'dir", "'lead", "tr'ail'", "caf\u00e9 \u65e5\u672c's \u00fcber"):
            base = os.path.join(tempfile.gettempdir(), name)
            cfg = {"engine_exe": os.path.join(base, "q4 amd.exe"), "trunk_gguf": os.path.join(base, "m's.gguf"),
                   "ple_gguf": os.path.join(base, "p.gguf"), "dflash": os.path.join(base, "d f.gguf"),
                   "tokenizer_dir": base, "qwen4_url": "http://127.0.0.1:18080"}
            argv = R._serve_argv(cfg, "trunk_gguf", 65536)(False)
            line = argv[argv.index("--engine-cmd") + 1]
            cmd, _ = run_main(["--engine-cmd", line])
            self.assertEqual(cmd, R._engine(cfg) + ["--max-seq", "65536", "--kv", "int4", "--serve-stdin"], name)

    def test_engine_cmd_round_trips_bare_apostrophe_args(self):
        from tests.test_serve_amd_greedy import run_main
        for exe in ("'ab'", "'ab", "ab'", "'a b'", "\u00e9'x'"):
            cfg = {"engine_exe": exe, "trunk_gguf": "m.gguf", "ple_gguf": "p.gguf", "dflash": "d.gguf",
                   "tokenizer_dir": ".", "qwen4_url": "http://127.0.0.1:18080"}
            argv = R._serve_argv(cfg, "trunk_gguf", 65536)(False)
            cmd, _ = run_main(["--engine-cmd", argv[argv.index("--engine-cmd") + 1]])
            self.assertEqual(cmd[0], exe)


class ServeArgvNt(unittest.TestCase):
    CFG = {"engine_exe": "C:\\My Dir\\q4 amd.exe", "trunk_gguf": "C:\\m's\\t.gguf", "ple_gguf": "p.gguf",
           "dflash": "d f.gguf", "tokenizer_dir": ".", "qwen4_url": "http://127.0.0.1:18080"}

    def test_nt_quoting_round_trips_through_serve_nt_parser(self):
        from tests.test_serve_amd_greedy import run_main
        from tools import serve

        class NtOs:
            name = "nt"

            def __getattr__(self, k):
                return getattr(os, k)

        with mock.patch.object(R.os, "name", "nt"):
            argv = R._serve_argv(self.CFG, "trunk_gguf", 65536)(False)
            want = R._engine(self.CFG, "trunk_gguf") + ["--max-seq", "65536", "--kv", "int4", "--serve-stdin"]
        line = argv[argv.index("--engine-cmd") + 1]
        self.assertTrue(line.startswith('"'))
        with mock.patch.object(serve, "os", NtOs()):
            got, _ = run_main(["--engine-cmd", line])
        self.assertEqual(got, want)

    def test_nt_double_quote_argument_rejected(self):
        cfg = {**self.CFG, "engine_exe": 'C:\\a"b.exe'}
        with mock.patch.object(R.os, "name", "nt"):
            with self.assertRaises(ValueError):
                R._serve_argv(cfg, "trunk_gguf", 65536)


class T(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        self.root = os.path.join(self.d, "bench")
        p = mock.patch.object(R, "collect_env", return_value={"fake": True})
        p.start()
        self.addCleanup(p.stop)

    def summary(self, run):
        with open(os.path.join(run.dir, "summary.json"), encoding="utf-8") as f:
            return json.load(f)

    def new(self, name="t"):
        return R.Run(name, {"k": "v"}, root=self.root)

    def cfg_file(self, **kw):
        path = os.path.join(self.d, "home.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(kw, f)
        return path

    def test_missing_config_key_named(self):
        path = self.cfg_file(engine_exe=__file__)
        with self.assertRaises(ValueError) as c:
            R.load_config(path, ["engine_exe", "trunk_gguf"])
        self.assertIn("config key 'trunk_gguf'", str(c.exception))

    def test_missing_file_named(self):
        path = self.cfg_file(trunk_gguf=os.path.join(self.d, "nope.gguf"))
        with self.assertRaises(ValueError) as c:
            R.load_config(path, ["trunk_gguf"])
        self.assertIn("config key 'trunk_gguf'", str(c.exception))
        self.assertFalse(os.path.exists(self.root))

    def test_path_with_spaces_and_unicode(self):
        sub = os.path.join(self.d, "mój model")
        os.makedirs(sub)
        gg = os.path.join(sub, "a b.gguf")
        open(gg, "wb").close()
        cfg = R.load_config(self.cfg_file(trunk_gguf=gg), ["trunk_gguf"])
        self.assertEqual(cfg["trunk_gguf"], gg)
        r = self.new()
        res = r.step("echo", child("import sys;print(sys.argv[1])") + [cfg["trunk_gguf"]], 30)
        with open(res.log_path, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), gg)

    def test_run_dir_name_and_files(self):
        r = self.new("smoke")
        self.assertRegex(os.path.basename(r.dir), r"^smoke-\d{8}-\d{6}$")
        for n in ("config.json", "env.json"):
            self.assertTrue(os.path.isfile(os.path.join(r.dir, n)))

    def test_step_logs_captured(self):
        r = self.new()
        res = r.step("hi", child("print('hello')"), 30)
        self.assertEqual(res.rc, 0)
        for p in (res.log_path, os.path.join(r.dir, "run.log")):
            with open(p, encoding="utf-8") as f:
                self.assertIn("hello", f.read())
        r.finish({"x": 1})
        s = self.summary(r)
        self.assertEqual((s["status"], s["results"], s["name"]), ("ok", {"x": 1}, "t"))
        self.assertEqual(s["steps"][0]["name"], "hi")

    def test_failed_required_step_writes_summary(self):
        r = self.new()
        with self.assertRaises(R.StepFailed):
            r.step("bad", child("import sys;sys.exit(3)"), 30, required=True)
        s = self.summary(r)
        self.assertEqual((s["status"], s["failed_step"]), ("failed", "bad"))
        self.assertEqual(s["steps"][0]["rc"], 3)

    def test_optional_step_failure_is_not_fatal(self):
        r = self.new()
        self.assertEqual(r.step("bad", child("import sys;sys.exit(3)"), 30).rc, 3)
        r.finish({})
        self.assertEqual(self.summary(r)["status"], "ok")

    def test_timeout_kills_child_and_fails(self):
        r = self.new()
        pidfile = os.path.join(self.d, "pid")
        code = f"import os,time;open({pidfile!r},'w').write(str(os.getpid()));time.sleep(30)"
        t0 = time.time()
        with self.assertRaises(R.StepFailed):
            r.step("slow", child(code), 1)
        self.assertLess(time.time() - t0, 20)
        s = self.summary(r)
        self.assertEqual((s["status"], s["failed_step"]), ("failed", "slow"))
        with open(pidfile) as f:
            pid = int(f.read())
        if sys.platform == "win32":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
            self.assertNotIn(str(pid), out)
        else:
            with self.assertRaises(OSError):
                os.kill(pid, 0)

    def test_timeout_stops_grandchild(self):
        beat = os.path.join(self.d, "beat")
        kid = f"import time\nfor _ in range(100):\n    open({beat!r}, 'a').write('x')\n    time.sleep(0.1)"
        code = (f"import os,subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c',{kid!r}])\n"
                f"while not (os.path.exists({beat!r}) and os.path.getsize({beat!r})):\n    time.sleep(0.05)\n"
                "time.sleep(30)")
        r, t0 = self.new(), time.time()
        with self.assertRaises(R.StepFailed):
            r.step("slow", child(code), 8)
        self.assertLess(time.time() - t0, 16)
        n = os.path.getsize(beat)
        self.assertGreater(n, 0)
        time.sleep(0.8)
        self.assertEqual(os.path.getsize(beat), n)

    def test_served_done_does_not_name_server_step(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        srv = ("import http.server as h\nclass H(h.BaseHTTPRequestHandler):\n"
               "    def do_GET(self):\n        self.send_response(200)\n        self.send_header('Content-Length','2')\n"
               "        self.end_headers()\n        self.wfile.write(b'{}')\n    def log_message(self,*a): pass\n"
               f"h.HTTPServer(('127.0.0.1',{port}),H).serve_forever()")
        with self.assertRaises(RuntimeError):
            with self.new() as r:
                with R._served(r, "srv", child(srv), f"http://127.0.0.1:{port}"):
                    pass
                raise RuntimeError("later")
        self.assertIsNone(self.summary(r)["failed_step"])

    def test_served_body_exception_stops_server_and_propagates(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        srv = ("import http.server as h\nclass H(h.BaseHTTPRequestHandler):\n"
               "    def do_GET(self):\n        self.send_response(200)\n        self.send_header('Content-Length','2')\n"
               "        self.end_headers()\n        self.wfile.write(b'{}')\n    def log_message(self,*a): pass\n"
               f"h.HTTPServer(('127.0.0.1',{port}),H).serve_forever()")
        url = f"http://127.0.0.1:{port}"
        with self.assertRaises(RuntimeError) as cm:
            with self.new() as r:
                with R._served(r, "srv", child(srv), url):
                    raise RuntimeError("body boom")
        self.assertIn("body boom", str(cm.exception))
        self.assertFalse(R._answers(url))
        self.assertIsNotNone(self.summary(r)["steps"][0]["rc"])

    def test_served_start_failure_names_step(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with self.assertRaises(RuntimeError):
            with self.new() as r, R._served(r, "srv", child("import sys;sys.exit(1)"), f"http://127.0.0.1:{port}"):
                pass
        self.assertEqual(self.summary(r)["failed_step"], "srv")

    def test_hip_r0_skips_noise_and_launches_script(self):
        exe = os.path.join(self.d, "selftest.py")
        with open(exe, "w") as f:
            f.write("import json\nprint('noise')\nprint('{bad')\nprint(json.dumps({'check': 'R0', 'pass': True}))\n")
        self.assertEqual(R._hip_r0(exe), {"check": "R0", "pass": True})

    def test_exception_still_writes_summary(self):
        with self.assertRaises(RuntimeError):
            with self.new() as r:
                r.step("ok", child("pass"), 30)
                raise RuntimeError("boom")
        s = self.summary(r)
        self.assertEqual(s["status"], "failed")
        self.assertIn("boom", s["error"])

    def test_keyboard_interrupt_writes_summary(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.new() as r:
                raise KeyboardInterrupt
        self.assertEqual(self.summary(r)["status"], "failed")

    def test_second_run_gets_new_directory(self):
        with mock.patch.object(R.time, "strftime", return_value="20260101-000000"):
            a, b = self.new(), self.new()
        self.assertNotEqual(a.dir, b.dir)

    def test_check_model_reports_q4_0_table(self):
        gg = os.path.join(self.d, "m.gguf")
        make_gguf(gg, [("per_layer_token_embd.weight", 2, [128, 4], 72 * 4)])
        cfg = {"trunk_gguf": gg, "ple_gguf": gg, "gguf_check_exe": make_exe(os.path.join(self.d, "chk"), 0),
               "python": sys.executable}
        with self.new("check-model") as r:
            R.cmd_check_model(r, cfg)
        s = self.summary(r)
        self.assertEqual(s["status"], "ok")
        self.assertEqual(s["results"]["ple_status"], "needs_q4_0")
        self.assertIn("expert_types", s["results"])
        self.assertEqual(len(s["results"]["sha256"]["trunk_gguf"]), 64)

    def test_check_model_fails_on_loader_error(self):
        gg = os.path.join(self.d, "m.gguf")
        make_gguf(gg, [("per_layer_token_embd.weight", 20, [128, 4], 72 * 4)])
        cfg = self.cfg_file(trunk_gguf=gg, ple_gguf=gg, python=sys.executable,
                            gguf_check_exe=make_exe(os.path.join(self.d, "chk"), 1))
        with mock.patch.object(R, "BENCH_DIR", self.root):
            self.assertEqual(R.main(["check-model", "--config", cfg]), 1)
        (name,) = os.listdir(self.root)
        with open(os.path.join(self.root, name, "summary.json")) as f:
            s = json.load(f)
        self.assertEqual((s["status"], s["failed_step"]), ("failed", "trunk_loader"))

    def test_local_requires_http_loopback(self):
        self.assertEqual(R._local("http://127.0.0.1:8080"), 8080)
        for bad in ("https://127.0.0.1:8080", "ftp://127.0.0.1:8080", "http://localhost:8080", "http://127.0.0.1", ""):
            with self.assertRaises(ValueError, msg=bad):
                R._local(bad)

    def test_local_rejects_non_string(self):
        for bad in (5, None, ["http://127.0.0.1:1"]):
            with self.assertRaises(ValueError):
                R._local(bad)

    def test_main_names_missing_key_before_any_step(self):
        cfg = self.cfg_file(python=sys.executable)
        with mock.patch.object(R, "BENCH_DIR", self.root), mock.patch("sys.stderr"):
            self.assertEqual(R.main(["check-model", "--config", cfg]), 2)
        self.assertFalse(os.path.exists(self.root))

    def test_env_has_hashes_and_commit(self):
        exe = os.path.join(self.d, "e.bin")
        with open(exe, "wb") as f:
            f.write(b"abc")
        ps = {"os": "Win", "cpu": "Ryzen", "ram_total_mb": 1, "ram_free_mb": 1,
              "gpus": [{"name": "RX", "driver": "1", "display": False}]}
        with mock.patch.object(R, "_ps_json", return_value=ps), \
                mock.patch.object(R, "_git_head", return_value="deadbeef"), \
                mock.patch.object(R, "query_gpu_mem_mib", return_value=512):
            env = ORIG_COLLECT_ENV({"engine_exe": exe, "dflash": 5, "gate_b": {}})
        self.assertEqual(env["git_head"], "deadbeef")
        self.assertEqual(env["files"]["engine_exe"]["size"], 3)
        self.assertEqual(env["files"]["engine_exe"]["sha256"],
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertEqual((env["gpu_mem_mib_idle"], env["gpus"][0]["name"]), (512, "RX"))

    def test_env_hashes_iq3_gguf(self):
        iq3 = os.path.join(self.d, "iq3.gguf")
        with open(iq3, "wb") as f:
            f.write(b"abc")
        with mock.patch.object(R, "_ps_json", return_value=None), mock.patch.object(R, "_git_head", return_value=None), \
                mock.patch.object(R, "query_gpu_mem_mib", return_value=None):
            env = ORIG_COLLECT_ENV({"iq3_gguf": iq3})
        self.assertEqual(env["files"]["iq3_gguf"], {"path": iq3, "size": 3,
                                                    "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"})


if __name__ == "__main__":
    unittest.main()

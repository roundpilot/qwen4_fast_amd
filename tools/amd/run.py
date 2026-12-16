import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import namedtuple

from tools.amd import gguf_inspect, offline, trace, tree_oracle
from tools.gpu_mem import query_gpu_mem_mib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH_DIR = os.path.join(REPO, "benchmarks", "a2a_rx7900xtx_heretic_v3")
HASHED = ("engine_exe", "selftest_exe", "gguf_check_exe", "trunk_gguf", "ple_gguf", "dflash",
          "llama_server_exe", "llama_quantize_exe", "mixed_trunk_gguf")

TOOLS = {n: os.path.join(REPO, "tools", n + ".py") for n in
         ("eval_accuracy", "eval_longctx", "eval_kld", "bench_a2a_strata", "bench_standard_v1_a2a", "serve")}
ENGINE_KEYS = ["engine_exe", "trunk_gguf", "ple_gguf", "dflash"]
SAME = "same file"
STEP_S, LONG_S, LOAD_S, POLL_S = 3600, 12 * 3600, 900, 0.25
GATE_B = {"max_fewer_fast": 2, "max_fewer_lighter": 4, "top1_min_pct": 96.0, "kld_max": 0.03}
STRATA_RANGE = {"decode": (171, 224), "prefill": (2000, 2430)}

StepResult = namedtuple("StepResult", "rc log_path seconds")


# selftest_amd exits 0 all pass, 1 some check failed; 2 is bad arguments or an unknown check
SELFTEST_RC = (0, 1)


class StepFailed(Exception):
    pass


def load_config(path, required):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    for k in required:
        v = cfg.get(k)
        if not v:
            raise ValueError(f"config key '{k}': missing or empty")
        if not isinstance(v, str) or not os.path.exists(v):
            raise ValueError(f"config key '{k}': no such file or directory: {v}")
    return cfg


def _ps_json(script):
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30).stdout
        return json.loads(out)
    except Exception:
        return None


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


_PS_ENV = (
    "$o=Get-CimInstance Win32_OperatingSystem;$c=Get-CimInstance Win32_Processor|Select-Object -First 1;"
    "[pscustomobject]@{os=\"$($o.Caption) $($o.BuildNumber)\";cpu=$c.Name;"
    "ram_total_mb=[int]($o.TotalVisibleMemorySize/1024);ram_free_mb=[int]($o.FreePhysicalMemory/1024);"
    "gpus=@(Get-CimInstance Win32_VideoController|ForEach-Object{[pscustomobject]@{name=$_.Name;"
    "driver=$_.DriverVersion;display=($_.CurrentHorizontalResolution -gt 0)}})}|ConvertTo-Json -Depth 3 -Compress"
)


def _hip_r0(exe):
    try:
        out = subprocess.run(_launch(exe) + ["--check", "r0"], capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and str(d.get("check", "")).lower() == "r0":
                return d
    except Exception:
        pass
    return None


def collect_env(config):
    env = dict(_ps_json(_PS_ENV) or {})
    env["git_head"] = _git_head()
    env["files"] = {}
    for k in HASHED:
        v = config.get(k)
        if isinstance(v, str) and os.path.isfile(v):
            env["files"][k] = {"path": v, "size": os.path.getsize(v), "sha256": gguf_inspect.sha256_file(v)}
    if config.get("selftest_exe"):
        env["hip_r0"] = _hip_r0(config["selftest_exe"])
    env["gpu_mem_mib_idle"] = query_gpu_mem_mib()
    return env


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


class Run:
    def __init__(self, name, config, root=None):
        self.name, self.steps, self.done, self.current, self.status = name, [], False, None, None
        root = root or BENCH_DIR
        base = os.path.join(root, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
        self.dir, n = base, 1
        while True:
            try:
                os.makedirs(self.dir)
                break
            except FileExistsError:
                n += 1
                self.dir = f"{base}-{n}"
        self.run_log = os.path.join(self.dir, "run.log")
        self._lock = threading.Lock()
        _dump(os.path.join(self.dir, "config.json"), config)
        _dump(os.path.join(self.dir, "env.json"), collect_env(config))

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is not None:
            self._fail(None, "interrupted" if et is KeyboardInterrupt else f"{et.__name__}: {ev}")
        return False

    def _write(self, status, failed_step=None, results=None, error=None):
        s = {"name": self.name, "status": status, "failed_step": failed_step, "steps": self.steps,
             "results": results or {}}
        if error:
            s["error"] = error
        _dump(os.path.join(self.dir, "summary.json"), s)
        self.done, self.status = True, status

    def _fail(self, step, error=None):
        if not self.done:
            self._write("failed", step or self.current, error=error)

    def finish(self, results, failed=None, error=None):
        self._write("failed" if failed else "ok", failed, results, error)

    def _tee(self, pipe, log):
        for line in pipe:
            log.write(line)
            with self._lock:
                with open(self.run_log, "a", encoding="utf-8") as f:
                    f.write(line)

    def step(self, step_name, argv, timeout_s, env=None, required=False, ok_rc=None):
        self.current = step_name
        log_path = os.path.join(self.dir, f"{step_name}.log")
        t0 = time.time()
        timed_out = False
        with open(log_path, "w", encoding="utf-8", buffering=1) as log:
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1,
                                 env={**os.environ, "PYTHONUTF8": "1", **(env or {})},
                                 start_new_session=os.name != "nt")
            t = threading.Thread(target=self._tee, args=(p.stdout, log), daemon=True)
            t.start()
            try:
                p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if p.poll() is None:
                    _stop_tree(p)
                t.join(5)
                p.stdout.close()
        res = StepResult(p.returncode, log_path, round(time.time() - t0, 2))
        self.steps.append({"name": step_name, "rc": res.rc, "seconds": res.seconds, "log": os.path.basename(log_path),
                           "timed_out": timed_out})
        self.current = None
        if timed_out or (res.rc not in ok_rc if ok_rc else required and res.rc != 0):
            err = f"timeout after {timeout_s}s" if timed_out else f"rc {res.rc}"
            self._fail(step_name, err)
            raise StepFailed(step_name, err)
        return res

    def call(self, step_name, fn):
        self.current = step_name
        log_path = os.path.join(self.dir, f"{step_name}.log")
        t0 = time.time()
        out = fn()
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"{out!r}\n")
        self.steps.append({"name": step_name, "rc": 0, "seconds": round(time.time() - t0, 2),
                           "log": os.path.basename(log_path), "timed_out": False})
        self.current = None
        return out


def _check_model(run, cfg):
    def listing(key, file, ple):
        info = gguf_inspect.read_gguf(cfg[key])
        if ple:
            info["ple"] = gguf_inspect.check_ple(info)
        _dump(os.path.join(run.dir, file), info)
        return info

    trunk = run.call("inspect_trunk", lambda: listing("trunk_gguf", "trunk_listing.json", False))
    ple = run.call("inspect_ple", lambda: listing("ple_gguf", "ple_listing.json", True))["ple"]
    run.step("trunk_loader", [cfg["gguf_check_exe"], cfg["trunk_gguf"]], 600, required=True)
    sums = run.call("sha256", lambda: {k: gguf_inspect.sha256_file(cfg[k]) for k in ("trunk_gguf", "ple_gguf")})
    names = lambda t: [gguf_inspect.TYPES.get(x, (f"type_{x}",))[0] for x in t]
    return {"ple_status": ple["status"], "ple": ple, "sha256": sums,
            "expert_types": {str(n): names(t) for n, t in gguf_inspect.expert_types(trunk).items()}}


def cmd_check_model(run, cfg, args=None):
    run.finish(_check_model(run, cfg))


def _launch(path):
    ext = os.path.splitext(path)[1].lower()
    return {".py": [sys.executable, path], ".ps1": ["powershell", "-NoProfile", "-File", path],
            ".cmd": ["cmd", "/c", path], ".bat": ["cmd", "/c", path]}.get(ext, [path])


def _engine_files(cfg, model="trunk_gguf"):
    return ["--model", cfg[model], "--ple-gguf", cfg["ple_gguf"], "--dflash", cfg["dflash"]]


def _engine(cfg, model="trunk_gguf"):
    return _launch(cfg["engine_exe"]) + _engine_files(cfg, model)


def _tool(cfg, name, *args):
    return [cfg.get("python") or sys.executable, TOOLS[name], *args]


def _longctx(cfg, model, *args):
    return _tool(cfg, "eval_longctx", "--bin", cfg["engine_exe"], "--model-dir", cfg["tokenizer_dir"], *args,
                 *_engine_files(cfg, model))


def _grep(path, prefix):
    with open(path, encoding="utf-8", errors="replace") as f:
        return [ln.strip() for ln in f if ln.strip().startswith(prefix)]


_RATE = re.compile(r"\[(\w+)\]\s+\d+ tokens \| ([\d.]+) tok/s(?: \| avg_accept=([\d.]+))? \| prefill=([\d.]+) tok/s")


def _rates(path, tag):
    ms = [_RATE.match(ln) for ln in _grep(path, f"[{tag}]")]
    return [{"tok_s": float(m[2]), "avg_accept": float(m[3]) if m[3] else None, "prefill_tok_s": float(m[4])}
            for m in ms if m]


def _ids(path, key):
    return [[int(x) for x in ln.split(":", 1)[1].split(",") if x.strip()] for ln in _grep(path, key + ":")]


_TOK = ("import json,sys\nsys.path.insert(0,sys.argv[1])\n"
        "from eval_accuracy import load_tokenizer,format_chat,get_stop_ids\n"
        "t=load_tokenizer(sys.argv[2])\n"
        "with open(sys.argv[3],encoding='utf-8') as f: ps=json.load(f)\n"
        "ids=[t.encode(format_chat(t,p),add_special_tokens=False) for p in ps]\n"
        "with open(sys.argv[4],'w') as f: json.dump({'ids':ids,'stop_ids':get_stop_ids(t)},f)\n")


def _tokenize(run, cfg, name, texts):
    src, out, ids = (os.path.join(run.dir, name + x) for x in (".prompts.json", ".tok.json", ".ids"))
    _dump(src, texts)
    run.step(name, [cfg.get("python") or sys.executable, "-c", _TOK, os.path.join(REPO, "tools"),
                    cfg["tokenizer_dir"], src, out], 600, required=True)
    with open(out, encoding="utf-8") as f:
        tok = json.load(f)
    with open(ids, "w", encoding="utf-8") as f:
        f.writelines(",".join(map(str, t)) + "\n" for t in tok["ids"])
    return ids, tok["stop_ids"]


def _suite():
    from tools import bench_a2a_strata
    return bench_a2a_strata


def _checks(logs):
    checks = {}
    for res in logs:
        for ln in _grep(res.log_path, "{"):
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if isinstance(d, dict) and "check" in d:
                checks[str(d["check"]).lower()] = {**d, "source": os.path.basename(res.log_path)}
    return checks


def _selftest(run, name, argv, timeout_s):
    res = run.step(name, argv, timeout_s, ok_rc=SELFTEST_RC)
    emitted = _checks([res])
    # rc 1 means a check failed; all passing with rc 1 is a teardown failure
    if res.rc == 1 and emitted and all(c.get("pass") is True for c in emitted.values()):
        run._fail(name, "rc 1")
        raise StepFailed(name, "rc 1")
    return res


def _risk_finish(run, checks, failed):
    kern = [(c["metrics"]["longest_kernel_ms"], k, c["source"]) for k, c in checks.items()
            if isinstance(c.get("metrics"), dict) and isinstance(c["metrics"].get("longest_kernel_ms"), (int, float))]
    top = max(kern, default=None)
    run.finish({"checks": checks, "longest_kernel_ms": dict(zip(("value", "check", "source"), top)) if top else None},
               failed=failed)


def cmd_risk(run, cfg, args):
    exe, minutes = _launch(cfg["selftest_exe"]), 2 if args.quick else 30
    logs = [_selftest(run, "selftest", exe + ["--check", "r0,r1,r2,r3a,r3b,r4,r5,r11"], STEP_S)]
    checks = _checks(logs)
    if checks.get("r0", {}).get("pass") is not True:
        return _risk_finish(run, checks, "r0")
    logs.append(_selftest(run, "selftest_r1b", exe + ["--check", "r1b", "--minutes", str(minutes)], minutes * 60 + 900))
    checks = _checks(logs)
    bad = [k for k in ("r1b", "r3a", "r5", "r11") if checks.get(k, {}).get("pass") is not True]
    _risk_finish(run, checks, bad[0] if bad else None)


def _pf_chunk_max(path, prompt_no):
    cur, best = 0, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = re.match(r"--- \[(\d+)/", ln.strip())
            cur = int(m[1]) if m else cur
            m = re.search(r"\[pf-chunk\].*\bms=([\d.]+)", ln)
            if m and cur == prompt_no:
                best = max(best or 0.0, float(m[1]))
    return best


def cmd_ref_smoke(run, cfg, args):
    ids, _ = _tokenize(run, cfg, "suite_tok", [p["prompt"] for p in _suite().build_16_prompts()])
    short = _engine(cfg) + ["--max-seq", "65536", "--max-new", "128"]
    d = {k: os.path.join(run.dir, k) for k in ("d1", "d2", "d3")}
    for k in d:
        os.makedirs(d[k])
    traced = lambda k, mode: run.step(k, short + ["--ids-file", ids, "--mode", mode, "--trace", d[k], "--trace-u"],
                                      STEP_S, required=True)
    r1 = traced("d1", "nospec")
    traced("d2", "nospec")
    det = run.call("compare_d1_d2", lambda: trace.compare(trace.read_trace(d["d1"]), trace.read_trace(d["d2"]), True))
    with open(ids, encoding="utf-8") as f:
        first = f.readline().strip()
    r0 = run.step("untraced", short + ["--ids", first, "--mode", "nospec"], STEP_S, required=True)
    a, b = _ids(r0.log_path, "ALL_NOSPEC_IDS"), _ids(r1.log_path, "ALL_NOSPEC_IDS")
    neutral = bool(a and b) and a[0] == b[0]
    traced("d3", "hybrid")
    st = run.call("stats_d3", lambda: trace.round_stats(trace.read_trace(d["d3"])))
    prof = os.path.join(run.dir, "heretic_v3.q4ep")
    run.step("profile", _engine(cfg) + ["--max-seq", "262144", "--max-new", "128", "--ids-file", ids, "--mode", "nospec",
                                        "--dump-expert-profile", prof], STEP_S, required=True)
    sh = run.step("shape", _longctx(cfg, "trunk_gguf", "--lengths", "65536,131072,246000", "--max-seq", "262144",
                                    "--kv", "int4", "--mode", "nospec", "--debug=true"), LONG_S)
    rates = {lab: {"decode_tok_s": r["tok_s"], "prefill_tok_s": r["prefill_tok_s"], "source": "shape.log",
                   "label": "reference, shape only"}
             for lab, r in zip(("64k", "128k", "246k"), _rates(sh.log_path, "NOSPEC"))}
    src = "d3/steps.jsonl"
    run.finish({"determinism": {**det, "source": "compare_d1_d2.log"},
                "trace_neutral": {"pass": neutral, "source": ["untraced.log", "d1.log"]},
                "u_mean": {"value": st["u_mean"], "source": src}, "conf_hist": {"value": st["conf_hist"], "source": src},
                "tokens_per_round": {"value": st["tokens_per_round"], "source": src},
                "expert_profile": os.path.basename(prof), "reference_rates": rates,
                "longest_kernel_ms": {"value": _pf_chunk_max(sh.log_path, 3), "source": "shape.log"}},
               failed="compare_d1_d2" if not det["pass"] else "untraced" if not neutral else
               "shape" if sh.rc or len(rates) != 3 else None)


def cmd_r9(run, cfg, args):
    bench = _suite()
    ps = [p for p in bench.build_16_prompts() if p["category"] in ("prose", "code")]
    ps += [p for p in bench.build_long_prompts(["128k"]) if p["id"] == "code_128k"]
    ids, stops = _tokenize(run, cfg, "r9_tok", [p["prompt"] for p in ps])
    res = run.step("r9", _engine(cfg) + ["--max-seq", "262144", "--max-new", "512", "--mode", "hybrid", "--ids-file", ids,
                                         "--stop-ids", ",".join(map(str, stops))], LONG_S, required=True)
    by = {}
    for p, r in zip(ps, _rates(res.log_path, "HYBRID")):
        cat = {"prose": "chat", "code": "code"}.get(p["category"], p["id"])
        by.setdefault(cat, []).append(r["avg_accept"])
    avg = {c: {"value": round(statistics.mean(v), 3), "source": "r9.log"} for c, v in by.items()}
    chat, code = (avg.get(k, {}).get("value") for k in ("chat", "code"))
    trigger = None if chat is None or code is None else "mtp_primary" if chat < 1.8 else \
        "none" if chat >= 2.2 and code >= 3.0 else "mtp_phase2"
    run.finish({"avg_accept": avg, "trigger": trigger})


def _path(run, cfg, args):
    # --path fast: the same runs on the fast path, once the build says it has one
    if args.path != "fast":
        return []
    _caps(run, cfg, ["fast"], [])
    return FAST


def cmd_gate_a(run, cfg, args):
    fp = _path(run, cfg, args)
    bench = _suite()
    prose = next(p["prompt"] for p in bench.build_16_prompts() if p["category"] == "prose")
    # about 10K and 20K tokens at ~216 tokens per module
    texts = [prose] + [bench._build_codebase_context(n) + "\n\n" + bench._LONG_QUESTIONS["code"] for n in (46, 92)]
    ids, _ = _tokenize(run, cfg, "gate_a_tok", texts)
    runs = {}
    for mode in ("hybrid-both", "both"):
        k = "short_" + mode.replace("-", "_")
        runs[k] = (run.step(k, _engine(cfg) + ["--max-seq", "65536", "--max-new", "128", "--ids-file", ids,
                                               "--mode", mode, *fp], STEP_S), len(texts))
    for mode in ("hybrid-both", "both"):
        k = "long_" + mode.replace("-", "_")
        runs[k] = (run.step(k, _longctx(cfg, "trunk_gguf", "--lengths", "131072,246000,500000", "--max-seq", "524288",
                                        "--kv", "int4", "--mode", mode, *fp), LONG_S), 3)
    parity = {}
    for k, (res, n) in runs.items():
        lines = _grep(res.log_path, "[PARITY]")
        parity[k] = {"lines": lines, "expected": n, "source": k + ".log",
                     "pass": res.rc == 0 and len(lines) == n and all("0-DIFF PASS" in ln for ln in lines)}
    bad = [k for k, p in parity.items() if not p["pass"]]
    run.finish({"path": args.path, "parity": parity}, failed=bad[0] if bad else None)


def _baseline(d):
    try:
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        raise ValueError(f"--baseline {d}: no readable summary.json")
    r = s.get("results") or {}
    if s.get("name") != "gate-b" or s.get("status") != "ok" or r.get("track") != SAME or "solved" not in r:
        raise ValueError(f"--baseline {d}: not a passed same-file gate-b run")
    return r


def _gate_b_keys(a):
    if a.track == SAME:
        return ENGINE_KEYS + ["tokenizer_dir"]
    if not a.baseline:
        raise ValueError("gate-b --track needs --baseline <same-file gate-b run directory>")
    a.baseline_results = _baseline(a.baseline)
    return ENGINE_KEYS + ["tokenizer_dir", "mixed_trunk_gguf"]


def _engine_args(argv):
    out = []
    for x in argv:
        out += [f"--engine-arg={x}"] if x.startswith("--") else ["--engine-arg", x]
    return out


def _accuracy(run, cfg, model, kv, fp):
    k = "acc_" + kv
    res = run.step(k, _tool(cfg, "eval_accuracy", "--suite", "all", "--configs", "CUSTOM", "--mode", "hybrid",
                            "--bin", cfg["engine_exe"], "--tokenizer", cfg["tokenizer_dir"],
                            "--out-prefix", os.path.join(run.dir, k),
                            *_engine_args(_engine_files(cfg, model) + ["--max-seq", "65536", "--kv", kv, *fp])),
                   LONG_S, required=True)
    out = {}
    for ln in _grep(res.log_path, "=> CUSTOM:"):
        m = re.search(r"(pass@1|accuracy) = (\d+)/(\d+)", ln)
        if m:
            out["humaneval" if m[1] == "pass@1" else "gsm8k"] = {"solved": int(m[2]), "total": int(m[3]),
                                                                  "source": k + ".log"}
    if set(out) != {"humaneval", "gsm8k"}:
        raise RuntimeError(f"{k}.log: missing suite result")
    return out


def cmd_gate_b(run, cfg, args):
    fp = _path(run, cfg, args)
    g, mixed = {**GATE_B, **cfg.get("gate_b", {})}, args.track != SAME
    model = "mixed_trunk_gguf" if mixed else "trunk_gguf"
    solved = {kv: _accuracy(run, cfg, model, kv, fp) for kv in ("int8", "int4")}
    fast = {}
    for s in ("humaneval", "gsm8k"):
        fewer = solved["int8"][s]["solved"] - solved["int4"][s]["solved"]
        fast[s] = {"fewer": fewer, "max_fewer": g["max_fewer_fast"], "pass": fewer <= g["max_fewer_fast"],
                   "source": ["acc_int8.log", "acc_int4.log"]}
    nd = run.step("needle", _longctx(cfg, model, "--depth", "0.5", "--lengths", "256000,500000", "--max-seq", "524288",
                                     "--kv", "int4", *fp), LONG_S)
    hits = [re.match(r"Needle: (\d+)/(\d+)", ln) for ln in _grep(nd.log_path, "Needle:")]
    found = int(hits[-1][1]) if hits and hits[-1] else 0
    results = {"track": args.track, "path": args.path, "solved": solved, "int4_vs_int8": fast,
               "needle": {"found": found, "total": 2, "pass": found == 2, "source": "needle.log"}}
    bad = [f"int4_vs_int8.{s}" for s, v in fast.items() if not v["pass"]] + ([] if found == 2 else ["needle"])
    if mixed:
        base = args.baseline_results["solved"]
        total = lambda sv, kv: sum(v["solved"] for v in sv[kv].values())
        lighter = {}
        for kv in ("int8", "int4"):
            fewer = total(base, kv) - total(solved, kv)
            lighter[kv] = {"solved": total(solved, kv), "baseline": total(base, kv), "fewer": fewer,
                           "of": sum(v["total"] for v in solved[kv].values()), "max_fewer": g["max_fewer_lighter"],
                           "pass": fewer <= g["max_fewer_lighter"],
                           "source": [f"acc_{kv}.log", os.path.join(args.baseline, "summary.json")]}
        bad += [f"lighter_vs_baseline.{kv}" for kv, v in lighter.items() if not v["pass"]]
        kld_ids = os.path.join(REPO, "benchmarks", "quality", "kld_v2.ids")
        dumps = {n: os.path.join(run.dir, f"logits_{n}.q4lg") for n in ("4bit", "mixed")}
        for n, key in (("4bit", "trunk_gguf"), ("mixed", "mixed_trunk_gguf")):
            run.step("logits_" + n, _engine(cfg, key) + ["--max-seq", "65536", "--ids-file", kld_ids,
                                                          "--dump-logits", dumps[n], *fp], STEP_S, required=True)
        out = os.path.join(run.dir, "kld.json")
        run.step("kld", _tool(cfg, "eval_kld", "compare", "--meta",
                              os.path.join(REPO, "benchmarks", "quality", "kld_v2.meta.json"),
                              "--ref", dumps["4bit"], "--cand", "mixed=" + dumps["mixed"], "--out", out),
                 STEP_S, required=True)
        with open(out, encoding="utf-8") as f:
            rec = json.load(f)["tracks"]["assistant_chat"]["quants"][0]
        agree = {"top1_match_pct": rec["top1_match_pct"], "kld": rec["mean_kld"], "top1_min_pct": g["top1_min_pct"],
                 "kld_max": g["kld_max"], "source": "kld.json"}
        agree["pass"] = agree["top1_match_pct"] >= g["top1_min_pct"] and agree["kld"] <= g["kld_max"]
        results.update(baseline=args.baseline, lighter_vs_baseline=lighter, agreement=agree,
                       agreement_status="proposal")
        bad += [] if agree["pass"] else ["agreement"]
    run.finish(results, failed=bad[0] if bad else None)


def _caps(run, cfg, tokens, names):
    have, listed = [], []
    if tokens:
        # an old engine ignores --caps and stops on its default model path, so its exit status is not checked
        log = run.step("caps_engine", _launch(cfg["engine_exe"]) + ["--caps"], 60).log_path
        have = next((ln.split()[1:] for ln in _grep(log, "AMD_CAPS ")), [])
    if names:
        with open(run.step("caps_selftest", _launch(cfg["selftest_exe"]) + ["--list"], 60).log_path,
                  encoding="utf-8", errors="replace") as f:
            listed = f.read().split()

    def check():
        miss = [(k, [x for x in want if x not in got])
                for k, want, got in (("engine_exe", tokens, have), ("selftest_exe", names, listed))]
        msg = "; ".join(f"{k} predates this addendum: no {' '.join(m)}" for k, m in miss if m)
        if msg:
            raise RuntimeError(msg)
        return {"engine": have, "selftest": listed}

    run.call("caps", check)


def _humaneval(run, cfg, args, eng):
    return run.step("code", _tool(cfg, "eval_accuracy", "--suite", "humaneval", "--configs", "CUSTOM",
                                  "--mode", "dflash2", "--bin", cfg["engine_exe"], "--tokenizer", cfg["tokenizer_dir"],
                                  "--out-prefix", os.path.join(run.dir, "code"),
                                  *(["--he-limit", "20"] if args.quick else []),
                                  *_engine_args(_engine_files(cfg) + ["--max-seq", "65536", *eng])),
                    LONG_S, required=True)


def _chat(run, cfg, mode, extra):
    prose = [p["prompt"] for p in _suite().build_16_prompts() if p["category"] == "prose"]
    ids, stops = _tokenize(run, cfg, "chat_tok", prose)
    return run.step("chat", _engine(cfg) + ["--max-seq", "65536", "--max-new", "1024", "--mode", mode,
                                            "--ids-file", ids, "--stop-ids", ",".join(map(str, stops)), *extra],
                    LONG_S, required=True)


def cmd_tree_log(run, cfg, args):
    _caps(run, cfg, ["trace-tree"], [])
    d = {k: os.path.join(run.dir, "tree_" + k) for k in ("code", "chat")}
    for p in d.values():
        os.makedirs(p)
    tree = lambda k: os.path.join(d[k], "tree.jsonl")
    logged = lambda k: os.path.isfile(tree(k)) and os.path.getsize(tree(k)) > 0
    code = _humaneval(run, cfg, args, ["--trace-tree", d["code"]])
    if not logged("code"):
        return run.finish({}, "code", "tree_code/tree.jsonl: missing or empty")
    m = next(filter(None, (re.search(r"pass@1 = (\d+)/(\d+)", ln) for ln in _grep(code.log_path, "=> CUSTOM:"))),
             None)
    res = {"humaneval_solved": {"solved": int(m[1]), "total": int(m[2]), "source": "code.log"} if m else None}
    chat = _chat(run, cfg, "both", ["--trace-tree", d["chat"]])
    lines = _grep(chat.log_path, "[PARITY]")
    res["parity"] = {"lines": lines, "expected": 4, "source": "chat.log",
                     "pass": chat.rc == 0 and len(lines) == 4 and all("0-DIFF PASS" in ln for ln in lines)}
    if not res["parity"]["pass"]:
        return run.finish(res, "chat")
    if not logged("chat"):
        return run.finish(res, "chat", "tree_chat/tree.jsonl: missing or empty")
    for k in ("code", "chat"):
        res[k] = {**run.call("oracle_" + k, lambda p=d[k]: tree_oracle.analyse_dir(p)),
                  "source": f"tree_{k}/tree.jsonl"}
    run.finish({**res, "verdict": res["code"]["verdict"]})


# verdict name, selftest check, its target metric; pass is correctness only, a missed target is a drop
_TARGETS = (("n4", "r5n", "meets_15pct"), ("n8", "r11c", "within_rate"), ("n1_tape", "r12", "meets_25pct"),
            ("n1_touch", "r12", "meets_touch_1p3x"), ("n2", "r1m", "meets_100us"))


def _target(c, metric):
    val = (c.get("metrics") or {}).get(metric) if c else None
    err = "no line" if c is None else "pass false" if c.get("pass") is not True else \
        None if isinstance(val, bool) else "no " + metric
    return ("no_data" if err else "keep" if val else "drop"), err


def _attempt(run, errors, failed, name, fn):
    # one part's failure is recorded and the next part still runs
    try:
        return fn()
    except Exception as e:
        step, msg = e.args if isinstance(e, StepFailed) else (run.current or name, f"{type(e).__name__}: {e}")
        run.current, run.done = None, False
        failed.append(step)
        errors[name] = f"{step}: {msg}"


def _n5_compare(d):
    names = ("n5_ref", "n5_elide")
    tr = [trace.read_trace(os.path.join(d, k)) for k in names]
    cmp = trace.compare(tr[0], tr[1], True)
    hdrs = [trace.read_snapshot_header(os.path.join(d, k, "snapshot.q4snap"))["sections"] for k in names]
    snap = [{s: h for s, (_, _, h) in x.items()} for x in hdrs]
    head = []
    for k, t in zip(names, tr):
        last = next((s for s in reversed(t) if s["kind"] == "prefill"), {})
        if "top64_logits" not in last:
            raise ValueError(f"no first-token rows in {k}/steps.jsonl")
        head.append([last.get(f) for f in ("out_ids", "top64_ids", "top64_logits")])
    return {"equal": cmp["pass"], "first_diff": cmp.get("first_diff"), "snapshot_equal": snap[0] == snap[1],
            "first_token_equal": head[0] == head[1],
            "source": [f"{k}/{f}" for k in names for f in ("steps.jsonl", "snapshot.q4snap")]}


def cmd_experiments(run, cfg, args):
    _caps(run, cfg, ["trace-router", "pf-elide-last", "pf-head"], ["r5n", "r11c", "r12", "r1m"])
    exe, minutes, bench = _launch(cfg["selftest_exe"]), 2 if args.quick else 30, _suite()
    logs = [_selftest(run, "selftest", exe + ["--check", "r0,r5n,r11c,r12"], STEP_S)]
    checks = _checks(logs)
    if checks.get("r0", {}).get("pass") is not True:
        return run.finish({"checks": checks}, failed="r0")
    errors, failed = {}, []
    attempt = lambda name, fn: _attempt(run, errors, failed, name, fn)

    def traced(k, extra):
        d = os.path.join(run.dir, k)
        os.makedirs(d)
        run.step(k, _engine(cfg) + ["--max-seq", "65536", "--trace", d, *extra], STEP_S, required=True)
        return d

    def n5():
        # about 10K tokens, gate-a's first long prompt
        text = bench._build_codebase_context(46) + "\n\n" + bench._LONG_QUESTIONS["code"]
        ids, _ = _tokenize(run, cfg, "n5_tok", [text])
        with open(ids, encoding="utf-8") as f:
            n = len(f.readline().strip().split(","))
        # snapshot at the prompt length: after the last prefill chunk, so it holds the whole prompt's state
        for k, x in (("n5_ref", []), ("n5_elide", ["--pf-elide-last"])):
            traced(k, ["--mode", "nospec", "--max-new", "8", "--pf-chunk", "2048", "--ids-file", ids,
                       "--snap-save", os.path.join(run.dir, k, "snapshot.q4snap"), "--snap-at", str(n), *x])
        return run.call("n5_compare", lambda: _n5_compare(run.dir))

    def router():
        # recall only: the id copies of --trace-router may block, so no timing is taken from this run
        ids, _ = _tokenize(run, cfg, "suite_tok", [p["prompt"] for p in bench.build_16_prompts()])
        tr = trace.read_trace(traced("router", ["--mode", "dflash2", "--max-new", "128", "--ids-file", ids,
                                                "--trace-u", "--trace-router"]))
        st = trace.round_stats(tr)
        if st["router_recall"] is None:
            raise ValueError("no rr_hit in router/steps.jsonl")
        return {"recall": st["router_recall"], "per_layer": st["router_recall_per_layer"],
                "rounds": sum(s["kind"] == "verify" and "rr_hit" in s for s in tr), "source": "router/steps.jsonl"}

    res = {"n5": attempt("n5", n5), "router": attempt("router", router)}
    # the PLE file as the host table, and 8 GiB held so it competes for RAM
    r1m = exe + ["--check", "r1m", "--minutes", str(minutes), "--table", cfg["ple_gguf"], "--hold-mib", "8192"]
    attempt("r1m", lambda: logs.append(_selftest(run, "selftest_r1m", r1m, minutes * 60 + 900)))
    checks, verdicts = _checks(logs), {}
    for v, c, metric in _TARGETS:
        verdicts[v], err = _target(checks.get(c), metric)
        if err:
            errors.setdefault(c, err)
    # the selftest step ran before every experiment, selftest_r1m after them
    if any(c in errors for c in ("r5n", "r11c", "r12")):
        failed.insert(0, "selftest")
    if "r1m" in errors:
        failed.append("selftest_r1m")
    n5, rt = res["n5"], res["router"]
    verdicts["n5"] = "no_data" if n5 is None else \
        "keep" if n5["equal"] and n5["snapshot_equal"] and n5["first_token_equal"] else "drop"
    verdicts["n1_expert"] = "no_data" if rt is None else "keep" if rt["recall"] >= 0.80 else "drop"
    run.finish({"checks": checks, **res, "verdicts": verdicts, "errors": errors}, failed[0] if failed else None)


# day-one verdict, selftest check, its target metric; handoff and ntload have their own rules
_DAY_ONE = (("wmma_peak", "r5", "meets_93tflops"), ("gemm_go", "cgemm", "meets_79tflops"),
            ("gemm_go_10", "cgemm", "meets_74tflops"), ("gemm_floor", "cgemm", "meets_68tflops"),
            ("f16_arm", "cgemm", "meets_f16_1p10"), ("ring", "cgemm", "meets_ring_1p10"),
            ("fewcol", "dot2", "meets_6p4"), ("lut", "dot2", "lut_beats_reg"), ("dot2acc", "dot2", "dot2_beats_sudot4"),
            ("k9_f16", "primeq", "f16_exact"), ("k9_dot2", "primeq", "dot2_exact"),
            ("fresh", "handoff", "fresh_beats_acq"), ("phase", "phase", "meets_5pct"),
            ("affinity", "hwid", "meets_readable"), ("setprio", "hwid", "has_setprio"),
            ("paging", "paging", "meets_512k"), ("paging_1m", "paging", "meets_1m"))


def _probes(path):
    if not os.path.isfile(path):
        return {"source": "missing"}
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    if not isinstance(p, dict):
        raise ValueError("probes.json: not an object")
    return p


def cmd_day_one(run, cfg, args):
    _caps(run, cfg, [], ["dot2", "cgemm", "primeq", "handoff", "ntload", "phase", "iu4ord", "hwid", "paging"])
    exe = _launch(cfg["selftest_exe"])
    logs = [_selftest(run, "selftest", exe + ["--check", "r0,r5,cgemm,primeq,dot2,handoff,ntload,phase,iu4ord,hwid"],
                      STEP_S)]
    checks = _checks(logs)
    if checks.get("r0", {}).get("pass") is not True:
        return run.finish({"checks": checks}, failed="r0")
    errors, failed, bad, verdicts = {}, [], set(), {}
    path = os.path.join(os.path.dirname(os.path.abspath(cfg["selftest_exe"])), "probes.json")
    probes = _attempt(run, errors, failed, "probes", lambda: run.call("probes", lambda: _probes(path)))
    if probes == {"source": "missing"}:
        errors["probes"] = f"no probes.json beside selftest_exe: {path}"
        failed.append("probes")
    # paging fills the card past the VRAM reserve on purpose, so it runs last
    if not args.no_paging:
        _attempt(run, errors, failed, "paging", lambda: logs.append(
            _selftest(run, "paging", exe + ["--check", "paging", "--allow-overcommit"], STEP_S)))
    checks = _checks(logs)

    def target(c, metric):
        if c == "paging" and args.no_paging:
            return "no_data"
        v, err = _target(checks.get(c), metric)
        if err:
            errors.setdefault(c, err)
            bad.add(c)
        return v

    for v, c, metric in _DAY_ONE:
        verdicts[v] = target(c, metric)
    acq, seen, clean = (target("handoff", m) for m in ("meets_acq_1p1x", "sees_stale", "acq_clean"))
    verdicts["handoff"] = "no_data" if "no_data" in (acq, seen, clean) or seen == "drop" else \
        "drop" if clean == "drop" else acq
    if seen == "drop":
        # a blind test supports neither the acquire form nor fresh blocks
        verdicts["fresh"] = "no_data"
        if "no_data" not in (acq, clean):
            errors.setdefault("handoff", "sees_stale false: the control read no stale word, so the test was blind")
    nt = [target("ntload", m) for m in ("meets_1p3x", "meets_weights_ok")]
    bits = (probes or {}).get("nt_bits")
    # nt_bits [] means the builtin set no policy, so both cases ran the same code
    verdicts["ntload"] = "no_data" if bits is None else "drop" if bits == [] else \
        "no_data" if "no_data" in nt else "keep" if nt == ["keep", "keep"] else "drop"
    target("iu4ord", "pairs_same_position")
    iu4, cg = checks.get("iu4ord"), checks.get("cgemm")
    g = [verdicts[k] for k in ("wmma_peak", "gemm_go", "gemm_floor")]
    # only the register-only WMMA rate is a hardware ceiling; cgemm times an untuned decode
    goal = "no_data" if "no_data" in g else "stop" if g[0] == "drop" else "stretch" if g[1] == "keep" else "short"
    if goal == "short":
        errors["exact_prefill_goal"] = "cgemm is a lower bound (untuned decode)"
    if bad - {"paging"}:
        failed.insert(0, "selftest")
    if "paging" in bad:
        failed.append("paging")
    run.finish({"checks": checks, "probes": probes, "verdicts": verdicts, "exact_prefill_goal": goal,
                "nongemm_budget_pct": {"value": (cg.get("metrics") or {}).get("nongemm_budget_pct"),
                                       "source": cg["source"]} if cg else None,
                "iu4_pairing": {**{k: (iu4.get("metrics") or {}).get(k) for k in ("pair_of", "pairs_same_position")},
                                "source": iu4["source"]} if iu4 else None,
                "errors": errors}, failed[0] if failed else None)


IDX_TOKENS, IDX_TAIL, IDX_MODULES = 250000, 1024, 1300


def _code_ids(run, cfg, name, n, modules=None):
    # gate-a's code prompt cut to n tokens; the tail keeps the question and the chat template's end
    bench = _suite()
    # at least 193 tokens per module (LONG_BANDS implies 207 to 219)
    text = bench._build_codebase_context(modules or n // 193 + 2) + "\n\n" + bench._LONG_QUESTIONS["code"]
    path, _ = _tokenize(run, cfg, name, [text])
    with open(path, encoding="utf-8") as f:
        ids = f.readline().strip().split(",")
    if len(ids) < n:
        raise ValueError(f"{name}.ids: {len(ids)} tokens, fewer than {n}")
    tail = min(IDX_TAIL, n // 2)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ids[:n - tail] + ids[-tail:]) + "\n")
    return path


def _union(d):
    recs = tree_oracle.read_tree(d)
    return offline.union_sim(recs, offline._folds(recs))


def cmd_offline(run, cfg, args):
    _caps(run, cfg, ["trace-tree", "tree-experts", "dump-idx"], [])
    d = {k: os.path.join(run.dir, k) for k in ("trace_code", "trace_chat", "dump_idx")}
    for p in d.values():
        os.makedirs(p)
    errors, failed, res, verdicts = {}, [], {}, {}
    attempt = lambda name, fn: _attempt(run, errors, failed, name, fn)

    def logged(k, files, fn):
        # a run that leaves a log missing has failed, as one that exits non-zero has
        fn()
        for f in files:
            p = os.path.join(d[k], f)
            if not os.path.isfile(p) or not os.path.getsize(p):
                raise ValueError(f"{k}/{f}: missing or empty")
        return True

    flags = lambda k: ["--trace-tree", d[k], "--trace", d[k], "--trace-u", "--trace-tree-experts"]
    logs = ("tree.jsonl", "steps.jsonl")
    ok = {"code": attempt("code", lambda: logged("trace_code", logs,
                                                 lambda: _humaneval(run, cfg, args, flags("trace_code")))),
          "chat": attempt("chat", lambda: logged("trace_chat", logs,
                                                 lambda: _chat(run, cfg, "dflash2", flags("trace_chat"))))}
    dumps = [f"idx_q{q}_p{p}.json" for p in (65536, 245760) for q in (0, 9)]
    if not args.quick:
        ok["idx"] = attempt("idx", lambda: logged("dump_idx", dumps, lambda: run.step(
            "idx", _engine(cfg) + ["--max-seq", "262144", "--mode", "nospec", "--max-new", "8",
                                   "--ids-file", _code_ids(run, cfg, "idx_tok", IDX_TOKENS, IDX_MODULES),
                                   "--dump-idx", d["dump_idx"],
                                   "--dump-idx-at", "65536,245760"], LONG_S, required=True)))

    def analyse(name, src, ready, fn):
        # an analysis of a failed or skipped run gives no_data and adds no error of its own
        r = attempt(name, lambda: run.call(name, fn)) if ready else None
        res[name] = {**r, "source": src} if r is not None else None
        if name != "classes":
            verdicts[name] = r["verdict"] if r else "no_data"

    for k in ("code", "chat"):
        t, src = d["trace_" + k], f"trace_{k}/tree.jsonl"
        analyse("anchor_" + k, src, ok[k], lambda t=t, k=k: offline.anchor_hits(tree_oracle.read_tree(t), domain=k))
        analyse("shortlist_" + k, [src, f"trace_{k}/steps.jsonl"], ok[k],
                lambda t=t: offline.shortlist_coverage(tree_oracle.read_tree(t), trace.read_trace(t)))
        analyse("union_" + k, src, ok[k], lambda t=t: _union(t))
    for name, fn in (("pq", "pq_fraction"), ("overlap", "rule_overlap"), ("kvunion", "kv_union")):
        analyse(name, "dump_idx", ok.get("idx"), lambda fn=fn: getattr(offline, fn)(d["dump_idx"]))
    iq3 = cfg.get("iq3_gguf") or cfg["trunk_gguf"]
    analyse("entropy", iq3, True, lambda: offline.iq3_entropy(iq3))
    analyse("classes", cfg["trunk_gguf"], True, lambda: offline.tensor_classes(cfg["trunk_gguf"]))
    run.finish({**res, "verdicts": verdicts, "errors": errors}, failed[0] if failed else None)


# fast-path runs (Phase 2 plan, Task 63); bounds marked proposal are tightened after the first on-card run
FAST = ["--amd-path", "fast"]
LAUNCH_MS, VRAM_OVER_MIB, PF_CHUNK = 250, 256, 2048
SNAP_BOUND = {"max_rel": 1e-2, "max_q": 1}
DRAFT_BOUND = {"max_abs": 0.05, "min_tree": 0.9}
FLOOR = {"ms_per_token": 5.62, "prefill_tok_s": 12069, "nongemm_ms": 25.5}
# 64 tokens from each start: 1,920 to 1,983 stay dense, 2,020 to 2,083 cross position 2,051
INV_STARTS = {"below": 1920, "across": 2020}
# run, --amd-window, --amd-tree (8 parents in DFS order, as TreeSpecIQ); w1 twice for determinism
INV_RUNS = (("w1", 1, None), ("w1_again", 1, None), ("w2", 2, None), ("w4", 4, None), ("w8", 8, None),
            ("w16", 16, None), ("tree_a", 8, "-1,0,1,2,3,0,5,6"), ("tree_b", 8, "-1,0,1,1,3,3,5,5"),
            ("tree_c", 8, "-1,0,0,0,0,0,0,0"))


def _dir(run, name):
    d = os.path.join(run.dir, name)
    os.makedirs(d)
    return d


def _snap(d):
    return os.path.join(d, "snapshot.q4snap")


def _flags(ids, d, max_seq=65536):
    # every scripted run names its KV mode (decision 8) and the prefill chunk
    return ["--max-seq", str(max_seq), "--kv", "int8", "--pf-chunk", str(PF_CHUNK), "--ids-file", ids, "--trace", d]


def _prompts(run, cfg, lengths):
    # name -> (ids file, tokens): None is gate-a's short prose prompt, a number gate-a's code prompt cut to it
    out = {}
    for k, n in lengths.items():
        if n:
            path = _code_ids(run, cfg, "tok_" + k, n)
        else:
            prose = next(p["prompt"] for p in _suite().build_16_prompts() if p["category"] == "prose")
            path = _tokenize(run, cfg, "tok_" + k, [prose])[0]
        with open(path, encoding="utf-8") as f:
            out[k] = (path, len(f.readline().split(",")))
    return out


def _fast_vals(path, key):
    # values of key=<number> on the engine's "[fast]" lines, in order
    return [float(m[1]) for m in (re.search(rf"\b{key}=([-\d.]+)", ln) for ln in _grep(path, "[fast]")) if m]


def _fast(run, cfg, name, argv, launch, timeout=STEP_S):
    res = run.step(name, _engine(cfg) + FAST + argv, timeout, required=True)
    launch[name] = (_fast_vals(res.log_path, "max_launch_ms") or [None])[0]
    return res.log_path


def _after(d, pos):
    # the reference's records from a snapshot's position on: what a run that loads the snapshot follows
    return [s for s in trace.read_trace(d) if s["pos"] >= pos]


def _bad(step, res, ok=lambda v: v["pass"]):
    keys = [k for k, v in res.items() if not ok(v)]
    return [(step, "failed: " + ", ".join(keys))] if keys else []


def _argmax(run, dirs):
    res = run.call("argmax", lambda: {os.path.basename(d): trace.argmax(d) for d in dirs})
    return res, _bad("argmax", res)


def _fast_finish(run, res, launch, bad):
    # the engine runs came before every check, so their launch errors come first
    bad = [(k, "no max_launch_ms line" if v is None else f"max_launch_ms {v} over {LAUNCH_MS}")
           for k, v in launch.items() if v is None or v > LAUNCH_MS] + bad
    errors = {}
    for step, err in bad:
        errors[step] = f"{errors[step]}; {err}" if step in errors else err
    run.finish({**res, "max_launch_ms": launch, "errors": errors}, bad[0][0] if bad else None)


def _under(ms):
    return isinstance(ms, (int, float)) and not isinstance(ms, bool) and ms <= LAUNCH_MS


def _kind_errors(line):
    m = line.get("metrics") or {}
    fails = [("pass", line.get("pass") is not True)]
    # a stub is judged by its own pass (its abort check); invariant is null where fpk has no T = 1 case
    if m.get("built") is True:
        fails += [("max_ulp", m.get("max_ulp") != 0), ("q_flips", m.get("q_flips") != 0),
                  ("invariant", m.get("invariant") is False), ("max_launch_ms", not _under(m.get("max_launch_ms")))]
    return ", ".join(n for n, b in fails if b)


def cmd_fast_kernels(run, cfg, args):
    _caps(run, cfg, ["fast"], ["fpk", "frames"])
    argv = _launch(cfg["selftest_exe"]) + ["--check", "r0,fpk,frames"] + (["--quick"] if args.quick else [])
    checks = _checks([_selftest(run, "selftest", argv, STEP_S)])
    if checks.get("r0", {}).get("pass") is not True:
        return run.finish({"checks": checks}, failed="r0")
    kinds, errors = {}, {}
    for c, line in checks.items():
        if c.startswith("fpk."):
            m = line.get("metrics") or {}
            kinds[c[4:]] = {k: m.get(k) for k in ("invariant", "max_launch_ms", "stage_us", "tmac_s", "gdn_core_ms")} \
                if m.get("built") is True else "not built"
            err = _kind_errors(line)
            if err:
                errors[c] = err
    if checks.get("fpk", {}).get("pass") is not True:
        errors["fpk"] = "no line" if "fpk" not in checks else "pass false"
    fr = checks.get("frames")
    fm = (fr or {}).get("metrics") or {}
    if fr is None or fr.get("pass") is not True or not _under(fm.get("max_launch_ms")):
        errors["frames"] = "no line" if fr is None else f"pass {fr.get('pass')}, max_launch_ms {fm.get('max_launch_ms')}"
    run.finish({"checks": checks, "kinds": kinds,
                "safe_ms": {"value": fm.get("safe_ms"), "source": fr["source"]} if fr else None, "errors": errors},
               "selftest" if errors else None)


def cmd_fast_smoke(run, cfg, args):
    _caps(run, cfg, ["fast"], [])
    launch, d, vram, bad = {}, {}, {}, []
    common = ["--mode", "nospec", "--trace-sel"]
    for k, (ids, n) in _prompts(run, cfg, {"short": None, "2k": 2048, "8k": 8192}).items():
        r = {x: _dir(run, f"{x}_{k}") for x in ("ref_a", "ref_b", "fast")}
        # prefill gives the reference's first token, so 5 new tokens hold the fast run's 4 steps
        first = -(-n // PF_CHUNK)  # records before the first decode step: one per prefill chunk
        for x, at in (("ref_a", n), ("ref_b", n + 4)):
            run.step(f"{x}_{k}", _engine(cfg) + _flags(ids, r[x]) + common +
                     ["--max-new", "5", "--trace-layers-step", str(first), "--snap-save", _snap(r[x]), "--snap-at",
                      str(at)], STEP_S, required=True)
        log = _fast(run, cfg, "fast_" + k, _flags(ids, r["fast"]) + common +
                    ["--max-new", "4", "--trace-layers-step", "0", "--snap-load", _snap(r["ref_a"]), "--amd-follow",
                     r["ref_a"], "--amd-sel-from", r["ref_a"], "--snap-save", _snap(r["fast"]), "--snap-at", str(n + 4)],
                    launch)
        need, used, stages = ((_fast_vals(log, x) or [None])[0] for x in ("vram_need_mib", "vram_used_mib",
                                                                           "stages_per_step"))
        vram[k] = {"need_mib": need, "used_mib": used, "over_mib": None if None in (need, used) else used - need,
                   "source": f"fast_{k}.log"}
        if vram[k]["over_mib"] is None or vram[k]["over_mib"] > VRAM_OVER_MIB:
            bad.append((f"fast_{k}", f"vram_used_mib {used} against the plan's {need}, over by more than {VRAM_OVER_MIB}"))
        d[k] = (r, n, first, stages)
    res = {"vram": vram, "ms_per_token": {}, "snapdiff_bound": {**SNAP_BOUND, "status": "proposal"}}
    res["argmax"], argmax_bad = _argmax(run, [r["fast"] for r, *_ in d.values()])
    res["compare"] = run.call("compare", lambda: {k: trace.compare(_after(r["ref_a"], n), trace.read_trace(r["fast"]),
                                                                   False) for k, (r, n, *_) in d.items()})
    res["layers"] = run.call("layers", lambda: {
        k: trace.layers(os.path.join(r["ref_a"], f"layers_{first}.f32"), os.path.join(r["fast"], "layers_0.f32"), 1)
        for k, (r, n, first, _) in d.items()})
    res["snapdiff"] = run.call("snapdiff", lambda: {k: trace.snapdiff(_snap(r["ref_b"]), _snap(r["fast"]), **SNAP_BOUND)
                                                    for k, (r, *_) in d.items()})
    for k, (r, n, first, stages) in d.items():
        ms = [s["ms"] for s in trace.read_trace(r["fast"]) if isinstance(s.get("ms"), (int, float))]
        v = statistics.median(ms) if ms else None
        res["ms_per_token"][k] = {"value": v, "against": FLOOR["ms_per_token"], "stages_per_step": stages,
                                  "stage_us": round(v * 1000 / stages, 2) if v and stages else None,
                                  "label": "traced steps", "source": f"fast_{k}/steps.jsonl"}
    bad += argmax_bad + _bad("compare", res["compare"], lambda v: v["pass"] and v["steps"] == 4) + \
        _bad("layers", res["layers"]) + _bad("snapdiff", res["snapdiff"])
    _fast_finish(run, res, launch, bad)


def cmd_fast_invariance(run, cfg, args):
    _caps(run, cfg, ["fast"], [])
    launch, dirs = {}, {}
    for s, (ids, n) in _prompts(run, cfg, INV_STARTS).items():
        ref = _dir(run, "ref_" + s)
        # the first token comes from prefill, then 64 steps to follow
        run.step("ref_" + s, _engine(cfg) + _flags(ids, ref) + ["--mode", "nospec", "--max-new", "65", "--snap-save",
                                                                _snap(ref), "--snap-at", str(n)], STEP_S, required=True)
        for name, w, tree in INV_RUNS:
            d = _dir(run, f"{name}_{s}")
            _fast(run, cfg, f"{name}_{s}", _flags(ids, d) + ["--mode", "nospec", "--max-new", "64", "--snap-load",
                                                             _snap(ref), "--amd-follow", ref, "--amd-window", str(w)] +
                  (["--amd-tree", tree] if tree else []), launch)
            dirs.setdefault(s, []).append(d)
    res = {}
    res["argmax"], bad = _argmax(run, [d for ds in dirs.values() for d in ds])
    res["invariance"] = run.call("invariance", lambda: {s: {"all": trace.invariance(ds),
                                                            "determinism": trace.invariance(ds[:2])}
                                                        for s, ds in dirs.items()})
    bad += _bad("invariance", res["invariance"],
                lambda v: v["all"]["pass"] and v["all"]["positions"] == 64 and v["determinism"]["pass"])
    _fast_finish(run, res, launch, bad)


def cmd_fast_replay(run, cfg, args):
    _caps(run, cfg, ["fast"], [])
    new, floor = (256, 200) if args.quick else (2048, 2000)
    lens = {"short": None, "10k": 10240, "20k": 20480, **({} if args.quick else {"128k": 131072, "246k": 246000})}
    launch, d, sd = {}, {}, ["--trace-sel", "--trace-draft"]
    for k, (ids, n) in _prompts(run, cfg, lens).items():
        long = n + new > 65536
        seq, t = (262144, LONG_S) if long else (65536, STEP_S)
        base = lambda x: _flags(ids, x, seq) + ["--mode", "dflash2", "--max-new", str(new)]
        r = {x: _dir(run, f"{x}_{k}") for x in ("ref_a", "ref_b", "fast")}
        # a commit at or past this position comes before the run ends; both paths snapshot at that commit
        end = n + new - 16
        run.step("ref_a_" + k, _engine(cfg) + base(r["ref_a"]) + sd + ["--snap-save", _snap(r["ref_a"]), "--snap-at",
                                                                       str(n)], t, required=True)
        # ref_b gives only the later snapshot; its sel.bin would repeat ref_a's, gigabytes at 246K
        run.step("ref_b_" + k, _engine(cfg) + base(r["ref_b"]) + ["--snap-save", _snap(r["ref_b"]), "--snap-at",
                                                                  str(end)], t, required=True)
        follow = sd + ["--snap-load", _snap(r["ref_a"]), "--amd-follow", r["ref_a"]]
        _fast(run, cfg, "fast_" + k, base(r["fast"]) + follow + ["--amd-sel-from", r["ref_a"], "--snap-save",
                                                                  _snap(r["fast"]), "--snap-at", str(end)], launch, t)
        if long:
            r["own"] = _dir(run, "own_" + k)
            _fast(run, cfg, "own_" + k, base(r["own"]) + follow, launch, t)
        d[k] = (r, n)
    res = {"bounds": {"snapdiff": SNAP_BOUND, "draft": DRAFT_BOUND, "status": "proposal"}}
    res["argmax"], bad = _argmax(run, [r[x] for r, _ in d.values() for x in ("fast", "own") if x in r])
    res["compare"] = run.call("compare", lambda: {k: trace.compare(_after(r["ref_a"], n), trace.read_trace(r["fast"]),
                                                                   False) for k, (r, n) in d.items()})
    steps = sum(v["steps"] for v in res["compare"].values())
    res["steps"] = {"value": steps, "min": floor}
    bad += _bad("compare", res["compare"]) + ([("compare", f"{steps} steps, fewer than {floor}")] if steps < floor else [])
    res["snapdiff"] = run.call("snapdiff", lambda: {k: trace.snapdiff(_snap(r["ref_b"]), _snap(r["fast"]), **SNAP_BOUND)
                                                    for k, (r, _) in d.items()})
    res["draft"] = run.call("draft", lambda: {k: trace.draft(r["ref_a"], r["fast"], **DRAFT_BOUND) for k, (r, _) in d.items()})
    bad += _bad("snapdiff", res["snapdiff"]) + _bad("draft", res["draft"])
    # the fast path's own selection is measured, not judged (decision 5)
    own = {k: v for k, v in d.items() if "own" in v[0]}
    res["sel_overlap"] = run.call("sel_overlap", lambda: {k: trace.sel_overlap(r["ref_a"], r["own"], n)
                                                          for k, (r, n) in own.items()}) if own else {}
    res["own_compare"] = run.call("own_compare", lambda: {k: trace.compare(_after(r["ref_a"], n),
                                                                           trace.read_trace(r["own"]), False)
                                                          for k, (r, n) in own.items()}) if own else {}
    _fast_finish(run, res, launch, bad)


def _first_token(d, n):
    # the head rows of the prompt's last token as one record compare can align: prefill's last chunk, or tf at n - 1
    r = next((s for s in reversed(trace.read_trace(d)) if s.get("top64_logits") and
              (s["kind"] == "prefill" or (s["kind"] == "tf" and s["pos"] == n - 1))), None)
    if r is None:
        raise ValueError(f"no first-token rows in {os.path.basename(d)}/steps.jsonl")
    return {"step": 0, "kind": "first", "pos": n - 1, "n": 1, "in_ids": [], "hash": {}, "path": r.get("path"),
            **{f: r[f][-1:] for f in ("out_ids", "top64_ids", "top64_logits")}}


def cmd_fast_prefill(run, cfg, args):
    _caps(run, cfg, ["fast"], [])
    launch, d = {}, {}
    flags = lambda ids, x, n: _flags(ids, x) + ["--mode", "nospec", "--max-new", "1", "--snap-save", _snap(x),
                                                "--snap-at", str(n)]
    prompts = _prompts(run, cfg, {"2k": 2048, **({} if args.quick else {"20k": 20480})})
    for k, (ids, n) in prompts.items():
        r = {x: _dir(run, f"{x}_{k}") for x in ("pf", "tf")}
        _fast(run, cfg, "pf_" + k, flags(ids, r["pf"], n), launch)
        # the same tokens one at a time: n single steps
        _fast(run, cfg, "tf_" + k, flags(ids, r["tf"], n) + ["--amd-follow", r["pf"], "--amd-window", "1"], launch,
              LONG_S)
        d[k] = (r, n)
    ids, n = prompts["2k"]
    ref = _dir(run, "ref_2k")
    run.step("ref_2k", _engine(cfg) + flags(ids, ref, n), STEP_S, required=True)
    res = {"snapdiff_bound": {**SNAP_BOUND, "status": "proposal"}, "prefill_tok_s": {}, "nongemm_ms": {}}
    res["argmax"], bad = _argmax(run, [x for r, _ in d.values() for x in r.values()])
    res["compare"] = run.call("compare", lambda: {
        k: trace.compare([_first_token(r["pf"], n)], [_first_token(r["tf"], n)], False, allow_same_path=True)
        for k, (r, n) in d.items()})
    res["snapdiff"] = run.call("snapdiff", lambda: {k: trace.snapdiff(_snap(r["pf"]), _snap(r["tf"]), **SNAP_BOUND)
                                                    for k, (r, _) in d.items()})
    bad += _bad("compare", res["compare"]) + _bad("snapdiff", res["snapdiff"])
    pf = d["2k"][0]["pf"]
    # drift against the reference's FP16 and BF16 prefill: reported, not judged (decision 6)
    res["drift"] = run.call("drift", lambda: {"snapdiff": trace.snapdiff(_snap(ref), _snap(pf)),
                                              "compare": trace.compare([_first_token(ref, n)], [_first_token(pf, n)],
                                                                       False),
                                              "source": ["ref_2k", "pf_2k"]})
    for k, (r, _) in d.items():
        chunks = [s for s in trace.read_trace(r["pf"]) if s["kind"] == "prefill"]
        ms = sum(s.get("ms") or 0 for s in chunks)
        res["prefill_tok_s"][k] = {"value": round(1000 * sum(s["n"] for s in chunks) / ms, 1) if ms else None,
                                   "against": FLOOR["prefill_tok_s"], "label": "from each chunk's ms",
                                   "source": f"pf_{k}/steps.jsonl"}
        res["nongemm_ms"][k] = {"chunks": _fast_vals(os.path.join(run.dir, f"pf_{k}.log"), "nongemm_ms"),
                                "source": f"pf_{k}.log"}
    v = (res["nongemm_ms"]["2k"]["chunks"] or [None])[0]
    res["nongemm_2k"] = {"value": v, "against": FLOOR["nongemm_ms"],
                         "meets_25p5": None if v is None else v <= FLOOR["nongemm_ms"], "source": "pf_2k.log"}
    _fast_finish(run, res, launch, bad)


def _mixed_keys(a):
    if a.verify:
        if not a.layers:
            raise ValueError("mixed-plan --verify needs --layers <layers.json of the plan run>")
        return ENGINE_KEYS + ["mixed_trunk_gguf", "gguf_check_exe"]
    if not (a.profile and os.path.isfile(a.profile)) or a.share is None:
        raise ValueError("mixed-plan needs --profile <existing heretic_v3.q4ep> and --share")
    return ["trunk_gguf", "llama_quantize_exe"]


def cmd_mixed_plan(run, cfg, args):
    mt = lambda *a: [cfg.get("python") or sys.executable, "-m", "tools.amd.mixed_track", *a]
    env = {"PYTHONPATH": REPO}
    if not args.verify:
        layers = os.path.join(run.dir, "layers.json")
        run.step("plan", mt("plan", "--profile", args.profile, "--share", str(args.share), "--out", layers), 600,
                 env=env, required=True)
        res = run.step("command", mt("command", "--llama-quantize", cfg["llama_quantize_exe"], "--src",
                                     cfg["trunk_gguf"], "--dst", cfg["mixed_trunk_gguf"], "--layers", layers), 1800,
                       env=env, required=True)
        with open(res.log_path, encoding="utf-8") as f:
            command, argv_line = (f.read().splitlines() + ["", ""])[:2]
        with open(layers, encoding="utf-8") as f:
            chosen = json.load(f)
        print(command)
        run.finish({"layers": {"value": chosen, "source": "layers.json"}, "share": args.share,
                    "quantize_command": {"value": command, "source": "command.log"},
                    "quantize_argv": json.loads(argv_line)})
        return
    with open(args.layers, encoding="utf-8") as f:
        chosen = json.load(f)
    v = run.step("verify", mt("verify", "--src", cfg["trunk_gguf"], "--dst", cfg["mixed_trunk_gguf"], "--layers",
                              args.layers), 1800, env=env)
    model = _check_model(run, {**cfg, "trunk_gguf": cfg["mixed_trunk_gguf"]})
    load = run.step("load", _engine(cfg, "mixed_trunk_gguf") + ["--max-seq", "524288", "--kv", "int4", "--mode",
                                                                 "nospec", "--ids", "9707,1879", "--max-new", "8"], STEP_S)
    with open(load.log_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ex = re.search(r"Experts resident: (\d+)/(\d+)", text)
    vr = re.search(r"VRAM used: ([\d.]+) / ([\d.]+) GiB \(([\d.]+) GiB free\)", text)
    vram = {"used_mib": round(float(vr[1]) * 1024), "free_mib": round(float(vr[3]) * 1024), "source": "load.log"} \
        if vr else None
    ok_load = load.rc == 0 and bool(ex and vr) and ex[1] == ex[2] and vram["free_mib"] >= 1024
    run.finish({"layers": {"value": chosen, "source": args.layers},
                "verify": {"pass": v.rc == 0, "source": "verify.log"}, "check_model": model,
                "experts_resident": {"value": [int(ex[1]), int(ex[2])] if ex else None, "source": "load.log"},
                "vram": vram}, failed="verify" if v.rc else None if ok_load else "load")


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _local(url):
    if not isinstance(url, str):
        raise ValueError(f"{url!r}: must be http://127.0.0.1:<port>")
    u = urllib.parse.urlsplit(url)
    if u.scheme != "http" or u.hostname != "127.0.0.1" or not u.port:
        raise ValueError(f"{url}: must be http://127.0.0.1:<port>")
    return u.port


def _answers(url, timeout=5):
    try:
        # a refused connect takes 2 s on Windows; a listening socket accepts at once
        socket.create_connection(("127.0.0.1", urllib.parse.urlsplit(url).port), timeout=POLL_S).close()
        with _OPENER.open(url + "/v1/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ram_used_mib():
    d = _ps_json("$o=Get-CimInstance Win32_OperatingSystem;"
                 "[pscustomobject]@{t=$o.TotalVisibleMemorySize;f=$o.FreePhysicalMemory}|ConvertTo-Json -Compress")
    return (d["t"] - d["f"]) // 1024 if d else None


def _stop_tree(p):
    # whole tree of the PID we started, never by name
    if os.name == "nt":
        if p.poll() is None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


@contextlib.contextmanager
def _served(run, label, argv, url, cwd=None):
    run.current = label
    if _answers(url):
        raise RuntimeError(f"{label}: {url} answers before start")
    entry = {"name": label, "rc": None, "seconds": None, "log": label + ".log", "timed_out": False}
    run.steps.append(entry)
    t0 = time.time()
    with open(os.path.join(run.dir, label + ".log"), "w", encoding="utf-8") as log:
        p = subprocess.Popen(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env={**os.environ, "PYTHONUTF8": "1"}, start_new_session=os.name != "nt")
        try:
            while not _answers(url):
                if p.poll() is not None:
                    raise RuntimeError(f"{label}: exited with rc {p.returncode} before answering")
                if time.time() - t0 > LOAD_S:
                    raise RuntimeError(f"{label}: no answer on {url} after {LOAD_S} s")
                time.sleep(POLL_S)
            run.current = None
            yield {"cold_load_s": round(time.time() - t0, 2), "vram_mib": query_gpu_mem_mib(),
                   "ram_used_mib": _ram_used_mib(), "source": label + ".log"}
        finally:
            _stop_tree(p)
            entry.update(rc=p.returncode, seconds=round(time.time() - t0, 2))
    run.current = label
    t1 = time.time()
    while _answers(url, 2):
        if time.time() - t1 > 30:
            raise RuntimeError(f"{label}: {url} still answers after stop")
        time.sleep(POLL_S)
    run.current = None


def _rows(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("results", [])
    except (OSError, ValueError):
        return []


def _stat(vals):
    if not vals:
        return {"median": None, "spread": None, "n": 0}
    return {"median": round(statistics.median(vals), 2), "spread": round(max(vals) - min(vals), 2), "n": len(vals)}


def _figure(paths, keys, prefill):
    vals, complete = [], bool(paths)
    for p in paths:
        rows = [r for r in _rows(p) if r.get("category") in keys or r.get("id") in keys]
        ok = [r for r in rows if "error" not in r]
        complete = complete and bool(rows) and len(ok) == len(rows) and all(r.get("band_ok", True) for r in rows)
        if ok:
            vals.append(sum(r["prompt_tokens"] for r in ok) / max(sum(r["ttft_s"] for r in ok), 1e-6) if prefill else
                        sum(max(r["completion_tokens"] - 1, 0) for r in ok) / max(sum(r["gen_s"] for r in ok), 1e-6))
    return {**_stat(vals), "complete": complete, "source": [os.path.basename(p) for p in paths]}


# spec 10.4 judged figures: figure -> band -> (run kind, categories or prompt ids); bands are never blended
FIGURES = {
    "chat_decode": {"short": ("greedy", {"prose"}), "128k": ("long", {"prose_128k"}), "246k": ("long", {"prose_246k"})},
    "coding_decode": {"short": ("greedy", {"code", "long_8k", "long_16k"}), "short_code_only": ("greedy", {"code"}),
                      "128k": ("long", {"code_128k"}), "246k": ("long", {"code_246k"}),
                      "246k_long_gen": ("longgen", {"longgen_246k"})},
    "prefill": {"16k": ("greedy", {"long_16k"}), "128k": ("long", {"code_128k", "prose_128k"}),
                "246k": ("long", {"code_246k", "prose_246k"})},
}
CLAIM = [("chat_decode", "short"), ("chat_decode", "246k"), ("coding_decode", "short"), ("coding_decode", "246k"),
         ("coding_decode", "short_code_only")]


def _h2h_keys(a):
    keys = ["strata_launch_script"]
    if not a.strata_only:
        keys += ENGINE_KEYS + ["tokenizer_dir"] + ([] if a.track == SAME else ["mixed_trunk_gguf"])
    if a.sanity_llama:
        keys += ENGINE_KEYS + ["tokenizer_dir", "llama_server_exe"]
    return keys


def _serve_argv(cfg, model, max_seq):
    eng = _engine(cfg, model) + ["--max-seq", str(max_seq), "--kv", "int4", "--serve-stdin"]
    if os.name == "nt" and any('"' in x for x in eng):
        raise ValueError("engine argument contains a double quote")
    # serve.py parses on Windows with shlex posix=False and strips one outer quote pair, so quote every argument
    line = " ".join(f'"{x}"' for x in eng) if os.name == "nt" else shlex.join(eng)
    base = _tool(cfg, "serve", "--host", "127.0.0.1", "--port", str(_local(cfg["qwen4_url"])), "--tokenizer",
                 cfg["tokenizer_dir"], "--track", "ud_iq4_xs", "--engine-cmd", line)
    return lambda no_guard: base + (["--no-thinking-loop-guard"] if no_guard else [])


def _llama_greedy(url, ids, n):
    body = json.dumps({"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1, "cache_prompt": False,
                       "return_tokens": True}).encode()
    req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=STEP_S) as r:
        return json.load(r).get("tokens", [])


def _sanity_llama(run, cfg):
    ids, _ = _tokenize(run, cfg, "sanity_tok", [p["prompt"] for p in _suite().build_16_prompts()])
    ref = run.step("sanity_reference", _engine(cfg) + ["--max-seq", "65536", "--max-new", "128", "--mode", "nospec",
                                                       "--ids-file", ids], STEP_S, required=True)
    with open(ids, encoding="utf-8") as f:
        prompts = [[int(x) for x in ln.split(",")] for ln in f if ln.strip()]
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    argv = _launch(cfg["llama_server_exe"]) + ["-m", cfg["trunk_gguf"], "--host", "127.0.0.1", "--port", str(port),
                                               "-c", "65536", "-ngl", "999"]
    with _served(run, "llama_server", argv, url):
        got = run.call("sanity_llama", lambda: [_llama_greedy(url, p, 128) for p in prompts])
    out = []
    for i, (a, b) in enumerate(zip(_ids(ref.log_path, "ALL_NOSPEC_IDS"), got)):
        div = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if div is None and len(a) != len(b):
            div = min(len(a), len(b))
        out.append({"prompt": i, "first_divergence": div, "n_reference": len(a), "n_llama": len(b)})
    return {"prompts": out, "source": ["sanity_reference.log", "sanity_llama.log"], "label": "sanity only"}


def _h2h_engines(cfg, args):
    script = cfg["strata_launch_script"]
    _local(cfg["strata_url"])
    engines = {"strata": {"track": SAME, "argv": lambda no_guard: _launch(script), "url": cfg["strata_url"],
                          "cwd": os.path.dirname(os.path.abspath(script)), "max_seq": 524288}}
    if not args.strata_only:
        lighter = args.track != SAME
        engines["qwen4"] = {"track": args.track, "url": cfg["qwen4_url"], "cwd": None, "max_seq": 524288,
                            "argv": _serve_argv(cfg, "mixed_trunk_gguf" if lighter else "trunk_gguf", 524288)}
        if lighter:
            engines["qwen4_same"] = {"track": SAME, "url": cfg["qwen4_url"], "cwd": None, "max_seq": 262144,
                                     "argv": _serve_argv(cfg, "trunk_gguf", 262144)}
    return engines


def _engine_summary(e, sessions, receipts, stdv1):
    paths = [p for v in receipts.values() for p in v]
    src = [s["source"] for s in sessions]
    peak = [r["gpu_mem_mib"] for p in paths for r in _rows(p) if isinstance(r.get("gpu_mem_mib"), (int, float))]
    sv = "skipped: no corpus"
    if stdv1:
        with open(stdv1, encoding="utf-8") as f:
            d = json.load(f)
        sv = {"performance": d.get("performance"), "sanity": d.get("sanity"), "source": os.path.basename(stdv1)}
    mem = lambda k: {**_stat([s[k] for s in sessions if s[k] is not None]), "source": src}
    return {
        "track": e["track"], "cold_load_s": mem("cold_load_s"), "vram_mib_loaded": mem("vram_mib"),
        "ram_used_mib_loaded": mem("ram_used_mib"),
        "vram_mib_peak": {"value": max(peak, default=None), "source": [os.path.basename(p) for p in paths]},
        "categories": {k: {c: {"decode_tok_s": _figure(ps, {c}, False), "prefill_tok_s": _figure(ps, {c}, True)}
                           for c in sorted({r["category"] for p in ps for r in _rows(p) if "category" in r})}
                       for k, ps in receipts.items() if ps},
        "standard_v1": sv, "sessions": sessions,
    }


def _judge(engines, receipts):
    judged = {}
    for fig, bands in FIGURES.items():
        judged[fig] = {}
        for band, (kind, keys) in bands.items():
            ent = {n: {**_figure(receipts[n][kind], keys, fig == "prefill"), "track": engines[n]["track"]}
                   for n in engines}
            s = ent["strata"]
            ent["multiple"] = {n: round(ent[n]["median"] / s["median"], 2)
                               if s["complete"] and ent[n]["complete"] and s["median"] else None
                               for n in engines if n != "strata"}
            judged[fig][band] = ent
    out, seen = [], 0
    for fig, bands in judged.items():
        lo, hi = STRATA_RANGE["prefill" if fig == "prefill" else "decode"]
        for band, ent in bands.items():
            v = ent["strata"]["median"]
            seen += v is not None
            if v is not None and not lo <= v <= hi:
                out.append(f"{fig}.{band}")
    rng = {**STRATA_RANGE, "out_of_range": out, "pass": seen > 0 and not out}
    claim = {}
    for n in engines:
        if n != "strata":
            ms = [judged[f][b]["multiple"][n] for f, b in CLAIM]
            claim[n] = f"decode {min(ms):.2f}x, track {engines[n]['track']}" if rng["pass"] and None not in ms else None
    return judged, rng, claim


def cmd_h2h(run, cfg, args):
    shutil.copy2(cfg["strata_launch_script"], run.dir)
    engines = _h2h_engines(cfg, args)
    corpus = cfg.get("standard_v1_corpus")
    corpus = corpus if isinstance(corpus, str) and os.path.isfile(os.path.join(corpus, "MANIFEST.sha256")) else None
    order, sessions, stdv1 = [], {n: [] for n in engines}, {}
    receipts = {n: {k: [] for k in ("greedy", "sampled", "long", "longgen", "512k")} for n in engines}

    def bench(name, kind, label, *extra, timeout=STEP_S):
        out = os.path.join(run.dir, label + ".json")
        run.step(label, _tool(cfg, "bench_a2a_strata", "--url", engines[name]["url"], "--label", label, "--out", out,
                              "--cold-nonce", f"{label}-{uuid.uuid4().hex[:12]}", *extra), timeout, required=True)
        if kind:
            receipts[name][kind].append(out)

    def session(name, kind, jobs, no_guard=False):
        e = engines[name]
        order.append(name)
        with _served(run, f"{name}_server_{len(order)}", e["argv"](no_guard), e["url"], e["cwd"]) as info:
            sessions[name].append({**info, "kind": kind, "no_thinking_loop_guard": no_guard})
            jobs(name)

    def extras(name):
        bench(name, "sampled", f"{name}_sampled", "--temperature", "1.0")
        bench(name, "long", f"{name}_long", "--only-long", "--long-context", "128k,246k", "--timeout-s", "1800",
              timeout=4 * 1800 + 600)
        if corpus:
            stdv1[name] = os.path.join(run.dir, f"{name}_standard_v1.json")
            run.step(f"{name}_standard_v1", _tool(cfg, "bench_standard_v1_a2a", "--url", engines[name]["url"],
                                                  "--corpus-dir", corpus, "--label", f"{name}_standard_v1",
                                                  "--out", stdv1[name]), STEP_S, required=True)
        if engines[name]["max_seq"] >= 524288:
            bench(name, "512k", f"{name}_512k", "--only-long", "--long-context", "500k", "--timeout-s", "3600",
                  timeout=2 * 3600 + 600)

    def longgen(name):
        bench(name, "longgen", f"{name}_longgen", "--only-long", "--long-gen-tokens", "48000", "--timeout-s", "3600",
              timeout=3600 + 600)

    for n in engines:
        session(n, "warmup", lambda name: bench(name, None, f"{name}_warmup"))
    for i in (1, 2, 3):
        for n in engines:
            session(n, "greedy", lambda name: bench(name, "greedy", f"{name}_greedy_{i}"))
    for n in engines:
        session(n, "extras", extras)
    for n in engines:
        if engines[n]["max_seq"] >= 524288:
            session(n, "longgen", longgen, no_guard=n != "strata")
    judged, rng, claim = _judge(engines, receipts)
    run.finish({"track": args.track, "launch_script": os.path.basename(cfg["strata_launch_script"]),
                "start_order": order,
                "engines": {n: _engine_summary(e, sessions[n], receipts[n], stdv1.get(n)) for n, e in engines.items()},
                "judged": judged, "strata_in_range": rng, "claim": claim,
                "sanity_llama": _sanity_llama(run, cfg) if args.sanity_llama else None})


def _replay_keys(a):
    if len(a.paths) != 2:
        raise ValueError("replay needs REF and CAND trace directories")
    for d in a.paths:
        if not os.path.isfile(os.path.join(d, "steps.jsonl")):
            raise ValueError(f"replay: no steps.jsonl in {d}")
    return []


def cmd_replay(run, cfg, args):
    ref, cand = args.paths
    res = run.call("compare", lambda: trace.compare(trace.read_trace(ref), trace.read_trace(cand), False, allow_same_path=True))
    run.finish({**res, "ref": ref, "cand": cand, "source": "compare.log"}, failed=None if res["pass"] else "compare")


def _h2h_check(cfg, a):
    _local(cfg.get("strata_url"))
    if not a.strata_only:
        _local(cfg.get("qwen4_url"))


def _mixed_check(cfg, a):
    if a.verify:
        try:
            with open(a.layers, encoding="utf-8") as f:
                layers = json.load(f)
        except (OSError, ValueError) as e:
            raise ValueError(f"--layers {a.layers}: {e}")
        if not isinstance(layers, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in layers):
            raise ValueError(f"--layers {a.layers}: not a list of layer numbers")
    elif not isinstance(cfg.get("mixed_trunk_gguf"), str) or not cfg["mixed_trunk_gguf"]:
        raise ValueError("config key 'mixed_trunk_gguf': missing or empty")


CHECKS = {"h2h": _h2h_check, "mixed-plan": _mixed_check}

SUBCOMMANDS = {
    "check-model": (["trunk_gguf", "ple_gguf", "gguf_check_exe"], cmd_check_model),
    "risk": (["selftest_exe"], cmd_risk),
    "ref-smoke": (ENGINE_KEYS + ["tokenizer_dir"], cmd_ref_smoke),
    "r9": (ENGINE_KEYS + ["tokenizer_dir"], cmd_r9),
    "mixed-plan": (_mixed_keys, cmd_mixed_plan),
    "gate-a": (ENGINE_KEYS + ["tokenizer_dir"], cmd_gate_a),
    "gate-b": (_gate_b_keys, cmd_gate_b),
    "h2h": (_h2h_keys, cmd_h2h),
    "replay": (_replay_keys, cmd_replay),
    "tree-log": (ENGINE_KEYS + ["tokenizer_dir"], cmd_tree_log),
    "experiments": (ENGINE_KEYS + ["tokenizer_dir", "selftest_exe"], cmd_experiments),
    "day-one": (["selftest_exe"], cmd_day_one),
    "offline": (ENGINE_KEYS + ["tokenizer_dir"], cmd_offline),
    "fast-kernels": (["engine_exe", "selftest_exe"], cmd_fast_kernels),
    "fast-smoke": (ENGINE_KEYS + ["tokenizer_dir"], cmd_fast_smoke),
    "fast-invariance": (ENGINE_KEYS + ["tokenizer_dir"], cmd_fast_invariance),
    "fast-replay": (ENGINE_KEYS + ["tokenizer_dir"], cmd_fast_replay),
    "fast-prefill": (ENGINE_KEYS + ["tokenizer_dir"], cmd_fast_prefill),
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.amd.run")
    ap.add_argument("subcommand", choices=sorted(SUBCOMMANDS))
    ap.add_argument("paths", nargs="*", help="replay: REF CAND trace directories")
    ap.add_argument("--config", required=True)
    ap.add_argument("--quick", action="store_true",
                    help="risk, experiments: soak for 2 minutes; tree-log, offline: 20 HumanEval problems; "
                         "offline: no 250K-token run; fast-kernels: short frame test; fast-replay: 200 steps, "
                         "no long snapshots; fast-prefill: 2K only")
    ap.add_argument("--path", choices=("ref", "fast"), default="ref", help="gate-a, gate-b: engine path")
    ap.add_argument("--no-paging", action="store_true", help="day-one: skip the memory sweep")
    ap.add_argument("--profile", help="mixed-plan: R10 expert profile")
    ap.add_argument("--share", type=float, help="mixed-plan: share of expert layers at 3 bits")
    ap.add_argument("--verify", action="store_true", help="mixed-plan: check the quantised file")
    ap.add_argument("--layers", help="mixed-plan --verify: layers.json of the plan run")
    ap.add_argument("--track", default=SAME, help="gate-b, h2h: weight track")
    ap.add_argument("--baseline", help="gate-b lighter track: same-file gate-b run directory")
    ap.add_argument("--strata-only", action="store_true", help="h2h: R8 alone")
    ap.add_argument("--sanity-llama", action="store_true", help="h2h: stock llama.cpp greedy tokens")
    a = ap.parse_args(argv)
    if a.paths and a.subcommand != "replay":
        ap.error(f"unexpected arguments: {' '.join(a.paths)}")
    if a.path != "ref" and a.subcommand not in ("gate-a", "gate-b"):
        ap.error("--path is for gate-a and gate-b")
    required, fn = SUBCOMMANDS[a.subcommand]
    try:
        cfg = load_config(a.config, required(a) if callable(required) else required)
        if a.subcommand in CHECKS:
            CHECKS[a.subcommand](cfg, a)
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    try:
        with Run(a.subcommand, cfg) as run:
            fn(run, cfg, a)
    except (Exception, KeyboardInterrupt) as e:
        print(f"failed: {e!r}", file=sys.stderr)
        return 1
    return 0 if run.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import namedtuple

from tools.amd import gguf_inspect
from tools.gpu_mem import query_gpu_mem_mib

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH_DIR = os.path.join(REPO, "benchmarks", "a2a_rx7900xtx_heretic_v2_ud_iq4xs")
HASHED = ("engine_exe", "selftest_exe", "gguf_check_exe", "trunk_gguf", "ple_gguf", "dflash",
          "llama_server_exe", "llama_quantize_exe", "mixed_trunk_gguf")

StepResult = namedtuple("StepResult", "rc log_path seconds")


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
        out = subprocess.run([exe, "--check", "r0"], capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            d = json.loads(line)
            if str(d.get("check", "")).lower() == "r0":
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
        self.name, self.steps, self.done, self.current = name, [], False, None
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
        self.done = True

    def _fail(self, step, error=None):
        if not self.done:
            self._write("failed", step or self.current, error=error)

    def finish(self, results):
        self._write("ok", results=results)

    def _tee(self, pipe, log):
        for line in pipe:
            log.write(line)
            with self._lock:
                with open(self.run_log, "a", encoding="utf-8") as f:
                    f.write(line)

    def step(self, step_name, argv, timeout_s, env=None, required=False):
        self.current = step_name
        log_path = os.path.join(self.dir, f"{step_name}.log")
        t0 = time.time()
        timed_out = False
        with open(log_path, "w", encoding="utf-8", buffering=1) as log:
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1,
                                 env={**os.environ, "PYTHONUTF8": "1", **(env or {})})
            t = threading.Thread(target=self._tee, args=(p.stdout, log), daemon=True)
            t.start()
            try:
                p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
            except BaseException:
                p.kill()
                p.wait()
                raise
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                t.join(5)
                p.stdout.close()
        res = StepResult(p.returncode, log_path, round(time.time() - t0, 2))
        self.steps.append({"name": step_name, "rc": res.rc, "seconds": res.seconds, "log": os.path.basename(log_path),
                           "timed_out": timed_out})
        self.current = None
        if timed_out or (required and res.rc != 0):
            self._fail(step_name, f"timeout after {timeout_s}s" if timed_out else f"rc {res.rc}")
            raise StepFailed(step_name)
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


def cmd_check_model(run, cfg):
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
    run.finish({"ple_status": ple["status"], "ple": ple, "sha256": sums,
                "expert_types": {str(n): names(t) for n, t in gguf_inspect.expert_types(trunk).items()}})


SUBCOMMANDS = {"check-model": (["trunk_gguf", "ple_gguf", "gguf_check_exe"], cmd_check_model)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.amd.run")
    ap.add_argument("subcommand", choices=sorted(SUBCOMMANDS))
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    required, fn = SUBCOMMANDS[a.subcommand]
    try:
        cfg = load_config(a.config, required)
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    try:
        with Run(a.subcommand, cfg) as run:
            fn(run, cfg)
    except (Exception, KeyboardInterrupt) as e:
        print(f"failed: {e!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

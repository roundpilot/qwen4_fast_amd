import contextlib
import io
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from tools import serve


class _Stop(Exception):
    pass


class FakeProc:
    def __init__(self):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("T 5\nDONE 1 0 0 1\n")

    def poll(self):
        return None


def request_line(sampling, temperature, **kw):
    worker = serve.EngineWorker.__new__(serve.EngineWorker)
    worker.default_mode = "hybrid"
    worker.sampling_enabled = sampling
    worker.sample_penalties_supported = False
    worker.delta_prompt_supported = False
    worker._last_prompt_arr = None
    worker.lock = serve.threading.Lock()
    worker.proc = FakeProc()
    list(worker.stream_tokens([1, 2, 3], 8, [9], temperature=temperature, **kw))
    return worker.proc.stdin.getvalue()


def run_main(argv, gen_s=False, prefix_cache=False):
    """Run serve.main() up to ServerContext; return (engine cmd, context kwargs)."""
    seen = {}

    def fake_worker(cmd, **kw):
        seen["cmd"] = list(cmd)
        return MagicMock()

    def fake_ctx(**kw):
        seen["ctx"] = kw
        raise _Stop

    with tempfile.TemporaryDirectory() as tok, \
            patch("sys.argv", ["serve.py", "--tokenizer", tok, "--engine-cmd", "fake-engine"] + argv), \
            patch.object(serve, "ThreadingHTTPServer", MagicMock), \
            patch.object(serve, "load_qwen4_tokenizer", return_value=MagicMock()), \
            patch.object(serve, "binary_supports_sampling", return_value=gen_s), \
            patch.object(serve, "binary_supports_prefix_cache", return_value=prefix_cache), \
            patch.object(serve, "EngineWorker", fake_worker), \
            patch.object(serve, "ServerContext", fake_ctx):
        with contextlib.suppress(_Stop):
            serve.main()
    return seen["cmd"], seen["ctx"]


class GreedyRoutingTests(unittest.TestCase):
    def test_temperature_zero_uses_sampling_command(self):
        # observed: with sampling enabled a temperature-0 request is sent as GEN_S
        line = request_line(True, 0.0)
        self.assertTrue(line.startswith("GEN_S hybrid 8 0 "), line)

    def test_greedy_command_only_when_sampling_disabled(self):
        self.assertTrue(request_line(False, 0.0).startswith("GEN hybrid 8 9 "))

    def test_temperature_positive_uses_sampling_command(self):
        self.assertTrue(request_line(True, 0.7).startswith("GEN_S hybrid 8 0.7 "))

    def test_engine_cmd_gets_allow_sampling_only_when_binary_has_gen_s(self):
        cmd, _ = run_main([], gen_s=True)
        self.assertIn("--allow-sampling", cmd)
        cmd, _ = run_main([], gen_s=False)
        self.assertNotIn("--allow-sampling", cmd)

    def test_default_prefix_cache_slots_is_four(self):
        cmd, _ = run_main([], prefix_cache=True)
        i = cmd.index("--prefix-cache-slots")
        self.assertEqual(cmd[i:i + 2], ["--prefix-cache-slots", "4"])

    def test_no_thinking_loop_guard_flag_turns_guard_off(self):
        _, ctx = run_main([])
        self.assertTrue(ctx["thinking_loop_guard"])
        _, ctx = run_main(["--no-thinking-loop-guard"])
        self.assertFalse(ctx["thinking_loop_guard"])


if __name__ == "__main__":
    unittest.main()

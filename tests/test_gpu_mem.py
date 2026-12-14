import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gpu_mem  # noqa: E402
import bench_a2a_strata  # noqa: E402
import bench_standard_v1_a2a  # noqa: E402
import serve  # noqa: E402


def fake(smi, counter="1073741824\n22548578304\n"):
    def run(argv, *a, **k):
        if argv[0] == "nvidia-smi":
            if isinstance(smi, Exception):
                raise smi
            return smi
        assert any(".CookedValue" in x for x in argv)
        if isinstance(counter, Exception):
            raise counter
        return counter
    return run


class GpuMemTests(unittest.TestCase):
    def test_nvidia_smi_first_line(self):
        with patch("subprocess.check_output", fake("20480\n1024\n")):
            self.assertEqual(gpu_mem.query_gpu_mem_mib(), 20480)

    def test_windows_counter_takes_largest(self):
        with patch("subprocess.check_output", fake(FileNotFoundError())), patch("sys.platform", "win32"):
            self.assertEqual(gpu_mem.query_gpu_mem_mib(), 21504)

    def test_counter_garbage_returns_none(self):
        with patch("subprocess.check_output", fake(FileNotFoundError(), "n/a\n")), patch("sys.platform", "win32"):
            self.assertIsNone(gpu_mem.query_gpu_mem_mib())

    def test_linux_without_nvidia_returns_none(self):
        with patch("subprocess.check_output", fake(FileNotFoundError())), patch("sys.platform", "linux"):
            self.assertIsNone(gpu_mem.query_gpu_mem_mib())

    def test_timeout_returns_none(self):
        exc = subprocess.TimeoutExpired("x", 3)
        with patch("subprocess.check_output", fake(exc, exc)), patch("sys.platform", "win32"):
            self.assertIsNone(gpu_mem.query_gpu_mem_mib())

    def test_bench_tools_use_shared_probe(self):
        self.assertIs(bench_a2a_strata.query_gpu_mem_mib, gpu_mem.query_gpu_mem_mib)
        self.assertIs(bench_standard_v1_a2a.query_gpu_mem_mib, gpu_mem.query_gpu_mem_mib)

    def test_serve_probe_falls_back(self):
        with patch("subprocess.check_output", fake(FileNotFoundError())), patch("sys.platform", "win32"):
            self.assertEqual(
                serve.probe_gpu_memory(),
                {"gpu_vram_used_mb": 21504, "memory_type": "dedicated"},
            )

    def test_serve_probe_does_not_grow_sys_path(self):
        tools = str(Path(serve.__file__).resolve().parent)
        with patch("subprocess.check_output", fake(FileNotFoundError())), patch("sys.platform", "win32"), \
                patch.object(sys, "path", [x for x in sys.path if x != tools]):
            serve.probe_gpu_memory()
            serve.probe_gpu_memory()
            self.assertLessEqual(sys.path.count(tools), 1)


if __name__ == "__main__":
    unittest.main()

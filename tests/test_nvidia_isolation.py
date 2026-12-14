import json
import unittest
from pathlib import Path

from tools.amd import isolation

ROOT = Path(__file__).resolve().parent.parent


class StripTests(unittest.TestCase):
    def test_else_branch_kept(self):
        src = "a\n#ifdef Q4_AMD_HIP\nx\n#else\ny\n#endif\nb\n"
        self.assertEqual(isolation.strip_amd(src), "a\ny\nb\n")

    def test_block_without_else_removed(self):
        self.assertEqual(isolation.strip_amd("a\n#ifdef Q4_AMD_HIP\nx\n#endif\nb\n"), "a\nb\n")

    def test_nested_conditional_inside_amd_block(self):
        src = "#ifdef Q4_AMD_HIP\n#ifdef _WIN32\nx\n#endif\n#else\ny\n#endif\n"
        self.assertEqual(isolation.strip_amd(src), "y\n")

    def test_ifndef_keeps_body(self):
        self.assertEqual(isolation.strip_amd("#ifndef Q4_AMD_HIP\ny\n#endif\n"), "y\n")

    def test_other_macros_untouched(self):
        src = "#ifdef _WIN32\nw\n#else\nl\n#endif\n"
        self.assertEqual(isolation.strip_amd(src), src)

    def test_unterminated_block_raises(self):
        with self.assertRaises(ValueError):
            isolation.strip_amd("#ifdef Q4_AMD_HIP\nx\n")


class BaselineTests(unittest.TestCase):
    def test_every_guarded_file_matches_baseline(self):
        base = json.loads((ROOT / "tests" / "nvidia_baseline.json").read_text())
        self.assertEqual(sorted(base), sorted(isolation.GUARDED))
        for rel in isolation.GUARDED:
            self.assertEqual(isolation.guard_sha256(rel), base[rel], rel)

    def test_forbidden_files_hashed_raw(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for rel in ("csrc/engine.cu", "csrc/engine_iq.cu"):
                f = Path(d, rel)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"a\n#ifdef Q4_AMD_HIP\nx\n#endif\n")
            clean = Path(d, "clean")
            clean.write_bytes(b"a\n")
            self.assertNotEqual(isolation.guard_sha256("csrc/engine.cu", Path(d)),
                                isolation.visible_sha256(clean))
            self.assertEqual(isolation.guard_sha256("csrc/engine_iq.cu", Path(d)), isolation.visible_sha256(clean))


if __name__ == "__main__":
    unittest.main()

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLAGS = "-x hip -O3 -fno-fast-math -ffp-contract=off -DQ4_AMD_HIP --offload-arch=gfx1100"
SCRIPT = ROOT / "scripts" / "amd" / "build_home.ps1"
WORKFLOW = ROOT / ".github" / "workflows" / "amd.yml"


class BuildScriptTest(unittest.TestCase):
    def test_same_flags(self):
        for p in (SCRIPT, WORKFLOW):
            self.assertIn(FLAGS, p.read_text(encoding="utf-8"), p.name)

    def test_script_changes_nothing(self):
        text = SCRIPT.read_text(encoding="utf-8")
        for bad in ("Set-ItemProperty", "reg add", "TdrDelay", "Start-Process -Verb RunAs"):
            self.assertNotIn(bad, text)
        self.assertIn("HIP SDK not found.", text)

    def test_workflow_scope(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        on = text.split("\njobs:")[0]
        self.assertEqual(re.findall(r"- '([^']+)'", on), ["amd/**"])
        self.assertIn("workflow_dispatch:", on)
        self.assertIn("contents: read", on)
        self.assertNotRegex(text, r"build-release|ci\.yml")


if __name__ == "__main__":
    unittest.main()

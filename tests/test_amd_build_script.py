import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FLAGS = "-x hip -O3 -fno-fast-math -ffp-contract=off -DQ4_AMD_HIP --offload-arch=gfx1100 -fhip-fp32-correctly-rounded-divide-sqrt"
SCRIPT = ROOT / "scripts" / "amd" / "build_home.ps1"
CHECK = ROOT / "scripts" / "amd" / "check_imports.ps1"
WORKFLOW = ROOT / ".github" / "workflows" / "amd.yml"
PWSH = shutil.which("pwsh") or shutil.which("powershell")


class BuildScriptTest(unittest.TestCase):
    def test_same_flags(self):
        self.assertIn(FLAGS, SCRIPT.read_text(encoding="utf-8"))

    def test_linux_jobs_use_the_same_core_flags(self):
        wf = WORKFLOW.read_text(encoding="utf-8")
        lines = re.findall(r"^\s*HIP_?FLAGS:\s*(.+)$", wf, re.M)
        self.assertEqual(len(lines), 2)  # hip-selftest and hip-linux
        core = set(FLAGS.split()) | {"-std=c++17", "-Werror=ignored-attributes"}
        for line in lines:
            self.assertTrue(core <= set(line.split()), core - set(line.split()))
        self.assertIn("'-Werror=ignored-attributes'", SCRIPT.read_text(encoding="utf-8"))

    def test_windows_job_uses_script(self):
        job = WORKFLOW.read_text(encoding="utf-8").split("\n  hip-windows:")[1]
        self.assertIn("scripts\\amd\\build_home.ps1 -HipPath", job)
        # the build goes through the script; the one clang call is the device-only object for probes.json, with the same flags
        steps = job.split("\n      - ")
        self.assertEqual([st.splitlines()[0] for st in steps if "clang++" in st], ["name: Probe report from the Windows build"])
        cc = [l for l in job.splitlines() if "--cuda-device-only" in l]
        self.assertEqual(len(cc), 1)
        core = set(FLAGS.split()) | {"-std=c++17", "-Werror=ignored-attributes"}
        self.assertTrue(core <= set(cc[0].split()), core - set(cc[0].split()))
        self.assertIn("test_gguf_trunk.exe", job)
        self.assertIn("-BuildNote", job)
        self.assertIn("pwsh -NoProfile -File scripts\\amd\\check_imports.ps1", job)
        self.assertNotIn("powershell -", job)
        self.assertEqual(job.count("LASTEXITCODE"), 4)

    def test_probes_copied_before_hashing(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertLess(text.index('"$out\\probes.json"'), text.index("SHA256SUMS.txt"))
        job = WORKFLOW.read_text(encoding="utf-8").split("\n  hip-windows:")[1]
        self.assertIn("-Probes probes\\probes.json", job)
        self.assertLess(job.index("name: Probe report from the Windows build"), job.index("name: Build executables"))

    def test_hashes_recursive_and_script_hardened(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertRegex(text, r"Get-ChildItem \$out -File -Recurse")
        self.assertIn("unknown", text)
        self.assertIn("Remove-Item $out -Recurse", text)
        self.assertIn("No gfx1100 files", text)

    def test_git_fallback_leaves_exit_code_zero(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertRegex(text, r"try \{[^\n]*git -C \$root rev-parse HEAD")  # PS 5.1 with Stop throws on git's stderr
        self.assertIn("$global:LASTEXITCODE = 0", text)  # a non-checkout leaves 128
        self.assertEqual(text.rstrip().splitlines()[-1], "exit 0")

    def test_parse_step_covers_both_scripts(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("'build_home.ps1', 'check_imports.ps1'", text)

    @unittest.skipUnless(PWSH, "no PowerShell")
    def test_check_imports_fails_on_empty_folder(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([PWSH, "-NoProfile", "-File", str(CHECK), d], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("No binaries", r.stdout + r.stderr)

    def test_script_changes_nothing(self):
        text = SCRIPT.read_text(encoding="utf-8")
        for bad in ("Set-ItemProperty", "reg add", "TdrDelay", "Start-Process -Verb RunAs"):
            self.assertNotIn(bad, text)
        self.assertIn("HIP SDK not found.", text)

    def test_workflow_scope(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        on = text.split("\njobs:")[0]
        self.assertEqual(re.findall(r"^\s+- ['\"]?([^'\"\s]+)['\"]?\s*$", on.split("branches:")[1].split("workflow_dispatch")[0], re.M), ["amd/**"])
        self.assertIn("workflow_dispatch:", on)
        self.assertIn("contents: read", on)
        self.assertNotRegex(text, r"build-release|ci\.yml")


if __name__ == "__main__":
    unittest.main()

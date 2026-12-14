import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import eval_accuracy  # noqa: E402

ANS = "#### 42"
IDS = [ord(c) for c in ANS]


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def engine_stdout(tag, ids_tag):
    return (f"=== PROMPT_IDX 0 (1 tokens) ===\n[{tag}] {len(IDS)} tokens | 10.0 tok/s | avg_accept=2.500\n"
            f"ALL_{ids_tag}_IDS:" + ",".join(map(str, IDS)) + "\n")


def run_main(extra, stdout):
    """Run main on one GSM8K row against a doubled engine; return (cmds, summary)."""
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    with tempfile.TemporaryDirectory() as td:
        argv = ["eval_accuracy.py", "--suite", "gsm8k", "--gsm-limit", "1",
                "--out-prefix", td + "/o"] + extra
        with patch.object(eval_accuracy, "load_tokenizer", return_value=FakeTok()), \
                patch.object(eval_accuracy, "load_gsm8k", return_value=[{"question": "q", "answer": ANS}]), \
                patch.object(eval_accuracy.subprocess, "run", fake_run), \
                patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            eval_accuracy.main()
        summary = json.loads(Path(td, "o_gsm8k1.json").read_text())
    return cmds, summary


class ModeArgTests(unittest.TestCase):
    def test_mode_reaches_engine_command(self):
        cmds, _ = run_main(["--configs", "CUSTOM", "--mode", "nospec"], engine_stdout("NOSPEC", "NOSPEC"))
        i = cmds[0].index("--mode")
        self.assertEqual(cmds[0][i:i + 2], ["--mode", "nospec"])

    def test_nospec_outputs_read(self):
        _, s = run_main(["--configs", "CUSTOM", "--mode", "nospec"], engine_stdout("NOSPEC", "NOSPEC"))
        self.assertEqual(s["CUSTOM"]["correct"], 1)
        self.assertEqual(s["CUSTOM"]["avg_accept"], 2.5)

    def test_hybrid_outputs_read(self):
        _, s = run_main(["--configs", "CUSTOM", "--mode", "hybrid"], engine_stdout("HYBRID", "DFLASH2"))
        self.assertEqual(s["CUSTOM"]["correct"], 1)
        self.assertEqual(s["CUSTOM"]["avg_accept"], 2.5)

    def test_hybrid_outputs_read_from_hybrid_ids(self):
        _, s = run_main(["--configs", "CUSTOM", "--mode", "hybrid"], engine_stdout("HYBRID", "HYBRID"))
        self.assertEqual(s["CUSTOM"]["correct"], 1)

    def test_dflash2_mode_ignores_hybrid_ids(self):
        out = engine_stdout("DFLASH2", "DFLASH2") + "ALL_HYBRID_IDS:1,2\n"
        _, s = run_main(["--configs", "CUSTOM", "--mode", "dflash2"], out)
        self.assertEqual(s["CUSTOM"]["correct"], 1)

    def test_custom_config_uses_engine_args(self):
        path = "C:/my models/m.gguf"
        cmds, _ = run_main(["--bin", "C:/eng/q.exe", "--configs", "CUSTOM", "--engine-arg=--model", "--engine-arg", path],
                           engine_stdout("DFLASH2", "DFLASH2"))
        self.assertIn("--model", cmds[0])
        self.assertIn(path, cmds[0])
        self.assertFalse([a for a in cmds[0] if "/root" in a])

    def test_default_mode_is_dflash2(self):
        cmds, s = run_main(["--configs", "CUSTOM"], engine_stdout("DFLASH2", "DFLASH2"))
        i = cmds[0].index("--mode")
        self.assertEqual(cmds[0][i + 1], "dflash2")
        self.assertEqual(s["CUSTOM"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()

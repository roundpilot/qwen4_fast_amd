import contextlib
import io
import json
import os
import subprocess
import struct
import tempfile
import unittest

from tests.test_amd_gguf_inspect import make_gguf
from tools.amd import mixed_track as m

IQ3, IQ4 = 18, 23


def info(layers=40, low=(), extra=None, drop=None):
    ts = [{"name": "token_embd.weight", "type": 8, "dims": [4, 4]}]
    for l in range(layers):
        t = IQ3 if l in low else IQ4
        for k in ("gate", "up", "down"):
            ts.append({"name": f"blk.{l}.ffn_{k}_exps.weight", "type": t, "dims": [8, 8, 256]})
    for e in extra or []:
        ts.append(e)
    return {"tensors": [t for t in ts if t["name"] != drop]}


class MixedTrack(unittest.TestCase):
    def test_profile_roundtrip_and_bad_magic(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "p.bin")
            body = struct.pack("<10240I", *range(10240))
            with open(p, "wb") as f:
                f.write(struct.pack("<I", 0x50453451) + body)
            r = m.read_profile(p)
            self.assertEqual((len(r), len(r[0]), r[1][0]), (40, 256, 256))
            with open(p, "wb") as f:
                f.write(struct.pack("<I", 1) + body)
            with self.assertRaises(ValueError):
                m.read_profile(p)
            with open(p, "wb") as f:
                f.write(struct.pack("<I", 0x50453451) + body[:-4])
            with self.assertRaises(ValueError):
                m.read_profile(p)

    def test_choose_layers_counts(self):
        p = [[100] * 256 for _ in range(40)]
        self.assertEqual(len(m.choose_layers(p, 0.25)), 10)
        self.assertEqual(len(m.choose_layers(p, 0.42)), 17)

    def test_choose_layers_prefers_cold_layers(self):
        p = [[100] * 256 if l < 30 else [0] * 256 for l in range(40)]
        self.assertEqual(m.choose_layers(p, 0.25), list(range(39, 29, -1)))

    def test_share_above_half_rejected(self):
        p = [[1] * 256 for _ in range(40)]
        for s in (0.6, 0, -0.1):
            with self.assertRaises(ValueError):
                m.choose_layers(p, s)

    def test_command_for_quantized_source(self):
        c = m.quantize_command("lq", "a.gguf", "b.gguf", [39, 38], True)
        self.assertIn("--allow-requantize", c)
        self.assertEqual(c.count("--tensor-type"), 6)
        self.assertIn("blk.38.ffn_down_exps.weight=iq3_xxs", c)
        self.assertEqual(c[0], "lq")
        self.assertEqual(c[-3:], ["a.gguf", "b.gguf", "COPY"])

    def test_command_for_full_precision_source(self):
        self.assertNotIn("--allow-requantize", m.quantize_command("lq", "a", "b", [1], False))

    def test_verify_accepts_correct_output(self):
        self.assertEqual(m.verify(info(), info(low={39, 38}), [39, 38]), [])

    def test_verify_flags_untouched_layer_changed(self):
        e = m.verify(info(), info(low={39, 38, 5}), [39, 38])
        self.assertEqual(len(e), 3)
        self.assertTrue(all("blk.5." in x for x in e))

    def test_verify_flags_dense_tensor_changed(self):
        dst = info(low={39})
        dst["tensors"][0]["type"] = 1
        e = m.verify(info(), dst, [39])
        self.assertEqual(len(e), 1)
        self.assertIn("token_embd.weight", e[0])

    def test_verify_flags_missing_tensor(self):
        e = m.verify(info(), info(low={39}, drop="blk.3.ffn_up_exps.weight"), [39])
        self.assertEqual(len(e), 1)
        self.assertIn("blk.3.ffn_up_exps.weight", e[0])

    def test_verify_flags_dims_changed_in_chosen_layer(self):
        dst = info(low={39})
        dst["tensors"][-1]["dims"] = [8, 8, 128]
        e = m.verify(info(), dst, [39])
        self.assertEqual(len(e), 1)
        self.assertIn("dims", e[0])

    def test_verify_flags_requested_layer_missing(self):
        e = m.verify(info(layers=10), info(layers=10), [39])
        self.assertTrue(e)
        self.assertTrue(all("blk.39." in x for x in e))

    def test_command_prints_quoted_line_and_json_argv(self):
        with tempfile.TemporaryDirectory() as d:
            src, lay = os.path.join(d, "my models", "src.gguf"), os.path.join(d, "layers.json")
            os.makedirs(os.path.dirname(src))
            make_gguf(src, [("blk.1.ffn_gate_exps.weight", 0, [4], 16)])
            with open(lay, "w") as f:
                json.dump([1], f)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = m.main(["command", "--llama-quantize", "C:/my tools/lq.exe", "--src", src,
                             "--dst", os.path.join(d, "out dir", "d.gguf"), "--layers", lay])
        line, js = out.getvalue().splitlines()
        argv = json.loads(js)
        self.assertEqual((rc, argv[0], argv[-3]), (0, "C:/my tools/lq.exe", src))
        self.assertEqual(line, subprocess.list2cmdline(argv))
        self.assertIn('"C:/my tools/lq.exe"', line)


if __name__ == "__main__":
    unittest.main()

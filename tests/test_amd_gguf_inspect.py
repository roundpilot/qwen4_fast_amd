import os
import struct
import tempfile
import unittest

from tools.amd import gguf_inspect as g


def _s(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, tensors, version=3, kv=None, magic=b"GGUF", trim=0, data_pad=True):
    """tensors: [(name, type, dims, nbytes)]; kv: {key: uint32}."""
    kv = kv or {}
    b = magic + struct.pack("<IQQ", version, len(tensors), len(kv))
    for k, v in kv.items():
        b += _s(k) + struct.pack("<II", 4, v)
    off = 0
    for name, t, dims, nb in tensors:
        b += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        b += struct.pack("<IQ", t, off)
        off += (nb + 31) // 32 * 32
    b += b"\0" * (-len(b) % 32)
    if data_pad:
        b += b"\0" * off
    with open(path, "wb") as f:
        f.write(b[:len(b) - trim] if trim else b)


class T(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.p = os.path.join(d.name, "m.gguf")

    def ple(self, t, nb=72 * 4, name=g.PLE_NAME):
        make_gguf(self.p, [(name, t, [128, 4], nb)])
        return g.check_ple(g.read_gguf(self.p))

    def test_lists_tensors_in_order(self):
        make_gguf(self.p, [("a", 0, [4], 16), ("b", 8, [32, 2], 68)])
        i = g.read_gguf(self.p)
        self.assertEqual([(t["name"], t["type"], t["type_name"], t["dims"], t["offset"]) for t in i["tensors"]],
                         [("a", 0, "F32", [4], 0), ("b", 8, "Q8_0", [32, 2], 32)])
        self.assertEqual((i["version"], i["alignment"]), (3, 32))

    def test_ple_iq4_nl_ok(self):
        r = self.ple(20)
        self.assertEqual((r["status"], r["row_bytes"], r["rows"]), ("ok", 72, 4))

    def test_ple_q4_0_needs_decoder(self):
        r = self.ple(2)
        self.assertEqual((r["status"], r["row_bytes"]), ("needs_q4_0", 72))

    def test_ple_wrong_first_tensor(self):
        r = self.ple(20, name="token_embd.weight")
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("token_embd.weight", r["errors"][0])

    def test_ple_q6_k_unsupported(self):
        r = self.ple(14, nb=210 * 4)
        self.assertEqual(r["status"], "unsupported")
        self.assertIn("Q6_K", r["errors"][0])

    def raw(self, body):
        with open(self.p, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + body)

    def test_huge_string_length_is_gguf_error(self):
        self.raw(struct.pack("<Q", 1 << 62) + b"k")
        with self.assertRaises(g.GgufError):
            g.read_gguf(self.p)

    def test_split_count_wrong_type_is_gguf_error(self):
        for body in (_s("split.count") + struct.pack("<I", 8) + _s("2"),
                     _s("split.count") + struct.pack("<I", 7) + b"\x01",
                     _s("split.count") + struct.pack("<If", 6, 2.0)):
            self.raw(body)
            with self.assertRaises(g.GgufError):
                g.read_gguf(self.p)

    def test_nested_array_depth_is_bounded(self):
        arr = struct.pack("<IQ", 9, 1) * 40 + struct.pack("<IQ", 4, 0)
        self.raw(_s("a") + struct.pack("<I", 9) + arr)
        with self.assertRaisesRegex(g.GgufError, "depth"):
            g.read_gguf(self.p)

    def test_blk40_listed_not_rejected(self):
        make_gguf(self.p, [("blk.40.attn_q.weight", 0, [4], 16)])
        self.assertEqual(g.read_gguf(self.p)["tensors"][0]["name"], "blk.40.attn_q.weight")

    def test_expert_types_mixed_layers(self):
        ts = [(f"blk.{n}.ffn_{k}_exps.weight", t, [256], nb)
              for n, t, nb in ((0, 23, 136), (1, 18, 98)) for k in ("gate", "up", "down")]
        make_gguf(self.p, ts)
        self.assertEqual(g.expert_types(g.read_gguf(self.p)), {0: (23, 23, 23), 1: (18, 18, 18)})

    def test_bad_magic_raises(self):
        make_gguf(self.p, [], magic=b"GGUX")
        with self.assertRaises(g.GgufError):
            g.read_gguf(self.p)

    def test_bad_version_raises(self):
        make_gguf(self.p, [], version=1)
        with self.assertRaises(g.GgufError):
            g.read_gguf(self.p)

    def test_truncated_header_raises(self):
        make_gguf(self.p, [("abc", 0, [4], 16)], data_pad=False)
        with open(self.p, "r+b") as f:
            f.truncate(40)
        with self.assertRaises(g.GgufError):
            g.read_gguf(self.p)

    def test_tensor_past_eof_raises(self):
        make_gguf(self.p, [("big", 0, [4], 16)], trim=20)
        with self.assertRaises(g.GgufError) as c:
            g.read_gguf(self.p)
        self.assertIn("big", str(c.exception))

    def test_split_shard_reported(self):
        make_gguf(self.p, [], kv={"split.count": 3})
        with self.assertRaises(g.GgufError) as c:
            g.read_gguf(self.p)
        self.assertIn("split GGUF: 3 shards", str(c.exception))

    def raw(self, kv_bytes, n_kv=1):
        with open(self.p, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, n_kv) + kv_bytes)

    def test_huge_array_in_truncated_header_raises(self):
        for et, n in ((8, 1 << 40), (4, 1 << 40), (9, 1 << 40)):
            self.raw(_s("k") + struct.pack("<IIQ", 9, et, n))
            with self.assertRaises(g.GgufError):
                g.read_gguf(self.p)

    def test_oversized_string_length_in_array_raises(self):
        self.raw(_s("k") + struct.pack("<IIQ", 9, 8, 1) + struct.pack("<Q", 1 << 40))
        with self.assertRaisesRegex(g.GgufError, "truncated"):
            g.read_gguf(self.p)

    def test_bool_alignment_raises(self):
        self.raw(_s("general.alignment") + struct.pack("<I?", 7, True))
        with self.assertRaises(g.GgufError):
            g.read_gguf(self.p)

    def test_bad_alignment_raises(self):
        for a in (0, 3, 48):
            make_gguf(self.p, [("a", 0, [4], 16)], kv={"general.alignment": a})
            with self.assertRaises(g.GgufError):
                g.read_gguf(self.p)
        make_gguf(self.p, [("a", 0, [4], 16)], kv={"general.alignment": 32})
        self.assertEqual(g.read_gguf(self.p)["alignment"], 32)

    def test_negative_alignment_raises(self):
        with open(self.p, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _s("general.alignment") + struct.pack("<Ii", 5, -32))
        with self.assertRaises(g.GgufError):
            g.read_gguf(self.p)

    def test_ple_empty_dims_unsupported(self):
        r = g.check_ple({"tensors": [{"name": g.PLE_NAME, "type": 20, "type_name": "IQ4_NL", "dims": [], "offset": 0}]})
        self.assertEqual(r["status"], "unsupported")
        self.assertTrue(r["errors"])


if __name__ == "__main__":
    unittest.main()

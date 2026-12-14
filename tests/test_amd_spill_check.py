import os
import tempfile
import unittest

from tools.amd import spill_check as S

NOTES = """
Displaying notes found in: .note
  Owner                Data size 	Description
  AMDGPU               0x00000a1c	NT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
    ---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .name:           out
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_size: 8
    .name:           _ZN5q4amd13k_amd_tape_xyEPf
    .private_segment_fixed_size: {amd_priv}
    .sgpr_count:     18
    .symbol:         _ZN5q4amd13k_amd_tape_xyEPf.kd
    .vgpr_count:     42
    .wavefront_size: 32
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .name:           x
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
    .name:           _Z14k_gemv_iq4_refPf
    .private_segment_fixed_size: {ref_priv}
    .sgpr_count:     24
    .symbol:         _Z14k_gemv_iq4_refPf.kd
    .vgpr_count:     96
    .wavefront_size: 32
amdhsa.target:   amdgcn-amd-amdhsa--gfx1100
amdhsa.version:
  - 1
  - 2
...
"""


def notes(amd_priv=0, ref_priv=0):
    return NOTES.format(amd_priv=amd_priv, ref_priv=ref_priv)


class T(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name

    def cli(self, text):
        path, rep = os.path.join(self.d, "notes.txt"), os.path.join(self.d, "spills.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        rc = S.main([path, "--report", rep])
        with open(rep, encoding="utf-8") as f:
            return rc, f.read()

    def test_parses_kernels(self):
        ks = S.parse_notes(notes())
        self.assertEqual([k["name"] for k in ks], ["_ZN5q4amd13k_amd_tape_xyEPf", "_Z14k_gemv_iq4_refPf"])
        self.assertEqual([k["vgpr_count"] for k in ks], [42, 96])
        self.assertEqual(ks[0], {"name": "_ZN5q4amd13k_amd_tape_xyEPf", "private_segment_fixed_size": 0,
                                 "vgpr_count": 42, "sgpr_count": 18, "wavefront_size": 32})

    def test_enforced_kernel_with_scratch_fails(self):
        errs = S.check(S.parse_notes(notes(amd_priv=64)))
        self.assertEqual(len(errs), 1)
        self.assertIn("k_amd_tape_xy", errs[0])
        rc, report = self.cli(notes(amd_priv=64))
        self.assertEqual(rc, 1)

    def test_reference_kernel_with_scratch_reported_only(self):
        self.assertEqual(S.check(S.parse_notes(notes(ref_priv=64))), [])
        rc, report = self.cli(notes(ref_priv=64))
        self.assertEqual(rc, 0)
        self.assertIn("_Z14k_gemv_iq4_refPf", report)
        self.assertIn("| 64 |", report)

    def test_empty_notes_fail(self):
        self.assertEqual(S.parse_notes(""), [])
        rc, report = self.cli("Displaying notes found in: .note\n")
        self.assertEqual(rc, 1)

    def kern(self, name, priv=64):
        return {"name": name, "private_segment_fixed_size": priv, "vgpr_count": 1, "sgpr_count": 1, "wavefront_size": 32}

    def test_internal_linkage_kernel_enforced(self):
        self.assertEqual(S.base_name("_ZL12k_amd_staticPf"), "k_amd_static")
        self.assertEqual(len(S.check([self.kern("_ZL12k_amd_staticPf")])), 1)
        self.assertEqual(S.check([self.kern("_ZL14k_gemv_iq4_refPf")]), [])

    def test_unparseable_amd_symbol_fails_safe(self):
        for sym in ("_ZZ4mainE12k_amd_localPf", "_ZN5q4amd99k_amd_x"):
            self.assertEqual(len(S.check([self.kern(sym)])), 1, sym)
        self.assertEqual(S.check([self.kern("_ZZ4mainE9k_ref_loc")]), [])

    def test_nested_internal_linkage_and_template_args(self):
        self.assertEqual(S.base_name("_ZN5q4amdL13k_amd_tape_xyEPf"), "k_amd_tape_xy")
        self.assertEqual(S.base_name("_ZN5q4amd6HelperIiE9k_amd_fooEv"), "k_amd_foo")
        self.assertEqual(S.base_name("_ZN5q4amd6HelperIN1a1bEiE9k_amd_fooEv"), "k_amd_foo")
        for sym in ("_ZN5q4amdL13k_amd_tape_xyEPf", "_ZN5q4amd6HelperIiE9k_amd_fooEv"):
            self.assertEqual(len(S.check([self.kern(sym)])), 1, sym)

    def test_malformed_nested_symbol_fails_safe(self):
        self.assertIsNone(S.base_name("_ZN5q4amd6HelperIiEk_amd_fooEv"))
        self.assertEqual(len(S.check([self.kern("_ZN5q4amd6HelperIiEk_amd_fooEv")])), 1)
        self.assertEqual(S.check([self.kern("_ZN5q4amdXYZ")]), [])

    def test_truncated_symbol_does_not_raise(self):
        self.assertIsNone(S.base_name("_ZN5q4amd13"))

    def test_nested_const_qualifier(self):
        self.assertEqual(S.base_name("_ZNK5q4amd13k_amd_tape_xyEv"), "k_amd_tape_xy")


if __name__ == "__main__":
    unittest.main()

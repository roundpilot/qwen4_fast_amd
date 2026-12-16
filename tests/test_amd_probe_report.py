import json
import os
import tempfile
import unittest

from tools.amd import probe_report as P

DISASM = """
selftest_amd.co:\tfile format elf64-amdgpu

Disassembly of section .text:

0000000000001000 <void k_amd_fc_dot2<4>(unsigned char const*, int, int __attribute__((ext_vector_type(4))) const*, float*, unsigned int*)>:
 s_load_b128 s[4:7], s[0:1], null
 v_dual_dot2acc_f32_f16 v1, v2, v3 :: v_dual_dot2acc_f32_f16 v4, v5, v6
 v_dual_dot2acc_f32_f16 v7, v2, v8 :: v_dual_dot2acc_f32_f16 v9, v5, v10
 s_endpgm

0000000000002000 <void k_amd_fc_dot2<8>(unsigned char const*, int, int __attribute__((ext_vector_type(4))) const*, float*, unsigned int*)>:
 v_dual_dot2acc_f32_f16 v1, v2, v3 :: v_dual_mov_b32 v4, v5
 v_dual_mov_b32 v1, 0 :: v_dual_and_b32 v2, 15, v0
 v_dot2acc_f32_f16_e32 v7, v8, v9
 v_dual_dot2acc_f32_bf16 v1, v2, v3 :: v_dual_mov_b32 v4, v5
 s_endpgm

0000000000003000 <void k_amd_cgemm_i8<64>(unsigned char const*, float*)>:
 v_dual_mov_b32 v1, 0 :: v_dual_mov_b32 v2, 0
 s_endpgm

0000000000004000 <k_amd_nt_stream(unsigned int vector[4] const*, unsigned long, unsigned int*)>:
 s_load_dwordx2 s[0:1], s[4:5], 0x0 glc
 global_load_b128 v[0:3], v4, s[0:1] offset:16 slc
 global_load_b128 v[4:7], v4, s[0:1] slc
 s_endpgm

0000000000005000 <k_amd_handoff(unsigned int*, unsigned int*, int, unsigned int, unsigned int*)>:
 buffer_gl1_inv
 buffer_gl0_inv
 s_endpgm

0000000000006000 <k_amd_hwid(unsigned int*, unsigned int*)>:
 s_getreg_b32 s0, hwreg(HW_REG_HW_ID1)
 s_endpgm
"""


def kernel(name, body):
    return f"\n0000000000009000 <{name}(unsigned int*)>:\n" + "".join(f" {l}\n" for l in body)


class T(unittest.TestCase):
    def test_counts_pairs_per_template_instance(self):
        k = P.report(DISASM, "linux")["kernels"]
        self.assertEqual(k["k_amd_fc_dot2<4>"], {"dual_dot2acc_both": 2, "dual_dot2acc_one": 0, "dot2acc": 0, "dual_any": 2})
        self.assertEqual(k["k_amd_fc_dot2<8>"]["dual_any"], 3)
        self.assertEqual(k["k_amd_cgemm_i8<64>"], {"dual_dot2acc_both": 0, "dual_dot2acc_one": 0, "dot2acc": 0, "dual_any": 1})

    def test_pair_needs_both_halves_dot2acc(self):
        k = P.report(DISASM, "linux")["kernels"]["k_amd_fc_dot2<8>"]
        self.assertEqual((k["dual_dot2acc_both"], k["dual_dot2acc_one"], k["dot2acc"]), (0, 1, 1))

    def test_absent_kernel_is_null(self):
        r = P.report(kernel("k_amd_other", ["s_endpgm"]), "linux")
        self.assertEqual((r["nt_bits"], r["nt_loads"], r["handoff_inv"], r["hwid_reg"]), (None, None, None, None))
        self.assertEqual(r["barrier_inv"], {k: None for k in P.WAITERS})
        self.assertIsNone(r["kernels"]["k_amd_fc_sudot4<4>"])
        self.assertIsNone(r["kernels"]["k_amd_fc_iu8<8>"])
        self.assertIsNone(r["kernels"]["k_amd_cgemm_ring_mm"])
        self.assertNotIn("k_amd_other", r["kernels"])
        # an instance of a named kernel stands for it
        self.assertNotIn("k_amd_cgemm_i8", P.report(DISASM, "linux")["kernels"])

    def test_nt_bits_ignore_scalar_loads(self):
        r = P.report(DISASM, "linux")
        self.assertEqual((r["nt_bits"], r["nt_loads"]), (["slc"], 2))

    def test_nt_bits_empty_when_loads_carry_none(self):
        r = P.report(kernel("k_amd_nt_stream", ["s_load_b64 s[0:1], s[4:5], null glc", "global_load_b128 v[0:3], v4, s[0:1]",
                                                "flat_load_b32 v1, v[2:3]"]), "linux")
        self.assertEqual((r["nt_bits"], r["nt_loads"]), ([], 2))

    def test_handoff_inv_needs_gl1_then_gl0(self):
        self.assertIs(P.report(DISASM, "linux")["handoff_inv"], True)
        for body in (["buffer_gl0_inv", "buffer_gl1_inv"], ["buffer_gl1_inv", "s_waitcnt vmcnt(0)", "buffer_gl0_inv"], ["buffer_gl1_inv"]):
            self.assertIs(P.report(kernel("k_amd_handoff", body), "linux")["handoff_inv"], False, body)

    def test_hwid_reg_names_the_register(self):
        self.assertIs(P.report(DISASM, "linux")["hwid_reg"], True)
        self.assertIs(P.report(kernel("k_amd_hwid", ["s_getreg_b32 s0, hwreg(HW_REG_HW_ID)"]), "linux")["hwid_reg"], False)

    def test_barrier_inv_needs_gl0_inv_between_wait_barrier_and_vector_load(self):
        wait = ["s_sleep 1", "global_load_b32 v1, v0, s[0:1] glc", "buffer_gl1_inv", "buffer_gl0_inv", "s_waitcnt lgkmcnt(0)", "s_barrier"]
        fence = ["buffer_gl1_inv", "buffer_gl0_inv"]
        load = ["global_load_b128 v[0:3], v4, s[0:1]"]
        cases = [
            (wait + fence + load, True),
            (wait + ["ds_load_b32 v1, v0"] + load + fence, False),
            (wait + ["ds_load_b32 v1, v0", "s_barrier"] + fence + ["flat_load_b32 v1, v[2:3]"], True),
            (wait + ["buffer_load_b32 v1, off, s[4:7], 0"], False),
            (wait + ["global_load_b32 v1, v0, s[0:1] glc"] + fence, False),
            (wait + ["s_load_b64 s[0:1], s[4:5], null"] + fence + load, True),
            # the fence's own gl0_inv does not make the next barrier a wait, nor does a poll without an acquire
            (wait + fence + load + ["s_barrier"] + load + ["s_sleep 1", "s_barrier"] + load, True),
            # no wait barrier found: nothing shows the fence
            (["s_sleep 1", "s_barrier"] + load, False),
            (fence + ["s_barrier"] + load, False),
            (wait[:-1] + fence + load, False),
            # a wait barrier still unresolved at the end of the kernel is not proven
            (wait + fence + load + ["s_sleep 1", "s_barrier"] + fence, True),
            (wait + fence + load + ["s_sleep 1"] + fence + ["s_barrier", "s_endpgm"], False),
            (wait, False),
            (wait + ["ds_load_b32 v1, v0"], False),
        ]
        for body, want in cases:
            self.assertIs(P.barrier_inv(body), want, body)

    def test_barrier_inv_reports_each_waiter(self):
        wait = ["s_sleep 1", "buffer_gl1_inv", "buffer_gl0_inv", "s_barrier"]
        text = (kernel("k_amd_handoff", wait + ["buffer_gl1_inv", "buffer_gl0_inv", "global_load_b128 v[0:3], v4, s[0:1]"])
                + kernel("k_amd_tape_step", wait + ["global_load_b32 v1, v0, s[0:1] glc"]))
        r = P.report(text, "linux")["barrier_inv"]
        self.assertEqual(set(r), set(P.WAITERS))
        self.assertEqual(set(P.WAITERS), {"k_amd_handoff", "k_amd_tape_step", "k_amd_tape_mbox", "k_amd_tape_load", "k_amd_touch_read"})
        self.assertEqual((r["k_amd_handoff"], r["k_amd_tape_step"], r["k_amd_tape_load"]), (True, False, None))

    def test_cli_writes_source(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "s.s"), os.path.join(d, "probes.json")
            with open(src, "w", encoding="utf-8") as f:
                f.write(DISASM)
            self.assertEqual(P.main([src, "--source", "windows", "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                r = json.load(f)
            self.assertEqual(r["source"], "windows")
            self.assertEqual(r, json.loads(json.dumps(P.report(DISASM, "windows"))))


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Tests for tools/check_isa_guard.py's policy (#795): which functions may hold wider-ISA instructions.  No binary, no
GPU.

    python -m unittest tools.test_check_isa_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa_guard as G  # noqa: E402


class WideInstruction(unittest.TestCase):
    def test_a_prefix_does_not_hide_the_mnemonic(self):
        for prefix in ("{vex} ", "{vex2} ", "data16 {vex} ", "addr32 ", "repe ", ""):
            mnemonic, ops = G.strip_insn_prefix(prefix + "vpdpbusd %ymm10,%ymm1,%ymm2")
            self.assertEqual((mnemonic, ops), ("vpdpbusd", "%ymm10,%ymm1,%ymm2"), prefix)
            self.assertTrue(G.is_wide(0xC4, mnemonic, ops), prefix)
        self.assertEqual(G.strip_insn_prefix("ret"), ("ret", ""))
        self.assertEqual(G.strip_insn_prefix(""), ("", ""))

    def test_a_wide_object_is_known_by_its_whole_name(self):
        name = "strata::(anonymous namespace)::kernel()"
        self.assertIsNone(G.judge(name, "CMakeFiles/k.dir/src/expert.cpp.o", "", False, False, True))
        for obj in ("out/not_expert.cpp.o", "native_expert.cpp.o", r"lib:a\iq_avx512.cpp.extra.obj"):
            self.assertIsNotNone(G.judge(name, obj, "", False, False, True), obj)

    def test_evex_prefix_is_wide(self):
        self.assertTrue(G.is_wide(0x62, "vmovups", "zmm0, zmmword ptr [rcx]"))
        self.assertTrue(G.is_wide(0x62, "vpmullq", "xmm0, xmm0, xmm6"))      # EVEX with xmm0-15 operands only

    def test_vex_avx2_is_not(self):
        self.assertFalse(G.is_wide(0xC4, "vpinsrd", "xmm1, xmm1, dword ptr [r13 + r9*4 + 0x405fc0], 3"))
        self.assertFalse(G.is_wide(0xC5, "vmovdqu", "ymm0, ymmword ptr [r14]"))

    def test_avx_vnni_and_registers_above_15(self):
        self.assertTrue(G.is_wide(0xC4, "vpdpbusd", "ymm0, ymm1, ymm2"))
        self.assertTrue(G.is_wide(0xC5, "vpxor", "ymm17, ymm17, ymm17"))
        self.assertTrue(G.is_wide(0xC5, "kmovb", "k1, eax"))


class AvxBaseline(unittest.TestCase):
    """--baseline avx: what a CPU with AVX but no AVX2 (Sandy Bridge, Ivy Bridge) lacks."""

    def setUp(self):
        self.old = G.BASELINE
        G.BASELINE = "avx"

    def tearDown(self):
        G.BASELINE = self.old

    def test_avx2_fma_f16c_bmi_are_wide(self):
        for mnemonic, ops in (("vpaddd", "%ymm1,%ymm2,%ymm3"), ("vpbroadcastd", "%xmm0,%xmm1"),
                              ("vinserti128", "$0x1,%xmm1,%ymm0,%ymm0"), ("vpermq", "$0x4e,%ymm0,%ymm1"),
                              ("vpsrlvq", "%ymm2,%ymm1,%ymm0"), ("vpgatherdd", "%ymm2,(%rax,%ymm1,4),%ymm0"),
                              ("vfmadd231ps", "%ymm2,%ymm1,%ymm0"), ("vfnmadd132ss", "%xmm2,%xmm1,%xmm0"),
                              ("vcvtph2ps", "%xmm0,%ymm1"), ("shlx", "%rax,%rbx,%rcx"), ("pdep", "%rax,%rbx,%rcx"),
                              ("lzcnt", "%eax,%eax"), ("movbe", "(%rdi),%eax"), ("vpmovzxwd", "%xmm0,%ymm1"),
                              ("vbroadcastss", "%xmm0,%ymm1"), ("vpaddd", "ymm0, ymm1, ymm2")):
            self.assertTrue(G.is_wide(0xC4, mnemonic, ops), mnemonic + " " + ops)

    def test_avx_and_older_are_not(self):
        for mnemonic, ops in (("vaddps", "%ymm1,%ymm2,%ymm3"), ("vpaddd", "%xmm1,%xmm2,%xmm3"),
                              ("vmovdqu", "(%rax),%ymm0"), ("vptest", "%ymm0,%ymm0"),
                              ("vperm2f128", "$0x1,%ymm0,%ymm1,%ymm2"),
                              ("vpermilps", "$0x1b,%ymm0,%ymm1"), ("vbroadcastss", "(%rax),%ymm1"),
                              ("vbroadcastss", "ymm1, dword ptr [rax]"), ("pextrw", "$0x1,%xmm0,%eax"),
                              ("andnps", "%xmm1,%xmm0"), ("andnpd", "%xmm1,%xmm0"), ("tzcnt", "%eax,%eax"),
                              ("vcvtps2dq", "%ymm0,%ymm1"), ("vxorps", "%ymm0,%ymm0,%ymm0")):
            self.assertFalse(G.is_wide(0xC5, mnemonic, ops), mnemonic + " " + ops)

    def test_the_default_baseline_keeps_avx2(self):
        G.BASELINE = "avx2"
        self.assertFalse(G.is_wide(0xC4, "vfmadd231ps", "%ymm2,%ymm1,%ymm0"))
        self.assertFalse(G.is_wide(0xC4, "vpaddd", "%ymm1,%ymm2,%ymm3"))

    def test_avx2_kernel_in_an_avx2_file_needs_the_guard_list(self):
        self.assertIsNone(G.judge("strata::kernels::cpu::resize_rows_avx2(int)", "resize_rows_avx2.cpp.o", "", False,
                                  False, True))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::canon_layer(int)", "canon_expert.cpp.o", "", False, False,
                                     True))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::helper(int)", "pool.cpp.o", "", False, False, True))


class Policy(unittest.TestCase):
    def test_kernel_in_an_anonymous_namespace_of_a_wide_file_is_fine(self):
        self.assertIsNone(G.judge("??$gu_rows@$0BA@$00@?A0xa1d599f5@cpu@kernels@strata@@YAXXZ",
                                  "strata_kernels_cpu:iq_avx512.cpp.obj", "", False, False, False))
        self.assertIsNone(G.judge("strata::kernels::cpu::(anonymous namespace)::gu_rows<18, 1>(int)", None, "", False,
                                  False, True))

    def test_listed_public_entry_point_is_fine(self):
        self.assertIsNone(G.judge("?act_quant_q8_1@cpu@kernels@strata@@YAXPEBMHAEAUActQ@123@@Z",
                                  "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))

    def test_the_probe_must_not_be_wide(self):
        self.assertIsNotNone(G.judge("?cpu_features@cpu@kernels@strata@@YA?AUCpuFeatures@123@XZ",
                                     "strata_kernels_cpu:expert.cpp.obj", "", False, False, False))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::cpu_features()", None, "", False, False, True))
        self.assertIsNotNone(G.judge("strata::kernels::cpu::iq512_supported(int)", None, "", False, False, True))

    def test_weak_symbol_is_a_violation_even_in_a_wide_file(self):
        why = G.judge("std::vector<float, std::allocator<float> >::_M_realloc_insert(float const&)", None, "", False,
                      True, True)
        self.assertIn("weak", why)

    def test_wide_code_in_another_object_is_a_violation(self):
        self.assertIsNotNone(G.judge("?f@@YAXXZ", "strata_kernels_cpu:pool.cpp.obj", "", False, False, False))

    def test_msvc_vectorizer_guard_is_accepted(self):
        self.assertIsNone(G.judge("?bench@@YAHXZ", "iq_avx2_parity.cpp.obj", "", True, False, False))


if __name__ == "__main__":
    unittest.main()

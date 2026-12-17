// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/cpu/kq_avx.hpp - AVX1 + SSE4.1 kernels for CPUs with AVX but no AVX2 (Sandy Bridge,
// Ivy Bridge): Q8_K activation quantization (byte-identical to ggml's scalar reference) and multi-token K-quant
// expert rows (Q4_K, Q5_K, Q6_K, bit-identical to ggml-cpu's AVX vec_dot at every token count).
//
// Compiled with -msse4.2 -mavx alone (no AVX2, FMA, F16C or BMI); reached only when cpu_avx_ok() && !cpu_avx2_ok().
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// ggml's quantize_row_q8_K_ref in AVX1 + SSE4.1, byte-identical: n values -> n/256 block_q8_K.
void q8k_quant_avx(const float* x, void* y, int64_t n);

/// Q4_K (12), Q5_K (13), Q6_K (14), Q4_0 (2), IQ4_NL (20) and IQ4_XS (23).
bool kq128_supported(int ggml_type) noexcept;

/// ff[t][r] = swiglu(gate_r . act[t], up_r . act[t]), rows [r0, r1); gate at blob, up at blob + up_off.
void kq128_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . act[t], rows [r0, r1).
void kq128_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// F16C-accelerated copies of the same kernels (Ivy Bridge and later); called only behind cpu_f16c_ok().
void kq128_gu_rows_f16c(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                        const void* const* act, int nt, float* const* ff, int r0, int r1);
void kq128_rows_f16c(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu

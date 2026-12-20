// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/cpu/mxfp4_avx2.hpp - MXFP4 expert rows in 256-bit lanes, several tokens at once, for AVX2 CPUs.
//
// ggml-cpu's MXFP4 dot product (ggml_vec_dot_mxfp4_q8_0) re-decodes a row's blocks and re-converts the Q8_0 FP16
// scales for every token and every row. These pre-convert the Q8_0 scales once per call, decode each 64-value pair of
// MXFP4 blocks once across all tokens (and process two rows per activation load at nt == 1), with the exact same
// integer products, FMA order, and horizontal sum as ggml_vec_dot_mxfp4_q8_0's AVX2 path (bit-for-bit identical).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Whether rows of `n` values fit the kernels (even number of 32-value blocks, at most 256 blocks = 8192 cols).
bool mxfp4_256_fits(int n);

/// Plain rows [r0, r1) against `nt` Q8_0 activations of `n` values, times `scale`.
void mxfp4_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1, float scale = 1.f);

/// Ungated rows [r0, r1) against `nt` Q8_0 activations: out[t][r] = relu_clamp_sqr_host(dot * scale, relu_clamp).
void mxfp4_256_no_gate_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1, float scale, float relu_clamp);

/// Gated rows [r0, r1) against `nt` Q8_0 activations: ff[t][r] = swiglu_host(g * s_gate, u * s_up, lim).
void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float s_gate, float s_up);

}  // namespace strata::kernels::cpu

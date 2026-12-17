// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/kq_avx_f16c.cpp - F16C-accelerated copy of the AVX1 + SSE4.1 multi-token row kernels
// (Ivy Bridge and later).  Compiled with -msse4.2 -mavx -mf16c; reached only behind cpu_f16c_ok().
#include "strata/kernels/cpu/kq_avx.hpp"

#define STRATA_AVX_F16C 1
#include "kq_avx_impl.hpp"

namespace strata::kernels::cpu {

void kq128_gu_rows_f16c(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                        const void* const* act, int nt, float* const* ff, int r0, int r1) {
    kq128_gu_impl(ggml_type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq128_rows_f16c(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1) {
    kq128_down_impl(ggml_type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu

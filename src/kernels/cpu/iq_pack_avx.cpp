// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/iq_pack_avx.cpp - the written-out i-quant rows (iq_pack.hpp) in AVX1 + SSE4.1 (no AVX2, FMA or F16C).
#include "strata/kernels/cpu/iq_pack.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <immintrin.h>

namespace strata::kernels::cpu::iq_pack {
namespace {
#include "iq_pack_rows.inl"
}  // namespace

void rows_avx(int kind, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1) {
    const auto dot = kind == 1 ? dot1 : kind == 2 ? dot2 : dot3;
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) out[t][r] = dot(n, w + (size_t) r * row_bytes, act[t]);
}
}  // namespace strata::kernels::cpu::iq_pack

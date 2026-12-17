// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/kq_avx.cpp - AVX1 + SSE4.1 Q8_K quantizer and multi-token row kernels (Q4_K, Q5_K, Q6_K, Q4_0,
// Q8_0, IQ4_NL, IQ4_XS) for CPUs with AVX but no AVX2 (Sandy Bridge, Ivy Bridge).
//
// Compiled with -msse4.2 -mavx (no AVX2, FMA, F16C or BMI).  Dispatches to kq_avx_f16c.cpp when cpu_f16c_ok()
// (Ivy Bridge and later), keeping Sandy Bridge on the bit-identical non-F16C copy.
#include "strata/kernels/cpu/kq_avx.hpp"

#include "kq_avx_impl.hpp"

namespace strata::kernels::cpu {
namespace {

bool use_f16c() {
    static const bool on = cpu_f16c_ok() && strata::env_get("NO_F16C") == nullptr;
    return on;
}

}  // namespace

void q8k_quant_avx(const float* x, void* vy, int64_t k) {
    block_q8_K* y = reinterpret_cast<block_q8_K*>(vy);
    const int64_t nb = k / QK_K;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m128i mant = _mm_set1_epi32(0x007fffff);
    const __m128i off = _mm_set1_epi32(0x00400000);
    const __m128i c127 = _mm_set1_epi32(127);
    auto cvt = [&](__m128 t) -> __m128i {
        __m128i v = _mm_min_epi32(_mm_sub_epi32(_mm_and_si128(_mm_castps_si128(t), mant), off), c127);
        return _mm_srai_epi32(_mm_slli_epi32(v, 24), 24);
    };
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (amax == 0.f) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk) {
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            const __m256 t0 = _mm256_add_ps(_mm256_mul_ps(vis, _mm256_loadu_ps(x + j)), magic);
            const __m256 t1 = _mm256_add_ps(_mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8)), magic);
            const __m128i v0 = cvt(_mm256_castps256_ps128(t0));
            const __m128i v1 = cvt(_mm256_extractf128_ps(t0, 1));
            const __m128i v2 = cvt(_mm256_castps256_ps128(t1));
            const __m128i v3 = cvt(_mm256_extractf128_ps(t1, 1));
            __m128i s = _mm_add_epi32(_mm_add_epi32(v0, v1), _mm_add_epi32(v2, v3));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
            y[i].bsums[j / 16] = (int16_t) _mm_cvtsi128_si32(s);
            const __m128i p8 = _mm_packs_epi16(_mm_packs_epi32(v0, v1), _mm_packs_epi32(v2, v3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + j), p8);
        }
        y[i].d = 1 / iscale;
    }
}

void kq128_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1) {
    if (use_f16c()) {
        kq128_gu_rows_f16c(ggml_type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
        return;
    }
    kq128_gu_impl(ggml_type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq128_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1) {
    if (use_f16c()) {
        kq128_rows_f16c(ggml_type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    kq128_down_impl(ggml_type, w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu

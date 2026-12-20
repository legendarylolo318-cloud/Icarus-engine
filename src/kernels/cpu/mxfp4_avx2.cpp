// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/mxfp4_avx2.cpp - see include/strata/kernels/cpu/mxfp4_avx2.hpp.
//
// Each 64-value pair of MXFP4 blocks (ib, ib + 1) is decoded once into two 32-byte signed int8 vectors and their
// unsigned magnitudes, then applied to every token in the pass (1..8) using ggml_vec_dot_mxfp4_q8_0's exact AVX2
// arithmetic: vpsignb moves the weight sign onto the Q8_0 activation, vpmaddubsw + vpmaddwd produce 8 int32 lanes,
// vfmadd231ps accumulates even blocks into accum1 and odd blocks into accum2, and hsum8(accum1 + accum2) finalizes.
// At nt == 1, two weight rows are processed side by side per activation load to halve Q8_0 reads and saturate FMA pipes.
//
// Needs AVX2, FMA and F16C - what cpu_avx2_ok() checks before anything here is called.
#include "strata/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "strata/kernels/mxfp4.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/platform/env.hpp"

#include <immintrin.h>

#include <array>
#include <cstdlib>

namespace strata::kernels::cpu {
namespace {

constexpr std::array<float, 256> make_e8m0_half_lut() {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) lut[(size_t) i] = mxfp4::e8m0_half((uint8_t) i);
    return lut;
}

constexpr std::array<float, 256> kE8M0Half = make_e8m0_half_lut();

inline int prefetch_distance() {
    static const int v = [] {
        const char* e = strata::env_get("MXFP4_PREFETCH");
        return e ? (int) std::strtol(e, nullptr, 10) : 2048;
    }();
    return v;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// 16 packed E2M1 nibble bytes -> 32 signed doubled values (low nibbles 0..15 in lane 0, high nibbles 16..31 in lane 1)
inline __m256i decode32(const uint8_t* qs, const __m128i kv, const __m128i m4) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
    const __m128i hi = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
    return _mm256_set_m128i(hi, lo);
}

inline float hsum8(const __m256 x) {   // ggml's hsum_float_8
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

constexpr int kMaxBlocks = 256;   // rows of up to 8192 values (covers 768 latent and 4096 FFN)
constexpr int kMaxW = 8;

struct Acts {   // Q8_0 scales preconverted once per call and reused across every row
    int nt = 0, nb = 0;
    const block_q8_0* y[kMaxW] = {};
    float dy[kMaxW * kMaxBlocks];
    Acts(const void* const* act, int nt_, int nb_) : nt(nt_), nb(nb_) {
        for (int t = 0; t < nt; ++t) {
            y[t] = (const block_q8_0*) act[t];
            for (int ib = 0; ib < nb; ++ib) dy[(size_t) t * nb + ib] = h2f(y[t][ib].d);
        }
    }
};

// Two rows against one token: loads each Q8_0 activation block once and runs two independent FMA chains.
inline void row_dot_pair_1(const uint8_t* row0, const uint8_t* row1, const Acts& a, float& res0, float& res1) {
    const __m128i kv = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0_1 = _mm256_setzero_ps(), acc0_2 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps(), acc1_2 = _mm256_setzero_ps();
    const block_mxfp4* x0 = (const block_mxfp4*) row0;
    const block_mxfp4* x1 = (const block_mxfp4*) row1;
    const block_q8_0* y = a.y[0];
    const float* dy = a.dy;
    const int prefetch_ahead = prefetch_distance();
    for (int ib = 0; ib + 1 < a.nb; ib += 2) {
        if (prefetch_ahead > 0) {
            _mm_prefetch(reinterpret_cast<const char*>(x0 + ib) + prefetch_ahead, _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(x1 + ib) + prefetch_ahead, _MM_HINT_T0);
        }
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) y[ib + 0].qs);
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) y[ib + 1].qs);
        const float dy0 = dy[ib + 0], dy1 = dy[ib + 1];

        const __m256i v00 = decode32(x0[ib + 0].qs, kv, m4);
        const __m256i v01 = decode32(x0[ib + 1].qs, kv, m4);
        const __m256i p00 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(v00, v00), _mm256_sign_epi8(q8_0, v00)), ones);
        const __m256i p01 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(v01, v01), _mm256_sign_epi8(q8_1, v01)), ones);
        acc0_1 = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * kE8M0Half[x0[ib + 0].e]), _mm256_cvtepi32_ps(p00), acc0_1);
        acc0_2 = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * kE8M0Half[x0[ib + 1].e]), _mm256_cvtepi32_ps(p01), acc0_2);

        const __m256i v10 = decode32(x1[ib + 0].qs, kv, m4);
        const __m256i v11 = decode32(x1[ib + 1].qs, kv, m4);
        const __m256i p10 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(v10, v10), _mm256_sign_epi8(q8_0, v10)), ones);
        const __m256i p11 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(v11, v11), _mm256_sign_epi8(q8_1, v11)), ones);
        acc1_1 = _mm256_fmadd_ps(_mm256_set1_ps(dy0 * kE8M0Half[x1[ib + 0].e]), _mm256_cvtepi32_ps(p10), acc1_1);
        acc1_2 = _mm256_fmadd_ps(_mm256_set1_ps(dy1 * kE8M0Half[x1[ib + 1].e]), _mm256_cvtepi32_ps(p11), acc1_2);
    }
    res0 = hsum8(_mm256_add_ps(acc0_1, acc0_2));
    res1 = hsum8(_mm256_add_ps(acc1_1, acc1_2));
}

template <int NT>
inline void row_dot(const uint8_t* row, const Acts& a, float* res) {
    const __m128i kv = _mm_loadu_si128((const __m128i*) kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc1[NT], acc2[NT];
    for (int t = 0; t < NT; ++t) {
        acc1[t] = _mm256_setzero_ps();
        acc2[t] = _mm256_setzero_ps();
    }
    const block_mxfp4* x = (const block_mxfp4*) row;
    const int prefetch_ahead = prefetch_distance();
    for (int ib = 0; ib + 1 < a.nb; ib += 2) {
        if (prefetch_ahead > 0) _mm_prefetch(reinterpret_cast<const char*>(x + ib) + prefetch_ahead, _MM_HINT_T0);
        const __m256i v0 = decode32(x[ib + 0].qs, kv, m4);
        const __m256i v1 = decode32(x[ib + 1].qs, kv, m4);
        const __m256i a0 = _mm256_sign_epi8(v0, v0);
        const __m256i a1 = _mm256_sign_epi8(v1, v1);
        const float e0 = kE8M0Half[x[ib + 0].e];
        const float e1 = kE8M0Half[x[ib + 1].e];
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* yb = a.y[t] + ib;
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) yb[0].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) yb[1].qs);
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_sign_epi8(q0, v0)), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, _mm256_sign_epi8(q1, v1)), ones);
            const float* dy = a.dy + (size_t) t * a.nb + ib;
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dy[0] * e0), _mm256_cvtepi32_ps(p0), acc1[t]);
            acc2[t] = _mm256_fmadd_ps(_mm256_set1_ps(dy[1] * e1), _mm256_cvtepi32_ps(p1), acc2[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(_mm256_add_ps(acc1[t], acc2[t]));
}

template <int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, const Acts& a, float* const* out, int r0, int r1, float scale) {
    if constexpr (NT == 1) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float v0, v1;
            row_dot_pair_1(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, a, v0, v1);
            out[0][r] = v0 * scale;
            out[0][r + 1] = v1 * scale;
        }
        if (r < r1) {
            float v0;
            row_dot<1>(w + (size_t) r * row_bytes, a, &v0);
            out[0][r] = v0 * scale;
        }
        return;
    }
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<NT>(w + (size_t) r * row_bytes, a, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t] * scale;
    }
}

template <int NT>
void no_gate_rows(const uint8_t* w, size_t row_bytes, const Acts& a, float* const* out, int r0, int r1, float scale,
                  float rlim) {
    if constexpr (NT == 1) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float v0, v1;
            row_dot_pair_1(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes, a, v0, v1);
            out[0][r] = relu_clamp_sqr_host(v0 * scale, rlim);
            out[0][r + 1] = relu_clamp_sqr_host(v1 * scale, rlim);
        }
        if (r < r1) {
            float v0;
            row_dot<1>(w + (size_t) r * row_bytes, a, &v0);
            out[0][r] = relu_clamp_sqr_host(v0 * scale, rlim);
        }
        return;
    }
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<NT>(w + (size_t) r * row_bytes, a, res);
        for (int t = 0; t < NT; ++t) out[t][r] = relu_clamp_sqr_host(res[t] * scale, rlim);
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, const Acts& a, float* const* ff, int r0, int r1,
             float sg, float su) {
    const float lim = expert_swiglu_limit();
    if constexpr (NT == 1) {
        for (int r = r0; r < r1; ++r) {
            float g, u;
            row_dot_pair_1(blob + (size_t) r * gu_row, blob + up_off + (size_t) r * gu_row, a, g, u);
            ff[0][r] = swiglu_host(g * sg, u * su, lim);
        }
        return;
    }
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<NT>(blob + (size_t) r * gu_row, a, g);
        row_dot<NT>(blob + up_off + (size_t) r * gu_row, a, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu_host(g[t] * sg, u[t] * su, lim);
    }
}

template <typename F>
inline void slices(int nt, F&& run) {
    const int k = (nt + kMaxW - 1) / kMaxW;
    for (int i = 0, t0 = 0; i < k; ++i) {
        const int w = nt / k + (i < nt % k ? 1 : 0);
        run(t0, w);
        t0 += w;
    }
}

}  // namespace

bool mxfp4_256_fits(int n) { return n > 0 && n % (2 * QK_MXFP4) == 0 && n / QK_MXFP4 <= kMaxBlocks; }

void mxfp4_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1, float scale) {
    slices(nt, [&](int t0, int width) {
        const Acts a(act + t0, width, n / QK_MXFP4);
        float* const* o = out + t0;
        switch (width) {
            case 1: dot_rows<1>(w, row_bytes, a, o, r0, r1, scale); break;
            case 2: dot_rows<2>(w, row_bytes, a, o, r0, r1, scale); break;
            case 3: dot_rows<3>(w, row_bytes, a, o, r0, r1, scale); break;
            case 4: dot_rows<4>(w, row_bytes, a, o, r0, r1, scale); break;
            case 5: dot_rows<5>(w, row_bytes, a, o, r0, r1, scale); break;
            case 6: dot_rows<6>(w, row_bytes, a, o, r0, r1, scale); break;
            case 7: dot_rows<7>(w, row_bytes, a, o, r0, r1, scale); break;
            default: dot_rows<8>(w, row_bytes, a, o, r0, r1, scale); break;
        }
    });
}

void mxfp4_256_no_gate_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                            float* const* out, int r0, int r1, float scale, float relu_clamp) {
    slices(nt, [&](int t0, int width) {
        const Acts a(act + t0, width, n / QK_MXFP4);
        float* const* o = out + t0;
        switch (width) {
            case 1: no_gate_rows<1>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            case 2: no_gate_rows<2>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            case 3: no_gate_rows<3>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            case 4: no_gate_rows<4>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            case 5: no_gate_rows<5>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            case 6: no_gate_rows<6>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            case 7: no_gate_rows<7>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
            default: no_gate_rows<8>(w, row_bytes, a, o, r0, r1, scale, relu_clamp); break;
        }
    });
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float s_gate, float s_up) {
    slices(nt, [&](int t0, int width) {
        const Acts a(act + t0, width, n / QK_MXFP4);
        float* const* f = ff + t0;
        switch (width) {
            case 1: gu_rows<1>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
            default: gu_rows<8>(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); break;
        }
    });
}

}  // namespace strata::kernels::cpu

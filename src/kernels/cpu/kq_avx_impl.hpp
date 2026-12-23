// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/kq_avx_impl.hpp - shared AVX1 + SSE4.1 multi-token row kernels (Q4_K, Q5_K, Q6_K, Q4_0, Q8_0,
// IQ4_NL, IQ4_XS).  Included twice: once in kq_avx.cpp (-msse4.2 -mavx, Sandy Bridge safe) and once in
// kq_avx_f16c.cpp (-msse4.2 -mavx -mf16c, Ivy Bridge and later, with STRATA_AVX_F16C defined).
//
// Every helper lives in an anonymous namespace so each translation unit keeps internal linkage (no weak/COMDAT ODR
// leakage into baseline code).  Block reduction order is identical across nt = 1..8 and between F16C and non-F16C.
#pragma once

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/platform/env.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

int prefetch_env_or_auto(size_t slice_bytes) {
    static const int env_d = [] {
        const char* v = strata::env_get("IQ_PREFETCH");
        return v ? (int) std::strtol(v, nullptr, 10) : -1;
    }();
    if (env_d >= 0) return env_d;
    // Short slices (< 256 KiB) let Ivy Bridge's L2 hardware streamer work uninterrupted without software prefetcht0.
    return slice_bytes < (256u * 1024u) ? 0 : 512;
}

inline uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// Compile-time 128-entry even-parity sign table (matches ggml's keven_signs_q2xs, zero runtime constructor).
struct EvenSigns128 {
    uint64_t v[128];
    constexpr EvenSigns128() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int b = 0; b < 7; ++b) par ^= (i >> b) & 1;
            const int s = i | (par << 7);
            uint64_t w = 0;
            for (int b = 0; b < 8; ++b) w |= (uint64_t) (((s >> b) & 1) ? 0xFFu : 0x01u) << (8 * b);
            v[i] = w;
        }
    }
};
inline constexpr EvenSigns128 kEvenSigns128{};

inline void expand_signs_32(uint32_t bits, __m128i& s0, __m128i& s1) {
    const __m128i m1_0 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i m1_1 = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m128i m2 = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80, 1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m128i one = _mm_set1_epi8(1);
    const __m128i bv = _mm_set1_epi32((int) bits);
    const __m128i eq0 = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(bv, m1_0), m2), m2);
    const __m128i eq1 = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(bv, m1_1), m2), m2);
    s0 = _mm_or_si128(eq0, one);
    s1 = _mm_or_si128(eq1, one);
}

#if defined(STRATA_AVX_F16C)
inline float h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

inline void h2f4(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3, float out[4]) {
    const __m128i hv = _mm_set_epi16(0, 0, 0, 0, (short) h3, (short) h2, (short) h1, (short) h0);
    _mm_storeu_ps(out, _mm_cvtph_ps(hv));
}
#else
// IEEE-754 FP16 -> FP32 without F16C or a 256 KiB table; bit-identical to hardware vcvtph2ps and ggml_fp16_to_fp32.
inline float h2f(uint16_t h) {
    const uint32_t s = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e != 0 && e != 31) {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    } else if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            uint32_t em = m;
            uint32_t ee = 127 - 14;
            while ((em & 0x0400u) == 0) { em <<= 1; --ee; }
            f = s | (ee << 23) | ((em & 0x03FFu) << 13);
        }
    } else {
        f = s | 0x7F800000u | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline void h2f4(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3, float out[4]) {
    out[0] = h2f(h0);
    out[1] = h2f(h1);
    out[2] = h2f(h2);
    out[3] = h2f(h3);
}
#endif

inline float hsum4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline __m256 cvt_i32x8_ps(__m128i lo, __m128i hi) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(lo)), _mm_cvtepi32_ps(hi), 1);
}

inline void prefetch_ahead(const uint8_t* p, const uint8_t* end, int dist) {
    if (dist > 0 && p + dist < end) _mm_prefetch(reinterpret_cast<const char*>(p + dist), _MM_HINT_T0);
}

// Helper: unpack Q4_K / Q5_K 6-bit scales and mins into 8x int16 lanes.
inline void unpack_k_scales(const uint8_t* sc_ptr, __m128i& scales, __m128i& mins) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, sc_ptr, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    const __m128i utmps = _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]);
    scales = _mm_cvtepu8_epi16(utmps);
    mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));
}

// ---- Q4_K (12): Port-0-reduced paddw + fused-scale pmaddwd (8 pmaddwd per 256-weight block instead of 16).
// Each 32-weight sub-block adds the two 16-weight pmaddubsw results in int16 (max +-7680, never overflows int16_t)
// on Port 1/5, then multiplies by the 6-bit sub-block scale with a single pmaddwd.  Exact int32 super-block dot;
// bit-identical across nt = 1..8 and between F16C and non-F16C.
template <int NT>
void row_dot_q4k(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m2 = _mm_set1_epi8(0x02);
    __m128 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 144;
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const float wdmin = h2f(u16(blk + 2));

        __m128i scales, mins;
        unpack_k_scales(blk + 4, scales, mins);

        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * wdmin;
            const __m128i q8sums_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[0]));
            const __m128i q8sums_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[8]));
            const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m[t]);
        }

        __m128i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm_setzero_si128();

        const uint8_t* q4 = blk + 16;
        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m128i scale_l = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_h = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            const __m128i q4bits_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
            const __m128i q4bits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + 16));
            q4 += 32;
            const __m128i q4l_0 = _mm_and_si128(q4bits_0, m4);
            const __m128i q4h_0 = _mm_and_si128(_mm_srli_epi16(q4bits_0, 4), m4);
            const __m128i q4l_1 = _mm_and_si128(q4bits_1, m4);
            const __m128i q4h_1 = _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4);

            const ptrdiff_t q8_off = (ptrdiff_t) j * 64;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + q8_off;
                const __m128i pl0 = _mm_maddubs_epi16(q4l_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)));
                const __m128i pl1 = _mm_maddubs_epi16(q4l_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16)));
                sumi[t] = _mm_add_epi32(sumi[t], _mm_madd_epi16(scale_l, _mm_add_epi16(pl0, pl1)));

                const __m128i ph0 = _mm_maddubs_epi16(q4h_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 32)));
                const __m128i ph1 = _mm_maddubs_epi16(q4h_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 48)));
                sumi[t] = _mm_add_epi32(sumi[t], _mm_madd_epi16(scale_h, _mm_add_epi16(ph0, ph1)));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const __m128 vd = _mm_set1_ps(y[t][i].d * wd);
            acc[t] = _mm_add_ps(_mm_mul_ps(vd, _mm_cvtepi32_ps(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]) + hsum4(acc_m[t]);
}

// 2-row paired Q4_K kernel: loads q8 activations once across two rows (gate+up or 2 down rows) and converts all 4
// FP16 block scales in one vcvtph2ps on F16C.  Identical arithmetic per row to row_dot_q4k<NT> -> 0 bit diffs.
template <int NT>
void row_dot_q4k_pair(const uint8_t* row0, const uint8_t* end0, const uint8_t* row1, const uint8_t* end1,
                      int nblocks, const block_q8_K* const* y, int pf, float* res0, float* res1) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m2 = _mm_set1_epi8(0x02);
    __m128 acc0[NT], acc1[NT], accm0[NT], accm1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm_setzero_ps();
        acc1[t] = _mm_setzero_ps();
        accm0[t] = _mm_setzero_ps();
        accm1[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* b0 = row0 + (size_t) i * 144;
        const uint8_t* b1 = row1 + (size_t) i * 144;
        prefetch_ahead(b0, end0, pf);
        prefetch_ahead(b1, end1, pf);
        float sc[4];
        h2f4(u16(b0), u16(b0 + 2), u16(b1), u16(b1 + 2), sc);
        const float wd0 = sc[0], wdmin0 = sc[1], wd1 = sc[2], wdmin1 = sc[3];

        __m128i scales0, mins0, scales1, mins1;
        unpack_k_scales(b0 + 4, scales0, mins0);
        unpack_k_scales(b1 + 4, scales1, mins1);

        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            const __m128i q8sums_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[0]));
            const __m128i q8sums_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[8]));
            const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
            accm0[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(-yd * wdmin0), _mm_cvtepi32_ps(_mm_madd_epi16(mins0, q8s))), accm0[t]);
            accm1[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(-yd * wdmin1), _mm_cvtepi32_ps(_mm_madd_epi16(mins1, q8s))), accm1[t]);
        }

        __m128i sumi0[NT], sumi1[NT];
        for (int t = 0; t < NT; ++t) {
            sumi0[t] = _mm_setzero_si128();
            sumi1[t] = _mm_setzero_si128();
        }

        const uint8_t* p0 = b0 + 16;
        const uint8_t* p1 = b1 + 16;
        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m128i sl0 = _mm_shuffle_epi8(scales0, shuffle);
            const __m128i sl1 = _mm_shuffle_epi8(scales1, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i sh0 = _mm_shuffle_epi8(scales0, shuffle);
            const __m128i sh1 = _mm_shuffle_epi8(scales1, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0));
            const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 16));
            const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1));
            const __m128i c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 16));
            p0 += 32;
            p1 += 32;

            const __m128i al0 = _mm_and_si128(a0, m4);
            const __m128i ah0 = _mm_and_si128(_mm_srli_epi16(a0, 4), m4);
            const __m128i al1 = _mm_and_si128(a1, m4);
            const __m128i ah1 = _mm_and_si128(_mm_srli_epi16(a1, 4), m4);

            const __m128i cl0 = _mm_and_si128(c0, m4);
            const __m128i ch0 = _mm_and_si128(_mm_srli_epi16(c0, 4), m4);
            const __m128i cl1 = _mm_and_si128(c1, m4);
            const __m128i ch1 = _mm_and_si128(_mm_srli_epi16(c1, 4), m4);

            const ptrdiff_t q8_off = (ptrdiff_t) j * 64;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + q8_off;
                const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8));
                const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16));
                const __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 32));
                const __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 48));

                sumi0[t] = _mm_add_epi32(sumi0[t], _mm_madd_epi16(sl0, _mm_add_epi16(_mm_maddubs_epi16(al0, x0),
                                                                                     _mm_maddubs_epi16(al1, x1))));
                sumi1[t] = _mm_add_epi32(sumi1[t], _mm_madd_epi16(sl1, _mm_add_epi16(_mm_maddubs_epi16(cl0, x0),
                                                                                     _mm_maddubs_epi16(cl1, x1))));
                sumi0[t] = _mm_add_epi32(sumi0[t], _mm_madd_epi16(sh0, _mm_add_epi16(_mm_maddubs_epi16(ah0, x2),
                                                                                     _mm_maddubs_epi16(ah1, x3))));
                sumi1[t] = _mm_add_epi32(sumi1[t], _mm_madd_epi16(sh1, _mm_add_epi16(_mm_maddubs_epi16(ch0, x2),
                                                                                     _mm_maddubs_epi16(ch1, x3))));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            acc0[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(yd * wd0), _mm_cvtepi32_ps(sumi0[t])), acc0[t]);
            acc1[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(yd * wd1), _mm_cvtepi32_ps(sumi1[t])), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum4(acc0[t]) + hsum4(accm0[t]);
        res1[t] = hsum4(acc1[t]) + hsum4(accm1[t]);
    }
}

// ---- Q5_K (13): Port-0-reduced paddw + fused-scale pmaddwd (8 pmaddwd per block instead of 16).
// Each pmaddubsw lane is at most 31 * 128 * 2 = 7936; adding two gives +-15872, safely inside int16_t (+-32767).
template <int NT>
void row_dot_q5k(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i mzero = _mm_setzero_si128();
    const __m128i m2 = _mm_set1_epi8(0x02);
    __m128 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm_setzero_ps();
        summs[t] = 0.f;
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 176;
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const float wdmin = h2f(u16(blk + 2));

        __m128i scales, mins;
        unpack_k_scales(blk + 4, scales, mins);

        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * wdmin;
            const __m128i q8sums_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[0]));
            const __m128i q8sums_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[8]));
            const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
        }

        const __m128i hbits_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16));
        const __m128i hbits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32));
        __m128i hmask = _mm_set1_epi8(1);

        __m128i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm_setzero_si128();

        const uint8_t* q5 = blk + 48;
        int bit = 0;
        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m128i scale_0 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_1 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            const __m128i q5bits_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q5));
            const __m128i q5bits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q5 + 16));
            q5 += 32;

            const __m128i q5h_l0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            const __m128i q5h_l1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit), 4);
            ++bit;
            hmask = _mm_slli_epi16(hmask, 1);
            const __m128i q5l_0 = _mm_add_epi8(_mm_and_si128(q5bits_0, m4), q5h_l0);
            const __m128i q5l_1 = _mm_add_epi8(_mm_and_si128(q5bits_1, m4), q5h_l1);

            const __m128i q5h_h0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            const __m128i q5h_h1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit), 4);
            ++bit;
            hmask = _mm_slli_epi16(hmask, 1);
            const __m128i q5h_0 = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q5bits_0, 4), m4), q5h_h0);
            const __m128i q5h_1 = _mm_add_epi8(_mm_and_si128(_mm_srli_epi16(q5bits_1, 4), m4), q5h_h1);

            const ptrdiff_t q8_off = (ptrdiff_t) j * 64;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + q8_off;
                const __m128i pl0 = _mm_maddubs_epi16(q5l_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)));
                const __m128i pl1 = _mm_maddubs_epi16(q5l_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16)));
                sumi[t] = _mm_add_epi32(sumi[t], _mm_madd_epi16(scale_0, _mm_add_epi16(pl0, pl1)));

                const __m128i ph0 = _mm_maddubs_epi16(q5h_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 32)));
                const __m128i ph1 = _mm_maddubs_epi16(q5h_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 48)));
                sumi[t] = _mm_add_epi32(sumi[t], _mm_madd_epi16(scale_1, _mm_add_epi16(ph0, ph1)));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const __m128 vd = _mm_set1_ps(y[t][i].d * wd);
            acc[t] = _mm_add_ps(_mm_mul_ps(vd, _mm_cvtepi32_ps(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]) + summs[t];
}

// ---- Q6_K (14): matches ggml_vec_dot_q6_K_q8_K (__AVX__) bit for bit.
template <int NT>
void row_dot_q6k(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m12 = _mm_set1_epi8(12);
    const __m128i m15 = _mm_set1_epi8(15);
    const __m128i m48 = _mm_set1_epi8(48);
    const __m128i m64 = _mm_set1_epi8(-64);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 210;
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk + 208));
        const int8_t* scs = reinterpret_cast<const int8_t*>(blk + 192);
        const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scs));
        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 = _mm_cvtepi8_epi16(_mm_srli_si128(scales, 8));

        __m128i sumi_0[NT], sumi_1[NT];
        for (int t = 0; t < NT; ++t) {
            sumi_0[t] = _mm_setzero_si128();
            sumi_1[t] = _mm_setzero_si128();
        }

        const uint8_t* q4 = blk;
        const uint8_t* qh = blk + 128;
        for (int j = 0; j < QK_K / 128; ++j) {
            const __m128i q4bitsH_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh));
            const __m128i q4bitsH_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + 16));
            qh += 32;

            const __m128i q4bits1_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4));
            const __m128i q4bits1_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + 16));
            const __m128i q4bits2_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + 32));
            const __m128i q4bits2_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4 + 48));
            q4 += 64;

            const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4));
            const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4));
            const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m12), 2));
            const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15), _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m12), 2));
            const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), _mm_and_si128(q4bitsH_0, m48));
            const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), _mm_and_si128(q4bitsH_1, m48));
            const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_0, m64), 2));
            const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), _mm_srli_epi16(_mm_and_si128(q4bitsH_1, m64), 2));

            const int sb = j * 8;
            const __m128i s0 = _mm_set1_epi16((short) scs[sb + 0]);
            const __m128i s1 = _mm_set1_epi16((short) scs[sb + 1]);
            const __m128i s2 = _mm_set1_epi16((short) scs[sb + 2]);
            const __m128i s3 = _mm_set1_epi16((short) scs[sb + 3]);
            const __m128i s4 = _mm_set1_epi16((short) scs[sb + 4]);
            const __m128i s5 = _mm_set1_epi16((short) scs[sb + 5]);
            const __m128i s6 = _mm_set1_epi16((short) scs[sb + 6]);
            const __m128i s7 = _mm_set1_epi16((short) scs[sb + 7]);

            const ptrdiff_t q8_off = (ptrdiff_t) j * 128;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + q8_off;
                const __m128i p0 = _mm_madd_epi16(s0, _mm_maddubs_epi16(q4_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8))));
                const __m128i p1 = _mm_madd_epi16(s1, _mm_maddubs_epi16(q4_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16))));
                const __m128i p2 = _mm_madd_epi16(s2, _mm_maddubs_epi16(q4_2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 32))));
                const __m128i p3 = _mm_madd_epi16(s3, _mm_maddubs_epi16(q4_3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 48))));
                const __m128i p4 = _mm_madd_epi16(s4, _mm_maddubs_epi16(q4_4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 64))));
                const __m128i p5 = _mm_madd_epi16(s5, _mm_maddubs_epi16(q4_5, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 80))));
                const __m128i p6 = _mm_madd_epi16(s6, _mm_maddubs_epi16(q4_6, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 96))));
                const __m128i p7 = _mm_madd_epi16(s7, _mm_maddubs_epi16(q4_7, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 112))));
                sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_add_epi32(p0, p2));
                sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_add_epi32(p1, p3));
                sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_add_epi32(p4, p6));
                sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_add_epi32(p5, p7));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const __m128i q8sums_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[t][i].bsums));
            const __m128i q8sums_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[t][i].bsums) + 1);
            const __m128i sub0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
            const __m128i sub1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);
            const __m256 vd = _mm256_set1_ps(y[t][i].d * wd);
            acc[t] = _mm256_add_ps(_mm256_mul_ps(vd, cvt_i32x8_ps(_mm_sub_epi32(sumi_0[t], sub0),
                                                                   _mm_sub_epi32(sumi_1[t], sub1))),
                                   acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(acc[t]);
}

// Helper: exact int32 dot of 32 widened int16 weights (w0..w3) against 32 int8 activation bytes (q8).
// Uses pmovsxbw (Port 5) + pmaddwd (Port 0); completely immune to -128 * -128 int16 saturation.
inline __m128i dot32_i16_i8(__m128i w0, __m128i w1, __m128i w2, __m128i w3, const int8_t* q8) {
    const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8));
    const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16));
    const __m128i p0 = _mm_madd_epi16(w0, _mm_cvtepi8_epi16(x0));
    const __m128i p1 = _mm_madd_epi16(w1, _mm_cvtepi8_epi16(_mm_srli_si128(x0, 8)));
    const __m128i p2 = _mm_madd_epi16(w2, _mm_cvtepi8_epi16(x1));
    const __m128i p3 = _mm_madd_epi16(w3, _mm_cvtepi8_epi16(_mm_srli_si128(x1, 8)));
    return _mm_add_epi32(_mm_add_epi32(p0, p1), _mm_add_epi32(p2, p3));
}

// ---- IQ4_XS (23): 136 B / 256 weights, block_q8_K activations.  pshufb (Port 5) + abs/sign + pmaddubsw + pmaddwd.
// kvalues_iq4nl is in [-127, +113] (never -128), so |w| * sign(q8, w) pairwise sum is at most 2 * 127 * 128 = 32512
// (< 32767): pmaddubsw never saturates.
template <int NT>
void row_dot_iq4xs(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 136;
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const uint16_t scales_h = u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;

        __m128i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm_setzero_si128();

        for (int H = 0; H < 8; ++H) {
            const int ls = ((scales_l[H >> 1] >> (4 * (H & 1))) & 0xF) | (((scales_h >> (2 * H)) & 3) << 4);
            const __m128i vsc = _mm_set1_epi16((short) (ls - 32));
            const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + (size_t) H * 16));
            const __m128i ql = _mm_shuffle_epi8(lut, _mm_and_si128(bits, m4));
            const __m128i qh = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
            const __m128i al = _mm_abs_epi8(ql);
            const __m128i ah = _mm_abs_epi8(qh);
            const ptrdiff_t q8_off = (ptrdiff_t) H * 32;
            for (int t = 0; t < NT; ++t) {
                const int8_t* q8 = y[t][i].qs + q8_off;
                const __m128i pl = _mm_maddubs_epi16(al, _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)), ql));
                const __m128i ph = _mm_maddubs_epi16(ah, _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16)), qh));
                sumi[t] = _mm_add_epi32(sumi[t], _mm_add_epi32(_mm_madd_epi16(pl, vsc), _mm_madd_epi16(ph, vsc)));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m128 vd = _mm_set1_ps(y[t][i].d * wd);
            acc[t] = _mm_add_ps(_mm_mul_ps(vd, _mm_cvtepi32_ps(sumi[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]);
}

// ---- Q4_0 (2): 18 B / 32 weights, block_q8_0 activations.  |w| <= 8 -> 2 pmaddubsw + 1 paddw + 1 pmaddwd.
template <int NT>
void row_dot_q40(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_0* const* y, int pf, float* res) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m8 = _mm_set1_epi8(8);
    const __m128i ones = _mm_set1_epi16(1);
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * sizeof(block_q4_0);
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i ql = _mm_sub_epi8(_mm_and_si128(bits, m4), m8);
        const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(bits, 4), m4), m8);
        const __m128i al = _mm_abs_epi8(ql);
        const __m128i ah = _mm_abs_epi8(qh);
        for (int t = 0; t < NT; ++t) {
            const float yd = h2f(y[t][i].d);
            const int8_t* q8 = y[t][i].qs;
            const __m128i pl = _mm_maddubs_epi16(al, _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)), ql));
            const __m128i ph = _mm_maddubs_epi16(ah, _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16)), qh));
            const __m128i p32 = _mm_madd_epi16(_mm_add_epi16(pl, ph), ones);
            acc[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(wd * yd), _mm_cvtepi32_ps(p32)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]);
}

// ---- Q8_0 (8): 34 B / 32 weights, block_q8_0 activations.
template <int NT>
void row_dot_q80(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_0* const* y, int pf, float* res) {
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * sizeof(block_q8_0);
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const __m128i ql = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
        const __m128i w0 = _mm_cvtepi8_epi16(ql);
        const __m128i w1 = _mm_cvtepi8_epi16(_mm_srli_si128(ql, 8));
        const __m128i w2 = _mm_cvtepi8_epi16(qh);
        const __m128i w3 = _mm_cvtepi8_epi16(_mm_srli_si128(qh, 8));
        for (int t = 0; t < NT; ++t) {
            const float yd = h2f(y[t][i].d);
            const __m128i p32 = dot32_i16_i8(w0, w1, w2, w3, y[t][i].qs);
            acc[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(wd * yd), _mm_cvtepi32_ps(p32)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]);
}

// ---- IQ4_NL (20): 18 B / 32 weights, block_q8_0 activations.  pshufb (Port 5) + abs/sign + pmaddubsw + pmaddwd.
template <int NT>
void row_dot_iq4nl(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_0* const* y, int pf, float* res) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    __m128 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * sizeof(block_iq4_nl);
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i ql = _mm_shuffle_epi8(lut, _mm_and_si128(bits, m4));
        const __m128i qh = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
        const __m128i al = _mm_abs_epi8(ql);
        const __m128i ah = _mm_abs_epi8(qh);
        for (int t = 0; t < NT; ++t) {
            const float yd = h2f(y[t][i].d);
            const int8_t* q8 = y[t][i].qs;
            const __m128i pl = _mm_maddubs_epi16(al, _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)), ql));
            const __m128i ph = _mm_maddubs_epi16(ah, _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16)), qh));
            const __m128i p32 = _mm_add_epi32(_mm_madd_epi16(pl, ones), _mm_madd_epi16(ph, ones));
            acc[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(wd * yd), _mm_cvtepi32_ps(p32)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum4(acc[t]);
}

// ---- Q8_K-backed types: Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23)
template <int TYPE, int NT>
inline void row_dot_k(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    if constexpr (TYPE == 12) row_dot_q4k<NT>(row, end, nblocks, y, pf, res);
    else if constexpr (TYPE == 13) row_dot_q5k<NT>(row, end, nblocks, y, pf, res);
    else if constexpr (TYPE == 14) row_dot_q6k<NT>(row, end, nblocks, y, pf, res);
    else row_dot_iq4xs<NT>(row, end, nblocks, y, pf, res);
}

template <int TYPE, int NT>
void gu_rows_k_nt(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_K* const* y,
                  float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    const int pf = prefetch_env_or_auto((size_t) (r1 - r0) * gu_row);
    const float lim = expert_swiglu_limit();
    const uint8_t* g_end = blob + (size_t) r1 * gu_row;
    const uint8_t* u_end = blob + up_off + (size_t) r1 * gu_row;
    for (int r = r0; r < r1; ++r) {
        float g[NT], u[NT];
        if constexpr (TYPE == 12 && NT <= 2) {
            row_dot_q4k_pair<NT>(blob + (size_t) r * gu_row, g_end, blob + up_off + (size_t) r * gu_row, u_end,
                                 nb, y, pf, g, u);
        } else {
            row_dot_k<TYPE, NT>(blob + (size_t) r * gu_row, g_end, nb, y, pf, g);
            row_dot_k<TYPE, NT>(blob + up_off + (size_t) r * gu_row, u_end, nb, y, pf, u);
        }
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu_host(g[t], u[t], lim);
    }
}

template <int TYPE, int NT>
void down_rows_k_nt(const uint8_t* w, size_t row_bytes, int n, const block_q8_K* const* y, float* const* out,
                    int r0, int r1) {
    const int nb = n / QK_K;
    const int pf = prefetch_env_or_auto((size_t) (r1 - r0) * row_bytes);
    const uint8_t* w_end = w + (size_t) r1 * row_bytes;
    int r = r0;
    if constexpr (TYPE == 12 && NT <= 2) {
        for (; r + 1 < r1; r += 2) {
            float s0[NT], s1[NT];
            row_dot_q4k_pair<NT>(w + (size_t) r * row_bytes, w_end, w + (size_t) (r + 1) * row_bytes, w_end,
                                 nb, y, pf, s0, s1);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
    }
    for (; r < r1; ++r) {
        float s[NT];
        row_dot_k<TYPE, NT>(w + (size_t) r * row_bytes, w_end, nb, y, pf, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// ---- Q8_0-backed types: Q4_0 (2), Q8_0 (8), IQ4_NL (20)
template <int TYPE, int NT>
inline void row_dot_q8(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_0* const* y, int pf, float* res) {
    if constexpr (TYPE == 2) row_dot_q40<NT>(row, end, nblocks, y, pf, res);
    else if constexpr (TYPE == 8) row_dot_q80<NT>(row, end, nblocks, y, pf, res);
    else row_dot_iq4nl<NT>(row, end, nblocks, y, pf, res);
}

template <int TYPE, int NT>
void gu_rows_q8_nt(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_0* const* y,
                   float* const* ff, int r0, int r1) {
    const int nb = n / QK8_0;
    const int pf = prefetch_env_or_auto((size_t) (r1 - r0) * gu_row);
    const float lim = expert_swiglu_limit();
    const uint8_t* g_end = blob + (size_t) r1 * gu_row;
    const uint8_t* u_end = blob + up_off + (size_t) r1 * gu_row;
    for (int r = r0; r < r1; ++r) {
        float g[NT], u[NT];
        row_dot_q8<TYPE, NT>(blob + (size_t) r * gu_row, g_end, nb, y, pf, g);
        row_dot_q8<TYPE, NT>(blob + up_off + (size_t) r * gu_row, u_end, nb, y, pf, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu_host(g[t], u[t], lim);
    }
}

template <int TYPE, int NT>
void down_rows_q8_nt(const uint8_t* w, size_t row_bytes, int n, const block_q8_0* const* y, float* const* out,
                     int r0, int r1) {
    const int nb = n / QK8_0;
    const int pf = prefetch_env_or_auto((size_t) (r1 - r0) * row_bytes);
    const uint8_t* w_end = w + (size_t) r1 * row_bytes;
    for (int r = r0; r < r1; ++r) {
        float s[NT];
        row_dot_q8<TYPE, NT>(w + (size_t) r * row_bytes, w_end, nb, y, pf, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

// ---- Unpack-once multi-token AVX1 kernels for IQ3_XXS (18), IQ3_S (21), IQ2_XXS (16), IQ2_S (22),
//      IQ1_S (19), Q2_K (10), Q3_K (11): unpack each 256-weight super-block once into L1-resident vectors, then
//      dot against all nt tokens (1..32) in exact ggml __AVX__ lane & block order (0 bit diffs vs ggml-cpu).
constexpr int kKqMaxT = 32;

inline void dot_unpacked_iq_block(const __m128i q[16], const __m128i s[16], const __m128i sc[16], float wd, int blk_idx,
                                  const block_q8_K* const* y, int nt, __m256* acc) {
    for (int t = 0; t < nt; ++t) {
        const int8_t* q8 = y[t][blk_idx].qs;
        __m128i s0 = _mm_setzero_si128();
        __m128i s1 = _mm_setzero_si128();
        for (int k = 0; k < 16; k += 2) {
            const __m128i d0 = _mm_maddubs_epi16(
                q[k + 0], _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (k + 0) * 16)), s[k + 0]));
            const __m128i d1 = _mm_maddubs_epi16(
                q[k + 1], _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (k + 1) * 16)), s[k + 1]));
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(d0, sc[k + 0]));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(d1, sc[k + 1]));
        }
        const float d = wd * y[t][blk_idx].d;
        acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), cvt_i32x8_ps(s0, s1)), acc[t]);
    }
}

void row_dot_iq3xxs_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                      float* res) {
    __m256 acc[kKqMaxT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    const block_iq3_xxs* x = reinterpret_cast<const block_iq3_xxs*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const float wd = h2f(x[i].d);
        const uint8_t* q3 = x[i].qs;
        const uint8_t* gas = x[i].qs + QK_K / 4;
        __m128i q[16], s[16], sc[16];
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            q[2 * ib32 + 0] = _mm_set_epi32((int) iq3xxs_grid[q3[3]], (int) iq3xxs_grid[q3[2]],
                                            (int) iq3xxs_grid[q3[1]], (int) iq3xxs_grid[q3[0]]);
            q[2 * ib32 + 1] = _mm_set_epi32((int) iq3xxs_grid[q3[7]], (int) iq3xxs_grid[q3[6]],
                                            (int) iq3xxs_grid[q3[5]], (int) iq3xxs_grid[q3[4]]);
            q3 += 8;
            const uint32_t a = u32(gas);
            gas += 4;
            s[2 * ib32 + 0] = _mm_set_epi64x((long long) kEvenSigns128.v[(a >> 7) & 127],
                                             (long long) kEvenSigns128.v[(a >> 0) & 127]);
            s[2 * ib32 + 1] = _mm_set_epi64x((long long) kEvenSigns128.v[(a >> 21) & 127],
                                             (long long) kEvenSigns128.v[(a >> 14) & 127]);
            const __m128i sv = _mm_set1_epi16((short) (2 * (int) (a >> 28) + 1));
            sc[2 * ib32 + 0] = sv;
            sc[2 * ib32 + 1] = sv;
        }
        dot_unpacked_iq_block(q, s, sc, wd, i, y, nt, acc);
    }
    for (int t = 0; t < nt; ++t) res[t] = 0.25f * hsum8(acc[t]);
}

void row_dot_iq3s_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                    float* res) {
    __m256 acc[kKqMaxT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    const block_iq3_s* x = reinterpret_cast<const block_iq3_s*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const float wd = h2f(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].signs;
        __m128i q[16], s[16], sc[16];
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t hb = qh[ib32];
            q[2 * ib32 + 0] = _mm_set_epi32(
                (int) iq3s_grid[qs[3] | ((hb << 5) & 256)], (int) iq3s_grid[qs[2] | ((hb << 6) & 256)],
                (int) iq3s_grid[qs[1] | ((hb << 7) & 256)], (int) iq3s_grid[qs[0] | ((hb << 8) & 256)]);
            q[2 * ib32 + 1] = _mm_set_epi32(
                (int) iq3s_grid[qs[7] | ((hb << 1) & 256)], (int) iq3s_grid[qs[6] | ((hb << 2) & 256)],
                (int) iq3s_grid[qs[5] | ((hb << 3) & 256)], (int) iq3s_grid[qs[4] | ((hb << 4) & 256)]);
            qs += 8;
            expand_signs_32(u32(signs), s[2 * ib32 + 0], s[2 * ib32 + 1]);
            signs += 4;
            const int ls = (ib32 & 1) ? (x[i].scales[ib32 >> 1] >> 4) : (x[i].scales[ib32 >> 1] & 0xF);
            const __m128i sv = _mm_set1_epi16((short) (2 * ls + 1));
            sc[2 * ib32 + 0] = sv;
            sc[2 * ib32 + 1] = sv;
        }
        dot_unpacked_iq_block(q, s, sc, wd, i, y, nt, acc);
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum8(acc[t]);
}

// IQ2_XXS for NT tokens straight from the row: a half block's 16 sign bytes at once (each 7-bit field's 8th bit is its
// parity, by pshufb), the grid by load + blend, and no unpacked block on the stack between the row and the sums.  The
// same integer sums and the same float order as dot_unpacked_iq_block, so the same bits.
// E5-2680 v2, 18 threads, a 7168 x 1536 up part: 0.34 -> 0.27 ms at two tokens; at one, ggml-cpu's dot (0.17 ms) is as
// fast and stays (kq128_on).
struct Iq2xxsScales {
    alignas(64) uint32_t v[16];
    constexpr Iq2xxsScales() : v{} {
        for (uint32_t i = 0; i < 16; ++i) v[i] = (2 * i + 1) * 0x10001u;
    }
};
inline constexpr Iq2xxsScales kIq2xxsScales{};

inline __m128i iq2xxs_grid_pair(uint8_t a, uint8_t b) {
    const __m128d lo = _mm_loaddup_pd(reinterpret_cast<const double*>(&iq2xxs_grid[a]));
    const __m128d hi = _mm_loaddup_pd(reinterpret_cast<const double*>(&iq2xxs_grid[b]));
    return _mm_castpd_si128(_mm_blend_pd(lo, hi, 2));
}

template <int NT>
void row_dot_iq2xxs_direct(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf,
                           float* res) {
    const __m128i m7 = _mm_set1_epi32(0x7f);
    const __m128i m4 = _mm_set1_epi8(15);
    const __m128i parity = _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
    const __m128i byte01 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i byte23 = _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m128i bit = _mm_set1_epi64x((long long) 0x8040201008040201ull);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const block_iq2_xxs* x = reinterpret_cast<const block_iq2_xxs*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(x[i].qs);
        alignas(16) uint32_t signs[8];
        for (int h = 0; h < 2; ++h) {
            const __m128i w = _mm_castps_si128(_mm_shuffle_ps(_mm_loadu_ps(reinterpret_cast<const float*>(q + 32 * h)),
                                                              _mm_loadu_ps(reinterpret_cast<const float*>(q + 32 * h + 16)),
                                                              0xdd));
            const __m128i f01 = _mm_or_si128(_mm_and_si128(w, m7),
                                             _mm_and_si128(_mm_slli_epi32(w, 1), _mm_slli_epi32(m7, 8)));
            const __m128i f23 = _mm_or_si128(_mm_and_si128(_mm_slli_epi32(w, 2), _mm_slli_epi32(m7, 16)),
                                             _mm_and_si128(_mm_slli_epi32(w, 3), _mm_slli_epi32(m7, 24)));
            const __m128i f = _mm_or_si128(f01, f23);
            const __m128i odd = _mm_shuffle_epi8(parity, _mm_and_si128(_mm_xor_si128(f, _mm_srli_epi16(f, 4)), m4));
            _mm_store_si128(reinterpret_cast<__m128i*>(signs + 4 * h), _mm_or_si128(f, odd));
        }
        __m128i s0[NT], s1[NT];
        for (int t = 0; t < NT; ++t) s0[t] = s1[t] = _mm_setzero_si128();
        for (int g = 0; g < 8; ++g) {
            const uint8_t* p = q + 8 * g;
            const __m128i sb = _mm_castps_si128(_mm_broadcast_ss(reinterpret_cast<const float*>(&signs[g])));
            const __m128i sc = _mm_castps_si128(
                _mm_broadcast_ss(reinterpret_cast<const float*>(&kIq2xxsScales.v[p[7] >> 4])));
            const __m128i n0 = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(sb, byte01), bit), bit);
            const __m128i n1 = _mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(sb, byte23), bit), bit);
            const __m128i g0 = iq2xxs_grid_pair(p[0], p[1]);
            const __m128i g1 = iq2xxs_grid_pair(p[2], p[3]);
            for (int t = 0; t < NT; ++t) {
                const int8_t* a = y[t][i].qs + 32 * g;
                const __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
                const __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16));
                const __m128i d0 = _mm_maddubs_epi16(g0, _mm_sub_epi8(_mm_xor_si128(a0, n0), n0));
                const __m128i d1 = _mm_maddubs_epi16(g1, _mm_sub_epi8(_mm_xor_si128(a1, n1), n1));
                s0[t] = _mm_add_epi32(s0[t], _mm_madd_epi16(d0, sc));
                s1[t] = _mm_add_epi32(s1[t], _mm_madd_epi16(d1, sc));
            }
        }
        const float wd = h2f(x[i].d);
        for (int t = 0; t < NT; ++t)
            acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(wd * y[t][i].d), cvt_i32x8_ps(s0[t], s1[t])), acc[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum8(acc[t]);
}

void row_dot_iq2xxs_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                      float* res) {
    if (nt == 1) return row_dot_iq2xxs_direct<1>(row, end, nblocks, y, pf, res);
    if (nt == 2) return row_dot_iq2xxs_direct<2>(row, end, nblocks, y, pf, res);
    if (nt == 3) return row_dot_iq2xxs_direct<3>(row, end, nblocks, y, pf, res);
    if (nt == 4) return row_dot_iq2xxs_direct<4>(row, end, nblocks, y, pf, res);
    __m256 acc[kKqMaxT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    const block_iq2_xxs* x = reinterpret_cast<const block_iq2_xxs*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const float wd = h2f(x[i].d);
        const uint8_t* q2 = reinterpret_cast<const uint8_t*>(x[i].qs);
        __m128i q[16], s[16], sc[16];
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t* p = q2 + ib32 * 8;
            const uint32_t a1 = u32(p + 4);
            q[2 * ib32 + 0] = _mm_set_epi64x((long long) iq2xxs_grid[p[1]], (long long) iq2xxs_grid[p[0]]);
            q[2 * ib32 + 1] = _mm_set_epi64x((long long) iq2xxs_grid[p[3]], (long long) iq2xxs_grid[p[2]]);
            s[2 * ib32 + 0] = _mm_set_epi64x((long long) kEvenSigns128.v[(a1 >> 7) & 127],
                                             (long long) kEvenSigns128.v[(a1 >> 0) & 127]);
            s[2 * ib32 + 1] = _mm_set_epi64x((long long) kEvenSigns128.v[(a1 >> 21) & 127],
                                             (long long) kEvenSigns128.v[(a1 >> 14) & 127]);
            const __m128i sv = _mm_set1_epi16((short) (2 * (int) (a1 >> 28) + 1));
            sc[2 * ib32 + 0] = sv;
            sc[2 * ib32 + 1] = sv;
        }
        dot_unpacked_iq_block(q, s, sc, wd, i, y, nt, acc);
    }
    for (int t = 0; t < nt; ++t) res[t] = 0.125f * hsum8(acc[t]);
}

void row_dot_iq2s_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                    float* res) {
    __m256 acc[kKqMaxT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    const block_iq2_s* x = reinterpret_cast<const block_iq2_s*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const float wd = h2f(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].qs + QK_K / 8;
        __m128i q[16], s[16], sc[16];
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint32_t hb = qh[ib32];
            q[2 * ib32 + 0] = _mm_set_epi64x((long long) iq2s_grid[qs[1] | ((hb << 6) & 0x300)],
                                             (long long) iq2s_grid[qs[0] | ((hb << 8) & 0x300)]);
            q[2 * ib32 + 1] = _mm_set_epi64x((long long) iq2s_grid[qs[3] | ((hb << 2) & 0x300)],
                                             (long long) iq2s_grid[qs[2] | ((hb << 4) & 0x300)]);
            qs += 4;
            expand_signs_32(u32(signs), s[2 * ib32 + 0], s[2 * ib32 + 1]);
            signs += 4;
            sc[2 * ib32 + 0] = _mm_set1_epi16((short) (2 * (x[i].scales[ib32] & 0xF) + 1));
            sc[2 * ib32 + 1] = _mm_set1_epi16((short) (2 * (x[i].scales[ib32] >> 4) + 1));
        }
        dot_unpacked_iq_block(q, s, sc, wd, i, y, nt, acc);
    }
    for (int t = 0; t < nt; ++t) res[t] = 0.125f * hsum8(acc[t]);
}

void row_dot_iq1s_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                    float* res) {
    __m256 acc[kKqMaxT];
    float acc1[kKqMaxT];
    for (int t = 0; t < nt; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc1[t] = 0.0f;
    }
    const block_iq1_s* x = reinterpret_cast<const block_iq1_s*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const float wd = h2f(x[i].d);
        const uint8_t* qs = x[i].qs;
        const uint16_t* qh = x[i].qh;
        __m128i q[16], qa[16], sc[8];
        int bsc[8];
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t hb = qh[ib];
            q[2 * ib + 0] = _mm_set_epi64x((long long) iq1s_grid[qs[1] | ((hb << 5) & 0x700)],
                                           (long long) iq1s_grid[qs[0] | ((hb << 8) & 0x700)]);
            q[2 * ib + 1] = _mm_set_epi64x((long long) iq1s_grid[qs[3] | ((hb >> 1) & 0x700)],
                                           (long long) iq1s_grid[qs[2] | ((hb << 2) & 0x700)]);
            qa[2 * ib + 0] = _mm_abs_epi8(q[2 * ib + 0]);
            qa[2 * ib + 1] = _mm_abs_epi8(q[2 * ib + 1]);
            qs += 4;
            const int ls = 2 * (int) ((hb >> 12) & 7) + 1;
            sc[ib] = _mm_set1_epi16((short) ls);
            bsc[ib] = (hb & 0x8000u) ? -ls : ls;
        }
        for (int t = 0; t < nt; ++t) {
            const int8_t* q8 = y[t][i].qs;
            const int16_t* bs = y[t][i].bsums;
            __m128i s0 = _mm_setzero_si128();
            __m128i s1 = _mm_setzero_si128();
            int sumi1 = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const __m128i d0 = _mm_maddubs_epi16(
                    qa[2 * ib + 0], _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (2 * ib + 0) * 16)), q[2 * ib + 0]));
                const __m128i d1 = _mm_maddubs_epi16(
                    qa[2 * ib + 1], _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (2 * ib + 1) * 16)), q[2 * ib + 1]));
                s0 = _mm_add_epi32(s0, _mm_madd_epi16(d0, sc[ib]));
                s1 = _mm_add_epi32(s1, _mm_madd_epi16(d1, sc[ib]));
                sumi1 += (bs[2 * ib + 0] + bs[2 * ib + 1]) * bsc[ib];
            }
            const float d = y[t][i].d * wd;
            acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), cvt_i32x8_ps(s0, s1)), acc[t]);
            acc1[t] += d * (float) sumi1;
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum8(acc[t]) + IQ1S_DELTA * acc1[t];
}

void row_dot_q2k_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                   float* res) {
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc[kKqMaxT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    const block_q2_K* x = reinterpret_cast<const block_q2_K*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const uint8_t* dm_p = reinterpret_cast<const uint8_t*>(&x[i]) + QK_K / 16 + QK_K / 4;
        const float wd = h2f(u16(dm_p));
        const float wm = -h2f(u16(dm_p + 2));
        const __m128i ms = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[i].scales));
        const __m128i mins16 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
        const __m128i mins_0 = _mm_cvtepi8_epi16(mins16);
        const __m128i mins_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(mins16, mins16));
        __m128i sc[16];
        for (int k = 0; k < 16; ++k) sc[k] = _mm_set1_epi16((short) (x[i].scales[k] & 0xF));
        const uint8_t* q2 = x[i].qs;
        __m128i q[16];
        for (int j = 0; j < 2; ++j) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2 + 16));
            q2 += 32;
            const int o = j * 8;
            q[o + 0] = _mm_and_si128(b0, m3);
            q[o + 1] = _mm_and_si128(b1, m3);
            q[o + 2] = _mm_and_si128(_mm_srli_epi16(b0, 2), m3);
            q[o + 3] = _mm_and_si128(_mm_srli_epi16(b1, 2), m3);
            q[o + 4] = _mm_and_si128(_mm_srli_epi16(b0, 4), m3);
            q[o + 5] = _mm_and_si128(_mm_srli_epi16(b1, 4), m3);
            q[o + 6] = _mm_and_si128(_mm_srli_epi16(b0, 6), m3);
            q[o + 7] = _mm_and_si128(_mm_srli_epi16(b1, 6), m3);
        }
        for (int t = 0; t < nt; ++t) {
            const float yd = y[t][i].d;
            const float dmin = yd * wm;
            const float dall = yd * wd;
            const __m128i sm0 = _mm_madd_epi16(mins_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[0])));
            const __m128i sm1 = _mm_madd_epi16(mins_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[8])));
            acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dmin), cvt_i32x8_ps(sm0, sm1)), acc[t]);
            const int8_t* q8 = y[t][i].qs;
            __m128i sumi_0 = _mm_setzero_si128();
            __m128i sumi_1 = _mm_setzero_si128();
            for (int j = 0; j < 2; ++j) {
                const int o = j * 8;
                for (int k = 0; k < 4; ++k) {
                    const __m128i p = _mm_maddubs_epi16(q[o + k], _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (o + k) * 16)));
                    sumi_0 = _mm_add_epi32(sumi_0, _mm_madd_epi16(sc[o + k], p));
                }
                for (int k = 4; k < 8; ++k) {
                    const __m128i p = _mm_maddubs_epi16(q[o + k], _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (o + k) * 16)));
                    sumi_1 = _mm_add_epi32(sumi_1, _mm_madd_epi16(sc[o + k], p));
                }
            }
            acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dall), cvt_i32x8_ps(sumi_0, sumi_1)), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum8(acc[t]);
}

void row_dot_q3k_u(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int nt, int pf,
                   float* res) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i mone = _mm_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    __m256 acc[kKqMaxT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    const block_q3_K* x = reinterpret_cast<const block_q3_K*>(row);
    for (int i = 0; i < nblocks; ++i) {
        prefetch_ahead(reinterpret_cast<const uint8_t*>(&x[i]), end, pf);
        const float wd = h2f(x[i].d);
        uint32_t aux[3];
        std::memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
            (int) (((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
            (int) (((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
            (int) ((aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4)),
            (int) ((aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4)));
        scales128 = _mm_sub_epi8(scales128, m32);
        int8_t sc8[16];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(sc8), scales128);
        __m128i sc[16];
        for (int k = 0; k < 16; ++k) sc[k] = _mm_set1_epi16((short) sc8[k]);
        const __m128i hbits_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&x[i].hmask[0]));
        const __m128i hbits_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&x[i].hmask[16]));
        const uint8_t* q3 = x[i].qs;
        __m128i qs_v[16], qa_v[16];
        for (int j = 0; j < 2; ++j) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q3));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q3 + 16));
            q3 += 32;
            const int bit = j << 2;
            const int o = j * 8;
            auto unpack_pair = [&](int shift, int bpos, int idx) {
                const __m128i l0 = _mm_and_si128(_mm_srli_epi16(b0, shift), m3);
                const __m128i l1 = _mm_and_si128(_mm_srli_epi16(b1, shift), m3);
                const __m128i mbit = _mm_slli_epi16(mone, bpos);
                const __m128i h0 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, mbit), bpos), 2);
                const __m128i h1 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, mbit), bpos), 2);
                qs_v[idx + 0] = _mm_sub_epi8(l0, h0);
                qs_v[idx + 1] = _mm_sub_epi8(l1, h1);
                qa_v[idx + 0] = _mm_abs_epi8(qs_v[idx + 0]);
                qa_v[idx + 1] = _mm_abs_epi8(qs_v[idx + 1]);
            };
            unpack_pair(0, bit + 0, o + 0);
            unpack_pair(2, bit + 1, o + 2);
            unpack_pair(4, bit + 2, o + 4);
            unpack_pair(6, bit + 3, o + 6);
        }
        for (int t = 0; t < nt; ++t) {
            const int8_t* q8 = y[t][i].qs;
            __m128i sumi_0 = _mm_setzero_si128();
            __m128i sumi_1 = _mm_setzero_si128();
            for (int j = 0; j < 2; ++j) {
                const int o = j * 8;
                for (int k = 0; k < 4; ++k) {
                    const __m128i p = _mm_maddubs_epi16(
                        qa_v[o + k], _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (o + k) * 16)), qs_v[o + k]));
                    sumi_0 = _mm_add_epi32(sumi_0, _mm_madd_epi16(sc[o + k], p));
                }
                for (int k = 4; k < 8; ++k) {
                    const __m128i p = _mm_maddubs_epi16(
                        qa_v[o + k], _mm_sign_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + (o + k) * 16)), qs_v[o + k]));
                    sumi_1 = _mm_add_epi32(sumi_1, _mm_madd_epi16(sc[o + k], p));
                }
            }
            const float d = y[t][i].d * wd;
            acc[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), cvt_i32x8_ps(sumi_0, sumi_1)), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum8(acc[t]);
}

template <int TYPE>
void gu_dispatch_unpack(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                        float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    const int pf = prefetch_env_or_auto((size_t) (r1 - r0) * gu_row);
    const float lim = expert_swiglu_limit();
    const uint8_t* g_end = blob + (size_t) r1 * gu_row;
    const uint8_t* u_end = blob + up_off + (size_t) r1 * gu_row;
    const block_q8_K* y[kKqMaxT];
    for (int base = 0; base < nt; base += kKqMaxT) {
        const int c = std::min(kKqMaxT, nt - base);
        for (int t = 0; t < c; ++t) y[t] = reinterpret_cast<const block_q8_K*>(act[base + t]);
        for (int r = r0; r < r1; ++r) {
            float g[kKqMaxT], u[kKqMaxT];
            const uint8_t* gr = blob + (size_t) r * gu_row;
            const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
            if constexpr (TYPE == 18) { row_dot_iq3xxs_u(gr, g_end, nb, y, c, pf, g); row_dot_iq3xxs_u(ur, u_end, nb, y, c, pf, u); }
            else if constexpr (TYPE == 21) { row_dot_iq3s_u(gr, g_end, nb, y, c, pf, g); row_dot_iq3s_u(ur, u_end, nb, y, c, pf, u); }
            else if constexpr (TYPE == 16) { row_dot_iq2xxs_u(gr, g_end, nb, y, c, pf, g); row_dot_iq2xxs_u(ur, u_end, nb, y, c, pf, u); }
            else if constexpr (TYPE == 22) { row_dot_iq2s_u(gr, g_end, nb, y, c, pf, g); row_dot_iq2s_u(ur, u_end, nb, y, c, pf, u); }
            else if constexpr (TYPE == 19) { row_dot_iq1s_u(gr, g_end, nb, y, c, pf, g); row_dot_iq1s_u(ur, u_end, nb, y, c, pf, u); }
            else if constexpr (TYPE == 10) { row_dot_q2k_u(gr, g_end, nb, y, c, pf, g); row_dot_q2k_u(ur, u_end, nb, y, c, pf, u); }
            else { row_dot_q3k_u(gr, g_end, nb, y, c, pf, g); row_dot_q3k_u(ur, u_end, nb, y, c, pf, u); }
            for (int t = 0; t < c; ++t) ff[base + t][r] = swiglu_host(g[t], u[t], lim);
        }
    }
}

template <int TYPE>
void down_dispatch_unpack(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                          int r0, int r1) {
    const int nb = n / QK_K;
    const int pf = prefetch_env_or_auto((size_t) (r1 - r0) * row_bytes);
    const uint8_t* w_end = w + (size_t) r1 * row_bytes;
    const block_q8_K* y[kKqMaxT];
    for (int base = 0; base < nt; base += kKqMaxT) {
        const int c = std::min(kKqMaxT, nt - base);
        for (int t = 0; t < c; ++t) y[t] = reinterpret_cast<const block_q8_K*>(act[base + t]);
        for (int r = r0; r < r1; ++r) {
            float s[kKqMaxT];
            const uint8_t* wr = w + (size_t) r * row_bytes;
            if constexpr (TYPE == 18) row_dot_iq3xxs_u(wr, w_end, nb, y, c, pf, s);
            else if constexpr (TYPE == 21) row_dot_iq3s_u(wr, w_end, nb, y, c, pf, s);
            else if constexpr (TYPE == 16) row_dot_iq2xxs_u(wr, w_end, nb, y, c, pf, s);
            else if constexpr (TYPE == 22) row_dot_iq2s_u(wr, w_end, nb, y, c, pf, s);
            else if constexpr (TYPE == 19) row_dot_iq1s_u(wr, w_end, nb, y, c, pf, s);
            else if constexpr (TYPE == 10) row_dot_q2k_u(wr, w_end, nb, y, c, pf, s);
            else row_dot_q3k_u(wr, w_end, nb, y, c, pf, s);
            for (int t = 0; t < c; ++t) out[base + t][r] = s[t];
        }
    }
}

template <int TYPE>
void gu_dispatch_k(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    const block_q8_K* y[kKqMaxT];
    for (int base = 0; base < nt; base += 4) {
        const int c = std::min(4, nt - base);
        for (int t = 0; t < c; ++t) y[t] = reinterpret_cast<const block_q8_K*>(act[base + t]);
        if (c == 1) gu_rows_k_nt<TYPE, 1>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
        else if (c == 2) gu_rows_k_nt<TYPE, 2>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
        else if (c == 3) gu_rows_k_nt<TYPE, 3>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
        else gu_rows_k_nt<TYPE, 4>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
    }
}

template <int TYPE>
void down_dispatch_k(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                     int r0, int r1) {
    const block_q8_K* y[kKqMaxT];
    for (int base = 0; base < nt; base += 4) {
        const int c = std::min(4, nt - base);
        for (int t = 0; t < c; ++t) y[t] = reinterpret_cast<const block_q8_K*>(act[base + t]);
        if (c == 1) down_rows_k_nt<TYPE, 1>(w, row_bytes, n, y, out + base, r0, r1);
        else if (c == 2) down_rows_k_nt<TYPE, 2>(w, row_bytes, n, y, out + base, r0, r1);
        else if (c == 3) down_rows_k_nt<TYPE, 3>(w, row_bytes, n, y, out + base, r0, r1);
        else down_rows_k_nt<TYPE, 4>(w, row_bytes, n, y, out + base, r0, r1);
    }
}

template <int TYPE>
void gu_dispatch_q8(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1) {
    const block_q8_0* y[kKqMaxT];
    for (int base = 0; base < nt; base += 4) {
        const int c = std::min(4, nt - base);
        for (int t = 0; t < c; ++t) y[t] = reinterpret_cast<const block_q8_0*>(act[base + t]);
        if (c == 1) gu_rows_q8_nt<TYPE, 1>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
        else if (c == 2) gu_rows_q8_nt<TYPE, 2>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
        else if (c == 3) gu_rows_q8_nt<TYPE, 3>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
        else gu_rows_q8_nt<TYPE, 4>(blob, gu_row, up_off, n, y, ff + base, r0, r1);
    }
}

template <int TYPE>
void down_dispatch_q8(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                      int r0, int r1) {
    const block_q8_0* y[kKqMaxT];
    for (int base = 0; base < nt; base += 4) {
        const int c = std::min(4, nt - base);
        for (int t = 0; t < c; ++t) y[t] = reinterpret_cast<const block_q8_0*>(act[base + t]);
        if (c == 1) down_rows_q8_nt<TYPE, 1>(w, row_bytes, n, y, out + base, r0, r1);
        else if (c == 2) down_rows_q8_nt<TYPE, 2>(w, row_bytes, n, y, out + base, r0, r1);
        else if (c == 3) down_rows_q8_nt<TYPE, 3>(w, row_bytes, n, y, out + base, r0, r1);
        else down_rows_q8_nt<TYPE, 4>(w, row_bytes, n, y, out + base, r0, r1);
    }
}

void kq128_gu_impl(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1) {
    if (ggml_type == 12) gu_dispatch_k<12>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 13) gu_dispatch_k<13>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 14) gu_dispatch_k<14>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 23) gu_dispatch_k<23>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 2) gu_dispatch_q8<2>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 8) gu_dispatch_q8<8>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 20) gu_dispatch_q8<20>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 18) gu_dispatch_unpack<18>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 21) gu_dispatch_unpack<21>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 16) gu_dispatch_unpack<16>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 22) gu_dispatch_unpack<22>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 19) gu_dispatch_unpack<19>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 10) gu_dispatch_unpack<10>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 11) gu_dispatch_unpack<11>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq128_down_impl(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                     float* const* out, int r0, int r1) {
    if (ggml_type == 12) down_dispatch_k<12>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 13) down_dispatch_k<13>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 14) down_dispatch_k<14>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 23) down_dispatch_k<23>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 2) down_dispatch_q8<2>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 8) down_dispatch_q8<8>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 20) down_dispatch_q8<20>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 18) down_dispatch_unpack<18>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 21) down_dispatch_unpack<21>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 16) down_dispatch_unpack<16>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 22) down_dispatch_unpack<22>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 19) down_dispatch_unpack<19>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 10) down_dispatch_unpack<10>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 11) down_dispatch_unpack<11>(w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace
}  // namespace strata::kernels::cpu

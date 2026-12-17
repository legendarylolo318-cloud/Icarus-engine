// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/kq_avx.cpp - AVX1 + SSE4.1 Q8_K quantizer and multi-token K-quant (Q4_K, Q5_K, Q6_K) expert rows
// for CPUs with AVX but no AVX2 (Sandy Bridge, Ivy Bridge).
//
// Compiled with -msse4.2 -mavx (no AVX2, FMA, F16C or BMI).  Each K-quant block's scales, mins and quantized bytes
// are unpacked once for all tokens in the group, while preserving the exact integer dot products and IEEE-754 float
// accumulation order of ggml-cpu's __AVX__ vec_dot so every output bit matches at nt = 1..8.
#include "strata/kernels/cpu/kq_avx.hpp"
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

int prefetch_distance() {
    static const int d = [] {
        const char* v = strata::env_get("IQ_PREFETCH");
        // 512 B (~2-3 K-quant blocks) hides DRAM latency without pulling past a thread's row slice on multi-core CPUs
        // (measured on Xeon E5-2620 v2, 6 threads, Qwen4-35B-A3B Q4_K_M: 3.375 ms vs 3.767 ms at 2048 B for 4 tokens).
        return v ? (int) std::strtol(v, nullptr, 10) : 512;
    }();
    return d;
}

inline uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// IEEE-754 FP16 -> FP32 without F16C or a 256 KiB table; bit-identical to ggml_fp16_to_fp32.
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

// Same reduction order as ggml-cpu's hsum_float_8 (ggml-cpu/arch/x86/quants.c).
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

// ---- Q4_K (12): matches ggml_vec_dot_q4_K_q8_K (__AVX__) bit for bit.
template <int NT>
void row_dot_q4k(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i m2 = _mm_set1_epi8(0x02);
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 144;
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const float wdmin = h2f(u16(blk + 2));

        uint32_t utmp[4];
        std::memcpy(utmp, blk + 4, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]);
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));

        for (int t = 0; t < NT; ++t) {
            const float dmin = -y[t][i].d * wdmin;
            const __m128i q8sums_0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[0]));
            const __m128i q8sums_1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&y[t][i].bsums[8]));
            const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m[t]);
        }

        __m128i sumi_0[NT], sumi_1[NT];
        for (int t = 0; t < NT; ++t) {
            sumi_0[t] = _mm_setzero_si128();
            sumi_1[t] = _mm_setzero_si128();
        }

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
                __m128i p16l = _mm_maddubs_epi16(q4l_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8)));
                sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_madd_epi16(scale_l, p16l));
                p16l = _mm_maddubs_epi16(q4l_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16)));
                sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_madd_epi16(scale_l, p16l));

                __m128i p16h = _mm_maddubs_epi16(q4h_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 32)));
                sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_madd_epi16(scale_h, p16h));
                p16h = _mm_maddubs_epi16(q4h_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 48)));
                sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_madd_epi16(scale_h, p16h));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const __m256 vd = _mm256_set1_ps(y[t][i].d * wd);
            acc[t] = _mm256_add_ps(_mm256_mul_ps(vd, cvt_i32x8_ps(sumi_0[t], sumi_1[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// ---- Q5_K (13): matches ggml_vec_dot_q5_K_q8_K (__AVX__) bit for bit.
template <int NT>
void row_dot_q5k(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i mzero = _mm_setzero_si128();
    const __m128i m2 = _mm_set1_epi8(0x02);
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.f;
    }
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * 176;
        prefetch_ahead(blk, end, pf);
        const float wd = h2f(u16(blk));
        const float wdmin = h2f(u16(blk + 2));

        uint32_t utmp[4];
        std::memcpy(utmp, blk + 4, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]);
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));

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

        __m128i sumi_0[NT], sumi_1[NT];
        for (int t = 0; t < NT; ++t) {
            sumi_0[t] = _mm_setzero_si128();
            sumi_1[t] = _mm_setzero_si128();
        }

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
                const __m128i p0 = _mm_madd_epi16(
                    scale_0, _mm_maddubs_epi16(q5l_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8))));
                const __m128i p1 = _mm_madd_epi16(
                    scale_0, _mm_maddubs_epi16(q5l_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 16))));
                const __m128i p2 = _mm_madd_epi16(
                    scale_1, _mm_maddubs_epi16(q5h_0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 32))));
                const __m128i p3 = _mm_madd_epi16(
                    scale_1, _mm_maddubs_epi16(q5h_1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(q8 + 48))));
                sumi_0[t] = _mm_add_epi32(sumi_0[t], _mm_add_epi32(p0, p2));
                sumi_1[t] = _mm_add_epi32(sumi_1[t], _mm_add_epi32(p1, p3));
            }
        }

        for (int t = 0; t < NT; ++t) {
            const __m256 vd = _mm256_set1_ps(y[t][i].d * wd);
            acc[t] = _mm256_add_ps(_mm256_mul_ps(vd, cvt_i32x8_ps(sumi_0[t], sumi_1[t])), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum8(acc[t]) + summs[t];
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

template <int TYPE, int NT>
inline void row_dot(const uint8_t* row, const uint8_t* end, int nblocks, const block_q8_K* const* y, int pf, float* res) {
    if constexpr (TYPE == 12) row_dot_q4k<NT>(row, end, nblocks, y, pf, res);
    else if constexpr (TYPE == 13) row_dot_q5k<NT>(row, end, nblocks, y, pf, res);
    else row_dot_q6k<NT>(row, end, nblocks, y, pf, res);
}

template <int TYPE, int NT>
void gu_rows_nt(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const block_q8_K* const* y,
                float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    const int pf = prefetch_distance();
    const float lim = expert_swiglu_limit();
    const uint8_t* g_end = blob + (size_t) r1 * gu_row;
    const uint8_t* u_end = blob + up_off + (size_t) r1 * gu_row;
    for (int r = r0; r < r1; ++r) {
        float g[NT], u[NT];
        row_dot<TYPE, NT>(blob + (size_t) r * gu_row, g_end, nb, y, pf, g);
        row_dot<TYPE, NT>(blob + up_off + (size_t) r * gu_row, u_end, nb, y, pf, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu_host(g[t], u[t], lim);
    }
}

template <int TYPE, int NT>
void down_rows_nt(const uint8_t* w, size_t row_bytes, int n, const block_q8_K* const* y, float* const* out,
                  int r0, int r1) {
    const int nb = n / QK_K;
    const int pf = prefetch_distance();
    const uint8_t* w_end = w + (size_t) r1 * row_bytes;
    for (int r = r0; r < r1; ++r) {
        float s[NT];
        row_dot<TYPE, NT>(w + (size_t) r * row_bytes, w_end, nb, y, pf, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template <int TYPE>
void gu_dispatch(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                 float* const* ff, int r0, int r1) {
    const block_q8_K* y[8];
    for (int t = 0; t < nt; ++t) y[t] = reinterpret_cast<const block_q8_K*>(act[t]);
    // 1..4 tokens in one pass (fits in 16 XMM/YMM registers without spilling); larger groups in chunks of 4.
    for (int base = 0; base < nt; base += 4) {
        const int c = std::min(4, nt - base);
        if (c == 1) gu_rows_nt<TYPE, 1>(blob, gu_row, up_off, n, y + base, ff + base, r0, r1);
        else if (c == 2) gu_rows_nt<TYPE, 2>(blob, gu_row, up_off, n, y + base, ff + base, r0, r1);
        else if (c == 3) gu_rows_nt<TYPE, 3>(blob, gu_row, up_off, n, y + base, ff + base, r0, r1);
        else gu_rows_nt<TYPE, 4>(blob, gu_row, up_off, n, y + base, ff + base, r0, r1);
    }
}

template <int TYPE>
void down_dispatch(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    const block_q8_K* y[8];
    for (int t = 0; t < nt; ++t) y[t] = reinterpret_cast<const block_q8_K*>(act[t]);
    for (int base = 0; base < nt; base += 4) {
        const int c = std::min(4, nt - base);
        if (c == 1) down_rows_nt<TYPE, 1>(w, row_bytes, n, y + base, out + base, r0, r1);
        else if (c == 2) down_rows_nt<TYPE, 2>(w, row_bytes, n, y + base, out + base, r0, r1);
        else if (c == 3) down_rows_nt<TYPE, 3>(w, row_bytes, n, y + base, out + base, r0, r1);
        else down_rows_nt<TYPE, 4>(w, row_bytes, n, y + base, out + base, r0, r1);
    }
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
    if (ggml_type == 12) gu_dispatch<12>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 13) gu_dispatch<13>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
    else if (ggml_type == 14) gu_dispatch<14>(blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq128_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1) {
    if (ggml_type == 12) down_dispatch<12>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 13) down_dispatch<13>(w, row_bytes, n, act, nt, out, r0, r1);
    else if (ggml_type == 14) down_dispatch<14>(w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu

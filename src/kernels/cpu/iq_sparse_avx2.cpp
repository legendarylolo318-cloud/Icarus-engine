// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/iq_sparse_avx2.cpp - iq_sparse_avx.cpp's rows 128 at a time: one part of a tile in the low lanes of each
// register, the next in the high ones.  The same integers and the same float operations, so the same bits (the file is
// built without FMA: a contracted multiply and add would round once instead of twice).
#include "strata/kernels/cpu/iq_pack.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <immintrin.h>

namespace strata::kernels::cpu::iq_pack {
namespace {
inline __m256i twice(__m128i v) { return _mm256_broadcastsi128_si256(v); }
inline __m128i load(const uint8_t* p) { return _mm_loadu_si128((const __m128i*) p); }

// acc (16 bits, 2 x 64 rows) times the strip's 2 k + 1, onto sum
inline void flush(const __m256i* acc, const uint8_t* sc, __m256i* sum) {
    const __m256i m = _mm256_set1_epi8(15), z = _mm256_setzero_si256();
    const __m256i odd = twice(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31));
    for (int g = 0; g < 2; ++g) {
        const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(load(sc + (ptrdiff_t) g * 16)), load(sc + 32 + (ptrdiff_t) g * 16), 1);
        const __m256i k[2] = {_mm256_shuffle_epi8(odd, _mm256_and_si256(v, m)),
                              _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16(v, 4), m))};
        for (int h = 0; h < 2; ++h) {
            const __m256i s[2] = {_mm256_unpacklo_epi8(k[h], z), _mm256_unpackhi_epi8(k[h], z)};
            for (int q = 0; q < 2; ++q) {
                const int at = g * 4 + h * 2 + q;
                const __m256i lo = _mm256_mullo_epi16(acc[at], s[q]), hi = _mm256_mulhi_epi16(acc[at], s[q]);
                sum[2 * at] = _mm256_add_epi32(sum[2 * at], _mm256_unpacklo_epi16(lo, hi));
                sum[2 * at + 1] = _mm256_add_epi32(sum[2 * at + 1], _mm256_unpackhi_epi16(lo, hi));
            }
        }
    }
}
}  // namespace

void sparse_128_avx2(const uint8_t* tile, int part, int n, const void* vy, const uint16_t* cols, const uint16_t* ends,
                     int count, float* out) {
    const block_q8_K* y = (const block_q8_K*) vy;
    const uint8_t* sc = tile + (size_t) n * 96 + (size_t) part * 64;
    const float* d = (const float*) (tile + (size_t) n * 96 + (size_t) (n / 32) * 128) + (size_t) part * 128;
    const uint8_t* col = tile + (size_t) part * 48;
    const __m256i m = _mm256_set1_epi8(15), b3 = _mm256_set1_epi8(8);
    const __m128i mags = _mm_setr_epi16(8, 25, 43, 0, -8, -25, -43, 0), low = _mm_set1_epi16(255);
    __m256 total[2][8];
    for (auto& half : total) for (__m256& t : half) t = _mm256_setzero_ps();
    int c = 0;
    for (int i = 0; i < n / 256; ++i) {
        if (ends[8 * i + 7] == c) continue;   // nothing of these 256 columns
        __m256i sum[16];
        for (__m256i& s : sum) s = _mm256_setzero_si256();
        for (int s = 8 * i; s < 8 * i + 8; ++s) {
            while (c < ends[s]) {
                const int end = c + 6 < ends[s] ? c + 6 : ends[s];
                __m256i acc[8];
                for (__m256i& a : acc) a = _mm256_setzero_si256();
                for (; c < end; ++c) {
                    if (c + 12 < count) {
                        _mm_prefetch((const char*) (col + (size_t) cols[c + 12] * 96), _MM_HINT_T0);
                        _mm_prefetch((const char*) (col + (size_t) cols[c + 12] * 96 + 47), _MM_HINT_T0);
                    }
                    const uint8_t* w = col + (size_t) cols[c] * 96;
                    const __m128i p = _mm_mullo_epi16(mags, _mm_set1_epi16(y[i].qs[cols[c] % 256]));
                    const __m128i pl = _mm_and_si128(p, low), ph = _mm_srli_epi16(p, 8);
                    const __m256i tl = twice(_mm_packus_epi16(pl, pl)), th = twice(_mm_packus_epi16(ph, ph));
                    const __m256i v = _mm256_loadu_si256((const __m256i*) w), u = _mm256_cvtepu8_epi16(load(w + 32));
                    const __m256i r0 = _mm256_and_si256(v, m), r1 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);
                    const __m256i r2 = _mm256_and_si256(_mm256_or_si256(u, _mm256_slli_epi16(u, 4)), m);
                    const __m256i r3 = _mm256_or_si256(_mm256_srli_epi16(_mm256_and_si256(r0, b3), 3),
                                                       _mm256_or_si256(_mm256_srli_epi16(_mm256_and_si256(r1, b3), 2),
                                                                       _mm256_srli_epi16(_mm256_and_si256(r2, b3), 1)));
                    const __m256i r[4] = {r0, r1, r2, r3};
                    for (int g = 0; g < 4; ++g) {
                        const __m256i l = _mm256_shuffle_epi8(tl, r[g]), h = _mm256_shuffle_epi8(th, r[g]);
                        acc[2 * g] = _mm256_add_epi16(acc[2 * g], _mm256_unpacklo_epi8(l, h));
                        acc[2 * g + 1] = _mm256_add_epi16(acc[2 * g + 1], _mm256_unpackhi_epi8(l, h));
                    }
                }
                flush(acc, sc + (size_t) s * 128, sum);
            }
        }
        const __m256 yd = _mm256_set1_ps(y[i].d);
        for (int g = 0; g < 8; ++g) {
            const __m256i v[2] = {_mm256_permute2x128_si256(sum[2 * g], sum[2 * g + 1], 0x20),
                                  _mm256_permute2x128_si256(sum[2 * g], sum[2 * g + 1], 0x31)};
            for (int q = 0; q < 2; ++q)
                total[q][g] = _mm256_add_ps(total[q][g], _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(d + (size_t) i * 256 + (size_t) (q * 64 + g * 8)), yd), _mm256_cvtepi32_ps(v[q])));
        }
    }
    for (int q = 0; q < 2; ++q)
        for (int g = 0; g < 8; ++g) _mm256_storeu_ps(out + (ptrdiff_t) q * 64 + (ptrdiff_t) g * 8, _mm256_mul_ps(total[q][g], _mm256_set1_ps(0.125f)));
}
}  // namespace strata::kernels::cpu::iq_pack

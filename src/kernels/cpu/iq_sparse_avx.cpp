// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/iq_sparse_avx.cpp - an ungated expert's down product by columns (iq_pack.hpp, d_sparse), in AVX1 +
// SSE4.1: the columns whose activation is zero are never read.
//
// A tile is 256 output rows: 96 bytes for each of the n columns (three bits a weight), then 128 bytes of scales for each
// 32 columns (four bits a row), then 256 floats for each 256 columns.  A column is two cache lines at most, all of whose
// rows some thread wants: with tiles of 64 rows, 24 bytes, most of each line read was another column's, and what bounds
// this is the memory (Xeon E3-1240 v5, DDR4 in one and two channels: 0.176 -> 0.113 ms an expert of 1536 x 7168).
// A tile's rows are four parts of 64: parts 0, 1 are a column's first 48 bytes (16 of part 0, 16 of part 1, 8, 8), parts
// 2, 3 its last.  A part's 24 bytes are 48 nibbles, rows 0-15, 16-31 and 32-47, magnitude | sign << 2, whose top bits
// are the same three bits of rows 48-63.  The products 8, 25 and 43 times an activation are at most 43 * 127 = 5461, so
// six columns fit 16 bits.  iq_sparse_avx2.cpp computes two parts at once.
#include "strata/kernels/cpu/iq_pack.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <immintrin.h>

namespace strata::kernels::cpu::iq_pack {
namespace {
// acc (16 bits, 64 rows) times the strip's 2 k + 1, onto sum
inline void flush(const __m128i* acc, const uint8_t* sc, __m128i* sum) {
    const __m128i m = _mm_set1_epi8(15);
    const __m128i odd = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int g = 0; g < 2; ++g) {
        const __m128i v = _mm_loadu_si128((const __m128i*) (sc + (ptrdiff_t) g * 16));
        const __m128i k[2] = {_mm_shuffle_epi8(odd, _mm_and_si128(v, m)),
                              _mm_shuffle_epi8(odd, _mm_and_si128(_mm_srli_epi16(v, 4), m))};
        for (int h = 0; h < 2; ++h) {
            const __m128i z = _mm_setzero_si128();
            const __m128i s[2] = {_mm_unpacklo_epi8(k[h], z), _mm_unpackhi_epi8(k[h], z)};
            for (int q = 0; q < 2; ++q) {
                const int at = g * 4 + h * 2 + q;
                const __m128i lo = _mm_mullo_epi16(acc[at], s[q]), hi = _mm_mulhi_epi16(acc[at], s[q]);
                sum[2 * at] = _mm_add_epi32(sum[2 * at], _mm_unpacklo_epi16(lo, hi));
                sum[2 * at + 1] = _mm_add_epi32(sum[2 * at + 1], _mm_unpackhi_epi16(lo, hi));
            }
        }
    }
}
}  // namespace

int active_columns(const void* vy, int n, uint16_t* cols, uint16_t* ends) {
    const block_q8_K* y = (const block_q8_K*) vy;
    int c = 0;
    const __m128i z = _mm_setzero_si128();
    for (int s = 0; s < n / 32; ++s) {
        const int8_t* q = y[s / 8].qs + (ptrdiff_t) (s % 8) * 32;
        uint32_t on = ~((uint32_t) _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*) q), z)) |
                        (uint32_t) _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*) (q + 16)), z)) << 16);
        for (; on != 0; on &= on - 1) cols[c++] = (uint16_t) (s * 32 + __builtin_ctz(on));
        ends[s] = (uint16_t) c;
    }
    return c;
}

void sparse_64_avx(const uint8_t* tile, int part, int n, const void* vy, const uint16_t* cols, const uint16_t* ends,
                   int count, float* out) {
    const block_q8_K* y = (const block_q8_K*) vy;
    const uint8_t* sc = tile + (size_t) n * 96 + (size_t) part * 32;
    const float* d = (const float*) (tile + (size_t) n * 96 + (size_t) (n / 32) * 128) + (size_t) part * 64;
    const uint8_t* col = tile + (size_t) (part / 2) * 48;
    const size_t at16 = (size_t) (part % 2) * 16, at8 = 32 + (size_t) (part % 2) * 8;
    const __m128i m = _mm_set1_epi8(15), b3 = _mm_set1_epi8(8);
    const __m128i mags = _mm_setr_epi16(8, 25, 43, 0, -8, -25, -43, 0), low = _mm_set1_epi16(255);
    __m256 total[8];
    for (__m256& t : total) t = _mm256_setzero_ps();
    int c = 0;
    for (int i = 0; i < n / 256; ++i) {
        if (ends[8 * i + 7] == c) continue;   // nothing of these 256 columns
        __m128i sum[16];
        for (__m128i& s : sum) s = _mm_setzero_si128();
        for (int s = 8 * i; s < 8 * i + 8; ++s) {
            while (c < ends[s]) {
                const int end = c + 6 < ends[s] ? c + 6 : ends[s];
                __m128i acc[8];
                for (__m128i& a : acc) a = _mm_setzero_si128();
                for (; c < end; ++c) {
                    if (c + 12 < count) {
                        _mm_prefetch((const char*) (col + (size_t) cols[c + 12] * 96), _MM_HINT_T0);
                        _mm_prefetch((const char*) (col + (size_t) cols[c + 12] * 96 + 47), _MM_HINT_T0);
                    }
                    const uint8_t* w = col + (size_t) cols[c] * 96;
                    const __m128i p = _mm_mullo_epi16(mags, _mm_set1_epi16(y[i].qs[cols[c] % 256]));
                    const __m128i pl = _mm_and_si128(p, low), ph = _mm_srli_epi16(p, 8);
                    const __m128i tl = _mm_packus_epi16(pl, pl), th = _mm_packus_epi16(ph, ph);
                    const __m128i v = _mm_loadu_si128((const __m128i*) (w + at16)), u = _mm_loadl_epi64((const __m128i*) (w + at8));
                    const __m128i r0 = _mm_and_si128(v, m), r1 = _mm_and_si128(_mm_srli_epi16(v, 4), m);
                    const __m128i r2 = _mm_unpacklo_epi8(_mm_and_si128(u, m), _mm_and_si128(_mm_srli_epi16(u, 4), m));
                    const __m128i r3 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(r0, b3), 3),
                                                    _mm_or_si128(_mm_srli_epi16(_mm_and_si128(r1, b3), 2),
                                                                 _mm_srli_epi16(_mm_and_si128(r2, b3), 1)));
                    const auto put = [&](int g, __m128i r) {
                        const __m128i l = _mm_shuffle_epi8(tl, r), h = _mm_shuffle_epi8(th, r);
                        acc[2 * g] = _mm_add_epi16(acc[2 * g], _mm_unpacklo_epi8(l, h));
                        acc[2 * g + 1] = _mm_add_epi16(acc[2 * g + 1], _mm_unpackhi_epi8(l, h));
                    };
                    put(0, r0); put(1, r1); put(2, r2); put(3, r3);
                }
                flush(acc, sc + (size_t) s * 128, sum);
            }
        }
        const __m256 yd = _mm256_set1_ps(y[i].d);
        for (int g = 0; g < 8; ++g) {
            const __m256 v = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(sum[2 * g]), sum[2 * g + 1], 1));
            total[g] = _mm256_add_ps(total[g], _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(d + (size_t) i * 256 + (size_t) g * 8), yd), v));
        }
    }
    for (int g = 0; g < 8; ++g) _mm256_storeu_ps(out + (ptrdiff_t) g * 8, _mm256_mul_ps(total[g], _mm256_set1_ps(0.125f)));
}
}  // namespace strata::kernels::cpu::iq_pack

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/iq_pack_rows.inl - the written-out i-quant rows' dots (iq_pack.hpp), included by iq_pack_avx.cpp (16
// byte vectors) and iq_pack_avx2.cpp (32).
//
// W is the vector's bytes; weights i, i + W, i + 2W .. share byte i, so each shuffle gives W weights in the
// activations' own order.  No shift but one in 4 W weights (Ivy Bridge has one port for them).
#if defined(__AVX2__)
constexpr int W = 32;
using V = __m256i;
inline V load(const void* p) { return _mm256_loadu_si256((const V*) p); }
inline V table(__m128i t) { return _mm256_broadcastsi128_si256(t); }
inline V set1(int v) { return _mm256_set1_epi8((char) v); }
inline V both(V a, V b) { return _mm256_and_si256(a, b); }
inline V high(V a, V m) { return _mm256_and_si256(_mm256_srli_epi16(a, 4), m); }
inline V look(V t, V i) { return _mm256_shuffle_epi8(t, i); }
inline V sign(V a, V s) { return _mm256_sign_epi8(a, s); }
inline V mul(V u, V s) { return _mm256_maddubs_epi16(u, s); }
inline V scale(V a, V b) { return _mm256_madd_epi16(a, b); }
inline V add(V a, V b) { return _mm256_add_epi32(a, b); }
inline V add16(V a, V b) { return _mm256_add_epi16(a, b); }
inline V zero() { return _mm256_setzero_si256(); }
inline __m128i fold(V a) { return _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)); }
#else
constexpr int W = 16;
using V = __m128i;
inline V load(const void* p) { return _mm_loadu_si128((const V*) p); }
inline V table(__m128i t) { return t; }
inline V set1(int v) { return _mm_set1_epi8((char) v); }
inline V both(V a, V b) { return _mm_and_si128(a, b); }
inline V high(V a, V m) { return _mm_and_si128(_mm_srli_epi16(a, 4), m); }
inline V look(V t, V i) { return _mm_shuffle_epi8(t, i); }
inline V sign(V a, V s) { return _mm_sign_epi8(a, s); }
inline V mul(V u, V s) { return _mm_maddubs_epi16(u, s); }
inline V scale(V a, V b) { return _mm_madd_epi16(a, b); }
inline V add(V a, V b) { return _mm_add_epi32(a, b); }
inline V add16(V a, V b) { return _mm_add_epi16(a, b); }
inline V zero() { return _mm_setzero_si128(); }
inline __m128i fold(V a) { return a; }
#endif
inline int hsum(__m128i v) {
    v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
    return _mm_cvtsi128_si32(v) + _mm_extract_epi32(v, 1);
}

struct Tables {
    alignas(32) int16_t one[16][W / 2] = {};    // 2 k + 1 in every lane (a scale of 32 values)
    alignas(32) int16_t two[256][16] = {};      // a byte's two scales, each for 16 values
    constexpr Tables() {
        for (int i = 0; i < 16; ++i)
            for (int k = 0; k < W / 2; ++k) one[i][k] = (int16_t) (2 * i + 1);
        for (int i = 0; i < 256; ++i)
            for (int k = 0; k < 16; ++k) two[i][k] = (int16_t) (2 * (k < 8 ? i & 15 : i >> 4) + 1);
    }
};
constexpr Tables T;   // no initializer at run time: nothing of this file runs before the CPU check

inline __m128i nibbles(const uint8_t* p) {   // 4 bytes -> 8 small values in the low 8 bytes
    const __m128i m = _mm_set1_epi8(15), v = _mm_loadu_si32(p);
    return _mm_unpacklo_epi8(_mm_and_si128(v, m), _mm_and_si128(_mm_srli_epi16(v, 4), m));
}
// the sum over a block's eight 32-value parts of c[part] times the part's activations' sum
inline int part_sums(__m128i c8, const int16_t* bsums) {
    const __m128i c = _mm_unpacklo_epi8(c8, _mm_setzero_si128());
    const __m128i a = _mm_madd_epi16(_mm_unpacklo_epi16(c, c), _mm_loadu_si128((const __m128i*) bsums));
    const __m128i b = _mm_madd_epi16(_mm_unpackhi_epi16(c, c), _mm_loadu_si128((const __m128i*) (bsums + 8)));
    return hsum(_mm_add_epi32(a, b));
}

// ---- values in {-1, 0, 1}: two bits (+ 1), scales k | negative delta << 3
constexpr size_t kB1 = 64 + 4 + 4;
float dot1(int n, const void* row, const void* vy) {
    const int nb = n / 256;
    const uint8_t *w = (const uint8_t*) row, *sc = w + (size_t) nb * 64;
    const float* d = (const float*) (sc + (size_t) nb * 4);
    const block_q8_K* y = (const block_q8_K*) vy;
    const V m = set1(15);
    const V t0 = table(_mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3));
    const V t1 = table(_mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3));
    // (2 k + 1)(8 - delta), delta 1 or -1: the entries' + 1 off again, with ggml's IQ1S_DELTA of an eighth
    const __m128i co = _mm_setr_epi8(7, 21, 35, 49, 63, 77, 91, 105, 9, 27, 45, 63, 81, 99, 117, (char) 135);
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i, w += 64, sc += 4) {
        const int8_t* a = y[i].qs;
        const __m128i k8 = nibbles(sc);
        alignas(16) uint8_t k[16];
        _mm_store_si128((__m128i*) k, _mm_and_si128(k8, _mm_set1_epi8(7)));
        V acc = zero();
        for (int g = 0; g < 64 / W; ++g, a += 4 * W) {
            const V p = load(w + g * W), lo = both(p, m), hi = high(p, m);
            const V v0 = mul(look(t0, lo), load(a)), v1 = mul(look(t1, lo), load(a + W));
            const V v2 = mul(look(t0, hi), load(a + 2 * W)), v3 = mul(look(t1, hi), load(a + 3 * W));
#if defined(__AVX2__)
            acc = add(acc, add(add(scale(v0, load(T.one[k[4 * g]])), scale(v1, load(T.one[k[4 * g + 1]]))),
                               add(scale(v2, load(T.one[k[4 * g + 2]])), scale(v3, load(T.one[k[4 * g + 3]])))));
#else
            acc = add(acc, add(scale(add16(v0, v1), load(T.one[k[2 * g]])), scale(add16(v2, v3), load(T.one[k[2 * g + 1]]))));
#endif
        }
        sum += d[i] * y[i].d * (float) (8 * hsum(fold(acc)) - part_sums(_mm_shuffle_epi8(co, k8), y[i].bsums));
    }
    return 0.125f * sum;
}
// ---- magnitudes 8, 25, 43 (two bits) and signs (one): a scale for every 16 values
constexpr size_t kB2 = 64 + 32 + 8 + 4;
float dot2(int n, const void* row, const void* vy) {
    const int nb = n / 256;
    const uint8_t *w = (const uint8_t*) row, *sg = w + (size_t) nb * 64, *sc = sg + (size_t) nb * 32;
    const float* d = (const float*) (sc + (size_t) nb * 8);
    const block_q8_K* y = (const block_q8_K*) vy;
    const V m = set1(15);
    const V t0 = table(_mm_setr_epi8(8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0));
    const V t1 = table(_mm_setr_epi8(8, 8, 8, 8, 25, 25, 25, 25, 43, 43, 43, 43, 0, 0, 0, 0));
    const V s0 = table(_mm_setr_epi8(1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1));
    const V s1 = table(_mm_setr_epi8(1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1));
    const V s2 = table(_mm_setr_epi8(1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1));
    const V s3 = table(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i, w += 64, sg += 32, sc += 8) {
        const int8_t* a = y[i].qs;
        V acc = zero();
        for (int g = 0; g < 64 / W; ++g, a += 4 * W) {
            const V p = load(w + g * W), lo = both(p, m), hi = high(p, m), q = load(sg + (g / 2) * W), s = g & 1 ? high(q, m) : both(q, m);
            const V v0 = mul(look(t0, lo), sign(load(a), look(s0, s))), v1 = mul(look(t1, lo), sign(load(a + W), look(s1, s)));
            const V v2 = mul(look(t0, hi), sign(load(a + 2 * W), look(s2, s))), v3 = mul(look(t1, hi), sign(load(a + 3 * W), look(s3, s)));
#if defined(__AVX2__)
            const uint8_t* c = sc + 4 * g;
            acc = add(acc, add(add(scale(v0, load(T.two[c[0]])), scale(v1, load(T.two[c[1]]))),
                               add(scale(v2, load(T.two[c[2]])), scale(v3, load(T.two[c[3]])))));
#else
            const uint8_t c0 = sc[2 * g], c1 = sc[2 * g + 1];
            acc = add(acc, add(add(scale(v0, load(T.two[c0])), scale(v1, load(T.two[c0] + 8))),
                               add(scale(v2, load(T.two[c1])), scale(v3, load(T.two[c1] + 8)))));
#endif
        }
        sum += d[i] * y[i].d * (float) hsum(fold(acc));
    }
    return 0.125f * sum;
}
// ---- eight magnitudes and the sign: four bits, read as value + 62
constexpr size_t kB3 = 128 + 4 + 4;
float dot3(int n, const void* row, const void* vy) {
    const int nb = n / 256;
    const uint8_t *w = (const uint8_t*) row, *sc = w + (size_t) nb * 128;
    const float* d = (const float*) (sc + (size_t) nb * 4);
    const block_q8_K* y = (const block_q8_K*) vy;
    const V m = set1(15);
    const V t = table(_mm_setr_epi8(66, 74, 82, 90, 98, 106, 114, 124, 58, 50, 42, 34, 26, 18, 10, 0));
    const __m128i odd = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    float sum = 0.0f;
    for (int i = 0; i < nb; ++i, w += 128, sc += 4) {
        const int8_t* a = y[i].qs;
        const __m128i k8 = nibbles(sc);
        alignas(16) uint8_t k[16];
        _mm_store_si128((__m128i*) k, k8);
        V acc = zero();
        for (int g = 0; g < 128 / W; ++g, a += 2 * W) {
            const V p = load(w + g * W);
            const V v0 = mul(look(t, both(p, m)), load(a)), v1 = mul(look(t, high(p, m)), load(a + W));
#if defined(__AVX2__)
            acc = add(acc, add(scale(v0, load(T.one[k[2 * g]])), scale(v1, load(T.one[k[2 * g + 1]]))));
#else
            const V c = load(T.one[k[g]]);
            acc = add(acc, add(scale(v0, c), scale(v1, c)));
#endif
        }
        sum += d[i] * y[i].d * (float) (hsum(fold(acc)) - 62 * part_sums(_mm_shuffle_epi8(odd, k8), y[i].bsums));
    }
    return 0.25f * sum;
}

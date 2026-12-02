// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/platform/sha256.hpp"

#include <algorithm>
#include <cstring>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#define STRATA_SHA_NI_FN __attribute__((target("sha,sse4.1,ssse3")))
#endif

namespace strata::platform {

namespace {
constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

#if defined(__x86_64__)
/// The CPU's SHA instructions (CPUID 7.0:EBX bit 29) with SSSE3 and SSE4.1.
bool cpu_sha_ok() {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d) || (c & (1u << 9)) == 0 || (c & (1u << 19)) == 0) return false;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & (1u << 29)) != 0;
    }();
    return ok;
}

/// `n` blocks with the SHA instructions: the same digest as Sha256::block, several times faster.
STRATA_SHA_NI_FN void blocks_ni(uint32_t* h, const uint8_t* p, size_t n) {
    const __m128i swap = _mm_set_epi64x(0x0c0d0e0f08090a0bll, 0x0405060700010203ll);
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i*) h), 0xB1);          // CDAB
    __m128i s1 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i*) (h + 4)), 0x1B);   // EFGH
    __m128i s0 = _mm_alignr_epi8(t, s1, 8);                                            // ABEF
    s1 = _mm_blend_epi16(s1, t, 0xF0);                                                 // CDGH
    for (; n > 0; --n, p += 64) {
        const __m128i a0 = s0, a1 = s1;
        __m128i m[4];
        for (int i = 0; i < 4; ++i) m[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*) (p + 16 * i)), swap);
        for (int r = 0; r < 16; ++r) {
            __m128i w = m[r & 3];
            if (r >= 4) {   // w[i-16] + s0(w[i-15]) + w[i-7] + s1(w[i-2])
                w = _mm_sha256msg1_epu32(w, m[(r + 1) & 3]);
                w = _mm_add_epi32(w, _mm_alignr_epi8(m[(r + 3) & 3], m[(r + 2) & 3], 4));
                w = _mm_sha256msg2_epu32(w, m[(r + 3) & 3]);
                m[r & 3] = w;
            }
            const __m128i k = _mm_add_epi32(w, _mm_loadu_si128((const __m128i*) (K + 4 * r)));
            s1 = _mm_sha256rnds2_epu32(s1, s0, k);
            s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_shuffle_epi32(k, 0x0E));
        }
        s0 = _mm_add_epi32(s0, a0);
        s1 = _mm_add_epi32(s1, a1);
    }
    t = _mm_shuffle_epi32(s0, 0x1B);      // FEBA
    s1 = _mm_shuffle_epi32(s1, 0xB1);     // DCHG
    _mm_storeu_si128((__m128i*) h, _mm_blend_epi16(t, s1, 0xF0));         // DCBA
    _mm_storeu_si128((__m128i*) (h + 4), _mm_alignr_epi8(s1, t, 8));      // HGFE
}
#endif
}  // namespace

void Sha256::blocks(const uint8_t* p, size_t n) {
#if defined(__x86_64__)
    if (!scalar_ && cpu_sha_ok()) { blocks_ni(h_, p, n); return; }
#endif
    for (; n > 0; --n, p += 64) block(p);
}

void Sha256::block(const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i)
        w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
               (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
}

void Sha256::update(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*) data;
    size_t have = (size_t) (bytes_ % 64);
    bytes_ += n;
    if (have > 0) {
        const size_t take = std::min(n, 64 - have);
        std::memcpy(buf_ + have, p, take);
        p += take;
        n -= take;
        if (have + take < 64) return;
        blocks(buf_, 1);
    }
    blocks(p, n / 64);
    p += n / 64 * 64;
    n %= 64;
    if (n > 0) std::memcpy(buf_, p, n);
}

Sha256Digest Sha256::finish() {
    const uint64_t bits = bytes_ * 8;
    const uint8_t one = 0x80, zero = 0;
    update(&one, 1);
    while (bytes_ % 64 != 56) update(&zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = (uint8_t) (bits >> (56 - 8 * i));
    update(len, 8);
    Sha256Digest out;
    for (int i = 0; i < 32; ++i) out[(size_t) i] = (uint8_t) (h_[i / 4] >> (24 - 8 * (i % 4)));
    return out;
}

Sha256Digest sha256_scalar(const void* data, size_t n) {
    Sha256 h;
    h.scalar_ = true;
    h.update(data, n);
    return h.finish();
}

Sha256Digest sha256(const void* data, size_t n) {
    Sha256 h;
    h.update(data, n);
    return h.finish();
}

}  // namespace strata::platform

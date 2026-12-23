// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/iq_pack.cpp - see iq_pack.hpp.  Codebooks and source layouts: ggml-common.h (MIT, the ggml authors).
#include "strata/kernels/cpu/iq_pack.hpp"
#include "strata/kernels/cpu/canon_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cstring>

namespace strata::kernels::cpu {
namespace {
// a block of 256: the bit planes, the scales (four bits each) and the float scale
constexpr size_t kB1 = 64 + 4 + 4, kB2 = 64 + 32 + 8 + 4, kB3 = 128 + 4 + 4;
int kind(int t) {
    return t == GGML_TYPE_IQ1_S ? 1 : t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS ? 2 : t == GGML_TYPE_IQ3_XXS ? 3 : 0;
}
int mag2(int v) { return v == 8 ? 0 : v == 25 ? 1 : 2; }
size_t packed_row_bytes(int t, int n) {
    const size_t b = kind(t) == 1 ? kB1 : kind(t) == 2 ? kB2 : kB3;
    return ((size_t) (n / 256) * b + 31) / 32 * 32;
}
int vector_bytes() { return cpu_avx2_ok() ? 32 : 16; }   // the layout follows the vectors that read it
void pack_row(int t, int n, int W, const void* src, void* dst) {
    const int nb = n / 256, kd = kind(t);
    std::memset(dst, 0, packed_row_bytes(t, n));
    uint8_t* w = (uint8_t*) dst;
    const size_t plane = kd == 3 ? 128 : 64;
    uint8_t* sg = w + (size_t) nb * plane;
    uint8_t* sc = kd == 2 ? sg + (size_t) nb * 32 : sg;
    float* d = (float*) (sc + (size_t) nb * (kd == 2 ? 8 : 4));
    for (int i = 0; i < nb; ++i) {
        int8_t v[256];        // the codebook's value, its sign on it
        uint8_t s16[16] = {}; // a scale for every 16 values
        uint8_t neg[8] = {};
        for (int b = 0; b < 8; ++b)
            for (int o = 0; o < 4; ++o) {
                int8_t* out = v + b * 32 + o * 8;
                uint8_t g[8], signs = 0;
                if (t == GGML_TYPE_IQ1_S) {
                    const block_iq1_s& x = ((const block_iq1_s*) src)[i];
                    std::memcpy(g, &iq1s_grid[x.qs[4 * b + o] | ((x.qh[b] >> 3 * o) & 7) << 8], 8);
                    s16[2 * b] = s16[2 * b + 1] = (uint8_t) (x.qh[b] >> 12 & 7);
                    neg[b] = (uint8_t) (x.qh[b] >> 15);
                } else if (t == GGML_TYPE_IQ2_S) {
                    const block_iq2_s& x = ((const block_iq2_s*) src)[i];
                    std::memcpy(g, &iq2s_grid[x.qs[4 * b + o] | (x.qh[b] << (8 - 2 * o) & 0x300)], 8);
                    signs = x.qs[32 + 4 * b + o];
                    s16[2 * b + o / 2] = (uint8_t) (x.scales[b] >> (o / 2 * 4) & 15);
                } else if (t == GGML_TYPE_IQ2_XS) {
                    const block_iq2_xs& x = ((const block_iq2_xs*) src)[i];
                    const uint16_t q = x.qs[4 * b + o];
                    std::memcpy(g, &iq2xs_grid[q & 511], 8);
                    signs = ksigns_iq2xs[q >> 9];
                    s16[2 * b + o / 2] = (uint8_t) (x.scales[b] >> (o / 2 * 4) & 15);
                } else {
                    const uint8_t* q = t == GGML_TYPE_IQ2_XXS ? (const uint8_t*) ((const block_iq2_xxs*) src)[i].qs + 8 * b
                                                              : ((const block_iq3_xxs*) src)[i].qs + 8 * b;
                    uint32_t m;
                    if (t == GGML_TYPE_IQ2_XXS) {
                        std::memcpy(&m, q + 4, 4);
                        std::memcpy(g, &iq2xxs_grid[q[o]], 8);
                    } else {
                        std::memcpy(&m, ((const block_iq3_xxs*) src)[i].qs + 64 + 4 * b, 4);
                        std::memcpy(g, &iq3xxs_grid[q[2 * o]], 4);
                        std::memcpy(g + 4, &iq3xxs_grid[q[2 * o + 1]], 4);
                    }
                    signs = ksigns_iq2xs[m >> 7 * o & 127];
                    s16[2 * b] = s16[2 * b + 1] = (uint8_t) (m >> 28);
                }
                for (int j = 0; j < 8; ++j) out[j] = (int8_t) (signs >> j & 1 ? -(int8_t) g[j] : (int8_t) g[j]);
            }
        for (int j = 0; j < 256; ++j) {
            const int a = v[j] < 0 ? -v[j] : v[j];
            if (kd == 3) {
                const int c = (a == 62 ? 7 : (a - 4) / 8) | (v[j] < 0 ? 8 : 0);
                w[j / (2 * W) * W + j % W] |= (uint8_t) (c << (j / W % 2 * 4));
            } else {
                const int c = kd == 1 ? v[j] + 1 : mag2(a);
                w[j / (4 * W) * W + j % W] |= (uint8_t) (c << (j / W % 4 * 2));
                if (kd == 2 && v[j] < 0) sg[j / (8 * W) * W + j % W] |= (uint8_t) (1 << (j / W % 8));
            }
        }
        for (int b = 0; b < 8; ++b) {
            if (kd == 2) sc[b] = (uint8_t) (s16[2 * b] | s16[2 * b + 1] << 4);
            else sc[b / 2] |= (uint8_t) ((s16[2 * b] | neg[b] << 3) << (b % 2 * 4));
        }
        uint16_t h;
        std::memcpy(&h, (const uint8_t*) src + (size_t) i * ggml_type_size((ggml_type) t), 2);
        d[i] = ggml_fp16_to_fp32(h);
        w += plane;
        sg += 32;
        sc += kd == 2 ? 8 : 4;
    }
}

size_t sparse_tile_bytes(int n) { return (size_t) n * 96 + (size_t) (n / 32) * 128 + (size_t) (n / 256) * kSparseTile * 4; }
// kSparseTile IQ2_XXS rows to a tile (iq_sparse_avx.cpp)
void pack_tile(int n, const uint8_t* src, size_t srow, uint8_t* dst) {
    std::memset(dst, 0, sparse_tile_bytes(n));
    uint8_t* sc = dst + (size_t) n * 96;
    float* d = (float*) (sc + (size_t) (n / 32) * 128);
    for (int r = 0; r < kSparseTile; ++r) {
        const block_iq2_xxs* x = (const block_iq2_xxs*) (src + (size_t) r * srow);
        const int part = r / 64, q64 = r % 64, k = r % 16;
        // of a column's 96 bytes: this part's 16 bytes of nibbles, and its 8
        const size_t lo = (size_t) (part / 2 * 48 + part % 2 * 16 + k), hi = (size_t) (part / 2 * 48 + 32 + part % 2 * 8 + k / 2);
        for (int i = 0; i < n / 256; ++i) {
            d[i * kSparseTile + r] = ggml_fp16_to_fp32(x[i].d);
            for (int b = 0; b < 8; ++b) {
                const uint8_t* q = (const uint8_t*) x[i].qs + (size_t) b * 8;
                uint32_t m;
                std::memcpy(&m, q + 4, 4);
                // rows 0-15 of a part in the low nibbles of 16 bytes, 16-31 in the high ones, and so on
                sc[(size_t) (i * 8 + b) * 128 + (size_t) (part * 32 + q64 / 32 * 16 + k)] |= (uint8_t) ((m >> 28) << (q64 / 16 % 2 * 4));
                for (int o = 0; o < 4; ++o) {
                    uint8_t g[8];
                    std::memcpy(g, &iq2xxs_grid[q[o]], 8);
                    const uint8_t signs = ksigns_iq2xs[m >> 7 * o & 127];
                    for (int j = 0; j < 8; ++j) {
                        uint8_t* c = dst + (size_t) (i * 256 + b * 32 + o * 8 + j) * 96;
                        const int v = mag2(g[j]) | (signs >> j & 1) << 2;
                        if (q64 < 32) c[lo] |= (uint8_t) (v << (q64 / 16 * 4));
                        else if (q64 < 48) c[hi] |= (uint8_t) (v << (k % 2 * 4));
                        else {
                            c[lo] |= (uint8_t) ((v & 1) << 3 | (v >> 1 & 1) << 7);
                            c[hi] |= (uint8_t) ((v >> 2) << (k % 2 * 4 + 3));
                        }
                    }
                }
            }
        }
    }
}
}  // namespace

bool iq_pack_fmt(const NativeFmt& f, NativeFmt& p) {
    if (!cpu_avx_ok() || f.r1q2 || f.tail_off != 0 || f.had_block != 0 || f.gu_colscale != nullptr ||
        native_mixed_gu(f) || canon_layer(f) || f.n_embd % 256 != 0)
        return false;
    p = f;
    p.gu_packed = kind(f.gu_type) != 0;
    p.d_packed = kind(f.d_type) != 0 && f.n_ff % 256 == 0;
    if (f.no_gate && f.d_type == GGML_TYPE_IQ2_XXS && p.d_packed && f.n_embd % kSparseTile == 0) {
        p.gu_packed = p.d_packed = false;   // the up rows gain too little for their bytes
        p.d_sparse = true;
        p.d_row = sparse_tile_bytes((int) f.n_ff) / kSparseTile;
    }
    if (!p.gu_packed && !p.d_packed && !p.d_sparse) return false;
    if (p.gu_packed) p.gu_row = p.up_row = packed_row_bytes(f.gu_type, (int) f.n_embd);
    if (p.d_packed) p.d_row = packed_row_bytes(f.d_type, (int) f.n_ff);
    const auto whole = [](size_t b) { return (b + 31) / 32 * 32; };   // each part, and the next expert, aligned
    p.up_off = f.no_gate ? 0 : whole(p.gu_row * (size_t) f.n_ff);   // (ungated: the up rows first)
    p.down_off = whole(p.up_off + p.gu_row * (size_t) f.n_ff);
    p.bytes = whole(p.down_off + p.d_row * (size_t) f.n_embd);
    return true;
}

void iq_pack_expert(const NativeFmt& f, const NativeFmt& p, const uint8_t* src, uint8_t* dst) {
    const int W = vector_bytes();
    const auto part = [W](bool packed, int type, int64_t n, int64_t rows, const uint8_t* s, size_t srow, uint8_t* d,
                          size_t drow) {
        if (!packed) { std::memcpy(d, s, srow * (size_t) rows); return; }
        for (int64_t r = 0; r < rows; ++r) pack_row(type, (int) n, W, s + (size_t) r * srow, d + (size_t) r * drow);
    };
    if (!f.no_gate) part(p.gu_packed, f.gu_type, f.n_embd, f.n_ff, src, f.gu_row, dst, p.gu_row);
    part(p.gu_packed, f.gu_type, f.n_embd, f.n_ff, src + f.up_off, f.gu_row, dst + p.up_off, p.gu_row);
    if (p.d_sparse) {
        for (int64_t r = 0; r < f.n_embd; r += kSparseTile)
            pack_tile((int) f.n_ff, src + f.down_off + (size_t) r * f.d_row, f.d_row, dst + p.down_off + (size_t) r * p.d_row);
        return;
    }
    part(p.d_packed, f.d_type, f.n_ff, f.n_embd, src + f.down_off, f.d_row, dst + p.down_off, p.d_row);
}

void iq_pack_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    (cpu_avx2_ok() ? iq_pack::rows_avx2 : iq_pack::rows_avx)(kind(type), w, row_bytes, n, act, nt, out, r0, r1);
}

int sparse_unit() noexcept { return cpu_avx2_ok() ? 128 : 64; }

void iq_pack_down_sparse(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                         int r0, int r1) {
    thread_local uint16_t cols[kNativeMaxFF], ends[kNativeMaxFF / 32];
    const bool wide = cpu_avx2_ok();
    for (int t = 0; t < nt; ++t) {
        const int count = iq_pack::active_columns(hq[t], n, cols, ends);
        for (int r = r0 / 64 * 64; r < r1;) {
            const uint8_t* tile = w + (size_t) (r / kSparseTile * kSparseTile) * row_bytes;
            const int part = r % kSparseTile / 64;
            if (wide && part % 2 == 0 && r >= r0 && r + 128 <= r1) {
                iq_pack::sparse_128_avx2(tile, part / 2, n, hq[t], cols, ends, count, out[t] + r);
                r += 128;
                continue;
            }
            float some[64];   // a range that ends inside these rows
            const bool whole = r >= r0 && r + 64 <= r1;
            iq_pack::sparse_64_avx(tile, part, n, hq[t], cols, ends, count, whole ? out[t] + r : some);
            for (int q = std::max(r, r0); !whole && q < std::min(r + 64, r1); ++q) out[t][q] = some[q - r];
            r += 64;
        }
    }
}
}  // namespace strata::kernels::cpu

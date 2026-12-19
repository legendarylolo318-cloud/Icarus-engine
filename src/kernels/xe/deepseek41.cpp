// SPDX-FileCopyrightText: 2026 Peasant Smith and the Project Maya contributors
// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/deepseek41.cpp - see include/strata/kernels/deepseek41.hpp.
//
// After Project Maya's reference (tools/ds4/ref.py, src/ds4/ds4_kernels.cu at v1.1.17; MIT License, Copyright (c) 2026
// Peasant Smith and the Project Maya contributors).
#include "strata/kernels/deepseek41.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_deepseek41
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/kernels/rows_cols.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int L = kDeepseek41Width, RD = kDeepseek41Rope;
constexpr int HC = 4;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event, const char* what) {
    if (!stream) core::Runtime::get().wait(event, what);
}

/// 2^ceil(log2 x) of a positive normal x
inline float pow2_ceil(float x) {
    const uint32_t b = sycl::bit_cast<uint32_t>(x);
    const uint32_t e = (b >> 23) + ((b & 0x7fffffu) != 0 ? 1u : 0u);
    return sycl::bit_cast<float>(e << 23);
}
/// The nearest E4M3 value (ties to even) of |v| <= 448
inline float e4m3(float v) {
    const float a = sycl::fabs(v);
    // the spacing: 2^-9 below 2^-6, an eighth of the binade above
    const float binade = a < 0.015625f ? 0.015625f : sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(a) & 0x7f800000u);
    return sycl::copysign(sycl::rint(a * 8.0f / binade) * (binade * 0.125f), v);
}
/// The nearest of 0, .5, 1, 1.5, 2, 3, 4, 6 (ties to even) of |v| <= 6
inline float e2m1(float v) {
    const float a = sycl::fabs(v), step = a < 2.0f ? 0.5f : a < 4.0f ? 1.0f : 2.0f;
    return sycl::copysign(sycl::rint(a / step) * step, v);
}

inline void round_group(float* r, int n, Deepseek41Round how) {
    float a = 0.0f;
    for (int i = 0; i < n; ++i) a = sycl::fmax(a, sycl::fabs(r[i]));
    if (how == Deepseek41Round::Float8) {
        const float s = pow2_ceil(sycl::fmax(a, 1e-4f) * (1.0f / 448.0f));
        for (int i = 0; i < n; ++i) r[i] = e4m3(sycl::clamp(r[i] / s, -448.0f, 448.0f)) * s;
        return;
    }
    const float s = how == Deepseek41Round::Float4Scaled ? e4m3(sycl::fmax(a, 6.0f * 0.001953125f) / 6.0f)
                                                         : pow2_ceil(sycl::fmax(a, 7.1e-38f) * (1.0f / 6.0f));
    for (int i = 0; i < n; ++i) r[i] = e2m1(sycl::clamp(r[i] / s, -6.0f, 6.0f)) * s;
}

}  // namespace

void deepseek41_steps(const int32_t* steps_in, int64_t n_tokens, int ratio, int top_k, int window, int32_t* select,
                      int32_t* attend, void* stream) {
    if (n_tokens <= 0) return;
    if (ratio < 0 || top_k <= 0 || window <= 0) throw core::DeviceError("deepseek41_steps: ratio, top_k or window");
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n_tokens), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0];
        const int32_t pos = steps_in[t * kStepCount + kStepPos];
        const int32_t n = pos >= 0 && ratio > 0 ? (pos + 1) / ratio : 0;
        const int32_t chosen = sycl::min(n, (int32_t) top_k), near = pos >= 0 ? sycl::min(pos + 1, (int32_t) window) : 0;
        int32_t *s = select + t * kStepCount, *a = attend + t * kStepCount;
        s[kStepPos] = a[kStepPos] = pos;
        s[kStepNBid] = s[kStepNKv] = a[kStepNBid] = n;
        s[kStepWidth] = chosen;
        a[kStepNKv] = near;
        a[kStepWidth] = near + chosen;
    });
    sync_if_needed(stream, event, "deepseek41_steps");
}

void deepseek41_rotate_round(float* x, const int32_t* steps, int64_t n_tokens, int64_t per_token, int64_t width,
                             const float* freqs, bool inverse, int ratio, Deepseek41Round round, void* stream) {
    constexpr int G = 32;   // a work-item a group of 32 values: the pairs and the roundings' groups lie inside one
    if (n_tokens <= 0 || per_token <= 0) return;
    if (width < RD || width % G != 0) throw core::DeviceError("deepseek41_rotate_round: width " + std::to_string(width));
    const int64_t groups = width / G, turned = (width - RD) / G;
    const auto event = for_rows_cols(queue_for(stream), n_tokens, per_token * groups, [=](int64_t t, int64_t c) {
        const int32_t p = steps[t * kStepCount + kStepPos];
        if (p < 0 || (ratio > 0 && (p + 1) % ratio != 0)) return;
        const int64_t g = c % groups;
        float* v = x + (t * per_token * groups + c) * G;
        float r[G];
        for (int i = 0; i < G; ++i) r[i] = v[i];
        if (freqs != nullptr && g >= turned) {
            const float at = (float) (ratio > 0 ? ((p + 1) / ratio - 1) * ratio : p);
            for (int i = 0; i < G; i += 2) {
                const float ang = at * freqs[(g - turned) * (G / 2) + i / 2];
                const float cs = sycl::cos(ang), sn = inverse ? -sycl::sin(ang) : sycl::sin(ang);
                const float re = r[i], im = r[i + 1];
                r[i] = re * cs - im * sn;
                r[i + 1] = re * sn + im * cs;
            }
        }
        if (round == Deepseek41Round::Float4Scaled) {
            round_group(r, G / 2, round);
            round_group(r + G / 2, G / 2, round);
        } else if (round != Deepseek41Round::None) {
            round_group(r, G, round);
        }
        for (int i = 0; i < G; ++i) v[i] = r[i];
    });
    sync_if_needed(stream, event, "deepseek41_rotate_round");
}

void deepseek41_compress(const float* kv, const float* gate, const int32_t* steps, int64_t n_tokens, float* raw,
                         int64_t ring, float* latent, void* stream) {
    if (n_tokens <= 0) return;
    if (ring < n_tokens + 1) throw core::DeviceError("deepseek41_compress: a ring of " + std::to_string(ring) + " rows");
    auto kept = for_rows_cols(queue_for(stream), n_tokens, L, [=](int64_t t, int64_t i) {
        const int32_t p = steps[t * kStepCount + kStepPos];
        if (p < 0) return;
        float* row = raw + (p % ring) * 2 * L;
        row[i] = kv[t * L + i];
        row[L + i] = gate[t * L + i];
    });
    sync_if_needed(stream, kept, "deepseek41_compress");
    const auto event = for_rows_cols(queue_for(stream), n_tokens, L, [=](int64_t t, int64_t i) {
        const int32_t p = steps[t * kStepCount + kStepPos];
        if (p < 0 || p % 2 == 0) {
            latent[t * L + i] = kv[t * L + i];
            return;
        }
        const float *a = raw + ((p - 1) % ring) * 2 * L, *b = raw + (p % ring) * 2 * L;
        const float mx = sycl::fmax(a[L + i], b[L + i]);
        const float ea = sycl::exp(a[L + i] - mx), eb = sycl::exp(b[L + i] - mx), den = ea + eb;
        latent[t * L + i] = a[i] * (ea / den) + b[i] * (eb / den);
    });
    sync_if_needed(stream, event, "deepseek41_compress");
}

namespace {
template <class T>
void store(const float* x, const int32_t* steps, int64_t n_tokens, int64_t width, int ratio, int64_t ring, T* out,
           void* stream) {
    if (n_tokens <= 0 || width <= 0) return;
    if (ratio == 0 && ring < n_tokens) throw core::DeviceError("deepseek41_store: a ring of " + std::to_string(ring));
    const auto event = for_rows_cols(queue_for(stream), n_tokens, width, [=](int64_t t, int64_t i) {
        const int32_t p = steps[t * kStepCount + kStepPos];
        if (p < 0 || (ratio > 0 && (p + 1) % ratio != 0)) return;
        const int64_t row = ratio > 0 ? (p + 1) / ratio - 1 : p % ring;
        if constexpr (std::is_same_v<T, uint16_t>) out[row * width + i] = f16_from_f32(x[t * width + i]);
        else out[row * width + i] = x[t * width + i];
    });
    sync_if_needed(stream, event, "deepseek41_store");
}
}  // namespace

void deepseek41_store(const float* x, const int32_t* steps, int64_t n_tokens, int64_t width, int ratio, int64_t ring,
                      uint16_t* out, void* stream) {
    store(x, steps, n_tokens, width, ratio, ring, out, stream);
}
void deepseek41_store(const float* x, const int32_t* steps, int64_t n_tokens, int64_t width, int ratio, int64_t ring,
                      float* out, void* stream) {
    store(x, steps, n_tokens, width, ratio, ring, out, stream);
}

void deepseek41_topk(const float* scores, int64_t stride, const int32_t* select, int64_t n_tokens, int32_t* ids,
                     int64_t cap, void* stream) {
    constexpr int WG = 256;
    if (n_tokens <= 0) return;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int32_t n = select[t * kStepCount + kStepNBid];
            const int32_t k = sycl::min<int32_t>(select[t * kStepCount + kStepWidth], (int32_t) cap);
            const float* s = scores + t * stride;
            int32_t* out = ids + t * cap;
            if (k <= 0) return;   // uniform over the work-group
            if (k >= n) {
                for (int32_t i = lid; i < n; i += WG) out[i] = i;
                return;
            }
            // larger scores have larger keys; +0 and -0 are the same score
            auto key = [](float v) {
                const uint32_t b = sycl::bit_cast<uint32_t>(v + 0.0f);
                return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
            };
            // the k-th largest key, a byte a pass from the top
            uint32_t prefix = 0, mask = 0;
            uint32_t left = (uint32_t) k;   // how many of the keys under the prefix are wanted
            for (int shift = 24; shift >= 0; shift -= 8) {
                if (lid < 256) hist[lid] = 0;
                sycl::group_barrier(grp);
                for (int32_t i = lid; i < n; i += WG) {
                    const uint32_t u = key(s[i]);
                    if ((u & mask) == prefix)
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(hist[(u >> shift) & 255u])
                            .fetch_add(1u);
                }
                sycl::group_barrier(grp);
                uint32_t above = 0;   // every work-item walks the histogram alike
                int d = 255;
                for (; d > 0 && above + hist[d] < left; --d) above += hist[d];
                left -= above;
                prefix |= (uint32_t) d << shift;
                mask |= 255u << shift;
                sycl::group_barrier(grp);
            }
            // in index order: every key above it, and of those equal to it the first `left`
            uint32_t at = 0, equal = 0;
            for (int32_t i0 = 0; i0 < n; i0 += WG) {
                const int32_t i = i0 + lid;
                const uint32_t u = i < n ? key(s[i]) : 0u;
                const uint32_t eq = i < n && u == prefix ? 1u : 0u;
                const uint32_t eq_before = equal + sycl::exclusive_scan_over_group(grp, eq, sycl::plus<uint32_t>());
                const uint32_t take = (i < n && u > prefix) || (eq != 0 && eq_before < left) ? 1u : 0u;
                const uint32_t slot = at + sycl::exclusive_scan_over_group(grp, take, sycl::plus<uint32_t>());
                if (take != 0) out[slot] = i;
                equal += sycl::reduce_over_group(grp, eq, sycl::plus<uint32_t>());
                at += sycl::reduce_over_group(grp, take, sycl::plus<uint32_t>());
            }
        });
    });
    sync_if_needed(stream, event, "deepseek41_topk");
}

void deepseek41_gather(const uint16_t* window, int64_t ring, const uint16_t* compressed, const int32_t* ids, int64_t cap,
                       const int32_t* attend, int64_t n_tokens, int64_t stride, uint16_t* out, void* stream) {
    if (n_tokens <= 0) return;
    const auto event = for_rows_cols(queue_for(stream), n_tokens * stride, L / 8, [=](int64_t row, int64_t q) {
        const int64_t t = row / stride, j = row % stride;
        const int32_t* a = attend + t * kStepCount;
        if (j >= a[kStepWidth]) return;
        const int64_t near = a[kStepNKv];
        const uint16_t* from = j < near ? window + ((a[kStepPos] - near + 1 + j) % ring) * L
                                        : compressed + (int64_t) ids[t * cap + (j - near)] * L;
        reinterpret_cast<sycl::uint4*>(out + row * L)[q] = reinterpret_cast<const sycl::uint4*>(from)[q];
    });
    sync_if_needed(stream, event, "deepseek41_gather");
}

void deepseek41_engram_gate(float* h, const float* kv, const float* w, float eps, int64_t n_embd, int64_t n_tokens,
                            void* stream) {
    constexpr int WG = 256;
    if (n_tokens <= 0) return;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (n_tokens * HC) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t ts = (int64_t) it.get_group(0), t = ts / HC, s = ts % HC;
            const int lid = (int) it.get_local_id(0);
            float* hs = h + ts * N;
            const float *key = kv + (t * (HC + 1) + s) * N, *value = kv + (t * (HC + 1) + HC) * N, *ws = w + s * N;
            float hh = 0.0f, kk = 0.0f, hk = 0.0f;
            for (int64_t i = lid; i < N; i += WG) {
                hh += hs[i] * hs[i];
                kk += key[i] * key[i];
                hk += hs[i] * ws[i] * key[i];
            }
            hh = sycl::reduce_over_group(it.get_group(), hh, sycl::plus<float>());
            kk = sycl::reduce_over_group(it.get_group(), kk, sycl::plus<float>());
            hk = sycl::reduce_over_group(it.get_group(), hk, sycl::plus<float>());
            const float n = (float) N;
            const float d = hk * sycl::rsqrt(hh / n + eps) * sycl::rsqrt(kk / n + eps) * sycl::rsqrt(n);
            const float gate = 1.0f / (1.0f + sycl::exp(-sycl::copysign(sycl::sqrt(sycl::fmax(sycl::fabs(d), 1e-6f)), d)));
            for (int64_t i = lid; i < N; i += WG) hs[i] += gate * value[i];
        });
    sync_if_needed(stream, event, "deepseek41_engram_gate");
}

void deepseek41_pre_init(float* pre, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n_tokens * HC),
                                                      [=](sycl::id<1> i) { pre[i] = i[0] % HC == 0 ? 1.0f : 0.0f; });
    sync_if_needed(stream, event, "deepseek41_pre_init");
}

void deepseek41_hc_read(const float* h, const float* pre, float* y, int64_t n_embd, int64_t n_tokens, void* stream) {
    const auto event = for_rows_cols(queue_for(stream), n_tokens, n_embd, [=](int64_t t, int64_t n) {
        float v = 0.0f;
        for (int s = 0; s < HC; ++s) v += pre[t * HC + s] * h[(t * HC + s) * n_embd + n];
        y[t * n_embd + n] = v;
    });
    sync_if_needed(stream, event, "deepseek41_hc_read");
}

}  // namespace strata::kernels

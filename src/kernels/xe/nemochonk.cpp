// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/nemochonk.cpp - see include/strata/kernels/nemochonk.hpp.
//
// Transcribed from llama.cpp PR #35028 (src/models/nemochonk.cpp) and qsa_select.cpp's radix top-k; MIT License,
// Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE.
#include "strata/kernels/nemochonk.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_nemochonk
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::kernels {
namespace {

constexpr int kHC = 3;
constexpr int kWarp = 32;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event, const char* what) {
    if (!stream) core::Runtime::get().wait(event, what);
}

inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

using local_atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;

}  // namespace

void nemochonk_hc_init(const float* x, float* hs, int64_t n_embd, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(
        sycl::range<1>((size_t) (n_tokens * kHC * N)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], t = i / (kHC * N), n = i % N;
            hs[i] = x[t * N + n];
        });
    sync_if_needed(stream, event, "nemochonk_hc_init");
}

void nemochonk_hc_read_rms(const float* hs, const float* read_w, const float* rms_w, float* out, int64_t n_embd,
                           int64_t n_tokens, float rms_eps, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    constexpr int WG = 256;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
            // step pointers by N (IGC GEP rule)
            const float* s0 = hs + t * kHC * N;
            const float* s1 = s0 + N;
            const float* s2 = s1 + N;
            float* dst = out + t * N;
            float ss = 0.0f;
            for (int64_t n = lid; n < N; n += WG) {
                const float v = (s0[n] * w0 + s1[n] * w1) + s2[n] * w2;
                dst[n] = v;
                ss += v * v;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) N + rms_eps);
            for (int64_t n = lid; n < N; n += WG) dst[n] = dst[n] * inv * rms_w[n];
        });
    sync_if_needed(stream, event, "nemochonk_hc_read_rms");
}

void nemochonk_hc_write(float* hs, const float* mix_w, const float* write_w, const float* update, int64_t n_embd,
                        int64_t n_tokens, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(
        sycl::range<1>((size_t) (n_tokens * N)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], t = i / N, n = i % N;
            // step pointers by N (IGC GEP rule)
            float* p0 = hs + t * kHC * N + n;
            float* p1 = p0 + N;
            float* p2 = p1 + N;
            const float r0 = *p0, r1 = *p1, r2 = *p2;
            const float u = update[i];
            const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
            *p0 = (mix_w[0] * r0 + mix_w[1] * r1 + mix_w[2] * r2) + w0 * u;
            *p1 = (mix_w[3] * r0 + mix_w[4] * r1 + mix_w[5] * r2) + w1 * u;
            *p2 = (mix_w[6] * r0 + mix_w[7] * r1 + mix_w[8] * r2) + w2 * u;
        });
    sync_if_needed(stream, event, "nemochonk_hc_write");
}

void nemochonk_gdp_gate(const float* alpha, const float* dt_bias, const float* ssm_a, float decay_min, float* g,
                        int64_t n_heads, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    const int64_t H = n_heads;
    const auto event = queue_for(stream).parallel_for(
        sycl::range<1>((size_t) (n_tokens * H)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], h = i % H;
            const float x = alpha[i] + dt_bias[h];
            const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
            float val = sp * ssm_a[h];
            if (decay_min < 0.0f) val = sycl::fmin(0.0f, sycl::fmax(decay_min, val));
            g[i] = val;
        });
    sync_if_needed(stream, event, "nemochonk_gdp_gate");
}

void nemochonk_gdp_prep(float* q, float* k, const float* alpha, const float* dt_bias, const float* ssm_a,
                        float decay_min, float* g, float* beta, int64_t n_heads, int64_t n_updates, float l2_eps,
                        int64_t n_tokens, void* stream) {
    constexpr int S = 128;
    if (n_tokens <= 0 || n_heads <= 0 || n_updates <= 0) return;
    const int64_t H = n_heads, q_groups = n_tokens * H, total_groups = q_groups * (1 + n_updates);
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) total_groups * S, S), [=](sycl::nd_item<1> it) {
            const int64_t grp = (int64_t) it.get_group(0);
            const int i = (int) it.get_local_id(0);
            if (grp < q_groups) {
                float* v = q + grp * S;
                const float xi = v[i];
                const float sum = sycl::reduce_over_group(it.get_group(), xi * xi, sycl::plus<float>());
                v[i] = xi * (1.0f / sycl::fmax(sycl::sqrt(sum), l2_eps));
                if (i == 0) {
                    const int64_t h = grp % H;
                    const float x = alpha[grp] + dt_bias[h];
                    const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
                    float val = sp * ssm_a[h];
                    if (decay_min < 0.0f) val = sycl::fmin(0.0f, sycl::fmax(decay_min, val));
                    g[grp] = val;
                }
            } else {
                const int64_t kg = grp - q_groups;
                float* v = k + kg * S;
                const float xi = v[i];
                const float sum = sycl::reduce_over_group(it.get_group(), xi * xi, sycl::plus<float>());
                v[i] = xi * (1.0f / sycl::fmax(sycl::sqrt(sum), l2_eps));
                if (i == 0) beta[kg] = 1.0f / (1.0f + sycl::exp(-beta[kg]));
            }
        });
    sync_if_needed(stream, event, "nemochonk_gdp_prep");
}

void nemochonk_gdp_scan(float* state, const float* q, const float* k, const float* v, const float* g,
                        const float* beta, float* out, int64_t n_heads, int64_t v_dim, int64_t n_updates,
                        int64_t n_tokens, void* stream, float* const* snaps, int n_snaps) {
    constexpr int D = 128;
    constexpr int COLS = 4;
    if (n_heads <= 0 || n_heads > 65535 || v_dim <= 0 || v_dim % COLS != 0 || n_updates <= 0)
        throw core::DeviceError("nemochonk_gdp_scan: invalid dimensions");
    if (n_snaps < 0 || n_snaps > kGlm5MaxSnaps) throw core::DeviceError("nemochonk_gdp_scan: too many snapshots");
    if (n_tokens <= 0) return;
    const int NS = (int) std::min<int64_t>(n_snaps, n_tokens);
    const int H = (int) n_heads, V = (int) v_dim, R = (int) n_updates;
    const int64_t T = n_tokens;
    const float scale = 1.0f / sycl::sqrt((float) D);
    const auto launch = [&]<int CAP>() {
        struct Snaps { float* p[CAP]; } sn{};
        for (int i = 0; i < n_snaps; ++i) sn.p[i] = snaps[i];
        return queue_for(stream).parallel_for(
            sycl::nd_range<2>({(size_t) H, (size_t) V * kWarp}, {1, (size_t) COLS * kWarp}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int head = (int) it.get_group(0);
                const int lane = (int) sg.get_local_linear_id();
                const int col = (int) it.get_group(1) * COLS + (int) sg.get_group_linear_id();
                float s[4];
                for (int r = 0; r < 4; ++r) s[r] = state[((size_t) (r * kWarp + lane) * H + head) * V + col];
                for (int64_t t = 0; t < T; ++t) {
                    const float dec = sycl::exp(g[t * H + head]);
                    for (int r = 0; r < 4; ++r) s[r] *= dec;
                    for (int u = 0; u < R; ++u) {
                        const int64_t step = t * R + u;
                        const float* kt = k + (step * H + head) * D;
                        float kr[4];
                        float kv = 0.0f;
                        for (int r = 0; r < 4; ++r) {
                            kr[r] = kt[r * kWarp + lane];
                            kv += s[r] * kr[r];
                        }
                        kv = sycl::reduce_over_group(sg, kv, sycl::plus<float>());
                        const float delta = (v[(step * H + head) * V + col] - kv) * beta[step * H + head];
                        for (int r = 0; r < 4; ++r) s[r] += kr[r] * delta;
                    }
                    const float* qt = q + (t * H + head) * D;
                    float o = 0.0f;
                    for (int r = 0; r < 4; ++r) o += s[r] * qt[r * kWarp + lane];
                    o = sycl::reduce_over_group(sg, o, sycl::plus<float>());
                    if (lane == 0) out[(t * H + head) * V + col] = o * scale;
                    if (t < NS)
                        for (int r = 0; r < 4; ++r)
                            sn.p[t][((size_t) (r * kWarp + lane) * H + head) * V + col] = s[r];
                }
                for (int r = 0; r < 4; ++r) state[((size_t) (r * kWarp + lane) * H + head) * V + col] = s[r];
            });
    };
    const auto event = n_snaps <= kVerifyNarrowT ? launch.template operator()<kVerifyNarrowT>()
                                                 : launch.template operator()<kGlm5MaxSnaps>();
    sync_if_needed(stream, event, "nemochonk_gdp_scan");
}

void nemochonk_gdp_out(const float* o, const float* gate, const float* ssm_norm, float rms_eps, float* y,
                       int64_t n_heads, int64_t v_dim, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0 || v_dim <= 0) return;
    constexpr int WG = 64;
    const int64_t H = n_heads, V = v_dim;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (n_tokens * H) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t gh = (int64_t) it.get_group(0);
            const int64_t h = gh % H;
            const int64_t base = gh * V;
            const int lid = (int) it.get_local_id(0);
            float ss = 0.0f;
            for (int64_t j = lid; j < V; j += WG) {
                const float gv = gate[base + j];
                const float z = o[base + j] * (gv / (1.0f + sycl::exp(-gv)));
                y[base + j] = z;
                ss += z * z;
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) V + rms_eps);
            const float* w = ssm_norm + h * V;
            for (int64_t j = lid; j < V; j += WG) y[base + j] = y[base + j] * inv * w[j];
        });
    sync_if_needed(stream, event, "nemochonk_gdp_out");
}

void nemochonk_layer_norm(const float* x, const float* w, const float* b, float eps, float* y, int64_t n_embd,
                          int64_t n_tokens, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0) return;
    constexpr int WG = 256;
    const int64_t N = n_embd;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xt = x + t * N;
            float* yt = y + t * N;
            float sum = 0.0f;
            for (int64_t i = lid; i < N; i += WG) sum += xt[i];
            const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / (float) N;
            float var = 0.0f;
            for (int64_t i = lid; i < N; i += WG) {
                const float d = xt[i] - mean;
                var += d * d;
            }
            const float inv = 1.0f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), var, sycl::plus<float>()) / (float) N + eps);
            for (int64_t i = lid; i < N; i += WG) yt[i] = (xt[i] - mean) * inv * w[i] + b[i];
        });
    sync_if_needed(stream, event, "nemochonk_layer_norm");
}

void nemochonk_idx_append(const float* k_raw, const float* ln_w, const float* ln_b, float ln_eps,
                          const int32_t* steps, int64_t n_tokens, uint16_t* k_cache, void* stream) {
    constexpr int D = 128;
    if (n_tokens <= 0) return;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * D, D), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int c = (int) it.get_local_id(0);
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0) return;
            const float v = k_raw[t * D + c];
            const float mean = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) * (1.0f / (float) D);
            const float d = v - mean;
            const float var = sycl::reduce_over_group(it.get_group(), d * d, sycl::plus<float>()) * (1.0f / (float) D);
            const float kn = d * (1.0f / sycl::sqrt(var + ln_eps)) * ln_w[c] + ln_b[c];
            k_cache[(int64_t) pos * D + c] = sycl::bit_cast<uint16_t>(sycl::half(kn));
        });
    sync_if_needed(stream, event, "nemochonk_idx_append");
}

void nemochonk_kv_store(const float* k, const float* v, const int32_t* steps, int64_t n_tokens, int64_t head_dim,
                        uint16_t* k_cache, uint16_t* v_cache, void* stream) {
    if (n_tokens <= 0 || head_dim <= 0) return;
    const int64_t D = head_dim;
    const auto event = queue_for(stream).parallel_for(
        sycl::range<1>((size_t) (n_tokens * D)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], t = i / D, d = i % D;
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0) return;
            k_cache[(int64_t) pos * D + d] = sycl::bit_cast<uint16_t>(sycl::half(k[i]));
            v_cache[(int64_t) pos * D + d] = sycl::bit_cast<uint16_t>(sycl::half(v[i]));
        });
    sync_if_needed(stream, event, "nemochonk_kv_store");
}

void nemochonk_idx_scores(const uint16_t* k_cache, const float* q, const float* w, int n_heads, const int32_t* steps,
                          int64_t n_tokens, int64_t stride, int64_t limit_cells, int top_k, float* scores,
                          void* stream) {
    constexpr int D = 128;
    constexpr int WPB = 4;
    if (n_tokens <= 0 || limit_cells <= 0) return;
    if (n_heads <= 0 || n_heads > 16) throw core::DeviceError("nemochonk_idx_scores: unsupported head count");
    const int64_t max_warps = n_tokens <= 8 ? 256 : 64;
    const int64_t cell_groups = std::min<int64_t>((limit_cells + WPB - 1) / WPB, max_warps / WPB);
    const int64_t total_warps = cell_groups * WPB;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<2>({(size_t) n_tokens, (size_t) total_warps * kWarp}, {1, (size_t) WPB * kWarp}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int64_t t = (int64_t) it.get_group(0);
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0 || pos + 1 <= top_k) return;
            const int64_t end_c = (int64_t) pos + 1 < limit_cells ? (int64_t) pos + 1 : limit_cells;
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t wid = (int64_t) it.get_group(1) * WPB + (int64_t) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const float* qt = q + t * (int64_t) n_heads * D;
            const float* wt = w + t * (int64_t) n_heads;
            if (n_heads == 4) {
                float qr[4][4], wr[4];
                for (int h = 0; h < 4; ++h) {
                    const float* qh = qt + (int64_t) h * D;
                    for (int r = 0; r < 4; ++r) qr[h][r] = qh[r * kWarp + lane];
                    wr[h] = wt[h];
                }
                for (int64_t c = wid; c < end_c; c += total_warps) {
                    const uint16_t* kc = k_cache + c * D;
                    float kv[4];
                    for (int r = 0; r < 4; ++r) kv[r] = (float) sycl::bit_cast<sycl::half>(kc[r * kWarp + lane]);
                    float total = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float dot = 0.0f;
                        for (int r = 0; r < 4; ++r) dot += kv[r] * qr[h][r];
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                        total += sycl::fmax(dot, 0.0f) * wr[h];
                    }
                    if (lane == 0) scores[t * stride + c] = total;
                }
            } else {
                for (int64_t c = wid; c < end_c; c += total_warps) {
                    const uint16_t* kc = k_cache + c * D;
                    float kv[4];
                    for (int r = 0; r < 4; ++r) kv[r] = (float) sycl::bit_cast<sycl::half>(kc[r * kWarp + lane]);
                    float total = 0.0f;
                    for (int h = 0; h < n_heads; ++h) {
                        const float* qh = qt + (int64_t) h * D;
                        float dot = 0.0f;
                        for (int r = 0; r < 4; ++r) dot += kv[r] * qh[r * kWarp + lane];
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                        total += sycl::fmax(dot, 0.0f) * wt[h];
                    }
                    if (lane == 0) scores[t * stride + c] = total;
                }
            }
        });
    sync_if_needed(stream, event, "nemochonk_idx_scores");
}

void nemochonk_idx_topk(const float* scores, const int32_t* steps, int64_t n_tokens, int64_t stride, int top_k,
                        int32_t* ids, void* stream) {
    constexpr int WG = 256;
    if (n_tokens <= 0 || top_k <= 0) return;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> s_digit_above(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t qi = (int64_t) it.get_group(0);
            const int32_t pos = steps[qi * kStepCount + kStepPos];
            const int64_t n_kv = pos >= 0 ? (int64_t) pos + 1 : 0;
            if (n_kv <= (int64_t) top_k) return;   // dense attention attends 0..pos directly
            const int t = (int) it.get_local_id(0);
            const float* sc = scores + qi * stride;
            int32_t* out = ids + qi * (int64_t) top_k;
            const int64_t per = (n_kv + WG - 1) / WG;
            const int64_t b0 = (int64_t) t * per, b1 = b0 + per < n_kv ? b0 + per : n_kv;
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                hist[t] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int64_t c = t; c < n_kv; c += WG) {
                    const uint32_t k = order_key(sc[c]);
                    if ((k & hi_mask) == (prefix & hi_mask)) local_atomic(hist[(k >> shift) & 255]).fetch_add(1);
                }
                sycl::group_barrier(grp);
                const int hv = hist[255 - t];
                const int incl = sycl::inclusive_scan_over_group(grp, hv, sycl::plus<int>());
                const int excl = incl - hv;
                if (t < 255) {
                    if (above + excl < top_k && above + incl >= top_k) {
                        s_digit_above[0] = 255 - t;
                        s_digit_above[1] = above + excl;
                    }
                } else if (above + excl < top_k) {
                    s_digit_above[0] = 0;
                    s_digit_above[1] = above + excl;
                }
                sycl::group_barrier(grp);
                prefix |= (uint32_t) s_digit_above[0] << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int eq_budget = top_k - above;
            int gt_c = 0, eq_c = 0;
            for (int64_t c = b0; c < b1; ++c) {
                const uint32_t k = order_key(sc[c]);
                if (k > thr) ++gt_c;
                else if (k == thr) ++eq_c;
            }
            const int eq_incl = sycl::inclusive_scan_over_group(grp, eq_c, sycl::plus<int>());
            const int eq_excl = eq_incl - eq_c;
            int eq_take = eq_budget - eq_excl;
            if (eq_take < 0) eq_take = 0;
            if (eq_take > eq_c) eq_take = eq_c;
            const int sel_c = gt_c + eq_take;
            const int out_incl = sycl::inclusive_scan_over_group(grp, sel_c, sycl::plus<int>());
            int at = out_incl - sel_c;
            for (int64_t c = b0; c < b1; ++c) {
                const uint32_t k = order_key(sc[c]);
                if (k > thr) {
                    out[at++] = (int32_t) c;
                } else if (k == thr && eq_take > 0) {
                    out[at++] = (int32_t) c;
                    --eq_take;
                }
            }
        });
    });
    sync_if_needed(stream, event, "nemochonk_idx_topk");
}

void nemochonk_mqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids,
                        int top_k, const int32_t* steps, int n_head, int64_t head_dim, float scale, int64_t n_tokens,
                        float* out, void* stream) {
    constexpr int D = 256;
    constexpr int DPL = D / kWarp;   // 8 floats per lane
    constexpr int NW = 4;
    if (n_tokens <= 0 || n_head <= 0) return;
    if (head_dim != D) throw core::DeviceError("nemochonk_mqa_attn: only head_dim 256 is supported");
    auto launch = [&]<int QH>() {
        return queue_for(stream).submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm(sycl::range<1>((size_t) QH * NW), h);
            sycl::local_accessor<float, 1> sl(sycl::range<1>((size_t) QH * NW), h);
            sycl::local_accessor<float, 1> so(sycl::range<1>((size_t) QH * NW * D), h);
            h.parallel_for(
                sycl::nd_range<2>({(size_t) n_tokens, (size_t) (n_head / QH) * NW * kWarp}, {1, (size_t) NW * kWarp}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                    const int64_t t = (int64_t) it.get_group(0);
                    const int64_t h0 = (int64_t) it.get_group(1) * QH;
                    const sycl::sub_group sg = it.get_sub_group();
                    const int warp = (int) sg.get_group_linear_id();
                    const int lane = (int) sg.get_local_linear_id();
                    const int32_t pos = steps[t * kStepCount + kStepPos];
                    if (pos < 0) {
                        if (warp < QH) {
                            const int64_t qb = (t * (int64_t) n_head + h0 + warp) * D;
                            for (int r = 0; r < DPL; ++r) out[qb + r * kWarp + lane] = 0.0f;
                        }
                        return;
                    }
                    const bool sparse = (int64_t) pos + 1 > (int64_t) top_k;
                    const int64_t len = sparse ? (int64_t) top_k : (int64_t) pos + 1;
                    const int32_t* id_row = sparse ? ids + t * (int64_t) top_k : nullptr;
                    float qr[QH][DPL], acc[QH][DPL], m[QH], l[QH];
                    for (int qh = 0; qh < QH; ++qh) {
                        const int64_t qb = (t * (int64_t) n_head + h0 + qh) * D;
                        for (int r = 0; r < DPL; ++r) {
                            qr[qh][r] = q[qb + r * kWarp + lane] * scale;
                            acc[qh][r] = 0.0f;
                        }
                        m[qh] = -INFINITY;
                        l[qh] = 0.0f;
                    }
                    for (int64_t j = warp; j < len; j += NW) {
                        const int64_t c = sparse ? (int64_t) id_row[j] : j;
                        const uint16_t* kc = k_cache + c * D;
                        const uint16_t* vc = v_cache + c * D;
                        float kr[DPL], vr[DPL];
                        for (int r = 0; r < DPL; ++r) kr[r] = (float) sycl::bit_cast<sycl::half>(kc[r * kWarp + lane]);
                        for (int r = 0; r < DPL; ++r) vr[r] = (float) sycl::bit_cast<sycl::half>(vc[r * kWarp + lane]);
                        for (int qh = 0; qh < QH; ++qh) {
                            float dot = 0.0f;
                            for (int r = 0; r < DPL; ++r) dot += qr[qh][r] * kr[r];
                            const float s = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                            const float mn = sycl::fmax(m[qh], s);
                            const float alpha = l[qh] > 0.0f ? sycl::exp(m[qh] - mn) : 0.0f;
                            const float p = sycl::exp(s - mn);
                            l[qh] = l[qh] * alpha + p;
                            for (int r = 0; r < DPL; ++r) acc[qh][r] = acc[qh][r] * alpha + p * vr[r];
                            m[qh] = mn;
                        }
                    }
                    for (int qh = 0; qh < QH; ++qh) {
                        if (lane == 0) {
                            sm[(size_t) qh * NW + warp] = m[qh];
                            sl[(size_t) qh * NW + warp] = l[qh];
                        }
                        for (int r = 0; r < DPL; ++r)
                            so[((size_t) qh * NW + (size_t) warp) * D + (size_t) (r * kWarp + lane)] = acc[qh][r];
                    }
                    sycl::group_barrier(it.get_group());
                    if (warp < QH) {
                        const int qh = warp;
                        float mall = -INFINITY;
                        for (int k = 0; k < NW; ++k)
                            if (sl[(size_t) qh * NW + k] > 0.0f) mall = sycl::fmax(mall, sm[(size_t) qh * NW + k]);
                        float wk[NW];
                        float lall = 0.0f;
                        for (int k = 0; k < NW; ++k) {
                            wk[k] = sl[(size_t) qh * NW + k] > 0.0f ? sycl::exp(sm[(size_t) qh * NW + k] - mall) : 0.0f;
                            lall += sl[(size_t) qh * NW + k] * wk[k];
                        }
                        const float inv = lall > 0.0f ? 1.0f / lall : 0.0f;
                        const int64_t qb = (t * (int64_t) n_head + h0 + qh) * D;
                        for (int r = 0; r < DPL; ++r) {
                            const int d = r * kWarp + lane;
                            float sum = 0.0f;
                            for (int k = 0; k < NW; ++k) sum += so[((size_t) qh * NW + (size_t) k) * D + (size_t) d] * wk[k];
                            out[qb + d] = sum * inv;
                        }
                    }
                });
        });
    };
    const auto event = (n_head % 4 == 0) ? launch.template operator()<4>() : launch.template operator()<1>();
    sync_if_needed(stream, event, "nemochonk_mqa_attn");
}

void nemochonk_relu_clamp_sqr(const float* x, float* out, int64_t n, float limit, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        float v = x[i];
        if (v <= 0.0f) {
            out[i] = 0.0f;
            return;
        }
        if (limit > 0.0f) v = limit * sycl::tanh(v / limit);
        out[i] = v * v;
    });
    sync_if_needed(stream, event, "nemochonk_relu_clamp_sqr");
}

}  // namespace strata::kernels

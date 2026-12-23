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
#include "lane_xor.hpp"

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
    constexpr int STEPS = 22;
    if (N == (int64_t) STEPS * WG && queue_for(stream).get_backend() == sycl::backend::ext_oneapi_hip) {
        // the sums below, in their order, every load of a work-item's before them (RX 9070 XT: 16.7 -> 9.6 us)
        const auto event = queue_for(stream).parallel_for(
            sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
                const int64_t t = (int64_t) it.get_group(0);
                const int lid = (int) it.get_local_id(0);
                const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
                const float* s0 = hs + t * kHC * N;
                const float* s1 = s0 + N;
                const float* s2 = s1 + N;
                float* dst = out + t * N;
                float a[STEPS], b[STEPS], c[STEPS], m[STEPS];
                #pragma unroll
                for (int i = 0; i < STEPS; ++i) {
                    const int n = lid + i * WG;
                    a[i] = s0[n];
                    b[i] = s1[n];
                    c[i] = s2[n];
                    m[i] = rms_w[n];
                }
                float ss = 0.0f;
                #pragma unroll
                for (int i = 0; i < STEPS; ++i) {
                    a[i] = (a[i] * w0 + b[i] * w1) + c[i] * w2;
                    ss += a[i] * a[i];
                }
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                const float inv = 1.0f / sycl::sqrt(ss / (float) N + rms_eps);
                #pragma unroll
                for (int i = 0; i < STEPS; ++i) dst[lid + i * WG] = a[i] * inv * m[i];
            });
        sync_if_needed(stream, event, "nemochonk_hc_read_rms");
        return;
    }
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

void nemochonk_gdp_conv_split(const float* proj, int64_t proj_stride, float* conv_state, const float* w, float* qc,
                              float* kc, float* vc, int64_t qdim, int64_t kdim, int64_t vdim, int64_t n_tokens,
                              void* stream, float* const* conv_snaps, int n_snaps) {
    constexpr int K = 4;
    if (n_tokens <= 0 || qdim <= 0 || kdim <= 0 || vdim <= 0) return;
    if (n_snaps < 0 || n_snaps > kGlm5MaxSnaps) throw core::DeviceError("nemochonk_gdp_conv_split: too many snapshots");
    const int64_t ch = qdim + kdim + vdim;
    const int64_t pstr = proj_stride > 0 ? proj_stride : ch;
    const int64_t T = n_tokens;
    const int NS = (int) std::min<int64_t>(n_snaps, T);
    const auto launch = [&]<int CAP>() {
        struct Snaps { float* p[CAP]; } sn{};
        for (int i = 0; i < n_snaps; ++i) sn.p[i] = conv_snaps[i];
        return queue_for(stream).parallel_for(sycl::range<1>((size_t) ch), [=](sycl::id<1> id) {
            const int64_t c = (int64_t) id[0];
            float* dst = c < qdim ? qc : (c < qdim + kdim ? kc : vc);
            const int64_t dstr = c < qdim ? qdim : (c < qdim + kdim ? kdim : vdim);
            const int64_t lc = c < qdim ? c : (c < qdim + kdim ? c - qdim : c - qdim - kdim);
            float win[K];
            for (int j = 0; j < K - 1; ++j) win[j] = conv_state[c * (K - 1) + j];
            const float* wc = w + c * K;
            for (int64_t t = 0; t < T; ++t) {
                win[K - 1] = proj[t * pstr + c];
                float sum = 0.0f;
                for (int j = 0; j < K; ++j) sum += win[j] * wc[j];
                dst[t * dstr + lc] = sum / (1.0f + sycl::exp(-sum));
                for (int j = 0; j < K - 1; ++j) win[j] = win[j + 1];
                if (t < NS)
                    for (int j = 0; j < K - 1; ++j) sn.p[t][c * (K - 1) + j] = win[j];
            }
            for (int j = 0; j < K - 1; ++j) conv_state[c * (K - 1) + j] = win[j];
        });
    };
    const auto event = n_snaps <= kVerifyNarrowT ? launch.template operator()<kVerifyNarrowT>()
                                                 : launch.template operator()<kGlm5MaxSnaps>();
    sync_if_needed(stream, event, "nemochonk_gdp_conv_split");
}

void nemochonk_gdp_prep(float* q, float* k, const float* alpha, const float* dt_bias, const float* ssm_a,
                        float decay_min, float* g, float* beta, int64_t n_heads, int64_t n_updates, float l2_eps,
                        int64_t n_tokens, void* stream, int64_t alpha_stride, int64_t beta_stride, float* beta_out) {
    constexpr int S = 128;
    if (n_tokens <= 0 || n_heads <= 0 || n_updates <= 0) return;
    const int64_t H = n_heads, R = n_updates, RH = R * H;
    const int64_t astr = alpha_stride > 0 ? alpha_stride : H;
    const int64_t bstr = beta_stride > 0 ? beta_stride : RH;
    float* bout = beta_out != nullptr ? beta_out : beta;
    const int64_t q_groups = n_tokens * H, total_groups = q_groups * (1 + R);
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
                    const int64_t t = grp / H, h = grp % H;
                    const float x = alpha[t * astr + h] + dt_bias[h];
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
                if (i == 0) {
                    const int64_t t = kg / RH, rh = kg % RH;
                    bout[kg] = 1.0f / (1.0f + sycl::exp(-beta[t * bstr + rh]));
                }
            }
        });
    sync_if_needed(stream, event, "nemochonk_gdp_prep");
}

void nemochonk_gdp_scan(float* state, const float* q, const float* k, const float* v, const float* g,
                        const float* beta, float* out, int64_t n_heads, int64_t v_dim, int64_t n_updates,
                        int64_t n_tokens, void* stream, float* const* snaps, int n_snaps) {
    constexpr int D = 128;
    constexpr int CB = 8;        // 8 value columns per warp (lanes c = lane & 7)
    constexpr int RG = 4;        // 4 row-groups per warp (rg = lane >> 3), each owning RPG = 32 rows of S
    constexpr int RPG = D / RG;  // 32 rows per thread in registers -> only 2 XOR shuffles per reduction!
    constexpr int WPB = 2;       // 2 warps (64 threads, 16 cols) per WG -> 96 WGs for H=24, V=64 (fills 60 CUs / 38 SMs)
    constexpr int BT = 8;        // tokens staged in LDS per tile in prefill (16.1 KiB LDS)
    static_assert(CB * RG == kWarp && RG * RPG == D, "warp layout");
    if (n_heads <= 0 || n_heads > 65535 || v_dim <= 0 || v_dim % CB != 0 || n_updates <= 0)
        throw core::DeviceError("nemochonk_gdp_scan: invalid dimensions");
    if (n_snaps < 0 || n_snaps > kGlm5MaxSnaps) throw core::DeviceError("nemochonk_gdp_scan: too many snapshots");
    if (n_tokens <= 0) return;
    const int NS = (int) std::min<int64_t>(n_snaps, n_tokens);
    const int H = (int) n_heads, V = (int) v_dim, R = (int) n_updates;
    const int64_t T = n_tokens;
    const float scale = 1.0f / sycl::sqrt((float) D);

    // Prefill path: 8 cols x 4 row-groups per warp (32 rows/thread, 2 XOR shuffles, 0 intra-tile barriers) +
    // BT-token LDS staging of k, q, g, beta shared across 16 columns per WG (16x fewer global k/q reads).
    if (n_snaps == 0 && T >= 16 && V % (WPB * CB) == 0 && R <= 4) {
        constexpr int NT = WPB * kWarp;   // 64 threads
        const size_t n_wg_col = (size_t) (V / (WPB * CB));
        const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> sk(sycl::range<1>((size_t) BT * (size_t) R * D), hd);
            sycl::local_accessor<float, 1> sq(sycl::range<1>((size_t) BT * D), hd);
            sycl::local_accessor<float, 1> sg_arr(sycl::range<1>(BT), hd);
            sycl::local_accessor<float, 1> sb_arr(sycl::range<1>((size_t) BT * (size_t) R), hd);
            hd.parallel_for(
                sycl::nd_range<2>({(size_t) H, n_wg_col * NT}, {1, NT}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                    const sycl::sub_group sg = it.get_sub_group();
                    const int head = (int) it.get_group(0);
                    const int lane = (int) sg.get_local_linear_id();
                    const int warp = (int) sg.get_group_linear_id();
                    const int tid = warp * kWarp + lane;
                    const int c = lane & (CB - 1);
                    const int rg = lane / CB;
                    const int col = ((int) it.get_group(1) * WPB + warp) * CB + c;
                    const size_t rs = (size_t) H * (size_t) V;
                    float* sbase = state + ((size_t) (rg * RPG) * (size_t) H + (size_t) head) * (size_t) V + col;
                    float s[RPG];
#pragma unroll
                    for (int r = 0; r < RPG; ++r) s[r] = sbase[(size_t) r * rs];

                    const int k4_tot = BT * R * (D / 4);
                    const int q4_tot = BT * (D / 4);
                    for (int64_t t0 = 0; t0 < T; t0 += BT) {
                        const int nt = (int) sycl::min((int64_t) BT, T - t0);
                        const int64_t s0 = t0 * R;
                        const int ns = nt * R;
                        for (int p = tid; p < k4_tot; p += NT) {
                            const int step_l = p / (D / 4), d4 = (p % (D / 4)) * 4;
                            if (step_l < ns) {
                                const sycl::float4 kv = *reinterpret_cast<const sycl::float4*>(
                                    k + ((s0 + step_l) * H + head) * D + d4);
                                const size_t off = (size_t) step_l * D + d4;
                                sk[off + 0] = kv.x(); sk[off + 1] = kv.y(); sk[off + 2] = kv.z(); sk[off + 3] = kv.w();
                            }
                        }
                        for (int p = tid; p < q4_tot; p += NT) {
                            const int tl = p / (D / 4), d4 = (p % (D / 4)) * 4;
                            if (tl < nt) {
                                const sycl::float4 qv = *reinterpret_cast<const sycl::float4*>(
                                    q + ((t0 + tl) * H + head) * D + d4);
                                const size_t off = (size_t) tl * D + d4;
                                sq[off + 0] = qv.x(); sq[off + 1] = qv.y(); sq[off + 2] = qv.z(); sq[off + 3] = qv.w();
                            }
                        }
                        if (tid < nt) sg_arr[tid] = sycl::exp(g[(t0 + tid) * H + head]);
                        if (tid < ns) sb_arr[tid] = beta[(s0 + tid) * H + head];
                        sycl::group_barrier(it.get_group());

                        for (int tl = 0; tl < nt; ++tl) {
                            const float dec = sg_arr[tl];
#pragma unroll
                            for (int r = 0; r < RPG; ++r) s[r] *= dec;
                            for (int u = 0; u < R; ++u) {
                                const int step_l = tl * R + u;
                                const size_t kbase = (size_t) step_l * D + (size_t) (rg * RPG);
                                float kv = 0.0f;
#pragma unroll
                                for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[kbase + r], kv);
                                kv += lane_xor<8>(sg, kv);
                                kv += lane_xor<16>(sg, kv);
                                const float delta = (v[((s0 + step_l) * H + head) * V + col] - kv) * sb_arr[step_l];
#pragma unroll
                                for (int r = 0; r < RPG; ++r) s[r] = sycl::fma(sk[kbase + r], delta, s[r]);
                            }
                            const size_t qbase = (size_t) tl * D + (size_t) (rg * RPG);
                            float o = 0.0f;
#pragma unroll
                            for (int r = 0; r < RPG; ++r) o = sycl::fma(s[r], sq[qbase + r], o);
                            o += lane_xor<8>(sg, o);
                            o += lane_xor<16>(sg, o);
                            if (rg == 0) out[((t0 + tl) * H + head) * V + col] = o * scale;
                        }
                        sycl::group_barrier(it.get_group());
                    }
#pragma unroll
                    for (int r = 0; r < RPG; ++r) sbase[(size_t) r * rs] = s[r];
                });
        });
        sync_if_needed(stream, event, "nemochonk_gdp_scan");
        return;
    }

    // Decode / verify / snapshot path: 8 cols x 4 row-groups per warp (only 2 XOR shuffles per reduction)
    const int n_warps = V / CB;
    const int wpb = (n_warps % WPB == 0) ? WPB : 1;
    const auto launch = [&]<int CAP>() {
        struct Snaps { float* p[CAP]; } sn{};
        for (int i = 0; i < n_snaps; ++i) sn.p[i] = snaps[i];
        return queue_for(stream).parallel_for(
            sycl::nd_range<2>({(size_t) H, (size_t) n_warps * kWarp}, {1, (size_t) wpb * kWarp}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int head = (int) it.get_group(0);
                const int lane = (int) sg.get_local_linear_id();
                const int c = lane & (CB - 1);
                const int rg = lane / CB;
                const int col = ((int) it.get_group(1) * wpb + (int) sg.get_group_linear_id()) * CB + c;
                const size_t rs = (size_t) H * (size_t) V;
                const size_t soff = ((size_t) (rg * RPG) * (size_t) H + (size_t) head) * (size_t) V + col;
                float s[RPG];
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = state[soff + (size_t) r * rs];
                for (int64_t t = 0; t < T; ++t) {
                    const float dec = sycl::exp(g[t * H + head]);
#pragma unroll
                    for (int r = 0; r < RPG; ++r) s[r] *= dec;
                    for (int u = 0; u < R; ++u) {
                        const int64_t step = t * R + u;
                        const float* kt = k + (step * H + head) * D + rg * RPG;
                        float kv = 0.0f;
#pragma unroll
                        for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], kt[r], kv);
                        kv += lane_xor<8>(sg, kv);
                        kv += lane_xor<16>(sg, kv);
                        const float delta = (v[(step * H + head) * V + col] - kv) * beta[step * H + head];
#pragma unroll
                        for (int r = 0; r < RPG; ++r) s[r] = sycl::fma(kt[r], delta, s[r]);
                    }
                    const float* qt = q + (t * H + head) * D + rg * RPG;
                    float o = 0.0f;
#pragma unroll
                    for (int r = 0; r < RPG; ++r) o = sycl::fma(s[r], qt[r], o);
                    o += lane_xor<8>(sg, o);
                    o += lane_xor<16>(sg, o);
                    if (rg == 0) out[(t * H + head) * V + col] = o * scale;
                    if (t < NS)
#pragma unroll
                        for (int r = 0; r < RPG; ++r) sn.p[t][soff + (size_t) r * rs] = s[r];
                }
#pragma unroll
                for (int r = 0; r < RPG; ++r) state[soff + (size_t) r * rs] = s[r];
            });
    };
    const auto event = n_snaps <= kVerifyNarrowT ? launch.template operator()<kVerifyNarrowT>()
                                                 : launch.template operator()<kGlm5MaxSnaps>();
    sync_if_needed(stream, event, "nemochonk_gdp_scan");
}

void nemochonk_gdp_out(const float* o, const float* gate, const float* ssm_norm, float rms_eps, float* y,
                       int64_t n_heads, int64_t v_dim, int64_t n_tokens, void* stream, int64_t gate_stride) {
    if (n_tokens <= 0 || n_heads <= 0 || v_dim <= 0) return;
    constexpr int WG = 64;
    const int64_t H = n_heads, V = v_dim;
    const int64_t gstr = gate_stride > 0 ? gate_stride : H * V;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (n_tokens * H) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t gh = (int64_t) it.get_group(0);
            const int64_t t = gh / H, h = gh % H;
            const int64_t base = gh * V;
            const int64_t gbase = t * gstr + h * V;
            const int lid = (int) it.get_local_id(0);
            float ss = 0.0f;
            for (int64_t j = lid; j < V; j += WG) {
                const float gv = gate[gbase + j];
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
                          const int32_t* steps, int64_t n_tokens, uint16_t* k_cache, void* stream, int64_t in_stride) {
    constexpr int D = 128;
    if (n_tokens <= 0) return;
    const int64_t istr = in_stride > 0 ? in_stride : D;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * D, D), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int c = (int) it.get_local_id(0);
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0) return;
            const float v = k_raw[t * istr + c];
            const float mean = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>()) * (1.0f / (float) D);
            const float d = v - mean;
            const float var = sycl::reduce_over_group(it.get_group(), d * d, sycl::plus<float>()) * (1.0f / (float) D);
            const float kn = d * (1.0f / sycl::sqrt(var + ln_eps)) * ln_w[c] + ln_b[c];
            k_cache[(int64_t) pos * D + c] = sycl::bit_cast<uint16_t>(sycl::half(kn));
        });
    sync_if_needed(stream, event, "nemochonk_idx_append");
}

void nemochonk_kv_store(const float* k, const float* v, const int32_t* steps, int64_t n_tokens, int64_t head_dim,
                        uint16_t* k_cache, uint16_t* v_cache, void* stream, int64_t in_stride) {
    if (n_tokens <= 0 || head_dim <= 0) return;
    const int64_t D = head_dim;
    const int64_t istr = in_stride > 0 ? in_stride : D;
    const auto event = queue_for(stream).parallel_for(
        sycl::range<1>((size_t) (n_tokens * D)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], t = i / D, d = i % D;
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0) return;
            k_cache[(int64_t) pos * D + d] = sycl::bit_cast<uint16_t>(sycl::half(k[t * istr + d]));
            v_cache[(int64_t) pos * D + d] = sycl::bit_cast<uint16_t>(sycl::half(v[t * istr + d]));
        });
    sync_if_needed(stream, event, "nemochonk_kv_store");
}

namespace {

bool on_hip(const sycl::queue& q) { return q.get_backend() == sycl::backend::ext_oneapi_hip; }

// The decode's three jobs over a context's cells on an AMD GPU (HIP).  Each gives the bits of the form below it: the same
// sums in the same order, but the lanes' values exchanged between registers (lane_xor.hpp) and U cells loaded before the
// arithmetic on any of them.  An RX 9070 XT at 64000 cells, two tokens: scores 394 -> 93 us, top-k 591 -> 80, attention
// 635 -> 107.

// H heads' weighted, clipped dot products with the cells' indexer keys; a sub-group a cell
template <int H>
sycl::event scores_ahead(sycl::queue& q_sycl, const uint16_t* k_cache, const float* q, const float* w,
                         const int32_t* steps, int64_t n_tokens, int64_t stride, int64_t limit_cells, int top_k,
                         float* scores) {
    constexpr int D = 128, DPL = D / kWarp, WPB = 4, U = 4;
    const int64_t max_warps = n_tokens <= 8 ? 512 : 64;
    const int64_t warps = std::min<int64_t>((limit_cells + WPB - 1) / WPB, max_warps / WPB) * WPB;
    return q_sycl.parallel_for(
        sycl::nd_range<2>({(size_t) n_tokens, (size_t) warps * kWarp}, {1, (size_t) WPB * kWarp}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int64_t t = (int64_t) it.get_group(0);
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0 || pos + 1 <= top_k) return;
            const int64_t end_c = (int64_t) pos + 1 < limit_cells ? (int64_t) pos + 1 : limit_cells;
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t wid = (int64_t) it.get_group(1) * WPB + (int64_t) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            float qr[H][DPL], wr[H];
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                wr[h] = w[t * H + h];
                #pragma unroll
                for (int r = 0; r < DPL; ++r) qr[h][r] = q[(t * H + h) * D + r * kWarp + lane];
            }
            const auto score = [&](const uint16_t* kr) {
                float kv[DPL], total = 0.0f;
                #pragma unroll
                for (int r = 0; r < DPL; ++r) kv[r] = (float) sycl::bit_cast<sycl::half>(kr[r]);
                #pragma unroll
                for (int h = 0; h < H; ++h) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < DPL; ++r) dot += kv[r] * qr[h][r];
                    total += sycl::fmax(lane_reduce(sg, dot), 0.0f) * wr[h];
                }
                return total;
            };
            int64_t c = wid;
            for (; c + (U - 1) * warps < end_c; c += U * warps) {
                uint16_t kr[U][DPL];
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    #pragma unroll
                    for (int r = 0; r < DPL; ++r) kr[u][r] = k_cache[(c + u * warps) * D + r * kWarp + lane];
                }
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    const float v = score(kr[u]);
                    if (lane == 0) scores[t * stride + c + u * warps] = v;
                }
            }
            for (; c < end_c; c += warps) {
                uint16_t kr[DPL];
                #pragma unroll
                for (int r = 0; r < DPL; ++r) kr[r] = k_cache[c * D + r * kWarp + lane];
                const float v = score(kr);
                if (lane == 0) scores[t * stride + c] = v;
            }
        });
}

// The radix top-k below with a work-group of 32 sub-groups, and its last pass (the taken cells' indices, ascending, ties
// to the lowest) as two: each sub-group counts what it takes of its own run of cells, then writes them at its place
sycl::event topk_ahead(sycl::queue& q_sycl, const float* scores, const int32_t* steps, int64_t n_tokens, int64_t stride,
                       int top_k, int32_t* ids) {
    constexpr int SGS = 32, WG = SGS * kWarp, U = 4;
    return q_sycl.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(2048), h);
        sycl::local_accessor<int, 1> found(sycl::range<1>(2), h);
        sycl::local_accessor<int, 1> takes(sycl::range<1>(2 * SGS), h);   // a sub-group's keys above the threshold, at it
        h.parallel_for(
            sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t qi = (int64_t) it.get_group(0);
                const int32_t pos = steps[qi * kStepCount + kStepPos];
                const int n_kv = pos >= 0 ? pos + 1 : 0;
                if (n_kv <= top_k) return;   // dense attention attends 0..pos directly
                const int t = (int) it.get_local_id(0);
                const int run_of = t / kWarp, lane = t % kWarp;
                const float* sc = scores + qi * stride;
                int32_t* out = ids + qi * (int64_t) top_k;
                constexpr int kShifts[3] = {21, 10, 0};
                constexpr int kBins[3] = {2048, 2048, 1024};
                constexpr uint32_t kHiMasks[3] = {0u, 0xffe00000u, 0xfffffc00u};
                uint32_t prefix = 0;
                int above = 0;
                for (int p = 0; p < 3; ++p) {
                    const int shift = kShifts[p], bins = kBins[p], per_t = bins / WG;
                    const uint32_t hi_mask = kHiMasks[p];
                    for (int i = 0; i < per_t; ++i) hist[t + i * WG] = 0;
                    sycl::group_barrier(grp);
                    const auto count = [&](float s) {
                        const uint32_t k = order_key(s);
                        if ((k & hi_mask) == prefix) local_atomic(hist[(k >> shift) & (uint32_t) (bins - 1)]).fetch_add(1);
                    };
                    int c = t;
                    for (; c + (U - 1) * WG < n_kv; c += U * WG) {
                        float s[U];
                        #pragma unroll
                        for (int u = 0; u < U; ++u) s[u] = sc[c + u * WG];
                        #pragma unroll
                        for (int u = 0; u < U; ++u) count(s[u]);
                    }
                    for (; c < n_kv; c += WG) count(sc[c]);
                    sycl::group_barrier(grp);
                    const int bin_hi = bins - 1 - t * per_t;
                    int local_sum = 0;
                    for (int i = 0; i < per_t; ++i) local_sum += hist[bin_hi - i];
                    const int incl = sycl::inclusive_scan_over_group(grp, local_sum, sycl::plus<int>());
                    const int excl = incl - local_sum;
                    if (above + excl < top_k && (above + incl >= top_k || t == WG - 1)) {
                        int run = above + excl, chosen = 0;
                        for (int i = 0; i < per_t; ++i) {
                            const int d = bin_hi - i, hv = hist[d];
                            if (run + hv >= top_k || (t == WG - 1 && i == per_t - 1)) {
                                chosen = d;
                                break;
                            }
                            run += hv;
                        }
                        found[0] = chosen;
                        found[1] = run;
                    }
                    sycl::group_barrier(grp);
                    prefix |= (uint32_t) found[0] << shift;
                    above = found[1];
                    sycl::group_barrier(grp);
                }
                const uint32_t thr = prefix;
                const int rows = (n_kv + kWarp - 1) / kWarp, each = (rows + SGS - 1) / SGS;
                const int r0 = sycl::min(rows, run_of * each), r1 = sycl::min(rows, r0 + each);
                const int left = top_k - above;   // of the cells at the threshold, the first `left`
                const auto key = [&](int r) {
                    const int c = r * kWarp + lane;
                    return c < n_kv ? order_key(sc[c]) : 0u;
                };
                const auto at_thr = [&](int r, uint32_t k) { return k == thr && r * kWarp + lane < n_kv; };
                int gt = 0, eq = 0;
                int r = r0;
                for (; r + U <= r1; r += U) {
                    uint32_t k[U];
                    #pragma unroll
                    for (int u = 0; u < U; ++u) k[u] = key(r + u);
                    #pragma unroll
                    for (int u = 0; u < U; ++u) {
                        gt += k[u] > thr;
                        eq += at_thr(r + u, k[u]);
                    }
                }
                for (; r < r1; ++r) {
                    const uint32_t k = key(r);
                    gt += k > thr;
                    eq += at_thr(r, k);
                }
                gt = sycl::reduce_over_group(sg, gt, sycl::plus<int>());
                eq = sycl::reduce_over_group(sg, eq, sycl::plus<int>());
                if (lane == 0) {
                    takes[run_of] = gt;
                    takes[SGS + run_of] = eq;
                }
                sycl::group_barrier(grp);
                int at = 0, eq_seen = 0;
                for (int i = 0; i < run_of; ++i) {
                    at += takes[i];
                    eq_seen += takes[SGS + i];
                }
                at += sycl::min(eq_seen, left);
                const auto put = [&](int row, uint32_t k) {
                    const bool is_eq = at_thr(row, k);
                    const uint32_t eqs = lane_mask(sg, is_eq);
                    const bool take = k > thr || (is_eq && eq_seen + lanes_below(sg, eqs) < left);
                    const uint32_t taken = lane_mask(sg, take);
                    if (take) out[at + lanes_below(sg, taken)] = (int32_t) (row * kWarp + lane);
                    at += (int) sycl::popcount(taken);
                    eq_seen += (int) sycl::popcount(eqs);
                };
                for (r = r0; r + U <= r1; r += U) {
                    uint32_t k[U];
                    #pragma unroll
                    for (int u = 0; u < U; ++u) k[u] = key(r + u);
                    #pragma unroll
                    for (int u = 0; u < U; ++u) put(r + u, k[u]);
                }
                for (; r < r1; ++r) put(r, key(r));
            });
    });
}

// A query head a work-group, its NW sub-groups a cell each of every NW, merged as below
sycl::event attn_ahead(sycl::queue& q_sycl, const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                       const int32_t* ids, int top_k, const int32_t* steps, int n_head, float scale, int64_t n_tokens,
                       float* out, int64_t qstr) {
    constexpr int D = 256, DPL = D / kWarp, NW = 4, U = 4;
    return q_sycl.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(NW), h);
        sycl::local_accessor<float, 1> sl(sycl::range<1>(NW), h);
        sycl::local_accessor<float, 1> so(sycl::range<1>((size_t) NW * D), h);
        h.parallel_for(
            sycl::nd_range<2>({(size_t) n_tokens, (size_t) n_head * NW * kWarp}, {1, (size_t) NW * kWarp}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const int64_t t = (int64_t) it.get_group(0), head = (int64_t) it.get_group(1);
                const sycl::sub_group sg = it.get_sub_group();
                const int warp = (int) sg.get_group_linear_id();
                const int lane = (int) sg.get_local_linear_id();
                float* dst = out + (t * (int64_t) n_head + head) * D;
                const int32_t pos = steps[t * kStepCount + kStepPos];
                if (pos < 0) {
                    if (warp == 0)
                        for (int r = 0; r < DPL; ++r) dst[r * kWarp + lane] = 0.0f;
                    return;
                }
                const bool sparse = (int64_t) pos + 1 > (int64_t) top_k;
                const int64_t len = sparse ? (int64_t) top_k : (int64_t) pos + 1;
                const int32_t* id_row = sparse ? ids + t * (int64_t) top_k : nullptr;
                float qr[DPL], acc[DPL], m = -INFINITY, l = 0.0f;
                #pragma unroll
                for (int r = 0; r < DPL; ++r) {
                    qr[r] = q[t * qstr + head * D + r * kWarp + lane] * scale;
                    acc[r] = 0.0f;
                }
                const auto cell = [&](const uint16_t* kr, const uint16_t* vr) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < DPL; ++r) dot += qr[r] * (float) sycl::bit_cast<sycl::half>(kr[r]);
                    const float s = lane_reduce(sg, dot);
                    // of the running maximum's two exponentials one is exp(0) = 1
                    const bool up = s > m;
                    const float e = sycl::exp(up ? m - s : s - m);
                    const float alpha = up ? (l > 0.0f ? e : 0.0f) : 1.0f;
                    const float p = up ? 1.0f : e;
                    l = l * alpha + p;
                    #pragma unroll
                    for (int r = 0; r < DPL; ++r) acc[r] = acc[r] * alpha + p * (float) sycl::bit_cast<sycl::half>(vr[r]);
                    m = up ? s : m;
                };
                int64_t j = warp;
                for (; j + (U - 1) * NW < len; j += U * NW) {
                    int64_t c[U];
                    uint16_t kr[U][DPL], vr[U][DPL];
                    #pragma unroll
                    for (int u = 0; u < U; ++u) c[u] = sparse ? (int64_t) id_row[j + u * NW] : j + u * NW;
                    #pragma unroll
                    for (int u = 0; u < U; ++u) {
                        #pragma unroll
                        for (int r = 0; r < DPL; ++r) {
                            kr[u][r] = k_cache[c[u] * D + r * kWarp + lane];
                            vr[u][r] = v_cache[c[u] * D + r * kWarp + lane];
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < U; ++u) cell(kr[u], vr[u]);
                }
                for (; j < len; j += NW) {
                    const int64_t c = sparse ? (int64_t) id_row[j] : j;
                    uint16_t kr[DPL], vr[DPL];
                    #pragma unroll
                    for (int r = 0; r < DPL; ++r) {
                        kr[r] = k_cache[c * D + r * kWarp + lane];
                        vr[r] = v_cache[c * D + r * kWarp + lane];
                    }
                    cell(kr, vr);
                }
                if (lane == 0) {
                    sm[warp] = m;
                    sl[warp] = l;
                }
                for (int r = 0; r < DPL; ++r) so[(size_t) warp * D + (size_t) (r * kWarp + lane)] = acc[r];
                sycl::group_barrier(it.get_group());
                if (warp != 0) return;
                float mall = -INFINITY;
                for (int k = 0; k < NW; ++k)
                    if (sl[k] > 0.0f) mall = sycl::fmax(mall, sm[k]);
                float wk[NW], lall = 0.0f;
                for (int k = 0; k < NW; ++k) {
                    wk[k] = sl[k] > 0.0f ? sycl::exp(sm[k] - mall) : 0.0f;
                    lall += sl[k] * wk[k];
                }
                const float inv = lall > 0.0f ? 1.0f / lall : 0.0f;
                for (int r = 0; r < DPL; ++r) {
                    const int d = r * kWarp + lane;
                    float sum = 0.0f;
                    for (int k = 0; k < NW; ++k) sum += so[(size_t) k * D + (size_t) d] * wk[k];
                    dst[d] = sum * inv;
                }
            });
    });
}

}  // namespace

void nemochonk_idx_scores(const uint16_t* k_cache, const float* q, const float* w, int n_heads, const int32_t* steps,
                          int64_t n_tokens, int64_t stride, int64_t limit_cells, int top_k, float* scores,
                          void* stream) {
    constexpr int D = 128;
    constexpr int WPB = 4;
    if (n_tokens <= 0 || limit_cells <= 0) return;
    if (n_heads <= 0 || n_heads > 16) throw core::DeviceError("nemochonk_idx_scores: unsupported head count");
    auto& q_sycl = queue_for(stream);
    if (on_hip(q_sycl) && (n_heads == 4 || n_heads == 8)) {
        const auto run = [&]<int H>() {
            return scores_ahead<H>(q_sycl, k_cache, q, w, steps, n_tokens, stride, limit_cells, top_k, scores);
        };
        sync_if_needed(stream, n_heads == 4 ? run.template operator()<4>() : run.template operator()<8>(), "nemochonk_idx_scores");
        return;
    }
    const int64_t max_warps = n_tokens <= 8 ? 256 : 64;
    const int64_t cell_groups = std::min<int64_t>((limit_cells + WPB - 1) / WPB, max_warps / WPB);
    const int64_t total_warps = cell_groups * WPB;
    const auto event = q_sycl.parallel_for(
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
    constexpr int kMaxBins = 2048;
    if (n_tokens <= 0 || top_k <= 0) return;
    if (auto& q_sycl = queue_for(stream);
        on_hip(q_sycl) && q_sycl.get_device().get_info<sycl::info::device::max_work_group_size>() >= 1024) {
        sync_if_needed(stream, topk_ahead(q_sycl, scores, steps, n_tokens, stride, top_k, ids), "nemochonk_idx_topk");
        return;
    }
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(kMaxBins), h);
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
            // 3 radix passes (11 + 11 + 10 bits) instead of 4 x 8-bit: fewer global passes and 8x wider top-bit bins
            // to relieve LDS atomic contention on clustered float exponents.
            constexpr int kShifts[3] = {21, 10, 0};
            constexpr int kBins[3] = {2048, 2048, 1024};
            constexpr uint32_t kHiMasks[3] = {0u, 0xffe00000u, 0xfffffc00u};
            uint32_t prefix = 0;
            int above = 0;
            for (int p = 0; p < 3; ++p) {
                const int shift = kShifts[p];
                const int bins = kBins[p];
                const uint32_t hi_mask = kHiMasks[p];
                const int per_t = bins / WG;
                for (int i = 0; i < per_t; ++i) hist[t + i * WG] = 0;
                sycl::group_barrier(grp);
                const uint32_t bin_mask = (uint32_t) (bins - 1);
                for (int64_t c = t; c < n_kv; c += WG) {
                    const uint32_t k = order_key(sc[c]);
                    if ((k & hi_mask) == prefix) local_atomic(hist[(k >> shift) & bin_mask]).fetch_add(1);
                }
                sycl::group_barrier(grp);
                const int bin_hi = bins - 1 - t * per_t;
                int local_sum = 0;
                for (int i = 0; i < per_t; ++i) local_sum += hist[bin_hi - i];
                const int incl = sycl::inclusive_scan_over_group(grp, local_sum, sycl::plus<int>());
                const int excl = incl - local_sum;
                if (above + excl < top_k && (above + incl >= top_k || t == WG - 1)) {
                    int run = above + excl;
                    int chosen = 0;
                    for (int i = 0; i < per_t; ++i) {
                        const int d = bin_hi - i;
                        const int hv = hist[d];
                        if (run + hv >= top_k || (t == WG - 1 && i == per_t - 1)) {
                            chosen = d;
                            break;
                        }
                        run += hv;
                    }
                    s_digit_above[0] = chosen;
                    s_digit_above[1] = run;
                }
                sycl::group_barrier(grp);
                prefix |= (uint32_t) s_digit_above[0] << shift;
                above = s_digit_above[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            int at = 0;
            int eq_rem = top_k - above;
            // Single coalesced pass over 256-element tiles: bit-exact ascending indices and tie-breaking.
            for (int64_t c0 = 0; c0 < n_kv; c0 += WG) {
                const int64_t c = c0 + t;
                const uint32_t k = c < n_kv ? order_key(sc[c]) : 0u;
                const int is_gt = (c < n_kv && k > thr) ? 1 : 0;
                const int is_eq = (c < n_kv && k == thr) ? 1 : 0;
                if (!sycl::any_of_group(grp, (is_gt | is_eq) != 0)) continue;
                const int eq_incl = sycl::inclusive_scan_over_group(grp, is_eq, sycl::plus<int>());
                const int take = (is_gt || (is_eq && eq_incl <= eq_rem)) ? 1 : 0;
                const int sel_incl = sycl::inclusive_scan_over_group(grp, take, sycl::plus<int>());
                if (take) out[at + sel_incl - 1] = (int32_t) c;
                if (t == WG - 1) {
                    s_digit_above[0] = eq_incl;
                    s_digit_above[1] = sel_incl;
                }
                sycl::group_barrier(grp);
                at += s_digit_above[1];
                eq_rem = eq_rem > s_digit_above[0] ? eq_rem - s_digit_above[0] : 0;
                sycl::group_barrier(grp);
            }
        });
    });
    sync_if_needed(stream, event, "nemochonk_idx_topk");
}

void nemochonk_mqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids,
                        int top_k, const int32_t* steps, int n_head, int64_t head_dim, float scale, int64_t n_tokens,
                        float* out, void* stream, int64_t q_stride) {
    constexpr int D = 256;
    constexpr int DPL = D / kWarp;   // 8 floats per lane
    constexpr int NW = 4;
    if (n_tokens <= 0 || n_head <= 0) return;
    if (head_dim != D) throw core::DeviceError("nemochonk_mqa_attn: only head_dim 256 is supported");
    const int64_t qstr = q_stride > 0 ? q_stride : (int64_t) n_head * D;
    auto& q_sycl = queue_for(stream);
    // Cooperative prefill path: all query heads in a block share the single MQA K/V head, so GW warps (each owning
    // QH = 4 heads, same 64 VGPRs/lane) load GW K/V cells cooperatively into FP16 LDS (8 KiB for GW = 8 = 32 heads),
    // cutting global scattered K/V gathers by up to 8x and eliminating the cross-warp merge.
    auto launch_prefill = [&]<int GW>() {
        constexpr int QH = 4;
        constexpr int GH = GW * QH;
        return q_sycl.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint16_t, 1> sk(sycl::range<1>((size_t) GW * D), h);
            sycl::local_accessor<uint16_t, 1> sv(sycl::range<1>((size_t) GW * D), h);
            h.parallel_for(
                sycl::nd_range<2>({(size_t) n_tokens, (size_t) (n_head / GH) * GW * kWarp}, {1, (size_t) GW * kWarp}),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                    const int64_t t = (int64_t) it.get_group(0);
                    const int64_t h0 = (int64_t) it.get_group(1) * GH;
                    const sycl::sub_group sg = it.get_sub_group();
                    const int warp = (int) sg.get_group_linear_id();
                    const int lane = (int) sg.get_local_linear_id();
                    const int32_t pos = steps[t * kStepCount + kStepPos];
                    if (pos < 0) {
                        for (int qh = 0; qh < QH; ++qh) {
                            const int64_t qb = (t * (int64_t) n_head + h0 + (int64_t) warp * QH + qh) * D;
                            for (int r = 0; r < DPL; ++r) out[qb + r * kWarp + lane] = 0.0f;
                        }
                        return;
                    }
                    const bool sparse = (int64_t) pos + 1 > (int64_t) top_k;
                    const int64_t len = sparse ? (int64_t) top_k : (int64_t) pos + 1;
                    const int32_t* id_row = sparse ? ids + t * (int64_t) top_k : nullptr;
                    float qr[QH][DPL], acc[QH][DPL], m[QH], l[QH];
                    for (int qh = 0; qh < QH; ++qh) {
                        const int64_t qb = t * qstr + (h0 + (int64_t) warp * QH + qh) * D;
                        for (int r = 0; r < DPL; ++r) {
                            qr[qh][r] = q[qb + r * kWarp + lane] * scale;
                            acc[qh][r] = 0.0f;
                        }
                        m[qh] = -INFINITY;
                        l[qh] = 0.0f;
                    }
                    for (int64_t j0 = 0; j0 < len; j0 += GW) {
                        const int bn = (int) (len - j0 < GW ? len - j0 : GW);
                        if (warp < bn) {
                            const int64_t c = sparse ? (int64_t) id_row[j0 + warp] : (j0 + warp);
                            const uint16_t* kc = k_cache + c * D;
                            const uint16_t* vc = v_cache + c * D;
                            uint16_t* skw = &sk[(size_t) warp * D];
                            uint16_t* svw = &sv[(size_t) warp * D];
                            for (int r = 0; r < DPL; ++r) {
                                const int d = r * kWarp + lane;
                                skw[d] = kc[d];
                                svw[d] = vc[d];
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        for (int bi = 0; bi < bn; ++bi) {
                            const uint16_t* skb = &sk[(size_t) bi * D];
                            const uint16_t* svb = &sv[(size_t) bi * D];
                            float kr[DPL], vr[DPL];
                            for (int r = 0; r < DPL; ++r)
                                kr[r] = (float) sycl::bit_cast<sycl::half>(skb[r * kWarp + lane]);
                            for (int r = 0; r < DPL; ++r)
                                vr[r] = (float) sycl::bit_cast<sycl::half>(svb[r * kWarp + lane]);
                            for (int qh = 0; qh < QH; ++qh) {
                                float dot = 0.0f;
                                for (int r = 0; r < DPL; ++r) dot += qr[qh][r] * kr[r];
                                const float s = lane_reduce(sg, dot);
                                const float mn = sycl::fmax(m[qh], s);
                                const float alpha = l[qh] > 0.0f ? sycl::exp(m[qh] - mn) : 0.0f;
                                const float p = sycl::exp(s - mn);
                                l[qh] = l[qh] * alpha + p;
                                for (int r = 0; r < DPL; ++r) acc[qh][r] = acc[qh][r] * alpha + p * vr[r];
                                m[qh] = mn;
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                    for (int qh = 0; qh < QH; ++qh) {
                        const float inv = l[qh] > 0.0f ? 1.0f / l[qh] : 0.0f;
                        const int64_t qb = (t * (int64_t) n_head + h0 + (int64_t) warp * QH + qh) * D;
                        for (int r = 0; r < DPL; ++r) out[qb + r * kWarp + lane] = acc[qh][r] * inv;
                    }
                });
        });
    };
    const size_t lds_avail = q_sycl.get_device().get_info<sycl::info::device::local_mem_size>();
    if (n_tokens >= 64) {
        if (n_head % 32 == 0 && lds_avail >= (size_t) (2 * 8 * D) * sizeof(uint16_t)) {
            sync_if_needed(stream, launch_prefill.template operator()<8>(), "nemochonk_mqa_attn");
            return;
        }
        if (n_head % 16 == 0 && lds_avail >= (size_t) (2 * 4 * D) * sizeof(uint16_t)) {
            sync_if_needed(stream, launch_prefill.template operator()<4>(), "nemochonk_mqa_attn");
            return;
        }
    }
    if (on_hip(q_sycl)) {
        sync_if_needed(stream, attn_ahead(q_sycl, q, k_cache, v_cache, ids, top_k, steps, n_head, scale, n_tokens, out, qstr),
                       "nemochonk_mqa_attn");
        return;
    }
    auto launch = [&]<int QH>() {
        return q_sycl.submit([&](sycl::handler& h) {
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
                        const int64_t qb = t * qstr + (h0 + qh) * D;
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

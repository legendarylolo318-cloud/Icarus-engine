// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/gdp_chunk.cpp - chunkwise WY rank-3 Gated DeltaProduct (GDP) scan on FP16 matrix engines (gdp_chunk.hpp).
//
// Follows the matrix-engine structure of gdn_chunk.cpp (joint_matrix and RDNA WMMA via attn_parts.hpp, runtime
// accumulator tile coordinate probe, FP16 hi/lo split operands for every product reaching the state) extended to
// rank-R Householder Gated DeltaProduct (R = 3, D = 128, V = 64).
//
// Expanding each token t into R = 3 micro-steps s = 3*t + u (u = 0, 1, 2) with log-decay g_t applied on u = 0 only
// yields cumulative decay gamma_s = Gamma_t = sum_{tau<=t} g_tau (constant across the 3 updates of token t).  For a
// chunk of CT = 16 tokens (M = CT * R = 48 micro-steps, exact multiple of 16 across all matrix-engine paths):
//   A[s][i] = beta_s * exp(gamma_s - gamma_i) * (k_s . k_i)  (i < s < 48),  T = (I + A)^-1  (48 x 48, unit lower-tri),
//   P[t][i] = exp(Gamma_t - gamma_i) * (q_t . k_i)  (i <= 3*t + 2, 16 x 48);
//   X = K S0  (48 x V),  QS = Q S0  (16 x V),  Y_s = beta_s * (v_s - e_{s/3} * X_s),
//   D = T Y  (48 x V),  O_t = e_t * QS_t + (P D)_t,  out_t = O_t / sqrt(128),
//   S = e_L * S0 + K^T (f * D),  where e_t = exp(Gamma_t), f_t = exp(Gamma_{CT-1} - Gamma_t), e_L = e_{CT-1}.
//
// Precision: FP32 accumulation and state throughout; every matrix product feeding S (X = K S0, D = T Y, and
// S = e_L S + K^T (f D)) uses 3-term FP16 hi/lo splitting (hi.hi + hi.lo + lo.hi), keeping relative error vs an FP64
// recurrence near FP32 (~1e-5).
//
// LDS budget: phased shared-memory reuse overlays K/Q (two 64-dim halves with K hi+lo), T hi/lo + P, and K^T hi/lo
// (two 64-row halves) in one 16 KiB shared region, and overlays per-SG S-slices with Y/D/fD, fitting inside 35 KiB
// for form 0 (48 KiB sm_86, 64 KiB RDNA3/4 and Intel Arc) and 25 KiB for form 1.
#include "gdp_chunk.hpp"

#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/nemochonk.hpp"
#include "strata/platform/env.hpp"
#include "../kernels/xe/attn_parts.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU prefill_gdp_chunk
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace strata::prefill {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
namespace attn = kernels::xe::attn;
using attn::at;
using sycl::half;

constexpr int D = 128;       // key / query head dimension
constexpr int DH = D / 2;    // half-D streaming slice (64)
constexpr int CT = 16;       // tokens per chunk
constexpr int R = 3;         // Householder updates per token
constexpr int M = CT * R;    // 48 micro-steps per chunk
constexpr int NB_MOST = 128; // chunks per super-block (2048 tokens), halved if VRAM is tight
constexpr size_t TP_STRIDE = size_t{2} * M * M + (size_t) CT * M;   // T_hi [48x48], T_lo [48x48], P [16x48]
constexpr size_t SC_STRIDE = (size_t) (2 * CT + M);                 // e[16], f[16], beta[48]

template<typename G, typename T, mx::use U, size_t RM, size_t RN, mx::layout L, typename F>
inline void each(G sg, mx::joint_matrix<G, T, U, RM, RN, L>& c, F&& f) {
    int i = 0;
    mx::joint_matrix_apply(sg, c, [&](T& x) {
        f(x, i);
        ++i;
    });
}
#if STRATA_AMD_WMMA
template<typename F>
inline void each(sycl::sub_group, kernels::xe::wmma::C& c, F&& f) {
    for (int e = 0; e < 8; ++e) {
        float x = c.v[e];
        f(x, e);
        c.v[e] = x;
    }
}
#endif

// Runtime accumulator tile coordinate probe (one sub-group)
template<int P>
struct GdpChunkProbe {
    using Ops = typename attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, SG = Ops::SG, NE = TM * TN / SG;
    uint16_t* out;
    sycl::local_accessor<float, 1> lf;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>}; }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!attn::built(P)) {
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            for (int e = lane; e < TM * TN; e += SG) lf[e] = (float) e;
            sycl::group_barrier(sg);
            typename Ops::C c;
            Ops::load_acc(sg, c, at(lf, 0), TN);
            each(sg, c, [&](float& x, int i) {
                const int e = (int) x;
                out[lane * NE + i] = (uint16_t) ((e / TN) << 8 | (e % TN));
            });
        }
#else
        (void) it;
#endif
    }
};

// Prep kernel: one work-group of NT = 256 work-items per (chunk, head).
// Computes P [16x48] (FP16), A [48x48] (FP32), exact blockwise FP32 inverse T = (I + A)^-1 split into T_hi/T_lo
// (FP16), and scalars e[16], f[16], beta[48] (FP32).  Peak LDS = 8,608 floats (33.6 KiB).
struct GdpChunkPrep {
    static constexpr int NT = 256;
    static constexpr int KF = D + 1;    // 129
    static constexpr int AP = M + 1;    // 49
    static constexpr int UP = CT + 1;   // 17
    // Phase A (Gram): K [48][129] at 0, G[16], B[48], then Q[16][129] overlaid with A[48][49].
    // Phase B (Inverse): T[48][49] and scratch U10/U21/U20 [16][17] overlaid onto K at 0.
    static constexpr size_t O_K = 0;
    static constexpr size_t O_G = O_K + (size_t) M * KF;
    static constexpr size_t O_B = O_G + CT;
    static constexpr size_t O_Q = O_B + M;
    static constexpr size_t O_A = O_Q;
    static constexpr size_t O_T = 0;
    static constexpr size_t O_U0 = O_T + (size_t) M * AP;
    static constexpr size_t O_U1 = O_U0 + (size_t) CT * UP;
    static constexpr size_t LOCAL = O_A + (size_t) M * AP;   // 8,608 floats = 34,432 bytes
    static_assert(O_U1 + (size_t) CT * UP <= O_G, "T and U fit inside K's LDS region");
    static_assert((size_t) CT * KF <= (size_t) M * AP, "Q fits inside A's LDS region");

    const float* q_in;
    const float* k_in;
    const float* g_in;
    const float* beta_in;
    half* tp;
    float* sc;
    int H;
    int64_t t0;
    int64_t T;
    sycl::local_accessor<float, 1> lm;

    void operator()(sycl::nd_item<1> it) const {
        const int grp = (int) it.get_group(0);
        const int ch = grp / H, h = grp % H;
        const int tid = (int) it.get_local_id(0);
        const int64_t tb = t0 + (int64_t) ch * CT;
        const int64_t sb = tb * R;

        // 1. Load K [48][128], Q [16][128], cumulative log-decay G [16], and beta [48]
        for (int e = tid; e < M * D; e += NT) {
            const int s = e / D, r = e % D;
            const int64_t tok = tb + s / R;
            lm[O_K + (size_t) (s * KF + r)] = tok < T ? k_in[((size_t) (sb + s) * (size_t) H + (size_t) h) * D + r] : 0.0f;
        }
        for (int e = tid; e < CT * D; e += NT) {
            const int t = e / D, r = e % D;
            const int64_t tok = tb + t;
            lm[O_Q + (size_t) (t * KF + r)] = tok < T ? q_in[((size_t) tok * (size_t) H + (size_t) h) * D + r] : 0.0f;
        }
        if (tid == 0) {
            float gm = 0.0f;
            for (int t = 0; t < CT; ++t) {
                const int64_t tok = tb + t;
                gm += tok < T ? g_in[(size_t) tok * (size_t) H + (size_t) h] : 0.0f;
                lm[O_G + t] = gm;
            }
        }
        if (tid < M) {
            const int64_t tok = tb + tid / R;
            lm[O_B + tid] = tok < T ? beta_in[(size_t) (sb + tid) * (size_t) H + (size_t) h] : 0.0f;
        }
        sycl::group_barrier(it.get_group());

        // 2. Compute P [16][48] = exp(G[t] - G[i/3]) * (Q[t] . K[i]) for i <= 3*t + 2, else 0; write to global tp
        half* tpc = tp + ((size_t) ch * (size_t) H + (size_t) h) * TP_STRIDE;
        half* pv = tpc + size_t{2} * M * M;
        for (int e = tid; e < CT * M; e += NT) {
            const int t = e / M, i = e % M;
            float val = 0.0f;
            if (i <= t * R + (R - 1)) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const size_t qo = O_Q + (size_t) (t * KF);
                const size_t ko = O_K + (size_t) (i * KF);
                for (int r = 0; r < D; r += 4) {
                    a0 = sycl::fma(lm[qo + r + 0], lm[ko + r + 0], a0);
                    a1 = sycl::fma(lm[qo + r + 1], lm[ko + r + 1], a1);
                    a2 = sycl::fma(lm[qo + r + 2], lm[ko + r + 2], a2);
                    a3 = sycl::fma(lm[qo + r + 3], lm[ko + r + 3], a3);
                }
                const float dot = (a0 + a1) + (a2 + a3);
                val = sycl::exp(lm[O_G + t] - lm[O_G + i / R]) * dot;
            }
            pv[e] = half(val);
        }
        sycl::group_barrier(it.get_group());   // Q no longer needed; O_A overlays O_Q

        // 3. Compute strictly lower-triangular A [48][48] in FP32
        for (int e = tid; e < M * M; e += NT) {
            const int s = e / M, i = e % M;
            float val = 0.0f;
            if (i < s) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const size_t ks = O_K + (size_t) (s * KF);
                const size_t ki = O_K + (size_t) (i * KF);
                for (int r = 0; r < D; r += 4) {
                    a0 = sycl::fma(lm[ks + r + 0], lm[ki + r + 0], a0);
                    a1 = sycl::fma(lm[ks + r + 1], lm[ki + r + 1], a1);
                    a2 = sycl::fma(lm[ks + r + 2], lm[ki + r + 2], a2);
                    a3 = sycl::fma(lm[ks + r + 3], lm[ki + r + 3], a3);
                }
                const float dot = (a0 + a1) + (a2 + a3);
                val = lm[O_B + s] * sycl::exp(lm[O_G + s / R] - lm[O_G + i / R]) * dot;
            }
            lm[O_A + (size_t) (s * AP + i)] = val;
        }
        // Write scalars e[16], f[16], beta[48] while G and B are untouched
        float* scc = sc + ((size_t) ch * (size_t) H + (size_t) h) * SC_STRIDE;
        if (tid < CT) {
            const float gt = lm[O_G + tid];
            const float gl = lm[O_G + CT - 1];
            scc[tid] = sycl::exp(gt);
            scc[CT + tid] = sycl::exp(gl - gt);
        } else if (tid < CT + M) {
            const int s = tid - CT;
            scc[2 * CT + s] = lm[O_B + s];
        }
        sycl::group_barrier(it.get_group());   // K no longer needed; O_T and O_U overlay O_K

        // 4. Exact FP32 blockwise inversion of 48x48 unit lower-triangular (I + A) into T:
        //    zero T, invert 3 diagonal 16x16 blocks, then solve T10, T21, T20 via 16x16 matmuls.
        for (int e = tid; e < M * M; e += NT) lm[O_T + (size_t) ((e / M) * AP + (e % M))] = 0.0f;
        sycl::group_barrier(it.get_group());

        // 4a. Diagonal 16x16 blocks T00, T11, T22 (48 threads, one column each)
        if (tid < M) {
            const int blk = tid / CT, c = tid % CT, off = blk * CT;
            float tc[CT];
#pragma unroll
            for (int r = 0; r < CT; ++r) {
                float v = (r == c) ? 1.0f : 0.0f;
                for (int m = c; m < r; ++m)
                    v = sycl::fma(-lm[O_A + (size_t) ((off + r) * AP + (off + m))], tc[m], v);
                tc[r] = v;
                lm[O_T + (size_t) ((off + r) * AP + (off + c))] = v;
            }
        }
        sycl::group_barrier(it.get_group());

        // 4b. U0 = A10 * T00 and U1 = A21 * T11 (256 threads: one (r, c) per thread)
        const int r16 = tid / CT, c16 = tid % CT;
        {
            float s10 = 0.0f, s21 = 0.0f;
#pragma unroll
            for (int k = 0; k < CT; ++k) {
                s10 = sycl::fma(lm[O_A + (size_t) ((CT + r16) * AP + k)],
                                lm[O_T + (size_t) (k * AP + c16)], s10);
                s21 = sycl::fma(lm[O_A + (size_t) ((2 * CT + r16) * AP + (CT + k))],
                                lm[O_T + (size_t) ((CT + k) * AP + (CT + c16))], s21);
            }
            lm[O_U0 + (size_t) (r16 * UP + c16)] = s10;
            lm[O_U1 + (size_t) (r16 * UP + c16)] = s21;
        }
        sycl::group_barrier(it.get_group());

        // T10 = -T11 * U0 and T21 = -T22 * U1
        {
            float t10 = 0.0f, t21 = 0.0f;
#pragma unroll
            for (int k = 0; k <= r16; ++k) {
                t10 = sycl::fma(-lm[O_T + (size_t) ((CT + r16) * AP + (CT + k))],
                                lm[O_U0 + (size_t) (k * UP + c16)], t10);
                t21 = sycl::fma(-lm[O_T + (size_t) ((2 * CT + r16) * AP + (2 * CT + k))],
                                lm[O_U1 + (size_t) (k * UP + c16)], t21);
            }
            lm[O_T + (size_t) ((CT + r16) * AP + c16)] = t10;
            lm[O_T + (size_t) ((2 * CT + r16) * AP + (CT + c16))] = t21;
        }
        sycl::group_barrier(it.get_group());

        // 4c. U0 = A20 * T00 + A21 * T10
        {
            float s20 = 0.0f;
#pragma unroll
            for (int k = 0; k < CT; ++k) {
                s20 = sycl::fma(lm[O_A + (size_t) ((2 * CT + r16) * AP + k)],
                                lm[O_T + (size_t) (k * AP + c16)], s20);
                s20 = sycl::fma(lm[O_A + (size_t) ((2 * CT + r16) * AP + (CT + k))],
                                lm[O_T + (size_t) ((CT + k) * AP + c16)], s20);
            }
            lm[O_U0 + (size_t) (r16 * UP + c16)] = s20;
        }
        sycl::group_barrier(it.get_group());

        // T20 = -T22 * U0
        {
            float t20 = 0.0f;
#pragma unroll
            for (int k = 0; k <= r16; ++k)
                t20 = sycl::fma(-lm[O_T + (size_t) ((2 * CT + r16) * AP + (2 * CT + k))],
                                lm[O_U0 + (size_t) (k * UP + c16)], t20);
            lm[O_T + (size_t) ((2 * CT + r16) * AP + c16)] = t20;
        }
        sycl::group_barrier(it.get_group());

        // 4d. Store T_hi and T_lo to global tp
        for (int e = tid; e < M * M; e += NT) {
            const float v = lm[O_T + (size_t) ((e / M) * AP + (e % M))];
            const half hi = half(v);
            tpc[e] = hi;
            tpc[(size_t) M * M + (size_t) e] = half(v - (float) hi);
        }
    }
};

// Scan kernel, form NWI: a work-group of NW sub-groups owns CPW = NW * TN columns of head h and walks the
// super-block's chunks in order, keeping its columns of S [128][TN] in matrix accumulator registers throughout.
template<int V, int P, int NWI>
struct GdpChunkScan {
    using Ops = typename attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int NW = (V / TN) >> NWI, NT = NW * SG, CPW = NW * TN, NG = V / CPW;
    static constexpr int NE = TM * TN / SG;
    static constexpr int MT_M = M / TM, MT_Q = CT / TM, RT = D / TM, RTH = RT / 2, KTH = DH / TK, KM = M / TK;
    static constexpr int KPH = DH + 8;   // 72 halves per half-D row of K_hi, K_lo, Q
    static constexpr int MP = M + 8;     // 56 halves per row of T_hi, T_lo, P, K^T_hi, K^T_lo
    static constexpr int SP = TN + 8;    // 24 (TN=16) or 16 (TN=8)
    // Phased shared WG region [0 .. H_WG) (fits inside 35 KiB LDS with full K hi/lo split -> ~7e-7 state error):
    //   Phase 1 (X = K S0, Q S0, per 64-dim half): K_hi [48][72], K_lo [48][72], Q [16][72] -> 8,064 halves
    //   Phase 2 (D = T Y, O = e QS + P D): T_hi [48][56], T_lo [48][56], P [16][56] -> 6,272 halves
    //   Phase 3 (S = e_L S + K^T (f D), per 64-row half): K^T_hi [64][56], K^T_lo [64][56] -> 7,168 halves
    static constexpr size_t O_KHI = 0;
    static constexpr size_t O_KLO = O_KHI + (size_t) M * KPH;
    static constexpr size_t O_QH = O_KLO + (size_t) M * KPH;
    static constexpr size_t H_P1 = O_QH + (size_t) CT * KPH;

    static constexpr size_t O_THI = 0;
    static constexpr size_t O_TLO = O_THI + (size_t) M * MP;
    static constexpr size_t O_P = O_TLO + (size_t) M * MP;
    static constexpr size_t H_P2 = O_P + (size_t) CT * MP;

    static constexpr size_t O_KTHI = 0;
    static constexpr size_t O_KTLO = O_KTHI + (size_t) DH * MP;
    static constexpr size_t H_P3 = O_KTLO + (size_t) DH * MP;

    static constexpr size_t H_WG = H_P1 > H_P3 ? (H_P1 > H_P2 ? H_P1 : H_P2) : (H_P3 > H_P2 ? H_P3 : H_P2);
    // Per-SG region: overlays S_slice hi/lo [2][TK][SP] in Phase 1 with Y/D/fD hi/lo [2][M][SP] in Phases 2 & 3
    static constexpr size_t H_SG = size_t{2} * M * SP;
    static constexpr size_t H_ALL = H_WG + (size_t) NW * H_SG;
    static constexpr size_t F_ALL = SC_STRIDE;   // e[16], f[16], beta[48]
    static constexpr size_t BYTES = H_ALL * sizeof(half) + F_ALL * sizeof(float);

    static_assert(V % TN == 0 && D % TM == 0 && M % TM == 0 && CT % TM == 0 && DH % TK == 0 && M % TK == 0 &&
                  TK % TM == 0 && NW >= 1 && RT % 2 == 0,
                  "GDP chunk tile dimensions");

    float* state;
    const float* q_in;
    const float* k_in;
    const float* v_in;
    const half* tp;
    const float* sc;
    float* out;
    const uint16_t* coord;
    int H;
    int64_t t0;
    int nch;
    int64_t T;
    sycl::local_accessor<half, 1> lh;
    sycl::local_accessor<float, 1> lf;

    auto get(syclex::properties_tag) const {
        if constexpr (P == 0 || P == 1)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!attn::built(P)) {
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int g = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int tid = (int) it.get_local_id(0);
            const int h = (int) it.get_group(0) / NG;
            const int cg = (int) it.get_group(0) % NG;
            const int c0 = cg * CPW + g * TN;
            int cr[NE], cc[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                const uint16_t w = coord[lane * NE + i];
                cr[i] = w >> 8;
                cc[i] = w & 0xff;
            }
            const size_t RS = (size_t) H * V;
            float* scol = state + (size_t) h * V + (size_t) c0;
            typename Ops::C sacc[RT];
#pragma unroll
            for (int j = 0; j < RT; ++j) {
                Ops::zero(sg, sacc[j]);
                each(sg, sacc[j], [&](float& x, int i) { x = scol[(size_t) (j * TM + cr[i]) * RS + (size_t) cc[i]]; });
            }
            const size_t o_sg = H_WG + (size_t) g * H_SG;
            const size_t o_y0 = o_sg;
            const size_t o_y1 = o_sg + (size_t) M * SP;
            const float osc = sycl::rsqrt((float) D);

            for (int ch = 0; ch < nch; ++ch) {
                const int64_t tb = t0 + (int64_t) ch * CT;
                const int64_t sb = tb * R;
                const int n = (int) sycl::min((int64_t) CT, T - tb);

                const float* scc = sc + ((size_t) ch * (size_t) H + (size_t) h) * SC_STRIDE;
                for (int p = tid; p < (int) SC_STRIDE; p += NT) lf[p] = scc[p];

                // ---- Phase 1: X = K S0 (48 x TN) and QS = Q S0 (16 x TN), streamed in 2 x 64-dim halves
                typename Ops::C x[MT_M], qs[MT_Q];
#pragma unroll
                for (int m = 0; m < MT_M; ++m) Ops::zero(sg, x[m]);
#pragma unroll
                for (int m = 0; m < MT_Q; ++m) Ops::zero(sg, qs[m]);

                for (int hd = 0; hd < 2; ++hd) {
                    const int d0 = hd * DH;
                    constexpr int K4 = M * DH / 4;
                    for (int p = tid; p < K4; p += NT) {
                        const int s = p / (DH / 4), r = (p % (DH / 4)) * 4;
                        const int64_t tok = tb + s / R;
                        sycl::float4 kv(0.0f);
                        if (tok < T)
                            kv = *reinterpret_cast<const sycl::float4*>(
                                k_in + ((size_t) (sb + s) * (size_t) H + (size_t) h) * D + (size_t) (d0 + r));
                        const sycl::vec<half, 4> hi = kv.template convert<half>();
                        const sycl::vec<half, 4> lo = (kv - hi.template convert<float>()).template convert<half>();
                        const size_t dst = (size_t) (s * KPH + r);
                        for (int e = 0; e < 4; ++e) {
                            lh[O_KHI + dst + e] = hi[e];
                            lh[O_KLO + dst + e] = lo[e];
                        }
                    }
                    constexpr int Q4 = CT * DH / 4;
                    for (int p = tid; p < Q4; p += NT) {
                        const int t = p / (DH / 4), r = (p % (DH / 4)) * 4;
                        const int64_t tok = tb + t;
                        sycl::float4 qv(0.0f);
                        if (tok < T)
                            qv = *reinterpret_cast<const sycl::float4*>(
                                q_in + ((size_t) tok * (size_t) H + (size_t) h) * D + (size_t) (d0 + r));
                        const sycl::vec<half, 4> hi = qv.template convert<half>();
                        const size_t dst = O_QH + (size_t) (t * KPH + r);
                        for (int e = 0; e < 4; ++e) lh[dst + e] = hi[e];
                    }
                    sycl::group_barrier(it.get_group());

#pragma unroll
                    for (int kk = 0; kk < KTH; ++kk) {
                        const int base_j = (hd * KTH + kk) * (TK / TM);
#pragma unroll
                        for (int jj = 0; jj < TK / TM; ++jj)
                            each(sg, sacc[base_j + jj], [&](float& v, int i) {
                                const half hi = half(v);
                                const size_t off = (size_t) ((jj * TM + cr[i]) * SP + cc[i]);
                                lh[o_sg + off] = hi;
                                lh[o_sg + (size_t) TK * SP + off] = half(v - (float) hi);
                            });
                        sycl::group_barrier(sg);
                        typename Ops::Br bhi, blo;
                        Ops::load(sg, bhi, at(lh, o_sg), SP);
                        Ops::load(sg, blo, at(lh, o_sg + (size_t) TK * SP), SP);
#pragma unroll
                        for (int m = 0; m < MT_M; ++m) {
                            typename Ops::A ahi, alo;
                            Ops::load(sg, ahi, at(lh, O_KHI + (size_t) (m * TM * KPH + kk * TK)), KPH);
                            Ops::load(sg, alo, at(lh, O_KLO + (size_t) (m * TM * KPH + kk * TK)), KPH);
                            Ops::mad(sg, x[m], ahi, bhi);
                            Ops::mad(sg, x[m], ahi, blo);
                            Ops::mad(sg, x[m], alo, bhi);
                        }
#pragma unroll
                        for (int m = 0; m < MT_Q; ++m) {
                            typename Ops::A aq;
                            Ops::load(sg, aq, at(lh, O_QH + (size_t) (m * TM * KPH + kk * TK)), KPH);
                            Ops::mad(sg, qs[m], aq, bhi);
                            Ops::mad(sg, qs[m], aq, blo);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }

                // ---- Phase 2: Y = beta * (V - e * X), D = T * Y, O = e * QS + P * D, f * D
                const half* tpc = tp + ((size_t) ch * (size_t) H + (size_t) h) * TP_STRIDE;
                constexpr int T4 = M * M / 4;
                for (int p = tid; p < T4; p += NT) {
                    const int s = p / (M / 4), i = (p % (M / 4)) * 4;
                    const auto hi = *reinterpret_cast<const sycl::vec<half, 4>*>(tpc + (size_t) p * 4);
                    const auto lo = *reinterpret_cast<const sycl::vec<half, 4>*>(tpc + (size_t) M * M + (size_t) p * 4);
                    const size_t dst = (size_t) (s * MP + i);
                    for (int e = 0; e < 4; ++e) {
                        lh[O_THI + dst + e] = hi[e];
                        lh[O_TLO + dst + e] = lo[e];
                    }
                }
                constexpr int P4 = CT * M / 4;
                for (int p = tid; p < P4; p += NT) {
                    const int t = p / (M / 4), i = (p % (M / 4)) * 4;
                    const auto pv = *reinterpret_cast<const sycl::vec<half, 4>*>(tpc + size_t{2} * M * M + (size_t) p * 4);
                    const size_t dst = O_P + (size_t) (t * MP + i);
                    for (int e = 0; e < 4; ++e) lh[dst + e] = pv[e];
                }

#pragma unroll
                for (int m = 0; m < MT_M; ++m)
                    each(sg, x[m], [&](float& xv, int i) {
                        const int s = m * TM + cr[i];
                        const int t = s / R;
                        const float vv = (tb + t < T)
                                             ? v_in[((size_t) (sb + s) * (size_t) H + (size_t) h) * V + (size_t) (c0 + cc[i])]
                                             : 0.0f;
                        const float yv = lf[2 * CT + s] * (vv - lf[t] * xv);
                        const half hi = half(yv);
                        const size_t off = (size_t) (s * SP + cc[i]);
                        lh[o_y0 + off] = hi;
                        lh[o_y1 + off] = half(yv - (float) hi);
                    });
                sycl::group_barrier(it.get_group());

                typename Ops::C d[MT_M];
#pragma unroll
                for (int m = 0; m < MT_M; ++m) Ops::zero(sg, d[m]);
#pragma unroll
                for (int km = 0; km < KM; ++km) {
                    typename Ops::Br bhi, blo;
                    Ops::load(sg, bhi, at(lh, o_y0 + (size_t) (km * TK * SP)), SP);
                    Ops::load(sg, blo, at(lh, o_y1 + (size_t) (km * TK * SP)), SP);
#pragma unroll
                    for (int m = 0; m < MT_M; ++m) {
                        if (km * TK > m * TM + TM - 1) continue;
                        typename Ops::A ahi, alo;
                        Ops::load(sg, ahi, at(lh, O_THI + (size_t) (m * TM * MP + km * TK)), MP);
                        Ops::load(sg, alo, at(lh, O_TLO + (size_t) (m * TM * MP + km * TK)), MP);
                        Ops::mad(sg, d[m], ahi, bhi);
                        Ops::mad(sg, d[m], ahi, blo);
                        Ops::mad(sg, d[m], alo, bhi);
                    }
                }
                sycl::group_barrier(sg);

#pragma unroll
                for (int m = 0; m < MT_M; ++m)
                    each(sg, d[m], [&](float& v, int i) {
                        const half hi = half(v);
                        const size_t off = (size_t) ((m * TM + cr[i]) * SP + cc[i]);
                        lh[o_y0 + off] = hi;
                        lh[o_y1 + off] = half(v - (float) hi);
                    });
#pragma unroll
                for (int m = 0; m < MT_Q; ++m)
                    each(sg, qs[m], [&](float& v, int i) { v *= lf[m * TM + cr[i]]; });
                sycl::group_barrier(sg);

#pragma unroll
                for (int km = 0; km < KM; ++km) {
                    typename Ops::Br bhi, blo;
                    Ops::load(sg, bhi, at(lh, o_y0 + (size_t) (km * TK * SP)), SP);
                    Ops::load(sg, blo, at(lh, o_y1 + (size_t) (km * TK * SP)), SP);
#pragma unroll
                    for (int m = 0; m < MT_Q; ++m) {
                        typename Ops::A ap;
                        Ops::load(sg, ap, at(lh, O_P + (size_t) (m * TM * MP + km * TK)), MP);
                        Ops::mad(sg, qs[m], ap, bhi);
                        Ops::mad(sg, qs[m], ap, blo);
                    }
                }

#pragma unroll
                for (int m = 0; m < MT_Q; ++m)
                    each(sg, qs[m], [&](float& v, int i) {
                        const int t = m * TM + cr[i];
                        if (t < n)
                            out[((size_t) (tb + t) * (size_t) H + (size_t) h) * V + (size_t) (c0 + cc[i])] = v * osc;
                    });
                sycl::group_barrier(sg);

#pragma unroll
                for (int m = 0; m < MT_M; ++m)
                    each(sg, d[m], [&](float& v, int i) {
                        const int s = m * TM + cr[i];
                        const float fd = v * lf[CT + s / R];
                        const half hi = half(fd);
                        const size_t off = (size_t) (s * SP + cc[i]);
                        lh[o_y0 + off] = hi;
                        lh[o_y1 + off] = half(fd - (float) hi);
                    });
                sycl::group_barrier(it.get_group());

                // ---- Phase 3: S = e_L * S + K^T (f * D), streamed in 2 x 64-row halves of D
                const float el = lf[CT - 1];
                for (int hd = 0; hd < 2; ++hd) {
                    const int d0 = hd * DH;
                    constexpr int K4 = M * DH / 4;
                    for (int p = tid; p < K4; p += NT) {
                        const int s = p / (DH / 4), r = (p % (DH / 4)) * 4;
                        const int64_t tok = tb + s / R;
                        sycl::float4 kv(0.0f);
                        if (tok < T)
                            kv = *reinterpret_cast<const sycl::float4*>(
                                k_in + ((size_t) (sb + s) * (size_t) H + (size_t) h) * D + (size_t) (d0 + r));
                        const sycl::vec<half, 4> hi = kv.template convert<half>();
                        const sycl::vec<half, 4> lo = (kv - hi.template convert<float>()).template convert<half>();
                        for (int e = 0; e < 4; ++e) {
                            const size_t dst = (size_t) ((r + e) * MP + s);
                            lh[O_KTHI + dst] = hi[e];
                            lh[O_KTLO + dst] = lo[e];
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    const int j0 = hd * RTH;
#pragma unroll
                    for (int j = 0; j < RTH; ++j)
                        each(sg, sacc[j0 + j], [&](float& v, int) { v *= el; });

#pragma unroll
                    for (int km = 0; km < KM; ++km) {
                        typename Ops::Br bhi, blo;
                        Ops::load(sg, bhi, at(lh, o_y0 + (size_t) (km * TK * SP)), SP);
                        Ops::load(sg, blo, at(lh, o_y1 + (size_t) (km * TK * SP)), SP);
#pragma unroll
                        for (int j = 0; j < RTH; ++j) {
                            typename Ops::A ahi, alo;
                            Ops::load(sg, ahi, at(lh, O_KTHI + (size_t) (j * TM * MP + km * TK)), MP);
                            Ops::load(sg, alo, at(lh, O_KTLO + (size_t) (j * TM * MP + km * TK)), MP);
                            Ops::mad(sg, sacc[j0 + j], ahi, bhi);
                            Ops::mad(sg, sacc[j0 + j], ahi, blo);
                            Ops::mad(sg, sacc[j0 + j], alo, bhi);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
            }

#pragma unroll
            for (int j = 0; j < RT; ++j)
                each(sg, sacc[j], [&](float& x, int i) { scol[(size_t) (j * TM + cr[i]) * RS + (size_t) cc[i]] = x; });
        }
#else
        (void) it;
#endif
    }
};

struct GdpDev {
    int path = -1;
    uint16_t* coord = nullptr;
    std::vector<int> forms;
    half* tp = nullptr;
    float* sc = nullptr;
    int nb = 0;
    int cap_h = 0;
};

template<int V, int P, int NWI>
bool form_fits(sycl::queue& q) {
    using K = GdpChunkScan<V, P, NWI>;
    const sycl::device d = q.get_device();
    if (K::BYTES > d.get_info<sycl::info::device::local_mem_size>() ||
        (size_t) K::NT > d.get_info<sycl::info::device::max_work_group_size>())
        return false;
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<K>()});
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "icarus: the chunked GDP scan (form %d) does not build on this GPU (%s)\n", NWI,
                     e.what());
        return false;
    }
    return true;
}

template<int P>
uint16_t* probe(sycl::queue& q) {
    using K = GdpChunkProbe<P>;
    constexpr int n = K::SG * K::NE;
    uint16_t* dev = sycl::malloc_device<uint16_t>(n, q);
    if (dev == nullptr) return nullptr;
    std::vector<uint16_t> host(n, 0xffff);
    try {
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>(K::SG, K::SG),
                            K{dev, sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::TM * K::TN), hd)});
        });
        q.copy(dev, host.data(), n).wait();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "icarus: the chunked GDP scan's tile probe failed (%s)\n", e.what());
        sycl::free(dev, q);
        return nullptr;
    }
    std::vector<int> seen((size_t) K::TM * K::TN, 0);
    bool ok = true;
    for (uint16_t w : host) {
        const int cr = w >> 8, cc = w & 0xff;
        if (cr >= K::TM || cc >= K::TN || seen[(size_t) cr * K::TN + (size_t) cc]++ != 0) ok = false;
    }
    if (!ok) {
        sycl::free(dev, q);
        return nullptr;
    }
    return dev;
}

template<int V, int P>
void fit_forms(sycl::queue& q, GdpDev& r) {
    if (form_fits<V, P, 0>(q)) r.forms.push_back(0);
    if (form_fits<V, P, 1>(q)) r.forms.push_back(1);
    if (form_fits<V, P, 2>(q)) r.forms.push_back(2);
}

template<int V>
GdpDev& gdp_dev(sycl::queue& q, int n_heads) {
    static core::PerDevice<std::unique_ptr<GdpDev>> per_device;
    GdpDev& r = *per_device.get(q.get_device(), [&] {
        auto ptr = std::make_unique<GdpDev>();
        GdpDev& dv = *ptr;
        const sycl::device d = q.get_device();
        const int path = attn::path(d);
        std::string why = "no FP16 matrix engines this scan is written for, or XESTRATA_NO_XMX=1";
        if (path >= 0) {
            why = "too little local memory or work-group size for the prep";
            if (GdpChunkPrep::LOCAL * sizeof(float) <= d.get_info<sycl::info::device::local_mem_size>() &&
                (size_t) GdpChunkPrep::NT <= d.get_info<sycl::info::device::max_work_group_size>()) {
                dv.coord = path == 0 ? probe<0>(q) : path == 1 ? probe<1>(q) : path == 2 ? probe<2>(q) : probe<3>(q);
                why = "the matrix engines' accumulator tiles did not map one to one in the probe";
            }
        }
        if (dv.coord != nullptr) {
            switch (path) {
            case 0: fit_forms<V, 0>(q, dv); break;
            case 1: fit_forms<V, 1>(q, dv); break;
            case 2: fit_forms<V, 2>(q, dv); break;
            default: fit_forms<V, 3>(q, dv); break;
            }
            if (dv.forms.empty()) why = "too little local memory or work-group size, or the kernels did not build";
        }
        if (!dv.forms.empty()) {
            dv.path = path;
        } else {
            std::fprintf(stderr, "icarus: the chunked GDP scan is not on this GPU (%s)\n", why.c_str());
        }
        return ptr;
    });

    if (!r.forms.empty() && n_heads > r.cap_h) {
        if (r.tp != nullptr) { sycl::free(r.tp, q); r.tp = nullptr; }
        if (r.sc != nullptr) { sycl::free(r.sc, q); r.sc = nullptr; }
        r.nb = 0;
        r.cap_h = 0;
        const size_t most = q.get_device().get_info<sycl::info::device::max_mem_alloc_size>();
        for (int nb = NB_MOST; nb >= 16 && r.tp == nullptr; nb /= 2) {
            const size_t ntp = (size_t) nb * (size_t) n_heads * TP_STRIDE;
            const size_t nsc = (size_t) nb * (size_t) n_heads * SC_STRIDE;
            if (ntp * sizeof(half) > most) continue;
            try {
                r.tp = sycl::malloc_device<half>(ntp, q);
                r.sc = r.tp != nullptr ? sycl::malloc_device<float>(nsc, q) : nullptr;
            } catch (const sycl::exception&) {
                r.sc = nullptr;
            }
            if (r.sc == nullptr && r.tp != nullptr) {
                sycl::free(r.tp, q);
                r.tp = nullptr;
            }
            if (r.tp != nullptr) {
                r.nb = nb;
                r.cap_h = n_heads;
            }
        }
        if (r.tp == nullptr) {
            r.forms.clear();
            std::fprintf(stderr, "icarus: the chunked GDP scan has no room for its scratch\n");
        }
    }
    return r;
}

template<int V, int P, int NWI>
void launch_scan(sycl::queue& q, const GdpDev& dv, int n_heads, float* state, const float* q_in, const float* k_in,
                 const float* v_in, float* out, int64_t t0, int nch, int64_t T) {
    using K = GdpChunkScan<V, P, NWI>;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) n_heads * (size_t) K::NG * (size_t) K::NT, (size_t) K::NT),
                        K{state, q_in, k_in, v_in, dv.tp, dv.sc, out, dv.coord, n_heads, t0, nch, T,
                          sycl::local_accessor<half, 1>(sycl::range<1>(K::H_ALL), hd),
                          sycl::local_accessor<float, 1>(sycl::range<1>(K::F_ALL), hd)});
    });
}

template<int V, int P>
void run_path(sycl::queue& q, const GdpDev& dv, int form, int n_heads, float* state, const float* q_in,
              const float* k_in, const float* v_in, const float* g_in, const float* beta_in, float* out, int64_t T) {
    const int64_t span = (int64_t) dv.nb * CT;
    for (int64_t t0 = 0; t0 < T; t0 += span) {
        const int nch = (int) ((std::min<int64_t>(span, T - t0) + CT - 1) / CT);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>((size_t) nch * (size_t) n_heads * GdpChunkPrep::NT, GdpChunkPrep::NT),
                            GdpChunkPrep{q_in, k_in, g_in, beta_in, dv.tp, dv.sc, n_heads, t0, T,
                                         sycl::local_accessor<float, 1>(sycl::range<1>(GdpChunkPrep::LOCAL), hd)});
        });
        if (form == 0) launch_scan<V, P, 0>(q, dv, n_heads, state, q_in, k_in, v_in, out, t0, nch, T);
        else if (form == 1) launch_scan<V, P, 1>(q, dv, n_heads, state, q_in, k_in, v_in, out, t0, nch, T);
        else launch_scan<V, P, 2>(q, dv, n_heads, state, q_in, k_in, v_in, out, t0, nch, T);
    }
}

struct GdpPick {
    bool decided = false;
    int form = -1;
    int64_t min_t = INT64_MAX;
};

GdpPick& gdp_pick(sycl::queue& q) {
    static core::PerDevice<std::unique_ptr<GdpPick>> per_device;
    return *per_device.get(q.get_device(), [] { return std::make_unique<GdpPick>(); });
}

const std::vector<int> kNone;

}  // namespace

const std::vector<int>& gdp_chunk_forms(sycl::queue& q, int64_t n_heads, int64_t v_dim, int64_t r) {
    if (n_heads <= 0 || v_dim != 64 || r != R) return kNone;
    return gdp_dev<64>(q, (int) n_heads).forms;
}

void gdp_chunk_run(sycl::queue& q, int form, int64_t n_heads, int64_t v_dim, int64_t r, float* state, const float* q_in,
                   const float* k_in, const float* v_in, const float* g_in, const float* beta_in, float* out,
                   int64_t T) {
    if (T <= 0 || n_heads <= 0 || v_dim != 64 || r != R) return;
    const GdpDev& dv = gdp_dev<64>(q, (int) n_heads);
    switch (dv.path) {
    case 0: run_path<64, 0>(q, dv, form, (int) n_heads, state, q_in, k_in, v_in, g_in, beta_in, out, T); break;
    case 1: run_path<64, 1>(q, dv, form, (int) n_heads, state, q_in, k_in, v_in, g_in, beta_in, out, T); break;
    case 2: run_path<64, 2>(q, dv, form, (int) n_heads, state, q_in, k_in, v_in, g_in, beta_in, out, T); break;
    default: run_path<64, 3>(q, dv, form, (int) n_heads, state, q_in, k_in, v_in, g_in, beta_in, out, T); break;
    }
}

void gdp_prompt_scan(float* state, const float* q_in, const float* k_in, const float* v_in, const float* g_in,
                     const float* beta_in, float* out, int64_t n_heads, int64_t v_dim, int64_t r, int64_t T,
                     void* stream) {
    if (T <= 0) return;
    // XESTRATA_GDP_CHUNKED: auto (default, timed on first call >= 128 tokens), 0 (always sequential), 1 (force chunked >= 32)
    static const int mode = [] { return strata::env_auto("GDP_CHUNKED"); }();
    if (mode == 0 || v_dim != 64 || r != R || T < 32) {
        kernels::nemochonk_gdp_scan(state, q_in, k_in, v_in, g_in, beta_in, out, n_heads, v_dim, r, T, stream);
        return;
    }
    sycl::queue& q = core::Runtime::get().stream(stream);
    GdpPick& cp = gdp_pick(q);
    if (!cp.decided && mode == 1) {
        const auto& forms = gdp_chunk_forms(q, n_heads, v_dim, r);
        cp.decided = true;
        if (!forms.empty()) {
            cp.form = forms.front();
            cp.min_t = 32;
        }
    }
    if (!cp.decided && T >= 128) {
        const auto& forms = gdp_chunk_forms(q, n_heads, v_dim, r);
        if (forms.empty()) {
            cp.decided = true;
        } else {
            const int64_t n1 = std::min<int64_t>(T, 128);
            const int64_t n2 = std::min<int64_t>(T, 1024);
            const size_t ns = (size_t) D * (size_t) n_heads * (size_t) v_dim;
            const size_t no = (size_t) n2 * (size_t) n_heads * (size_t) v_dim;
            float* st = sycl::malloc_device<float>(ns, q);
            float* yo = sycl::malloc_device<float>(no, q);
            if (st != nullptr && yo != nullptr) {
                q.wait();
                auto time = [&](auto&& fn, int64_t n) {
                    double us = 0.0;
                    for (int rep = 0; rep < 2; ++rep) {
                        q.copy(state, st, ns).wait();
                        const auto t0 = std::chrono::steady_clock::now();
                        fn(n);
                        q.wait();
                        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    }
                    return us;
                };
                auto seq = [&](int64_t n) {
                    kernels::nemochonk_gdp_scan(st, q_in, k_in, v_in, g_in, beta_in, yo, n_heads, v_dim, r, n, stream);
                };
                const double s1 = time(seq, n1);
                const double s2 = (n2 > n1) ? time(seq, n2) : s1;
                double c1 = 0.0, c2 = 0.0;
                int best = -1;
                for (const int f : forms) {
                    auto chunk = [&](int64_t n) {
                        gdp_chunk_run(q, f, n_heads, v_dim, r, st, q_in, k_in, v_in, g_in, beta_in, yo, n);
                    };
                    const double b2 = time(chunk, n2);
                    if (best < 0 || b2 < c2) {
                        best = f;
                        c2 = b2;
                        c1 = (n2 > n1) ? time(chunk, n1) : b2;
                    }
                }
                cp.decided = true;
                if (best >= 0 && c2 < 0.95 * s2) {
                    cp.form = best;
                    if (n2 > n1 && c1 > s1) {
                        const double bs = (s2 - s1) / (double) (n2 - n1);
                        const double bc = (c2 - c1) / (double) (n2 - n1);
                        const double cross = bs > bc ? (double) n1 + (c1 - s1) / (bs - bc) : (double) n2;
                        cp.min_t = std::max<int64_t>(32, std::min<int64_t>(n2, (int64_t) std::ceil(cross)));
                    } else {
                        cp.min_t = 32;
                    }
                    std::fprintf(stderr, "icarus: GDP scan, %lld / %lld tokens: sequential %.0f / %.0f us, "
                                         "chunked WY (form %d) %.0f / %.0f us: chunked from %lld tokens\n",
                                 (long long) n1, (long long) n2, s1, s2, best, c1, c2, (long long) cp.min_t);
                } else {
                    // Release the chunked scratch when keeping sequential (saves ~55 MiB per GPU at H=40).
                    GdpDev& dv = gdp_dev<64>(q, (int) n_heads);
                    if (dv.tp != nullptr) { sycl::free(dv.tp, q); dv.tp = nullptr; }
                    if (dv.sc != nullptr) { sycl::free(dv.sc, q); dv.sc = nullptr; }
                    dv.nb = 0;
                    dv.cap_h = 0;
                    std::fprintf(stderr, "icarus: GDP scan, %lld tokens: sequential %.0f us, chunked WY %.0f us: "
                                         "keeping sequential\n",
                                 (long long) n2, s2, c2);
                }
            }
            if (yo != nullptr) sycl::free(yo, q);
            if (st != nullptr) sycl::free(st, q);
        }
    }
    if (cp.form >= 0 && T >= cp.min_t) {
        gdp_chunk_run(q, cp.form, n_heads, v_dim, r, state, q_in, k_in, v_in, g_in, beta_in, out, T);
    } else {
        kernels::nemochonk_gdp_scan(state, q_in, k_in, v_in, g_in, beta_in, out, n_heads, v_dim, r, T, stream);
    }
}

}  // namespace strata::prefill

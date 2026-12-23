// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/plain_prompt_nemochonk.cpp - NemoChonk's prompt in chunks of batched products (PlainModel::prompt).
//
// Follows plain_nemochonk.cpp (llama.cpp PR #35028, src/models/nemochonk.cpp; MIT License, Copyright (c) 2023-2026
// The ggml authors, see third_party/main/ggml/LICENSE), T tokens at a time: dense projections through int8 MMQ where
// supported else FP16 Gemm::native, GDP recurrence in one scan, MQA + lightning indexer (skipped completely while
// pos + 1 <= top_k), and latent MXFP4 routed experts through prompt_routed_tuned.
#include "strata/core/plain_model.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/nemochonk.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/platform/env.hpp"
#include "gdp_chunk.hpp"
#include "plain_prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace strata::core {

namespace k = strata::kernels;

namespace {
constexpr int kHC = 3;
constexpr int kBF16 = 30;
constexpr int kF32 = 0;
constexpr float kL2Eps = 1e-6f;
}  // namespace

bool PlainModel::prompt_chunks_nemochonk(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                                         std::string& err, int64_t c_begin, int64_t c_end, const float* hand_in) {
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length;
    const int64_t GH = s.ssm_n_group, GD = s.ssm_d_state, GV = s.ssm_d_inner, V = GV / GH;
    const int64_t R = s.ssm_householder_count;
    const int64_t IH = s.idx_n_head, ID = s.idx_key_length;
    const int64_t E = s.n_expert, K = s.n_expert_used, ME = s.moe_latent_size;
    const float eps = (float) s.rms_eps;
    const float ln_eps = s.norm_eps > 0 ? (float) s.norm_eps : 1e-6f;
    const float rlim = (float) s.relu_clamp;
    const k::QsaShapes qs = attn_shapes();
    strata::gpu::Stream cs = cs_;
    PromptGemm& pg = prompt_gemm();
    prefill::Gemm& gm = pg.gemm;

    static const bool dense_env = [] {
        const char* v = strata::env_get("PLAIN_DENSE_MMQ");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool dense_on = dense_env && prefill::mmq::chosen();
    auto dense = [&](const W& w, const float* x, float* y, int64_t T) {
        if (w.type == kF32) {
            k::f32_gemm_rows(x, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out, T, cs);
            return;
        }
        if (dense_on && prefill::mmq::supported(w.type) && w.n_out % 128 == 0 && w.n_in % 32 == 0) {
            prefill::mmq::quantize(x, nullptr, P.xq, w.type, w.n_in, w.n_in, T, cs);
            prefill::mmq::Product p;
            p.w = w.data; p.type = w.type; p.w_rows = w.n_out; p.w_cols = w.n_in; p.n = 1; p.xq = P.xq;
            p.bounds = P.dense_bounds; p.ids = P.identity; p.total_rows = T; p.max_rows = T;
            p.dst = y; p.ld_dst = w.n_out;
            pg.mmq.run(p, cs);
            return;
        }
        kernels::f32_to_f16_bulk(x, P.x16, T * w.n_in, cs);
        gm.native(P.x16, w.type, w.data, y, T, w.n_out, w.n_in, w.n_out);
    };

    static const bool cpu_env = [] {
        const char* v = strata::env_get("PLAIN_CPU_SHARE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const double share_setting = strata::prefill::cpu_share_setting();
    const bool cpu_share = cpu_env && share_setting != 0.0 &&
                           (share_setting > 0.0 || (split_.c > 0.0 && split_.p > 0.0)) && P.cpu_cap > 0;
    static const bool profile = strata::env_get("PROMPT_PROFILE") != nullptr;
    double stage_ms[8] = {};
    auto t_mark = std::chrono::steady_clock::now();
    auto mark = [&](int stage) {
        if (!profile) return;
        strata::gpu::stream_sync(cs);
        if (pg.xs != nullptr) strata::gpu::stream_sync(pg.xs);
        const auto now = std::chrono::steady_clock::now();
        stage_ms[stage] += std::chrono::duration<double, std::milli>(now - t_mark).count();
        t_mark = now;
    };

    PromptRouted rst;
    if (!pg.identity) {
        prefill::mmq::iota(P.identity, std::max(P.T * K, P.T), cs);
        pg.identity = true;
    }

    try {
        const int64_t L = n_moe_;
        std::vector<int32_t> routes(disp_.usage.empty() ? 0 : (size_t) (L * P.T * K));
        const int64_t c_last = std::min(n, c_end);
        if (!first())
            std::memcpy(hand_host_, hand_in, (size_t) ((c_last - c_begin) * kHC * N) * 4);
        for (int64_t c0 = c_begin; c0 < c_last; c0 += P.T) {
            const int64_t T = std::min<int64_t>(P.T, c_last - c0), p0 = pos + c0;
            float* hand = hand_host_ != nullptr ? hand_host_ + (c0 - c_begin) * kHC * N : nullptr;
            if (first()) embed_ahead(tokens + c0, T);
            for (int64_t t = 0; t < T; ++t) {
                const int32_t tok = tokens[c0 + t];
                if (tok < 0 || tok >= n_vocab_ || (first() && !embed(tok, p0 + t, P.emb + t * N))) {
                    err = "plain prompt: a token is out of the vocabulary";
                    return false;
                }
                k::qsa_step_fill(P.h_steps + t * k::kStepCount, p0 + t, qs);
            }
            P.h_dense_bounds[0] = 0;
            P.h_dense_bounds[1] = (int32_t) T;
            if (!(first() ? strata::gpu::copy_async(P.x, P.emb, (size_t) (T * N) * 4, cs)
                          : strata::gpu::copy_async(P.g_hs, hand, (size_t) (T * kHC * N) * 4, cs)) ||
                !strata::gpu::copy_async(P.steps, P.h_steps, (size_t) (T * k::kStepCount) * 4, cs) ||
                !strata::gpu::copy_async(P.dense_bounds, P.h_dense_bounds, 2 * sizeof(int32_t), cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (first()) k::nemochonk_hc_init(P.x, P.g_hs, N, T, cs);
            mark(5);

            const int64_t max_pos = p0 + T - 1;
            const bool need_indexer = max_pos + 1 > s.idx_top_k;

            for (int64_t l = lb_; l < le_; ++l) {
                const NcBlock& b = ncblocks_[(size_t) l];
                k::nemochonk_hc_read_rms(P.g_hs, b.hc_attn_read, b.attn_norm, P.hn, N, T, eps, cs);
                if (b.has_moe)
                    k::nemochonk_hc_read_rms(P.g_hs, b.hc_moe_read, b.ffn_pre_exp_norm, P.nc_shortcut, N, T, eps, cs);

                if (b.gdp) {
                    float* state = gdn_state_[(size_t) b.idx];
                    float* conv = gdn_conv_[(size_t) b.idx];
                    const int64_t qdim = GH * GD, kdim = qdim * R, vdim = GV * R, ch = qdim + kdim + vdim;
                    const int64_t hq = qdim * (s.ssm_d_conv - 1), hk = kdim * (s.ssm_d_conv - 1);
                    if (b.gdp_all.data != nullptr) {   // (two types: the prompt's products stay one a matrix)
                        const int64_t qkvo_str = ch + GV;
                        const int64_t ab_str = GH + GH * R;
                        dense(b.gdp_qkvo, P.hn, P.nc_gdp_proj, T);
                        dense(b.gdp_ab, P.hn, P.nc_ab, T);
                        k::nemochonk_gdp_conv_split(P.nc_gdp_proj, qkvo_str, conv, b.conv1d, P.nc_qc, P.nc_kc, P.nc_vc,
                                                    qdim, kdim, vdim, T, cs);
                        k::nemochonk_gdp_prep(P.nc_qc, P.nc_kc, P.nc_ab, b.dt, b.a, (float) s.ssm_decay_min, P.nc_gate,
                                              P.nc_ab + GH, GH, R, kL2Eps, T, cs, ab_str, ab_str, P.nc_beta);
                        prefill::gdp_prompt_scan(state, P.nc_qc, P.nc_kc, P.nc_vc, P.nc_gate, P.nc_beta, P.nc_o, GH, V,
                                                 R, T, cs);
                        k::nemochonk_gdp_out(P.nc_o, P.nc_gdp_proj + ch, b.o_norm, eps, P.nc_oy, GH, V, T, cs,
                                             qkvo_str);
                    } else {
                        dense(b.q, P.hn, P.nc_q, T);
                        dense(b.k, P.hn, P.nc_k, T);
                        dense(b.v, P.hn, P.nc_v, T);
                        dense(b.ogate, P.hn, P.nc_ogate, T);
                        dense(b.alpha, P.hn, P.nc_alpha, T);
                        dense(b.beta, P.hn, P.nc_beta, T);
                        const float* cw_q = b.conv1d;
                        const float* cw_k = cw_q + qdim * s.ssm_d_conv;
                        const float* cw_v = cw_k + kdim * s.ssm_d_conv;
                        k::glm5_kda_conv(P.nc_q, conv, cw_q, P.nc_qc, qdim, T, true, cs);
                        k::glm5_kda_conv(P.nc_k, conv + hq, cw_k, P.nc_kc, kdim, T, true, cs);
                        k::glm5_kda_conv(P.nc_v, conv + hq + hk, cw_v, P.nc_vc, vdim, T, true, cs);
                        k::nemochonk_gdp_prep(P.nc_qc, P.nc_kc, P.nc_alpha, b.dt, b.a, (float) s.ssm_decay_min,
                                              P.nc_gate, P.nc_beta, GH, R, kL2Eps, T, cs);
                        prefill::gdp_prompt_scan(state, P.nc_qc, P.nc_kc, P.nc_vc, P.nc_gate, P.nc_beta, P.nc_o, GH, V,
                                                 R, T, cs);
                        k::nemochonk_gdp_out(P.nc_o, P.nc_ogate, b.o_norm, eps, P.nc_oy, GH, V, T, cs);
                    }
                    dense(b.o, P.nc_oy, P.mix, T);
                    mark(0);
                } else {
                    const size_t d = (size_t) b.idx;
                    const int64_t mqa_tot = NH * HD + 2 * HD + ID;
                    const float *mqp = P.nc_mq, *mkp = P.nc_mk, *mvp = P.nc_mv, *ikp = P.nc_ik;
                    int64_t mqa_str = 0;
                    if (b.mqa_all.data != nullptr) {
                        dense(b.mqa_all, P.hn, P.nc_mqa_proj, T);
                        mqp = P.nc_mqa_proj;
                        mkp = mqp + NH * HD;
                        mvp = mkp + HD;
                        ikp = mvp + HD;
                        mqa_str = mqa_tot;
                    } else {
                        dense(b.mq, P.hn, P.nc_mq, T);
                        dense(b.mk, P.hn, P.nc_mk, T);
                        dense(b.mv, P.hn, P.nc_mv, T);
                        dense(b.idx_k, P.hn, P.nc_ik, T);
                    }
                    k::nemochonk_kv_store(mkp, mvp, P.steps, T, HD, nc_k_cache_[d], nc_v_cache_[d], cs, mqa_str);
                    k::nemochonk_idx_append(ikp, b.idx_k_norm, b.idx_k_norm_b, ln_eps, P.steps, T, nc_idx_cache_[d],
                                            cs, mqa_str);
                    if (need_indexer) {
                        k::f32_gemm_rows(P.hn, N, b.idx_proj, P.nc_iw, IH, N, IH, T, cs);
                        k::scale_inplace(P.nc_iw, T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
                        k::nemochonk_layer_norm(P.hn, b.idx_q_norm, b.idx_q_norm_b, ln_eps, P.nc_iq_in, N, T, cs);
                        dense(b.idx_q_b, P.nc_iq_in, P.nc_iq, T);
                        const int64_t score_batch = 64;
                        for (int64_t t0 = 0; t0 < T; t0 += score_batch) {
                            const int64_t tb = std::min<int64_t>(score_batch, T - t0);
                            const int64_t lim = p0 + t0 + tb;
                            k::nemochonk_idx_scores(nc_idx_cache_[d], P.nc_iq + t0 * IH * ID, P.nc_iw + t0 * IH,
                                                    (int) IH, P.steps + t0 * k::kStepCount, tb, opt_.max_cells, lim,
                                                    (int) s.idx_top_k, P.nc_scores, cs);
                            k::nemochonk_idx_topk(P.nc_scores, P.steps + t0 * k::kStepCount, tb, opt_.max_cells,
                                                  (int) s.idx_top_k, P.nc_ids + t0 * s.idx_top_k, cs);
                        }
                    }
                    k::nemochonk_mqa_attn(mqp, nc_k_cache_[d], nc_v_cache_[d], P.nc_ids, (int) s.idx_top_k, P.steps,
                                          (int) NH, HD, 1.0f / std::sqrt((float) HD), T, P.nc_mqa_out, cs, mqa_str);
                    dense(b.mo, P.nc_mqa_out, P.mix, T);
                    mark(1);
                }
                k::nemochonk_hc_write(P.g_hs, b.hc_attn_mix, b.hc_attn_write, P.mix, N, T, cs);

                if (b.has_dense_ffn) {
                    const int64_t FW = b.ffn_up.n_out;
                    k::nemochonk_hc_read_rms(P.g_hs, b.hc_ffn_read, b.ffn_norm, P.hn, N, T, eps, cs);
                    dense(b.ffn_up, P.hn, P.nc_ffu, T);
                    k::nemochonk_relu_clamp_sqr(P.nc_ffu, P.nc_ffu, T * FW, rlim, cs);
                    dense(b.ffn_down, P.nc_ffu, P.mix, T);
                    k::nemochonk_hc_write(P.g_hs, b.hc_ffn_mix, b.hc_ffn_write, P.mix, N, T, cs);
                    mark(4);
                } else if (b.has_moe) {
                    const int64_t ml = s.moe_index(l);
                    const int64_t FW = b.ffn_up.n_out;
                    // Shared expert from post-attention stream (uses P.mix as normed input so P.hn can hold latent)
                    k::nemochonk_hc_read_rms(P.g_hs, b.hc_ffn_read, b.ffn_norm, P.mix, N, T, eps, cs);
                    dense(b.ffn_up, P.mix, P.nc_ffu, T);
                    k::nemochonk_relu_clamp_sqr(P.nc_ffu, P.nc_ffu, T * FW, rlim, cs);
                    dense(b.ffn_down, P.nc_ffu, P.shared, T);
                    // Router and latent_down from pre-attention shortcut; store latent in P.hn for prompt_routed_tuned
                    k::f32_gemm_rows(P.nc_shortcut, N, b.router, P.rlog, E, N, E, T, cs);
                    const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
                    k::glm5_router_sigmoid(P.rlog, b.router_b, (int) T, (int) E, (int) K, s.expert_weights_norm, scale,
                                           P.ids, P.w, cs, s.router_bias_on_logits);
                    dense(b.latent_down, P.nc_shortcut, P.hn, T);
                    if (P.f16) kernels::f32_to_f16_bulk(P.hn, P.x16, T * ME, cs);
                    if (!prompt_routed_tuned(ml, T, cpu_share,
                                             routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                             [&](int stage) { mark(stage == 1 ? 2 : 3); }, rst, err))
                        return false;
                    k::native_moe_combine_multi(P.parts, P.w, nullptr, P.nc_lat_out, ME, K, (int) T, cs);
                    k::native_qsa_rms_norm_weighted(P.nc_lat_out, b.routed_norm, P.nc_lat_in, (int) ME, (int) T, eps, cs);
                    dense(b.latent_up, P.nc_lat_in, P.moe_out, T);
                    k::add_inplace(P.moe_out, P.shared, T * N, cs);
                    k::nemochonk_hc_write(P.g_hs, b.hc_ffn_mix, b.hc_ffn_write, P.moe_out, N, T, cs);
                    mark(4);
                }
                tap_rows(l, P.g_hs, kHC, T, p0, false, cs);
            }
            if (!prompt_taps_deliver(ptap_dev_, T, p0, cs, err)) return false;
            if (!last() && !strata::gpu::copy_async(hand, P.g_hs, (size_t) (T * kHC * N) * 4, cs)) {
                err = std::string("plain prompt: the rows to the next GPU: ") + strata::gpu::last_error();
                return false;
            }
            const bool mtp_chunk = has_mtp_ && p0 + T < opt_.max_cells;
            const int64_t hrows = mtp_chunk ? T : 1;
            if (last() && (mtp_chunk || c0 + T >= n))
                k::nemochonk_hc_read_rms(P.g_hs + (T - hrows) * kHC * N, nc_head_read_, out_norm_, P.hn, N, hrows, eps, cs);
            if (last() && c0 + T >= n) {
                const float* last_row = P.hn + (hrows - 1) * N;
                if (head_.type == kBF16) {
                    k::bf16_gemv_fp32_mmvf_multi(last_row, head_.n_in, static_cast<const uint16_t*>(head_.data), logits_,
                                                 head_.n_out, head_.n_in, head_.n_out, 1, cs);
                } else if (head_.type == kF32) {
                    k::f32_gemv_fp32_mmvf_multi(last_row, head_.n_in, static_cast<const float*>(head_.data), logits_,
                                                head_.n_out, head_.n_in, head_.n_out, 1, cs);
                } else {
                    k::native_quantize_q8_1(last_row, xq_, head_.n_in, 1, cs);
                    k::native_mmvq(head_.type, head_.data, xq_, logits_, head_.n_in, head_.n_out, 1, cs);
                }
                pick(logits_, 1, p0 + T - 1, m_out_, cs);
                if (mtp_chunk && !strata::gpu::copy_async(mtp_h_, last_row, (size_t) N * 4, cs)) {
                    err = std::string("plain prompt: the MTP layer's input: ") + strata::gpu::last_error();
                    return false;
                }
            }
            if (mtp_chunk) {
                const NcBlock& b = ncmtp_;
                const size_t d = (size_t) b.idx;
                // Exact llama.cpp DRAFT_MTP pairing: pos 0 pairs token[0] with h = 0; pos p > 0 pairs token[p] with
                // trunk_h[p - 1] (for chunk c0 > 0, row 0 uses the previous chunk's last trunk row saved in mtp_h_).
                if (!strata::gpu::stream_sync(cs)) {
                    err = std::string("plain prompt: ") + strata::gpu::last_error();
                    return false;
                }
                if (c0 == 0 && p0 == 0) {
                    if (!strata::gpu::memset(P.mix, 0, (size_t) N * 4)) {
                        err = std::string("plain prompt: MTP zero h0: ") + strata::gpu::last_error();
                        return false;
                    }
                    if (T > 1)
                        k::native_qsa_rms_norm_weighted(P.hn, mtp_hnorm_, P.mix + N, (int) N, (int) (T - 1), eps, cs);
                } else {
                    k::native_qsa_rms_norm_weighted(mtp_h_, mtp_hnorm_, P.mix, (int) N, 1, eps, cs);
                    if (T > 1)
                        k::native_qsa_rms_norm_weighted(P.hn, mtp_hnorm_, P.mix + N, (int) N, (int) (T - 1), eps, cs);
                }
                if (c0 + T < n && !strata::gpu::copy_async(mtp_h_, P.hn + (T - 1) * N, (size_t) N * 4, cs)) {
                    err = std::string("plain prompt: MTP carry h: ") + strata::gpu::last_error();
                    return false;
                }
                for (int64_t t = 0; t < T; ++t) {
                    if (!embed(tokens[c0 + t], p0 + t, P.emb + t * N)) {
                        err = "plain prompt: a token is out of the vocabulary";
                        return false;
                    }
                    k::qsa_step_fill(P.h_steps + t * k::kStepCount, p0 + t, qs);
                }
                if (!strata::gpu::copy_async(P.x, P.emb, (size_t) (T * N) * 4, cs) ||
                    !strata::gpu::copy_async(P.steps, P.h_steps, (size_t) (T * k::kStepCount) * 4, cs)) {
                    err = std::string("plain prompt: MTP staging: ") + strata::gpu::last_error();
                    return false;
                }
                k::native_qsa_rms_norm_weighted(P.x, mtp_enorm_, P.hn, (int) N, (int) T, eps, cs);
                k::concat_rows(P.nc_ffu, P.hn, P.mix, N, T, cs);
                dense(mtp_eh_, P.nc_ffu, P.x, T);
                k::native_qsa_rms_norm_weighted(P.x, b.attn_norm, P.hn, (int) N, (int) T, eps, cs);
                dense(b.mk, P.hn, P.nc_mk, T);
                dense(b.mv, P.hn, P.nc_mv, T);
                dense(b.idx_k, P.hn, P.nc_ik, T);
                k::nemochonk_kv_store(P.nc_mk, P.nc_mv, P.steps, T, HD, nc_k_cache_[d], nc_v_cache_[d], cs);
                k::nemochonk_idx_append(P.nc_ik, b.idx_k_norm, b.idx_k_norm_b, ln_eps, P.steps, T, nc_idx_cache_[d], cs);
            }
            mark(6);
            if (!routes.empty()) {
                for (int64_t ml : trunk_layers_)
                    for (int64_t i = 0; i < T * K; ++i)
                        ++prompt_routed_[(size_t) (ml * E + routes[(size_t) (ml * P.T * K + i)])];
            }
            if (prompt_progress_ && c_begin == 0 && c_end >= n) prompt_progress_(c0 + T, n);
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: ") + e.what();
        return false;
    }
    mark(7);
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: ") + strata::gpu::last_error();
        return false;
    }
    if (c_end < n) return true;
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    if (profile)
        std::fprintf(stderr, "icarus plain: NemoChonk prompt of %lld tokens: GDP %.1f ms, MQA %.1f, grouping %.1f, "
                             "experts %.1f, FFN %.1f, staging %.1f, head %.1f, rest %.1f; missed %lld, CPU %lld (%lld rows)\n",
                     (long long) n, stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[5],
                     stage_ms[6], stage_ms[7], (long long) rst.miss_n, (long long) rst.cpu_n, (long long) rst.cpu_rows);
    mtp_h_set_ = has_mtp_ && pos + n < opt_.max_cells;   // the trunk's last row is in mtp_h_ for spec_start
    if (!last()) return true;
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt: reading the logits failed";
        return false;
    }
    return true;
}

}  // namespace strata::core

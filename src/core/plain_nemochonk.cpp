// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_nemochonk.cpp - NemoChonk (Mistral 5) in PlainModel (plain_model.hpp).
//
// The block follows llama.cpp's nemochonk graph (PR #35028, src/models/nemochonk.cpp; MIT License, Copyright (c)
// 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE) step for step:
//
//   streams:  3 copies of the embedding (nemochonk_hc_init); before mixer / FFN / pre-attention MoE shortcut,
//             static weighted sum + RMSNorm (nemochonk_hc_read_rms); after each, static 3x3 mix + write
//             (nemochonk_hc_write); head reads hc_head_read + output_norm.
//   GDP:      q, k (3x), v (3x) through depthwise conv1d (k=4) + SiLU, L2 norm on q and k; beta = sigmoid(ssm_beta),
//             g = clamp(softplus(ssm_alpha + dt_bias) * ssm_a, decay_min, 0); rank-3 Householder delta rule
//             (decay on update 0, readout on update 2); gate-first o * silu(attn_gate) -> per-head RMSNorm * ssm_norm
//             -> attn_output.
//   MQA:      NoPE 16Q/1KV head_dim=256 attention with per-token lightning indexer (4 heads x 128, top-k 2048);
//             dense over 0..pos while pos + 1 <= top_k, sparse over top-k selected cells above.
//   FFN:      none, dense clamped-ReLU^2 (ffn_up -> ffn_down), or latent MoE (pre-attention shortcut -> sigmoid
//             router + latent_down [768] -> 10 of 512 MXFP4 ungated clamped-ReLU^2 experts -> routed_norm ->
//             latent_up + shared clamped-ReLU^2 expert from post-attention stream).
//
// Chunked prefill lives in src/prefill/plain_prompt_nemochonk.cpp.
#include "strata/core/plain_model.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/nemochonk.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/swiglu_clamp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kHC = 3;
constexpr int kBF16 = 30;
constexpr int kF32 = 0;
constexpr float kL2Eps = 1e-6f;

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

}  // namespace

bool PlainModel::load_ncblock(const GgufModel& m, int64_t l, NcBlock& b, std::string& err) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const int64_t NH = s.n_head, HD = s.key_length;
    const int64_t GH = s.ssm_n_group, GD = s.ssm_d_state, GV = s.ssm_d_inner;
    const int64_t R = s.ssm_householder_count;
    const int64_t IH = s.idx_n_head, ID = s.idx_key_length;
    const int64_t ME = s.moe_latent_size;
    const std::string p = "blk." + std::to_string(l) + ".";
    auto bad = [&](const char* what) {
        err = "plain model: NemoChonk block " + std::to_string(l) + "'s " + what + " have unexpected shapes";
        return false;
    };
    if (!upload_f32(m, p + "attn_norm.weight", N, b.attn_norm, err) ||
        !upload_f32(m, p + "hc_attn_read.weight", kHC, b.hc_attn_read, err) ||
        !upload_f32(m, p + "hc_attn_write.weight", kHC, b.hc_attn_write, err) ||
        !upload_f32(m, p + "hc_attn_mix.weight", kHC * kHC, b.hc_attn_mix, err))
        return false;

    if (b.gdp) {
        const int64_t qdim = GH * GD;
        const int64_t ch = qdim + R * (qdim + GV);
        if (!upload(m, p + "attn_q.weight", b.q, err) || !upload(m, p + "attn_k.weight", b.k, err) ||
            !upload(m, p + "attn_v.weight", b.v, err) || !upload(m, p + "attn_output.weight", b.o, err) ||
            !upload(m, p + "attn_gate.weight", b.ogate, err) || !upload(m, p + "ssm_alpha.weight", b.alpha, err) ||
            !upload(m, p + "ssm_beta.weight", b.beta, err) ||
            !upload_f32(m, p + "ssm_conv1d.weight", (uint64_t) (ch * s.ssm_d_conv), b.conv1d, err) ||
            !upload_f32(m, p + "ssm_a.weight", (uint64_t) GH, b.a, err) ||
            !upload_f32(m, p + "ssm_dt.bias", (uint64_t) GH, b.dt, err) ||
            !upload_f32(m, p + "ssm_norm.weight", (uint64_t) GV, b.o_norm, err))
            return false;
        if ((uint64_t) b.q.n_in != N || b.q.n_out != qdim || (uint64_t) b.k.n_in != N || b.k.n_out != qdim * R ||
            (uint64_t) b.v.n_in != N || b.v.n_out != GV * R || b.o.n_in != GV || (uint64_t) b.o.n_out != N ||
            (uint64_t) b.ogate.n_in != N || b.ogate.n_out != GV || (uint64_t) b.alpha.n_in != N ||
            b.alpha.n_out != GH || (uint64_t) b.beta.n_in != N || b.beta.n_out != GH * R)
            return bad("GDP projections");
    } else {
        if (!upload(m, p + "attn_q.weight", b.mq, err) || !upload(m, p + "attn_k.weight", b.mk, err) ||
            !upload(m, p + "attn_v.weight", b.mv, err) || !upload(m, p + "attn_output.weight", b.mo, err) ||
            !upload(m, p + "indexer.attn_q_b.weight", b.idx_q_b, err) ||
            !upload(m, p + "indexer.attn_k.weight", b.idx_k, err) ||
            !upload_f32(m, p + "indexer.q_norm.weight", N, b.idx_q_norm, err) ||
            !upload_f32(m, p + "indexer.q_norm.bias", N, b.idx_q_norm_b, err) ||
            !upload_f32(m, p + "indexer.k_norm.weight", (uint64_t) ID, b.idx_k_norm, err) ||
            !upload_f32(m, p + "indexer.k_norm.bias", (uint64_t) ID, b.idx_k_norm_b, err) ||
            !upload_f32(m, p + "indexer.proj.weight", N * (uint64_t) IH, b.idx_proj, err))
            return false;
        if ((uint64_t) b.mq.n_in != N || b.mq.n_out != NH * HD || (uint64_t) b.mk.n_in != N || b.mk.n_out != HD ||
            (uint64_t) b.mv.n_in != N || b.mv.n_out != HD || b.mo.n_in != NH * HD || (uint64_t) b.mo.n_out != N ||
            (uint64_t) b.idx_q_b.n_in != N || b.idx_q_b.n_out != IH * ID || (uint64_t) b.idx_k.n_in != N ||
            b.idx_k.n_out != ID)
            return bad("MQA/indexer projections");
    }

    if (!b.has_dense_ffn && !b.has_moe) return true;

    if (!upload_f32(m, p + "ffn_norm.weight", N, b.ffn_norm, err) ||
        !upload_f32(m, p + "hc_ffn_read.weight", kHC, b.hc_ffn_read, err) ||
        !upload_f32(m, p + "hc_ffn_write.weight", kHC, b.hc_ffn_write, err) ||
        !upload_f32(m, p + "hc_ffn_mix.weight", kHC * kHC, b.hc_ffn_mix, err))
        return false;

    if (b.has_dense_ffn) {
        const int64_t FW = s.layer_n_ff(l);
        if (!upload(m, p + "ffn_up.weight", b.ffn_up, err) || !upload(m, p + "ffn_down.weight", b.ffn_down, err))
            return false;
        if ((uint64_t) b.ffn_up.n_in != N || b.ffn_up.n_out != FW || b.ffn_down.n_in != FW ||
            (uint64_t) b.ffn_down.n_out != N)
            return bad("dense FFN");
    } else {
        const int64_t FW = s.n_ff_exp;
        if (!upload_f32(m, p + "hc_moe_read.weight", kHC, b.hc_moe_read, err) ||
            !upload_f32(m, p + "ffn_pre_exp_norm.weight", N, b.ffn_pre_exp_norm, err) ||
            !upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err) ||
            !upload_f32(m, p + "exp_probs_b.bias", E, b.router_b, err) ||
            !upload(m, p + "ffn_latent_down.weight", b.latent_down, err) ||
            !upload(m, p + "ffn_latent_up.weight", b.latent_up, err) ||
            !upload_f32(m, p + "ffn_routed_norm.weight", (uint64_t) ME, b.routed_norm, err) ||
            !upload(m, p + "ffn_up_shexp.weight", b.ffn_up, err) ||
            !upload(m, p + "ffn_down_shexp.weight", b.ffn_down, err))
            return false;
        if ((uint64_t) b.latent_down.n_in != N || b.latent_down.n_out != ME || b.latent_up.n_in != ME ||
            (uint64_t) b.latent_up.n_out != N || (uint64_t) b.ffn_up.n_in != N || b.ffn_up.n_out != FW ||
            b.ffn_down.n_in != FW || (uint64_t) b.ffn_down.n_out != N)
            return bad("MoE/shared FFN");
    }
    return true;
}

bool PlainModel::load_nemochonk(std::string& err) {
    const ModelSpec& s = spec_;
    nemochonk_ = true;
    if (opt_.kv_int8 || opt_.kv_q4 != 0 || opt_.kv_tcq != 0) {
        err = "plain model: --kv int8, q4_0, k8v4, tcq4 and tcq5 are not available for NemoChonk yet (use fp16)";
        return false;
    }
    if (s.hc != kHC || s.ssm_d_state != 128 || s.ssm_d_conv != 4 || s.ssm_householder_count != 3 ||
        s.key_length != 256 || s.idx_key_length != 128 || s.n_expert_used > 15 ||
        s.gating != ExpertGating::Sigmoid || s.moe_latent_size % 256 != 0 || s.n_embd % 256 != 0) {
        err = "plain model: a NemoChonk shape this engine's kernels are not built for";
        return false;
    }
    step_form_.fix(0);
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }

    k::expert_swiglu_set_limit(0.0f);
    k::expert_relu_set_clamp((float) s.relu_clamp);

    const GgufModel& m = *model_;
    if (!load_embedding(err)) return false;
    if (last()) {
        if (!upload(m, "output.weight", head_, err) ||
            !upload_f32(m, "output_norm.weight", (uint64_t) s.n_embd, out_norm_, err) ||
            !upload_f32(m, "hc_head_read.weight", kHC, nc_head_read_, err))
            return false;
        if (head_.n_in != s.n_embd || head_.n_out != n_vocab_) {
            err = "plain model: output.weight has unexpected shape";
            return false;
        }
    }

    ncblocks_.resize((size_t) s.n_layer);
    int64_t n_gdp = 0, n_mqa = 0;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        NcBlock& b = ncblocks_[(size_t) l];
        b.gdp = s.recurrent[(size_t) l];
        b.has_dense_ffn = s.layer_n_ff(l) > 0;
        b.has_moe = s.layer_routes(l);
        b.idx = b.gdp ? n_gdp++ : n_mqa++;
        if (l >= lb_ && l < le_ && !load_ncblock(m, l, b, err)) return false;
    }
    if (n_mqa == 0) { err = "plain model: NemoChonk has no MQA attention block"; return false; }
    if (!setup_taps(err)) return false;
    if (!tune_uploaded(err)) return false;

    const int64_t GH = s.ssm_n_group, GD = s.ssm_d_state, GV = s.ssm_d_inner, V = GV / GH;
    const int64_t R = s.ssm_householder_count;
    const int64_t qdim = GH * GD, ch = qdim + R * (qdim + GV);
    const int64_t HD = s.key_length, ID = s.idx_key_length, cells = opt_.max_cells;
    state_bytes_ = (size_t) (GH * GD * V) * 4;
    conv_bytes_ = (size_t) (ch * (s.ssm_d_conv - 1)) * 4;

    auto mine = [&](bool gdp, int64_t idx) {
        for (int64_t l = lb_; l < le_; ++l)
            if (ncblocks_[(size_t) l].gdp == gdp && ncblocks_[(size_t) l].idx == idx) return true;
        return false;
    };
    gdn_state_.assign((size_t) n_gdp, nullptr);
    gdn_conv_.assign((size_t) n_gdp, nullptr);
    for (int64_t i = 0; i < n_gdp; ++i) {
        if (!mine(true, i)) continue;
        float *st = nullptr, *cv = nullptr;
        if (!strata::gpu::alloc_device(&st, state_bytes_) || !strata::gpu::alloc_device(&cv, conv_bytes_)) {
            err = "plain model: no VRAM for the GDP states";
            return false;
        }
        allocs_.push_back(st);
        allocs_.push_back(cv);
        gdn_state_[(size_t) i] = st;
        gdn_conv_[(size_t) i] = cv;
    }
    if (opt_.draft_windows > 0) {
        n_snap_ = std::min({opt_.draft_windows, opt_.max_t - 1, k::kGlm5MaxSnaps});
        gdn_snap_.assign(gdn_state_.size(), {});
        conv_snap_.assign(gdn_state_.size(), {});
        for (size_t g = 0; g < gdn_state_.size(); ++g)
            for (int t = 0; t < n_snap_ && gdn_state_[g] != nullptr; ++t) {
                float *st = nullptr, *cv = nullptr;
                if (!strata::gpu::alloc_device(&st, state_bytes_) || !strata::gpu::alloc_device(&cv, conv_bytes_)) {
                    strata::gpu::free(st);
                    err = "plain model: no VRAM for GDP rollback snapshots";
                    return false;
                }
                gdn_snap_[g].push_back(st);
                conv_snap_[g].push_back(cv);
            }
    }

    nc_k_cache_.assign((size_t) n_mqa, nullptr);
    nc_v_cache_.assign((size_t) n_mqa, nullptr);
    nc_idx_cache_.assign((size_t) n_mqa, nullptr);
    for (int64_t i = 0; i < n_mqa; ++i) {
        if (!mine(false, i)) continue;
        uint16_t *kc = nullptr, *vc = nullptr, *ic = nullptr;
        if (!strata::gpu::alloc_device(&kc, (size_t) (cells * HD) * 2) ||
            !strata::gpu::alloc_device(&vc, (size_t) (cells * HD) * 2) ||
            !strata::gpu::alloc_device(&ic, (size_t) (cells * ID) * 2)) {
            err = "plain model: no VRAM for the MQA/indexer caches (" + std::to_string(cells) + " cells)";
            return false;
        }
        allocs_.push_back(kc);
        allocs_.push_back(vc);
        allocs_.push_back(ic);
        nc_k_cache_[(size_t) i] = kc;
        nc_v_cache_[(size_t) i] = vc;
        nc_idx_cache_[(size_t) i] = ic;
    }

    const uint64_t T = (uint64_t) opt_.max_t, N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const uint64_t K = (uint64_t) s.n_expert_used, NH = (uint64_t) s.n_head, ME = (uint64_t) s.moe_latent_size;
    const uint64_t IH = (uint64_t) s.idx_n_head, FW = (uint64_t) std::max<int64_t>(s.n_ff, s.n_ff_exp);
    hand_w_ = kHC * s.n_embd;
    if (!mapped(T * N * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * k::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) ||
        !mapped(T * (NH + 1) * 4, (void**) &h_pos_, (void**) &m_pos_) ||
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        (!first() && !mapped(T * kHC * N * 4, (void**) &h_in_, (void**) &m_in_)) ||
        (!last() && !mapped(T * kHC * N * 4, (void**) &h_hand_, (void**) &m_hand_))) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    const size_t xq = std::max({k::native_q8_1_bytes((int) N, (int) T),
                                k::native_q8_1_bytes((int) FW, (int) T),
                                k::native_q8_1_bytes((int) (NH * (uint64_t) HD), (int) T),
                                k::native_q8_1_bytes((int) GV, (int) T),
                                k::native_q8_1_bytes((int) ME, (int) T)});
    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    const uint64_t UQ = T * (uint64_t) qdim, UK = UQ * (uint64_t) R, UV = T * (uint64_t) (GV * R);
    if (!dev(&step_, T * k::kStepCount * 4) || !dev(&x_, T * N * 4) || !dev(&hn_, T * N * 4) ||
        !dev(&mix_, T * N * 4) || !dev(&g_xq_, xq) || !dev(&g_hs_, T * kHC * N * 4) ||
        !dev(&nc_shortcut_, T * N * 4) || !dev(&nc_lat_in_, T * ME * 4) || !dev(&nc_lat_out_, T * ME * 4) ||
        // GDP
        !dev(&g_q_, UQ * 4) || !dev(&g_k_, UK * 4) || !dev(&g_v_, UV * 4) ||
        !dev(&g_qc_, UQ * 4) || !dev(&g_kc_, UK * 4) || !dev(&g_vc_, UV * 4) ||
        !dev(&nc_alpha_, T * (uint64_t) GH * 4) || !dev(&g_gate_, T * (uint64_t) GH * 4) ||
        !dev(&g_beta_, T * (uint64_t) (GH * R) * 4) || !dev(&nc_ogate_, T * (uint64_t) GV * 4) ||
        !dev(&g_o_, T * (uint64_t) GV * 4) || !dev(&g_oy_, T * (uint64_t) GV * 4) ||
        // MQA + indexer
        !dev(&nc_mq_, T * NH * (uint64_t) HD * 4) || !dev(&nc_mk_, T * (uint64_t) HD * 4) ||
        !dev(&nc_mv_, T * (uint64_t) HD * 4) || !dev(&nc_mqa_out_, T * NH * (uint64_t) HD * 4) ||
        !dev(&nc_iq_in_, T * N * 4) || !dev(&g_iq_, T * IH * (uint64_t) ID * 4) ||
        !dev(&g_ik_, T * (uint64_t) ID * 4) || !dev(&g_iw_, T * IH * 4) ||
        !dev(&g_scores_, T * (uint64_t) cells * 4) || !dev(&g_ids_, T * (uint64_t) s.idx_top_k * 4) ||
        // FFN + head
        !dev(&g_ffu_, T * FW * 4) || !dev(&rlog_, T * E * 4) || !dev(&ids_, T * K * 4) ||
        !dev(&w_, T * K * 4) || !dev(&shared_, T * N * 4) || !dev(&moe_out_, T * N * 4) ||
        !dev(&logits_, T * (uint64_t) n_vocab_ * 4)) {
        err = "plain model: no VRAM for NemoChonk's window buffers";
        return false;
    }
    xq_ = g_xq_;
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    setup_int2();
    if (!open_experts(err)) return false;
    exec_.assign((size_t) opt_.max_t + 1, nullptr);
    segs_.assign((size_t) opt_.max_t + 1, {});
    sexec_.assign((size_t) opt_.max_t + 1, nullptr);
    ssegs_.assign((size_t) opt_.max_t + 1, {});
    mexec_.assign((size_t) opt_.max_t + 1, nullptr);
    msegs_.assign((size_t) opt_.max_t + 1, {});
    rexec_.assign((size_t) opt_.max_t + 1, nullptr);
    mrexec_.assign((size_t) opt_.max_t + 1, nullptr);
    if (root_ == this)
        std::fprintf(stderr, "icarus plain: NemoChonk, %lld GDP and %lld MQA blocks (%lld MoE layers), %lld cells; "
                             "the prompt in chunks of %lld\n",
                     (long long) n_gdp, (long long) n_mqa, (long long) s.n_moe_layers(), (long long) cells,
                     (long long) opt_.prompt_chunk);
    return true;
}

bool PlainModel::reset_nemochonk(std::string& err) {
    bool ok = true;
    for (float* p : gdn_state_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, state_bytes_));
    for (float* p : gdn_conv_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, conv_bytes_));
    cur_ = -1;
    drafts_.clear();
    if (!ok) err = "plain model: resetting the NemoChonk state failed";
    return ok;
}

void PlainModel::ncproj(const W& w, const float* x, float* y, int T, bool quantized, strata::gpu::Stream cs) {
    if (w.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const uint16_t*>(w.data), y, w.n_out, w.n_in, w.n_out, T, cs);
        return;
    }
    if (w.type == kF32) {
        k::f32_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out, T, cs);
        return;
    }
    if (!quantized) k::native_quantize_q8_1(x, g_xq_, w.n_in, T, cs);
    k::native_mmvq(w.type, w.data, g_xq_, y, w.n_in, w.n_out, T, cs);
}

bool PlainModel::record_ncblock(const NcBlock& b, int64_t l, int T, uint32_t& ring,
                                std::vector<strata::gpu::Graph*>& segs, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length;
    const int64_t GH = s.ssm_n_group, GD = s.ssm_d_state, GV = s.ssm_d_inner, V = GV / GH;
    const int64_t R = s.ssm_householder_count;
    const int64_t IH = s.idx_n_head, ID = s.idx_key_length;
    const int64_t E = s.n_expert, K = s.n_expert_used, ME = s.moe_latent_size;
    const float eps = (float) s.rms_eps;
    const float ln_eps = s.norm_eps > 0 ? (float) s.norm_eps : 1e-6f;
    const float rlim = (float) s.relu_clamp;

    // Pre-attention stream readouts (MoE shortcut is read BEFORE the mixer writes to streams)
    k::nemochonk_hc_read_rms(g_hs_, b.hc_attn_read, b.attn_norm, hn_, N, T, eps, cs);
    if (b.has_moe) k::nemochonk_hc_read_rms(g_hs_, b.hc_moe_read, b.ffn_pre_exp_norm, nc_shortcut_, N, T, eps, cs);

    // ---- Mixer: GDP or Sparse NoPE MQA
    if (b.gdp) {
        float* state = gdn_state_[(size_t) b.idx];
        float* conv = gdn_conv_[(size_t) b.idx];
        const int64_t qdim = GH * GD, kdim = qdim * R, vdim = GV * R;
        const int64_t hq = qdim * (s.ssm_d_conv - 1), hk = kdim * (s.ssm_d_conv - 1);
        k::native_quantize_q8_1(hn_, g_xq_, (int) N, T, cs);
        const std::pair<const W*, float*> projs[] = {
            {&b.q, g_q_}, {&b.k, g_k_}, {&b.v, g_v_}, {&b.ogate, nc_ogate_}, {&b.alpha, nc_alpha_}, {&b.beta, g_beta_}};
        for (const auto& [w, y] : projs) ncproj(*w, hn_, y, T, true, cs);
        const float* cw_q = b.conv1d;
        const float* cw_k = cw_q + qdim * s.ssm_d_conv;
        const float* cw_v = cw_k + kdim * s.ssm_d_conv;
        const int n_snaps = std::min(T - 1, n_snap_);
        if (n_snaps <= 0) {
            k::glm5_kda_conv(g_q_, conv, cw_q, g_qc_, qdim, T, true, cs);
            k::glm5_kda_conv(g_k_, conv + hq, cw_k, g_kc_, kdim, T, true, cs);
            k::glm5_kda_conv(g_v_, conv + hq + hk, cw_v, g_vc_, vdim, T, true, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                k::glm5_kda_conv(g_q_ + (size_t) t * qdim, conv, cw_q, g_qc_ + (size_t) t * qdim, qdim, 1, true, cs);
                k::glm5_kda_conv(g_k_ + (size_t) t * kdim, conv + hq, cw_k, g_kc_ + (size_t) t * kdim, kdim, 1, true, cs);
                k::glm5_kda_conv(g_v_ + (size_t) t * vdim, conv + hq + hk, cw_v, g_vc_ + (size_t) t * vdim, vdim, 1, true, cs);
                if (t < n_snaps)
                    k::copy_from_mapped(conv_snap_[(size_t) b.idx][(size_t) t], conv, (int64_t) (conv_bytes_ / 4), cs);
            }
        }
        float* snaps[k::kGlm5MaxSnaps] = {};
        for (int t = 0; t < n_snaps; ++t) snaps[t] = gdn_snap_[(size_t) b.idx][(size_t) t];
        k::glm5_l2_heads(g_qc_, GH, kL2Eps, T, cs);
        k::glm5_l2_heads(g_kc_, GH * R, kL2Eps, T, cs);
        k::nemochonk_gdp_gate(nc_alpha_, b.dt, b.a, (float) s.ssm_decay_min, g_gate_, GH, T, cs);
        k::native_gdn_beta_gate(g_beta_, (int) (GH * R * T), cs);
        k::nemochonk_gdp_scan(state, g_qc_, g_kc_, g_vc_, g_gate_, g_beta_, g_o_, GH, V, R, T, cs, snaps,
                              std::max(n_snaps, 0));
        k::nemochonk_gdp_out(g_o_, nc_ogate_, b.o_norm, eps, g_oy_, GH, V, T, cs);
        ncproj(b.o, g_oy_, mix_, T, false, cs);
    } else {
        const size_t d = (size_t) b.idx;
        k::native_quantize_q8_1(hn_, g_xq_, (int) N, T, cs);
        ncproj(b.mq, hn_, nc_mq_, T, true, cs);
        ncproj(b.mk, hn_, nc_mk_, T, true, cs);
        ncproj(b.mv, hn_, nc_mv_, T, true, cs);
        ncproj(b.idx_k, hn_, g_ik_, T, true, cs);
        k::f32_gemv_fp32_mmvf_multi(hn_, N, b.idx_proj, g_iw_, IH, N, IH, T, cs);
        k::scale_inplace(g_iw_, (int64_t) T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
        k::nemochonk_kv_store(nc_mk_, nc_mv_, step_, T, HD, nc_k_cache_[d], nc_v_cache_[d], cs);
        k::nemochonk_idx_append(g_ik_, b.idx_k_norm, b.idx_k_norm_b, ln_eps, step_, T, nc_idx_cache_[d], cs);
        k::nemochonk_layer_norm(hn_, b.idx_q_norm, b.idx_q_norm_b, ln_eps, nc_iq_in_, N, T, cs);
        ncproj(b.idx_q_b, nc_iq_in_, g_iq_, T, false, cs);
        k::nemochonk_idx_scores(nc_idx_cache_[d], g_iq_, g_iw_, (int) IH, step_, T, opt_.max_cells, opt_.max_cells,
                                (int) s.idx_top_k, g_scores_, cs);
        k::nemochonk_idx_topk(g_scores_, step_, T, opt_.max_cells, (int) s.idx_top_k, g_ids_, cs);
        k::nemochonk_mqa_attn(nc_mq_, nc_k_cache_[d], nc_v_cache_[d], g_ids_, (int) s.idx_top_k, step_, (int) NH, HD,
                              1.0f / std::sqrt((float) HD), T, nc_mqa_out_, cs);
        ncproj(b.mo, nc_mqa_out_, mix_, T, false, cs);
    }
    k::nemochonk_hc_write(g_hs_, b.hc_attn_mix, b.hc_attn_write, mix_, N, T, cs);

    // ---- FFN: none, dense clamped-ReLU^2, or latent MoE + shared expert
    if (b.has_dense_ffn) {
        const int64_t FW = b.ffn_up.n_out;
        k::nemochonk_hc_read_rms(g_hs_, b.hc_ffn_read, b.ffn_norm, hn_, N, T, eps, cs);
        ncproj(b.ffn_up, hn_, g_ffu_, T, false, cs);
        k::nemochonk_relu_clamp_sqr(g_ffu_, g_ffu_, (int64_t) T * FW, rlim, cs);
        ncproj(b.ffn_down, g_ffu_, mix_, T, false, cs);
        k::nemochonk_hc_write(g_hs_, b.hc_ffn_mix, b.hc_ffn_write, mix_, N, T, cs);
    } else if (b.has_moe) {
        const int64_t ml = s.moe_index(l);
        const int64_t FW = b.ffn_up.n_out;
        k::nemochonk_hc_read_rms(g_hs_, b.hc_ffn_read, b.ffn_norm, hn_, N, T, eps, cs);
        // Router and latent_down read the pre-attention shortcut
        k::f32_gemv_fp32_mmvf_multi(nc_shortcut_, N, b.router, rlog_, E, N, E, T, cs);
        const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
        k::glm5_router_sigmoid(rlog_, b.router_b, T, (int) E, (int) K, s.expert_weights_norm, scale, ids_, w_, cs,
                               s.router_bias_on_logits);
        ncproj(b.latent_down, nc_shortcut_, nc_lat_in_, T, false, cs);
        moe_ring(ml, T, ring, nullptr, cs, nc_lat_in_);
        // Shared expert runs on GPU while the CPU serves routed misses
        ncproj(b.ffn_up, hn_, g_ffu_, T, false, cs);
        k::nemochonk_relu_clamp_sqr(g_ffu_, g_ffu_, (int64_t) T * FW, rlim, cs);
        ncproj(b.ffn_down, g_ffu_, shared_, T, false, cs);
        if (!moe_experts(ml, T, ring, segs, cs, err)) return false;
        win_.combine(0, 0, T, w_, nullptr, nc_lat_out_, nullptr, cs);
        k::native_qsa_rms_norm_weighted(nc_lat_out_, b.routed_norm, nc_lat_in_, (int) ME, T, eps, cs);
        ncproj(b.latent_up, nc_lat_in_, moe_out_, T, false, cs);
        k::add_inplace(moe_out_, shared_, (int64_t) T * N, cs);
        k::nemochonk_hc_write(g_hs_, b.hc_ffn_mix, b.hc_ffn_write, moe_out_, N, T, cs);
    }
    tap_rows(l, g_hs_, kHC, T, 0, true, cs);
    return true;
}

bool PlainModel::record_window_nemochonk(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd;
    const float eps = (float) s.rms_eps;
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    if (first()) {
        k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
        k::nemochonk_hc_init(x_, g_hs_, N, T, cs);
    } else {
        k::copy_from_mapped(g_hs_, m_in_, (int64_t) T * kHC * N, cs);
    }
    uint32_t ring = 0;
    for (int64_t l = lb_; l < le_; ++l)
        if (!record_ncblock(ncblocks_[(size_t) l], l, T, ring, segs_[(size_t) T], cs, err)) return false;
    if (!last()) {
        k::copy_from_mapped(m_hand_, g_hs_, (int64_t) T * kHC * N, cs);
        return true;
    }
    k::nemochonk_hc_read_rms(g_hs_, nc_head_read_, out_norm_, hn_, N, T, eps, cs);
    head_logits(hn_, T, cs);
    return true;
}

}  // namespace strata::core

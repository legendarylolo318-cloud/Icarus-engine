// SPDX-FileCopyrightText: 2026 Peasant Smith and the Project Maya contributors
// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_deepseek41.cpp - DeepSeek-V4.1-Flash (deepseek41) in PlainModel (plain_model.hpp).
//
// The block follows Project Maya's reference forward (tools/ds4/ref.py at v1.1.17; MIT License, Copyright (c) 2026
// Peasant Smith and the Project Maya contributors):
//
//   streams:    four copies of the embedding; before the mixer and the FFN the mHC reads them into one row with the
//               weights the sublayer before computed (the first: stream 0 alone), after each it writes the block's row
//               back (glm5.hpp's kernels); the head reads them with the last FFN's weights
//   Engram:     at two layers, before the mixer: the n-gram table's rows of the last tokens (read on the host), one
//               product into a key per stream and a value, added through a gate
//   attention:  qr = rms_norm(q_a(h)), q = q_b(qr) per head; one K/V row a position that every head shares and that is
//               key and value both, rounded to 8-bit floats; a token sees the last `window` rows and, in a layer whose
//               compress ratio is not 0, the top 512 of the latent rows its source layer compressed, one more score of
//               zeros in the softmax; eight groups of heads through their own matrices, then one
//   compressor: at the K/V source layers, one latent row for each `ratio` positions, rounded to 4-bit floats, and the
//               indexer's key of it
//   indexer:    at the index source layers, 32 heads score the latent rows; the layers after it reuse the choice
//   FFN:        the router (sqrt(softplus), bias for the choice), the routed experts, the shared one, clamped
//
// The prompt is read through the decode windows.
#include "strata/core/plain_model.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/deepseek41.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kHC = 4, kMix = (2 + kHC) * kHC;
constexpr int kBF16 = 30, kQ6K = 14, kQ80 = 8;
constexpr int64_t kLatent = k::kDeepseek41Width, kRope = k::kDeepseek41Rope;
/// Past it the indexer looks only at the blocks one source layer chose (candidate_*), which is not computed
constexpr int64_t kMaxCells = 16384;

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

/// A projection's GGUF type before the engine's row order (the byte count of its rows)
int file_type(int t) { return t == k::kNativeQ6KRows ? kQ6K : t == k::kNativeQ8Rows ? kQ80 : t; }

/// The rotation's frequencies; `yarn`: with YaRN's ramp, as the compressed layers were trained with
std::vector<float> rope_freqs(const ModelSpec& s, double base, bool yarn) {
    constexpr int kPairs = (int) kRope / 2;
    std::vector<float> f((size_t) kPairs);
    const double pi = std::acos(-1.0), factor = s.rope_scaling_factor, trained = s.rope_scaling_orig_ctx;
    auto turns = [&](double r) { return (double) kRope * std::log(trained / (r * 2 * pi)) / (2 * std::log(base)); };
    const double lo = std::max(std::floor(turns(s.yarn_beta_fast)), 0.0), hi = std::min(std::ceil(turns(s.yarn_beta_slow)), (double) kRope - 1);
    for (int i = 0; i < kPairs; ++i) {
        const double own = std::pow(base, -2.0 * i / (double) kRope);
        const double keep = 1.0 - std::clamp((i - lo) / std::max(hi - lo, 1e-3), 0.0, 1.0);
        f[(size_t) i] = (float) (yarn ? own / factor * (1.0 - keep) + own * keep : own);
    }
    return f;
}

}  // namespace

bool PlainModel::load_deepseek41_block(const GgufModel& m, int64_t l, DBlock& b, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, E = s.n_expert, H = s.n_head, Q = s.q_lora_rank, IH = s.idx_n_head, ID = s.idx_key_length;
    const std::string p = "blk." + std::to_string(l) + ".";
    auto matrix = [&](const char* name, W& w, int64_t n_in, int64_t n_out) {
        if (!upload(m, p + name, w, err)) return false;
        if (w.n_in == n_in && w.n_out == n_out) return true;
        err = "plain model: " + p + name + " has another shape";
        return false;
    };
    auto values = [&](const char* name, int64_t n, const float*& v) { return upload_f32(m, p + name, (uint64_t) n, v, err); };
    if (!values("attn_norm.weight", N, b.attn_norm) || !values("ffn_norm.weight", N, b.ffn_norm) ||
        !values("hc_attn_fn.weight", kHC * N * kMix, b.hc_attn) || !values("hc_attn_base.weight", kMix, b.hc_attn_base) ||
        !values("hc_attn_scale.weight", 3, b.hc_attn_scale) || !values("hc_ffn_fn.weight", kHC * N * kMix, b.hc_ffn) ||
        !values("hc_ffn_base.weight", kMix, b.hc_ffn_base) || !values("hc_ffn_scale.weight", 3, b.hc_ffn_scale) ||
        !matrix("attn_q_a.weight", b.q_a, N, Q) || !values("attn_q_a_norm.weight", Q, b.q_a_norm) ||
        !matrix("attn_q_b.weight", b.q_b, Q, H * kLatent) || !matrix("attn_kv.weight", b.kv_a, N, kLatent) ||
        !values("attn_kv_a_norm.weight", kLatent, b.kv_a_norm) || !values("attn_sinks.weight", H, b.sinks) ||
        !matrix("attn_output_a.weight", b.o_a, H * kLatent / s.o_groups, s.o_groups * s.o_lora_rank) ||
        !matrix("attn_output_b.weight", b.o, s.o_groups * s.o_lora_rank, N))
        return false;
    const int64_t ratio = s.compress_ratio[(size_t) l];
    if (ratio > 0 && s.kv_source[(size_t) l] == l) {
        if (!matrix("attn_compressor_kv.weight", b.c_kv, N, kLatent) ||
            (ratio == 2 && !matrix("attn_compressor_gate.weight", b.c_gate, N, kLatent)) ||
            !values("attn_compressor_norm.weight", kLatent, b.c_norm) ||
            !matrix("indexer.attn_k.weight", b.idx_k, kLatent, ID) || !values("indexer.k_norm.weight", ID, b.idx_k_norm))
            return false;
    }
    if (ratio > 0 && s.idx_source[(size_t) l] == l &&
        (!matrix("indexer.attn_q_b.weight", b.idx_q_b, Q, IH * ID) || !matrix("indexer.proj.weight", b.idx_w, N, IH)))
        return false;
    for (size_t e = 0; e < s.engram_layers.size(); ++e)
        if (s.engram_layers[e] == l) {
            b.engram = (int) e;
            if (!matrix("engram_kv.weight", b.eg_kv, s.engram_rows() * s.engram_dim, (kHC + 1) * N) ||
                !values("engram_gate.weight", kHC * N, b.eg_gate))
                return false;
        }
    const int64_t F = s.n_ff_shexp;
    b.clamp = (size_t) l < s.swiglu_clamp_shexp.size() ? (float) s.swiglu_clamp_shexp[(size_t) l] : 0.0f;
    return matrix("ffn_gate_shexp.weight", b.ffn_gate, N, F) && matrix("ffn_up_shexp.weight", b.ffn_up, N, F) &&
           matrix("ffn_down_shexp.weight", b.ffn_down, F, N) && values("ffn_gate_inp.weight", N * E, b.router) &&
           values("exp_probs_b.bias", E, b.router_b);
}

bool PlainModel::load_deepseek41(std::string& err) {
    const ModelSpec& s = spec_;
    ds_ = true;
    if (!(first() && last()) || opt_.batch_slots > 0 || opt_.kv_int8 || opt_.kv_q4 != 0 || opt_.kv_tcq != 0) {
        err = "plain model: DeepSeek-V4.1-Flash runs on one GPU, without --batch or a quantized --kv yet";
        return false;
    }
    if (s.hc != kHC || s.key_length != kLatent || s.rope_dims != kRope || s.idx_key_length != 128 || s.idx_top_k <= 0 ||
        s.n_expert_used > 15 || s.n_dense_lead != 0 || s.n_ff_shexp <= 0 || s.n_embd % 256 != 0 || s.q_lora_rank % 32 != 0 ||
        (s.n_head / s.o_groups) * kLatent % 32 != 0) {
        err = "plain model: a DeepSeek-V4.1-Flash shape this engine's kernels are not built for";
        return false;
    }
    if (opt_.max_cells > kMaxCells) {
        std::fprintf(stderr, "icarus plain: DeepSeek-V4.1-Flash's context is %lld tokens, not %lld: longer ones need its "
                             "indexer's candidate blocks, which are not computed yet\n",
                     (long long) kMaxCells, (long long) opt_.max_cells);
        opt_.max_cells = kMaxCells;
    }
    opt_.kv_ram = false;     // its K/V is small: one row of 512 values a position, for a few layers
    opt_.prompt_chunk = 0;   // the prompt through the decode windows
    opt_.spec = 0;
    n_snap_ = 0;
    step_form_.fix(0);       // a window answers the CPU's rings between its graph segments, as the other MoE models
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }
    for (size_t l = 1; l < s.swiglu_clamp_exp.size() && l < (size_t) s.n_layer; ++l)
        if (s.swiglu_clamp_exp[l] != s.swiglu_clamp_exp[0]) {
            err = "plain model: the experts' SwiGLU limits differ between layers";
            return false;
        }
    k::expert_swiglu_set_limit(s.swiglu_clamp_exp.empty() ? 0.0f : (float) s.swiglu_clamp_exp[0]);

    const GgufModel& m = *model_;
    if (!load_embedding(err) || !upload(m, "output.weight", head_, err) ||
        !upload_f32(m, "output_norm.weight", (uint64_t) s.n_embd, out_norm_, err))
        return false;
    if (head_.n_in != s.n_embd || head_.n_out != n_vocab_ || head_.type == kBF16) {
        err = "plain model: output.weight's shape or type";
        return false;
    }
    {   // the n-gram table stays in the mapping
        size_t at = 0;
        const TensorInfo* t = m.find("per_layer_token_embd.weight", &at);
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] != (uint64_t) s.engram_dim || !m.in_bounds(*t, at)) {
            err = "plain model: per_layer_token_embd.weight is missing or of another width";
            return false;
        }
        eg_type_ = (int) t->type;
        eg_row_ = k::cpu::native_row_bytes(eg_type_, s.engram_dim);
        if (eg_row_ == 0) { err = "plain model: the n-gram table's type has no host dequantizer"; return false; }
        eg_table_ = m.shard(at).tensor_data(*t);
        for (size_t i = 0; i < s.engram_offsets.size(); ++i)
            if (s.engram_offsets[i] < 0 || s.engram_offsets[i] + s.engram_sizes[i] > (int64_t) t->shape[1]) {
                err = "plain model: an n-gram head's rows are outside the table";
                return false;
            }
    }
    dblocks_.resize((size_t) s.n_layer);
    for (int64_t l = 0; l < s.n_layer; ++l)
        if (!load_deepseek41_block(m, l, dblocks_[(size_t) l], err)) return false;
    if (!tune_uploaded(err)) return false;

    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    const uint64_t T = (uint64_t) opt_.max_t, N = (uint64_t) s.n_embd, H = (uint64_t) s.n_head, L = (uint64_t) kLatent;
    const uint64_t cells = (uint64_t) opt_.max_cells, ID = (uint64_t) s.idx_key_length, IH = (uint64_t) s.idx_n_head;
    const uint64_t TOP = (uint64_t) s.idx_top_k;
    // the sequence's state.  The rings hold more than the window and a verify window, so rows a rejected draft wrote are
    // written again before any token that could see them
    ds_ring_ = s.window + 128;
    dstate_.assign((size_t) s.n_layer, {});
    bool ok = true;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        DState& d = dstate_[(size_t) l];
        const int64_t ratio = s.compress_ratio[(size_t) l];
        ok = ok && dev(&d.ring, (uint64_t) ds_ring_ * L * 2);
        if (ratio == 0 || s.kv_source[(size_t) l] != l) continue;
        d.rows = (int64_t) cells / ratio;
        ok = ok && dev(&d.latent, (uint64_t) d.rows * L * 2) && dev(&d.keys, (uint64_t) d.rows * ID * 4) &&
             (ratio != 2 || dev(&d.raw, (uint64_t) ds_ring_ * 2 * L * 4));
    }
    if (!ok) { err = "plain model: no VRAM for the K/V rows (" + std::to_string(cells) + " cells)"; return false; }

    const uint64_t K = (uint64_t) s.n_expert_used, E = (uint64_t) s.n_expert, F = (uint64_t) s.n_ff_shexp;
    const uint64_t G = (uint64_t) s.o_groups, GI = H * L / G, OR = (uint64_t) s.o_lora_rank;
    const uint64_t EG = (uint64_t) (s.engram_rows() * s.engram_dim), n_eg = s.engram_layers.size();
    ds_stride_ = s.window + s.idx_top_k;
    if (!mapped(T * N * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * k::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) ||
        !mapped(T * (H + (uint64_t) attn_shapes().n_head_kv) * 4, (void**) &h_pos_, (void**) &m_pos_) ||
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        !mapped(n_eg * T * EG * 4, (void**) &h_eg_, (void**) &m_eg_) ||
        !mapped(std::max<uint64_t>(n_eg, 1) * 64, (void**) &h_eg_ready_, (void**) &m_eg_ready_) ||
        !mapped(cells * 4, (void**) &h_tokens_, (void**) &m_tokens_)) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    const size_t xq = std::max({k::native_q8_1_bytes((int) N, (int) T), k::native_q8_1_bytes((int) F, (int) T),
                                k::native_q8_1_bytes((int) s.q_lora_rank, (int) T), k::native_q8_1_bytes((int) EG, (int) T),
                                k::native_q8_1_bytes((int) (G * OR), (int) T),
                                k::native_q8_1_rows_bytes((int) GI, (int64_t) (G * T))});
    const std::vector<float> near = rope_freqs(s, s.rope_base, false), far = rope_freqs(s, s.rope_base_compress, true);
    if (!dev(&step_, T * k::kStepCount * 4) || !dev(&ds_select_, 3 * T * k::kStepCount * 4) ||
        !dev(&ds_attend_, 3 * T * k::kStepCount * 4) || !dev(&ds_freqs_, 2 * (uint64_t) kRope / 2 * 4) ||
        !dev(&x_, T * N * 4) || !dev(&hn_, T * N * 4) || !dev(&mix_, T * N * 4) || !dev(&g_xq_, xq) ||
        !dev(&g_hs_, T * kHC * N * 4) || !dev(&ds_pre_, 2 * T * kHC * 4) || !dev(&g_mixes_, T * kMix * 4) ||
        !dev(&g_post_, T * kHC * 4) || !dev(&g_comb_, T * kHC * kHC * 4) || !dev(&g_y_, T * N * 4) ||
        !dev(&g_qa_, T * (uint64_t) s.q_lora_rank * 4) || !dev(&g_qr_, T * (uint64_t) s.q_lora_rank * 4) ||
        !dev(&g_qb_, T * H * L * 4) || !dev(&g_kv_, T * L * 4) || !dev(&g_k_, T * L * 4) || !dev(&g_v_, T * L * 4) ||
        !dev(&g_lat_, T * L * 4) || !dev(&g_iq_, T * IH * ID * 4) || !dev(&g_ik_, T * ID * 4) ||
        !dev(&g_ig_, T * ID * 4) || !dev(&g_iw_, T * IH * 4) || !dev(&g_scores_, T * cells * 4) ||
        !dev(&g_ids_, T * TOP * 4) || !dev(&ds_rows_, T * (uint64_t) ds_stride_ * L * 2) || !dev(&g_vo_, T * H * L * 4) ||
        !dev(&g_voT_, T * H * L * 4) || !dev(&g_o_, T * G * OR * 4) || !dev(&g_oy_, T * G * OR * 4) ||
        !dev(&ds_eg_, T * EG * 4) || !dev(&ds_egkv_, T * (kHC + 1) * N * 4) || !dev(&g_ffg_, T * F * 4) ||
        !dev(&g_ffu_, T * F * 4) || !dev(&rlog_, T * E * 4) || !dev(&ids_, T * K * 4) || !dev(&w_, T * K * 4) ||
        !dev(&shared_, T * N * 4) || !dev(&moe_out_, T * N * 4) || !dev(&logits_, T * (uint64_t) n_vocab_ * 4)) {
        err = "plain model: no VRAM for the window's buffers";
        return false;
    }
    if (!strata::gpu::copy(ds_freqs_, near.data(), near.size() * 4) ||
        !strata::gpu::copy(ds_freqs_ + near.size(), far.data(), far.size() * 4)) {
        err = "plain model: uploading the rotation failed";
        return false;
    }
    // XESTRATA_LAYER_DUMP=FILE: every layer's streams of every window, to compare with a reference forward
    if (const char* f = strata::env_get("LAYER_DUMP"); f != nullptr && *f != '\0') {
        if (!dev(&ds_dump_, (uint64_t) s.n_layer * T * kHC * N * 4)) { err = "plain model: no VRAM for the layer dump"; return false; }
        ds_dump_file_ = f;
        if (std::FILE* out = std::fopen(f, "wb")) std::fclose(out);
    }
    xq_ = g_xq_;   // the head's q8_1 rows (head_logits)
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    setup_int2();   // before the expert tier takes what VRAM is left
    if (!open_experts(err)) return false;
    exec_.assign((size_t) opt_.max_t + 1, nullptr);
    segs_.assign((size_t) opt_.max_t + 1, {});
    mexec_.assign((size_t) opt_.max_t + 1, nullptr);
    msegs_.assign((size_t) opt_.max_t + 1, {});
    std::fprintf(stderr, "icarus plain: DeepSeek-V4.1-Flash, %lld blocks, %lld cells; the prompt in windows of %d\n",
                 (long long) s.n_layer, (long long) opt_.max_cells, opt_.max_t);
    return true;
}

// The n-gram rows of the window's tokens: every row's page asked for at once, then each dequantized (48 rows a token of
// a table that does not fit in RAM)
bool PlainModel::stage_engram(const int32_t* tokens, int T, int64_t pos, std::string& err, bool beside) {
    engram_join();
    const ModelSpec& s = spec_;
    const size_t R = (size_t) s.engram_rows(), D = (size_t) s.engram_dim, n_eg = s.engram_layers.size();
    std::copy_n(tokens, T, h_tokens_ + pos);
    std::vector<int64_t> rows(n_eg * (size_t) T * R);
    for (size_t e = 0; e < n_eg; ++e)
        for (int t = 0; t < T; ++t) k::engram_rows(s, e, h_tokens_, pos + t, rows.data() + (e * (size_t) T + (size_t) t) * R);
    auto read = [this, T, R, D, n_eg, rows = std::move(rows)] {
        for (const int64_t r : rows) strata::platform::advise_willneed(eg_table_ + (size_t) r * eg_row_, eg_row_);
        bool ok = true;
        for (size_t e = 0; e < n_eg; ++e) {
            for (size_t i = 0; i < (size_t) T * R; ++i)
                ok = k::cpu::native_row_to_float(eg_type_, eg_table_ + (size_t) rows[e * (size_t) T * R + i] * eg_row_,
                                                 h_eg_ + (e * (size_t) opt_.max_t * R + i) * D, (int64_t) D) && ok;
            eg_failed_ = !ok;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) (h_eg_ready_ + e * 16) = 1;   // a cache line each
        }
        hold_moves(false);
        return ok;
    };
    for (size_t e = 0; e < n_eg; ++e) *(volatile uint32_t*) (h_eg_ready_ + e * 16) = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (beside) {
        eg_thread_ = std::thread(std::move(read));
    } else if (!read()) {
        err = "plain model: an n-gram row could not be dequantized";
        return false;
    }
    ds_end_ = pos + T;
    ds_from_ = pos == 0 ? 0 : std::max(ds_from_, ds_end_ - ds_ring_);
    return true;
}

void PlainModel::record_deepseek41_attn(const DBlock& b, int64_t l, int T, strata::gpu::Stream cs) {
    using Round = k::Deepseek41Round;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, Q = s.q_lora_rank, L = kLatent, IH = s.idx_n_head, ID = s.idx_key_length;
    const float eps = (float) s.rms_eps;
    const int ratio = (int) s.compress_ratio[(size_t) l];
    const float* freqs = ds_freqs_ + (ratio > 0 ? kRope / 2 : 0);
    const int32_t* select = ds_select_ + (size_t) ratio * opt_.max_t * k::kStepCount;
    const int32_t* attend = ds_attend_ + (size_t) ratio * opt_.max_t * k::kStepCount;
    const DState& mine = dstate_[(size_t) l];
    const uint16_t* latent = nullptr;

    // from the block row: the query's first half and the K/V row (its q8_1 is in g_xq_), the latent row, the head weights
    gproj(b.q_a, hn_, g_qa_, T, true, cs);
    gproj(b.kv_a, hn_, g_k_, T, true, cs);
    k::native_qsa_rms_norm_weighted(g_k_, b.kv_a_norm, g_kv_, (int) L, T, eps, cs);
    k::deepseek41_rotate_round(g_kv_, step_, T, 1, L, freqs, false, 0, Round::Float8, cs);
    k::deepseek41_store(g_kv_, step_, T, L, 0, ds_ring_, mine.ring, cs);
    k::native_qsa_rms_norm_weighted_q8_1(g_qa_, b.q_a_norm, g_qr_, g_xq_, (int) Q, T, eps, cs);
    gproj(b.q_b, g_qr_, g_qb_, T, true, cs);
    k::deepseek41_rotate_round(g_qb_, step_, T, H, L, freqs, false, 0, Round::None, cs);
    if (ratio > 0) {
        const DState& src = dstate_[(size_t) s.kv_source[(size_t) l]];
        latent = src.latent;
        if (s.kv_source[(size_t) l] == l) {
            gproj(b.c_kv, hn_, g_k_, T, false, cs);
            if (ratio == 2) {
                gproj(b.c_gate, hn_, g_v_, T, false, cs);
                k::deepseek41_compress(g_k_, g_v_, step_, T, src.raw, ds_ring_, g_kv_, cs);
            }
            k::native_qsa_rms_norm_weighted(ratio == 2 ? g_kv_ : g_k_, b.c_norm, g_lat_, (int) L, T, eps, cs);
            gproj(b.idx_k, g_lat_, g_ig_, T, false, cs);   // the key of the row before its rotation
            k::native_qsa_rms_norm_weighted(g_ig_, b.idx_k_norm, g_ik_, (int) ID, T, eps, cs);
            k::deepseek41_rotate_round(g_ik_, step_, T, 1, ID, freqs, false, ratio, Round::Float4, cs);
            k::deepseek41_store(g_ik_, step_, T, ID, ratio, 0, src.keys, cs);
            k::deepseek41_rotate_round(g_lat_, step_, T, 1, L, freqs, false, ratio, Round::Float4Scaled, cs);
            k::deepseek41_store(g_lat_, step_, T, L, ratio, 0, src.latent, cs);
        }
        if (s.idx_source[(size_t) l] == l) {   // the choice, which the layers up to the next index source reuse
            gproj(b.idx_q_b, g_qr_, g_iq_, T, false, cs);
            k::deepseek41_rotate_round(g_iq_, step_, T, IH, ID, freqs, false, 0, Round::Float4, cs);
            gproj(b.idx_w, hn_, g_iw_, T, false, cs);
            k::scale_inplace(g_iw_, (int64_t) T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
            k::glm5_idx_scores(src.keys, g_iq_, g_iw_, (int) IH, select, T, opt_.max_cells, g_scores_, cs);
            k::deepseek41_topk(g_scores_, opt_.max_cells, select, T, g_ids_, s.idx_top_k, cs);
        }
    }
    k::deepseek41_gather(mine.ring, ds_ring_, latent, g_ids_, s.idx_top_k, attend, T, ds_stride_, ds_rows_, cs);
    k::glm5_mla_attn(g_qb_, ds_rows_, nullptr, ds_stride_, attend, (int) H, 1.0f / std::sqrt((float) L), T, g_vo_, cs, 0,
                     ds_stride_, b.sinks);
    k::deepseek41_rotate_round(g_vo_, step_, T, H, L, freqs, true, 0, Round::Float8, cs);
    // the output: each group of heads through its own rows of o_a, then all of them through o_b
    const int64_t G = s.o_groups, GI = H * L / G, OR = s.o_lora_rank;
    k::glm5_transpose_abd(g_vo_, g_voT_, T, G, GI, cs);
    k::native_quantize_q8_1_rows(g_voT_, g_xq_, (int) GI, G * T, cs);
    k::native_mmvq_groups(b.o_a.type, b.o_a.data, g_xq_, g_o_, (int) GI, (int) OR, (int) G, T, cs);
    k::glm5_transpose_abd(g_o_, g_oy_, G, T, OR, cs);
    gproj(b.o, g_oy_, mix_, T, false, cs);
    (void) N;
}

bool PlainModel::record_window_deepseek41(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, EG = s.engram_rows() * s.engram_dim;
    const float eps = (float) s.rms_eps, hc_eps = (float) s.hc_eps;
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    for (int ratio = 0; ratio < 3; ++ratio) {   // each compress ratio's step records, shared by its layers
        const size_t at = (size_t) ratio * opt_.max_t * k::kStepCount;
        k::deepseek41_steps(step_, T, ratio, (int) s.idx_top_k, (int) s.window, ds_select_ + at, ds_attend_ + at, cs);
    }
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::glm5_hc_init(x_, g_hs_, N, T, cs);
    float *before = ds_pre_, *next = ds_pre_ + (size_t) opt_.max_t * kHC;   // the streams' weights, handed on
    k::deepseek41_pre_init(before, T, cs);
    auto hc_read = [&](const float* fn, const float* scale, const float* base, const float* norm) {
        k::f32_gemv_fp32_mmvf_multi(g_hs_, kHC * N, fn, g_mixes_, kMix, kHC * N, kMix, T, cs);
        k::glm5_hc_pre(g_hs_, g_mixes_, scale, base, eps, hc_eps, (int) s.hc_sinkhorn_iters, g_y_, g_post_, g_comb_, N, T, cs,
                       kHC, 1.0f, before, next);
        std::swap(before, next);
        k::native_qsa_rms_norm_weighted_q8_1(g_y_, norm, hn_, g_xq_, (int) N, T, eps, cs);   // hn_ and its q8_1
    };
    uint32_t ring = 0;
    for (int64_t l = 0; l < s.n_layer; ++l) {
        const DBlock& b = dblocks_[(size_t) l];
        if (b.engram >= 0) {
            k::wait_flag_ge(m_eg_ready_ + (size_t) b.engram * 16, 1, cs);
            k::copy_from_mapped(ds_eg_, m_eg_ + (size_t) b.engram * opt_.max_t * EG, (int64_t) T * EG, cs);
            gproj(b.eg_kv, ds_eg_, ds_egkv_, T, false, cs);
            k::deepseek41_engram_gate(g_hs_, ds_egkv_, b.eg_gate, eps, N, T, cs);
        }
        hc_read(b.hc_attn, b.hc_attn_scale, b.hc_attn_base, b.attn_norm);
        record_deepseek41_attn(b, l, T, cs);
        k::glm5_hc_post(mix_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
        hc_read(b.hc_ffn, b.hc_ffn_scale, b.hc_ffn_base, b.ffn_norm);
        if (!record_moe(b, s.moe_index(l), T, ring, segs_[(size_t) T], cs, err)) return false;
        k::glm5_hc_post(moe_out_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
        if (ds_dump_ != nullptr)
            k::copy_from_mapped(ds_dump_ + (size_t) (l * opt_.max_t * kHC * N), g_hs_, (int64_t) T * kHC * N, cs);
    }
    k::deepseek41_hc_read(g_hs_, before, x_, N, T, cs);
    k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N, T, eps, cs);
    head_logits(hn_, T, cs);   // the tokens are picked after the graph (forward), with the run's sampler
    return true;
}

/// One record a layer and window: its layer, the first position and the rows (int64), then rows x 4 n_embd floats
bool PlainModel::dump_layers(int T, int64_t pos, std::string& err) const {
    if (ds_dump_ == nullptr) return true;
    const size_t row = (size_t) (kHC * spec_.n_embd);
    std::vector<float> h((size_t) T * row);
    std::FILE* f = std::fopen(ds_dump_file_.c_str(), "ab");
    bool ok = f != nullptr;
    for (int64_t l = 0; l < spec_.n_layer && ok; ++l) {
        const int64_t head[3] = {l, pos, T};
        ok = strata::gpu::copy(h.data(), ds_dump_ + (size_t) l * (size_t) opt_.max_t * row, h.size() * 4) &&
             std::fwrite(head, sizeof head, 1, f) == 1 && std::fwrite(h.data(), 4, h.size(), f) == h.size();
    }
    if (f != nullptr) ok = std::fclose(f) == 0 && ok;
    if (!ok) err = "plain model: writing XESTRATA_LAYER_DUMP failed";
    return ok;
}

void PlainModel::deepseek41_state(int64_t tokens, bool recurrent_only, std::vector<StatePart>& parts) const {
    const size_t L = (size_t) kLatent, ID = (size_t) spec_.idx_key_length;
    parts.push_back({m_tokens_, (size_t) tokens * 4, 4});   // the n-grams' tokens
    for (const DState& d : dstate_) {
        parts.push_back({d.ring, (size_t) ds_ring_ * L * 2, 2});
        if (d.raw != nullptr) parts.push_back({d.raw, (size_t) ds_ring_ * 2 * L * 4, 4});
        if (recurrent_only || d.latent == nullptr) continue;
        const size_t rows = (size_t) (tokens * d.rows / opt_.max_cells);
        parts.push_back({d.latent, rows * L * 2, 2});
        parts.push_back({d.keys, rows * ID * 4, 4});
    }
}

}  // namespace strata::core

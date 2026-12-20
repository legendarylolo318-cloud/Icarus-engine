// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/nemochonk.hpp - NemoChonk (Mistral 5) kernels: 3-stream static wide residual (HC),
// Gated DeltaProduct (rank-3 Householder delta rule), per-token lightning indexer and sparse NoPE MQA attention,
// LayerNorm, and clamped squared ReLU.  The arithmetic follows llama.cpp's src/models/nemochonk.cpp (PR #35028;
// MIT License, Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE).
//
// Every buffer is a device pointer; `stream` null runs synchronously.  T is the number of tokens, N the model width.
#pragma once

#include "strata/kernels/glm5.hpp"

#include <cstdint>

namespace strata::kernels {

/// Initialize 3 residual streams from token embeddings: hs[t][s][n] = x[t][n] for s in 0..2.
void nemochonk_hc_init(const float* x, float* hs, int64_t n_embd, int64_t n_tokens, void* stream);

/// Read 3 residual streams with static weights `read_w` [3] and apply RMSNorm with `rms_w` [N]:
/// out[t] = RMSNorm(sum_{s=0..2} read_w[s] * hs[t][s], rms_w, rms_eps).
void nemochonk_hc_read_rms(const float* hs, const float* read_w, const float* rms_w, float* out, int64_t n_embd,
                           int64_t n_tokens, float rms_eps, void* stream);

/// Write `update` [T][N] into the 3 residual streams in place with static `mix_w` [3][3] (row-major dst, src) and
/// `write_w` [3]: hs'[t][d][n] = sum_{s=0..2} mix_w[d * 3 + s] * hs[t][s][n] + write_w[d] * update[t][n].
void nemochonk_hc_write(float* hs, const float* mix_w, const float* write_w, const float* update, int64_t n_embd,
                        int64_t n_tokens, void* stream);

/// GDP decay gate: g[t][h] = clamp(softplus(alpha[t][h] + dt_bias[h]) * ssm_a[h], decay_min, 0) (clamped only when
/// decay_min < 0).  alpha, g [T][H]; dt_bias, ssm_a [H].
void nemochonk_gdp_gate(const float* alpha, const float* dt_bias, const float* ssm_a, float decay_min, float* g,
                        int64_t n_heads, int64_t n_tokens, void* stream);

/// Fused strided depthwise conv1d (k=4) + SiLU + optional rollback snapshots + packed Q/K/V split.
/// Reads [T][proj_stride] where each token row begins with [q(qdim) | k(kdim) | v(vdim)] (proj_stride <= 0: tightly
/// packed qdim + kdim + vdim), updates conv_state [(qdim + kdim + vdim) * 3] in place, writes optional per-token
/// snapshots conv_snaps[0..n_snaps-1], and writes tightly packed qc [T][qdim], kc [T][kdim], vc [T][vdim].
void nemochonk_gdp_conv_split(const float* proj, int64_t proj_stride, float* conv_state, const float* w, float* qc,
                              float* kc, float* vc, int64_t qdim, int64_t kdim, int64_t vdim, int64_t n_tokens,
                              void* stream, float* const* conv_snaps = nullptr, int n_snaps = 0);

/// Fused GDP pre-scan preparation (bit-exact with glm5_l2_heads(q) + glm5_l2_heads(k) + nemochonk_gdp_gate +
/// native_gdn_beta_gate): L2-normalizes q [T][H][128] and k [T][R][H][128] in place, computes g [T][H], and applies
/// sigmoid to beta [T][R][H] (writing tightly packed beta_out if non-null, else in place).  Optional alpha_stride and
/// beta_stride (> 0) read strided rows from a concatenated projection buffer.
void nemochonk_gdp_prep(float* q, float* k, const float* alpha, const float* dt_bias, const float* ssm_a,
                        float decay_min, float* g, float* beta, int64_t n_heads, int64_t n_updates, float l2_eps,
                        int64_t n_tokens, void* stream, int64_t alpha_stride = 0, int64_t beta_stride = 0,
                        float* beta_out = nullptr);

/// Gated DeltaProduct (rank-R Householder delta rule) scan for D = 128:
///   state [128][H][V] f32 in place, state[(i * H + h) * V + col] = S_h[i][col]
///   q     [T][H][128] L2-normalized (unscaled; 1/sqrt(128) applied on readout)
///   k     [T][R][H][128] L2-normalized;  v [T][R][H][V];  g [T][H] (decay on update 0);  beta [T][R][H] (after sigmoid)
///   out   [T][H][V], read out after update R - 1.
/// `snaps` (n_snaps <= kGlm5MaxSnaps): optional per-row state snapshots for speculative rollback.
void nemochonk_gdp_scan(float* state, const float* q, const float* k, const float* v, const float* g,
                        const float* beta, float* out, int64_t n_heads, int64_t v_dim, int64_t n_updates,
                        int64_t n_tokens, void* stream, float* const* snaps = nullptr, int n_snaps = 0);

/// GDP output gate + per-head RMSNorm (Mamba-2 order: gate first, then RMSNorm, then per-channel weight):
/// z = o * silu(gate), y[t][h][j] = RMSNorm_v(z[t][h]) * ssm_norm[h * V + j].  o, y [T][H * V]; gate [T][gate_stride]
/// (gate_stride <= 0: H * V); ssm_norm [H * V].
void nemochonk_gdp_out(const float* o, const float* gate, const float* ssm_norm, float rms_eps, float* y,
                       int64_t n_heads, int64_t v_dim, int64_t n_tokens, void* stream, int64_t gate_stride = 0);

/// Standard LayerNorm: y[t][i] = (x[t][i] - mean) / sqrt(var + eps) * w[i] + b[i].  x, y [T][N]; w, b [N].
void nemochonk_layer_norm(const float* x, const float* w, const float* b, float eps, float* y, int64_t n_embd,
                          int64_t n_tokens, void* stream);

/// Append per-token indexer key (LayerNorm(k_raw, ln_w, ln_b, ln_eps)) as FP16 into k_cache[pos][0..127].
/// k_raw [T][in_stride] (in_stride <= 0: 128); ln_w, ln_b [128]; steps [T][kStepCount]; k_cache [max_cells][128] FP16.
void nemochonk_idx_append(const float* k_raw, const float* ln_w, const float* ln_b, float ln_eps,
                          const int32_t* steps, int64_t n_tokens, uint16_t* k_cache, void* stream,
                          int64_t in_stride = 0);

/// Store single-head MQA K and V as FP16 into k_cache[pos] and v_cache[pos].  k, v [T][in_stride] (in_stride <= 0:
/// head_dim); k_cache, v_cache [max_cells][head_dim] FP16.
void nemochonk_kv_store(const float* k, const float* v, const int32_t* steps, int64_t n_tokens, int64_t head_dim,
                        uint16_t* k_cache, uint16_t* v_cache, void* stream, int64_t in_stride = 0);

/// Lightning indexer scores over candidate cells [0..pos] (skipped for tokens with pos + 1 <= top_k):
/// scores[t * stride + c] = sum_{h=0..n_heads-1} relu(q[t][h] . k_cache[c]) * w[t][h].
/// q [T][n_heads][128]; w [T][n_heads] (prescaled by 1/sqrt(128 * n_heads)); k_cache [max_cells][128] FP16.
/// `limit_cells` caps the grid to cells actually reachable in this batch (max_pos + 1, <= stride).
void nemochonk_idx_scores(const uint16_t* k_cache, const float* q, const float* w, int n_heads, const int32_t* steps,
                          int64_t n_tokens, int64_t stride, int64_t limit_cells, int top_k, float* scores,
                          void* stream);

/// Exact 4-pass radix top-k selection over scores[t][0..pos] (skipped for tokens with pos + 1 <= top_k):
/// writes `top_k` cell indices in ascending order into ids[t * top_k + 0..top_k-1] (ties to lower index).
void nemochonk_idx_topk(const float* scores, const int32_t* steps, int64_t n_tokens, int64_t stride, int top_k,
                        int32_t* ids, void* stream);

/// Sparse / dense NoPE MQA attention (n_kv = 1, head_dim = 256):
/// For pos + 1 <= top_k, attends cells 0..pos densely; for pos + 1 > top_k, attends cells ids[t * top_k + 0..top_k-1].
/// q [T][q_stride] (q_stride <= 0: n_head * 256); out [T][n_head][256]; k_cache, v_cache [max_cells][256] FP16.
void nemochonk_mqa_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* ids,
                        int top_k, const int32_t* steps, int n_head, int64_t head_dim, float scale, int64_t n_tokens,
                        float* out, void* stream, int64_t q_stride = 0);

/// Clamped squared ReLU: out[i] = relu(limit * tanh(x[i] / limit))^2 (limit <= 0: relu(x[i])^2).  `out` may alias `x`.
void nemochonk_relu_clamp_sqr(const float* x, float* out, int64_t n, float limit, void* stream);

}  // namespace strata::kernels

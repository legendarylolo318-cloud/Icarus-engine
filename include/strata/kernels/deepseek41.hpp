// SPDX-FileCopyrightText: 2026 Peasant Smith and the Project Maya contributors
// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/deepseek41.hpp - what DeepSeek-V4.1-Flash's block needs beside the shared kernels.
//
// The equations are those of Project Maya's reference forward and kernels (tools/ds4/ref.py, src/ds4/ds4_kernels.cu at
// v1.1.17; MIT License), as Strata 0.2.13 carries them.  The mHC, the router, the indexer's scores, the attention over
// gathered rows and the clamped SwiGLU are glm5.hpp's.  Rows are [token][..] and a token's step record is qsa.hpp's
// (kStepPos is its position; a negative one is skipped).
#pragma once

#include <cstdint>

namespace strata::kernels {

inline constexpr int kDeepseek41Width = 512;   ///< a K/V row's values (a head's, which every head shares)
inline constexpr int kDeepseek41Rope = 64;     ///< the rotated values at a row's end, adjacent pairs

/// The selection's and the attention's step records for layers of compress ratio `ratio` (0: the window alone).
/// select [T]: kStepNBid = kStepNKv = the compressed rows a token sees, (pos + 1) / ratio, kStepWidth = those chosen of
/// them, at most top_k.  attend [T]: kStepNKv = its window rows, min(pos + 1, window), kStepWidth = both together.
void deepseek41_steps(const int32_t* steps_in, int64_t n_tokens, int ratio, int top_k, int window, int32_t* select,
                      int32_t* attend, void* stream);

/// How a row's values are rounded: groups of 32 to 8-bit floats (E4M3) or 4-bit ones (E2M1) with a power-of-two scale,
/// groups of 16 to 4-bit ones with an E4M3 scale.  The model was trained with these roundings.
enum class Deepseek41Round { None, Float8, Float4, Float4Scaled };

/// x [T][per_token][width] in place: the last kDeepseek41Rope values of each row turned by its token's position
/// (`freqs` [kDeepseek41Rope / 2]; `inverse` turns back; null: not turned), then rounded.  `ratio` > 0: the row is the
/// compressed one the token completes, at the position (pos + 1) / ratio - 1 times ratio.  width a multiple of 32.
void deepseek41_rotate_round(float* x, const int32_t* steps, int64_t n_tokens, int64_t per_token, int64_t width,
                             const float* freqs, bool inverse, int ratio, Deepseek41Round round, void* stream);

/// The compressor of ratio 2: kv and gate [T][512] kept in `raw` [ring][2][512] at pos % ring, and for a token whose
/// position is odd latent[t] = the two positions' kv weighted by the softmax of their gates, value by value.  Another
/// token's latent is its own kv (no reader).
void deepseek41_compress(const float* kv, const float* gate, const int32_t* steps, int64_t n_tokens, float* raw,
                         int64_t ring, float* latent, void* stream);

/// x [T][width] into its rows of `out`: `ratio` 0 at pos % ring, else at (pos + 1) / ratio - 1 for a token that completes
/// a compressed row.  FP16 (exact for the 8- and 4-bit roundings of ordinary magnitudes) or F32.
void deepseek41_store(const float* x, const int32_t* steps, int64_t n_tokens, int64_t width, int ratio, int64_t ring,
                      uint16_t* out, void* stream);
void deepseek41_store(const float* x, const int32_t* steps, int64_t n_tokens, int64_t width, int ratio, int64_t ring,
                      float* out, void* stream);

/// Of each token's kStepNBid scores [T][stride] the kStepWidth largest, their indices ascending in ids [T][cap], ties to
/// the lower index.
void deepseek41_topk(const float* scores, int64_t stride, const int32_t* select, int64_t n_tokens, int32_t* ids,
                     int64_t cap, void* stream);

/// The rows each token attends to, together: its window's from `window` [ring][512], oldest first, then the compressed
/// ones ids[t] names, into out [T][stride][512].
void deepseek41_gather(const uint16_t* window, int64_t ring, const uint16_t* compressed, const int32_t* ids, int64_t cap,
                       const int32_t* attend, int64_t n_tokens, int64_t stride, uint16_t* out, void* stream);

/// The Engram write: h [T][4][N] += gate value, kv [T][5 N] = a key for each stream, then the value they share; gate =
/// sigmoid(signed sqrt(|d|)), d = sum(h w key) / (rms(h) rms(key) sqrt(N)), w [4][N].
void deepseek41_engram_gate(float* h, const float* kv, const float* w, float eps, int64_t n_embd, int64_t n_tokens,
                            void* stream);

/// The first block's stream weights: pre [T][4] = 1, 0, 0, 0.
void deepseek41_pre_init(float* pre, int64_t n_tokens, void* stream);
/// The head's input: y [T][N] = sum_s pre[t][s] h[t][s].
void deepseek41_hc_read(const float* h, const float* pre, float* y, int64_t n_embd, int64_t n_tokens, void* stream);

}  // namespace strata::kernels

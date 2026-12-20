// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/gdp_chunk.hpp - chunkwise WY rank-3 Gated DeltaProduct (GDP) prefill scan on FP16 matrix engines
// (gdp_chunk.cpp); falls back to nemochonk_gdp_scan where no FP16 matrix engine is available or at short prompts.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace strata::prefill {

/// The forms the chunked GDP scan takes on q's device for value head width `v_dim` (currently 64) and rank `r`
/// (currently 3): 0, 1, 2 for a work-group covering all of a head's columns, half of them, or a quarter.
/// Empty when the GPU has no supported FP16 matrix engine (or XESTRATA_NO_XMX=1) or lacks local memory/scratch.
const std::vector<int>& gdp_chunk_forms(sycl::queue& q, int64_t n_heads, int64_t v_dim, int64_t r);

/// Run `T` tokens of rank-R Gated DeltaProduct in explicit form `form` (one of `gdp_chunk_forms`'s).
/// Layout matches `kernels::nemochonk_gdp_scan`:
///   state [128][H][V] FP32 in place;  q [T][H][128];  k [T][R][H][128];  v [T][R][H][V];
///   g [T][H];  beta [T][R][H];  out [T][H][V] (scaled by 1/sqrt(128)).
void gdp_chunk_run(sycl::queue& q, int form, int64_t n_heads, int64_t v_dim, int64_t r, float* state, const float* q_in,
                   const float* k_in, const float* v_in, const float* g_in, const float* beta_in, float* out,
                   int64_t T);

/// Auto-dispatched prompt GDP scan: uses the chunked WY matrix-engine scan when beneficial (timed once per device on
/// copies of the state, or controlled by XESTRATA_GDP_CHUNKED=0/1/auto), otherwise runs `kernels::nemochonk_gdp_scan`.
void gdp_prompt_scan(float* state, const float* q_in, const float* k_in, const float* v_in, const float* g_in,
                     const float* beta_in, float* out, int64_t n_heads, int64_t v_dim, int64_t r, int64_t T,
                     void* stream);

}  // namespace strata::prefill

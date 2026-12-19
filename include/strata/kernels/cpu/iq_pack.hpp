// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/cpu/iq_pack.hpp - i-quant expert rows with their codebook entries written out.
//
// An i-quant row names its values by codebook index: a CPU spends most of an expert on those lookups.  Written out as
// two bits a magnitude and one a sign (three bits and a sign for IQ3_XXS), a byte shuffle decodes a whole vector.  It
// costs 1.3 - 1.6 times the bytes; the integer sums are ggml's exactly.  A machine with RAM to spare and no AVX2
// gains the most.  IQ1_S, IQ2_S, IQ2_XXS, IQ2_XS and IQ3_XXS; other parts of an expert stay as they are.
#pragma once
#include "strata/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// The written-out layout of `f`'s experts: `p` is `f` with gu_packed / d_packed, its row sizes and its offsets.
/// False: this CPU or this layer gains nothing (no AVX, no such part, canonical or scaled rows).
bool iq_pack_fmt(const NativeFmt& f, NativeFmt& p);
/// One expert from `f`'s layout to `p`'s (iq_pack_fmt).
void iq_pack_expert(const NativeFmt& f, const NativeFmt& p, const uint8_t* src, uint8_t* dst);
/// out[t][r] = w_r . act[t] (Q8_K activations) for written-out rows [r0, r1) of ggml type `type`.
void iq_pack_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1);

namespace iq_pack {   // one file an instruction set: `kind` 1 ternary, 2 three magnitudes, 3 eight
void rows_avx(int kind, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1);
void rows_avx2(int kind, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
               int r0, int r1);
}  // namespace iq_pack
}  // namespace strata::kernels::cpu

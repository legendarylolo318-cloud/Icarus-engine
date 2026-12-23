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
/// A clamped squared ReLU leaves most of an ungated expert's intermediate at exactly zero (NemoChonk-Flash-422B: 81%).
/// Its IQ2_XXS down matrix by columns (d_sparse) computes only the others', with ggml's integer sums.
inline constexpr int kSparseTile = 256;   ///< rows a tile
int sparse_unit() noexcept;   ///< the rows this CPU computes at once: ranges of whole ones are the fastest
void iq_pack_down_sparse(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                         int r0, int r1);

namespace iq_pack {   // one file an instruction set: `kind` 1 ternary, 2 three magnitudes, 3 eight
void rows_avx(int kind, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
              int r0, int r1);
void rows_avx2(int kind, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
               int r0, int r1);
/// The columns with a nonzero activation, ascending, and where each 32 columns' end in `cols`; how many there are.
int active_columns(const void* act, int n, uint16_t* cols, uint16_t* ends);
/// 64 or 128 rows of a tile, its part'th (iq_sparse_avx.cpp): the same bits.
void sparse_64_avx(const uint8_t* tile, int part, int n, const void* act, const uint16_t* cols, const uint16_t* ends,
                   int count, float* out);
void sparse_128_avx2(const uint8_t* tile, int part, int n, const void* act, const uint16_t* cols, const uint16_t* ends,
                     int count, float* out);
}  // namespace iq_pack
}  // namespace strata::kernels::cpu

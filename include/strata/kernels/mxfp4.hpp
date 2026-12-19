// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/mxfp4.hpp - the one reading of MXFP4 (ggml type 39) that every product of it shares: the
// GPU's decode rows (Split<39>), its prompt products (Dec<39>) and the FP16 dequantizer.
//
// A block is 32 values: one E8M0 exponent scale byte `e` and 16 bytes of E2M1 nibbles (values 0..15 in low nibbles,
// 16..31 in high nibbles, as Q4_0).  ggml's kvalues_mxfp4 holds the E2M1 values doubled (0, 1, 2, 3, 4, 6, 8, 12 and
// their negatives), so they are exact int8 and the products are integer sums; the scale is halved via `e8m0_half`,
// matching ggml's ggml_e8m0_to_fp32_half.
#pragma once

#include <bit>
#include <cstdint>

namespace strata::kernels::mxfp4 {

inline constexpr int kType = 39;         ///< ggml's GGML_TYPE_MXFP4
inline constexpr int kBlock = 32;        ///< values a block
inline constexpr int kBlockBytes = 17;   ///< 1 E8M0 scale byte + 16 code bytes

/// Half an E8M0 scale (the codes are doubled): 0.5 * 2^(x - 127), matching ggml_e8m0_to_fp32_half.
constexpr float e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2u ? (0x00200000u << x) : ((uint32_t) (x - 1u) << 23);
    return std::bit_cast<float>(bits);
}

}  // namespace strata::kernels::mxfp4

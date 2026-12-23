// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/lane_xor.hpp - a sub-group's exchange by xor in one instruction on AMD's RDNA GPUs.
//
// The value of the lane OFF away by xor in a 32-lane sub-group: sycl::permute_group_by_xor with OFF known at compile
// time.  On AMD's RDNA GPUs intel/llvm lowers that call to ds_bpermute_b32, through the local-memory hardware with a
// wait each; DPP's row_xmask and v_permlanex16 move the same bits between registers.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels {

template<int OFF, class T>
inline T lane_xor(const sycl::sub_group& sg, T v) {
    static_assert(OFF == 1 || OFF == 2 || OFF == 4 || OFF == 8 || OFF == 16, "a 32-lane sub-group");
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    static_assert(sizeof(T) == 4, "32-bit values");
    const auto bits = sycl::bit_cast<uint32_t>(v);
    if constexpr (OFF == 16)
        return sycl::bit_cast<T>(
            (uint32_t) __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
    else   // 0x160 + m: row_xmask:m, within each half of 16 lanes
        return sycl::bit_cast<T>((uint32_t) __builtin_amdgcn_update_dpp(bits, bits, 0x160 + OFF, 0xf, 0xf, true));
#else
    return sycl::permute_group_by_xor(sg, v, OFF);
#endif
}

// The sum over 32 lanes, by halves: 16, 8, 4, 2, 1
inline float lane_sum(const sycl::sub_group& sg, float v) {
    v += lane_xor<16>(sg, v);
    v += lane_xor<8>(sg, v);
    v += lane_xor<4>(sg, v);
    v += lane_xor<2>(sg, v);
    v += lane_xor<1>(sg, v);
    return v;
}

// The same sum by 1, 2, 4, 8, 16: the tree, so the bits, of sycl::reduce_over_group(sg, v, plus) in intel/llvm's
// libclc for AMD (each step adds the block of lanes below; the highest lane's sum is the result)
inline float lane_sum_up(const sycl::sub_group& sg, float v) {
    v += lane_xor<1>(sg, v);
    v += lane_xor<2>(sg, v);
    v += lane_xor<4>(sg, v);
    v += lane_xor<8>(sg, v);
    v += lane_xor<16>(sg, v);
    return v;
}

// sycl::reduce_over_group(sg, v, plus), by registers where the tree is known to be the one above
inline float lane_reduce(const sycl::sub_group& sg, float v) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    return lane_sum_up(sg, v);
#else
    return sycl::reduce_over_group(sg, v, sycl::plus<float>());
#endif
}

// The lanes where `on` holds, bit i lane i's, and how many of a mask's lanes are below this one
inline uint32_t lane_mask(const sycl::sub_group& sg, bool on) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    return __builtin_amdgcn_ballot_w32(on);
#else
    return sycl::reduce_over_group(sg, (uint32_t) on << sg.get_local_linear_id(), sycl::bit_or<uint32_t>());
#endif
}
inline int lanes_below(const sycl::sub_group& sg, uint32_t mask) {
    return (int) sycl::popcount(mask & ((1u << sg.get_local_linear_id()) - 1u));
}

}  // namespace strata::kernels

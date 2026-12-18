// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Synthetic native experts for the network expert link's test and bench (net_experts_test, icarus-net-bench): a blob
// in a ggml type's layout, made from an index by ggml's own quantizer, so the worker's arithmetic is the real kernels'
// on weights of the real size without a model.  The blob of an index is the same on every run and machine.

#include "strata/kernels/cpu/native_expert.hpp"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::core::net::test {

/// [gate | up | down] of expert `index` in `f`'s layout (f from kernels::cpu::native_fmt).
inline void synth_native_blob(const kernels::cpu::NativeFmt& f, long long index, std::vector<uint8_t>& blob) {
    const int64_t H = f.n_embd, FF = f.n_ff;
    blob.assign(f.bytes, 0);
    std::vector<float> w((size_t) (H * FF));
    const float phase = 0.37f * (float) (index % 997);
    for (int m = 0; m < 3; ++m) {
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = 0.02f * std::sin((float) i * (0.17f + 0.011f * (float) m) + phase);
        const bool down = m == 2;
        const ggml_type type = (ggml_type) (down ? f.d_type : (m == 1 && f.up_type >= 0 ? f.up_type : f.gu_type));
        const size_t off = m == 0 ? 0 : m == 1 ? f.up_off : f.down_off;
        // gate/up: FF rows of H values; down: H rows of FF values
        const int64_t ncols = down ? FF : H;
        const std::vector<float> imat = ggml_quantize_requires_imatrix(type)
                                            ? std::vector<float>((size_t) ncols, 1.0f)
                                            : std::vector<float>();
        ggml_quantize_chunk(type, w.data(), blob.data() + off, 0, down ? H : FF, ncols,
                            imat.empty() ? nullptr : imat.data());
    }
}

}  // namespace strata::core::net::test

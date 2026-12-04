// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/geometries/qwen4_35b_a3b.hpp - Qwen4-35B-A3B (qwen4exp): Flash-Next's layer design at n_embd 2048,
// 40 layers (and one nextn layer the file appends as blk.40), 32 GDN value heads, 16 query heads, 256 experts of 512 with
// 8 a token, hc low rank 256.  Values from the GGUF's qwen4exp.* keys (unsloth/Qwen4-35B-A3B-GGUF).
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g{};
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 32;   // 8192
    g.ssm_value_dim = 128 * 32;                      // 4096
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_ff = 512;
    g.n_expert_used = 8;
    return g;
}();

}  // namespace strata::core

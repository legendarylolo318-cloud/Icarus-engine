// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/artifact/model_spec_test.cpp - read_model_spec on synthetic GGUFs (no model, no GPU).
//
//   1. qwen35moe (Ornith-1.5's shape): the trunk excludes the MTP layer, every 4th layer is full attention, the
//      shared expert counts as one when only its width is written, the gating defaults to softmax;
//   2. glm5next (Project Maya's spelling of glm5-next, GLM-5.3-Flash's shape): a layer without K/V heads is
//      recurrent, the three dense layers do not route and the MoE index starts after them, the per-layer clamp;
//   3. qwen3moe (llm-jp-4.1's shape): nothing recurrent, no shared expert;
//   (muse-glimmer: the window pattern, the one rotation base, the logits' scale and softcap)
//   4. deepseek41 (DeepSeek-V4.1-Flash's shape): each layer's K/V and index source, the Engram tables' numbers, the
//      sqrt(softplus) gating, the draft layers' ratios left out;
//   5. refusals, each naming what is wrong: an unknown architecture, a missing required key, an mHC of 3 streams, the
//      sqrt(softplus) gating on another architecture, an index source of another K/V source, n-gram arrays that do not
//      fit.
//
// The fixtures carry only the metadata the reader looks at, and one F32[8] tensor so the file has a data section.
// With a GGUF's path as its argument the test reads that file instead and prints what it found.
#include "strata/artifact/model_spec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// One metadata entry, already encoded after its key: the value type, then the value.
struct Kv {
    std::string key;
    std::vector<uint8_t> val;
};
Kv u32(const std::string& k, uint32_t v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 4);   // U32
    put<uint32_t>(e.val, v);
    return e;
}
Kv f32(const std::string& k, float v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 6);   // F32
    put<float>(e.val, v);
    return e;
}
Kv boolean(const std::string& k, bool v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 7);   // BOOL
    put<uint8_t>(e.val, v ? 1 : 0);
    return e;
}
Kv str(const std::string& k, const std::string& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 8);   // STRING
    put_str(e.val, v);
    return e;
}
Kv u32s(const std::string& k, const std::vector<uint32_t>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);   // ARRAY
    put<uint32_t>(e.val, 4);   // of U32
    put<uint64_t>(e.val, v.size());
    for (uint32_t x : v) put<uint32_t>(e.val, x);
    return e;
}
Kv f32s(const std::string& k, const std::vector<float>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);   // ARRAY
    put<uint32_t>(e.val, 6);   // of F32
    put<uint64_t>(e.val, v.size());
    for (float x : v) put<float>(e.val, x);
    return e;
}

// A GGUF v3 file with the metadata `kvs` and one F32[8] tensor, 32-byte aligned.
std::filesystem::path write_gguf(const std::vector<Kv>& kvs) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // n_tensors
    put<uint64_t>(b, kvs.size());    // n_kv
    for (const Kv& e : kvs) {
        put_str(b, e.key);
        b.insert(b.end(), e.val.begin(), e.val.end());
    }
    put_str(b, "t");
    put<uint32_t>(b, 1);             // n_dims
    put<uint64_t>(b, 8);
    put<uint32_t>(b, 0);             // F32
    put<uint64_t>(b, 0);             // offset from data_start
    b.resize((b.size() + 31) / 32 * 32 + 32, 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_model_spec_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

bool read(const std::vector<Kv>& kvs, strata::ModelSpec& s, std::string& err) {
    const auto path = write_gguf(kvs);
    bool ok;
    {
        strata::GgufFile g(path.string());
        ok = strata::read_model_spec(g, s, err);
    }
    std::filesystem::remove(path);
    return ok;
}

std::vector<Kv> qwen35moe() {
    const std::string a = "qwen35moe.";
    return {str("general.architecture", "qwen35moe"), u32(a + "block_count", 41), u32(a + "nextn_predict_layers", 1),
            u32(a + "embedding_length", 2048), u32(a + "context_length", 262144),
            u32(a + "attention.head_count", 16), u32(a + "attention.head_count_kv", 2),
            u32(a + "attention.key_length", 256), u32(a + "attention.value_length", 256),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-6f), u32(a + "rope.dimension_count", 64),
            u32s(a + "rope.dimension_sections", {11, 11, 10, 0}), f32(a + "rope.freq_base", 1e7f),
            u32(a + "ssm.conv_kernel", 4), u32(a + "ssm.inner_size", 4096), u32(a + "ssm.state_size", 128),
            u32(a + "ssm.time_step_rank", 32), u32(a + "ssm.group_count", 16),
            u32(a + "full_attention_interval", 4), u32(a + "expert_count", 256), u32(a + "expert_used_count", 8),
            u32(a + "expert_feed_forward_length", 512), u32(a + "expert_shared_feed_forward_length", 512)};
}

std::vector<Kv> glm5next(uint32_t hc) {
    const std::string a = "glm5next.";
    std::vector<uint32_t> kv(46, 0);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = (i % 4 == 3 || i == 45) ? 1 : 0;
    return {str("general.architecture", "glm5next"), u32(a + "block_count", 46), u32(a + "nextn_predict_layers", 1),
            u32(a + "embedding_length", 4096), u32(a + "attention.head_count", 64), u32s(a + "attention.head_count_kv", kv),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), u32(a + "expert_count", 288),
            u32(a + "expert_used_count", 8), u32(a + "expert_feed_forward_length", 2048),
            u32(a + "expert_shared_feed_forward_length", 2048), u32(a + "expert_shared_count", 1),
            u32(a + "leading_dense_block_count", 3), u32(a + "feed_forward_length", 12288),
            u32(a + "expert_gating_func", 2), boolean(a + "expert_weights_norm", true),
            f32(a + "expert_weights_scale", 2.5f), f32s(a + "swiglu_clamp_exp", std::vector<float>(46, 10.0f)),
            u32(a + "hyper_connection.count", hc), u32(a + "hyper_connection.sinkhorn_iterations", 20),
            u32(a + "kda.head_dim", 128), f32(a + "kda.gate_lower_bound", -5.0f),
            u32(a + "attention.q_lora_rank", 1536), u32(a + "attention.kv_lora_rank", 512),
            u32(a + "attention.indexer.head_count", 32), u32(a + "attention.indexer.key_length", 128),
            u32(a + "attention.indexer.top_k", 2048), u32(a + "attention.indexer.kpool", 4),
            boolean(a + "attention.indexer.kpool_select_tail", true)};
}

Kv u64s(const std::string& k, const std::vector<uint64_t>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);   // ARRAY
    put<uint32_t>(e.val, 10);  // of U64
    put<uint64_t>(e.val, v.size());
    for (uint64_t x : v) put<uint64_t>(e.val, x);
    return e;
}

std::vector<Kv> muse_glimmer() {
    const std::string a = "muse-glimmer.";
    return {str("general.architecture", "muse-glimmer"), u32(a + "block_count", 52), u32(a + "embedding_length", 6656),
            u32(a + "feed_forward_length", 19968), u32(a + "attention.head_count", 32),
            u32(a + "attention.head_count_kv", 2), u32(a + "attention.key_length", 128),
            u32(a + "attention.value_length", 128), u32(a + "attention.sliding_window", 2048),
            u32(a + "context_length", 1048576), f32(a + "rope.freq_base", 500000.0f),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), f32(a + "final_logit_softcapping", 20.0f),
            f32(a + "logit_scale", 0.1961161345243454f)};
}

std::vector<Kv> deepseek41() {
    const std::string a = "deepseek41.";
    std::vector<uint32_t> ratio(43, 0);   // 40 trunk layers and 3 draft layers
    for (size_t i = 2; i < 40; ++i) ratio[i] = i < 20 ? 2 : 1;
    std::vector<uint32_t> token_map(1000);   // longer than the 64 items GgufFile::get keeps
    for (size_t i = 0; i < token_map.size(); ++i) token_map[i] = (uint32_t) (i / 2);
    std::vector<uint64_t> offsets(48);
    for (size_t i = 0; i < offsets.size(); ++i) offsets[i] = i * 16000057;
    return {str("general.architecture", "deepseek41"), u32(a + "block_count", 40), u32(a + "embedding_length", 5120),
            u32(a + "attention.head_count", 64), u32(a + "attention.head_count_kv", 1),
            u32(a + "attention.key_length", 512), u32(a + "attention.value_length", 512),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-20f), u32(a + "rope.dimension_count", 64),
            f32(a + "rope.freq_base", 1e4f), f32(a + "attention.compress_rope_freq_base", 1.6e5f),
            str(a + "rope.scaling.type", "yarn"), f32(a + "rope.scaling.factor", 16.0f),
            u32(a + "rope.scaling.original_context_length", 65536), f32(a + "rope.scaling.yarn_beta_fast", 32.0f),
            f32(a + "rope.scaling.yarn_beta_slow", 1.0f),
            u32(a + "expert_count", 384), u32(a + "expert_used_count", 6), u32(a + "expert_feed_forward_length", 2304),
            u32(a + "expert_shared_count", 1), u32(a + "expert_gating_func", 4), boolean(a + "expert_weights_norm", true),
            f32(a + "expert_weights_scale", 1.5f), u32(a + "attention.q_lora_rank", 1280),
            u32(a + "attention.output_group_count", 8), u32(a + "attention.output_lora_rank", 1024),
            u32(a + "attention.sliding_window", 128), u32s(a + "attention.compress_ratios", ratio),
            u32s(a + "attention.kv_source_layers", {2, 8, 14, 20}),
            u32s(a + "attention.indexer.source_layers", {2, 8, 14, 20, 24, 28, 32, 36}),
            u32(a + "attention.indexer.head_count", 32), u32(a + "attention.indexer.key_length", 128),
            u32(a + "attention.indexer.top_k", 512), u32(a + "attention.indexer.candidate_source_layer", 20),
            u32(a + "attention.indexer.candidate_top_k_blocks", 2048),
            u32(a + "attention.indexer.candidate_block_size", 8), u32(a + "hyper_connection.count", 4),
            u32(a + "hyper_connection.sinkhorn_iterations", 20), f32(a + "hyper_connection.epsilon", 1e-6f),
            u32s(a + "ple.layers", {1, 14}), u32(a + "ple.ngram_size", 4), u32(a + "ple.heads_per_ngram", 8),
            u32(a + "embedding_length_per_layer_input", 256), u32(a + "engram.pad_token_id", 2),
            u64s(a + "ple.layer_multipliers", {76632096046245, 3, 5, 7, 11, 13, 17, 82619226485591}),
            u64s(a + "ple.head_offsets", offsets), u32s(a + "ple.head_vocab_sizes", std::vector<uint32_t>(48, 16000057)),
            u32s(a + "engram.token_map", token_map)};
}
/// `kvs` with the entry of e's key replaced by e.
std::vector<Kv> with(std::vector<Kv> kvs, const Kv& e) {
    for (Kv& k : kvs)
        if (k.key == e.key) k = e;
    return kvs;
}

/// What the reader finds in a real file (the argument).
int show(const char* path) {
    strata::ModelSpec s;
    std::string err;
    const strata::GgufFile g(path);
    if (!strata::read_model_spec(g, s, err)) { std::printf("%s\n", err.c_str()); return 1; }
    std::printf("%s: %lld layers, width %lld, %lld experts (%lld used, width %lld), gating %u, mHC %lld\n",
                s.arch_name.c_str(), (long long) s.n_layer, (long long) s.n_embd, (long long) s.n_expert,
                (long long) s.n_expert_used, (long long) s.n_ff_exp, (unsigned) s.gating, (long long) s.hc);
    for (size_t l = 0; l < s.compress_ratio.size(); ++l)
        std::printf("  layer %2zu: ratio %lld, K/V from %lld, index from %lld\n", l, (long long) s.compress_ratio[l],
                    (long long) s.kv_source[l], (long long) s.idx_source[l]);
    if (!s.engram_layers.empty())
        std::printf("  Engram: %zu layers, %lld rows of %lld each, last table ends at row %lld, %zu tokens mapped\n",
                    s.engram_layers.size(), (long long) s.engram_rows(), (long long) s.engram_dim,
                    (long long) (s.engram_offsets.back() + s.engram_sizes.back()), s.engram_token_map.size());
    return 0;
}

std::vector<Kv> qwen3moe() {
    const std::string a = "qwen3moe.";
    return {str("general.architecture", "qwen3moe"), u32(a + "block_count", 32), u32(a + "embedding_length", 2560),
            u32(a + "attention.head_count", 40), u32(a + "attention.head_count_kv", 4),
            u32(a + "attention.key_length", 128), f32(a + "attention.layer_norm_rms_epsilon", 1e-6f),
            f32(a + "rope.freq_base", 5e5f), u32(a + "expert_count", 128), u32(a + "expert_used_count", 8),
            u32(a + "expert_feed_forward_length", 960)};
}

std::vector<Kv> nemochonk() {
    const std::string a = "nemochonk.";
    std::vector<uint32_t> n_kv(40, 0), n_ff(40, 0), n_ff_exp(40, 0);
    for (size_t l : {3, 7, 12, 17, 22, 27, 32, 36}) n_kv[l] = 1;
    for (size_t l : {0, 1, 38, 39}) n_ff[l] = 12288;
    for (size_t l = 3; l <= 37; ++l) {
        if (l == 6 || l == 11 || l == 16 || l == 21 || l == 26 || l == 31 || l == 35) continue;
        n_ff_exp[l] = 4096;
    }
    return {str("general.architecture", "nemochonk"), u32(a + "block_count", 40), u32(a + "embedding_length", 3072),
            u32(a + "attention.head_count", 16), u32s(a + "attention.head_count_kv", n_kv),
            u32(a + "attention.key_length", 256), u32(a + "attention.value_length", 256),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-5f),
            f32(a + "attention.layer_norm_epsilon", 1e-6f), u32s(a + "feed_forward_length", n_ff),
            u32s(a + "expert_feed_forward_length", n_ff_exp), u32(a + "expert_count", 512),
            u32(a + "expert_used_count", 10), u32(a + "expert_shared_feed_forward_length", 4096),
            u32(a + "expert_shared_count", 1), u32(a + "moe_latent_size", 768),
            u32(a + "expert_gating_func", 2), boolean(a + "expert_weights_norm", true),
            f32(a + "expert_weights_scale", 3.16f), str(a + "router_bias_space", "score"),
            f32(a + "relu_clamp", 16.0f),
            u32(a + "hyper_connection.count", 3), u32(a + "ssm.conv_kernel", 4),
            u32(a + "ssm.state_size", 128), u32(a + "ssm.group_count", 24), u32(a + "ssm.time_step_rank", 24),
            u32(a + "ssm.inner_size", 1536), u32(a + "ssm.householder_count", 3),
            f32(a + "ssm.decay_min", 0.5f), u32(a + "attention.indexer.head_count", 4),
            u32(a + "attention.indexer.key_length", 128), u32(a + "attention.indexer.top_k", 2048)};
}
}  // namespace

static int run() {
    std::string err;

    std::printf("qwen35moe (Ornith-1.5)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(qwen35moe(), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::Qwen35Moe && s.n_layer == 40 && s.n_nextn == 1, "40 trunk layers and 1 MTP");
        check(s.recurrent[0] && s.recurrent[2] && !s.recurrent[3] && !s.recurrent[39] && !s.recurrent[40],
              "every 4th layer full attention, the MTP layer not recurrent");
        check(s.n_head_kv[3] == 2 && s.rope_sections.size() == 4 && s.rope_sections[2] == 10, "K/V heads, MRoPE sections");
        check(s.n_expert_shared == 1 && s.gating == strata::ExpertGating::Softmax, "one shared expert, softmax gating");
        check(s.n_moe_layers() == 40 && s.moe_index(5) == 5 && s.moe_index(40) == -1, "every trunk layer routes");
    }

    std::printf("glm5next (GLM-5.3-Flash, Project Maya's spelling)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(glm5next(4), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::Glm5Next && s.n_layer == 45 && s.n_nextn == 1, "45 trunk layers and 1 MTP");
        check(s.recurrent[0] && !s.recurrent[3] && s.recurrent[44] && !s.recurrent[45], "no K/V heads = KDA");
        check(!s.layer_routes(2) && s.moe_index(2) == -1 && s.moe_index(3) == 0 && s.moe_index(44) == 41,
              "the 3 dense layers do not route; the MoE index starts after them");
        check(s.n_moe_layers() == 42 && s.n_ff == 12288, "42 MoE layers, a 12288-wide dense FFN");
        check(s.gating == strata::ExpertGating::Sigmoid && s.expert_weights_norm && s.expert_weights_scale == 2.5,
              "sigmoid gating, normalised, x2.5");
        check(s.swiglu_clamp_exp.size() == 46 && s.swiglu_clamp_exp[10] == 10.0 && s.swiglu_clamp_shexp.empty(),
              "the per-layer clamp read, the absent one empty");
        check(s.hc == 4 && s.idx_kpool == 4 && s.idx_top_k == 2048 && s.idx_kpool_select_tail && s.kda_gate_lower_bound == -5.0,
              "mHC, indexer and KDA keys");
    }

    std::printf("qwen3moe (llm-jp-4.1)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(qwen3moe(), s, err);
        check(ok, ("reads: " + err).c_str());
        bool any = false;
        for (bool r : s.recurrent) any = any || r;
        check(s.n_layer == 32 && !any && s.n_expert_shared == 0 && s.n_head_kv[0] == 4, "full attention only, no shared expert");
    }

    std::printf("nemochonk (NemoChonk-Nano-95B-A7B)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(nemochonk(), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::NemoChonk && s.n_layer == 40 && s.hc == 3, "40 layers, 3-stream HC");
        check(s.recurrent[0] && !s.recurrent[3] && s.recurrent[4] && !s.recurrent[36], "32 GDP and 8 MQA layers");
        check(s.n_moe_layers() == 28 && s.moe_index(2) == -1 && s.moe_index(3) == 0 && s.moe_index(6) == -1 &&
                  s.moe_index(7) == 3 && s.moe_index(37) == 27 && s.moe_index(38) == -1,
              "28 non-contiguous MoE layers");
        check(s.moe_embd() == 768 && s.expert_no_gate() && s.layer_n_ff(0) == 12288 && s.layer_n_ff(2) == 0,
              "latent width 768, ungated experts, dense/empty FFN layers");
        check(s.ssm_householder_count == 3 && s.ssm_decay_min == 0.5 && s.relu_clamp == 16.0 &&
                  s.idx_n_head == 4 && s.idx_top_k == 2048,
              "GDP rank-3, decay_min, relu_clamp and Lightning Indexer keys");
    }
    std::printf("deepseek41 (DeepSeek-V4.1-Flash)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(deepseek41(), s, err);
        check(ok, ("reads: " + err).c_str());
        if (ok) {
            check(s.arch == strata::ModelArch::Deepseek41 && s.n_layer == 40 && s.compress_ratio.size() == 40,
                  "40 trunk layers, the draft layers' ratios left out");
            check(s.kv_source[0] == -1 && s.kv_source[1] == -1 && s.kv_source[2] == 2 && s.kv_source[7] == 2 &&
                      s.kv_source[8] == 8 && s.kv_source[19] == 14 && s.kv_source[39] == 20, "each layer's K/V source");
            check(s.idx_source[1] == -1 && s.idx_source[23] == 20 && s.idx_source[24] == 24 && s.idx_source[39] == 36,
                  "each layer's index source");
            check(s.gating == strata::ExpertGating::SqrtSoftplus && s.expert_weights_norm && s.expert_weights_scale == 1.5,
                  "sqrt(softplus) gating, normalised, x1.5");
            check(s.engram_rows() == 24 && s.engram_multipliers[0] == 76632096046245 &&
                      s.engram_multipliers[7] == 82619226485591 && s.engram_offsets[47] == 47LL * 16000057,
                  "Engram: 24 rows a position, the 64-bit multipliers whole");
            check(s.engram_token_map.size() == 1000 && s.engram_token_map[999] == 499, "the token map whole");
            check(s.n_ff_shexp == 2304, "the shared expert as wide as a routed one");
            check(s.o_groups == 8 && s.o_lora_rank == 1024 && s.window == 128 && s.cand_source == 20, "attention keys");
        }
    }

    std::printf("muse-glimmer (Muse-Glimmer-1.5-30B)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(muse_glimmer(), s, err);
        check(ok, ("reads: " + err).c_str());
        if (ok) {
            check(s.arch == strata::ModelArch::MuseGlimmer && s.dense() && s.n_layer == 52, "a dense model of 52 layers");
            check(s.swa_window == 2048 && s.swa[0] && s.swa[2] && !s.swa[3] && s.swa[4] && !s.swa[51],
                  "every 4th layer full attention, the others' window");
            check(s.rope_base == 500000.0 && s.rope_base_swa == 500000.0, "one rotation base");
            check(s.final_logit_softcap == 20.0 && s.logit_scale > 0.196 && s.logit_scale < 0.1962, "the logits' scale and softcap");
        }
    }

    std::printf("refusals\n");
    {
        strata::ModelSpec s;
        auto kvs = qwen3moe();
        kvs[0] = str("general.architecture", "llama");
        check(!read(kvs, s, err) && err.find("'llama'") != std::string::npos, "an unknown architecture, named");
        kvs = qwen3moe();
        kvs.erase(kvs.begin() + 8);   // expert_count
        check(!read(kvs, s, err) && err.find("qwen3moe.expert_count") != std::string::npos, "a missing key, named");
        check(!read(glm5next(3), s, err) && err.find("hyper_connection.count") != std::string::npos, "an mHC of 3 streams");
        check(!read(with(glm5next(4), u32("glm5next.expert_gating_func", 4)), s, err) &&
                  err.find("expert_gating_func 4") != std::string::npos, "sqrt(softplus) on another architecture");
        check(!read(with(deepseek41(), u32s("deepseek41.attention.indexer.source_layers", {2, 14, 20})), s, err) &&
                  err.find("layer 8") != std::string::npos, "an index made on another K/V source, its layer named");
        check(!read(with(deepseek41(), u32s("deepseek41.ple.head_vocab_sizes", {1, 2})), s, err) &&
                  err.find("ple arrays") != std::string::npos, "n-gram arrays that do not fit");
        check(!read(with(muse_glimmer(), f32("muse-glimmer.logit_scale", 0.0f)), s, err) &&
                  err.find("logit_scale") != std::string::npos, "a logit scale of 0");
    }

    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    try {
        return argc > 1 ? show(argv[1]) : run();
    } catch (const std::exception& e) {
        std::printf("model_spec_test: %s\n", e.what());
        return 1;
    }
}

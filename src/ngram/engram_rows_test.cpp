// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ngram/engram_rows_test.cpp - engram_rows (kernels/ngram.hpp), DeepSeek-V4.1-Flash's n-gram hash.
//
//   engram_rows_test                      a small made-up model against rows worked out apart (no model, no GPU)
//   engram_rows_test --gguf SHARD1 ID...  the real file: each token's table rows, and each Engram layer's first row's
//                                         first values, for a comparison with another program's
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

/// 2- and 3-grams of two heads at two layers; the padding is token 2's number, 9
strata::ModelSpec small_model() {
    strata::ModelSpec s;
    s.engram_layers = {1, 14};
    s.engram_ngram = 3;
    s.engram_heads = 2;
    s.engram_pad = 9;
    s.engram_token_map = {5, 7, 9, 11, 13, 11};
    s.engram_multipliers = {1000003, 70000000000001, 33, 9, 10, 12345678901234};
    s.engram_sizes = {101, 103, 107, 109, 113, 127, 131, 137};
    s.engram_offsets = {0, 101, 204, 311, 420, 533, 660, 791};
    return s;
}

int selftest() {
    const strata::ModelSpec s = small_model();
    const int32_t tokens[] = {0, 3, -1, 4, 1, 5, 9};   // a picture at 2, a token past the map at 6
    struct Case { size_t layer; int64_t p; int64_t rows[4]; const char* what; };
    const Case cases[] = {
        {0, 0, {85, 139, 269, 366}, "the first token: every predecessor the padding"},
        {0, 1, {37, 165, 233, 333}, "the second token"},
        {0, 3, {16, 169, 267, 380}, "after a picture: the tokens before it are cut too"},
        {0, 4, {69, 187, 240, 378}, "a picture two back"},
        {0, 5, {44, 130, 256, 408}, "a whole context"},
        {0, 6, {74, 195, 225, 355}, "a token past the map"},
        {1, 0, {426, 652, 759, 905}, "the second layer, the first token"},
        {1, 3, {467, 580, 687, 833}, "the second layer, after a picture"},
        {1, 6, {530, 643, 715, 857}, "the second layer, a token past the map"},
    };
    int fail = 0;
    for (const Case& c : cases) {
        int64_t got[4] = {};
        strata::kernels::engram_rows(s, c.layer, tokens, c.p, got);
        const bool ok = std::memcmp(got, c.rows, sizeof(got)) == 0;
        std::printf("  %-60s %s\n", c.what, ok ? "ok" : "FAIL");
        if (!ok) ++fail;
    }
    std::printf("%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}

int real(const char* path, const std::vector<int32_t>& tokens) {
    const strata::GgufModel m = strata::GgufModel::open(path);
    strata::ModelSpec s;
    std::string err;
    if (!strata::read_model_spec(m.meta(), s, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    size_t shard = 0;
    const strata::TensorInfo* t = m.find("per_layer_token_embd.weight", &shard);
    if (s.engram_layers.empty() || t == nullptr || !m.in_bounds(*t, shard) || t->shape.size() != 2 ||
        t->shape[0] != (uint64_t) s.engram_dim) {
        std::fprintf(stderr, "no usable Engram table\n");
        return 1;
    }
    std::vector<int64_t> rows((size_t) s.engram_rows());
    for (size_t p = 0; p < tokens.size(); ++p)
        for (size_t li = 0; li < s.engram_layers.size(); ++li) {
            strata::kernels::engram_rows(s, li, tokens.data(), (int64_t) p, rows.data());
            std::printf("%zu %zu:", p, li);
            for (const int64_t r : rows) {
                if (r < 0 || (uint64_t) r >= t->shape[1]) { std::printf(" row %lld past the table\n", (long long) r); return 1; }
                std::printf(" %lld", (long long) r);
            }
            std::printf("\n");
            if (std::strcmp(t->type_name(), "Q5_K") != 0 || s.engram_dim != 256) continue;
            float v[256];
            strata::dequantize_q5_K(m.shard(shard).tensor_data(*t) + (size_t) rows[0] * 176, v);
            std::printf("v %.9g %.9g %.9g %.9g\n", (double) v[0], (double) v[1], (double) v[100], (double) v[255]);
        }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4 || std::strcmp(argv[1], "--gguf") != 0) return selftest();
        std::vector<int32_t> tokens;
        for (int i = 3; i < argc; ++i) tokens.push_back((int32_t) std::strtol(argv[i], nullptr, 10));
        return real(argv[2], tokens);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "engram_rows_test: %s\n", e.what());
        return 1;
    }
}

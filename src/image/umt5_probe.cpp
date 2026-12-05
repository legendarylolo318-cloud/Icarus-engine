// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// icarus-image-umt5-probe: umT5-XXL's encoder (its first blocks, or all of them) on the token ids
// tools/image/umt5_ref.py chose, against its NumPy reference of Wan's own T5Encoder.
//
//   icarus-image-umt5-probe <umT5 .safetensors> <dir> [blocks [min cos]]
//
// The dir holds ids.npy [T] (int64) and want.npy [T][4096]; blocks 0: all.  Exit 0 when the states are within the
// cosine.

#include "strata/core/runtime.hpp"
#include "strata/image/umt5_encoder.hpp"
#include "strata/prefill/gemm.hpp"

#include "probe_npy.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: icarus-image-umt5-probe <umT5 .safetensors> <dir> [blocks [min cos]]\n");
        return 2;
    }
    const std::string path = argv[1], dir = argv[2];
    const int blocks = argc > 3 ? std::atoi(argv[3]) : 0;
    const double min_cos = argc > 4 ? std::atof(argv[4]) : 0.999;
    try {
        void* s = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        const auto ids64 = npy<int64_t>(dir + "/ids.npy");
        const auto want = npy<float>(dir + "/want.npy");
        const std::vector<int32_t> ids(ids64.begin(), ids64.end());
        strata::image::UmT5Encoder enc;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!enc.open(path, s, err, false, blocks)) throw std::runtime_error(err);
        const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        enc.set_block_budget(enc.block_min());
        std::printf("umt5 probe: %d blocks (%s), opened in %.1f s, %zu tokens, the tokenizer %zu bytes\n", enc.blocks(),
                    enc.w8a8() ? "W8A8" : "Q8_0", open_s, ids.size(), enc.spiece_model().size());
        if (want.size() != ids.size() * (size_t) enc.hidden()) throw std::runtime_error("want.npy's shape");
        int bad = 0;
        for (int run = 0; run < 2; ++run) {
            const auto t1 = std::chrono::steady_clock::now();
            const std::vector<float> got = enc.encode(ids);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            double dot = 0, ng = 0, nr = 0;
            for (size_t j = 0; j < got.size(); ++j) {
                dot += (double) got[j] * want[j];
                ng += (double) got[j] * got[j];
                nr += (double) want[j] * want[j];
            }
            const double cs = dot / std::sqrt(ng * nr);
            const bool ok = std::isfinite(cs) && cs >= min_cos;
            bad += ok ? 0 : 1;
            char what[32];
            std::snprintf(what, sizeof what, "run %d", run);
            compare(what, got.data(), want.data(), got.size());
            std::printf("  %.1f ms%s\n", ms, ok ? "" : "  FAIL: cos below the bound");
        }
        std::printf("%s\n", bad == 0 ? "all passed" : "FAILED");
        strata::prefill::Gemm::finish();
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "icarus-image-umt5-probe: %s\n", e.what());
        strata::prefill::Gemm::finish();
        return 1;
    }
}

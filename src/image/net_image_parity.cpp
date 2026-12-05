// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// net_image_parity: Qwen-Image's DiT split by blocks as the image helper runs it, against the whole DiT, in one
// process (no network): the host's blocks [0, K) and the helper's [K, N) through forward_tail, the hidden rows handed
// over in FP32 as the FP32 wire carries them.  Two steps of one context: the first computes the prefix's rows and
// fills each side's prefix cache, the second reads it (only the image's rows cross then).  The same products run on
// both sides, so the velocities agree to the rounding of the products' order.
//
//   net_image_parity [<Qwen-Image DiT .gguf> [K]]    (or XESTRATA_PARITY_QI_DIT; none: skipped)

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/qi_dit.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace si = strata::image;

/// The helper's side in this process: the tail's DiT, as MultiModelNetStageRunner drives it.
struct LocalTail : si::QiRemote {
    si::QiDit* tail = nullptr;
    bool set_sequence(int64_t n_text, int64_t target_pos, const std::vector<float>& pre_pos,
                      const std::vector<int32_t>& key_lim, const std::vector<std::pair<int64_t, int64_t>>& ref_spans,
                      bool second, std::string&) override {
        tail->set_tail_sequence(n_text, target_pos, pre_pos, key_lim, ref_spans, second);
        return true;
    }
    bool step_pipeline(const float* hid_in, int64_t, int64_t r0, int64_t, int64_t, int64_t H, int64_t W, float t,
                       bool prefix, bool second, const std::vector<int>& skip, float* img_out,
                       std::string&) override {
        if (second) tail->swap_context();
        tail->forward_tail(hid_in, r0, t, H, W, prefix, skip.empty() ? nullptr : &skip, img_out);
        if (second) tail->swap_context();
        return true;
    }
    bool open_fallback(int64_t, int64_t, void*, std::unique_ptr<si::QiDit>&, std::string& err) override {
        err = "no fallback in the parity check";
        return false;
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string path = argc > 1 ? argv[1] : "";
    if (path.empty()) {
        const char* e = strata::env_get("PARITY_QI_DIT");
        if (e != nullptr) path = e;
    }
    if (path.empty()) {
        std::printf("net_image_parity: skipped (no Qwen-Image DiT: give its .gguf or XESTRATA_PARITY_QI_DIT)\n");
        return 77;
    }
    try {
        void* s = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        std::string err;
        si::QiDit full, head, tail;
        if (!full.open(path, s, err)) throw std::runtime_error(err);
        const int N = full.total_blocks();
        const int K = argc > 2 ? std::atoi(argv[2]) : N / 2;
        if (K < 1 || K >= N) throw std::runtime_error("K must be between 1 and " + std::to_string(N - 1));
        if (!head.open_range(path, 0, K, s, err) || !tail.open_range(path, K, N, s, err)) throw std::runtime_error(err);
        for (si::QiDit* d : {&full, &head, &tail}) d->set_block_budget(d->block_min());
        auto remote = std::make_shared<LocalTail>();
        remote->tail = &tail;
        head.set_remote(remote);
        std::printf("net_image_parity: %s, blocks [0, %d) here and [%d, %d) on the \"helper\"\n", path.c_str(), K, K, N);

        const int64_t C = full.hidden(), ch = full.channels(), H = 32, W = 32, n_ctx = 48;
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> ctx((size_t) (n_ctx * C)), lat((size_t) (ch * H * W));
        for (float& v : ctx) v = nd(rng);
        for (float& v : lat) v = nd(rng);
        full.set_context(ctx.data(), n_ctx);
        head.set_context(ctx.data(), n_ctx);

        float *x = nullptr, *a = nullptr, *b = nullptr;
        const size_t bytes = lat.size() * 4;
        if (!strata::gpu::alloc_device(&x, bytes) || !strata::gpu::alloc_device(&a, bytes) ||
            !strata::gpu::alloc_device(&b, bytes))
            throw std::runtime_error("GPU memory");
        strata::gpu::copy(x, lat.data(), bytes);
        std::vector<float> ha(lat.size()), hb(lat.size());
        int bad = 0;
        const std::pair<float, bool> steps[] = {{1000.f, false}, {500.f, true}, {250.f, true}};
        for (const auto& [t, prefix] : steps) {
            full.forward(x, t, H, W, prefix, a);
            head.forward(x, t, H, W, prefix, b);
            strata::gpu::stream_sync(s);
            strata::gpu::copy(ha.data(), a, bytes);
            strata::gpu::copy(hb.data(), b, bytes);
            double big = 0, diff = 0;
            for (size_t i = 0; i < ha.size(); ++i) {
                big = std::max(big, (double) std::fabs(ha[i]));
                diff = std::max(diff, (double) std::fabs(ha[i] - hb[i]));
            }
            const double rel = big > 0 ? diff / big : diff;
            // the products' order is the same on both sides; what may differ is the int8 attention's K means, kept a
            // block at a time on each side (the same blocks): within 1e-3 of the largest value
            const bool ok = std::isfinite(rel) && rel < 1e-3;
            std::printf("%s t=%-5g prefix %s: max |a-b| %.3g of %.3g (%.2e)\n", ok ? "ok  " : "FAIL", t,
                        prefix ? "cached  " : "computed", diff, big, rel);
            bad += ok ? 0 : 1;
        }
        strata::gpu::free(x);
        strata::gpu::free(a);
        strata::gpu::free(b);
        std::printf("%s\n", bad == 0 ? "all passed" : "FAILED");
        strata::prefill::Gemm::finish();
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "net_image_parity: %s\n", e.what());
        strata::prefill::Gemm::finish();
        return 1;
    }
}

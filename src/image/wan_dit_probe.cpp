// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// icarus-image-wan-probe: Wan 2.2's DiT (an expert's first blocks, or all of them) on the inputs
// tools/image/wan_dit_ref.py made, against its NumPy reference of Wan's own forward: two contexts (a prompt and a
// negative one) in one call, as a guided step runs them.
//
//   icarus-image-wan-probe <DiT .safetensors> <dir> [blocks [min cos]]
//
// The dir holds x.npy [T][64], y.npy [T][80], ctx0.npy and ctx1.npy [rows][4096], shape.npy (F, h, w, t x 1000, as
// int64) and want.npy [2][T][64]; blocks 0: all.  Exit 0 when each context's velocity is within the cosine.

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/wan_dit.hpp"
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
        std::fprintf(stderr, "usage: icarus-image-wan-probe <DiT .safetensors> <dir> [blocks [min cos]]\n");
        return 2;
    }
    const std::string path = argv[1], dir = argv[2];
    const int blocks = argc > 3 ? std::atoi(argv[3]) : 0;
    const double min_cos = argc > 4 ? std::atof(argv[4]) : 0.999;
    try {
        void* s = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        std::vector<int64_t> xs, ys, c0s, c1s;
        const auto x = npy<float>(dir + "/x.npy", &xs);
        const auto y = npy<float>(dir + "/y.npy", &ys);
        const auto c0 = npy<float>(dir + "/ctx0.npy", &c0s);
        const auto c1 = npy<float>(dir + "/ctx1.npy", &c1s);
        const auto shape = npy<int64_t>(dir + "/shape.npy");
        const auto want = npy<float>(dir + "/want.npy");
        if (shape.size() != 4) throw std::runtime_error("shape.npy: F, h, w, t x 1000");
        const int64_t F = shape[0], h = shape[1], w = shape[2], T = F * h * w;
        const float t = (float) shape[3] / 1000.f;
        if (xs.size() != 2 || xs[0] != T || xs[1] != 64 || ys[1] != 80 || want.size() != (size_t) (2 * T * 64))
            throw std::runtime_error("the inputs' shapes do not match shape.npy");

        strata::image::WanDit dit;
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!dit.open(path, s, err, false, blocks)) throw std::runtime_error(err);
        const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        dit.set_block_budget(dit.block_min());
        std::printf("wan probe: %d blocks (%s), opened in %.1f s, T %lld (%lld x %lld x %lld), t %g\n", dit.blocks(),
                    dit.w8a8() ? "W8A8" : "Q8_0", open_s, (long long) T, (long long) F, (long long) h, (long long) w,
                    t);
        dit.set_context(0, c0.data(), c0s[0]);
        dit.set_context(1, c1.data(), c1s[0]);
        float *dx = nullptr, *dy = nullptr, *dout = nullptr;
        if (!strata::gpu::alloc_device(&dx, x.size() * 4) || !strata::gpu::alloc_device(&dy, y.size() * 4) ||
            !strata::gpu::alloc_device(&dout, want.size() * 4))
            throw std::runtime_error("GPU memory");
        strata::gpu::copy(dx, x.data(), x.size() * 4);
        strata::gpu::copy(dy, y.data(), y.size() * 4);
        std::vector<float> got(want.size());
        int bad = 0;
        for (int run = 0; run < 2; ++run) {   // the second run reads the kept keys and values and K's means
            dit.forward(dx, dy, t, F, h, w, 2, dout);
            strata::gpu::stream_sync(s);
            strata::gpu::copy(got.data(), dout, got.size() * 4);
            for (int i = 0; i < 2; ++i) {
                const float* g = got.data() + (size_t) i * T * 64;
                const float* r = want.data() + (size_t) i * T * 64;
                double dot = 0, ng = 0, nr = 0;
                for (int64_t j = 0; j < T * 64; ++j) {
                    dot += (double) g[j] * r[j];
                    ng += (double) g[j] * g[j];
                    nr += (double) r[j] * r[j];
                }
                const double cs = dot / std::sqrt(ng * nr);
                const bool ok = std::isfinite(cs) && cs >= min_cos;
                bad += ok ? 0 : 1;
                char what[32];
                std::snprintf(what, sizeof what, "run %d ctx %d", run, i);
                compare(what, g, r, (size_t) (T * 64));
                if (!ok) std::printf("FAIL: cos below %g\n", min_cos);
            }
        }
        strata::gpu::free(dx);
        strata::gpu::free(dy);
        strata::gpu::free(dout);
        std::printf("%s\n", bad == 0 ? "all passed" : "FAILED");
        strata::prefill::Gemm::finish();
        return bad == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "icarus-image-wan-probe: %s\n", e.what());
        strata::prefill::Gemm::finish();
        return 1;
    }
}

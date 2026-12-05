// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// icarus-image-wan-video-vae-probe: Wan 2.1's VAE for video (decode and encode) on the inputs tools/image/wan_video_vae_ref.py
// made, against its NumPy port of Wan's own vae2_1.py.
//
//   icarus-image-wan-video-vae-probe <VAE .safetensors> <dir> [min cos]
//
// The dir holds z.npy [16][F][h][w] and dec.npy [frames][8h][8w][3] (the decode), video.npy [T][H][W][3] and enc.npy
// [16][Fl][H/8][W/8] (the encode).  Exit 0 when both are within the cosine.

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/wan_video_vae.hpp"
#include "strata/prefill/gemm.hpp"

#include "probe_npy.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool check(const char* what, const std::vector<float>& got, const std::vector<float>& want, double min_cos) {
    double dot = 0, ng = 0, nr = 0;
    for (size_t j = 0; j < got.size(); ++j) {
        dot += (double) got[j] * want[j];
        ng += (double) got[j] * got[j];
        nr += (double) want[j] * want[j];
    }
    const double cs = dot / std::sqrt(ng * nr);
    compare(what, got.data(), want.data(), got.size());
    const bool ok = std::isfinite(cs) && cs >= min_cos;
    if (!ok) std::printf("FAIL: %s below cos %g\n", what, min_cos);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: icarus-image-wan-video-vae-probe <VAE .safetensors> <dir> [min cos]\n");
        return 2;
    }
    const std::string path = argv[1], dir = argv[2];
    const double min_cos = argc > 3 ? std::atof(argv[3]) : 0.999;
    try {
        void* s = strata::core::Runtime::get().create_stream();
        strata::prefill::Gemm::prepare();
        std::vector<int64_t> zs, ds, vs, es;
        const auto z = npy<float>(dir + "/z.npy", &zs);
        const auto dec = npy<float>(dir + "/dec.npy", &ds);
        const auto vid = npy<float>(dir + "/video.npy", &vs);
        const auto enc = npy<float>(dir + "/enc.npy", &es);
        strata::image::WanVideoVae vae;
        std::string err;
        if (!vae.open(path, s, err)) throw std::runtime_error(err);
        const int64_t F = zs[1], h = zs[2], w = zs[3], T = vs[0], H = vs[1], W = vs[2];
        std::printf("wan video vae probe: decode %lld x %lld x %lld (%.0f MiB), encode %lld x %lld x %lld (%.0f MiB)\n",
                    (long long) F, (long long) h, (long long) w, vae.decode_bytes(h, w) / 1048576.0, (long long) T,
                    (long long) H, (long long) W, vae.encode_bytes(H, W) / 1048576.0);
        float *dz = nullptr, *drgb = nullptr, *dv = nullptr, *de = nullptr;
        if (!strata::gpu::alloc_device(&dz, z.size() * 4) || !strata::gpu::alloc_device(&drgb, dec.size() * 4) ||
            !strata::gpu::alloc_device(&dv, vid.size() * 4) || !strata::gpu::alloc_device(&de, enc.size() * 4))
            throw std::runtime_error("GPU memory");
        strata::gpu::copy(dz, z.data(), z.size() * 4);
        strata::gpu::copy(dv, vid.data(), vid.size() * 4);
        std::vector<float> got_d(dec.size()), got_e(enc.size());
        bool ok = true;
        for (int run = 0; run < 2; ++run) {   // the second reads the kept frames from a clean start again
            const auto t0 = std::chrono::steady_clock::now();
            vae.decode(dz, F, h, w, drgb);
            const auto t1 = std::chrono::steady_clock::now();
            vae.encode(dv, T, H, W, de);
            const auto t2 = std::chrono::steady_clock::now();
            strata::gpu::copy(got_d.data(), drgb, got_d.size() * 4);
            strata::gpu::copy(got_e.data(), de, got_e.size() * 4);
            std::printf("run %d: decode %.1f ms, encode %.1f ms\n", run,
                        std::chrono::duration<double, std::milli>(t1 - t0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count());
            ok = check("decode", got_d, dec, min_cos) && ok;
            ok = check("encode", got_e, enc, min_cos) && ok;
        }
        strata::gpu::free(dz);
        strata::gpu::free(drgb);
        strata::gpu::free(dv);
        strata::gpu::free(de);
        std::printf("%s\n", ok ? "all passed" : "FAILED");
        strata::prefill::Gemm::finish();
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "icarus-image-wan-video-vae-probe: %s\n", e.what());
        strata::prefill::Gemm::finish();
        return 1;
    }
}

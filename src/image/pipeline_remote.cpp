// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/pipeline_remote.cpp - shared CFG parallel step and VAE offload helpers for all image pipelines.

#include "strata/core/gpu.hpp"
#include "strata/image/pipeline.hpp"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

namespace strata::image {

bool try_remote_cfg(void* stream, int64_t N, const float* xx, float sigma_or_t, int64_t h, int64_t w,
                    const std::vector<int>& skip, ImageCfgRemote* remote, bool& lost,
                    const std::function<void()>& run_cond, const std::function<void()>& run_uncond, float* out) {
    if (remote == nullptr || lost) return false;
    gpu::stream_sync(stream);   // gpu::copy runs on the runtime's own queue: the step's input made first
    if (remote->adaptive()) {   // the previous step ended here (its work synced): its time is now's minus its start
        ImageCfgRemote::Timing& tm = remote->timing;
        const double now =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const double dt = tm.t0 >= 0.0 ? now - tm.t0 : 0.0;
        tm.t0 = now;
        ++tm.step;
        if (tm.step == 3) tm.here_ms = dt;   // step 2: both branches here
        if (tm.step == 4 && tm.timed) {      // step 3: the helper's branch beside this PC's
            tm.split_ms = dt;
            tm.here = tm.split_ms > 0.95 * tm.here_ms;
            remote->skip_jobs = tm.here && remote->tested ? ImageCfgRemote::kSkipJobs : 0;
            remote->tested = true;
            if (tm.here) {
                std::fprintf(stderr,
                             "icarus-image: image helper CFG: a step took %.0f ms with the helper, %.0f ms here alone: "
                             "the rest of this job runs here, and the next %d\n",
                             tm.split_ms, tm.here_ms, remote->skip_jobs);
                std::fflush(stderr);
            }
        }
        if (tm.step <= 2 || tm.here) return false;
    }
    std::vector<float> hx((size_t) N), hy((size_t) N);
    if (!gpu::copy(hx.data(), xx, (size_t) N * sizeof(float)))
        throw std::runtime_error(std::string("image engine: copy: ") + gpu::last_error());
    bool ok = false;
    std::string err;
    std::thread thr([&] { ok = remote->cfg_step(hx.data(), N, sigma_or_t, h, w, skip, hy.data(), err); });
    run_cond();
    gpu::stream_sync(stream);
    thr.join();
    if (ok) {
        if (!gpu::copy(out + N, hy.data(), (size_t) N * sizeof(float)))
            throw std::runtime_error(std::string("image engine: copy: ") + gpu::last_error());
    } else {
        lost = true;
        std::fprintf(stderr, "icarus-image: WARNING: the image helper dropped (%s): running CFG branch locally\n",
                     err.c_str());
        std::fflush(stderr);
        run_uncond();
    }
    return true;
}

bool try_remote_vae_decode(int64_t n_lat, const float* d_lat, int64_t th, int64_t tw, int64_t w, int64_t h,
                           ImageVaeRemote* remote, bool& lost, std::vector<uint8_t>& rgba_out) {
    if (remote == nullptr || lost) return false;
    gpu::device_sync();   // the latent's last writes (on the engine's streams) done before gpu::copy reads it
    std::vector<float> hlat((size_t) n_lat);
    if (!gpu::copy(hlat.data(), d_lat, (size_t) n_lat * sizeof(float)))
        throw std::runtime_error(std::string("image engine: copy: ") + gpu::last_error());
    std::string err;
    if (remote->decode(hlat.data(), n_lat, th, tw, w, h, rgba_out, err)) return true;
    lost = true;
    std::fprintf(stderr, "icarus-image: WARNING: remote VAE decode failed (%s): decoding locally\n", err.c_str());
    std::fflush(stderr);
    return false;
}

}  // namespace strata::image

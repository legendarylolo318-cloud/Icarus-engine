// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// wan_pipeline_test: WanVideoPipeline's host rules against Wan's own numbers: wan/utils/fm_solvers.py's
// get_sampling_sigmas and wan/image2video.py's video size (both worked out with NumPy).

#include "strata/image/wan_pipeline.hpp"

#include <cmath>
#include <cstdio>

int main() {
    int bad = 0;
    // get_sampling_sigmas(4, 5.0): linspace(1, 0, 5)[:4] shifted
    const float want[] = {1.0f, 0.9375f, 0.8333333f, 0.625f, 0.f};
    const auto s = strata::image::wan_sigmas(4, 5.0f);
    if (s.size() != 5) {
        std::printf("FAIL: %zu sigmas\n", s.size());
        ++bad;
    } else {
        for (int i = 0; i < 5; ++i) {
            if (std::fabs(s[(size_t) i] - want[i]) > 1e-6f) {
                std::printf("FAIL: sigma %d %g, want %g\n", i, s[(size_t) i], want[i]);
                ++bad;
            }
        }
    }
    // a 1280 x 720 picture within 480 x 832 pixels: lat_h 58, lat_w 104; 720 x 1280 turned: 104 and 58
    struct Case {
        int64_t w, h, area, ow, oh;
    } cases[] = {{1280, 720, 399360, 832, 464}, {720, 1280, 399360, 464, 832}, {800, 640, 122880, 384, 304}};
    for (const auto& c : cases) {
        int64_t ow = 0, oh = 0;
        strata::image::wan_video_size(c.w, c.h, c.area, ow, oh);
        if (ow != c.ow || oh != c.oh) {
            std::printf("FAIL: %lld x %lld in %lld: %lld x %lld, want %lld x %lld\n", (long long) c.w, (long long) c.h,
                        (long long) c.area, (long long) ow, (long long) oh, (long long) c.ow, (long long) c.oh);
            ++bad;
        }
    }
    std::printf("%s\n", bad == 0 ? "all passed" : "FAILED");
    return bad == 0 ? 0 : 1;
}

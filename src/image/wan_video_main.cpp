// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// icarus-image-wan-video: Wan 2.2 A14B's image-to-video from the command line (WanVideoPipeline), the prompts as umT5's
// ids (tools/image/wan_video.py tokenizes them and runs this).
//
//   icarus-image-wan-video --high <expert> --low <expert> --text <umT5> --image <picture> --ids <file> --out <stem>
//       [--neg-ids <file>] [--vae <VAE>] [--frames 81] [--area 399360] [--steps 40] [--shift 5] [--cfg 3.5]
//       [--cfg-high X] [--cfg-low X] [--seed N] [--fps 16]
//
// An ids file holds the ids as decimal numbers separated by white space.  The video goes to <stem>.mp4 (or .webm:
// video_io.hpp's Writer), and its frames' size follows the picture's aspect within --area pixels.

#include "strata/core/gpu.hpp"
#include "strata/image/qi_image_io.hpp"
#include "strata/image/wan_pipeline.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/video/video_io.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> read_ids(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<int32_t> ids;
    long long v = 0;
    while (f >> v) ids.push_back((int32_t) v);
    if (ids.empty()) throw std::runtime_error(path + ": no ids");
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::string(argv[i]).rfind("--", 0) != 0) {
            std::fprintf(stderr, "icarus-image-wan-video: unexpected %s\n", argv[i]);
            return 2;
        }
        a[argv[i] + 2] = argv[i + 1];
    }
    for (const char* k : {"high", "low", "text", "image", "ids", "out"}) {
        if (!a.count(k)) {
            std::fprintf(stderr,
                         "usage: icarus-image-wan-video --high <expert> --low <expert> --text <umT5> --image <picture> "
                         "--ids <file> --out <stem> [--neg-ids <file>] [--vae <VAE>] [--frames 81] [--area 399360] "
                         "[--steps 40] [--shift 5] [--cfg 3.5] [--cfg-high X] [--cfg-low X] [--seed N] [--fps 16]\n");
            return 2;
        }
    }
    auto num = [&](const char* k, double d) { return a.count(k) ? std::atof(a[k].c_str()) : d; };
    try {
        strata::prefill::Gemm::prepare();
        strata::image::WanVideoPipeline p;
        std::string err;
        if (!p.open(a["high"], a["low"], a["text"], a.count("vae") ? a["vae"] : "", err)) throw std::runtime_error(err);
        strata::image::WanVideoRequest r;
        r.ids = read_ids(a["ids"]);
        if (a.count("neg-ids")) r.neg_ids = read_ids(a["neg-ids"]);
        r.image.rgba = strata::image::load_rgba8(a["image"], r.image.width, r.image.height, err);
        if (r.image.rgba.empty()) throw std::runtime_error(a["image"] + ": " + err);
        strata::image::wan_video_size(r.image.width, r.image.height, (int64_t) num("area", 480.0 * 832.0), r.width,
                                      r.height);
        r.frames = (int64_t) num("frames", 81);
        r.steps = (int) num("steps", 40);
        r.shift = (float) num("shift", 5.0);
        r.cfg_high = (float) num("cfg-high", num("cfg", 3.5));
        r.cfg_low = (float) num("cfg-low", num("cfg", 3.5));
        r.seed = a.count("seed") ? std::strtoull(a["seed"].c_str(), nullptr, 10) : 0;
        const auto t0 = std::chrono::steady_clock::now();
        r.stage = [&](const char* s) {
            std::fprintf(stderr, "icarus-image-wan-video: %s (%.0f s)\n", s,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        };
        r.step = [&](int i, int n) {
            std::fprintf(stderr, "icarus-image-wan-video: step %d / %d (%.0f s)\n", i, n,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return true;
        };
        std::fprintf(stderr, "icarus-image-wan-video: %lld frames of %lld x %lld, %d steps, %zu + %zu ids\n",
                     (long long) r.frames, (long long) r.width, (long long) r.height, r.steps, r.ids.size(),
                     r.neg_ids.size());
        strata::image::WanVideoTimes tm;
        const auto frames = p.generate(r, &tm);
        strata::video::Writer wr(a["out"], r.width, r.height, num("fps", 16.0), strata::video::WriteOptions{});
        wr.write(frames.data(), r.frames);
        wr.finish();
        std::printf("icarus-image-wan-video: %s\n"
                    "  text %.1f s, condition %.1f s, high: open %.1f s + %d steps %.1f s, low: open %.1f s + %d steps "
                    "%.1f s, decode %.1f s, peak VRAM %.0f MiB\n",
                    wr.path().c_str(), tm.text, tm.condition, tm.open_high, tm.high_steps, tm.high, tm.open_low,
                    tm.low_steps, tm.low, tm.decode, tm.peak_vram / 1048576.0);
        strata::prefill::Gemm::finish();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "icarus-image-wan-video: %s\n", e.what());
        strata::prefill::Gemm::finish();
        return 1;
    }
}

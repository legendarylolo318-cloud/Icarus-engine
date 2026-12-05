// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/wan_pipeline.hpp - Wan 2.2 A14B's image-to-video: a first frame and a prompt to a video, as
// Wan's own wan/image2video.py (WanI2V.generate) makes it, on the image engine's parts: umT5-XXL (UmT5Encoder), Wan
// 2.1's VAE (WanVideoVae) and the two experts (WanDit), the high-noise one for the steps at or above the boundary's
// timestep, the low-noise one after.
//
// The condition: the first frame resized to the video's size, then frames of zeros, through the VAE's encoder (its
// latent's 16 channels a pixel), after a mask's 4 (1 on the first latent frame, 0 after: the first frame's four
// repeats of Wan's msk); the noise PyTorch's CPU generator's (torch_cpu_randn) of the latent [16][F][h][w] for the
// seed.  The sampler is the flow Euler of flow_sampler.hpp with classifier-free guidance (each expert's own scale) on
// Wan's dpm++ grid of sigmas: 1 down to 1 / steps, shifted (shift s / (1 + (shift - 1) s)), then 0.  Wan's default
// solver is UniPC; Euler on the same sigmas is the flow models' plain one.
//
// One part is on the GPU at a time, the others' memory given back: the text encoder (both prompts), the VAE's
// encoder, each expert in turn (opened, its steps, closed: its 8-bit blocks are made on the host when it opens), the
// VAE's decoder.
#pragma once

#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

class WanRemote;

/// Wan's sigmas for its dpm++ solver (wan/utils/fm_solvers.py's get_sampling_sigmas): `steps` of them from 1 down,
/// shifted, then the terminal 0.
std::vector<float> wan_sigmas(int steps, float shift);

/// The video's latent size for a first frame of w x h within `area` pixels (wan/image2video.py's lat_h and lat_w:
/// the aspect kept, each side a multiple of 16 pixels).
void wan_video_size(int64_t w, int64_t h, int64_t area, int64_t& out_w, int64_t& out_h);

struct WanVideoRequest {
    std::vector<int32_t> ids, neg_ids;   // umT5's ids of the prompt and of the negative prompt, </s> included
    QiRef image;                          // the first frame, RGBA8
    int64_t width = 832, height = 480;    // multiples of 16
    int64_t frames = 81;                  // 1 + 4k
    int steps = 40;
    float shift = 5.0f;
    float cfg_high = 3.5f, cfg_low = 3.5f;   // the experts' guidance scales (1: no negative pass)
    float boundary = 0.9f;                    // the share of the 1000 timesteps where the low-noise expert takes over
    uint64_t seed = 0;
    // after each step (from 1) of all: false stops the request (QiStopped)
    std::function<bool(int, int)> step;
    // the stage now ("text", "condition", "high", "low", "decode"), for a log
    std::function<void(const char*)> stage;
};

struct WanVideoTimes {
    double text = 0, condition = 0, open_high = 0, high = 0, open_low = 0, low = 0, decode = 0;
    int high_steps = 0, low_steps = 0;
    uint64_t peak_vram = 0;
};

class WanVideoPipeline {
public:
    /// The experts' files, umT5-XXL's and the VAE's (empty: the one the high-noise expert's file carries under
    /// `vae.`).  Checks what they are; nothing is read onto the GPU until a video is made.
    bool open(const std::string& high, const std::string& low, const std::string& text, const std::string& vae,
              std::string& err);

    /// The video's frames, RGB8 [frames][height][width][3].
    std::vector<uint8_t> generate(const WanVideoRequest& r, WanVideoTimes* times = nullptr);

    /// Optional factory that returns a remote tail runner (blocks [split_k, total_blocks)) when the image helper
    /// should share an expert, or nullptr to run the expert locally.
    using RemoteFactory = std::function<std::shared_ptr<WanRemote>(
        const std::string& dit_path, int64_t T, int n_ctx, uint64_t act_vram, int& split_k, int& total_blocks)>;
    void set_remote_factory(RemoteFactory fn) { remote_factory_ = std::move(fn); }

private:
    std::string high_, low_, text_, vae_;
    void* s_ = nullptr;
    RemoteFactory remote_factory_;
};

}  // namespace strata::image

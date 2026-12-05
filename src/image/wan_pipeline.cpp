// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/wan_pipeline.cpp - see include/strata/image/wan_pipeline.hpp.

#include "strata/image/wan_pipeline.hpp"

#include "sigmas.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/flow_sampler.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/img_crop.hpp"
#include "strata/image/moss_pipeline.hpp"
#include "strata/image/umt5_encoder.hpp"
#include "strata/image/wan_dit.hpp"
#include "strata/image/wan_video_vae.hpp"
#if defined(STRATA_NET_IMAGE)
#include "strata/image/net_image_models.hpp"
#endif

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace strata::image {

namespace gpu = strata::gpu;

namespace {

using clock_t_ = std::chrono::steady_clock;
double since(clock_t_::time_point t0) { return std::chrono::duration<double>(clock_t_::now() - t0).count(); }

// the tokens [F h w][4 L] (channel c of the patch's pixel (m, n) at c * 4 + m * 2 + n) of a latent [L][F][2h][2w],
// written at column `col` of rows `ld` wide, and back
void latent_to_tokens(const float* z, int64_t L, int64_t F, int64_t h, int64_t w, float* x, int64_t ld, int64_t col,
                      void* s) {
    q_of(s).parallel_for(sycl::range<1>((size_t) (F * h * w * 4 * L)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t t = i / (4 * L), j = i - t * 4 * L, c = j / 4, m = (j / 2) % 2, n = j % 2;
        const int64_t f = t / (h * w), yx = t - f * h * w, y = yx / w, xx = yx - y * w;
        x[t * ld + col + j] = z[((c * F + f) * 2 * h + 2 * y + m) * 2 * w + 2 * xx + n];
    });
}

void tokens_to_latent(const float* x, int64_t L, int64_t F, int64_t h, int64_t w, float* z, void* s) {
    q_of(s).parallel_for(sycl::range<1>((size_t) (F * h * w * 4 * L)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t t = i / (4 * L), j = i - t * 4 * L, c = j / 4, m = (j / 2) % 2, n = j % 2;
        const int64_t f = t / (h * w), yx = t - f * h * w, y = yx / w, xx = yx - y * w;
        z[((c * F + f) * 2 * h + 2 * y + m) * 2 * w + 2 * xx + n] = x[i];
    });
}

// the condition's mask: columns 0 .. 15 of y [F h w][80], 1 on the first latent frame's tokens, 0 after
void mask_tokens(float* y, int64_t F, int64_t hw, void* s) {
    q_of(s).parallel_for(sycl::range<1>((size_t) (F * hw * 16)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t t = i / 16, j = i - t * 16;
        y[t * 80 + j] = t < hw ? 1.f : 0.f;
    });
}

// the VAE's frames [T][H][W][3] (-1 .. 1) to bytes
void rgb_bytes(const float* rgb, int64_t n, uint8_t* out, void* s) {
    q_of(s).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const float v = (sycl::clamp(rgb[id[0]], -1.f, 1.f) + 1.f) * 127.5f;
        out[id[0]] = (uint8_t) sycl::floor(v + 0.5f);
    });
}

template <class T>
T* device(size_t count, const char* what) {
    T* p = nullptr;
    if (!gpu::alloc_device(&p, count * sizeof(T)))
        throw std::runtime_error(std::string("image engine (Wan): GPU memory for ") + what + ": " + gpu::last_error());
    return p;
}

struct DevFree {
    void operator()(void* p) const { gpu::free(p); }
};
template <class T>
using DevPtr = std::unique_ptr<T, DevFree>;

// the room the engine may take now: what is free, less the driver's margin, within XESTRATA_VRAM_LIMIT_MIB
uint64_t room_now() { return vram_cap(free_vram()); }

}  // namespace

std::vector<float> wan_sigmas(int steps, float shift) {
    std::vector<float> s;
    for (int i = 0; i < steps; ++i) {
        const double t = 1.0 - (double) i / (double) steps;   // np.linspace(1, 0, steps + 1)[:steps]
        s.push_back((float) sigma_shift(t, (double) shift));
    }
    s.push_back(0.f);
    return s;
}

void wan_video_size(int64_t w, int64_t h, int64_t area, int64_t& out_w, int64_t& out_h) {
    const double ar = (double) h / (double) w;
    const int64_t lh = (int64_t) std::floor(std::sqrt((double) area * ar) / 8.0 / 2.0) * 2;
    const int64_t lw = (int64_t) std::floor(std::sqrt((double) area / ar) / 8.0 / 2.0) * 2;
    out_h = std::max<int64_t>(2, lh) * 8;
    out_w = std::max<int64_t>(2, lw) * 8;
}

bool WanVideoPipeline::open(const std::string& high, const std::string& low, const std::string& text,
                            const std::string& vae, std::string& err) {
    for (const auto* p : {&high, &low}) {
        if (!wan_is_dit(*p)) {
            err = "image engine (Wan): not a Wan DiT: " + *p;
            return false;
        }
    }
    if (!std::ifstream(text).good() || (!vae.empty() && !std::ifstream(vae).good())) {
        err = "image engine (Wan): cannot read " + (std::ifstream(text).good() ? vae : text);
        return false;
    }
    high_ = high;
    low_ = low;
    text_ = text;
    vae_ = vae.empty() ? high : vae;
    s_ = core::Runtime::get().create_stream();
    return true;
}

std::vector<uint8_t> WanVideoPipeline::generate(const WanVideoRequest& r, WanVideoTimes* times) {
    if (r.width % 16 != 0 || r.height % 16 != 0 || r.width <= 0 || r.height <= 0)
        throw std::invalid_argument("image engine (Wan): the sides must be multiples of 16");
    if (r.frames < 1 || (r.frames - 1) % 4 != 0) throw std::invalid_argument("image engine (Wan): frames must be 1 + 4k");
    if (r.ids.empty() || r.image.rgba.empty()) throw std::invalid_argument("image engine (Wan): no prompt or no image");
    WanVideoTimes tm;
    auto stage = [&](const char* what) {
        if (r.stage) r.stage(what);
    };
    const int64_t W = r.width, H = r.height, Fo = r.frames;
    const int64_t F = 1 + (Fo - 1) / 4, h = H / 16, w = W / 16, hw = h * w, T = F * hw;
    const int64_t N = T * 64;
    const bool guided_high = r.cfg_high != 1.f && !r.neg_ids.empty();
    const bool guided_low = r.cfg_low != 1.f && !r.neg_ids.empty();
    const bool need_neg = guided_high || guided_low;
    std::string err;

    // the prompts' states
    stage("text");
    auto t0 = clock_t_::now();
    std::vector<float> pos, neg;
    {
        UmT5Encoder te;
        if (!te.open(text_, s_, err)) throw std::runtime_error(err);
        te.set_block_budget(std::max(te.block_min(), std::min(te.block_bytes(), room_now() / 2)));
        pos = te.encode(r.ids);
        if (need_neg) neg = te.encode(r.neg_ids);
        gpu::stream_sync(s_);
    }
    const int64_t C_text = 4096;
    tm.text = since(t0);

    // the condition: y [T][80], the mask's 16 columns, then the first frame's latent's 64
    stage("condition");
    t0 = clock_t_::now();
    DevPtr<float> y(device<float>((size_t) T * 80, "the condition"));
    WanVideoVae vae;
    if (!vae.open(vae_, s_, err)) throw std::runtime_error(err);
    {
        const QiRef first = pillow_resize(r.image, W, H, Filter::bicubic);
        std::vector<float> f0((size_t) (H * W * 3));
        for (int64_t p = 0; p < H * W; ++p)
            for (int c = 0; c < 3; ++c) f0[(size_t) (p * 3 + c)] = first.rgba[(size_t) (p * 4 + c)] / 127.5f - 1.f;
        DevPtr<float> rgb(device<float>((size_t) (Fo * H * W * 3), "the condition's frames"));
        DevPtr<float> zc(device<float>((size_t) (16 * F * 2 * h * 2 * w), "the condition's latent"));
        gpu::memset(rgb.get(), 0, (size_t) (Fo * H * W * 3) * 4);
        gpu::copy(rgb.get(), f0.data(), f0.size() * 4);
        vae.encode(rgb.get(), Fo, H, W, zc.get());
        mask_tokens(y.get(), F, hw, s_);
        latent_to_tokens(zc.get(), 16, F, h, w, y.get(), 80, 16, s_);
        gpu::stream_sync(s_);
    }
    vae.drop_scratch();
    tm.condition = since(t0);

    // the noise, in the tokens' order
    DevPtr<float> x(device<float>((size_t) N, "the latent"));
    {
        const auto noise = torch_cpu_randn(r.seed, (uint64_t) N);
        DevPtr<float> z(device<float>((size_t) N, "the noise"));
        gpu::copy(z.get(), noise.data(), noise.size() * 4);
        latent_to_tokens(z.get(), 16, F, h, w, x.get(), 64, 0, s_);
        gpu::stream_sync(s_);
    }

    // the sigmas each expert takes: the high-noise one those at or above the boundary
    const auto sig = wan_sigmas(r.steps, r.shift);
    size_t split = 0;
    while (split + 1 < sig.size() && sig[split] * 1000.f >= r.boundary * 1000.f) ++split;
    const std::vector<float> sig_high(sig.begin(), sig.begin() + (std::ptrdiff_t) split + 1);
    const std::vector<float> sig_low(sig.begin() + (std::ptrdiff_t) split, sig.end());
    tm.high_steps = (int) split;
    tm.low_steps = (int) sig.size() - 1 - (int) split;
    const int all = r.steps;

    auto run_expert = [&](const std::string& path, const std::vector<float>& sigmas, bool guided, float cfg,
                          int done_before, double& open_s, double& run_s) {
        if (sigmas.size() < 2) return;
        const int n = guided ? 2 : 1;
        auto ta = clock_t_::now();
        WanDit dit;
        std::unique_ptr<WanDit> tail_dit;
        std::vector<float> hid_buf, out_buf;
#if defined(STRATA_NET_IMAGE)
        std::unique_ptr<WanNetHost> remote;
        bool use_remote = false;
        if (net_link_ && net_link_->connected()) {
            WanDit dry;
            if (dry.open(path, nullptr, err, true)) {
                const uint64_t act_est = dry.activation_bytes(T, n, 0) + 2ull * N * 4 * (uint64_t) (n + 1);
                auto host = std::make_unique<WanNetHost>();
                std::string rerr;
                const auto log = [](const std::string& m) {
                    std::fprintf(stderr, "image engine (Wan): %s\n", m.c_str());
                };
                if (host->open(net_link_, path, T, n, act_est, rerr, log) && host->active()) {
                    remote = std::move(host);
                    use_remote = true;
                } else if (!rerr.empty()) {
                    std::fprintf(stderr, "image engine (Wan): helper unavailable (%s), running locally\n",
                                 rerr.c_str());
                }
            }
        }
        if (use_remote) {
            if (!dit.open_range(path, 0, remote->split(), s_, err)) throw std::runtime_error(err);
        } else {
            if (!dit.open(path, s_, err)) throw std::runtime_error(err);
        }
#else
        if (!dit.open(path, s_, err)) throw std::runtime_error(err);
#endif
        open_s = since(ta);
        dit.set_context(0, pos.data(), (int64_t) pos.size() / C_text);
        if (guided) dit.set_context(1, neg.data(), (int64_t) neg.size() / C_text);
#if defined(STRATA_NET_IMAGE)
        if (use_remote) {
            std::string rerr;
            bool ok = remote->set_context(0, pos.data(), (int64_t) pos.size() / C_text, C_text, rerr);
            if (ok && guided) ok = remote->set_context(1, neg.data(), (int64_t) neg.size() / C_text, C_text, rerr);
            if (!ok) {
                std::fprintf(stderr, "image engine (Wan): helper context failed (%s), falling back locally\n",
                             rerr.c_str());
                use_remote = false;
                if (!remote->open_fallback(remote->split(), remote->blocks(), s_, tail_dit, err))
                    throw std::runtime_error(err);
                tail_dit->set_context(0, pos.data(), (int64_t) pos.size() / C_text);
                if (guided) tail_dit->set_context(1, neg.data(), (int64_t) neg.size() / C_text);
            }
        }
#endif
        // the MLP in bands until the activations take at most half the room, the blocks in the rest
        uint64_t room = room_now();
        int64_t rows = 0;
        if (dit.activation_bytes(T, n, 0) > room / 2)
            for (rows = n * T; rows > 256 && dit.activation_bytes(T, n, rows) > room / 2; rows /= 2) {}
        dit.set_mlp_rows(rows);
        const uint64_t act = dit.activation_bytes(T, n, rows) + 2ull * N * 4 * (uint64_t) (n + 1);   // + the sampler's
        dit.set_block_budget(std::max(dit.block_min(), std::min(dit.block_bytes(), room > act ? room - act : 0)));
        if (tail_dit) {
            tail_dit->set_mlp_rows(rows);
            tail_dit->set_block_budget(tail_dit->block_min());
        }
        std::fprintf(stderr, "image engine (Wan): %s: %d blocks, %d resident, the MLP %s, %d steps\n",
                     path.c_str(), dit.blocks(), dit.resident_blocks(),
                     rows == 0 ? "whole" : (std::to_string(rows) + " rows a band").c_str(), (int) sigmas.size() - 1);
        ta = clock_t_::now();
        FlowForward fwd = [&](const float* xx, float sigma, int nn, float* out) {
            const float t_val = sigma * 1000.f;
#if defined(STRATA_NET_IMAGE)
            if (use_remote || tail_dit) {
                const int64_t C = dit.hidden();
                hid_buf.resize((size_t) (nn * T * C));
                out_buf.resize((size_t) (nn * T * 64));
                dit.forward_head(xx, y.get(), t_val, F, h, w, nn, hid_buf.data());
                if (use_remote) {
                    std::string rerr;
                    if (!remote->step_pipeline(hid_buf.data(), T, C, F, h, w, nn, t_val, out_buf.data(), rerr)) {
                        std::fprintf(stderr, "image engine (Wan): helper dropped (%s), finishing locally\n",
                                     rerr.c_str());
                        use_remote = false;
                        if (!remote->open_fallback(remote->split(), remote->blocks(), s_, tail_dit, err))
                            throw std::runtime_error(err);
                        tail_dit->set_mlp_rows(rows);
                        tail_dit->set_block_budget(tail_dit->block_min());
                        tail_dit->set_context(0, pos.data(), (int64_t) pos.size() / C_text);
                        if (guided) tail_dit->set_context(1, neg.data(), (int64_t) neg.size() / C_text);
                        tail_dit->forward_tail(hid_buf.data(), t_val, F, h, w, nn, out_buf.data());
                    }
                } else {
                    tail_dit->forward_tail(hid_buf.data(), t_val, F, h, w, nn, out_buf.data());
                }
                gpu::copy(out, out_buf.data(), out_buf.size() * sizeof(float));
                return;
            }
#endif
            dit.forward(xx, y.get(), t_val, F, h, w, nn, out);
        };
        auto step = [&](int i, int) { return r.step ? r.step(done_before + i, all) : true; };
        flow_sample(s_, fwd, x.get(), N, n, sigmas, cfg, false, r.shift, r.seed, step, {}, {}, nullptr, {}, true);
        gpu::stream_sync(s_);
        run_s = since(ta);
        tm.peak_vram = std::max<uint64_t>(tm.peak_vram, gpu::device_peak_held());
    };
    stage("high");
    run_expert(high_, sig_high, guided_high, r.cfg_high, 0, tm.open_high, tm.high);
    stage("low");
    run_expert(low_, sig_low, guided_low, r.cfg_low, tm.high_steps, tm.open_low, tm.low);
    pos.clear();
    neg.clear();

    // the frames
    stage("decode");
    t0 = clock_t_::now();
    std::vector<uint8_t> frames((size_t) (Fo * H * W * 3));
    {
        DevPtr<float> z(device<float>((size_t) N, "the latent"));
        tokens_to_latent(x.get(), 16, F, h, w, z.get(), s_);
        x.reset();
        y.reset();
        DevPtr<float> rgb(device<float>(frames.size(), "the frames"));
        vae.decode(z.get(), F, 2 * h, 2 * w, rgb.get());
        DevPtr<uint8_t> b8(device<uint8_t>(frames.size(), "the frames' bytes"));
        rgb_bytes(rgb.get(), (int64_t) frames.size(), b8.get(), s_);
        gpu::stream_sync(s_);
        gpu::copy(frames.data(), b8.get(), frames.size());
    }
    vae.drop_scratch();
    tm.decode = since(t0);
    tm.peak_vram = std::max<uint64_t>(tm.peak_vram, gpu::device_peak_held());
    if (times != nullptr) *times = tm;
    return frames;
}

}  // namespace strata::image

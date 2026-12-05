// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/wan_video_vae.cpp - see include/strata/image/wan_video_vae.hpp.

#include "strata/image/wan_video_vae.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"

#include "qi_conv.hpp"
#include "vae_attention.hpp"

#include "strata/image/gpu_buf.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::image {

namespace gpu = strata::gpu;

namespace {

using kernels::f16_gpu::f16_from_f32;

constexpr const char* kWhat = "image engine (Wan VAE)";
// Wan 2.1's VAE's latent means and deviations (wan/modules/vae2_1.py's Wan2_1_VAE; qi_vae.cpp's kWanMean / kWanStd)
const float kMean[16] = {-0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
                         0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f};
const float kStd[16] = {2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                        3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};
constexpr int64_t kScoreValues = 16ll << 20;   // the attention's scores a band of query rows at most (QiVae's)

int64_t attn_rows(int64_t hw) { return std::max<int64_t>(1, std::min(hw, kScoreValues / std::max<int64_t>(1, hw))); }

}  // namespace

WanVideoVae::WanVideoVae() = default;

WanVideoVae::~WanVideoVae() {
    for (void* p : allocs_) gpu::free(p);
}

const float* WanVideoVae::vec(SafeTensors& st, const std::string& name) {
    const SafeTensor* t = st.find(pre_ + name);
    if (t == nullptr) throw std::runtime_error(std::string(kWhat) + ": no " + name);
    weight_bytes_ += (uint64_t) t->elements() * 4;
    if (dry_) return nullptr;
    const auto v = st.f32(pre_ + name);
    float* d = alloc<float>(allocs_, (int64_t) v.size(), kWhat);
    gpu::copy(d, v.data(), v.size() * 4);
    return d;
}

// A convolution's weight [out][in][kt][k][k] (or [out][in][k][k]) as FP16 [out][kt][k][k][in padded to 8s]: the
// shared unfold's order.  `causal`: a 3-D kernel of three frames, given frames kept between chunks
WanVideoVae::Conv WanVideoVae::conv_w(SafeTensors& st, const std::string& name, bool causal) {
    const SafeTensor* t = st.find(pre_ + name + ".weight");
    if (t == nullptr || (t->shape.size() != 4 && t->shape.size() != 5))
        throw std::runtime_error(std::string(kWhat) + ": no " + name);
    Conv c;
    c.out = t->shape[0];
    const int64_t in = t->shape[1];
    c.in = (in + 7) / 8 * 8;
    c.kt = t->shape.size() == 5 ? t->shape[2] : 1;
    c.k = t->shape[t->shape.size() - 1];
    if (c.kt != 1 && c.kt != 3) throw std::runtime_error(std::string(kWhat) + ": " + name + "'s time kernel");
    if (causal && c.kt == 3) {
        c.cache = (int) caches_.size();
        caches_.emplace_back();
    }
    const int64_t taps = c.kt * c.k * c.k;
    weight_bytes_ += (uint64_t) (c.out * taps * c.in) * 2;
    c.b = vec(st, name + ".bias");
    if (dry_) return c;
    const auto w = st.f32(pre_ + name + ".weight");
    std::vector<uint16_t> h((size_t) (c.out * taps * c.in), 0);
    for (int64_t o = 0; o < c.out; ++o)
        for (int64_t i = 0; i < in; ++i)
            for (int64_t j = 0; j < taps; ++j)
                h[(size_t) ((o * taps + j) * c.in + i)] = kernels::f16_from_f32(w[(size_t) ((o * in + i) * taps + j)]);
    uint16_t* d = alloc<uint16_t>(allocs_, (int64_t) h.size(), kWhat);
    gpu::copy(d, h.data(), h.size() * 2);
    c.w = d;
    return c;
}

WanVideoVae::Res WanVideoVae::res_w(SafeTensors& st, const std::string& p) {
    Res r;
    r.g1 = vec(st, p + "residual.0.gamma");
    r.g2 = vec(st, p + "residual.3.gamma");
    r.c1 = conv_w(st, p + "residual.2", true);
    r.c2 = conv_w(st, p + "residual.6", true);
    if (st.find(pre_ + p + "shortcut.weight") != nullptr) r.sc = conv_w(st, p + "shortcut", false);
    return r;
}

// the layers of `p` + "upsamples." or "downsamples." in their order: residual blocks and resamples (3-D: a time
// convolution too)
void WanVideoVae::read_ops(SafeTensors& st, const std::string& p, bool up, std::vector<Op>& ops) {
    for (int i = 0;; ++i) {
        const std::string q = p + std::to_string(i) + ".";
        Op o;
        if (st.find(pre_ + q + "residual.2.weight") != nullptr) {
            o.kind = Kind::res;
            o.r = res_w(st, q);
        } else if (st.find(pre_ + q + "resample.1.weight") != nullptr) {
            const bool time = st.find(pre_ + q + "time_conv.weight") != nullptr;
            o.kind = up ? (time ? Kind::up3 : Kind::up2) : (time ? Kind::down3 : Kind::down2);
            o.a = conv_w(st, q + "resample.1", false);
            if (time) o.b = conv_w(st, q + "time_conv", true);
        } else if (st.find(pre_ + q + "norm.gamma") != nullptr) {
            o.kind = Kind::attn;
            o.g = vec(st, q + "norm.gamma");
            o.a = conv_w(st, q + "to_qkv", false);
            o.b = conv_w(st, q + "proj", false);
        } else {
            break;
        }
        ops.push_back(o);
    }
}

bool WanVideoVae::open(const std::string& path, void* stream, std::string& err, bool dry) {
    try {
        s_ = stream;
        dry_ = dry;
        SafeTensors st(path);
        if (st.find("decoder.conv1.weight") != nullptr) pre_.clear();
        else if (st.find("vae.decoder.conv1.weight") != nullptr) pre_ = "vae.";
        else throw std::runtime_error(std::string(kWhat) + ": " + path + " is not Wan 2.1's VAE");
        dconv2_ = conv_w(st, "conv2", false);
        dconv1_ = conv_w(st, "decoder.conv1", true);
        if (dconv2_.out != kChannels) throw std::runtime_error(std::string(kWhat) + ": not the 16-channel VAE");
        read_ops(st, "decoder.middle.", true, dec_);
        read_ops(st, "decoder.upsamples.", true, dec_);
        dhead_g_ = vec(st, "decoder.head.0.gamma");
        dhead_ = conv_w(st, "decoder.head.2", true);
        econv1_ = conv_w(st, "encoder.conv1", true);
        read_ops(st, "encoder.downsamples.", false, enc_);
        read_ops(st, "encoder.middle.", false, enc_);
        ehead_g_ = vec(st, "encoder.head.0.gamma");
        ehead_ = conv_w(st, "encoder.head.2", true);
        equant_ = conv_w(st, "conv1", false);
        if (dry_) return true;
        float* m = alloc<float>(allocs_, 16, kWhat);
        float* is = alloc<float>(allocs_, 16, kWhat);
        float inv[16];
        for (int i = 0; i < 16; ++i) inv[i] = 1.f / kStd[i];
        gpu::copy(m, kMean, sizeof(kMean));
        gpu::copy(is, inv, sizeof(inv));
        mean_ = m;
        istd_ = is;
        return gemm_.init(s_, 16, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void WanVideoVae::note(int64_t f32, int64_t f16, int64_t col) {
    need32_ = std::max(need32_, f32);
    need16_ = std::max(need16_, f16);
    needcol_ = std::max(needcol_, col);
}

void WanVideoVae::grow() {
    if (need32_ > cap32_) {
        for (float** p : {&x0_, &x1_, &t_}) {
            release(allocs_, *p);
            *p = alloc<float>(allocs_, need32_, kWhat);
        }
        cap32_ = need32_;
    }
    if (need16_ > cap16_) {
        release(allocs_, e16_);
        e16_ = alloc<uint16_t>(allocs_, need16_, kWhat);
        cap16_ = need16_;
    }
    if (needcol_ > capcol_) {
        release(allocs_, col16_);
        col16_ = alloc<uint16_t>(allocs_, needcol_, kWhat);
        capcol_ = needcol_;
    }
}

WanVideoVae::Cache& WanVideoVae::cache_for(int i, int64_t elems) {
    Cache& c = caches_[(size_t) i];
    if (walking_) {
        cache_bytes_ += elems * 2;
        return c;
    }
    if (c.elems != elems) {
        release(allocs_, c.d);
        c.d = alloc<uint16_t>(allocs_, elems, kWhat, true);
        c.elems = elems;
        c.started = false;
    }
    return c;
}

void WanVideoVae::drop_scratch() {
    gpu::stream_sync(s_);
    for (void* p : {(void*) x0_, (void*) x1_, (void*) t_, (void*) e16_, (void*) col16_}) release(allocs_, p);
    x0_ = x1_ = t_ = x_ = nullptr;
    e16_ = col16_ = nullptr;
    cap32_ = cap16_ = capcol_ = 0;
    for (Cache& c : caches_) {
        release(allocs_, c.d);
        c = Cache{};
    }
}

// out [n][HW][c.out] (+= with add) = the causal 3-D convolution of the n frames at in16(s), after the two frames the
// convolution kept from the chunk before (zeros at the start); those two become the last two of these
void WanVideoVae::conv3(const Conv& c, Shape s, float* out, bool add) {
    const int64_t HW = s.H * s.W, K = c.kt * c.k * c.k * c.in, P = s.n * HW;
    const int64_t col = std::min(P * K, conv::col_values(q_of(s_)));
    if (c.cache < 0) throw std::logic_error("image engine (Wan VAE): a 3-D convolution without kept frames");
    Cache& k = cache_for(c.cache, 2 * HW * c.in);
    if (walking_) {
        note(P * c.out, (s.n + 2) * HW * c.in, col);
        return;
    }
    gpu::copy_async(e16_, k.d, (size_t) (2 * HW * c.in) * 2, s_);
    const int pad = (int) c.k / 2;
    conv::Request r{e16_, s.H, s.W, c.in, c.w, c.out, (int) c.k, 1, pad, pad, pad, pad};
    r.temporal = 3;   // the shared unfold over three frames; no maker's convolution takes it
    r.bias = c.b;
    r.add = add;
    r.out = out;
    conv::drive(q_of(s_), r, P, K, capcol_, false,
        [&](int64_t p0, int64_t n) {
            qi_im2col16(e16_, s.n + 2, s.H, s.W, c.in, 3, (int) c.k, 1, pad, s.H, s.W, HW + p0, n, col16_, s_);
        },
        [&](int64_t p0, int64_t n, bool) { gemm_.f16(col16_, c.w, out + p0 * c.out, n, c.out, K, 0, false, add); },
        [&] { if (c.b != nullptr) qi_bias_add(out, c.b, P, c.out, s_); });
    gpu::copy_async(k.d, e16_ + s.n * HW * c.in, (size_t) (2 * HW * c.in) * 2, s_);
}

// out [n][HW'][c.out] (+= with add) = a 2-D convolution of each of the n frames in16 [n][H][W][c.in]: stride 1 with
// k / 2 around, or stride 2 with a zero row and column after the edge (Wan's ZeroPad2d((0, 1, 0, 1)))
void WanVideoVae::conv2(const Conv& c, Shape s, const uint16_t* in16, int stride, float* out, bool add) {
    const int64_t Ho = s.H / stride, Wo = s.W / stride, HW = s.H * s.W, P = Ho * Wo, K = c.k * c.k * c.in;
    const int64_t col = std::min(P * K, conv::col_values(q_of(s_)));
    if (walking_) {
        note(s.n * P * c.out, s.n * HW * c.in, col);
        return;
    }
    const int pad = stride == 1 ? (int) c.k / 2 : 0;
    for (int64_t f = 0; f < s.n; ++f) {
        const uint16_t* x = in16 + f * HW * c.in;
        float* y = out + f * P * c.out;
        conv::Request r{x, s.H, s.W, c.in, c.w, c.out, (int) c.k, stride, pad, pad,
                        stride == 1 ? pad : 1, stride == 1 ? pad : 1};
        r.bias = c.b;
        r.add = add;
        r.out = y;
        conv::drive(q_of(s_), r, P, K, capcol_, false,
            [&](int64_t p0, int64_t n) {
                qi_im2col16(x, 1, s.H, s.W, c.in, 1, (int) c.k, stride, pad, Ho, Wo, p0, n, col16_, s_);
            },
            [&](int64_t p0, int64_t n, bool) { gemm_.f16(col16_, c.w, y + p0 * c.out, n, c.out, K, 0, false, add); },
            [&] { if (c.b != nullptr) qi_bias_add(y, c.b, P, c.out, s_); });
    }
}

// out [rows][c.out] (+= with add) = a 1 x 1 convolution of in16 [rows][c.in]
void WanVideoVae::point(const Conv& c, int64_t rows, const uint16_t* in16, float* out, bool add) {
    if (walking_) {
        note(rows * c.out, rows * c.in, 0);
        return;
    }
    conv::Request r{in16, rows, 1, c.in, c.w, c.out, 1, 1, 0, 0, 0, 0};
    r.bias = c.b;
    r.add = add;
    r.out = out;
    conv::drive(q_of(s_), r, rows, c.in, capcol_, true, [](int64_t, int64_t) {},
        [&](int64_t, int64_t, bool) { gemm_.f16(in16, c.w, out, rows, c.out, c.in, 0, false, add); },
        [&] { if (c.b != nullptr) qi_bias_add(out, c.b, rows, c.out, s_); });
}

// x + the residual block: RMS norm and SiLU, the causal convolution, again, plus x or x's 1 x 1 shortcut
void WanVideoVae::resblock(const Res& r, Shape& s) {
    const int64_t P = s.n * s.H * s.W, cin = s.C, cout = r.c1.out;
    if (!walking_) vae_mid::rms16(x_, r.g1, P, cin, true, in16(s, cin), s_);
    conv3(r.c1, s, t_, false);
    if (!walking_) vae_mid::rms16(t_, r.g2, P, cout, true, in16(s, cout), s_);
    if (r.sc.out > 0) {
        float* y = other(x_);
        conv3(r.c2, s, y, false);
        if (walking_) note(0, P * cin, 0);
        else kernels::f32_to_f16_bulk(x_, e16_, P * cin, s_);
        point(r.sc, P, e16_, y, true);
        x_ = y;
    } else {
        conv3(r.c2, s, x_, true);
    }
    s.C = cout;
}

// each frame's own attention (one head over its pixels), added to it
void WanVideoVae::attention(const Op& o, Shape s) {
    const int64_t HW = s.H * s.W, C = s.C, rows = attn_rows(HW);
    if (walking_) {
        note(std::max(HW * 3 * C, rows * HW), 3 * HW * C, rows * HW);
        point(o.a, HW, e16_, t_, false);
        return;
    }
    for (int64_t f = 0; f < s.n; ++f) {
        float* x = x_ + f * HW * C;
        vae_mid::Attention a{s.H, s.W, C, rows};
        a.norm = vae_mid::Norm::rms;
        a.x = x;
        a.weight = o.g;
        a.normalized = e16_;
        a.qkv = t_;
        a.q = e16_;
        a.k = e16_ + HW * C;
        a.vt = e16_ + 2 * HW * C;
        a.p = col16_;
        a.scores = other(x_);
        a.out = t_;
        vae_mid::run(a, gemm_, s_, [&] { point(o.a, HW, e16_, t_, false); },
                     [&] { point(o.b, HW, e16_, x, true); });
    }
}

void WanVideoVae::run_ops(const std::vector<Op>& ops, Shape& s, bool first) {
    for (const Op& o : ops) {
        const int64_t HW = s.H * s.W;
        switch (o.kind) {
        case Kind::res:
            resblock(o.r, s);
            break;
        case Kind::attn:
            attention(o, s);
            break;
        case Kind::up3:
            // the time convolution from the second latent frame on: each frame two, the channels' halves in turn
            if (!first) {
                if (walking_) note(0, s.n * HW * s.C, 0);
                else kernels::f32_to_f16_bulk(x_, in16(s, s.C), s.n * HW * s.C, s_);
                conv3(o.b, s, t_, false);
                float* y = other(x_);
                if (walking_) {
                    note(2 * s.n * HW * s.C, 0, 0);
                } else {
                    const float* src = t_;
                    const int64_t C = s.C;
                    q_of(s_).parallel_for(sycl::range<1>((size_t) (2 * s.n * HW * C)), [=](sycl::id<1> id) {
                        const auto i = static_cast<int64_t>(id[0]);
                        const int64_t c = i % C, p = (i / C) % HW, f = i / (C * HW);
                        y[i] = src[((f / 2) * HW + p) * 2 * C + (f % 2) * C + c];
                    });
                }
                x_ = y;
                s.n *= 2;
            }
            [[fallthrough]];
        case Kind::up2: {
            // nearest 2x (the n frames' rows as one image's: a frame's rows stay its own), then the 3 x 3 convolution
            Shape u{s.n, 2 * s.H, 2 * s.W, s.C};
            if (walking_) note(0, s.n * 4 * HW * s.C, 0);
            else qi_up2x16(x_, s.n * s.H, s.W, s.C, e16_, s_);
            float* y = other(x_);
            conv2(o.a, u, e16_, 1, y, false);
            x_ = y;
            s = Shape{s.n, u.H, u.W, o.a.out};
            break;
        }
        case Kind::down2:
        case Kind::down3: {
            if (walking_) note(0, s.n * HW * s.C, 0);
            else kernels::f32_to_f16_bulk(x_, e16_, s.n * HW * s.C, s_);
            float* y = other(x_);
            conv2(o.a, s, e16_, 2, y, false);
            x_ = y;
            s = Shape{s.n, s.H / 2, s.W / 2, o.a.out};
            if (o.kind == Kind::down2) break;
            // the time convolution of stride 2 over (the chunk before's last frame, these frames); the first
            // chunk's frame passes, kept
            const Conv& c = o.b;
            const int64_t hw = s.H * s.W;
            Cache& k = cache_for(c.cache, hw * c.in);
            if (walking_) {
                note(std::max<int64_t>(1, s.n / 2) * hw * c.out, (s.n + 1) * hw * c.in,
                     std::min(hw * 3 * c.in, conv::col_values(q_of(s_))));
                if (!first) s.n /= 2;
                break;
            }
            kernels::f32_to_f16_bulk(x_, e16_ + hw * c.in, s.n * hw * c.in, s_);
            if (!first) {
                gpu::copy_async(e16_, k.d, (size_t) (hw * c.in) * 2, s_);
                float* out = other(x_);
                const int64_t K = 3 * c.in;
                for (int64_t j = 0; j < s.n / 2; ++j) {
                    float* yj = out + j * hw * c.out;
                    conv::Request r{e16_, s.H, s.W, c.in, c.w, c.out, 1, 1, 0, 0, 0, 0};
                    r.temporal = 3;
                    r.bias = c.b;
                    r.out = yj;
                    conv::drive(q_of(s_), r, hw, K, capcol_, false,
                        [&](int64_t p0, int64_t n) {
                            qi_im2col16(e16_, s.n + 1, s.H, s.W, c.in, 3, 1, 1, 0, s.H, s.W, (2 * j + 1) * hw + p0, n,
                                        col16_, s_);
                        },
                        [&](int64_t p0, int64_t n, bool) { gemm_.f16(col16_, c.w, yj + p0 * c.out, n, c.out, K); },
                        [&] { qi_bias_add(yj, c.b, hw, c.out, s_); });
                }
                x_ = out;
            }
            gpu::copy_async(k.d, e16_ + s.n * hw * c.in, (size_t) (hw * c.in) * 2, s_);   // the last frame
            if (!first) s.n /= 2;
            break;
        }
        }
    }
}

uint64_t WanVideoVae::decode_bytes(int64_t h, int64_t w) {
    need32_ = need16_ = needcol_ = 0;
    cache_bytes_ = 0;
    walking_ = true;
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int64_t cb = cache_bytes_;
        Shape s{1, h, w, kChannels};
        point(dconv2_, h * w, e16_, t_, false);
        note(0, 3 * h * w * dconv1_.in, 0);
        conv3(dconv1_, s, x0_, false);
        s.C = dconv1_.out;
        run_ops(dec_, s, chunk == 0);
        note(0, (s.n + 2) * s.H * s.W * dhead_.in, 0);
        conv3(dhead_, s, t_, false);
        if (chunk == 0) cache_bytes_ = cb;   // the same caches, counted once
    }
    walking_ = false;
    return (uint64_t) need32_ * 4 * 3 + (uint64_t) need16_ * 2 + (uint64_t) needcol_ * 2 + (uint64_t) cache_bytes_;
}

uint64_t WanVideoVae::encode_bytes(int64_t H, int64_t W) {
    need32_ = need16_ = needcol_ = 0;
    cache_bytes_ = 0;
    walking_ = true;
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int64_t cb = cache_bytes_;
        Shape s{chunk == 0 ? 1 : 4, H, W, econv1_.in};
        note(0, (s.n + 2) * H * W * econv1_.in, 0);
        conv3(econv1_, s, x0_, false);
        s.C = econv1_.out;
        run_ops(enc_, s, chunk == 0);
        conv3(ehead_, s, t_, false);
        point(equant_, s.H * s.W, e16_, x1_, false);
        if (chunk == 0) cache_bytes_ = cb;
    }
    walking_ = false;
    return (uint64_t) need32_ * 4 * 3 + (uint64_t) need16_ * 2 + (uint64_t) needcol_ * 2 + (uint64_t) cache_bytes_;
}

void WanVideoVae::decode(const float* z, int64_t F, int64_t h, int64_t w, float* rgb) {
    decode_bytes(h, w);
    grow();
    for (Cache& c : caches_)
        if (c.d != nullptr) {
            gpu::memset_async(c.d, 0, (size_t) c.elems * 2, s_);
            c.started = false;
        }
    const int64_t hw = h * w;
    for (int64_t i = 0; i < F; ++i) {
        // the latent frame un-normalized, through conv2 (1 x 1) and the decoder's first causal convolution
        Shape s{1, h, w, kChannels};
        {
            const float *m = mean_, *is = istd_;
            uint16_t* e = e16_;
            const int64_t C = kChannels, ci = dconv2_.in;
            q_of(s_).parallel_for(sycl::range<1>((size_t) (hw * ci)), [=](sycl::id<1> id) {
                const auto j = static_cast<int64_t>(id[0]);
                const int64_t p = j / ci, c = j - p * ci;
                e[j] = f16_from_f32(c < C ? z[(c * F + i) * hw + p] / is[c] + m[c] : 0.f);
            });
        }
        point(dconv2_, hw, e16_, t_, false);
        kernels::f32_to_f16_bulk(t_, in16(s, dconv1_.in), hw * dconv1_.in, s_);
        conv3(dconv1_, s, x0_, false);
        x_ = x0_;
        s.C = dconv1_.out;
        run_ops(dec_, s, i == 0);
        vae_mid::rms16(x_, dhead_g_, s.n * s.H * s.W, s.C, true, in16(s, s.C), s_);
        conv3(dhead_, s, t_, false);
        // the frames, clamped to -1 .. 1, after the ones before: the first latent frame's one, then four each
        const int64_t first = i == 0 ? 0 : 1 + 4 * (i - 1), HW = s.H * s.W, n = s.n;
        float* dst = rgb + first * HW * 3;
        const float* src = t_;
        q_of(s_).parallel_for(sycl::range<1>((size_t) (n * HW * 3)), [=](sycl::id<1> id) {
            dst[id[0]] = sycl::clamp(src[id[0]], -1.f, 1.f);
        });
    }
    gpu::stream_sync(s_);
}

void WanVideoVae::encode(const float* rgb, int64_t T, int64_t H, int64_t W, float* z) {
    if (T < 1 || (T - 1) % 4 != 0 || H % 8 != 0 || W % 8 != 0 || H <= 0 || W <= 0)
        throw std::invalid_argument("image engine (Wan VAE): 1 + 4k frames, sides of multiples of 8");
    encode_bytes(H, W);
    grow();
    for (Cache& c : caches_)
        if (c.d != nullptr) {
            gpu::memset_async(c.d, 0, (size_t) c.elems * 2, s_);
            c.started = false;
        }
    const int64_t chunks = 1 + (T - 1) / 4, HW = H * W, Fl = chunks;
    for (int64_t ci = 0; ci < chunks; ++ci) {
        const int64_t f0 = ci == 0 ? 0 : 1 + 4 * (ci - 1), n = ci == 0 ? 1 : 4;
        Shape s{n, H, W, econv1_.in};
        {
            uint16_t* e = in16(s, econv1_.in);
            const int64_t cp = econv1_.in;
            const float* src = rgb + f0 * HW * 3;
            q_of(s_).parallel_for(sycl::range<1>((size_t) (n * HW * cp)), [=](sycl::id<1> id) {
                const auto j = static_cast<int64_t>(id[0]);
                const int64_t p = j / cp, c = j - p * cp;
                e[j] = f16_from_f32(c < 3 ? src[p * 3 + c] : 0.f);
            });
        }
        conv3(econv1_, s, x0_, false);
        x_ = x0_;
        s.C = econv1_.out;
        run_ops(enc_, s, ci == 0);
        vae_mid::rms16(x_, ehead_g_, s.n * s.H * s.W, s.C, true, in16(s, s.C), s_);
        conv3(ehead_, s, t_, false);
        const int64_t hw = s.H * s.W;
        kernels::f32_to_f16_bulk(t_, e16_, hw * ehead_.out, s_);
        float* q = other(x_);
        point(equant_, hw, e16_, q, false);
        // the mean (the first 16 of the 32 channels), normalized as the DiT reads it
        const float *m = mean_, *is = istd_;
        const int64_t co = equant_.out;
        q_of(s_).parallel_for(sycl::range<1>((size_t) (kChannels * hw)), [=](sycl::id<1> id) {
            const auto j = static_cast<int64_t>(id[0]);
            const int64_t c = j / hw, p = j - c * hw;
            z[(c * Fl + ci) * hw + p] = (q[p * co + c] - m[c]) * is[c];
        });
    }
    gpu::stream_sync(s_);
}

}  // namespace strata::image

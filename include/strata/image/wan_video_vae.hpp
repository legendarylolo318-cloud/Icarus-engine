// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/wan_video_vae.hpp - Wan 2.1's VAE for video on the GPU (Wan 2.1's and Wan 2.2 A14B's): a latent
// [16][F][h][w] to 1 + 4 (F - 1) frames of 8 h x 8 w, and frames back to a latent.  The reference is Wan's own
// wan/modules/vae2_1.py (WanVAE_); QiVae runs the same file's one-frame case for the image models.
//
// The video goes through in Wan's chunks, each layer keeping what its next chunk needs: the decoder a latent frame at
// a time, the encoder the first frame and then four at a time.  A causal 3-D convolution (3 x 3 x 3, or 3 x 1 x 1 in
// time) reads the two frames before each of its frames: a chunk's frames are unfolded after the two its convolution
// kept from the chunk before (zeros at the start), as Wan's feat_cache gives them.  The decoder's time upsamplers skip
// the first latent frame (Wan's 'Rep': its one frame stays one frame) and start their own causal convolution at the
// second, each output frame then two (the first half of the channels, then the second); the encoder's time
// downsamplers pass the first chunk's frame and read (the chunk before's last frame, the chunk) at a stride of two.
// The attention of the middle is a frame's own.
//
// The activations are channels-last ([frame][pixel][channel], FP32); a convolution is a product (prefill::Gemm, FP16
// operands) of the shared unfold (qi_im2col16, three frames at a time for the 3-D kernels) by the weights (FP16,
// unfolded the same way when loaded).
#pragma once

#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

class SafeTensors;

class WanVideoVae {
public:
    WanVideoVae();
    ~WanVideoVae();
    WanVideoVae(const WanVideoVae&) = delete;
    WanVideoVae& operator=(const WanVideoVae&) = delete;

    /// Reads the VAE's safetensors (Wan 2.1's original names, with or without a `vae.` prefix: the Wan DiT files that
    /// bundle it), the decoder and the encoder onto the GPU.  `dry`: read for its sizes only.
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false);

    /// rgb [1 + 4 (F - 1)][8h][8w][3] (device FP32, -1 .. 1) from the DiT's latent z [16][F][h][w] (device FP32,
    /// normalized as the DiT reads it).
    void decode(const float* z, int64_t F, int64_t h, int64_t w, float* rgb);

    /// z [16][1 + (T - 1) / 4][H / 8][W / 8] (device FP32, normalized) from rgb [T][H][W][3] (device FP32, -1 .. 1),
    /// T = 1 + 4k, H and W multiples of 8.
    void encode(const float* rgb, int64_t T, int64_t H, int64_t W, float* z);

    /// The GPU memory a decode of an F x h x w latent or an encode of T x H x W frames works in (its buffers and
    /// its convolutions' kept frames, besides the weights).
    uint64_t decode_bytes(int64_t h, int64_t w);
    uint64_t encode_bytes(int64_t H, int64_t W);
    /// Frees the working buffers and the kept frames (grown again on use).
    void drop_scratch();
    uint64_t weight_bytes() const { return weight_bytes_; }
    static constexpr int64_t kChannels = 16;

private:
    struct Conv {
        int64_t out = 0, in = 0, k = 1, kt = 1;   // in: the input channels padded with zeros to 8s
        const uint16_t* w = nullptr;               // [out][kt][k][k][in] FP16
        const float* b = nullptr;
        int cache = -1;                            // a causal convolution's kept frames
    };
    struct Res {
        const float *g1 = nullptr, *g2 = nullptr;
        Conv c1, c2, sc;   // sc.w null: no shortcut convolution
    };
    enum class Kind { res, attn, up3, up2, down3, down2 };
    struct Op {
        Kind kind = Kind::res;
        Res r;
        const float* g = nullptr;   // the attention's norm
        Conv a, b;                  // the attention's qkv and projection; the resample's spatial conv and time conv
        int keep = -1;              // a down3's kept last frame; an up3's "started"
    };
    struct Cache {
        uint16_t* d = nullptr;   // [frames][HW][in]
        int64_t elems = 0;
        bool started = false;
    };
    // the shape of what flows between the layers
    struct Shape {
        int64_t n, H, W, C;
    };

    Conv conv_w(SafeTensors& st, const std::string& name, bool causal);
    const float* vec(SafeTensors& st, const std::string& name);
    Res res_w(SafeTensors& st, const std::string& p);
    void read_ops(SafeTensors& st, const std::string& p, bool up, std::vector<Op>& ops);

    // the layers, each in the dry walk (the sizes noted) or on the GPU
    void conv3(const Conv& c, Shape s, float* out, bool add);              // input FP16 at in16(s)
    void conv2(const Conv& c, Shape s, const uint16_t* in16, int stride, float* out, bool add);
    void point(const Conv& c, int64_t rows, const uint16_t* in16, float* out, bool add);
    void resblock(const Res& r, Shape& s);
    void attention(const Op& o, Shape s);
    void run_ops(const std::vector<Op>& ops, Shape& s, bool first);
    uint16_t* in16(const Shape& s, int64_t cin) const { return e16_ + 2 * s.H * s.W * cin; }
    Cache& cache_for(int i, int64_t elems);
    void note(int64_t f32, int64_t f16, int64_t col);
    void grow();
    float* other(const float* x) const { return x == x0_ ? x1_ : x0_; }

    void* s_ = nullptr;
    prefill::Gemm gemm_;
    std::vector<void*> allocs_;
    uint64_t weight_bytes_ = 0;
    bool dry_ = false, walking_ = false;
    std::string pre_;
    const float *mean_ = nullptr, *istd_ = nullptr;
    Conv dconv2_, dconv1_, dhead_, econv1_, ehead_, equant_;
    const float *dhead_g_ = nullptr, *ehead_g_ = nullptr;
    std::vector<Op> dec_, enc_;
    std::vector<Cache> caches_;
    // working buffers: two activations and a third (a convolution's output), the FP16 input with its two kept frames
    // in front, the unfold's columns; their sizes from the dry walk
    int64_t need32_ = 0, need16_ = 0, needcol_ = 0, cap32_ = 0, cap16_ = 0, capcol_ = 0;
    float *x0_ = nullptr, *x1_ = nullptr, *t_ = nullptr;
    float* x_ = nullptr;   // the activation now (x0_ or x1_)
    uint16_t *e16_ = nullptr, *col16_ = nullptr;
    int64_t cache_bytes_ = 0;
};

}  // namespace strata::image

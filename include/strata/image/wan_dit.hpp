// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/wan_dit.hpp - Wan 2.2's DiT on the GPU (one of the A14B's two experts: the high-noise one
// for the first steps, the low-noise one after the boundary), the velocity of a flow-matching step of a video's
// latent.  The reference is Wan's own wan/modules/model.py (WanModel).
//
// The latent is Wan 2.1's VAE's (16 channels, frames at a quarter of the video's plus one, sides at an eighth), in
// 1 x 2 x 2 patches: a token's 64 values are channel c of the patch's pixel (m, n) at c * 4 + m * 2 + n, the tokens
// [f h w] (frames, then the patches' rows and columns).  The image-to-video model reads 36 channels a pixel: the
// noisy latent's 16, then the condition's 20 (a mask's 4 and the first frame's latent 16): forward takes them as
// x [T][64] and y [T][80].
//
// The time: the timestep t (sigma x 1000) as the sinusoid [cos, sin] of 128 frequencies 10000^(-i / 128),
// time_embedding's two layers (SiLU between) to e [C], and time_projection (SiLU, then 5120 -> 30720) to e0 [6][C].
// Each block's modulation is its own [6][C] plus e0: shift, scale and gate of the self-attention, then of the MLP.
// Each block: self-attention (q and k RMS-normed over all C at once, eps 1e-6, then split into 40 heads of 128 and
// rotated by the 3-D RoPE in adjacent pairs (2j, 2j + 1): 22 pairs by the frame, 21 by the row, 21 by the column),
// cross-attention to the prompt's 512 rows (on an affine LayerNorm, q and k RMS-normed over C, not rotated; no
// gate), and a GELU (tanh) MLP; the self-attention and the MLP on a LayerNorm (no affine, eps 1e-6) times 1 + scale
// plus shift, added back through their gates.  Every linear has a bias.  The head: the same LayerNorm modulated by
// its own [2][C] plus e (shift, scale), projected to the patch's 64 values in the unpatchify's order (pixel (m, n) of
// channel c at (m * 2 + n) * 16 + c), which forward writes back in the tokens' order.
//
// The prompt: umT5-XXL's states [rows][4096], padded with zero rows to 512 (the zero rows take part in the
// cross-attention, unmasked), through text_embedding (4096 -> 5120, GELU tanh, 5120 -> 5120); the cross-attention's
// keys and values of a context are the same at every step: each block's are made at its first step and kept.
//
// The weights: one safetensors file an expert (WanFile: ComfyUI's scaled FP8 as distributed, BF16, F16), its blocks
// in 8 bits (W8A8 where the GPU's library takes int8 products, else Q8_0) quantized on the host through a
// LayerStream; the parts outside the blocks FP16 on the GPU.
#pragma once

#include "strata/image/dit_product.hpp"
#include "strata/image/i8_means.hpp"
#include "strata/image/qi_stream.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

class WanFile;
class WanDit;

/// Optional remote tail runner for a Wan 2.2 DiT expert (blocks [K, N) + head on the image helper).
class WanRemote {
public:
    virtual ~WanRemote() = default;
    virtual bool set_context(int i, const float* states, int64_t rows, int64_t dim, std::string& err) = 0;
    virtual bool step_pipeline(const float* hid_in, int64_t T, int64_t C, int64_t F, int64_t h, int64_t w, int n,
                               float t, float* out_host, std::string& err) = 0;
    virtual bool open_fallback(int K, int N, void* stream, std::unique_ptr<WanDit>& out, std::string& err) = 0;
    virtual uint64_t net_mib() const { return 0; }
};

/// The path is a safetensors file of a Wan DiT (an expert of Wan 2.2's, or Wan 2.1's), with or without a prefix.
bool wan_is_dit(const std::string& path);

/// The self-attention's 3-D RoPE tables [f h w][hd / 2] (cos, sin) of a latent of F frames of h x w patches: the
/// frame's pairs, then the rows', then the columns', each axis's frequencies 10000^(-2k / its width) (widths 44, 42,
/// 42 of 128), as wan/modules/model.py's rope_params and rope_apply make them.
void wan_rope_tables(int64_t F, int64_t h, int64_t w, int64_t hd, std::vector<float>& c, std::vector<float>& s);

class WanDit {
public:
    WanDit();
    ~WanDit();
    WanDit(const WanDit&) = delete;
    WanDit& operator=(const WanDit&) = delete;

    /// `dry`: read for its sizes only.  `max_blocks`: the first blocks only (a parity check's few; 0: all).
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false, int max_blocks = 0);

    /// Open only blocks [block_begin, block_end) (block_end < 0: to the end of the model), for two-PC pipeline split.
    bool open_range(const std::string& path, int block_begin, int block_end, void* stream, std::string& err,
                    bool dry = false);

    /// Context i (0: the prompt, 1: the negative prompt): the text encoder's states [rows][text_dim()] (host FP32,
    /// rows <= 512), padded to 512 rows and through text_embedding, kept on the GPU.
    void set_context(int i, const float* states, int64_t rows);
    int64_t context_rows(int i) const { return ctx_[i].rows; }

    /// The velocity [n][T][64] (device FP32, the tokens' order) of the tokens x [T][64] with the condition y [T][80]
    /// (device FP32; null: zeros, the text-to-video form's 16 channels have none) at timestep t (sigma x 1000), T =
    /// F h w, for the contexts 0 .. n - 1 (n 1 or 2).  `skip`: blocks left out (a parity check's few blocks).
    void forward(const float* x, const float* y, float t, int64_t F, int64_t h, int64_t w, int n, float* out,
                 const std::vector<int>* skip = nullptr);

    /// Pipeline head: patch embed + blocks [0, K) -> host hidden state [n * T * C] (FP32).
    void forward_head(const float* x, const float* y, float t, int64_t F, int64_t h, int64_t w, int n,
                      float* hid_out_host);

    /// Pipeline tail: host hidden state [n * T * C] (FP32) -> blocks [K, N) + head -> host velocity [n * T * 64].
    void forward_tail(const float* hid_in_host, float t, int64_t F, int64_t h, int64_t w, int n, float* out_host);

    void swap_context() { std::swap(ctx_[0], ctx_[1]); }

    int64_t hidden() const { return C_; }
    int64_t in_channels() const { return in_ch_; }
    int64_t text_dim() const { return text_dim_; }
    int blocks() const { return (int) blocks_.size(); }
    int total_blocks() const { return total_blocks_; }
    int block_begin() const { return block_begin_; }
    bool w8a8() const { return w8_; }
    uint64_t block_bytes() const { return blocks_stream_.total(); }
    uint64_t block_min() const { return blocks_stream_.min_budget(); }
    void set_block_budget(uint64_t bytes) { blocks_stream_.configure(bytes, s_); }
    int resident_blocks() const { return blocks_stream_.resident(); }
    uint64_t blocks_vram() const { return blocks_stream_.vram(); }
    void drop_blocks() { blocks_stream_.drop(); }
    uint64_t weight_bytes() const { return weight_bytes_; }   // what stays besides the blocks
    /// The working buffers n contexts of T tokens take, the MLP a band of mlp_rows rows at a time (0: all), and the
    /// contexts' kept keys and values.
    uint64_t activation_bytes(int64_t T, int n, int64_t mlp_rows = 0) const;
    void set_mlp_rows(int64_t rows) { mlp_cap_ = rows; }
    void drop_activations();

private:
    using W = DitW;
    struct Block {
        W sq, sk, sv, so, cq, ck, cv, co, f1, f2;
        // the FP32 vectors' offsets in the block's region: the biases, the norms' weights, norm3's weight minus one
        // and its bias (LnMod's scale and shift), the block's modulation [6][C]
        uint64_t bsq = 0, bsk = 0, bsv = 0, bso = 0, bcq = 0, bck = 0, bcv = 0, bco = 0, bf1 = 0, bf2 = 0;
        uint64_t nqs = 0, nks = 0, nqc = 0, nkc = 0, n3w = 0, n3b = 0, mod = 0;
    };
    struct Ctx {
        int64_t rows = 0;            // the prompt's rows before the padding (0: not set)
        uint16_t* c16 = nullptr;     // [512][C] FP16: text_embedding's output, the cross-attention's source
        float* rs = nullptr;         // its rows' scales
        std::vector<uint16_t*> kv;   // each block's keys [512][C] and values [512][C] (null: not made)
        std::vector<char> kv_ok;     // each block's made from these rows
    };
    W dense(const std::string& name, const float** bias, int64_t cols = 0);
    const float* vec(const std::string& name);
    DitOut product(const uint16_t* x16, const float* rs, const W& w, const uint8_t* base, float* y, int64_t T,
                   const float* bias, bool same_input = false, bool defer = false) {
        return prod_.run(x16, rs, w, base, y, T, bias, same_input, defer && w.type == kDitW8);
    }
    void ensure(int64_t T, int n);
    void rope_tables(int64_t F, int64_t h, int64_t w);
    void time_embedding(float t);
    void run_blocks(int64_t T, int n, float t, const std::vector<int>* skip);
    void run_head(int64_t T, int n, float* out);
    void drop_kv();

    std::unique_ptr<WanFile> file_;
    std::vector<std::vector<uint8_t>> host_;
    void* s_ = nullptr;
    prefill::Gemm gemm_;
    std::vector<void*> allocs_;
    uint64_t weight_bytes_ = 0;
    int64_t scratch_ = 0;
    DitProducts prod_{&gemm_, &allocs_, &s_, "image engine (Wan DiT)"};
    bool dry_ = false, w8_ = false;
    int total_blocks_ = 0, block_begin_ = 0;
    int64_t C_ = 5120, F_ = 13824, heads_ = 40, hd_ = 128, lat_ = 16, in_ch_ = 36, text_dim_ = 4096, freq_dim_ = 256;
    int64_t in_cols_ = 160;   // the patch embedder's columns: in_ch x 4 rounded up to 32, the rest zero
    // the parts outside the blocks, FP16 on the GPU, their biases FP32
    W pe_, te0_, te2_, t0_, t2_, tp_, head_;
    const float *b_pe_ = nullptr, *b_te0_ = nullptr, *b_te2_ = nullptr, *b_t0_ = nullptr, *b_t2_ = nullptr,
                *b_tp_ = nullptr, *b_head_ = nullptr, *head_mod_ = nullptr;
    std::vector<Block> blocks_;
    LayerStream blocks_stream_;
    Ctx ctx_[2];
    // activations, grown on demand
    int64_t cap_T_ = 0, cap_n_ = 0, mlp_cap_ = 0, mlp_rows_ = 0;
    int64_t rope_F_ = -1, rope_h_ = -1, rope_w_ = -1;
    float *x_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *a_ = nullptr, *g_ = nullptr, *o32_ = nullptr;
    float *rs_ = nullptr, *rs2_ = nullptr, *rs_o_ = nullptr, *hs_ = nullptr, *vpart_ = nullptr, *vsv_ = nullptr;
    I8Means kmean_;
    float last_t_ = 0.f;
    float *cos_ = nullptr, *sin_ = nullptr;
    uint16_t *h16_ = nullptr, *jq16_ = nullptr, *jk16_ = nullptr, *jv16_ = nullptr, *jo16_ = nullptr,
             *o16_ = nullptr;
    int64_t dirty_ = 0;
    // the time's parts: e [C] and e0 [6][C] (FP32), a modulation [6][C], the head's [2][C], FP16 scratch
    float *e_ = nullptr, *e0_ = nullptr, *mh_ = nullptr, *mod_ = nullptr, *fmod_ = nullptr;
    uint16_t* m16_ = nullptr;
};

}  // namespace strata::image

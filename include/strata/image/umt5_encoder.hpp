// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/umt5_encoder.hpp - umT5-XXL's encoder on the GPU, Wan 2.1's and 2.2's text encoder: a prompt's
// token ids to every token's state [rows][4096] (after the final norm), the DiT's context.  The reference is Wan's own
// wan/modules/t5.py (T5Encoder with umt5_xxl's settings).
//
// 24 blocks of: an RMS norm (T5LayerNorm, no mean, eps 1e-6), self-attention of 64 heads of 64 (no 1 / sqrt(d)
// scale) plus the block's own relative position bias (umT5: a table [32 buckets][64 heads] a block; T5's
// bidirectional buckets, 16 a side, exact up to 8, logarithmic to 128), an RMS norm and the gated MLP (GELU tanh of
// wi_0 times wi_1, then wo); a final RMS norm.  Wan pads the prompt to 512 tokens and masks the padding, then keeps
// the real tokens' states: the real tokens alone give the same states, so encode takes those only.
//
// The weights: one safetensors file (ComfyUI's scaled FP8 as distributed, or BF16 / F16, HF's T5 names), the blocks in
// 8 bits (W8A8 where the GPU's library takes int8 products, else Q8_0) through a LayerStream, the embedding table left
// in the mapped file (a prompt's rows gathered on the host).
#pragma once

#include "strata/image/dit_product.hpp"
#include "strata/image/qi_stream.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

class WanFile;

/// T5's relative position bucket of key j for query i (bidirectional, 32 buckets, max distance 128).
int umt5_bucket(int64_t i, int64_t j);

class UmT5Encoder {
public:
    UmT5Encoder();
    ~UmT5Encoder();
    UmT5Encoder(const UmT5Encoder&) = delete;
    UmT5Encoder& operator=(const UmT5Encoder&) = delete;

    /// `dry`: read for its sizes only.  `max_blocks`: the first blocks only (a parity check's; 0: all).
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false, int max_blocks = 0);

    /// The states [ids][hidden()] (host FP32) of the token ids (the tokenizer's, its </s> included), up to 512.
    std::vector<float> encode(const std::vector<int32_t>& ids);

    /// The SentencePiece model the file carries (ComfyUI's umT5 files hold it as spiece_model), empty without one.
    std::vector<uint8_t> spiece_model() const;

    int64_t hidden() const { return C_; }
    int64_t vocab() const { return vocab_; }
    int blocks() const { return (int) blocks_.size(); }
    bool w8a8() const { return w8_; }
    uint64_t block_bytes() const { return stream_.total(); }
    uint64_t block_min() const { return stream_.min_budget(); }
    void set_block_budget(uint64_t bytes) { stream_.configure(bytes, s_); }
    void drop_blocks() { stream_.drop(); }
    /// The working buffers a prompt of T tokens takes.
    uint64_t activation_bytes(int64_t T) const;
    void drop_activations();

private:
    using W = DitW;
    struct Block {
        W q, k, v, o, wi0, wi1, wo;
        uint64_t ln1 = 0, ln2 = 0, rel = 0;   // FP32 vectors' offsets: the norms' weights, the bias table [32][heads]
    };
    void ensure(int64_t T);
    DitOut product(const uint16_t* x16, const float* rs, const W& w, const uint8_t* base, float* y, int64_t T,
                   bool same_input = false) {
        return prod_.run(x16, rs, w, base, y, T, nullptr, same_input, false);
    }

    std::unique_ptr<WanFile> file_;
    std::vector<std::vector<uint8_t>> host_;
    void* s_ = nullptr;
    prefill::Gemm gemm_;
    std::vector<void*> allocs_;
    int64_t scratch_ = 0;
    DitProducts prod_{&gemm_, &allocs_, &s_, "image engine (umT5)"};
    bool dry_ = false, w8_ = false;
    int64_t C_ = 4096, F_ = 10240, heads_ = 64, hd_ = 64, vocab_ = 0, buckets_ = 32;
    std::vector<Block> blocks_;
    LayerStream stream_;
    const float* final_ = nullptr;
    // activations, grown on demand
    int64_t cap_T_ = 0;
    float *x_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *a_ = nullptr, *g_ = nullptr, *u_ = nullptr;
    float *sc_ = nullptr, *rs_ = nullptr, *rs2_ = nullptr;
    uint16_t *h16_ = nullptr, *qh_ = nullptr, *kh_ = nullptr, *vt_ = nullptr, *p16_ = nullptr;
    int32_t* bucket_ = nullptr;   // [T][T]: the buckets of this prompt's length
    int64_t bucket_T_ = 0;
};

}  // namespace strata::image

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/umt5_encoder.cpp - see include/strata/image/umt5_encoder.hpp.

#include "strata/image/umt5_encoder.hpp"
#include "strata/image/dit_file.hpp"

#include "dit_rows.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strata::image {

namespace gpu = strata::gpu;

namespace {

using namespace dit_rows;

constexpr float kEps = 1e-6f;
constexpr int64_t kMaxTokens = 512;
constexpr const char* kWhat = "image engine (umT5)";

// x's rows split into heads, FP16: out [heads][Tp][hd] (rows past T left zero), or transposed [heads][hd][Tp] (the
// weighted values' product reads V^T's rows)
void heads16(const DitOut& x, int64_t T, int64_t Tp, int64_t heads, int64_t hd, uint16_t* out, bool transpose,
             void* s) {
    q_of(s).parallel_for(sycl::range<1>((size_t) (T * heads * hd)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t t = i / (heads * hd), c = i - t * heads * hd, h = c / hd, d = c - h * hd;
        const float v = sycl::clamp(x.at(t, c), -65504.f, 65504.f);
        out[transpose ? (h * hd + d) * Tp + t : (h * Tp + t) * hd + d] = kernels::f16_from_f32(v);
    });
}

// sc [heads][T][ld] += table[bucket[i][j]][h]: the block's relative position bias on the scores
void add_bias(float* sc, const int32_t* bucket, const float* table, int64_t heads, int64_t T, int64_t ld, void* s) {
    q_of(s).parallel_for(sycl::range<1>((size_t) (heads * T * T)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t h = i / (T * T), r = i - h * T * T, a = r / T, b = r - a * T;
        sc[(h * T + a) * ld + b] += table[bucket[a * T + b] * heads + h];
    });
}

// x[t] += y[t] (the residuals; y a product's sums)
void add_out(float* x, const DitOut& y, int64_t T, int64_t C, void* s) {
    gate_add(x, y, (const float*) nullptr, T, C, s);
}

}  // namespace

int umt5_bucket(int64_t i, int64_t j) {
    // Wan's T5RelativeEmbedding._relative_position_bucket, bidirectional: 16 buckets a side, exact below 8, then
    // logarithmic up to 128 (the log's float32, truncated as .long() does)
    constexpr int kSide = 16, kExact = 8, kMaxDist = 128;
    const int64_t rel = j - i;
    int b = rel > 0 ? kSide : 0;
    const int64_t r = rel < 0 ? -rel : rel;
    if (r < kExact) return b + (int) r;
    const float l = std::log((float) r / (float) kExact) / std::log((float) kMaxDist / (float) kExact) *
                    (float) (kSide - kExact);
    return b + std::min(kExact + (int) l, kSide - 1);
}

UmT5Encoder::UmT5Encoder() = default;

UmT5Encoder::~UmT5Encoder() {
    stream_.drop();
    for (void* p : allocs_) gpu::free(p);
}

bool UmT5Encoder::open(const std::string& path, void* stream, std::string& err, bool dry, int max_blocks) {
    try {
        s_ = stream;
        dry_ = dry;
        file_ = std::make_unique<WanFile>(path, "shared.weight");
        WanFile& f = *file_;
        w8_ = strata::env_get("NO_W8A8") == nullptr && prefill::Gemm::i8_usable(stream);
        const SafeTensor& emb = f.get("shared.weight");
        vocab_ = emb.shape[0];
        C_ = emb.shape[1];
        if (emb.dtype != "F16" && emb.dtype != "BF16" && emb.dtype != "F32")
            throw std::runtime_error(std::string(kWhat) + ": the embedding is " + emb.dtype);
        const SafeTensor& rel = f.get("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
        buckets_ = rel.shape[0];
        heads_ = rel.shape[1];
        hd_ = f.get("encoder.block.0.layer.0.SelfAttention.q.weight").shape[0] / heads_;
        if (buckets_ != 32 || hd_ % 8 != 0) throw std::runtime_error(std::string(kWhat) + ": an unexpected shape");
        for (int i = 0; max_blocks <= 0 || i < max_blocks; ++i) {
            const std::string p = "encoder.block." + std::to_string(i) + ".";
            if (f.find(p + "layer.0.SelfAttention.q.weight") == nullptr) break;
            Block b;
            const std::vector<std::pair<W*, std::string>> items = {
                {&b.q, "layer.0.SelfAttention.q"}, {&b.k, "layer.0.SelfAttention.k"},
                {&b.v, "layer.0.SelfAttention.v"}, {&b.o, "layer.0.SelfAttention.o"},
                {&b.wi0, "layer.1.DenseReluDense.wi_0"}, {&b.wi1, "layer.1.DenseReluDense.wi_1"},
                {&b.wo, "layer.1.DenseReluDense.wo"}};
            // the FP32 vectors: the norms' weights, the relative bias table [buckets][heads] (as the file holds it)
            const std::vector<std::pair<uint64_t*, std::string>> vecs = {
                {&b.ln1, "layer.0.layer_norm.weight"}, {&b.ln2, "layer.1.layer_norm.weight"},
                {&b.rel, "layer.0.SelfAttention.relative_attention_bias.weight"}};
            uint64_t bytes = 0;
            for (const auto& [w, name] : items) {
                const SafeTensor& t = f.get(p + name + ".weight");
                w->n = t.shape[0];
                w->k = t.shape[1];
                if (w->k % 32 != 0) throw std::runtime_error(std::string(kWhat) + ": columns not 32s");
                const bool w8 = w8_ && w->k % kQiRotate == 0;
                w->type = w8 ? kDitW8 : kDitQ8_0;
                w->row_bytes = w8 ? (uint64_t) w->k : (uint64_t) (w->k / 32 * 34);
                bytes += w->row_bytes * (uint64_t) w->n + (w8 ? (uint64_t) w->n * 4 : 0);
                if (w->type == kDitQ8_0) scratch_ = std::max(scratch_, w->n * w->k);
            }
            for (const auto& [off, name] : vecs) bytes += (uint64_t) f.get(p + name).elements() * 4;
            std::vector<uint8_t> host;
            if (!dry_) host.resize((size_t) bytes);
            std::vector<LayerStream::Span> spans;
            uint64_t at = 0;
            for (const auto& [w, name] : items) {
                const uint64_t wb = w->row_bytes * (uint64_t) w->n + (w->type == kDitW8 ? (uint64_t) w->n * 4 : 0);
                if (!dry_) {
                    float scale = 1.f;
                    if (const uint8_t* fp8 = f.fp8(p + name + ".weight", scale); fp8 != nullptr) {
                        quantize_matrix_fp8(fp8, w->n, w->k, scale, host.data() + at, w->type == kDitW8);
                    } else {
                        std::vector<uint16_t> tmp;
                        quantize_matrix(f.bf16(p + name + ".weight", tmp), w->n, w->k, host.data() + at,
                                        w->type == kDitW8);
                    }
                    f.drop_cache(p + name + ".weight");
                }
                spans.push_back({host.data() + at, wb, 0});
                at += wb;
            }
            for (const auto& [off, name] : vecs) {
                const int64_t n = f.get(p + name).elements();
                if (!dry_) {
                    const std::vector<float> v = f.f32(p + name);
                    std::memcpy(host.data() + at, v.data(), v.size() * 4);
                }
                spans.push_back({host.data() + at, (uint64_t) n * 4, 0});
                at += (uint64_t) n * 4;
            }
            const int layer = stream_.add(spans);
            int k = 0;
            for (const auto& [w, name] : items) w->d = reinterpret_cast<const void*>(stream_.offset(layer, k++));
            for (const auto& [off, name] : vecs) *off = stream_.offset(layer, k++);
            host_.push_back(std::move(host));
            blocks_.push_back(b);
        }
        if (blocks_.empty()) throw std::runtime_error(std::string(kWhat) + ": no blocks");
        F_ = blocks_[0].wi0.n;
        if (dry_) return true;
        if (!gemm_.init(s_, scratch_, err)) return false;
        stream_.configure(stream_.min_budget(), s_);
        const auto fin = f.f32("encoder.final_layer_norm.weight");
        float* d = alloc<float>(allocs_, (int64_t) fin.size(), kWhat);
        gpu::copy(d, fin.data(), fin.size() * 4);
        final_ = d;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

std::vector<uint8_t> UmT5Encoder::spiece_model() const {
    const SafeTensor* t = file_ != nullptr ? file_->find("spiece_model") : nullptr;
    if (t == nullptr) return {};
    const uint8_t* p = file_->bytes("spiece_model");
    return std::vector<uint8_t>(p, p + t->elements());
}

uint64_t UmT5Encoder::activation_bytes(int64_t T) const {
    const int64_t Tp = qi_attn_rows(T);
    return (uint64_t) T * C_ * 4 * 5 +                          // x, q, k, v, a
           (uint64_t) T * F_ * 4 * 2 +                          // the MLP's two products
           (uint64_t) std::max(C_, F_) * T * 2 +                // the products' FP16 input
           (uint64_t) heads_ * Tp * hd_ * 2 * 3 +               // q, k, V^T by heads
           (uint64_t) heads_ * T * Tp * 6 +                     // the scores and probabilities
           (uint64_t) T * T * 4 + (uint64_t) T * 8 +            // the buckets, the rows' scales
           (w8_ ? (uint64_t) T * std::max(C_, F_) + (uint64_t) T * 8 : 0);
}

void UmT5Encoder::ensure(int64_t T) {
    if (T <= cap_T_) return;
    drop_activations();
    const int64_t Tp = qi_attn_rows(T);
    x_ = alloc<float>(allocs_, T * C_, kWhat);
    q_ = alloc<float>(allocs_, T * C_, kWhat);
    k_ = alloc<float>(allocs_, T * C_, kWhat);
    v_ = alloc<float>(allocs_, T * C_, kWhat);
    a_ = alloc<float>(allocs_, T * C_, kWhat);
    g_ = alloc<float>(allocs_, T * F_, kWhat);
    u_ = alloc<float>(allocs_, T * F_, kWhat);
    h16_ = alloc<uint16_t>(allocs_, T * std::max(C_, F_), kWhat);
    rs_ = alloc<float>(allocs_, T, kWhat);
    rs2_ = alloc<float>(allocs_, T, kWhat);
    qh_ = alloc<uint16_t>(allocs_, heads_ * Tp * hd_, kWhat, true);
    kh_ = alloc<uint16_t>(allocs_, heads_ * Tp * hd_, kWhat, true);
    vt_ = alloc<uint16_t>(allocs_, heads_ * Tp * hd_, kWhat, true);
    sc_ = alloc<float>(allocs_, heads_ * T * Tp, kWhat);
    p16_ = alloc<uint16_t>(allocs_, heads_ * T * Tp, kWhat);
    bucket_ = alloc<int32_t>(allocs_, T * T, kWhat);
    bucket_T_ = 0;
    if (w8_) {
        DitI8Input& in = prod_.in;
        in.rows = T;
        in.cols = std::max(C_, F_);
        in.q = alloc<int8_t>(allocs_, in.rows * in.cols + 2 * in.rows * 4, kWhat);
    }
    cap_T_ = T;
}

void UmT5Encoder::drop_activations() {
    gpu::stream_sync(s_);
    for (void* p : {(void*) x_, (void*) q_, (void*) k_, (void*) v_, (void*) a_, (void*) g_, (void*) u_, (void*) h16_,
                    (void*) rs_, (void*) rs2_, (void*) qh_, (void*) kh_, (void*) vt_, (void*) sc_, (void*) p16_,
                    (void*) bucket_, (void*) prod_.in.q})
        release(allocs_, p);
    x_ = q_ = k_ = v_ = a_ = g_ = u_ = rs_ = rs2_ = sc_ = nullptr;
    h16_ = qh_ = kh_ = vt_ = p16_ = nullptr;
    bucket_ = nullptr;
    prod_.in.q = nullptr;
    cap_T_ = bucket_T_ = 0;
}

std::vector<float> UmT5Encoder::encode(const std::vector<int32_t>& ids) {
    const auto T = (int64_t) ids.size();
    if (T <= 0 || T > kMaxTokens) throw std::invalid_argument("image engine (umT5): 1 to 512 tokens");
    const int64_t C = C_, Tp = qi_attn_rows(T);
    ensure(T);
    // the tokens' embedding rows, gathered from the mapped file
    {
        const SafeTensor& e = file_->get("shared.weight");
        const uint8_t* base = file_->bytes("shared.weight");
        std::vector<float> rows((size_t) (T * C));
        for (int64_t t = 0; t < T; ++t) {
            const int32_t id = ids[(size_t) t];
            if (id < 0 || id >= vocab_) throw std::invalid_argument("image engine (umT5): a token outside the vocabulary");
            float* r = rows.data() + t * C;
            if (e.dtype == "F16") {
                const auto* h = reinterpret_cast<const uint16_t*>(base) + (int64_t) id * C;
                for (int64_t c = 0; c < C; ++c) r[c] = kernels::f32_from_f16(h[c]);
            } else if (e.dtype == "BF16") {
                const auto* h = reinterpret_cast<const uint16_t*>(base) + (int64_t) id * C;
                for (int64_t c = 0; c < C; ++c) r[c] = kernels::f32_from_bf16(h[c]);
            } else {
                std::memcpy(r, reinterpret_cast<const float*>(base) + (int64_t) id * C, (size_t) C * 4);
            }
        }
        gpu::copy(x_, rows.data(), rows.size() * 4);
        if (bucket_T_ != T) {
            std::vector<int32_t> bk((size_t) (T * T));
            for (int64_t i = 0; i < T; ++i)
                for (int64_t j = 0; j < T; ++j) bk[(size_t) (i * T + j)] = umt5_bucket(i, j);
            gpu::copy(bucket_, bk.data(), bk.size() * 4);
            bucket_T_ = T;
        }
    }
    for (int bi = 0; bi < (int) blocks_.size(); ++bi) {
        const Block& b = blocks_[(size_t) bi];
        const uint8_t* base = stream_.begin(bi);
        auto f = [base](uint64_t o) { return reinterpret_cast<const float*>(base + o); };
        // self-attention: q . k^T (no scale) plus the block's bias, a head at a time in one batched product each
        rows16(RmsAffine{x_, f(b.ln1), nullptr, nullptr, C, kEps}, T, C, h16_, rs_, s_);
        const DitOut q = product(h16_, rs_, b.q, base, q_, T);
        const DitOut k = product(h16_, rs_, b.k, base, k_, T, b.q.type == kDitW8);
        const DitOut v = product(h16_, rs_, b.v, base, v_, T, b.k.type == kDitW8);
        heads16(q, T, Tp, heads_, hd_, qh_, false, s_);
        heads16(k, T, Tp, heads_, hd_, kh_, false, s_);
        heads16(v, T, Tp, heads_, hd_, vt_, true, s_);
        gemm_.f16_batch(qh_, kh_, sc_, T, Tp, hd_, heads_, Tp * hd_, Tp * hd_, T * Tp);
        add_bias(sc_, bucket_, f(b.rel), heads_, T, Tp, s_);
        qi_softmax16(sc_, heads_ * T, T, 1.f, p16_, s_, Tp);
        gemm_.f16_batch(p16_, vt_, a_, T, hd_, Tp, heads_, T * Tp, hd_ * Tp, hd_, C);
        rows16(Plain{a_, C}, T, C, h16_, rs_, s_);
        add_out(x_, product(h16_, rs_, b.o, base, q_, T), T, C, s_);
        // the gated MLP
        rows16(RmsAffine{x_, f(b.ln2), nullptr, nullptr, C, kEps}, T, C, h16_, rs_, s_);
        const DitOut g = product(h16_, rs_, b.wi0, base, g_, T);
        const DitOut u = product(h16_, rs_, b.wi1, base, u_, T, b.wi0.type == kDitW8);
        rows16(GeluGate{g, u}, T, F_, h16_, rs2_, s_);
        add_out(x_, product(h16_, rs2_, b.wo, base, q_, T), T, C, s_);
        stream_.end(bi);
    }
    DitOut xo;
    xo.f = x_;
    xo.C = C;
    rms_rows32(xo, final_, T, C, kEps, a_, s_);
    std::vector<float> out((size_t) (T * C));
    gpu::stream_sync(s_);
    gpu::copy(out.data(), a_, out.size() * 4);
    return out;
}

}  // namespace strata::image

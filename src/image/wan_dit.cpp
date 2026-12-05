// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/wan_dit.cpp - see include/strata/image/wan_dit.hpp.

#include "strata/image/wan_dit.hpp"
#include "strata/image/dit_file.hpp"

#include "dit_rows.hpp"
#include "img_out.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/elementwise.hpp"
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
constexpr int64_t kTextRows = 512;   // the prompt's rows after the padding (Wan's text_len)
constexpr const char* kWhat = "image engine (Wan DiT)";

DitOut plain(const float* p, int64_t C) {
    DitOut o;
    o.f = p;
    o.C = C;
    return o;
}

// h16 [T][cols] = the patch's values: x's 64 (the noisy latent's 16 channels), then y's 80 (the condition's 20; zero
// without one), the columns after them zero (the embedder's padding to 32s)
void patch_rows16(const float* x, const float* y, int64_t T, int64_t cols, uint16_t* h16, void* s) {
    if (T <= 0) return;
    q_of(s).parallel_for(sycl::range<1>((size_t) (T * cols)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t t = i / cols, c = i - t * cols;
        const float v = c < 64 ? x[t * 64 + c] : c < 144 && y != nullptr ? y[t * 80 + c - 64] : 0.f;
        h16[i] = kernels::f16_from_f32(sycl::clamp(v, -65504.f, 65504.f));
    });
}

}  // namespace

bool wan_is_dit(const std::string& path) { return WanFile::is_dit(path); }

// The pairs (2j, 2j + 1) of a head: j < 22 by the frame (frequencies 10000^(-2k / 44)), then 21 by the row and 21 by
// the column (10000^(-2k / 42)); the angles in double, as rope_params makes them
void wan_rope_tables(int64_t F, int64_t h, int64_t w, int64_t hd, std::vector<float>& c, std::vector<float>& s) {
    const int64_t half = hd / 2, d = hd / 6, nt = half - 2 * d;
    std::vector<double> fr((size_t) half);
    for (int64_t j = 0; j < half; ++j) {
        const bool t = j < nt;
        const int64_t k = t ? j : (j - nt) % d, width = t ? hd - 4 * d : 2 * d;
        fr[(size_t) j] = 1.0 / std::pow(10000.0, (double) (2 * k) / (double) width);
    }
    c.assign((size_t) (F * h * w * half), 0.f);
    s.assign(c.size(), 0.f);
    for (int64_t f = 0; f < F; ++f)
        for (int64_t y = 0; y < h; ++y)
            for (int64_t x = 0; x < w; ++x) {
                const int64_t at = ((f * h + y) * w + x) * half;
                for (int64_t j = 0; j < half; ++j) {
                    const double pos = j < nt ? (double) f : j < nt + d ? (double) y : (double) x;
                    const double ph = pos * fr[(size_t) j];
                    c[(size_t) (at + j)] = (float) std::cos(ph);
                    s[(size_t) (at + j)] = (float) std::sin(ph);
                }
            }
}

WanDit::WanDit() = default;

WanDit::~WanDit() {
    blocks_stream_.drop();
    for (void* p : allocs_) gpu::free(p);
}

bool WanDit::open(const std::string& path, void* stream, std::string& err, bool dry, int max_blocks) {
    return open_range(path, 0, max_blocks > 0 ? max_blocks : -1, stream, err, dry);
}

bool WanDit::open_range(const std::string& path, int block_begin, int block_end, void* stream, std::string& err,
                        bool dry) {
    try {
        s_ = stream;
        dry_ = dry;
        file_ = std::make_unique<WanFile>(path);
        WanFile& f = *file_;
        // 8-bit blocks always: the files come as FP8 (and an FP16 or BF16 one's 14 billion weights a expert would not
        // fit a GPU in 16 bits anyway)
        w8_ = strata::env_get("NO_W8A8") == nullptr && prefill::Gemm::i8_usable(stream);
        const SafeTensor& pe = f.get("patch_embedding.weight");
        if (pe.shape.size() != 5 || pe.shape[2] != 1 || pe.shape[3] != 2 || pe.shape[4] != 2)
            throw std::runtime_error(std::string(kWhat) + ": a patch embedder of other than 1 x 2 x 2 patches");
        C_ = pe.shape[0];
        in_ch_ = pe.shape[1];
        lat_ = f.get("head.head.weight").shape[0] / 4;
        if (in_ch_ * 4 > 144 || lat_ != 16)
            throw std::runtime_error(std::string(kWhat) + ": not the 16-channel latent's model");
        in_cols_ = (in_ch_ * 4 + 31) / 32 * 32;
        pe_ = dense("patch_embedding", &b_pe_, in_cols_);
        te0_ = dense("text_embedding.0", &b_te0_);
        te2_ = dense("text_embedding.2", &b_te2_);
        t0_ = dense("time_embedding.0", &b_t0_);
        t2_ = dense("time_embedding.2", &b_t2_);
        tp_ = dense("time_projection.1", &b_tp_);
        head_ = dense("head.head", &b_head_);
        head_mod_ = vec("head.modulation");
        text_dim_ = te0_.k;
        freq_dim_ = t0_.k;
        hd_ = 128;
        heads_ = C_ / hd_;
        if (C_ % hd_ != 0 || tp_.n != 6 * C_ || head_.n != 4 * lat_ || te2_.n != C_ || t2_.n != C_)
            throw std::runtime_error(std::string(kWhat) + ": an unexpected shape");
        total_blocks_ = 0;
        while (f.find("blocks." + std::to_string(total_blocks_) + ".self_attn.q.weight") != nullptr) ++total_blocks_;
        if (total_blocks_ == 0) throw std::runtime_error(std::string(kWhat) + ": no blocks");
        if (block_end < 0 || block_end > total_blocks_) block_end = total_blocks_;
        if (block_begin < 0 || block_begin >= block_end)
            throw std::runtime_error(std::string(kWhat) + ": invalid block range");
        block_begin_ = block_begin;
        for (int i = block_begin; i < block_end; ++i) {
            const std::string p = "blocks." + std::to_string(i) + ".";
            Block b;
            const std::vector<std::pair<W*, std::string>> items = {
                {&b.sq, "self_attn.q"}, {&b.sk, "self_attn.k"}, {&b.sv, "self_attn.v"}, {&b.so, "self_attn.o"},
                {&b.cq, "cross_attn.q"}, {&b.ck, "cross_attn.k"}, {&b.cv, "cross_attn.v"}, {&b.co, "cross_attn.o"},
                {&b.f1, "ffn.0"}, {&b.f2, "ffn.2"}};
            const std::vector<uint64_t*> biases = {&b.bsq, &b.bsk, &b.bsv, &b.bso, &b.bcq,
                                                   &b.bck, &b.bcv, &b.bco, &b.bf1, &b.bf2};
            // the FP32 vectors after the biases; norm3's weight is kept minus one (LnMod's 1 + scale)
            const std::vector<std::pair<uint64_t*, std::string>> vecs = {
                {&b.nqs, "self_attn.norm_q.weight"}, {&b.nks, "self_attn.norm_k.weight"},
                {&b.nqc, "cross_attn.norm_q.weight"}, {&b.nkc, "cross_attn.norm_k.weight"},
                {&b.n3w, "norm3.weight"}, {&b.n3b, "norm3.bias"}, {&b.mod, "modulation"}};
            uint64_t bytes = 0;
            for (const auto& [w, name] : items) {
                const SafeTensor& t = f.get(p + name + ".weight");
                w->n = t.shape[0];
                w->k = t.shape[1];
                if (w->k % 32 != 0) throw std::runtime_error(std::string(kWhat) + ": columns not 32s");
                const bool w8 = w8_ && w->k % kQiRotate == 0;
                w->type = w8 ? kDitW8 : kDitQ8_0;
                w->row_bytes = w8 ? (uint64_t) w->k : (uint64_t) (w->k / 32 * 34);
                bytes += w->row_bytes * (uint64_t) w->n + (w8 ? (uint64_t) w->n * 4 : 0) + (uint64_t) w->n * 4;
                if (w->type == kDitQ8_0) scratch_ = std::max(scratch_, w->n * w->k);
            }
            for (const auto& [off, name] : vecs) bytes += (uint64_t) f.get(p + name).elements() * 4;
            std::vector<uint8_t> host;
            if (!dry_) host.resize((size_t) bytes);
            std::vector<LayerStream::Span> spans;
            uint64_t at = 0;
            const auto put = [&](const std::vector<float>& v) {
                if (!dry_) std::memcpy(host.data() + at, v.data(), v.size() * 4);
            };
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
            for (size_t j = 0; j < items.size(); ++j) {
                const int64_t n = items[j].first->n;
                if (!dry_) put(f.f32(p + items[j].second + ".bias"));
                spans.push_back({host.data() + at, (uint64_t) n * 4, 0});
                at += (uint64_t) n * 4;
            }
            for (const auto& [off, name] : vecs) {
                const int64_t n = f.get(p + name).elements();
                if (!dry_) {
                    std::vector<float> v = f.f32(p + name);
                    if (off == &b.n3w)
                        for (float& x : v) x -= 1.f;
                    put(v);
                }
                spans.push_back({host.data() + at, (uint64_t) n * 4, 0});
                at += (uint64_t) n * 4;
            }
            const int layer = blocks_stream_.add(spans);
            int k = 0;
            for (const auto& [w, name] : items) w->d = reinterpret_cast<const void*>(blocks_stream_.offset(layer, k++));
            for (uint64_t* o : biases) *o = blocks_stream_.offset(layer, k++);
            for (const auto& [off, name] : vecs) *off = blocks_stream_.offset(layer, k++);
            host_.push_back(std::move(host));
            blocks_.push_back(b);
        }
        if (blocks_.empty()) throw std::runtime_error(std::string(kWhat) + ": no blocks");
        F_ = blocks_[0].f1.n;
        for (Ctx& c : ctx_) {
            c.kv.assign(blocks_.size(), nullptr);
            c.kv_ok.assign(blocks_.size(), 0);
        }
        if (dry_) return true;
        if (!gemm_.init(s_, scratch_, err)) return false;
        blocks_stream_.configure(blocks_stream_.min_budget(), s_);
        e_ = alloc<float>(allocs_, C_, kWhat);
        e0_ = alloc<float>(allocs_, 6 * C_, kWhat);
        mh_ = alloc<float>(allocs_, C_, kWhat);
        mod_ = alloc<float>(allocs_, 6 * C_, kWhat);
        fmod_ = alloc<float>(allocs_, 2 * C_, kWhat);
        m16_ = alloc<uint16_t>(allocs_, std::max(C_, freq_dim_), kWhat);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// a part outside the blocks as FP16 [n][cols] (its columns past the file's zero: the patch embedder's 144 of 160),
// its bias FP32
WanDit::W WanDit::dense(const std::string& name, const float** bias, int64_t cols) {
    WanFile& f = *file_;
    const SafeTensor& t = f.get(name + ".weight");
    W w;
    w.type = kDitF16;
    w.n = t.shape[0];
    const int64_t K = t.elements() / w.n;
    w.k = cols > 0 ? cols : K;
    if (w.k < K) throw std::runtime_error(std::string(kWhat) + ": " + name + " is wider than its place");
    w.row_bytes = (uint64_t) w.k * 2;
    weight_bytes_ += (uint64_t) (w.n * w.k) * 2;
    *bias = vec(name + ".bias");
    if (dry_) return w;
    const std::vector<float> v = f.f32(name + ".weight");
    std::vector<uint16_t> h((size_t) (w.n * w.k), 0);
    for (int64_t r = 0; r < w.n; ++r)
        for (int64_t c = 0; c < K; ++c)
            h[(size_t) (r * w.k + c)] = kernels::f16_from_f32(std::clamp(v[(size_t) (r * K + c)], -65504.f, 65504.f));
    f.drop_cache(name + ".weight");
    uint16_t* d = alloc<uint16_t>(allocs_, (int64_t) h.size(), kWhat);
    gpu::copy(d, h.data(), h.size() * 2);
    w.d = d;
    return w;
}

const float* WanDit::vec(const std::string& name) {
    const int64_t n = file_->get(name).elements();
    weight_bytes_ += (uint64_t) n * 4;
    if (dry_) return nullptr;
    const auto v = file_->f32(name);
    float* d = alloc<float>(allocs_, n, kWhat);
    gpu::copy(d, v.data(), v.size() * 4);
    return d;
}

void WanDit::set_context(int i, const float* states, int64_t rows) {
    gpu::stream_sync(s_);
    Ctx& c = ctx_[i];
    std::fill(c.kv_ok.begin(), c.kv_ok.end(), (char) 0);
    if (rows <= 0) {
        for (uint16_t*& p : c.kv) {
            release(allocs_, p);
            p = nullptr;
        }
        release(allocs_, c.c16);
        release(allocs_, c.rs);
        c.c16 = nullptr;
        c.rs = nullptr;
        c.rows = 0;
        return;
    }
    if (rows > kTextRows) throw std::invalid_argument("image engine (Wan): a prompt longer than 512 tokens");
    const int64_t L = kTextRows, D = text_dim_, C = C_;
    // the states padded with zero rows, through text_embedding (Linear, GELU tanh, Linear); scratch of its own, freed
    std::vector<void*> tmp;
    float* s32 = alloc<float>(tmp, L * std::max(D, C), kWhat, true);
    float* a32 = alloc<float>(tmp, L * C, kWhat);
    uint16_t* h16 = alloc<uint16_t>(tmp, L * std::max(D, C), kWhat);
    float* rs = alloc<float>(tmp, L, kWhat);
    float* rs2 = alloc<float>(tmp, L, kWhat);
    gpu::copy(s32, states, (size_t) (rows * D) * 4);
    rows16(Plain{s32, D}, L, D, h16, rs, s_);
    const DitOut h = product(h16, rs, te0_, nullptr, a32, L, b_te0_);
    rows16(GeluTanh{h}, L, C, h16, rs2, s_);
    product(h16, rs2, te2_, nullptr, s32, L, b_te2_);
    if (c.c16 == nullptr) {
        c.c16 = alloc<uint16_t>(allocs_, L * C, kWhat);
        c.rs = alloc<float>(allocs_, L, kWhat);
    }
    rows16(Plain{s32, C}, L, C, c.c16, c.rs, s_);
    c.rows = rows;
    gpu::stream_sync(s_);
    for (void* p : tmp) gpu::free(p);
}

uint64_t WanDit::activation_bytes(int64_t T, int n, int64_t mlp_rows) const {
    const int64_t R = n * T, L = kTextRows, TP = qi_attn_rows(T), Rk = std::max(R, L);
    const int64_t band = mlp_rows > 0 ? std::min(R, mlp_rows) : R;
    return (uint64_t) R * C_ * 4 * 2 +                          // x, the normed q
           (uint64_t) Rk * C_ * 4 * 4 +                         // q, k, v, a
           (uint64_t) band * F_ * 4 +                           // the MLP's first sums
           (uint64_t) std::max(Rk * C_, band * F_) * 2 +        // the products' FP16 input
           (uint64_t) TP * C_ * 2 * 4 +                         // the self-attention's q, k, v, output
           (uint64_t) Rk * C_ * 2 +                             // the attention's FP16 output
           (uint64_t) T * hd_ * 4 +                             // the rotary tables
           (uint64_t) (blocks_.size() * 2 + 1) * C_ * 4 +       // the int8 attention's K means and V scales
           (uint64_t) std::max(T * heads_, kColSlices * C_) * 4 +   // col_max's parts
           (uint64_t) n * blocks_.size() * L * C_ * 2 * 2 +     // the contexts' kept keys and values
           (w8_ ? (uint64_t) std::max(Rk, band) * std::max(C_, F_) + (uint64_t) std::max(Rk, band) * 8 : 0);
}

void WanDit::ensure(int64_t T, int n) {
    const int64_t cap_rows = cap_n_ * cap_T_;
    if (T <= cap_T_ && n <= cap_n_ && mlp_rows_ == (mlp_cap_ > 0 ? std::min(cap_rows, mlp_cap_) : cap_rows)) return;
    T = std::max(T, cap_T_);
    n = std::max<int>(n, (int) cap_n_);
    drop_activations();
    const int64_t R = n * T, L = kTextRows, TP = qi_attn_rows(T), Rk = std::max(R, L);
    mlp_rows_ = mlp_cap_ > 0 ? std::min(R, mlp_cap_) : R;
    x_ = alloc<float>(allocs_, R * C_, kWhat);
    q_ = alloc<float>(allocs_, Rk * C_, kWhat);
    k_ = alloc<float>(allocs_, Rk * C_, kWhat);
    v_ = alloc<float>(allocs_, Rk * C_, kWhat);
    a_ = alloc<float>(allocs_, Rk * C_, kWhat);
    o32_ = alloc<float>(allocs_, R * C_, kWhat);
    g_ = alloc<float>(allocs_, mlp_rows_ * F_, kWhat);
    h16_ = alloc<uint16_t>(allocs_, std::max(Rk * std::max(C_, in_cols_), mlp_rows_ * F_), kWhat);
    rs_ = alloc<float>(allocs_, std::max(Rk, mlp_rows_), kWhat);
    rs2_ = alloc<float>(allocs_, std::max(Rk, mlp_rows_), kWhat);
    rs_o_ = alloc<float>(allocs_, Rk, kWhat);
    hs_ = alloc<float>(allocs_, heads_, kWhat);
    vpart_ = alloc<float>(allocs_, std::max(T * heads_, kColSlices * C_), kWhat);
    vsv_ = alloc<float>(allocs_, C_, kWhat);
    kmean_.init(alloc<float>(allocs_, (int64_t) blocks_.size() * 2 * C_, kWhat), (int64_t) blocks_.size() * 2, C_);
    gpu::memset_async(kmean_.buf, 0, (size_t) blocks_.size() * 2 * C_ * 4, s_);
    if (w8_) {
        DitI8Input& in = prod_.in;
        in.rows = std::max(Rk, mlp_rows_);
        in.cols = std::max(C_, F_);
        in.q = alloc<int8_t>(allocs_, in.rows * in.cols + 2 * in.rows * 4, kWhat);
    }
    jq16_ = alloc<uint16_t>(allocs_, TP * C_, kWhat, true);
    jk16_ = alloc<uint16_t>(allocs_, TP * C_, kWhat, true);
    jv16_ = alloc<uint16_t>(allocs_, TP * C_, kWhat, true);
    jo16_ = alloc<uint16_t>(allocs_, TP * C_, kWhat);
    o16_ = alloc<uint16_t>(allocs_, Rk * C_, kWhat);
    cos_ = alloc<float>(allocs_, T * (hd_ / 2), kWhat);
    sin_ = alloc<float>(allocs_, T * (hd_ / 2), kWhat);
    rope_F_ = rope_h_ = rope_w_ = -1;
    cap_T_ = T;
    cap_n_ = n;
    dirty_ = 0;
}

void WanDit::drop_activations() {
    gpu::stream_sync(s_);
    for (void* p : {(void*) x_, (void*) q_, (void*) k_, (void*) v_, (void*) a_, (void*) o32_, (void*) g_, (void*) h16_,
                    (void*) rs_, (void*) rs2_, (void*) rs_o_, (void*) hs_, (void*) vpart_, (void*) prod_.in.q,
                    (void*) vsv_, (void*) kmean_.buf, (void*) jq16_, (void*) jk16_, (void*) jv16_, (void*) jo16_,
                    (void*) o16_, (void*) cos_, (void*) sin_})
        release(allocs_, p);
    x_ = q_ = k_ = v_ = a_ = o32_ = g_ = rs_ = rs2_ = rs_o_ = hs_ = vpart_ = vsv_ = cos_ = sin_ = nullptr;
    kmean_.clear();
    h16_ = jq16_ = jk16_ = jv16_ = jo16_ = o16_ = nullptr;
    prod_.in.q = nullptr;
    cap_T_ = cap_n_ = 0;
    rope_F_ = rope_h_ = rope_w_ = -1;
    drop_kv();
}

void WanDit::drop_kv() {
    gpu::stream_sync(s_);
    for (Ctx& c : ctx_) {
        for (uint16_t*& p : c.kv) {
            release(allocs_, p);
            p = nullptr;
        }
        std::fill(c.kv_ok.begin(), c.kv_ok.end(), (char) 0);
    }
}

void WanDit::rope_tables(int64_t F, int64_t h, int64_t w) {
    if (rope_F_ == F && rope_h_ == h && rope_w_ == w) return;
    std::vector<float> c, s;
    wan_rope_tables(F, h, w, hd_, c, s);
    gpu::copy(cos_, c.data(), c.size() * 4);
    gpu::copy(sin_, s.data(), s.size() * 4);
    rope_F_ = F;
    rope_h_ = h;
    rope_w_ = w;
}

// e = time_embedding(sinusoid(t)) and e0 = time_projection(e) (its SiLU first); the sinusoid in double, as Wan's
void WanDit::time_embedding(float t) {
    const int64_t half = freq_dim_ / 2;
    std::vector<uint16_t> h((size_t) freq_dim_);
    for (int64_t i = 0; i < half; ++i) {
        const double ph = (double) t * std::pow(10000.0, -(double) i / (double) half);
        h[(size_t) i] = kernels::f16_from_f32((float) std::cos(ph));
        h[(size_t) (half + i)] = kernels::f16_from_f32((float) std::sin(ph));
    }
    gpu::copy_async(m16_, h.data(), h.size() * 2, s_);
    gpu::stream_sync(s_);
    product(m16_, nullptr, t0_, nullptr, mh_, 1, b_t0_);
    qi_silu(mh_, C_, m16_, s_);
    product(m16_, nullptr, t2_, nullptr, e_, 1, b_t2_);
    gpu::copy_async(mh_, e_, (size_t) C_ * 4, s_);
    qi_silu(mh_, C_, m16_, s_);
    product(m16_, nullptr, tp_, nullptr, e0_, 1, b_tp_);
}

void WanDit::run_blocks(int64_t T, int n, float t, const std::vector<int>* skip) {
    const int64_t C = C_, R = n * T, L = kTextRows;
    if (t > last_t_) kmean_.reset();   // a new video: K's means made again
    last_t_ = t;
    for (int bi = 0; bi < (int) blocks_.size(); ++bi) {
        if (skip != nullptr && std::find(skip->begin(), skip->end(), block_begin_ + bi) != skip->end()) continue;
        const Block& b = blocks_[(size_t) bi];
        const uint8_t* base = blocks_stream_.begin(bi);
        auto f = [base](uint64_t o) { return reinterpret_cast<const float*>(base + o); };
        // the block's modulation: its own [6][C] plus e0
        gpu::copy_async(mod_, f(b.mod), (size_t) (6 * C) * 4, s_);
        qi_axpy(mod_, e0_, 1.f, 6 * C, s_);
        // self-attention, each context's rows among themselves: q and k RMS-normed over all C (o32_, a_), then a head
        // at a time rotated (no norm of their own)
        rows16(LnMod{x_, mod_, mod_ + C, C}, R, C, h16_, rs_, s_);
        const DitOut q = product(h16_, rs_, b.sq, base, q_, R, f(b.bsq), false, true);
        const DitOut k = product(h16_, rs_, b.sk, base, k_, R, f(b.bsk), b.sq.type == kDitW8, true);
        const DitOut v = product(h16_, rs_, b.sv, base, v_, R, f(b.bsv), b.sk.type == kDitW8, true);
        rms_rows32(q, f(b.nqs), R, C, kEps, o32_, s_);
        rms_rows32(k, f(b.nks), R, C, kEps, a_, s_);
        for (int i = 0; i < n; ++i) {
            const int64_t r0 = i * T;
            if (dirty_ > T)
                for (uint16_t* jb : {jq16_, jk16_, jv16_})
                    gpu::memset_async(jb + T * C, 0, (size_t) ((dirty_ - T) * C) * 2, s_);
            dirty_ = T;
            col_max(v.from(r0), T, DitOut{}, 0, C, vpart_, s_);
            col_scale(vpart_, C, heads_, hd_, hs_, vsv_, s_);
            qk_rope16(plain(o32_ + r0 * C, C), plain(a_ + r0 * C, C), v.from(r0), nullptr, nullptr, cos_, sin_, hs_,
                      T, heads_, hd_, false, jq16_, jk16_, jv16_, s_);
            const int64_t slot = i < 2 ? (int64_t) bi * 2 + i : kmean_.slots;
            const auto st = kmean_.stats(slot, vsv_);
            qi_attention(jq16_, jk16_, jv16_, T, heads_, hd_, 0, jo16_, s_, nullptr, 0, true, nullptr, &st);
            kmean_.mark(slot);
            rows16(Heads{jo16_, hs_, C, hd_}, T, C, o16_ + r0 * C, rs_o_ + r0, s_);
        }
        gate_add(x_, product(o16_, rs_o_, b.so, base, a_, R, f(b.bso), false, true), mod_ + 2 * C, R, C, s_);
        // cross-attention: each context's keys and values made at its first step and kept (before the queries: their
        // products' input scales would take the deferred queries' slot), k RMS-normed over C
        for (int i = 0; i < n; ++i) {
            Ctx& c = ctx_[i];
            uint16_t*& kv = c.kv[(size_t) bi];
            if (kv == nullptr) {
                kv = alloc<uint16_t>(allocs_, 2 * L * C, kWhat);
                c.kv_ok[(size_t) bi] = 0;
            }
            if (!c.kv_ok[(size_t) bi]) {
                const DitOut ck = product(c.c16, c.rs, b.ck, base, k_, L, f(b.bck));
                rms_rows32(ck, f(b.nkc), L, C, kEps, a_, s_);
                qk_norm16(plain(a_, C), nullptr, L, heads_, hd_, kv, s_);
                const DitOut cv = product(c.c16, c.rs, b.cv, base, v_, L, f(b.bcv), b.ck.type == kDitW8);
                qk_norm16(cv, nullptr, L, heads_, hd_, kv + L * C, s_);
                c.kv_ok[(size_t) bi] = 1;
            }
        }
        // the queries on norm3 (an affine LayerNorm: LnMod's scale its weight minus one, its shift the bias)
        rows16(LnMod{x_, f(b.n3b), f(b.n3w), C}, R, C, h16_, rs_, s_);
        const DitOut cq = product(h16_, rs_, b.cq, base, q_, R, f(b.bcq), false, true);
        rms_rows32(cq, f(b.nqc), R, C, kEps, o32_, s_);
        for (int i = 0; i < n; ++i) {
            const uint16_t* kv = ctx_[i].kv[(size_t) bi];
            qk_norm16(plain(o32_ + i * T * C, C), nullptr, T, heads_, hd_, jq16_, s_);
            qi_attention_cross(jq16_, kv, kv + L * C, T, L, heads_, hd_, o16_ + i * T * C, s_);
        }
        gate_add(x_, product(o16_, nullptr, b.co, base, a_, R, f(b.bco), false, true), (const float*) nullptr, R, C,
                 s_);
        // the MLP, a band of rows at a time
        for (int64_t m0 = 0; m0 < R; m0 += mlp_rows_) {
            const int64_t mr = std::min(mlp_rows_, R - m0);
            rows16(LnMod{x_ + m0 * C, mod_ + 3 * C, mod_ + 4 * C, C}, mr, C, h16_, rs_, s_);
            rows16(GeluTanh{product(h16_, rs_, b.f1, base, g_, mr, f(b.bf1), false, true)}, mr, F_, h16_, rs2_, s_);
            gate_add(x_ + m0 * C, product(h16_, rs2_, b.f2, base, a_, mr, f(b.bf2), false, true), mod_ + 5 * C, mr,
                     C, s_);
        }
        blocks_stream_.end(bi);
    }
}

void WanDit::run_head(int64_t T, int n, float* out) {
    const int64_t C = C_, TV = 4 * lat_;
    // the head: its modulation [2][C] plus e (shift, scale), each context's rows normed, projected to the patch's
    // values, written back in the tokens' order
    gpu::copy_async(fmod_, head_mod_, (size_t) (2 * C) * 4, s_);
    qi_axpy(fmod_, e_, 1.f, C, s_);
    qi_axpy(fmod_ + C, e_, 1.f, C, s_);
    for (int i = 0; i < n; ++i) {
        rows16(LnMod{x_ + i * T * C, fmod_, fmod_ + C, C}, T, C, h16_, rs_, s_);
        product(h16_, rs_, head_, nullptr, a_, T, b_head_);
        patch_to_tokens(a_, T, lat_, out + i * T * TV, s_);
    }
}

void WanDit::forward(const float* x, const float* y, float t, int64_t F, int64_t h, int64_t w, int n, float* out,
                     const std::vector<int>* skip) {
    const int64_t T = F * h * w, C = C_;
    for (int i = 0; i < n; ++i)
        if (ctx_[i].rows <= 0) throw std::runtime_error(std::string(kWhat) + ": a context not set");
    ensure(T, n);
    rope_tables(F, h, w);
    patch_rows16(x, y, T, in_cols_, h16_, s_);
    product(h16_, nullptr, pe_, nullptr, x_, T, b_pe_);
    for (int i = 1; i < n; ++i) gpu::copy_async(x_ + i * T * C, x_, (size_t) (T * C) * 4, s_);
    time_embedding(t);
    run_blocks(T, n, t, skip);
    run_head(T, n, out);
}

void WanDit::forward_head(const float* x, const float* y, float t, int64_t F, int64_t h, int64_t w, int n,
                          float* hid_out_host) {
    const int64_t T = F * h * w, C = C_;
    for (int i = 0; i < n; ++i)
        if (ctx_[i].rows <= 0) throw std::runtime_error(std::string(kWhat) + ": a context not set");
    ensure(T, n);
    rope_tables(F, h, w);
    patch_rows16(x, y, T, in_cols_, h16_, s_);
    product(h16_, nullptr, pe_, nullptr, x_, T, b_pe_);
    for (int i = 1; i < n; ++i) gpu::copy_async(x_ + i * T * C, x_, (size_t) (T * C) * 4, s_);
    time_embedding(t);
    run_blocks(T, n, t, nullptr);
    gpu::copy_async(hid_out_host, x_, (size_t) (n * T * C) * 4, s_);
    gpu::stream_sync(s_);
}

void WanDit::forward_tail(const float* hid_in_host, float t, int64_t F, int64_t h, int64_t w, int n, float* out_host) {
    const int64_t T = F * h * w, C = C_, TV = 4 * lat_;
    for (int i = 0; i < n; ++i)
        if (ctx_[i].rows <= 0) throw std::runtime_error(std::string(kWhat) + ": a context not set");
    ensure(T, n);
    rope_tables(F, h, w);
    gpu::copy_async(x_, hid_in_host, (size_t) (n * T * C) * 4, s_);
    time_embedding(t);
    run_blocks(T, n, t, nullptr);
    // Reuse o32_ (at least n * T * C >= n * T * 64) as device scratch for the velocity output, then copy to host.
    run_head(T, n, o32_);
    gpu::copy_async(out_host, o32_, (size_t) (n * T * TV) * 4, s_);
    gpu::stream_sync(s_);
}

}  // namespace strata::image

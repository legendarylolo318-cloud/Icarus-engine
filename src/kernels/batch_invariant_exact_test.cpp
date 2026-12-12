// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/batch_invariant_exact_test.cpp - bitwise batch-invariance across M in {1, 2, 4, 8} (and M = 64 for
// GEMM / MMQ K-splitting) under XESTRATA_EXACT=1 for decode attention, quantized matvec/matmul, BF16 GEMV, grouped MoE
// experts, MoE combine, iq_mmq, and xmx_gemm/mma_gemm.
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/exact.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "parity_device.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace par = strata::parity;

namespace {

template <typename T>
T* up(par::Device& dev, const std::vector<T>& h) {
    T* d = dev.alloc<T>(h.size() + 64 / sizeof(T));
    par::copy_in(d, h.data(), h.size());
    return d;
}

int compare_bits(const char* label, int m, int row, const float* ref, const float* got, size_t n) {
    if (std::memcmp(ref, got, n * sizeof(float)) == 0) return 0;
    size_t diffs = 0;
    float max_d = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, ref + i, 4);
        std::memcpy(&b, got + i, 4);
        if (a != b) {
            ++diffs;
            max_d = std::max(max_d, std::fabs(ref[i] - got[i]));
        }
    }
    std::fprintf(stderr, "FAIL %s M=%d row=%d: %zu/%zu bitwise diffs (max_abs=%.3e)\n", label, m, row, diffs, n, max_d);
    return 1;
}

// 1. Decode dense attention (16384 max_cells, n_kv=4096..4103) and sparse QSA (cap=2052) across M in {1, 2, 4, 8}.
//    Without exact_sums() pinning slots_for(..., 1), n_slots changes with M on GPUs with cu <= 64 and breaks bit parity.
int test_decode_attention() {
    int bad = 0;
    par::Device dev;
    std::mt19937 rng(101);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int kMaxM = 8;

    for (const bool dense : {true, false}) {
        k::QsaShapes s = k::qsa_real_shapes();
        s.n_head = 16;
        s.n_head_kv = 2;
        s.head_dim = 256;
        s.page_size = dense ? 64 : 4;
        const int64_t max_cells = dense ? 16384 : 4096;
        const int64_t cap = dense ? max_cells : 2052;
        const int64_t n_base = dense ? 4096 : 2052;
        const int64_t pages = max_cells / s.page_size;
        const int64_t rows = pages * s.n_head_kv * s.page_size;
        const size_t nhd = (size_t) (s.n_head * s.head_dim);

        std::vector<uint16_t> kh((size_t) rows * (size_t) s.head_dim), vh((size_t) rows * (size_t) s.head_dim);
        for (size_t i = 0; i < kh.size(); ++i) {
            // populate active prefix + spare rows cleanly
            kh[i] = k::f16_from_f32((i < (size_t) ((n_base + 128) * s.n_head_kv * s.head_dim)) ? nd(rng) * 0.5f : 0.0f);
            vh[i] = k::f16_from_f32((i < (size_t) ((n_base + 128) * s.n_head_kv * s.head_dim)) ? nd(rng) * 0.5f : 0.0f);
        }
        std::vector<int32_t> table((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
        std::vector<float> q((size_t) kMaxM * nhd);
        for (float& v : q) v = nd(rng);
        std::vector<int32_t> steps((size_t) kMaxM * (size_t) k::kStepCount, 0);
        std::vector<int32_t> ids((size_t) kMaxM * (size_t) cap, 0);
        for (int r = 0; r < kMaxM; ++r) {
            const int32_t n_kv = (int32_t) (n_base + r);
            steps[(size_t) r * k::kStepCount + k::kStepNKv] = n_kv;
            steps[(size_t) r * k::kStepCount + k::kStepWidth] = dense ? n_kv : (int32_t) cap;
            if (!dense) {
                for (int64_t c = 0; c < cap; ++c) ids[(size_t) r * (size_t) cap + (size_t) c] = (int32_t) ((c + r) % n_kv);
            }
        }

        k::QsaAttnPools pl;
        pl.k_pool = up(dev, kh);
        pl.v_pool = up(dev, vh);
        pl.page_table = up(dev, table);
        const float* d_q = up(dev, q);
        const int32_t* d_steps = up(dev, steps);
        const int32_t* d_ids = up(dev, ids);
        const size_t stride = (size_t) k::qsa_decode_attn_scratch_floats(cap, s);
        float* scratch = dev.alloc<float>((size_t) kMaxM * stride);
        float* d_out = dev.alloc<float>((size_t) kMaxM * nhd);

        // Reference: M = 1 for each row r in 0..kMaxM-1
        std::vector<float> ref((size_t) kMaxM * nhd);
        for (int r = 0; r < kMaxM; ++r) {
            if (dense)
                k::qsa_dense_attn_step(d_q + (size_t) r * nhd, pl, d_steps + (size_t) r * k::kStepCount, max_cells, s,
                                       scratch, d_out, nullptr);
            else
                k::qsa_decode_attn_step(d_q + (size_t) r * nhd, pl, d_ids + (size_t) r * (size_t) cap,
                                        d_steps + (size_t) r * k::kStepCount, cap, s, scratch, d_out, nullptr);
            par::copy_out(ref.data() + (size_t) r * nhd, d_out, nhd);
        }

        for (const int m : {2, 4, 8}) {
            if (dense) k::qsa_dense_attn_batch(d_q, pl, d_steps, max_cells, s, scratch, d_out, m, nullptr);
            else k::qsa_decode_attn_batch(d_q, pl, d_ids, d_steps, cap, s, scratch, d_out, m, nullptr);
            std::vector<float> got((size_t) m * nhd);
            par::copy_out(got.data(), d_out, got.size());
            for (int r = 0; r < m; ++r)
                bad += compare_bits(dense ? "qsa_dense_attn(FP16,16K)" : "qsa_decode_attn(QSA,2052)", m, r,
                                    ref.data() + (size_t) r * nhd, got.data() + (size_t) r * nhd, nhd);
        }
    }
    return bad;
}

// 2. Quantized matvec/matmul (native_mmvq for Q8_0, Q4_K, Q5_K, Q6_K) and BF16 GEMV across M in {1, 2, 4, 8}.
int test_dense_decode_gemv() {
    int bad = 0;
    par::Device dev;
    strata::gpu::Stream cs = strata::gpu::stream_create();
    std::mt19937 rng(202);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    constexpr int kMaxM = 8;
    constexpr int kIn = 2048, kOut = 512;

    std::vector<float> x((size_t) kMaxM * kIn);
    for (float& v : x) v = nd(rng);
    const float* d_x = up(dev, x);
    void* d_xq = dev.alloc<uint8_t>(k::native_q8_1_bytes(kIn, kMaxM));
    k::native_quantize_q8_1(d_x, d_xq, kIn, kMaxM, cs);
    strata::gpu::stream_sync(cs);

    float* d_y = dev.alloc<float>((size_t) kMaxM * kOut);

    struct QCase { int type; size_t blk_bytes; int blk_elems; const char* name; };
    const QCase qcases[] = {
        {8, 34, 32, "native_mmvq(Q8_0)"},
        {12, 144, 256, "native_mmvq(Q4_K)"},
        {13, 176, 256, "native_mmvq(Q5_K)"},
        {14, 210, 256, "native_mmvq(Q6_K)"},
    };
    const size_t xq_row_bytes = k::native_q8_1_bytes(kIn, 1);

    for (const QCase& qc : qcases) {
        const size_t nbytes = (size_t) kOut * (size_t) (kIn / qc.blk_elems) * qc.blk_bytes;
        std::vector<uint8_t> w(nbytes);
        for (uint8_t& b : w) b = (uint8_t) byte_dist(rng);
        // Set valid finite FP16 scales so no NaN/Inf is produced
        const uint16_t sc = k::f16_from_f32(0.05f);
        for (size_t off = 0; off < nbytes; off += qc.blk_bytes) {
            if (qc.type == 14) {
                std::memcpy(w.data() + off + 208, &sc, 2);
            } else if (qc.type == 12 || qc.type == 13) {
                std::memcpy(w.data() + off + 0, &sc, 2);
                std::memcpy(w.data() + off + 2, &sc, 2);
            } else {
                std::memcpy(w.data() + off + 0, &sc, 2);
            }
        }
        const uint8_t* d_w = up(dev, w);
        std::vector<float> ref((size_t) kMaxM * kOut);
        for (int r = 0; r < kMaxM; ++r) {
            k::native_mmvq(qc.type, d_w, (const uint8_t*) d_xq + (size_t) r * xq_row_bytes, d_y, kIn, kOut, 1, cs);
            strata::gpu::stream_sync(cs);
            par::copy_out(ref.data() + (size_t) r * kOut, d_y, kOut);
        }
        for (const int m : {2, 4, 8}) {
            k::native_mmvq(qc.type, d_w, d_xq, d_y, kIn, kOut, m, cs);
            strata::gpu::stream_sync(cs);
            std::vector<float> got((size_t) m * kOut);
            par::copy_out(got.data(), d_y, got.size());
            for (int r = 0; r < m; ++r)
                bad += compare_bits(qc.name, m, r, ref.data() + (size_t) r * kOut, got.data() + (size_t) r * kOut, kOut);
        }
    }

    // BF16 GEMV
    std::vector<uint16_t> wbf((size_t) kOut * kIn);
    for (uint16_t& v : wbf) v = k::bf16_from_f32(nd(rng) * 0.25f);
    const uint16_t* d_wbf = up(dev, wbf);
    std::vector<float> ref_bf((size_t) kMaxM * kOut);
    for (int r = 0; r < kMaxM; ++r) {
        k::bf16_gemv_fp32_mmvf_multi(d_x + (size_t) r * kIn, kIn, d_wbf, d_y, kOut, kIn, kOut, 1, cs);
        strata::gpu::stream_sync(cs);
        par::copy_out(ref_bf.data() + (size_t) r * kOut, d_y, kOut);
    }
    for (const int m : {2, 4, 8}) {
        k::bf16_gemv_fp32_mmvf_multi(d_x, kIn, d_wbf, d_y, kOut, kIn, kOut, m, cs);
        strata::gpu::stream_sync(cs);
        std::vector<float> got((size_t) m * kOut);
        par::copy_out(got.data(), d_y, got.size());
        for (int r = 0; r < m; ++r)
            bad += compare_bits("bf16_gemv_fp32_mmvf_multi", m, r, ref_bf.data() + (size_t) r * kOut,
                                got.data() + (size_t) r * kOut, kOut);
    }

    strata::gpu::stream_destroy(cs);
    return bad;
}

// 3. Grouped MoE experts (Q5_K/Q6_K) + native_moe_combine_multi across M in {1, 2, 4, 8}.
int test_grouped_moe() {
    int bad = 0;
    par::Device dev;
    strata::gpu::Stream cs = strata::gpu::stream_create();
    std::mt19937 rng(303);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    constexpr int kMaxM = 8, kN = 2048, kFF = 512, kTopK = 4, kE = 4;

    const k::NativeExpertLayout L = k::native_expert_layout(13, 14, kN, kFF);
    std::vector<uint8_t> blobs((size_t) kE * L.bytes);
    const uint16_t sc = k::f16_from_f32(0.03f);
    for (int e = 0; e < kE; ++e) {
        uint8_t* b = blobs.data() + (size_t) e * L.bytes;
        for (size_t i = 0; i < L.bytes; ++i) b[i] = (uint8_t) byte_dist(rng);
        for (size_t off = 0; off < L.down_off; off += 176) {
            std::memcpy(b + off + 0, &sc, 2);
            std::memcpy(b + off + 2, &sc, 2);
        }
        for (size_t off = L.down_off; off < L.bytes; off += 210) std::memcpy(b + off + 208, &sc, 2);
    }
    const uint8_t* d_blobs = up(dev, blobs);

    std::vector<float> x((size_t) kMaxM * kN), shared((size_t) kMaxM * kN), rw((size_t) kMaxM * kTopK);
    for (float& v : x) v = nd(rng);
    for (float& v : shared) v = nd(rng) * 0.2f;
    for (float& v : rw) v = 0.25f;
    const float* d_x = up(dev, x);
    const float* d_shared = up(dev, shared);
    const float* d_rw = up(dev, rw);
    void* d_xq = dev.alloc<uint8_t>(k::native_q8_1_bytes(kN, kMaxM));
    k::native_quantize_q8_1(d_x, d_xq, kN, kMaxM, cs);
    strata::gpu::stream_sync(cs);

    const size_t cap_ent = (size_t) kMaxM * kTopK;
    void* d_scratch = dev.alloc<uint8_t>(k::native_expert_scratch_bytes((int64_t) cap_ent, kFF));
    float* d_parts = dev.alloc<float>(cap_ent * kN);
    float* d_out = dev.alloc<float>((size_t) kMaxM * kN);
    unsigned long long* d_ptr = dev.alloc<unsigned long long>(kE);
    int32_t* d_start = dev.alloc<int32_t>(kE + 1);
    int32_t* d_ng = dev.alloc<int32_t>(1);
    int32_t* d_dst = dev.alloc<int32_t>(cap_ent);
    int32_t* d_tok = dev.alloc<int32_t>(cap_ent);

    auto run_moe = [&](int tok0, int m, std::vector<float>& host_out) {
        std::vector<unsigned long long> h_ptr(kE);
        std::vector<int32_t> h_start(kE + 1), h_dst((size_t) m * kTopK), h_tok((size_t) m * kTopK);
        int ent = 0;
        for (int e = 0; e < kE; ++e) {
            h_ptr[(size_t) e] = (unsigned long long) (d_blobs + (size_t) e * L.bytes);
            h_start[(size_t) e] = ent;
            for (int t = 0; t < m; ++t) {
                h_dst[(size_t) ent] = t * kTopK + e;
                h_tok[(size_t) ent] = tok0 + t;
                ++ent;
            }
        }
        h_start[kE] = ent;
        const int32_t ng = kE;
        par::copy_in(d_ptr, h_ptr.data(), kE);
        par::copy_in(d_start, h_start.data(), kE + 1);
        par::copy_in(d_ng, &ng, 1);
        par::copy_in(d_dst, h_dst.data(), (size_t) ent);
        par::copy_in(d_tok, h_tok.data(), (size_t) ent);

        k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, kE, (int64_t) ent, d_xq, d_scratch, d_parts, cs);
        k::native_moe_combine_multi(d_parts, d_rw + (size_t) tok0 * kTopK, d_shared + (size_t) tok0 * kN, d_out, kN,
                                    kTopK, m, cs);
        strata::gpu::stream_sync(cs);
        host_out.resize((size_t) m * kN);
        par::copy_out(host_out.data(), d_out, host_out.size());
    };

    std::vector<float> ref((size_t) kMaxM * kN);
    for (int r = 0; r < kMaxM; ++r) {
        std::vector<float> one;
        run_moe(r, 1, one);
        std::memcpy(ref.data() + (size_t) r * kN, one.data(), kN * sizeof(float));
    }
    for (const int m : {2, 4, 8}) {
        std::vector<float> got;
        run_moe(0, m, got);
        for (int r = 0; r < m; ++r)
            bad += compare_bits("native_expert_grouped(Q5_K/Q6_K)+combine", m, r, ref.data() + (size_t) r * kN,
                                got.data() + (size_t) r * kN, kN);
    }

    strata::gpu::stream_destroy(cs);
    return bad;
}

// 4. xmx_gemm/mma_gemm (including M=64 where k_slices>1 without exact_sums()) and iq_mmq_grouped (M=1,2,4,8,32 where
//    ksplit>1 without exact_sums()).
int test_gemm_and_mmq() {
    int bad = 0;
    par::Device dev;
    sycl::queue& q = strata::core::Runtime::get().stream(nullptr);
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    // 4a. xmx_gemm FP16: N=256, K=2048 triggers k_slices > 1 at M=64 when exact_sums() is off
    {
        constexpr int kMaxM = 64, kN = 256, kK = 2048;
        std::vector<uint16_t> hx((size_t) kMaxM * kK), hw((size_t) kN * kK);
        for (uint16_t& v : hx) v = k::f16_from_f32(nd(rng));
        for (uint16_t& v : hw) v = k::f16_from_f32(nd(rng));
        const uint16_t* d_x = up(dev, hx);
        const uint16_t* d_w = up(dev, hw);
        float* d_y = dev.alloc<float>((size_t) kMaxM * kN);

        std::vector<float> ref(8 * kN);
        for (int r = 0; r < 8; ++r) {
            k::xmx_gemm(k::XmxType::f16, d_x + (size_t) r * kK, d_w, d_y, 1, kN, kK, kN, nullptr);
            par::copy_out(ref.data() + (size_t) r * kN, d_y, kN);
        }
        for (const int m : {2, 4, 8, 64}) {
            k::xmx_gemm(k::XmxType::f16, d_x, d_w, d_y, m, kN, kK, kN, nullptr);
            std::vector<float> got((size_t) m * kN);
            par::copy_out(got.data(), d_y, got.size());
            const int check_rows = std::min(m, 8);
            for (int r = 0; r < check_rows; ++r)
                bad += compare_bits("xmx_gemm(FP16)", m, r, ref.data() + (size_t) r * kN, got.data() + (size_t) r * kN,
                                    kN);
        }
    }

    // 4b. iq_mmq_grouped Q5_K: n=1, M in {1, 2, 4, 8, 32} (M<=16 triggers ksplit>1 when exact_sums() is off)
    if ((k::iq_mmq_usable(q) || k::iq_mmq_dp4a_usable(q)) && k::iq_mmq_type_ok(13)) {
        constexpr int kMaxM = 32, kN = 256, kK = 2048;
        const size_t wbytes = (size_t) kN * (size_t) (kK / 256) * 176;
        std::vector<uint8_t> hw(wbytes);
        const uint16_t sc = k::f16_from_f32(0.05f);
        for (uint8_t& b : hw) b = (uint8_t) byte_dist(rng);
        for (size_t off = 0; off < wbytes; off += 176) {
            std::memcpy(hw.data() + off + 0, &sc, 2);
            std::memcpy(hw.data() + off + 2, &sc, 2);
        }
        std::vector<float> hx((size_t) kMaxM * kK);
        for (float& v : hx) v = nd(rng);
        const uint8_t* d_w = up(dev, hw);
        const float* d_x = up(dev, hx);
        void* d_xq = dev.alloc<uint8_t>(k::iq_mmq_act_bytes(kMaxM, kK));
        float* d_y = dev.alloc<float>((size_t) kMaxM * kN);
        int32_t* d_bounds = dev.alloc<int32_t>(2);
        int32_t* d_ids = dev.alloc<int32_t>(kMaxM);

        auto run_mmq = [&](int r0, int m, std::vector<float>& out) {
            const int32_t b[2] = {0, m};
            std::vector<int32_t> id((size_t) m);
            for (int i = 0; i < m; ++i) id[(size_t) i] = i;
            par::copy_in(d_bounds, b, 2);
            par::copy_in(d_ids, id.data(), (size_t) m);
            k::iq_mmq_quantize(q, d_x + (size_t) r0 * kK, nullptr, d_xq, kK, kK, m, k::iq_mmq_type_sums(13), false);
            k::iq_mmq_grouped(q, 13, d_w, wbytes, kN, kK, 1, d_xq, m, d_bounds, m, d_ids, d_y, kN).wait_and_throw();
            out.resize((size_t) m * kN);
            par::copy_out(out.data(), d_y, out.size());
        };

        std::vector<float> ref(8 * kN);
        for (int r = 0; r < 8; ++r) {
            std::vector<float> one;
            run_mmq(r, 1, one);
            std::memcpy(ref.data() + (size_t) r * kN, one.data(), kN * sizeof(float));
        }
        for (const int m : {2, 4, 8, 32}) {
            std::vector<float> got;
            run_mmq(0, m, got);
            const int check_rows = std::min(m, 8);
            for (int r = 0; r < check_rows; ++r)
                bad += compare_bits("iq_mmq_grouped(Q5_K)", m, r, ref.data() + (size_t) r * kN,
                                    got.data() + (size_t) r * kN, kN);
        }
    }
    return bad;
}

}  // namespace

int main() {
    if (!k::exact_sums()) {
        std::fprintf(stderr, "batch_invariant_exact_test: must be run with XESTRATA_EXACT=1\n");
        return 2;
    }
    int bad = 0;
    bad += test_decode_attention();
    bad += test_dense_decode_gemv();
    bad += test_grouped_moe();
    bad += test_gemm_and_mmq();
    if (bad == 0) std::printf("PASS batch_invariant_exact_test (all kernels bitwise identical across M in {1,2,4,8})\n");
    return bad == 0 ? 0 : 1;
}

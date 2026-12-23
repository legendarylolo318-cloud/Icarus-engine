// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/cpu/iq_pack_parity.cpp - the written-out i-quant rows (iq_pack.hpp) against ggml-cpu's dot on random
// blocks, a whole expert at 1 and 8 tokens.  No GPU, no model.
//
//     iq_pack_parity           parity (77 on a CPU without AVX)
//     iq_pack_parity --bench   one thread, ms an expert of 5120 x 2304 at one token: as stored, written out
//     iq_pack_parity --pool WORKERS GAP_MS   one expert a call on a pool, each call GAP_MS after the last, as a network
//                                            worker's requests come: ms a call, the memory not in a cache
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_pack.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/swiglu_clamp.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {
struct Pair { int gu, down; };
// every type written out, and a down part that stays as it is
constexpr Pair kPairs[] = {{GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS},
                           {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}, {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S},
                           {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS}};

// random codes with scales that are numbers: ggml's first two bytes of each of these blocks are the FP16 scale (Q2_K:
// its last four, two scales)
std::vector<uint8_t> random_blob(const cpu::NativeFmt& f, uint32_t seed) {
    std::mt19937 rng(seed);  // NOLINT(bugprone-random-generator-seed): reproducible test blocks.
    std::vector<uint8_t> b(f.bytes);
    for (uint8_t& v : b) v = (uint8_t) rng();
    const auto scales = [&](int type, size_t from, size_t to) {
        const size_t n = ggml_type_size((ggml_type) type);
        for (size_t at = from; at + n <= to; at += n) {
            const uint16_t h = (uint16_t) (0x1000 | (rng() & 0x0fff));   // 2^-11 .. 2^-7
            const size_t d = type == GGML_TYPE_Q2_K ? n - 4 : 0;
            std::memcpy(b.data() + at + d, &h, 2);
            if (type == GGML_TYPE_Q2_K) std::memcpy(b.data() + at + d + 2, &h, 2);
        }
    };
    scales(f.gu_type, 0, f.down_off);
    scales(f.d_type, f.down_off, f.bytes);
    return b;
}

double worst(const std::vector<float>& a, const std::vector<float>& b) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - b[i];
        d2 += d * d;
        r2 += (double) b[i] * b[i];
    }
    return std::isfinite(d2) && std::isfinite(r2) && r2 > 0 ? std::sqrt(d2 / r2) : 1e9;
}

// `ungated`: NemoChonk's experts (up and down, clamped squared ReLU) instead of a gated layer's; `nt` tokens each
int pool_bench(int workers, double gap_ms, bool ungated, int n_exp) {
    cpu::NativeFmt f, p;
    std::string err;
    const int N = ungated ? 1536 : 5120, FF = ungated ? 7168 : 2304;
    if (!(ungated ? cpu::native_fmt(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, N, FF, f, err, -1, true)
                  : cpu::native_fmt(GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, N, FF, f, err)) || !cpu::iq_pack_fmt(f, p))
        return 1;
    constexpr size_t kBlobs = 48;   // past any cache
    const std::vector<uint8_t> blob = random_blob(f, 1);
    std::vector<uint8_t> raw, own(p.bytes * kBlobs + 31);
    uint8_t* const pb = (uint8_t*) (((uintptr_t) own.data() + 31) / 32 * 32);
    for (size_t i = 0; i < kBlobs; ++i) {
        raw.insert(raw.end(), blob.begin(), blob.end());
        cpu::iq_pack_expert(f, p, blob.data(), pb + i * p.bytes);
    }
    cpu::ExpertPool pool(workers, /*pin=*/true);
    std::vector<float> x((size_t) N, 0.25f), out((size_t) (N * n_exp));
    x[7] = 1.0f;
    cpu::NativeAct act;
    cpu::native_quant_act(f, x.data(), act.bytes);
    for (const bool written : {false, true}) {
        double sum = 0;
        constexpr int kCalls = 60;
        for (int i = 0; i < kCalls; ++i) {
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n_exp);
            for (int e = 0; e < n_exp; ++e) {
                cpu::ExpertJobMulti& job = jobs[(size_t) e];
                const size_t at = (size_t) (i * n_exp + e) % kBlobs;
                job.blob = written ? pb + at * p.bytes : raw.data() + at * f.bytes;
                job.fmt = written ? &p : nullptr;
                job.nt = 1;
                job.nact[0] = act.bytes;
                job.out[0] = out.data() + (size_t) (e * N);
            }
            if (gap_ms > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(gap_ms));
            const auto t0 = std::chrono::steady_clock::now();
            pool.run_split_multi_native(f, jobs.data(), n_exp);
            sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::printf("workers %d, gap %.1f ms, %d experts a call, %s: %.3f ms an expert\n", workers, gap_ms, n_exp,
                    written ? "written out" : "as stored", sum / kCalls / n_exp);
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx_ok()) { std::printf("iq_pack_parity: no AVX, skipped\n"); return 77; }
    ggml_cpu_init();
    if (argc > 3 && std::string(argv[1]) == "--pool")
        return pool_bench(std::atoi(argv[2]), std::atof(argv[3]), argc > 4 && std::string(argv[4]) == "ungated",
                          argc > 5 ? std::atoi(argv[5]) : 1);
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    bool good = true;
    for (const bool ungated : {false, true})
    for (const Pair& q : kPairs) {
        const int N = !bench ? 1024 : ungated ? 1536 : 5120, FF = !bench ? 768 : ungated ? 7168 : 2304;
        cpu::NativeFmt f, p;
        std::string err;
        if (!cpu::native_fmt(q.gu, q.down, N, FF, f, err, -1, ungated) || !cpu::iq_pack_fmt(f, p)) {
            std::printf("FAIL %d/%d: %s\n", q.gu, q.down, err.c_str());
            return 1;
        }
        const std::vector<uint8_t> blob = random_blob(f, (uint32_t) (q.gu * 100 + q.down));
        std::vector<uint8_t> own(p.bytes + 31);
        uint8_t* const pb = (uint8_t*) (((uintptr_t) own.data() + 31) / 32 * 32);
        cpu::iq_pack_expert(f, p, blob.data(), pb);

        constexpr int T = 8;
        std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed): reproducible activations.
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<cpu::NativeAct> act(T), h(T);
        const void *ap[T], *hp[T];
        std::vector<float> x((size_t) N), y((size_t) FF);
        for (int t = 0; t < T; ++t) {
            for (float& v : x) v = nd(rng);
            for (float& v : y) v = ungated ? std::max(0.f, nd(rng) - 0.88f) : nd(rng);   // (81% of them zero)
            cpu::native_quant_act(f, x.data(), act[(size_t) t].bytes);
            cpu::native_quant_h(f, y.data(), h[(size_t) t].bytes);
            ap[t] = act[(size_t) t].bytes;
            hp[t] = h[(size_t) t].bytes;
        }
        const auto gdot = ggml_get_type_traits_cpu((ggml_type) q.gu)->vec_dot;
        const auto ddot = ggml_get_type_traits_cpu((ggml_type) q.down)->vec_dot;
        const float lim = strata::kernels::expert_swiglu_limit();
        std::vector<float> rg((size_t) (T * FF)), rd((size_t) (T * N)), g(rg.size()), d(rd.size());
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < FF; ++r) {
                float a = 0, b = 0;
                if (!ungated) gdot(N, &a, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                gdot(N, &b, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                rg[(size_t) (t * FF + r)] = ungated ? strata::kernels::relu_clamp_sqr_host(b, strata::kernels::expert_relu_clamp())
                                                      : strata::kernels::swiglu_host(a, b, lim);
            }
            for (int r = 0; r < N; ++r) ddot(FF, &rd[(size_t) (t * N + r)], 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
        }
        for (const int nt : {1, T}) {
            for (int t = 0; t < T; t += nt) {
                float *gp[T], *dp[T];
                for (int i = 0; i < nt; ++i) { gp[i] = &g[(size_t) ((t + i) * FF)]; dp[i] = &d[(size_t) ((t + i) * N)]; }
                cpu::native_gu_rows(p, pb, ap + t, nt, gp, 0, FF);
                cpu::native_down_rows(p, pb, hp + t, nt, dp, 0, N);
            }
            const double eg = worst(g, rg), ed = worst(d, rd);
            const bool ok = eg < 1e-5 && ed < 1e-5;
            good = good && ok;
            std::printf("%s%s %-8s / %-8s nt %d: gate/up %.1e, down %.1e, %.2f times the bytes\n", ok ? "PASS" : "FAIL", ungated ? " ungated" : "",
                        ggml_type_name((ggml_type) q.gu), ggml_type_name((ggml_type) q.down), nt, eg, ed,
                        (double) p.bytes / (double) f.bytes);
        }
        if (p.d_sparse) {   // whichever rows a thread takes, and so whichever kernel, the same bits
            std::vector<float> whole((size_t) N), cut((size_t) N);
            float *wp = whole.data(), *cp = cut.data();
            cpu::native_down_rows(p, pb, hp, 1, &wp, 0, N);
            for (const int step : {64, 192, 100}) {
                for (int r = 0; r < N; r += step) cpu::native_down_rows(p, pb, hp, 1, &cp, r, std::min(N, r + step));
                const bool ok = std::memcmp(wp, cp, (size_t) N * sizeof(float)) == 0;
                good = good && ok;
                std::printf("%s ungated down rows in ranges of %d: %s\n", ok ? "PASS" : "FAIL", step, ok ? "the same bits" : "other bits");
            }
        }
        if (bench) {
            const auto ms = [&](const cpu::NativeFmt& u, const uint8_t* b) {
                float *gp = g.data(), *dp = d.data();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 10; ++i) {
                    cpu::native_gu_rows(u, b, ap, 1, &gp, 0, FF);
                    cpu::native_down_rows(u, b, hp, 1, &dp, 0, N);
                }
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10;
            };
            ms(f, blob.data());
            const double a = ms(f, blob.data()), b = ms(p, pb);
            std::printf("     one thread: as stored %.2f ms, written out %.2f ms (%.2fx)\n", a, b, a / b);
        }
    }
    std::printf("iq_pack_parity: %s\n", good ? "PASS" : "FAIL");
    return good ? 0 : 1;
}

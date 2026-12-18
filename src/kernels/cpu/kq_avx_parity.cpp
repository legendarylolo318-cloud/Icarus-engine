// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/cpu/kq_avx_parity.cpp - verifies the AVX1 + SSE4.1 multi-token K-quant kernels (Q4_K, Q5_K, Q6_K) in
// kq_avx.cpp: bit-identical across nt = 1..8 (#152), bit-identical to ggml-cpu's __AVX__ vec_dot in an avx build, and
// within float rounding (rel <= 1e-5) of ggml-cpu's AVX2+FMA vec_dot in an avx2 build.  No GPU, no model.
//
//     kq_avx_parity           parity checks (returns 77 on CPUs without AVX)
//     kq_avx_parity --bench   single-thread ms per 2048x512 expert: ggml-cpu vs kq128 at nt = 1, 2, 4
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/kq_avx.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/swiglu_clamp.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int kH = 2048;
constexpr int kFF = 512;
constexpr int kMaxT = 32;

void fill_quant_rows(int type, int rows, int cols, uint32_t seed, std::vector<uint8_t>& out) {
    std::mt19937 rng(seed);  // NOLINT(bugprone-random-generator-seed): reproducible test blocks.
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<float> tmp((size_t) rows * (size_t) cols);
    for (float& v : tmp) v = nd(rng);
    const size_t rb = ggml_row_size((ggml_type) type, cols);
    out.assign((size_t) rows * rb, 0);
    const std::vector<float> imat = ggml_quantize_requires_imatrix((ggml_type) type)
                                        ? std::vector<float>((size_t) cols, 1.0f)
                                        : std::vector<float>();
    ggml_quantize_chunk((ggml_type) type, tmp.data(), out.data(), 0, rows, cols, imat.empty() ? nullptr : imat.data());
}

void ggml_gu_ref(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                 float* const* ff, int rows) {
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot;
    const float lim = strata::kernels::expert_swiglu_limit();
    for (int r = 0; r < rows; ++r) {
        const uint8_t* gr = blob + (size_t) r * gu_row;
        const uint8_t* ur = blob + up_off + (size_t) r * gu_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot(n, &u, 0, ur, 0, act[t], 0, 1);
            ff[t][r] = strata::kernels::swiglu_host(g, u, lim);
        }
    }
}

void ggml_down_ref(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                   float* const* out, int rows) {
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w + (size_t) r * row_bytes;
        for (int t = 0; t < nt; ++t) dot(n, &out[t][r], 0, wr, 0, act[t], 0, 1);
    }
}

double rel_err(const float* a, const float* b, int n, int& bit_diffs) {
    double d2 = 0.0, r2 = 0.0;
    bit_diffs = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++bit_diffs;
        const double d = (double) a[i] - (double) b[i];
        d2 += d * d;
        r2 += (double) b[i] * (double) b[i];
    }
    return r2 > 0.0 ? std::sqrt(d2 / r2) : (d2 > 0.0 ? 1e9 : 0.0);
}

bool check_type(int type, const char* name, bool exact_ggml) {
    const int rows_gu = 65, rows_dn = 65;   // odd count exercises both 2-row pairs and the 1-row tail
    const size_t gu_row = ggml_row_size((ggml_type) type, kH);
    const size_t d_row = ggml_row_size((ggml_type) type, kFF);
    const ggml_type vdt = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot_type;
    const size_t act_b = ggml_row_size(vdt, kH);
    const size_t h_b = ggml_row_size(vdt, kFF);
    const auto q_act = ggml_get_type_traits_cpu(vdt)->from_float;

    std::vector<uint8_t> g_w, u_w, d_w;
    fill_quant_rows(type, rows_gu, kH, (uint32_t) (100 + type), g_w);
    fill_quant_rows(type, rows_gu, kH, (uint32_t) (200 + type), u_w);
    fill_quant_rows(type, rows_dn, kFF, (uint32_t) (300 + type), d_w);
    std::vector<uint8_t> blob(g_w.size() + u_w.size());
    std::memcpy(blob.data(), g_w.data(), g_w.size());
    std::memcpy(blob.data() + g_w.size(), u_w.data(), u_w.size());

    std::mt19937 rng((uint32_t) (400 + type));  // NOLINT(bugprone-random-generator-seed): reproducible activations.
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> acts((size_t) kMaxT * act_b), hs((size_t) kMaxT * h_b);
    const void* act_p[kMaxT];
    const void* h_p[kMaxT];
    std::vector<float> xf(kH), hf(kFF);
    for (int t = 0; t < kMaxT; ++t) {
        for (float& v : xf) v = nd(rng);
        for (float& v : hf) v = nd(rng);
        if (vdt == GGML_TYPE_Q8_K) {
            cpu::q8k_quant_avx(xf.data(), acts.data() + (size_t) t * act_b, kH);
            cpu::q8k_quant_avx(hf.data(), hs.data() + (size_t) t * h_b, kFF);
        } else {
            q_act(xf.data(), acts.data() + (size_t) t * act_b, kH);
            q_act(hf.data(), hs.data() + (size_t) t * h_b, kFF);
        }
        act_p[t] = acts.data() + (size_t) t * act_b;
        h_p[t] = hs.data() + (size_t) t * h_b;
    }

    // Single-token reference from kq128 (must match every multi-token width bit for bit)
    std::vector<float> gu_s((size_t) kMaxT * rows_gu), dn_s((size_t) kMaxT * rows_dn);
    std::vector<float> gu_g((size_t) kMaxT * rows_gu), dn_g((size_t) kMaxT * rows_dn);
    float* gu_gp[kMaxT];
    float* dn_gp[kMaxT];
    for (int t = 0; t < kMaxT; ++t) {
        float* gp1[1] = {gu_s.data() + (size_t) t * rows_gu};
        float* dp1[1] = {dn_s.data() + (size_t) t * rows_dn};
        cpu::kq128_gu_rows(type, blob.data(), gu_row, g_w.size(), kH, &act_p[t], 1, gp1, 0, rows_gu);
        cpu::kq128_rows(type, d_w.data(), d_row, kFF, &h_p[t], 1, dp1, 0, rows_dn);
        gu_gp[t] = gu_g.data() + (size_t) t * rows_gu;
        dn_gp[t] = dn_g.data() + (size_t) t * rows_dn;
    }
    ggml_gu_ref(type, blob.data(), gu_row, g_w.size(), kH, act_p, kMaxT, gu_gp, rows_gu);
    ggml_down_ref(type, d_w.data(), d_row, kFF, h_p, kMaxT, dn_gp, rows_dn);

    int max_bits_ggml = 0;
    double max_rel_ggml = 0.0;
    for (int t = 0; t < kMaxT; ++t) {
        int b1 = 0, b2 = 0;
        const double r1 = rel_err(gu_s.data() + (size_t) t * rows_gu, gu_gp[t], rows_gu, b1);
        const double r2 = rel_err(dn_s.data() + (size_t) t * rows_dn, dn_gp[t], rows_dn, b2);
        max_bits_ggml = std::max({max_bits_ggml, b1, b2});
        max_rel_ggml = std::max({max_rel_ggml, r1, r2});
    }
    if (exact_ggml && max_bits_ggml != 0) {
        std::printf("  %s: FAIL vs ggml-cpu AVX (%d bit diffs, rel %.2e)\n", name, max_bits_ggml, max_rel_ggml);
        return false;
    }
    if (!exact_ggml && max_rel_ggml > 1e-5) {
        std::printf("  %s: FAIL vs ggml-cpu (rel %.2e > 1e-5)\n", name, max_rel_ggml);
        return false;
    }
    if (cpu::cpu_f16c_ok()) {
        std::vector<float> gu_f((size_t) kMaxT * rows_gu), dn_f((size_t) kMaxT * rows_dn);
        float* gu_fp[kMaxT];
        float* dn_fp[kMaxT];
        for (int t = 0; t < kMaxT; ++t) {
            gu_fp[t] = gu_f.data() + (size_t) t * rows_gu;
            dn_fp[t] = dn_f.data() + (size_t) t * rows_dn;
        }
        cpu::kq128_gu_rows_f16c(type, blob.data(), gu_row, g_w.size(), kH, act_p, kMaxT, gu_fp, 0, rows_gu);
        cpu::kq128_rows_f16c(type, d_w.data(), d_row, kFF, h_p, kMaxT, dn_fp, 0, rows_dn);
        for (int t = 0; t < kMaxT; ++t) {
            int b1 = 0, b2 = 0;
            rel_err(gu_fp[t], gu_s.data() + (size_t) t * rows_gu, rows_gu, b1);
            rel_err(dn_fp[t], dn_s.data() + (size_t) t * rows_dn, rows_dn, b2);
            if (b1 != 0 || b2 != 0) {
                std::printf("  %s: FAIL F16C vs baseline bit mismatch (%d / %d)\n", name, b1, b2);
                return false;
            }
        }
    }

    for (const int nt : {2, 3, 4, 5, 7, 8, 16, 32}) {
        std::vector<float> gu_m((size_t) nt * rows_gu), dn_m((size_t) nt * rows_dn);
        float* gu_mp[kMaxT];
        float* dn_mp[kMaxT];
        for (int t = 0; t < nt; ++t) {
            gu_mp[t] = gu_m.data() + (size_t) t * rows_gu;
            dn_mp[t] = dn_m.data() + (size_t) t * rows_dn;
        }
        cpu::kq128_gu_rows(type, blob.data(), gu_row, g_w.size(), kH, act_p, nt, gu_mp, 0, rows_gu);
        cpu::kq128_rows(type, d_w.data(), d_row, kFF, h_p, nt, dn_mp, 0, rows_dn);
        for (int t = 0; t < nt; ++t) {
            int b1 = 0, b2 = 0;
            rel_err(gu_mp[t], gu_s.data() + (size_t) t * rows_gu, rows_gu, b1);
            rel_err(dn_mp[t], dn_s.data() + (size_t) t * rows_dn, rows_dn, b2);
            if (b1 != 0 || b2 != 0) {
                std::printf("  %s nt=%d tok=%d: FAIL multi-token bit mismatch (%d / %d)\n", name, nt, t, b1, b2);
                return false;
            }
        }
    }
    std::printf("  %-7s nt=1..32 bit-identical; vs ggml-cpu: %d bit diffs, max rel %.2e\n", name, max_bits_ggml, max_rel_ggml);
    return true;
}

void bench_pair(int gu_type, int d_type, const char* label) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, kH, kFF, f, err)) {
        std::printf("  %s: %s\n", label, err.c_str());
        return;
    }
    const int n_exp = std::max(1, (int) ((64ull << 20) / f.bytes));
    std::vector<uint8_t> blobs((size_t) n_exp * f.bytes);
    std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed): reproducible bench data.
    for (uint8_t& b : blobs) b = (uint8_t) (rng() & 0xFFu);
    std::vector<uint8_t> acts((size_t) 4 * f.act_bytes), hs((size_t) 4 * f.h_bytes);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> xf(kH), hf(kFF);
    const void* act_p[4];
    const void* h_p[4];
    for (int t = 0; t < 4; ++t) {
        for (float& v : xf) v = nd(rng);
        for (float& v : hf) v = nd(rng);
        cpu::native_quant_act(f, xf.data(), acts.data() + (size_t) t * f.act_bytes);
        cpu::native_quant_h(f, hf.data(), hs.data() + (size_t) t * f.h_bytes);
        act_p[t] = acts.data() + (size_t) t * f.act_bytes;
        h_p[t] = hs.data() + (size_t) t * f.h_bytes;
    }
    std::vector<float> ff_buf((size_t) 4 * kFF), out_buf((size_t) 4 * kH);
    float* ffp[4];
    float* outp[4];
    for (int t = 0; t < 4; ++t) {
        ffp[t] = ff_buf.data() + (size_t) t * kFF;
        outp[t] = out_buf.data() + (size_t) t * kH;
    }
    std::printf("bench %s (2048x512, %d experts = %.0f MiB):\n", label, n_exp,
                (double) blobs.size() / 1048576.0);
    for (const int nt : {1, 2, 4}) {
        auto run = [&](bool use_kq128) {
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* b = blobs.data() + (size_t) e * f.bytes;
                    if (use_kq128) {
                        cpu::kq128_gu_rows(gu_type, b, f.gu_row, f.up_off, kH, act_p, nt, ffp, 0, kFF);
                        cpu::kq128_rows(d_type, b + f.down_off, f.d_row, kFF, h_p, nt, outp, 0, kH);
                    } else {
                        ggml_gu_ref(gu_type, b, f.gu_row, f.up_off, kH, act_p, nt, ffp, kFF);
                        ggml_down_ref(d_type, b + f.down_off, f.d_row, kFF, h_p, nt, outp, kH);
                    }
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                best = std::min(best, ms / n_exp);
            }
            return best;
        };
        const double g_ms = run(false);
        const double k_ms = run(true);
        std::printf("  nt=%d: ggml-cpu %.3f ms/expert, kq128 %.3f ms/expert (%.2fx)\n", nt, g_ms, k_ms, g_ms / k_ms);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!cpu::cpu_avx_ok()) {
        std::printf("kq_avx_parity: no AVX on this CPU (skipped)\n");
        return 77;
    }
    ggml_cpu_init();
#if defined(STRATA_GGML_NEEDS_AVX)
    const bool exact_ggml = true;
#else
    const bool exact_ggml = !cpu::cpu_avx2_ok();
#endif
    bool ok = true;
    ok = check_type(GGML_TYPE_Q4_K, "Q4_K", false) && ok;
    ok = check_type(GGML_TYPE_Q5_K, "Q5_K", false) && ok;
    ok = check_type(GGML_TYPE_Q6_K, "Q6_K", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_Q4_0, "Q4_0", false) && ok;
    ok = check_type(GGML_TYPE_Q8_0, "Q8_0", false) && ok;
    ok = check_type(GGML_TYPE_IQ4_NL, "IQ4_NL", false) && ok;
    ok = check_type(GGML_TYPE_IQ4_XS, "IQ4_XS", false) && ok;
    ok = check_type(GGML_TYPE_Q2_K, "Q2_K", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_Q3_K, "Q3_K", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_IQ2_XXS, "IQ2_XXS", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_IQ3_XXS, "IQ3_XXS", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_IQ1_S, "IQ1_S", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_IQ3_S, "IQ3_S", exact_ggml) && ok;
    ok = check_type(GGML_TYPE_IQ2_S, "IQ2_S", exact_ggml) && ok;
    if (!ok) return 1;
    if (bench) {
        bench_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "Q4_K/Q4_K");
        bench_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, "Q4_K/Q6_K");
        bench_pair(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, "Q5_K/Q6_K");
        bench_pair(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, "Q4_0/Q4_0");
        bench_pair(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "Q8_0/Q8_0");
        bench_pair(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, "IQ4_NL/IQ4_NL");
        bench_pair(GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, "IQ4_XS/Q4_K");
    }
    return 0;
}

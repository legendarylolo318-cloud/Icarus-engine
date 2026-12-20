// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/native_mmvq_groups_parity.cpp - several matrices in one launch (`native_mmvq_groups`) against a
// `native_mmvq` each (GPU, synthetic, no model): the types it merges, 1 to 5 columns (5: a launch each), and a number of
// rows that fills no work-group evenly.
#include "strata/kernels/native_mmvq.hpp"
#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace par = strata::parity;

namespace {
void* par_stream() { return &strata::core::Runtime::get().compute(); }

int check(const char* name, int type, int file_type, int n_in, int n_out, int groups, int ncols) {
    par::Device dev;
    std::mt19937 rng((unsigned) (n_in + n_out * 7 + ncols));
    const size_t slice = k::native_mmvq_weight_bytes(file_type, n_in, n_out);
    // bytes under 0x40: every fp16 scale in them is finite and small, wherever the layout keeps it
    std::vector<uint8_t> w(slice * (size_t) groups);
    for (auto& b : w) b = (uint8_t) (rng() & 0x3f);
    std::vector<float> x((size_t) groups * (size_t) ncols * (size_t) n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const size_t n = (size_t) groups * (size_t) ncols * (size_t) n_out;
    uint8_t* const dw = dev.alloc<uint8_t>(w.size() + 64);
    float* const dx = dev.alloc<float>(x.size());
    uint8_t* const dq = dev.alloc<uint8_t>(k::native_q8_1_rows_bytes(n_in, (int64_t) groups * ncols));
    float* const one = dev.alloc<float>(n);
    float* const each = dev.alloc<float>(n);
    par::copy_in(dw, w.data(), w.size());
    par::copy_in(dx, x.data(), x.size());
    k::native_quantize_q8_1_rows(dx, dq, n_in, (int64_t) groups * ncols, par_stream());
    k::native_mmvq_groups(type, dw, dq, one, n_in, n_out, groups, ncols, par_stream());
    for (int g = 0; g < groups; ++g)
        k::native_mmvq(type, dw + (size_t) g * slice, dq + k::native_q8_1_rows_bytes(n_in, (int64_t) g * ncols),
                       each + (size_t) g * (size_t) ncols * (size_t) n_out, n_in, n_out, ncols, par_stream());
    par::sync();
    std::vector<float> a(n), b(n);
    par::copy_out(a.data(), one, n);
    par::copy_out(b.data(), each, n);
    double scale = 0, worst = 0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        finite = finite && std::isfinite(a[i]) && std::isfinite(b[i]);
        scale = std::max(scale, (double) std::fabs(b[i]));
        worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]));
    }
    const bool ok = finite && scale > 0 && worst <= 1e-5 * scale;
    std::printf("%-10s %d x (%d x %d), %d columns: largest difference %.2e of %.2e  %s\n", name, groups, n_in, n_out, ncols,
                worst, scale, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
}  // namespace

int main() {
    int bad = 0;
    for (int ncols = 1; ncols <= 5; ++ncols)
        for (const int n_out : {64, 100}) {
            if (k::native_q8_0_rows_ok(1024)) bad += check("Q8_0 rows", k::kNativeQ8Rows, 8, 1024, n_out, 8, ncols);
            if (k::native_q6_k_rows_ok(1024)) bad += check("Q6_K rows", k::kNativeQ6KRows, 14, 1024, n_out, 8, ncols);
            bad += check("Q6_K", 14, 14, 1024, n_out, 8, ncols);
            bad += check("Q4_K", 12, 12, 1024, n_out, 8, ncols);
        }
    std::printf("native_mmvq_groups: %d failures\n", bad);
    return bad ? 1 : 0;
}

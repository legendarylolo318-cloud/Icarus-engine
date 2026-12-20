// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/gdp_chunk_parity.cpp - verifies the chunkwise WY rank-3 Gated DeltaProduct scan (gdp_chunk.cpp)
// against an FP64 CPU reference and the sequential GPU scan (nemochonk_gdp_scan) across chunk boundaries (1, 15, 16,
// 17, 64, 128 tokens) and all available forms, and prints timing at 128, 512, and 2048 tokens.
// Exits 77 (CTest skip) when the GPU has no supported FP16 matrix engines.
#include "gdp_chunk.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/nemochonk.hpp"
#include "../kernels/parity_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int D = 128, H = 24, V = 64, R = 3;
constexpr double kFloorOut = 2e-3, kFloorState = 1e-4;

struct Inputs {
    int64_t T;
    std::vector<float> q, k, v, g, beta, state0;
};

Inputs make_inputs(int64_t T, std::mt19937& rng) {
    Inputs in;
    in.T = T;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    in.q.resize((size_t) T * H * D);
    in.k.resize((size_t) T * R * H * D);
    in.v.resize((size_t) T * R * H * V);
    in.g.resize((size_t) T * H);
    in.beta.resize((size_t) T * R * H);
    in.state0.resize((size_t) D * H * V);

    for (auto& x : in.q) x = nd(rng);
    for (int64_t t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            float* qp = in.q.data() + ((size_t) t * H + h) * D;
            double ss = 0.0;
            for (int r = 0; r < D; ++r) ss += (double) qp[r] * qp[r];
            const double inv = 1.0 / std::max(std::sqrt(ss), 1e-6);
            for (int r = 0; r < D; ++r) qp[r] = (float) (qp[r] * inv);
        }
    for (auto& x : in.k) x = nd(rng);
    for (int64_t s = 0; s < T * R; ++s)
        for (int h = 0; h < H; ++h) {
            float* kp = in.k.data() + ((size_t) s * H + h) * D;
            double ss = 0.0;
            for (int r = 0; r < D; ++r) ss += (double) kp[r] * kp[r];
            const double inv = 1.0 / std::max(std::sqrt(ss), 1e-6);
            for (int r = 0; r < D; ++r) kp[r] = (float) (kp[r] * inv);
        }
    for (auto& x : in.v) x = 0.5f * nd(rng);
    for (auto& x : in.g) x = -std::fabs(nd(rng)) * 0.1f;
    for (auto& x : in.beta) x = 1.0f / (1.0f + std::exp(-nd(rng)));
    for (auto& x : in.state0) x = 0.05f * nd(rng);
    return in;
}

void reference_fp64(const Inputs& in, std::vector<double>& out, std::vector<double>& st) {
    st.assign(in.state0.begin(), in.state0.end());
    out.assign((size_t) in.T * H * V, 0.0);
    const double scale = 1.0 / std::sqrt((double) D);
    for (int64_t t = 0; t < in.T; ++t) {
        for (int h = 0; h < H; ++h) {
            const double dec = std::exp((double) in.g[(size_t) t * H + h]);
            auto at = [&](int r, int col) -> double& { return st[((size_t) r * H + h) * V + col]; };
            for (int r = 0; r < D; ++r)
                for (int col = 0; col < V; ++col) at(r, col) *= dec;
            for (int u = 0; u < R; ++u) {
                const int64_t step = t * R + u;
                const float* kp = in.k.data() + ((size_t) step * H + h) * D;
                const float* vp = in.v.data() + ((size_t) step * H + h) * V;
                const double b = in.beta[(size_t) step * H + h];
                for (int col = 0; col < V; ++col) {
                    double kv = 0.0;
                    for (int r = 0; r < D; ++r) kv += at(r, col) * kp[r];
                    const double delta = ((double) vp[col] - kv) * b;
                    for (int r = 0; r < D; ++r) at(r, col) += (double) kp[r] * delta;
                }
            }
            const float* qp = in.q.data() + ((size_t) t * H + h) * D;
            for (int col = 0; col < V; ++col) {
                double o = 0.0;
                for (int r = 0; r < D; ++r) o += at(r, col) * qp[r];
                out[((size_t) t * H + h) * V + col] = o * scale;
            }
        }
    }
}

double nmax(const std::vector<float>& a, const std::vector<double>& ref, bool& finite) {
    double d = 0.0, m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double x = (double) a[i];
        if (!std::isfinite(x)) finite = false;
        d = std::max(d, std::fabs(x - ref[i]));
        m = std::max(m, std::fabs(ref[i]));
    }
    return m > 0.0 ? d / m : d;
}

struct Out {
    std::vector<float> out, st;
};

Out run_gpu(const Inputs& in, int form) {
    using namespace strata;
    parity::Device dev;
    const float* dq = dev.upload(in.q);
    const float* dk = dev.upload(in.k);
    const float* dv = dev.upload(in.v);
    const float* dg = dev.upload(in.g);
    const float* db = dev.upload(in.beta);
    float* dst = dev.upload(in.state0);
    const size_t no = (size_t) in.T * H * V;
    float* dout = dev.alloc<float>(no);
    if (form < 0) {
        kernels::nemochonk_gdp_scan(dst, dq, dk, dv, dg, db, dout, H, V, R, in.T, parity::stream());
    } else {
        prefill::gdp_chunk_run(core::Runtime::get().compute(), form, H, V, R, dst, dq, dk, dv, dg, db, dout, in.T);
    }
    parity::sync();
    Out o;
    o.out.resize(no);
    o.st.resize(in.state0.size());
    parity::copy_out(o.out.data(), dout, no);
    parity::copy_out(o.st.data(), dst, o.st.size());
    return o;
}

}  // namespace

int main() {
    sycl::queue& q = strata::core::Runtime::get().compute();
    const auto& forms = strata::prefill::gdp_chunk_forms(q, H, V, R);
    if (forms.empty()) {
        std::printf("gdp_chunk_parity: chunked GDP scan does not run on this GPU: skipped\n");
        return 77;
    }
    std::printf("gdp_chunk_parity: %d forms on %s\n", (int) forms.size(),
                q.get_device().get_info<sycl::info::device::name>().c_str());

    std::mt19937 rng(20261219);  // NOLINT(bugprone-random-generator-seed): reproducible inputs
    int fail = 0;
    for (const int64_t T : {1, 15, 16, 17, 64, 128}) {
        const Inputs in = make_inputs(T, rng);
        std::vector<double> ro, rs;
        reference_fp64(in, ro, rs);
        bool seq_ok = true;
        const Out seq = run_gpu(in, -1);
        const double seq_eo = nmax(seq.out, ro, seq_ok);
        const double seq_es = nmax(seq.st, rs, seq_ok);
        for (const int f : forms) {
            if (f != forms.front() && T != 17 && T != 64) continue;
            bool ok = true;
            const Out o = run_gpu(in, f);
            const double eo = nmax(o.out, ro, ok);
            const double es = nmax(o.st, rs, ok);
            const bool good = ok && seq_ok && eo <= std::max(kFloorOut, 3.0 * seq_eo) &&
                              es <= std::max(kFloorState, 3.0 * seq_es);
            std::printf("  form %d, T=%3lld: out %.2e, state %.2e (seq %.2e, %.2e)%s\n", f, (long long) T, eo, es,
                        seq_eo, seq_es, good ? "" : "  FAIL");
            if (!good) ++fail;
        }
    }

    // Timing comparison at 128, 512, 2048 tokens
    for (const int64_t T : {128, 512, 2048}) {
        const Inputs in = make_inputs(T, rng);
        strata::parity::Device dev;
        const float* dq = dev.upload(in.q);
        const float* dk = dev.upload(in.k);
        const float* dv = dev.upload(in.v);
        const float* dg = dev.upload(in.g);
        const float* db = dev.upload(in.beta);
        float* dst = dev.upload(in.state0);
        float* dout = dev.alloc<float>((size_t) T * H * V);
        auto bench = [&](auto&& fn) {
            double best = 1e30;
            for (int r = 0; r < 5; ++r) {
                q.copy(in.state0.data(), dst, in.state0.size()).wait();
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                q.wait();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 1 && us < best) best = us;
            }
            return best;
        };
        const double seq_us = bench([&] {
            strata::kernels::nemochonk_gdp_scan(dst, dq, dk, dv, dg, db, dout, H, V, R, T, strata::parity::stream());
        });
        std::printf("  bench T=%4lld: seq %7.1f us", (long long) T, seq_us);
        for (const int f : forms) {
            const double ch_us = bench([&] {
                strata::prefill::gdp_chunk_run(q, f, H, V, R, dst, dq, dk, dv, dg, db, dout, T);
            });
            std::printf(" | form%d %7.1f us (%.2fx)", f, ch_us, seq_us / ch_us);
        }
        std::printf("\n");
    }

    std::printf(fail ? "%d FAILED\n" : "all passed\n", fail);
    return fail ? 1 : 0;
}

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/deepseek41_parity.cpp - DeepSeek-V4.1-Flash's kernels (deepseek41.hpp) and the forms glm5.hpp's took for it,
// against host references in double: the roundings against tables of every value the small floats have.
#include "strata/kernels/deepseek41.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/qsa.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int L = kDeepseek41Width, RD = kDeepseek41Rope, HC = 4;

std::mt19937& rng() {
    static std::mt19937 r(4141);   // NOLINT(bugprone-random-generator-seed): fixed, so a failure repeats
    return r;
}
std::vector<float> randn(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng());
    return v;
}
int compare(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double worst = 0;
    long long bad = got.size() != want.size() ? 1 : 0;
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
        const double err = std::fabs((double) got[i] - want[i]) / std::max(1.0, std::fabs(want[i]));
        worst = std::max(worst, err);
        if (!(err <= tol)) ++bad;
    }
    std::printf("  %-44s worst %.2e  %s\n", what, worst, bad ? "*** FAIL ***" : "ok");
    return bad ? 1 : 0;
}
int check(const char* what, long long wrong) {
    std::printf("  %-44s %lld wrong  %s\n", what, wrong, wrong ? "*** FAIL ***" : "ok");
    return wrong ? 1 : 0;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> v(n);
    strata::parity::copy_out(v.data(), d, n);
    return v;
}
std::vector<int32_t> steps_of(const std::vector<int32_t>& pos) {
    std::vector<int32_t> s(pos.size() * kStepCount, 0);
    for (size_t t = 0; t < pos.size(); ++t) s[t * kStepCount + kStepPos] = pos[t];
    return s;
}

// the small floats' values from zero up, the even codes at the even indices
std::vector<double> e4m3_values() {
    std::vector<double> g;
    for (int m = 0; m < 8; ++m) g.push_back(m / 8.0 * std::ldexp(1.0, -6));
    for (int e = 1; e < 16; ++e)
        for (int m = 0; m < 8; ++m)
            if (e < 15 || m < 7) g.push_back((1.0 + m / 8.0) * std::ldexp(1.0, e - 7));
    g.resize(127);   // up to 448 and one more
    return g;
}
double nearest(const std::vector<double>& g, double v) {
    const double a = std::fabs(v);
    size_t best = 0;
    for (size_t i = 1; i < g.size(); ++i) {
        const double d = std::fabs(g[i] - a), b = std::fabs(g[best] - a);
        if (d < b || (d == b && i % 2 == 0)) best = i;
    }
    return std::copysign(g[best], v);
}
void round_ref(double* v, int64_t n, Deepseek41Round how) {
    static const std::vector<double> E4 = e4m3_values(), E2 = {0, .5, 1, 1.5, 2, 3, 4, 6};
    const int G = how == Deepseek41Round::Float4Scaled ? 16 : 32;
    for (int64_t at = 0; at < n; at += G) {
        double a = 0;
        for (int i = 0; i < G; ++i) a = std::max(a, std::fabs(v[at + i]));
        const bool f8 = how == Deepseek41Round::Float8;
        const double top = f8 ? 448.0 : 6.0;
        const double s = how == Deepseek41Round::Float4Scaled
                             ? nearest(E4, std::max(a, 6.0 / 512) / 6)
                             : std::exp2(std::ceil(std::log2(std::max(a, f8 ? 1e-4 : 7.1e-38) / top)));
        for (int i = 0; i < G; ++i) v[at + i] = nearest(f8 ? E4 : E2, std::clamp(v[at + i] / s, -top, top)) * s;
    }
}

int test_rounding() {
    int bad = 0;
    const int T = 4, PT = 3;
    const std::vector<int32_t> pos = {0, 7, -1, 16383};
    std::vector<float> f(RD / 2);
    for (int i = 0; i < RD / 2; ++i) f[(size_t) i] = (float) std::pow(1e4, -2.0 * i / RD);
    struct Case { const char* name; Deepseek41Round r; bool turn, inverse; int ratio; float scale; };
    for (const Case& c : {Case{"8-bit rounding", Deepseek41Round::Float8, false, false, 0, 1.0f},
                          Case{"8-bit rounding, small values", Deepseek41Round::Float8, false, false, 0, 1e-5f},
                          Case{"4-bit rounding, power-of-two scale", Deepseek41Round::Float4, false, false, 0, 3.0f},
                          Case{"4-bit rounding, E4M3 scale", Deepseek41Round::Float4Scaled, false, false, 0, 3.0f},
                          Case{"4-bit rounding, E4M3 scale, small values", Deepseek41Round::Float4Scaled, false, false, 0, 1e-3f},
                          Case{"rope", Deepseek41Round::None, true, false, 0, 1.0f},
                          Case{"rope, inverse", Deepseek41Round::None, true, true, 0, 1.0f},
                          Case{"rope, compressed rows", Deepseek41Round::None, true, false, 2, 1.0f}}) {
        std::vector<float> x = randn((size_t) T * PT * L, c.scale);
        if (c.r != Deepseek41Round::None)   // ties and zeros among them
            for (size_t i = 0; i < 64; ++i) x[i] = i < 32 ? 0.0f : (float) (i % 25) * 0.25f * (i % 2 ? 1.0f : -1.0f);
        std::vector<double> want(x.begin(), x.end());
        for (int t = 0; t < T; ++t) {
            const int p = pos[(size_t) t];
            if (p < 0 || (c.ratio > 0 && (p + 1) % c.ratio != 0)) continue;
            const double at = c.ratio > 0 ? ((p + 1) / c.ratio - 1) * c.ratio : p;
            for (int k = 0; k < PT; ++k) {
                double* r = want.data() + (size_t) (t * PT + k) * L;
                for (int i = 0; c.turn && i < RD / 2; ++i) {
                    const double a = (c.inverse ? -at : at) * (double) f[(size_t) i], re = r[L - RD + 2 * i], im = r[L - RD + 2 * i + 1];
                    r[L - RD + 2 * i] = re * std::cos(a) - im * std::sin(a);
                    r[L - RD + 2 * i + 1] = re * std::sin(a) + im * std::cos(a);
                }
                if (c.r != Deepseek41Round::None) round_ref(r, L, c.r);
            }
        }
        strata::parity::Device dev;
        float* d = dev.upload(x);
        deepseek41_rotate_round(d, dev.upload(steps_of(pos)), T, PT, L, c.turn ? dev.upload(f) : nullptr, c.inverse, c.ratio,
                                c.r, nullptr);
        // at 16383 the angle's float rounding is ~5e-4 of a turn's radian
        bad += compare(c.name, host(d, x.size()), want, c.turn ? 5e-3 : c.scale < 0.01f ? 1e-12 : 1e-6);
    }
    return bad;
}

int test_compress_store() {
    const int T = 5, RING = 8, P0 = 6;   // 6 .. 10: the ring wraps, 7 and 9 complete rows
    std::vector<float> kv = randn((size_t) T * L), gate = randn((size_t) T * L, 3.0f);
    std::vector<int32_t> pos(T);
    std::iota(pos.begin(), pos.end(), P0);
    strata::parity::Device dev;
    float *raw = dev.alloc<float>((size_t) RING * 2 * L), *lat = dev.alloc<float>((size_t) T * L);
    const int32_t* st = dev.upload(steps_of(pos));
    // the tokens split between two calls: a pair's first half from the call before
    const float *dk = dev.upload(kv), *dg = dev.upload(gate);
    deepseek41_compress(dk, dg, st, 3, raw, RING, lat, nullptr);
    deepseek41_compress(dk + 3 * L, dg + 3 * L, st + 3 * kStepCount, 2, raw, RING, lat + 3 * L, nullptr);
    std::vector<double> want(kv.begin(), kv.end());
    for (int t = 1; t < T; t += 2)
        for (int i = 0; i < L; ++i) {
            const size_t a = (size_t) (t - 1) * L + i, b = (size_t) t * L + i;
            const double w = 1.0 / (1.0 + std::exp((double) gate[b] - gate[a]));
            want[b] = kv[a] * w + kv[b] * (1 - w);
        }
    int bad = compare("compressor, pairs across windows", host(lat, (size_t) T * L), want, 1e-6);

    std::vector<uint16_t> zero((size_t) 8 * L, 0);
    uint16_t *ring = dev.upload(zero), *rows = dev.upload(zero);
    deepseek41_store(dk, st, T, L, 0, RING, ring, nullptr);
    deepseek41_store(dk, st, T, L, 2, RING, rows, nullptr);
    const auto hr = host(ring, zero.size()), hc = host(rows, zero.size());
    long long wrong = 0;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < L; ++i) {
            const uint16_t v = f16_from_f32(kv[(size_t) t * L + i]);
            wrong += hr[(size_t) (pos[(size_t) t] % RING) * L + i] != v;
            if (pos[(size_t) t] % 2 == 1) wrong += hc[(size_t) (pos[(size_t) t] / 2) * L + i] != v;
        }
    for (int i = 0; i < 3 * L; ++i) wrong += hc[(size_t) i] != 0;   // rows no token completed
    return bad + check("window ring and compressed rows", wrong);
}

int test_topk_attend() {
    const int T = 3, CAP = 512, WIN = 128, RING = 160, H = 64, ST = WIN + CAP;
    const std::vector<int32_t> pos = {4000, 4001, 4002};
    const int N = 2001;   // compressed rows at 4002, ratio 2
    std::vector<float> sc = randn((size_t) T * N);
    for (auto& v : sc) v = std::max(0.0f, std::round(v * 8) / 8);   // many ties, and zeros of them
    for (int i = 0; i < N; ++i) sc[(size_t) N + i] = -std::fabs(sc[(size_t) N + i]);   // a row with no positive score
    strata::parity::Device dev;
    int32_t *sel = dev.alloc<int32_t>(T * kStepCount), *att = dev.alloc<int32_t>(T * kStepCount),
            *ids = dev.alloc<int32_t>((size_t) T * CAP);
    deepseek41_steps(dev.upload(steps_of(pos)), T, 2, CAP, WIN, sel, att, nullptr);
    deepseek41_topk(dev.upload(sc), N, sel, T, ids, CAP, nullptr);
    const auto hid = host(ids, (size_t) T * CAP), hatt = host(att, (size_t) T * kStepCount);
    std::vector<int32_t> rid((size_t) T * CAP);
    long long wrong = 0;
    for (int t = 0; t < T; ++t) {
        const int n = (pos[(size_t) t] + 1) / 2;
        std::vector<int32_t> o((size_t) n);
        std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return sc[(size_t) t * N + a] > sc[(size_t) t * N + b]; });
        std::sort(o.begin(), o.begin() + CAP);
        for (int i = 0; i < CAP; ++i) {
            rid[(size_t) t * CAP + i] = o[(size_t) i];
            wrong += hid[(size_t) t * CAP + i] != o[(size_t) i];
        }
        wrong += hatt[(size_t) t * kStepCount + kStepWidth] != ST;
    }
    int bad = check("the 512 largest of 2000, ties", wrong);

    auto f16 = [](const std::vector<float>& v) {
        std::vector<uint16_t> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = f16_from_f32(v[i]);
        return o;
    };
    const std::vector<uint16_t> win = f16(randn((size_t) RING * L)), comp = f16(randn((size_t) N * L));
    const std::vector<float> q = randn((size_t) T * H * L, 0.5f), sink = randn(H);
    uint16_t* rows = dev.alloc<uint16_t>((size_t) T * ST * L);
    float* out = dev.alloc<float>((size_t) T * H * L);
    deepseek41_gather(dev.upload(win), RING, dev.upload(comp), ids, CAP, att, T, ST, rows, nullptr);
    const float scale = 1.0f / std::sqrt((float) L);
    glm5_mla_attn(dev.upload(q), rows, nullptr, ST, att, H, scale, T, out, nullptr, 0, ST, dev.upload(sink));
    std::vector<double> want((size_t) T * H * L, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<const uint16_t*> r;
        for (int j = 0; j < WIN; ++j) r.push_back(win.data() + (size_t) ((pos[(size_t) t] - WIN + 1 + j) % RING) * L);
        for (int j = 0; j < CAP; ++j) r.push_back(comp.data() + (size_t) rid[(size_t) t * CAP + j] * L);
        for (int h = 0; h < H; ++h) {
            std::vector<double> s(r.size());
            double sum = std::exp((double) sink[(size_t) h]);
            for (size_t j = 0; j < r.size(); ++j) {
                double d = 0;
                for (int i = 0; i < L; ++i) d += (double) q[((size_t) t * H + h) * L + i] * f32_from_f16(r[j][i]);
                sum += s[j] = std::exp(d * scale);
            }
            for (size_t j = 0; j < r.size(); ++j)
                for (int i = 0; i < L; ++i) want[((size_t) t * H + h) * L + i] += s[j] / sum * f32_from_f16(r[j][i]);
        }
    }
    return bad + compare("window + compressed rows, with the sink", host(out, want.size()), want, 2e-5);
}

int test_router() {
    const int E = 256, K = 6, T = 5;
    std::vector<float> lg = randn((size_t) T * E, 6.0f), bias = randn(E, 0.1f);
    lg[7] = 60.0f;   // past the softplus's exponential
    std::vector<double> want;
    std::vector<int32_t> rid;
    auto score = [](double v) { return std::sqrt(v > 30 ? v : std::log1p(std::exp(v))); };
    for (int t = 0; t < T; ++t) {
        std::vector<int> o(E);
        std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
            return score(lg[(size_t) t * E + a]) + bias[(size_t) a] > score(lg[(size_t) t * E + b]) + bias[(size_t) b];
        });
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += score(lg[(size_t) t * E + o[(size_t) i]]);
        for (int i = 0; i < K; ++i) {
            rid.push_back(o[(size_t) i]);
            want.push_back(score(lg[(size_t) t * E + o[(size_t) i]]) / sum * 1.5);
        }
    }
    strata::parity::Device dev;
    int32_t* ids = dev.alloc<int32_t>(rid.size());
    float* w = dev.alloc<float>(rid.size());
    glm5_router_sigmoid(dev.upload(lg), dev.upload(bias), T, E, K, true, 1.5f, ids, w, nullptr, false, true);
    const auto hid = host(ids, rid.size());
    long long wrong = 0;
    for (size_t i = 0; i < rid.size(); ++i) wrong += hid[i] != rid[i];
    return check("router ids, sqrt(softplus)", wrong) + compare("router weights", host(w, want.size()), want, 2e-6);
}

int test_streams() {
    const int64_t N = 5120, T = 2;
    const float eps = 1e-6f;
    int bad = 0;
    {   // the Engram write
        const std::vector<float> h = randn((size_t) (T * HC * N)), kv = randn((size_t) (T * (HC + 1) * N), 0.3f),
                                 w = randn((size_t) (HC * N));
        std::vector<double> want(h.begin(), h.end());
        for (int64_t ts = 0; ts < T * HC; ++ts) {
            const int64_t t = ts / HC, s = ts % HC;
            double hh = 0, kk = 0, d = 0;
            for (int64_t i = 0; i < N; ++i) {
                const double a = h[(size_t) (ts * N + i)], k = kv[(size_t) ((t * 5 + s) * N + i)];
                hh += a * a;
                kk += k * k;
                d += a * w[(size_t) (s * N + i)] * k;
            }
            d /= std::sqrt(hh / (double) N + eps) * std::sqrt(kk / (double) N + eps) * std::sqrt((double) N);
            const double g = 1 / (1 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(d), 1e-6)), d)));
            for (int64_t i = 0; i < N; ++i) want[(size_t) (ts * N + i)] += g * kv[(size_t) ((t * 5 + 4) * N + i)];
        }
        strata::parity::Device dev;
        float* dh = dev.upload(h);
        deepseek41_engram_gate(dh, dev.upload(kv), dev.upload(w), eps, N, T, nullptr);
        bad += compare("Engram gate", host(dh, h.size()), want, 1e-5);
    }
    {   // the mHC read with the weights of the sublayer before, and the head's
        const std::vector<float> x = randn((size_t) (T * HC * N)), mix = randn((size_t) T * 24, 30.0f), base = randn(24, 0.5f);
        strata::parity::Device dev;
        const float *dx = dev.upload(x), *dm = dev.upload(mix), *db = dev.upload(base),
                    *ds = dev.upload(std::vector<float>{0.7f, 1.3f, 2.1f});
        float *before = dev.alloc<float>((size_t) T * HC), *next = dev.alloc<float>((size_t) T * HC),
              *y = dev.alloc<float>((size_t) (T * N)), *post = dev.alloc<float>((size_t) T * HC),
              *comb = dev.alloc<float>((size_t) T * HC * HC), *post1 = dev.alloc<float>((size_t) T * HC),
              *comb1 = dev.alloc<float>((size_t) T * HC * HC);
        deepseek41_pre_init(before, T, nullptr);
        glm5_hc_pre(dx, dm, ds, db, eps, 1e-6f, 20, y, post1, comb1, N, T, nullptr, 4, 1.0f, before, next);
        std::vector<double> first;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < N; ++i) first.push_back(x[(size_t) (t * HC * N + i)]);
        bad += compare("mHC read with the weights before", host(y, first.size()), first, 1e-7);
        deepseek41_hc_read(dx, next, y, N, T, nullptr);
        const auto mine = host(y, first.size());
        glm5_hc_pre(dx, dm, ds, db, eps, 1e-6f, 20, y, post, comb, N, T, nullptr);
        const auto own = host(y, first.size());
        bad += compare("mHC weights handed on", mine, std::vector<double>(own.begin(), own.end()), 1e-6);
        const auto c0 = host(comb, (size_t) T * 16), c1 = host(comb1, (size_t) T * 16);
        bad += check("mHC mixes unchanged", c0 != c1);
    }
    return bad;
}

}  // namespace

int main() {
    std::printf("deepseek41_parity: DeepSeek-V4.1-Flash's kernels against host references\n");
    const int bad = test_rounding() + test_compress_store() + test_topk_attend() + test_router() + test_streams();
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

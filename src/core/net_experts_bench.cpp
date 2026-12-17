// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// icarus-net-bench: the network expert link between two machines, with synthetic experts (no model).
//
//   icarus-net-bench server   [--port 5555] [--bind ADDR] [geometry] [--workers N]
//   icarus-net-bench client HOST [--port 5555] [geometry] [--windows 200] [--tokens 1] [--k 4] [--tail 48] [--fp16]
//   icarus-net-bench loopback [same as client]            both ends in one process on 127.0.0.1
//   icarus-net-bench compare HOST:PORT HOST:PORT --n-embd N --layers L --experts E [--windows 20] [--tokens 4] [--k 8]
//                                                             the same requests to two workers serving one model (a CPU
//                                                             worker and one with --gpu-experts): their rows side by side
//
// geometry (the same on both ends): --layers 48 --experts 512 --held 256 --blobs 64 --gu-type 2 --down-type 2
//   --held: the experts of each layer (the first ones) the worker holds.  --blobs: distinct synthetic experts, shared
//   out over the (layer, expert) pairs: more of them keep the worker's reads out of its caches (a Q4_0 expert is 2.8 MB).
//   Types are ggml's numbers (2 = Q4_0, 8 = Q8_0, 21 = IQ3_S ...).
//
// The client plays a decode window: for each of the last --tail layers one request of --tokens tokens, each wanting
// --k of the worker's experts, sent and waited for in turn (the host's own work is not simulated, so the window time
// is the link plus the worker).  It prints the time of a window and of a layer's round trip, p50 / p99 / max, the
// worker's own compute time, the bytes, and the tokens a second the link would allow with the host at no cost.
#include "net_synth.hpp"

#include "strata/core/net_experts.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace net = strata::core::net;
namespace cpu = strata::kernels::cpu;

namespace {

struct Options {
    std::string mode, host, bind, other;
    int port = 5555;
    int n_embd = 0;   // compare: the model's (0: the synthetic experts')
    int layers = 48, experts = 512, held = 256, blobs = 64;
    int gu_type = GGML_TYPE_Q4_0, down_type = GGML_TYPE_Q4_0;
    int workers = 0;
    int windows = 200, tokens = 1, k = 4, tail = 48;
    bool fp16 = false;
};

bool parse(int argc, char** argv, Options& o) {
    if (argc < 2) return false;
    o.mode = argv[1];
    int i = 2;
    if (o.mode == "client") {
        if (argc < 3) return false;
        o.host = argv[i++];
    }
    if (o.mode == "compare") {
        if (argc < 4) return false;
        o.host = argv[i++];
        o.other = argv[i++];
    }
    for (; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](int& dst) { if (i + 1 >= argc) return false; dst = std::atoi(argv[++i]); return true; };
        if (a == "--port") { if (!val(o.port)) return false; }
        else if (a == "--bind") { if (i + 1 >= argc) return false; o.bind = argv[++i]; }
        else if (a == "--layers") { if (!val(o.layers)) return false; }
        else if (a == "--experts") { if (!val(o.experts)) return false; }
        else if (a == "--held") { if (!val(o.held)) return false; }
        else if (a == "--blobs") { if (!val(o.blobs)) return false; }
        else if (a == "--gu-type") { if (!val(o.gu_type)) return false; }
        else if (a == "--down-type") { if (!val(o.down_type)) return false; }
        else if (a == "--workers") { if (!val(o.workers)) return false; }
        else if (a == "--windows") { if (!val(o.windows)) return false; }
        else if (a == "--tokens") { if (!val(o.tokens)) return false; }
        else if (a == "--k") { if (!val(o.k)) return false; }
        else if (a == "--tail") { if (!val(o.tail)) return false; }
        else if (a == "--n-embd") { if (!val(o.n_embd)) return false; }
        else if (a == "--fp16") o.fp16 = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return false; }
    }
    return o.mode == "server" || o.mode == "client" || o.mode == "loopback" || o.mode == "compare";
}

void usage() {
    std::fprintf(stderr,
                 "usage: icarus-net-bench server [--port P] [--bind ADDR] [geometry] [--workers N]\n"
                 "       icarus-net-bench client HOST [--port P] [geometry] [--windows W] [--tokens T] [--k K] "
                 "[--tail N] [--fp16]\n"
                 "       icarus-net-bench loopback [same as client]\n"
                 "       icarus-net-bench compare HOST:PORT HOST:PORT --n-embd N --layers L --experts E [--windows W] "
                 "[--tokens T] [--k K]\n"
                 "geometry: --layers 48 --experts 512 --held 256 --blobs 64 --gu-type 2 --down-type 2\n");
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t) (p * (double) v.size()))];
}

struct Synth {
    cpu::NativeFmt fmt;
    std::vector<std::vector<uint8_t>> blobs;
    int experts = 0, held = 0;
    const uint8_t* blob(int64_t l, int64_t e) const {
        if (e >= held) return nullptr;
        return blobs[(size_t) ((l * experts + e) % (int64_t) blobs.size())].data();
    }
};

bool make_synth(const Options& o, Synth& s) {
    std::string err;
    if (!cpu::native_fmt(o.gu_type, o.down_type, cpu::H, cpu::FF, s.fmt, err)) {
        std::fprintf(stderr, "types %d/%d: %s\n", o.gu_type, o.down_type, err.c_str());
        return false;
    }
    s.experts = o.experts;
    s.held = o.held;
    s.blobs.resize((size_t) std::max(1, o.blobs));
    for (size_t i = 0; i < s.blobs.size(); ++i) net::test::synth_native_blob(s.fmt, (long long) i, s.blobs[i]);
    std::printf("synthetic experts: %zu blobs of %zu bytes (%.0f MiB)\n", s.blobs.size(), s.fmt.bytes,
                (double) s.blobs.size() * (double) s.fmt.bytes / 1048576.0);
    return true;
}

int run_server(const Options& o, Synth& s, std::atomic<bool>& stop, uint16_t* port_out, std::atomic<bool>* ready) {
    cpu::ExpertPool pool(o.workers, true);
    net::WorkerConfig cfg;
    cfg.n_layers = o.layers;
    cfg.n_expert = o.experts;
    cfg.fmt.assign((size_t) o.layers, s.fmt);
    cfg.blob = [&s](int64_t l, int64_t e) { return s.blob(l, e); };
    net::Worker worker(cfg, pool);
    std::string err;
    if (!worker.listen(o.bind, (uint16_t) o.port, err)) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
    std::printf("worker listening on port %u (%d pool threads: %s); holds experts 0..%d of each of %d layers\n",
                (unsigned) worker.port(), pool.size(), pool.placement_line().c_str(), o.held - 1, o.layers);
    std::fflush(stdout);
    if (port_out) *port_out = worker.port();
    if (ready) *ready = true;
    worker.serve(stop);
    std::printf("worker served %llu requests\n", (unsigned long long) worker.requests());
    return 0;
}

int run_client(const Options& o, const std::string& host, uint16_t port) {
    std::string err;
    net::Client client;
    const int64_t H = o.n_embd > 0 ? o.n_embd : cpu::H;
    if (!client.connect(host, port, (uint32_t) H, (uint32_t) o.layers, (uint32_t) o.experts, err)) {
        std::fprintf(stderr, "connect: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint16_t> held;
    for (int e = 0; e < o.experts; ++e) if (client.holds(o.layers - 1, e)) held.push_back((uint16_t) e);
    if (held.empty() && o.tail >= 1 && o.tail <= o.layers) {
        std::vector<std::pair<int32_t, int32_t>> want;
        for (int l = o.layers - o.tail; l < o.layers; ++l)
            for (int e = 0; e < o.experts; ++e) want.emplace_back(l, e);
        if (!client.hold(want, err)) {
            std::fprintf(stderr, "hold: %s\n", err.c_str());
            return 1;
        }
        for (int e = 0; e < o.experts; ++e) if (client.holds(o.layers - 1, e)) held.push_back((uint16_t) e);
    }
    if ((int) held.size() < o.k || o.tokens < 1 || o.tokens > (int) net::kMaxTokens || o.tail < 1 || o.tail > o.layers) {
        std::fprintf(stderr, "the worker holds %zu experts of a layer; need at least --k %d (tokens 1..%u, tail 1..%d)\n",
                     held.size(), o.k, (unsigned) net::kMaxTokens, o.layers);
        return 1;
    }
    std::printf("connected: worker has %u threads, holds %zu experts per layer; %d windows x %d layers, %d tokens, "
                "%d experts each, %s rows\n",
                client.info().threads, held.size(), o.windows, o.tail, o.tokens, o.k, o.fp16 ? "FP16" : "FP32");

    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x((size_t) o.tokens * H), partial((size_t) o.tokens * H);
    for (float& v : x) v = dist(rng);
    const net::Elem el = o.fp16 ? net::Elem::F16 : net::Elem::F32;
    std::vector<double> window_ms, layer_ms;
    for (int w = -10; w < o.windows; ++w) {   // 10 warm-up windows
        const auto w0 = std::chrono::steady_clock::now();
        for (int l = o.layers - o.tail; l < o.layers; ++l) {
            std::vector<net::Entry> entries;
            for (int t = 0; t < o.tokens; ++t) {
                // k distinct held experts for the token
                std::vector<uint16_t> pick = held;
                for (int j = 0; j < o.k; ++j) {
                    std::swap(pick[(size_t) j], pick[(size_t) j + rng() % (pick.size() - (size_t) j)]);
                    entries.push_back({(uint16_t) t, pick[(size_t) j], 1.0f / (float) o.k});
                }
            }
            const auto l0 = std::chrono::steady_clock::now();
            if (!client.begin(l, x.data(), o.tokens, entries.data(), (int64_t) entries.size(), el, el, err) ||
                !client.finish(partial.data(), err)) {
                std::fprintf(stderr, "window %d layer %d: %s\n", w, l, err.c_str());
                return 1;
            }
            if (w >= 0) layer_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count());
        }
        if (w >= 0) window_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count());
    }
    const double reqs = (double) client.requests() - 10.0 * o.tail;
    std::printf("window (%d layers): p50 %.2f ms  p99 %.2f  max %.2f   -> %.1f tok/s at the p50 with the host free\n",
                o.tail, pct(window_ms, 0.5), pct(window_ms, 0.99), pct(window_ms, 1.0),
                1000.0 * o.tokens / pct(window_ms, 0.5));
    std::printf("layer round trip: p50 %.3f ms  p99 %.3f  max %.3f   worker compute %.3f ms mean\n",
                pct(layer_ms, 0.5), pct(layer_ms, 0.99), pct(layer_ms, 1.0),
                client.worker_ms() / (double) client.requests());
    std::printf("per request: %.0f B sent, %.0f B received (%.0f requests counted incl. warm-up)\n",
                (double) client.bytes_sent() / (double) client.requests(),
                (double) client.bytes_received() / (double) client.requests(), reqs);
    return 0;
}

bool split_addr(const std::string& a, std::string& host, uint16_t& port) {
    const size_t c = a.rfind(':');
    if (c == std::string::npos || c == 0) return false;
    host = a.substr(0, c);
    port = (uint16_t) std::atoi(a.c_str() + c + 1);
    return port != 0;
}

/// The same requests (every layer, --windows times, 1..--tokens tokens, --k distinct experts a token both hold) to
/// two workers of one model, unweighted rows back from each, compared row by row: the share equal bit for bit, and the
/// relative difference |a - b| / |b| of the others (b: the first worker's, the reference).  Rows a worker computes
/// with the same arithmetic are equal; a GPU's differ by its rounding; a wrong row (a mapping or buffer error)
/// differs by about 1 or more.
int run_compare(const Options& o) {
    std::string err;
    std::string ha, hb;
    uint16_t pa = 0, pb = 0;
    if (!split_addr(o.host, ha, pa) || !split_addr(o.other, hb, pb)) { usage(); return 2; }
    const int64_t H = o.n_embd > 0 ? o.n_embd : cpu::H;
    net::Client a, b;
    if (!a.connect(ha, pa, (uint32_t) H, (uint32_t) o.layers, (uint32_t) o.experts, err) ||
        !b.connect(hb, pb, (uint32_t) H, (uint32_t) o.layers, (uint32_t) o.experts, err)) {
        std::fprintf(stderr, "connect: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(23);
    std::normal_distribution<float> dist(0.0f, 1.0f);   // a normed row: unit RMS
    std::vector<float> x, ra, rb;
    std::vector<double> rel;
    int64_t rows = 0, equal = 0, zero = 0;
    double worst = 0;
    int worst_l = -1, worst_e = -1, worst_t = 0;
    for (int w = 0; w < o.windows; ++w)
        for (int l = 0; l < o.layers; ++l) {
            std::vector<uint16_t> both;
            for (int e = 0; e < o.experts; ++e) if (a.holds(l, e) && b.holds(l, e)) both.push_back((uint16_t) e);
            if ((int) both.size() < o.k) continue;
            const int T = 1 + (int) (rng() % (uint32_t) std::max(1, o.tokens));
            x.resize((size_t) (T * H));
            for (float& v : x) v = dist(rng);
            std::vector<net::Entry> entries;
            for (int t = 0; t < T; ++t) {
                std::vector<uint16_t> pick = both;
                for (int j = 0; j < o.k; ++j) {
                    std::swap(pick[(size_t) j], pick[(size_t) j + rng() % (pick.size() - (size_t) j)]);
                    entries.push_back({(uint16_t) t, pick[(size_t) j], 1.0f / (float) o.k});
                }
            }
            const int64_t n = (int64_t) entries.size();
            ra.assign((size_t) (n * H), 0.0f);
            rb.assign((size_t) (n * H), 0.0f);
            if (!a.begin(l, x.data(), T, entries.data(), n, net::Elem::F32, net::Elem::F32, err, net::Reply::Rows) ||
                !b.begin(l, x.data(), T, entries.data(), n, net::Elem::F32, net::Elem::F32, err, net::Reply::Rows) ||
                !a.finish(ra.data(), err) || !b.finish(rb.data(), err)) {
                std::fprintf(stderr, "window %d layer %d: %s\n", w, l, err.c_str());
                return 1;
            }
            for (int64_t i = 0; i < n; ++i) {
                const float* p = ra.data() + i * H;
                const float* q = rb.data() + i * H;
                double d2 = 0, r2 = 0;
                for (int64_t h = 0; h < H; ++h) {
                    d2 += ((double) q[h] - p[h]) * ((double) q[h] - p[h]);
                    r2 += (double) p[h] * p[h];
                }
                ++rows;
                if (r2 == 0) ++zero;
                if (d2 == 0) { ++equal; continue; }
                const double r = r2 > 0 ? std::sqrt(d2 / r2) : 1e9;
                rel.push_back(r);
                if (r > worst) { worst = r; worst_l = l; worst_e = entries[(size_t) i].expert; worst_t = T; }
            }
        }
    std::printf("%lld rows compared: %lld equal bit for bit, %lld differ, %lld zero in the reference\n",
                (long long) rows, (long long) equal, (long long) rel.size(), (long long) zero);
    if (!rel.empty())
        std::printf("relative difference of the rows that differ: p50 %.2e  p99 %.2e  max %.2e "
                    "(layer %d, expert %d, %d tokens)\n",
                    pct(rel, 0.5), pct(rel, 0.99), worst, worst_l, worst_e, worst_t);
    if (a.requests() > 0 && b.requests() > 0)
        std::printf("worker compute mean: A %.3f ms, B %.3f ms (%llu requests)\n",
                    a.worker_ms() / (double) a.requests(), b.worker_ms() / (double) b.requests(),
                    (unsigned long long) a.requests());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) { usage(); return 2; }
    if (o.mode == "compare") return run_compare(o);
    Synth s;
    if (o.mode != "client" && !make_synth(o, s)) return 1;
    std::atomic<bool> stop{false};
    if (o.mode == "server") return run_server(o, s, stop, nullptr, nullptr);
    if (o.mode == "client") return run_client(o, o.host, (uint16_t) o.port);
    // loopback
    Options so = o;
    so.port = 0;
    so.bind = "127.0.0.1";
    uint16_t port = 0;
    std::atomic<bool> ready{false};
    std::thread t([&] { run_server(so, s, stop, &port, &ready); });
    while (!ready) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const int rc = run_client(o, "127.0.0.1", port);
    stop = true;
    t.join();
    return rc;
}

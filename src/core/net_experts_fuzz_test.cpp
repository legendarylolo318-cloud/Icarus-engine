// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The network expert link's worker against malformed frames (CPU only, synthetic experts, loopback):
//
//   net_experts_fuzz_test [rounds]
//
// A real client's byte stream to a worker is recorded through a relay (its Hello, then requests of 1 and 5 tokens),
// cut into frames by their 16-byte headers (the payload's length is the header's last word), and sent again to the
// worker many times over, each time changed: cut short, a header or payload byte or word set to an edge value
// (0, 1, 0xff.., a large count), random bytes, a frame dropped or repeated.  The worker must answer each connection
// with a reply, an error or a close, never crash or hang, and serve a correct client afterwards.  A build with
// -DSTRATA_SANITIZE=address,undefined turns an out-of-bounds read or write in its parsing into a failure.
#include "net_synth.hpp"

#include "strata/core/net_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/tcp.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace net = strata::core::net;
namespace cpu = strata::kernels::cpu;
using strata::platform::TcpSocket;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr int kLayers = 2, kExperts = 8, kBlobs = 4;
constexpr size_t kHeaderBytes = 16;   // magic, version, type, window, payload bytes (the last word)

// The bytes a client sends on one connection, recorded by a relay between it and the worker.
struct Relay {
    TcpSocket listener;
    uint16_t port = 0;
    std::vector<uint8_t> sent;   // client -> worker
    std::thread thread;
    std::atomic<bool> done{false};

    bool start(uint16_t worker_port, std::string& err) {
        if (!strata::platform::tcp_listen("127.0.0.1", 0, listener, port, err)) return false;
        thread = std::thread([this, worker_port] {
            std::string e;
            TcpSocket c, w;
            if (!strata::platform::tcp_accept(listener, c, e) ||
                !strata::platform::tcp_connect("127.0.0.1", worker_port, w, e)) {
                done = true;
                return;
            }
            // one byte at a time is too slow; frames are read whole: header, then its payload
            auto pump = [&](TcpSocket& from, TcpSocket& to, std::vector<uint8_t>* keep) -> bool {
                uint8_t h[kHeaderBytes];
                if (!from.recv_all(h, sizeof h, e)) return false;
                uint32_t n = 0;
                std::memcpy(&n, h + 12, 4);
                std::vector<uint8_t> p(n);
                if (n > 0 && !from.recv_all(p.data(), n, e)) return false;
                if (keep != nullptr) {
                    keep->insert(keep->end(), h, h + sizeof h);
                    keep->insert(keep->end(), p.begin(), p.end());
                }
                return to.send_all(h, sizeof h, e) && (n == 0 || to.send_all(p.data(), n, e));
            };
            // the link is request-reply: each client frame has one worker frame back
            while (pump(c, w, &sent) && pump(w, c, nullptr)) {}
            done = true;
        });
        return true;
    }
    void join() { if (thread.joinable()) thread.join(); }
};

// [offset, length) of each frame in a recorded stream
std::vector<std::pair<size_t, size_t>> frames_of(const std::vector<uint8_t>& s) {
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t o = 0; o + kHeaderBytes <= s.size();) {
        uint32_t n = 0;
        std::memcpy(&n, s.data() + o + 12, 4);
        if (o + kHeaderBytes + n > s.size()) break;
        out.emplace_back(o, kHeaderBytes + n);
        o += kHeaderBytes + n;
    }
    return out;
}

// Sends `bytes` to the worker and reads what comes back until it closes or goes quiet; false: it did neither within
// the deadline (a hang)
bool feed(uint16_t port, const std::vector<uint8_t>& bytes) {
    TcpSocket s;
    std::string err;
    if (!strata::platform::tcp_connect("127.0.0.1", port, s, err, 2000)) return false;
    s.set_timeout(2000);
    (void) s.send_all(bytes.data(), bytes.size(), err);   // the worker may close before it has read them all
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    uint8_t buf[4096];
    while (std::chrono::steady_clock::now() < end) {
        if (!s.wait_readable(100)) return true;   // quiet: it waits for more, as it should for a cut frame
        const long long got = TcpSocket::try_recv(s.fd(), buf, sizeof buf);
        if (got == 0 || got == -2) return true;   // closed
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    _putenv_s("XESTRATA_NET_TIMEOUT_MS", "400");
    _putenv_s("XESTRATA_NET_INSECURE", "1");
#else
    setenv("XESTRATA_NET_TIMEOUT_MS", "400", 1);
    setenv("XESTRATA_NET_INSECURE", "1", 1);
#endif
    const int rounds = argc > 1 ? std::max(1, std::atoi(argv[1])) : 600;
    std::string err;
    cpu::NativeFmt f;
    if (!cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::printf("net_experts_fuzz_test: skipped (%s)\n", err.c_str());
        return 77;
    }
    std::vector<std::vector<uint8_t>> blobs(kBlobs);
    for (int i = 0; i < kBlobs; ++i) net::test::synth_native_blob(f, i, blobs[(size_t) i]);
    auto blob_of = [&](int64_t l, int64_t e) -> const uint8_t* {
        return blobs[(size_t) ((l * kExperts + e) % kBlobs)].data();
    };
    cpu::ExpertPool pool(2, false);
    net::WorkerConfig cfg;
    cfg.n_layers = kLayers;
    cfg.n_expert = kExperts;
    cfg.fmt.assign((size_t) kLayers, f);
    cfg.blob = blob_of;
    net::Worker worker(cfg, pool);
    if (!worker.listen("127.0.0.1", 0, err)) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
    std::atomic<bool> stop{false};
    std::thread server([&] { worker.serve(stop); });

    // a good client's requests, as the reference answer and as the recorded stream
    std::vector<float> x((size_t) 5 * cpu::H);
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : x) v = dist(rng);
    const std::vector<net::Entry> es = {{0, 1, 0.5f}, {1, 3, 1.0f}, {2, 7, 0.25f}, {3, 0, 1.0f}, {4, 5, 0.75f}};
    auto ask = [&](uint16_t port, std::vector<float>& out) {
        net::Client c;
        std::string e;
        out.assign(x.size(), 0.0f);
        return c.connect("127.0.0.1", port, (uint32_t) cpu::H, kLayers, kExperts, e) &&
               c.begin(0, x.data(), 1, es.data(), 1, net::Elem::F32, net::Elem::F32, e) && c.finish(out.data(), e) &&
               c.begin(1, x.data(), 5, es.data(), (int64_t) es.size(), net::Elem::F16, net::Elem::F32, e) &&
               c.finish(out.data(), e);
    };
    std::vector<float> ref, got;
    check(ask(worker.port(), ref), "the reference requests");
    Relay relay;
    check(relay.start(worker.port(), err), "the relay");
    check(ask(relay.port, got), "the requests through the relay");
    relay.join();
    check(got == ref, "the relay changes nothing");
    const std::vector<uint8_t> base = relay.sent;
    const auto frames = frames_of(base);
    check(frames.size() >= 3, "the recorded stream has its Hello and two requests");
    if (failures != 0 || frames.empty()) { stop = true; server.join(); return 1; }

    const uint32_t edges[] = {0u, 1u, 2u, 0xffu, 0xffffu, 0x7fffffffu, 0xffffffffu, 64u << 20, (64u << 20) + 1, 4096u};
    int hangs = 0;
    for (int r = 0; r < rounds; ++r) {
        std::vector<uint8_t> m = base;
        const auto [fo, fl] = frames[(size_t) rng() % frames.size()];
        switch (rng() % 7) {
        case 0:   // cut short anywhere
            m.resize((size_t) rng() % m.size());
            break;
        case 1: {   // a word of one frame set to an edge value (the header's fields and the payload's counts)
            const size_t at = fo + ((size_t) rng() % (fl >= 4 ? fl - 3 : 1));
            const uint32_t v = edges[(size_t) rng() % (sizeof edges / sizeof edges[0])];
            if (at + 4 <= m.size()) std::memcpy(m.data() + at, &v, 4);
            break;
        }
        case 2: {   // a 16-bit field (version, type, an entry's token or expert)
            const size_t at = fo + ((size_t) rng() % (fl >= 2 ? fl - 1 : 1));
            const uint16_t v = (uint16_t) edges[(size_t) rng() % (sizeof edges / sizeof edges[0])];
            if (at + 2 <= m.size()) std::memcpy(m.data() + at, &v, 2);
            break;
        }
        case 3:   // random bytes in one frame
            for (int k = 0, n = 1 + (int) (rng() % 8); k < n; ++k) m[fo + (size_t) rng() % fl] = (uint8_t) rng();
            break;
        case 4:   // a frame dropped
            m.erase(m.begin() + (std::ptrdiff_t) fo, m.begin() + (std::ptrdiff_t) (fo + fl));
            break;
        case 5:   // a frame repeated
            m.insert(m.begin() + (std::ptrdiff_t) (fo + fl), base.begin() + (std::ptrdiff_t) fo,
                     base.begin() + (std::ptrdiff_t) (fo + fl));
            break;
        default: {   // the payload length claims more or less than follows
            uint32_t n = 0;
            std::memcpy(&n, m.data() + fo + 12, 4);
            n = rng() % 2 ? n + 1 + (uint32_t) (rng() % 64) : (n > 0 ? n - 1 - (uint32_t) (rng() % std::max<uint32_t>(n, 1)) % n : 0);
            std::memcpy(m.data() + fo + 12, &n, 4);
            break;
        }
        }
        if (!feed(worker.port(), m)) ++hangs;
    }
    check(hangs == 0, "the worker answers or closes every malformed stream");
    if (hangs != 0) std::fprintf(stderr, "%d of %d streams hung\n", hangs, rounds);
    std::vector<float> after;
    check(ask(worker.port(), after) && after == ref, "the worker still answers a correct client, bit for bit");
    stop = true;
    server.join();
    if (failures == 0) std::printf("net_experts_fuzz_test: %d malformed streams, ok\n", rounds);
    return failures == 0 ? 0 : 1;
}

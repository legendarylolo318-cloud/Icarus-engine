// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The network expert link on the loopback (CPU only, synthetic experts): a worker and a client in one process.
//
//   net_experts_test
//
// The worker's reply for a layer is checked against the same experts run directly on a pool here (the rows of each
// entry, weighted and added in the entries' order, with the link's own accumulate_rows): bit for bit with FP32 rows on
// the wire, and within FP16's rounding with FP16.  Also: the held set the worker announces, a request for an expert it
// does not hold, a model of another shape, and a reply for the wrong window.
#include "net_synth.hpp"

#include "strata/core/net_experts.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace net = strata::core::net;
namespace cpu = strata::kernels::cpu;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

constexpr int kLayers = 3, kExperts = 16, kBlobs = 6;

}  // namespace

int main() {
#if defined(_WIN32)
    _putenv_s("XESTRATA_NET_TIMEOUT_MS", "400");
#else
    setenv("XESTRATA_NET_TIMEOUT_MS", "400", 1);
#endif
    std::string err;
    cpu::NativeFmt f;
    // Q4_0 gate/up and down: a type every ggml-cpu build has a dot product for
    if (!cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, cpu::H, cpu::FF, f, err)) {
        std::printf("net_experts_test: skipped (%s)\n", err.c_str());
        return 77;
    }
    std::vector<std::vector<uint8_t>> blobs(kBlobs);
    for (int i = 0; i < kBlobs; ++i) net::test::synth_native_blob(f, i, blobs[(size_t) i]);
    // the worker holds the even experts of every layer; blob (l, e) is one of kBlobs by index
    auto blob_of = [&](int64_t l, int64_t e) -> const uint8_t* {
        if (e % 2 != 0) return nullptr;
        return blobs[(size_t) ((l * kExperts + e) % kBlobs)].data();
    };

    cpu::ExpertPool pool(3, false);
    net::WorkerConfig cfg;
    cfg.n_layers = kLayers;
    cfg.n_expert = kExperts;
    cfg.fmt.assign((size_t) kLayers, f);
    cfg.blob = blob_of;
    net::Worker worker(cfg, pool);
    if (!worker.listen("127.0.0.1", 0, err)) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
    std::atomic<bool> stop{false};
    std::thread server([&] { worker.serve(stop); });

    net::Client client;
    check(client.connect("127.0.0.1", worker.port(), (uint32_t) cpu::H, (uint32_t) kLayers + 1, kExperts, err) == false,
          "a model of another shape is refused");
    check(err.find("differs") != std::string::npos || err.find("not this worker") != std::string::npos,
          "the refusal says why");
    check(client.connect("127.0.0.1", worker.port(), (uint32_t) cpu::H, kLayers, kExperts, err), "connect");
    if (!client.connected()) { stop = true; server.join(); return 1; }
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) check(client.holds(l, e) == (e % 2 == 0), "the held set");

    // requests of 1, 4 and 11 tokens (more than MAXT to one expert in the last: a job is cut at MAXT)
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int compared = 0;
    for (int n_tok : {1, 4, 11}) {
        const int layer = n_tok % kLayers;
        std::vector<float> x((size_t) n_tok * cpu::H);
        for (float& v : x) v = dist(rng);
        std::vector<net::Entry> entries;
        for (int t = 0; t < n_tok; ++t) {
            // each token wants a few held experts; the same expert for several tokens, and one token twice
            for (int j = 0; j < 3; ++j)
                entries.push_back({(uint16_t) t, (uint16_t) (2 * ((t + 3 * j) % (kExperts / 2))), dist(rng)});
        }
        entries.push_back({0, 4, 0.25f});
        if (n_tok == 11) for (int t = 0; t < n_tok; ++t) entries.push_back({(uint16_t) t, 6, 0.5f});   // 11 to expert 6

        // the reference: the same experts on a pool here, one entry's row each, added in the entries' order
        std::vector<cpu::NativeAct> act((size_t) n_tok);
        for (int t = 0; t < n_tok; ++t) cpu::native_quant_act(f, x.data() + (size_t) t * cpu::H, act[(size_t) t].bytes);
        std::vector<float> rows(entries.size() * cpu::H), ref((size_t) n_tok * cpu::H, 0.0f);
        for (size_t i = 0; i < entries.size(); ++i) {
            cpu::ExpertJobMulti job;
            job.blob = blob_of(layer, entries[i].expert);
            job.nt = 1;
            job.nact[0] = act[entries[i].tok].bytes;
            job.out[0] = rows.data() + i * (size_t) cpu::H;
            pool.run_split_multi_native(f, &job, 1);
        }
        for (size_t i = 0; i < entries.size(); ++i)
            net::accumulate_rows(ref.data() + (size_t) entries[i].tok * cpu::H, rows.data() + i * (size_t) cpu::H,
                                 entries[i].weight, cpu::H);

        {   // the per-entry reply: each entry's row is the local pool's, bit for bit (the CPU pool's own output)
            std::vector<float> got(entries.size() * cpu::H, -7.0f);
            if (!client.begin(layer, x.data(), n_tok, entries.data(), (int64_t) entries.size(), net::Elem::F32,
                              net::Elem::F32, err, net::Reply::Rows) ||
                !client.finish(got.data(), err)) {
                std::fprintf(stderr, "rows request failed: %s\n", err.c_str());
                ++failures;
            } else {
                check(std::memcmp(got.data(), rows.data(), got.size() * sizeof(float)) == 0,
                      "per-entry rows: bit for bit the local pool's");
                ++compared;
            }
        }
        for (net::Elem xe : {net::Elem::F32, net::Elem::F16})
            for (net::Elem oe : {net::Elem::F32, net::Elem::F16}) {
                std::vector<float> got((size_t) n_tok * cpu::H, -7.0f);
                if (!client.begin(layer, x.data(), n_tok, entries.data(), (int64_t) entries.size(), xe, oe, err) ||
                    !client.finish(got.data(), err)) {
                    std::fprintf(stderr, "request failed: %s\n", err.c_str());
                    ++failures;
                    continue;
                }
                if (xe == net::Elem::F32 && oe == net::Elem::F32) {
                    check(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0,
                          "FP32 rows on the wire: bit for bit the local pool's");
                } else {
                    // FP16 rounds the input (the activation's quantization may then step) and the reply
                    double num = 0, den = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        num += (double) (got[i] - ref[i]) * (got[i] - ref[i]);
                        den += (double) ref[i] * ref[i];
                    }
                    const double rel = std::sqrt(num / (den > 0 ? den : 1));
                    check(rel < (xe == net::Elem::F16 ? 5e-2 : 2e-3), "FP16 rows on the wire: close to the local pool's");
                }
                ++compared;
            }
    }

    // a token with no entry comes back zero
    {
        std::vector<float> x((size_t) 2 * cpu::H, 0.5f), got((size_t) 2 * cpu::H, 9.0f);
        net::Entry e{1, 2, 1.0f};
        check(client.begin(0, x.data(), 2, &e, 1, net::Elem::F32, net::Elem::F32, err) && client.finish(got.data(), err),
              "a token with no entry");
        bool zero = true;
        for (int i = 0; i < cpu::H; ++i) zero = zero && got[(size_t) i] == 0.0f;
        check(zero, "its row is zero");
    }
    // Act inputs (the layer's activation format, quantized on the host): the rows bit for bit those of FP32 inputs,
    // which the worker quantizes itself with the same function
    {
        client.set_formats(std::vector<cpu::NativeFmt>((size_t) kLayers, f));
        check(net::act_wire_ok(f) && client.act_ok(0), "a Q4_0 layer's inputs go as its activation format");
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x((size_t) (2 * cpu::H));
        for (float& v : x) v = nd(rng);
        const net::Entry es[3] = {{0, 2, 1.0f}, {1, 4, 1.0f}, {1, 0, 1.0f}};
        std::vector<float> ref((size_t) (3 * cpu::H)), got((size_t) (3 * cpu::H));
        check(client.begin(1, x.data(), 2, es, 3, net::Elem::F32, net::Elem::F32, err, net::Reply::Rows) &&
                  client.finish(ref.data(), err), "FP32 inputs");
        check(client.begin(1, x.data(), 2, es, 3, net::Elem::Act, net::Elem::F32, err, net::Reply::Rows) &&
                  client.finish(got.data(), err), "Act inputs");
        check(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "Act inputs: rows bit for bit");
        compared += 1;
        // act_to_float: scale x int8, close to the row it came from
        cpu::NativeAct a;
        cpu::native_quant_act(f, x.data(), a.bytes);
        std::vector<float> back((size_t) cpu::H);
        net::act_to_float(f, a.bytes, back.data());
        double d2 = 0, r2 = 0;
        for (int64_t h = 0; h < cpu::H; ++h) { d2 += (back[h] - x[h]) * (back[h] - x[h]); r2 += x[h] * x[h]; }
        check(std::sqrt(d2 / r2) < 0.02, "act_to_float within 8-bit rounding");
        check(client.info().ram_free == 0 && client.info().vram_free == 0, "a worker without a memory hook reports 0");
    }
    // an expert the worker does not hold: an error, and the link ends
    {
        std::vector<float> x((size_t) cpu::H, 0.5f), got((size_t) cpu::H);
        net::Entry e{0, 3, 1.0f};
        const bool ok = client.begin(0, x.data(), 1, &e, 1, net::Elem::F32, net::Elem::F32, err) &&
                        client.finish(got.data(), err);
        check(!ok && err.find("not held") != std::string::npos, "an expert the worker does not hold is refused");
    }

    client.close();
    // a worker without Hold refuses one, and the link stays up
    {
        net::Client c;
        check(c.connect("127.0.0.1", worker.port(), (uint32_t) cpu::H, kLayers, kExperts, err), "connect again");
        check(!c.hold({{0, 0}}, err) && err.find("fixed set") != std::string::npos, "Hold refused by a fixed worker");
        check(c.holds(0, 0), "the fixed set stays");
        c.close();
    }
    stop = true;
    server.join();

    // the split: a worker that holds what a Hold names, up to `room` experts; the host's NetExperts asks for the experts
    // it does not keep itself, in the ranking's order
    {
        constexpr int room = 5;
        std::vector<uint8_t> held((size_t) (kLayers * kExperts), 0);
        net::WorkerConfig hc;
        hc.n_layers = kLayers;
        hc.n_expert = kExperts;
        hc.fmt.assign((size_t) kLayers, f);
        hc.holds = [&](int64_t l, int64_t e) { return held[(size_t) (l * kExperts + e)] != 0; };
        hc.blob = [&](int64_t l, int64_t e) -> const uint8_t* {
            return held[(size_t) (l * kExperts + e)] ? blobs[(size_t) ((l * kExperts + e) % kBlobs)].data() : nullptr;
        };
        std::vector<std::pair<int32_t, int32_t>> asked;
        hc.assign = [&](const std::vector<std::pair<int32_t, int32_t>>& want, std::string&) {
            asked = want;
            std::fill(held.begin(), held.end(), 0);
            for (size_t i = 0; i < want.size() && i < (size_t) room; ++i)
                held[(size_t) (want[i].first * kExperts + want[i].second)] = 1;
            return true;
        };
        hc.memory = [](uint64_t& ram, uint64_t& vram) { ram = 5ull << 30; vram = 3ull << 30; };
        hc.slice_bytes = [](uint64_t& ram, uint64_t& vram) { ram = 1ull << 30; vram = 2ull << 30; };
        net::Worker hw(hc, pool);
        check(hw.listen("127.0.0.1", 0, err), "listen (split)");
        std::atomic<bool> hstop{false};
        std::thread hs([&] { hw.serve(hstop); });
        strata::core::NetExperts ne;
        check(ne.open("127.0.0.1", hw.port(), (uint32_t) cpu::H, kLayers, kExperts, false, err), "open (split)");
        int64_t before = 0;
        for (int l = 0; l < kLayers; ++l) for (int e = 0; e < kExperts; ++e) before += ne.holds(l, e) ? 1 : 0;
        check(before == 0, "a split worker holds nothing before the Hold");
        // the host keeps the even experts; the ranking names layer 1's first, then leaves the rest to the default order
        const std::vector<std::pair<int32_t, int32_t>> ranked = {{1, 3}, {1, 2}, {1, 5}, {2, 7}};
        int64_t n = 0;
        check(ne.assign(ranked, [](int64_t, int64_t e) { return e % 2 == 0; }, n, err), "assign");
        check(n == room, "the worker holds what fits");
        check(asked.size() == (size_t) (kLayers * kExperts / 2), "every expert the host does not keep is asked for");
        check(!asked.empty() && asked[0] == std::make_pair(1, 3) && asked[1] == std::make_pair(1, 5) &&
                  asked[2] == std::make_pair(2, 7), "in the ranking's order, the host's own left out");
        check(ne.holds(1, 3) && ne.holds(2, 7) && !ne.holds(1, 2), "holds() reports the Hold's answer");
        check(ne.client().info().ram_free == (5ull << 30) && ne.client().info().vram_free == (3ull << 30),
              "Hello reports the worker's free memory");
        check(ne.client().held_memory().ram_used == (1ull << 30) && ne.client().held_memory().vram_used == (2ull << 30) &&
                  ne.client().held_memory().ram_free == (5ull << 30), "HoldOk reports the slice and the free memory");
        {   // the copy's headroom: everything held with the smaller one, else the usual
            std::string why;
            check(ne.copy_headroom(10ull << 30, 12ull << 30, 0, 8ull << 30, why) == (4ull << 30), "fits: 4 GiB");
            check(ne.copy_headroom(30ull << 30, 12ull << 30, 0, 8ull << 30, why) == (8ull << 30), "does not fit: 8 GiB");
        }
        // a held expert's row over the link is the local pool's
        std::vector<float> x((size_t) cpu::H), out((size_t) (2 * cpu::H), 0.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 17) - 8) / 8.0f;
        const int32_t ids[2] = {3, 2};
        check(ne.begin(1, x.data(), ids, 1, 2, nullptr, err) && ne.owns(0) && !ne.owns(1) && ne.finish(out.data(), err),
              "a request after the Hold");
        bool nonzero = false;
        for (int64_t h = 0; h < cpu::H; ++h) nonzero |= out[(size_t) h] != 0.0f;
        check(nonzero, "the held expert's row came back");
        ne.close();
        hstop = true;
        hs.join();
    }
    // SHA-256 against FIPS 180-4's examples, in one piece and byte by byte
    {
        const auto hex = [](const strata::platform::Sha256Digest& d) {
            std::string o;
            char b[3];
            for (const uint8_t v : d) { std::snprintf(b, sizeof b, "%02x", v); o += b; }
            return o;
        };
        const std::string two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        check(hex(strata::platform::sha256("abc", 3)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of abc");
        check(hex(strata::platform::sha256("", 0)) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 of nothing");
        strata::platform::Sha256 h;
        for (const char c : two) h.update(&c, 1);
        check(hex(h.finish()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "SHA-256 in pieces");
    }

    // a lost worker: the layout and the weights compared, a worker that stops answering, a stranger that says nothing, and
    // the worker coming back between two replies (XESTRATA_NET_TIMEOUT_MS, set by main's first lines, is 400 ms)
    {
        std::vector<uint8_t> held((size_t) (kLayers * kExperts), 0);
        std::atomic<int> stall_ms{0};
        std::atomic<bool> other_weights{false};
        net::WorkerConfig hc;
        hc.n_layers = kLayers;
        hc.n_expert = kExperts;
        hc.fmt.assign((size_t) kLayers, f);
        hc.holds = [&](int64_t l, int64_t e) { return held[(size_t) (l * kExperts + e)] != 0; };
        hc.blob = [&](int64_t l, int64_t e) -> const uint8_t* {
            const int64_t i = l * kExperts + e + (other_weights ? 1 : 0);
            return held[(size_t) (l * kExperts + e)] ? blobs[(size_t) (i % kBlobs)].data() : nullptr;
        };
        hc.begin_layer = [&](int64_t, const int32_t*, int64_t) {
            if (const int ms = stall_ms.exchange(0); ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        };
        hc.assign = [&](const std::vector<std::pair<int32_t, int32_t>>& want, std::string&) {
            std::fill(held.begin(), held.end(), 0);
            for (const auto& [l, e] : want) held[(size_t) (l * kExperts + e)] = 1;
            return true;
        };
        hc.on_disconnect = [&] { std::fill(held.begin(), held.end(), 0); };
        net::Worker hw(hc, pool);
        check(hw.listen("127.0.0.1", 0, err), "listen (lost worker)");
        std::atomic<bool> hstop{false};
        std::thread hs([&] { hw.serve(hstop); });

        {   // the same shape, another down type: refused at Hello, and said to be the wrong worker
            cpu::NativeFmt g;
            check(cpu::native_fmt(GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, cpu::H, cpu::FF, g, err), "a second format");
            const auto wrong = net::layout_fingerprint(std::vector<cpu::NativeFmt>((size_t) kLayers, g));
            const auto right = net::layout_fingerprint(std::vector<cpu::NativeFmt>((size_t) kLayers, f));
            net::Client c;
            check(!c.connect("127.0.0.1", hw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &wrong) && c.refused(), "another layout is refused");
            check(c.connect("127.0.0.1", hw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &right) && !c.refused(), "the same layout is taken");
            c.close();
        }
        {   // a stranger that connects and says nothing keeps the worker for at most its 5 s
            strata::platform::TcpSocket silent;
            check(strata::platform::tcp_connect("127.0.0.1", hw.port(), silent, err), "a silent stranger connects");
            net::Client c;
            check(c.connect("127.0.0.1", hw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, nullptr, 9000), "a host gets in after it");
            c.close();
        }
        const auto blob = [&](int64_t l, int64_t e, std::vector<uint8_t>& b) { b = blobs[(size_t) ((l * kExperts + e) % kBlobs)]; return true; };
        const auto local = [](int64_t, int64_t e) { return e % 2 == 0; };
        {
            strata::core::NetExperts ne;
            int64_t n = 0;
            other_weights = true;
            check(ne.open("127.0.0.1", hw.port(), (uint32_t) cpu::H, kLayers, kExperts, false, err), "open (other weights)");
            check(!ne.assign({}, local, n, err, blob) && err.find("weights") != std::string::npos, "other weights are noticed");
            other_weights = false;
        }
        strata::core::NetExperts ne;
        int64_t n = 0;
        std::vector<bool> changes;
        check(ne.open("127.0.0.1", hw.port(), (uint32_t) cpu::H, kLayers, kExperts, false, err) && ne.online(), "open (lost worker)");
        check(ne.assign({}, local, n, err, blob, [&](bool up) { changes.push_back(up); }) && n == kLayers * kExperts / 2, "assign and compare");
        check(ne.state_news() == "online" && ne.state_news().empty(), "the state is news once");
        std::vector<float> x((size_t) cpu::H, 0.25f), out((size_t) (2 * cpu::H), 7.0f), ref((size_t) (2 * cpu::H), 0.0f);
        const int32_t ids[2] = {3, 2};
        check(ne.begin(1, x.data(), ids, 1, 2, nullptr, err) && ne.finish(ref.data(), err), "a reply before the loss");
        stall_ms = 1500;
        check(ne.begin(1, x.data(), ids, 1, 2, nullptr, err), "a request to a worker about to stall");
        const auto t0 = std::chrono::steady_clock::now();
        const bool answered = ne.finish(out.data(), err);
        const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        check(!answered && waited < 1.2, "a stalled worker is given up in time");
        check(ne.owns(0) && !ne.owns(1) && out[0] == 7.0f, "the caller still knows what to compute, the rows untouched");
        check(!ne.online() && !ne.holds(1, 3) && ne.losses() == 1 && ne.state_news() == "offline", "offline after it");
        check(ne.begin(1, x.data(), ids, 1, 2, nullptr, err) && !ne.owns(0) && ne.finish(out.data(), err), "nothing is claimed while it is away");
        bool back = false;
        for (int i = 0; i < 150 && !back; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            ne.between_replies();
            back = ne.online();
        }
        check(back && ne.holds(1, 3) && changes == std::vector<bool>({false, true}) && ne.state_news() == "online", "it comes back by itself");
        check(ne.begin(1, x.data(), ids, 1, 2, nullptr, err) && ne.owns(0) && ne.finish(out.data(), err) &&
                  std::memcmp(out.data(), ref.data(), (size_t) cpu::H * sizeof(float)) == 0, "and answers as before, bit for bit");
        // the worker ends while nobody asks anything, and serves again: both noticed without a request
        std::mutex said_mu;
        std::vector<std::string> said;
        const auto wait_said = [&](size_t n) {
            for (int i = 0; i < 200; ++i) {
                { const std::lock_guard<std::mutex> lock(said_mu); if (said.size() >= n) return true; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return false;
        };
        ne.idle([&](const std::string& s) { const std::lock_guard<std::mutex> lock(said_mu); said.push_back(s); });
        hstop = true;
        hs.join();
        check(wait_said(1) && said[0] == "offline", "a worker that closed is noticed while idle");
        std::atomic<bool> hstop2{false};
        {
            std::thread hs2([&] { hw.serve(hstop2); });   // the same worker serves again: its port stayed open meanwhile
            check(wait_said(2) && said[1] == "online", "and taken in again while idle");
            ne.between_replies();
            check(ne.online() && ne.begin(1, x.data(), ids, 1, 2, nullptr, err) && ne.owns(0) && ne.finish(out.data(), err) &&
                      std::memcmp(out.data(), ref.data(), (size_t) cpu::H * sizeof(float)) == 0, "the first reply then uses it");
            hstop2 = true;
            hs2.join();
        }
        ne.between_replies();
        check(!ne.online() && ne.losses() == 3, "a worker that closed is noticed between replies");
        const auto c0 = std::chrono::steady_clock::now();
        ne.close();
        check(std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count() < 4.0, "close() ends the retries");
        // no worker at all at the start: the host starts without it
        strata::core::NetExperts none;
        check(none.open("127.0.0.1", 1, (uint32_t) cpu::H, kLayers, kExperts, false, err) && none.configured() && !none.online(), "no worker at the start");
    }
    if (failures != 0) { std::fprintf(stderr, "net_experts_test: %d failure(s)\n", failures); return 1; }
    std::printf("net_experts_test: %d replies checked, %llu requests served\n", compared,
                (unsigned long long) worker.requests());
    return 0;
}

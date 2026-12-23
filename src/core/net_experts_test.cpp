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

#include "strata/core/blob_store.hpp"
#include "strata/core/net_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

// The headroom beside the host's RAM copy: the smaller one where the two machines hold every expert or all but what that
// headroom's page cache holds, the usual one past that.
void headroom_cases() {
    constexpr uint64_t gib = 1ull << 30, usual = 8 * gib;
    std::string why;
    auto rule = [&](uint64_t worker, uint64_t outside, uint64_t avail, uint64_t budget) {
        return strata::core::NetExperts::headroom_rule(worker * gib, "the worker", outside * gib, avail * gib, budget * gib,
                                                       usual, why);
    };
    check(rule(18, 34, 20, 0) == 4 * gib, "every expert held: the smaller headroom");
    check(rule(18, 36, 20, 0) == 4 * gib, "2 GiB over: the smaller headroom");
    check(why.find("a little left") != std::string::npos, "the line says what is left");
    check(rule(18, 37, 20, 0) == usual, "3 GiB over: the usual headroom");
    check(rule(18, 60, 20, 0) == usual, "far over: the usual headroom");
    check(rule(18, 34, 20, 10) == usual, "a budget that caps the copy counts");
    check(rule(0, 1, 2, 0) == 4 * gib && rule(0, 3, 2, 0) == usual, "less RAM than the headroom: no copy");
}

int main() {
#if defined(_WIN32)
    _putenv_s("XESTRATA_NET_TIMEOUT_MS", "400");
    _putenv_s("XESTRATA_NET_INSECURE", "1");   // the TLS cases below set it up themselves
#else
    setenv("XESTRATA_NET_TIMEOUT_MS", "400", 1);
    setenv("XESTRATA_NET_INSECURE", "1", 1);   // the TLS cases below set it up themselves
#endif
    headroom_cases();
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
        std::string load;
        check(!client.info().stats && !client.stats(load, err) && client.connected(),
              "a worker without a stats hook offers none, and the link stays");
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
    // a worker with a stats hook offers it in HelloOk and answers Stats, between requests as often as asked
    {
        net::WorkerConfig sc = cfg;
        sc.stats = [] { return std::string("{\"cpu_pct\":12,\"gpu_name\":\"Test GPU\"}"); };
        net::Worker sw(sc, pool);
        check(sw.listen("127.0.0.1", 0, err), "listen (stats)");
        std::atomic<bool> sstop{false};
        std::thread st([&] { sw.serve(sstop); });
        net::Client c;
        check(c.connect("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, err), "connect (stats)");
        std::string load;
        check(c.info().stats, "HelloOk offers Stats");
        check(c.stats(load, err) && load == "{\"cpu_pct\":12,\"gpu_name\":\"Test GPU\"}", "Stats answers the hook's text");
        std::vector<float> x((size_t) cpu::H, 0.25f), got((size_t) cpu::H);
        net::Entry e{0, 0, 1.0f};
        check(c.begin(0, x.data(), 1, &e, 1, net::Elem::F32, net::Elem::F32, err) && c.finish(got.data(), err) &&
                  c.stats(load, err), "a request and Stats again on the same link");
        c.close();
        sstop = true;
        st.join();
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
        hc.assign = [&](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs&, std::string&) {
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
    // several workers (NetGroup): different experts each, one that refuses is left out, a lost one's entries alone are lost
    {
        struct One {
            cpu::ExpertPool pool{1, false};
            std::vector<uint8_t> held;
            std::unique_ptr<net::Worker> worker;
            std::atomic<bool> stop{false};
            std::thread thread;
            void end() {
                stop = true;
                if (thread.joinable()) thread.join();
                worker.reset();
            }
        };
        const auto make = [&](One& o, int room, bool refuse) {
            o.held.assign((size_t) (kLayers * kExperts), 0);
            net::WorkerConfig c;
            c.n_layers = kLayers;
            c.n_expert = kExperts;
            c.fmt.assign((size_t) kLayers, f);
            c.holds = [&o](int64_t l, int64_t e) { return o.held[(size_t) (l * kExperts + e)] != 0; };
            c.blob = [&o, &blobs](int64_t l, int64_t e) -> const uint8_t* {
                return o.held[(size_t) (l * kExperts + e)] ? blobs[(size_t) ((l * kExperts + e) % kBlobs)].data() : nullptr;
            };
            c.assign = [&o, room, refuse](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs&,
                                          std::string& why) {
                if (refuse) { why = "no"; return false; }
                std::fill(o.held.begin(), o.held.end(), 0);
                for (size_t i = 0; i < want.size() && i < (size_t) room; ++i)
                    o.held[(size_t) (want[i].first * kExperts + want[i].second)] = 1;
                return true;
            };
            c.memory = [](uint64_t& ram, uint64_t& vram) { ram = 3ull << 30; vram = 0; };
            o.worker = std::make_unique<net::Worker>(c, o.pool);
            check(o.worker->listen("127.0.0.1", 0, err), "listen (group)");
            o.thread = std::thread([&o] { o.worker->serve(o.stop); });
            return "127.0.0.1:" + std::to_string(o.worker->port());
        };
        One a, b, bad;
        const std::string where = make(a, 2, false) + "," + make(bad, 2, true) + "," + make(b, 2, false);
        strata::core::NetGroup g;
        check(!strata::core::NetGroup().open("nowhere", (uint32_t) cpu::H, kLayers, kExperts, false, err), "an address without a port");
        check(g.open(where, (uint32_t) cpu::H, kLayers, kExperts, false, err) && g.size() == 3, "three workers");
        std::string why;
        check(g.copy_headroom(6ull << 30, 8ull << 30, 0, 8ull << 30, why) == (4ull << 30), "their memory counts together");
        int64_t n = 0;
        const std::vector<std::pair<int32_t, int32_t>> ranked = {{1, 0}, {1, 1}, {1, 2}, {1, 3}};
        check(g.assign(ranked, [](int64_t, int64_t) { return false; }, n, err) && n == 4 && g.size() == 2,
              "one that refuses is left out, the others hold their own");
        check(a.held[kExperts] && a.held[kExperts + 1] && b.held[kExperts + 2] && b.held[kExperts + 3] && g.at(0).holds(1, 0) &&
                  !g.at(0).holds(1, 2) && g.at(1).holds(1, 2) && g.holds(1, 3) && !g.holds(2, 0), "no expert twice, the most used first");
        std::vector<float> x((size_t) cpu::H), both((size_t) (3 * cpu::H), 0.0f), again = both;
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 17) - 8) / 8.0f;
        const int32_t ids[3] = {0, 2, 5};
        check(g.begin(1, x.data(), ids, 1, 3, nullptr, err) && g.owns(0) && g.owns(1) && !g.owns(2) && g.finish(both.data(), err),
              "a request to both");
        const auto some = [&](const std::vector<float>& v, size_t row) {
            return std::any_of(v.begin() + (std::ptrdiff_t) (row * cpu::H), v.begin() + (std::ptrdiff_t) ((row + 1) * cpu::H),
                               [](float y) { return y != 0.0f; });
        };
        check(some(both, 0) && some(both, 1) && !some(both, 2), "each worker's row in its place");
        check(g.begin(1, x.data(), ids, 1, 3, nullptr, err), "asked again");
        b.end();   // the second one is gone, its answer perhaps on the way
        if (!g.finish(again.data(), err)) check(!g.lost(0) && g.lost(1) && !g.lost(2), "only its entry is lost");
        check(std::memcmp(both.data(), again.data(), (size_t) cpu::H * sizeof(float)) == 0, "the other's row is as before");
        check(g.begin(1, x.data(), ids, 1, 3, nullptr, err) && g.owns(0), "and the other goes on");
        (void) g.finish(again.data(), err);
        check(g.online(), "one of two answers");
        g.close();
        a.end();
        bad.end();
    }
    // speed-balanced NetGroup::assign: with expert_layout set, Bench measures per-layer ms/expert and LPT splits
    // each layer's experts across online workers without duplicates
    {
        cpu::ExpertLayout lay;
        lay.native = true;
        lay.n_layers = kLayers;
        lay.n_expert = kExperts;
        lay.fmt.assign((size_t) kLayers, f);
        lay.offset.assign((size_t) kLayers, 0);
        lay.bytes.assign((size_t) kLayers, f.bytes);
        lay.max_blob = f.bytes;
        const cpu::ExpertLayout before = cpu::expert_layout();
        cpu::expert_layout_set(lay);
        struct One {
            cpu::ExpertPool pool{1, false};
            std::vector<uint8_t> held;
            std::unique_ptr<net::Worker> worker;
            std::atomic<bool> stop{false};
            std::thread thread;
            void end() {
                stop = true;
                if (thread.joinable()) thread.join();
                worker.reset();
            }
        };
        const auto make = [&](One& o) {
            o.held.assign((size_t) (kLayers * kExperts), 0);
            net::WorkerConfig c;
            c.n_layers = kLayers;
            c.n_expert = kExperts;
            c.fmt.assign((size_t) kLayers, f);
            c.holds = [&o](int64_t l, int64_t e) { return o.held[(size_t) (l * kExperts + e)] != 0; };
            c.blob = [&o, &blobs](int64_t l, int64_t e) -> const uint8_t* {
                return o.held[(size_t) (l * kExperts + e)] ? blobs[(size_t) ((l * kExperts + e) % kBlobs)].data() : nullptr;
            };
            c.assign = [&o](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs&, std::string&) {
                std::fill(o.held.begin(), o.held.end(), 0);
                for (const auto& [l, e] : want) o.held[(size_t) (l * kExperts + e)] = 1;
                return true;
            };
            c.memory = [](uint64_t& ram, uint64_t& vram) { ram = 4ull << 30; vram = 0; };
            o.worker = std::make_unique<net::Worker>(c, o.pool);
            check(o.worker->listen("127.0.0.1", 0, err), "listen (balanced)");
            o.thread = std::thread([&o] { o.worker->serve(o.stop); });
            return "127.0.0.1:" + std::to_string(o.worker->port());
        };
        One a, b;
        strata::core::NetGroup g;
        check(g.open(make(a) + "," + make(b), (uint32_t) cpu::H, kLayers, kExperts, false, err) && g.size() == 2,
              "two workers (balanced)");
        int64_t n = 0;
        check(g.assign({}, [](int64_t, int64_t) { return false; }, n, err) && n == kLayers * kExperts,
              "balanced assign holds every overflow expert");
        int na = 0, nb = 0, dup = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const bool ha = g.at(0).holds(l, e), hb = g.at(1).holds(l, e);
                na += ha ? 1 : 0;
                nb += hb ? 1 : 0;
                dup += (ha && hb) ? 1 : 0;
            }
        check(na > 0 && nb > 0 && dup == 0 && na + nb == kLayers * kExperts,
              "balanced assign splits across both workers with no duplicates");
        // run_prefill across both workers: compare bit-for-bit against local pool for 6 tokens x 4 experts
        {
            constexpr int n_tok = 6;
            std::vector<float> px((size_t) (n_tok * cpu::H));
            for (size_t i = 0; i < px.size(); ++i) px[i] = (float) ((int) (i % 23) - 11) / 11.0f;
            std::vector<strata::core::NetGroup::PrefillItem> items;
            std::vector<float> got_rows((size_t) (n_tok * 4 * cpu::H), 0.0f);
            std::vector<float> ref_rows((size_t) (n_tok * 4 * cpu::H), 0.0f);
            int q = 0;
            for (int t = 0; t < n_tok; ++t) {
                for (int k = 0; k < 4; ++k) {
                    const int e = (t * 3 + k) % kExperts;
                    const float wt = 0.1f * (float) (k + 1);
                    items.push_back({t, e, wt, got_rows.data() + (size_t) q * (size_t) cpu::H});
                    cpu::NativeAct na_t;
                    cpu::native_quant_act(f, px.data() + (size_t) t * (size_t) cpu::H, na_t.bytes);
                    cpu::ExpertJobMulti job;
                    job.blob = blobs[(size_t) ((1 * kExperts + e) % kBlobs)].data();
                    job.nt = 1;
                    job.nact[0] = na_t.bytes;
                    job.out[0] = ref_rows.data() + (size_t) q * (size_t) cpu::H;
                    pool.run_split_multi_native(f, &job, 1);
                    ++q;
                }
            }
            std::vector<uint8_t> done;
            check(g.run_prefill(1, px.data(), n_tok, items, done, err, /*use_sum=*/false), "run_prefill (Rows) succeeds");
            const bool all_done = done.size() == items.size() &&
                                  std::all_of(done.begin(), done.end(), [](uint8_t v) { return v != 0; });
            check(all_done, "run_prefill marks every item done");
            check(std::memcmp(got_rows.data(), ref_rows.data(), got_rows.size() * sizeof(float)) == 0,
                  "run_prefill (Rows) matches local pool bit-for-bit");
            // Also verify Reply::Sum weighted combination matches ref weighted sum within FP32 rounding
            std::fill(got_rows.begin(), got_rows.end(), 0.0f);
            check(g.run_prefill(1, px.data(), n_tok, items, done, err, /*use_sum=*/true), "run_prefill (Sum) succeeds");
            double max_diff = 0.0;
            for (int t = 0; t < n_tok; ++t) {
                for (int h = 0; h < cpu::H; ++h) {
                    double sg = 0.0, sr = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const size_t idx = (size_t) (t * 4 + k);
                        sg += (double) items[idx].weight * (double) got_rows[idx * (size_t) cpu::H + (size_t) h];
                        sr += (double) items[idx].weight * (double) ref_rows[idx * (size_t) cpu::H + (size_t) h];
                    }
                    max_diff = std::max(max_diff, std::abs(sg - sr));
                }
            }
            check(max_diff < 1e-4, "run_prefill (Sum) weighted combine matches reference");
        }
        g.close();
        a.end();
        b.end();
        // Capacity-aware cold-tail LPT: worker 0 has tight RAM (fits ~half the experts) while worker 1 has huge RAM.
        // Worker 0 must receive the hottest experts in `ranked` while worker 1 absorbs the cold tail.
        {
            const uint64_t tight_ram = (2ull << 30) + (uint64_t) (kLayers * kExperts / 2) * (uint64_t) f.bytes;
            const auto make_cap = [&](One& o, uint64_t ram_bytes) {
                o.held.assign((size_t) (kLayers * kExperts), 0);
                net::WorkerConfig c;
                c.n_layers = kLayers;
                c.n_expert = kExperts;
                c.fmt.assign((size_t) kLayers, f);
                c.holds = [&o](int64_t l, int64_t e) { return o.held[(size_t) (l * kExperts + e)] != 0; };
                c.blob = [&o, &blobs](int64_t l, int64_t e) -> const uint8_t* {
                    return o.held[(size_t) (l * kExperts + e)] ? blobs[(size_t) ((l * kExperts + e) % kBlobs)].data() : nullptr;
                };
                c.assign = [&o](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs&, std::string&) {
                    std::fill(o.held.begin(), o.held.end(), 0);
                    for (const auto& [l, e] : want) o.held[(size_t) (l * kExperts + e)] = 1;
                    return true;
                };
                c.memory = [ram_bytes](uint64_t& ram, uint64_t& vram) { ram = ram_bytes; vram = 0; };
                o.worker = std::make_unique<net::Worker>(c, o.pool);
                check(o.worker->listen("127.0.0.1", 0, err), "listen (cap-lpt)");
                o.thread = std::thread([&o] { o.worker->serve(o.stop); });
                return "127.0.0.1:" + std::to_string(o.worker->port());
            };
            One small_w, big_w;
            strata::core::NetGroup cg;
            check(cg.open(make_cap(small_w, tight_ram) + "," + make_cap(big_w, 64ull << 30),
                          (uint32_t) cpu::H, kLayers, kExperts, false, err), "open (cap-lpt)");
            std::vector<std::pair<int32_t, int32_t>> hot_first;
            for (int e = 0; e < kExperts; ++e)
                for (int l = 0; l < kLayers; ++l) hot_first.emplace_back(l, e);
            int64_t cn = 0;
            check(cg.assign(hot_first, [](int64_t, int64_t) { return false; }, cn, err) && cn == kLayers * kExperts,
                  "cap-lpt holds all experts");
            // Expert 0 in every layer is hottest -> must land on the small-RAM worker (big_w is pre-loaded with cold tail)
            bool hot_on_small = true;
            for (int l = 0; l < kLayers; ++l) hot_on_small = hot_on_small && cg.at(0).holds(l, 0);
            check(hot_on_small, "cap-lpt places hottest experts on tight-RAM worker");
            cg.close();
            small_w.end();
            big_w.end();
        }
        cpu::expert_layout_set(before);
    }
    // experts in parts (XESTRATA_NET_PARTS): three workers compute most of theirs together, a fourth keeps whole ones; the
    // parts add up to the experts, in a request and in a prompt, and one of the three gone loses all they were asked
    for (const bool gate : {true, false}) {
        cpu::NativeFmt pf;
        const int type = gate ? GGML_TYPE_Q4_0 : GGML_TYPE_IQ2_XXS;
        constexpr int64_t kFF = 1280;
        if (!cpu::native_fmt(type, type, cpu::H, kFF, pf, err, type, !gate)) continue;
        std::vector<std::vector<uint8_t>> pb(kBlobs);
        for (int i = 0; i < kBlobs; ++i) net::test::synth_native_blob(pf, i, pb[(size_t) i]);
        const auto whole = [&](int64_t l, int64_t e) -> const std::vector<uint8_t>& { return pb[(size_t) ((l * kExperts + e) % kBlobs)]; };
        cpu::ExpertLayout lay;
        lay.native = true;
        lay.n_layers = kLayers;
        lay.n_expert = kExperts;
        lay.fmt.assign((size_t) kLayers, pf);
        for (int l = 0; l < kLayers; ++l) lay.offset.push_back((uint64_t) l * kExperts * pf.bytes);
        lay.bytes.assign((size_t) kLayers, pf.bytes);
        lay.max_blob = pf.bytes;
        const cpu::ExpertLayout before = cpu::expert_layout();
        cpu::expert_layout_set(lay);
        struct One {
            cpu::ExpertPool pool{1, false};
            std::vector<cpu::NativeFmt> fmt;
            std::vector<std::vector<uint8_t>> mem;
            std::unique_ptr<net::Worker> worker;
            std::atomic<bool> stop{false};
            std::thread thread;
            void end() {
                stop = true;
                if (thread.joinable()) thread.join();
                worker.reset();
            }
        };
        const auto make = [&](One& o, int64_t room) {
            net::WorkerConfig c;
            c.configure = [&o](const std::vector<cpu::NativeFmt>& got, int64_t, std::string&) {
                o.fmt = got;
                o.mem.assign(got.size() * kExperts, {});
                return true;
            };
            c.holds = [&o](int64_t l, int64_t e) { return !o.mem[(size_t) (l * kExperts + e)].empty(); };
            c.blob = [&o](int64_t l, int64_t e) -> const uint8_t* {
                const auto& b = o.mem[(size_t) (l * kExperts + e)];
                return b.empty() ? nullptr : b.data();
            };
            c.assign = [&o](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs& h, std::string& why) {
                for (const auto& [l, e] : want) {
                    auto& b = o.mem[(size_t) (l * kExperts + e)];
                    b.resize(o.fmt[(size_t) l].bytes);
                    if (!h.blob(l, e, b.data(), b.size(), why)) return false;
                }
                return true;
            };
            c.memory = [room](uint64_t& ram, uint64_t& vram) { ram = (uint64_t) room; vram = 0; };
            o.worker = std::make_unique<net::Worker>(c, o.pool);
            check(o.worker->listen("127.0.0.1", 0, err), "listen (parts)");
            o.thread = std::thread([&o] { o.worker->serve(o.stop); });
            return "127.0.0.1:" + std::to_string(o.worker->port());
        };
        const auto set_parts = [](const char* v) {
#if defined(_WIN32)
            _putenv_s("XESTRATA_NET_PARTS", v);
#else
            setenv("XESTRATA_NET_PARTS", v, 1);
#endif
        };
        One w[4];
        const int64_t base = (2ll << 30) + (256ll << 20);   // what room() and the plan leave free
        std::string where = make(w[0], 2ll << 30);          // (whole experts, and no room: the split leaves it empty)
        where += "," + make(w[1], base + 20 * (int64_t) (pf.bytes / 5)) + "," + make(w[2], base + (4ll << 30)) + "," + make(w[3], base + (3ll << 30));
        set_parts("1,1");
        check(!strata::core::NetGroup().open(where, (uint32_t) cpu::H, kLayers, kExperts, true, err), "a share for each worker");
        err.clear();
        set_parts("0,1,2,2");
        strata::core::NetGroup g;
        check(g.open(where, (uint32_t) cpu::H, kLayers, kExperts, true, err) && g.size() == 4, "four workers, three with a share");
        std::vector<std::pair<int32_t, int32_t>> ranked;
        for (int e = 0; e < kExperts; ++e) for (int l = 0; l < kLayers; ++l) ranked.emplace_back(l, e);
        int64_t n = 0;
        const auto read = [&](int64_t l, int64_t e, std::vector<uint8_t>& b) { b = whole(l, e); return true; };
        const bool given = g.assign(ranked, [](int64_t, int64_t) { return false; }, n, err, read);
        check(given && n == kLayers * kExperts, "every expert is held, each counted once");
        int in_parts = 0, in_one = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                int whole_in = 0, part_in = 0;
                for (size_t i = 0; i < 4; ++i) {
                    whole_in += g.at(i).holds(l, e) ? 1 : 0;
                    part_in += g.at(i).holds_part(l, e) ? 1 : 0;
                }
                check((whole_in == 1 && part_in == 0) || (whole_in == 0 && part_in == 3), "whole in one or a part in each of three");
                in_one += whole_in;
                in_parts += part_in == 3 ? 1 : 0;
            }
        check(in_parts >= 12 && in_one > 0 && g.at(1).holds_part(0, 0) && !g.at(1).holds(kLayers - 1, kExperts - 1),
              "the most used in parts, the others whole on the one with the most RAM");
        // two tokens of four experts each, among them ones in parts and whole ones, against the pool here
        constexpr int nt = 2, k = 4;
        const int32_t ids[nt * k] = {0, 3, kExperts - 1, kExperts - 2, 0, 1, 2, kExperts - 1};
        const float wt[nt * k] = {0.4f, 0.3f, 0.2f, 0.1f, 0.1f, 0.5f, 0.2f, 0.2f};
        std::vector<float> x((size_t) (nt * cpu::H)), ref((size_t) (nt * k * cpu::H));
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i * 7 % 23) - 11) / 11.0f;
        for (int i = 0; i < nt * k; ++i) {
            cpu::NativeAct na;
            cpu::native_quant_act(pf, x.data() + (size_t) (i / k) * cpu::H, na.bytes);
            cpu::ExpertJobMulti job;
            job.blob = whole(1, ids[i]).data();
            job.nt = 1;
            job.nact[0] = na.bytes;
            job.out[0] = ref.data() + (size_t) i * cpu::H;
            pool.run_split_multi_native(pf, &job, 1);
        }
        const auto apart = [&](const std::vector<float>& got) {   // the combine's w x row, summed: the largest relative difference
            double worst = 0, top = 1e-9;
            for (int t = 0; t < nt; ++t)
                for (int h = 0; h < cpu::H; ++h) {
                    double a = 0, b = 0;
                    for (int j = 0; j < k; ++j) {
                        const size_t at = (size_t) (t * k + j) * cpu::H + (size_t) h;
                        a += (double) wt[t * k + j] * (double) got[at];
                        b += (double) wt[t * k + j] * (double) ref[at];
                    }
                    worst = std::max(worst, std::abs(a - b));
                    top = std::max(top, std::abs(b));
                }
            return worst / top;
        };
        for (const bool sums : {true, false}) {
            std::vector<float> got(ref.size(), 7.0f);
            check(g.begin(1, x.data(), ids, nt, k, nullptr, err, sums ? wt : nullptr) && g.owns(0) && g.owns(2) && g.finish(got.data(), err),
                  "a request with parts and whole experts");
            const double d = apart(got);
            if (!(d < 2e-3)) std::fprintf(stderr, "parts (%s, %s): %.2e apart\n", gate ? "gate" : "no gate", sums ? "sums" : "rows", d);
            check(d < 2e-3, "the parts add up to the experts");
            std::fill(got.begin(), got.end(), 7.0f);
            std::vector<strata::core::NetGroup::PrefillItem> items;
            for (int i = 0; i < nt * k; ++i) items.push_back({i / k, ids[i], wt[i], got.data() + (size_t) i * cpu::H});
            std::vector<uint8_t> done;
            check(g.run_prefill(1, x.data(), nt, items, done, err, sums) &&
                      std::all_of(done.begin(), done.end(), [](uint8_t v) { return v != 0; }) && apart(got) < 2e-3,
                  "the same in a prompt");
        }
        std::vector<float> got(ref.size(), 0.0f);
        check(g.begin(1, x.data(), ids, nt, k, nullptr, err, wt), "asked again");
        w[1].end();
        if (!g.finish(got.data(), err)) check(g.lost(0) && g.lost(1) && g.lost(2) && g.lost(7), "one of the three gone: all of theirs is lost");
        const bool sent = g.begin(1, x.data(), ids, nt, k, nullptr, err, wt);
        if (sent && !g.finish(got.data(), err)) check(g.lost(0), "gone while it was asked: the same");
        check(g.begin(1, x.data(), ids, nt, k, nullptr, err, wt) && !g.holds(1, 0) && !g.owns(0) && g.owns(2) && g.finish(got.data(), err),
              "then the whole ones go on and the parts are this machine's");
        g.close();
        for (One& o : w) o.end();
        // second copies of this machine's own (set_spares): in parts too, the first named first, until a worker is full, and
        // none whole on the one with room left
        int64_t piece = 0;   // a part's bytes, from the first round
        for (const bool tight : {false, true}) {
            One v[2];
            const int64_t own = 3 * kLayers, rest = kLayers * kExperts - own;   // (the first three of each layer)
            const int64_t free0 = (2ll << 30) + (512ll << 20);                   // what room() and the second copies leave
            std::string at = make(v[0], tight ? free0 + (rest + 3) * piece + piece / 2 : free0 + (1ll << 30));
            at += "," + make(v[1], free0 + (4ll << 30));
            set_parts("1,1");
            strata::core::NetGroup two;
            check(two.open(at, (uint32_t) cpu::H, kLayers, kExperts, true, err) && two.size() == 2, "two workers with a share each");
            std::vector<std::pair<int32_t, int32_t>> spares;
            for (int e = 2; e >= 0; --e) for (int l = 0; l < kLayers; ++l) spares.emplace_back(l, e);
            two.set_spares(spares);
            int64_t held = 0;
            check(two.assign(ranked, [](int64_t, int64_t e) { return e < 3; }, held, err, read), "the others and second copies");
            piece = (int64_t) two.at(0).part_bytes(0);
            int64_t copies = 0, one = 0, at_spare = 0;
            bool in_order = true;
            for (const auto& [l, e] : spares) {
                const int parts = (two.at(0).holds_part(l, e) ? 1 : 0) + (two.at(1).holds_part(l, e) ? 1 : 0);
                one += parts == 1 || two.at(0).holds(l, e) || two.at(1).holds(l, e) ? 1 : 0;
                in_order = in_order && (parts == 0 || copies == at_spare);
                ++at_spare;
                copies += parts == 2 ? 1 : 0;
            }
            check(one == 0 && in_order && held == rest + copies, "a second copy is in parts on both, or nowhere");
            check(copies == (tight ? 3 : own), "as many as the smaller worker has room for");
            two.close();
            for (One& o : v) o.end();
        }
        set_parts("0");
        cpu::expert_layout_set(before);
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
        std::vector<uint8_t> long_one(100003);
        for (size_t i = 0; i < long_one.size(); ++i) long_one[i] = (uint8_t) (i * 131 + i / 7);
        for (const size_t n : {(size_t) 55, (size_t) 56, (size_t) 64, (size_t) 65, (size_t) 4096, long_one.size()})
            check(strata::platform::sha256(long_one.data(), n) == strata::platform::sha256_scalar(long_one.data(), n),
                  "SHA-256 by the CPU's instructions is the scalar one");
    }

    // a worker without model files: the host's layout, the hashes and the bytes it does not have, kept on its disk
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("xestrata-net-test-" + std::to_string(std::random_device{}()));
        strata::core::BlobStore store;
        check(store.open(dir, 1ull << 30, 0, err), "the store opens");
        std::vector<std::vector<uint8_t>> mem((size_t) (kLayers * kExperts));
        std::vector<cpu::NativeFmt> got_fmt;
        int from_host = 0;
        net::WorkerConfig sc;
        sc.configure = [&](const std::vector<cpu::NativeFmt>& fmt, int64_t n_expert, std::string& why) {
            got_fmt = fmt;
            if (n_expert != kExperts) { why = "not the test's"; return false; }
            return true;
        };
        sc.holds = [&](int64_t l, int64_t e) { return !mem[(size_t) (l * kExperts + e)].empty(); };
        sc.blob = [&](int64_t l, int64_t e) -> const uint8_t* {
            const auto& b = mem[(size_t) (l * kExperts + e)];
            return b.empty() ? nullptr : b.data();
        };
        sc.assign = [&](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs& h, std::string& why) {
            for (auto& b : mem) b.clear();
            from_host = 0;
            std::vector<strata::platform::Sha256Digest> ids;
            if (!h.hashes(want, 0, (uint32_t) want.size(), ids, why)) return false;
            for (size_t i = 0; i < want.size(); ++i) {
                auto& b = mem[(size_t) (want[i].first * kExperts + want[i].second)];
                b.resize(got_fmt[(size_t) want[i].first].bytes);
                if (store.read(ids[i], b.data(), b.size())) continue;
                if (!h.blob(want[i].first, want[i].second, b.data(), b.size(), why)) return false;
                if (strata::platform::sha256(b.data(), b.size()) != ids[i]) { why = "hash"; return false; }
                store.write(ids[i], b.data(), b.size());
                ++from_host;
            }
            return true;
        };
        sc.on_disconnect = [&] { for (auto& b : mem) b.clear(); };
        net::Worker sw(sc, pool);
        check(sw.listen("127.0.0.1", 0, err), "listen (no model files)");
        std::atomic<bool> sstop{false};
        std::thread ss([&] { sw.serve(sstop); });
        const std::vector<cpu::NativeFmt> layers((size_t) kLayers, f);
        const auto print = net::layout_fingerprint(layers);
        {   // a draft layer more at the end, or another format: the leading layers that are the same
            auto more = layers, other = layers;
            more.push_back(f);
            other[1].bytes += 32;
            check(net::same_layers(layers, more) == layers.size() && net::same_layers(more, layers) == layers.size(), "a layer more: the others are the same");
            check(net::same_layers(layers, other) == 1 && net::same_layers({}, layers) == 0, "a layer that differs ends them");
        }
        {
            net::Client c;
            check(!c.connect("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &print) && c.refused(),
                  "a host that sends no layout is refused");
            auto bad = layers;
            for (const int t : {4, 77, -1, 1 << 30}) {   // one ggml removed, and ones it never had
                bad[1].gu_type = t;
                check(!c.connect("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &print, 5000, &bad) && c.refused(),
                      "a layout with an unknown type is refused");
            }
            bad = layers;
            bad[1].n_ff = 1 << 20;
            check(!c.connect("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &print, 5000, &bad) && c.refused(),
                  "a layout out of range is refused");
            check(c.connect("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &print, 5000, &layers) &&
                      c.info().streams, "the host's layout is taken");
            check(net::layout_fingerprint(got_fmt) == print, "and is the host's");
            net::LinkSpeed sp;
            check(c.measure(sp, 5, 1 << 20, 2000, err) && sp.rtt_ms > 0 && sp.mb_s > 0, "the link is measured");
            c.close();
            net::MachineInfo mi;
            bool refused = true;
            net::LinkSpeed ls;
            check(net::ask_machine("127.0.0.1", sw.port(), nullptr, mi, &ls, refused, err) && mi.streams && mi.threads > 0 && ls.mb_s > 0,
                  "a worker says what it has before any model is named");
            check(c.connect("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &print, 5000, &layers), "and serves on");
            check(!c.hold({{0, 0}}, err) && !c.connected(), "a Hold without the experts behind it fails and ends the link");
        }
        std::vector<std::vector<uint8_t>> mine((size_t) (kLayers * kExperts));   // each expert its own bytes
        for (int i = 0; i < kLayers * kExperts; ++i) net::test::synth_native_blob(f, 100 + i, mine[(size_t) i]);
        const auto mb = [&](int64_t l, int64_t e, std::vector<uint8_t>& b) { b = mine[(size_t) (l * kExperts + e)]; return true; };
        const auto loc = [](int64_t, int64_t e) { return e % 2 == 0; };
        const int wanted = kLayers * kExperts / 2;
        std::vector<float> x((size_t) cpu::H, 0.5f), one((size_t) cpu::H), two((size_t) cpu::H);
        const int32_t id[1] = {3};
        const auto load = [&](std::vector<float>& out, uint64_t& sent) {
            strata::core::NetExperts ne;
            int64_t n = 0;
            return ne.open("127.0.0.1", sw.port(), (uint32_t) cpu::H, kLayers, kExperts, false, err) &&
                   ne.assign({}, loc, n, err, mb) && n == wanted && ne.begin(1, x.data(), id, 1, 1, nullptr, err) && ne.owns(0) &&
                   ne.finish(out.data(), err) && ((sent = ne.client().hold_sent()), true);
        };
        // NetExperts takes the layout from the process's expert layout, as the engines do
        cpu::ExpertLayout lay;
        lay.native = true;
        lay.n_layers = kLayers;
        lay.n_expert = kExperts;
        lay.fmt = layers;
        lay.offset.assign((size_t) kLayers, 0);
        lay.bytes.assign((size_t) kLayers, f.bytes);
        lay.max_blob = f.bytes;
        const cpu::ExpertLayout before = cpu::expert_layout();
        cpu::expert_layout_set(lay);
        uint64_t sent = 0;
        check(load(one, sent) && from_host == wanted && sent == (uint64_t) wanted * f.bytes, "the first load sends every expert");
        check(load(two, sent) && from_host == 0 && sent == 0, "the second sends none");
        check(std::memcmp(one.data(), two.data(), one.size() * sizeof(float)) == 0, "and computes the same");
        {   // a damaged file, and a half-written one
            int hit = 0;
            for (const auto& it : fs::recursive_directory_iterator(dir))
                if (it.is_regular_file() && hit++ == 0) {
                    std::FILE* fp = std::fopen(it.path().string().c_str(), "r+b");
                    std::fputc(0x5a, fp);
                    std::fputc(0xa5, fp);
                    std::fclose(fp);
                }
            check(load(two, sent) && from_host == 1 && store.damaged() == 1, "a damaged one is sent again");
            check(std::memcmp(one.data(), two.data(), one.size() * sizeof(float)) == 0, "and computes the same too");
            std::FILE* fp = std::fopen((dir / "x.part").string().c_str(), "wb");
            std::fclose(fp);
            store.mark();
            check(store.prune() == 0 && !fs::exists(dir / "x.part"), "an interrupted write is cleaned up");
        }
        {   // pruning: the oldest go, the ones used since the mark stay
            const uint64_t all = (uint64_t) wanted * f.bytes, half = (uint64_t) (wanted / 2) * f.bytes;
            strata::core::BlobStore small;
            check(small.open(dir, half, 0, err), "a smaller limit");
            const auto keep = strata::platform::sha256(mine[1].data(), mine[1].size());
            std::vector<uint8_t> b(f.bytes);
            check(small.read(keep, b.data(), b.size()), "one is used");
            check(small.prune() == all - half && small.read(keep, b.data(), b.size()), "down to the limit, not the one used");
            strata::core::BlobStore full;
            check(full.open(dir, 1ull << 40, UINT64_MAX / 4, err) && !full.write(keep, b.data(), b.size()), "a full disk takes none");
        }
        cpu::expert_layout_set(before);
        sstop = true;
        ss.join();
        std::error_code ec;
        fs::remove_all(dir, ec);
        // a host that is not on the list
        sc.allow = {"192.0.2.1"};
        net::Worker aw(sc, pool);
        check(aw.listen("127.0.0.1", 0, err), "listen (allow)");
        std::atomic<bool> astop{false};
        std::thread as([&] { aw.serve(astop); });
        net::Client c;
        check(!c.connect("127.0.0.1", aw.port(), (uint32_t) cpu::H, kLayers, kExperts, err, &print, 2000, &layers), "a stranger is turned away");
        astop = true;
        as.join();
    }

    // TLS and pairing: who gets in, who does not, and that the rows are the same through it
    if (net::Tls::available()) {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / ("xestrata-tls-test-" + std::to_string(std::random_device{}()));
        auto tw = net::Tls::open(dir / "worker", err), th = net::Tls::open(dir / "host", err), tx = net::Tls::open(dir / "stranger", err);
        check(tw && th && tx, "each machine makes its key");
#if !defined(_WIN32)
        std::error_code ec0;
        check(fs::status(dir / "worker" / "identity.pem", ec0).permissions() == (fs::perms::owner_read | fs::perms::owner_write),
              "only the user reads it");
#endif
        net::WorkerConfig tc = cfg;
        tc.tls = tw;
        net::Worker w2(tc, pool);
        check(w2.listen("127.0.0.1", 0, err), "listen (TLS)");
        std::atomic<bool> tstop{false};
        std::thread ts([&] { w2.serve(tstop); });
        const auto joins = [&](const std::shared_ptr<net::Tls>& t, net::Client& c) {
            c.set_tls(t);
            return c.connect("127.0.0.1", w2.port(), (uint32_t) cpu::H, kLayers, kExperts, err, nullptr, 3000);
        };
        std::string code, helper;
        {
            net::Client c;
            check(!joins(th, c) && c.refused() && err.find("not paired") != std::string::npos, "a host that is not paired is refused, and told");
            net::Client plain;
            check(!joins(nullptr, plain) && plain.refused() && err.find("encrypted") != std::string::npos, "a host without TLS gets nothing, and is told");
            check(!th->pair("127.0.0.1", w2.port(), "AAAA-AAAA-AAAA-AAAA-AAAA-AAAA-AA", helper, err), "no code on offer: no pairing");
            check(!th->pair("127.0.0.1", w2.port(), "ABC", helper, err), "a short code is not sent");
        }
        check(tw->offer(-1, code, err) && !th->pair("127.0.0.1", w2.port(), code, helper, err), "an old code is refused");
        check(tw->offer(10, code, err), "a code");
        std::string wrong = code;
        wrong.back() = wrong.back() == 'A' ? 'B' : 'A';
        check(!tx->pair("127.0.0.1", w2.port(), wrong, helper, err), "a wrong code is refused");
        std::string typed;
        for (const char ch : code) typed += ch == '-' ? ' ' : (char) std::tolower((unsigned char) ch);
        check(th->pair("127.0.0.1", w2.port(), typed, helper, err) && !helper.empty(), "the right one pairs, however it is typed");
        check(!tx->pair("127.0.0.1", w2.port(), code, helper, err), "and only once");
        check(tw->paired_hosts() == 1, "one host is paired");
        {
            net::Client c;
            check(joins(th, c), "the paired host gets in");
            std::vector<float> x((size_t) cpu::H, 0.5f), got((size_t) cpu::H), ref((size_t) cpu::H);
            const net::Entry e{0, 4, 1.0f};
            cpu::NativeAct a;
            cpu::native_quant_act(f, x.data(), a.bytes);
            cpu::ExpertJobMulti job;
            job.blob = blob_of(1, 4);
            job.nt = 1;
            job.nact[0] = a.bytes;
            job.out[0] = ref.data();
            pool.run_split_multi_native(f, &job, 1);
            check(c.begin(1, x.data(), 1, &e, 1, net::Elem::F32, net::Elem::F32, err, net::Reply::Rows) && c.finish(got.data(), err) &&
                      std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0, "its row bit for bit");
            net::LinkSpeed sp;
            check(c.measure(sp, 15, (size_t) 32 << 20, 5000, err), "32 MB through TLS");
            std::printf("TLS on the loopback: %.3f ms a round trip, %.0f MB/s\n", sp.rtt_ms, sp.mb_s);
            {
                net::Worker pw(cfg, pool);   // the same without TLS, for the difference a request sees
                std::atomic<bool> pstop{false};
                check(pw.listen("127.0.0.1", 0, err), "listen (plain beside TLS)");
                std::thread pt([&] { pw.serve(pstop); });
                net::Client cp;
                net::LinkSpeed pl;
                check(cp.connect("127.0.0.1", pw.port(), (uint32_t) cpu::H, kLayers, kExperts, err) &&
                          cp.measure(pl, 3000, 0, 5000, err) && c.measure(sp, 3000, 0, 5000, err), "the two measured");
                std::printf("median of 3000 round trips of 3 KB: plain %.1f us, TLS %.1f us\n", pl.rtt_ms * 1e3, sp.rtt_ms * 1e3);
                cp.close();
                pstop = true;
                pt.join();
            }
            check(!c.idle_closed(), "nothing waits on an idle link");
            // while it is served: strangers are turned away, and one that says nothing keeps nobody out
            net::Client s1;
            check(!joins(tx, s1) && s1.refused(), "a stranger with its own key is refused meanwhile");
            strata::platform::TcpSocket silent;
            check(strata::platform::tcp_connect("127.0.0.1", w2.port(), silent, err), "a silent stranger connects");
            check(c.begin(1, x.data(), 1, &e, 1, net::Elem::F32, net::Elem::F32, err, net::Reply::Rows) && c.finish(got.data(), err),
                  "the host is served on");
            c.close();
            net::Client again;
            const auto t0 = std::chrono::steady_clock::now();
            check(joins(th, again), "and gets in again beside the silent one");
            check(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.0, "without waiting for it");
        }
        {   // a machine that answers in the helper's place, with a key the host has not paired with
            net::WorkerConfig fc = cfg;
            fc.tls = tx;
            net::Worker fake(fc, pool);
            check(fake.listen("127.0.0.1", 0, err), "listen (impostor)");
            std::atomic<bool> fstop{false};
            std::thread fs2([&] { fake.serve(fstop); });
            net::Client c;
            c.set_tls(th);
            check(!c.connect("127.0.0.1", fake.port(), (uint32_t) cpu::H, kLayers, kExperts, err, nullptr, 3000) && c.refused(),
                  "an impostor helper is refused");
            fstop = true;
            fs2.join();
        }
        {   // unpairing: the host's line taken out of the list counts at once
            std::error_code ec;
            fs::remove(dir / "worker" / "hosts", ec);
            net::Client c;
            check(!joins(th, c) && c.refused(), "a host taken off the list is refused");
        }
        tstop = true;
        ts.join();
        std::error_code ec;
        fs::remove_all(dir, ec);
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
        hc.assign = [&](const std::vector<std::pair<int32_t, int32_t>>& want, net::HostBlobs&, std::string&) {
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

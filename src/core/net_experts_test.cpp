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

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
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
    if (failures != 0) { std::fprintf(stderr, "net_experts_test: %d failure(s)\n", failures); return 1; }
    std::printf("net_experts_test: %d replies checked, %llu requests served\n", compared,
                (unsigned long long) worker.requests());
    return 0;
}

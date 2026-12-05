// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The image link's transport on the loopback, no GPU and no model:
//
//   net_image_test
//
// net_frame.hpp's wire precisions (exact for FP32, the IEEE roundings for FP16 and BF16), frames of another protocol
// or version refused, arrays in many chunks with and without zstd; the shard cache's streamed writes; a synthetic
// safetensors file cut into layer shards, each read back as a safetensors file of its own; and an image helper's
// session over 127.0.0.1, plain and with TLS pairing: Info, Ping, Stats, a Load whose shards are sent the first time
// and taken from the cache the next (a damaged one sent again), Runs through a stage (bit for bit in FP32, the
// largest error in FP16 and BF16 printed), a stage's error, a helper that goes away during a Run.
#include "strata/core/blob_store.hpp"
#include "strata/core/net_frame.hpp"
#include "strata/core/net_listener.hpp"
#include "strata/core/net_tls.hpp"
#include "strata/image/net_image.hpp"
#include "strata/image/safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

namespace cn = strata::core::net;
namespace inet = strata::image::net;
namespace fs = std::filesystem;
using strata::platform::TcpSocket;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

float bits_f(uint32_t x) { float f; std::memcpy(&f, &x, 4); return f; }

/// A connected pair of sockets on the loopback.
bool socket_pair(TcpSocket& a, TcpSocket& b) {
    TcpSocket l;
    uint16_t port = 0;
    std::string err;
    if (!strata::platform::tcp_listen("127.0.0.1", 0, l, port, err)) return false;
    bool ok = false;
    std::thread t([&] { ok = strata::platform::tcp_accept(l, b, err); });
    const bool c = strata::platform::tcp_connect("127.0.0.1", port, a, err, 3000);
    t.join();
    return c && ok;
}

/// A safetensors file: a non-layer tensor, the layers' tensors interleaved across the file, and metadata.
void write_safetensors(const fs::path& p, int layers, std::vector<std::pair<std::string, std::vector<uint8_t>>>& tensors) {
    std::mt19937 rng(7);
    tensors.clear();
    tensors.push_back({"wte.weight", std::vector<uint8_t>(1000)});
    for (int pass = 0; pass < 2; ++pass)
        for (int l = 0; l < layers; ++l)
            tensors.push_back({"model.layers." + std::to_string(l) + (pass == 0 ? ".attn.weight" : ".mlp.weight"),
                               std::vector<uint8_t>((size_t) (64 + 32 * l + 8 * pass))});
    tensors.push_back({"model.layers_norm.weight", std::vector<uint8_t>(16)});   // not a layer's: its name only begins so
    for (auto& [n, b] : tensors) for (uint8_t& x : b) x = (uint8_t) rng();
    std::string json = "{\"__metadata__\":{\"config\":\"{\\\"a\\\": 1}\"}";
    uint64_t off = 0;
    for (auto& [n, b] : tensors) {
        json += ",\"" + n + "\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(b.size()) + "],\"data_offsets\":[" +
                std::to_string(off) + "," + std::to_string(off + b.size()) + "]}";
        off += b.size();
    }
    json += "}";
    std::ofstream f(p, std::ios::binary);
    const uint64_t hn = json.size();
    f.write(reinterpret_cast<const char*>(&hn), 8);
    f.write(json.data(), (std::streamsize) json.size());
    for (auto& [n, b] : tensors) f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}

/// An image helper on a thread: its listener, cache and session; the stage is y = 2x + 1 (or an error / a drop).
struct Helper {
    strata::core::BlobStore store{".shard"};
    cn::Listener listener{"image helper (test)"};
    std::atomic<bool> stop{false};
    std::thread t;
    std::atomic<int> loads{0}, releases{0};
    std::atomic<bool> drop_next{false};
    TcpSocket* live = nullptr;
    bool start(const fs::path& cache, std::shared_ptr<cn::Tls> tls) {
        std::string err;
        if (!store.open(cache, (uint64_t) 1 << 30, 0, err) || !listener.listen("127.0.0.1", 0, err)) return false;
        listener.set_tls(std::move(tls));
        inet::ImageHelperConfig cfg;
        cfg.cache = &store;
        cfg.info = [](inet::HelperInfo& i) { i.ram_free = 123u << 20; i.vram_free = 45u << 20; i.ram_gbps = 50; };
        cfg.stats = [] { return std::string("{\"cpu_pct\":1}"); };
        cfg.load = [this](const inet::LoadSpec& spec, const std::vector<fs::path>& files, inet::Loaded& out, std::string& why) {
            for (const auto& f : files) {
                try { strata::image::SafeTensors st(f.string()); }
                catch (const std::exception& e) { why = e.what(); return false; }
            }
            out.resident = spec.layer_end - spec.layer_begin;
            ++loads;
            return true;
        };
        cfg.run = [this](uint32_t stage, const std::vector<uint8_t>& meta, const std::vector<float>& in, std::vector<float>& out,
                         std::string& why) {
            if (stage == 2) { why = "stage 2 fails on purpose"; return false; }
            if (drop_next.exchange(false) && live != nullptr) { live->shutdown_both(); return false; }
            out.resize(in.size() + meta.size());
            for (size_t i = 0; i < in.size(); ++i) out[i] = 2 * in[i] + 1;
            for (size_t i = 0; i < meta.size(); ++i) out[in.size() + i] = meta[i];
            return true;
        };
        cfg.release = [this] { ++releases; };
        t = std::thread([this, cfg] {
            inet::ImageHelper h(cfg);
            listener.serve(stop, [&](TcpSocket& s) { live = &s; h.serve(s, stop); live = nullptr; });
        });
        return true;
    }
    ~Helper() {
        stop = true;
        if (t.joinable()) t.join();
    }
};

void session_checks(Helper& helper, const std::shared_ptr<cn::Tls>& tls, inet::ShardedFile& sf, const char* label) {
    std::string err;
    bool refused = false;
    char what[256];
    const auto say = [&](const char* s) { std::snprintf(what, sizeof what, "%s: %s", label, s); return what; };
    inet::HelperInfo info;
    cn::LinkSpeed link;
    check(inet::ask_helper("127.0.0.1", helper.listener.port(), tls.get(), info, &link, refused, err) &&
              info.ram_free == (123u << 20) && info.vram_free == (45u << 20) && link.rtt_ms > 0 && link.mb_s > 0,
          say("Info and the link's measure without a session"));
    inet::ImageClient c;
    check(c.connect("127.0.0.1", helper.listener.port(), tls, 3000, err, refused) && c.info().stats, say("Hello"));
    std::string st;
    check(c.stats(st, err) && st == "{\"cpu_pct\":1}", say("Stats"));
    std::vector<strata::platform::Sha256Digest> ids;
    check(sf.hashes(ids, {}, err), say("the shards' hashes"));
    inet::LoadSpec spec;
    spec.model = sf.fingerprint();
    spec.kind = (uint32_t) inet::ModelKind::test;
    spec.layer_begin = 1;
    spec.layer_end = 3;
    for (const int i : {0, 2, 3}) spec.shards.push_back({ids[(size_t) i], sf.bytes(i)});
    const int idx[3] = {0, 2, 3};
    const inet::ShardSource source = [&](uint32_t i, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return sf.read(idx[i], off, n, dst, e);
    };
    inet::Loaded got;
    uint64_t total = 0;
    for (const auto& s : spec.shards) total += s.bytes;
    check(c.load(spec, source, got, err) && got.fetched == total && got.resident == 2, say("a Load sends the shards"));
    check(c.load(spec, source, got, err) && got.fetched == 0, say("the next one takes them from the helper's cache"));
    {   // a damaged shard in the cache is sent again
        const fs::path p = helper.store.path(ids[2]);
        std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(-1, std::ios::end);
        f.put('X');
        f.close();
        check(c.load(spec, source, got, err) && got.fetched == spec.shards[1].bytes, say("a damaged shard is sent again"));
    }
    {   // a source that names another shard's bytes is refused by the helper
        inet::LoadSpec bad = spec;
        bad.shards[0].id[0] ^= 1;
        check(!c.load(bad, source, got, err) && err.find("not the one it named") != std::string::npos,
              say("bytes that are not the shard named are refused"));
        check(c.connect("127.0.0.1", helper.listener.port(), tls, 3000, err, refused) && c.load(spec, source, got, err),
              say("a new session after a failed Load"));
    }
    // Runs
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 3.f);
    const int64_t n = 3 * 1000 * 1000 + 17;   // several chunks in every precision
    std::vector<float> x((size_t) n), y((size_t) n + 3);
    for (float& v : x) v = nd(rng);
    x[0] = 70000.f;   // past FP16's range
    x[1] = 1e-6f;     // an FP16 subnormal
    const std::vector<uint8_t> meta = {5, 6, 7};
    for (const cn::Wire w : {cn::Wire::F32, cn::Wire::F16, cn::Wire::BF16})
        for (const bool z : {false, true}) {
            inet::RunStats rs;
            const bool ok = c.run(1, meta, x.data(), n, y.data(), n + 3, w, z, err, &rs);
            double max_abs = 0, max_rel = 0;
            bool exact = ok && y[(size_t) n] == 5 && y[(size_t) n + 2] == 7;
            for (int64_t i = 1; ok && i < n; ++i) {   // x[0] overflows FP16 on the way: checked below
                const double ref = 2.0 * (double) x[(size_t) i] + 1.0;
                const double d = std::fabs((double) y[(size_t) i] - ref);
                max_abs = std::max(max_abs, d);
                max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(ref)));   // relative, absolute below 1
                if (w == cn::Wire::F32 && y[(size_t) i] != 2 * x[(size_t) i] + 1) exact = false;
            }
            std::snprintf(what, sizeof what, "%s: a Run in %s%s", label, cn::wire_name(w), z ? " with zstd" : "");
            check(exact, what);
            if (w == cn::Wire::F32) {
                check(y[0] == 2 * x[0] + 1, "FP32: exact");
            } else {
                std::printf("%s: %s%s: max abs error %.3g, max rel error %.3g (sent %.1f MB of %.1f MB raw, %.1f ms)\n",
                            label, cn::wire_name(w), z ? "+zstd" : "", max_abs, max_rel, rs.sent / 1e6,
                            (double) n * cn::wire_size(w) / 1e6, rs.ms);
                check(max_rel < (w == cn::Wire::F16 ? 2e-3 : 1.6e-2), "FP16 / BF16 within their rounding");
                check(w == cn::Wire::BF16 ? std::fabs(y[0] - 140001.f) < 1100.f : std::isinf(y[0]),
                      "70000: BF16 keeps it, FP16 overflows to infinity");
            }
        }
    check(!c.run(2, meta, x.data(), 10, y.data(), 13, cn::Wire::F32, false, err) && err.find("on purpose") != std::string::npos,
          say("a stage's error comes back"));
    check(c.run(1, meta, x.data(), 10, y.data(), 13, cn::Wire::F32, false, err), say("and the session goes on"));
    check(!c.run(1, meta, x.data(), 10, y.data(), 99, cn::Wire::F32, false, err), say("an output of another size is an error"));
    const int before = helper.releases;
    check(c.release(err) && helper.releases == before + 1, say("Release"));
    // the helper goes away during a Run: the host's call returns, and a new session works
    helper.drop_next = true;
    const auto t0 = std::chrono::steady_clock::now();
    check(!c.run(1, meta, x.data(), 10, y.data(), 13, cn::Wire::F32, false, err), say("a helper gone during a Run fails it"));
    check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), say("at once"));
    check(c.connect("127.0.0.1", helper.listener.port(), tls, 3000, err, refused) &&
              c.run(1, meta, x.data(), 10, y.data(), 13, cn::Wire::F32, false, err),
          say("a new session after it"));
    c.close();
}
}  // namespace

int main() {
    std::string err;
    const fs::path dir = fs::temp_directory_path() / ("xestrata-net-image-test-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);

    // ---- the wire precisions
    {
        const float v[] = {0.f, -0.f, 1.f, -2.5f, 65504.f, 65520.f, 1e-5f, 5.96e-8f, 2.9e-8f, 3e-8f, 1.f / 3.f,
                           bits_f(0x7f800000u), bits_f(0xff800000u), bits_f(0x7fc00001u), 3.4e38f};
        const int n = (int) (sizeof v / sizeof v[0]);
        uint8_t h[64], b[64];
        float back[32];
        cn::to_wire(v, n, cn::Wire::F16, h);
        uint16_t hb[32];
        std::memcpy(hb, h, (size_t) n * 2);
        check(hb[0] == 0 && hb[1] == 0x8000 && hb[2] == 0x3c00 && hb[3] == 0xc100 && hb[4] == 0x7bff && hb[5] == 0x7c00,
              "FP16: zero, signs, max, and 65520 rounds to infinity");
        check(hb[7] == 0x0001 && hb[8] == 0 && hb[9] == 0x0001, "FP16: the smallest subnormal, and the tie below it to even");
        check(hb[11] == 0x7c00 && hb[12] == 0xfc00 && (hb[13] & 0x7c00) == 0x7c00 && (hb[13] & 0x3ff) != 0 && hb[14] == 0x7c00,
              "FP16: infinities and NaN");
        cn::from_wire(h, n, cn::Wire::F16, back);
        check(back[2] == 1.f && back[4] == 65504.f && std::isinf(back[5]) && std::isnan(back[13]) && back[7] == bits_f(0x33800000u),
              "FP16 back to FP32");
        cn::to_wire(v, n, cn::Wire::BF16, b);
        cn::from_wire(b, n, cn::Wire::BF16, back);
        check(back[2] == 1.f && back[3] == -2.5f && back[14] > 3.3e38f && std::isnan(back[13]) && std::isinf(back[11]),
              "BF16 round trip");
        // every FP16 value survives FP16 -> FP32 -> FP16 (the vector path and the scalar tail alike)
        std::vector<uint16_t> all(65536), again(65536);
        for (int i = 0; i < 65536; ++i) all[(size_t) i] = (uint16_t) i;
        std::vector<float> f(65536);
        cn::from_wire(reinterpret_cast<const uint8_t*>(all.data()), 65536, cn::Wire::F16, f.data());
        cn::to_wire(f.data(), 65536, cn::Wire::F16, reinterpret_cast<uint8_t*>(again.data()));
        bool same = true;
        for (int i = 0; i < 65536; ++i) {
            const bool nan = (i & 0x7c00) == 0x7c00 && (i & 0x3ff) != 0;
            if (!nan && again[(size_t) i] != all[(size_t) i]) same = false;
        }
        check(same, "every FP16 value round-trips");
        cn::Wire w;
        check(cn::parse_wire("fp16", w) && w == cn::Wire::F16 && cn::parse_wire("bf16", w) && cn::parse_wire("fp32", w) &&
                  !cn::parse_wire("int8", w),
              "parse_wire");
    }

    // ---- frames
    {
        TcpSocket a, b;
        check(socket_pair(a, b), "a loopback pair");
        const cn::Framer one(0x31313131u, 3, "protocol one"), other(0x32323232u, 3, "protocol two"), newer(0x31313131u, 4, "protocol one");
        std::vector<uint8_t> buf, got;
        cn::FrameHeader h;
        cn::Framer::begin(buf);
        cn::put<uint32_t>(buf, 42);
        check(one.send(a, buf, 7, 9, err) && one.recv(b, h, got, err) && h.type == 7 && h.tag == 9 && got.size() == 4,
              "a frame");
        cn::Framer::begin(buf);
        check(other.send(a, buf, 1, 0, err) && !one.recv(b, h, got, err) && err.find("bad magic") != std::string::npos,
              "another protocol's frame is refused");
        TcpSocket c, d;
        check(socket_pair(c, d), "a second pair");
        cn::Framer::begin(buf);
        check(newer.send(c, buf, 1, 0, err) && !one.recv(d, h, got, err) && err.find("version 4") != std::string::npos,
              "another version is refused, and named");
        TcpSocket e, g;
        check(socket_pair(e, g), "a third pair");
        cn::FrameHeader big{0x31313131u, 3, 1, 0, cn::kFrameMaxPayload + 1};
        check(e.send_all(&big, 16, err) && !one.recv(g, h, got, err), "an oversized frame is refused before it is read");
    }

    // ---- arrays: chunks, zstd, raw
    {
        TcpSocket a, b;
        check(socket_pair(a, b), "a pair for arrays");
        const cn::Framer f(0x41414141u, 1, "arrays");
        std::vector<float> x(1000003);
        std::mt19937 rng(3);
        for (size_t i = 0; i < x.size(); ++i) x[i] = i < 500000 ? 0.f : std::uniform_real_distribution<float>(-1, 1)(rng);
        std::vector<float> y(x.size());
        cn::ArrayStats sa, sb;
        std::thread t([&] { cn::send_array(f, a, 5, 1, x.data(), (int64_t) x.size(), cn::Wire::F32, true, err, &sa, 100000); });
        std::string e2;
        check(cn::recv_array(f, b, 5, y.data(), (int64_t) y.size(), cn::Wire::F32, e2, &sb) && y == x, "an array in many chunks");
        t.join();
        check(sa.chunks == 41 && sa.sent < sa.raw && sb.sent == sa.sent, "the zero chunks compressed, the others raw");
        std::vector<uint8_t> raw(12345), back(raw.size());
        for (uint8_t& v : raw) v = (uint8_t) rng();
        std::thread t2([&] { cn::send_array(f, a, 6, 1, raw.data(), (int64_t) raw.size(), cn::Wire::Raw, false, err, nullptr, 1000); });
        check(cn::recv_array(f, b, 6, back.data(), (int64_t) back.size(), cn::Wire::Raw, e2) && back == raw, "raw bytes");
        t2.join();
        std::thread t3([&] { cn::send_array(f, a, 6, 1, raw.data(), 0, cn::Wire::Raw, false, err); });
        check(cn::recv_array(f, b, 6, back.data(), 0, cn::Wire::Raw, e2), "an empty array");
        t3.join();
        std::thread t4([&] { cn::send_array(f, a, 6, 1, x.data(), 10, cn::Wire::F16, false, err); });
        check(!cn::recv_array(f, b, 6, y.data(), 10, cn::Wire::F32, e2), "another precision than expected is refused");
        t4.join();
    }

    // ---- the cache's streamed writes
    {
        strata::core::BlobStore s(".shard");
        check(s.open(dir / "cache", (uint64_t) 1 << 30, 0, err), "a cache");
        std::vector<uint8_t> data(300000);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 7);
        const auto id = strata::platform::sha256(data.data(), data.size());
        strata::core::BlobStore::Writer w;
        check(s.path(id).empty(), "nothing there yet");
        check(s.begin_write(id, data.size(), w) && w.append(data.data(), 1000) && w.append(data.data() + 1000, data.size() - 1000) &&
                  w.finish() && !s.path(id).empty() && s.path(id).extension() == ".shard",
              "a blob written in pieces");
        bool mismatch = false;
        auto other = id;
        other[0] ^= 1;
        check(s.begin_write(other, data.size(), w) && w.append(data.data(), data.size()) && !w.finish(&mismatch) && mismatch &&
                  s.path(other).empty(),
              "bytes that are not their name's are not kept");
        check(s.begin_write(other, data.size(), w) && w.append(data.data(), 10) && !w.finish() && s.path(other).empty(),
              "a short blob is not kept");
        check(s.begin_write(other, 5, w) && !w.append(data.data(), 6), "more than announced is refused");
        w.abandon();
        size_t parts = 0;
        for (const auto& e : fs::recursive_directory_iterator(dir / "cache")) parts += e.path().extension() == ".part";
        check(parts == 0, "no pieces left behind");
    }

    // ---- shards
    std::vector<std::pair<std::string, std::vector<uint8_t>>> tensors;
    const fs::path model = dir / "model.safetensors";
    write_safetensors(model, 4, tensors);
    inet::ShardedFile sf;
    check(sf.open(model.string(), "model.layers.", 4, err), "the file cut into shards");
    {
        size_t seen = 0;
        for (int i = 0; i <= 4; ++i) {
            std::vector<uint8_t> bytes(sf.bytes(i));
            check(sf.read(i, 0, bytes.size(), bytes.data(), err), "a shard read whole");
            const fs::path p = dir / ("shard" + std::to_string(i) + ".safetensors");
            std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
            strata::image::SafeTensors st(p.string());
            check(st.meta("config") == "{\"a\": 1}", "each shard keeps the metadata");
            check(st.data_base() % 8 == 0, "its data 8-byte aligned");
            for (const auto& [name, t] : st.tensors()) {
                const auto it = std::find_if(tensors.begin(), tensors.end(), [&](const auto& x) { return x.first == name; });
                const bool mine = i == 0 ? name.rfind("model.layers.", 0) != 0 || name == "model.layers_norm.weight"
                                         : name.rfind("model.layers." + std::to_string(i - 1) + ".", 0) == 0;
                check(it != tensors.end() && mine, "a tensor in its own shard");
                check(it != tensors.end() && std::equal(it->second.begin(), it->second.end(), bytes.begin() + (std::ptrdiff_t) (st.data_base() + t.begin)) &&
                          t.end - t.begin == it->second.size(),
                      "its bytes as the file has them");
                ++seen;
            }
        }
        check(seen == tensors.size(), "every tensor in one shard");
        std::vector<uint8_t> mid(50), whole(sf.bytes(2));
        const size_t tail = whole.size() - 60;
        check(sf.read(2, 0, whole.size(), whole.data(), err) && sf.read(2, 30, 50, mid.data(), err) &&
                  std::equal(mid.begin(), mid.end(), whole.begin() + 30) && sf.read(2, tail, 50, mid.data(), err) &&
                  std::equal(mid.begin(), mid.end(), whole.begin() + (std::ptrdiff_t) tail),
              "reads from the middle (the header, the data)");
        check(!sf.read(2, whole.size() - 1, 2, mid.data(), err), "a read past the shard");
        std::vector<strata::platform::Sha256Digest> h1, h2;
        check(sf.hashes(h1, dir / "hashes", err) && sf.hashes(h2, dir / "hashes", err) && h1 == h2 &&
                  h1[2] == strata::platform::sha256(whole.data(), whole.size()),
              "the shards' hashes, and their cache");
        inet::ShardedFile too_few;
        check(!too_few.open(model.string(), "model.layers.", 3, err), "a layer past the count is refused");
    }

    // ---- an image helper's session, plain
    {
        Helper h;
        check(h.start(dir / "helper-plain", nullptr), "a plain helper");
        session_checks(h, nullptr, sf, "plain");
    }
    // ---- and with TLS: the machine's pairing
    if (cn::Tls::available()) {
        auto th = cn::Tls::open(dir / "tls-helper", err), tc = cn::Tls::open(dir / "tls-host", err),
             tx = cn::Tls::open(dir / "tls-stranger", err);
        check(th && tc && tx, "keys");
        Helper h;
        check(h.start(dir / "helper-tls", th), "a TLS helper");
        std::string code, name;
        check(th->offer(10, code, err) && tc->pair("127.0.0.1", h.listener.port(), code, name, err),
              "the host pairs with the image helper's port");
        bool refused = false;
        inet::ImageClient c;
        check(!c.connect("127.0.0.1", h.listener.port(), tx, 3000, err, refused) && refused, "a stranger is refused");
        check(!c.connect("127.0.0.1", h.listener.port(), nullptr, 3000, err, refused), "a host without TLS gets nothing");
        session_checks(h, tc, sf, "tls");
    } else {
        std::printf("net_image_test: TLS not built: its cases skipped\n");
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
    if (failures == 0) std::printf("net_image_test: all passed\n");
    return failures == 0 ? 0 : 1;
}

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Routed experts on another machine over TCP: see include/strata/core/net_experts.hpp.
//
// Wire format (all little-endian; every message is a 16-byte header and `bytes` of payload):
//
//   header   u32 magic "XNEX" | u16 version | u16 type | u32 window | u32 bytes
//   Hello    u32 n_embd | u32 n_layers | u32 n_expert | u32 flags (bit 0: the layers follow) | u8[32] layout (zeros: not
//            compared) | n_layers x { i32 gate | i32 up | i32 down (ggml types) | u32 n_ff }      host -> worker
//   HelloOk  u32 n_embd | u32 n_layers | u32 n_expert | u32 threads | held bitmap | u64 ram_free | u64 vram_free |
//            u32 flags (bit 0: no model files, AskHashes and AskBlob come during a Hold; bit 1: it answers Stats)
//                                                                                            worker -> host
//   Request  u32 layer | u32 n_tok | u32 n_entries | u8 x_elem | u8 out_elem | u16 flags (bit 0: reply per entry;
//            bits 8-15: the activation type, with x_elem Act)
//            n_entries x { u16 tok | u16 expert | f32 weight } | n_tok rows of x_elem             host -> worker
//            (F32 / F16: n_embd values; Act: act_row_bytes of the layer's activation format)
//   Result   u32 layer | u32 n_tok | u8 out_elem | u8 reply | u8[2] 0 | f32 worker_ms
//            reply 0: n_tok x n_embd x out_elem (weighted sums); reply 1: n_entries x n_embd x out_elem (rows)
//                                                                                            worker -> host
//   Hold     u32 count | count x { u16 layer | u16 expert } (most wanted first)           host -> worker
//   HoldOk   u32 held | held bitmap (as HelloOk's) | u64 ram_used | u64 vram_used | u64 ram_free | u64 vram_free |
//            optional: bitmap of those its GPUs hold
//                                                                                            worker -> host
//   Verify   u32 count | count x { u16 layer | u16 expert }                                host -> worker
//   VerifyOk count x u8[32] (SHA-256 of the expert's blob as the worker holds it)          worker -> host
//   during a Hold, from a worker without model files, any number of times before its HoldOk:
//   AskHashes u32 done | u32 planned | u32 count | count x { u16 layer | u16 expert }       worker -> host
//   Hashes   count x u8[32] (SHA-256 of the expert's blob)                                  host -> worker
//   AskBlob  u16 layer | u16 expert                                                         worker -> host
//   Blob     the expert's blob                                                              host -> worker
//   Info     (empty), before any Hello               InfoOk  u64 ram_free | u64 vram_free | u32 threads | u32 flags (bit 0:
//            no model files)                                                                 host -> worker -> host
//   Ping     u32 reply bytes | anything          Pong   that many bytes                     host -> worker -> host
//   Stats    (empty), to a worker whose HelloOk set flag bit 1    StatsOk  UTF-8 JSON (the machine's load now:
//            machine_stats.hpp)                                                              host -> worker -> host
//   Error    UTF-8 text                                                                     either way
//   Bye      (empty)                                                                        host -> worker
//
// The window number is the host's, counted per request, and the reply carries it back: a reply that is not the
// request in flight is refused, so two windows in flight (--pipeline-windows 2) can tell their replies apart.
#include "strata/core/net_experts.hpp"

#include "ggml.h"
#include "strata/platform/env.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/canon_expert.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/kernels/swiglu_clamp.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <numeric>
#include <system_error>

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#  error "the wire format is little-endian and net_experts.cpp copies fields as they are"
#endif

namespace strata::core::net {

namespace {

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

constexpr size_t kHeader = 16;
constexpr uint32_t kMaxPayload = 64u << 20;
constexpr uint32_t kMaxPong = 1u << 20;
constexpr uint32_t kMaxAsk = 4096;        // experts in one AskHashes

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Header {
    uint32_t magic = kMagic;
    uint16_t version = kVersion;
    uint16_t type = 0;
    uint32_t window = 0;
    uint32_t bytes = 0;
};
static_assert(sizeof(Header) == kHeader, "the header is 16 bytes on the wire");

template <class T>
void put(std::vector<uint8_t>& b, T v) {
    const size_t o = b.size();
    b.resize(o + sizeof v);
    std::memcpy(&b[o], &v, sizeof v);
}

struct Reader {
    const uint8_t* p;
    size_t n;
    size_t o = 0;
    template <class T>
    bool get(T& v) {
        if (o + sizeof v > n) return false;
        std::memcpy(&v, p + o, sizeof v);
        o += sizeof v;
        return true;
    }
    const uint8_t* take(size_t k) {
        if (o + k > n) return nullptr;
        const uint8_t* r = p + o;
        o += k;
        return r;
    }
};

size_t elem_bytes(Elem e) { return e == Elem::F16 ? 2 : 4; }
bool valid_elem(uint8_t e) { return e == (uint8_t) Elem::F32 || e == (uint8_t) Elem::F16; }

void put_memory(std::vector<uint8_t>& out, const WorkerConfig& cfg) {
    uint64_t ram = 0, vram = 0;
    if (cfg.memory) cfg.memory(ram, vram);
    put<uint64_t>(out, ram);
    put<uint64_t>(out, vram);
}

/// A message in `buf`: header first (type, window), payload after kHeader bytes.  begin_msg() leaves room for the
/// header; finish_msg() fills it once the payload's size is known.
void begin_msg(std::vector<uint8_t>& buf) { buf.assign(kHeader, 0); }
void finish_msg(std::vector<uint8_t>& buf, Msg type, uint32_t window) {
    Header h;
    h.type = (uint16_t) type;
    h.window = window;
    h.bytes = (uint32_t) (buf.size() - kHeader);
    std::memcpy(buf.data(), &h, kHeader);
}

bool send_msg(platform::TcpSocket& s, std::vector<uint8_t>& buf, Msg type, uint32_t window, std::string& err) {
    finish_msg(buf, type, window);
    return s.send_all(buf.data(), buf.size(), err);
}

bool send_error(platform::TcpSocket& s, uint32_t window, const std::string& text) {
    std::vector<uint8_t> b;
    begin_msg(b);
    b.insert(b.end(), text.begin(), text.end());
    std::string ignored;
    return send_msg(s, b, Msg::Error, window, ignored);
}

/// Reads one message: the header, then the payload into `payload`.  False with `err` on a failure or a bad header.
bool recv_msg(platform::TcpSocket& s, Header& h, std::vector<uint8_t>& payload, std::string& err) {
    if (!s.recv_all(&h, kHeader, err)) return false;
    if (h.magic != kMagic) { err = "not an Icarus expert link (bad magic)"; return false; }
    if (h.version != kVersion) {
        err = "protocol version " + std::to_string(h.version) + ", this build speaks " + std::to_string(kVersion);
        return false;
    }
    if (h.bytes > kMaxPayload) { err = "message of " + std::to_string(h.bytes) + " bytes refused"; return false; }
    payload.resize(h.bytes);
    return h.bytes == 0 || s.recv_all(payload.data(), h.bytes, err);
}

void to_half(const float* src, uint8_t* dst, int64_t n) { ggml_fp32_to_fp16_row(src, (ggml_fp16_t*) dst, n); }
void from_half(const uint8_t* src, float* dst, int64_t n) { ggml_fp16_to_fp32_row((const ggml_fp16_t*) src, dst, n); }

}  // namespace

bool act_wire_ok(const cpu::NativeFmt& f) {
    if (f.had_gu || cpu::canon_layer(f) || f.gu_type == 42 || f.gu_act < 0) return false;
    if (f.gu_act != GGML_TYPE_Q8_K && f.gu_act != GGML_TYPE_Q8_0 && f.gu_act != GGML_TYPE_Q8_1) return false;
    return act_row_bytes(f) <= cpu::kNativeActBytes;
}

size_t act_row_bytes(const cpu::NativeFmt& f) { return ggml_row_size((ggml_type) f.gu_act, f.n_embd); }

void act_to_float(const cpu::NativeFmt& f, const uint8_t* row, float* x) {
    const int64_t n = f.n_embd;
    if (f.gu_act == GGML_TYPE_Q8_K) {          // { f32 d | i8 qs[256] | i16 bsums[16] }
        for (int64_t b = 0; b < n / 256; ++b, row += 4 + 256 + 32) {
            float d;
            std::memcpy(&d, row, 4);
            for (int i = 0; i < 256; ++i) x[b * 256 + i] = d * (float) (int8_t) row[4 + i];
        }
        return;
    }
    const size_t head = f.gu_act == GGML_TYPE_Q8_1 ? 4 : 2;   // Q8_1 { f16 d | f16 s | i8 qs[32] }, Q8_0 { f16 d | ... }
    for (int64_t b = 0; b < n / 32; ++b, row += head + 32) {
        ggml_fp16_t h;
        std::memcpy(&h, row, 2);
        const float d = ggml_fp16_to_fp32(h);
        for (int i = 0; i < 32; ++i) x[b * 32 + i] = d * (float) (int8_t) row[head + i];
    }
}

platform::Sha256Digest layout_fingerprint(const std::vector<cpu::NativeFmt>& fmt) {
    platform::Sha256 h;
    for (const cpu::NativeFmt& f : fmt) {
        const int64_t v[8] = {f.gu_type, f.up_type, f.d_type, f.n_embd, f.n_ff, (int64_t) f.up_off, (int64_t) f.down_off,
                              (int64_t) f.bytes};
        h.update(v, sizeof v);
    }
    return h.finish();
}

size_t same_layers(const std::vector<cpu::NativeFmt>& a, const std::vector<cpu::NativeFmt>& b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && layout_fingerprint({a[n]}) == layout_fingerprint({b[n]})) ++n;
    return n;
}

bool layout_wire_ok(const std::vector<cpu::NativeFmt>& fmt, std::string& why) {
    for (const cpu::NativeFmt& f : fmt)
        if (f.had_block != 0 || f.r1q2 || f.gu_colscale != nullptr) {
            why = "its experts are folded, rotated or latent";
            return false;
        }
    return !fmt.empty();
}

void accumulate_rows(float* acc, const float* row, float w, int64_t n) {
    for (int64_t i = 0; i < n; ++i) acc[i] += w * row[i];
}

// ===================================================== Client =====================================================

bool Client::connect(const std::string& host, uint16_t port, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
                     std::string& err, const platform::Sha256Digest* layout, int timeout_ms,
                     const std::vector<cpu::NativeFmt>* fmt) {
    close();
    refused_ = false;
    if (!platform::tcp_connect(host, port, sock_, err, timeout_ms)) return false;
    if (tls_ != nullptr && !tls_->connect(sock_, timeout_ms, err, refused_)) { drop(); return false; }
    sock_.set_timeout(timeout_ms);
    sock_.set_keepalive(20);
    begin_msg(tx_);
    put<uint32_t>(tx_, n_embd);
    put<uint32_t>(tx_, n_layers);
    put<uint32_t>(tx_, n_expert);
    const bool layers = fmt != nullptr && layout != nullptr && fmt->size() == n_layers;
    const float swiglu_lim = strata::kernels::expert_swiglu_limit();
    const float relu_lim = strata::kernels::expert_relu_clamp();
    const bool clamps = layers && (swiglu_lim > 0.0f || relu_lim > 0.0f);
    put<uint32_t>(tx_, (layers ? 1u : 0u) | (clamps ? 2u : 0u));
    const platform::Sha256Digest none{};
    for (const uint8_t b : layout != nullptr ? *layout : none) put<uint8_t>(tx_, b);
    for (size_t l = 0; layers && l < fmt->size(); ++l) {
        const cpu::NativeFmt& f = (*fmt)[l];
        put<int32_t>(tx_, f.no_gate ? -1 : f.gu_type);
        put<int32_t>(tx_, f.up_type);
        put<int32_t>(tx_, f.d_type);
        put<uint32_t>(tx_, (uint32_t) f.n_ff);
    }
    if (clamps) {
        put<float>(tx_, swiglu_lim);
        put<float>(tx_, relu_lim);
    }
    Header h;
    if (!send_msg(sock_, tx_, Msg::Hello, 0, err) || !recv_msg(sock_, h, rx_, err)) {
        refused_ = err.rfind("protocol version", 0) == 0 || err.rfind("not an Icarus", 0) == 0 ||
                   err.rfind("not paired", 0) == 0;
        if (tls_ == nullptr && !refused_ && err.find("timed out") == std::string::npos) {   // an encrypted link ends on a plain Hello
            err = "it closed the connection: its link is probably encrypted (leave out --net-experts-insecure, or start it "
                  "with --insecure)";
            refused_ = true;
        }
        drop();
        return false;
    }
    if (h.type == (uint16_t) Msg::Error) {
        err = "worker refused: " + std::string(rx_.begin(), rx_.end());
        refused_ = true;
        close();
        return false;
    }
    Reader r{rx_.data(), rx_.size()};
    WorkerInfo w;
    if (h.type != (uint16_t) Msg::HelloOk || !r.get(w.n_embd) || !r.get(w.n_layers) || !r.get(w.n_expert) ||
        !r.get(w.threads)) {
        err = "malformed reply to Hello";
        close();
        return false;
    }
    const size_t held_bytes = (size_t) w.n_layers * ((w.n_expert + 7) / 8);
    const uint8_t* held = r.take(held_bytes);
    if (held == nullptr) { err = "the worker's held set is cut short"; close(); return false; }
    if (w.n_embd != n_embd || w.n_layers != n_layers || w.n_expert != n_expert) {
        err = "the worker's model differs from the host's (n_embd " + std::to_string(w.n_embd) + " vs " +
              std::to_string(n_embd) + ", layers " + std::to_string(w.n_layers) + " vs " + std::to_string(n_layers) +
              ", experts " + std::to_string(w.n_expert) + " vs " + std::to_string(n_expert) + ")";
        refused_ = true;
        close();
        return false;
    }
    w.held.assign(held, held + held_bytes);
    uint32_t wflags = 0;
    if (!r.get(w.ram_free) || !r.get(w.vram_free) || !r.get(wflags)) { err = "malformed reply to Hello"; close(); return false; }
    w.streams = (wflags & 1u) != 0;
    w.stats = (wflags & 2u) != 0;
    w.bench = (wflags & 4u) != 0;
    w.parts = (wflags & 8u) != 0;
    info_ = std::move(w);
    window_ = 0;
    pending_ = false;
    sock_.set_timeout(30000);
    return true;
}

bool Client::verify(const std::vector<std::pair<int32_t, int32_t>>& pairs, std::vector<platform::Sha256Digest>& out,
                    std::string& err) {
    out.clear();
    if (!sock_.valid()) { err = "not connected"; return false; }
    if (pending_) { err = "a request is in flight"; return false; }
    begin_msg(tx_);
    put<uint32_t>(tx_, (uint32_t) pairs.size());
    for (const auto& [l, e] : pairs) {
        put<uint16_t>(tx_, (uint16_t) l);
        put<uint16_t>(tx_, (uint16_t) e);
    }
    Header h;
    sock_.set_timeout(120000);   // it reads and hashes a few hundred MB
    const bool ok = send_msg(sock_, tx_, Msg::Verify, 0, err) && recv_msg(sock_, h, rx_, err);
    sock_.set_timeout(30000);
    if (!ok) return false;
    if (h.type == (uint16_t) Msg::Error) { err = "worker: " + std::string(rx_.begin(), rx_.end()); return false; }
    if (h.type != (uint16_t) Msg::VerifyOk || rx_.size() != pairs.size() * 32) { err = "malformed reply to Verify"; return false; }
    out.resize(pairs.size());
    if (!pairs.empty()) std::memcpy(out.data(), rx_.data(), rx_.size());
    return true;
}

bool Client::stats(std::string& out, std::string& err) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    if (pending_) { err = "a request is in flight"; return false; }
    if (!info_.stats) { err = "the worker does not report its load"; return false; }
    sock_.set_timeout(3000);
    begin_msg(tx_);
    Header h;
    const bool ok = send_msg(sock_, tx_, Msg::Stats, 0, err) && recv_msg(sock_, h, rx_, err);
    sock_.set_timeout(30000);
    if (!ok) return false;
    if (h.type != (uint16_t) Msg::StatsOk || rx_.size() > 4096) { err = "malformed reply to Stats"; return false; }
    out.assign(rx_.begin(), rx_.end());
    return true;
}

bool Client::bench(const std::vector<uint32_t>& layers, std::vector<float>& ms_per_expert, std::string& err) {
    ms_per_expert.clear();
    if (!sock_.valid()) { err = "not connected"; return false; }
    if (pending_) { err = "a request is in flight"; return false; }
    if (!info_.bench) { err = "the worker does not support Bench"; return false; }
    if (layers.empty()) return true;
    begin_msg(tx_);
    put<uint32_t>(tx_, (uint32_t) layers.size());
    for (uint32_t l : layers) put<uint32_t>(tx_, l);
    Header h;
    sock_.set_timeout(30000);
    const bool ok = send_msg(sock_, tx_, Msg::Bench, 0, err) && recv_msg(sock_, h, rx_, err);
    if (!ok) return false;
    if (h.type == (uint16_t) Msg::Error) { err = "worker: " + std::string(rx_.begin(), rx_.end()); return false; }
    Reader r{rx_.data(), rx_.size()};
    uint32_t count = 0;
    if (h.type != (uint16_t) Msg::BenchOk || !r.get(count) || count != layers.size()) {
        err = "malformed reply to Bench";
        return false;
    }
    ms_per_expert.resize(count);
    for (uint32_t i = 0; i < count; ++i)
        if (!r.get(ms_per_expert[i])) { err = "malformed reply to Bench"; return false; }
    return true;
}

bool Client::measure(LinkSpeed& out, int pings, size_t bytes, int timeout_ms, std::string& err) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    if (pending_) { err = "a request is in flight"; return false; }
    sock_.set_timeout(timeout_ms);
    const auto ping = [&](size_t payload, uint32_t back, double& ms) {
        const auto t0 = Clock::now();
        begin_msg(tx_);
        put<uint32_t>(tx_, back);
        tx_.resize(tx_.size() + payload, 0);
        Header h;
        if (!send_msg(sock_, tx_, Msg::Ping, 0, err) || !recv_msg(sock_, h, rx_, err)) return false;
        if (h.type != (uint16_t) Msg::Pong || rx_.size() != back) { err = "malformed reply to Ping"; return false; }
        ms = ms_since(t0);
        return true;
    };
    std::vector<double> t((size_t) std::max(1, pings));
    bool ok = true;
    for (double& ms : t) if (!(ok = ok && ping(3000, 3000, ms))) break;
    if (ok) {
        std::nth_element(t.begin(), t.begin() + (std::ptrdiff_t) (t.size() / 2), t.end());
        out.rtt_ms = t[t.size() / 2];
        double ms = 0;
        if (bytes > 0 && (ok = ping(bytes, 0, ms))) out.mb_s = (double) bytes / 1e3 / std::max(0.001, ms);
    }
    sock_.set_timeout(30000);
    return ok;
}

bool Client::hold(const std::vector<std::pair<int32_t, int32_t>>& want, std::string& err, const HoldServer* serve) {
    hold_sent_ = 0;
    if (!sock_.valid()) { err = "not connected"; return false; }
    if (pending_) { err = "a request is in flight"; return false; }
    begin_msg(tx_);
    put<uint32_t>(tx_, (uint32_t) want.size());
    for (const auto& [l, e] : want) {
        if (l < 0 || l >= (int32_t) info_.n_layers || e < 0 || e >= (int32_t) info_.n_expert) {
            err = "Hold: pair out of range";
            return false;
        }
        put<uint16_t>(tx_, (uint16_t) l);
        put<uint16_t>(tx_, (uint16_t) e);
    }
    Header h;
    sock_.set_timeout(600000);   // it reads tens of GB from its disk
    bool sent = send_msg(sock_, tx_, Msg::Hold, 0, err) && recv_msg(sock_, h, rx_, err);
    // a worker without model files asks for what it does not have; the last message is its HoldOk (or Error)
    std::vector<std::pair<int32_t, int32_t>> pairs;
    std::vector<platform::Sha256Digest> ids;
    std::vector<uint8_t> bytes;
    while (sent && (h.type == (uint16_t) Msg::AskHashes || h.type == (uint16_t) Msg::AskBlob)) {
        Reader q{rx_.data(), rx_.size()};
        const bool hashes = h.type == (uint16_t) Msg::AskHashes;
        uint32_t done = 0, planned = 0, count = 1;
        sent = !hashes || (q.get(done) && q.get(planned) && q.get(count) && count <= kMaxAsk);
        pairs.resize(sent ? count : 0);
        for (auto& [l, e] : pairs) {
            uint16_t a = 0, b = 0;
            sent = sent && q.get(a) && q.get(b) && a < info_.n_layers && b < info_.n_expert;
            l = a;
            e = b;
        }
        if (!sent) { err = "malformed question during Hold"; break; }
        if (serve == nullptr || !serve->hashes || !serve->blob) {
            err = "the worker has no model files and this host does not send its experts";
            sent = false;
            break;
        }
        begin_msg(tx_);
        if (hashes) {
            if (serve->progress) serve->progress(done, planned, hold_sent_);
            if (!serve->hashes(pairs, ids) || ids.size() != pairs.size()) { err = "this host could not read its experts"; sent = false; break; }
            for (const auto& d : ids) tx_.insert(tx_.end(), d.begin(), d.end());
        } else {
            if (!serve->blob(pairs[0].first, pairs[0].second, bytes)) { err = "this host could not read an expert"; sent = false; break; }
            tx_.insert(tx_.end(), bytes.begin(), bytes.end());
            hold_sent_ += bytes.size();
        }
        sent = send_msg(sock_, tx_, hashes ? Msg::Hashes : Msg::Blob, 0, err) && recv_msg(sock_, h, rx_, err);
    }
    sock_.set_timeout(30000);
    if (!sent) { drop(); return false; }   // out of step: nothing more can be asked on it
    if (h.type == (uint16_t) Msg::Error) { err = "worker: " + std::string(rx_.begin(), rx_.end()); return false; }
    Reader r{rx_.data(), rx_.size()};
    uint32_t held = 0;
    const size_t held_bytes = (size_t) info_.n_layers * ((info_.n_expert + 7) / 8);
    const uint8_t* bits = nullptr;
    if (h.type != (uint16_t) Msg::HoldOk || !r.get(held) || (bits = r.take(held_bytes)) == nullptr) {
        err = "malformed reply to Hold";
        return false;
    }
    info_.held.assign(bits, bits + held_bytes);
    HeldMemory m;
    if (!r.get(m.ram_used) || !r.get(m.vram_used) || !r.get(m.ram_free) || !r.get(m.vram_free)) {
        err = "malformed reply to Hold";
        return false;
    }
    held_mem_ = m;
    const uint8_t* const dev = r.take(held_bytes);   // a worker from before it, or without a GPU: not there
    on_device_.assign(dev != nullptr ? dev : bits, dev != nullptr ? dev + held_bytes : bits);
    return true;
}

void Client::close() {
    if (sock_.valid() && !pending_) {
        begin_msg(tx_);
        std::string ignored;
        send_msg(sock_, tx_, Msg::Bye, 0, ignored);
    }
    sock_.close();
    pending_ = false;
}

bool Client::begin(int64_t layer, const float* x, int64_t n_tok, const Entry* entries, int64_t n_entries, Elem x_elem,
                   Elem out_elem, std::string& err, Reply reply) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    if (pending_) { err = "a request is already in flight"; return false; }
    if (layer < 0 || layer >= (int64_t) info_.n_layers) { err = "layer out of range"; return false; }
    if (n_tok <= 0 || n_tok > (int64_t) kMaxTokens || n_entries < 0 ||
        n_entries > n_tok * (int64_t) kMaxEntriesPerToken) {
        err = "request of " + std::to_string(n_tok) + " tokens and " + std::to_string(n_entries) + " entries refused";
        return false;
    }
    const bool twice = info_.parts && info_.n_layers % 2 == 0 && layer < (int64_t) info_.n_layers / 2;
    bool parts = false;
    for (int64_t i = 0; i < n_entries; ++i) {
        const bool part = entries[i].expert >= info_.n_expert;
        if (entries[i].tok >= n_tok || entries[i].expert >= info_.n_expert * (twice ? 2u : 1u)) { err = "entry out of range"; return false; }
        parts = parts || part;
    }
    const auto t0 = Clock::now();
    const int64_t H = info_.n_embd;
    begin_msg(tx_);
    put<uint32_t>(tx_, (uint32_t) layer);
    put<uint32_t>(tx_, (uint32_t) n_tok);
    put<uint32_t>(tx_, (uint32_t) n_entries);
    put<uint8_t>(tx_, (uint8_t) x_elem);
    put<uint8_t>(tx_, (uint8_t) out_elem);
    if (x_elem == Elem::Act && !act_ok(layer)) { err = "layer " + std::to_string(layer) + ": no Act inputs"; return false; }
    put<uint16_t>(tx_, (uint16_t) ((reply == Reply::Rows ? 1 : 0) | (parts ? kPartsFlag : 0) |
                                   (x_elem == Elem::Act ? (unsigned) fmt_[(size_t) layer].gu_act << 8 : 0u)));
    for (int64_t i = 0; i < n_entries; ++i) {
        put<uint16_t>(tx_, entries[i].tok);
        put<uint16_t>(tx_, entries[i].expert);
        put<float>(tx_, entries[i].weight);
    }
    const size_t o = tx_.size();
    if (x_elem == Elem::Act) {   // each row as the worker's CPU kernels take it: quantized once, here
        const cpu::NativeFmt& f = fmt_[(size_t) layer];
        const size_t rb = act_row_bytes(f);
        tx_.resize(o + (size_t) n_tok * rb);
        static thread_local cpu::NativeAct a;
        for (int64_t t = 0; t < n_tok; ++t) {
            cpu::native_quant_act(f, x + t * H, a.bytes);
            std::memcpy(tx_.data() + o + (size_t) t * rb, a.bytes, rb);
        }
    } else {
        tx_.resize(o + (size_t) (n_tok * H) * elem_bytes(x_elem));
        if (x_elem == Elem::F16) to_half(x, tx_.data() + o, n_tok * H);
        else std::memcpy(tx_.data() + o, x, (size_t) (n_tok * H) * sizeof(float));
    }
    ++window_;
    if (!send_msg(sock_, tx_, Msg::Request, window_, err)) return false;
    sent_ += tx_.size();
    ++requests_;
    pending_ = true;
    pending_tok_ = n_tok;
    pending_entries_ = n_entries;
    pending_reply_ = reply;
    pending_out_ = out_elem;
    pending_layer_ = (uint32_t) layer;
    ms_begin_ += ms_since(t0);
    return true;
}

bool Client::finish(float* partial, std::string& err) {
    if (!pending_) { err = "no request in flight"; return false; }
    const auto t0 = Clock::now();
    Header h;
    pending_ = false;
    // the reply is usually a fraction of a millisecond away (a layer's experts over a LAN): polled for up to 4x the
    // recent waits (2 to 10 ms) before the receive blocks.  A reply that came after the poll had stopped reached this
    // thread 0.8-1.5 ms later than a polled one (Ornith 2-PC, RX 9070 XT host and RTX 4060 laptop worker over 1 GbE,
    // both clocks traced, 2026-12-09; the earlier bound of 1.5x the waits, 50 us to 2 ms, left 8% of the waits to it).
    // XESTRATA_NET_SPIN=0: it blocks at once.
    static const bool spin_on = [] { const char* v = strata::env_get("NET_SPIN"); return v == nullptr || v[0] != '0'; }();
    if (spin_on) sock_.set_spin_us((int) std::clamp(wait_ema_us_ * 4.0, 2000.0, 10000.0));
    const bool got = recv_msg(sock_, h, rx_, err);
    sock_.set_spin_us(0);
    if (!got) return false;
    wait_ema_us_ = 0.9 * wait_ema_us_ + 0.1 * std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    received_ += kHeader + rx_.size();
    if (h.type == (uint16_t) Msg::Error) { err = "worker: " + std::string(rx_.begin(), rx_.end()); return false; }
    if (h.type != (uint16_t) Msg::Result || h.window != window_) {
        err = "reply is not the request in flight (window " + std::to_string(h.window) + ", expected " +
              std::to_string(window_) + ")";
        return false;
    }
    Reader r{rx_.data(), rx_.size()};
    uint32_t layer = 0, n_tok = 0;
    uint8_t oe = 0, rep = 0, pad[2];
    float worker_ms = 0;
    if (!r.get(layer) || !r.get(n_tok) || !r.get(oe) || !r.get(rep) || !r.get(pad[0]) || !r.get(pad[1]) ||
        !r.get(worker_ms) || layer != pending_layer_ || (int64_t) n_tok != pending_tok_ || !valid_elem(oe) ||
        oe != (uint8_t) pending_out_ || rep != (uint8_t) pending_reply_) {
        err = "malformed Result";
        return false;
    }
    const int64_t H = info_.n_embd;
    const int64_t n_rows = pending_reply_ == Reply::Rows ? pending_entries_ : (int64_t) n_tok;
    const uint8_t* rows = r.take((size_t) (n_rows * H) * elem_bytes((Elem) oe));
    if (rows == nullptr) { err = "the Result's rows are cut short"; return false; }
    if (r.o != r.n) { err = "the Result runs past its rows"; return false; }   // a reply of another request's shape
    if (oe == (uint8_t) Elem::F16) from_half(rows, partial, n_rows * H);
    else std::memcpy(partial, rows, (size_t) (n_rows * H) * sizeof(float));
    worker_ms_ += last_worker_ms_ = worker_ms;
    ms_wait_ += ms_since(t0);
    return true;
}

bool ask_machine(const std::string& host, uint16_t port, Tls* tls, MachineInfo& out, LinkSpeed* link, bool& refused,
                 std::string& err) {
    refused = false;
    platform::TcpSocket s;
    if (!platform::tcp_connect(host, port, s, err, 4000)) return false;
    if (tls != nullptr && !tls->connect(s, 5000, err, refused)) return false;
    s.set_timeout(5000);
    std::vector<uint8_t> tx, rx;
    Header h;
    const auto ask = [&](Msg m, size_t payload, uint32_t back) {
        begin_msg(tx);
        if (m == Msg::Ping) put<uint32_t>(tx, back);
        tx.resize(tx.size() + payload, 0);
        return send_msg(s, tx, m, 0, err) && recv_msg(s, h, rx, err);
    };
    if (!ask(Msg::Info, 0, 0)) { refused = err.rfind("not paired", 0) == 0; return false; }
    Reader r{rx.data(), rx.size()};
    uint32_t flags = 0;
    if (h.type != (uint16_t) Msg::InfoOk || !r.get(out.ram_free) || !r.get(out.vram_free) || !r.get(out.threads) || !r.get(flags)) {
        err = h.type == (uint16_t) Msg::Error ? std::string(rx.begin(), rx.end()) : "malformed reply to Info";
        return false;
    }
    out.streams = (flags & 1u) != 0;
    if (!r.get(out.ram_gbps) || !r.get(out.gpu_gbps)) out.ram_gbps = out.gpu_gbps = 0;   // a worker from before them
    if (link != nullptr) {
        std::vector<double> t(15);
        for (double& ms : t) {
            const auto t0 = Clock::now();
            if (!ask(Msg::Ping, 3000, 3000) || h.type != (uint16_t) Msg::Pong) return false;
            ms = ms_since(t0);
        }
        std::nth_element(t.begin(), t.begin() + 7, t.end());
        link->rtt_ms = t[7];
        const auto t0 = Clock::now();
        if (!ask(Msg::Ping, (size_t) 8 << 20, 0) || h.type != (uint16_t) Msg::Pong) return false;
        link->mb_s = (double) (8 << 20) / 1e3 / std::max(0.001, ms_since(t0));
    }
    return true;
}

// ===================================================== Worker =====================================================

bool Worker::listen(const std::string& bind_addr, uint16_t port, std::string& err) {
    if (!cfg_.blob || (!cfg_.configure && (cfg_.fmt.size() != (size_t) cfg_.n_layers || cfg_.n_layers <= 0 || cfg_.n_expert <= 0))) {
        err = "the worker's configuration is incomplete";
        return false;
    }
    return platform::tcp_listen(bind_addr, port, listener_, port_, err);
}

bool Worker::allowed(const platform::TcpSocket& s, std::string& addr) const {
    const std::string who = s.peer();
    addr = who.substr(0, who.rfind(':'));
    if (cfg_.allow.empty() || std::find(cfg_.allow.begin(), cfg_.allow.end(), addr) != cfg_.allow.end()) return true;
    std::fprintf(stderr, "icarus: expert link: %s is not allowed (--allow)\n", addr.c_str());
    return false;
}

void Worker::serve_one(platform::TcpSocket& s, const std::atomic<bool>& stop) {
    s.set_keepalive(20);      // a host that lost its power or its cable gives the worker back within a minute
    s.set_timeout(30000);     // a message once begun, and each send; an idle host is waited for without a limit
    std::string why;
    if (!handle(s, stop, why) && !why.empty() && why != "connection closed")
        std::fprintf(stderr, "icarus: expert link from %s ended: %s\n", s.peer().c_str(), why.c_str());
    if (cfg_.on_disconnect) cfg_.on_disconnect();
}

void Worker::serve(const std::atomic<bool>& stop) {
    if (cfg_.tls != nullptr) { serve_tls(stop); return; }
    while (!stop.load()) {
        if (!listener_.wait_readable(100)) continue;
        platform::TcpSocket s;
        std::string err, addr;
        if (platform::tcp_accept(listener_, s, err) && allowed(s, addr)) serve_one(s, stop);
    }
}

void Worker::serve_tls(const std::atomic<bool>& stop) {
    // the handshakes: at most 16 at once, 4 from one address (a host may have an engine, its retry and setup's check), 5 s each; what is over that is closed at once
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, int> per;
    int running = 0;
    std::deque<platform::TcpSocket> ready;   // paired hosts waiting for their turn
    std::thread door([&] {
        while (!stop.load()) {
            if (!listener_.wait_readable(100)) continue;
            auto s = std::make_shared<platform::TcpSocket>();
            std::string err, addr;
            if (!platform::tcp_accept(listener_, *s, err) || !allowed(*s, addr)) continue;
            {
                const std::lock_guard<std::mutex> lock(mu);
                if (running >= 16 || per[addr] >= 4) continue;
                ++running;
                ++per[addr];
            }
            const auto shake = [&, s, addr] {
                std::string why;
                const Tls::Peer p = cfg_.tls->accept(*s, 5000, why);
                if (p == Tls::Peer::paired) std::fprintf(stderr, "icarus: paired with the host %s (%s)\n", why.c_str(), addr.c_str());
                if (p == Tls::Peer::failed) std::fprintf(stderr, "icarus: expert link: %s turned away: %s\n", addr.c_str(), why.c_str());
                const std::lock_guard<std::mutex> lock(mu);
                if (p == Tls::Peer::host && ready.size() < 4) ready.push_back(std::move(*s));
                --running;
                if (--per[addr] == 0) per.erase(addr);
                cv.notify_all();
            };
            try {
                std::thread(shake).detach();   // counted in `running`, which the end of this function waits for
            } catch (const std::system_error&) {
                const std::lock_guard<std::mutex> lock(mu);
                --running;
                if (--per[addr] == 0) per.erase(addr);
            }
        }
    });
    while (!stop.load()) {
        platform::TcpSocket s;
        {
            std::unique_lock<std::mutex> lock(mu);
            if (!cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return !ready.empty(); })) continue;
            s = std::move(ready.front());
            ready.pop_front();
        }
        serve_one(s, stop);
    }
    door.join();
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return running == 0; });
}

namespace {
/// The host at the other end of a Hold.
class SocketBlobs final : public HostBlobs {
public:
    explicit SocketBlobs(platform::TcpSocket& s) : s_(s) {}
    bool broken = false;
    bool hashes(const std::vector<std::pair<int32_t, int32_t>>& pairs, uint32_t done, uint32_t planned,
                std::vector<platform::Sha256Digest>& out, std::string& err) override {
        begin_msg(tx_);
        put<uint32_t>(tx_, done);
        put<uint32_t>(tx_, planned);
        put<uint32_t>(tx_, (uint32_t) pairs.size());
        for (const auto& [l, e] : pairs) { put<uint16_t>(tx_, (uint16_t) l); put<uint16_t>(tx_, (uint16_t) e); }
        if (!ask(Msg::AskHashes, Msg::Hashes, pairs.size() * 32, err)) return false;
        out.resize(pairs.size());
        if (!pairs.empty()) std::memcpy(out.data(), rx_.data(), rx_.size());
        return true;
    }
    bool blob(int64_t layer, int64_t expert, uint8_t* dst, size_t n, std::string& err) override {
        begin_msg(tx_);
        put<uint16_t>(tx_, (uint16_t) layer);
        put<uint16_t>(tx_, (uint16_t) expert);
        if (!ask(Msg::AskBlob, Msg::Blob, n, err)) return false;
        std::memcpy(dst, rx_.data(), n);
        return true;
    }

private:
    bool ask(Msg q, Msg a, size_t n, std::string& err) {
        if (broken) { err = "the link to the host is gone"; return false; }
        Header h;
        if (!send_msg(s_, tx_, q, 0, err) || !recv_msg(s_, h, rx_, err)) { broken = true; return false; }
        if (h.type == (uint16_t) a && rx_.size() == n) return true;
        err = "malformed answer from the host";
        broken = true;
        return false;
    }
    platform::TcpSocket& s_;
    std::vector<uint8_t> tx_, rx_;
};
}  // namespace

bool Worker::take_layout(const uint8_t* p, size_t n, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
                         uint32_t flags, const uint8_t* fingerprint, std::string& err) {
    const bool has_clamps = (flags & 2u) != 0;
    const size_t want_n = (size_t) n_layers * 16 + (has_clamps ? 8u : 0u);
    // the numbers come from the network: each one in its range before anything is sized by it
    if (n_embd == 0 || n_embd > 65536 || n_layers == 0 || n_layers > 4096 || n_expert == 0 || n_expert > 65535 ||
        n != want_n) {
        err = "this worker has no model files, and the host's layout is missing or malformed";
        return false;
    }
    Reader r{p, n};
    std::vector<cpu::NativeFmt> fmt((size_t) n_layers);
    for (cpu::NativeFmt& f : fmt) {
        int32_t gate = 0, up = 0, down = 0;
        uint32_t ff = 0;
        r.get(gate);
        r.get(up);
        r.get(down);
        r.get(ff);
        const bool no_gate = gate < 0;
        const int32_t gt = no_gate ? up : gate;
        // a type outside ggml's table, or one it has removed (a block of no size), would be read past or divided by
        const auto known = [](int32_t t) {
            return cpu::tq_supported(t) || (t >= 0 && t < GGML_TYPE_COUNT && ggml_blck_size((ggml_type) t) > 0 &&
                                            ggml_type_size((ggml_type) t) > 0);
        };
        if (!known(gt) || !known(up) || !known(down) || ff == 0 || ff > cpu::kNativeMaxFF) {
            err = "the host's layout is out of range";
            return false;
        }
        if (!cpu::native_fmt(gt, down, n_embd, ff, f, err, up, no_gate)) return false;
        if (f.act_bytes > cpu::kNativeActBytes || f.h_bytes > cpu::kNativeHBytes || f.bytes + 64 > kMaxPayload) {
            err = "the host's experts are larger than this worker takes";
            return false;
        }
    }
    float swiglu_lim = 0.0f, relu_lim = 0.0f;
    if (has_clamps) {
        r.get(swiglu_lim);
        r.get(relu_lim);
    }
    const platform::Sha256Digest mine = layout_fingerprint(fmt);
    if (std::memcmp(mine.data(), fingerprint, 32) != 0) {
        err = "this worker lays the host's expert formats out differently (another build?)";
        return false;
    }
    strata::kernels::expert_swiglu_set_limit(swiglu_lim);
    strata::kernels::expert_relu_set_clamp(relu_lim);
    if (!cfg_.configure(fmt, n_expert, err)) return false;
    cfg_.fmt = std::move(fmt);
    cfg_.n_layers = (int) n_layers;
    cfg_.n_expert = (int) n_expert;
    return true;
}

bool Worker::handle(platform::TcpSocket& s, const std::atomic<bool>& stop, std::string& err) {
    std::vector<uint8_t> in, out;
    std::vector<float> x, partial;
    std::vector<Entry> entries;
    int64_t H = cfg_.fmt.empty() ? 0 : cfg_.fmt[0].n_embd;
    platform::Sha256Digest layout = layout_fingerprint(cfg_.fmt);
    bool greeted = false;
    bool mid_window = false;
    double gap_ema_us = 400.0;
    Clock::time_point last_reply{};
    static const bool worker_spin = [] {
        const char* v = strata::env_get("NET_WORKER_SPIN");
        return v == nullptr || v[0] != '0';
    }();
    // XESTRATA_NET_WORKER_AWAKE_MS=N: look for the next request for N ms before sleeping.  A processor whose clock drops
    // between requests computes the next one several times slower (E3-1240 v5, powersave: 4.7 ms an expert against 0.9)
    static const int awake_us = [] {
        const char* v = strata::env_get("NET_WORKER_AWAKE_MS");
        return v == nullptr ? 0 : 1000 * (int) std::clamp(std::strtol(v, nullptr, 10), 0L, 10000L);
    }();
    const auto opened = Clock::now();
    while (!stop.load()) {
        int spin_us = 0;
        if (mid_window && worker_spin) {
            spin_us = (int) std::clamp(gap_ema_us * 1.5, 100.0, 2000.0);
            const auto deadline = Clock::now() + std::chrono::microseconds(std::max(spin_us, awake_us));
            bool ready = false;
            while (!stop.load()) {
                if (s.wait_readable(0)) { ready = true; break; }
                if (Clock::now() >= deadline) break;
            }
            if (ready) {
                const double gap_us = std::chrono::duration<double, std::micro>(Clock::now() - last_reply).count();
                if (gap_us < 10000.0) gap_ema_us = 0.9 * gap_ema_us + 0.1 * gap_us;
            } else {
                mid_window = false;   // fell past active inter-layer window: drop to blocking wait
                spin_us = 0;
            }
        }
        if (spin_us == 0 && !s.wait_readable(100)) {
            if (greeted || ms_since(opened) < 5000) continue;
            err = "no Hello within 5 s";   // it would keep other hosts out
            return false;
        }
        Header h;
        if (spin_us > 0) s.set_spin_us(spin_us);
        const bool got = recv_msg(s, h, in, err);
        if (spin_us > 0) s.set_spin_us(0);
        if (!got) {
            if (err != "connection closed") send_error(s, 0, err);
            return false;
        }
        mid_window = false;
        Reader r{in.data(), in.size()};
        if (h.type == (uint16_t) Msg::Bye) return true;
        if (h.type == (uint16_t) Msg::Hello) {
            uint32_t n_embd = 0, n_layers = 0, n_expert = 0, flags = 0;
            const uint8_t* lp = nullptr;
            if (!r.get(n_embd) || !r.get(n_layers) || !r.get(n_expert) || !r.get(flags) || (lp = r.take(32)) == nullptr) {
                err = "malformed Hello";
                send_error(s, h.window, err);
                return false;
            }
            if (cfg_.configure) {
                if (greeted) { err = "a second Hello"; send_error(s, h.window, err); return false; }
                if ((flags & 1u) == 0 || !take_layout(r.p + r.o, r.n - r.o, n_embd, n_layers, n_expert, flags, lp, err)) {
                    if (err.empty()) err = "this worker has no model files, and the host's experts cannot be sent to it";
                    send_error(s, h.window, err);
                    return false;
                }
                H = n_embd;
                layout = layout_fingerprint(cfg_.fmt);
            }
            if ((int64_t) n_embd != H || (int) n_layers != cfg_.n_layers || (int) n_expert != cfg_.n_expert) {
                err = "the host's model (n_embd " + std::to_string(n_embd) + ", layers " + std::to_string(n_layers) +
                      ", experts " + std::to_string(n_expert) + ") is not this worker's (" + std::to_string(H) + ", " +
                      std::to_string(cfg_.n_layers) + ", " + std::to_string(cfg_.n_expert) + ")";
                send_error(s, h.window, err);
                return false;
            }
            if (std::any_of(lp, lp + 32, [](uint8_t b) { return b != 0; }) && std::memcmp(lp, layout.data(), 32) != 0) {
                err = "the host's model has the same shape but other tensor types: another quantization";
                send_error(s, h.window, err);
                return false;
            }
            greeted = true;
            begin_msg(out);
            put<uint32_t>(out, (uint32_t) H);
            put<uint32_t>(out, (uint32_t) cfg_.n_layers);
            put<uint32_t>(out, (uint32_t) cfg_.n_expert);
            put<uint32_t>(out, (uint32_t) pool_.size());
            const size_t row = ((size_t) cfg_.n_expert + 7) / 8;
            const size_t o = out.size();
            out.resize(o + (size_t) cfg_.n_layers * row, 0);
            for (int l = 0; l < cfg_.n_layers; ++l)
                for (int e = 0; e < cfg_.n_expert; ++e) {
                    const bool held = cfg_.holds ? cfg_.holds(l, e) : cfg_.blob(l, e) != nullptr;
                    if (held) out[o + (size_t) l * row + (size_t) (e >> 3)] |= (uint8_t) (1u << (e & 7));
                }
            put_memory(out, cfg_);
            put<uint32_t>(out, (cfg_.configure ? 1u : 0u) | (cfg_.stats ? 2u : 0u) | 4u |
                              (cfg_.accel == nullptr ? 8u : 0u));
            if (!send_msg(s, out, Msg::HelloOk, h.window, err)) return false;
            continue;
        }
        if (h.type == (uint16_t) Msg::Info) {
            begin_msg(out);
            put_memory(out, cfg_);
            put<uint32_t>(out, (uint32_t) pool_.size());
            put<uint32_t>(out, cfg_.configure ? 1 : 0);
            put<float>(out, cfg_.ram_gbps);
            put<float>(out, cfg_.gpu_gbps);
            if (!send_msg(s, out, Msg::InfoOk, h.window, err)) return false;
            continue;
        }
        // (a Ping before the Hello too: setup measures the link without naming a model)
        if (!greeted && h.type != (uint16_t) Msg::Ping) { err = "a Hello comes first"; send_error(s, h.window, err); return false; }
        if (h.type == (uint16_t) Msg::Ping) {
            uint32_t back = 0;
            if (!r.get(back) || back > kMaxPong) { err = "malformed Ping"; send_error(s, h.window, err); return false; }
            begin_msg(out);
            out.resize(out.size() + back, 0);
            if (!send_msg(s, out, Msg::Pong, h.window, err)) return false;
            continue;
        }
        if (h.type == (uint16_t) Msg::Stats && cfg_.stats) {
            const std::string text = cfg_.stats();
            begin_msg(out);
            out.insert(out.end(), text.begin(), text.end());
            if (!send_msg(s, out, Msg::StatsOk, h.window, err)) return false;
            continue;
        }
        if (h.type == (uint16_t) Msg::Bench) {
            uint32_t count = 0;
            bool ok = r.get(count) && count <= (uint32_t) cfg_.n_layers;
            std::vector<uint32_t> blayers(ok ? count : 0);
            for (uint32_t i = 0; ok && i < count; ++i)
                if (!r.get(blayers[i]) || blayers[i] >= (uint32_t) cfg_.n_layers) ok = false;
            if (!ok) { send_error(s, h.window, "malformed Bench"); continue; }
            begin_msg(out);
            put<uint32_t>(out, count);
            for (uint32_t l : blayers) {
                const cpu::NativeFmt* const other = cfg_.held_fmt ? cfg_.held_fmt(l, -1) : nullptr;
                const cpu::NativeFmt& f = other != nullptr ? *other : cfg_.fmt[l];
                const int kN = std::clamp<int>((int) ((20ull << 20) / std::max<size_t>(1, f.bytes)), 4, 8);
                std::vector<uint8_t> arena((size_t) kN * f.bytes, 1);
                std::memset(arena.data(), 0, arena.size());
                std::vector<float> bx((size_t) f.n_embd, 0.25f);
                std::vector<float> bo((size_t) kN * (size_t) f.n_embd, 0.0f);
                cpu::NativeAct ba;
                cpu::native_quant_act(f, bx.data(), ba.bytes);
                std::vector<cpu::ExpertJobMulti> bjobs((size_t) kN);
                for (int j = 0; j < kN; ++j) {
                    bjobs[(size_t) j].blob = arena.data() + (size_t) j * f.bytes;
                    bjobs[(size_t) j].nt = 1;
                    bjobs[(size_t) j].nact[0] = ba.bytes;
                    bjobs[(size_t) j].out[0] = bo.data() + (size_t) j * (size_t) f.n_embd;
                }
                pool_.run_split_multi_native(f, bjobs.data(), kN);   // warmup
                constexpr int kReps = 2;
                const auto bt0 = Clock::now();
                for (int rep = 0; rep < kReps; ++rep) pool_.run_split_multi_native(f, bjobs.data(), kN);
                const float ms = (float) (ms_since(bt0) / (double) (kReps * kN));
                put<float>(out, ms);
            }
            if (!send_msg(s, out, Msg::BenchOk, h.window, err)) return false;
            continue;
        }
        if (h.type == (uint16_t) Msg::Verify) {
            uint32_t count = 0;
            bool ok = r.get(count) && count <= 4096;
            begin_msg(out);
            std::vector<uint8_t> held;
            std::string why = "malformed Verify";
            for (uint32_t i = 0; ok && i < count; ++i) {
                uint16_t l = 0, e = 0;
                if (!r.get(l) || !r.get(e) || l >= cfg_.n_layers || e >= cfg_.n_expert) { ok = false; break; }
                const size_t bytes = cfg_.fmt[l].bytes;
                platform::Sha256Digest d;
                if (cfg_.held_digest && cfg_.held_digest(l, e, d)) {
                } else if (cfg_.held_copy && cfg_.held_copy(l, e, held) && held.size() == bytes) {
                    d = platform::sha256(held.data(), bytes);
                } else {
                    const int32_t id = e;
                    if (cfg_.begin_layer) cfg_.begin_layer(l, &id, 1);
                    const uint8_t* b = cfg_.blob(l, e);
                    if (b == nullptr) { ok = false; why = "Verify: an expert this worker does not hold"; break; }
                    d = platform::sha256(b, bytes);
                }
                out.insert(out.end(), d.begin(), d.end());
            }
            if (!ok) { send_error(s, h.window, why); continue; }
            if (!send_msg(s, out, Msg::VerifyOk, h.window, err)) return false;
            continue;
        }
        if (h.type == (uint16_t) Msg::Hold) {
            uint32_t count = 0;
            if (!r.get(count) || (size_t) count > (size_t) cfg_.n_layers * (size_t) cfg_.n_expert) {
                err = "malformed Hold";
                send_error(s, h.window, err);
                return false;
            }
            std::vector<std::pair<int32_t, int32_t>> want((size_t) count);
            for (auto& [l, e] : want) {
                uint16_t a = 0, b = 0;
                if (!r.get(a) || !r.get(b) || a >= cfg_.n_layers || b >= cfg_.n_expert) {
                    err = "malformed Hold";
                    send_error(s, h.window, err);
                    return false;
                }
                l = a;
                e = b;
            }
            std::string why;
            if (!cfg_.assign) {
                send_error(s, h.window, "this worker serves a fixed set of experts (no Hold)");
                continue;
            }
            SocketBlobs from(s);
            s.set_timeout(120000);   // the host may read what it sends from a slow disk
            const bool loaded = cfg_.assign(want, from, why);
            s.set_timeout(30000);
            if (from.broken) { err = "Hold: " + why; send_error(s, h.window, err); return false; }
            if (!loaded) {
                send_error(s, h.window, "Hold: " + why);
                continue;
            }
            begin_msg(out);
            const size_t row = ((size_t) cfg_.n_expert + 7) / 8;
            put<uint32_t>(out, 0);
            const size_t o = out.size();
            out.resize(o + (size_t) cfg_.n_layers * row, 0);
            uint32_t held = 0;
            for (int l = 0; l < cfg_.n_layers; ++l)
                for (int e = 0; e < cfg_.n_expert; ++e)
                    if (cfg_.holds ? cfg_.holds(l, e) : cfg_.blob(l, e) != nullptr) {
                        out[o + (size_t) l * row + (size_t) (e >> 3)] |= (uint8_t) (1u << (e & 7));
                        ++held;
                    }
            std::memcpy(out.data() + kHeader, &held, sizeof held);
            uint64_t ram_used = 0, vram_used = 0;
            if (cfg_.slice_bytes) cfg_.slice_bytes(ram_used, vram_used);
            put<uint64_t>(out, ram_used);
            put<uint64_t>(out, vram_used);
            put_memory(out, cfg_);
            if (cfg_.on_device) {
                const size_t d = out.size();
                out.resize(d + (size_t) cfg_.n_layers * row, 0);
                for (int l = 0; l < cfg_.n_layers; ++l)
                    for (int e = 0; e < cfg_.n_expert; ++e)
                        if (cfg_.on_device(l, e)) out[d + (size_t) l * row + (size_t) (e >> 3)] |= (uint8_t) (1u << (e & 7));
            }
            if (!send_msg(s, out, Msg::HoldOk, h.window, err)) return false;
            continue;
        }
        if (h.type != (uint16_t) Msg::Request) {
            err = "unexpected message type " + std::to_string(h.type);
            send_error(s, h.window, err);
            return false;
        }
        uint32_t layer = 0, n_tok = 0, n_entries = 0;
        uint8_t xe = 0, oe = 0;
        uint16_t flags = 0;
        if (!r.get(layer) || !r.get(n_tok) || !r.get(n_entries) || !r.get(xe) || !r.get(oe) || !r.get(flags) ||
            (int) layer >= cfg_.n_layers || n_tok == 0 || n_tok > kMaxTokens ||
            n_entries > n_tok * kMaxEntriesPerToken || !(valid_elem(xe) || xe == (uint8_t) Elem::Act) ||
            !valid_elem(oe)) {
            err = "malformed Request";
            send_error(s, h.window, err);
            return false;
        }
        entries.resize(n_entries);
        const bool parts = (flags & kPartsFlag) != 0;
        // (the parts read the activation quantized for the whole experts: the same format)
        if (parts && (cfg_.accel != nullptr || cfg_.n_layers % 2 != 0 || (int) layer >= cfg_.n_layers / 2 ||
                      cfg_.fmt[layer].gu_act != cfg_.fmt[layer + (uint32_t) cfg_.n_layers / 2].gu_act)) {
            err = "a Request for parts this worker does not have";
            send_error(s, h.window, err);
            return false;
        }
        for (uint32_t i = 0; i < n_entries; ++i)
            if (!r.get(entries[i].tok) || !r.get(entries[i].expert) || !r.get(entries[i].weight) ||
                entries[i].tok >= n_tok || entries[i].expert >= (uint32_t) cfg_.n_expert * (parts ? 2u : 1u)) {
                err = "malformed Request entry";
                send_error(s, h.window, err);
                return false;
            }
        const bool act = xe == (uint8_t) Elem::Act;
        const cpu::NativeFmt& lf = cfg_.fmt[layer];
        if (act && (!act_wire_ok(lf) || (int) (flags >> 8) != lf.gu_act)) {
            err = "layer " + std::to_string(layer) + ": the host's activation format is not this worker's";
            send_error(s, h.window, err);
            return false;
        }
        const size_t row_bytes = act ? act_row_bytes(lf) : (size_t) H * elem_bytes((Elem) xe);
        const uint8_t* xb = r.take((size_t) n_tok * row_bytes);
        if (xb == nullptr || r.o != r.n) {
            err = "malformed Request rows";
            send_error(s, h.window, err);
            return false;
        }
        x.resize((size_t) ((int64_t) n_tok * H));
        if (act) {   // floats only for a device beside the pool (the CPU takes the bytes as they are)
            if (cfg_.accel != nullptr)
                for (uint32_t t = 0; t < n_tok; ++t) act_to_float(lf, xb + (size_t) t * row_bytes, x.data() + (size_t) t * H);
        } else if (xe == (uint8_t) Elem::F16) {
            from_half(xb, x.data(), (int64_t) n_tok * H);
        } else {
            std::memcpy(x.data(), xb, x.size() * sizeof(float));
        }

        const auto t0 = Clock::now();
        std::string cerr;
        const bool per_entry = (flags & 1u) != 0;
        if (!compute(layer, n_tok, x.data(), act ? xb : nullptr, entries, partial, per_entry, cerr)) {
            send_error(s, h.window, cerr);
            err = cerr;
            return false;
        }
        const float worker_ms = (float) ms_since(t0);

        begin_msg(out);
        put<uint32_t>(out, layer);
        put<uint32_t>(out, n_tok);
        put<uint8_t>(out, oe);
        put<uint8_t>(out, per_entry ? 1 : 0);
        put<uint8_t>(out, 0);
        put<uint8_t>(out, 0);
        put<float>(out, worker_ms);
        const size_t o = out.size();
        out.resize(o + partial.size() * elem_bytes((Elem) oe));
        if (oe == (uint8_t) Elem::F16) to_half(partial.data(), out.data() + o, (int64_t) partial.size());
        else std::memcpy(out.data() + o, partial.data(), partial.size() * sizeof(float));
        if (!send_msg(s, out, Msg::Result, h.window, err)) return false;
        ++requests_;
        mid_window = (int) layer + 1 < cfg_.n_layers;
        last_reply = Clock::now();
    }
    return true;
}

bool Worker::compute(uint32_t layer, int64_t n_tok, const float* x, const uint8_t* act, const std::vector<Entry>& entries,
                     std::vector<float>& partial, bool per_entry, std::string& err) {
    const cpu::NativeFmt& f = cfg_.fmt[layer];
    const int64_t H = f.n_embd;
    const int64_t ne = (int64_t) entries.size();
    act_.resize((size_t) n_tok);
    if (act != nullptr) {   // the host quantized them as native_quant_act would here
        const size_t rb = act_row_bytes(f);
        for (int64_t t = 0; t < n_tok; ++t) std::memcpy(act_[(size_t) t].bytes, act + (size_t) t * rb, rb);
    } else {
        for (int64_t t = 0; t < n_tok; ++t) cpu::native_quant_act(f, x + t * H, act_[(size_t) t].bytes);
    }
    rows_.resize((size_t) (ne * H));

    // A device beside the pool takes the entries it holds first, and computes them while the pool does the others.
    claimed_.assign((size_t) ne, 0);
    bool accel_pending = false;
    if (cfg_.accel != nullptr && ne > 0) {
        if (!cfg_.accel->begin(layer, x, n_tok, entries.data(), ne, claimed_.data(), err)) return false;
        accel_pending = true;
    }

    // The entries of one expert run together (one read of its blob serves all of them), at most MAXT to a job.
    std::vector<int32_t> order;
    order.reserve((size_t) ne);
    for (int64_t i = 0; i < ne; ++i) if (!claimed_[(size_t) i]) order.push_back((int32_t) i);
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return entries[(size_t) a].expert < entries[(size_t) b].expert; });
    const int64_t nc = (int64_t) order.size();   // the entries left for the CPU
    jobs_.clear();
    zc_fmts_.clear();
    zc_fmts_.reserve((size_t) nc);
    const int32_t E = cfg_.n_expert;
    if (cfg_.begin_layer) {
        std::vector<int32_t> ids, part_ids;
        ids.reserve((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            const int32_t e = entries[(size_t) i].expert;
            if (e < E) ids.push_back(e);
            else part_ids.push_back(e - E);
        }
        cfg_.begin_layer(layer, ids.data(), (int64_t) ids.size());
        if (!part_ids.empty()) cfg_.begin_layer(layer + (uint32_t) cfg_.n_layers / 2, part_ids.data(), (int64_t) part_ids.size());
    }
    size_t whole_jobs = 0;   // the parts' jobs come after them (an expert's number + E), in their own layer's format
    const uint32_t asked_layer = layer;
    for (int64_t i = 0; i < nc;) {
        const uint16_t asked = entries[(size_t) order[(size_t) i]].expert;
        const bool is_part = asked >= E;
        const uint16_t e = (uint16_t) (is_part ? asked - E : asked);
        layer = is_part ? asked_layer + (uint32_t) cfg_.n_layers / 2 : asked_layer;
        const cpu::NativeFmt& f = cfg_.fmt[layer];
        const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
        const bool zc = f.tail_off == 0 && cfg_.blob_roles && cfg_.blob_roles(layer, e, zp);
        const uint8_t* zbase = f.no_gate ? zp[1] : zp[0];
        const uint8_t* blob = zc ? zbase : cfg_.blob(layer, e);
        if (blob == nullptr) {
            err = "layer " + std::to_string(layer) + " expert " + std::to_string(e) + " is not held by this worker";
            return false;
        }
        const cpu::NativeFmt* job_fmt = !zc && cfg_.held_fmt ? cfg_.held_fmt(layer, e) : nullptr;
        if (zc) {
            cpu::NativeFmt& zf = zc_fmts_.emplace_back(f);
            zf.up_off = f.no_gate ? 0 : (size_t) ((uintptr_t) zp[1] - (uintptr_t) zbase);
            zf.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zbase);
            job_fmt = &zf;
        }
        int64_t j = i;
        while (j < nc && entries[(size_t) order[(size_t) j]].expert == asked) ++j;
        for (int64_t a = i; a < j; a += cpu::MAXT) {
            cpu::ExpertJobMulti job;
            job.blob = blob;
            job.fmt = job_fmt;
            job.nt = (int) std::min<int64_t>(cpu::MAXT, j - a);
            for (int t = 0; t < job.nt; ++t) {
                const int32_t idx = order[(size_t) (a + t)];
                job.nact[t] = act_[entries[(size_t) idx].tok].bytes;
                job.out[t] = rows_.data() + (size_t) idx * (size_t) H;
            }
            jobs_.push_back(job);
        }
        if (!is_part) whole_jobs = jobs_.size();
        i = j;
    }
    for (size_t i = 0; i < jobs_.size();) {
        const size_t end = i < whole_jobs ? whole_jobs : jobs_.size();
        const int n = (int) std::min<size_t>((size_t) cpu::ExpertPool::kMaxSplitMulti, end - i);
        pool_.run_split_multi_native(i < whole_jobs ? f : cfg_.fmt[asked_layer + (uint32_t) cfg_.n_layers / 2], jobs_.data() + i, n);
        i += (size_t) n;
    }
    if (accel_pending && !cfg_.accel->finish(rows_.data(), err)) return false;
    if (per_entry) {   // the rows as the pool wrote them, one per entry
        partial.assign(rows_.begin(), rows_.begin() + (std::ptrdiff_t) (ne * H));
        return true;
    }
    partial.assign((size_t) (n_tok * H), 0.0f);
    for (int64_t i = 0; i < ne; ++i)
        accumulate_rows(partial.data() + (int64_t) entries[(size_t) i].tok * H, rows_.data() + (size_t) i * (size_t) H,
                        entries[(size_t) i].weight, H);
    return true;
}

int net_info_main(const std::string& address) {
    const size_t colon = address.rfind(':');
    const long port = colon == std::string::npos ? 0 : std::strtol(address.c_str() + colon + 1, nullptr, 10);
    if (colon == std::string::npos || colon == 0 || port <= 0 || port > 65535) {
        std::fprintf(stderr, "usage: icarus-engine --net-info HOST:PORT\n");
        return 2;
    }
    std::string err;
    const char* plain = strata::env_get("NET_INSECURE");
    std::shared_ptr<Tls> tls;
    if (plain == nullptr || std::strcmp(plain, "1") != 0) {
        tls = Tls::open(Tls::default_dir(), err);
        if (tls == nullptr) { std::fprintf(stderr, "icarus: %s\n", err.c_str()); return 1; }
    }
    MachineInfo m;
    LinkSpeed l;
    bool refused = false;
    if (!ask_machine(address.substr(0, colon), (uint16_t) port, tls.get(), m, &l, refused, err)) {
        std::printf("%s\n", err.c_str());
        return refused ? 3 : err == "a Hello comes first" ? 5 : 4;
    }
    std::printf("{\"ram_free\": %llu, \"vram_free\": %llu, \"threads\": %u, \"streams\": %s, \"rtt_ms\": %.3f, \"mb_s\": %.0f, "
                "\"ram_gbps\": %.1f, \"gpu_gbps\": %.1f}\n",
                (unsigned long long) m.ram_free, (unsigned long long) m.vram_free, m.threads, m.streams ? "true" : "false",
                l.rtt_ms, l.mb_s, (double) m.ram_gbps, (double) m.gpu_gbps);
    return 0;
}

}  // namespace strata::core::net

namespace strata::core {

NetExperts::~NetExperts() { close(); }

void NetExperts::close() {
    if (configured_) save_speed();
    {
        const std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
        next_.interrupt();   // a Hold it may be waiting for
    }
    cv_.notify_all();
    if (watch_.joinable()) watch_.join();   // it may start or join the retries: first
    if (retry_.joinable()) retry_.join();
    next_.close();
    client_.close();
    configured_ = false;
}

bool NetExperts::connect_to(net::Client& c, std::string& err, int timeout_ms) const {
    if (!c.connect(host_, port_, (uint32_t) n_embd_, n_layers_, n_expert_, err, have_layout_ ? &layout_ : nullptr, timeout_ms,
                   send_layout_ ? &fmt_ : nullptr))
        return false;
    if (part_of_ > 0 && !c.info().parts) {
        err = "it does not take parts of experts (XESTRATA_NET_PARTS): an older icarus-net-worker, or one that uses a GPU";
        c.drop();
        return false;
    }
    if (act_inputs_) c.set_formats(fmt_);
    return true;
}

bool NetExperts::open(const std::string& host, uint16_t port, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
                      bool fp16_rows, std::string& err, bool insecure) {
    fp16_ = fp16_rows;
    n_embd_ = n_embd;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    host_ = host;
    port_ = port;
    pending_ = false;
    stop_ = ready_ = false;
    // the inputs in the layers' activation formats (the expert layout's); XESTRATA_NET_ACT=0 sends them as FP16
    const auto& lay = strata::kernels::cpu::expert_layout();
    const char* v = strata::env_get("NET_ACT");
    have_layout_ = lay.native && !lay.mixed() && lay.fmt.size() >= n_layers;
    if (have_layout_) {
        fmt_.assign(lay.fmt.begin(), lay.fmt.begin() + n_layers);
        layout_ = net::layout_fingerprint(fmt_);
        std::string ignored;
        send_layout_ = net::layout_wire_ok(fmt_, ignored);
    }
    act_inputs_ = have_layout_ && (v == nullptr || std::strcmp(v, "0") != 0);
    if (part_of_ > 0) {   // each layer again, this worker's part of its experts
        if (!send_layout_ || 2 * n_expert > 65535) { err = "XESTRATA_NET_PARTS: this model's experts are not cut into parts"; return false; }
        part_from_.assign(n_layers, 0);
        for (uint32_t l = 0; l < n_layers; ++l) {
            const int64_t n = fmt_[l].n_ff / strata::kernels::cpu::kNativePart;
            const auto at = [&](int share) { return (n * share + part_of_ / 2) / part_of_ * strata::kernels::cpu::kNativePart; };
            strata::kernels::cpu::NativeFmt p;
            part_from_[l] = at(part_lo_);
            const int64_t end = part_hi_ == part_of_ ? fmt_[l].n_ff : at(part_hi_);
            if (!strata::kernels::cpu::native_part_fmt(fmt_[l], part_from_[l], end - part_from_[l], p, err)) return false;
            fmt_.push_back(p);
        }
        n_layers_ = 2 * n_layers;
        layout_ = net::layout_fingerprint(fmt_);
    }
    const char* plain = strata::env_get("NET_INSECURE");
    tls_ = nullptr;
    if (insecure || (plain != nullptr && std::strcmp(plain, "1") == 0)) {
        if (host != "localhost" && host.rfind("127.", 0) != 0)   // a worker of this PC: no network carries it
            std::fprintf(stderr, "icarus: WARNING: the link to the network worker is NOT encrypted and not paired "
                             "(--net-experts-insecure): anyone on the network can read what is sent.  Keep encryption on "
                             "unless the network is yours alone; it costs about 1%% of the speed\n");
    } else {
        tls_ = net::Tls::open(net::Tls::default_dir(), err);
        if (tls_ == nullptr) return false;
    }
    client_.set_tls(tls_);
    next_.set_tls(tls_);
    if (!connect_to(client_, err, 5000)) {
        if (client_.refused()) return false;
        std::fprintf(stderr, "icarus: WARNING: the network worker %s:%u does not answer (%s): this machine starts without "
                             "it and computes its experts itself, slower, until it comes\n",
                     host.c_str(), (unsigned) port, err.c_str());
        err.clear();
    }
    configured_ = true;
    state_ = client_.connected() ? "online" : "offline";
    if (std::string why; client_.connected() && !check_link(client_, true, why)) {   // assign() starts the retries
        client_.drop();
        state_ = "offline";
        std::fprintf(stderr, "icarus: WARNING: the network worker %s:%u stopped answering (%s)\n", host_.c_str(),
                     (unsigned) port_, why.c_str());
    }
    return true;
}

bool NetExperts::check_link(net::Client& c, bool speed, std::string& err) {
    net::LinkSpeed s;
    link_checked_ = std::chrono::steady_clock::now();
    if (!c.measure(s, speed ? 15 : 5, speed ? (size_t) 8 << 20 : 0, speed ? 10000 : 5000, err)) return false;
    rtt_ms_ = s.rtt_ms;
    // a token waits for dozens of round trips: at 1.5 ms each they alone cost more than a whole token does over a cable
    // (3 KB there and back on 1 GbE: 0.15 ms at the median, over Wi-Fi 5 to 26 ms, 2026-12)
    const bool slow = s.rtt_ms > (link_slow_ ? 1.0 : 1.5) || (speed && s.mb_s < 40);
    if (speed)
        std::fprintf(stderr, "icarus: the link to the network worker %s:%u: %.2f ms a round trip, %.0f MB/s\n", host_.c_str(),
                     (unsigned) port_, s.rtt_ms, s.mb_s);
    if (slow && !link_slow_)
        std::fprintf(stderr, "icarus: WARNING: the link to the network worker %s:%u is slow (%.1f ms a round trip%s): replies "
                             "will be slow too. Is one of the two machines on Wi-Fi, or a cable loose?\n", host_.c_str(),
                     (unsigned) port_, s.rtt_ms, speed ? (", " + std::to_string((int) s.mb_s) + " MB/s").c_str() : "");
    if (!slow && link_slow_ && !speed)
        std::fprintf(stderr, "icarus: the link to the network worker %s:%u is fast again (%.2f ms a round trip)\n",
                     host_.c_str(), (unsigned) port_, s.rtt_ms);
    link_slow_ = slow;
    if (configured_) state_ = slow ? "slow" : "online";
    return true;
}

bool NetExperts::hold_on(net::Client& c, std::string& err) {
    net::HoldServer serve;
    const size_t E = n_expert_;
    hashes_.resize((size_t) n_layers_ * E);
    have_hash_.resize((size_t) n_layers_ * E, 0);
    serve.blob = blob_;
    serve.hashes = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, std::vector<platform::Sha256Digest>& out) {
        // read and hashed on several threads (once a run: a worker that comes back asks again)
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        const auto work = [&] {
            std::vector<uint8_t> b;
            for (size_t i; !bad && (i = next.fetch_add(1)) < pairs.size();) {
                const size_t at = (size_t) pairs[i].first * E + (size_t) pairs[i].second;
                if (have_hash_[at]) continue;
                if (!blob_(pairs[i].first, pairs[i].second, b)) { bad = true; return; }
                hashes_[at] = platform::sha256(b.data(), b.size());
                have_hash_[at] = 1;
            }
        };
        const unsigned nt = std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u);
        std::vector<std::thread> ts;
        for (unsigned t = 1; t < nt; ++t) ts.emplace_back(work);
        work();
        for (auto& t : ts) t.join();
        if (bad) return false;
        out.clear();
        for (const auto& [l, e] : pairs) out.push_back(hashes_[(size_t) l * E + (size_t) e]);
        return true;
    };
    auto said = std::chrono::steady_clock::now();
    const auto t0 = said;
    serve.progress = [&](uint32_t done, uint32_t planned, uint64_t sent) {
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - said).count() < 5.0) return;
        said = now;
        std::fprintf(stderr, "icarus: the network worker is loading its experts: %u of about %u, %.1f GiB sent to it so far, "
                             "%.0f s\n", done, planned, (double) sent / 1073741824.0,
                     std::chrono::duration<double>(now - t0).count());
    };
    if (!c.hold(want_, err, blob_ ? &serve : nullptr)) return false;
    if (c.info().streams)
        std::fprintf(stderr, "icarus: the network worker has no model files: %.2f GiB of experts sent to it, the others from "
                             "its own disk\n", (double) c.hold_sent() / 1073741824.0);
    return true;
}

bool NetExperts::check_weights(net::Client& c, bool& wrong, std::string& err) const {
    wrong = false;
    if (!blob_) return true;
    // one expert a layer, the first asked for that the worker holds, and 16 more spread over the list
    std::vector<std::pair<int32_t, int32_t>> held, pick;
    std::vector<uint8_t> layer_done(n_layers_, 0);
    for (const auto& p : want_) {
        if (!c.holds(p.first, p.second)) continue;
        held.push_back(p);
        if (!layer_done[(size_t) p.first]) { layer_done[(size_t) p.first] = 1; pick.push_back(p); }
    }
    for (size_t i = 0; i < 16 && held.size() > 16; ++i) pick.push_back(held[(i * held.size() + held.size() / 2) / 16]);
    std::vector<platform::Sha256Digest> theirs;
    if (pick.empty()) return true;
    if (!c.verify(pick, theirs, err)) return false;
    std::vector<uint8_t> mine;
    for (size_t i = 0; i < pick.size(); ++i) {
        const auto [l, e] = pick[i];
        if (!blob_(l, e, mine)) { err = "this host could not read an expert to compare"; return false; }
        if (platform::sha256(mine.data(), mine.size()) != theirs[i]) {
            wrong = true;
            err = "the worker's weights are not this host's (layer " + std::to_string(l) + ", expert " + std::to_string(e) +
                  "): another model file on the worker";
            return false;
        }
    }
    return true;
}

std::string NetExperts::speed_path() const {
    std::filesystem::path base;
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') base = xdg;
    else if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') base = std::filesystem::path(home) / ".cache";
    else return "";
    const char* v = strata::env_get("NET_SPEEDS");
    if ((v != nullptr && v[0] == '0') || fmt_.empty()) return "";
    uint64_t key = 14695981039346656037ull;   // FNV-1a of what sets an expert's cost
    const auto mix = [&](uint64_t x) { for (int i = 0; i < 8; ++i) key = (key ^ (x >> 8 * i & 255)) * 1099511628211ull; };
    const auto same = [](const strata::kernels::cpu::NativeFmt& a, const strata::kernels::cpu::NativeFmt& b) {
        return a.gu_type == b.gu_type && a.up_type == b.up_type && a.d_type == b.d_type && a.n_embd == b.n_embd && a.n_ff == b.n_ff;
    };
    for (size_t l = 0; l < std::min(fmt_.size(), (size_t) layers()); ++l) {   // each format once: with or without a draft layer it is the same experts
        const auto& f = fmt_[l];
        if (std::any_of(fmt_.begin(), fmt_.begin() + (std::ptrdiff_t) l, [&](const auto& g) { return same(f, g); })) continue;
        mix((uint64_t) f.gu_type); mix((uint64_t) f.up_type); mix((uint64_t) f.d_type); mix((uint64_t) f.n_embd); mix((uint64_t) f.n_ff);
    }
    std::string name = host_;
    for (char& c : name) if (!std::isalnum((unsigned char) c) && c != '.' && c != '-') c = '_';
    char tail[48];
    std::snprintf(tail, sizeof tail, "-%u-%016llx.txt", (unsigned) port_, (unsigned long long) key);
    return (base / "icarus" / "net_speeds" / (name + tail)).string();
}

void NetExperts::load_speed() {
    const std::string path = speed_path();
    if (path.empty()) return;
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) return;
    SplitSpeed got[2];
    int version = 0;
    bool ok = std::fscanf(f, "net-speeds %d", &version) == 1 && version == 1;
    for (SplitSpeed& s : got)
        ok = ok && std::fscanf(f, "%lf %lf %lf %lf %lf", &s.n, &s.sx, &s.sy, &s.sxx, &s.sxy) == 5 && std::isfinite(s.n) &&
             std::isfinite(s.sx) && std::isfinite(s.sy) && std::isfinite(s.sxx) && std::isfinite(s.sxy) && s.n >= 0;
    std::fclose(f);
    if (!ok) return;
    for (int p = 0; p < 2; ++p) {   // the runs before weigh as 4,000 replies at most: a changed machine is learned anew
        const double keep = got[p].n > 4000 ? 4000 / got[p].n : 1.0;
        speed_[p] = {got[p].n * keep, got[p].sx * keep, got[p].sy * keep, got[p].sxx * keep, got[p].sxy * keep};
    }
    speed_saved_ = speed_[0].n + speed_[1].n;
}

void NetExperts::save_speed() {
    if (speed_[0].n + speed_[1].n < speed_saved_ + 200) return;
    const std::string path = speed_path();
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "w");
    if (f == nullptr) return;
    bool ok = std::fprintf(f, "net-speeds 1\n") > 0;
    for (const SplitSpeed& s : speed_) ok = std::fprintf(f, "%.17g %.17g %.17g %.17g %.17g\n", s.n, s.sx, s.sy, s.sxx, s.sxy) > 0 && ok;
    ok = std::fclose(f) == 0 && ok;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) { std::filesystem::remove(tmp, ec); return; }
    speed_saved_ = speed_[0].n + speed_[1].n;
}

void NetExperts::note_speed() {
    if (on_gpu_.empty() || tok_of_.size() > 4) return;
    seen_.clear();
    int64_t n[2] = {0, 0};
    for (const net::Entry& e : entries_) {
        if (e.expert >= n_expert_) return;   // parts are no whole expert's time
        if (std::find(seen_.begin(), seen_.end(), e.expert) != seen_.end()) continue;   // one read serves its tokens
        seen_.push_back(e.expert);
        ++n[on_gpu_[(size_t) client_.pending_layer() * n_expert_ + e.expert] != 0 ? 0 : 1];
    }
    if ((n[0] > 0) == (n[1] > 0)) return;   // both at once: the time is not one place's
    const double ms = client_.last_worker_ms();
    if (ms > 0 && ms < 20) speed_[n[0] > 0 ? 0 : 1].add((double) (n[0] + n[1]), ms);   // (a stall is no speed)
}

int NetExperts::reply_timeout_ms() const {
    static const int fixed = [] {
        const char* v = strata::env_get("NET_TIMEOUT_MS");
        return v != nullptr ? (int) std::strtol(v, nullptr, 10) : 0;
    }();
    if (fixed > 0) return fixed;
    // 50 times the slowest reply lately, from 3 s (a worker busy for a moment stays) to 30 s; the first replies, with
    // nothing measured and the worker's caches cold, get 10 s
    if (replies_ < 100) return 10000;
    return (int) std::clamp(50.0 * slowest_ms_, 3000.0, 30000.0);
}

void NetExperts::lose(const std::string& why) {
    client_.drop();
    pending_ = false;
    ++losses_;
    state_ = "offline";
    std::fprintf(stderr, "icarus: WARNING: the network worker %s:%u is gone (%s): this machine computes its experts itself "
                         "from here, slower; trying to reach it again in the background\n",
                 host_.c_str(), (unsigned) port_, why.c_str());
    std::fflush(stderr);
    if (change_) change_(false);
    start_retry();
}

void NetExperts::start_retry() {
    if (retry_.joinable()) return;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        ready_ = false;
        if (stop_) return;
    }
    retry_ = std::thread([this] { retry_loop(); });
}

void NetExperts::retry_loop() {
    int wait_s = 2;
    std::string said;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (cv_.wait_for(lock, std::chrono::seconds(wait_s), [&] { return stop_; })) return;
        }
        wait_s = 5;
        std::string err;
        bool wrong = false;
        bool ok = connect_to(next_, err, 3000);
        if (!ok) wrong = next_.refused();
        if (ok) {   // close() interrupts the connection it sees: one made just before must not start a long wait
            const std::lock_guard<std::mutex> lock(mu_);
            if (stop_) return;
        }
        ok = ok && hold_on(next_, err) && check_weights(next_, wrong, err);
        const std::lock_guard<std::mutex> lock(mu_);
        if (stop_) return;
        if (ok) { ready_ = true; return; }
        next_.drop();
        if (wrong) {   // the wrong model does not change by itself: said once, asked less often
            wait_s = 30;
            if (err != said) std::fprintf(stderr, "icarus: the network worker is back but not used: %s\n", err.c_str());
            said = err;
        }
    }
}

void NetExperts::between_replies() {
    const std::lock_guard<std::mutex> turn(turn_);
    idle_ = false;
    tend();
}

void NetExperts::idle(const std::function<void(const std::string&)>& say) {
    save_speed();   // a reply has ended
    if (!configured_) return;
    const std::lock_guard<std::mutex> turn(turn_);
    idle_ = true;
    say_ = say;
    if (!watch_.joinable()) watch_ = std::thread([this] { watch_loop(); });
}

void NetExperts::watch_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (cv_.wait_for(lock, std::chrono::seconds(2), [&] { return stop_; })) return;
        }
        const std::lock_guard<std::mutex> turn(turn_);
        if (!idle_) continue;
        tend();
        poll_stats();
        if (const std::string news = state_news(); !news.empty() && say_) say_(news);
    }
}

void NetExperts::tend() {
    if (!configured_) return;
    if (client_.connected()) {
        if (client_.idle_closed()) { lose("it closed the connection"); return; }
        // every 30 s between replies: a cable that came loose leaves the connection on Wi-Fi without a word
        if (std::chrono::steady_clock::now() - link_checked_ < std::chrono::seconds(30)) return;
        if (std::string err; !check_link(client_, false, err)) lose(err);
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!ready_) return;
        ready_ = false;
    }
    retry_.join();
    retry_ = std::thread();
    if (next_.idle_closed()) { next_.drop(); start_retry(); return; }
    next_.carry_counters(client_);
    client_ = std::move(next_);
    next_ = net::Client();
    next_.set_tls(tls_);
    replies_ = 0;
    slowest_ms_ = 0;
    state_ = "online";
    link_slow_ = false;
    if (std::string err; !check_link(client_, true, err)) { lose(err); return; }
    int64_t held = 0;
    for (const auto& [l, e] : want_) held += client_.holds(l, e) ? 1 : 0;
    std::fprintf(stderr, "icarus: the network worker %s:%u is back and holds %lld experts again\n", host_.c_str(),
                 (unsigned) port_, (long long) held);
    if (change_) change_(true);
}

void NetExperts::poll_stats() {
    if (!say_ || pending_ || !client_.connected() || !client_.info().stats) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - stats_at_ < std::chrono::seconds(2)) return;
    stats_at_ = now;
    std::string json, err;
    if (!client_.stats(json, err)) { lose(err); return; }
    for (char& c : json) if (c == '\n' || c == '\r') c = ' ';   // one line on the engine's stdout
    static std::mutex out_mu;   // the workers' watchers and the engine's thread: whole lines
    const std::lock_guard<std::mutex> lock(out_mu);
    std::printf("INFO net_stats=%s:%u %s\n", host_.c_str(), (unsigned) port_, json.c_str());
    std::fflush(stdout);
}

std::string NetExperts::state_news() {
    if (!configured_ || state_ == state_said_) return "";
    state_said_ = state_;
    return state_;
}

uint64_t NetExperts::room() const {
    if (!client_.connected()) return 0;
    const net::WorkerInfo& w = client_.info();
    return (w.ram_free > (2ull << 30) ? w.ram_free - (2ull << 30) : 0) + w.vram_free / 10 * 9;
}

uint64_t NetExperts::headroom_rule(uint64_t worker, const std::string& who, uint64_t outside, uint64_t avail, uint64_t budget,
                                   uint64_t usual, std::string& why) {
    constexpr uint64_t small = 4ull << 30, gib = 1ull << 30;
    uint64_t copy = avail > small ? avail - small : 0;
    if (budget > 0) copy = std::min(copy, budget);
    // a remainder the page cache of the smaller headroom holds (half of it: the rest is the system's) is read from RAM
    // too, while the usual headroom would leave 4 GiB more of the experts to the files
    const bool fits = outside <= copy + worker, nearly = !fits && outside <= copy + worker + small / 2;
    char line[480];
    std::snprintf(line, sizeof line,
                  "%.1f GiB of experts outside the VRAM cache; this host's copy could take %.1f GiB with %.0f GiB left "
                  "free, %s %.1f GiB: %s",
                  (double) outside / gib, (double) copy / gib, (double) small / gib, who.c_str(), (double) worker / gib,
                  fits     ? "all held, the smaller headroom"
                  : nearly ? "a little left for the files, which their cache holds, the smaller headroom"
                           : "some left for the files, the usual headroom");
    why = line;
    return fits || nearly ? small : usual;
}

uint64_t NetExperts::copy_headroom(uint64_t outside, uint64_t avail, uint64_t budget, uint64_t usual,
                                   std::string& why) const {
    if (!client_.connected() || usual <= (4ull << 30)) return usual;
    const net::WorkerInfo& w = client_.info();
    char who[120];
    std::snprintf(who, sizeof who, "the worker (%.1f GiB of RAM and %.1f of VRAM free)", (double) w.ram_free / (1ull << 30),
                  (double) w.vram_free / (1ull << 30));
    return headroom_rule(room(), who, outside, avail, budget, usual, why);
}

std::vector<std::pair<int32_t, int32_t>> NetExperts::hot_pairs(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                               const std::function<bool(int64_t, int64_t)>& here,
                                                               const std::function<uint64_t(int64_t, int64_t)>& bytes) const {
    std::vector<std::pair<int32_t, int32_t>> out;
    // a GPU of this PC takes them from the CPU at once; over a network it is XESTRATA_NET_HOT=1's (no faster with a fast
    // RAM here: Qwen3.8 UD-IQ4_XS, an RTX 4060 over 1 GbE beside DDR5, 42.8 against 43.8 tok/s, 2026-12-03)
    const char* v = strata::env_get("NET_HOT");
    const bool here_too = host_ == "localhost" || host_.rfind("127.", 0) == 0;
    if (!client_.connected() || (v != nullptr ? std::strcmp(v, "1") != 0 : !here_too)) return out;
    uint64_t room = client_.info().vram_free / 10 * 9;
    for (const auto& [l, e] : ranked) {
        if (l < 0 || e < 0 || l >= (int32_t) n_layers_ || e >= (int32_t) n_expert_ || here(l, e)) continue;
        const uint64_t b = bytes(l, e);
        if (b > room) break;
        room -= b;
        out.emplace_back(l, e);
    }
    return out;
}

std::string NetExperts::report(const Stats& since, double rounds) const {
    const Stats now = stats();
    if (rounds <= 0) rounds = 1;
    const double req = (double) (now.requests - since.requests);
    char line[512];
    std::snprintf(line, sizeof line,
                  "%.0f requests (%.1f a round), %.0f entries (%.1f a request); %.2f MB sent and %.2f MB received a "
                  "round; the host spent %.2f ms a round sending and waited %.2f in finish (%.3f a request), the worker computed "
                  "%.2f ms a round",
                  req, req / rounds, (double) (now.entries - since.entries),
                  req > 0 ? (double) (now.entries - since.entries) / req : 0.0,
                  (double) (now.sent - since.sent) / 1e6 / rounds, (double) (now.received - since.received) / 1e6 / rounds,
                  (now.ms_begin - since.ms_begin) / rounds, (now.ms_wait - since.ms_wait) / rounds, req > 0 ? (now.ms_wait - since.ms_wait) / req : 0.0,
                  (now.worker_ms - since.worker_ms) / rounds);
    return line;
}

namespace {
bool net_pack_layers_on() {
    static const bool on = [] {
        const char* v = strata::env_get("NET_PACK_LAYERS");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
}  // namespace

std::vector<std::pair<int32_t, int32_t>> NetExperts::pack_local_ranking(
    const std::vector<std::pair<int32_t, int32_t>>& ranking, int64_t n_layers, int64_t n_expert,
    const std::function<bool(int64_t, int64_t)>& in_vram,
    const std::function<uint64_t(int64_t, int64_t)>& bytes, uint64_t room) {
    if (!net_pack_layers_on() || n_layers <= 0 || n_expert <= 0) return ranking;
    std::vector<uint64_t> outside_bytes((size_t) n_layers, 0);
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < n_expert; ++e)
            if (!in_vram(l, e)) outside_bytes[(size_t) l] += bytes(l, e);
    uint64_t outside = 0;
    for (const uint64_t b : outside_bytes) outside += b;
    if (room < outside / 2) return ranking;

    std::vector<std::vector<int32_t>> by_layer((size_t) n_layers);
    std::vector<uint8_t> seen((size_t) (n_layers * n_expert), 0);
    for (const auto& [l, e] : ranking) {
        if (l < 0 || e < 0 || l >= n_layers || e >= n_expert) continue;
        uint8_t& s = seen[(size_t) l * (size_t) n_expert + (size_t) e];
        if (s) continue;
        s = 1;
        by_layer[(size_t) l].push_back(e);
    }
    for (int32_t l = 0; l < (int32_t) n_layers; ++l)
        for (int32_t e = 0; e < (int32_t) n_expert; ++e)
            if (!seen[(size_t) l * (size_t) n_expert + (size_t) e]) by_layer[(size_t) l].push_back(e);

    // Layers with the smallest non-VRAM footprint go first so local RAM completes as many 100%-local layers
    // (0 network RTTs) as possible, packing overflow into the fewest remote layers.  Deterministic tie-break by layer.
    std::vector<int32_t> order((size_t) n_layers);
    for (int32_t l = 0; l < (int32_t) n_layers; ++l) order[(size_t) l] = l;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return outside_bytes[(size_t) a] < outside_bytes[(size_t) b];
    });

    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve((size_t) (n_layers * n_expert));
    for (int32_t l : order)
        for (int32_t e : by_layer[(size_t) l]) out.emplace_back(l, e);
    return out;
}

bool NetExperts::bench_layers(std::vector<float>& ms_per_layer, std::string& err) {
    ms_per_layer.clear();
    if (speed_[0].n + speed_[1].n == 0) load_speed();   // before the split asks for them
    if (!client_.connected() || !client_.info().bench || n_layers_ == 0) return false;
    // Deduplicate layers by (gu_type, up_type, d_type, n_embd, n_ff) so we time each unique format once.
    std::vector<uint32_t> reps;
    std::vector<size_t> map_to(n_layers_, 0);
    if (fmt_.size() == n_layers_) {
        for (uint32_t l = 0; l < n_layers_; ++l) {
            const auto& f = fmt_[l];
            size_t found = reps.size();
            for (size_t k = 0; k < reps.size(); ++k) {
                const auto& g = fmt_[reps[k]];
                if (f.gu_type == g.gu_type && f.up_type == g.up_type && f.d_type == g.d_type &&
                    f.n_embd == g.n_embd && f.n_ff == g.n_ff) {
                    found = k;
                    break;
                }
            }
            if (found == reps.size()) reps.push_back(l);
            map_to[l] = found;
        }
    } else {
        reps.push_back(0);
    }
    std::vector<float> rep_ms;
    if (!client_.bench(reps, rep_ms, err)) return false;
    ms_per_layer.resize(n_layers_, 1.0f);
    for (uint32_t l = 0; l < n_layers_; ++l) ms_per_layer[l] = std::max(0.001f, rep_ms[map_to[l]]);
    return true;
}

bool NetExperts::assign_exact(const std::vector<std::pair<int32_t, int32_t>>& want, int64_t& held, std::string& err,
                              BlobFn blob, ChangeFn change) {
    held = 0;
    if (!configured_) { err = "not connected"; return false; }
    blob_ = std::move(blob);
    if (part_of_ > 0 && blob_)
        blob_ = [this, whole = std::move(blob_)](int64_t l, int64_t e, std::vector<uint8_t>& bytes) {
            const int64_t n = layers();
            if (l < n) return whole(l, e, bytes);
            static thread_local std::vector<uint8_t> all;
            if (!whole(l - n, e, all)) return false;
            const auto &f = fmt_[(size_t) (l - n)], &p = fmt_[(size_t) l];
            bytes.resize(p.bytes);
            strata::kernels::cpu::native_part_blob(f, p, part_from_[(size_t) (l - n)], all.data(), bytes.data());
            return true;
        };
    change_ = std::move(change);
    want_ = want;
    if (!client_.connected()) { start_retry(); return true; }
    bool wrong = false;
    if (!hold_on(client_, err)) return false;
    if (!check_weights(client_, wrong, err)) return false;
    on_gpu_.assign((size_t) n_layers_ * n_expert_, 0);   // which place computes each: note_speed tells their times apart
    for (const auto& [l, e] : want_) {
        held += client_.holds(l, e) ? 1 : 0;
        on_gpu_[(size_t) l * n_expert_ + (size_t) e] = client_.on_device(l, e) ? 1 : 0;
    }
    if (client_.held_memory().vram_used > 0 && !client_.tells_device()) on_gpu_.clear();   // not told: no speeds
    return true;
}

bool NetExperts::assign(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                        const std::function<bool(int64_t, int64_t)>& local, int64_t& held, std::string& err, BlobFn blob,
                        ChangeFn change) {
    held = 0;
    if (!configured_) { err = "not connected"; return false; }
    const struct { uint32_t n_layers, n_expert; } w{(uint32_t) layers(), n_expert_};
    std::vector<std::pair<int32_t, int32_t>> want;
    std::vector<uint8_t> seen((size_t) w.n_layers * w.n_expert, 0);
    auto add = [&](int32_t l, int32_t e) {
        if (l < 0 || e < 0 || l >= (int32_t) w.n_layers || e >= (int32_t) w.n_expert) return;
        uint8_t& s = seen[(size_t) l * w.n_expert + (size_t) e];
        if (s) return;
        s = 1;
        if (!local(l, e)) want.emplace_back(l, e);
    };
    for (const auto& [l, e] : ranked) add(l, e);
    for (int32_t e = 0; e < (int32_t) w.n_expert; ++e)   // a ranking that leaves pairs out: the rest after it
        for (int32_t l = 0; l < (int32_t) w.n_layers; ++l) add(l, e);
    return assign_exact(want, held, err, std::move(blob), std::move(change));
}

bool NetExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                       const int32_t* kind, std::string& err, const float* w) {
    return begin_parts(layer, x, ids, n_tok, k, kind, err, w, nullptr);
}

bool NetExperts::begin_parts(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                             const int32_t* kind, std::string& err, const float* w, const uint8_t* part) {
    const int64_t n = n_tok * k;
    claimed_.assign((size_t) n, 0);
    entries_.clear();
    entry_row_.clear();
    tok_of_.clear();
    slot_of_.clear();
    pending_ = false;
    sum_ = w != nullptr;
    k_ = k;
    if (!client_.connected() || n_tok > (int64_t) net::kMaxTokens || k > (int64_t) net::kMaxEntriesPerToken) return true;
    // the tokens with an entry the worker takes, renumbered in order: only their rows go
    std::vector<int32_t> sent((size_t) n_tok, -1);
    bool parts = false;
    for (int64_t i = 0; i < n; ++i) {
        const bool cut = part != nullptr && part[i] != 0;
        if (!cut && ((kind != nullptr && kind[i] != -1) || ids[i] < 0 || !client_.holds(layer, ids[i]))) continue;
        parts = parts || cut;
        const int64_t t = i / k;
        if (sent[(size_t) t] < 0) {
            sent[(size_t) t] = (int32_t) tok_of_.size();
            tok_of_.push_back((int32_t) t);
            slot_of_.push_back((int32_t) i);
        }
        const int32_t st = sent[(size_t) t];
        // Sum: the token's sum goes to its claimed entry of largest weight (the combine multiplies it back)
        if (sum_ && w[i] > w[slot_of_[(size_t) st]]) slot_of_[(size_t) st] = (int32_t) i;
        claimed_[(size_t) i] = 1;
        entries_.push_back({(uint16_t) st, (uint16_t) (ids[i] + (cut ? (int32_t) n_expert_ : 0)), sum_ ? w[i] : 1.0f});
        entry_row_.push_back((int32_t) i);
    }
    if (entries_.empty()) return true;
    const int64_t ns = (int64_t) tok_of_.size();
    const float* xs = x;
    if (ns != n_tok) {
        xs_.resize((size_t) (ns * n_embd_));
        for (int64_t t = 0; t < ns; ++t)
            std::memcpy(xs_.data() + t * n_embd_, x + (int64_t) tok_of_[(size_t) t] * n_embd_, (size_t) n_embd_ * sizeof(float));
        xs = xs_.data();
    }
    // compact (the default): the inputs in the layer's activation format where it allows (else FP16), the rows FP16
    // (parts of a sum come as FP32: each would be rounded to FP16 before they are added)
    const net::Elem out_el = fp16_ && !parts ? net::Elem::F16 : net::Elem::F32;
    const net::Elem in_el = !fp16_ ? net::Elem::F32 : act_inputs_ && client_.act_ok(layer) ? net::Elem::Act : net::Elem::F16;
    client_.set_timeout(reply_timeout_ms());
    if (!client_.begin(layer, xs, ns, entries_.data(), (int64_t) entries_.size(), in_el, out_el, err,
                       sum_ ? net::Reply::Sum : net::Reply::Rows)) {
        claimed_.assign((size_t) n, 0);   // nothing claimed: the CPU computes them all
        lose(err);
        err.clear();
        return true;
    }
    if (sum_) ws_.assign(w, w + n);
    pending_ = true;
    claimed_total_ += entries_.size();
    return true;
}

bool NetExperts::finish(float* out, std::string& err, bool add) {
    if (!pending_) return true;
    pending_ = false;
    const size_t H = (size_t) n_embd_;
    const double wait0 = client_.ms_wait();
    const auto answered = [&](float* rows) {
        if (!client_.finish(rows, err)) { lose(err); return false; }
        slowest_ms_ = std::max(client_.ms_wait() - wait0, slowest_ms_ * 0.9999);
        ++replies_;
        note_speed();
        poll_stats();   // during a reply too, every 2 s: one more round trip, under a millisecond
        return true;
    };
    if (sum_) {
        rows_.resize(tok_of_.size() * H);
        if (!answered(rows_.data())) return false;
        for (size_t e = 0; !add && e < entries_.size(); ++e)   // every claimed entry's row zero, then each token's sum in its slot
            std::memset(out + (size_t) entry_row_[e] * H, 0, H * sizeof(float));
        for (size_t t = 0; t < tok_of_.size(); ++t) {
            const int32_t slot = slot_of_[t];
            const float wt = ws_[(size_t) slot];
            if (!(wt != 0.0f)) continue;   // a token whose weights are all zero adds nothing
            const float inv = 1.0f / wt;
            float* dst = out + (size_t) slot * H;
            const float* src = rows_.data() + t * H;
            if (add) for (size_t h = 0; h < H; ++h) dst[h] += src[h] * inv;
            else for (size_t h = 0; h < H; ++h) dst[h] = src[h] * inv;
        }
        return true;
    }
    rows_.resize(entries_.size() * H);
    if (!answered(rows_.data())) return false;
    for (size_t e = 0; e < entries_.size(); ++e) {
        if (add) net::accumulate_rows(out + (size_t) entry_row_[e] * H, rows_.data() + e * H, 1.0f, (int64_t) H);
        else std::memcpy(out + (size_t) entry_row_[e] * H, rows_.data() + e * H, H * sizeof(float));
    }
    return true;
}

bool NetExperts::begin_prefill(int64_t layer, const float* x, int64_t n_tok, const std::vector<net::Entry>& entries,
                               const std::vector<float*>& outs, bool use_sum, std::string& err) {
    pending_ = false;
    prefill_sum_ = use_sum;
    entries_.clear();
    prefill_outs_.clear();
    prefill_slot_of_.clear();
    prefill_slot_w_.clear();
    tok_of_.clear();
    if (!client_.connected() || entries.empty() || n_tok <= 0 || n_tok > (int64_t) net::kMaxTokens) return false;
    std::vector<int32_t> sent((size_t) n_tok, -1);
    entries_.reserve(entries.size());
    prefill_outs_.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const int32_t t = entries[i].tok;
        if (t < 0 || t >= n_tok) continue;
        if (sent[(size_t) t] < 0) {
            sent[(size_t) t] = (int32_t) tok_of_.size();
            tok_of_.push_back(t);
            prefill_slot_of_.push_back((int32_t) entries_.size());
            prefill_slot_w_.push_back(entries[i].weight);
        } else if (use_sum && std::abs(entries[i].weight) > std::abs(prefill_slot_w_[(size_t) sent[(size_t) t]])) {
            prefill_slot_of_[(size_t) sent[(size_t) t]] = (int32_t) entries_.size();
            prefill_slot_w_[(size_t) sent[(size_t) t]] = entries[i].weight;
        }
        entries_.push_back({(uint16_t) sent[(size_t) t], entries[i].expert, use_sum ? entries[i].weight : 1.0f});
        prefill_outs_.push_back(outs[i]);
    }
    if (entries_.empty()) return false;
    const int64_t ns = (int64_t) tok_of_.size();
    bool identity = ns == n_tok;
    for (int64_t t = 0; identity && t < ns; ++t) if (tok_of_[(size_t) t] != t) identity = false;
    const float* xs = x;
    if (!identity) {
        xs_.resize((size_t) (ns * n_embd_));
        for (int64_t t = 0; t < ns; ++t)
            std::memcpy(xs_.data() + t * n_embd_, x + (int64_t) tok_of_[(size_t) t] * n_embd_,
                        (size_t) n_embd_ * sizeof(float));
        xs = xs_.data();
    }
    const net::Elem out_el = fp16_ ? net::Elem::F16 : net::Elem::F32;
    const net::Elem in_el = !fp16_ ? net::Elem::F32 : act_inputs_ && client_.act_ok(layer) ? net::Elem::Act : net::Elem::F16;
    client_.set_timeout(std::max(30000, reply_timeout_ms()));
    if (!client_.begin(layer, xs, ns, entries_.data(), (int64_t) entries_.size(), in_el, out_el, err,
                       use_sum ? net::Reply::Sum : net::Reply::Rows)) {
        lose(err);
        err.clear();
        return false;
    }
    pending_ = true;
    claimed_total_ += entries_.size();
    return true;
}

bool NetExperts::finish_prefill(std::string& err, std::mutex* add) {
    if (!pending_) return true;
    pending_ = false;
    const size_t H = (size_t) n_embd_;
    if (prefill_sum_) {
        rows_.resize(tok_of_.size() * H);
        if (!client_.finish(rows_.data(), err)) { lose(err); return false; }
        ++replies_;
        const std::unique_lock<std::mutex> lock = add != nullptr ? std::unique_lock<std::mutex>(*add) : std::unique_lock<std::mutex>();
        for (size_t e = 0; add == nullptr && e < prefill_outs_.size(); ++e)
            std::memset(prefill_outs_[e], 0, H * sizeof(float));
        for (size_t t = 0; t < tok_of_.size(); ++t) {
            const float wt = prefill_slot_w_[t];
            if (!(wt != 0.0f)) continue;
            const float inv = 1.0f / wt;
            float* dst = prefill_outs_[(size_t) prefill_slot_of_[t]];
            const float* src = rows_.data() + t * H;
            if (add != nullptr) for (size_t h = 0; h < H; ++h) dst[h] += src[h] * inv;
            else for (size_t h = 0; h < H; ++h) dst[h] = src[h] * inv;
        }
        return true;
    }
    rows_.resize(entries_.size() * H);
    if (!client_.finish(rows_.data(), err)) { lose(err); return false; }
    ++replies_;
    const std::unique_lock<std::mutex> lock = add != nullptr ? std::unique_lock<std::mutex>(*add) : std::unique_lock<std::mutex>();
    for (size_t e = 0; e < entries_.size(); ++e) {
        if (add != nullptr) net::accumulate_rows(prefill_outs_[e], rows_.data() + e * H, 1.0f, (int64_t) H);
        else std::memcpy(prefill_outs_[e], rows_.data() + e * H, H * sizeof(float));
    }
    return true;
}

// (the machine's own speeds are in net_machine.cpp: the engine's and the worker's programs alone have the GPU)

// ==================================================== NetGroup ====================================================

bool NetGroup::open(const std::string& addresses, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert, bool fp16_rows,
                    std::string& err, bool insecure) {
    // XESTRATA_NET_PARTS=0,8,8,12: a share for each address, in their order; the workers with one compute the most used of
    // their experts together, each its share of the hidden values, and the others of them whole.  An option because the
    // parts' sums round otherwise than a whole expert's.  (NemoChonk-Flash, 12 + 8 + 8 on an E5-2680 v2 and two E3-1240 v5
    // over 1 GbE: 26 -> 32 tok/s, 2026-12-22; one of them killed in an answer: it went on, at 3)
    std::vector<int> shares;
    int of = 0;
    if (const char* v = strata::env_get("NET_PARTS"); v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) {
        for (const char* p = v; *p != '\0';) {
            char* end = nullptr;
            const long s = std::strtol(p, &end, 10);
            if (end == p || s < 0 || s > 1000 || (*end != '\0' && *end != ',')) { err = "XESTRATA_NET_PARTS: shares with commas, not '" + std::string(v) + "'"; return false; }
            shares.push_back((int) s);
            of += (int) s;
            p = *end == ',' ? end + 1 : end;
        }
        if ((size_t) std::count(addresses.begin(), addresses.end(), ',') + 1 != shares.size() ||
            std::count_if(shares.begin(), shares.end(), [](int s) { return s > 0; }) < 2) {
            err = "XESTRATA_NET_PARTS: one share for each worker, two or more of them above 0";
            return false;
        }
    }
    int share_at = 0;
    for (size_t at = 0; at <= addresses.size();) {
        const size_t comma = std::min(addresses.find(',', at), addresses.size());
        const std::string one = addresses.substr(at, comma - at);
        at = comma + 1;
        const size_t colon = one.rfind(':');
        const long port = colon == std::string::npos ? 0 : std::strtol(one.c_str() + colon + 1, nullptr, 10);
        if (colon == std::string::npos || colon == 0 || port <= 0 || port > 65535 || w_.size() == kMost) {
            err = w_.size() == kMost ? "at most " + std::to_string(kMost) + " workers" : "HOST:PORT, not '" + one + "'";
            return false;
        }
        const std::string host = one.substr(0, colon);
        const bool here = host == "localhost" || host.rfind("127.", 0) == 0;
        auto w = std::make_unique<NetExperts>();
        if (const int s = shares.empty() ? 0 : shares[w_.size()]; s > 0) {
            w->set_part(share_at, share_at + s, of);
            share_at += s;
            ++parts_;
        }
        if (!w->open(host, (uint16_t) port, n_embd, n_layers, n_expert, fp16_rows, err, insecure || here)) {
            err = one + ": " + err;
            return false;
        }
        w_.push_back(std::move(w));
        address_.push_back(one);
    }
    failed_.assign(w_.size(), 0);
    return true;
}

bool NetGroup::online() const {
    return std::any_of(w_.begin(), w_.end(), [](const auto& w) { return w->online(); });
}

bool NetGroup::holds(int64_t layer, int32_t expert) const {
    for (const auto& w : w_) if (w->holds(layer, expert)) return true;
    return holds_parts(layer, expert);
}

bool NetGroup::holds_parts(int64_t layer, int32_t expert) const {
    if (parts_ == 0) return false;
    size_t n = 0;
    for (const auto& w : w_) {
        if (!w->takes_parts()) continue;
        if (!w->holds_part(layer, expert)) return false;
        ++n;
    }
    return n == parts_;
}

bool NetGroup::assign(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                      const std::function<bool(int64_t, int64_t)>& local, int64_t& held, std::string& err,
                      NetExperts::BlobFn blob, NetExperts::ChangeFn change, int64_t used) {
    held = 0;
    const NetExperts::ChangeFn any = change ? NetExperts::ChangeFn([this, change](bool) { change(online()); }) : change;
    const char* bal_env = strata::env_get("NET_BALANCE");
    const bool balance_on = bal_env == nullptr || std::strcmp(bal_env, "0") != 0;
    const auto& lay = strata::kernels::cpu::expert_layout();
    size_t n_online = 0;
    for (const auto& w : w_) if (w->online()) ++n_online;

    if (balance_on && n_online >= 2 && lay.native && !lay.mixed() && lay.n_layers > 0 && lay.n_expert > 0) {
        const uint32_t L = (uint32_t) lay.n_layers;
        const uint32_t E = (uint32_t) lay.n_expert;
        // Collect all overflow (non-local) experts in global ranked order (most used first).
        std::vector<std::pair<int32_t, int32_t>> overflow;
        std::vector<uint8_t> seen((size_t) L * E, 0);
        auto add = [&](int32_t l, int32_t e) {
            if (l < 0 || e < 0 || l >= (int32_t) L || e >= (int32_t) E) return;
            uint8_t& s = seen[(size_t) l * E + (size_t) e];
            if (s) return;
            s = 1;
            if (!local(l, e)) overflow.emplace_back(l, e);
        };
        for (const auto& [l, e] : ranked) add(l, e);
        for (int32_t e = 0; e < (int32_t) E; ++e)
            for (int32_t l = 0; l < (int32_t) L; ++l) add(l, e);

        // How often a token is expected to pick each expert: by its place in its layer's whole ranking, this machine's
        // own experts included (they are the most used, so what is left for the workers is the tail).
        const std::vector<double> by_place = split_rank_picks((int64_t) E, used);
        std::vector<double> picks((size_t) L * E, 0.0);
        {
            std::vector<uint32_t> place(L, 0);
            std::vector<uint8_t> named((size_t) L * E, 0);
            const auto next = [&](int32_t l, int32_t e) {
                if (l < 0 || e < 0 || l >= (int32_t) L || e >= (int32_t) E || named[(size_t) l * E + (size_t) e]) return;
                named[(size_t) l * E + (size_t) e] = 1;
                picks[(size_t) l * E + (size_t) e] = by_place[place[(size_t) l]++];
            };
            for (const auto& [l, e] : ranked) next(l, e);
            for (int32_t l = 0; l < (int32_t) L; ++l) for (int32_t e = 0; e < (int32_t) E; ++e) next(l, e);
        }

        // Measure per-layer ms/expert on each online worker.
        const size_t W = w_.size();
        std::vector<std::vector<float>> t_exp(W);
        std::vector<double> rtt(W, 0.25);
        std::vector<uint64_t> rem_cap(W, 0);
        bool any_bench = false;
        for (size_t i = 0; i < W; ++i) {
            if (!w_[i]->online()) continue;
            std::string berr;
            if (w_[i]->bench_layers(t_exp[i], berr) && t_exp[i].size() >= L) {
                any_bench = true;
            } else {
                t_exp[i].assign(L, 1.0f);
            }
            rtt[i] = std::max(0.01, w_[i]->rtt_ms());
            rem_cap[i] = w_[i]->room();
        }

        if (any_bench) {
            // The workers' places: a GPU with experts apart from the RAM, each at the speed its replies showed (Bench's
            // where there are none yet), behind the worker's round trip (net_split.hpp).
            std::vector<SplitPool> pools;
            std::string speeds;
            const auto make_pools = [&] {
                pools.clear();
                speeds.clear();
                for (size_t i = 0; i < w_.size(); ++i) {
                    if (!w_[i]->online()) continue;
                    double bench = 0;
                    for (uint32_t l = 0; l < L; ++l) bench += (double) t_exp[i][l] / (double) L;
                    double fixed[2] = {0, 0}, each[2] = {bench, bench};
                    const bool known[2] = {w_[i]->speed(0).fit(fixed[0], each[0]), w_[i]->speed(1).fit(fixed[1], each[1])};
                    const uint64_t room = w_[i]->room(), vram = std::min(room, w_[i]->client().info().vram_free / 10 * 9);
                    char b[200];
                    std::snprintf(b, sizeof b, "%s%s:", speeds.empty() ? "" : "; ", address_[i].c_str());
                    speeds += b;
                    if (known[0] && vram > 0) {
                        pools.push_back({(int) i, vram, rtt[i] + fixed[0], each[0]});
                        std::snprintf(b, sizeof b, " GPU %.2f + %.2f ms an expert,", fixed[0], each[0]);
                        speeds += b;
                    }
                    const uint64_t ram = known[0] && vram > 0 ? room - vram : room;
                    if (ram > 0) pools.push_back({(int) i, ram, rtt[i] + fixed[1], each[1]});
                    std::snprintf(b, sizeof b, " %s %.2f + %.2f ms an expert, %.2f ms away", known[1] ? "RAM" : "Bench",
                                  fixed[1], each[1], rtt[i]);
                    speeds += b;
                }
            };
            const auto build_plan = [&](std::vector<std::vector<std::pair<int32_t, int32_t>>>& plan) {
                make_pools();
                plan.assign(w_.size(), {});
                std::vector<SplitItem> items;
                items.reserve(overflow.size());
                for (const auto& [l, e] : overflow) {
                    SplitItem it;
                    it.layer = l;
                    it.expert = e;
                    it.bytes = (uint64_t) lay.blob_bytes(l, e);
                    it.picks = picks[(size_t) l * E + (size_t) e];
                    it.cost = (double) it.bytes / (double) std::max<uint64_t>(1, (uint64_t) lay.blob_bytes(0, 0));
                    for (size_t i = 0; i < w_.size() && i < 32; ++i)   // --keep-ram's from the Hello, or the last Hold's
                        if (w_[i]->online() && (w_[i]->holds(l, e) || (w_[i]->takes_parts() && holds_parts(l, e)))) it.held |= 1u << i;
                    items.push_back(it);
                }
                std::stable_sort(items.begin(), items.end(), [](const SplitItem& a, const SplitItem& b) { return a.picks > b.picks; });
                static const double keep_ms = [] {
                    const char* v = strata::env_get("NET_KEEP_MS");
                    return v != nullptr ? std::strtod(v, nullptr) : 0.3;
                }();
                SplitPlan best = split_plan(items, pools, L, keep_ms);
                // The workers of parts: the most used of what they were given goes to all of them, in parts, as far as each
                // has the room; the one with the most RAM takes the others whole.
                std::vector<uint8_t> cut(items.size(), 0);
                size_t there = 0;
                int big = -1;
                for (size_t i = 0; i < w_.size(); ++i) {
                    if (!w_[i]->takes_parts() || !w_[i]->online()) continue;
                    ++there;
                    if (big < 0 || w_[i]->room() > w_[(size_t) big]->room()) big = (int) i;
                }
                if (parts_ > 0 && there == parts_) {
                    constexpr uint64_t kSlack = 256ull << 20;
                    std::vector<uint64_t> used(w_.size(), kSlack);
                    int64_t n_cut = 0, n_whole = 0;
                    bool full = false;
                    for (size_t k = 0; k < items.size(); ++k) {
                        if (best.worker[k] < 0 || !w_[(size_t) best.worker[k]]->takes_parts()) continue;
                        for (size_t i = 0; !full && i < w_.size(); ++i)
                            full = w_[i]->takes_parts() && used[i] + w_[i]->part_bytes(items[k].layer) > w_[i]->room();
                        if (full) { best.worker[k] = big; ++n_whole; continue; }
                        for (size_t i = 0; i < w_.size(); ++i)
                            if (w_[i]->takes_parts()) used[i] += w_[i]->part_bytes(items[k].layer);
                        cut[k] = 1;
                        ++n_cut;
                    }
                    std::fprintf(stderr, "icarus: %lld experts in parts over %zu workers, %lld whole on %s\n", (long long) n_cut,
                                 parts_, (long long) n_whole, address_[(size_t) big].c_str());
                }
                int most = -1;   // what no place has the room for is named to the worker with the most
                for (size_t i = 0; i < w_.size(); ++i)
                    if (w_[i]->online() && (most < 0 || w_[i]->room() > w_[(size_t) most]->room())) most = (int) i;
                for (int pass = 0; pass < 2; ++pass)
                    for (size_t k = 0; k < items.size(); ++k) {
                        if ((best.worker[k] < 0) != (pass == 1)) continue;
                        if (cut[k] != 0) {
                            for (size_t i = 0; i < w_.size(); ++i)
                                if (w_[i]->takes_parts()) plan[i].emplace_back(items[k].layer + (int32_t) L, items[k].expert);
                            continue;
                        }
                        const int w = pass == 0 ? best.worker[k] : most;
                        if (w >= 0) plan[(size_t) w].emplace_back(items[k].layer, items[k].expert);
                    }
                std::fprintf(stderr, "icarus: the workers' speeds: %s\nicarus: the split: %s, about %.1f ms a token waiting for "
                                     "the workers, %.2f GiB for them to load\n",
                             speeds.c_str(), best.rule, best.wait_ms, (double) best.moved / 1073741824.0);
            };

            std::vector<std::vector<std::pair<int32_t, int32_t>>> plan;
            build_plan(plan);
            if (!spares_.empty()) {   // the second copies, each to the worker with the most room left
                constexpr int64_t kSlack = 512ll << 20;
                std::vector<int64_t> left(w_.size(), 0);
                for (size_t i = 0; i < w_.size(); ++i) {
                    if (!w_[i]->online()) continue;
                    left[i] = (int64_t) w_[i]->room() - kSlack;
                    for (const auto& [l, e] : plan[i])
                        left[i] -= (int64_t) (l < (int32_t) L ? lay.blob_bytes(l, e) : w_[i]->part_bytes(l - (int32_t) L));
                }
                int64_t n = 0, bytes = 0;
                // Workers of parts take them in parts as well, as far as all of those have the room, and none whole: this
                // machine gives an expert up for one its conversation wants more, and what it gave up then waited for the
                // one worker with room for whole ones, 0.3 ms each against 0.09 in parts
                size_t there = 0;
                for (const auto& w : w_) there += w->takes_parts() && w->online() ? 1 : 0;
                const bool in_parts = parts_ > 0 && there == parts_;
                if (in_parts) {
                    for (const auto& [l, e] : spares_) {
                        bool room = true;
                        for (size_t i = 0; i < w_.size(); ++i)
                            room = room && (!w_[i]->takes_parts() || left[i] >= (int64_t) w_[i]->part_bytes(l));
                        if (!room) break;
                        for (size_t i = 0; i < w_.size(); ++i) {
                            if (!w_[i]->takes_parts()) continue;
                            plan[i].emplace_back(l + (int32_t) L, e);
                            left[i] -= (int64_t) w_[i]->part_bytes(l);
                            bytes += (int64_t) w_[i]->part_bytes(l);
                        }
                        ++n;
                    }
                }
                if (!in_parts) for (const auto& [l, e] : spares_) {
                    const size_t i = (size_t) (std::max_element(left.begin(), left.end()) - left.begin());
                    const int64_t b = (int64_t) lay.blob_bytes(l, e);
                    if (left[i] < b) break;
                    plan[i].emplace_back(l, e);
                    left[i] -= b;
                    bytes += b;
                    ++n;
                }
                std::fprintf(stderr, "icarus: second copies of %lld of this machine's experts on the workers%s (%.2f GiB)\n",
                             (long long) n, in_parts ? ", in parts" : "", (double) bytes / 1073741824.0);
            }

            std::string summary;
            for (size_t i = 0; i < w_.size(); ++i) {
                if (!w_[i]->online()) continue;
                double avg_t = 0.0;
                for (uint32_t l = 0; l < L; ++l) avg_t += (double) t_exp[i][l];
                avg_t /= (double) L;
                char buf[160];
                std::snprintf(buf, sizeof buf, "%s%s: %zu experts (%.2f ms/exp, %.2f ms rtt)",
                              summary.empty() ? "" : "; ", address_[i].c_str(), plan[i].size(), avg_t, rtt[i]);
                summary += buf;
            }
            std::fprintf(stderr, "icarus: speed-balanced %zu overflow experts across %zu workers (%s)\n",
                         overflow.size(), n_online, summary.c_str());

            // Stream/load all online workers concurrently so disk-cached workers read in parallel and cold streams overlap.
            const size_t nw = w_.size();
            std::vector<uint8_t> was_online(nw, 0), ok_par(nw, 0);
            std::vector<int64_t> h_par(nw, 0);
            std::vector<std::string> err_par(nw);
            std::vector<std::thread> loaders;
            loaders.reserve(nw);
            for (size_t i = 0; i < nw; ++i) {
                if (!w_[i]->online()) continue;
                was_online[i] = 1;
                loaders.emplace_back([&, i] {
                    ok_par[i] = w_[i]->assign_exact(plan[i], h_par[i], err_par[i], blob, any) ? 1 : 0;
                });
            }
            for (auto& t : loaders) t.join();

            bool any_shortfall = false;
            std::vector<size_t> keep;
            for (size_t i = 0; i < nw; ++i) {
                if (was_online[i]) {
                    if (ok_par[i]) {
                        held += h_par[i];
                        if (h_par[i] < (int64_t) plan[i].size()) any_shortfall = true;
                        keep.push_back(i);
                    } else {
                        any_shortfall = true;
                        if (nw == 1) { err = address_[i] + ": " + err_par[i]; return false; }
                        std::fprintf(stderr, "icarus: WARNING: the worker %s is left out: %s\n", address_[i].c_str(),
                                     err_par[i].c_str());
                        w_[i]->close();
                    }
                } else {
                    keep.push_back(i);
                }
            }
            if (keep.empty()) {
                err = address_[0] + ": " + err_par[0];
                return false;
            }
            if (keep.size() < nw) {
                std::vector<std::unique_ptr<NetExperts>> w2;
                std::vector<std::string> addr2;
                std::vector<std::vector<float>> t2;
                std::vector<double> r2;
                std::vector<uint8_t> wo2;
                for (size_t idx : keep) {
                    w2.push_back(std::move(w_[idx]));
                    addr2.push_back(std::move(address_[idx]));
                    t2.push_back(std::move(t_exp[idx]));
                    r2.push_back(rtt[idx]);
                    wo2.push_back(was_online[idx]);
                }
                w_ = std::move(w2);
                address_ = std::move(addr2);
                t_exp = std::move(t2);
                rtt = std::move(r2);
                was_online = std::move(wo2);
                failed_.assign(w_.size(), 0);
            }
            // Handle any offline workers (which start their retry loop with remaining experts).
            for (size_t i = 0; i < w_.size();) {
                if (was_online[i]) { ++i; continue; }
                int64_t h = 0;
                const bool ok = w_[i]->assign(ranked, [&](int64_t l, int64_t e) {
                    for (size_t b = 0; b < w_.size(); ++b) if (b != i && w_[b]->holds(l, (int32_t) e)) return true;
                    return holds_parts(l, (int32_t) e) || local(l, e);
                }, h, err, blob, any);
                if (!ok) {
                    if (w_.size() == 1) { err = address_[i] + ": " + err; return false; }
                    std::fprintf(stderr, "icarus: WARNING: the worker %s is left out: %s\n", address_[i].c_str(), err.c_str());
                    err.clear();
                    w_[i]->close();
                    w_.erase(w_.begin() + (std::ptrdiff_t) i);
                    address_.erase(address_.begin() + (std::ptrdiff_t) i);
                    t_exp.erase(t_exp.begin() + (std::ptrdiff_t) i);
                    rtt.erase(rtt.begin() + (std::ptrdiff_t) i);
                    was_online.erase(was_online.begin() + (std::ptrdiff_t) i);
                    failed_.assign(w_.size(), 0);
                    continue;
                }
                held += h;
                ++i;
            }
            if (parts_ > 0) {   // an expert in parts was counted by each of its workers
                held = 0;
                for (const auto& [l, e] : overflow) held += holds(l, e) ? 1 : 0;
                for (const auto& [l, e] : spares_) held += holds(l, e) ? 1 : 0;
            }
            // If a worker failed during the parallel load, re-plan all overflow experts across the surviving online workers.
            if (any_shortfall && keep.size() < nw) {
                build_plan(plan);
                held = 0;
                for (size_t i = 0; i < w_.size(); ++i) {
                    if (!w_[i]->online()) continue;
                    int64_t h = 0;
                    if (w_[i]->assign_exact(plan[i], h, err, blob, any)) held += h;
                }
            }
            return true;
        }
    }

    for (size_t i = 0; i < w_.size();) {
        int64_t h = 0;
        if (!w_[i]->assign(ranked, [&](int64_t l, int64_t e) {
                for (size_t b = 0; b < i; ++b) if (w_[b]->holds(l, (int32_t) e)) return true;
                return local(l, e);
            }, h, err, blob, any)) {
            if (w_.size() == 1) { err = address_[i] + ": " + err; return false; }
            std::fprintf(stderr, "icarus: WARNING: the worker %s is left out: %s\n", address_[i].c_str(), err.c_str());
            err.clear();
            w_[i]->close();
            w_.erase(w_.begin() + (std::ptrdiff_t) i);
            address_.erase(address_.begin() + (std::ptrdiff_t) i);
            failed_.assign(w_.size(), 0);
            continue;
        }
        held += h;
        ++i;
    }
    return true;
}

std::string NetGroup::combined() const {
    std::string best = "offline";
    for (const std::string& s : states_) {
        if (s == "online") return s;
        if (s == "slow") best = s;
    }
    return best;
}

std::string NetGroup::state_news() {
    if (w_.empty()) return "";
    const std::lock_guard<std::mutex> lock(say_mu_);
    states_.resize(w_.size());
    for (size_t i = 0; i < w_.size(); ++i)
        if (const std::string n = w_[i]->state_news(); !n.empty()) states_[i] = n;
    const std::string now = combined();
    if (now == said_) return "";
    return said_ = now;
}

void NetGroup::idle(const std::function<void(const std::string&)>& say) {
    for (size_t i = 0; i < w_.size(); ++i)
        w_[i]->idle([this, i, say](const std::string& state) {   // on that worker's watcher
            const std::lock_guard<std::mutex> lock(say_mu_);
            states_.resize(w_.size());
            states_[i] = state;
            if (const std::string now = combined(); now != said_) say(said_ = now);
        });
}

uint64_t NetGroup::copy_headroom(uint64_t outside, uint64_t avail, uint64_t budget, uint64_t usual, std::string& why) const {
    if (w_.size() == 1) return w_[0]->copy_headroom(outside, avail, budget, usual, why);
    if (!online() || usual <= (4ull << 30)) return usual;
    uint64_t room = 0;
    for (const auto& w : w_) room += w->room();
    return NetExperts::headroom_rule(room, "the " + std::to_string(w_.size()) + " workers", outside, avail, budget, usual, why);
}

std::vector<std::pair<int32_t, int32_t>> NetGroup::hot_pairs(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                             const std::function<bool(int64_t, int64_t)>& here,
                                                             const std::function<uint64_t(int64_t, int64_t)>& bytes) const {
    std::vector<std::pair<int32_t, int32_t>> out;
    std::vector<std::vector<uint8_t>> taken;   // [layer][expert], the workers before
    for (const auto& w : w_) {
        const auto more = w->hot_pairs(ranked, [&](int64_t l, int64_t e) {
            return here(l, e) || ((size_t) l < taken.size() && (size_t) e < taken[(size_t) l].size() &&
                                  taken[(size_t) l][(size_t) e] != 0);
        }, bytes);
        for (const auto& [l, e] : more) {
            if ((size_t) l >= taken.size()) taken.resize((size_t) l + 1);
            auto& row = taken[(size_t) l];
            if ((size_t) e >= row.size()) row.resize((size_t) e + 1, 0);
            row[(size_t) e] = 1;
        }
        out.insert(out.end(), more.begin(), more.end());
    }
    return out;
}

bool NetGroup::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                     std::string& err, const float* w) {
    std::fill(failed_.begin(), failed_.end(), 0);
    any_part_ = false;
    if (w_.size() == 1) return w_[0]->begin(layer, x, ids, n_tok, k, kind, err, w);
    const size_t n = (size_t) (n_tok * k);
    if (kind != nullptr) kind_.assign(kind, kind + n);
    else kind_.assign(n, -1);
    if (parts_ > 0) {
        part_.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (kind_[i] != -1 || ids[i] < 0 || !holds_parts(layer, ids[i])) continue;
            part_[i] = 1;
            kind_[i] = 2;
            any_part_ = true;
        }
    }
    for (size_t at = 0; at < w_.size(); ++at) {   // an entry two hold (one was away when the other was assigned) is the first's
        auto& one = w_[at];
        const bool parts = any_part_ && one->takes_parts();
        if (!one->begin_parts(layer, x, ids, n_tok, k, kind_.data(), err, w, parts ? part_.data() : nullptr)) return false;
        // a worker of parts gone while it was asked: the others' sums hold parts of what is missing, none of them is used
        if (parts && !one->online())
            for (size_t b = 0; b < w_.size(); ++b) if (w_[b]->takes_parts()) failed_[b] = 1;
        for (size_t i = 0; i < n; ++i) if (one->owns((int64_t) i)) kind_[i] = 2;
    }
    return true;
}

bool NetGroup::owns(int64_t i) const {
    for (const auto& w : w_) if (w->owns(i)) return true;
    return false;
}

bool NetGroup::on_gpu(int64_t layer, int32_t expert) const {
    return std::any_of(w_.begin(), w_.end(), [&](const auto& w) { return w->on_gpu(layer, expert); });
}

bool NetGroup::finish(float* out, std::string& err) {
    bool ok = true, parts_ok = true;
    if (any_part_) {   // their rows are added up: zero first
        const size_t H = (size_t) w_[0]->client().info().n_embd;
        for (size_t i = 0; i < part_.size(); ++i)
            if (std::any_of(w_.begin(), w_.end(), [&](const auto& w) { return w->takes_parts() && w->owns((int64_t) i); }))
                std::memset(out + i * H, 0, H * sizeof(float));
    }
    for (size_t i = 0; i < w_.size(); ++i) {
        const bool parts = any_part_ && w_[i]->takes_parts();
        if (!w_[i]->finish(out, err, parts)) {
            failed_[i] = 1;
            ok = false;
        }
        if (parts && failed_[i] != 0) parts_ok = false;
    }
    if (!parts_ok) {   // all that the workers of parts were asked is computed here (lost)
        ok = false;
        for (size_t i = 0; i < w_.size(); ++i) if (w_[i]->takes_parts()) failed_[i] = 1;
    }
    return ok;
}

bool NetGroup::run_prefill(int64_t layer, const float* x, int64_t n_tok, const std::vector<PrefillItem>& items,
                           std::vector<uint8_t>& done, std::string& err, bool use_sum) {
    done.assign(items.size(), 0);
    if (items.empty() || n_tok <= 0 || w_.empty()) return true;
    static const bool timing = strata::env_get("NET_PREFILL_TIMING") != nullptr;
    const auto before = timing ? stats() : std::vector<NetExperts::Stats>();
    const auto t_all = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const int64_t H = w_[0]->client().info().n_embd;
    const int64_t chunk = (int64_t) net::kMaxTokens;
    const size_t n_chunks = (size_t) ((n_tok + chunk - 1) / chunk);
    std::vector<std::vector<size_t>> by_chunk(n_chunks);
    for (size_t i = 0; i < items.size(); ++i) {
        const int64_t t = items[i].tok;
        if (t >= 0 && t < n_tok) by_chunk[(size_t) (t / chunk)].push_back(i);
    }
    // Each worker goes through the chunks at its own pace, on a thread of its own: with every chunk awaited from all of
    // them, each one cost its slowest worker's time, and the slowest changes from chunk to chunk.
    const size_t W = w_.size();
    for (auto& ci : by_chunk)   // by (expert, tok), for a deterministic FP32 accumulation order in Reply::Sum
        std::stable_sort(ci.begin(), ci.end(), [&](size_t a, size_t b) {
            if (items[a].expert != items[b].expert) return items[a].expert < items[b].expert;
            return items[a].tok < items[b].tok;
        });
    std::vector<int32_t> owner(items.size(), -1);   // the first worker that holds the expert, as ever
    for (size_t i = 0; i < items.size(); ++i)
        for (size_t wi = 0; wi < W && owner[i] < 0; ++wi)
            if (w_[wi]->holds(layer, items[i].expert)) owner[i] = (int32_t) wi;
    // Experts in parts: every worker of parts adds its own to the rows, which start at zero; a chunk one of them did not
    // answer is left to the caller, their whole experts of it too (one sum holds both).
    std::vector<uint8_t> part(items.size(), 0);
    std::vector<uint8_t> part_worker(W, 0);
    std::vector<std::atomic<int>> failed_chunk(n_chunks);
    std::mutex adding;
    bool any_part = false;
    for (size_t i = 0; parts_ > 0 && i < items.size(); ++i)
        if (owner[i] < 0 && holds_parts(layer, items[i].expert)) part[i] = 1, any_part = true;
    if (any_part) {
        for (size_t wi = 0; wi < W; ++wi) part_worker[wi] = w_[wi]->takes_parts() ? 1 : 0;
        for (size_t i = 0; i < items.size(); ++i)
            if (part[i] != 0 || (owner[i] >= 0 && part_worker[(size_t) owner[i]] != 0)) std::memset(items[i].out, 0, (size_t) H * sizeof(float));
    }
    const int32_t E = (int32_t) w_[0]->client().info().n_expert;
    auto run = [&](size_t wi) {
        std::vector<net::Entry> entries;
        std::vector<float*> outs;
        std::vector<size_t> idx;
        std::string werr;
        for (size_t c = 0; c < n_chunks; ++c) {
            const int64_t t0 = (int64_t) c * chunk, nt = std::min(chunk, n_tok - t0);
            entries.clear();
            outs.clear();
            idx.clear();
            for (size_t i : by_chunk[c]) {
                const bool cut = part[i] != 0 && part_worker[wi] != 0;
                if (!cut && owner[i] != (int32_t) wi) continue;
                const PrefillItem& it = items[i];
                entries.push_back({(uint16_t) (it.tok - t0), (uint16_t) (it.expert + (cut ? E : 0)), it.weight});
                outs.push_back(it.out);
                idx.push_back(i);
            }
            if (entries.empty() || !w_[wi]->begin_prefill(layer, x + t0 * H, nt, entries, outs, use_sum, werr) ||
                !w_[wi]->finish_prefill(werr, part_worker[wi] != 0 ? &adding : nullptr)) {
                if (!entries.empty() && part_worker[wi] != 0) failed_chunk[c] = 1;
                continue;
            }
            for (size_t i : idx) if (part[i] == 0) done[i] = 1;
        }
    };
    {
        std::vector<std::thread> threads;
        for (size_t wi = 1; wi < W; ++wi) threads.emplace_back(run, wi);
        run(0);
        for (std::thread& t : threads) t.join();
    }
    for (size_t c = 0; any_part && c < n_chunks; ++c)
        for (size_t i : by_chunk[c]) {
            if (part[i] != 0) done[i] = failed_chunk[c] == 0 ? 1 : 0;
            else if (failed_chunk[c] != 0 && owner[i] >= 0 && part_worker[(size_t) owner[i]] != 0) done[i] = 0;
        }
    if (timing) {
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count();
        const auto after = stats();
        std::string line;
        for (size_t wi = 0; wi < W; ++wi) {
            char b[160];
            std::snprintf(b, sizeof b, "%s%s: %.1fms(w=%.1f) tx=%.1fKB rx=%.1fKB", wi ? "; " : "", address_[wi].c_str(),
                          after[wi].ms_wait - before[wi].ms_wait, after[wi].worker_ms - before[wi].worker_ms,
                          (double) (after[wi].sent - before[wi].sent) / 1024.0,
                          (double) (after[wi].received - before[wi].received) / 1024.0);
            line += b;
        }
        std::fprintf(stderr, "icarus: net_prefill L=%lld T=%lld items=%zu sum=%d wall=%.1fms [%s]\n",
                     (long long) layer, (long long) n_tok, items.size(), use_sum ? 1 : 0, wall_ms, line.c_str());
    }
    (void) err;
    return true;
}

bool NetGroup::lost(int64_t i) const {
    for (size_t w = 0; w < w_.size(); ++w) if (failed_[w] != 0 && w_[w]->owns(i)) return true;
    return false;
}

void NetGroup::count_recomputed(uint64_t n) {
    for (size_t i = 0; i < w_.size(); ++i)
        if (failed_[i] != 0) { w_[i]->count_recomputed(n); return; }
}

std::vector<NetExperts::Stats> NetGroup::stats() const {
    std::vector<NetExperts::Stats> out;
    for (const auto& w : w_) out.push_back(w->stats());
    return out;
}

std::string NetGroup::report(const std::vector<NetExperts::Stats>& since, double rounds) const {
    std::string out;
    for (size_t i = 0; i < w_.size(); ++i) {
        if (i > 0) out += "\n                         ";
        if (w_.size() > 1) out += address_[i] + ": ";
        out += w_[i]->report(i < since.size() ? since[i] : NetExperts::Stats{}, rounds);
    }
    return out;
}

}  // namespace strata::core

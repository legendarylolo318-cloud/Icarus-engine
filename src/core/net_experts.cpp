// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Routed experts on another machine over TCP: see include/strata/core/net_experts.hpp.
//
// Wire format (all little-endian; every message is a 16-byte header and `bytes` of payload):
//
//   header   u32 magic "XNEX" | u16 version | u16 type | u32 window | u32 bytes
//   Hello    u32 n_embd | u32 n_layers | u32 n_expert | u32 flags(0)                      host -> worker
//   HelloOk  u32 n_embd | u32 n_layers | u32 n_expert | u32 threads | held bitmap | u64 ram_free | u64 vram_free
//                                                                                            worker -> host
//   Request  u32 layer | u32 n_tok | u32 n_entries | u8 x_elem | u8 out_elem | u16 flags (bit 0: reply per entry;
//            bits 8-15: the activation type, with x_elem Act)
//            n_entries x { u16 tok | u16 expert | f32 weight } | n_tok rows of x_elem             host -> worker
//            (F32 / F16: n_embd values; Act: act_row_bytes of the layer's activation format)
//   Result   u32 layer | u32 n_tok | u8 out_elem | u8 reply | u8[2] 0 | f32 worker_ms
//            reply 0: n_tok x n_embd x out_elem (weighted sums); reply 1: n_entries x n_embd x out_elem (rows)
//                                                                                            worker -> host
//   Hold     u32 count | count x { u16 layer | u16 expert } (most wanted first)           host -> worker
//   HoldOk   u32 held | held bitmap (as HelloOk's) | u64 ram_used | u64 vram_used | u64 ram_free | u64 vram_free
//                                                                                            worker -> host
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

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#  error "the wire format is little-endian and net_experts.cpp copies fields as they are"
#endif

namespace strata::core::net {

namespace {

namespace cpu = strata::kernels::cpu;
using Clock = std::chrono::steady_clock;

constexpr size_t kHeader = 16;
constexpr uint32_t kMaxPayload = 64u << 20;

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
    if (h.magic != kMagic) { err = "not an XeStrata expert link (bad magic)"; return false; }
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

void accumulate_rows(float* acc, const float* row, float w, int64_t n) {
    for (int64_t i = 0; i < n; ++i) acc[i] += w * row[i];
}

// ===================================================== Client =====================================================

bool Client::connect(const std::string& host, uint16_t port, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
                     std::string& err) {
    close();
    if (!platform::tcp_connect(host, port, sock_, err)) return false;
    begin_msg(tx_);
    put<uint32_t>(tx_, n_embd);
    put<uint32_t>(tx_, n_layers);
    put<uint32_t>(tx_, n_expert);
    put<uint32_t>(tx_, 0);
    Header h;
    if (!send_msg(sock_, tx_, Msg::Hello, 0, err) || !recv_msg(sock_, h, rx_, err)) { close(); return false; }
    if (h.type == (uint16_t) Msg::Error) {
        err = "worker refused: " + std::string(rx_.begin(), rx_.end());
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
        close();
        return false;
    }
    w.held.assign(held, held + held_bytes);
    if (!r.get(w.ram_free) || !r.get(w.vram_free)) { err = "malformed reply to Hello"; close(); return false; }
    info_ = std::move(w);
    window_ = 0;
    pending_ = false;
    return true;
}

bool Client::hold(const std::vector<std::pair<int32_t, int32_t>>& want, std::string& err) {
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
    if (!send_msg(sock_, tx_, Msg::Hold, 0, err) || !recv_msg(sock_, h, rx_, err)) return false;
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
    for (int64_t i = 0; i < n_entries; ++i)
        if (entries[i].tok >= n_tok || entries[i].expert >= info_.n_expert) { err = "entry out of range"; return false; }
    const auto t0 = Clock::now();
    const int64_t H = info_.n_embd;
    begin_msg(tx_);
    put<uint32_t>(tx_, (uint32_t) layer);
    put<uint32_t>(tx_, (uint32_t) n_tok);
    put<uint32_t>(tx_, (uint32_t) n_entries);
    put<uint8_t>(tx_, (uint8_t) x_elem);
    put<uint8_t>(tx_, (uint8_t) out_elem);
    if (x_elem == Elem::Act && !act_ok(layer)) { err = "layer " + std::to_string(layer) + ": no Act inputs"; return false; }
    put<uint16_t>(tx_, (uint16_t) ((reply == Reply::Rows ? 1 : 0) |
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
    if (!recv_msg(sock_, h, rx_, err)) return false;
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
    if (oe == (uint8_t) Elem::F16) from_half(rows, partial, n_rows * H);
    else std::memcpy(partial, rows, (size_t) (n_rows * H) * sizeof(float));
    worker_ms_ += worker_ms;
    ms_wait_ += ms_since(t0);
    return true;
}

// ===================================================== Worker =====================================================

bool Worker::listen(const std::string& bind_addr, uint16_t port, std::string& err) {
    if (cfg_.fmt.size() != (size_t) cfg_.n_layers || cfg_.n_layers <= 0 || cfg_.n_expert <= 0 || !cfg_.blob) {
        err = "the worker's configuration is incomplete";
        return false;
    }
    return platform::tcp_listen(bind_addr, port, listener_, port_, err);
}

void Worker::serve(const std::atomic<bool>& stop) {
    while (!stop.load()) {
        if (!listener_.wait_readable(100)) continue;
        platform::TcpSocket s;
        std::string err;
        if (!platform::tcp_accept(listener_, s, err)) continue;
        std::string why;
        if (!handle(s, stop, why) && !why.empty() && why != "connection closed")
            std::fprintf(stderr, "xestrata: expert link from %s ended: %s\n", s.peer().c_str(), why.c_str());
        if (cfg_.on_disconnect) cfg_.on_disconnect();
    }
}

bool Worker::handle(platform::TcpSocket& s, const std::atomic<bool>& stop, std::string& err) {
    std::vector<uint8_t> in, out;
    std::vector<float> x, partial;
    std::vector<Entry> entries;
    const int64_t H = cfg_.fmt[0].n_embd;
    while (!stop.load()) {
        if (!s.wait_readable(100)) continue;
        Header h;
        if (!recv_msg(s, h, in, err)) {
            if (err != "connection closed") send_error(s, 0, err);
            return false;
        }
        Reader r{in.data(), in.size()};
        if (h.type == (uint16_t) Msg::Bye) return true;
        if (h.type == (uint16_t) Msg::Hello) {
            uint32_t n_embd = 0, n_layers = 0, n_expert = 0, flags = 0;
            if (!r.get(n_embd) || !r.get(n_layers) || !r.get(n_expert) || !r.get(flags)) {
                err = "malformed Hello";
                send_error(s, h.window, err);
                return false;
            }
            if ((int64_t) n_embd != H || (int) n_layers != cfg_.n_layers || (int) n_expert != cfg_.n_expert) {
                err = "the host's model (n_embd " + std::to_string(n_embd) + ", layers " + std::to_string(n_layers) +
                      ", experts " + std::to_string(n_expert) + ") is not this worker's (" + std::to_string(H) + ", " +
                      std::to_string(cfg_.n_layers) + ", " + std::to_string(cfg_.n_expert) + ")";
                send_error(s, h.window, err);
                return false;
            }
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
            if (!send_msg(s, out, Msg::HelloOk, h.window, err)) return false;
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
            if (!cfg_.assign(want, why)) {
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
        for (uint32_t i = 0; i < n_entries; ++i)
            if (!r.get(entries[i].tok) || !r.get(entries[i].expert) || !r.get(entries[i].weight) ||
                entries[i].tok >= n_tok || entries[i].expert >= (uint32_t) cfg_.n_expert) {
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
    if (cfg_.begin_layer) {
        std::vector<int32_t> ids((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) ids[(size_t) i] = entries[(size_t) i].expert;
        cfg_.begin_layer(layer, ids.data(), ne);
    }
    for (int64_t i = 0; i < nc;) {
        const uint16_t e = entries[(size_t) order[(size_t) i]].expert;
        const uint8_t* blob = cfg_.blob(layer, e);
        if (blob == nullptr) {
            err = "layer " + std::to_string(layer) + " expert " + std::to_string(e) + " is not held by this worker";
            return false;
        }
        int64_t j = i;
        while (j < nc && entries[(size_t) order[(size_t) j]].expert == e) ++j;
        for (int64_t a = i; a < j; a += cpu::MAXT) {
            cpu::ExpertJobMulti job;
            job.blob = blob;
            job.nt = (int) std::min<int64_t>(cpu::MAXT, j - a);
            for (int t = 0; t < job.nt; ++t) {
                const int32_t idx = order[(size_t) (a + t)];
                job.nact[t] = act_[entries[(size_t) idx].tok].bytes;
                job.out[t] = rows_.data() + (size_t) idx * (size_t) H;
            }
            jobs_.push_back(job);
        }
        i = j;
    }
    for (size_t i = 0; i < jobs_.size(); i += (size_t) cpu::ExpertPool::kMaxSplitMulti) {
        const int n = (int) std::min<size_t>((size_t) cpu::ExpertPool::kMaxSplitMulti, jobs_.size() - i);
        pool_.run_split_multi_native(f, jobs_.data() + i, n);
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

}  // namespace strata::core::net

namespace strata::core {

bool NetExperts::open(const std::string& host, uint16_t port, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
                      bool fp16_rows, std::string& err) {
    fp16_ = fp16_rows;
    n_embd_ = n_embd;
    pending_ = false;
    if (!client_.connect(host, port, n_embd, n_layers, n_expert, err)) return false;
    // the inputs in the layers' activation formats (the expert layout's); XESTRATA_NET_ACT=0 sends them as FP16
    const auto& lay = strata::kernels::cpu::expert_layout();
    const char* v = strata::env_get("NET_ACT");
    act_inputs_ = lay.native && !lay.mixed() && lay.fmt.size() >= n_layers && (v == nullptr || std::strcmp(v, "0") != 0);
    if (act_inputs_)
        client_.set_formats(std::vector<strata::kernels::cpu::NativeFmt>(lay.fmt.begin(), lay.fmt.begin() + n_layers));
    return true;
}

uint64_t NetExperts::copy_headroom(uint64_t outside, uint64_t avail, uint64_t budget, uint64_t usual,
                                   std::string& why) const {
    constexpr uint64_t small = 4ull << 30, gib = 1ull << 30;
    if (!client_.connected() || usual <= small) return usual;
    const net::WorkerInfo& w = client_.info();
    const uint64_t worker = (w.ram_free > 2 * gib ? w.ram_free - 2 * gib : 0) + w.vram_free / 10 * 9;
    uint64_t copy = avail > small ? avail - small : 0;
    if (budget > 0) copy = std::min(copy, budget);
    const bool fits = outside <= copy + worker;
    char line[320];
    std::snprintf(line, sizeof line,
                  "%.1f GiB of experts outside the VRAM cache; this host's copy could take %.1f GiB with %.0f GiB left "
                  "free, the worker %.1f GiB (%.1f GiB of RAM and %.1f of VRAM free): %s",
                  (double) outside / gib, (double) copy / gib, (double) small / gib, (double) worker / gib,
                  (double) w.ram_free / gib, (double) w.vram_free / gib,
                  fits ? "all held, the smaller headroom" : "some left for the files, the usual headroom");
    why = line;
    return fits ? small : usual;
}

std::string NetExperts::report(const Stats& since, double rounds) const {
    const Stats now = stats();
    if (rounds <= 0) rounds = 1;
    const double req = (double) (now.requests - since.requests);
    char line[512];
    std::snprintf(line, sizeof line,
                  "%.0f requests (%.1f a round), %.0f entries (%.1f a request); %.2f MB sent and %.2f MB received a "
                  "round; the host waited %.2f ms a round in finish (%.3f a request), the worker computed %.2f ms a round",
                  req, req / rounds, (double) (now.entries - since.entries),
                  req > 0 ? (double) (now.entries - since.entries) / req : 0.0,
                  (double) (now.sent - since.sent) / 1e6 / rounds, (double) (now.received - since.received) / 1e6 / rounds,
                  (now.ms_wait - since.ms_wait) / rounds, req > 0 ? (now.ms_wait - since.ms_wait) / req : 0.0,
                  (now.worker_ms - since.worker_ms) / rounds);
    return line;
}

bool NetExperts::assign(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                        const std::function<bool(int64_t, int64_t)>& local, int64_t& held, std::string& err) {
    held = 0;
    if (!client_.connected()) { err = "not connected"; return false; }
    const net::WorkerInfo& w = client_.info();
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
    if (!client_.hold(want, err)) return false;
    for (const auto& [l, e] : want) held += client_.holds(l, e) ? 1 : 0;
    return true;
}

bool NetExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                       const int32_t* kind, std::string& err, const float* w) {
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
    for (int64_t i = 0; i < n; ++i) {
        if ((kind != nullptr && kind[i] != -1) || ids[i] < 0 || !client_.holds(layer, ids[i])) continue;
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
        entries_.push_back({(uint16_t) st, (uint16_t) ids[i], sum_ ? w[i] : 1.0f});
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
    const net::Elem out_el = fp16_ ? net::Elem::F16 : net::Elem::F32;
    const net::Elem in_el = !fp16_ ? net::Elem::F32 : act_inputs_ && client_.act_ok(layer) ? net::Elem::Act : net::Elem::F16;
    if (!client_.begin(layer, xs, ns, entries_.data(), (int64_t) entries_.size(), in_el, out_el, err,
                       sum_ ? net::Reply::Sum : net::Reply::Rows)) {
        claimed_.assign((size_t) n, 0);
        return false;
    }
    if (sum_) ws_.assign(w, w + n);
    pending_ = true;
    claimed_total_ += entries_.size();
    return true;
}

bool NetExperts::finish(float* out, std::string& err) {
    if (!pending_) return true;
    pending_ = false;
    const size_t H = (size_t) n_embd_;
    if (sum_) {
        rows_.resize(tok_of_.size() * H);
        if (!client_.finish(rows_.data(), err)) return false;
        for (size_t e = 0; e < entries_.size(); ++e)   // every claimed entry's row zero, then each token's sum in its slot
            std::memset(out + (size_t) entry_row_[e] * H, 0, H * sizeof(float));
        for (size_t t = 0; t < tok_of_.size(); ++t) {
            const int32_t slot = slot_of_[t];
            const float wt = ws_[(size_t) slot];
            if (!(wt != 0.0f)) continue;   // a token whose weights are all zero adds nothing
            const float inv = 1.0f / wt;
            float* dst = out + (size_t) slot * H;
            const float* src = rows_.data() + t * H;
            for (size_t h = 0; h < H; ++h) dst[h] = src[h] * inv;
        }
        return true;
    }
    rows_.resize(entries_.size() * H);
    if (!client_.finish(rows_.data(), err)) return false;
    for (size_t e = 0; e < entries_.size(); ++e)
        std::memcpy(out + (size_t) entry_row_[e] * H, rows_.data() + e * H, H * sizeof(float));
    return true;
}

}  // namespace strata::core

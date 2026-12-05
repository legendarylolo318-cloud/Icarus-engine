// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The LAN links' frames, arrays and link measure: see include/strata/core/net_frame.hpp.
#include "strata/core/net_frame.hpp"
#include <algorithm>
#include <chrono>
#include <zstd.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define STRATA_NET_F16C 1
#endif

namespace strata::core::net {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr uint32_t kMaxPong = 1u << 20;
constexpr uint8_t kChunkZstd = 1;

uint16_t f32_to_f16_bits(float f) {   // IEEE half, rounded to nearest even, overflow to inf
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0));   // inf, nan
    if (ax >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);                                     // rounds past 65504
    if (ax < 0x38800000u) {                                                                         // a subnormal half
        if (ax < 0x33000000u) return (uint16_t) sign;
        const uint32_t m = (ax & 0x7fffffu) | 0x800000u;
        const int shift = 126 - (int) (ax >> 23);   // 14 .. 24
        uint32_t h = m >> shift;
        const uint32_t rest = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rest > half || (rest == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint32_t h = ((ax - 0x38000000u) >> 13);
    const uint32_t rest = ax & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, x;
    if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {   // a subnormal: normalized
            e = 113;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            x = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        x = sign | 0x7f800000u | (m << 13);
    } else {
        x = sign | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

#if defined(STRATA_NET_F16C)
__attribute__((target("avx,f16c"))) void f32_to_f16_f16c(const float* s, uint16_t* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), _mm256_cvtps_ph(_mm256_loadu_ps(s + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; ++i) d[i] = f32_to_f16_bits(s[i]);
}
__attribute__((target("avx,f16c"))) void f16_to_f32_f16c(const uint16_t* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(d + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i))));
    for (; i < n; ++i) d[i] = f16_bits_to_f32(s[i]);
}
bool have_f16c() {
    static const bool ok = __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx");
    return ok;
}
#endif

uint16_t f32_to_bf16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((x >> 16) | 0x40u);   // a nan stays one
    return (uint16_t) ((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

}  // namespace

bool Framer::send(platform::TcpSocket& s, std::vector<uint8_t>& buf, uint16_t type, uint32_t tag, std::string& err) const {
    if (buf.size() < kFrameHeader || buf.size() - kFrameHeader > kFrameMaxPayload) {
        err = std::string(what_) + ": a frame of " + std::to_string(buf.size()) + " bytes";
        return false;
    }
    FrameHeader h;
    h.magic = magic_;
    h.version = version_;
    h.type = type;
    h.tag = tag;
    h.bytes = (uint32_t) (buf.size() - kFrameHeader);
    std::memcpy(buf.data(), &h, kFrameHeader);
    return s.send_all(buf.data(), buf.size(), err);
}

bool Framer::recv(platform::TcpSocket& s, FrameHeader& h, std::vector<uint8_t>& payload, std::string& err) const {
    if (!s.recv_all(&h, kFrameHeader, err)) return false;
    if (h.magic != magic_) { err = std::string("not ") + what_ + " (bad magic)"; return false; }
    if (h.version != version_) {
        err = std::string(what_) + ": protocol version " + std::to_string(h.version) + ", this build speaks " +
              std::to_string(version_);
        return false;
    }
    if (h.bytes > kFrameMaxPayload) { err = std::string(what_) + ": a frame of " + std::to_string(h.bytes) + " bytes refused"; return false; }
    payload.resize(h.bytes);
    return h.bytes == 0 || s.recv_all(payload.data(), h.bytes, err);
}

void Framer::send_text(platform::TcpSocket& s, uint16_t type, uint32_t tag, const std::string& text) const {
    std::vector<uint8_t> b;
    begin(b);
    put_bytes(b, text.data(), std::min<size_t>(text.size(), 4096));
    std::string ignored;
    send(s, b, type, tag, ignored);
}

size_t wire_size(Wire w) { return w == Wire::F32 ? 4 : w == Wire::Raw ? 1 : 2; }

const char* wire_name(Wire w) {
    switch (w) {
        case Wire::F32: return "fp32";
        case Wire::F16: return "fp16";
        case Wire::BF16: return "bf16";
        case Wire::Raw: return "raw";
    }
    return "?";
}

bool parse_wire(const std::string& s, Wire& out) {
    if (s == "fp32" || s == "f32") out = Wire::F32;
    else if (s == "fp16" || s == "f16") out = Wire::F16;
    else if (s == "bf16") out = Wire::BF16;
    else return false;
    return true;
}

void to_wire(const float* src, int64_t n, Wire w, uint8_t* dst) {
    if (w == Wire::F32 || w == Wire::Raw) { std::memcpy(dst, src, (size_t) n * (w == Wire::F32 ? 4 : 1)); return; }
    auto* d = reinterpret_cast<uint16_t*>(dst);   // the caller's buffer is a vector's: aligned for uint16_t
    if (w == Wire::BF16) {
        for (int64_t i = 0; i < n; ++i) d[i] = f32_to_bf16_bits(src[i]);
        return;
    }
#if defined(STRATA_NET_F16C)
    if (have_f16c()) { f32_to_f16_f16c(src, d, n); return; }
#endif
    for (int64_t i = 0; i < n; ++i) d[i] = f32_to_f16_bits(src[i]);
}

void from_wire(const uint8_t* src, int64_t n, Wire w, float* dst) {
    if (w == Wire::F32 || w == Wire::Raw) { std::memcpy(dst, src, (size_t) n * (w == Wire::F32 ? 4 : 1)); return; }
    std::vector<uint16_t> tmp;   // the chunk's data sits at an odd offset in its frame: read through an aligned copy
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    if ((reinterpret_cast<uintptr_t>(src) & 1u) != 0) {
        tmp.resize((size_t) n);
        std::memcpy(tmp.data(), src, (size_t) n * 2);
        s = tmp.data();
    }
    if (w == Wire::BF16) {
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t x = (uint32_t) s[i] << 16;
            std::memcpy(&dst[i], &x, 4);
        }
        return;
    }
#if defined(STRATA_NET_F16C)
    if (have_f16c()) { f16_to_f32_f16c(s, dst, n); return; }
#endif
    for (int64_t i = 0; i < n; ++i) dst[i] = f16_bits_to_f32(s[i]);
}

bool send_array(const Framer& f, platform::TcpSocket& s, uint16_t type, uint32_t tag, int64_t n, Wire w, bool zstd,
                const std::function<bool(int64_t, int64_t, void*)>& fill, std::string& err, ArrayStats* stats,
                size_t chunk_bytes) {
    const auto t0 = Clock::now();
    const size_t esz = wire_size(w);
    const size_t cap = std::max<size_t>(esz, std::min<size_t>(chunk_bytes == 0 ? kChunkBytes : chunk_bytes, kChunkBytes));
    const int64_t per = (int64_t) (cap / esz);
    std::vector<float> host;
    std::vector<uint8_t> wire, packed, frame;
    ArrayStats st;
    for (int64_t first = 0; first < n || (n == 0 && first == 0); first += per) {
        const int64_t count = std::min<int64_t>(per, n - first);
        const size_t raw = (size_t) count * esz;
        wire.resize(raw);
        if (count > 0) {
            if (w == Wire::Raw) {
                if (!fill(first, count, wire.data())) { if (err.empty()) err = "the array's source failed"; return false; }
            } else {
                host.resize((size_t) count);
                if (!fill(first, count, host.data())) { if (err.empty()) err = "the array's source failed"; return false; }
                to_wire(host.data(), count, w, wire.data());
            }
        }
        uint8_t flags = 0;
        const uint8_t* data = wire.data();
        size_t bytes = raw;
        if (zstd && raw > 0) {
            packed.resize(ZSTD_compressBound(raw));
            const size_t z = ZSTD_compress(packed.data(), packed.size(), wire.data(), raw, 1);
            if (!ZSTD_isError(z) && z < raw) { flags = kChunkZstd; data = packed.data(); bytes = z; }
        }
        Framer::begin(frame);
        put<uint64_t>(frame, (uint64_t) n);
        put<uint64_t>(frame, (uint64_t) first);
        put<uint32_t>(frame, (uint32_t) count);
        put<uint8_t>(frame, (uint8_t) w);
        put<uint8_t>(frame, flags);
        put<uint16_t>(frame, 0);
        put<uint32_t>(frame, (uint32_t) raw);
        put_bytes(frame, data, bytes);
        if (!f.send(s, frame, type, tag, err)) return false;
        st.raw += raw;
        st.sent += bytes;
        ++st.chunks;
        if (n == 0) break;
    }
    st.ms = ms_since(t0);
    if (stats != nullptr) *stats = st;
    return true;
}

bool send_array(const Framer& f, platform::TcpSocket& s, uint16_t type, uint32_t tag, const void* src, int64_t n, Wire w,
                bool zstd, std::string& err, ArrayStats* stats, size_t chunk_bytes) {
    const size_t esz = w == Wire::Raw ? 1 : 4;
    return send_array(f, s, type, tag, n, w, zstd,
                      [&](int64_t first, int64_t count, void* dst) {
                          std::memcpy(dst, static_cast<const uint8_t*>(src) + (size_t) first * esz, (size_t) count * esz);
                          return true;
                      },
                      err, stats, chunk_bytes);
}

bool recv_array(const Framer& f, platform::TcpSocket& s, uint16_t type, int64_t n, Wire w,
                const std::function<bool(int64_t, int64_t, const void*)>& take, std::string& err, ArrayStats* stats,
                const std::function<void(const FrameHeader&, const std::vector<uint8_t>&)>& on_other) {
    const auto t0 = Clock::now();
    const size_t esz = wire_size(w);
    std::vector<uint8_t> payload, unpacked;
    std::vector<float> host;
    ArrayStats st;
    int64_t next = 0;
    do {
        FrameHeader h;
        if (!f.recv(s, h, payload, err)) return false;
        if (h.type != type) {
            if (on_other) on_other(h, payload);
            if (err.empty()) err = "a frame of type " + std::to_string(h.type) + " in an array of type " + std::to_string(type);
            return false;
        }
        ByteReader r{payload.data(), payload.size()};
        uint64_t total = 0, first = 0;
        uint32_t count = 0, raw = 0;
        uint8_t wb = 0, flags = 0;
        uint16_t pad = 0;
        if (!r.get(total) || !r.get(first) || !r.get(count) || !r.get(wb) || !r.get(flags) || !r.get(pad) || !r.get(raw) ||
            total != (uint64_t) n || first != (uint64_t) next || (uint64_t) count > (uint64_t) n - first ||
            wb != (uint8_t) w || (size_t) raw != (size_t) count * esz || raw > kChunkBytes || (n > 0 && count == 0)) {
            err = "a malformed array chunk";
            return false;
        }
        const uint8_t* data = r.p + r.o;
        const size_t bytes = r.left();
        if ((flags & kChunkZstd) != 0) {
            unpacked.resize(raw);
            const size_t z = ZSTD_decompress(unpacked.data(), raw, data, bytes);
            if (ZSTD_isError(z) || z != raw) { err = "an array chunk that does not decompress"; return false; }
            data = unpacked.data();
        } else if (bytes != raw) {
            err = "a malformed array chunk";
            return false;
        }
        if (count > 0) {
            if (w == Wire::Raw) {
                if (!take((int64_t) first, count, data)) { if (err.empty()) err = "the array's sink failed"; return false; }
            } else {
                host.resize(count);
                from_wire(data, count, w, host.data());
                if (!take((int64_t) first, count, host.data())) { if (err.empty()) err = "the array's sink failed"; return false; }
            }
        }
        st.raw += raw;
        st.sent += bytes;
        ++st.chunks;
        next += count;
    } while (next < n);
    st.ms = ms_since(t0);
    if (stats != nullptr) *stats = st;
    return true;
}

bool recv_array(const Framer& f, platform::TcpSocket& s, uint16_t type, void* dst, int64_t n, Wire w, std::string& err,
                ArrayStats* stats, const std::function<void(const FrameHeader&, const std::vector<uint8_t>&)>& on_other) {
    const size_t esz = w == Wire::Raw ? 1 : 4;
    return recv_array(f, s, type, n, w,
                      [&](int64_t first, int64_t count, const void* src) {
                          std::memcpy(static_cast<uint8_t*>(dst) + (size_t) first * esz, src, (size_t) count * esz);
                          return true;
                      },
                      err, stats, on_other);
}

bool measure_link(const Framer& f, platform::TcpSocket& s, uint16_t ping, uint16_t pong, int pings, size_t bytes,
                  LinkSpeed& out, std::string& err) {
    std::vector<uint8_t> tx, rx;
    const auto once = [&](size_t payload, uint32_t back, double& ms) {
        const auto t0 = Clock::now();
        Framer::begin(tx);
        put<uint32_t>(tx, back);
        tx.resize(tx.size() + payload, 0);
        FrameHeader h;
        if (!f.send(s, tx, ping, 0, err) || !f.recv(s, h, rx, err)) return false;
        if (h.type != pong || rx.size() != back) { err = "malformed reply to Ping"; return false; }
        ms = ms_since(t0);
        return true;
    };
    std::vector<double> t((size_t) std::max(1, pings));
    for (double& ms : t)
        if (!once(3000, 3000, ms)) return false;
    std::nth_element(t.begin(), t.begin() + (std::ptrdiff_t) (t.size() / 2), t.end());
    out.rtt_ms = t[t.size() / 2];
    out.mb_s = 0;
    if (bytes > 0) {
        double ms = 0;
        if (!once(std::min<size_t>(bytes, kFrameMaxPayload - 4), 0, ms)) return false;
        out.mb_s = (double) bytes / 1e3 / std::max(0.001, ms);
    }
    return true;
}

bool answer_ping(const Framer& f, platform::TcpSocket& s, uint16_t pong, uint32_t tag, const std::vector<uint8_t>& payload,
                 std::string& err) {
    ByteReader r{payload.data(), payload.size()};
    uint32_t back = 0;
    if (!r.get(back) || back > kMaxPong) { err = "malformed Ping"; return false; }
    std::vector<uint8_t> out;
    Framer::begin(out);
    out.resize(out.size() + back, 0);
    return f.send(s, out, pong, tag, err);
}

}  // namespace strata::core::net

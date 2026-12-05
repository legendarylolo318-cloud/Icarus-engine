// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// The frames of the engine's LAN links, shared by every protocol that runs over a platform::TcpSocket (and TLS on it):
// a 16-byte header of fixed little-endian fields (magic, version, type, tag, payload bytes), then the payload.  A
// protocol is its magic and version: a frame of another protocol, or of another version of this one, is refused
// before its payload is read, so two protocols on two ports never mistake each other's frames.
//
// Large arrays (a hidden state, a layer's weights) go as a run of chunk frames, each at most kChunkBytes, so that the
// sender can convert and send one chunk while the next is still being produced (a device-to-host copy) and the
// receiver can use one while the next is on the wire.  Floats go in one of the wire precisions (Wire); any chunk may
// be zstd-compressed when that is smaller.
//
// No pointers and no machine layout on the wire: another architecture can speak it.
#include "strata/core/net_link.hpp"
#include "strata/platform/tcp.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace strata::core::net {

struct FrameHeader {
    uint32_t magic = 0;
    uint16_t version = 0;
    uint16_t type = 0;
    uint32_t tag = 0;     ///< the protocol's own (a request's number, a window)
    uint32_t bytes = 0;   ///< the payload's
};
static_assert(sizeof(FrameHeader) == 16, "the header is 16 bytes on the wire");
inline constexpr size_t kFrameHeader = 16;
inline constexpr uint32_t kFrameMaxPayload = 64u << 20;
/// The largest array chunk's payload (its data; the chunk's own fields come on top).
inline constexpr size_t kChunkBytes = 4u << 20;

template <class T>
void put(std::vector<uint8_t>& b, T v) {
    const size_t o = b.size();
    b.resize(o + sizeof v);
    std::memcpy(&b[o], &v, sizeof v);
}
inline void put_bytes(std::vector<uint8_t>& b, const void* p, size_t n) {
    const size_t o = b.size();
    b.resize(o + n);
    if (n > 0) std::memcpy(&b[o], p, n);
}

/// Reads a payload's fields in order; each get() is false past the end.
struct ByteReader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t o = 0;
    template <class T>
    bool get(T& v) {
        if (o + sizeof v > n) return false;
        std::memcpy(&v, p + o, sizeof v);
        o += sizeof v;
        return true;
    }
    const uint8_t* take(size_t k) {
        if (k > n - o) return nullptr;
        const uint8_t* r = p + o;
        o += k;
        return r;
    }
    size_t left() const { return n - o; }
};

/// One protocol's frames.
class Framer {
public:
    /// `what`: the protocol's name in errors ("the image link").
    Framer(uint32_t magic, uint16_t version, const char* what) : magic_(magic), version_(version), what_(what) {}
    uint32_t magic() const { return magic_; }
    uint16_t version() const { return version_; }
    /// `buf` emptied to the header's room; the payload is put after it.
    static void begin(std::vector<uint8_t>& buf) { buf.assign(kFrameHeader, 0); }
    /// Fills the header of `buf` (begun with begin()) and sends it all.
    bool send(platform::TcpSocket& s, std::vector<uint8_t>& buf, uint16_t type, uint32_t tag, std::string& err) const;
    /// Reads one frame: the header, then the payload into `payload`.  False with `err` on a failure, another
    /// protocol's or version's header, or a payload over kFrameMaxPayload.
    bool recv(platform::TcpSocket& s, FrameHeader& h, std::vector<uint8_t>& payload, std::string& err) const;
    /// A frame of `type` with `text` as its payload (the protocols' Error); its own failure is ignored.
    void send_text(platform::TcpSocket& s, uint16_t type, uint32_t tag, const std::string& text) const;

private:
    uint32_t magic_;
    uint16_t version_;
    const char* what_;
};

/// The precision of floats on the wire.  Raw: bytes as they are (an array of uint8).
enum class Wire : uint8_t { F32 = 0, F16 = 1, BF16 = 2, Raw = 3 };
size_t wire_size(Wire w);
const char* wire_name(Wire w);
/// "fp32", "fp16", "bf16" (also "f32", "f16"), false for anything else.
bool parse_wire(const std::string& s, Wire& out);
/// `n` floats to the wire's form (F16, BF16: rounded to nearest even; F32: copied) and back.  Not for Raw.
void to_wire(const float* src, int64_t n, Wire w, uint8_t* dst);
void from_wire(const uint8_t* src, int64_t n, Wire w, float* dst);

/// What one array's transfer took.
struct ArrayStats {
    uint64_t raw = 0;     ///< the array's bytes in the wire precision
    uint64_t sent = 0;    ///< the chunks' bytes as sent (compressed where that was smaller)
    double ms = 0;        ///< the whole transfer, conversions included
    uint32_t chunks = 0;
};

/// Sends `n` elements as chunk frames of `type`: each chunk's payload is { u64 total, u64 first, u32 count, u8 wire,
/// u8 flags (1: zstd), u16 0, u32 raw bytes } and its data.  `fill(first, count, dst)` writes elements [first, first +
/// count) as floats into dst (a device copy may be waited for there); for Wire::Raw it writes `count` bytes instead
/// (`dst` is then a uint8_t* cast).  `zstd`: each chunk compressed at level 1 and sent so where that is smaller.
/// `chunk_bytes` (0: kChunkBytes) bounds a chunk's data.
bool send_array(const Framer& f, platform::TcpSocket& s, uint16_t type, uint32_t tag, int64_t n, Wire w, bool zstd,
                const std::function<bool(int64_t first, int64_t count, void* dst)>& fill, std::string& err,
                ArrayStats* stats = nullptr, size_t chunk_bytes = 0);
/// The same from a host array of floats (or bytes for Raw).
bool send_array(const Framer& f, platform::TcpSocket& s, uint16_t type, uint32_t tag, const void* src, int64_t n, Wire w,
                bool zstd, std::string& err, ArrayStats* stats = nullptr, size_t chunk_bytes = 0);
/// Receives the chunk frames of one array of `n` elements of `type` (in order: a frame of another type, a gap, a
/// count past `n` or another wire precision than `w` fails).  `take(first, count, src)` gets each chunk's elements as
/// floats (bytes for Raw) as it arrives: the caller copies them on (to its array, a device, a file).  `on_other`
/// (optional): a frame of another type that arrives first (an Error): its header and payload, and the receive fails.
bool recv_array(const Framer& f, platform::TcpSocket& s, uint16_t type, int64_t n, Wire w,
                const std::function<bool(int64_t first, int64_t count, const void* src)>& take, std::string& err,
                ArrayStats* stats = nullptr,
                const std::function<void(const FrameHeader&, const std::vector<uint8_t>&)>& on_other = {});
/// The same into a host array of floats (bytes for Raw).
bool recv_array(const Framer& f, platform::TcpSocket& s, uint16_t type, void* dst, int64_t n, Wire w, std::string& err,
                ArrayStats* stats = nullptr,
                const std::function<void(const FrameHeader&, const std::vector<uint8_t>&)>& on_other = {});

/// The link's measure, as every protocol answers it: a Ping { u32 back, padding } is answered by a frame of `back`
/// zero bytes.  The median round trip of `pings` 3 KB pings, and with `bytes` > 0 the speed at which that many go
/// out (MB/s, the reply's round trip included).
bool measure_link(const Framer& f, platform::TcpSocket& s, uint16_t ping, uint16_t pong, int pings, size_t bytes,
                  LinkSpeed& out, std::string& err);
/// A Ping's answer (the other end of measure_link).  False on a malformed Ping (over 1 MiB asked back) or a send's failure.
bool answer_ping(const Framer& f, platform::TcpSocket& s, uint16_t pong, uint32_t tag, const std::vector<uint8_t>& payload,
                 std::string& err);

}  // namespace strata::core::net

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// The image link: a second PC (the image helper) that holds and computes part of an image model for this PC's image
// engine.  It is a protocol of its own (magic "XNIM", its own port, 5557 by default) on the LAN links' shared parts:
// net_frame.hpp's frames and arrays, net_listener.hpp's connections, the machine's pairing (net_tls.hpp: a host paired
// for the expert link is paired for this one too) and a BlobStore of layer shards.  The expert link's protocol and
// worker are not touched by it.
//
// A session: the host's Hello; Load names the model (a fingerprint) and the helper's layer shards by SHA-256; the
// helper takes each from its cache or asks the host for it (AskBlob -> a Raw array of BlobChunk frames) and loads
// them; then Run frames carry one stage's input array and get its output back (a DiT's hidden state through the
// helper's layer range); Release gives the memory back.  A Run is its header (stage, wire, sizes, the host's meta),
// the input as RunIn chunks, and the answer: the output as RunOut chunks and RunOk (the helper's time), or an Error.  Info, Ping and Stats need no session.
//
// The helper's own work (what Load builds and what Run computes) is its configuration's (ImageHelperConfig): this file
// is the protocol alone, host-side and testable without a GPU.
#include "strata/core/blob_store.hpp"
#include "strata/core/net_frame.hpp"
#include "strata/core/net_link.hpp"
#include "strata/core/net_listener.hpp"
#include "strata/core/net_tls.hpp"
#include "strata/platform/sha256.hpp"
#include "strata/platform/tcp.hpp"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::image::net {

inline constexpr uint32_t kMagic = 0x4D494E58u;   ///< "XNIM" read as little-endian bytes 58 4E 49 4D
inline constexpr uint16_t kVersion = 1;
inline constexpr uint16_t kDefaultPort = 5557;

enum class Msg : uint16_t {
    Hello = 1, HelloOk = 2, Info = 3, InfoOk = 4, Ping = 5, Pong = 6, Stats = 7, StatsOk = 8,
    Load = 9, LoadOk = 10, AskBlob = 11, BlobChunk = 12, Run = 13, RunIn = 14, RunOut = 15, RunOk = 16,
    Release = 17, ReleaseOk = 18, Bye = 19, Error = 20
};

/// The image link's frames.
const core::net::Framer& framer();

/// One shard of the helper's share: a valid safetensors file of its own, named by its SHA-256.
struct Shard {
    platform::Sha256Digest id{};
    uint64_t bytes = 0;
};

/// What a Load asks the helper to build.
struct LoadSpec {
    platform::Sha256Digest model{};   ///< the whole model's fingerprint (shard_fingerprint over the file's header)
    uint32_t kind = 0;                ///< the model (ModelKind)
    uint32_t layer_begin = 0, layer_end = 0;
    uint64_t vram_budget = 0, ram_budget = 0;   ///< what the helper may take (0: what it has free)
    std::vector<Shard> shards;        ///< in order: the files the share is built from (a layer range: one a layer)
};
enum class ModelKind : uint32_t {
    test = 0, hunyuanimage3 = 1, qi = 2, moss = 3, mf = 4, anima = 5, component = 6, wan = 7
};
/// The model's name as the helper's log shows it ("an unknown model" for one this build does not know).
inline const char* model_kind_name(uint32_t k) {
    switch ((ModelKind) k) {
    case ModelKind::test: return "test";
    case ModelKind::hunyuanimage3: return "HunyuanImage 3.0";
    case ModelKind::qi: return "Qwen-Image";
    case ModelKind::moss: return "MOSS";
    case ModelKind::mf: return "Mage-Flow";
    case ModelKind::anima: return "Anima";
    case ModelKind::component: return "VAE decoder";
    case ModelKind::wan: return "Wan 2.2";
    }
    return "an unknown model";
}

/// What the helper says of itself (HelloOk, InfoOk).
struct HelperInfo {
    uint64_t ram_free = 0, vram_free = 0;
    float ram_gbps = 0, gpu_gbps = 0, stream_gbps = 0;   ///< 0: not measured
    bool stats = false;                                  ///< it answers Stats
};

/// What LoadOk reports.
struct Loaded {
    uint64_t ram_used = 0, vram_used = 0;
    uint32_t resident = 0;   ///< layers resident in its VRAM
    uint64_t fetched = 0;    ///< shard bytes the host sent (the rest came from the helper's cache)
};

// ------------------------------------------------------------------ the helper ----------------------------------------

struct ImageHelperConfig {
    /// This machine's free memory and speeds, for Hello and Info.
    std::function<void(HelperInfo&)> info;
    /// This machine's load now, a JSON object (machine_stats_json); unset: Stats is not offered.
    std::function<std::string()> stats;
    /// Builds the share `spec` names from its shards' files (in spec.shards' order), giving back what it held before.
    /// False with `err`.
    std::function<bool(const LoadSpec& spec, const std::vector<std::filesystem::path>& files, Loaded& out, std::string& err)> load;
    /// One stage: `in` through the loaded share into `out` (`stage` and `meta` are the host's: which pass, the rows'
    /// shape).  False with `err`.
    std::function<bool(uint32_t stage, const std::vector<uint8_t>& meta, const std::vector<float>& in, std::vector<float>& out,
                       std::string& err)> run;
    /// Gives back what load() built (also called when the host goes away).
    std::function<void()> release;
    /// The shards' cache (open); where a shard is kept between sessions.
    core::BlobStore* cache = nullptr;
};

class ImageHelper {
public:
    explicit ImageHelper(ImageHelperConfig cfg) : cfg_(std::move(cfg)) {}
    /// One host's connection, until it says Bye, closes, or `stop` is set.  Returns the reason it ended ("" for a Bye).
    std::string serve(platform::TcpSocket& s, const std::atomic<bool>& stop);
    uint64_t runs() const { return runs_; }

private:
    bool load(platform::TcpSocket& s, const std::vector<uint8_t>& payload, uint32_t tag, std::string& err);
    ImageHelperConfig cfg_;
    bool loaded_ = false;
    uint64_t runs_ = 0;
};

// ------------------------------------------------------------------ the host ------------------------------------------

/// Where the host gets a shard's bytes when the helper asks for them: `fill(index, offset, n, dst)`.
using ShardSource = std::function<bool(uint32_t index, uint64_t offset, uint64_t n, uint8_t* dst, std::string& err)>;

/// What one Run took.
struct RunStats {
    double ms = 0;            ///< the whole round trip
    double send_ms = 0, recv_ms = 0;
    double helper_ms = 0;     ///< the helper's own compute (RunOk)
    uint64_t sent = 0, received = 0;
};

class ImageClient {
public:
    /// Connects through `tls` (null: plain) and says Hello.  `refused`: something answered that is not a paired image
    /// helper.
    bool connect(const std::string& host, uint16_t port, std::shared_ptr<core::net::Tls> tls, int timeout_ms,
                 std::string& err, bool& refused);
    void close();
    /// Closes the socket immediately without sending Bye (for drops/timeouts).
    void drop() { sock_.close(); timeout_.reset(); }
    bool connected() const { return sock_.valid(); }
    bool idle_closed() { return !sock_.valid() || sock_.wait_readable(0); }
    const HelperInfo& info() const { return info_; }
    bool measure(core::net::LinkSpeed& out, int pings, size_t bytes, std::string& err);
    bool stats(std::string& out, std::string& err);
    /// Loads `spec` on the helper, sending the shards it does not have from `source`.  `progress(sent bytes, shards
    /// done, shards)`: optional.
    bool load(const LoadSpec& spec, const ShardSource& source, Loaded& out, std::string& err,
              const std::function<void(uint64_t, uint32_t, uint32_t)>& progress = {});
    /// One stage on the helper: `n_in` floats of `in` out as `wire` (zstd where it is smaller, with `zstd`), `n_out`
    /// floats back into `out`.
    bool run(uint32_t stage, const std::vector<uint8_t>& meta, const float* in, int64_t n_in, float* out, int64_t n_out,
             core::net::Wire wire, bool zstd, std::string& err, RunStats* stats = nullptr);
    bool release(std::string& err);
    /// The time limit of each send and receive (ms), or 0 to return to the adaptive 50x slowest-reply rule.
    void set_timeout(int ms);
    int reply_timeout_ms() const;

private:
    bool ask(Msg q, std::vector<uint8_t>& tx, Msg want, std::string& err);
    platform::TcpSocket sock_;
    std::shared_ptr<core::net::Tls> tls_;
    HelperInfo info_;
    core::net::LinkTimeout timeout_{1, 30000, 3000, 30000};
    int fixed_timeout_ms_ = 0;
    std::vector<uint8_t> tx_, rx_;
    uint32_t tag_ = 0;
};

/// Single-file SHA-256 cached by file size and mtime under `cache_dir` (used for GGUF / whole-component blobs).
bool hash_file_cached(const std::string& path, const std::filesystem::path& cache_dir, platform::Sha256Digest& id,
                      uint64_t& size_out, std::string& err);

/// Asks a helper what it has free without a session (setup's question, the planner's probe).
bool ask_helper(const std::string& host, uint16_t port, core::net::Tls* tls, HelperInfo& out, core::net::LinkSpeed* link,
                bool& refused, std::string& err);

// ------------------------------------------------------------------ the shards ----------------------------------------

/// A safetensors file cut into shards, each a valid safetensors file of its own: shard 0 holds the tensors no layer
/// owns (and the header's metadata, as every shard does), shard 1 + l the tensors whose names start with
/// `prefix` + l + "." (HunyuanImage 3.0's "model.layers.").  Built from the header alone; the bytes are read from the
/// file as they are sent.
class ShardedFile {
public:
    /// False with `err` on a file that is not safetensors.  `layers`: the layer count (each one's tensors cut out).
    bool open(const std::string& path, const std::string& prefix, int layers, std::string& err);
    int layers() const { return layers_; }
    /// The shard's size in bytes.
    uint64_t bytes(int shard) const;
    /// Bytes [offset, offset + n) of `shard` into dst.
    bool read(int shard, uint64_t offset, uint64_t n, uint8_t* dst, std::string& err) const;
    /// The SHA-256 of every shard (reads the whole file once; `cache_dir` keeps them for the file's size and time, empty:
    /// none).
    bool hashes(std::vector<platform::Sha256Digest>& out, const std::filesystem::path& cache_dir, std::string& err) const;
    /// The fingerprint of the model: the SHA-256 of the file's header.
    const platform::Sha256Digest& fingerprint() const { return fingerprint_; }

private:
    struct Piece { uint64_t src = 0, bytes = 0; };   // a tensor's bytes in the file, in the shard's order
    struct Part {
        std::string header;          // the shard's 8-byte length and its JSON header
        std::vector<Piece> pieces;
        uint64_t data = 0;           // its data section's bytes
    };
    std::string path_;
    int layers_ = 0;
    uint64_t file_size_ = 0;
    int64_t file_time_ = 0;
    std::vector<Part> parts_;
    platform::Sha256Digest fingerprint_{};
};

}  // namespace strata::image::net

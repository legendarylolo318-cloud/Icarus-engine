// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Routed experts on another machine, over TCP (docs: NETWORK_MOE_RECON.md).
//
// The host keeps the dense weights, the state and its own expert tiers.  A worker holds a static set of experts (a
// slice of (layer, expert) pairs) and answers one request per MoE layer: "these tokens, these experts, these router
// weights" -> the weighted sum of those experts' outputs, one row per token.  Summing on the worker is what keeps the
// reply to one row per token (5 KB as FP16) instead of one per expert; the host adds the partial rows into its own
// combine.  The arithmetic is the CPU pool's native path (ggml-cpu's dot products), so a worker needs no GPU.
//
// The wire format has no pointers and no machine layout in it: fixed little-endian fields, so a worker on another
// architecture (an Apple device) can speak it.  One request is in flight per window and layer: begin() sends,
// finish() receives, and the host's own expert work runs in between.

#include "strata/core/net_split.hpp"
#include "strata/core/net_link.hpp"
#include "strata/core/net_tls.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/platform/sha256.hpp"
#include "strata/platform/tcp.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core::net {

inline constexpr uint32_t kMagic = 0x58454E58u;   ///< "XNEX" read as little-endian bytes 58 4E 45 58
inline constexpr uint16_t kVersion = 5;   ///< 2: Hold / HoldOk; 3: Elem::Act, the worker's free memory; 4: the layout's
                                          ///< fingerprint in Hello, Verify / VerifyOk; 5: the layout itself in Hello, the
                                          ///< experts' hashes and bytes during a Hold, Ping / Pong
inline constexpr uint32_t kMaxTokens = 256;       ///< tokens per request (a decode window is at most 16)
inline constexpr uint32_t kMaxEntriesPerToken = 32;

enum class Msg : uint16_t { Hello = 1, HelloOk = 2, Request = 3, Result = 4, Error = 5, Bye = 6, Hold = 7, HoldOk = 8, Verify = 9, VerifyOk = 10,
                            AskHashes = 11, Hashes = 12, AskBlob = 13, Blob = 14, Ping = 15, Pong = 16, Info = 17, InfoOk = 18,
                            Stats = 19, StatsOk = 20, Bench = 21, BenchOk = 22 };
/// The element format of the rows on the wire.
/// Act: each input row in the layer's CPU activation format (native_quant_act's bytes, a ggml vec_dot_type: Q8_K for the
/// i-quants, Q8_0 / Q8_1 for others), which the worker's CPU kernels take as they are; only on the input side, and only
/// for a layer whose format act_wire_ok() takes (else F16).
enum class Elem : uint8_t { F32 = 0, F16 = 1, Act = 2 };

/// Whether a layer's inputs can go as Elem::Act: a plain ggml activation format of 8 bits (Q8_K, Q8_0, Q8_1), not a
/// Hadamard-folded, canonical-order or Q2_0 layer's; and the bytes of one such row.
bool act_wire_ok(const kernels::cpu::NativeFmt& f);
size_t act_row_bytes(const kernels::cpu::NativeFmt& f);
/// An Elem::Act row back to floats (exact: scale x int8), for a device that takes floats (the worker's GPU slice).
void act_to_float(const kernels::cpu::NativeFmt& f, const uint8_t* row, float* x);
/// The SHA-256 of what the two machines' experts must share to be computed alike: each layer's types, widths and blob
/// layout.  It tells other quantizations of one shape apart; Verify compares the weights themselves.
platform::Sha256Digest layout_fingerprint(const std::vector<kernels::cpu::NativeFmt>& fmt);
/// How many layers from the first are laid out the same in both: their experts can stay when a host comes back with a
/// layer more or less (a draft layer switched on or off, which is the last one).
size_t same_layers(const std::vector<kernels::cpu::NativeFmt>& a, const std::vector<kernels::cpu::NativeFmt>& b);
/// Whether a layout can go to a worker without model files: plain native experts, alike in each layer, with nothing
/// beside their bytes (no Hadamard folding, no R1Q2 tables, no column scales).  `why`: what does not.
bool layout_wire_ok(const std::vector<kernels::cpu::NativeFmt>& fmt, std::string& why);

/// What a request's reply holds: one row per token, the weighted sum of that token's entries (Sum: the router's weights
/// go with the request), or one row per entry, unweighted, in the entries' order (Rows: what the CPU pool writes, so the
/// engine's combine is unchanged; five to ten times the bytes).
enum class Reply : uint8_t { Sum = 0, Rows = 1 };

/// A request with this flag names parts of experts too (NetGroup's XESTRATA_NET_PARTS): the host's layout has each layer
/// twice, whole experts in the first half and this worker's parts of them in the second, and `expert` + n_expert is the part
/// of `expert` in the layer's second copy.  Whole experts and parts run in one request, one reply.
inline constexpr uint16_t kPartsFlag = 2;

/// One expert a token wants from the worker: row `tok` of the request's input, expert `expert`, the router's weight.
struct Entry {
    uint16_t tok = 0;
    uint16_t expert = 0;
    float weight = 0.0f;
};

/// acc[0, n) += w * row[0, n): the one accumulation both sides use, so the host and the tests add in the same way.
void accumulate_rows(float* acc, const float* row, float w, int64_t n);

/// What the host learns about the worker when it connects.
struct WorkerInfo {
    uint32_t n_embd = 0, n_layers = 0, n_expert = 0, threads = 0;
    uint64_t ram_free = 0, vram_free = 0;   ///< the worker's free RAM and VRAM when it answered (0: unknown / no GPU)
    bool streams = false;        ///< it has no model files: during a Hold it asks the host for the experts
    bool stats = false;          ///< it answers Stats (HelloOk's flag bit 1; an older worker does not)
    bool bench = false;          ///< it answers Bench (HelloOk's flag bit 2; per-layer ms/expert)
    std::vector<uint8_t> held;   ///< n_layers x ceil(n_expert / 8) bits: the (layer, expert) pairs the worker holds
    bool holds(int64_t layer, int64_t expert) const {
        const size_t row = (n_expert + 7) / 8;
        return layer >= 0 && layer < (int64_t) n_layers && expert >= 0 && expert < (int64_t) n_expert &&
               (held[(size_t) layer * row + (size_t) (expert >> 3)] >> (expert & 7) & 1) != 0;
    }
    bool parts = false;      ///< a request may name parts of experts (kPartsFlag)
};

/// What a Hold's worker asks the host for, when it has no model files: the experts' hashes, then the bytes of those it
/// does not have on its disk.
struct HoldServer {
    /// The SHA-256 of each of `pairs`, in order.
    std::function<bool(const std::vector<std::pair<int32_t, int32_t>>& pairs, std::vector<platform::Sha256Digest>& out)> hashes;
    std::function<bool(int64_t layer, int64_t expert, std::vector<uint8_t>& bytes)> blob;
    /// Optional: `done` of about `planned` experts are loaded there, `sent` bytes went over the link so far.
    std::function<void(uint32_t done, uint32_t planned, uint64_t sent)> progress;
};

/// What a worker says of itself before any model is named (setup's question, --net-info).
struct MachineInfo {
    uint64_t ram_free = 0, vram_free = 0;
    uint32_t threads = 0;
    bool streams = false;
    float ram_gbps = 0, gpu_gbps = 0;   ///< how fast its CPU reads the RAM and its GPU the VRAM (0: not measured, or an older worker)
};
/// This machine's own, as a worker says them: the engines' measurements for the choice of a split (split_predict.hpp).
/// `gpu`: the engine device (negative: none).  Takes a second or two, and never fails: what cannot be measured is 0.
void measure_machine(int gpu, float& ram_gbps, float& gpu_gbps);
/// `icarus-engine --machine-info`: this PC's MachineInfo as --net-info prints a helper's.
int machine_info_main();
/// Asks the worker at `host`:`port` over `tls` (null: plain).  `refused`: something answered that is not a worker this
/// machine may use.  A worker from before Info answers with an error (false, not refused).
bool ask_machine(const std::string& host, uint16_t port, Tls* tls, MachineInfo& out, LinkSpeed* link, bool& refused, std::string& err);

/// The host's end: one connection to one worker.
class Client {
public:
    /// Connects and checks the worker's geometry against the host's (`n_embd`, `n_layers`, `n_expert`).
    /// `layout` (layout_fingerprint's; null: not compared): a worker whose layers differ refuses.  `timeout_ms`: for the
    /// connection, and again for the answer.  refused() then says whether a worker answered and is the wrong one.
    /// `fmt` (null: not sent): the layers' formats, from which a worker without model files sets itself up.
    bool connect(const std::string& host, uint16_t port, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
                 std::string& err, const platform::Sha256Digest* layout = nullptr, int timeout_ms = 5000,
                 const std::vector<kernels::cpu::NativeFmt>* fmt = nullptr);
    void close();
    /// Connections from here on go through `tls`, to a paired worker only (null: plain, for tests and measurements).
    void set_tls(std::shared_ptr<Tls> tls) { tls_ = std::move(tls); }
    /// Ends the connection without a Bye: a peer that is gone or out of step.
    void drop() { sock_.close(); pending_ = false; }
    /// Ends it from another thread, so that a call waiting in this one returns.
    void interrupt() { sock_.shutdown_both(); }
    bool connected() const { return sock_.valid(); }
    bool refused() const { return refused_; }
    /// The time limit of finish() and of each send (milliseconds; 30 s until set).
    void set_timeout(int ms) { sock_.set_timeout(ms); }
    /// With no request in flight the worker has nothing to say: a readable socket is one it closed.
    bool idle_closed() { return !sock_.valid() || (!pending_ && sock_.wait_readable(0)); }
    /// The worker's SHA-256 of each expert of `pairs` as it holds it (its RAM, its VRAM where that can be read back).
    bool verify(const std::vector<std::pair<int32_t, int32_t>>& pairs, std::vector<platform::Sha256Digest>& out,
                std::string& err);
    /// Goes on from another connection's cumulative counters (a worker that came back).
    void carry_counters(const Client& o) {
        ms_begin_ += o.ms_begin_; ms_wait_ += o.ms_wait_; worker_ms_ += o.worker_ms_;
        sent_ += o.sent_; received_ += o.received_; requests_ += o.requests_;
    }
    const WorkerInfo& info() const { return info_; }
    bool holds(int64_t layer, int64_t expert) const { return info_.holds(layer, expert); }
    /// Asks the worker to hold `want` ((layer, expert) pairs, the host's most wanted first) and nothing else: it loads
    /// what fits (its GPU first, then its RAM) and answers with what it holds now, which holds() then reports.  A worker
    /// that cannot load a slice refuses (false with `err`).  `serve`: answers a worker without model files (null: refused).
    bool hold(const std::vector<std::pair<int32_t, int32_t>>& want, std::string& err, const HoldServer* serve = nullptr);
    /// The bytes of experts the last hold() sent.
    uint64_t hold_sent() const { return hold_sent_; }
    /// With no request in flight: the median round trip of `pings` messages of a request's size (3 KB each way) and, with
    /// `bytes` > 0, the speed at which that many go to the worker.  False when it does not answer within `timeout_ms`.
    bool measure(LinkSpeed& out, int pings, size_t bytes, int timeout_ms, std::string& err);
    /// With no request in flight, from a worker that offers it (info().stats): its load now, a JSON object.
    bool stats(std::string& out, std::string& err);
    /// With no request in flight, from a worker that offers it (info().bench): measures ms per expert (1 token) for
    /// each listed layer's format on the worker's CPU pool.
    bool bench(const std::vector<uint32_t>& layers, std::vector<float>& ms_per_expert, std::string& err);
    /// After hold(): what the worker's slice takes (RAM, VRAM) and what it has left free.
    struct HeldMemory { uint64_t ram_used = 0, vram_used = 0, ram_free = 0, vram_free = 0; };
    const HeldMemory& held_memory() const { return held_mem_; }
    /// Whether the worker's last HoldOk said which experts its GPUs compute, and whether (layer, expert) is one.
    bool tells_device() const { return !on_device_.empty(); }
    bool on_device(int64_t layer, int64_t expert) const {
        const size_t at = (size_t) layer * ((info_.n_expert + 7) / 8) + (size_t) (expert >> 3);
        return at < on_device_.size() && (on_device_[at] >> (expert & 7) & 1u) != 0;
    }
    /// The layers' formats, for Elem::Act inputs (the host's expert layout; the worker checks its own against them).
    void set_formats(std::vector<kernels::cpu::NativeFmt> f) { fmt_ = std::move(f); }
    bool act_ok(int64_t layer) const {
        return layer >= 0 && layer < (int64_t) fmt_.size() && act_wire_ok(fmt_[(size_t) layer]);
    }

    /// Sends the request for one layer: `x` is n_tok rows of n_embd floats (the layer's normed input), `entries` the
    /// (token, expert, weight) triples the worker is to compute.  `x_elem` / `out_elem`: the rows' format going and
    /// coming (FP16 halves each).  Returns at once; the worker computes while the host does its own share.
    bool begin(int64_t layer, const float* x, int64_t n_tok, const Entry* entries, int64_t n_entries, Elem x_elem,
               Elem out_elem, std::string& err, Reply reply = Reply::Sum);
    /// Waits for the reply to the last begin().  `partial` is n_tok rows of n_embd floats (Sum): each token's weighted
    /// sum of the worker's experts (zero for a token with no entry), which the host adds into its combine; or
    /// n_entries rows (Rows): entry i's expert output, unweighted.
    bool finish(float* partial, std::string& err);

    // cumulative, for the per-window evidence line
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }
    uint32_t pending_layer() const { return pending_layer_; }   ///< of the last request
    double last_worker_ms() const { return last_worker_ms_; }   ///< the last reply's
    double worker_ms() const { return worker_ms_; }
    uint64_t bytes_sent() const { return sent_; }
    uint64_t bytes_received() const { return received_; }
    uint64_t requests() const { return requests_; }

private:
    platform::TcpSocket sock_;
    std::shared_ptr<Tls> tls_;
    WorkerInfo info_;
    uint32_t window_ = 0;
    bool pending_ = false, refused_ = false;
    int64_t pending_tok_ = 0, pending_entries_ = 0;
    Reply pending_reply_ = Reply::Sum;
    Elem pending_out_ = Elem::F32;
    uint32_t pending_layer_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0, worker_ms_ = 0, last_worker_ms_ = 0;
    double wait_ema_us_ = 300.0;   // finish()'s recent waits, for its spin
    uint64_t sent_ = 0, received_ = 0, requests_ = 0;
    std::vector<uint8_t> tx_, rx_;
    uint64_t hold_sent_ = 0;
    HeldMemory held_mem_;
    std::vector<uint8_t> on_device_;   ///< HoldOk's bitmap of the GPUs' experts
    std::vector<kernels::cpu::NativeFmt> fmt_;
};

/// A device beside the worker's CPU pool (a GPU holding some of the experts): for each request it takes the entries whose
/// experts it holds and computes them while the pool does the rest.
class Accelerator {
public:
    virtual ~Accelerator() = default;
    /// Starts the entries this device holds (setting claimed[i] = 1 for each) and returns without waiting.  `x` is n_tok
    /// rows of n_embd floats.  False with `err` on a failure.
    virtual bool begin(int64_t layer, const float* x, int64_t n_tok, const Entry* entries, int64_t n_entries,
                       uint8_t* claimed, std::string& err) = 0;
    /// Waits for the last begin() and writes each claimed entry's row (the expert's output, unweighted, n_embd floats)
    /// at rows + i * n_embd.
    virtual bool finish(float* rows, std::string& err) = 0;
};

/// The host as a Hold's worker sees it: where experts come from when it has no model files.  Not thread-safe.  After a
/// false the link is gone and the Hold has failed.
class HostBlobs {
public:
    virtual ~HostBlobs() = default;
    /// `done` of about `planned` experts are loaded, for the host's progress line.
    virtual bool hashes(const std::vector<std::pair<int32_t, int32_t>>& pairs, uint32_t done, uint32_t planned,
                        std::vector<platform::Sha256Digest>& out, std::string& err) = 0;
    /// The expert's `n` bytes.  The caller compares them with the hash.
    virtual bool blob(int64_t layer, int64_t expert, uint8_t* dst, size_t n, std::string& err) = 0;
};

/// The worker's side: what it holds and how it computes.
struct WorkerConfig {
    int n_layers = 0, n_expert = 0;
    /// The layers' native expert geometry (kernels::cpu::native_fmt), one per layer.
    std::vector<kernels::cpu::NativeFmt> fmt;
    /// The blob of (layer, expert) in `fmt[layer]`'s layout, or null where the worker does not hold it.  It must stay
    /// valid for the worker's life (a mapped file, a RAM arena).
    std::function<const uint8_t*(int64_t layer, int64_t expert)> blob;
    /// Optional zero-copy 3-tensor view {gate, up, down} for a GGUF-backed worker (--hold-all), avoiding per-request
    /// staging copies.  When true, the pool reads the three tensors directly from the mapping.
    std::function<bool(int64_t layer, int64_t expert, const uint8_t** roles)> blob_roles;
    /// Optional: the layout `blob` holds (layer, expert) in where it is not `fmt[layer]`'s (iq_pack.hpp), else null;
    /// `expert` < 0: the layout most of the layer's experts will be in, for Bench.  The pointer outlives the request.
    std::function<const kernels::cpu::NativeFmt*(int64_t layer, int64_t expert)> held_fmt;
    /// Whether the worker holds (layer, expert): what it announces.  Unset: `blob` is asked.
    std::function<bool(int64_t layer, int64_t expert)> holds;
    /// Called once per request, before the blobs are asked, with the request's experts (a file source ages the blobs it
    /// assembled for the layer before; the pointers `blob` returns then stay valid until the next call).  Optional.
    std::function<void(int64_t layer, const int32_t* experts, int64_t n)> begin_layer;
    /// Optional: the bytes of (layer, expert) as they are held, where `blob` is not what computes it (a GPU's copy), for
    /// Verify.  False: `blob`'s are taken.
    std::function<bool(int64_t layer, int64_t expert, std::vector<uint8_t>& bytes)> held_copy;
    /// Optional: the hash of the bytes (layer, expert) was made from, where held_fmt holds it in another layout.
    std::function<bool(int64_t layer, int64_t expert, platform::Sha256Digest& digest)> held_digest;
    /// Optional: a device that computes the experts it holds beside the CPU pool (the caller's; it outlives the worker).
    Accelerator* accel = nullptr;
    /// Optional: a host's Hold.  Loads `want` (most wanted first) as far as the machine holds it and drops what it held
    /// before; `holds` and `blob` answer for the new set after it returns.  Unset: Hold is refused.  `host`: where a
    /// worker without model files gets the experts.
    std::function<bool(const std::vector<std::pair<int32_t, int32_t>>& want, HostBlobs& host, std::string& err)> assign;
    /// A worker without model files: takes the layout each host sends (n_layers, n_expert and fmt above are then the last
    /// host's, empty before the first).  False with `err`: it cannot compute it.
    std::function<bool(const std::vector<kernels::cpu::NativeFmt>& fmt, int64_t n_expert, std::string& err)> configure;
    /// The addresses that may connect (as TcpSocket::peer() writes them, without the port); empty: any.
    std::vector<std::string> allow;
    /// TLS, and only paired hosts (null: plain).  Handshakes run beside the host being served and each other, so a machine
    /// that is not paired neither gets in nor keeps a paired one out.
    std::shared_ptr<Tls> tls;
    /// Optional: this machine's free RAM and VRAM now (reported in HelloOk and HoldOk).
    std::function<void(uint64_t& ram_free, uint64_t& vram_free)> memory;
    /// Optional: the RAM and VRAM the slice a Hold loaded takes (reported in HoldOk).
    std::function<void(uint64_t& ram_used, uint64_t& vram_used)> slice_bytes;
    /// Optional: whether (layer, expert) is computed by `accel` (reported in HoldOk: the two places' speeds differ).
    std::function<bool(int64_t layer, int64_t expert)> on_device;
    /// Optional: called when a host's connection ends, so a worker can give back the slice that host's Hold loaded (the
    /// next host's Hello then reports the memory as free, and the machine has it back while no host is connected).
    std::function<void()> on_disconnect;
    float ram_gbps = 0, gpu_gbps = 0;        ///< this machine's speeds (measure_machine), for a host's Info
    /// Optional: this machine's load now, a JSON object (machine_stats_json), for a host's Stats.  Unset: HelloOk does
    /// not offer it.
    std::function<std::string()> stats;
};

class Worker {
public:
    /// `pool` computes the experts (the caller's: its threads, its placement).
    Worker(WorkerConfig cfg, kernels::cpu::ExpertPool& pool) : cfg_(std::move(cfg)), pool_(pool) {}
    bool listen(const std::string& bind_addr, uint16_t port, std::string& err);
    uint16_t port() const { return port_; }
    /// Serves connections one at a time until `stop` is set (checked every 100 ms while idle).
    void serve(const std::atomic<bool>& stop);
    uint64_t requests() const { return requests_; }

private:
    bool handle(platform::TcpSocket& s, const std::atomic<bool>& stop, std::string& err);
    bool allowed(const platform::TcpSocket& s, std::string& addr) const;
    void serve_one(platform::TcpSocket& s, const std::atomic<bool>& stop);
    void serve_tls(const std::atomic<bool>& stop);
    /// Hello's layout (a worker without model files): checked, and given to cfg_.configure.
    bool take_layout(const uint8_t* p, size_t n, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert, uint32_t flags,
                     const uint8_t* fingerprint, std::string& err);
    /// `act`: n_tok rows in the layer's activation format (Elem::Act), else null (the rows are quantized from `x`).
    bool compute(uint32_t layer, int64_t n_tok, const float* x, const uint8_t* act, const std::vector<Entry>& entries,
                 std::vector<float>& partial, bool per_entry, std::string& err);
    WorkerConfig cfg_;
    kernels::cpu::ExpertPool& pool_;
    platform::TcpSocket listener_;
    uint16_t port_ = 0;
    uint64_t requests_ = 0;
    std::vector<kernels::cpu::NativeAct> act_;
    std::vector<float> rows_;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_;
    std::vector<kernels::cpu::NativeFmt> zc_fmts_;
    std::vector<uint8_t> claimed_;
};

}  // namespace strata::core::net

namespace strata::core {

/// The host's tier for the engine's expert dispatch (ExpertDispatch::net), in the shape of RemoteExperts: begin() claims
/// the entries a CPU would serve that the worker holds, sends them and returns; owns() says which are claimed; finish()
/// waits and writes each claimed entry's row (the expert's output, unweighted, as the CPU pool writes it) into `out`,
/// so the GPU's combine is as it was.  The input rows go as FP32 and the output rows too unless `fp16_rows` (half the
/// bytes; rounds the expert outputs to FP16, which the engine's checks have not seen).
class NetExperts {
public:
    NetExperts() = default;
    ~NetExperts();
    NetExperts(const NetExperts&) = delete;
    NetExperts& operator=(const NetExperts&) = delete;

    /// True with a worker connected, and also when none answered: the host then starts without it and takes it in when it
    /// comes (online() tells).  `insecure` (or XESTRATA_NET_INSECURE=1): no encryption and no pairing, for a worker started
    /// the same way; else TLS to a paired worker only.  False with `err`: a worker answered and is the wrong one (another model or version).
    bool open(const std::string& host, uint16_t port, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert,
              bool fp16_rows, std::string& err, bool insecure = false);
    void close();
    /// Before open(): this worker also takes parts of experts, the share [lo, hi) of `of` of each one's hidden values.
    void set_part(int lo, int hi, int of) { part_lo_ = lo; part_hi_ = hi; part_of_ = of; }
    bool takes_parts() const { return part_of_ > 0; }
    /// The worker holds its part of (layer, expert).
    bool holds_part(int64_t layer, int32_t expert) const {
        return part_of_ > 0 && client_.connected() && client_.holds(layer + layers(), expert);
    }
    /// The model's layers (n_layers_ counts a worker of parts' twice), and the bytes of this worker's part of an expert.
    int64_t layers() const { return part_of_ > 0 ? n_layers_ / 2 : n_layers_; }
    uint64_t part_bytes(int64_t layer) const { return fmt_[(size_t) (layer + layers())].bytes; }
    /// open() was called and the address is a worker's: the dispatch asks this tier, also while the worker is away.
    bool configured() const { return configured_; }
    bool online() const { return client_.connected(); }
    /// The worker holds (layer, expert): a CPU-served entry for it goes over the link.
    bool holds(int64_t layer, int32_t expert) const { return client_.connected() && client_.holds(layer, expert); }
    /// .. and computes it on its GPU (a worker that does not say: false).
    bool on_gpu(int64_t layer, int32_t expert) const {
        return holds(layer, expert) && !on_gpu_.empty() && on_gpu_[(size_t) layer * n_expert_ + (size_t) expert] != 0;
    }
    /// The bytes of (layer, expert) on this host, for comparing them with the worker's.  Called from the reconnecting
    /// thread too.
    using BlobFn = std::function<bool(int64_t layer, int64_t expert, std::vector<uint8_t>& bytes)>;
    /// `up`: the worker's experts are its again (held() answers for them); else it is gone.  On the engine's thread.
    using ChangeFn = std::function<void(bool up)>;
    /// The split: the worker holds the experts this host would read from its files and no others.  `ranked`: every
    /// (layer, expert) pair, the most used first (the profile; remote_ranking spreads the rest); `local(layer, expert)`:
    /// the host keeps it in its VRAM or RAM.  The worker loads the others, the most used first, as far as its GPU and RAM
    /// take them; `held` then counts the pairs it holds.  A sample of them (one a layer and 16 more) is compared with
    /// `blob`'s bytes by SHA-256.  False with `err` when the worker refuses or holds other weights.  With the worker away
    /// it only remembers what to ask for (held 0, true).
    bool assign(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                const std::function<bool(int64_t, int64_t)>& local, int64_t& held, std::string& err, BlobFn blob = {},
                ChangeFn change = {});
    /// Assigns an explicit list of (layer, expert) pairs (most wanted first, no fallback pairs appended).
    bool assign_exact(const std::vector<std::pair<int32_t, int32_t>>& want, int64_t& held, std::string& err,
                      BlobFn blob = {}, ChangeFn change = {});
    /// Last measured link round-trip time in milliseconds (0 if not yet measured).
    double rtt_ms() const { return rtt_ms_; }
    /// Measures ms per expert for every layer (deduplicated by format) on this worker; false if unsupported or failed.
    bool bench_layers(std::vector<float>& ms_per_layer, std::string& err);
    /// What the replies so far, this run's and those of the runs before, say about the worker's speed: its GPU's experts
    /// (0) and its RAM's (1), from the answers' requests that only one of the two computed.  Bench times empty weights,
    /// which an ungated expert's sparse product skips, and no GPU.
    const SplitSpeed& speed(int place) const { return speed_[place]; }
    /// A reply is about to start, on the engine's thread: takes in a worker that has come back (a thread of this tier
    /// reconnects, has it load its experts again and compares them meanwhile) and notices one that closed.
    void between_replies();
    /// No reply runs from here until the next between_replies(): a thread looks after the link meanwhile, every 2 s, so a
    /// worker that closed or came back while nobody asks anything is noticed and taken in then.  `say` gets the state
    /// when it changes (state_news()'s words); it is called on that thread, never while a reply runs.
    void idle(const std::function<void(const std::string&)>& say);
    /// Entries computed on this host because the worker did not answer, and how often it was lost.
    uint64_t recomputed() const { return recomputed_; }
    uint64_t losses() const { return losses_; }
    void count_recomputed(uint64_t n) { recomputed_ += n; }
    /// The state for the server's status when it changed since the last call, else "" ("online", "slow": online over a
    /// link too slow for it, "offline").  Printed by the engines between whole lines, as the downgrades are.
    std::string state_news();
    /// The RAM to leave beside this host's RAM copy of the experts.  `usual`: the headroom without a worker (kept for
    /// the page cache of the experts read from the files).  When the experts outside the VRAM cache (`outside` bytes) fit
    /// this host's copy with a smaller headroom (4 GiB; `budget` caps the copy, 0: none) together with what the worker
    /// said it has free (its RAM less 2 GiB, nine tenths of its VRAM), nothing is left to read from the files and that
    /// smaller headroom is returned, as it is when no more than 2 GiB is left (the page cache in that headroom holds
    /// it); else `usual` (Unsloth's UD-IQ4_XS, which the two machines cannot hold: a 3 GiB
    /// headroom starved the page cache, 4.1 tok/s against 17, 2026-12-01).  `why` gets the numbers.
    uint64_t copy_headroom(uint64_t outside, uint64_t avail, uint64_t budget, uint64_t usual, std::string& why) const;
    /// copy_headroom()'s rule for workers that take `worker` bytes in all.
    static uint64_t headroom_rule(uint64_t worker, const std::string& who, uint64_t outside, uint64_t avail, uint64_t budget,
                                  uint64_t usual, std::string& why);
    /// What the worker said it can take: its free RAM less 2 GiB, nine tenths of its free VRAM.
    uint64_t room() const;
    /// The state as it is ("online", "slow", "offline"), whether said already or not.
    const std::string& state() const { return state_; }
    /// For a worker of this PC, and with XESTRATA_NET_HOT=1 for every one (0: none): the pairs of `ranked` (most used first, without those `here` says this host's GPUs hold) that fill
    /// nine tenths of the worker's free VRAM: the RAM copy leaves them out, and assign(), which names the most used first,
    /// gives them to the worker's GPU.  Empty: off, or no worker.
    std::vector<std::pair<int32_t, int32_t>> hot_pairs(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                       const std::function<bool(int64_t, int64_t)>& here,
                                                       const std::function<uint64_t(int64_t, int64_t)>& bytes) const;
    /// `ids` (n_tok x k), `x` (n_tok rows of n_embd), `kind[i]` the plan's classification (-1: a CPU candidate; null:
    /// every entry).  Sends one request for the claimed entries, if any.
    /// `w` (n_tok x k, the router's weights as the combine applies them; null: none): with them the worker sends back
    /// one weighted sum per token instead of one row per entry (a fifth to a tenth of the bytes), and finish() writes
    /// each token's sum into its claimed entry of largest weight, divided by that weight, and zeros into its other
    /// claimed entries, so the combine's w x row gives the sum.  Only the tokens with a claimed entry are sent.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
               std::string& err, const float* w = nullptr);
    /// `part` (n_tok x k, null: none): entries to ask this worker's part of, whatever `kind` says.
    bool begin_parts(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                     std::string& err, const float* w, const uint8_t* part);
    /// A worker that cannot be reached while sending claims nothing (true all the same): the CPU computes the entries.
    bool owns(int64_t i) const { return i >= 0 && i < (int64_t) claimed_.size() && claimed_[(size_t) i] != 0; }
    /// False with `err` when the worker did not answer in time, or at all: the link is dropped, `out` is as it was and
    /// owns() still names the entries, which the caller computes itself (the dispatch does, in net_recompute).
    /// `add`: the rows are added to `out`, whose claimed ones the caller has set to zero (parts of one expert).
    bool finish(float* out, std::string& err, bool add = false);
    /// Batched prefill: sends up to net::kMaxTokens tokens and explicit (tok, expert, weight) entries.
    /// When `use_sum` is true, requests Reply::Sum (1 weighted sum row per touched token, ~6-8x less wire RX)
    /// and finish_prefill writes sum/w_slot into the token's largest-weight claimed slot and 0 into the others;
    /// when false (e.g. XESTRATA_EXACT=1), requests Reply::Rows (unweighted per-entry rows).
    bool begin_prefill(int64_t layer, const float* x, int64_t n_tok, const std::vector<net::Entry>& entries,
                       const std::vector<float*>& outs, bool use_sum, std::string& err);
    /// `add`: as finish(), under this lock.
    bool finish_prefill(std::string& err, std::mutex* add = nullptr);
    const net::Client& client() const { return client_; }
    uint64_t claimed_entries() const { return claimed_total_; }
    /// Cumulative counters for the run's report; two snapshots' difference is a stretch of it (the decode).
    struct Stats {
        uint64_t requests = 0, sent = 0, received = 0, entries = 0;
        double ms_begin = 0, ms_wait = 0, worker_ms = 0;
    };
    Stats stats() const {
        return {client_.requests(), client_.bytes_sent(), client_.bytes_received(), claimed_total_,
                client_.ms_begin(), client_.ms_wait(), client_.worker_ms()};
    }
    /// One report line for the stretch from `since` to now over `rounds` (decode rounds, or tokens): the requests and
    /// entries, the bytes each way, the host's wait in finish() and the worker's own compute, per round.
    std::string report(const Stats& since, double rounds) const;

    /// Reorders `ranking` for the host's local RAM complement when a network helper is online: completes as many full
    /// layers as possible in local RAM (cheapest non-VRAM byte count first, ties by layer index) so those layers incur
    /// zero network RTTs, concentrating remote experts into the fewest layers.  XESTRATA_NET_PACK_LAYERS=0 disables it.
    /// `room`: the bytes the copy can take.  Below half of what VRAM does not hold, few layers would be whole and the
    /// copy would hold mostly experts that are rarely routed to: the ranking's own order stays.
    static std::vector<std::pair<int32_t, int32_t>> pack_local_ranking(
        const std::vector<std::pair<int32_t, int32_t>>& ranking, int64_t n_layers, int64_t n_expert,
        const std::function<bool(int64_t, int64_t)>& in_vram,
        const std::function<uint64_t(int64_t, int64_t)>& bytes, uint64_t room = UINT64_MAX);

private:
    bool connect_to(net::Client& c, std::string& err, int timeout_ms) const;
    void tend();         ///< between_replies' work: the engine's thread, or the watcher while idle_ (under turn_)
    void watch_loop();
    /// The sample's hashes, the worker's against this host's.  False with `err`: other weights, or no answer (`wrong` tells).
    bool check_weights(net::Client& c, bool& wrong, std::string& err) const;
    void lose(const std::string& why);
    /// Measures the link and says when it is slow, or no longer is (state_).  False: no answer.
    bool check_link(net::Client& c, bool speed, std::string& err);
    /// hold() with this host's experts behind it, for a worker without model files.
    bool hold_on(net::Client& c, std::string& err);
    void start_retry();
    void retry_loop();
    int reply_timeout_ms() const;
    /// Every 2 s, while serving (say_ set) and with no request in flight: the worker's load (Stats), written to stdout as
    /// `INFO net_stats=HOST:PORT {json}` for the server's monitor.  A few hundred bytes each way.  Under turn_.
    void poll_stats();

    bool configured_ = false;
    std::string host_;
    uint16_t port_ = 0;
    uint32_t n_layers_ = 0, n_expert_ = 0;
    int part_lo_ = 0, part_hi_ = 0, part_of_ = 0;   ///< set_part; 0: whole experts only
    std::vector<int64_t> part_from_;                ///< a layer's first hidden value of this worker's part
    platform::Sha256Digest layout_{};
    bool have_layout_ = false, send_layout_ = false;
    std::vector<platform::Sha256Digest> hashes_;   ///< the experts' SHA-256 as far as a worker asked (have_hash_)
    std::vector<uint8_t> have_hash_;
    std::chrono::steady_clock::time_point link_checked_{};
    bool link_slow_ = false;
    double rtt_ms_ = 0.0;
    std::vector<kernels::cpu::NativeFmt> fmt_;
    std::vector<std::pair<int32_t, int32_t>> want_;
    BlobFn blob_;
    ChangeFn change_;
    /// The speeds' file for this worker and this model's layout under the cache directory; "" where there is none.
    std::string speed_path() const;
    void load_speed();
    void save_speed();
    void note_speed();            ///< the reply just taken in, into speed_
    SplitSpeed speed_[2];
    double speed_saved_ = 0;      ///< replies counted when the file was last written
    std::vector<uint8_t> on_gpu_;   ///< [layer * n_expert + expert]: in the worker's VRAM
    std::vector<uint16_t> seen_;
    double slowest_ms_ = 0;       ///< the slowest reply lately (it fades): what the time limit follows
    uint64_t replies_ = 0, recomputed_ = 0, losses_ = 0;
    std::string state_, state_said_;
    // the reconnecting thread: `next_` is ready once `ready_` is set, and is the engine thread's from then on
    std::thread retry_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false, ready_ = false;
    // the watcher: it touches the link only under turn_ and while idle_, which between_replies() ends under turn_
    std::thread watch_;
    std::mutex turn_;
    bool idle_ = false;
    std::function<void(const std::string&)> say_;
    std::chrono::steady_clock::time_point stats_at_{};
    std::shared_ptr<net::Tls> tls_;
    net::Client next_;
    net::Client client_;
    bool fp16_ = false, pending_ = false, act_inputs_ = false;
    int64_t n_embd_ = 0;
    std::vector<uint8_t> claimed_;
    std::vector<net::Entry> entries_;
    std::vector<int32_t> entry_row_;
    std::vector<float*> prefill_outs_;
    std::vector<int32_t> prefill_slot_of_;
    std::vector<float> prefill_slot_w_;
    bool prefill_sum_ = false;
    std::vector<float> rows_, xs_, ws_;
    std::vector<int32_t> tok_of_, slot_of_;   ///< Sum: per sent token its window token, and the slot its sum goes to
    bool sum_ = false;
    int64_t k_ = 0;
    uint64_t claimed_total_ = 0;
};

/// Several workers (--net-experts A:PORT,B:PORT): PCs on the network, and the other GPUs of this one, each with a worker of its
/// own.  What the dispatch and the engines ask one NetExperts they ask this: the workers hold different experts, each gets the
/// requests for its own, and a lost one's entries alone are computed here.  With one worker it only passes on.
class NetGroup {
public:
    static constexpr size_t kMost = 8;
    /// `addresses`: HOST:PORT, or several with commas.  A worker of this PC (127.0.0.1, localhost) is spoken to without
    /// encryption and pairing: it listens there only, and no network carries it.
    bool open(const std::string& addresses, uint32_t n_embd, uint32_t n_layers, uint32_t n_expert, bool fp16_rows,
              std::string& err, bool insecure = false);
    void close() { for (auto& w : w_) w->close(); }
    size_t size() const { return w_.size(); }
    const NetExperts& at(size_t i) const { return *w_[i]; }
    const std::string& address(size_t i) const { return address_[i]; }
    bool configured() const { return !w_.empty(); }
    bool online() const;   ///< one of them at least
    bool holds(int64_t layer, int32_t expert) const;
    bool on_gpu(int64_t layer, int32_t expert) const;
    /// Experts of this machine the workers hold a second copy of, in this order, in the RAM the others leave free: one
    /// can then give its place here to another without having to be read from the files afterwards.  Before assign.
    void set_spares(std::vector<std::pair<int32_t, int32_t>> spares) { spares_ = std::move(spares); }
    /// `used`: the experts a token routes to in each layer.  As NetExperts::assign, worker by worker, each what the ones before it do not hold.  `change` gets whether any is online.
    bool assign(const std::vector<std::pair<int32_t, int32_t>>& ranked, const std::function<bool(int64_t, int64_t)>& local,
                int64_t& held, std::string& err, NetExperts::BlobFn blob = {}, NetExperts::ChangeFn change = {},
                int64_t used = 8);
    void between_replies() { for (auto& w : w_) w->between_replies(); }
    void idle(const std::function<void(const std::string&)>& say);
    /// The state for the server's status when it changed: "online" or "slow" while one worker answers, else "offline".
    std::string state_news();
    uint64_t copy_headroom(uint64_t outside, uint64_t avail, uint64_t budget, uint64_t usual, std::string& why) const;
    std::vector<std::pair<int32_t, int32_t>> hot_pairs(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                                       const std::function<bool(int64_t, int64_t)>& here,
                                                       const std::function<uint64_t(int64_t, int64_t)>& bytes) const;
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
               std::string& err, const float* w = nullptr);
    bool owns(int64_t i) const;
    /// False when a worker did not answer: lost(i) names its entries, the others' rows are in `out`.
    bool finish(float* out, std::string& err);
    /// One routed expert evaluation during prefill: token `tok` (in [0, n_tok)), `expert`, router `weight`, output `out` (n_embd floats).
    struct PrefillItem {
        int32_t tok;
        int32_t expert;
        float weight;
        float* out;
    };
    /// Computes `items` on the online workers holding each expert, chunked into batches of at most net::kMaxTokens
    /// tokens per RPC so all workers run in parallel and reuse expert weights across tokens.  When `use_sum` is true
    /// (default outside XESTRATA_EXACT=1), uses Reply::Sum to cut return wire traffic ~6-8x.  Sets `done[i] = 1` for
    /// each written row; any item left 0 (e.g. a dropped worker) is left for the caller's local fallback.
    bool run_prefill(int64_t layer, const float* x, int64_t n_tok, const std::vector<PrefillItem>& items,
                     std::vector<uint8_t>& done, std::string& err, bool use_sum = true);
    bool lost(int64_t i) const;
    void count_recomputed(uint64_t n);
    std::vector<NetExperts::Stats> stats() const;
    std::string report(const std::vector<NetExperts::Stats>& since, double rounds) const;   ///< a line a worker

private:
    std::string combined() const;
    /// Every worker of parts is there and holds its part of (layer, expert): they compute it together.
    bool holds_parts(int64_t layer, int32_t expert) const;
    size_t parts_ = 0;                        ///< the workers of parts at open(); fewer now: no expert is whole in them
    std::vector<uint8_t> part_;               ///< the request's entries computed in parts
    bool any_part_ = false;
    std::vector<std::unique_ptr<NetExperts>> w_;
    std::vector<std::string> address_;
    std::vector<std::pair<int32_t, int32_t>> spares_;
    std::vector<uint8_t> failed_;
    std::vector<int32_t> kind_;
    std::mutex say_mu_;                       ///< the watchers' threads, one a worker
    std::vector<std::string> states_;
    std::string said_;
};

}  // namespace strata::core

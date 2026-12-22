// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// icarus-net-worker: serves a model's routed experts to another machine's engine (--net-experts HOST:PORT).
//
//   icarus-net-worker --pair      shows a code that pairs one host within 10 minutes, and ends
//   icarus-net-worker [--allow ADDR[,ADDR...]] [--cache DIR|off] [--cache-gib G] [options]
//   icarus-net-worker --model MODEL.gguf [--allow ADDR...] [--from-layer N] [--hold-all] [--mtp] [options]
//   options: [--port 5555] [--bind ADDR] [--workers N] [--gpu-experts N|auto] [--gpu-device D[,D...]|auto] [--ram-gib G]
//
// Without --model the worker needs no model files and serves any model: the host sends its experts' layout, and during a
// Hold the worker asks for the experts' SHA-256, takes those it has from its disk (--cache, default the user's cache
// folder, at most --cache-gib, default 64, and never the disk's last 10 GiB) and gets the others from the host.  Every
// expert is compared with its hash, wherever it came from.
//
// The link is TLS 1.3 and only paired hosts get in (net_tls.hpp); --allow narrows them to some addresses besides.
// --insecure here and --net-experts-insecure on the host leave both out (not recommended): --allow is then required
// without --model.  XESTRATA_NET_INSECURE=1 is the same, for tests.
//
// With --model the experts are read from that file:
//
// The split (the default): the worker holds nothing until the host's Hold names the experts the host would otherwise
// read from its own files, the most used first.  The worker keeps as many as fit in the VRAM of GPU D (default 0;
// --gpu-experts N caps them, auto or none given with --gpu-experts: as many as fit), then copies the next ones into its
// RAM while they fit G GiB (default: the RAM the system reports available, less 2 GiB), and gives the file's pages back.
// What fits neither stays with the host.  Each Hold replaces the last.
// --hold-all: the earlier mode, every expert of the file announced at once and read in place through the page cache
// (--gpu-experts N|auto: N of them in VRAM, spread across the layers).
// --from-layer N: hold only the MoE layers N and after.  The model must be the one the host runs (the same file, or the
// same quantization): the link checks the shape, not the weights.  The experts are computed with the engine's own
// native kernels (the CPU pool, and the GPU tier's grouped kernels).
#if defined(__linux__)
#include <malloc.h>
#endif
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/blob_store.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/device.hpp"
#include "strata/core/machine_stats.hpp"
#include "strata/core/net_experts.hpp"
#include "strata/kernels/cpu/iq_pack.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/numa_nodes.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

namespace net = strata::core::net;

/// The worker's GPUs: one or more RemoteExperts (the engine's helper-GPU tier: a static expert cache in VRAM and the
/// grouped expert kernels) fed with a request's entries as a window's routing (n_tok rows of the largest entry count,
/// padded with -1).
class GpuExperts final : public net::Accelerator {
public:
    struct Slot {
        int device = -1;
        strata::core::RemoteExperts remote;
        bool pending = false;
        std::vector<float> tmp;
    };
    std::deque<Slot> slots;

    void close_all() {
        for (auto& s : slots) { s.remote.close(); s.pending = false; }
    }
    bool any_open() const {
        for (const auto& s : slots) if (s.remote.device() >= 0) return true;
        return false;
    }
    int64_t total_resident() const {
        int64_t n = 0;
        for (const auto& s : slots) if (s.remote.device() >= 0) n += s.remote.resident();
        return n;
    }
    double total_gib() const {
        double g = 0;
        for (const auto& s : slots) if (s.remote.device() >= 0) g += s.remote.gib();
        return g;
    }
    bool copy_cached(int64_t l, int64_t e, uint8_t* dst, std::string& err) {
        const int32_t li = (int32_t) l, ei = (int32_t) e;
        for (auto& s : slots) {
            if (s.remote.device() < 0 || !s.remote.holds(l, ei)) continue;
            uint8_t hit = 0;
            if (s.remote.copy_cached_blobs(&li, &ei, &dst, 1, &hit, err) && hit != 0) return true;
        }
        return false;
    }

    bool begin(int64_t layer, const float* x, int64_t n_tok, const net::Entry* entries, int64_t n_entries,
               uint8_t* claimed, std::string& err) override {
        for (auto& s : slots) s.pending = false;
        if (!any_open()) return true;   // nothing in VRAM (a Hold that left the GPUs empty)
        std::vector<int32_t> per((size_t) n_tok, 0);
        int64_t k = 0;
        for (int64_t i = 0; i < n_entries; ++i) k = std::max<int64_t>(k, ++per[entries[i].tok]);
        // a window the helper does not take (more tokens or entries than its buffers): the CPU does all of it
        if (k == 0 || k > 10 || n_tok > strata::kernels::kWindowMaxT) return true;
        k_ = k;
        n_tok_ = n_tok;
        ids_.assign((size_t) (n_tok * k), -1);
        row_.assign((size_t) n_entries, -1);
        owner_.assign((size_t) n_entries, -1);
        std::fill(per.begin(), per.end(), 0);
        for (int64_t i = 0; i < n_entries; ++i) {
            row_[(size_t) i] = (int32_t) (entries[i].tok * k + per[entries[i].tok]++);
            ids_[(size_t) row_[(size_t) i]] = entries[i].expert;
        }
        for (size_t si = 0; si < slots.size(); ++si) {
            auto& s = slots[si];
            if (s.remote.device() < 0) continue;
            if (!s.remote.begin(layer, x, ids_.data(), n_tok, k, nullptr, nullptr, err)) return false;
            for (int64_t i = 0; i < n_entries; ++i) {
                if (owner_[(size_t) i] < 0 && s.remote.owns(row_[(size_t) i])) {
                    claimed[i] = 1;
                    owner_[(size_t) i] = (int32_t) si;
                    s.pending = true;
                }
            }
        }
        return true;
    }
    bool finish(float* rows, std::string& err) override {
        const int64_t H = h_;
        bool any = false;
        for (auto& s : slots) {
            if (!s.pending) continue;
            s.pending = false;
            any = true;
            s.tmp.resize((size_t) (n_tok_ * k_ * H));
            if (!s.remote.finish(s.tmp.data(), err)) return false;
        }
        if (!any) return true;
        for (size_t i = 0; i < row_.size(); ++i) {
            const int32_t si = owner_[i];
            if (si >= 0)
                std::memcpy(rows + i * (size_t) H, slots[(size_t) si].tmp.data() + (size_t) row_[i] * (size_t) H,
                            (size_t) H * sizeof(float));
        }
        return true;
    }
    int64_t h_ = 0;

private:
    int64_t k_ = 0, n_tok_ = 0;
    std::vector<int32_t> ids_, row_, owner_;
};

/// The experts of a worker without model files: from its disk where the store has them, else from the host whose Hold
/// runs.  Each one's bytes are compared with the SHA-256 the host gave for it.
class HostSource final : public strata::core::ExpertSource {
public:
    strata::core::BlobStore store;
    std::atomic<uint32_t> done{0}, from_disk{0}, unstored{0};
    std::atomic<uint64_t> received{0};

    void reset(int64_t layers, int64_t experts) {
        E_ = experts;
        id_.assign((size_t) (layers * experts), {});
        known_.assign((size_t) (layers * experts), 0);
    }
    ~HostSource() { end(); }
    /// A Hold begins: `order` is what it names (kept until end()), `planned` about how many will be loaded.
    void begin(net::HostBlobs& host, const std::vector<std::pair<int32_t, int32_t>>& order, uint32_t planned) {
        end();
        host_ = &host;
        order_ = order;
        planned_ = planned;
        at_.assign(id_.size(), 0);
        for (size_t i = 0; i < order_.size(); ++i) at_[(size_t) order_[i].first * E_ + order_[i].second] = i;
        std::fill(known_.begin(), known_.end(), 0);   // another host, or other weights of the same shape
        done = from_disk = unstored = from_stash = 0;
        received = 0;
        why_.clear();
        store.mark();
        if (store.is_open()) {
            write_stop_ = false;
            writer_ = std::thread([this] { write_loop(); });
        }
    }
    void end() {
        if (writer_.joinable()) {
            {
                const std::lock_guard<std::mutex> lk(wmu_);
                write_stop_ = true;
            }
            wcv_.notify_all();
            writer_.join();
        }
        host_ = nullptr;
    }
    std::string why() { const std::lock_guard<std::mutex> lock(mu_); return why_; }
    /// --keep-gpu: keeps a copy of (l, e) with hash `id` for this Hold's loading (copy_blob takes it before the disk)
    void stash(int64_t l, int64_t e, const strata::platform::Sha256Digest& id, std::vector<uint8_t>&& bytes) {
        const std::lock_guard<std::mutex> lock(mu_);
        stash_[(size_t) (l * E_ + e)] = {id, std::move(bytes)};
    }
    void clear_stash() {
        const std::lock_guard<std::mutex> lock(mu_);
        stash_.clear();
    }
    std::atomic<uint32_t> from_stash{0};

    const uint8_t* blob(int64_t l, int64_t e) override {
        buf_.resize((size_t) strata::kernels::cpu::expert_layout().blob_bytes(l, e));
        return copy_blob(l, e, buf_.data()) ? buf_.data() : nullptr;
    }
    bool copy_blob(int64_t l, int64_t e, uint8_t* dst) override {
        const size_t n = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(l, e), i = (size_t) (l * E_ + e);
        strata::platform::Sha256Digest id;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (!known_[i] && !ask_from(i)) return false;
            id = id_[i];
        }
        {   // --keep-gpu: an expert copied back from the GPUs' slice before it closed, with its hash checked then
            const std::lock_guard<std::mutex> lock(mu_);
            if (const auto it = stash_.find(i); it != stash_.end() && it->second.first == id && it->second.second.size() == n) {
                std::memcpy(dst, it->second.second.data(), n);
                ++done;
                ++from_stash;
                return true;
            }
        }
        if (store.read(id, dst, n)) { ++done; ++from_disk; return true; }
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (host_ == nullptr) { why_ = "an expert is no longer on this disk"; return false; }
            if (!host_->blob(l, e, dst, n, why_)) return false;
        }
        if (strata::platform::sha256(dst, n) != id) {
            const std::lock_guard<std::mutex> lock(mu_);
            why_ = "the host sent an expert that does not match its hash";
            return false;
        }
        received += n;
        if (store.is_open()) enqueue_write(id, dst, n);
        ++done;
        return true;
    }

    /// The hash of an expert the Hold names, from the host when it is not known yet.
    bool identity(int64_t l, int64_t e, strata::platform::Sha256Digest& id) {
        const size_t i = (size_t) (l * E_ + e);
        const std::lock_guard<std::mutex> lock(mu_);
        if (!known_[i] && !ask_from(i)) return false;
        id = id_[i];
        return true;
    }

private:
    struct PendingWrite {
        strata::platform::Sha256Digest id;
        std::vector<uint8_t> data;
    };
    static constexpr size_t kMaxPendingWrites = 32;

    void enqueue_write(const strata::platform::Sha256Digest& id, const uint8_t* dst, size_t n) {
        if (!writer_.joinable()) {
            if (!store.write(id, dst, n)) ++unstored;
            return;
        }
        PendingWrite pw{id, std::vector<uint8_t>(dst, dst + n)};
        std::unique_lock<std::mutex> lk(wmu_);
        wcv_.wait(lk, [&] { return wq_.size() < kMaxPendingWrites || write_stop_; });
        if (write_stop_) return;
        wq_.push_back(std::move(pw));
        lk.unlock();
        wcv_.notify_one();
    }

    void write_loop() {
        for (;;) {
            PendingWrite pw;
            {
                std::unique_lock<std::mutex> lk(wmu_);
                wcv_.wait(lk, [&] { return !wq_.empty() || write_stop_; });
                if (wq_.empty()) return;
                pw = std::move(wq_.front());
                wq_.pop_front();
            }
            wcv_.notify_one();
            if (!store.write(pw.id, pw.data.data(), pw.data.size())) ++unstored;
        }
    }

    /// The hashes of expert `i` and of those after it in the Hold's order.  Under mu_.
    bool ask_from(size_t i) {
        if (host_ == nullptr) { why_ = "an expert outside this Hold"; return false; }
        std::vector<std::pair<int32_t, int32_t>> ask;
        for (size_t k = at_[i]; k < order_.size() && ask.size() < 512; ++k)
            if (!known_[(size_t) order_[k].first * E_ + order_[k].second]) ask.push_back(order_[k]);
        std::vector<strata::platform::Sha256Digest> ids;
        if (!host_->hashes(ask, done, planned_, ids, why_)) return false;
        for (size_t k = 0; k < ask.size(); ++k) {
            const size_t j = (size_t) ask[k].first * E_ + ask[k].second;
            id_[j] = ids[k];
            known_[j] = 1;
        }
        if (!known_[i]) why_ = "an expert outside this Hold";
        return known_[i] != 0;
    }
    std::mutex mu_;   ///< the link to the host, the hashes and why_
    std::mutex wmu_;
    std::condition_variable wcv_;
    std::deque<PendingWrite> wq_;
    bool write_stop_ = false;
    std::thread writer_;
    net::HostBlobs* host_ = nullptr;
    std::vector<std::pair<int32_t, int32_t>> order_;
    std::vector<size_t> at_;
    std::vector<strata::platform::Sha256Digest> id_;
    std::vector<uint8_t> known_, buf_;
    uint32_t planned_ = 0;
    std::unordered_map<size_t, std::pair<strata::platform::Sha256Digest, std::vector<uint8_t>>> stash_;
    int64_t E_ = 0;
    std::string why_;
};

/// Keeps this machine from going to sleep while a host's experts are here.  The lid is left alone: closing a laptop still
/// puts it to sleep.
class KeepAwake {
public:
    ~KeepAwake() { off(); }
    void on() {
#if defined(_WIN32)
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
#elif defined(__linux__)
        // systemd-inhibit holds the block as long as its command runs: cat, which ends when this pipe closes, also when
        // this process is killed
        if (pipe_ == nullptr)
            pipe_ = popen("exec systemd-inhibit --what=sleep:idle --who=Icarus --why='a PC is using this one as its helper' "
                          "--mode=block cat > /dev/null 2>&1", "we");
#endif
    }
    void off() {
#if defined(_WIN32)
        SetThreadExecutionState(ES_CONTINUOUS);
#elif defined(__linux__)
        if (pipe_ == nullptr) return;
        if (pclose(pipe_) != 0 && !told_) {
            told_ = true;
            std::printf("icarus-net-worker: this system did not let the worker keep it awake (systemd-inhibit)\n");
        }
        pipe_ = nullptr;
#endif
    }

private:
#if defined(__linux__)
    std::FILE* pipe_ = nullptr;
#endif
    bool told_ = false;
};

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

void usage() {
    std::fprintf(stderr,
                 "usage: icarus-net-worker --pair      shows a code that pairs one host within 10 minutes, and ends\n"
                 "       icarus-net-worker [--allow ADDR[,ADDR...]] [--cache DIR|off] [--cache-gib G] [options]\n"
                 "       icarus-net-worker --model MODEL.gguf [--allow ADDR...] [--from-layer N] [--hold-all] [--mtp] [options]\n"
                 "--insecure: no encryption and no pairing (not recommended); without --model it needs --allow\n"
                 "--no-keep-awake: this machine may go to sleep while a host uses it\n"
                 "options: [--port 5555] [--bind ADDR] [--workers N] [--gpu-experts N|auto] [--gpu-device D[,D...]|auto] [--ram-gib G]\n"
                 "--keep-ram: without model files: the experts stay in RAM when the host disconnects, and the next one sends\n"
                 "  only those that are missing; without it the RAM is free again while no host is connected\n"
                 "--keep-gpu: without model files: the experts on the GPUs stay there when the host disconnects, and the\n"
                 "  next one that asks for all of them (same weights) keeps them as they are; else they are loaded again\n"
                 "--offer-gib G: of the RAM, what experts a host gives may take as they are stored; the rest goes to holding them\n"
                 "in a layout this processor reads faster, 1.3 to 1.6 times the size (i-quants only)\n"
                 "Without --model this machine needs no model files: the paired host sends what it is to hold.\n");
}

}  // namespace

int main(int argc, char** argv) {
    namespace cpu = strata::kernels::cpu;
    // several memory nodes: the pool and the memory over all of them (XESTRATA_NUMA=spread), before anything is allocated
    if (const std::string nodes = strata::platform::numa::apply(); !nodes.empty())
        std::fprintf(stderr, "%s\n", nodes.c_str());
    std::string model, bind, allow, cache, gpu_device_arg;
    double cache_gib = 64;
    int port = 5555, from_layer = 0, workers = 0, gpu_experts = 0;
    double ram_gib = -1, offer_gib = -1;
    bool keep_ram = false, keep_gpu = false;
    bool with_mtp = false, hold_all = false, pair = false, insecure = false, keep_awake = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string& dst) { if (i + 1 >= argc) return false; dst = argv[++i]; return true; };
        auto next_int = [&](int& dst) { if (i + 1 >= argc) return false; dst = std::atoi(argv[++i]); return true; };
        const bool ok = a == "--model" ? next(model) : a == "--bind" ? next(bind) : a == "--port" ? next_int(port)
                      : a == "--from-layer" ? next_int(from_layer) : a == "--workers" ? next_int(workers)
                      : a == "--gpu-device" ? next(gpu_device_arg)
                      : a == "--gpu-experts" ? (i + 1 < argc && (gpu_experts = std::strcmp(argv[i + 1], "auto") == 0
                                                                      ? -1 : std::atoi(argv[i + 1])) != 0 && ++i)
                      : a == "--ram-gib" ? (i + 1 < argc && (ram_gib = std::atof(argv[++i])) >= 0)
                      : a == "--keep-ram" ? (keep_ram = true) : a == "--keep-gpu" ? (keep_gpu = true)
                      : a == "--offer-gib" ? (i + 1 < argc && (offer_gib = std::atof(argv[++i])) >= 0)
                      : a == "--pair" ? (pair = true) : a == "--insecure" ? (insecure = true)
                      : a == "--no-keep-awake" ? !(keep_awake = false)
                      : a == "--allow" ? next(allow) : a == "--cache" ? next(cache)
                      : a == "--cache-gib" ? (i + 1 < argc && (cache_gib = std::atof(argv[++i])) >= 0)
                      : a == "--hold-all" ? (hold_all = true)
                      : a == "--mtp" ? (with_mtp = true) : false;
        if (!ok) { usage(); return 2; }
    }
    const bool streams = model.empty();   // no model files: the host sends the layout and the experts
    const char* plain = strata::env_get("NET_INSECURE");
    insecure = insecure || (plain != nullptr && std::strcmp(plain, "1") == 0);
    if (!pair && streams && ((insecure && allow.empty()) || hold_all || with_mtp || from_layer != 0)) { usage(); return 2; }

    std::string err;
    std::shared_ptr<net::Tls> tls;
    if (!insecure || pair) {
        tls = net::Tls::open(net::Tls::default_dir(), err);
        if (tls == nullptr) { std::fprintf(stderr, "icarus-net-worker: %s\n", err.c_str()); return 1; }
    }
    if (pair) {
        std::string code;
        if (!tls->offer(10, code, err)) { std::fprintf(stderr, "icarus-net-worker: %s\n", err.c_str()); return 1; }
        std::printf("Pairing code, good for one host within 10 minutes:\n\n  %s\n\nOn the host: icarus-engine --net-pair "
                    "THIS_MACHINE:PORT, with the worker running here.  Whoever has the code can pair: do not send it over "
                    "the network you are protecting.\n", code.c_str());
        return 0;
    }
    strata::ModelSpec spec;
    std::vector<int64_t> blocks;
    strata::core::FileExpertSource file;
    HostSource host;
    if (streams) {
        if (cache != "off") {
            const std::filesystem::path dir = (cache.empty() || cache == "auto")
                                                  ? strata::core::BlobStore::default_dir()
                                                  : std::filesystem::path(cache);
            if (dir.empty() || !host.store.open(dir, (uint64_t) (cache_gib * 1073741824.0), 10ull << 30, err)) {
                std::fprintf(stderr, "the cache: %s (--cache DIR, or --cache off)\n", dir.empty() ? "no home folder" : err.c_str());
                return 1;
            }
        }
    } else {
        try {
            const strata::GgufModel gguf = strata::GgufModel::open(model);
            if (!strata::read_model_spec(gguf.meta(), spec, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s: %s\n", model.c_str(), e.what());
            return 1;
        }
        for (int64_t l = 0; l < spec.n_layer; ++l) if (spec.layer_routes(l)) blocks.push_back(l);
        if (with_mtp && spec.n_nextn == 1) blocks.push_back(spec.n_layer);   // the MTP layer's experts: the engine's last MoE layer
        if (blocks.empty()) { std::fprintf(stderr, "%s has no routed experts\n", model.c_str()); return 1; }
        if (!strata::core::expert_layout_from_gguf(model, blocks, spec.n_expert, spec.moe_embd(), spec.n_ff_exp, err,
                                                   false, spec.expert_no_gate())) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        if (spec.relu_clamp > 0.0) strata::kernels::expert_relu_set_clamp((float) spec.relu_clamp);
        if (!spec.swiglu_clamp_exp.empty()) {
            float lim = 0.0f;
            for (double v : spec.swiglu_clamp_exp) if (v > 0.0) { lim = (float) v; break; }
            strata::kernels::expert_swiglu_set_limit(lim);
        }
        const cpu::ExpertLayout& lay = cpu::expert_layout();
        if (lay.mixed()) { std::fprintf(stderr, "this model's experts differ from expert to expert: not served yet\n"); return 1; }
        for (const cpu::NativeFmt& f : lay.fmt)
            if (f.had_block != 0 || f.r1q2 || f.gu_colscale != nullptr) {
                std::fprintf(stderr, "this model's experts are folded, rotated or latent: not served yet\n");
                return 1;
            }
        from_layer = std::max(0, std::min(from_layer, (int) lay.n_layers));
        file.set_gguf(model);
        if (!file.open(std::string(), lay.n_layers, spec.n_expert, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    }
    strata::core::ExpertSource& src = streams ? (strata::core::ExpertSource&) host : file;
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    cpu::ExpertPool pool(workers, /*pin=*/true);

    std::vector<int> gpu_devices;
    if (gpu_experts != 0) {
        if (gpu_device_arg.empty() || gpu_device_arg == "auto") {
            const int n_dev = strata::core::Runtime::count();
            if (gpu_device_arg == "auto" || gpu_experts < 0) {
                for (int d = 0; d < n_dev; ++d)
                    if (!strata::core::device_info(d).integrated) gpu_devices.push_back(d);
                if (gpu_devices.empty() && n_dev > 0) gpu_devices.push_back(0);
            } else if (n_dev > 0) {
                gpu_devices.push_back(0);
            }
        } else {
            for (size_t a = 0; a < gpu_device_arg.size();) {
                const size_t c = std::min(gpu_device_arg.find(',', a), gpu_device_arg.size());
                const std::string t = gpu_device_arg.substr(a, c - a);
                if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos) { usage(); return 2; }
                gpu_devices.push_back(std::atoi(t.c_str()));
                a = c + 1;
            }
        }
    }

    int64_t L = streams ? 0 : lay.n_layers, E = streams ? 0 : spec.n_expert;   // each host's, without model files
    GpuExperts gpu;
    gpu.h_ = streams ? 0 : lay.fmt[0].n_embd;
    gpu.slots.resize(gpu_devices.size());
    for (size_t i = 0; i < gpu_devices.size(); ++i) gpu.slots[i].device = gpu_devices[i];
    const strata::core::ExpertCache none;
    // the slice a Hold gave: on the GPU, or copied into RAM (own, ram_ptr); held = either
    std::vector<uint8_t> on_gpu((size_t) (L * E), 0), in_ram((size_t) (L * E), 0);
    std::vector<const uint8_t*> ram_ptr((size_t) (L * E), nullptr);
    std::vector<std::unique_ptr<uint8_t[]>> own((size_t) (L * E));   // each expert's RAM: one can go and the others stay
    uint64_t own_bytes = 0;
    bool parked = false;   // --keep-ram: experts of the host before are in RAM, announced again after a Hold names them
    // --keep-gpu: the GPUs' slice of the host before stays open (on_gpu still marks it) until a Hold keeps or replaces it,
    // with each of its experts' hashes as that host sent them
    bool gpu_parked = false;
    std::vector<strata::platform::Sha256Digest> gpu_id((size_t) (L * E));
    // --offer-gib: the experts in RAM with their codebook entries written out (iq_pack.hpp), and the hash of each as sent
    std::vector<cpu::NativeFmt> pack_fmt;   // a layer's, bytes 0 where it has none
    std::vector<uint8_t> packed((size_t) (L * E), 0);
    std::vector<strata::platform::Sha256Digest> own_id((size_t) (L * E));
    std::vector<cpu::NativeFmt> kept_fmt;   // the layers of the experts kept
    auto pack_formats = [&](const std::vector<cpu::NativeFmt>& fmt) {
        pack_fmt.assign(fmt.size(), {});
        if (offer_gib < 0) return;
        for (size_t l = 0; l < fmt.size(); ++l)
            if (cpu::NativeFmt p; cpu::iq_pack_fmt(fmt[l], p)) pack_fmt[l] = p;
    };
    if (!streams) pack_formats(lay.fmt);
    std::deque<std::vector<uint8_t>> from_gpu;   // a request's GPU-held experts copied back for the CPU (no model files)

    if (hold_all && gpu_experts != 0) {   // the earlier mode: experts of the held layers in VRAM, spread across them
        std::vector<std::pair<int32_t, int32_t>> ranked = strata::core::remote_ranking({}, L, E);
        ranked.erase(std::remove_if(ranked.begin(), ranked.end(),
                                    [from_layer](const auto& p) { return p.first < from_layer; }),
                     ranked.end());
        int64_t held_gpu = 0;
        for (auto& s : gpu.slots) {
            std::vector<std::pair<int32_t, int32_t>> rem;
            for (const auto& p : ranked) if (!on_gpu[(size_t) p.first * E + p.second]) rem.push_back(p);
            if (rem.empty()) break;
            const int cap = gpu_experts > 0 ? std::max(0, gpu_experts - (int) held_gpu) : (int) std::min<int64_t>(rem.size(), 1 << 30);
            if (cap == 0) break;
            std::vector<uint8_t> claimed((size_t) (L * E), 0);
            if (!s.remote.open(s.device, cap, L, E, rem, none, src, claimed, err, /*fit=*/true,
                               /*allow_device0=*/true)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            for (size_t i = 0; i < claimed.size(); ++i) if (claimed[i]) on_gpu[i] = 1;
            held_gpu += s.remote.resident();
            std::printf("icarus-net-worker: GPU %d holds %lld experts (%.2f GiB)\n", s.device,
                        (long long) s.remote.resident(), s.remote.gib());
        }
    }

    // a Hold: the GPUs first (the most wanted), then RAM while it fits, the rest left to the host
    auto ram_budget = [&]() -> uint64_t {   // G GiB, or what the system reports available now less 2 GiB for the rest
        if (ram_gib >= 0) return (uint64_t) (ram_gib * 1073741824.0);
        const auto m = strata::core::sample_host_memory();
        return m && m->available > (2ull << 30) ? m->available - (2ull << 30) : 0;
    };
#if defined(__GLIBC__)
    mallopt(M_MMAP_THRESHOLD, 1 << 20);   // an expert that goes gives its RAM back to the system at once
#endif
    if (!streams) keep_ram = keep_gpu = false;   // a model file here is read again in seconds
    auto drop_ram = [&] {
        for (auto& o : own) o.reset();
        own_bytes = 0;
        parked = false;
        std::fill(in_ram.begin(), in_ram.end(), 0);
        std::fill(packed.begin(), packed.end(), 0);
        std::fill(ram_ptr.begin(), ram_ptr.end(), nullptr);
    };
    auto close_gpus = [&] {
        gpu.close_all();
        std::fill(on_gpu.begin(), on_gpu.end(), 0);
        gpu_parked = false;
    };
    auto load = [&](const std::vector<std::pair<int32_t, int32_t>>& asked, std::string& why) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<int32_t, int32_t>> want;
        for (const auto& p : asked) if (p.first >= from_layer) want.push_back(p);
        // --keep-gpu: the GPUs' slice stays when this Hold names every expert of it with the same hash; else it goes
        size_t n_gpu_kept = 0, n_stashed = 0;
        host.clear_stash();   // (a Hold that failed part way left its own)
        if (gpu_parked) {
            std::vector<uint8_t> named((size_t) (L * E), 0);
            for (const auto& [l, e] : want) named[(size_t) l * E + e] = 1;
            bool same = true;
            for (size_t i = 0; same && i < on_gpu.size(); ++i) {
                if (!on_gpu[i]) continue;
                strata::platform::Sha256Digest id;
                if (!named[i]) same = false;
                else if (!host.identity((int64_t) i / E, (int64_t) i % E, id)) { why = host.why(); close_gpus(); return false; }
                else if (id != gpu_id[i]) same = false;
                else ++n_gpu_kept;
            }
            if (!same) {
                n_gpu_kept = 0;
                // what this Hold names of the slice, with the same hash: copied back to RAM before the slice closes, so
                // the new one loads it from there and not from the disk or the host (while the RAM has room for it)
                const auto m = strata::core::sample_host_memory();
                uint64_t room = m && m->available > (3ull << 30) ? m->available - (3ull << 30) : 0, kept_bytes = 0;
                std::string cerr;
                for (size_t i = 0; i < on_gpu.size(); ++i) {
                    if (!on_gpu[i] || !named[i]) continue;
                    const int64_t l = (int64_t) i / E, e = (int64_t) i % E;
                    const uint64_t b = lay.blob_bytes(l, e);
                    strata::platform::Sha256Digest id;
                    if (b > room || !host.identity(l, e, id) || id != gpu_id[i]) continue;
                    std::vector<uint8_t> bytes((size_t) b);
                    if (!gpu.copy_cached(l, e, bytes.data(), cerr)) continue;
                    host.stash(l, e, id, std::move(bytes));
                    room -= b;
                    kept_bytes += b;
                    ++n_stashed;
                }
                if (n_stashed > 0)
                    std::printf("icarus-net-worker: %zu experts (%.2f GiB) of the GPUs' slice copied back for the new one\n",
                                n_stashed, (double) kept_bytes / 1073741824.0);
            }
            gpu_parked = false;
        }
        if (n_gpu_kept == 0) close_gpus();
        if (!parked) drop_ram();
        if (want.empty()) return true;
        if (gpu_experts != 0 && n_gpu_kept == 0) {
            int64_t held_gpu = 0;
            for (auto& s : gpu.slots) {
                std::vector<std::pair<int32_t, int32_t>> rem;
                for (const auto& p : want) if (!on_gpu[(size_t) p.first * E + p.second]) rem.push_back(p);
                if (rem.empty()) break;
                const int slots = (int) std::min<int64_t>(
                    (int64_t) rem.size(), gpu_experts > 0 ? std::max(0, gpu_experts - (int) held_gpu) : INT32_MAX);
                if (slots == 0) break;
                std::vector<uint8_t> claimed((size_t) (L * E), 0);
                std::string gerr;
                if (s.remote.open(s.device, slots, L, E, rem, none, src, claimed, gerr, /*fit=*/true,
                                  /*allow_device0=*/true)) {
                    for (size_t i = 0; i < claimed.size(); ++i) if (claimed[i]) on_gpu[i] = 1;
                    held_gpu += s.remote.resident();
                } else if (streams && !host.why().empty()) {
                    why = gerr;
                    return false;   // the host did not send an expert: the RAM would not get it either
                } else {            // a GPU without room (another program has it): what the RAM takes is of use all the same
                    std::printf("icarus-net-worker: no experts on GPU %d this time (%s)\n", s.device, gerr.c_str());
                }
            }
        }
        if (keep_gpu && n_gpu_kept == 0)   // the hashes of what the GPUs took, for the next Hold to compare
            for (size_t i = 0; i < on_gpu.size(); ++i)
                if (on_gpu[i] && !host.identity((int64_t) i / E, (int64_t) i % E, gpu_id[i])) {
                    why = host.why();
                    close_gpus();
                    return false;
                }
        if (n_gpu_kept > 0) std::printf("icarus-net-worker: %zu experts were still on the GPU\n", n_gpu_kept);
        if (n_stashed > 0) {
            std::printf("icarus-net-worker: %u of the new slice's experts came from the old one\n", host.from_stash.load());
            host.clear_stash();
        }
        const uint64_t ram = ram_budget() + (ram_gib >= 0 ? 0 : own_bytes);   // what is kept counts as free: it may go
        const uint64_t budget = offer_gib < 0 ? ram : std::min<uint64_t>(ram, (uint64_t) (offer_gib * 1073741824.0));
        std::vector<std::pair<int32_t, int32_t>> to_ram;
        uint64_t total = 0;
        for (const auto& [l, e] : want) {
            if (on_gpu[(size_t) l * E + e]) continue;
            const uint64_t b = lay.blob_bytes(l, e);
            if (total + b > budget) continue;   // a smaller one later may still fit
            to_ram.emplace_back(l, e);
            total += b;
        }
        // what the RAM has beyond the experts as sent: the most wanted written out, while it lasts
        size_t n_packed = 0;
        std::vector<uint8_t> pack(own.size(), 0), wanted(own.size(), 0);
        for (const auto& [l, e] : to_ram) wanted[(size_t) l * E + e] = 1;
        if (offer_gib >= 0) {
            uint64_t spare = ram > total ? ram - total : 0;
            spare -= std::min<uint64_t>(spare, (uint64_t) to_ram.size() * 32);   // the alignment below
            // --keep-ram: those still here written out come first, then the most wanted: one that changes its layout is
            // read again from the disk (6,600 of them, 35 GiB, took six minutes from a hard disk, 2026-12-22)
            for (const bool still : {true, false})
                for (const auto& [l, e] : to_ram) {
                    const size_t i = (size_t) l * E + e;
                    if ((parked && own[i] && packed[i]) != still) continue;
                    const uint64_t b = lay.blob_bytes(l, e), p = pack_fmt[(size_t) l].bytes;
                    if (p == 0 || p - std::min(p, b) > spare) continue;
                    spare -= p - std::min(p, b);
                    total += p - b;
                    ++n_packed;
                    pack[i] = 1;
                }
        }
        // --keep-ram: of what is still here, what this Hold names in the same layout and with the same hash stays
        size_t n_kept = 0;
        for (size_t i = 0; parked && i < own.size(); ++i) {
            if (!own[i]) continue;
            if (wanted[i] && pack[i] == packed[i]) {
                strata::platform::Sha256Digest id;
                if (!host.identity((int64_t) i / E, (int64_t) i % E, id)) { why = host.why(); return false; }
                if (id == own_id[i]) { ++n_kept; continue; }
            }
            own[i].reset();
            in_ram[i] = packed[i] = 0;
            ram_ptr[i] = nullptr;
        }
        parked = false;
        own_bytes = total;
        if (!to_ram.empty()) {
            const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
            std::atomic<size_t> next{0};
            std::atomic<bool> bad{false}, full{false};
            std::vector<std::thread> ts;
            for (unsigned t = 0; t < nt; ++t)
                ts.emplace_back([&] {
                    std::vector<uint8_t> sent;
                    for (size_t k; !bad && (k = next.fetch_add(1)) < to_ram.size();) {
                        const auto [l, e] = to_ram[k];
                        const size_t idx = (size_t) l * E + e;
                        if (own[idx]) continue;   // kept
                        const size_t b = (size_t) lay.blob_bytes(l, e), n = pack[idx] ? pack_fmt[(size_t) l].bytes : b;
                        own[idx].reset(new (std::nothrow) uint8_t[n + 31]);
                        if (!own[idx]) { full = bad = true; continue; }
                        uint8_t* const at = (uint8_t*) (((uintptr_t) own[idx].get() + 31) / 32 * 32);
                        if (pack[idx]) {
                            sent.resize(b);
                            if (!src.copy_blob(l, e, sent.data())) { bad = true; continue; }
                            own_id[idx] = strata::platform::sha256(sent.data(), b);
                            cpu::iq_pack_expert(lay.fmt[(size_t) l], pack_fmt[(size_t) l], sent.data(), at);
                        } else if (!src.copy_blob(l, e, at) || (keep_ram && !host.identity(l, e, own_id[idx]))) {
                            bad = true;
                            continue;
                        }
                        packed[idx] = pack[idx];
                        in_ram[idx] = 1;
                        ram_ptr[idx] = at;
                    }
                });
            for (auto& t : ts) t.join();
            if (bad) {
                why = full ? "cannot allocate " + std::to_string(total >> 20) + " MiB for the RAM copy"
                      : streams ? host.why() : "reading the experts from the model file failed";
                if (!keep_ram) { drop_ram(); return false; }
                own_bytes = 0;   // what did arrive stays for the next Hold
                for (size_t i = 0; i < own.size(); ++i) {
                    if (in_ram[i]) own_bytes += packed[i] ? pack_fmt[i / (size_t) E].bytes : lay.blob_bytes((int64_t) i / E, (int64_t) i % E);
                    else own[i].reset();
                }
                parked = true;
                return false;
            }
        }
        if (keep_ram) std::printf("icarus-net-worker: %zu experts were still in RAM\n", n_kept);
        // the file's pages are a second copy now (the GPU's and the RAM copy's): given back, the GPU-held ones too
        if (!streams) file.drop_cached_pages([](int64_t, int64_t) { return false; });
        int64_t held = 0;
        for (size_t i = 0; i < on_gpu.size(); ++i) held += (on_gpu[i] || in_ram[i]) ? 1 : 0;
        std::printf("icarus-net-worker: Hold of %zu experts: %lld on GPU (%zu cards, %.2f GiB), %zu in RAM (%.2f GiB), "
                    "%lld left to the host; %.1f s\n",
                    asked.size(), (long long) gpu.total_resident(), gpu.slots.size(), gpu.total_gib(), to_ram.size(),
                    (double) total / 1073741824.0, (long long) ((int64_t) asked.size() - held),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (offer_gib >= 0) std::printf("icarus-net-worker: %zu of those in RAM in this processor's faster layout\n", n_packed);
        std::fflush(stdout);
        return true;
    };
    auto release = [&] {
        if (keep_gpu && gpu.any_open()) gpu_parked = true;   // the next Hold keeps or replaces it
        else close_gpus();
        if (keep_ram && own_bytes > 0) parked = true;
        else drop_ram();
    };
    KeepAwake awake;
    auto assign = [&](const std::vector<std::pair<int32_t, int32_t>>& asked, net::HostBlobs& from, std::string& why) -> bool {
        if (keep_awake) awake.on();
        if (!streams) return load(asked, why);
        release();   // what is free is measured without the last slice
        uint64_t room = ram_budget() + (ram_gib >= 0 ? 0 : own_bytes), want = 0, planned = 0;
        if (gpu_experts != 0) {
            for (const int dev : gpu_devices) {
                double vram = 0;
                if (std::string e; strata::core::RemoteExperts::preflight(dev, vram, e))
                    room += (uint64_t) (std::max(0.0, vram - 0.5) * 1073741824.0);
            }
        }
        for (const auto& [l, e] : asked) if ((want += lay.blob_bytes(l, e)) <= room) ++planned;
        host.begin(from, asked, (uint32_t) planned);
        const bool ok = load(asked, why);
        host.end();
        if (!ok && !host.why().empty()) why = host.why();   // what stopped the source, rather than what it stopped
        if (!ok) return false;
        const uint64_t gone = host.store.prune();
        std::printf("icarus-net-worker: %u of them from this disk, %.2f GiB from the host", host.from_disk.load(),
                    (double) host.received.load() / 1073741824.0);
        if (host.unstored > 0) std::printf("; %u not kept: the disk has less than 10 GiB free", host.unstored.load());
        if (host.store.damaged() > 0) std::printf("; %llu damaged ones replaced", (unsigned long long) host.store.damaged());
        if (gone > 0) std::printf("; %.2f GiB of old ones deleted", (double) gone / 1073741824.0);
        std::printf("\n");
        std::fflush(stdout);
        return true;
    };

    strata::core::net::WorkerConfig cfg;
    cfg.tls = tls;
    for (size_t a = 0; a < allow.size() && allow != "any";) {
        const size_t c = std::min(allow.find(',', a), allow.size());
        if (c > a) cfg.allow.push_back(allow.substr(a, c - a));
        a = c + 1;
    }
    if (!allow.empty() && allow != "any" && cfg.allow.empty()) { usage(); return 2; }
    cfg.accel = gpu_experts != 0 ? &gpu : nullptr;
    if (streams) {
        cfg.configure = [&](const std::vector<cpu::NativeFmt>& fmt, int64_t n_expert, std::string& why) {
            release();
            const size_t same = E == n_expert ? net::same_layers(kept_fmt, fmt) : 0;
            if (gpu_parked && (same != kept_fmt.size() || same != fmt.size())) close_gpus();   // opened for its layers
            if (parked && same == 0) drop_ram();
            if (parked && (same != kept_fmt.size() || same != fmt.size())) {   // the layers that are the same stay
                const size_t now = fmt.size() * (size_t) E;
                for (size_t i = same * (size_t) E; i < own.size(); ++i) {
                    if (!own[i]) continue;
                    own_bytes -= packed[i] ? pack_fmt[i / (size_t) E].bytes : lay.blob_bytes((int64_t) i / E, (int64_t) i % E);
                    own[i].reset();
                    in_ram[i] = packed[i] = 0;
                    ram_ptr[i] = nullptr;
                }
                own.resize(now);
                in_ram.resize(now, 0);
                ram_ptr.resize(now, nullptr);
                packed.resize(now, 0);
                own_id.resize(now);
            }
            kept_fmt = fmt;
            cpu::ExpertLayout n;
            n.native = true;
            n.n_layers = (int64_t) fmt.size();
            n.n_expert = n_expert;
            n.fmt = fmt;
            n.max_blob = 0;
            for (const cpu::NativeFmt& f : fmt) {
                n.offset.push_back(n.total);
                n.bytes.push_back(f.bytes);
                n.total += (uint64_t) f.bytes * (uint64_t) n_expert;
                n.max_blob = std::max<uint64_t>(n.max_blob, f.bytes);
            }
            cpu::expert_layout_set(n);
            if (gpu_experts != 0 && !strata::core::RemoteExperts::computes_layout(why)) return false;
            L = n.n_layers;
            E = n_expert;
            gpu.h_ = fmt[0].n_embd;
            if (!gpu_parked) {
                on_gpu.assign((size_t) (L * E), 0);
                gpu_id.assign((size_t) (L * E), {});
            }
            if (!parked) {
                own.clear();
                own.resize((size_t) (L * E));
                in_ram.assign((size_t) (L * E), 0);
                ram_ptr.assign((size_t) (L * E), nullptr);
                packed.assign((size_t) (L * E), 0);
                own_id.assign((size_t) (L * E), {});
            }
            pack_formats(fmt);
            host.reset(L, E);
            return true;
        };
    } else {
        cfg.n_layers = (int) L;
        cfg.n_expert = (int) E;
        cfg.fmt = lay.fmt;
    }
    if (hold_all) {
        cfg.holds = [from_layer](int64_t l, int64_t) { return l >= from_layer; };
        cfg.blob = [&src, from_layer](int64_t l, int64_t e) -> const uint8_t* {
            return l >= from_layer ? src.blob(l, e) : nullptr;
        };
        if (!streams) {
            cfg.blob_roles = [&file, from_layer](int64_t l, int64_t e, const uint8_t** p) {
                return l >= from_layer && file.mapped_roles(l, e, p);
            };
        }
    } else {
        cfg.holds = [&](int64_t l, int64_t e) { return on_gpu[(size_t) (l * E + e)] || in_ram[(size_t) (l * E + e)]; };
        // a GPU-held expert in a request the GPU does not take (a window larger than its buffers): read from the file, or
        // without one back from the GPU, else from the disk's copy
        cfg.blob = [&](int64_t l, int64_t e) -> const uint8_t* {
            const size_t i = (size_t) (l * E + e);
            if (in_ram[i]) return parked ? nullptr : ram_ptr[i];   // (parked: not yet compared with this host's)
            if (!on_gpu[i]) return nullptr;
            if (!streams) return src.blob(l, e);
            from_gpu.emplace_back((size_t) lay.blob_bytes(l, e));
            uint8_t* dst = from_gpu.back().data();
            std::string e2;
            if (gpu.copy_cached(l, e, dst, e2)) return dst;
            return host.copy_blob(l, e, dst) ? dst : nullptr;
        };
        if (offer_gib >= 0) {
            cfg.held_fmt = [&](int64_t l, int64_t e) -> const cpu::NativeFmt* {
                if (e < 0 ? pack_fmt[(size_t) l].bytes == 0 : !packed[(size_t) (l * E + e)]) return nullptr;
                return &pack_fmt[(size_t) l];
            };
            cfg.held_digest = [&](int64_t l, int64_t e, strata::platform::Sha256Digest& d) {
                if (!packed[(size_t) (l * E + e)]) return false;
                d = own_id[(size_t) (l * E + e)];
                return true;
            };
        }
        cfg.assign = assign;
        // the host went away: its slice goes back to this machine (a new host's Hold loads one again)
        cfg.on_disconnect = [&] {
            awake.off();
            if ((!gpu.any_open() || gpu_parked) && (own_bytes == 0 || parked)) return;
            release();
            std::printf("icarus-net-worker: the host disconnected; its experts' %s\n",
                        parked && gpu_parked ? "RAM and VRAM stay for the next one"
                        : parked ? "RAM stays for the next one (the VRAM is free again)"
                        : gpu_parked ? "VRAM stays for the next one (the RAM is free again)"
                        : "RAM and VRAM are free again");
            std::fflush(stdout);
        };
    }
    cfg.begin_layer = [&](int64_t l, const int32_t* ids, int64_t n) {
        from_gpu.clear();
        src.begin_layer(l, ids, n);
    };
    // Verify: an expert on the GPU is compared as the GPU holds it, where its VRAM can be read back (else the file's bytes)
    cfg.held_copy = [&](int64_t l, int64_t e, std::vector<uint8_t>& bytes) {
        if (!gpu.any_open()) return false;
        bytes.resize((size_t) lay.blob_bytes(l, e));
        std::string e2;
        return gpu.copy_cached(l, e, bytes.data(), e2);
    };
    // what the host sizes its own copy by: this machine's free RAM, and the GPUs' free VRAM when they take experts
    cfg.memory = [&](uint64_t& ram, uint64_t& vram) {
        const auto m = strata::core::sample_host_memory();
        ram = m ? m->available + (parked ? own_bytes : 0) : 0;
        // --ram-gib caps the slice: the host takes 2 GiB off what is reported, as the default budget does
        if (ram_gib >= 0) ram = std::min<uint64_t>(ram, (uint64_t) ((ram_gib + 2.0) * 1073741824.0));
        if (offer_gib >= 0) ram = std::min<uint64_t>(ram, (uint64_t) ((offer_gib + 2.0) * 1073741824.0));
        vram = 0;
        if (gpu_experts != 0) {
            for (const int dev : gpu_devices) {
                double free_gib = 0;
                std::string e;
                if (strata::core::RemoteExperts::preflight(dev, free_gib, e))
                    vram += (uint64_t) (free_gib * 1073741824.0);
            }
            // --keep-gpu: the slice kept for the next Hold counts as free, as the RAM's does: that Hold may replace it
            if (gpu_parked) vram += (uint64_t) (gpu.total_gib() * 1073741824.0);
        }
        // --gpu-experts N caps them: the host counts on nine tenths of what is reported
        if (gpu_experts > 0 && L > 0)
            vram = std::min<uint64_t>(vram, (uint64_t) gpu_experts * cpu::expert_layout().max_blob / 9 * 10);
    };
    cfg.on_device = [&](int64_t l, int64_t e) { return on_gpu[(size_t) (l * E + e)] != 0; };
    cfg.slice_bytes = [&](uint64_t& ram, uint64_t& vram) {
        ram = parked ? 0 : own_bytes;
        vram = (uint64_t) (gpu.total_gib() * 1073741824.0);
    };
    const int primary_dev = gpu_devices.empty() ? -1 : gpu_devices[0];
    if (bind != "127.0.0.1")   // another PC's setup asks (measured now: a host's answers must not wait for it)
        strata::core::net::measure_machine(primary_dev, cfg.ram_gbps, cfg.gpu_gbps);
    {   // the load a host's monitor shows (Stats): the GPU that holds experts, else none
        const strata::core::DeviceInfo d = primary_dev >= 0 ? strata::core::device_info(primary_dev) : strata::core::DeviceInfo{};
        const std::string pci = d.pci, name = d.name;
        strata::core::machine_stats_json(pci, name);   // the first call samples the processor for 100 ms: not in a reply's way
        cfg.stats = [pci, name] { return strata::core::machine_stats_json(pci, name); };
    }
    strata::core::net::Worker worker(std::move(cfg), pool);
    if (!worker.listen(bind, (uint16_t) port, err)) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
    if (tls == nullptr)
        std::printf("icarus-net-worker: WARNING: --insecure: no encryption and no pairing.  Anyone who can reach this port can read "
                    "what is sent%s.  Keep it off unless the network is yours alone\n",
                    allow.empty() || allow == "any" ? " and use this machine" : "");
    else if (tls->paired_hosts() == 0)
        std::printf("icarus-net-worker: no host is paired yet: icarus-net-worker --pair\n");
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    if (streams)
        std::printf("icarus-net-worker: no model files: a host sends what this machine is to hold (allowed: %s; cache: %s); "
                    "listening on port %u (%d pool threads)\n", allow.empty() ? "any paired host" : allow.c_str(),
                    host.store.is_open() ? host.store.dir().string().c_str() : "off", (unsigned) worker.port(), pool.size());
    else std::printf("icarus-net-worker: %s: %lld MoE layers x %lld experts (n_embd %lld, n_ff %lld); holds layers %d..%lld; "
                "%s; listening on port %u (%d pool threads)\n",
                model.c_str(), (long long) lay.n_layers, (long long) spec.n_expert, (long long) spec.n_embd,
                (long long) spec.n_ff_exp, from_layer, (long long) lay.n_layers - 1,
                hold_all ? "every expert, read in place" : "the experts a host's Hold names",
                (unsigned) worker.port(), pool.size());
    std::fflush(stdout);
    worker.serve(g_stop);
    std::printf("icarus-net-worker: served %llu requests\n", (unsigned long long) worker.requests());
    return 0;
}

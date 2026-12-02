// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// xestrata-net-worker: serves a model's routed experts to another machine's engine (--net-experts HOST:PORT).
//
//   xestrata-net-worker --model MODEL.gguf [--port 5555] [--bind ADDR] [--from-layer N] [--workers N]
//                       [--gpu-experts N|auto] [--gpu-device D] [--ram-gib G] [--hold-all] [--mtp]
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
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/net_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace net = strata::core::net;

/// The worker's GPU: a RemoteExperts (the engine's helper-GPU tier: a static expert cache in VRAM and the grouped expert
/// kernels) fed with a request's entries as a window's routing (n_tok rows of the largest entry count, padded with -1).
class GpuExperts final : public net::Accelerator {
public:
    strata::core::RemoteExperts remote;

    bool begin(int64_t layer, const float* x, int64_t n_tok, const net::Entry* entries, int64_t n_entries,
               uint8_t* claimed, std::string& err) override {
        pending_ = false;
        if (remote.device() < 0) return true;   // nothing in VRAM (a Hold that left the GPU empty)
        std::vector<int32_t> per((size_t) n_tok, 0);
        int64_t k = 0;
        for (int64_t i = 0; i < n_entries; ++i) k = std::max<int64_t>(k, ++per[entries[i].tok]);
        // a window the helper does not take (more tokens or entries than its buffers): the CPU does all of it
        if (k == 0 || k > 10 || n_tok > strata::kernels::kWindowMaxT) return true;
        k_ = k;
        n_tok_ = n_tok;
        ids_.assign((size_t) (n_tok * k), -1);
        row_.assign((size_t) n_entries, -1);
        std::fill(per.begin(), per.end(), 0);
        for (int64_t i = 0; i < n_entries; ++i) {
            row_[(size_t) i] = (int32_t) (entries[i].tok * k + per[entries[i].tok]++);
            ids_[(size_t) row_[(size_t) i]] = entries[i].expert;
        }
        if (!remote.begin(layer, x, ids_.data(), n_tok, k, nullptr, nullptr, err)) return false;
        for (int64_t i = 0; i < n_entries; ++i)
            if (remote.owns(row_[(size_t) i])) { claimed[i] = 1; pending_ = true; }
        owned_ = claimed;
        return true;
    }
    bool finish(float* rows, std::string& err) override {
        if (!pending_) return true;
        pending_ = false;
        const int64_t H = h_;
        tmp_.resize((size_t) (n_tok_ * k_ * H));
        if (!remote.finish(tmp_.data(), err)) return false;
        for (size_t i = 0; i < row_.size(); ++i)
            if (owned_[i]) std::memcpy(rows + i * (size_t) H, tmp_.data() + (size_t) row_[i] * (size_t) H,
                                       (size_t) H * sizeof(float));
        return true;
    }
    int64_t h_ = 0;

private:
    bool pending_ = false;
    int64_t k_ = 0, n_tok_ = 0;
    std::vector<int32_t> ids_, row_;
    std::vector<float> tmp_;
    const uint8_t* owned_ = nullptr;
};

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

void usage() {
    std::fprintf(stderr,
                 "usage: xestrata-net-worker --model MODEL.gguf [--port 5555] [--bind ADDR] [--from-layer N] "
                 "[--workers N] [--gpu-experts N|auto] [--gpu-device D] [--ram-gib G] [--hold-all] [--mtp]\n");
}

}  // namespace

int main(int argc, char** argv) {
    namespace cpu = strata::kernels::cpu;
    std::string model, bind;
    int port = 5555, from_layer = 0, workers = 0, gpu_experts = 0, gpu_device = 0;
    double ram_gib = -1;
    bool with_mtp = false, hold_all = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string& dst) { if (i + 1 >= argc) return false; dst = argv[++i]; return true; };
        auto next_int = [&](int& dst) { if (i + 1 >= argc) return false; dst = std::atoi(argv[++i]); return true; };
        const bool ok = a == "--model" ? next(model) : a == "--bind" ? next(bind) : a == "--port" ? next_int(port)
                      : a == "--from-layer" ? next_int(from_layer) : a == "--workers" ? next_int(workers)
                      : a == "--gpu-device" ? next_int(gpu_device)
                      : a == "--gpu-experts" ? (i + 1 < argc && (gpu_experts = std::strcmp(argv[i + 1], "auto") == 0
                                                                      ? -1 : std::atoi(argv[i + 1])) != 0 && ++i)
                      : a == "--ram-gib" ? (i + 1 < argc && (ram_gib = std::atof(argv[++i])) >= 0)
                      : a == "--hold-all" ? (hold_all = true)
                      : a == "--mtp" ? (with_mtp = true) : false;
        if (!ok) { usage(); return 2; }
    }
    if (model.empty()) { usage(); return 2; }

    std::string err;
    strata::ModelSpec spec;
    std::vector<int64_t> blocks;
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
    if (!strata::core::expert_layout_from_gguf(model, blocks, spec.n_expert, spec.n_embd, spec.n_ff_exp, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    if (lay.mixed()) { std::fprintf(stderr, "this model's experts differ from expert to expert: not served yet\n"); return 1; }
    for (const cpu::NativeFmt& f : lay.fmt)
        if (f.had_block != 0 || f.r1q2 || f.gu_colscale != nullptr) {
            std::fprintf(stderr, "this model's experts are folded, rotated or latent: not served yet\n");
            return 1;
        }
    from_layer = std::max(0, std::min(from_layer, (int) lay.n_layers));

    strata::core::FileExpertSource src;
    src.set_gguf(model);
    if (!src.open(std::string(), lay.n_layers, spec.n_expert, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    cpu::ExpertPool pool(workers, /*pin=*/true);

    const int64_t L = lay.n_layers, E = spec.n_expert;
    GpuExperts gpu;
    gpu.h_ = lay.fmt[0].n_embd;
    const strata::core::ExpertCache none;
    // the slice a Hold gave: on the GPU, or copied into `arena` (ram_ptr); held = either
    std::vector<uint8_t> on_gpu((size_t) (L * E), 0), in_ram((size_t) (L * E), 0);
    std::vector<const uint8_t*> ram_ptr((size_t) (L * E), nullptr);
    std::unique_ptr<uint8_t[]> arena;
    uint64_t arena_bytes = 0;

    if (hold_all && gpu_experts != 0) {   // the earlier mode: experts of the held layers in VRAM, spread across them
        std::vector<std::pair<int32_t, int32_t>> ranked = strata::core::remote_ranking({}, L, E);
        ranked.erase(std::remove_if(ranked.begin(), ranked.end(),
                                    [from_layer](const auto& p) { return p.first < from_layer; }),
                     ranked.end());
        std::vector<uint8_t> claimed((size_t) (L * E), 0);
        const int slots = gpu_experts > 0 ? gpu_experts : (int) std::min<int64_t>(L * E, 1 << 30);
        if (!gpu.remote.open(gpu_device, slots, L, E, ranked, none, src, claimed, err, /*fit=*/true,
                             /*allow_device0=*/true)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::printf("xestrata-net-worker: GPU %d holds %lld experts (%.2f GiB)\n", gpu_device,
                    (long long) gpu.remote.resident(), gpu.remote.gib());
    }

    // a Hold: the GPU first (the most wanted), then RAM while it fits, the rest left to the host
    auto assign = [&](const std::vector<std::pair<int32_t, int32_t>>& asked, std::string& why) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        gpu.remote.close();
        arena.reset();
        arena_bytes = 0;
        std::fill(on_gpu.begin(), on_gpu.end(), 0);
        std::fill(in_ram.begin(), in_ram.end(), 0);
        std::fill(ram_ptr.begin(), ram_ptr.end(), nullptr);
        std::vector<std::pair<int32_t, int32_t>> want;
        for (const auto& p : asked) if (p.first >= from_layer) want.push_back(p);
        if (want.empty()) return true;
        if (gpu_experts != 0) {
            std::vector<uint8_t> claimed((size_t) (L * E), 0);
            const int slots = (int) std::min<int64_t>((int64_t) want.size(), gpu_experts > 0 ? gpu_experts : INT32_MAX);
            if (!gpu.remote.open(gpu_device, slots, L, E, want, none, src, claimed, why, /*fit=*/true,
                                 /*allow_device0=*/true))
                return false;
            on_gpu = std::move(claimed);
        }
        // RAM: G GiB, or what the system reports available now less 2 GiB for the rest of the machine
        uint64_t budget = 0;
        if (ram_gib >= 0) {
            budget = (uint64_t) (ram_gib * 1073741824.0);
        } else if (const auto m = strata::core::sample_host_memory(); m && m->available > (2ull << 30)) {
            budget = m->available - (2ull << 30);
        }
        std::vector<std::pair<int32_t, int32_t>> to_ram;
        std::vector<uint64_t> at;
        uint64_t total = 0;
        for (const auto& [l, e] : want) {
            if (on_gpu[(size_t) l * E + e]) continue;
            const uint64_t b = lay.blob_bytes(l, e);
            if (total + b > budget) continue;   // a smaller one later may still fit
            to_ram.emplace_back(l, e);
            at.push_back(total);
            total += b;
        }
        if (total > 0) {
            arena.reset(new (std::nothrow) uint8_t[total]);
            if (!arena) { why = "cannot allocate " + std::to_string(total >> 20) + " MiB for the RAM copy"; return false; }
            const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
            std::atomic<size_t> next{0};
            std::atomic<bool> bad{false};
            std::vector<std::thread> ts;
            for (unsigned t = 0; t < nt; ++t)
                ts.emplace_back([&] {
                    for (size_t i; (i = next.fetch_add(1)) < to_ram.size();)
                        if (!src.copy_blob(to_ram[i].first, to_ram[i].second, arena.get() + at[i])) bad = true;
                });
            for (auto& t : ts) t.join();
            if (bad) { why = "reading the experts from the model file failed"; return false; }
            arena_bytes = total;
            for (size_t i = 0; i < to_ram.size(); ++i) {
                const size_t idx = (size_t) to_ram[i].first * E + to_ram[i].second;
                in_ram[idx] = 1;
                ram_ptr[idx] = arena.get() + at[i];
            }
        }
        // the file's pages are a second copy now (the GPU's and the RAM copy's): given back, the GPU-held ones too
        src.drop_cached_pages([](int64_t, int64_t) { return false; });
        int64_t held = 0;
        for (size_t i = 0; i < on_gpu.size(); ++i) held += (on_gpu[i] || in_ram[i]) ? 1 : 0;
        std::printf("xestrata-net-worker: Hold of %zu experts: %lld on GPU %d (%.2f GiB), %zu in RAM (%.2f GiB), "
                    "%lld left to the host; %.1f s\n",
                    asked.size(), (long long) gpu.remote.resident(), gpu_device, gpu.remote.gib(), to_ram.size(),
                    (double) total / 1073741824.0, (long long) ((int64_t) asked.size() - held),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
        return true;
    };

    strata::core::net::WorkerConfig cfg;
    cfg.accel = gpu_experts != 0 ? &gpu : nullptr;
    cfg.n_layers = (int) L;
    cfg.n_expert = (int) E;
    cfg.fmt = lay.fmt;
    if (hold_all) {
        cfg.holds = [from_layer](int64_t l, int64_t) { return l >= from_layer; };
        cfg.blob = [&src, from_layer](int64_t l, int64_t e) -> const uint8_t* {
            return l >= from_layer ? src.blob(l, e) : nullptr;
        };
    } else {
        cfg.holds = [&](int64_t l, int64_t e) { return on_gpu[(size_t) (l * E + e)] || in_ram[(size_t) (l * E + e)]; };
        // a GPU-held expert in a request the GPU does not take (a window larger than its buffers): read from the file
        cfg.blob = [&](int64_t l, int64_t e) -> const uint8_t* {
            const size_t i = (size_t) (l * E + e);
            return in_ram[i] ? ram_ptr[i] : on_gpu[i] ? src.blob(l, e) : nullptr;
        };
        cfg.assign = assign;
        // the host went away: its slice goes back to this machine (a new host's Hold loads one again)
        cfg.on_disconnect = [&] {
            if (gpu.remote.device() < 0 && arena == nullptr) return;
            gpu.remote.close();
            arena.reset();
            arena_bytes = 0;
            std::fill(on_gpu.begin(), on_gpu.end(), 0);
            std::fill(in_ram.begin(), in_ram.end(), 0);
            std::fill(ram_ptr.begin(), ram_ptr.end(), nullptr);
            std::printf("xestrata-net-worker: the host disconnected; its experts' RAM and VRAM are free again\n");
            std::fflush(stdout);
        };
    }
    cfg.begin_layer = [&src](int64_t l, const int32_t* ids, int64_t n) { src.begin_layer(l, ids, n); };
    // Verify: an expert on the GPU is compared as the GPU holds it, where its VRAM can be read back (else the file's bytes)
    cfg.held_copy = [&](int64_t l, int64_t e, std::vector<uint8_t>& bytes) {
        if (gpu.remote.device() < 0 || !gpu.remote.holds(l, (int32_t) e)) return false;
        bytes.resize((size_t) lay.blob_bytes(l, e));
        const int32_t li = (int32_t) l, ei = (int32_t) e;
        uint8_t* dst = bytes.data();
        uint8_t hit = 0;
        std::string e2;
        return gpu.remote.copy_cached_blobs(&li, &ei, &dst, 1, &hit, e2) && hit != 0;
    };
    // what the host sizes its own copy by: this machine's free RAM, and the GPU's free VRAM when it takes experts
    cfg.memory = [&](uint64_t& ram, uint64_t& vram) {
        const auto m = strata::core::sample_host_memory();
        ram = m ? m->available : 0;
        // --ram-gib caps the slice: the host takes 2 GiB off what is reported, as the default budget does
        if (ram_gib >= 0) ram = std::min<uint64_t>(ram, (uint64_t) ((ram_gib + 2.0) * 1073741824.0));
        vram = 0;
        double free_gib = 0;
        std::string e;
        if (gpu_experts != 0 && strata::core::RemoteExperts::preflight(gpu_device, free_gib, e))
            vram = (uint64_t) (free_gib * 1073741824.0);
    };
    cfg.slice_bytes = [&](uint64_t& ram, uint64_t& vram) {
        ram = arena_bytes;
        vram = gpu.remote.device() >= 0 ? (uint64_t) (gpu.remote.gib() * 1073741824.0) : 0;
    };
    strata::core::net::Worker worker(std::move(cfg), pool);
    if (!worker.listen(bind, (uint16_t) port, err)) { std::fprintf(stderr, "listen: %s\n", err.c_str()); return 1; }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::printf("xestrata-net-worker: %s: %lld MoE layers x %lld experts (n_embd %lld, n_ff %lld); holds layers %d..%lld; "
                "%s; listening on port %u (%d pool threads)\n",
                model.c_str(), (long long) lay.n_layers, (long long) spec.n_expert, (long long) spec.n_embd,
                (long long) spec.n_ff_exp, from_layer, (long long) lay.n_layers - 1,
                hold_all ? "every expert, read in place" : "the experts a host's Hold names",
                (unsigned) worker.port(), pool.size());
    std::fflush(stdout);
    worker.serve(g_stop);
    std::printf("xestrata-net-worker: served %llu requests\n", (unsigned long long) worker.requests());
    return 0;
}

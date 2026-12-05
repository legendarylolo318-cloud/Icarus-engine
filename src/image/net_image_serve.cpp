// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// `icarus-image --net-image-serve`: this PC as another PC's image helper (include/strata/image/net_image.hpp).
//
//   icarus-image --net-image-serve [--port 5557] [--bind ADDR] [--allow ADDR[,ADDR...]] [--cache DIR|off]
//                                  [--cache-gib G] [--vram-mib M] [--insecure]
//   icarus-image --net-image-serve --pair     shows a code that pairs one host within 10 minutes, and ends
//
// It runs HunyuanImage 3.0's layers [K, N) (hunyuanimage3_net.hpp).  It needs no model files: the paired host sends
// the shards of the layers it is to hold, once, and they are kept in
// the cache (~/.cache/xestrata/image; Windows: %LOCALAPPDATA%\xestrata\cache\image) for the next time.  The pairing is
// the machine's (net_tls.hpp): a host paired with this PC's expert helper is paired with this one too.
#include "strata/core/conversation_memory.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/machine_stats.hpp"
#include "strata/core/net_experts.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/hunyuanimage3_net.hpp"
#include "strata/image/net_image.hpp"
#include "strata/image/net_image_models.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/platform/env.hpp"
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
namespace cn = strata::core::net;
namespace inet = strata::image::net;
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

void usage() {
    std::fprintf(stderr,
                 "usage: icarus-image --net-image-serve [--port %u] [--bind ADDR] [--allow ADDR[,ADDR...]] [--cache DIR|off]\n"
                 "                                      [--cache-gib G] [--vram-mib M] [--insecure]\n"
                 "       icarus-image --net-image-serve --pair   shows a code that pairs one host within 10 minutes\n"
                 "--vram-mib: the most of this GPU's memory the helper takes (default: what is free)\n"
                 "--insecure: no encryption and no pairing (not recommended); it then needs --allow\n",
                 (unsigned) inet::kDefaultPort);
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    for (size_t a = 0; a < s.size();) {
        const size_t b = std::min(s.find(',', a), s.size());
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}
}  // namespace

int net_image_serve_main(int argc, char** argv) {
    std::string bind, allow, cache;
    int port = inet::kDefaultPort;
    double cache_gib = 64, vram_mib = 0;
    bool pair = false, insecure = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--port" && has) port = std::atoi(argv[++i]);
        else if (a == "--bind" && has) bind = argv[++i];
        else if (a == "--allow" && has) allow = argv[++i];
        else if (a == "--cache" && has) cache = argv[++i];
        else if (a == "--cache-gib" && has) cache_gib = std::atof(argv[++i]);
        else if (a == "--vram-mib" && has) vram_mib = std::atof(argv[++i]);
        else if (a == "--pair") pair = true;
        else if (a == "--insecure") insecure = true;
        else { usage(); return 2; }
    }
    const char* plain = strata::env_get("NET_INSECURE");
    insecure = insecure || (plain != nullptr && std::strcmp(plain, "1") == 0);
    if (port <= 0 || port > 65535 || cache_gib < 0 || vram_mib < 0 || (insecure && !pair && (allow.empty() || allow == "any"))) {
        usage();
        return 2;
    }
    std::string err;
    std::shared_ptr<cn::Tls> tls;
    if (!insecure || pair) {
        tls = cn::Tls::open(cn::Tls::default_dir(), err);
        if (tls == nullptr) { std::fprintf(stderr, "icarus-image: %s\n", err.c_str()); return 1; }
    }
    if (pair) {
        std::string code;
        if (!tls->offer(10, code, err)) { std::fprintf(stderr, "icarus-image: %s\n", err.c_str()); return 1; }
        std::printf("Pairing code, good for one host within 10 minutes:\n\n  %s\n\nOn the host: icarus-engine --net-pair "
                    "THIS_MACHINE:PORT, with a helper running here.  Whoever has the code can pair: do not send it over "
                    "a network you do not trust.\n", code.c_str());
        return 0;
    }
    strata::core::BlobStore store(".shard");
    if (cache != "off") {
        const std::filesystem::path dir = cache.empty() ? strata::core::BlobStore::default_dir("image") : std::filesystem::path(cache);
        if (dir.empty() || !store.open(dir, (uint64_t) (cache_gib * 1073741824.0), (uint64_t) 10 << 30, err)) {
            std::fprintf(stderr, "icarus-image: the shard cache: %s\n", err.empty() ? "no home folder" : err.c_str());
            return 1;
        }
        store.prune();
    }
    float ram_gbps = 0, gpu_gbps = 0;
    if (bind != "127.0.0.1") cn::measure_machine(0, ram_gbps, gpu_gbps);   // another PC's setup asks
    const strata::core::DeviceInfo dev = strata::core::device_info(0);
    strata::core::machine_stats_json(dev.pci, dev.name);   // the first call samples the processor for 100 ms
    inet::ImageHelperConfig cfg;
    cfg.cache = &store;
    cfg.info = [&](inet::HelperInfo& i) {
        const auto m = strata::core::sample_host_memory();
        i.ram_free = m ? m->available : 0;
        size_t free_b = 0, total_b = 0;
        i.vram_free = strata::gpu::mem_info(&free_b, &total_b) ? free_b : 0;
        i.ram_gbps = ram_gbps;
        i.gpu_gbps = gpu_gbps;
    };
    const std::string pci = dev.pci, name = dev.name;
    cfg.stats = [pci, name] { return strata::core::machine_stats_json(pci, name); };
    // what a Load builds: the model's layer range on this PC's GPU, from its shards; a Run walks it
    strata::prefill::Gemm::prepare();
    strata::image::MultiModelNetStageRunner stage(strata::core::Runtime::get().create_stream(),
                                                  (uint64_t) (vram_mib * 1048576.0));
    cfg.load = [&](const inet::LoadSpec& spec, const std::vector<std::filesystem::path>& files, inet::Loaded& out,
                   std::string& why) {
        if (!stage.load(spec, files, out, why)) return false;
        if (spec.kind == (uint32_t) inet::ModelKind::hunyuanimage3 || spec.kind == (uint32_t) inet::ModelKind::qi)
            std::printf("icarus-image: image helper: %s layers %u to %u loaded (%zu shards, %.1f GB of VRAM)\n",
                        inet::model_kind_name(spec.kind), spec.layer_begin, spec.layer_end - 1, files.size(),
                        (double) out.vram_used / 1e9);
        else
            std::printf("icarus-image: image helper: %s loaded (%.1f GB of VRAM)\n", inet::model_kind_name(spec.kind),
                        (double) out.vram_used / 1e9);
        std::fflush(stdout);
        return true;
    };
    cfg.run = [&](uint32_t st, const std::vector<uint8_t>& meta, const std::vector<float>& in, std::vector<float>& out,
                  std::string& why) { return stage.run(st, meta, in, out, why); };
    cfg.release = [&] { stage.release(); };
    cn::Listener listener("image helper");
    if (!listener.listen(bind, (uint16_t) port, err)) { std::fprintf(stderr, "icarus-image: listen: %s\n", err.c_str()); return 1; }
    listener.set_tls(tls);
    if (!allow.empty() && allow != "any") listener.set_allow(split(allow));
    if (tls == nullptr)
        std::printf("icarus-image: WARNING: --insecure: no encryption and no pairing.  Anyone who can reach this port can read "
                    "what is sent.  Keep it off unless the network is yours alone\n");
    else if (tls->paired_hosts() == 0)
        std::printf("icarus-image: no host is paired yet: icarus-image --net-image-serve --pair\n");
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::printf("icarus-image: image helper on port %u (cache %s)\n", (unsigned) listener.port(),
                store.is_open() ? store.dir().string().c_str() : "off");
    std::fflush(stdout);
    inet::ImageHelper helper(cfg);
    listener.serve(g_stop, [&](strata::platform::TcpSocket& s) {
        const std::string who = s.peer();
        std::printf("icarus-image: image helper: host %s connected\n", who.c_str());
        std::fflush(stdout);
        const std::string why = helper.serve(s, g_stop);
        std::printf("icarus-image: image helper: host %s left%s%s\n", who.c_str(), why.empty() ? "" : ": ", why.c_str());
        std::fflush(stdout);
        store.mark();
        store.prune();
    });
    return 0;
}

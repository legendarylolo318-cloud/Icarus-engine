// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// This machine's speeds, for which of two PCs is to be the main one (net_experts.hpp, setup.py's main_choice).
#include "strata/core/net_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/split_predict.hpp"

#include <cstdio>
#include <exception>
#include <thread>

namespace strata::core::net {

void measure_machine(int gpu, float& ram_gbps, float& gpu_gbps) {
    ram_gbps = gpu_gbps = 0;
    try {
        ram_gbps = (float) (split_cpu_bandwidth() / 1e6);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "icarus: the RAM's speed was not measured: %s\n", e.what());
    }
    if (gpu < 0) return;
    try {
        gpu_gbps = (float) (split_gpu_bandwidth(gpu) / 1e6);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "icarus: the GPU's speed was not measured: %s\n", e.what());
    }
}

int machine_info_main() {
    MachineInfo m;
    const auto mem = sample_host_memory();
    m.ram_free = mem ? mem->available : 0;
    m.threads = std::thread::hardware_concurrency();
    double free_gib = 0;
    std::string err;
    const bool gpu = RemoteExperts::preflight(0, free_gib, err);
    if (gpu) m.vram_free = (uint64_t) (free_gib * 1073741824.0);
    measure_machine(gpu ? 0 : -1, m.ram_gbps, m.gpu_gbps);
    std::printf("{\"ram_free\": %llu, \"vram_free\": %llu, \"threads\": %u, \"ram_gbps\": %.1f, \"gpu_gbps\": %.1f}\n",
                (unsigned long long) m.ram_free, (unsigned long long) m.vram_free, m.threads, (double) m.ram_gbps,
                (double) m.gpu_gbps);
    return 0;
}

}  // namespace strata::core::net

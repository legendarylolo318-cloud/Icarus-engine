// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/machine_stats.hpp - this machine's load right now (the processor, the RAM, one GPU), for a
// helper PC's worker to answer its host's Stats (net_experts.hpp), which the host's server shows beside its own.
#pragma once

#include <string>

namespace strata::core {

/// A JSON object with what is known of this machine now; a field that is not known is left out:
///   cpu_pct (the processor's busy share since the previous call, or over 100 ms on the first), ram_used, ram_total
///   (bytes), gpu_name, gpu_util (%), vram_used, vram_total (bytes), gpu_temp (degrees C), gpu_power (W).
/// `gpu_pci`: the GPU's PCI address (domain:bus:device.function; empty: no GPU).  Linux: the processor and RAM from
/// /proc, an AMD or Intel GPU from its sysfs and hwmon, an NVIDIA GPU through NVML in the contrib-llvm build (the free
/// build has no path through the non-free library).  Windows: the processor and RAM only.  Not thread-safe.
std::string machine_stats_json(const std::string& gpu_pci, const std::string& gpu_name);

}  // namespace strata::core

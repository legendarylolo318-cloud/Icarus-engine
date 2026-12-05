// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Pure-arithmetic planner for network splitting of icarus-image (NET_IMAGE_DESIGN.md §5).
// Chooses off / pipeline / cfg / offload and layer cut K strictly from hardware capabilities, memory reports, and
// measured link/streaming rates -- never from model, vendor, or device names. Host-testable with no GPU or model.

#include "strata/core/net_link.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image::net {

enum class SplitMode { off, auto_mode, pipeline, cfg, offload };

const char* split_mode_name(SplitMode m);
bool parse_split_mode(const std::string& s, SplitMode& out);

struct LayerFootprint {
    uint64_t dense_vram = 0;   ///< Weights always pinned in VRAM when this layer is owned (e.g. Hunyuan dense).
    uint64_t stream_bytes = 0; ///< Weights resident in VRAM if budget allows, else streamed from RAM/disk.
};

struct HostProfile {
    uint64_t vram_free = 0;
    uint64_t ram_free = 0;
    uint64_t ram_headroom = 4ull << 30;
    double gpu_gbps = 20.0;    ///< Host-to-device copy rate when reading from RAM.
    double ssd_gbps = 3.0;     ///< Sequential NVMe/disk streaming rate for page-cache misses.
    double step_ms = 0.0;      ///< Measured single-step time locally (0: estimate from memory traffic).
    double single_ctx_ms = 0.0;///< Measured 1-context pass for CFG models (0: derive from step_ms / 1.8).
};

struct HelperProfile {
    bool connected = false;
    uint64_t vram_free = 0;
    uint64_t ram_free = 0;
    uint64_t ram_reserve = 2ull << 30;
    double gpu_gbps = 10.0;
    double ssd_gbps = 1.5;
    double step_ms = 0.0;       ///< Optional measured full-model step time on helper (for CFG).
    double single_ctx_ms = 0.0; ///< Measured 1-context pass on helper (for CFG).
    core::net::LinkSpeed link{};
    bool link_slow = false;
};

struct ModelFootprint {
    int layers = 0;
    std::vector<LayerFootprint> per_layer; ///< Optional per-layer sizes; if empty, uniform_* is used for all layers.
    uint64_t uniform_dense_vram = 0;
    uint64_t uniform_stream_bytes = 0;

    uint64_t fixed_vram = 0;      ///< Non-layer weights kept in host VRAM (VAE, text/around).
    uint64_t activation_vram = 0; ///< DiT scratch + sequence activations needed on each active side.
    uint64_t offload_bytes = 0;   ///< Offloadable component bytes (text encoder / VAE / encoders).

    bool supports_pipeline = false;
    bool supports_cfg = false;
    bool supports_offload = false;

    int64_t pipeline_wire_bytes = 0; ///< Per-direction bytes sent at cut K per step.
    int64_t cfg_wire_bytes = 0;      ///< Per-direction latent bytes sent per CFG step.
    double local_compute_ms = 0.0;   ///< Estimated baseline GPU compute ms per step (excluding streaming/SSD stalls).
    double helper_compute_factor = 1.6; ///< Relative compute cost per layer on helper if helper_step_ms == 0.
};

struct PlanRequest {
    SplitMode requested = SplitMode::auto_mode;
    int forced_k = -1; ///< >= 1 forces layer cut [0, k) on host, [k, N) on helper.
    ModelFootprint model;
    HostProfile host;
    HelperProfile helper;
};

struct PlanDecision {
    SplitMode mode = SplitMode::off;
    int k = 0; ///< Host layers [0, k); helper layers [k, N) for pipeline.
    bool host_fits_locally = true;
    uint64_t host_ssd_bytes = 0;
    uint64_t helper_vram_need = 0;
    uint64_t helper_ram_need = 0;
    double est_local_ms = 0.0;
    double est_split_ms = 0.0;
    std::string reason;
};

PlanDecision plan_image_split(const PlanRequest& req);

}  // namespace strata::image::net

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/net_image_plan.cpp - see include/strata/image/net_image_plan.hpp.

#include "strata/image/net_image_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::image::net {

const char* split_mode_name(SplitMode m) {
    switch (m) {
    case SplitMode::off: return "off";
    case SplitMode::auto_mode: return "auto";
    case SplitMode::pipeline: return "pipeline";
    case SplitMode::cfg: return "cfg";
    case SplitMode::offload: return "offload";
    default: return "off";
    }
}

bool parse_split_mode(const std::string& s, SplitMode& out) {
    if (s == "off" || s == "none" || s == "local") { out = SplitMode::off; return true; }
    if (s == "auto") { out = SplitMode::auto_mode; return true; }
    if (s == "pipeline" || s == "layers") { out = SplitMode::pipeline; return true; }
    if (s == "cfg") { out = SplitMode::cfg; return true; }
    if (s == "offload") { out = SplitMode::offload; return true; }
    return false;
}

namespace {

LayerFootprint layer_at(const ModelFootprint& m, int i) {
    if (i >= 0 && (size_t) i < m.per_layer.size()) return m.per_layer[(size_t) i];
    return {m.uniform_dense_vram, m.uniform_stream_bytes};
}

struct SideCost {
    bool valid = false;
    bool avoids_ssd = true;
    int resident = 0;
    uint64_t vram_used = 0;
    uint64_t ram_used = 0;
    uint64_t ssd_bytes = 0;
    double ms = 0.0;
};

SideCost eval_side(const ModelFootprint& m, int begin, int end, uint64_t fixed_vram, uint64_t vram_cap,
                   uint64_t ram_room, double gpu_gbps, double ssd_gbps, double layer_compute_ms) {
    SideCost c;
    const uint64_t usable_vram = vram_cap * 9 / 10;
    uint64_t dense = fixed_vram;
    uint64_t max_slot = 0;
    uint64_t total_stream = 0;
    for (int l = begin; l < end; ++l) {
        const LayerFootprint lf = layer_at(m, l);
        dense += lf.dense_vram;
        max_slot = std::max(max_slot, lf.stream_bytes);
        total_stream += lf.stream_bytes;
    }
    // Needs dense + activations + at least 2 streaming slots (or 1 if 1 layer fits) inside VRAM.
    const uint64_t slot_floor = (end - begin) <= 1 ? max_slot : std::min(total_stream, 2 * max_slot);
    if (dense + m.activation_vram + slot_floor > usable_vram) {
        c.valid = false;
        return c;
    }
    uint64_t vram_left = usable_vram - dense - m.activation_vram;
    uint64_t streamed = 0;
    for (int l = begin; l < end; ++l) {
        const uint64_t sb = layer_at(m, l).stream_bytes;
        if (sb == 0) {
            ++c.resident;
        } else if (vram_left >= sb && (end - l == 1 || vram_left - sb >= 2 * max_slot || total_stream <= vram_left)) {
            vram_left -= sb;
            ++c.resident;
        } else {
            streamed += sb;
        }
    }
    const uint64_t ram_cached = std::min(streamed, ram_room);
    const uint64_t ssd_bytes = streamed - ram_cached;
    c.valid = true;
    c.avoids_ssd = ssd_bytes == 0;
    c.vram_used = dense + m.activation_vram + ((usable_vram - dense - m.activation_vram) - vram_left);
    if (streamed > 0) c.vram_used = std::min(usable_vram, c.vram_used + std::min(streamed, 2 * max_slot));
    c.ram_used = ram_cached;
    c.ssd_bytes = ssd_bytes;
    const double comp = (double) (end - begin) * layer_compute_ms;
    const double pcie_ms = (gpu_gbps > 0.0) ? ((double) streamed / (gpu_gbps * 1e9) * 1000.0) : 0.0;
    const double ssd_ms = (ssd_gbps > 0.0) ? ((double) ssd_bytes / (ssd_gbps * 1e9) * 1000.0) : 0.0;
    // Streaming DMA overlaps partially with compute; SSD spills dominate once present.
    c.ms = comp + 0.5 * pcie_ms + ssd_ms;
    return c;
}

double wire_ms(int64_t one_way_bytes, const core::net::LinkSpeed& link) {
    if (one_way_bytes <= 0) return link.rtt_ms;
    const double bw_bps = (link.mb_s > 0.0 ? link.mb_s : 110.0) * 1e6;
    return 2.0 * (double) one_way_bytes / bw_bps * 1000.0 + link.rtt_ms;
}

}  // namespace

PlanDecision plan_image_split(const PlanRequest& req) {
    PlanDecision d;
    const ModelFootprint& m = req.model;
    const HostProfile& h = req.host;
    const HelperProfile& hp = req.helper;

    if (req.requested == SplitMode::off) {
        d.mode = SplitMode::off;
        d.reason = "network split disabled";
        return d;
    }

    const int n = std::max(0, m.layers);
    const uint64_t host_ram_room = h.ram_free > h.ram_headroom ? h.ram_free - h.ram_headroom : 0;
    const uint64_t helper_ram_room = hp.ram_free > hp.ram_reserve ? hp.ram_free - hp.ram_reserve : 0;
    const double host_layer_ms = n > 0 ? (m.local_compute_ms > 0.0 ? m.local_compute_ms / n
                                                                   : (h.step_ms > 0.0 ? h.step_ms / n : 100.0))
                                       : 100.0;
    const double helper_layer_ms = host_layer_ms * std::max(0.2, m.helper_compute_factor);

    const SideCost local = eval_side(m, 0, n, m.fixed_vram, h.vram_free, host_ram_room, h.gpu_gbps, h.ssd_gbps,
                                     host_layer_ms);
    d.host_fits_locally = local.valid;
    d.host_ssd_bytes = local.valid ? local.ssd_bytes : 0;
    d.est_local_ms = h.step_ms > 0.0 ? h.step_ms : (local.valid ? local.ms : 1e9);

    if (!hp.connected) {
        d.mode = SplitMode::off;
        d.reason = "helper offline";
        return d;
    }

    const bool forced_mode = req.requested != SplitMode::auto_mode || req.forced_k >= 0;
    if (!forced_mode) {
        if (core::net::is_link_wifi(hp.link)) {
            d.mode = SplitMode::off;
            char buf[96];
            std::snprintf(buf, sizeof buf, "link is Wi-Fi (RTT %.1f ms > 5.0 ms)", hp.link.rtt_ms);
            d.reason = buf;
            return d;
        }
        if (hp.link_slow || core::net::is_link_slow(hp.link, hp.link.mb_s > 0.0, false)) {
            d.mode = SplitMode::off;
            char buf[96];
            std::snprintf(buf, sizeof buf, "link is slow (RTT %.2f ms, %.0f MB/s)", hp.link.rtt_ms, hp.link.mb_s);
            d.reason = buf;
            return d;
        }
    }

    // Explicit offload request.
    if (req.requested == SplitMode::offload) {
        if (!m.supports_offload || m.offload_bytes == 0) {
            d.mode = SplitMode::off;
            d.reason = "model has no offloadable components";
            return d;
        }
        const uint64_t helper_total = (hp.vram_free * 9 / 10) + helper_ram_room;
        if (m.offload_bytes > helper_total) {
            d.mode = SplitMode::off;
            d.reason = "helper lacks memory for offloaded components";
            return d;
        }
        d.mode = SplitMode::offload;
        d.helper_vram_need = std::min(m.offload_bytes, hp.vram_free * 9 / 10);
        d.helper_ram_need = m.offload_bytes > d.helper_vram_need ? m.offload_bytes - d.helper_vram_need : 0;
        d.est_split_ms = d.est_local_ms;
        d.reason = "offload components to helper";
        return d;
    }

    // CFG candidate evaluation.
    auto eval_cfg = [&](bool& ok, double& cfg_ms, uint64_t& hvram, uint64_t& hram, std::string& why) {
        ok = false;
        if (!m.supports_cfg) {
            why = "model has no CFG pass";
            return;
        }
        if (!local.valid) {
            why = "host cannot fit DiT for CFG";
            return;
        }
        const SideCost helper_full =
            eval_side(m, 0, n, 0, hp.vram_free, helper_ram_room, hp.gpu_gbps, hp.ssd_gbps, helper_layer_ms);
        if (!helper_full.valid) {
            why = "DiT does not fit helper VRAM";
            return;
        }
        const double a_single = h.single_ctx_ms > 0.0 ? h.single_ctx_ms : d.est_local_ms / 1.8;
        const double b_single = hp.single_ctx_ms > 0.0 ? hp.single_ctx_ms
                              : (hp.step_ms > 0.0 ? hp.step_ms : helper_full.ms);
        const double t_cfg = std::max(a_single, b_single + wire_ms(m.cfg_wire_bytes, hp.link));
        cfg_ms = t_cfg;
        hvram = helper_full.vram_used;
        hram = helper_full.ram_used;
        ok = forced_mode || (!helper_full.avoids_ssd ? false : t_cfg < 0.90 * d.est_local_ms);
        if (!ok) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "one PC alone is faster (local %.0f ms/step vs cfg %.0f ms/step)",
                          d.est_local_ms, t_cfg);
            why = buf;
        }
    };

    if (req.requested == SplitMode::cfg) {
        bool ok = false;
        double ms = 0.0;
        uint64_t hv = 0, hr = 0;
        std::string why;
        eval_cfg(ok, ms, hv, hr, why);
        if (!m.supports_cfg) {
            d.mode = SplitMode::off;
            d.reason = why;
            return d;
        }
        if (hv == 0 && hr == 0 && ms == 0.0) {
            d.mode = SplitMode::off;
            d.reason = why;
            return d;
        }
        d.mode = SplitMode::cfg;
        d.helper_vram_need = hv;
        d.helper_ram_need = hr;
        d.est_split_ms = ms;
        d.reason = "cfg: helper computes unconditional branch";
        return d;
    }

    // Pipeline evaluation.
    int best_k = -1;
    bool best_no_ssd = false;
    int best_resident = -1;
    double best_ms = 1e30;
    uint64_t best_hvram = 0, best_hram = 0;
    if (m.supports_pipeline && n >= 2) {
        const int k_lo = req.forced_k >= 1 ? std::min(req.forced_k, n - 1) : 1;
        const int k_hi = req.forced_k >= 1 ? std::min(req.forced_k, n - 1) : n - 1;
        for (int k = k_lo; k <= k_hi; ++k) {
            const SideCost hc = eval_side(m, 0, k, m.fixed_vram, h.vram_free, host_ram_room, h.gpu_gbps, h.ssd_gbps,
                                          host_layer_ms);
            const SideCost bc = eval_side(m, k, n, 0, hp.vram_free, helper_ram_room, hp.gpu_gbps, hp.ssd_gbps,
                                          helper_layer_ms);
            if (!hc.valid || !bc.valid) continue;
            const bool no_ssd = hc.avoids_ssd && bc.avoids_ssd;
            const int res = hc.resident + bc.resident;
            const double t = hc.ms + bc.ms + wire_ms(m.pipeline_wire_bytes, hp.link);
            const bool better = best_k < 0 || (no_ssd != best_no_ssd ? no_ssd : (res != best_resident ? res > best_resident : t < best_ms));
            if (better) {
                best_k = k;
                best_no_ssd = no_ssd;
                best_resident = res;
                best_ms = t;
                best_hvram = bc.vram_used;
                best_hram = bc.ram_used;
            }
        }
    }

    if (req.requested == SplitMode::pipeline || req.forced_k >= 1) {
        if (best_k < 1) {
            d.mode = SplitMode::off;
            d.reason = m.supports_pipeline ? "pipeline cut does not fit device VRAM" : "model does not support layer split";
            return d;
        }
        d.mode = SplitMode::pipeline;
        d.k = best_k;
        d.helper_vram_need = best_hvram;
        d.helper_ram_need = best_hram;
        d.est_split_ms = best_ms;
        d.reason = "pipeline layers " + std::to_string(best_k) + ".." + std::to_string(n - 1);
        return d;
    }

    // Auto mode: pick fastest winning candidate (cfg, pipeline, or offload when local fails/overflows).
    bool cfg_ok = false;
    double cfg_ms = 1e30;
    uint64_t cfg_hv = 0, cfg_hr = 0;
    std::string cfg_why;
    eval_cfg(cfg_ok, cfg_ms, cfg_hv, cfg_hr, cfg_why);

    const bool pipe_ok = best_k >= 1 && (!local.valid || best_ms < 0.90 * d.est_local_ms);
    if (cfg_ok && (!pipe_ok || cfg_ms <= best_ms)) {
        d.mode = SplitMode::cfg;
        d.helper_vram_need = cfg_hv;
        d.helper_ram_need = cfg_hr;
        d.est_split_ms = cfg_ms;
        d.reason = "auto chose cfg";
        return d;
    }
    if (pipe_ok) {
        d.mode = SplitMode::pipeline;
        d.k = best_k;
        d.helper_vram_need = best_hvram;
        d.helper_ram_need = best_hram;
        d.est_split_ms = best_ms;
        d.reason = "auto chose pipeline K=" + std::to_string(best_k);
        return d;
    }
    if (!local.valid && m.supports_offload && m.offload_bytes > 0) {
        const uint64_t helper_total = (hp.vram_free * 9 / 10) + helper_ram_room;
        if (m.offload_bytes <= helper_total) {
            d.mode = SplitMode::offload;
            d.helper_vram_need = std::min(m.offload_bytes, hp.vram_free * 9 / 10);
            d.helper_ram_need = m.offload_bytes > d.helper_vram_need ? m.offload_bytes - d.helper_vram_need : 0;
            d.est_split_ms = d.est_local_ms;
            d.reason = "auto chose offload to fit host VRAM";
            return d;
        }
    }

    d.mode = SplitMode::off;
    if (best_k >= 1) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "one PC alone is faster (local %.0f ms/step vs split %.0f ms/step)",
                      d.est_local_ms, best_ms);
        d.reason = buf;
    } else if (!cfg_why.empty()) {
        d.reason = cfg_why;
    } else {
        d.reason = "no beneficial split";
    }
    return d;
}

}  // namespace strata::image::net

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Host-only unit tests for net_image_plan (K selection, slow-link / Wi-Fi refusals, "one PC is faster" refusal,
// CFG vs pipeline vs offload selection, and forced K): no GPU, no model.

#include "strata/image/net_image_plan.hpp"

#include <cstdio>

namespace inet = strata::image::net;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

inet::ModelFootprint make_moe_model() {
    inet::ModelFootprint m;
    m.layers = 32;
    m.uniform_dense_vram = 210ull << 20;
    m.uniform_stream_bytes = 1360ull << 20;
    m.fixed_vram = 2800ull << 20;
    m.activation_vram = 1850ull << 20;
    m.supports_pipeline = true;
    m.pipeline_wire_bytes = 44ull << 20;
    m.local_compute_ms = 5000.0;
    m.helper_compute_factor = 1.8;
    return m;
}

inet::ModelFootprint make_cfg_model(bool allow_pipeline) {
    inet::ModelFootprint m;
    m.layers = 28;
    m.uniform_dense_vram = 0;
    m.uniform_stream_bytes = 650ull << 20;
    m.fixed_vram = 2000ull << 20;
    m.activation_vram = 1500ull << 20;
    m.offload_bytes = 8000ull << 20;
    m.supports_pipeline = allow_pipeline;
    m.supports_cfg = true;
    m.supports_offload = true;
    m.cfg_wire_bytes = 3ull << 20;
    m.pipeline_wire_bytes = 34ull << 20;
    return m;
}

}  // namespace

int main() {
    // 1. Offline helper stays off.
    {
        inet::PlanRequest r;
        r.model = make_moe_model();
        r.host = {16ull << 30, 28ull << 30, 4ull << 30, 20.0, 3.0, 7600.0, 0.0};
        r.helper.connected = false;
        const auto d = inet::plan_image_split(r);
        check(d.mode == inet::SplitMode::off && d.reason == "helper offline", "offline helper stays local");
    }

    // 2. Wi-Fi (RTT > 5 ms) and slow link (< 40 MB/s or > 1.5 ms) are refused in auto mode.
    {
        inet::PlanRequest r;
        r.model = make_moe_model();
        r.host = {16ull << 30, 28ull << 30, 4ull << 30, 20.0, 1.0, 15000.0, 0.0};
        r.helper = {true, 8ull << 30, 16ull << 30, 2ull << 30, 10.0, 1.5, 0.0, 0.0, {8.2, 60.0}, false};
        const auto dw = inet::plan_image_split(r);
        check(dw.mode == inet::SplitMode::off && dw.reason.find("Wi-Fi") != std::string::npos, "Wi-Fi refused by auto");

        r.helper.link = {0.3, 25.0};
        const auto ds = inet::plan_image_split(r);
        check(ds.mode == inet::SplitMode::off && ds.reason.find("slow") != std::string::npos, "slow link refused by auto");
    }

    // 3. Fast single-PC NVMe baseline rejects slower sequential pipeline split ("one PC alone is faster").
    {
        inet::PlanRequest r;
        r.model = make_moe_model();
        r.host = {16ull << 30, 28ull << 30, 4ull << 30, 20.0, 5.0, 7600.0, 0.0};
        r.helper = {true, 8ull << 30, 14ull << 30, 2ull << 30, 10.0, 1.5, 0.0, 0.0, {0.2, 112.0}, false};
        const auto d = inet::plan_image_split(r);
        check(d.mode == inet::SplitMode::off && d.reason.find("faster") != std::string::npos,
              "auto refuses pipeline when local NVMe is faster");
    }

    // 4. Slow local storage (e.g. HDD / small host) selects pipeline and avoids helper swap/SSD spill.
    {
        inet::PlanRequest r;
        r.model = make_moe_model();
        r.host = {16ull << 30, 28ull << 30, 4ull << 30, 20.0, 0.25, 0.0, 0.0};
        r.helper = {true, 8ull << 30, 14ull << 30, 2ull << 30, 10.0, 0.25, 0.0, 0.0, {0.2, 112.0}, false};
        const auto d = inet::plan_image_split(r);
        check(d.mode == inet::SplitMode::pipeline && d.k >= 18 && d.k <= 26,
              "auto selects balanced K when local spills slowly");
        check(d.helper_ram_need <= (12ull << 30), "chosen K stays within helper available RAM without swap");
    }

    // 5. Forced K overrides "one PC alone is faster".
    {
        inet::PlanRequest r;
        r.forced_k = 24;
        r.model = make_moe_model();
        r.host = {16ull << 30, 28ull << 30, 4ull << 30, 20.0, 5.0, 7600.0, 0.0};
        r.helper = {true, 8ull << 30, 14ull << 30, 2ull << 30, 10.0, 1.5, 0.0, 0.0, {0.2, 112.0}, false};
        const auto d = inet::plan_image_split(r);
        check(d.mode == inet::SplitMode::pipeline && d.k == 24, "forced K=24 selects pipeline");
    }

    // 6. CFG mode chosen when helper single pass beats host batched 2-context pass (< 0.90x), refused when helper is too slow.
    {
        inet::PlanRequest r;
        r.model = make_cfg_model(false);
        r.host = {16ull << 30, 28ull << 30, 4ull << 30, 20.0, 3.0, 1800.0, 1000.0};
        r.helper = {true, 24ull << 30, 28ull << 30, 2ull << 30, 20.0, 3.0, 1100.0, 1100.0, {0.2, 112.0}, false};
        const auto d = inet::plan_image_split(r);
        check(d.mode == inet::SplitMode::cfg, "auto selects cfg when parallel branch wins");

        r.helper.single_ctx_ms = 2200.0;
        const auto d_slow = inet::plan_image_split(r);
        check(d_slow.mode == inet::SplitMode::off, "auto refuses cfg when helper single pass is slower than 0.9x local");
    }

    // 7. Offload fallback when host VRAM cannot hold fixed+offloadable components locally.
    {
        inet::PlanRequest r;
        r.model = make_cfg_model(false);
        r.model.fixed_vram = 12ull << 30;
        r.host = {8ull << 30, 16ull << 30, 4ull << 30, 20.0, 3.0, 0.0, 0.0};
        r.helper = {true, 12ull << 30, 16ull << 30, 2ull << 30, 10.0, 1.5, 0.0, 0.0, {0.2, 112.0}, false};
        const auto d = inet::plan_image_split(r);
        check(d.mode == inet::SplitMode::offload, "auto falls back to offload when local VRAM cannot fit");
    }

    // 8. Wan 2.2 A14B (40 uniform blocks, ~350 MiB each): stays local on a 24 GB GPU, splits on a tight 8 GB host.
    {
        inet::PlanRequest r;
        r.model.layers = 40;
        r.model.uniform_stream_bytes = 350ull << 20;
        r.model.fixed_vram = 256ull << 20;
        r.model.activation_vram = 2ull << 30;
        r.model.supports_pipeline = true;
        r.model.pipeline_wire_bytes = 2ll * 2280 * 5120 * 2;
        r.host = {24ull << 30, 32ull << 30, 4ull << 30, 20.0, 3.0, 0.0, 0.0};
        r.helper = {true, 8ull << 30, 16ull << 30, 2ull << 30, 10.0, 1.5, 0.0, 0.0, {0.2, 112.0}, false};
        const auto d_big = inet::plan_image_split(r);
        check(d_big.mode == inet::SplitMode::off, "Wan 2.2 stays local on a 24 GB GPU");

        r.host = {8ull << 30, 8ull << 30, 2ull << 30, 20.0, 0.5, 0.0, 0.0};
        const auto d_small = inet::plan_image_split(r);
        check(d_small.mode == inet::SplitMode::pipeline && d_small.k > 0 && d_small.k < 40,
              "Wan 2.2 splits across helper when host VRAM+RAM would spill to disk");
    }

    if (g_failures != 0) std::fprintf(stderr, "net_image_plan_test: %d failure(s)\n", g_failures);
    else std::printf("net_image_plan_test: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}

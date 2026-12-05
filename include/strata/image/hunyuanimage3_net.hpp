// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// HunyuanImage 3.0 split across two PCs by layers: this PC (the host) runs the entry, the decoder's layers [0, K), the
// exit, the sampling and the VAE; an image helper (net_image.hpp) runs layers [K, N) from shards of them it keeps.
//
// Each step crosses the link twice: the rows at layer K that change (the generated block's meta and image rows; the
// rows before them - the text and an edit's reference spans - see nothing after them, so their state at K is the
// same at every step and goes once a sequence), and the image rows back.  At 1024 x 1024 that is about 34 MB each
// way in FP16, against seconds of compute a step.  Over the FP32 wire the picture is the same as one PC's.
//
// The helper needs no model file: the host cuts its layers out of the model as safetensors shards (ShardedFile) and
// sends the ones the helper's cache lacks, once.
#include "strata/core/net_frame.hpp"
#include "strata/image/hunyuanimage3_pipeline.hpp"
#include "strata/image/net_image.hpp"
#include "strata/image/net_image_host.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

/// The Run stages of the HunyuanImage 3.0 split.
///  Sequence: meta {i64 T, i64 n_img, u8 key_lim?, i32 pos_y[T], i32 pos_x[T], (i32 key_lim[T])}; no rows.
///  Step: meta {i64 T, i64 row0, i64 out_row0}; rows [row0, T) in, rows [out_row0, T) out, [hidden] each.
enum class HunyuanImage3NetStage : uint32_t { sequence = 1, step = 2 };

/// The host's side: the helper's link, and the layers it holds.
class HunyuanImage3NetHost : public HunyuanImage3Remote {
public:
    ~HunyuanImage3NetHost() override;
    /// Connects (creating an owned NetImageLink), runs the planner (`o.split`/`o.mode`), and loads layers [K, N) on
    /// the helper when active (if auto picks local or helper is offline at start, `split()` == `layers()` and
    /// `active()` is false so the caller runs locally).
    bool open(const NetImageOptions& o, const std::string& dit, std::string& err,
              const std::function<void(const std::string&)>& log = {});
    /// Same, reusing a caller-owned NetImageLink (for shared status/idle watch).
    bool open(std::shared_ptr<NetImageLink> link, const std::string& dit, std::string& err,
              const std::function<void(const std::string&)>& log = {});

    bool active() const { return active_; }
    /// The first layer the helper runs (the host keeps [0, K)), and the model's layer count.
    int64_t split() const { return k_; }
    int64_t layers() const { return n_; }
    const net::Loaded& loaded() const { return loaded_; }
    const std::string& plan_reason() const { return reason_; }

    bool sequence(int64_t T, int64_t n_img, const int32_t* pos_y, const int32_t* pos_x, const int32_t* key_lim,
                  std::string& err) override;
    bool step(float* hid, int64_t T, int64_t hidden, int64_t row0, int64_t out_row0, std::string& err) override;
    bool open_fallback(int64_t K, void* stream, std::unique_ptr<HunyuanImage3Dit>& out, std::string& err) override;
    void fill_plan(QiPlan& p) override;
    uint64_t net_mib() const override { return active_ ? (loaded_.vram_used >> 20) : 0; }

    /// The link's time and bytes since the last call (the wire and the helper's compute, in seconds).
    struct Totals {
        double wire_s = 0, helper_s = 0;
        uint64_t sent = 0, received = 0;
        int steps = 0;
    };
    Totals take_totals() {
        Totals t = totals_;
        totals_ = {};
        return t;
    }

private:
    /// One line of what the last sequence's walks took on the link, through the log.
    void report();
    std::shared_ptr<NetImageLink> link_;
    std::string dit_path_;
    std::function<void(const std::string&)> log_;
    net::Loaded loaded_{};
    int64_t k_ = 0, n_ = 0;
    bool active_ = false;
    bool prefix_sent_ = false;   // the sequence's constant rows are on the helper
    std::string reason_;
    Totals totals_{};
};

/// The helper's side: `icarus-image --net-image-serve`'s Load, Run and Release for a HunyuanImage 3.0 layer range.
/// `stream`: the GPU stream its walk runs on; `vram_cap`: the most of the GPU's memory it takes (0: what is free).
class HunyuanImage3NetStageRunner {
public:
    explicit HunyuanImage3NetStageRunner(void* stream, uint64_t vram_cap = 0) : s_(stream), own_cap_(vram_cap) {}
    ~HunyuanImage3NetStageRunner();
    bool load(const net::LoadSpec& spec, const std::vector<std::filesystem::path>& files, net::Loaded& out,
              std::string& err);
    bool run(uint32_t stage, const std::vector<uint8_t>& meta, const std::vector<float>& in, std::vector<float>& out,
             std::string& err);
    void release();

private:
    void* s_ = nullptr;
    std::unique_ptr<HunyuanImage3Dit> dit_;
    uint64_t own_cap_ = 0;                // this helper's --vram-mib (0: what is free)
    uint64_t vram_cap_ = 0;               // the smaller of it and the host's (0: what is free)
    int64_t T_ = 0;
    bool have_prefix_ = false;
    std::vector<float> x_, y_;            // the rows at layer K, and the walk's output
};

}  // namespace strata::image

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Host-side and helper-side XNIM runners for Qwen-Image-2.1 (block-range pipeline + CFG), Anima / Mage-Flow / MOSS
// (CFG parallel pass), and VAE decode offload (component).

#include "strata/image/anima_dit.hpp"
#include "strata/image/hunyuanimage3_net.hpp"
#include "strata/image/mf_dit.hpp"
#include "strata/image/mf_vae.hpp"
#include "strata/image/moss_dit.hpp"
#include "strata/image/net_image.hpp"
#include "strata/image/net_image_host.hpp"
#include "strata/image/net_image_plan.hpp"
#include "strata/image/pipeline.hpp"
#include "strata/image/qi_dit.hpp"
#include "strata/image/qi_vae.hpp"
#include "strata/image/wan_dit.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

// ------------------------------------------------------------------ host side ----------------------------------------

class QiNetHost : public QiRemote {
public:
    bool open(std::shared_ptr<NetImageLink> link, const std::string& dit, uint64_t fixed_vram, uint64_t act_vram,
              std::string& err, const std::function<void(const std::string&)>& log = {});

    bool active() const { return active_; }
    int split() const { return k_; }
    int blocks() const { return n_; }
    const std::string& reason() const { return reason_; }

    bool set_sequence(int64_t n_text, int64_t target_pos, const std::vector<float>& pre_pos,
                      const std::vector<int32_t>& key_lim, const std::vector<std::pair<int64_t, int64_t>>& ref_spans,
                      bool second, std::string& err) override;
    bool step_pipeline(const float* hid_in, int64_t T, int64_t r0, int64_t n_text, int64_t C, int64_t H, int64_t W,
                       float t, bool prefix, bool second, const std::vector<int>& skip, float* img_out,
                       std::string& err) override;
    bool open_fallback(int64_t K, int64_t N, void* stream, std::unique_ptr<QiDit>& out, std::string& err) override;
    void fill_plan(QiPlan& p) override;
    uint64_t net_mib() const override { return active_ ? (loaded_.vram_used >> 20) : 0; }

private:
    std::shared_ptr<NetImageLink> link_;
    std::string dit_path_;
    std::function<void(const std::string&)> log_;
    net::Loaded loaded_{};
    int k_ = 0, n_ = 0;
    bool active_ = false;
    std::string reason_;
    double wire_s_ = 0.0, helper_s_ = 0.0;
    uint64_t net_bytes_ = 0;
};

class CfgNetHost : public ImageCfgRemote {
public:
    bool open(std::shared_ptr<NetImageLink> link, net::ModelKind kind, const std::string& dit, int dit_layers,
              uint64_t dit_bytes, uint64_t fixed_vram, uint64_t act_vram, bool q8, std::string& err,
              const std::function<void(const std::string&)>& log = {});

    bool active() const { return active_; }
    const std::string& reason() const { return reason_; }

    bool set_cfg_context(const float* states, int64_t rows, int64_t dim, const std::vector<int32_t>& t5_ids,
                         const std::vector<float>& t5_w, std::string& err) override;
    bool cfg_step(const float* x, int64_t n, float sigma, int64_t h, int64_t w, const std::vector<int>& skip_layers,
                  float* out, std::string& err) override;
    bool set_precision(bool q8, std::string& err) override;
    bool adaptive() const override { return link_ && link_->options().mode == net::SplitMode::auto_mode; }
    void fill_plan(QiPlan& p) override;
    uint64_t net_mib() const override { return active_ ? (loaded_.vram_used >> 20) : 0; }

private:
    bool send_context(std::string& err);
    std::shared_ptr<NetImageLink> link_;
    net::ModelKind kind_ = net::ModelKind::test;
    net::Loaded loaded_{};
    std::string dit_;
    net::LoadSpec spec_;
    bool q8_ = false;
    // the last guidance context sent: sent again after a reload (a precision change drops the helper's)
    std::vector<float> ctx_states_;
    int64_t ctx_rows_ = 0, ctx_dim_ = 0;
    std::vector<int32_t> ctx_t5_;
    std::vector<float> ctx_t5w_;
    bool has_ctx_ = false;
    bool active_ = false;
    std::string reason_;
    double wire_s_ = 0.0, helper_s_ = 0.0;
    uint64_t net_bytes_ = 0;
};

class VaeOffloadHost : public ImageVaeRemote {
public:
    bool open(std::shared_ptr<NetImageLink> link, const std::string& vae_path, bool is_mf_vae, uint64_t vae_bytes,
              std::string& err, const std::function<void(const std::string&)>& log = {});

    bool active() const { return active_; }
    bool decode(const float* lat_host, int64_t n_lat, int64_t th, int64_t tw, int64_t w, int64_t h,
                std::vector<uint8_t>& rgba_out, std::string& err) override;
    void fill_plan(QiPlan& p) override;
    uint64_t net_mib() const override { return active_ ? (loaded_.vram_used >> 20) : 0; }

private:
    std::shared_ptr<NetImageLink> link_;
    net::Loaded loaded_{};
    bool active_ = false;
    double wire_s_ = 0.0, helper_s_ = 0.0;
    uint64_t net_bytes_ = 0;
};

class WanNetHost : public WanRemote {
public:
    ~WanNetHost() override;
    bool open(std::shared_ptr<NetImageLink> link, const std::string& dit, int64_t T, int n_ctx, uint64_t act_vram,
              std::string& err, const std::function<void(const std::string&)>& log = {});

    bool active() const { return active_; }
    int split() const { return k_; }
    int blocks() const { return n_; }
    const std::string& reason() const { return reason_; }

    bool set_context(int i, const float* states, int64_t rows, int64_t dim, std::string& err) override;
    bool step_pipeline(const float* hid_in, int64_t T, int64_t C, int64_t F, int64_t h, int64_t w, int n, float t,
                       float* out_host, std::string& err) override;
    bool open_fallback(int K, int N, void* stream, std::unique_ptr<WanDit>& out, std::string& err) override;
    uint64_t net_mib() const override { return active_ ? (loaded_.vram_used >> 20) : 0; }

private:
    std::shared_ptr<NetImageLink> link_;
    std::string dit_path_;
    std::function<void(const std::string&)> log_;
    net::Loaded loaded_{};
    int k_ = 0, n_ = 0;
    bool active_ = false;
    std::string reason_;
    double wire_s_ = 0.0, helper_s_ = 0.0;
    uint64_t net_bytes_ = 0;
};

// ------------------------------------------------------------------ helper side --------------------------------------

class MultiModelNetStageRunner {
public:
    explicit MultiModelNetStageRunner(void* stream, uint64_t vram_cap = 0)
        : s_(stream), own_cap_(vram_cap), hy3_(stream, vram_cap) {}
    ~MultiModelNetStageRunner();

    bool load(const net::LoadSpec& spec, const std::vector<std::filesystem::path>& files, net::Loaded& out,
              std::string& err);
    bool run(uint32_t stage, const std::vector<uint8_t>& meta, const std::vector<float>& in, std::vector<float>& out,
             std::string& err);
    void release();

private:
    void* s_ = nullptr;
    uint64_t own_cap_ = 0;
    uint64_t vram_cap_ = 0;
    net::ModelKind kind_ = net::ModelKind::test;
    HunyuanImage3NetStageRunner hy3_;
    std::unique_ptr<QiDit> qi_;
    std::unique_ptr<MfDit> mf_;
    std::unique_ptr<MossDit> moss_;
    std::unique_ptr<AnimaDit> anima_;
    std::unique_ptr<QiVae> qi_vae_;
    std::unique_ptr<MfVae> mf_vae_;
    std::unique_ptr<WanDit> wan_;
    int64_t cfg_dim_ = 0;
};

}  // namespace strata::image

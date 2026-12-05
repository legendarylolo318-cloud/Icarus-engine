// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/net_image_models.cpp - see include/strata/image/net_image_models.hpp.

#include "strata/image/net_image_models.hpp"

#include "strata/core/blob_store.hpp"
#include "strata/core/gpu.hpp"
#include "strata/image/img_start.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace strata::image {

namespace cn = strata::core::net;

namespace {

bool stream_single_file(const std::string& path, uint32_t index, uint64_t off, uint64_t n, uint8_t* dst,
                        std::string& err) {
    (void) index;
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = path + ": cannot open"; return false; }
    f.seekg((std::streamoff) off, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(dst), (std::streamsize) n)) {
        err = path + ": short read";
        return false;
    }
    return true;
}

uint64_t host_ram_available() {
    uint64_t free_b = 0, cached_b = 0;
    platform::free_and_cached(free_b, cached_b);
    return free_b + cached_b;
}

uint64_t host_vram_available() {
    size_t vfree = 0, vtotal = 0;
    gpu::mem_info(&vfree, &vtotal);
    if (const char* lim = strata::env_get("VRAM_LIMIT_MIB"); lim != nullptr) {
        const uint64_t cap = (uint64_t) std::max<long long>(0, std::atoll(lim)) << 20;
        if (cap > 0) vfree = std::min<size_t>(vfree, (size_t) cap);
    }
    return vfree;
}

}  // namespace

// ------------------------------------------------------------------ QiNetHost ----------------------------------------

bool QiNetHost::open(std::shared_ptr<NetImageLink> link, const std::string& dit, uint64_t fixed_vram, uint64_t act_vram,
                     std::string& err, const std::function<void(const std::string&)>& log) {
    link_ = std::move(link);
    dit_path_ = dit;
    log_ = log;
    active_ = false;
    const NetImageOptions& o = link_->options();

    QiDit dry;
    if (!dry.open_range(dit, 0, -1, nullptr, err, true)) return false;
    n_ = dry.total_blocks();
    if (n_ < 2) {
        err = dit + ": fewer than 2 blocks";
        return false;
    }
    if (o.split > 0 && (o.split < 1 || o.split >= n_)) {
        err = "--net-image-split " + std::to_string(o.split) + ": must be between 1 and " + std::to_string(n_ - 1);
        return false;
    }

    net::PlanRequest req;
    req.requested = o.split > 0 ? net::SplitMode::pipeline : o.mode;
    req.forced_k = o.split > 0 ? (int) o.split : -1;
    req.model.layers = n_;
    req.model.uniform_stream_bytes = dry.block_bytes() / (uint64_t) n_;
    req.model.fixed_vram = fixed_vram + dry.weight_bytes();
    req.model.activation_vram = act_vram;
    req.model.supports_pipeline = true;
    req.model.pipeline_wire_bytes = (int64_t) 4096 * dry.hidden() * (int64_t) cn::wire_size(o.wire);

    req.host.vram_free = host_vram_available();
    req.host.ram_free = host_ram_available();
    req.helper.connected = link_->connected();
    req.helper.vram_free = link_->info().vram_free;
    req.helper.ram_free = link_->info().ram_free;
    req.helper.link = link_->link_speed();
    req.helper.link_slow = link_->slow();

    const net::PlanDecision d = net::plan_image_split(req);
    reason_ = d.reason;
    if (d.mode != net::SplitMode::pipeline) {
        if (o.split > 0 || o.mode == net::SplitMode::pipeline) {
            err = "the image helper cannot run pipeline split: " + d.reason;
            return false;
        }
        k_ = n_;
        if (log) log("image helper not used: " + d.reason + " (running locally)");
        return true;
    }
    k_ = d.k;

    platform::Sha256Digest fid{};
    uint64_t fsz = 0;
    const std::filesystem::path cache = core::BlobStore::default_dir("image");
    if (!net::hash_file_cached(dit, cache.empty() ? cache : cache / "hashes", fid, fsz, err)) return false;

    net::LoadSpec spec;
    spec.model = fid;
    spec.kind = (uint32_t) net::ModelKind::qi;
    spec.layer_begin = (uint32_t) k_;
    spec.layer_end = (uint32_t) n_;
    spec.shards.push_back({fid, fsz});

    if (log)
        log("image helper " + o.helper + ": Qwen-Image blocks " + std::to_string(k_) + " to " + std::to_string(n_ - 1) +
            " of " + std::to_string(n_));

    const net::ShardSource src = [&](uint32_t idx, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return stream_single_file(dit, idx, off, n, dst, e);
    };
    if (!link_->load(spec, src, loaded_, err)) {
        if (o.mode == net::SplitMode::auto_mode && o.split == 0) {
            k_ = n_;
            if (log) log("image helper load failed (" + err + "); running locally");
            err.clear();
            return true;
        }
        return false;
    }
    active_ = true;
    return true;
}

bool QiNetHost::set_sequence(int64_t n_text, int64_t target_pos, const std::vector<float>& pre_pos,
                             const std::vector<int32_t>& key_lim,
                             const std::vector<std::pair<int64_t, int64_t>>& ref_spans, bool second,
                             std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, n_text);
    cn::put<int64_t>(meta, target_pos);
    cn::put<uint8_t>(meta, second ? 1 : 0);
    cn::put<uint32_t>(meta, (uint32_t) pre_pos.size());
    cn::put<uint32_t>(meta, (uint32_t) key_lim.size());
    cn::put<uint32_t>(meta, (uint32_t) ref_spans.size());
    cn::put_bytes(meta, pre_pos.data(), pre_pos.size() * sizeof(float));
    cn::put_bytes(meta, key_lim.data(), key_lim.size() * sizeof(int32_t));
    for (const auto& sp : ref_spans) {
        cn::put<int64_t>(meta, sp.first);
        cn::put<int64_t>(meta, sp.second);
    }
    if (!link_->run(1, meta, nullptr, 0, nullptr, 0, cn::Wire::F32, false, err)) {
        link_->lose(err);
        return false;
    }
    return true;
}

bool QiNetHost::step_pipeline(const float* hid_in, int64_t T, int64_t r0, int64_t n_text, int64_t C, int64_t H,
                              int64_t W, float t, bool prefix, bool second, const std::vector<int>& skip,
                              float* img_out, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, T);
    cn::put<int64_t>(meta, r0);
    cn::put<int64_t>(meta, n_text);
    cn::put<int64_t>(meta, C);
    cn::put<int64_t>(meta, H);
    cn::put<int64_t>(meta, W);
    cn::put<float>(meta, t);
    cn::put<uint8_t>(meta, prefix ? 1 : 0);
    cn::put<uint8_t>(meta, second ? 1 : 0);
    cn::put<uint32_t>(meta, (uint32_t) skip.size());
    for (int s : skip) cn::put<int32_t>(meta, (int32_t) s);

    net::RunStats st;
    const NetImageOptions& o = link_->options();
    if (!link_->run(2, meta, hid_in, (T - r0) * C, img_out, H * W * C, o.wire, o.zstd, err, &st)) {
        link_->lose(err);
        return false;
    }
    wire_s_ += (st.ms - st.helper_ms) / 1000.0;
    helper_s_ += st.helper_ms / 1000.0;
    net_bytes_ += st.sent + st.received;
    return true;
}

bool QiNetHost::open_fallback(int64_t K, int64_t N, void* stream, std::unique_ptr<QiDit>& out, std::string& err) {
    auto d = std::make_unique<QiDit>();
    if (!d->open_range(dit_path_, K, N, stream, err)) return false;
    out = std::move(d);
    return true;
}

void QiNetHost::fill_plan(QiPlan& p) {
    if (!active_) return;
    p.net_mode = "pipeline";
    p.net_k = k_;
    p.net_s += wire_s_;   // this job's (the VAE's offload, when on too, adds its own)
    p.net_bytes += net_bytes_;
    p.helper_ms += helper_s_ * 1000.0;
    wire_s_ = helper_s_ = 0.0;
    net_bytes_ = 0;
}

// ------------------------------------------------------------------ CfgNetHost ---------------------------------------

bool CfgNetHost::open(std::shared_ptr<NetImageLink> link, net::ModelKind kind, const std::string& dit, int dit_layers,
                      uint64_t dit_bytes, uint64_t fixed_vram, uint64_t act_vram, bool q8, std::string& err,
                      const std::function<void(const std::string&)>& log) {
    link_ = std::move(link);
    kind_ = kind;
    active_ = false;
    const NetImageOptions& o = link_->options();
    if (!std::filesystem::is_regular_file(dit)) {
        reason_ = "helper CFG requires a single-file DiT";
        if (o.mode == net::SplitMode::cfg) { err = reason_; return false; }
        if (log) log("image helper CFG skipped: " + reason_);
        return true;
    }

    net::PlanRequest req;
    // auto: planned as cfg (only whether it fits is asked); whether it is faster is timed in each job (adaptive), not
    // estimated from a guess of this PC's step
    req.requested = o.mode == net::SplitMode::auto_mode ? net::SplitMode::cfg : o.mode;
    req.model.layers = std::max(1, dit_layers);
    req.model.uniform_stream_bytes = dit_bytes / (uint64_t) std::max(1, dit_layers);
    req.model.fixed_vram = fixed_vram;
    req.model.activation_vram = act_vram;
    req.model.supports_cfg = true;
    req.model.cfg_wire_bytes = (int64_t) (4 << 20);
    req.model.local_compute_ms = 1200.0;   // only the plan's printed estimate: auto mode times both sides (adaptive)

    req.host.vram_free = host_vram_available();
    req.host.ram_free = host_ram_available();
    req.helper.connected = link_->connected();
    req.helper.vram_free = link_->info().vram_free;
    req.helper.ram_free = link_->info().ram_free;
    req.helper.link = link_->link_speed();
    req.helper.link_slow = link_->slow();

    const net::PlanDecision d = net::plan_image_split(req);
    reason_ = d.reason;
    if (d.mode != net::SplitMode::cfg) {
        if (o.mode == net::SplitMode::cfg) {
            err = "the image helper cannot run cfg mode: " + d.reason;
            return false;
        }
        if (log) log("image helper CFG not used: " + d.reason + " (running locally)");
        return true;
    }

    platform::Sha256Digest fid{};
    uint64_t fsz = 0;
    const std::filesystem::path cache = core::BlobStore::default_dir("image");
    if (!net::hash_file_cached(dit, cache.empty() ? cache : cache / "hashes", fid, fsz, err)) return false;

    net::LoadSpec spec;
    spec.model = fid;
    spec.kind = (uint32_t) kind;
    spec.layer_begin = q8 ? 1u : 0u;   // not a range: the helper reads begin != 0 as the 8-bit blocks
    spec.layer_end = spec.layer_begin;  // (an empty range, as the Load's check wants end >= begin)
    spec.shards.push_back({fid, fsz});

    const net::ShardSource src = [&](uint32_t idx, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return stream_single_file(dit, idx, off, n, dst, e);
    };
    if (!link_->load(spec, src, loaded_, err)) {
        if (o.mode == net::SplitMode::auto_mode) {
            if (log) log("image helper CFG load failed (" + err + "); running locally");
            err.clear();
            return true;
        }
        return false;
    }
    if (log) log("image helper " + o.helper + ": CFG parallel branch loaded (" + format_gb(loaded_.vram_used) + " VRAM)");
    dit_ = dit;
    spec_ = spec;
    q8_ = q8;
    active_ = true;
    return true;
}

bool CfgNetHost::set_precision(bool q8, std::string& err) {
    err.clear();
    if (!active_ || q8 == q8_) return true;
    if (!link_ || !link_->connected()) { err = "image helper offline"; return false; }
    net::LoadSpec spec = spec_;
    spec.layer_begin = q8 ? 1u : 0u;
    spec.layer_end = spec.layer_begin;
    const std::string dit = dit_;
    const net::ShardSource src = [&](uint32_t idx, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return stream_single_file(dit, idx, off, n, dst, e);
    };
    if (!link_->load(spec, src, loaded_, err)) {   // the shard is in the helper's cache: a reload, not a transfer
        active_ = false;
        err = "the helper could not reload the DiT at the other precision: " + err;
        return false;
    }
    spec_ = spec;
    q8_ = q8;
    return !has_ctx_ || send_context(err);
}

bool CfgNetHost::send_context(std::string& err) {
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, ctx_rows_);
    cn::put<int64_t>(meta, ctx_dim_);
    cn::put<uint32_t>(meta, (uint32_t) ctx_t5_.size());
    cn::put_bytes(meta, ctx_t5_.data(), ctx_t5_.size() * sizeof(int32_t));
    cn::put_bytes(meta, ctx_t5w_.data(), ctx_t5w_.size() * sizeof(float));
    if (!link_->run(1, meta, ctx_states_.data(), ctx_rows_ * ctx_dim_, nullptr, 0, cn::Wire::F32, false, err)) {
        link_->lose(err);
        return false;
    }
    return true;
}

bool CfgNetHost::set_cfg_context(const float* states, int64_t rows, int64_t dim, const std::vector<int32_t>& t5_ids,
                                 const std::vector<float>& t5_w, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    ctx_states_.assign(states, states + rows * dim);
    ctx_rows_ = rows;
    ctx_dim_ = dim;
    ctx_t5_ = t5_ids;
    ctx_t5w_ = t5_w;
    has_ctx_ = true;
    return send_context(err);
}

bool CfgNetHost::cfg_step(const float* x, int64_t n, float sigma, int64_t h, int64_t w,
                          const std::vector<int>& skip_layers, float* out, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    std::vector<uint8_t> meta;
    cn::put<float>(meta, sigma);
    cn::put<int64_t>(meta, h);
    cn::put<int64_t>(meta, w);
    cn::put<uint32_t>(meta, (uint32_t) skip_layers.size());
    for (int b : skip_layers) cn::put<int32_t>(meta, (int32_t) b);

    net::RunStats st;
    const NetImageOptions& o = link_->options();
    if (!link_->run(2, meta, x, n, out, n, o.wire, o.zstd, err, &st)) {
        link_->lose(err);
        return false;
    }
    wire_s_ += (st.ms - st.helper_ms) / 1000.0;
    helper_s_ += st.helper_ms / 1000.0;
    net_bytes_ += st.sent + st.received;
    return true;
}

void CfgNetHost::fill_plan(QiPlan& p) {
    if (!active_) return;
    p.net_mode = "cfg";
    p.net_k = 0;
    p.net_s += wire_s_;
    p.net_bytes += net_bytes_;
    p.helper_ms += helper_s_ * 1000.0;
    wire_s_ = helper_s_ = 0.0;   // the next job's from zero
    net_bytes_ = 0;
}

// ------------------------------------------------------------------ VaeOffloadHost -----------------------------------

bool VaeOffloadHost::open(std::shared_ptr<NetImageLink> link, const std::string& vae_path, bool is_mf_vae,
                          uint64_t vae_bytes, std::string& err, const std::function<void(const std::string&)>& log) {
    link_ = std::move(link);
    active_ = false;
    if (!link_->connected()) {
        if (link_->options().mode == net::SplitMode::offload) {
            err = "image helper offline for offload";
            return false;
        }
        return true;
    }
    platform::Sha256Digest fid{};
    uint64_t fsz = 0;
    const std::filesystem::path cache = core::BlobStore::default_dir("image");
    if (!net::hash_file_cached(vae_path, cache.empty() ? cache : cache / "hashes", fid, fsz, err)) return false;

    net::LoadSpec spec;
    spec.model = fid;
    spec.kind = (uint32_t) net::ModelKind::component;
    spec.layer_begin = is_mf_vae ? 1u : 0u;   // not a range: begin != 0 names Mage-Flow's VAE
    spec.layer_end = spec.layer_begin;
    spec.shards.push_back({fid, fsz});

    const net::ShardSource src = [&](uint32_t idx, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return stream_single_file(vae_path, idx, off, n, dst, e);
    };
    if (!link_->load(spec, src, loaded_, err)) return false;
    (void) vae_bytes;
    if (log)
        log("image helper " + link_->address() + ": VAE offload loaded (" + format_gb(loaded_.vram_used) + " VRAM)");
    active_ = true;
    return true;
}

bool VaeOffloadHost::decode(const float* lat_host, int64_t n_lat, int64_t th, int64_t tw, int64_t w, int64_t h,
                            std::vector<uint8_t>& rgba_out, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, th);
    cn::put<int64_t>(meta, tw);
    cn::put<int64_t>(meta, w);
    cn::put<int64_t>(meta, h);

    const int64_t px = w * h;
    std::vector<float> packed((size_t) px);
    net::RunStats st;
    if (!link_->run(1, meta, lat_host, n_lat, packed.data(), px, cn::Wire::F32, link_->options().zstd, err, &st)) {
        link_->lose(err);
        return false;
    }
    rgba_out.resize((size_t) (px * 4));
    std::memcpy(rgba_out.data(), packed.data(), rgba_out.size());
    wire_s_ += (st.ms - st.helper_ms) / 1000.0;
    helper_s_ += st.helper_ms / 1000.0;
    net_bytes_ += st.sent + st.received;
    return true;
}

void VaeOffloadHost::fill_plan(QiPlan& p) {
    if (!active_) return;
    if (p.net_mode.empty()) p.net_mode = "offload";
    p.net_s += wire_s_;
    p.net_bytes += net_bytes_;
    p.helper_ms += helper_s_ * 1000.0;
    wire_s_ = helper_s_ = 0.0;   // the next job's from zero
    net_bytes_ = 0;
}

// ------------------------------------------------------------------ helper side --------------------------------------

MultiModelNetStageRunner::~MultiModelNetStageRunner() { release(); }

void MultiModelNetStageRunner::release() {
    hy3_.release();
    if (qi_) { qi_->drop_blocks(); qi_->drop_activations(); }
    if (mf_) { mf_->drop_blocks(); mf_->drop_activations(); }
    if (moss_) { moss_->drop_blocks(); moss_->drop_activations(); }
    if (anima_) { anima_->drop_blocks(); anima_->drop_activations(); }
    if (qi_vae_) qi_vae_->drop_scratch();
    if (mf_vae_) mf_vae_->drop_scratch();
    if (wan_) { wan_->drop_blocks(); wan_->drop_activations(); }
    if (s_ != nullptr) gpu::stream_sync(s_);
    qi_.reset();
    mf_.reset();
    moss_.reset();
    anima_.reset();
    qi_vae_.reset();
    mf_vae_.reset();
    wan_.reset();
    kind_ = net::ModelKind::test;
    cfg_dim_ = 0;
}

bool MultiModelNetStageRunner::load(const net::LoadSpec& spec, const std::vector<std::filesystem::path>& files,
                                    net::Loaded& out, std::string& err) {
    release();
    kind_ = (net::ModelKind) spec.kind;
    vram_cap_ = spec.vram_budget == 0 ? own_cap_ : own_cap_ == 0 ? spec.vram_budget : std::min(own_cap_, spec.vram_budget);

    if (kind_ == net::ModelKind::hunyuanimage3) return hy3_.load(spec, files, out, err);
    if (files.empty()) { err = "no model blob given"; return false; }
    const std::string path = files[0].string();

    size_t free_b = 0, total_b = 0;
    gpu::mem_info(&free_b, &total_b);
    uint64_t avail = vram_cap_ > 0 ? std::min<uint64_t>(free_b, vram_cap_) : free_b;

    if (kind_ == net::ModelKind::qi) {
        auto d = std::make_unique<QiDit>();
        if (!d->open_range(path, spec.layer_begin, spec.layer_end, s_, err)) return false;
        const uint64_t keep = avail > (2ull << 30) ? avail - (2ull << 30) : d->block_min();
        d->set_block_budget(std::clamp(keep, d->block_min(), d->block_bytes()));
        out.vram_used = d->weight_bytes() + d->blocks_vram();
        out.resident = (uint32_t) d->resident_blocks();
        qi_ = std::move(d);
        return true;
    }
    if (kind_ == net::ModelKind::mf) {
        auto d = std::make_unique<MfDit>();
        if (!d->open(path, s_, err, false, spec.layer_begin != 0)) return false;
        const uint64_t keep = avail > (2ull << 30) ? avail - (2ull << 30) : d->block_min();
        d->set_block_budget(std::clamp(keep, d->block_min(), d->block_bytes()));
        out.vram_used = d->weight_bytes() + d->blocks_vram();
        out.resident = (uint32_t) d->resident_blocks();
        cfg_dim_ = d->text_dim();
        mf_ = std::move(d);
        return true;
    }
    if (kind_ == net::ModelKind::moss) {
        auto d = std::make_unique<MossDit>();
        if (!d->open(path, s_, err, false, spec.layer_begin != 0)) return false;
        const uint64_t keep = avail > (2ull << 30) ? avail - (2ull << 30) : d->block_min();
        d->set_block_budget(std::clamp(keep, d->block_min(), d->block_bytes()));
        out.vram_used = d->weight_bytes() + d->blocks_vram();
        out.resident = (uint32_t) d->resident_blocks();
        cfg_dim_ = d->text_dim();
        moss_ = std::move(d);
        return true;
    }
    if (kind_ == net::ModelKind::anima) {
        auto d = std::make_unique<AnimaDit>();
        if (!d->open(path, s_, err, false, spec.layer_begin != 0)) return false;
        const uint64_t keep = avail > (2ull << 30) ? avail - (2ull << 30) : d->block_min();
        d->set_block_budget(std::clamp(keep, d->block_min(), d->block_bytes()));
        out.vram_used = d->weight_bytes() + d->blocks_vram();
        out.resident = (uint32_t) d->resident_blocks();
        cfg_dim_ = d->text_dim();
        anima_ = std::move(d);
        return true;
    }
    if (kind_ == net::ModelKind::component) {
        if (spec.layer_begin == 0) {
            auto v = std::make_unique<QiVae>();
            if (!v->open(path, s_, err)) return false;
            out.vram_used = v->weight_bytes();
            qi_vae_ = std::move(v);
        } else {
            auto v = std::make_unique<MfVae>();
            if (!v->open(path, s_, err)) return false;
            out.vram_used = v->weight_bytes();
            mf_vae_ = std::move(v);
        }
        return true;
    }
    if (kind_ == net::ModelKind::wan) {
        auto d = std::make_unique<WanDit>();
        if (!d->open_range(path, (int) spec.layer_begin, (int) spec.layer_end, s_, err)) return false;
        const uint64_t keep = avail > (2ull << 30) ? avail - (2ull << 30) : d->block_min();
        d->set_block_budget(std::clamp(keep, d->block_min(), d->block_bytes()));
        out.vram_used = d->weight_bytes() + d->blocks_vram();
        out.resident = (uint32_t) d->resident_blocks();
        wan_ = std::move(d);
        return true;
    }
    err = "unsupported model kind " + std::to_string(spec.kind);
    return false;
}

bool MultiModelNetStageRunner::run(uint32_t stage, const std::vector<uint8_t>& meta, const std::vector<float>& in,
                                   std::vector<float>& out, std::string& err) {
    if (kind_ == net::ModelKind::hunyuanimage3) return hy3_.run(stage, meta, in, out, err);
    cn::ByteReader r{meta.data(), meta.size()};

    if (kind_ == net::ModelKind::qi) {
        if (!qi_) { err = "no Qwen-Image DiT loaded"; return false; }
        if (stage == 1) {
            int64_t n_text = 0, target_pos = 0;
            uint8_t second = 0;
            uint32_t p_sz = 0, k_sz = 0, s_sz = 0;
            if (!r.get(n_text) || !r.get(target_pos) || !r.get(second) || !r.get(p_sz) || !r.get(k_sz) ||
                !r.get(s_sz)) {
                err = "malformed Qi sequence";
                return false;
            }
            std::vector<float> pre_pos(p_sz);
            std::vector<int32_t> key_lim(k_sz);
            if (p_sz > 0) {
                const uint8_t* ptr = r.take(p_sz * sizeof(float));
                if (ptr == nullptr) { err = "malformed pre_pos"; return false; }
                std::memcpy(pre_pos.data(), ptr, p_sz * sizeof(float));
            }
            if (k_sz > 0) {
                const uint8_t* ptr = r.take(k_sz * sizeof(int32_t));
                if (ptr == nullptr) { err = "malformed key_lim"; return false; }
                std::memcpy(key_lim.data(), ptr, k_sz * sizeof(int32_t));
            }
            std::vector<std::pair<int64_t, int64_t>> ref_spans(s_sz);
            for (uint32_t i = 0; i < s_sz; ++i) {
                if (!r.get(ref_spans[i].first) || !r.get(ref_spans[i].second)) {
                    err = "malformed ref_spans";
                    return false;
                }
            }
            qi_->set_tail_sequence(n_text, target_pos, pre_pos, key_lim, ref_spans, second != 0);
            out.clear();
            return true;
        }
        if (stage == 2) {
            int64_t T = 0, r0 = 0, n_text = 0, C = 0, H = 0, W = 0;
            float t = 0.0f;
            uint8_t prefix = 0, second = 0;
            uint32_t sk_n = 0;
            if (!r.get(T) || !r.get(r0) || !r.get(n_text) || !r.get(C) || !r.get(H) || !r.get(W) || !r.get(t) ||
                !r.get(prefix) || !r.get(second) || !r.get(sk_n)) {
                err = "malformed Qi step";
                return false;
            }
            std::vector<int> skip(sk_n);
            for (uint32_t i = 0; i < sk_n; ++i) {
                int32_t v = 0;
                if (!r.get(v)) { err = "malformed skip"; return false; }
                skip[i] = v;
            }
            out.assign((size_t) (H * W * C), 0.0f);
            if (second != 0) qi_->swap_context();
            try {
                qi_->forward_tail(in.data(), r0, t, H, W, prefix != 0, skip.empty() ? nullptr : &skip, out.data());
            } catch (const std::exception& e) {
                if (second != 0) qi_->swap_context();
                err = e.what();
                return false;
            }
            if (second != 0) qi_->swap_context();
            return true;
        }
    }

    if (kind_ == net::ModelKind::mf || kind_ == net::ModelKind::moss || kind_ == net::ModelKind::anima) {
        if (stage == 1) {
            int64_t rows = 0, dim = 0;
            uint32_t t5_n = 0;
            if (!r.get(rows) || !r.get(dim) || !r.get(t5_n)) { err = "malformed CFG context"; return false; }
            std::vector<int32_t> t5_ids(t5_n);
            std::vector<float> t5_w(t5_n);
            if (t5_n > 0) {
                const uint8_t* p1 = r.take(t5_n * sizeof(int32_t));
                const uint8_t* p2 = r.take(t5_n * sizeof(float));
                if (p1 == nullptr || p2 == nullptr) { err = "malformed T5 ids"; return false; }
                std::memcpy(t5_ids.data(), p1, t5_n * sizeof(int32_t));
                std::memcpy(t5_w.data(), p2, t5_n * sizeof(float));
            }
            if (mf_) mf_->set_context(0, in.data(), rows);
            else if (moss_) moss_->set_context(0, in.data(), rows);
            else if (anima_) anima_->set_context(0, in.data(), rows, t5_ids, t5_w);
            out.clear();
            return true;
        }
        if (stage == 2) {
            float sigma = 0.0f;
            int64_t h = 0, w = 0;
            uint32_t sk_n = 0;
            if (!r.get(sigma) || !r.get(h) || !r.get(w) || !r.get(sk_n)) { err = "malformed CFG step"; return false; }
            std::vector<int> skip(sk_n);
            for (uint32_t i = 0; i < sk_n; ++i) {
                int32_t v = 0;
                if (!r.get(v)) { err = "malformed skip"; return false; }
                skip[i] = v;
            }
            const int64_t N = (int64_t) in.size();
            float *dx = nullptr, *dout = nullptr;
            if (!gpu::alloc_device(&dx, (size_t) N * sizeof(float)) ||
                !gpu::alloc_device(&dout, (size_t) N * sizeof(float))) {
                gpu::free(dx);
                err = std::string("helper GPU alloc: ") + gpu::last_error();
                return false;
            }
            try {
                if (!gpu::copy(dx, in.data(), (size_t) N * sizeof(float)))
                    throw std::runtime_error(gpu::last_error());
                if (mf_) {
                    if (skip.empty()) mf_->forward(dx, sigma, h, w, 1, dout);
                    else mf_->forward_skip(dx, sigma, h, w, skip, dout);
                } else if (moss_) {   // the host sends MOSS's timestep (sigma x 1000) and its negative branch's skip
                    moss_->set_skip(0, skip);
                    moss_->forward(dx, sigma, h, w, 1, dout);
                } else if (anima_) {
                    anima_->forward(dx, sigma, h, w, 1, dout, skip.empty() ? nullptr : &skip);
                }
                out.resize((size_t) N);
                gpu::stream_sync(s_);   // gpu::copy runs on the runtime's own queue: the pass done first
                if (!gpu::copy(out.data(), dout, (size_t) N * sizeof(float)))
                    throw std::runtime_error(gpu::last_error());
            } catch (const std::exception& e) {
                gpu::free(dx);
                gpu::free(dout);
                err = e.what();
                return false;
            }
            gpu::free(dx);
            gpu::free(dout);
            return true;
        }
    }

    if (kind_ == net::ModelKind::component) {
        if (stage == 1) {
            int64_t th = 0, tw = 0, w = 0, h = 0;
            if (!r.get(th) || !r.get(tw) || !r.get(w) || !r.get(h) || w <= 0 || h <= 0) {
                err = "malformed VAE decode request";
                return false;
            }
            const int64_t HW = w * h;
            float *dz = nullptr, *drgb = nullptr;
            if (!gpu::alloc_device(&dz, in.size() * sizeof(float)) ||
                !gpu::alloc_device(&drgb, (size_t) (4 * HW) * sizeof(float))) {
                gpu::free(dz);
                err = std::string("helper VAE GPU alloc: ") + gpu::last_error();
                return false;
            }
            try {
                if (!gpu::copy(dz, in.data(), in.size() * sizeof(float)))
                    throw std::runtime_error(gpu::last_error());
                size_t free_b = 0, total_b = 0;
                gpu::mem_info(&free_b, &total_b);
                uint64_t room = vram_cap_ > 0 ? std::min<uint64_t>(free_b, vram_cap_) : free_b;
                if (qi_vae_) {
                    qi_vae_->decode(dz, th, tw, drgb, room);
                    qi_vae_->drop_scratch();
                } else if (mf_vae_) {
                    mf_vae_->decode(dz, th, tw, drgb, room);
                    mf_vae_->drop_scratch();
                }
                std::vector<float> f32((size_t) (4 * HW));
                gpu::stream_sync(s_);   // the decode done before gpu::copy (the runtime's own queue) reads it
                if (!gpu::copy(f32.data(), drgb, f32.size() * sizeof(float)))
                    throw std::runtime_error(gpu::last_error());
                const std::vector<uint8_t> rgba = rgba8(f32, HW);
                out.resize((size_t) HW);
                std::memcpy(out.data(), rgba.data(), rgba.size());
            } catch (const std::exception& e) {
                gpu::free(dz);
                gpu::free(drgb);
                err = e.what();
                return false;
            }
            gpu::free(dz);
            gpu::free(drgb);
            return true;
        }
    }

    if (kind_ == net::ModelKind::wan) {
        if (!wan_) { err = "no Wan 2.2 DiT loaded"; return false; }
        if (stage == 1) {
            int32_t idx = 0;
            int64_t rows = 0, dim = 0;
            if (!r.get(idx) || !r.get(rows) || !r.get(dim) || idx < 0 || idx > 1 || rows < 0 ||
                (int64_t) in.size() < rows * dim) {
                err = "malformed Wan context";
                return false;
            }
            wan_->set_context(idx, in.data(), rows);
            out.clear();
            return true;
        }
        if (stage == 2) {
            int64_t F = 0, h = 0, w = 0;
            int32_t n = 0;
            float t = 0.f;
            if (!r.get(F) || !r.get(h) || !r.get(w) || !r.get(n) || !r.get(t) || n < 1 || n > 2) {
                err = "malformed Wan step";
                return false;
            }
            const int64_t T = F * h * w;
            if ((int64_t) in.size() < (int64_t) n * T * wan_->hidden()) {
                err = "short Wan hidden state";
                return false;
            }
            out.assign((size_t) (n * T * 64), 0.f);
            try {
                wan_->forward_tail(in.data(), t, F, h, w, n, out.data());
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
            return true;
        }
    }

    err = "unsupported stage " + std::to_string(stage);
    return false;
}

// ------------------------------------------------------------------ WanNetHost ---------------------------------------

WanNetHost::~WanNetHost() {
    if (active_ && link_ && link_->connected()) {
        std::string ignore;
        link_->release(ignore);
    }
}

bool WanNetHost::open(std::shared_ptr<NetImageLink> link, const std::string& dit, int64_t T, int n_ctx,
                      uint64_t act_vram, std::string& err, const std::function<void(const std::string&)>& log) {
    link_ = std::move(link);
    dit_path_ = dit;
    log_ = log;
    active_ = false;
    const NetImageOptions& o = link_->options();

    WanDit dry;
    if (!dry.open_range(dit, 0, -1, nullptr, err, true)) return false;
    n_ = dry.total_blocks();
    if (n_ < 2) {
        err = dit + ": fewer than 2 blocks";
        return false;
    }
    if (o.split > 0 && (o.split < 1 || o.split >= n_)) {
        err = "--net-image-split " + std::to_string(o.split) + ": must be between 1 and " + std::to_string(n_ - 1);
        return false;
    }

    net::PlanRequest req;
    req.requested = o.split > 0 ? net::SplitMode::pipeline : o.mode;
    req.forced_k = o.split > 0 ? (int) o.split : -1;
    req.model.layers = n_;
    req.model.uniform_stream_bytes = dry.block_bytes() / (uint64_t) n_;
    req.model.fixed_vram = dry.weight_bytes();
    req.model.activation_vram = act_vram;
    req.model.supports_pipeline = true;
    req.model.pipeline_wire_bytes = (int64_t) n_ctx * T * dry.hidden() * (int64_t) cn::wire_size(o.wire);

    req.host.vram_free = host_vram_available();
    req.host.ram_free = host_ram_available();
    req.helper.connected = link_->connected();
    req.helper.vram_free = link_->info().vram_free;
    req.helper.ram_free = link_->info().ram_free;
    req.helper.link = link_->link_speed();
    req.helper.link_slow = link_->slow();

    const net::PlanDecision d = net::plan_image_split(req);
    reason_ = d.reason;
    if (d.mode != net::SplitMode::pipeline) {
        if (o.split > 0 || o.mode == net::SplitMode::pipeline) {
            err = "the image helper cannot run pipeline split: " + d.reason;
            return false;
        }
        k_ = n_;
        if (log) log("image helper not used: " + d.reason + " (running locally)");
        return true;
    }
    k_ = d.k;

    platform::Sha256Digest fid{};
    uint64_t fsz = 0;
    const std::filesystem::path cache = core::BlobStore::default_dir("image");
    if (!net::hash_file_cached(dit, cache.empty() ? cache : cache / "hashes", fid, fsz, err)) return false;

    net::LoadSpec spec;
    spec.model = fid;
    spec.kind = (uint32_t) net::ModelKind::wan;
    spec.layer_begin = (uint32_t) k_;
    spec.layer_end = (uint32_t) n_;
    spec.shards.push_back({fid, fsz});

    if (log)
        log("image helper " + o.helper + ": Wan 2.2 blocks " + std::to_string(k_) + " to " + std::to_string(n_ - 1) +
            " of " + std::to_string(n_));

    const net::ShardSource src = [&](uint32_t idx, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return stream_single_file(dit, idx, off, n, dst, e);
    };
    if (!link_->load(spec, src, loaded_, err)) {
        if (o.mode == net::SplitMode::auto_mode && o.split == 0) {
            k_ = n_;
            if (log) log("image helper load failed (" + err + "); running locally");
            err.clear();
            return true;
        }
        return false;
    }
    active_ = true;
    return true;
}

bool WanNetHost::set_context(int i, const float* states, int64_t rows, int64_t dim, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    std::vector<uint8_t> meta;
    cn::put<int32_t>(meta, (int32_t) i);
    cn::put<int64_t>(meta, rows);
    cn::put<int64_t>(meta, dim);
    if (!link_->run(1, meta, states, (size_t) (rows * dim), nullptr, 0, cn::Wire::F32, false, err)) {
        link_->lose(err);
        return false;
    }
    return true;
}

bool WanNetHost::step_pipeline(const float* hid_in, int64_t T, int64_t C, int64_t F, int64_t h, int64_t w, int n,
                               float t, float* out_host, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) { err = "image helper offline"; return false; }
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, F);
    cn::put<int64_t>(meta, h);
    cn::put<int64_t>(meta, w);
    cn::put<int32_t>(meta, (int32_t) n);
    cn::put<float>(meta, t);
    net::RunStats st;
    const size_t in_n = (size_t) (n * T * C);
    const size_t out_n = (size_t) (n * T * 64);
    const NetImageOptions& o = link_->options();
    if (!link_->run(2, meta, hid_in, in_n, out_host, out_n, o.wire, o.zstd, err, &st)) {
        link_->lose(err);
        return false;
    }
    wire_s_ += (st.ms - st.helper_ms) / 1000.0;
    helper_s_ += st.helper_ms / 1000.0;
    net_bytes_ += st.sent + st.received;
    return true;
}

bool WanNetHost::open_fallback(int K, int N, void* stream, std::unique_ptr<WanDit>& out, std::string& err) {
    active_ = false;
    auto d = std::make_unique<WanDit>();
    if (!d->open_range(dit_path_, K, N, stream, err)) return false;
    out = std::move(d);
    return true;
}

}  // namespace strata::image

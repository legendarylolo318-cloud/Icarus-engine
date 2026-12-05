// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/hunyuanimage3_net.cpp - see include/strata/image/hunyuanimage3_net.hpp.
#include "strata/image/hunyuanimage3_net.hpp"

#include "strata/core/blob_store.hpp"
#include "strata/core/gpu.hpp"
#include "strata/image/hunyuanimage3_dit.hpp"
#include "strata/image/hunyuanimage3_file.hpp"
#include "strata/image/net_image_plan.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace strata::image {

namespace cn = strata::core::net;
namespace {

constexpr const char* kLayerPrefix = "model.layers.";

std::string gib(uint64_t b) { return format_gb(b); }

}  // namespace

// ------------------------------------------------------------------ the host ----------------------------------------

HunyuanImage3NetHost::~HunyuanImage3NetHost() {
    report();
}

void HunyuanImage3NetHost::report() {
    if (!log_ || totals_.steps == 0) return;
    const Totals t = totals_;
    char line[256];
    const auto wire = link_ ? link_->options().wire : cn::Wire::F16;
    std::snprintf(line, sizeof line,
                  "image helper: %d walks, %.2f s on the link and %.2f s of its compute (%.2f and %.2f a walk), "
                  "%.0f MB sent, %.0f MB back (%s)",
                  t.steps, t.wire_s, t.helper_s, t.wire_s / t.steps, t.helper_s / t.steps, (double) t.sent / 1e6,
                  (double) t.received / 1e6, cn::wire_name(wire));
    log_(line);
}

bool HunyuanImage3NetHost::open(const NetImageOptions& o, const std::string& dit, std::string& err,
                                const std::function<void(const std::string&)>& log) {
    auto link = std::make_shared<NetImageLink>();
    if (!link->open(o, err, log, o.mode == net::SplitMode::auto_mode)) return false;
    return open(std::move(link), dit, err, log);
}

bool HunyuanImage3NetHost::open(std::shared_ptr<NetImageLink> link, const std::string& dit, std::string& err,
                                const std::function<void(const std::string&)>& log) {
    link_ = std::move(link);
    dit_path_ = dit;
    log_ = log;
    active_ = false;
    const NetImageOptions& o = link_->options();

    net::ShardedFile sf;
    uint64_t dense_bytes = 0, bank_bytes = 0;
    {
        HunyuanImage3File f;
        if (!f.open(dit, err, true)) return false;
        n_ = f.layer_count();
        HunyuanImage3Dit dry_dit;
        std::string derr;
        if (dry_dit.open(dit, nullptr, derr, 0, true)) {
            dense_bytes = dry_dit.dense_bytes();
            bank_bytes = dry_dit.bank_bytes();
        }
    }
    if (n_ < 2) {
        err = dit + ": " + std::to_string(n_) + " layers: nothing to split";
        return false;
    }
    if (!sf.open(dit, kLayerPrefix, (int) n_, err)) return false;

    if (o.split > 0 && (o.split < 1 || o.split >= n_)) {
        err = "--net-image-split " + std::to_string(o.split) + ": the helper's first layer is between 1 and " +
              std::to_string(n_ - 1);
        return false;
    }

    // Consult the pure-arithmetic planner (respects Wi-Fi/slow link, swap avoidance, and one-PC-faster checks).
    net::PlanRequest req;
    req.requested = o.split > 0 ? net::SplitMode::pipeline : o.mode;
    req.forced_k = o.split > 0 ? (int) o.split : -1;
    req.model.layers = (int) n_;
    req.model.supports_pipeline = true;
    req.model.fixed_vram = 2800ull << 20;
    req.model.activation_vram = 1850ull << 20;
    req.model.pipeline_wire_bytes = (int64_t) 4400 * 4096 * (int64_t) cn::wire_size(o.wire);
    req.model.per_layer.resize((size_t) n_);
    const uint64_t per_dense = n_ > 0 ? dense_bytes / (uint64_t) n_ : (210ull << 20);
    for (int64_t l = 0; l < n_; ++l) {
        const uint64_t sb = sf.bytes((int) (1 + l));
        req.model.per_layer[(size_t) l] = {per_dense, sb > per_dense ? sb - per_dense : sb};
    }
    (void) bank_bytes;

    size_t vfree = 0, vtotal = 0;
    gpu::mem_info(&vfree, &vtotal);
    uint64_t rfree = 0, rcached = 0;
    platform::free_and_cached(rfree, rcached);
    req.host.vram_free = vfree;
    req.host.ram_free = rfree + rcached;

    req.helper.connected = link_->connected();
    req.helper.vram_free = link_->info().vram_free;
    req.helper.ram_free = link_->info().ram_free;
    req.helper.link = link_->link_speed();
    req.helper.link_slow = link_->slow();

    const net::PlanDecision plan = net::plan_image_split(req);
    reason_ = plan.reason;
    if (plan.mode != net::SplitMode::pipeline) {
        if (o.split > 0 || o.mode == net::SplitMode::pipeline) {
            err = "the image helper cannot run pipeline split: " + plan.reason;
            return false;
        }
        k_ = n_;
        active_ = false;
        if (log) log("image helper not used: " + plan.reason + " (running locally)");
        return true;
    }

    k_ = plan.k;
    if (log)
        log("image helper " + o.helper + ": " + gib(req.helper.vram_free) + " VRAM and " + gib(req.helper.ram_free) +
            " RAM free; it runs layers " + std::to_string(k_) + " to " + std::to_string(n_ - 1) + " of " +
            std::to_string(n_));

    std::vector<platform::Sha256Digest> ids;
    const std::filesystem::path cache = core::BlobStore::default_dir("image");
    if (log) log("image helper: the shards' hashes (read once a model file)");
    if (!sf.hashes(ids, cache.empty() ? cache : cache / "hashes", err)) return false;

    net::LoadSpec spec;
    spec.model = sf.fingerprint();
    spec.kind = (uint32_t) net::ModelKind::hunyuanimage3;
    spec.layer_begin = (uint32_t) k_;
    spec.layer_end = (uint32_t) n_;
    for (int64_t l = k_; l < n_; ++l) spec.shards.push_back({ids[(size_t) (1 + l)], sf.bytes((int) (1 + l))});

    const auto t0 = std::chrono::steady_clock::now();
    auto last = t0;
    const net::ShardSource source = [&](uint32_t i, uint64_t off, uint64_t n, uint8_t* dst, std::string& e) {
        return sf.read((int) (1 + k_ + i), off, n, dst, e);
    };
    if (!link_->load(spec, source, loaded_, err, [&](uint64_t sent, uint32_t done, uint32_t all) {
            const auto now = std::chrono::steady_clock::now();
            if (log && (done == all || now - last > std::chrono::seconds(10))) {
                last = now;
                log("image helper: sent " + gib(sent) + " of the shards it lacked (" + std::to_string(done) + " of " +
                    std::to_string(all) + " checked)");
            }
        })) {
        err = "the image helper's load: " + err;
        if (o.mode == net::SplitMode::auto_mode && o.split == 0) {
            k_ = n_;
            active_ = false;
            if (log) log(err + "; running locally");
            err.clear();
            return true;
        }
        return false;
    }
    if (log)
        log("image helper: layers " + std::to_string(k_) + " to " + std::to_string(n_ - 1) + " loaded (" +
            gib(loaded_.fetched) + " sent, " + gib(loaded_.vram_used) + " of its VRAM, in " +
            std::to_string((int) std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) +
            " s)");
    active_ = true;
    return true;
}

bool HunyuanImage3NetHost::sequence(int64_t T, int64_t n_img, const int32_t* pos_y, const int32_t* pos_x,
                                    const int32_t* key_lim, std::string& err) {
    if (!active_ || !link_ || !link_->connected()) {
        err = "image helper offline";
        return false;
    }
    link_->between_jobs();
    if (!link_->connected()) {
        err = "image helper offline";
        return false;
    }
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, T);
    cn::put<int64_t>(meta, n_img);
    cn::put<uint8_t>(meta, key_lim != nullptr ? 1 : 0);
    cn::put_bytes(meta, pos_y, (size_t) T * sizeof(int32_t));
    cn::put_bytes(meta, pos_x, (size_t) T * sizeof(int32_t));
    if (key_lim != nullptr) cn::put_bytes(meta, key_lim, (size_t) T * sizeof(int32_t));
    report();
    totals_ = {};
    prefix_sent_ = false;
    if (!link_->run((uint32_t) HunyuanImage3NetStage::sequence, meta, nullptr, 0, nullptr, 0, cn::Wire::F32, false,
                    err)) {
        link_->lose(err);
        err = "the image helper: " + err;
        return false;
    }
    return true;
}

bool HunyuanImage3NetHost::step(float* hid, int64_t T, int64_t hidden, int64_t row0, int64_t out_row0,
                                std::string& err) {
    if (!active_ || !link_ || !link_->connected()) {
        err = "image helper offline";
        return false;
    }
    if (!prefix_sent_) row0 = 0;   // the sequence's first walk: every row
    if (row0 < 0 || row0 > T || out_row0 < 0 || out_row0 > T) {
        err = "a step's rows are outside the sequence";
        return false;
    }
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, T);
    cn::put<int64_t>(meta, row0);
    cn::put<int64_t>(meta, out_row0);
    net::RunStats st;
    const NetImageOptions& o = link_->options();
    if (!link_->run((uint32_t) HunyuanImage3NetStage::step, meta, hid + row0 * hidden, (T - row0) * hidden,
                    hid + out_row0 * hidden, (T - out_row0) * hidden, o.wire, o.zstd, err, &st)) {
        link_->lose(err);
        return false;
    }
    prefix_sent_ = true;
    totals_.wire_s += (st.ms - st.helper_ms) / 1000.0;
    totals_.helper_s += st.helper_ms / 1000.0;
    totals_.sent += st.sent;
    totals_.received += st.received;
    ++totals_.steps;
    return true;
}

bool HunyuanImage3NetHost::open_fallback(int64_t K, void* stream, std::unique_ptr<HunyuanImage3Dit>& out,
                                         std::string& err) {
    if (dit_path_.empty()) {
        err = "no local model path for fallback";
        return false;
    }
    auto d = std::make_unique<HunyuanImage3Dit>();
    if (!d->open_range({dit_path_}, K, n_, stream, err)) return false;
    out = std::move(d);
    return true;
}

void HunyuanImage3NetHost::fill_plan(QiPlan& p) {
    if (!active_) return;
    p.net_mode = "pipeline";
    p.net_k = (int) k_;
    p.net_s = totals_.wire_s;
    p.net_bytes = totals_.sent + totals_.received;
    p.helper_ms = totals_.helper_s * 1000.0;
}

// ------------------------------------------------------------------ the helper --------------------------------------

HunyuanImage3NetStageRunner::~HunyuanImage3NetStageRunner() { release(); }

bool HunyuanImage3NetStageRunner::load(const net::LoadSpec& spec, const std::vector<std::filesystem::path>& files,
                                       net::Loaded& out, std::string& err) {
    release();
    if (spec.kind != (uint32_t) net::ModelKind::hunyuanimage3) {
        err = "a model kind this helper does not run (" + std::to_string(spec.kind) + ")";
        return false;
    }
    if (files.size() != (size_t) (spec.layer_end - spec.layer_begin)) {
        err = "a layer range of " + std::to_string(spec.layer_end - spec.layer_begin) + " layers in " +
              std::to_string(files.size()) + " shards";
        return false;
    }
    std::vector<std::string> paths;
    for (const auto& f : files) paths.push_back(f.string());
    auto d = std::make_unique<HunyuanImage3Dit>();
    if (!d->open_range(paths, spec.layer_begin, spec.layer_end, s_, err)) return false;
    if (d->layers() != (int64_t) (spec.layer_end - spec.layer_begin)) {
        err = "the shards hold " + std::to_string(d->layers()) + " layers";
        return false;
    }
    dit_ = std::move(d);
    vram_cap_ = spec.vram_budget == 0 ? own_cap_ : own_cap_ == 0 ? spec.vram_budget : std::min(own_cap_, spec.vram_budget);
    out.vram_used = dit_->held();
    out.resident = 0;   // the banks' resident prefix is planned with the sequence's size
    out.ram_used = 0;
    return true;
}

bool HunyuanImage3NetStageRunner::run(uint32_t stage, const std::vector<uint8_t>& meta, const std::vector<float>& in,
                                      std::vector<float>& out, std::string& err) {
    if (dit_ == nullptr) {
        err = "no layers loaded";
        return false;
    }
    cn::ByteReader r{meta.data(), meta.size()};
    const int64_t hidden = dit_->dims().hidden;
    if (stage == (uint32_t) HunyuanImage3NetStage::sequence) {
        int64_t T = 0, n_img = 0;
        uint8_t has_lim = 0;
        if (!r.get(T) || !r.get(n_img) || !r.get(has_lim) || T <= 0 || T > (int64_t) 1 << 20 || n_img < 0 ||
            n_img > T || r.left() != (size_t) T * sizeof(int32_t) * (has_lim ? 3 : 2)) {
            err = "a malformed sequence";
            return false;
        }
        std::vector<int32_t> y((size_t) T), x((size_t) T), lim;
        std::memcpy(y.data(), r.take((size_t) T * 4), (size_t) T * 4);
        std::memcpy(x.data(), r.take((size_t) T * 4), (size_t) T * 4);
        if (has_lim) {
            lim.resize((size_t) T);
            std::memcpy(lim.data(), r.take((size_t) T * 4), (size_t) T * 4);
        }
        // the banks' VRAM: what is free besides the walk's buffers for this sequence (and the host's cap), as the
        // pipeline plans its own; a quarter GiB is left for the runtime
        if (T != T_ || dit_->tokens() != T) {
            dit_->drop_sequence();
            size_t free_b = 0, total_b = 0;
            gpu::mem_info(&free_b, &total_b);
            uint64_t room = (uint64_t) free_b + dit_->bank_vram();
            if (vram_cap_ > 0) room = std::min<uint64_t>(room, vram_cap_ > dit_->dense_bytes() ? vram_cap_ - dit_->dense_bytes() : 0);
            const uint64_t need = dit_->activation_bytes(T) + ((uint64_t) 1 << 28);
            const uint64_t banks = room > need ? room - need : 0;
            if (banks < dit_->bank_min()) {
                err = "the helper's VRAM (" + std::to_string(room >> 20) + " MiB free) is too small for a " +
                      std::to_string(T) + "-token walk of its layers (" + std::to_string((need + dit_->bank_min()) >> 20) +
                      " MiB)";
                return false;
            }
            try {
                dit_->set_bank_budget(std::min(banks, dit_->bank_bytes()));
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
        }
        if (!dit_->set_sequence(T, n_img, y.data(), x.data(), err, has_lim ? lim.data() : nullptr)) return false;
        T_ = T;
        x_.assign((size_t) (T * hidden), 0.0f);
        y_.assign((size_t) (T * hidden), 0.0f);
        have_prefix_ = false;
        out.clear();
        return true;
    }
    if (stage == (uint32_t) HunyuanImage3NetStage::step) {
        int64_t T = 0, row0 = 0, out_row0 = 0;
        if (!r.get(T) || !r.get(row0) || !r.get(out_row0) || T != T_ || T_ == 0 || row0 < 0 || row0 > T ||
            out_row0 < 0 || out_row0 > T) {
            err = "a step that is not the sequence's";
            return false;
        }
        if (row0 > 0 && !have_prefix_) {
            err = "a step without the sequence's first rows";
            return false;
        }
        if ((int64_t) in.size() != (T - row0) * hidden) {
            err = "a step's rows are not [" + std::to_string(T - row0) + "][" + std::to_string(hidden) + "]";
            return false;
        }
        std::copy(in.begin(), in.end(), x_.begin() + row0 * hidden);
        have_prefix_ = true;
        if (!dit_->forward(x_.data(), y_.data(), dit_->layers(), {}, err)) return false;
        out.assign(y_.begin() + out_row0 * hidden, y_.end());
        return true;
    }
    err = "a stage this helper does not run (" + std::to_string(stage) + ")";
    return false;
}

void HunyuanImage3NetStageRunner::release() {
    if (dit_ != nullptr) {
        dit_->drop_sequence();
        if (s_ != nullptr) gpu::stream_sync(s_);
    }
    dit_.reset();
    T_ = 0;
    have_prefix_ = false;
    x_.clear();
    x_.shrink_to_fit();
    y_.clear();
    y_.shrink_to_fit();
}

}  // namespace strata::image

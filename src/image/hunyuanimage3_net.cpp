// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/hunyuanimage3_net.cpp - see include/strata/image/hunyuanimage3_net.hpp.
#include "strata/image/hunyuanimage3_net.hpp"

#include "strata/core/blob_store.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/net_tls.hpp"
#include "strata/image/hunyuanimage3_file.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace strata::image {

namespace cn = strata::core::net;
namespace {

constexpr const char* kLayerPrefix = "model.layers.";
// A step's answer: the helper's layers at a large image, the first ones streaming their banks from a cold disk.
// (The timeout rule the expert link has - 50 times the slowest recent reply - comes with the fallback.)
constexpr int kStepTimeoutMs = 300 * 1000;

bool parse_helper(const std::string& s, std::string& host, uint16_t& port) {
    host = s;
    port = net::kDefaultPort;
    const size_t c = s.rfind(':');
    if (c != std::string::npos && s.find(':') == c) {   // one colon: HOST:PORT (an IPv6 address needs brackets)
        host = s.substr(0, c);
        const int p = std::atoi(s.c_str() + c + 1);
        if (p <= 0 || p > 65535) return false;
        port = (uint16_t) p;
    } else if (!s.empty() && s.front() == '[') {
        const size_t e = s.find(']');
        if (e == std::string::npos) return false;
        host = s.substr(1, e - 1);
        if (e + 1 < s.size()) {
            if (s[e + 1] != ':') return false;
            const int p = std::atoi(s.c_str() + e + 2);
            if (p <= 0 || p > 65535) return false;
            port = (uint16_t) p;
        }
    }
    return !host.empty();
}

std::string gib(uint64_t b) {
    char t[32];
    std::snprintf(t, sizeof t, "%.1f GB", (double) b / 1e9);
    return t;
}

}  // namespace

// ------------------------------------------------------------------ the host ----------------------------------------

HunyuanImage3NetHost::~HunyuanImage3NetHost() {
    report();
    client_.close();
}

void HunyuanImage3NetHost::report() {
    if (!log_ || totals_.steps == 0) return;
    const Totals t = take_totals();
    char line[256];
    std::snprintf(line, sizeof line,
                  "image helper: %d walks, %.2f s on the link and %.2f s of its compute (%.2f and %.2f a walk), "
                  "%.0f MB sent, %.0f MB back (%s)",
                  t.steps, t.wire_s, t.helper_s, t.wire_s / t.steps, t.helper_s / t.steps, (double) t.sent / 1e6,
                  (double) t.received / 1e6, cn::wire_name(o_.wire));
    log_(line);
}

bool HunyuanImage3NetHost::open(const NetImageOptions& o, const std::string& dit, std::string& err,
                                const std::function<void(const std::string&)>& log) {
    o_ = o;
    log_ = log;
    std::string host;
    uint16_t port = 0;
    if (!parse_helper(o.helper, host, port)) {
        err = "--net-image-helper " + o.helper + ": not HOST[:PORT]";
        return false;
    }
    // the machine's pairing, as the expert link's host has it; XESTRATA_NET_INSECURE=1: plain, for a helper
    // started with --insecure
    std::shared_ptr<cn::Tls> tls;
    const char* plain = strata::env_get("NET_INSECURE");
    if (plain == nullptr || std::strcmp(plain, "1") != 0) {
        tls = cn::Tls::open(cn::Tls::default_dir(), err);
        if (tls == nullptr) return false;
    }
    bool refused = false;
    if (!client_.connect(host, port, tls, 5000, err, refused)) {
        err = "the image helper at " + o.helper + ": " + err +
              (refused ? " (is it paired? on the helper: icarus-image --net-image-serve --pair)" : "");
        return false;
    }
    // the model's layers, cut into shards: the helper's share goes as files of its own
    net::ShardedFile sf;
    {
        HunyuanImage3File f;
        if (!f.open(dit, err, true)) return false;
        n_ = f.layer_count();
    }
    if (n_ < 2) {
        err = dit + ": " + std::to_string(n_) + " layers: nothing to split";
        return false;
    }
    if (!sf.open(dit, kLayerPrefix, (int) n_, err)) return false;
    const net::HelperInfo& hi = client_.info();
    if (o.split > 0) {
        k_ = o.split;
    } else {
        // what the helper's free memory holds, the layers from the last one back: its VRAM and three quarters of
        // its RAM (its banks stream from RAM homes and the page cache), less the walk's buffers (2 GiB); one layer
        // at least, and one stays here
        const uint64_t reserve = (uint64_t) 2 << 30;
        const uint64_t room = hi.vram_free + hi.ram_free / 4 * 3;
        uint64_t used = reserve;
        int64_t take = 0;
        for (int64_t l = n_ - 1; l >= 1; --l) {
            used += sf.bytes((int) (1 + l));
            if (used > room) break;
            ++take;
        }
        k_ = n_ - std::max<int64_t>(take, 1);
    }
    if (k_ < 1 || k_ >= n_) {
        err = "--net-image-split " + std::to_string(k_) + ": the helper's first layer is between 1 and " +
              std::to_string(n_ - 1);
        return false;
    }
    if (log)
        log("image helper " + o.helper + ": " + gib(hi.vram_free) + " VRAM and " + gib(hi.ram_free) +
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
    if (!client_.load(spec, source, loaded_, err, [&](uint64_t sent, uint32_t done, uint32_t all) {
            const auto now = std::chrono::steady_clock::now();
            if (log && (done == all || now - last > std::chrono::seconds(10))) {
                last = now;
                log("image helper: sent " + gib(sent) + " of the shards it lacked (" + std::to_string(done) + " of " +
                    std::to_string(all) + " checked)");
            }
        })) {
        err = "the image helper's load: " + err;
        return false;
    }
    if (log)
        log("image helper: layers " + std::to_string(k_) + " to " + std::to_string(n_ - 1) + " loaded (" +
            gib(loaded_.fetched) + " sent, " + gib(loaded_.vram_used) + " of its VRAM, in " +
            std::to_string((int) std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()) +
            " s)");
    client_.set_timeout(kStepTimeoutMs);
    return true;
}

bool HunyuanImage3NetHost::sequence(int64_t T, int64_t n_img, const int32_t* pos_y, const int32_t* pos_x,
                                    const int32_t* key_lim, std::string& err) {
    std::vector<uint8_t> meta;
    cn::put<int64_t>(meta, T);
    cn::put<int64_t>(meta, n_img);
    cn::put<uint8_t>(meta, key_lim != nullptr ? 1 : 0);
    cn::put_bytes(meta, pos_y, (size_t) T * sizeof(int32_t));
    cn::put_bytes(meta, pos_x, (size_t) T * sizeof(int32_t));
    if (key_lim != nullptr) cn::put_bytes(meta, key_lim, (size_t) T * sizeof(int32_t));
    report();   // the last sequence's
    prefix_sent_ = false;
    if (!client_.run((uint32_t) HunyuanImage3NetStage::sequence, meta, nullptr, 0, nullptr, 0, cn::Wire::F32, false,
                     err)) {
        err = "the image helper: " + err;
        return false;
    }
    return true;
}

bool HunyuanImage3NetHost::step(float* hid, int64_t T, int64_t hidden, int64_t row0, int64_t out_row0,
                                std::string& err) {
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
    if (!client_.run((uint32_t) HunyuanImage3NetStage::step, meta, hid + row0 * hidden, (T - row0) * hidden,
                     hid + out_row0 * hidden, (T - out_row0) * hidden, o_.wire, o_.zstd, err, &st))
        return false;
    prefix_sent_ = true;
    totals_.wire_s += (st.ms - st.helper_ms) / 1000.0;
    totals_.helper_s += st.helper_ms / 1000.0;
    totals_.sent += st.sent;
    totals_.received += st.received;
    ++totals_.steps;
    return true;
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

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/net_image_host.cpp - see include/strata/image/net_image_host.hpp.

#include "strata/image/net_image_host.hpp"

#include "strata/platform/env.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::image {

namespace cn = strata::core::net;

bool parse_net_image_helper(const std::string& s, std::string& host, uint16_t& port) {
    host = s;
    port = net::kDefaultPort;
    const size_t c = s.rfind(':');
    if (c != std::string::npos && s.find(':') == c) {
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

std::string format_gb(uint64_t bytes) {
    char t[32];
    std::snprintf(t, sizeof t, "%.1f GB", (double) bytes / 1e9);
    return t;
}

NetImageLink::~NetImageLink() {
    stop();
}

void NetImageLink::stop() {
    watch_.stop();
    const std::lock_guard<std::mutex> lk(io_mu_);
    staged_.close();
    client_.close();
    started_ = false;
}

bool NetImageLink::try_connect_raw(net::ImageClient& c, bool& refused, std::string& err) {
    return c.connect(host_, port_, tls_, 5000, err, refused);
}

bool NetImageLink::open(const NetImageOptions& o, std::string& err, const std::function<void(const std::string&)>& log,
                        bool offline_ok) {
    stop();
    o_ = o;
    log_ = log;
    if (o.helper.empty()) {
        err = "no image helper configured";
        return false;
    }
    if (!parse_net_image_helper(o.helper, host_, port_)) {
        err = "--net-image-helper " + o.helper + ": not HOST[:PORT]";
        return false;
    }
    const char* plain = strata::env_get("NET_INSECURE");
    if (plain == nullptr || std::strcmp(plain, "1") != 0) {
        tls_ = cn::Tls::open(cn::Tls::default_dir(), err);
        if (tls_ == nullptr) return false;
    } else {
        tls_.reset();
    }

    bool refused = false;
    std::string conn_err;
    bool ok = false;
    {
        const std::lock_guard<std::mutex> lk(io_mu_);
        ok = try_connect_raw(client_, refused, conn_err);
        if (ok) {
            info_ = client_.info();
            std::string merr;
            if (!client_.measure(link_speed_, 15, (size_t) 8 << 20, merr)) {
                link_speed_ = {};
            }
        }
    }
    if (!ok) {
        if (!offline_ok || refused) {
            err = "the image helper at " + o.helper + ": " + conn_err +
                  (refused ? " (is it paired? on the helper: icarus-image --net-image-serve --pair)" : "");
            return false;
        }
        if (log_) {
            log_("image helper " + o.helper + ": offline (" + conn_err + "); running locally and watching");
        }
    } else if (log_) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "image helper %s: %.2f ms RTT, %.0f MB/s, %s VRAM and %s RAM free",
                      o.helper.c_str(), link_speed_.rtt_ms, link_speed_.mb_s, format_gb(info_.vram_free).c_str(),
                      format_gb(info_.ram_free).c_str());
        log_(buf);
    }

    cn::LinkWatch::Hooks hooks;
    hooks.is_connected = [this] {
        const std::lock_guard<std::mutex> lk(io_mu_);
        return client_.connected();
    };
    hooks.idle_closed = [this] {
        const std::lock_guard<std::mutex> lk(io_mu_);
        return client_.idle_closed();
    };
    hooks.probe = [this](bool measure_bw, cn::LinkSpeed& sp, std::string& e) {
        const std::lock_guard<std::mutex> lk(io_mu_);
        if (!client_.measure(sp, measure_bw ? 15 : 5, measure_bw ? (size_t) 8 << 20 : 0, e)) return false;
        link_speed_ = sp;
        info_ = client_.info();
        return true;
    };
    hooks.fetch_stats = [this](std::string& json, std::string& e) {
        const std::lock_guard<std::mutex> lk(io_mu_);
        if (!client_.info().stats) return true;
        return client_.stats(json, e);
    };
    hooks.drop = [this] {
        const std::lock_guard<std::mutex> lk(io_mu_);
        client_.drop();
    };
    hooks.try_reconnect = [this](bool& ref, std::string& e) {
        net::ImageClient c;
        if (!try_connect_raw(c, ref, e)) return false;
        if (reload_) {
            std::string rerr;
            if (!reload_(c, rerr)) {
                c.close();
                e = rerr;
                return false;
            }
        }
        const std::lock_guard<std::mutex> lk(io_mu_);
        staged_ = std::move(c);
        return true;
    };
    hooks.accept_reconnected = [this](std::string&) {
        const std::lock_guard<std::mutex> lk(io_mu_);
        client_ = std::move(staged_);
        staged_ = net::ImageClient();
        info_ = client_.info();
        return client_.connected();
    };
    hooks.on_state = [this](cn::LinkState st, const std::string& why) {
        if (const auto emit = emitter()) emit("INFO net_helper=" + address() + " state=" + cn::link_state_name(st));
        if (log_) {
            if (st == cn::LinkState::offline)
                log_("image helper " + address() + " is offline (" + why + "); retrying in background");
            else if (st == cn::LinkState::online)
                log_("image helper " + address() + " is online");
            else
                log_("image helper " + address() + " link is slow");
        }
    };
    hooks.on_stats = [this](const std::string& json) {
        const auto emit = emitter();
        if (emit && !json.empty()) emit("INFO net_stats=" + address() + " " + json);
    };
    watch_.start(std::move(hooks));
    started_ = true;
    return true;
}

void NetImageLink::set_reload(std::function<bool(net::ImageClient&, std::string&)> fn) {
    reload_ = std::move(fn);
}

void NetImageLink::between_jobs() {
    if (started_) watch_.between_jobs();
}

void NetImageLink::idle(const std::function<void(const std::string&)>& stdout_emit) {
    if (!started_) return;
    if (stdout_emit) {   // the watch's thread reads it: swapped under its lock (none given: the last one kept)
        const std::lock_guard<std::mutex> lk(emit_mu_);
        stdout_emit_ = stdout_emit;
    }
    watch_.idle(false);
}

std::function<void(const std::string&)> NetImageLink::emitter() const {
    const std::lock_guard<std::mutex> lk(emit_mu_);
    return stdout_emit_;
}

bool NetImageLink::load(const net::LoadSpec& spec, const net::ShardSource& source, net::Loaded& out, std::string& err,
                        const std::function<void(uint64_t, uint32_t, uint32_t)>& progress) {
    const std::lock_guard<std::mutex> lk(io_mu_);
    return client_.load(spec, source, out, err, progress);
}

bool NetImageLink::run(uint32_t stage, const std::vector<uint8_t>& meta, const float* in, int64_t n_in, float* out,
                       int64_t n_out, cn::Wire wire, bool zstd, std::string& err, net::RunStats* stats) {
    const std::lock_guard<std::mutex> lk(io_mu_);
    return client_.run(stage, meta, in, n_in, out, n_out, wire, zstd, err, stats);
}

bool NetImageLink::release(std::string& err) {
    const std::lock_guard<std::mutex> lk(io_mu_);
    return client_.release(err);
}

void NetImageLink::lose(const std::string& why) {
    if (started_) watch_.lose(why);
    else {
        const std::lock_guard<std::mutex> lk(io_mu_);
        client_.drop();
    }
}

bool NetImageLink::connected() const {
    const std::lock_guard<std::mutex> lk(io_mu_);
    return client_.connected();
}

bool NetImageLink::slow() const {
    return watch_.slow();
}

std::string NetImageLink::state_name() const {
    return cn::link_state_name(watch_.state());
}

std::string NetImageLink::state_news() {
    return watch_.state_news();
}

std::string NetImageLink::stats_json() const {
    return watch_.last_stats();
}

}  // namespace strata::image

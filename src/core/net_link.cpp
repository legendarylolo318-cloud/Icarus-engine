// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/net_link.cpp - see include/strata/core/net_link.hpp.

#include "strata/core/net_link.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::core::net {

const char* link_state_name(LinkState s) {
    switch (s) {
    case LinkState::online: return "online";
    case LinkState::slow: return "slow";
    case LinkState::offline:
    default: return "offline";
    }
}

bool is_link_slow(const LinkSpeed& s, bool has_bw, bool was_slow, const LinkPolicy& p) {
    return (s.rtt_ms > (was_slow ? p.resume_rtt_ms : p.slow_rtt_ms)) || (has_bw && s.mb_s < p.slow_mb_s);
}

bool is_link_wifi(const LinkSpeed& s, const LinkPolicy& p) {
    return s.rtt_ms > p.wifi_rtt_ms;
}

void LinkTimeout::reset() {
    replies_ = 0;
    slowest_ms_ = 0.0;
}

void LinkTimeout::record(double elapsed_ms) {
    if (elapsed_ms < 0.0) elapsed_ms = 0.0;
    slowest_ms_ = std::max(elapsed_ms, slowest_ms_ * 0.9999);
    ++replies_;
}

int LinkTimeout::timeout_ms() const {
    static const int fixed = [] {
        const char* v = strata::env_get("NET_TIMEOUT_MS");
        return v != nullptr ? (int) std::strtol(v, nullptr, 10) : 0;
    }();
    if (fixed > 0) return fixed;
    if (replies_ < warmup_replies_ || slowest_ms_ <= 0.0) return cold_ms_;
    return (int) std::clamp(50.0 * slowest_ms_, (double) min_ms_, (double) max_ms_);
}

LinkWatch::~LinkWatch() {
    stop();
}

void LinkWatch::start(Hooks hooks, LinkPolicy policy, Timings timings) {
    stop();
    const std::lock_guard<std::mutex> turn(turn_);
    const std::lock_guard<std::mutex> lock(mu_);
    hooks_ = std::move(hooks);
    policy_ = policy;
    timings_ = timings;
    configured_ = true;
    stop_ = false;
    idle_ = false;
    ready_ = false;
    link_slow_ = false;
    losses_ = 0;
    link_checked_ = {};
    stats_checked_ = {};
    const bool conn = hooks_.is_connected && hooks_.is_connected();
    state_ = conn ? LinkState::online : LinkState::offline;
    state_said_ = state_;
    if (!conn) start_retry();
}

void LinkWatch::stop() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!configured_ && !watch_.joinable() && !retry_.joinable()) return;
        stop_ = true;
        idle_ = false;
        configured_ = false;
    }
    cv_.notify_all();
    if (watch_.joinable()) watch_.join();
    if (retry_.joinable()) retry_.join();
}

LinkState LinkWatch::state() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return state_;
}

bool LinkWatch::slow() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return link_slow_;
}

std::string LinkWatch::state_news() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!configured_ || state_ == state_said_) return {};
    state_said_ = state_;
    return link_state_name(state_);
}

std::string LinkWatch::last_stats() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return last_stats_;
}

void LinkWatch::set_state(LinkState st, const std::string& why) {
    std::function<void(LinkState, const std::string&)> cb;
    bool changed = false;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        changed = state_ != st;
        state_ = st;
        cb = hooks_.on_state;
    }
    if (changed && cb) cb(st, why);
}

void LinkWatch::lose(const std::string& why) {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!configured_) return;
        ++losses_;
        link_slow_ = false;
    }
    if (hooks_.drop) hooks_.drop();
    set_state(LinkState::offline, why);
    start_retry();
}

void LinkWatch::between_jobs() {
    const std::lock_guard<std::mutex> turn(turn_);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        idle_ = false;
    }
    tend();
}

void LinkWatch::idle(bool initial_probe) {
    const std::lock_guard<std::mutex> turn(turn_);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!configured_) return;
        idle_ = true;
        if (initial_probe) link_checked_ = {};
        if (!watch_.joinable()) watch_ = std::thread([this] { watch_loop(); });
    }
}

void LinkWatch::tend() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!configured_ || stop_) return;
    }
    const bool conn = hooks_.is_connected && hooks_.is_connected();
    if (conn) {
        if (hooks_.idle_closed && hooks_.idle_closed()) {
            lose("it closed the connection");
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (link_checked_ != std::chrono::steady_clock::time_point{} &&
            now - link_checked_ < std::chrono::seconds(timings_.probe_s))
            return;
        link_checked_ = now;
        if (hooks_.probe) {
            LinkSpeed s;
            std::string err;
            if (!hooks_.probe(false, s, err)) {
                lose(err);
                return;
            }
            bool was_slow = false;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                was_slow = link_slow_;
                link_slow_ = is_link_slow(s, false, was_slow, policy_);
            }
            set_state(link_slow_ ? LinkState::slow : LinkState::online, {});
        }
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!ready_) return;
        ready_ = false;
    }
    if (retry_.joinable()) retry_.join();
    std::string err;
    if (hooks_.accept_reconnected && !hooks_.accept_reconnected(err)) {
        lose(err.empty() ? "reconnect check failed" : err);
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(mu_);
        link_slow_ = false;
        link_checked_ = std::chrono::steady_clock::now();
    }
    if (hooks_.probe) {
        LinkSpeed s;
        std::string perr;
        if (!hooks_.probe(true, s, perr)) {
            lose(perr);
            return;
        }
        const std::lock_guard<std::mutex> lock(mu_);
        link_slow_ = is_link_slow(s, true, false, policy_);
    }
    set_state(slow() ? LinkState::slow : LinkState::online, {});
}

void LinkWatch::watch_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (cv_.wait_for(lock, std::chrono::milliseconds(timings_.idle_ms), [&] { return stop_; })) return;
        }
        const std::lock_guard<std::mutex> turn(turn_);
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (stop_ || !idle_) continue;
        }
        tend();
        const bool conn = hooks_.is_connected && hooks_.is_connected();
        if (conn && hooks_.fetch_stats) {
            const auto now = std::chrono::steady_clock::now();
            if (stats_checked_ == std::chrono::steady_clock::time_point{} ||
                now - stats_checked_ >= std::chrono::milliseconds(timings_.stats_ms)) {
                stats_checked_ = now;
                std::string json, err;
                if (!hooks_.fetch_stats(json, err)) {
                    lose(err);
                    continue;
                }
                for (char& c : json) {
                    if (c == '\n' || c == '\r') c = ' ';
                }
                std::function<void(const std::string&)> cb;
                {
                    const std::lock_guard<std::mutex> lock(mu_);
                    last_stats_ = json;
                    cb = hooks_.on_stats;
                }
                if (cb) cb(json);
            }
        }
    }
}

void LinkWatch::start_retry() {
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (stop_ || !hooks_.try_reconnect || retry_active_) return;
        ready_ = false;
    }
    if (retry_.joinable()) retry_.join();
    const std::lock_guard<std::mutex> lock(mu_);
    if (stop_ || retry_active_) return;
    retry_active_ = true;
    retry_ = std::thread([this] {
        retry_loop();
        const std::lock_guard<std::mutex> lk(mu_);
        retry_active_ = false;
    });
}

void LinkWatch::retry_loop() {
    int wait_ms = timings_.retry_first_ms;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (cv_.wait_for(lock, std::chrono::milliseconds(wait_ms), [&] { return stop_; })) return;
        }
        wait_ms = timings_.retry_next_ms;
        bool refused = false;
        std::string err;
        const bool ok = hooks_.try_reconnect && hooks_.try_reconnect(refused, err);
        const std::lock_guard<std::mutex> lock(mu_);
        if (stop_) return;
        if (ok) {
            ready_ = true;
            return;
        }
        if (refused) wait_ms = timings_.retry_refused_ms;
    }
}

}  // namespace strata::core::net

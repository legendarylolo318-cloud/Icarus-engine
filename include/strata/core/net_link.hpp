// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// What the LAN links (the expert link, net_experts.hpp; the image link, net_frame.hpp / net_image.hpp) share: link
// speed metrics, slow/Wi-Fi thresholds, the 50x slowest-reply timeout rule, and a 2 s idle watch + background
// reconnect between jobs.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace strata::core::net {

/// The host's measure of a link: a round trip's time and the bulk rate.
struct LinkSpeed {
    double rtt_ms = 0, mb_s = 0;
};

/// Link states reported in logs, /v1/status, and monitors.
enum class LinkState { offline, online, slow };

const char* link_state_name(LinkState s);

/// Thresholds shared across the LAN paths (matching net_experts.cpp).
struct LinkPolicy {
    double slow_rtt_ms = 1.5;
    double resume_rtt_ms = 1.0;
    double slow_mb_s = 40.0;
    double wifi_rtt_ms = 5.0;
};

bool is_link_slow(const LinkSpeed& s, bool has_bw, bool was_slow, const LinkPolicy& p = {});
bool is_link_wifi(const LinkSpeed& s, const LinkPolicy& p = {});

/// Adaptive reply timeout: 50x the slowest recent reply (decayed slowly by 0.9999 per reply), clamped to [min_ms,
/// max_ms], with a fixed `cold_ms` before `warmup_replies` replies have been timed (or XESTRATA_NET_TIMEOUT_MS if > 0).
class LinkTimeout {
public:
    explicit LinkTimeout(uint64_t warmup_replies = 100, int cold_ms = 10000, int min_ms = 3000, int max_ms = 30000)
        : warmup_replies_(warmup_replies), cold_ms_(cold_ms), min_ms_(min_ms), max_ms_(max_ms) {}

    void reset();
    void record(double elapsed_ms);
    int timeout_ms() const;

    uint64_t replies() const { return replies_; }
    double slowest_ms() const { return slowest_ms_; }

private:
    uint64_t warmup_replies_ = 100;
    int cold_ms_ = 10000;
    int min_ms_ = 3000;
    int max_ms_ = 30000;
    uint64_t replies_ = 0;
    double slowest_ms_ = 0.0;
};

struct LinkWatchHooks {
    std::function<bool()> is_connected;
    std::function<bool()> idle_closed;
    std::function<bool(bool measure_bw, LinkSpeed& speed, std::string& err)> probe;
    std::function<bool(std::string& json, std::string& err)> fetch_stats;
    std::function<bool(bool& refused, std::string& err)> try_reconnect;
    std::function<bool(std::string& err)> accept_reconnected;
    std::function<void()> drop;
    std::function<void(LinkState, const std::string& why)> on_state;
    std::function<void(const std::string& json)> on_stats;
};

struct LinkWatchTimings {
    int idle_ms = 2000;
    int probe_s = 30;
    int stats_ms = 2000;
    int retry_first_ms = 2000;
    int retry_next_ms = 5000;
    int retry_refused_ms = 30000;
};

/// Idle link watch (2 s poll when idle, 30 s link check, background reconnect between jobs).
/// All socket work while active or idle runs under `turn_` so the job thread and watcher never race on the connection.
class LinkWatch {
public:
    using Hooks = LinkWatchHooks;
    using Timings = LinkWatchTimings;

    LinkWatch() = default;
    ~LinkWatch();
    LinkWatch(const LinkWatch&) = delete;
    LinkWatch& operator=(const LinkWatch&) = delete;

    void start(Hooks hooks, LinkPolicy policy = {}, Timings timings = {});
    void stop();

    /// Called by the engine thread right before a job uses the link: leaves idle, takes in any finished reconnect, or
    /// notices an unexpected close.
    void between_jobs();
    /// Called by the engine thread when idle between jobs: starts the watcher thread if needed and enables 2 s polling.
    void idle(bool initial_probe = false);
    /// Drops the link immediately and kicks off background reconnection.
    void lose(const std::string& why);

    LinkState state() const;
    bool slow() const;
    std::string state_news();
    std::string last_stats() const;
    uint64_t losses() const { return losses_; }

private:
    void tend();
    void watch_loop();
    void start_retry();
    void retry_loop();
    void set_state(LinkState st, const std::string& why);

    Hooks hooks_;
    LinkPolicy policy_{};
    Timings timings_{};
    mutable std::mutex mu_;
    std::mutex turn_;
    std::condition_variable cv_;
    std::thread watch_;
    std::thread retry_;
    bool configured_ = false;
    bool stop_ = false;
    bool idle_ = false;
    bool ready_ = false;
    bool retry_active_ = false;
    bool link_slow_ = false;
    LinkState state_ = LinkState::offline;
    LinkState state_said_ = LinkState::offline;
    std::string last_stats_;
    uint64_t losses_ = 0;
    std::chrono::steady_clock::time_point link_checked_{};
    std::chrono::steady_clock::time_point stats_checked_{};
};

}  // namespace strata::core::net

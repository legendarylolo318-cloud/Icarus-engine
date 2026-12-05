// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Shared host-side helper session for icarus-image (NET_IMAGE_DESIGN.md §1, §5, §6, §7): owns ImageClient, TLS
// pairing, link speed probe, adaptive timeout, LinkWatch 2 s idle monitoring, and background reconnect between jobs.

#include "strata/core/net_link.hpp"
#include "strata/core/net_tls.hpp"
#include "strata/image/net_image.hpp"
#include "strata/image/net_image_plan.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::image {

/// Host-side options (`--net-image-helper`, `--net-image-mode`, `--net-image-split`, `--net-image-wire`,
/// `--net-image-zstd`).
struct NetImageOptions {
    std::string helper;                          ///< HOST[:PORT]; empty: off
    net::SplitMode mode = net::SplitMode::auto_mode;
    int64_t split = 0;                           ///< K >= 1 for forced pipeline cut (0: auto)
    core::net::Wire wire = core::net::Wire::F16;
    bool zstd = false;
};

/// Parses HOST[:PORT] (supporting [IPv6]:PORT). Default port is net::kDefaultPort (5557).
bool parse_net_image_helper(const std::string& s, std::string& host, uint16_t& port);

/// Shared connection + 2 s idle watch + reconnect controller used by all remote image modes.
class NetImageLink {
public:
    NetImageLink() = default;
    ~NetImageLink();
    NetImageLink(const NetImageLink&) = delete;
    NetImageLink& operator=(const NetImageLink&) = delete;

    /// Connects (if helper is reachable; returns false with `err` on invalid options or hard error; if `offline_ok`
    /// is true and helper is unreachable at start, starts LinkWatch offline and returns true so caller falls back
    /// locally while watching in the background).
    bool open(const NetImageOptions& o, std::string& err,
              const std::function<void(const std::string&)>& log = {}, bool offline_ok = true);
    void stop();

    void between_jobs();
    void idle(const std::function<void(const std::string& line)>& stdout_emit = {});

    /// Reload hook invoked automatically when the helper reconnects between jobs (optional).
    void set_reload(std::function<bool(net::ImageClient&, std::string& err)> fn);

    bool load(const net::LoadSpec& spec, const net::ShardSource& source, net::Loaded& out, std::string& err,
              const std::function<void(uint64_t, uint32_t, uint32_t)>& progress = {});
    bool run(uint32_t stage, const std::vector<uint8_t>& meta, const float* in, int64_t n_in, float* out, int64_t n_out,
             core::net::Wire wire, bool zstd, std::string& err, net::RunStats* stats = nullptr);
    bool release(std::string& err);
    void lose(const std::string& why);

    bool configured() const { return !o_.helper.empty(); }
    bool connected() const;
    bool slow() const;
    std::string state_name() const;
    std::string state_news();
    std::string stats_json() const;
    const NetImageOptions& options() const { return o_; }
    const net::HelperInfo& info() const { return info_; }
    core::net::LinkSpeed link_speed() const { return link_speed_; }
    const std::string& host() const { return host_; }
    uint16_t port() const { return port_; }
    std::string address() const { return host_ + ":" + std::to_string(port_); }

private:
    bool try_connect_raw(net::ImageClient& c, bool& refused, std::string& err);

    NetImageOptions o_;
    std::string host_;
    uint16_t port_ = net::kDefaultPort;
    std::shared_ptr<core::net::Tls> tls_;
    std::function<void(const std::string&)> log_;
    std::function<void(const std::string&)> stdout_emit_;   // idle()'s; the watch's thread calls a copy
    mutable std::mutex emit_mu_;
    std::function<void(const std::string&)> emitter() const;

    mutable std::mutex io_mu_;
    net::ImageClient client_;
    net::ImageClient staged_;
    net::HelperInfo info_{};
    core::net::LinkSpeed link_speed_{};
    std::function<bool(net::ImageClient&, std::string& err)> reload_;
    core::net::LinkWatch watch_;
    bool started_ = false;
};

/// Human-readable MiB / GB formatting helper.
std::string format_gb(uint64_t bytes);

}  // namespace strata::image

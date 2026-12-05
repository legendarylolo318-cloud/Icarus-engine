// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Both ends of a LAN link's connection, for any protocol on net_frame.hpp's frames: the helper's listener (paired
// hosts only, through Tls, or plain with an address list) and the host's connect.  The pairing is the machine's
// (net_tls.hpp): a helper that listens for several protocols on several ports takes the same hosts on each.
//
// The listener runs the handshakes beside each other and beside the host being served (at most 16 at once, 4 from one
// address, 5 s each; what is over that is closed at once), so a machine that is not paired neither gets in nor keeps
// a paired host out; and it serves the paired hosts one at a time.
#include "strata/core/net_tls.hpp"
#include "strata/platform/tcp.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core::net {

class Listener {
public:
    /// `what`: the service's name in its log lines ("image helper").
    explicit Listener(std::string what) : what_(std::move(what)) {}
    bool listen(const std::string& bind_addr, uint16_t port, std::string& err);
    uint16_t port() const { return port_; }
    /// TLS and paired hosts only (null: plain).
    void set_tls(std::shared_ptr<Tls> tls) { tls_ = std::move(tls); }
    /// The IPv4 addresses that may connect (as TcpSocket::peer() writes them, without the port); empty: any.
    void set_allow(std::vector<std::string> allow) { allow_ = std::move(allow); }
    /// Accepts until `stop` is set (checked every 100 ms), and calls `serve` with each host's connection in turn, its
    /// handshake done; the connection is closed after it returns.
    void serve(const std::atomic<bool>& stop, const std::function<void(platform::TcpSocket&)>& serve);

private:
    bool allowed(const platform::TcpSocket& s, std::string& addr) const;
    std::string what_;
    platform::TcpSocket listener_;
    uint16_t port_ = 0;
    std::shared_ptr<Tls> tls_;
    std::vector<std::string> allow_;
};

/// The host's side: connects to `host`:`port` within `timeout_ms` and, with `tls`, runs its handshake (a paired helper
/// only).  `refused`: something answered that is not a paired helper, or does not take this host.  The socket then
/// has `timeout_ms` as its send and receive limit and TCP keepalive.
bool connect_to(const std::string& host, uint16_t port, Tls* tls, platform::TcpSocket& out, int timeout_ms,
                std::string& err, bool& refused);

}  // namespace strata::core::net

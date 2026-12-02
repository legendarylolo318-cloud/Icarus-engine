// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// A blocking TCP socket for the engine's LAN links (src/core/net_experts.cpp): IPv4 or IPv6 by name, TCP_NODELAY,
// send and receive of whole buffers.  POSIX sockets, or Winsock on Windows (started once, on first use).

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::platform {

class TcpSocket {
public:
    TcpSocket() = default;
    ~TcpSocket() { close(); }
    TcpSocket(TcpSocket&& o) noexcept : fd_(o.fd_), timeout_ms_(o.timeout_ms_) { o.fd_ = -1; }
    TcpSocket& operator=(TcpSocket&& o) noexcept {
        if (this != &o) { close(); fd_ = o.fd_; timeout_ms_ = o.timeout_ms_; o.fd_ = -1; }
        return *this;
    }
    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;

    bool valid() const { return fd_ >= 0; }
    void close();
    /// Ends both directions, so a thread blocked in recv_all() returns (the socket stays open until close()).
    void shutdown_both();
    /// Sends all `n` bytes.  False with `err` on a failure.
    bool send_all(const void* data, size_t n, std::string& err);
    /// Receives exactly `n` bytes.  False with `err` on a failure or when the peer closed ("connection closed").
    bool recv_all(void* data, size_t n, std::string& err);
    bool set_nodelay(std::string& err);
    /// The time limit of each send_all() and recv_all() that follows, the whole buffer in it (-1: none, the default).  Past
    /// it they return false with "timed out" in `err`; the stream is then out of step and only close() is left.
    void set_timeout(int timeout_ms) { timeout_ms_ = timeout_ms; }
    /// The system probes a silent peer after `idle_s` (then every 5 s, 4 times) and ends the connection of one that is
    /// gone without a word (power off, cable out).  A peer that is only idle stays connected.
    void set_keepalive(int idle_s);
    /// Whether a read would not block (data or a close waiting) within `timeout_ms` (-1: wait).
    bool wait_readable(int timeout_ms);
    /// "address:port" of the peer, "" when unknown.
    std::string peer() const;

private:
    friend bool tcp_listen(const std::string&, uint16_t, TcpSocket&, uint16_t&, std::string&);
    friend bool tcp_accept(TcpSocket&, TcpSocket&, std::string&);
    friend bool tcp_connect(const std::string&, uint16_t, TcpSocket&, std::string&, int);
    bool wait_for(bool writable, long long deadline_ms);
    intptr_t fd_ = -1;
    int timeout_ms_ = -1;
};

/// Listens on `bind_addr` ("" or "0.0.0.0": every IPv4 interface) and `port` (0: any free one; the one taken goes into
/// `bound_port`).
bool tcp_listen(const std::string& bind_addr, uint16_t port, TcpSocket& out, uint16_t& bound_port, std::string& err);
/// Accepts one connection (blocks; use wait_readable() on the listener first to poll).  TCP_NODELAY is set on it.
bool tcp_accept(TcpSocket& listener, TcpSocket& out, std::string& err);
/// Connects to `host` (a name or an address) and `port` within `timeout_ms`.  TCP_NODELAY is set on it.
bool tcp_connect(const std::string& host, uint16_t port, TcpSocket& out, std::string& err, int timeout_ms = 5000);

}  // namespace strata::platform

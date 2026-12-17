// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/platform/tcp.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace strata::platform {

namespace {

#if defined(_WIN32)
using RawSocket = SOCKET;
constexpr RawSocket kBad = INVALID_SOCKET;
int last_error() { return WSAGetLastError(); }
std::string error_text(int code) { return "winsock error " + std::to_string(code); }
void ensure_started() {
    static const bool started = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    (void) started;
}
void close_raw(RawSocket s) { closesocket(s); }
#else
using RawSocket = int;
constexpr RawSocket kBad = -1;
int last_error() { return errno; }
std::string error_text(int code) { return std::strerror(code); }
void ensure_started() {}
void close_raw(RawSocket s) { ::close(s); }
#endif

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;   // a closed peer is an error return, not SIGPIPE
#else
constexpr int kSendFlags = 0;
#endif

intptr_t to_fd(RawSocket s) { return s == kBad ? -1 : (intptr_t) s; }
RawSocket to_raw(intptr_t fd) { return fd < 0 ? kBad : (RawSocket) fd; }

bool set_nodelay_raw(RawSocket s) {
    int one = 1;
    const bool ok = setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof one) == 0;
#if defined(__linux__) && defined(SO_BUSY_POLL)
    int poll_us = 100;
    (void) setsockopt(s, SOL_SOCKET, SO_BUSY_POLL, (const char*) &poll_us, sizeof poll_us);
#endif
    return ok;
}

inline void arm_quickack_raw(RawSocket s) {
#if defined(__linux__) && defined(TCP_QUICKACK)
    int one = 1;
    (void) setsockopt(s, IPPROTO_TCP, TCP_QUICKACK, (const char*) &one, sizeof one);
#else
    (void) s;
#endif
}

}  // namespace

void TcpSocket::close() {
    layer_.reset();
    if (fd_ >= 0) close_raw(to_raw(fd_));
    fd_ = -1;
}

void TcpSocket::shutdown_both() {
    if (fd_ < 0) return;
#if defined(_WIN32)
    ::shutdown(to_raw(fd_), SD_BOTH);
#else
    ::shutdown(to_raw(fd_), SHUT_RDWR);
#endif
}

void TcpSocket::set_keepalive(int idle_s) {
    if (fd_ < 0) return;
    const RawSocket s = to_raw(fd_);
    int on = 1, every = 5, count = 4;
    setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, (const char*) &on, sizeof on);
#if defined(TCP_KEEPIDLE)
    setsockopt(s, IPPROTO_TCP, TCP_KEEPIDLE, (const char*) &idle_s, sizeof idle_s);
#endif
#if defined(TCP_KEEPINTVL)
    setsockopt(s, IPPROTO_TCP, TCP_KEEPINTVL, (const char*) &every, sizeof every);
#endif
#if defined(TCP_KEEPCNT)
    setsockopt(s, IPPROTO_TCP, TCP_KEEPCNT, (const char*) &count, sizeof count);
#endif
    (void) idle_s;
    (void) every;
    (void) count;
}

namespace {
long long now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

/// Waits until the socket can be read (or written) or `deadline_ms` (now_ms()'s clock) passes: false then.
bool TcpSocket::wait_for(bool writable, long long deadline_ms) {
    if (!writable && spin_us_ > 0) {   // set_spin_us: polls that do not block first
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
        do {
#if defined(_WIN32)
            WSAPOLLFD f{to_raw(fd_), POLLRDNORM, 0};
            const int r = WSAPoll(&f, 1, 0);
#else
            pollfd f{to_raw(fd_), POLLIN, 0};
            const int r = poll(&f, 1, 0);
            if (r < 0 && errno == EINTR) continue;
#endif
            if (r != 0) return true;
        } while (std::chrono::steady_clock::now() < until);
    }
    for (;;) {
        const long long left = deadline_ms - now_ms();
        if (left <= 0) return false;
        const int ms = (int) std::min<long long>(left, 1 << 30);
#if defined(_WIN32)
        WSAPOLLFD f{to_raw(fd_), (SHORT) (writable ? POLLWRNORM : POLLRDNORM), 0};
        const int r = WSAPoll(&f, 1, ms);
#else
        pollfd f{to_raw(fd_), (short) (writable ? POLLOUT : POLLIN), 0};
        const int r = poll(&f, 1, ms);
        if (r < 0 && errno == EINTR) continue;
#endif
        return r != 0;   // ready, or an error the send or receive that follows reports
    }
}

long long TcpSocket::try_send(intptr_t fd, const void* data, size_t n) {
    const int r = (int) ::send(to_raw(fd), (const char*) data, n > (1u << 30) ? (1u << 30) : (int) n, kSendFlags);
    if (r >= 0) return r;
#if defined(_WIN32)
    return last_error() == WSAEWOULDBLOCK ? -1 : -2;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? -1 : -2;
#endif
}

long long TcpSocket::try_recv(intptr_t fd, void* data, size_t n) {
    const int r = (int) ::recv(to_raw(fd), (char*) data, n > (1u << 30) ? (1u << 30) : (int) n, 0);
    if (r >= 0) return r;
#if defined(_WIN32)
    return last_error() == WSAEWOULDBLOCK ? -1 : -2;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? -1 : -2;
#endif
}

bool TcpSocket::attach(std::unique_ptr<SocketLayer> layer, int timeout_ms, std::string& err) {
    const RawSocket s = to_raw(fd_);
#if defined(_WIN32)
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
#else
    fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK);
#endif
    layer_ = std::move(layer);
    const long long deadline = now_ms() + timeout_ms;
    for (;;) {
        const SocketLayer::Io io = layer_->handshake(err);
        if (io == SocketLayer::Io::ok) return true;
        if (io == SocketLayer::Io::closed) { err = "connection closed"; return false; }
        if (io == SocketLayer::Io::error) return false;
        if (!wait_for(io == SocketLayer::Io::want_write, deadline)) { err = "timed out"; return false; }
    }
}

bool TcpSocket::send_all(const void* data, size_t n, std::string& err) {
    const char* p = (const char*) data;
    const long long deadline = timeout_ms_ < 0 ? 0 : now_ms() + timeout_ms_;
    while (layer_ != nullptr && n > 0) {
        size_t done = 0;
        const SocketLayer::Io io = layer_->write(p, n, done, err);
        if (io == SocketLayer::Io::ok) { p += done; n -= done; continue; }
        if (io == SocketLayer::Io::closed) { err = "connection closed"; return false; }
        if (io == SocketLayer::Io::error) return false;
        if (!wait_for(io == SocketLayer::Io::want_write, timeout_ms_ < 0 ? now_ms() + (1 << 30) : deadline)) {
            err = "send: timed out";
            return false;
        }
    }
    while (n > 0) {
        // a blocking send of more than the buffer's room would wait without a limit: the room first, then what fits in it
        if (timeout_ms_ >= 0 && !wait_for(true, deadline)) { err = "send: timed out"; return false; }
#if defined(_WIN32)
        const size_t most = timeout_ms_ >= 0 ? (size_t) 4096 : (size_t) 1 << 30;   // no MSG_DONTWAIT here: a little at a time
        const int r = ::send(to_raw(fd_), p, (int) (n > most ? most : n), kSendFlags);
#else
#  ifdef MSG_DONTWAIT
        const ssize_t r = ::send(to_raw(fd_), p, n, kSendFlags | (timeout_ms_ >= 0 ? MSG_DONTWAIT : 0));
#  else
        const ssize_t r = ::send(to_raw(fd_), p, timeout_ms_ >= 0 && n > 4096 ? 4096 : n, kSendFlags);
#  endif
#endif
        if (r < 0) {
#if !defined(_WIN32)
            if (errno == EINTR || (timeout_ms_ >= 0 && (errno == EAGAIN || errno == EWOULDBLOCK))) continue;
#endif
            err = "send: " + error_text(last_error());
            return false;
        }
        p += r;
        n -= (size_t) r;
    }
    return true;
}

bool TcpSocket::recv_all(void* data, size_t n, std::string& err) {
    char* p = (char*) data;
    const long long deadline = timeout_ms_ < 0 ? 0 : now_ms() + timeout_ms_;
    while (layer_ != nullptr && n > 0) {
        size_t done = 0;
        const SocketLayer::Io io = layer_->read(p, n, done, err);
        if (io == SocketLayer::Io::ok) { arm_quickack_raw(to_raw(fd_)); p += done; n -= done; continue; }
        if (io == SocketLayer::Io::closed) { err = "connection closed"; return false; }
        if (io == SocketLayer::Io::error) return false;
        if (!wait_for(io == SocketLayer::Io::want_write, timeout_ms_ < 0 ? now_ms() + (1 << 30) : deadline)) {
            err = "recv: timed out";
            return false;
        }
    }
    while (n > 0) {
        if (timeout_ms_ >= 0 && !wait_for(false, deadline)) { err = "recv: timed out"; return false; }
#if defined(_WIN32)
        const int r = ::recv(to_raw(fd_), p, (int) (n > (1u << 30) ? (1u << 30) : n), 0);
#else
        const ssize_t r = ::recv(to_raw(fd_), p, n, 0);
#endif
        if (r == 0) { err = "connection closed"; return false; }
        if (r < 0) {
#if !defined(_WIN32)
            if (errno == EINTR) continue;
#endif
            err = "recv: " + error_text(last_error());
            return false;
        }
        arm_quickack_raw(to_raw(fd_));
        p += r;
        n -= (size_t) r;
    }
    return true;
}

bool TcpSocket::set_nodelay(std::string& err) {
    if (set_nodelay_raw(to_raw(fd_))) return true;
    err = "TCP_NODELAY: " + error_text(last_error());
    return false;
}

bool TcpSocket::wait_readable(int timeout_ms) {
    if (fd_ < 0) return false;
    if (layer_ != nullptr && layer_->buffered()) return true;
#if defined(_WIN32)
    WSAPOLLFD f{to_raw(fd_), POLLRDNORM, 0};
    return WSAPoll(&f, 1, timeout_ms) > 0;
#else
    pollfd f{to_raw(fd_), POLLIN, 0};
    return poll(&f, 1, timeout_ms) > 0;
#endif
}

std::string TcpSocket::peer() const {
    if (fd_ < 0) return "";
    sockaddr_storage ss{};
    socklen_t len = sizeof ss;
    if (getpeername(to_raw(fd_), (sockaddr*) &ss, &len) != 0) return "";
    char host[128] = "";
    char serv[16] = "";
    if (getnameinfo((sockaddr*) &ss, len, host, sizeof host, serv, sizeof serv, NI_NUMERICHOST | NI_NUMERICSERV) != 0)
        return "";
    return std::string(host) + ":" + serv;
}

bool tcp_listen(const std::string& bind_addr, uint16_t port, TcpSocket& out, uint16_t& bound_port, std::string& err) {
    ensure_started();
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    const char* node = bind_addr.empty() ? nullptr : bind_addr.c_str();
    if (const int rc = getaddrinfo(node, service.c_str(), &hints, &res); rc != 0 || res == nullptr) {
        err = "getaddrinfo(" + bind_addr + "): " + std::string(gai_strerror(rc));
        return false;
    }
    const RawSocket s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == kBad) { err = "socket: " + error_text(last_error()); freeaddrinfo(res); return false; }
    int one = 1;
#if defined(_WIN32)
    (void) one;   // Winsock's SO_REUSEADDR lets a second process take a bound port: not set
#else
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*) &one, sizeof one);
#endif
    if (bind(s, res->ai_addr, (int) res->ai_addrlen) != 0 || listen(s, 4) != 0) {
        err = "bind/listen " + bind_addr + ":" + service + ": " + error_text(last_error());
        close_raw(s);
        freeaddrinfo(res);
        return false;
    }
    freeaddrinfo(res);
    sockaddr_storage ss{};
    socklen_t len = sizeof ss;
    bound_port = port;
    if (getsockname(s, (sockaddr*) &ss, &len) == 0 && ss.ss_family == AF_INET)
        bound_port = ntohs(((sockaddr_in*) &ss)->sin_port);
    out.close();
    out.fd_ = to_fd(s);
    return true;
}

bool tcp_accept(TcpSocket& listener, TcpSocket& out, std::string& err) {
    const RawSocket s = accept(to_raw(listener.fd_), nullptr, nullptr);
    if (s == kBad) { err = "accept: " + error_text(last_error()); return false; }
    set_nodelay_raw(s);
    out.close();
    out.fd_ = to_fd(s);
    return true;
}

bool tcp_connect(const std::string& host, uint16_t port, TcpSocket& out, std::string& err, int timeout_ms) {
    ensure_started();
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    if (const int rc = getaddrinfo(host.c_str(), service.c_str(), &hints, &res); rc != 0 || res == nullptr) {
        err = "getaddrinfo(" + host + "): " + std::string(gai_strerror(rc));
        return false;
    }
    std::string last = "no address";
    for (addrinfo* a = res; a != nullptr; a = a->ai_next) {
        const RawSocket s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == kBad) { last = "socket: " + error_text(last_error()); continue; }
        // a connect with a time limit: non-blocking connect, wait for it, back to blocking
#if defined(_WIN32)
        u_long nb = 1;
        ioctlsocket(s, FIONBIO, &nb);
#else
        const int fl = fcntl(s, F_GETFL, 0);
        fcntl(s, F_SETFL, fl | O_NONBLOCK);
#endif
        int rc = connect(s, a->ai_addr, (int) a->ai_addrlen);
        bool ok = rc == 0;
        if (!ok) {
            const int e = last_error();
#if defined(_WIN32)
            const bool pending = e == WSAEWOULDBLOCK;
#else
            const bool pending = e == EINPROGRESS;
#endif
            if (pending) {
#if defined(_WIN32)
                WSAPOLLFD f{s, POLLWRNORM, 0};
                const int pr = WSAPoll(&f, 1, timeout_ms);
#else
                pollfd f{s, POLLOUT, 0};
                const int pr = poll(&f, 1, timeout_ms);
#endif
                if (pr > 0) {
                    int soerr = 0;
                    socklen_t sl = sizeof soerr;
                    getsockopt(s, SOL_SOCKET, SO_ERROR, (char*) &soerr, &sl);
                    ok = soerr == 0;
                    if (!ok) last = "connect: " + error_text(soerr);
                } else {
                    last = pr == 0 ? "connect: timed out" : "connect: " + error_text(last_error());
                }
            } else {
                last = "connect: " + error_text(e);
            }
        }
        if (!ok) { close_raw(s); continue; }
#if defined(_WIN32)
        nb = 0;
        ioctlsocket(s, FIONBIO, &nb);
#else
        fcntl(s, F_SETFL, fl);
#endif
        set_nodelay_raw(s);
        out.close();
        out.fd_ = to_fd(s);
        freeaddrinfo(res);
        return true;
    }
    freeaddrinfo(res);
    err = host + ":" + service + ": " + last;
    return false;
}

}  // namespace strata::platform

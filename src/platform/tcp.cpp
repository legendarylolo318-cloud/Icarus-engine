// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/platform/tcp.hpp"

#include <cerrno>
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
    return setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof one) == 0;
}

}  // namespace

void TcpSocket::close() {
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

bool TcpSocket::send_all(const void* data, size_t n, std::string& err) {
    const char* p = (const char*) data;
    while (n > 0) {
#if defined(_WIN32)
        const int r = ::send(to_raw(fd_), p, (int) (n > (1u << 30) ? (1u << 30) : n), kSendFlags);
#else
        const ssize_t r = ::send(to_raw(fd_), p, n, kSendFlags);
#endif
        if (r < 0) {
#if !defined(_WIN32)
            if (errno == EINTR) continue;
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
    while (n > 0) {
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

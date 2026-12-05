// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Both ends of a LAN link's connection: see include/strata/core/net_listener.hpp.  The listener's handshake rule is the
// expert worker's (net_experts.cpp's Worker::serve_tls).
#include "strata/core/net_listener.hpp"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>

namespace strata::core::net {

bool Listener::listen(const std::string& bind_addr, uint16_t port, std::string& err) {
    return platform::tcp_listen(bind_addr, port, listener_, port_, err);
}

bool Listener::allowed(const platform::TcpSocket& s, std::string& addr) const {
    const std::string who = s.peer();
    addr = who.substr(0, who.rfind(':'));
    if (allow_.empty() || std::find(allow_.begin(), allow_.end(), addr) != allow_.end()) return true;
    std::fprintf(stderr, "icarus: %s: %s is not allowed (--allow)\n", what_.c_str(), addr.c_str());
    return false;
}

void Listener::serve(const std::atomic<bool>& stop, const std::function<void(platform::TcpSocket&)>& serve) {
    const auto one = [&](platform::TcpSocket& s) {
        s.set_keepalive(20);    // a host that lost its power or its cable gives the helper back within a minute
        s.set_timeout(30000);   // a message once begun, and each send; an idle host is waited for without a limit
        serve(s);
        s.close();
    };
    if (tls_ == nullptr) {
        while (!stop.load()) {
            if (!listener_.wait_readable(100)) continue;
            platform::TcpSocket s;
            std::string err, addr;
            if (platform::tcp_accept(listener_, s, err) && allowed(s, addr)) one(s);
        }
        return;
    }
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, int> per;
    int running = 0;
    std::deque<platform::TcpSocket> ready;   // paired hosts waiting for their turn
    std::thread door([&] {
        while (!stop.load()) {
            if (!listener_.wait_readable(100)) continue;
            auto s = std::make_shared<platform::TcpSocket>();
            std::string err, addr;
            if (!platform::tcp_accept(listener_, *s, err) || !allowed(*s, addr)) continue;
            {
                const std::lock_guard<std::mutex> lock(mu);
                if (running >= 16 || per[addr] >= 4) continue;
                ++running;
                ++per[addr];
            }
            const auto shake = [&, s, addr] {
                std::string why;
                const Tls::Peer p = tls_->accept(*s, 5000, why);
                if (p == Tls::Peer::paired)
                    std::fprintf(stderr, "icarus: %s: paired with the host %s (%s)\n", what_.c_str(), why.c_str(), addr.c_str());
                if (p == Tls::Peer::failed)
                    std::fprintf(stderr, "icarus: %s: %s turned away: %s\n", what_.c_str(), addr.c_str(), why.c_str());
                const std::lock_guard<std::mutex> lock(mu);
                if (p == Tls::Peer::host && ready.size() < 4) ready.push_back(std::move(*s));
                --running;
                if (--per[addr] == 0) per.erase(addr);
                cv.notify_all();
            };
            try {
                std::thread(shake).detach();   // counted in `running`, which the end of this function waits for
            } catch (const std::system_error&) {
                const std::lock_guard<std::mutex> lock(mu);
                --running;
                if (--per[addr] == 0) per.erase(addr);
            }
        }
    });
    while (!stop.load()) {
        platform::TcpSocket s;
        {
            std::unique_lock<std::mutex> lock(mu);
            if (!cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return !ready.empty(); })) continue;
            s = std::move(ready.front());
            ready.pop_front();
        }
        one(s);
    }
    door.join();
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return running == 0; });
}

bool connect_to(const std::string& host, uint16_t port, Tls* tls, platform::TcpSocket& out, int timeout_ms,
                std::string& err, bool& refused) {
    refused = false;
    out.close();
    if (!platform::tcp_connect(host, port, out, err, timeout_ms)) return false;
    if (tls != nullptr && !tls->connect(out, timeout_ms, err, refused)) { out.close(); return false; }
    out.set_timeout(timeout_ms);
    out.set_keepalive(20);
    return true;
}

}  // namespace strata::core::net

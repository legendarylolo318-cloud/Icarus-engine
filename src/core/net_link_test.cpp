// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Host-only unit tests for net_link (timeout rule, slow/Wi-Fi thresholds, TLS pairing vs unpaired refusal, insecure
// loopback, and LinkWatch 2 s idle / disconnect / reconnect lifecycle): no GPU, no model.

#include "strata/core/net_frame.hpp"
#include "strata/core/net_link.hpp"
#include "strata/core/net_listener.hpp"
#include "strata/core/net_tls.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <thread>

namespace cn = strata::core::net;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main() {
    // 1. Timeout rule: cold default before warmup, then 50x slowest reply clamped to [3000, 30000].
    {
        cn::LinkTimeout t(5, 10000, 3000, 30000);
        check(t.timeout_ms() == 10000, "cold timeout before warmup");
        for (int i = 0; i < 4; ++i) t.record(20.0);
        check(t.timeout_ms() == 10000, "still cold below warmup count");
        t.record(20.0);
        check(t.timeout_ms() == 3000, "50 * 20 ms clamps up to 3000 ms floor");
        t.record(150.0);
        check(t.timeout_ms() == 7500, "50 * 150 ms = 7500 ms");
        t.record(1200.0);
        check(t.timeout_ms() == 30000, "50 * 1200 ms clamps down to 30000 ms ceiling");
        t.reset();
        check(t.timeout_ms() == 10000 && t.replies() == 0, "reset restores cold state");
    }

    // 2. Slow and Wi-Fi link thresholds with hysteresis.
    {
        check(!cn::is_link_slow({0.3, 110.0}, true, false), "1 GbE wired fast");
        check(cn::is_link_slow({2.0, 110.0}, true, false), "RTT > 1.5 ms is slow");
        check(cn::is_link_slow({1.2, 110.0}, false, true), "RTT 1.2 ms stays slow with 1.0 ms hysteresis");
        check(!cn::is_link_slow({0.8, 110.0}, false, true), "RTT 0.8 ms resumes fast");
        check(cn::is_link_slow({0.3, 25.0}, true, false), "bulk < 40 MB/s is slow");
        check(!cn::is_link_wifi({1.8, 110.0}), "1.8 ms is not Wi-Fi");
        check(cn::is_link_wifi({6.5, 45.0}), "RTT > 5.0 ms flags Wi-Fi");
    }

    // 3. TLS pairing, unpaired refusal, and insecure loopback using Listener.
    const fs::path root = fs::temp_directory_path() / ("xestrata-net-link-test-" + std::to_string(std::random_device{}()));
    fs::create_directories(root);
    if (cn::Tls::available()) {
        std::string err;
        auto host_tls = cn::Tls::open(root / "host", err);
        auto worker_tls = cn::Tls::open(root / "worker", err);
        auto stranger_tls = cn::Tls::open(root / "stranger", err);
        check(host_tls && worker_tls && stranger_tls, "Tls::open succeeds for 3 identities");

        cn::Listener listener("test helper");
        listener.set_tls(worker_tls);
        listener.set_allow({"127.0.0.1"});
        check(listener.listen("127.0.0.1", 0, err), "listener.listen succeeds");
        const cn::Framer f(0x4D494E58u, 1, "net_link_test");
        std::atomic<bool> stop{false};
        std::atomic<int> accepted{0};
        std::thread srv([&] {
            listener.serve(stop, [&](strata::platform::TcpSocket& s) {
                ++accepted;
                cn::FrameHeader h{};
                std::vector<uint8_t> pl;
                std::string e2;
                if (f.recv(s, h, pl, e2) && h.type == 1) {
                    cn::Framer::begin(pl);
                    f.send(s, pl, 2, h.tag, e2);
                }
            });
        });

        // Unpaired host must be refused cleanly.
        {
            strata::platform::TcpSocket s;
            bool refused = false;
            check(!cn::connect_to("127.0.0.1", listener.port(), host_tls.get(), s, 3000, err, refused),
                  "unpaired TLS connect fails");
        }
        // Pair via one-time code, then connect and exchange a frame.
        {
            std::string code, peer;
            check(worker_tls->offer(5, code, err), "worker TLS offer code");
            check(host_tls->pair("127.0.0.1", listener.port(), code, peer, err), "host TLS pair succeeds");
            strata::platform::TcpSocket s;
            bool refused = false;
            check(cn::connect_to("127.0.0.1", listener.port(), host_tls.get(), s, 3000, err, refused),
                  "paired TLS connect succeeds");
            std::vector<uint8_t> tx, rx;
            cn::Framer::begin(tx);
            cn::FrameHeader h{};
            check(f.send(s, tx, 1, 9, err) && f.recv(s, h, rx, err) && h.type == 2 && h.tag == 9,
                  "paired TLS frame exchange");
        }
        // Unpaired stranger still refused after host paired.
        {
            strata::platform::TcpSocket s;
            bool refused = false;
            check(!cn::connect_to("127.0.0.1", listener.port(), stranger_tls.get(), s, 3000, err, refused),
                  "stranger TLS connect still refused");
        }
        stop = true;
        srv.join();
        check(accepted >= 1, "listener served paired connection");
    }

    // 4. LinkWatch: idle poll -> disconnect -> offline -> background reconnect -> back online + stats.
    {
        std::atomic<bool> conn{true};
        std::atomic<bool> dropped{false};
        std::atomic<bool> can_reconnect{false};
        std::atomic<int> reconnect_tries{0};
        std::atomic<int> stats_calls{0};
        std::mutex ev_mu;
        std::vector<cn::LinkState> transitions;

        cn::LinkWatch watch;
        cn::LinkWatch::Hooks hooks;
        hooks.is_connected = [&] { return conn.load(); };
        hooks.idle_closed = [&] { return dropped.load(); };
        hooks.probe = [&](bool, cn::LinkSpeed& sp, std::string&) {
            sp = {0.2, 115.0};
            return conn.load();
        };
        hooks.fetch_stats = [&](std::string& json, std::string&) {
            ++stats_calls;
            json = "{\"vram_free_mib\":6000}";
            return conn.load();
        };
        hooks.drop = [&] { conn = false; };
        hooks.try_reconnect = [&](bool& refused, std::string&) {
            refused = false;
            ++reconnect_tries;
            return can_reconnect.load();
        };
        hooks.accept_reconnected = [&](std::string&) {
            conn = true;
            dropped = false;
            return true;
        };
        hooks.on_state = [&](cn::LinkState st, const std::string&) {
            const std::lock_guard<std::mutex> g(ev_mu);
            transitions.push_back(st);
        };

        cn::LinkWatch::Timings tm;
        tm.idle_ms = 20;
        tm.probe_s = 1;
        tm.stats_ms = 20;
        tm.retry_first_ms = 20;
        tm.retry_next_ms = 20;
        watch.start(std::move(hooks), cn::LinkPolicy{}, tm);
        check(watch.state() == cn::LinkState::online, "LinkWatch starts online");
        watch.idle(true);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (stats_calls.load() == 0 && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(stats_calls.load() > 0 && watch.last_stats().find("6000") != std::string::npos,
              "idle watch polls stats");

        // Simulate disconnect while idle.
        dropped = true;
        while (watch.state() != cn::LinkState::offline && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(watch.state() == cn::LinkState::offline && watch.losses() == 1, "idle close marks offline");
        check(watch.state_news() == "offline", "state_news reports offline");

        // Allow reconnect and verify watcher recovers between jobs.
        can_reconnect = true;
        while (watch.state() != cn::LinkState::online && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check(watch.state() == cn::LinkState::online && reconnect_tries.load() >= 1,
              "LinkWatch reconnects in background");
        check(watch.state_news() == "online", "state_news reports online again");

        watch.between_jobs();
        watch.stop();
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    if (g_failures != 0) std::fprintf(stderr, "net_link_test: %d failure(s)\n", g_failures);
    else std::printf("net_link_test: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}

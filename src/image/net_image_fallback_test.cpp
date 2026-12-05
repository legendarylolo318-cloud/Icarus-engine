// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// net_image_fallback_test: what the image engine does when its helper goes away during a job.
//
//  - try_remote_cfg: guidance's second context comes from the helper while it answers; the step it fails in runs the
//    context here, and so does every later step of the job (the helper is not asked again until the next one).
//  - try_remote_vae_decode: a decode the helper fails is left to this PC, and the next one too.
//  - NetImageLink over a loopback helper: a Run the helper drops fails at once and marks the link offline; the watch
//    reconnects in the background once the helper is back, and the next job takes the link again.
// The first two need a GPU (the latents are device memory): without one they are skipped.

#include "strata/core/gpu.hpp"
#include "strata/core/net_listener.hpp"
#include "strata/image/net_image.hpp"
#include "strata/image/net_image_host.hpp"
#include "strata/image/pipeline.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace si = strata::image;
namespace cn = strata::core::net;
namespace inet = strata::image::net;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

/// Guidance's second context: 10 x + sigma for the first `answer` steps, then a dropped helper.
struct FakeCfg : si::ImageCfgRemote {
    int answer = 0, calls = 0, delay_ms = 0;
    bool timed = false;   // auto mode: timed against this PC
    bool adaptive() const override { return timed; }
    bool cfg_step(const float* x, int64_t n, float sigma, int64_t, int64_t, const std::vector<int>&, float* out,
                  std::string& err) override {
        ++calls;
        if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        if (calls > answer) {
            err = "dropped on purpose";
            return false;
        }
        for (int64_t i = 0; i < n; ++i) out[i] = 10.f * x[i] + sigma;
        return true;
    }
};

struct FakeVae : si::ImageVaeRemote {
    int calls = 0;
    bool decode(const float*, int64_t, int64_t, int64_t, int64_t, int64_t, std::vector<uint8_t>&,
                std::string& err) override {
        ++calls;
        err = "dropped on purpose";
        return false;
    }
};

void gpu_checks() {
    const int64_t N = 64;
    float* dx = nullptr;
    float* dout = nullptr;
    if (!strata::gpu::alloc_device(&dx, (size_t) N * 4) || !strata::gpu::alloc_device(&dout, (size_t) N * 8)) {
        std::printf("skip the CFG and VAE fallbacks: no GPU memory (%s)\n", strata::gpu::last_error());
        strata::gpu::free(dx);
        return;
    }
    std::vector<float> hx((size_t) N), hy((size_t) (2 * N));
    for (int64_t i = 0; i < N; ++i) hx[(size_t) i] = (float) i;
    strata::gpu::copy(dx, hx.data(), (size_t) N * 4);

    FakeCfg cfg;
    cfg.answer = 2;
    bool lost = false;
    int cond = 0, uncond = 0;
    const auto step = [&](float sigma) {
        return si::try_remote_cfg(nullptr, N, dx, sigma, 8, 8, {}, &cfg, lost,
                                  [&] {
                                      ++cond;
                                      std::vector<float> c((size_t) N, 1.f);
                                      strata::gpu::copy(dout, c.data(), (size_t) N * 4);
                                  },
                                  [&] {
                                      ++uncond;
                                      std::vector<float> u((size_t) N, -1.f);
                                      strata::gpu::copy(dout + N, u.data(), (size_t) N * 4);
                                  },
                                  dout);
    };
    bool remote_ok = true;
    for (int s = 0; s < 2; ++s) {
        remote_ok = remote_ok && step(0.5f);
        strata::gpu::copy(hy.data(), dout, (size_t) N * 8);
        for (int64_t i = 0; i < N; ++i)
            remote_ok = remote_ok && hy[(size_t) i] == 1.f && hy[(size_t) (N + i)] == 10.f * (float) i + 0.5f;
    }
    check(remote_ok && !lost && cond == 2 && uncond == 0, "CFG: the helper's context while it answers");
    const bool ran = step(0.25f);
    strata::gpu::copy(hy.data(), dout, (size_t) N * 8);
    check(ran && lost && uncond == 1 && hy[(size_t) N] == -1.f && hy[(size_t) (2 * N - 1)] == -1.f,
          "CFG: the step the helper drops in runs the context here");
    check(!step(0.1f) && cfg.calls == 3, "CFG: the rest of the job does not ask the helper again");

    FakeVae vae;
    bool vlost = false;
    std::vector<uint8_t> rgba;
    check(!si::try_remote_vae_decode(N, dx, 8, 8, 16, 16, &vae, vlost, rgba) && vlost && vae.calls == 1,
          "VAE: a decode the helper fails is left to this PC");
    check(!si::try_remote_vae_decode(N, dx, 8, 8, 16, 16, &vae, vlost, rgba) && vae.calls == 1,
          "VAE: and the next one is not sent");

    // auto mode: steps 1 and 2 here, step 3 with the helper, the rest where step 3 or step 2 was faster.  A step
    // here takes `here_ms` (the caller's batched pass, slept), one with the helper its delay.
    const auto job = [&](FakeCfg& c, int here_ms, int steps) {
        std::string e;
        c.begin_job(false, e);
        bool l = false;
        for (int s = 0; s < steps; ++s) {
            const bool remote = si::try_remote_cfg(nullptr, N, dx, 0.5f, 8, 8, {}, &c, l, [] {}, [] {}, dout);
            if (!remote) std::this_thread::sleep_for(std::chrono::milliseconds(here_ms));
        }
    };
    FakeCfg slow;
    slow.answer = 100;
    slow.timed = true;
    slow.delay_ms = 120;
    job(slow, 30, 6);
    check(slow.calls == 1 && slow.timing.here, "CFG auto: a helper slower than this PC is left after step 3");
    job(slow, 30, 6);   // the first test's helper step held the helper's warm-up: tested again
    check(slow.calls == 2 && slow.skip_jobs == si::ImageCfgRemote::kSkipJobs,
          "CFG auto: the first test skips no job, the second the next ones");
    for (int j = 0; j < si::ImageCfgRemote::kSkipJobs; ++j) job(slow, 30, 6);
    check(slow.calls == 2, "CFG auto: and the next jobs skip it without a test");
    job(slow, 30, 6);
    check(slow.calls == 3, "CFG auto: then it is timed again");
    FakeCfg fast;
    fast.answer = 100;
    fast.timed = true;
    job(fast, 120, 6);
    check(fast.calls == 4 && !fast.timing.here, "CFG auto: a faster one keeps the rest of the job");
    job(fast, 120, 6);
    check(fast.calls == 8, "CFG auto: and each job times it afresh");
    strata::gpu::free(dx);
    strata::gpu::free(dout);
}

/// A loopback image helper whose stage is y = x + 1; `drop_next` closes the connection inside the next Run.
struct Helper {
    cn::Listener listener{"image helper (fallback test)"};
    std::atomic<bool> stop{false}, drop_next{false};
    std::atomic<strata::platform::TcpSocket*> live{nullptr};
    std::thread t;
    uint16_t port = 0;
    bool start(uint16_t want, std::string& err) {
        if (!listener.listen("127.0.0.1", want, err)) return false;
        port = listener.port();
        inet::ImageHelperConfig cfg;
        cfg.info = [](inet::HelperInfo& i) { i.ram_free = 1u << 30; i.vram_free = 1u << 30; };
        cfg.load = [](const inet::LoadSpec&, const std::vector<std::filesystem::path>&, inet::Loaded&, std::string&) {
            return true;
        };
        cfg.run = [this](uint32_t, const std::vector<uint8_t>&, const std::vector<float>& in, std::vector<float>& out,
                         std::string&) {
            if (drop_next.exchange(false)) {
                if (strata::platform::TcpSocket* s = live.load()) s->shutdown_both();
                return false;
            }
            out.resize(in.size());
            for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] + 1.f;
            return true;
        };
        cfg.release = [] {};
        t = std::thread([this, cfg] {
            inet::ImageHelper h(cfg);
            listener.serve(stop, [&](strata::platform::TcpSocket& s) {
                live = &s;
                h.serve(s, stop);
                live = nullptr;
            });
        });
        return true;
    }
    void halt() {
        stop = true;
        if (t.joinable()) t.join();
    }
    ~Helper() { halt(); }
};

bool wait_for(const std::function<bool()>& cond, int seconds) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < until) {
        if (cond()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return cond();
}

void link_checks() {
    std::string err;
    auto helper = std::make_unique<Helper>();
    if (!helper->start(0, err)) {
        check(false, ("a loopback helper: " + err).c_str());
        return;
    }
    const uint16_t port = helper->port;
    si::NetImageOptions o;
    o.helper = "127.0.0.1:" + std::to_string(port);
    o.wire = cn::Wire::F32;
    std::vector<std::string> said;
    std::mutex said_mu;
    const std::function<void(const std::string&)> emit = [&](const std::string& l) {
        const std::lock_guard<std::mutex> lk(said_mu);
        said.push_back(l);
    };
    si::NetImageLink link;   // after what its watch writes to: stopped first
    check(link.open(o, err, {}, true) && link.connected(), "the link opens to the helper");
    link.idle(emit);

    link.between_jobs();
    std::vector<float> x = {1.f, 2.f, 3.f}, y(3);
    check(link.run(1, {}, x.data(), 3, y.data(), 3, cn::Wire::F32, false, err) && y[2] == 4.f, "a Run while it answers");

    helper->drop_next = true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool failed = !link.run(1, {}, x.data(), 3, y.data(), 3, cn::Wire::F32, false, err);
    check(failed && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5),
          "a Run the helper drops fails at once");
    link.lose(err);
    check(!link.connected() && link.state_name() == "offline", "and the link is offline");

    // the helper goes away and comes back on the same port: the watch finds it while the engine is idle
    helper.reset();
    helper = std::make_unique<Helper>();
    if (!helper->start(port, err)) {
        check(false, ("the helper again on its port: " + err).c_str());
        return;
    }
    link.idle(emit);
    const bool back = wait_for(
        [&] {
            link.between_jobs();
            const bool c = link.connected();
            if (!c) link.idle(emit);
            return c;
        },
        30);
    check(back, "the watch reconnects once the helper is back");
    check(back && link.run(1, {}, x.data(), 3, y.data(), 3, cn::Wire::F32, false, err) && y[0] == 2.f,
          "and the next job runs on it");
    {
        const std::lock_guard<std::mutex> lk(said_mu);
        bool offline = false, online = false;
        for (const std::string& l : said) {
            offline = offline || l.find("INFO net_helper=" + link.address() + " state=offline") == 0;
            online = online || l.find("INFO net_helper=" + link.address() + " state=online") == 0;
        }
        check(offline && online, "the engine said both states as INFO lines");
    }
    link.stop();
}

}  // namespace

int main() {
    // the loopback helper has no pairing: the link goes without TLS
#if defined(_WIN32)
    _putenv_s("XESTRATA_NET_INSECURE", "1");
#else
    setenv("XESTRATA_NET_INSECURE", "1", 1);
#endif
    gpu_checks();
    link_checks();
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

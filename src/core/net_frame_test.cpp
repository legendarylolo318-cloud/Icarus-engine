// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Host-only unit tests for net_frame (framing, magic/version checks, payload limit, chunk reassembly, zstd, and
// FP32<->FP16/BF16 conversion): no GPU, no model.

#include "strata/core/net_frame.hpp"
#include "strata/platform/tcp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace cn = strata::core::net;
using strata::platform::TcpSocket;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

bool socket_pair(TcpSocket& a, TcpSocket& b) {
    TcpSocket l;
    uint16_t port = 0;
    std::string err;
    if (!strata::platform::tcp_listen("127.0.0.1", 0, l, port, err)) return false;
    bool ok = false;
    std::thread t([&] { ok = strata::platform::tcp_accept(l, b, err); });
    const bool c = strata::platform::tcp_connect("127.0.0.1", port, a, err, 3000);
    t.join();
    return c && ok;
}

float bits_to_f32(uint32_t x) {
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof f);
    return f;
}

}  // namespace

int main() {
    // 1. Header round-trip, bad magic, bad version, oversized payload rejection.
    {
        TcpSocket a, b;
        check(socket_pair(a, b), "socket_pair for header tests");
        const cn::Framer f1(0x4D494E58u, 1, "test link");
        const cn::Framer f_bad_magic(0x58454E58u, 1, "other link");
        const cn::Framer f_bad_ver(0x4D494E58u, 2, "newer link");
        std::vector<uint8_t> tx, rx;
        cn::Framer::begin(tx);
        cn::put<uint32_t>(tx, 0x12345678u);
        std::string err;
        cn::FrameHeader h{};
        check(f1.send(a, tx, 42, 7, err), "send valid frame");
        check(f1.recv(b, h, rx, err), "recv valid frame");
        check(h.magic == f1.magic() && h.version == 1 && h.type == 42 && h.tag == 7 && rx.size() == 4,
              "header fields match");
        cn::ByteReader r{rx.data(), rx.size()};
        uint32_t v = 0;
        check(r.get(v) && v == 0x12345678u && r.left() == 0, "payload reader round-trip");

        cn::Framer::begin(tx);
        cn::put<uint8_t>(tx, 1);
        check(f_bad_magic.send(a, tx, 1, 1, err), "send other magic");
        check(!f1.recv(b, h, rx, err) && !err.empty(), "bad magic refused");

        cn::Framer::begin(tx);
        cn::put<uint8_t>(tx, 1);
        check(f_bad_ver.send(a, tx, 1, 1, err), "send other version");
        check(!f1.recv(b, h, rx, err) && !err.empty(), "bad version refused");

        // Frame payload exceeding kFrameMaxPayload must be rejected cleanly before allocation.
        cn::FrameHeader big{};
        big.magic = f1.magic();
        big.version = f1.version();
        big.type = 9;
        big.tag = 1;
        big.bytes = cn::kFrameMaxPayload + 1;
        check(a.send_all(&big, sizeof big, err), "send oversized header");
        check(!f1.recv(b, h, rx, err) && !err.empty(), "oversized frame refused");
    }

    // 2. FP32 <-> FP16/BF16 wire round trips.
    {
        const float vals[] = {0.f, -0.f, 1.f, -3.25f, 65504.f, 65520.f, 1e-4f, 1.f / 3.f,
                              bits_to_f32(0x7f800000u), bits_to_f32(0xff800000u), bits_to_f32(0x7fc00001u)};
        const int64_t n = (int64_t) (sizeof vals / sizeof vals[0]);
        std::vector<uint8_t> buf((size_t) n * 4);
        std::vector<float> back((size_t) n);

        cn::to_wire(vals, n, cn::Wire::F32, buf.data());
        cn::from_wire(buf.data(), n, cn::Wire::F32, back.data());
        for (int64_t i = 0; i < n; ++i) {
            if (std::isnan(vals[i])) check(std::isnan(back[i]), "F32 NaN preserved");
            else check(back[i] == vals[i], "F32 bit-exact round-trip");
        }

        cn::to_wire(vals, n, cn::Wire::F16, buf.data());
        cn::from_wire(buf.data(), n, cn::Wire::F16, back.data());
        check(back[2] == 1.f && back[3] == -3.25f && back[4] == 65504.f && std::isinf(back[5]),
              "F16 range and rounding");
        check(std::fabs(back[7] - 1.f / 3.f) < 5e-4f, "F16 1/3 error bound");

        cn::to_wire(vals, n, cn::Wire::BF16, buf.data());
        cn::from_wire(buf.data(), n, cn::Wire::BF16, back.data());
        check(back[2] == 1.f && back[3] == -3.25f && std::isfinite(back[5]),
              "BF16 range preserves 65520");
        check(std::fabs(back[7] - 1.f / 3.f) < 5e-3f, "BF16 1/3 error bound");
    }

    // 3. Multi-chunk reassembly with zstd off and on (compressible + random payloads).
    {
        TcpSocket a, b;
        check(socket_pair(a, b), "socket_pair for chunked array tests");
        const cn::Framer f(0x4D494E58u, 1, "chunk test");
        const int64_t n = 1300000;
        std::vector<float> src((size_t) n), zeros((size_t) n, 0.25f);
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.f, 2.f);
        for (float& x : src) x = nd(rng);

        for (const bool zstd : {false, true}) {
            for (const auto& arr : {std::cref(src), std::cref(zeros)}) {
                const bool expect_comp = zstd && (&arr.get() == &zeros);
                std::vector<float> dst((size_t) n, 0.f);
                cn::ArrayStats tx_st{}, rx_st{};
                std::string tx_err, rx_err;
                bool rx_ok = false;
                std::thread t([&] {
                    rx_ok = cn::recv_array(f, b, 7, dst.data(), n, cn::Wire::F16, rx_err, &rx_st);
                });
                const bool tx_ok = cn::send_array(f, a, 7, 11, arr.get().data(), n, cn::Wire::F16, zstd, tx_err,
                                                  &tx_st, 512u << 10);
                t.join();
                check(tx_ok && rx_ok, "chunked send/recv succeeds");
                check(tx_st.chunks > 2 && rx_st.chunks == tx_st.chunks, "multiple chunks transferred");
                if (expect_comp) check(tx_st.sent < tx_st.raw / 2, "zstd compresses constant array");
                double max_rel = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    const double d = std::fabs((double) dst[(size_t) i] - (double) arr.get()[(size_t) i]);
                    max_rel = std::max(max_rel, d / std::max(1.0, std::fabs((double) arr.get()[(size_t) i])));
                }
                check(max_rel < 2e-3, "chunked F16 values within rounding");
            }
        }
    }

    if (g_failures != 0) std::fprintf(stderr, "net_frame_test: %d failure(s)\n", g_failures);
    else std::printf("net_frame_test: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}

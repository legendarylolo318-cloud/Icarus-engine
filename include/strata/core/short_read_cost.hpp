// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(_WIN32) && defined(near)
#undef near   // windows.h's 16-bit pointer qualifier would take ShortReadCost::near
#endif

namespace strata::core {

// --serve's short reads, in both engines (Qwen3.8-Flash-Next's generate.cpp and the plain engine's
// plain_generate.cpp): a short text part of a prompt (a chat's new message) goes through the verify windows when
// that costs less than the batched prompt path.  A window token costs its share of a decode window, and every row of a
// window calls its own experts, so it costs more where more of them miss VRAM; the batched path costs a fixed part
// (the slots it borrows and refills, a run over the layers) and a little per token.  Measured 2026-10-10 (IQ3_XXS,
// 1K context): a window token 6.5 ms on the B70 and 12.5 ms on the RTX 4070 and the RX 9060 XT, the batched path
// 135-150 ms + 3.5-5 ms a token on all three, so the windows pay up to ~50 tokens on the B70 and ~20 on the other two.
// No constant fits every card: the serve loop measures both paths as it reads and picks the cheaper one per part.
struct ShortReadCost {
    // Both paths' costs grow with where the read starts (the attention over the context before it), so a reading is
    // kept with its position and a prediction uses only those within a factor of 2 of it: on the RTX 4070 at 64K a
    // 20-token batched read took 357 ms against 240 ms through the windows, where at 1K it was the faster one.
    struct Win { double ms_tok; int64_t pos; };
    struct Bat { int64_t tokens; double ms; int64_t pos; };
    std::vector<Win> win_ms_tok;                          ///< the last window reads, ms a token
    std::vector<Bat> batched;                             ///< the last batched reads (ms with lend and refill)
    bool win_seen = false, batched_seen = false;          ///< each path's first read (JIT, first uploads) is left out
    int64_t said = -1;                                    ///< the limit last written to the log
    static constexpr size_t kKeep = 32;
    static constexpr int64_t kMaxShort = 1024;            ///< longer reads say nothing about the fixed part
    static constexpr int64_t kMaxWindows = 256;           ///< the windows never take a longer part
    static constexpr int kTrust = 3;                      ///< reads of each path before they decide
    static constexpr double kExploreMs = 100;             ///< a part the windows would take this long is tried batched
    /// ... while the read starts this early: at 64K a batched try of 20-27 tokens took 470-505 ms against 300 ms
    /// through the windows on the RTX 4070 (2026-10-11), and each try is a request that waits longer
    static constexpr int64_t kExploreUpTo = 16384;

    /// Below kNearFloor the attention over the context costs next to nothing, so every start there is near every other:
    /// a chat's fresh short prompts (read from 0) and its short tails after a checkpoint (from 15-30) were never compared
    /// with a factor of 2 alone, and the windows' limit stayed at its default (Ornith-1.5-122B, two PCs, 2026-12-03)
    static constexpr int64_t kNearFloor = 512;
    static bool near(int64_t a, int64_t b) {
        return a <= 2 * std::max<int64_t>(b, kNearFloor) && b <= 2 * std::max<int64_t>(a, kNearFloor);
    }
    void add_windows(int64_t tokens, double ms, int64_t pos) {
        if (tokens <= 0) return;
        if (!win_seen) { win_seen = true; return; }
        win_ms_tok.push_back({ms / (double) tokens, pos});
        if (win_ms_tok.size() > kKeep) win_ms_tok.erase(win_ms_tok.begin());
    }
    void add_batched(int64_t tokens, double ms, int64_t pos) {
        if (tokens <= 0 || tokens > kMaxShort) return;
        if (!batched_seen) { batched_seen = true; return; }
        batched.push_back({tokens, ms, pos});
        if (batched.size() > kKeep) batched.erase(batched.begin());
    }
    /// a window token's ms near `pos`: the median of the recent reads there (-1 before kTrust of them)
    double window_ms(int64_t pos) const {
        std::vector<double> v;
        for (const Win& w : win_ms_tok)
            if (near(w.pos, pos)) v.push_back(w.ms_tok);
        if ((int) v.size() < kTrust) return -1;
        std::nth_element(v.begin(), v.begin() + (long) v.size() / 2, v.end());
        return v[v.size() / 2];
    }
    int batched_near(int64_t pos) const {
        return (int) std::count_if(batched.begin(), batched.end(), [&](const Bat& x) { return near(x.pos, pos); });
    }
    /// the batched path's ms for `tokens` near `pos`: a least-squares line through the recent reads there (flat with
    /// one length only)
    double batched_ms(int64_t tokens, int64_t pos) const {
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const Bat& x : batched) {
            if (!near(x.pos, pos)) continue;
            const double k = (double) x.tokens;
            n += 1; sx += k; sy += x.ms; sxx += k * k; sxy += k * x.ms;
        }
        if (n == 0) return 0.0;
        const double den = n * sxx - sx * sx;
        double slope = den > 1e-9 ? (n * sxy - sx * sy) / den : 0.0;
        slope = std::max(slope, 0.0);
        const double fixed = std::max((sy - slope * sx) / n, 0.0);
        return fixed + slope * (double) tokens;
    }
    /// whether `tokens` fresh text tokens from `pos` go through the windows; `limit` is --short-read (or its default)
    bool windows(int64_t tokens, int64_t limit, bool given, int64_t pos) const {
        const double w = window_ms(pos);
        if (given || w < 0) return tokens <= limit;
        if (tokens > kMaxWindows) return false;
        if (batched_near(pos) < kTrust)
            return pos <= kExploreUpTo && w * (double) tokens >= kExploreMs ? false : tokens <= limit;
        return w * (double) tokens <= batched_ms(tokens, pos);
    }
    /// the longest part the windows take now near `pos` (for the log), or -1 before both paths are measured there
    int64_t limit_now(int64_t pos) const {
        const double w = window_ms(pos);
        if (w < 0 || batched_near(pos) < kTrust) return -1;
        int64_t k = 0;
        while (k < kMaxWindows && w * (double) (k + 1) <= batched_ms(k + 1, pos)) ++k;
        return k;
    }
};

}  // namespace strata::core

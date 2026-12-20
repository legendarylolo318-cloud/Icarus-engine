// SPDX-FileCopyrightText: 2026 XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The file reads of experts that a running model moves into VRAM or into its RAM copy, on threads of their own: the
// windows go on with the experts where they are until the bytes are here.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "strata/platform/thread_name.hpp"

namespace strata::core {

/// The owner's thread submits reads and takes them when they are done; only the reads run elsewhere.
class ExpertMover {
public:
    struct Move {
        int32_t layer = 0, in = 0, out = 0;   ///< `out` < 0: a free place
        uint8_t* dst = nullptr;               ///< where the bytes of `in` go; nothing else touches it until taken
        uint64_t at = 0;                      ///< the caller's
        bool to_vram = false, ok = false;
    };
    using Read = std::function<bool(int64_t layer, int64_t expert, uint8_t* dst)>;

    ExpertMover(Read read, int64_t n_expert, int threads) : read_(std::move(read)), E_(n_expert) {
        for (int i = 0; i < threads; ++i) ts_.emplace_back([this] { run(); });
    }
    ~ExpertMover() {
        {
            const std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : ts_) t.join();
    }
    ExpertMover(const ExpertMover&) = delete;
    ExpertMover& operator=(const ExpertMover&) = delete;

    /// Whether (layer, expert) is being read, or was and has not been taken.
    bool busy(int64_t layer, int64_t expert) const { return in_.count(layer * E_ + expert) != 0; }
    size_t in_flight() const { return in_.size(); }
    void submit(const Move& m) {
        in_.insert((int64_t) m.layer * E_ + m.in);
        {
            const std::lock_guard<std::mutex> lk(mu_);
            todo_.push_back(m);
        }
        cv_.notify_one();
    }
    /// While on, no read starts: the drive is the window's own (its small reads would wait behind megabytes).
    void pause(bool on) {
        {
            const std::lock_guard<std::mutex> lk(mu_);
            paused_ = on;
        }
        if (!on) cv_.notify_all();
    }
    /// The finished reads, `ok` false where the file could not be read.
    std::vector<Move> take() {
        std::vector<Move> out;
        {
            const std::lock_guard<std::mutex> lk(mu_);
            out.swap(done_);
        }
        for (const Move& m : out) in_.erase((int64_t) m.layer * E_ + m.in);
        return out;
    }

private:
    void run() {
        strata::platform::name_this_thread("xs-mover");
        for (;;) {
            Move m;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || (!paused_ && !todo_.empty()); });
                if (quit_) return;
                m = todo_.front();
                todo_.pop_front();
            }
            m.ok = read_(m.layer, m.in, m.dst);
            const std::lock_guard<std::mutex> lk(mu_);
            done_.push_back(m);
        }
    }
    Read read_;
    int64_t E_;
    std::unordered_set<int64_t> in_;   ///< the owner's thread only
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Move> todo_;
    std::vector<Move> done_;
    bool quit_ = false, paused_ = false;
    std::vector<std::thread> ts_;
};

}  // namespace strata::core

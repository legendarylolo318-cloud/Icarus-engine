// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/stdin_lines.cpp - see stdin_lines.hpp.

#include "strata/core/stdin_lines.hpp"

#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/thread_name.hpp"

#include <cerrno>
#include <stdexcept>
#include <thread>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace strata::core {

StdinLines::StdinLines(bool pin_aux) : st_(std::make_shared<Shared>()) {
    std::thread([st = st_, pin_aux] {
        strata::platform::name_this_thread("xs-stdin");
        if (pin_aux) strata::aux_cpus::pin_current_thread();
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for stdin's
        // lock, which getline holds while it waits for input - an engine ending on an error (every std::exit) would
        // hang in exit() on Linux, and the server would wait for it forever
        std::string l, buf;
        char chunk[4096];
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const size_t nlpos = buf.find('\n');
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    return true;
                }
#if defined(_WIN32)
                const int n = _read(0, chunk, (unsigned) sizeof chunk);
#else
                const ssize_t n = ::read(0, chunk, sizeof chunk);
#endif
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    return true;
                }
                buf.append(chunk, (size_t) n);
            }
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") {
                std::lock_guard<std::mutex> lk(st->mu);   // a run waiting for RESUME (resume) wakes to it
                st->stop_req.store(true);
                st->cv.notify_all();
                continue;
            }
            std::lock_guard<std::mutex> lk(st->mu);
            // #8275: a STOP read before this request's line is stale; one read after it is for it.  Cleared here, in
            // order: the main loop cleared it only after popping the line (and a profile save, a VRAM query), so a
            // STOP the server sent in between was lost and the request ran to max_new.  A BGEN is not cleared here:
            // in --batch it can be queued while another slot's admission is being stopped
            if (l.rfind("GEN ", 0) == 0 || l.rfind("GENI ", 0) == 0) st->stop_req.store(false);
            st->lines.push_back(l);
            st->cv.notify_all();
        }
        std::lock_guard<std::mutex> lk(st->mu);
        st->eof = true;
        st->cv.notify_all();
    }).detach();
}

void StdinLines::clear_stale_stop(const std::string& line, bool batched) {
    // #8275: a STOP that arrived between requests is stale.  A GEN / GENI line had it cleared as it was queued (one
    // sent after it is for it); a BGEN (batched) and every other line are cleared here as before, unless a GEN / GENI
    // already waits behind this line (SAVE, GEN, STOP all read before SAVE is handled): its STOP is then in stop_req.
    // Checked and cleared under the reader's lock, so a GEN it queues now is seen or comes after.
    std::lock_guard<std::mutex> lk(st_->mu);
    bool gen_waits = false;
    for (const std::string& q : st_->lines)
        if (q.rfind("GEN ", 0) == 0 || q.rfind("GENI ", 0) == 0) { gen_waits = true; break; }
    if (!gen_waits && (batched || (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0)))
        st_->stop_req.store(false);
}

bool StdinLines::next(std::string& line) {
    std::unique_lock<std::mutex> lk(st_->mu);
    st_->cv.wait(lk, [this] { return st_->eof || !st_->lines.empty(); });
    if (st_->lines.empty()) return false;
    line = std::move(st_->lines.front());
    st_->lines.pop_front();
    return true;
}

bool StdinLines::try_next(std::string& line) {
    std::lock_guard<std::mutex> lk(st_->mu);
    if (st_->lines.empty()) return false;
    line = std::move(st_->lines.front());
    st_->lines.pop_front();
    return true;
}

bool StdinLines::resume() {
    std::unique_lock<std::mutex> lk(st_->mu);
    st_->cv.wait(lk, [this] { return st_->eof || st_->stop_req.load() || !st_->lines.empty(); });
    if (st_->stop_req.load() || st_->lines.empty()) return false;
    const std::string line = st_->lines.front();
    st_->lines.pop_front();
    if (line != "RESUME") throw std::runtime_error("image engine: " + line + " while a video waits for RESUME");
    return true;
}

}  // namespace strata::core

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// A folder of expert blobs named by their SHA-256: what a network worker without model files keeps of the experts a host
// sent it (xestrata-net-worker), so that the next load takes them from this machine's disk.  A blob is written under
// another name and renamed once whole, and every read is compared with its name: a damaged file is deleted and reported
// as missing.

#include "strata/platform/sha256.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace strata::core {

class BlobStore {
public:
    /// The folder for this user's cached experts: $XDG_CACHE_HOME or ~/.cache, xestrata/experts in it (Windows:
    /// %LOCALAPPDATA%\xestrata\cache\experts).  Empty when the environment names no home.
    static std::filesystem::path default_dir();

    /// Makes `dir` (only its user may read it) and uses it.  `max_bytes`: what prune() keeps at most.  `min_free`: the
    /// free space the disk keeps: prune() makes it, and write() stores nothing that would take it.
    bool open(const std::filesystem::path& dir, uint64_t max_bytes, uint64_t min_free, std::string& err);
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }

    /// The `n` bytes whose SHA-256 is `id`, into `dst`.  False when they are not here (or were damaged).  It marks them
    /// used.  Safe from several threads.
    bool read(const platform::Sha256Digest& id, uint8_t* dst, size_t n);
    /// Keeps `n` bytes as `id` (the caller has compared them).  False when they were not stored: the disk is short, or an
    /// error.  Safe from several threads, for different blobs.
    bool write(const platform::Sha256Digest& id, const uint8_t* data, size_t n);
    /// Deletes the blobs used longest ago, down to `max_bytes` and until the disk has `min_free`, never one used since
    /// open() or the last mark(); and what an interrupted write left.  Returns the bytes deleted.
    uint64_t prune();
    /// The blobs used until now may go at the next prune().
    void mark();
    /// The blobs found damaged since open().
    uint64_t damaged() const { return damaged_; }

private:
    std::filesystem::path path_of(const platform::Sha256Digest& id) const;
    std::filesystem::path dir_;
    uint64_t max_bytes_ = 0, min_free_ = 0;
    std::filesystem::file_time_type mark_{};
    std::atomic<uint64_t> damaged_{0}, serial_{0};
};

}  // namespace strata::core

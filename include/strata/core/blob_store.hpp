// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// A folder of expert blobs named by their SHA-256: what a network worker without model files keeps of the experts a host
// sent it (icarus-net-worker), so that the next load takes them from this machine's disk.  A blob is written under
// another name and renamed once whole, and every read is compared with its name: a damaged file is deleted and reported
// as missing.

#include "strata/platform/sha256.hpp"

#include <atomic>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace strata::core {

class BlobStore {
public:
    /// `ext`: the blobs' file suffix, which prune() takes as its own (".expert": an expert worker's; another store in
    /// another folder, the image helper's layer shards, has its own).
    explicit BlobStore(std::string ext = ".expert") : ext_(std::move(ext)) {}
    /// The folder for this user's cached experts: $XDG_CACHE_HOME or ~/.cache, xestrata/experts in it (Windows:
    /// %LOCALAPPDATA%\xestrata\cache\experts).  Empty when the environment names no home.  `kind`: another folder
    /// beside it (xestrata/<kind>).
    static std::filesystem::path default_dir(const char* kind = "experts");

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
    /// The file of `id` when it is here (not compared with its name: a caller that maps it compares what it reads), else
    /// empty.  It marks it used.
    std::filesystem::path path(const platform::Sha256Digest& id);
    /// A blob too large to hold in RAM at once, written as its bytes arrive and compared with its name as they pass: a
    /// blob that does not match is not kept.
    class Writer {
    public:
        Writer() = default;
        Writer(const Writer&) = delete;
        Writer& operator=(const Writer&) = delete;
        ~Writer() { abandon(); }
        /// The next bytes, in order.  False once anything failed (the rest is then ignored).
        bool append(const void* data, size_t n);
        /// All `n` bytes given and their SHA-256 `id`'s: the blob is kept.  False when it was not (`mismatch`: the bytes
        /// were whole and are another blob's).
        bool finish(bool* mismatch = nullptr);
        /// Nothing kept.
        void abandon();
        bool ok() const { return f_ != nullptr; }

    private:
        friend class BlobStore;
        std::FILE* f_ = nullptr;
        std::filesystem::path tmp_, path_;
        platform::Sha256 h_;
        platform::Sha256Digest id_{};
        uint64_t n_ = 0, done_ = 0;
    };
    /// Starts `w` for `n` bytes of `id`.  False when they cannot be stored (the disk is short, an error).
    bool begin_write(const platform::Sha256Digest& id, uint64_t n, Writer& w);
    /// Deletes the blobs used longest ago, down to `max_bytes` and until the disk has `min_free`, never one used since
    /// open() or the last mark(); and what an interrupted write left.  Returns the bytes deleted.
    uint64_t prune();
    /// The blobs used until now may go at the next prune().
    void mark();
    /// The blobs found damaged since open().
    uint64_t damaged() const { return damaged_; }

private:
    std::filesystem::path path_of(const platform::Sha256Digest& id) const;
    std::string ext_;
    std::filesystem::path dir_;
    uint64_t max_bytes_ = 0, min_free_ = 0;
    std::filesystem::file_time_type mark_{};
    std::atomic<uint64_t> damaged_{0}, serial_{0};
};

}  // namespace strata::core

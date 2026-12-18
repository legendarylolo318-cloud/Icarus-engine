// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Expert blobs on disk by their SHA-256: see include/strata/core/blob_store.hpp.
#include "strata/core/blob_store.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <system_error>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace strata::core {

namespace {
#if defined(_WIN32)
std::FILE* open_file(const fs::path& p, bool writing) { return _wfopen(p.c_str(), writing ? L"wb" : L"rb"); }
#else
std::FILE* open_file(const fs::path& p, bool writing) { return std::fopen(p.c_str(), writing ? "wbe" : "rbe"); }
#endif

/// The file's pages are a second copy of what goes into the worker's RAM and VRAM: given back.
/// Per-file fdatasync is omitted: cache files are written atomically (.part -> rename) and verified by SHA-256 on read.
void drop_pages(std::FILE* f, bool written) {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
    (void) written;
    posix_fadvise(fileno(f), 0, 0, POSIX_FADV_DONTNEED);
#else
    (void) f;
    (void) written;
#endif
}
}  // namespace

fs::path BlobStore::default_dir(const char* kind) {
#if defined(_WIN32)
    const wchar_t* base = _wgetenv(L"LOCALAPPDATA");
    return base != nullptr && *base != 0 ? fs::path(base) / "xestrata" / "cache" / kind : fs::path();
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x != nullptr && *x == '/') return fs::path(x) / "xestrata" / kind;
    const char* home = std::getenv("HOME");
    return home != nullptr && *home != 0 ? fs::path(home) / ".cache" / "xestrata" / kind : fs::path();
#endif
}

bool BlobStore::open(const fs::path& dir, uint64_t max_bytes, uint64_t min_free, std::string& err) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec || !fs::is_directory(dir, ec)) { err = "cannot make the folder " + dir.string() + ": " + ec.message(); return false; }
#if !defined(_WIN32)
    fs::permissions(dir, fs::perms::owner_all, ec);
#endif
    dir_ = dir;
    max_bytes_ = max_bytes;
    min_free_ = min_free;
    mark();
    return true;
}

void BlobStore::mark() { mark_ = fs::file_time_type::clock::now(); }

fs::path BlobStore::path_of(const platform::Sha256Digest& id) const {
    static const char* digits = "0123456789abcdef";
    std::string hex;
    for (const uint8_t b : id) { hex += digits[b >> 4]; hex += digits[b & 15]; }
    return dir_ / hex.substr(0, 2) / (hex.substr(2) + ext_);
}

bool BlobStore::read(const platform::Sha256Digest& id, uint8_t* dst, size_t n) {
    if (!is_open()) return false;
    const fs::path p = path_of(id);
    std::FILE* f = open_file(p, false);
    if (f == nullptr) return false;
    const bool whole = std::fread(dst, 1, n, f) == n && std::fgetc(f) == EOF;
    drop_pages(f, false);
    std::fclose(f);
    std::error_code ec;
    if (!whole || platform::sha256(dst, n) != id) {
        ++damaged_;
        fs::remove(p, ec);
        return false;
    }
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
    return true;
}

bool BlobStore::write(const platform::Sha256Digest& id, const uint8_t* data, size_t n) {
    if (!is_open()) return false;
    std::error_code ec;
    const fs::space_info space = fs::space(dir_, ec);
    if (ec || space.available < min_free_ + n) return false;
    const fs::path p = path_of(id);
    fs::create_directories(p.parent_path(), ec);
    const fs::path tmp = p.parent_path() / (p.stem().string() + "." + std::to_string(++serial_) + ".part");
    std::FILE* f = open_file(tmp, true);
    if (f == nullptr) return false;
    bool ok = std::fwrite(data, 1, n, f) == n && std::fflush(f) == 0;
    if (ok) drop_pages(f, true);
    ok = std::fclose(f) == 0 && ok;
    if (ok) fs::last_write_time(tmp, fs::file_time_type::clock::now(), ec);   // the kernel's own stamp is coarser than mark()'s
    if (ok) fs::rename(tmp, p, ec);
    if (!ok || ec) { fs::remove(tmp, ec); return false; }
    return true;
}

fs::path BlobStore::path(const platform::Sha256Digest& id) {
    if (!is_open()) return {};
    const fs::path p = path_of(id);
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return {};
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
    return p;
}

bool BlobStore::begin_write(const platform::Sha256Digest& id, uint64_t n, Writer& w) {
    w.abandon();
    if (!is_open()) return false;
    std::error_code ec;
    const fs::space_info space = fs::space(dir_, ec);
    if (ec || space.available < min_free_ + n) return false;
    w.path_ = path_of(id);
    fs::create_directories(w.path_.parent_path(), ec);
    w.tmp_ = w.path_.parent_path() / (w.path_.stem().string() + "." + std::to_string(++serial_) + ".part");
    w.f_ = open_file(w.tmp_, true);
    w.h_ = platform::Sha256();
    w.id_ = id;
    w.n_ = n;
    w.done_ = 0;
    return w.f_ != nullptr;
}

bool BlobStore::Writer::append(const void* data, size_t n) {
    if (f_ == nullptr) return false;
    if (n > n_ - done_ || std::fwrite(data, 1, n, f_) != n) { abandon(); return false; }
    h_.update(data, n);
    done_ += n;
    return true;
}

bool BlobStore::Writer::finish(bool* mismatch) {
    if (mismatch != nullptr) *mismatch = false;
    if (f_ == nullptr) return false;
    if (done_ != n_) { abandon(); return false; }
    if (h_.finish() != id_) {
        if (mismatch != nullptr) *mismatch = true;
        abandon();
        return false;
    }
    bool ok = std::fflush(f_) == 0;
    if (ok) drop_pages(f_, true);
    ok = std::fclose(f_) == 0 && ok;
    f_ = nullptr;
    std::error_code ec;
    if (ok) fs::last_write_time(tmp_, fs::file_time_type::clock::now(), ec);
    if (ok) fs::rename(tmp_, path_, ec);
    if (!ok || ec) { fs::remove(tmp_, ec); return false; }
    return true;
}

void BlobStore::Writer::abandon() {
    if (f_ == nullptr) return;
    std::fclose(f_);
    f_ = nullptr;
    std::error_code ec;
    fs::remove(tmp_, ec);
}

uint64_t BlobStore::prune() {
    if (!is_open()) return 0;
    struct File { fs::path path; uint64_t bytes; fs::file_time_type used; };
    std::vector<File> files;
    uint64_t total = 0, gone = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir_, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2) || e2) continue;
        const fs::path ext = it->path().extension();
        if (ext != ext_ && ext != ".part") continue;   // nothing else in the folder is ours
        const File f{it->path(), it->file_size(e2), it->last_write_time(e2)};
        if (e2) continue;
        if (ext == ".part") {   // no write runs during a prune: an interrupted one's
            if (f.used < mark_ && fs::remove(f.path, e2)) gone += f.bytes;
            continue;
        }
        total += f.bytes;
        files.push_back(f);
    }
    std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.used < b.used; });
    const fs::space_info space = fs::space(dir_, ec);
    uint64_t free_now = ec ? UINT64_MAX / 2 : (uint64_t) space.available;
    for (const File& f : files) {
        if ((total <= max_bytes_ && free_now >= min_free_) || f.used >= mark_) break;
        std::error_code e2;
        if (!fs::remove(f.path, e2)) continue;
        total -= f.bytes;
        free_now += f.bytes;
        gone += f.bytes;
    }
    return gone;
}

}  // namespace strata::core

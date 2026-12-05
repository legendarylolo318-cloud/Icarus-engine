// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Host-only unit tests for BlobStore (hit, miss, damaged blob detection, path lookup, and disk/size pruning): no GPU,
// no model.

#include "strata/core/blob_store.hpp"
#include "strata/platform/sha256.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using strata::core::BlobStore;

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
    const fs::path dir = fs::temp_directory_path() / ("xestrata-blob-sync-test-" + std::to_string(std::random_device{}()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    std::string err;
    BlobStore store(".shard");
    // Limit store to 8 KB so LRU pruning is deterministic in a tiny temp directory.
    check(store.open(dir, 8192, 0, err), "BlobStore::open");

    std::vector<uint8_t> a(3000, 0xA1), b(3000, 0xB2), c(3000, 0xC3);
    const auto id_a = strata::platform::sha256(a.data(), a.size());
    const auto id_b = strata::platform::sha256(b.data(), b.size());
    const auto id_c = strata::platform::sha256(c.data(), c.size());

    // 1. Miss -> write -> hit -> path().
    std::vector<uint8_t> out(3000);
    check(!store.read(id_a, out.data(), out.size()), "miss before write");
    check(store.path(id_a).empty(), "path empty on miss");
    check(store.write(id_a, a.data(), a.size()), "write blob A");
    check(store.read(id_a, out.data(), out.size()) && out == a, "hit after write");
    check(!store.path(id_a).empty(), "path present on hit");

    // 2. Damaged blob on disk: detected and evicted on read().
    const fs::path p_a = store.path(id_a);
    {
        std::fstream f(p_a, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(17);
        const char bad = 0x55;
        f.write(&bad, 1);
    }
    check(!store.read(id_a, out.data(), out.size()), "damaged blob refused by read()");
    check(store.damaged() == 1, "damaged counter incremented");
    check(store.path(id_a).empty(), "damaged blob removed from store");

    // 3. Streamed Writer: mismatch refused, valid match persisted.
    {
        BlobStore::Writer w;
        check(store.begin_write(id_a, a.size(), w), "begin_write for mismatch test");
        check(w.append(b.data(), b.size()), "append wrong bytes");
        bool mismatch = false;
        check(!w.finish(&mismatch) && mismatch, "Writer::finish rejects SHA-256 mismatch");
        check(store.path(id_a).empty(), "mismatched write not stored");
    }
    {
        BlobStore::Writer w;
        check(store.begin_write(id_a, a.size(), w), "begin_write for valid blob A");
        check(w.append(a.data(), 1000) && w.append(a.data() + 1000, a.size() - 1000), "streamed append A");
        bool mismatch = true;
        check(w.finish(&mismatch) && !mismatch, "Writer::finish keeps valid blob A");
        check(store.read(id_a, out.data(), out.size()) && out == a, "read back streamed blob A");
    }

    // 4. Mark + LRU pruning down to max_bytes (8192).
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(store.write(id_b, b.data(), b.size()), "write blob B");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    store.mark();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    // Touch B so A is oldest; then write C and mark/prune so total 9000 > 8192 drops A.
    check(store.read(id_b, out.data(), out.size()), "touch B");
    check(store.write(id_c, c.data(), c.size()), "write blob C");
    const uint64_t freed = store.prune();
    check(freed >= 3000, "prune removes oldest blob past max_bytes");
    check(store.path(id_a).empty(), "oldest marked blob A pruned");
    check(!store.path(id_b).empty() && !store.path(id_c).empty(), "newer/protected blobs kept");

    // 5. Impossible min_free refuses new writes ("full disk").
    BlobStore full_store(".shard");
    check(full_store.open(dir / "full", 1ull << 30, 100ull << 50, err), "open store with unreachable min_free");
    check(!full_store.write(id_a, a.data(), a.size()), "write refused when disk below min_free");
    BlobStore::Writer fw;
    check(!full_store.begin_write(id_a, a.size(), fw), "begin_write refused when disk below min_free");

    fs::remove_all(dir, ec);
    if (g_failures != 0) std::fprintf(stderr, "blob_sync_test: %d failure(s)\n", g_failures);
    else std::printf("blob_sync_test: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}

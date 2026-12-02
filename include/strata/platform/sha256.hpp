// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// SHA-256 (FIPS 180-4) of bytes in memory, for telling two machines' model data apart (src/core/net_experts.cpp).  It
// uses the CPU's SHA instructions where it has them, else plain scalar code: it identifies data, it protects no secret.

#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::platform {

using Sha256Digest = std::array<uint8_t, 32>;

class Sha256 {
public:
    void update(const void* data, size_t n);
    /// The digest of everything given so far; the object is spent.
    Sha256Digest finish();

private:
    friend Sha256Digest sha256_scalar(const void* data, size_t n);
    void blocks(const uint8_t* p, size_t n);
    void block(const uint8_t* p);
    bool scalar_ = false;
    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint64_t bytes_ = 0;
    uint8_t buf_[64] = {};
};

Sha256Digest sha256(const void* data, size_t n);
/// The same without the CPU's SHA instructions (the test compares the two).
Sha256Digest sha256_scalar(const void* data, size_t n);

}  // namespace strata::platform

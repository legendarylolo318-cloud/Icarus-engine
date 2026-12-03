// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Who may use the network expert link, and TLS 1.3 around it (OpenSSL's; nothing of the cryptography is ours).
//
// Each machine has one key and a self-signed certificate in its folder.  Pairing writes the SHA-256 of the other's
// certificate beside it (`hosts` on a worker, `helpers` on a host), and from then on each side takes a connection only
// from a certificate on its list, whose key the handshake proves.  Names, dates and authorities of certificates are not
// looked at.
//
// Pairing itself is a TLS 1.3 connection whose pre-shared key comes from a one-time code of 26 letters and digits (130
// random bits: too many to guess, on the wire or from a recording), shown by the worker's machine and typed at the host's.
// Over it the two exchange the certificates' hashes.

#include "strata/platform/tcp.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace strata::core::net {

class Tls {
public:
    /// Whether this build has OpenSSL.
    static bool available();
    /// $XESTRATA_NET_DIR, else the user's configuration folder for XeStrata, net/ in it.
    static std::filesystem::path default_dir();
    /// Reads this machine's key and certificate from `dir`, making them (readable by this user alone) on first use.
    static std::shared_ptr<Tls> open(const std::filesystem::path& dir, std::string& err);

    /// A host: TLS on a connected socket, to a worker it is paired with.  `refused`: the other side is there and is not a
    /// paired worker, or does not take this host.
    bool connect(platform::TcpSocket& s, int timeout_ms, std::string& err, bool& refused);
    /// A worker: TLS on an accepted socket.  `host`: a paired host, which may send its Hello.  `paired`: a host that had
    /// the code was paired just now, and the connection is finished.
    enum class Peer { failed, host, paired };
    Peer accept(platform::TcpSocket& s, int timeout_ms, std::string& err);

    /// A worker's machine: writes a new code that pairs one host within `minutes`, which the worker running there (or
    /// started later) takes.
    bool offer(int minutes, std::string& code, std::string& err);
    /// The host's side: `code` as typed (case, spaces and dashes do not matter).  `helper` gets the worker machine's name.
    bool pair(const std::string& host, uint16_t port, const std::string& code, std::string& helper, std::string& err);

    /// The hosts this machine's worker takes (as the list has them).
    size_t paired_hosts() const;

    struct Impl;
    explicit Tls(std::unique_ptr<Impl> i);
    ~Tls();

private:
    std::unique_ptr<Impl> i_;
};

/// `icarus-engine --net-pair HOST:PORT`: asks for the code on the terminal (or reads it from standard input) and pairs.
int net_pair_main(const std::string& address);
/// `icarus-engine --net-check HOST:PORT`, for setup: 0 a paired worker answers, 3 something answers that is not paired
/// with this machine (or does not encrypt), 4 nothing answers, 1 this machine's own keys cannot be read.
int net_check_main(const std::string& address);
/// `icarus-engine --net-info HOST:PORT`, for setup: one JSON line of the worker's free RAM and VRAM and of the link, with
/// net_check_main's exit codes (5: a paired worker that is too old to say).  In net_experts.cpp.
int net_info_main(const std::string& address);

}  // namespace strata::core::net

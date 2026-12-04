// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// TLS and pairing for the network expert link: see include/strata/core/net_tls.hpp.
#include "strata/core/net_tls.hpp"

#include "strata/platform/env.hpp"
#include "strata/platform/sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#  include <winsock2.h>
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

#if defined(STRATA_HAVE_TLS)
#  include <openssl/bio.h>
#  include <openssl/err.h>
#  include <openssl/evp.h>
#  include <openssl/pem.h>
#  include <openssl/rand.h>
#  include <openssl/ssl.h>
#  include <openssl/x509.h>
#endif

namespace fs = std::filesystem;

namespace strata::core::net {

fs::path Tls::default_dir() {
    if (const char* d = strata::env_get("NET_DIR"); d != nullptr && *d != 0) return d;
#if defined(_WIN32)
    const wchar_t* base = _wgetenv(L"APPDATA");
    return base != nullptr && *base != 0 ? fs::path(base) / "xestrata" / "net" : fs::path();
#else
    if (const char* x = std::getenv("XDG_CONFIG_HOME"); x != nullptr && *x == '/') return fs::path(x) / "xestrata" / "net";
    const char* home = std::getenv("HOME");
    return home != nullptr && *home != 0 ? fs::path(home) / ".config" / "xestrata" / "net" : fs::path();
#endif
}

#if defined(STRATA_HAVE_TLS)

namespace {

using platform::Sha256Digest;
using platform::SocketLayer;
using platform::TcpSocket;

constexpr char kPairIdentity[] = "xestrata-pair-1";
constexpr char kAlphabet[] = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";   // 32 of them, without I, O, 0 and 1
constexpr size_t kCode = 26;

template <class T, void (*F)(T*)>
struct Free { void operator()(T* p) const { F(p); } };
using CtxPtr = std::unique_ptr<SSL_CTX, Free<SSL_CTX, SSL_CTX_free>>;
using KeyPtr = std::unique_ptr<EVP_PKEY, Free<EVP_PKEY, EVP_PKEY_free>>;
using CertPtr = std::unique_ptr<X509, Free<X509, X509_free>>;

std::string ssl_error(const char* what) {
    char b[256] = "no reason given";
    if (const unsigned long e = ERR_peek_last_error(); e != 0) ERR_error_string_n(e, b, sizeof b);
    ERR_clear_error();
    return std::string(what) + ": " + b;
}

std::string hex(const Sha256Digest& d) {
    std::string o;
    char b[3];
    for (const uint8_t v : d) { std::snprintf(b, sizeof b, "%02x", v); o += b; }
    return o;
}

bool cert_hash(X509* c, Sha256Digest& d) {
    unsigned n = 0;
    return c != nullptr && X509_digest(c, EVP_sha256(), d.data(), &n) == 1 && n == d.size();
}

/// A new file only this user may read (the key, the code).
bool write_private(const fs::path& p, const std::string& text) {
    std::error_code ec;
    const fs::path tmp = p.string() + ".new";
    fs::remove(tmp, ec);
#if defined(_WIN32)
    std::FILE* f = _wfopen(tmp.c_str(), L"wb");   // the user's own folder: its rights are inherited
#else
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    std::FILE* f = fd < 0 ? nullptr : fdopen(fd, "wb");
#endif
    if (f == nullptr) return false;
    bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    ok = std::fclose(f) == 0 && ok;
    if (ok) fs::rename(tmp, p, ec);
    return ok && !ec;
}

/// The other machine's name comes from the network and goes into a file and a terminal.
std::string clean_name(const std::string& s) {
    std::string o;
    for (const char c : s.substr(0, 64))
        o += std::isalnum((unsigned char) c) || c == '-' || c == '_' || c == '.' ? c : '_';
    return o.empty() ? "unnamed" : o;
}
std::string machine_name() {
    char b[256] = "";
    if (gethostname(b, (int) sizeof b - 1) != 0) return "unnamed";
    return clean_name(b);
}

std::string normal_code(const std::string& s) {
    std::string o;
    for (const char c : s) if (std::isalnum((unsigned char) c)) o += (char) std::toupper((unsigned char) c);
    return o;
}
Sha256Digest code_key(const std::string& code) {
    const std::string t = std::string(kPairIdentity) + ":" + code;
    return platform::sha256(t.data(), t.size());
}

/// The wire under OpenSSL: this socket's own non-blocking calls, which raise no SIGPIPE.
int bio_write(BIO* b, const char* p, int n) {
    BIO_clear_retry_flags(b);
    const long long r = n <= 0 ? 0 : TcpSocket::try_send((intptr_t) BIO_get_data(b), p, (size_t) n);
    if (r == -1) BIO_set_retry_write(b);
    return r < 0 ? -1 : (int) r;
}
int bio_read(BIO* b, char* p, int n) {
    BIO_clear_retry_flags(b);
    const long long r = n <= 0 ? 0 : TcpSocket::try_recv((intptr_t) BIO_get_data(b), p, (size_t) n);
    if (r == -1) BIO_set_retry_read(b);
    return r < 0 ? -1 : (int) r;
}
long bio_ctrl(BIO*, int cmd, long, void*) { return cmd == BIO_CTRL_FLUSH ? 1 : 0; }
int bio_create(BIO* b) { BIO_set_init(b, 1); return 1; }
BIO_METHOD* bio_method() {
    static BIO_METHOD* const m = [] {
        BIO_METHOD* x = BIO_meth_new(BIO_get_new_index() | BIO_TYPE_SOURCE_SINK, "icarus socket");
        if (x != nullptr) {
            BIO_meth_set_write(x, bio_write);
            BIO_meth_set_read(x, bio_read);
            BIO_meth_set_ctrl(x, bio_ctrl);
            BIO_meth_set_create(x, bio_create);
        }
        return x;
    }();
    return m;
}

class TlsLayer final : public SocketLayer {
public:
    TlsLayer(SSL_CTX* ctx, intptr_t fd, bool server) : ssl_(SSL_new(ctx)) {
        BIO* b = bio_method() != nullptr && ssl_ != nullptr ? BIO_new(bio_method()) : nullptr;
        if (b == nullptr) return;
        BIO_set_data(b, (void*) fd);
        SSL_set_bio(ssl_, b, b);
        if (server) SSL_set_accept_state(ssl_); else SSL_set_connect_state(ssl_);
        ready_ = true;
    }
    ~TlsLayer() override { SSL_free(ssl_); }
    SSL* ssl() const { return ssl_; }

    Io handshake(std::string& err) override {
        if (!ready_) { err = "TLS: out of memory"; return Io::error; }
        ERR_clear_error();
        return result(SSL_do_handshake(ssl_), err);
    }
    Io write(const void* data, size_t n, size_t& done, std::string& err) override {
        // AES-GCM's keys are renewed long before the records RFC 8446 (5.5) allows them, at a moment with no write begun
        if (!writing_ && ++writes_ % (1u << 20) == 0) SSL_key_update(ssl_, SSL_KEY_UPDATE_NOT_REQUESTED);
        ERR_clear_error();
        const Io io = result(SSL_write_ex(ssl_, data, n, &done), err);
        writing_ = io != Io::ok;
        return io;
    }
    Io read(void* data, size_t n, size_t& done, std::string& err) override {
        ERR_clear_error();
        return result(SSL_read_ex(ssl_, data, n, &done), err);
    }
    bool buffered() const override { return SSL_has_pending(ssl_) == 1; }   // unread records too (read-ahead)

private:
    Io result(int r, std::string& err) {
        if (r > 0) return Io::ok;
        switch (SSL_get_error(ssl_, r)) {
            case SSL_ERROR_WANT_READ: return Io::want_read;
            case SSL_ERROR_WANT_WRITE: return Io::want_write;
            case SSL_ERROR_ZERO_RETURN: return Io::closed;
            case SSL_ERROR_SYSCALL: if (ERR_peek_error() == 0) return Io::closed; [[fallthrough]];
            default: break;
        }
        const int why = ERR_GET_REASON(ERR_peek_last_error());
        if (why == SSL_R_UNEXPECTED_EOF_WHILE_READING) { ERR_clear_error(); return Io::closed; }
        // an alert: the other side ended it (a certificate it does not know, a code that is not its own)
        err = why > SSL_AD_REASON_OFFSET ? "not paired: the other machine refused this one" : ssl_error("TLS");
        ERR_clear_error();
        return Io::error;
    }
    SSL* ssl_ = nullptr;
    bool ready_ = false, writing_ = false;
    uint64_t writes_ = 0;
};

}  // namespace

struct Tls::Impl {
    fs::path dir;
    KeyPtr key;
    CertPtr cert;
    Sha256Digest mine{};
    CtxPtr worker, host;
    std::mutex mu;   ///< the lists and the code's file

    /// Whether the list `name` has the certificate (read each time: a pairing counts at once).
    bool listed(const char* name, const Sha256Digest& d) {
        const std::lock_guard<std::mutex> lock(mu);
        std::ifstream f(dir / name);
        const std::string want = hex(d);
        for (std::string id, rest; f >> id && std::getline(f, rest);) if (id == want) return true;
        return false;
    }
    bool add(const char* name, const Sha256Digest& d, const std::string& who) {
        if (listed(name, d)) return true;
        const std::lock_guard<std::mutex> lock(mu);
        std::ofstream f(dir / name, std::ios::app);
        f << hex(d) << ' ' << who << '\n';
        f.flush();
        return (bool) f;
    }
    /// The code now on offer on this machine, "" when there is none or its time is over.
    std::string code() {
        const std::lock_guard<std::mutex> lock(mu);
        std::ifstream f(dir / "pairing");
        std::string c;
        long long until = 0;
        if (!(f >> c >> until) || c.size() != kCode || until < (long long) std::time(nullptr)) return "";
        return c;
    }

    static int verify(X509_STORE_CTX* x, void* arg, const char* list) {
        Sha256Digest d;
        const bool ok = cert_hash(X509_STORE_CTX_get0_cert(x), d) && ((Impl*) arg)->listed(list, d);
        if (!ok) X509_STORE_CTX_set_error(x, X509_V_ERR_CERT_UNTRUSTED);
        return ok ? 1 : 0;
    }
    static int verify_host(X509_STORE_CTX* x, void* arg) { return verify(x, arg, "hosts"); }
    static int verify_helper(X509_STORE_CTX* x, void* arg) { return verify(x, arg, "helpers"); }
    static int verify_none(X509_STORE_CTX* x, void*) { X509_STORE_CTX_set_error(x, X509_V_ERR_CERT_UNTRUSTED); return 0; }

    static SSL_SESSION* psk_session(SSL* s, const std::string& code) {
        const Sha256Digest k = code_key(code);
        static const unsigned char aes128[2] = {0x13, 0x01};   // TLS_AES_128_GCM_SHA256: the hash the key is bound to
        SSL_SESSION* p = SSL_SESSION_new();
        if (p != nullptr && SSL_SESSION_set1_master_key(p, k.data(), k.size()) == 1 &&
            SSL_SESSION_set_cipher(p, SSL_CIPHER_find(s, aes128)) == 1 &&
            SSL_SESSION_set_protocol_version(p, TLS1_3_VERSION) == 1)
            return p;
        SSL_SESSION_free(p);
        return nullptr;
    }
    static int psk_find(SSL* s, const unsigned char* id, size_t n, SSL_SESSION** out) {
        *out = nullptr;
        if (n != sizeof kPairIdentity - 1 || std::memcmp(id, kPairIdentity, n) != 0) return 1;
        const std::string c = ((Impl*) SSL_CTX_get_app_data(SSL_get_SSL_CTX(s)))->code();
        if (!c.empty()) *out = psk_session(s, c);
        return 1;   // none: the handshake goes on with certificates, which a machine that is not paired fails
    }
    static int psk_use(SSL* s, const EVP_MD* md, const unsigned char** id, size_t* n, SSL_SESSION** out) {
        *id = (const unsigned char*) kPairIdentity;
        *n = sizeof kPairIdentity - 1;
        *out = psk_session(s, *(const std::string*) SSL_get_app_data(s));
        if (*out != nullptr && md != nullptr && md != SSL_CIPHER_get_handshake_digest(SSL_SESSION_get0_cipher(*out))) {
            SSL_SESSION_free(*out);
            *out = nullptr;
        }
        return *out != nullptr ? 1 : 0;
    }

    CtxPtr context(bool server, bool pairing, std::string& err) {
        CtxPtr c(SSL_CTX_new(server ? TLS_server_method() : TLS_client_method()));
        if (c == nullptr || SSL_CTX_set_min_proto_version(c.get(), TLS1_3_VERSION) != 1 ||
            // both with SHA-256: the pairing code's key is bound to that hash, and is passed over with any other
            SSL_CTX_set_ciphersuites(c.get(), "TLS_AES_128_GCM_SHA256:TLS_CHACHA20_POLY1305_SHA256") != 1 ||
            SSL_CTX_use_certificate(c.get(), cert.get()) != 1 || SSL_CTX_use_PrivateKey(c.get(), key.get()) != 1) {
            err = ssl_error("TLS");
            return nullptr;
        }
        // no resumption: each connection proves its key, and the worker says nothing a waiting host would have to read
        SSL_CTX_set_session_cache_mode(c.get(), SSL_SESS_CACHE_OFF);
        SSL_CTX_set_options(c.get(), SSL_OP_NO_TICKET);
        SSL_CTX_set_num_tickets(c.get(), 0);
        SSL_CTX_set_mode(c.get(), SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
        // one receive for a record, not one for its 5-byte header and one for the rest
        SSL_CTX_set_read_ahead(c.get(), 1);
        SSL_CTX_set_default_read_buffer_len(c.get(), 64u << 10);
        SSL_CTX_set_verify(c.get(), SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, nullptr);
        SSL_CTX_set_cert_verify_callback(c.get(), server ? verify_host : pairing ? verify_none : verify_helper, this);
        SSL_CTX_set_app_data(c.get(), this);
        // a pairing code's PSK is taken as a resumed session, and OpenSSL 3 refuses one on a server that verifies its
        // peer without a session ID context ("session id context uninitialized"; OpenSSL 4.1 does not check it)
        static const unsigned char sid_ctx[] = "icarus";
        if (server && SSL_CTX_set_session_id_context(c.get(), sid_ctx, sizeof sid_ctx - 1) != 1) {
            err = ssl_error("TLS");
            return nullptr;
        }
        if (server) SSL_CTX_set_psk_find_session_callback(c.get(), psk_find);
        if (pairing) SSL_CTX_set_psk_use_session_callback(c.get(), psk_use);
        return c;
    }

    /// Both sides' certificate hash and machine name, over a connection the code made.
    bool tell(TcpSocket& s, std::string& err) const {
        std::string m((const char*) mine.data(), mine.size());
        const std::string name = machine_name();
        m += (char) name.size();
        m += name;
        return s.send_all(m.data(), m.size(), err);
    }
    static bool hear(TcpSocket& s, Sha256Digest& d, std::string& name, std::string& err) {
        uint8_t n = 0;
        if (!s.recv_all(d.data(), d.size(), err) || !s.recv_all(&n, 1, err)) return false;
        name.assign(n, 0);
        if (n > 0 && !s.recv_all(name.data(), n, err)) return false;
        name = clean_name(name);
        return true;
    }
};

Tls::Tls(std::unique_ptr<Impl> i) : i_(std::move(i)) {}
Tls::~Tls() = default;
bool Tls::available() { return true; }

std::shared_ptr<Tls> Tls::open(const fs::path& dir, std::string& err) {
    auto i = std::make_unique<Impl>();
    if (dir.empty()) { err = "no home folder for the link's keys (XESTRATA_NET_DIR)"; return nullptr; }
    i->dir = dir;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir, ec)) { err = "cannot make the folder " + dir.string(); return nullptr; }
#if !defined(_WIN32)
    fs::permissions(dir, fs::perms::owner_all, ec);
#endif
    const fs::path file = dir / "identity.pem";
    if (!fs::exists(file, ec)) {
        KeyPtr k(EVP_EC_gen("P-256"));
        CertPtr c(X509_new());
        X509_NAME* name = c != nullptr ? X509_NAME_new() : nullptr;
        unsigned char serial[8];
        BIO* out = BIO_new(BIO_s_mem());
        bool ok = k != nullptr && c != nullptr && name != nullptr && out != nullptr && RAND_bytes(serial, sizeof serial) == 1;
        if (ok) {
            serial[0] &= 0x7f;
            BIGNUM* n = BN_bin2bn(serial, sizeof serial, nullptr);
            ok = X509_set_version(c.get(), 2) == 1 && BN_to_ASN1_INTEGER(n, X509_get_serialNumber(c.get())) != nullptr &&
                 X509_gmtime_adj(X509_getm_notBefore(c.get()), -86400) != nullptr &&
                 X509_time_adj_ex(X509_getm_notAfter(c.get()), 36500, 0, nullptr) != nullptr &&
                 X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC, (const unsigned char*) "xestrata", -1, -1, 0) == 1 &&
                 X509_set_subject_name(c.get(), name) == 1 && X509_set_issuer_name(c.get(), name) == 1 &&
                 X509_set_pubkey(c.get(), k.get()) == 1 && X509_sign(c.get(), k.get(), EVP_sha256()) > 0 &&
                 PEM_write_bio_PrivateKey(out, k.get(), nullptr, nullptr, 0, nullptr, nullptr) == 1 &&
                 PEM_write_bio_X509(out, c.get()) == 1;
            BN_free(n);
        }
        char* text = nullptr;
        const long n = ok ? BIO_get_mem_data(out, &text) : 0;
        ok = ok && n > 0 && write_private(file, std::string(text, (size_t) n));
        if (text != nullptr && n > 0) OPENSSL_cleanse(text, (size_t) n);
        BIO_free(out);
        X509_NAME_free(name);
        if (!ok) { err = "cannot make this machine's key in " + dir.string() + " (" + ssl_error("TLS") + ")"; return nullptr; }
    }
    BIO* in = BIO_new_file(file.string().c_str(), "rb");
    if (in != nullptr) {
        i->key.reset(PEM_read_bio_PrivateKey(in, nullptr, nullptr, nullptr));
        i->cert.reset(PEM_read_bio_X509(in, nullptr, nullptr, nullptr));
        BIO_free(in);
    }
    if (i->key == nullptr || i->cert == nullptr || !cert_hash(i->cert.get(), i->mine)) {
        err = "cannot read this machine's key " + file.string();
        ERR_clear_error();
        return nullptr;
    }
    i->worker = i->context(true, false, err);
    i->host = i->context(false, false, err);
    if (i->worker == nullptr || i->host == nullptr) return nullptr;
    return std::make_shared<Tls>(std::move(i));
}

bool Tls::connect(TcpSocket& s, int timeout_ms, std::string& err, bool& refused) {
    refused = false;
    if (s.attach(std::make_unique<TlsLayer>(i_->host.get(), s.fd(), false), timeout_ms, err)) return true;
    refused = err != "timed out" && err != "connection closed";
    if (refused) err = "this machine is not paired with it, or its link is not encrypted, or it runs an older version (pair them: icarus-net-worker "
                       "--pair there, icarus-engine --net-pair HOST:PORT here; " + err + ")";
    return false;
}

Tls::Peer Tls::accept(TcpSocket& s, int timeout_ms, std::string& err) {
    auto layer = std::make_unique<TlsLayer>(i_->worker.get(), s.fd(), true);
    SSL* ssl = layer->ssl();
    if (!s.attach(std::move(layer), timeout_ms, err)) return Peer::failed;
    if (SSL_session_reused(ssl) == 0) {   // no pre-shared key: the certificate was asked for and is on the list
        if (SSL_get0_peer_certificate(ssl) == nullptr) { err = "no certificate"; return Peer::failed; }
        return Peer::host;
    }
    // the pre-shared key: this host had the code, which is good once
    s.set_timeout(timeout_ms);
    Sha256Digest theirs;
    std::string name;
    if (!Impl::hear(s, theirs, name, err)) return Peer::failed;
    {
        const std::lock_guard<std::mutex> lock(i_->mu);
        std::error_code ec;
        if (!fs::remove(i_->dir / "pairing", ec) || ec) { err = "the pairing code was used already"; return Peer::failed; }
    }
    if (!i_->add("hosts", theirs, name)) { err = "cannot write the list of hosts"; return Peer::failed; }
    if (!i_->tell(s, err)) return Peer::failed;
    err = name;
    return Peer::paired;
}

bool Tls::offer(int minutes, std::string& code, std::string& err) {
    unsigned char r[kCode];
    if (RAND_bytes(r, sizeof r) != 1) { err = ssl_error("TLS"); return false; }
    std::string c;
    code.clear();
    for (size_t k = 0; k < kCode; ++k) {
        c += kAlphabet[r[k] & 31];
        if (k > 0 && k % 4 == 0) code += '-';
        code += c.back();
    }
    const std::lock_guard<std::mutex> lock(i_->mu);
    if (write_private(i_->dir / "pairing", c + " " + std::to_string((long long) std::time(nullptr) + 60ll * minutes) + "\n"))
        return true;
    err = "cannot write the pairing code into " + i_->dir.string();
    return false;
}

bool Tls::pair(const std::string& host, uint16_t port, const std::string& typed, std::string& helper, std::string& err) {
    std::string code = normal_code(typed);
    if (code.size() != kCode) {
        err = "the code has " + std::to_string(kCode) + " letters and digits, not " + std::to_string(code.size());
        return false;
    }
    const CtxPtr ctx = i_->context(false, true, err);
    TcpSocket s;
    if (ctx == nullptr || !platform::tcp_connect(host, port, s, err)) return false;
    auto layer = std::make_unique<TlsLayer>(ctx.get(), s.fd(), false);
    SSL* ssl = layer->ssl();
    SSL_set_app_data(ssl, &code);
    if (!s.attach(std::move(layer), 5000, err) || SSL_session_reused(ssl) == 0) {
        err = "the helper did not take the code: is it the newest one, not used yet and not older than its time?";
        return false;
    }
    s.set_timeout(10000);
    Sha256Digest theirs;
    std::string name;
    if (!i_->tell(s, err) || !Impl::hear(s, theirs, name, err)) return false;
    if (!i_->add("helpers", theirs, name)) { err = "cannot write the list of helpers"; return false; }
    helper = name;
    return true;
}

size_t Tls::paired_hosts() const {
    const std::lock_guard<std::mutex> lock(i_->mu);
    std::ifstream f(i_->dir / "hosts");
    size_t n = 0;
    for (std::string l; std::getline(f, l);) n += l.size() > 64 ? 1 : 0;
    return n;
}

#else   // no OpenSSL in this build

struct Tls::Impl {};
Tls::Tls(std::unique_ptr<Impl> i) : i_(std::move(i)) {}
Tls::~Tls() = default;
bool Tls::available() { return false; }
std::shared_ptr<Tls> Tls::open(const fs::path&, std::string& err) {
    err = "this build has no OpenSSL, so the link cannot be encrypted";
    return nullptr;
}
bool Tls::connect(platform::TcpSocket&, int, std::string&, bool&) { return false; }
Tls::Peer Tls::accept(platform::TcpSocket&, int, std::string&) { return Peer::failed; }
bool Tls::offer(int, std::string&, std::string&) { return false; }
bool Tls::pair(const std::string&, uint16_t, const std::string&, std::string&, std::string&) { return false; }
size_t Tls::paired_hosts() const { return 0; }

#endif

namespace {
bool split_address(const std::string& address, std::string& host, uint16_t& port) {
    const size_t colon = address.rfind(':');
    const long p = colon == std::string::npos ? 0 : std::strtol(address.c_str() + colon + 1, nullptr, 10);
    if (colon == std::string::npos || colon == 0 || p <= 0 || p > 65535) return false;
    host = address.substr(0, colon);
    port = (uint16_t) p;
    return true;
}
}  // namespace

int net_check_main(const std::string& address) {
    std::string host, err;
    uint16_t port = 0;
    if (!split_address(address, host, port)) { std::fprintf(stderr, "usage: icarus-engine --net-check HOST:PORT\n"); return 2; }
    const auto tls = Tls::open(Tls::default_dir(), err);
    if (tls == nullptr) { std::fprintf(stderr, "icarus: %s\n", err.c_str()); return 1; }
    platform::TcpSocket s;
    if (!platform::tcp_connect(host, port, s, err, 4000)) { std::printf("no answer: %s\n", err.c_str()); return 4; }
    bool refused = false;
    bool ok = tls->connect(s, 5000, err, refused);
    if (ok && s.wait_readable(700)) {   // TLS 1.3: the worker's refusal of this machine comes after our side is done
        char c = 0;
        s.set_timeout(1000);
        ok = s.recv_all(&c, 1, err);
        refused = !ok;
    }
    if (ok) { std::printf("paired\n"); return 0; }
    std::printf("%s: %s\n", refused ? "not paired" : "no answer", err.c_str());
    return refused ? 3 : 4;
}

int net_pair_main(const std::string& address) {
    std::string host;
    uint16_t port = 0;
    if (!split_address(address, host, port)) {
        std::fprintf(stderr, "usage: icarus-engine --net-pair HOST:PORT\n");
        return 2;
    }
    std::string err, code, helper;
    const auto tls = Tls::open(Tls::default_dir(), err);
    if (tls == nullptr) { std::fprintf(stderr, "icarus: %s\n", err.c_str()); return 1; }
    std::printf("The code that `icarus-net-worker --pair` shows on the helper: ");
    std::fflush(stdout);
    if (!std::getline(std::cin, code)) return 1;
    if (!tls->pair(host, port, code, helper, err)) {
        std::fprintf(stderr, "icarus: not paired: %s\n", err.c_str());
        return 1;
    }
    std::printf("paired with %s\n", helper.c_str());
    return 0;
}

}  // namespace strata::core::net

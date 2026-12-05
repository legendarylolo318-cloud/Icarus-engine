// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The image link's protocol: see include/strata/image/net_image.hpp.
#include "strata/image/net_image.hpp"
#include "strata/image/safetensors.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <atomic>
#include <fstream>
#include <mutex>
#include <thread>

namespace strata::image::net {
namespace cn = strata::core::net;
using cn::put;
using cn::put_bytes;
using cn::ByteReader;
using Clock = std::chrono::steady_clock;

namespace {
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr uint32_t kMaxShards = 4096;
constexpr uint32_t kMaxMeta = 1u << 20;
constexpr int64_t kMaxRun = (int64_t) 1 << 32;   // floats in one Run's input or output (16 GiB)
constexpr int kLoadTimeoutMs = 60 * 60 * 1000;    // a Load's answer: shards sent, a model loaded from a disk

void put_info(std::vector<uint8_t>& b, const HelperInfo& i, bool stats) {
    put<uint64_t>(b, i.ram_free);
    put<uint64_t>(b, i.vram_free);
    put<float>(b, i.ram_gbps);
    put<float>(b, i.gpu_gbps);
    put<float>(b, i.stream_gbps);
    put<uint32_t>(b, stats ? 1u : 0u);
}

bool get_info(ByteReader& r, HelperInfo& i) {
    uint32_t flags = 0;
    if (!r.get(i.ram_free) || !r.get(i.vram_free) || !r.get(i.ram_gbps) || !r.get(i.gpu_gbps) || !r.get(i.stream_gbps) ||
        !r.get(flags))
        return false;
    i.stats = (flags & 1u) != 0;
    return true;
}

std::string hex(const platform::Sha256Digest& d) {
    static const char* digits = "0123456789abcdef";
    std::string s;
    for (const uint8_t b : d) { s += digits[b >> 4]; s += digits[b & 15]; }
    return s;
}

/// The SHA-256 of a whole file, read in pieces: a cached shard's check before it is used.
bool file_sha(const std::filesystem::path& p, uint64_t bytes, platform::Sha256Digest& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::vector<char> buf((size_t) 4 << 20);
    platform::Sha256 h;
    uint64_t done = 0;
    while (done < bytes) {
        const size_t k = (size_t) std::min<uint64_t>(buf.size(), bytes - done);
        if (!f.read(buf.data(), (std::streamsize) k)) return false;
        h.update(buf.data(), k);
        done += k;
    }
    if (f.peek() != std::char_traits<char>::eof()) return false;
    out = h.finish();
    return true;
}

std::string json_string(const std::string& s) {
    std::string o = "\"";
    for (const char c : s) {
        const auto u = (unsigned char) c;
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (u < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", u); o += b; }
        else o += c;
    }
    return o + "\"";
}
}  // namespace

const cn::Framer& framer() {
    static const cn::Framer f(kMagic, kVersion, "an Icarus image link");
    return f;
}

// ======================================================= the helper =======================================================

std::string ImageHelper::serve(platform::TcpSocket& s, const std::atomic<bool>& stop) {
    const cn::Framer& f = framer();
    std::vector<uint8_t> in, out;
    std::string err;
    bool greeted = false;
    const auto opened = Clock::now();
    const auto fail = [&](uint32_t tag, const std::string& why) {
        f.send_text(s, (uint16_t) Msg::Error, tag, why);
        return why;
    };
    const auto end = [&](const std::string& why) {
        if (loaded_ && cfg_.release) cfg_.release();
        loaded_ = false;
        return why;
    };
    while (!stop.load()) {
        if (!s.wait_readable(100)) {
            if (greeted || ms_since(opened) < 5000) continue;
            return end("no Hello within 5 s");
        }
        cn::FrameHeader h;
        if (!f.recv(s, h, in, err)) {
            if (err != "connection closed") fail(0, err);
            return end(err);
        }
        const auto type = (Msg) h.type;
        if (type == Msg::Bye) return end("");
        HelperInfo info;
        if (type == Msg::Info || type == Msg::Hello) {
            if (cfg_.info) cfg_.info(info);
            cn::Framer::begin(out);
            put_info(out, info, (bool) cfg_.stats);
            if (!f.send(s, out, (uint16_t) (type == Msg::Info ? Msg::InfoOk : Msg::HelloOk), h.tag, err)) return end(err);
            greeted = greeted || type == Msg::Hello;
            continue;
        }
        if (type == Msg::Ping) {
            if (!cn::answer_ping(f, s, (uint16_t) Msg::Pong, h.tag, in, err)) return end(fail(h.tag, err));
            continue;
        }
        if (type == Msg::Stats && cfg_.stats) {
            const std::string text = cfg_.stats();
            cn::Framer::begin(out);
            put_bytes(out, text.data(), text.size());
            if (!f.send(s, out, (uint16_t) Msg::StatsOk, h.tag, err)) return end(err);
            continue;
        }
        if (!greeted) return end(fail(h.tag, "a Hello comes first"));
        if (type == Msg::Load) {
            if (!load(s, in, h.tag, err)) {
                if (!err.empty() && s.valid()) fail(h.tag, err);
                if (err.rfind("link: ", 0) == 0) return end(err);
            }
            continue;
        }
        if (type == Msg::Release) {
            if (loaded_ && cfg_.release) cfg_.release();
            loaded_ = false;
            cn::Framer::begin(out);
            if (!f.send(s, out, (uint16_t) Msg::ReleaseOk, h.tag, err)) return end(err);
            continue;
        }
        if (type == Msg::Run) {
            ByteReader r{in.data(), in.size()};
            uint32_t stage = 0, meta_n = 0;
            uint8_t wb = 0, zstd = 0;
            uint16_t pad = 0;
            int64_t n_in = 0, n_out = 0;
            const uint8_t* mp = nullptr;
            if (!r.get(stage) || !r.get(wb) || !r.get(zstd) || !r.get(pad) || !r.get(n_in) || !r.get(n_out) ||
                !r.get(meta_n) || meta_n > kMaxMeta || (mp = r.take(meta_n)) == nullptr || n_in < 0 || n_in > kMaxRun ||
                n_out < 0 || n_out > kMaxRun || wb > (uint8_t) cn::Wire::BF16)
                return end(fail(h.tag, "malformed Run"));
            const auto w = (cn::Wire) wb;
            const std::vector<uint8_t> meta(mp, mp + meta_n);
            std::vector<float> x((size_t) n_in), y;
            if (!cn::recv_array(f, s, (uint16_t) Msg::RunIn, x.data(), n_in, w, err)) return end(fail(h.tag, err));
            const auto t0 = Clock::now();
            std::string why;
            if (!cfg_.run || !cfg_.run(stage, meta, x, y, why) || (int64_t) y.size() != n_out) {
                fail(h.tag, why.empty() ? "the stage gave " + std::to_string(y.size()) + " values, not " + std::to_string(n_out) : why);
                continue;
            }
            const double ms = ms_since(t0);
            if (!cn::send_array(f, s, (uint16_t) Msg::RunOut, h.tag, y.data(), n_out, w, zstd != 0, err)) return end(err);
            cn::Framer::begin(out);
            put<double>(out, ms);
            if (!f.send(s, out, (uint16_t) Msg::RunOk, h.tag, err)) return end(err);
            ++runs_;
            continue;
        }
        return end(fail(h.tag, "unknown message " + std::to_string(h.type)));
    }
    return end("stopped");
}

bool ImageHelper::load(platform::TcpSocket& s, const std::vector<uint8_t>& payload, uint32_t tag, std::string& err) {
    const cn::Framer& f = framer();
    err.clear();
    ByteReader r{payload.data(), payload.size()};
    LoadSpec spec;
    uint32_t n = 0;
    const uint8_t* fp = r.take(32);
    if (fp == nullptr || !r.get(spec.kind) || !r.get(spec.layer_begin) || !r.get(spec.layer_end) || !r.get(spec.vram_budget) ||
        !r.get(spec.ram_budget) || !r.get(n) || n == 0 || n > kMaxShards || spec.layer_end < spec.layer_begin) {
        err = "malformed Load";
        return false;
    }
    std::memcpy(spec.model.data(), fp, 32);
    spec.shards.resize(n);
    for (Shard& sh : spec.shards) {
        const uint8_t* id = r.take(32);
        if (id == nullptr || !r.get(sh.bytes)) { err = "malformed Load"; return false; }
        std::memcpy(sh.id.data(), id, 32);
    }
    if (cfg_.cache == nullptr || !cfg_.cache->is_open()) { err = "this helper has no shard cache"; return false; }
    if (loaded_ && cfg_.release) cfg_.release();
    loaded_ = false;
    std::vector<std::filesystem::path> files(n);
    Loaded got;
    std::vector<uint8_t> tx;
    for (uint32_t i = 0; i < n; ++i) {
        const Shard& sh = spec.shards[i];
        std::filesystem::path p = cfg_.cache->path(sh.id);
        if (!p.empty()) {   // every read is compared with its name: a damaged one is fetched again
            platform::Sha256Digest d;
            std::error_code ec;
            if (std::filesystem::file_size(p, ec) == sh.bytes && !ec && file_sha(p, sh.bytes, d) && d == sh.id) {
                files[i] = p;
                continue;
            }
            std::filesystem::remove(p, ec);
            std::fprintf(stderr, "icarus: image helper: a damaged shard in the cache (%s), fetched again\n", hex(sh.id).c_str());
        }
        core::BlobStore::Writer w;
        if (!cfg_.cache->begin_write(sh.id, sh.bytes, w)) {
            err = "the shard cache has no room for " + std::to_string(sh.bytes >> 20) + " MiB";
            return false;
        }
        cn::Framer::begin(tx);
        put<uint32_t>(tx, i);
        std::string e2;
        if (!f.send(s, tx, (uint16_t) Msg::AskBlob, tag, e2)) { err = "link: " + e2; return false; }
        std::string remote;
        if (!cn::recv_array(f, s, (uint16_t) Msg::BlobChunk, (int64_t) sh.bytes, cn::Wire::Raw,
                            [&](int64_t, int64_t count, const void* src) { return w.append(src, (size_t) count); }, e2,
                            nullptr, [&](const cn::FrameHeader& hh, const std::vector<uint8_t>& pl) {
                                if (hh.type == (uint16_t) Msg::Error) remote.assign(pl.begin(), pl.end());
                            })) {
            err = remote.empty() ? "link: " + e2 : "the host: " + remote;
            return false;
        }
        bool mismatch = false;
        if (!w.finish(&mismatch)) {
            err = mismatch ? "a shard the host sent is not the one it named" : "the shard could not be stored";
            return false;
        }
        got.fetched += sh.bytes;
        files[i] = cfg_.cache->path(sh.id);
    }
    if (!cfg_.load) { err = "this helper loads nothing"; return false; }
    if (!cfg_.load(spec, files, got, err)) return false;
    loaded_ = true;
    cn::Framer::begin(tx);
    put<uint64_t>(tx, got.ram_used);
    put<uint64_t>(tx, got.vram_used);
    put<uint32_t>(tx, got.resident);
    put<uint64_t>(tx, got.fetched);
    std::string e2;
    if (!f.send(s, tx, (uint16_t) Msg::LoadOk, tag, e2)) { err = "link: " + e2; return false; }
    return true;
}

// ======================================================== the host ========================================================

bool ImageClient::connect(const std::string& host, uint16_t port, std::shared_ptr<cn::Tls> tls, int timeout_ms,
                          std::string& err, bool& refused) {
    close();
    tls_ = std::move(tls);
    if (!cn::connect_to(host, port, tls_.get(), sock_, timeout_ms, err, refused)) return false;
    cn::Framer::begin(tx_);
    put<uint32_t>(tx_, 0);
    if (!ask(Msg::Hello, tx_, Msg::HelloOk, err)) {
        refused = refused || err.rfind("not paired", 0) == 0 || err.find("bad magic") != std::string::npos;
        close();
        return false;
    }
    ByteReader r{rx_.data(), rx_.size()};
    if (!get_info(r, info_)) { err = "malformed HelloOk"; close(); return false; }
    timeout_.reset();
    sock_.set_timeout(reply_timeout_ms());
    return true;
}

void ImageClient::close() {
    if (sock_.valid()) {
        std::vector<uint8_t> b;
        cn::Framer::begin(b);
        std::string ignored;
        sock_.set_timeout(1000);
        framer().send(sock_, b, (uint16_t) Msg::Bye, 0, ignored);
    }
    sock_.close();
    timeout_.reset();
}

void ImageClient::set_timeout(int ms) {
    fixed_timeout_ms_ = ms > 0 ? ms : 0;
    if (sock_.valid()) sock_.set_timeout(reply_timeout_ms());
}

int ImageClient::reply_timeout_ms() const {
    return fixed_timeout_ms_ > 0 ? fixed_timeout_ms_ : timeout_.timeout_ms();
}

bool ImageClient::ask(Msg q, std::vector<uint8_t>& tx, Msg want, std::string& err) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    cn::FrameHeader h;
    if (!framer().send(sock_, tx, (uint16_t) q, ++tag_, err) || !framer().recv(sock_, h, rx_, err)) return false;
    if (h.type == (uint16_t) Msg::Error) { err = std::string(rx_.begin(), rx_.end()); return false; }
    if (h.type != (uint16_t) want) { err = "an unexpected answer (" + std::to_string(h.type) + ")"; return false; }
    return true;
}

bool ImageClient::measure(cn::LinkSpeed& out, int pings, size_t bytes, std::string& err) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    return cn::measure_link(framer(), sock_, (uint16_t) Msg::Ping, (uint16_t) Msg::Pong, pings, bytes, out, err);
}

bool ImageClient::stats(std::string& out, std::string& err) {
    if (!info_.stats) { err = "this helper gives no load"; return false; }
    cn::Framer::begin(tx_);
    if (!ask(Msg::Stats, tx_, Msg::StatsOk, err)) return false;
    out.assign(rx_.begin(), rx_.end());
    return true;
}

bool ImageClient::load(const LoadSpec& spec, const ShardSource& source, Loaded& out, std::string& err,
                       const std::function<void(uint64_t, uint32_t, uint32_t)>& progress) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    const cn::Framer& f = framer();
    cn::Framer::begin(tx_);
    put_bytes(tx_, spec.model.data(), 32);
    put<uint32_t>(tx_, spec.kind);
    put<uint32_t>(tx_, spec.layer_begin);
    put<uint32_t>(tx_, spec.layer_end);
    put<uint64_t>(tx_, spec.vram_budget);
    put<uint64_t>(tx_, spec.ram_budget);
    put<uint32_t>(tx_, (uint32_t) spec.shards.size());
    for (const Shard& sh : spec.shards) { put_bytes(tx_, sh.id.data(), 32); put<uint64_t>(tx_, sh.bytes); }
    const uint32_t tag = ++tag_;
    if (!f.send(sock_, tx_, (uint16_t) Msg::Load, tag, err)) return false;
    sock_.set_timeout(kLoadTimeoutMs);
    uint64_t sent = 0;
    uint32_t done = 0;
    bool ok = false;
    while (true) {
        cn::FrameHeader h;
        if (!f.recv(sock_, h, rx_, err)) break;
        if (h.type == (uint16_t) Msg::Error) { err = std::string(rx_.begin(), rx_.end()); break; }
        if (h.type == (uint16_t) Msg::LoadOk) {
            ByteReader r{rx_.data(), rx_.size()};
            if (!r.get(out.ram_used) || !r.get(out.vram_used) || !r.get(out.resident) || !r.get(out.fetched)) {
                err = "malformed LoadOk";
                break;
            }
            ok = true;
            break;
        }
        uint32_t i = 0;
        ByteReader r{rx_.data(), rx_.size()};
        if (h.type != (uint16_t) Msg::AskBlob || !r.get(i) || i >= spec.shards.size()) { err = "malformed AskBlob"; break; }
        const uint64_t n = spec.shards[i].bytes;
        std::string why;
        if (!cn::send_array(f, sock_, (uint16_t) Msg::BlobChunk, tag, (int64_t) n, cn::Wire::Raw, false,
                            [&](int64_t first, int64_t count, void* dst) {
                                return source(i, (uint64_t) first, (uint64_t) count, static_cast<uint8_t*>(dst), why);
                            },
                            err)) {
            if (!why.empty()) {   // the source failed: the helper is told, and the link is out of step
                f.send_text(sock_, (uint16_t) Msg::Error, tag, why);
                err = why;
            }
            break;
        }
        sent += n;
        ++done;
        if (progress) progress(sent, done, (uint32_t) spec.shards.size());
    }
    sock_.set_timeout(reply_timeout_ms());
    if (!ok) {   // the helper may be in the middle of a shard: the link is out of step, a new session starts afresh
        if (err.empty()) err = "the load failed";
        sock_.close();
    }
    return ok;
}

bool ImageClient::run(uint32_t stage, const std::vector<uint8_t>& meta, const float* in, int64_t n_in, float* out,
                      int64_t n_out, cn::Wire wire, bool zstd, std::string& err, RunStats* stats) {
    if (!sock_.valid()) { err = "not connected"; return false; }
    sock_.set_timeout(reply_timeout_ms());
    const cn::Framer& f = framer();
    const auto t0 = Clock::now();
    cn::Framer::begin(tx_);
    put<uint32_t>(tx_, stage);
    put<uint8_t>(tx_, (uint8_t) wire);
    put<uint8_t>(tx_, zstd ? 1 : 0);
    put<uint16_t>(tx_, 0);
    put<int64_t>(tx_, n_in);
    put<int64_t>(tx_, n_out);
    put<uint32_t>(tx_, (uint32_t) meta.size());
    put_bytes(tx_, meta.data(), meta.size());
    const uint32_t tag = ++tag_;
    cn::ArrayStats a, b;
    if (!f.send(sock_, tx_, (uint16_t) Msg::Run, tag, err) ||
        !cn::send_array(f, sock_, (uint16_t) Msg::RunIn, tag, in, n_in, wire, zstd, err, &a))
        return false;
    std::string remote;
    if (!cn::recv_array(f, sock_, (uint16_t) Msg::RunOut, out, n_out, wire, err, &b,
                        [&](const cn::FrameHeader& h, const std::vector<uint8_t>& p) {
                            if (h.type == (uint16_t) Msg::Error) remote.assign(p.begin(), p.end());
                        })) {
        if (!remote.empty()) err = "the helper: " + remote;
        return false;
    }
    cn::FrameHeader h;
    if (!f.recv(sock_, h, rx_, err)) return false;
    ByteReader r{rx_.data(), rx_.size()};
    double helper_ms = 0;
    if (h.type != (uint16_t) Msg::RunOk || !r.get(helper_ms)) { err = "malformed RunOk"; return false; }
    const double total_ms = ms_since(t0);
    timeout_.record(total_ms);
    if (stats != nullptr) {
        stats->ms = total_ms;
        stats->send_ms = a.ms;
        stats->recv_ms = b.ms;
        stats->helper_ms = helper_ms;
        stats->sent = a.sent;
        stats->received = b.sent;
    }
    return true;
}

bool ImageClient::release(std::string& err) {
    cn::Framer::begin(tx_);
    return ask(Msg::Release, tx_, Msg::ReleaseOk, err);
}

bool ask_helper(const std::string& host, uint16_t port, cn::Tls* tls, HelperInfo& out, cn::LinkSpeed* link, bool& refused,
                std::string& err) {
    platform::TcpSocket s;
    if (!cn::connect_to(host, port, tls, s, 5000, err, refused)) return false;
    const cn::Framer& f = framer();
    std::vector<uint8_t> tx, rx;
    cn::Framer::begin(tx);
    cn::FrameHeader h;
    if (!f.send(s, tx, (uint16_t) Msg::Info, 1, err) || !f.recv(s, h, rx, err)) {
        refused = refused || err.rfind("not paired", 0) == 0 || err.find("bad magic") != std::string::npos;
        return false;
    }
    ByteReader r{rx.data(), rx.size()};
    if (h.type != (uint16_t) Msg::InfoOk || !get_info(r, out)) {
        err = h.type == (uint16_t) Msg::Error ? std::string(rx.begin(), rx.end()) : "malformed reply to Info";
        return false;
    }
    if (link != nullptr && !cn::measure_link(f, s, (uint16_t) Msg::Ping, (uint16_t) Msg::Pong, 15, (size_t) 8 << 20, *link, err))
        return false;
    cn::Framer::begin(tx);
    f.send(s, tx, (uint16_t) Msg::Bye, 0, err);
    return true;
}

// ======================================================== the shards =======================================================

bool ShardedFile::open(const std::string& path, const std::string& prefix, int layers, std::string& err) {
    try {
        const SafeTensors st(path);
        path_ = path;
        layers_ = layers;
        std::error_code ec;
        file_size_ = std::filesystem::file_size(path, ec);
        file_time_ = (int64_t) std::filesystem::last_write_time(path, ec).time_since_epoch().count();
        {   // the fingerprint: the file's header
            std::ifstream f(path, std::ios::binary);
            std::string h((size_t) st.data_base(), '\0');
            if (!f.read(h.data(), (std::streamsize) h.size())) { err = path + ": cannot read its header"; return false; }
            fingerprint_ = platform::sha256(h.data(), h.size());
        }
        std::string meta;
        for (const auto& [k, v] : st.metadata()) meta += (meta.empty() ? "" : ",") + json_string(k) + ":" + json_string(v);
        // each tensor to its shard, in the file's order
        std::vector<std::vector<std::pair<std::string, const SafeTensor*>>> own((size_t) layers + 1);
        for (const auto& [name, t] : st.tensors()) {
            int shard = 0;
            if (name.rfind(prefix, 0) == 0) {
                const size_t dot = name.find('.', prefix.size());
                const std::string num = name.substr(prefix.size(), dot == std::string::npos ? std::string::npos : dot - prefix.size());
                if (!num.empty() && std::all_of(num.begin(), num.end(), [](char c) { return c >= '0' && c <= '9'; })) {
                    const int l = std::stoi(num);
                    if (l >= layers) { err = path + ": " + name + " is past the model's " + std::to_string(layers) + " layers"; return false; }
                    shard = 1 + l;
                }
            }
            if (t.end < t.begin || t.end > file_size_ - st.data_base()) { err = path + ": " + name + ": data_offsets outside the file"; return false; }
            own[(size_t) shard].emplace_back(name, &t);
        }
        parts_.assign(own.size(), Part{});
        for (size_t i = 0; i < own.size(); ++i) {
            auto& list = own[i];
            std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.second->begin < b.second->begin; });
            std::string json = "{";
            if (!meta.empty()) json += "\"__metadata__\":{" + meta + "}";
            uint64_t off = 0;
            Part& part = parts_[i];
            for (const auto& [name, t] : list) {
                std::string shape;
                for (const int64_t d : t->shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
                const uint64_t n = t->end - t->begin;
                json += (json.size() > 1 ? "," : "") + json_string(name) + ":{\"dtype\":" + json_string(t->dtype) +
                        ",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(off) + "," +
                        std::to_string(off + n) + "]}";
                part.pieces.push_back({st.data_base() + t->begin, n});
                off += n;
            }
            json += "}";
            while ((8 + json.size()) % 8 != 0) json += ' ';   // the data section 8-byte aligned, as safetensors writes it
            const uint64_t hn = json.size();
            part.header.assign(8, '\0');
            std::memcpy(part.header.data(), &hn, 8);
            part.header += json;
            part.data = off;
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

uint64_t ShardedFile::bytes(int shard) const {
    const Part& p = parts_[(size_t) shard];
    return p.header.size() + p.data;
}

bool ShardedFile::read(int shard, uint64_t offset, uint64_t n, uint8_t* dst, std::string& err) const {
    if (shard < 0 || shard >= (int) parts_.size() || offset + n > bytes(shard)) { err = "a read past the shard"; return false; }
    const Part& p = parts_[(size_t) shard];
    const uint64_t hn = p.header.size();
    if (offset < hn) {
        const uint64_t k = std::min<uint64_t>(n, hn - offset);
        std::memcpy(dst, p.header.data() + offset, (size_t) k);
        dst += k;
        offset += k;
        n -= k;
    }
    if (n == 0) return true;
    std::ifstream f(path_, std::ios::binary);
    if (!f) { err = "cannot open " + path_; return false; }
    uint64_t at = hn;   // the data's offset within the shard at the start of each piece
    for (const Piece& piece : p.pieces) {
        if (n == 0) break;
        if (offset < at + piece.bytes) {
            const uint64_t in = offset - at, k = std::min<uint64_t>(n, piece.bytes - in);
            f.seekg((std::streamoff) (piece.src + in));
            if (!f.read(reinterpret_cast<char*>(dst), (std::streamsize) k)) { err = "cannot read " + path_; return false; }
            dst += k;
            offset += k;
            n -= k;
        }
        at += piece.bytes;
    }
    return n == 0 || (err = "a read past the shard", false);
}

bool ShardedFile::hashes(std::vector<platform::Sha256Digest>& out, const std::filesystem::path& cache_dir, std::string& err) const {
    const size_t n = parts_.size();
    out.assign(n, platform::Sha256Digest{});
    std::filesystem::path cached;
    if (!cache_dir.empty()) {
        cached = cache_dir / (hex(fingerprint_) + "-" + std::to_string(file_size_) + "-" + std::to_string(file_time_) + "-" +
                              std::to_string(layers_) + ".shards");
        std::ifstream f(cached, std::ios::binary);
        if (f && f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (n * 32)) &&
            f.peek() == std::char_traits<char>::eof())
            return true;
    }
    // the shards in parallel: the file is read once, at the disk's speed
    const unsigned threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::string first_err;
    std::mutex mu;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            std::vector<uint8_t> buf((size_t) 8 << 20);
            for (size_t i; !failed && (i = next++) < n;) {
                platform::Sha256 h;
                const uint64_t total = bytes((int) i);
                std::string e;
                for (uint64_t o = 0; o < total;) {
                    const uint64_t k = std::min<uint64_t>(buf.size(), total - o);
                    if (!read((int) i, o, k, buf.data(), e)) {
                        failed = true;
                        const std::lock_guard<std::mutex> lock(mu);
                        first_err = e;
                        return;
                    }
                    h.update(buf.data(), (size_t) k);
                    o += k;
                }
                out[i] = h.finish();
            }
        });
    for (std::thread& t : pool) t.join();
    if (failed) { err = first_err; return false; }
    if (!cached.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cache_dir, ec);
        const std::filesystem::path tmp = cached.string() + ".part";
        std::ofstream f(tmp, std::ios::binary);
        if (f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize) (n * 32))) {
            f.close();
            std::filesystem::rename(tmp, cached, ec);
        }
    }
    return true;
}

bool hash_file_cached(const std::string& path, const std::filesystem::path& cache_dir, platform::Sha256Digest& id,
                      uint64_t& size_out, std::string& err) {
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(path, ec);
    if (ec) { err = path + ": cannot stat file"; return false; }
    const int64_t mt = (int64_t) std::filesystem::last_write_time(path, ec).time_since_epoch().count();
    size_out = sz;
    std::filesystem::path cached;
    if (!cache_dir.empty()) {
        platform::Sha256 hk;
        hk.update(path.data(), path.size());
        hk.update(&sz, sizeof sz);
        hk.update(&mt, sizeof mt);
        cached = cache_dir / (hex(hk.finish()) + ".sha");
        std::ifstream cf(cached, std::ios::binary);
        if (cf.read(reinterpret_cast<char*>(id.data()), 32) && cf.peek() == std::char_traits<char>::eof()) return true;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = path + ": cannot open"; return false; }
    platform::Sha256 h;
    std::vector<uint8_t> buf((size_t) 8 << 20);
    for (uint64_t o = 0; o < sz;) {
        const size_t k = (size_t) std::min<uint64_t>(buf.size(), sz - o);
        if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) k)) {
            err = path + ": short read";
            return false;
        }
        h.update(buf.data(), k);
        o += k;
    }
    id = h.finish();
    if (!cached.empty()) {
        std::filesystem::create_directories(cache_dir, ec);
        const std::filesystem::path tmp = cached.string() + ".part";
        std::ofstream cf(tmp, std::ios::binary);
        if (cf.write(reinterpret_cast<const char*>(id.data()), 32)) {
            cf.close();
            std::filesystem::rename(tmp, cached, ec);
        }
    }
    return true;
}

}  // namespace strata::image::net

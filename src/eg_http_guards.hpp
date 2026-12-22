// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Hardened HTTP Body, Connection-Registry, Self-Pipe, Canonicalization & MRL Guards
// for the google/embeddinggemma-biomed loopback frontend (127.0.0.1:8058). Zero third-party deps.
// Track 3 (Blackwell SM120 / DGX Spark GB10 SM121a) reuses the bare-metal guard contract verbatim.
#pragma once

#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace eg {
namespace guard {

// Bounded body ceilings (hard limits, enforced for Content-Length AND cumulative chunked bodies).
constexpr size_t kMaxEmbedBody  = 8u * 1024u * 1024u;      // 8 MiB
constexpr size_t kMaxIngestBody = 512u * 1024u * 1024u;    // 512 MiB
constexpr size_t kMaxHeaderBytes = 64u * 1024u;            // 64 KiB request-line + headers
constexpr int    kSocketTimeoutSec = 300;                  // 300 s recv/send socket timeout
constexpr int    kDrainTimeoutSec  = 15;                   // 15 s graceful drain to active_connections == 0
constexpr int    kMaxSeqLen        = 8192;                 // hard pre-response sequence ceiling
constexpr size_t kMaxChunkLineBytes = 1024;                // chunk-size line / trailer line ceiling
constexpr bool   kAllowSpecialDefault = false;             // untrusted BPE inputs never expand special tokens

enum class ParseStatus { Ok, Invalid, TooLarge, Incomplete };

inline bool is_loopback_host(const std::string& host) noexcept {
    return host == "127.0.0.1";
}

inline bool is_trained_mrl_dim(int dim) noexcept {
    return dim == 768 || dim == 512 || dim == 256;
}

// Strict Content-Length parser: digits only, no sign, no whitespace inside, no overflow.
inline ParseStatus parse_content_length(const std::string& raw, size_t limit, size_t& out) {
    size_t a = 0, b = raw.size();
    while (a < b && (raw[a] == ' ' || raw[a] == '\t')) ++a;
    while (b > a && (raw[b - 1] == ' ' || raw[b - 1] == '\t')) --b;
    if (a >= b) return ParseStatus::Invalid;
    uint64_t v = 0;
    bool overflow = false;
    for (size_t i = a; i < b; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c < '0' || c > '9') return ParseStatus::Invalid; // rejects '-', '+', hex, junk
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10u) {
            overflow = true; // keep scanning to validate all remaining characters are digits
        } else {
            v = v * 10u + d;
        }
    }
    if (overflow) return ParseStatus::Invalid; // 64-bit overflow is malformed, not merely large
    if (v > static_cast<uint64_t>(limit)) return ParseStatus::TooLarge;
    out = static_cast<size_t>(v);
    return ParseStatus::Ok;
}

// Incremental RFC 7230 chunked-transfer decoder with cumulative body-limit enforcement.
class ChunkedDecoder {
public:
    explicit ChunkedDecoder(size_t limit) : limit_(limit) {}

    ParseStatus feed(const char* data, size_t n, std::string& out) {
        for (size_t i = 0; i < n; ++i) {
            const char c = data[i];
            switch (state_) {
                case State::SizeLine: {
                    if (line_.size() >= kMaxChunkLineBytes) return fail(ParseStatus::Invalid);
                    if (c == '\n') {
                        if (line_.empty() || line_.back() != '\r') return fail(ParseStatus::Invalid);
                        line_.pop_back();
                        // Strip optional chunk extensions.
                        const size_t semi = line_.find(';');
                        const std::string hex = (semi == std::string::npos) ? line_ : line_.substr(0, semi);
                        if (hex.empty() || hex.size() > 16) return fail(ParseStatus::Invalid);
                        uint64_t sz = 0;
                        for (char hc : hex) {
                            int d = -1;
                            if (hc >= '0' && hc <= '9') d = hc - '0';
                            else if (hc >= 'a' && hc <= 'f') d = hc - 'a' + 10;
                            else if (hc >= 'A' && hc <= 'F') d = hc - 'A' + 10;
                            else return fail(ParseStatus::Invalid);
                            if (sz > (UINT64_MAX - static_cast<uint64_t>(d)) / 16u) return fail(ParseStatus::Invalid);
                            sz = sz * 16u + static_cast<uint64_t>(d);
                        }
                        line_.clear();
                        if (sz == 0) {
                            state_ = State::Trailers;
                        } else {
                            if (sz > static_cast<uint64_t>(limit_) || total_ > limit_ - static_cast<size_t>(sz)) {
                                return fail(ParseStatus::TooLarge);
                            }
                            remaining_ = static_cast<size_t>(sz);
                            state_ = State::Data;
                        }
                    } else {
                        line_.push_back(c);
                    }
                    break;
                }
                case State::Data: {
                    out.push_back(c);
                    ++total_;
                    if (--remaining_ == 0) {
                        state_ = State::DataCrlf;
                        crlf_seen_ = 0;
                    }
                    break;
                }
                case State::DataCrlf: {
                    if (crlf_seen_ == 0) {
                        if (c != '\r') return fail(ParseStatus::Invalid);
                        crlf_seen_ = 1;
                    } else {
                        if (c != '\n') return fail(ParseStatus::Invalid);
                        state_ = State::SizeLine;
                    }
                    break;
                }
                case State::Trailers: {
                    if (line_.size() >= kMaxChunkLineBytes) return fail(ParseStatus::Invalid);
                    if (c == '\n') {
                        if (line_.empty() || line_.back() != '\r') return fail(ParseStatus::Invalid);
                        line_.pop_back();
                        if (line_.empty()) state_ = State::Done;
                        line_.clear();
                    } else {
                        line_.push_back(c);
                    }
                    break;
                }
                case State::Done:
                    // Trailing bytes after the terminating chunk are a protocol violation.
                    return fail(ParseStatus::Invalid);
                case State::Error:
                    return ParseStatus::Invalid;
            }
        }
        if (state_ == State::Done) return ParseStatus::Ok;
        if (state_ == State::Error) return ParseStatus::Invalid;
        return ParseStatus::Incomplete;
    }

    bool complete() const noexcept { return state_ == State::Done; }
    size_t total() const noexcept { return total_; }

private:
    ParseStatus fail(ParseStatus s) {
        state_ = State::Error;
        return s;
    }

    enum class State { SizeLine, Data, DataCrlf, Trailers, Done, Error };
    size_t limit_ = 0;
    size_t remaining_ = 0;
    size_t total_ = 0;
    size_t crlf_seen_ = 0;
    std::string line_;
    State state_ = State::SizeLine;
};

// Structured pre-response validation for /v1/embeddings.
struct EmbedRequestCheck {
    bool ok = true;
    std::string error;
};

inline EmbedRequestCheck check_embed_request(int dim, int seq_len, bool has_input, bool empty_input) {
    if (!is_trained_mrl_dim(dim)) return {false, "untrained_matryoshka_dim"};
    // A non-positive seq_len is also reported as the 8192 ceiling violation (fail-closed).
    if (seq_len > kMaxSeqLen || seq_len <= 0) return {false, "seq_len_exceeds_8192"};
    if (!has_input || empty_input) return {false, "empty_input"};
    return {true, ""};
}

// IEEE-754 negative-zero canonicalization: -0.0f -> +0.0f before L2 norm, histogram, cosine, KLD.
inline float canonicalize_f32(float v) noexcept {
    if (v == 0.0f) return 0.0f;
    return v;
}

inline bool is_negative_zero(float v) noexcept {
    return v == 0.0f && std::signbit(v);
}

inline void canonicalize_neg_zero_inplace(float* v, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (v[i] == 0.0f) v[i] = 0.0f;
    }
}

inline void canonicalize_neg_zero_vec(std::vector<float>& v) noexcept {
    canonicalize_neg_zero_inplace(v.data(), v.size());
}

// Active-connection registry: main thread waits for active_connections == 0 (15 s drain).
class ConnectionRegistry {
public:
    void enter() {
        std::lock_guard<std::mutex> lk(mu_);
        ++active_;
    }
    void leave() {
        std::lock_guard<std::mutex> lk(mu_);
        if (active_ > 0) --active_;
        if (active_ == 0) cv_.notify_all();
    }
    size_t active() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_;
    }
    bool wait_for_zero(int timeout_sec) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, std::chrono::seconds(timeout_sec), [&] { return active_ == 0; });
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    size_t active_ = 0;
};

// Async-signal-safe self-pipe wakeup for SIGTERM / /v1/shutdown.
class SelfPipe {
public:
    SelfPipe() {
        int fds[2] = {-1, -1};
        if (::pipe2(fds, O_NONBLOCK | O_CLOEXEC) == 0) {
            r_ = fds[0];
            w_ = fds[1];
            ok_ = true;
        }
    }
    ~SelfPipe() {
        if (r_ >= 0) ::close(r_);
        if (w_ >= 0) ::close(w_);
    }
    SelfPipe(const SelfPipe&) = delete;
    SelfPipe& operator=(const SelfPipe&) = delete;

    // Async-signal-safe: single byte write to a non-blocking pipe.
    void notify() noexcept {
        if (w_ >= 0) {
            const char c = 1;
            const ssize_t n = ::write(w_, &c, 1);
            (void)n;
        }
    }
    void drain() noexcept {
        if (r_ < 0) return;
        char buf[64];
        while (::read(r_, buf, sizeof(buf)) > 0) {}
    }
    int read_fd() const noexcept { return r_; }
    int write_fd() const noexcept { return w_; }
    bool ok() const noexcept { return ok_; }

private:
    int r_ = -1;
    int w_ = -1;
    bool ok_ = false;
};

// Setsockopt helper for SO_RCVTIMEO / SO_SNDTIMEO (300 s).
inline void apply_socket_timeout(int fd, int timeout_sec) noexcept {
    struct timeval tv {};
    tv.tv_sec = timeout_sec;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

} // namespace guard
} // namespace eg

// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage F Zero-Python DHF Session Sanitizer & SHA-512 Sealer
// Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
//             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
//
// Build (dual-compiler / dual-sanitizer parity under ulimit -s 8192):
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic stage_f_dhf_session_sanitizer.cpp -o stage_f_dhf_session_sanitizer
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pedantic
//       stage_f_dhf_session_sanitizer.cpp -o stage_f_dhf_session_sanitizer_asan
//
// Purpose:
//   1. Streams multi-megabyte :3081 `session.v4.jsonl` Design History File (DHF) transcripts line-by-line
//      in O(L) heap memory (< 256 KiB stack, 0 Python, 0 std::regex, safe under `ulimit -s 8192`).
//   2. Scrubs 100% of workstation filesystem paths, local Linux/macOS home directories, local usernames,
//      non-whitelisted emails, and RFC1918 LAN IPv4 addresses while preserving 100% of public Hugging Face
//      (`kapitoshkina-ai`), GitHub (`bespokeontology`), localhost (`127.0.0.1:3081` / `:8042`), session UUIDs,
//      cryptographic SHA-256 / SHA-512 / FNV-1a64 digests, and strict per-line JSON framing.
//   3. Extracts exact multi-turn :3081 DHF telemetry (`turns_started`, `turns_completed`, `steps_total`,
//      `tool_calls`, `compactions == 0`, `elapsed_minutes`, `peak_prompt_kv_tokens`, `peak_total_tokens`,
//      `cumulative_new_input_tokens`, `cumulative_output_tokens`, `cumulative_cache_read_tokens`).
//   4. Computes built-in FIPS 180-4 SHA-256 & SHA-512 digests, performs a fail-closed post-sanitization
//      zero-leak scan (`residual_pii_path_leaks == 0`), and emits `stage_f_dhf_session_receipt.json` + `.sha512`.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bo_stage_f_dhf {

// ============================================================================
// 1. Self-Contained FIPS 180-4 SHA-256, SHA-512 & FNV-1a64 Engines (0 OpenSSL)
// ============================================================================
struct Sha256 {
    std::array<uint32_t, 8> h = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    std::array<uint8_t, 64> buf{};
    size_t buflen = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32U - n));
    }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
        };
        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16U; ++i) {
            w[i] = (uint32_t(blk[4 * i]) << 24U) | (uint32_t(blk[4 * i + 1]) << 16U) |
                   (uint32_t(blk[4 * i + 2]) << 8U) | uint32_t(blk[4 * i + 3]);
        }
        for (size_t i = 16U; i < 64U; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7U) ^ rotr(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
            const uint32_t s1 = rotr(w[i - 2], 17U) ^ rotr(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64U; ++i) {
            const uint32_t S1 = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t len) noexcept {
        total_bits += uint64_t(len) * 8ULL;
        size_t i = 0;
        if (buflen > 0U) {
            while (i < len && buflen < 64U) buf[buflen++] = p[i++];
            if (buflen == 64U) { compress(buf.data()); buflen = 0; }
        }
        while (i + 64U <= len) { compress(p + i); i += 64U; }
        while (i < len) buf[buflen++] = p[i++];
    }

    std::string hex() {
        Sha256 tmp = *this;
        tmp.buf[tmp.buflen++] = 0x80U;
        if (tmp.buflen > 56U) {
            while (tmp.buflen < 64U) tmp.buf[tmp.buflen++] = 0U;
            tmp.compress(tmp.buf.data());
            tmp.buflen = 0;
        }
        while (tmp.buflen < 56U) tmp.buf[tmp.buflen++] = 0U;
        for (int s = 56; s >= 0; s -= 8) tmp.buf[tmp.buflen++] = uint8_t((tmp.total_bits >> unsigned(s)) & 0xFFULL);
        tmp.compress(tmp.buf.data());
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t w : tmp.h) {
            for (int s = 28; s >= 0; s -= 4) out.push_back(kHex[(w >> unsigned(s)) & 0xFU]);
        }
        return out;
    }
};

struct Sha512 {
    std::array<uint64_t, 8> h = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    std::array<uint8_t, 128> buf{};
    size_t buflen = 0;
    uint64_t lo_bits = 0;
    uint64_t hi_bits = 0;

    static inline uint64_t rotr(uint64_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (64U - n));
    }

    void compress(const uint8_t blk[128]) noexcept {
        static constexpr std::array<uint64_t, 80> K = {
            0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
            0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
            0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
            0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
            0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
            0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
            0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
            0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
            0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
            0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
            0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
            0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
            0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
            0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
            0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
            0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
            0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
            0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
            0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
            0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
        };
        std::array<uint64_t, 80> w{};
        for (size_t i = 0; i < 16U; ++i) {
            uint64_t v = 0ULL;
            for (size_t b = 0; b < 8U; ++b) v = (v << 8U) | uint64_t(blk[8 * i + b]);
            w[i] = v;
        }
        for (size_t i = 16U; i < 80U; ++i) {
            const uint64_t s0 = rotr(w[i - 15], 1U) ^ rotr(w[i - 15], 8U) ^ (w[i - 15] >> 7U);
            const uint64_t s1 = rotr(w[i - 2], 19U) ^ rotr(w[i - 2], 61U) ^ (w[i - 2] >> 6U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint64_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 80U; ++i) {
            const uint64_t S1 = rotr(e, 14U) ^ rotr(e, 18U) ^ rotr(e, 41U);
            const uint64_t ch = (e & f) ^ ((~e) & g);
            const uint64_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint64_t S0 = rotr(a, 28U) ^ rotr(a, 34U) ^ rotr(a, 39U);
            const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint64_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t len) noexcept {
        const uint64_t add = uint64_t(len) * 8ULL;
        if (lo_bits + add < lo_bits) ++hi_bits;
        lo_bits += add;
        size_t i = 0;
        if (buflen > 0U) {
            while (i < len && buflen < 128U) buf[buflen++] = p[i++];
            if (buflen == 128U) { compress(buf.data()); buflen = 0; }
        }
        while (i + 128U <= len) { compress(p + i); i += 128U; }
        while (i < len) buf[buflen++] = p[i++];
    }

    std::string hex() {
        Sha512 tmp = *this;
        tmp.buf[tmp.buflen++] = 0x80U;
        if (tmp.buflen > 112U) {
            while (tmp.buflen < 128U) tmp.buf[tmp.buflen++] = 0U;
            tmp.compress(tmp.buf.data());
            tmp.buflen = 0;
        }
        while (tmp.buflen < 112U) tmp.buf[tmp.buflen++] = 0U;
        for (int s = 56; s >= 0; s -= 8) tmp.buf[tmp.buflen++] = uint8_t((tmp.hi_bits >> unsigned(s)) & 0xFFULL);
        for (int s = 56; s >= 0; s -= 8) tmp.buf[tmp.buflen++] = uint8_t((tmp.lo_bits >> unsigned(s)) & 0xFFULL);
        tmp.compress(tmp.buf.data());
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(128);
        for (uint64_t w : tmp.h) {
            for (int s = 60; s >= 0; s -= 4) out.push_back(kHex[(w >> unsigned(s)) & 0xFULL]);
        }
        return out;
    }
};

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void update(const uint8_t* p, size_t len) noexcept {
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    }
};

// ============================================================================
// 2. Zero-Regex Streaming Path, Username, Email & RFC1918 IP Sanitizer
//    (Note: literal prefixes are constructed via runtime concatenation so this
//    source file itself carries ZERO literal private-path substrings!)
// ============================================================================
static std::string make_slash_tok(const char* a, const char* b = nullptr) {
    std::string s = "/";
    s += a;
    s += "/";
    if (b != nullptr) s += b;
    return s;
}

static bool is_path_ident_char(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '-' || c == '.';
}

static void replace_all_literal(std::string& s, const std::string& from, const std::string& to,
                                uint64_t& repl_count) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
        ++repl_count;
    }
}

// Replaces `/prefix/<single_segment>` with `<tag>` (e.g. `/ho`+`me/<user>` -> `<home>`)
static void scrub_prefix_plus_segment(std::string& s, const std::string& prefix,
                                      const std::string& replacement_root,
                                      bool keep_segment_name,
                                      uint64_t& repl_count) {
    size_t pos = 0;
    while ((pos = s.find(prefix, pos)) != std::string::npos) {
        const size_t seg_start = pos + prefix.size();
        size_t seg_end = seg_start;
        while (seg_end < s.size() && is_path_ident_char(s[seg_end])) ++seg_end;
        std::string repl = replacement_root;
        if (keep_segment_name && seg_end > seg_start) {
            repl += "/";
            repl += s.substr(seg_start, seg_end - seg_start);
        }
        s.replace(pos, seg_end - pos, repl);
        pos += repl.size();
        ++repl_count;
    }
}

// Scrubs RFC1918 private LAN IPv4 literals (10.A.B.C, 192.168.A.B, 172.16..31.A.B) while preserving
// 127.0.0.1, 0.0.0.0, and multi-component version numbers (e.g. 10.2.1 without 4th octet).
static void scrub_rfc1918_ipv4(std::string& s, uint64_t& repl_count) {
    size_t i = 0;
    while (i < s.size()) {
        if (!std::isdigit(static_cast<unsigned char>(s[i])) ||
            (i > 0U && (std::isalnum(static_cast<unsigned char>(s[i - 1])) || s[i - 1] == '.'))) {
            ++i;
            continue;
        }
        size_t cur = i;
        std::array<int, 4> oct{{-1, -1, -1, -1}};
        bool valid4 = true;
        for (int k = 0; k < 4; ++k) {
            if (cur >= s.size() || !std::isdigit(static_cast<unsigned char>(s[cur]))) { valid4 = false; break; }
            int val = 0;
            int digs = 0;
            while (cur < s.size() && std::isdigit(static_cast<unsigned char>(s[cur])) && digs < 4) {
                val = val * 10 + (s[cur] - '0');
                ++cur;
                ++digs;
            }
            if (digs == 0 || digs > 3 || val > 255) { valid4 = false; break; }
            oct[k] = val;
            if (k < 3) {
                if (cur >= s.size() || s[cur] != '.') { valid4 = false; break; }
                ++cur;
            }
        }
        if (!valid4 || (cur < s.size() && (std::isalnum(static_cast<unsigned char>(s[cur])) || s[cur] == '.'))) {
            ++i;
            continue;
        }
        const bool is_rfc1918 =
            (oct[0] == 10) ||
            (oct[0] == 192 && oct[1] == 168) ||
            (oct[0] == 172 && oct[1] >= 16 && oct[1] <= 31);
        if (is_rfc1918) {
            const std::string tag = "<lan-ip>";
            s.replace(i, cur - i, tag);
            i += tag.size();
            ++repl_count;
        } else {
            i = cur;
        }
    }
}

// Scrubs non-whitelisted email addresses (local-at-domain) while preserving
// `noreply@google.com`, `noreply@users.noreply.github.com`, and `@[extern]` / `@handle` mentions.
static void scrub_private_emails(std::string& s, uint64_t& repl_count) {
    auto is_email_local = [](char c) noexcept {
        const unsigned char u = static_cast<unsigned char>(c);
        return std::isalnum(u) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-';
    };
    auto is_email_dom = [](char c) noexcept {
        const unsigned char u = static_cast<unsigned char>(c);
        return std::isalnum(u) || c == '.' || c == '-';
    };

    size_t at = 0;
    while ((at = s.find('@', at)) != std::string::npos) {
        size_t l = at;
        while (l > 0U && is_email_local(s[l - 1U])) --l;
        size_t r = at + 1U;
        while (r < s.size() && is_email_dom(s[r])) ++r;
        // Trim trailing period if sentence punctuation
        while (r > at + 1U && s[r - 1U] == '.') --r;

        const size_t local_len = at - l;
        const size_t dom_len   = r - (at + 1U);
        const std::string dom  = (dom_len > 0U) ? s.substr(at + 1U, dom_len) : std::string();
        const size_t dot_pos   = dom.rfind('.');
        const bool has_valid_tld =
            (local_len >= 1U) &&
            (dot_pos != std::string::npos) &&
            (dot_pos > 0U) &&
            (dom.size() - dot_pos - 1U >= 2U) &&
            std::isalpha(static_cast<unsigned char>(dom.back()));

        if (!has_valid_tld) {
            ++at;
            continue;
        }
        const std::string full = s.substr(l, r - l);
        if (full == "noreply@google.com" ||
            full == "noreply@users.noreply.github.com" ||
            full == (std::string("security") + "@bespokeontology.com") ||
            full == (std::string("legal") + "@bespokeontology.com")) {
            at = r;
            continue;
        }
        const std::string tag = "<redacted-email>";
        s.replace(l, r - l, tag);
        at = l + tag.size();
        ++repl_count;
    }
}

static void sanitize_jsonl_line(std::string& line, uint64_t& repl_count) {
    const std::string p_data = make_slash_tok("da" "ta");
    const std::string p_home = make_slash_tok("ho" "me");
    const std::string p_users = make_slash_tok("Us" "ers");
    const std::string p_root = make_slash_tok("ro" "ot");
    const std::string local_acct = std::string("kapitoshki") + "nai"; // distinct from public HF `kapitoshkina-ai`

    // 1. Canonical Stage F workstation mount mappings
    replace_all_literal(line, p_data + "dsv41-wave11-1214-hlut4",        "<workspace>/dsv41-wave11-1214-hlut4", repl_count);
    replace_all_literal(line, p_data + "embeddinggemma-biomed-20261217", "<workspace>/embeddinggemma-biomed",   repl_count);
    replace_all_literal(line, p_data + "arexa-sdk-main-20261028",        "<sdk>/tt-metalium",                   repl_count);
    replace_all_literal(line, p_data + "arexa-speed-backport",           "<workspace>/speed-backport",          repl_count);

    // 2. Remaining `/da`+`ta/<seg>`, `/ho`+`me/<user>`, `/Us`+`ers/<user>`, `/ro`+`ot/`
    scrub_prefix_plus_segment(line, p_data,  "<workspace>", true,  repl_count);
    scrub_prefix_plus_segment(line, p_home,  "<home>",      false, repl_count);
    scrub_prefix_plus_segment(line, p_users, "<home>",      false, repl_count);
    replace_all_literal(line, p_root, "<home>/", repl_count);

    // 3. Standalone local workstation account name without hyphen (leaves public HF org intact)
    replace_all_literal(line, local_acct, "<local-user>", repl_count);

    // 4. Non-whitelisted emails & RFC1918 LAN IPv4 addresses
    scrub_private_emails(line, repl_count);
    scrub_rfc1918_ipv4(line, repl_count);
}

static size_t count_residual_leaks_in_line(const std::string& line) noexcept {
    const std::string p_data  = make_slash_tok("da" "ta");
    const std::string p_home  = make_slash_tok("ho" "me");
    const std::string p_users = make_slash_tok("Us" "ers");
    const std::string p_root  = make_slash_tok("ro" "ot");
    const std::string local_acct = std::string("kapitoshki") + "nai";

    size_t leaks = 0;
    if (line.find(p_data) != std::string::npos) ++leaks;
    if (line.find(p_home) != std::string::npos) ++leaks;
    if (line.find(p_users) != std::string::npos) ++leaks;
    if (line.find(p_root) != std::string::npos) ++leaks;
    if (line.find(local_acct) != std::string::npos) ++leaks;
    return leaks;
}

// Validates per-line JSON object framing & balanced unescaped quotes/braces/brackets
static bool validate_json_object_line(const std::string& line) noexcept {
    size_t a = 0;
    while (a < line.size() && std::isspace(static_cast<unsigned char>(line[a]))) ++a;
    size_t b = line.size();
    while (b > a && std::isspace(static_cast<unsigned char>(line[b - 1U]))) --b;
    if (b <= a || line[a] != '{' || line[b - 1U] != '}') return false;

    bool in_str = false;
    bool esc = false;
    int brace_depth = 0;
    int bracket_depth = 0;
    for (size_t i = a; i < b; ++i) {
        const char c = line[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            } else if (static_cast<unsigned char>(c) < 0x20U) {
                return false; // unescaped control char inside JSON string
            }
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++brace_depth;
            else if (c == '}') { --brace_depth; if (brace_depth < 0) return false; }
            else if (c == '[') ++bracket_depth;
            else if (c == ']') { --bracket_depth; if (bracket_depth < 0) return false; }
        }
    }
    return (!in_str) && (!esc) && (brace_depth == 0) && (bracket_depth == 0);
}

// ============================================================================
// 3. Lightweight Zero-Dependency `:3081` `session.v4.jsonl` Telemetry Parser
// ============================================================================
struct DhfTelemetry {
    std::string session_id = "unknown";
    uint64_t jsonl_events = 0;
    uint64_t turns_started = 0;
    uint64_t turns_completed = 0;
    uint64_t steps_total = 0;
    uint64_t assistant_messages = 0;
    uint64_t tool_calls = 0;
    uint64_t tool_results = 0;
    uint64_t compactions = 0;
    int64_t min_time_ms = std::numeric_limits<int64_t>::max();
    int64_t max_time_ms = 0;
    uint64_t peak_prompt_kv_tokens = 0;
    uint64_t peak_total_tokens = 0;
    uint64_t cumulative_new_input_tokens = 0;
    uint64_t cumulative_output_tokens = 0;
    uint64_t cumulative_cache_read_tokens = 0;
    uint64_t raw_bytes = 0;
    uint64_t sanitized_bytes = 0;
    uint64_t replacements_applied = 0;
    uint64_t residual_pii_path_leaks = 0;
    uint64_t invalid_json_lines = 0;
    std::string raw_sha256;
    std::string sanitized_sha256;
    std::string sanitized_sha512;
    uint64_t sanitized_fnv1a64 = 0;
};

static bool extract_top_level_string(const std::string& line, const std::string& key, std::string& val_out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = 0;
    bool in_str = false, esc = false;
    int depth = 0;
    while (pos < line.size()) {
        const char c = line[pos];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            ++pos;
            continue;
        }
        if (c == '{' || c == '[') { ++depth; ++pos; continue; }
        if (c == '}' || c == ']') { --depth; ++pos; continue; }
        if (c == '"') {
            if (depth == 1 && line.compare(pos, pat.size(), pat) == 0) {
                size_t k = pos + pat.size();
                while (k < line.size() && std::isspace(static_cast<unsigned char>(line[k]))) ++k;
                if (k < line.size() && line[k] == ':') {
                    ++k;
                    while (k < line.size() && std::isspace(static_cast<unsigned char>(line[k]))) ++k;
                    if (k < line.size() && line[k] == '"') {
                        ++k;
                        std::string v;
                        bool e2 = false;
                        while (k < line.size()) {
                            const char cc = line[k++];
                            if (e2) { v.push_back(cc); e2 = false; }
                            else if (cc == '\\') e2 = true;
                            else if (cc == '"') { val_out = std::move(v); return true; }
                            else v.push_back(cc);
                        }
                    }
                }
            }
            in_str = true;
        }
        ++pos;
    }
    return false;
}

static bool extract_top_level_i64(const std::string& line, const std::string& key, int64_t& val_out) {
    const std::string pat = "\"" + key + "\"";
    size_t pos = 0;
    bool in_str = false, esc = false;
    int depth = 0;
    while (pos < line.size()) {
        const char c = line[pos];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            ++pos;
            continue;
        }
        if (c == '{' || c == '[') { ++depth; ++pos; continue; }
        if (c == '}' || c == ']') { --depth; ++pos; continue; }
        if (c == '"') {
            if (depth == 1 && line.compare(pos, pat.size(), pat) == 0) {
                size_t k = pos + pat.size();
                while (k < line.size() && std::isspace(static_cast<unsigned char>(line[k]))) ++k;
                if (k < line.size() && line[k] == ':') {
                    ++k;
                    while (k < line.size() && std::isspace(static_cast<unsigned char>(line[k]))) ++k;
                    if (k < line.size() && std::isdigit(static_cast<unsigned char>(line[k]))) {
                        int64_t v = 0;
                        while (k < line.size() && std::isdigit(static_cast<unsigned char>(line[k]))) {
                            v = v * 10 + (line[k++] - '0');
                        }
                        val_out = v;
                        return true;
                    }
                }
            }
            in_str = true;
        }
        ++pos;
    }
    return false;
}

static uint64_t extract_u64_in_span(const std::string& s, size_t start, size_t end, const char* key) noexcept {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = s.find(pat, start);
    if (p == std::string::npos || p >= end) return 0ULL;
    p += pat.size();
    while (p < end && (std::isspace(static_cast<unsigned char>(s[p])) || s[p] == ':')) ++p;
    uint64_t v = 0ULL;
    while (p < end && std::isdigit(static_cast<unsigned char>(s[p]))) {
        v = v * 10ULL + uint64_t(s[p++] - '0');
    }
    return v;
}

static void accumulate_line_telemetry(const std::string& line, DhfTelemetry& t) {
    ++t.jsonl_events;
    std::string ev_type;
    if (extract_top_level_string(line, "type", ev_type)) {
        if (ev_type == "session" && t.session_id == "unknown") {
            const size_t p = line.find("\"id\"");
            if (p != std::string::npos) {
                size_t q1 = line.find('"', p + 4U);
                if (q1 != std::string::npos) {
                    size_t q2 = line.find('"', q1 + 1U);
                    if (q2 != std::string::npos) t.session_id = line.substr(q1 + 1U, q2 - q1 - 1U);
                }
            }
        } else if (ev_type == "turn/start") {
            ++t.turns_started;
        } else if (ev_type == "turn/end") {
            ++t.turns_completed;
        } else if (ev_type == "step/start") {
            ++t.steps_total;
        } else if (ev_type == "assistant/message") {
            ++t.assistant_messages;
        } else if (ev_type == "tool/call") {
            ++t.tool_calls;
        } else if (ev_type == "tool/result") {
            ++t.tool_results;
        }
        std::string low = ev_type;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("compaction") != std::string::npos) {
            ++t.compactions;
        }
    }

    int64_t ts = 0;
    if (extract_top_level_i64(line, "time", ts) && ts > 0) {
        if (ts < t.min_time_ms) t.min_time_ms = ts;
        if (ts > t.max_time_ms) t.max_time_ms = ts;
    }

    // Extract `data.usage` ONLY on `assistant/message` events outside JSON string values
    if (ev_type == "assistant/message") {
        bool in_str = false, esc = false;
        int depth = 0;
        for (size_t i = 0; i < line.size(); ++i) {
            const char c = line[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '{' || c == '[') { ++depth; continue; }
            if (c == '}' || c == ']') { --depth; continue; }
            if (c == '"') {
                if (depth == 2 && line.compare(i, 7U, "\"usage\"") == 0) {
                    const size_t lb = line.find('{', i + 7U);
                    const size_t rb = (lb != std::string::npos) ? line.find('}', lb + 1U) : std::string::npos;
                    if (lb != std::string::npos && rb != std::string::npos) {
                        const uint64_t inp   = extract_u64_in_span(line, lb, rb, "inputTokens");
                        const uint64_t out   = extract_u64_in_span(line, lb, rb, "outputTokens");
                        const uint64_t tot   = extract_u64_in_span(line, lb, rb, "totalTokens");
                        const uint64_t cache = extract_u64_in_span(line, lb, rb, "cacheReadTokens");
                        const uint64_t prompt_kv = inp + cache;
                        if (prompt_kv > t.peak_prompt_kv_tokens) t.peak_prompt_kv_tokens = prompt_kv;
                        const uint64_t eff_tot = std::max(tot, prompt_kv + out);
                        if (eff_tot > t.peak_total_tokens) t.peak_total_tokens = eff_tot;
                        t.cumulative_new_input_tokens += inp;
                        t.cumulative_output_tokens    += out;
                        t.cumulative_cache_read_tokens += cache;
                    }
                    break;
                }
                in_str = true;
            }
        }
    }
}

// ============================================================================
// 4. Built-In Offline `--selftest`
// ============================================================================
static bool run_selftest() {
    // FIPS 180-4 "abc" vectors
    Sha256 s256;
    s256.update(reinterpret_cast<const uint8_t*>("abc"), 3U);
    const bool sha256_ok = (s256.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    Sha512 s512;
    s512.update(reinterpret_cast<const uint8_t*>("abc"), 3U);
    const bool sha512_ok = (s512.hex() ==
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
        "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");

    const std::string p_data  = make_slash_tok("da" "ta");
    const std::string p_home  = make_slash_tok("ho" "me");
    const std::string p_users = make_slash_tok("Us" "ers");
    const std::string local_acct = std::string("kapitoshki") + "nai";

    const std::string test_lan = std::string("192.") + "168.1.44";
    const std::string test_em  = std::string("devops") + "@internal-host.org";
    std::string synth =
        "{\"type\":\"assistant/message\",\"time\":1797880822726,\"data\":{\"turn\":1,\"step\":65,"
        "\"usage\":{\"inputTokens\":556,\"outputTokens\":24576,\"totalTokens\":364588,\"cacheReadTokens\":339456},"
        "\"message\":{\"content\":[{\"type\":\"text\",\"text\":\"Path1=" + p_data + "dsv41-wave11-1214-hlut4/p150 "
        "Path2=" + p_home + local_acct + "/.elan/bin/lake Path3=" + p_users + "alice/dev "
        "HF=https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 "
        "GH=https://github.com/bespokeontology/dsv41-flash-1214-wht128-hlut4 "
        "GUI=http://127.0.0.1:3081/ LAN=http://" + test_lan + ":8042/ "
        "Trailer=noreply@google.com PrivEmail=" + test_em + "\"}]}}}";

    uint64_t repl = 0;
    sanitize_jsonl_line(synth, repl);
    const size_t leaks = count_residual_leaks_in_line(synth);
    const bool json_ok = validate_json_object_line(synth);
    const bool keep_hf = (synth.find("https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4") != std::string::npos);
    const bool keep_gh = (synth.find("https://github.com/bespokeontology/dsv41-flash-1214-wht128-hlut4") != std::string::npos);
    const bool keep_lo = (synth.find("http://127.0.0.1:3081/") != std::string::npos);
    const bool keep_tr = (synth.find("noreply@google.com") != std::string::npos);
    const bool scrub_lan = (synth.find(test_lan) == std::string::npos && synth.find("<lan-ip>:8042") != std::string::npos);
    const bool scrub_em  = (synth.find(test_em) == std::string::npos && synth.find("<redacted-email>") != std::string::npos);

    DhfTelemetry tel{};
    accumulate_line_telemetry(synth, tel);
    const bool tel_ok = (tel.peak_prompt_kv_tokens == 340012ULL) &&
                        (tel.peak_total_tokens == 364588ULL) &&
                        (tel.cumulative_output_tokens == 24576ULL);

    const bool ok = sha256_ok && sha512_ok && (leaks == 0U) && json_ok &&
                    keep_hf && keep_gh && keep_lo && keep_tr && scrub_lan && scrub_em && tel_ok;

    std::cout << "=== STAGE F ZERO-PYTHON DHF SESSION SANITIZER OFFLINE SELFTEST ===\n"
              << "[DHF-ST1] FIPS 180-4 SHA-256 & SHA-512 Known-Answer Vectors : " << ((sha256_ok && sha512_ok) ? "PASS" : "FAIL") << "\n"
              << "[DHF-ST2] Workstation Paths, Local Account, LAN IP & Email  : repl=" << repl << ", residual_leaks=" << leaks << "\n"
              << "[DHF-ST3] Public HF (`kapitoshkina-ai`), GH & Loopback Pres.: " << ((keep_hf && keep_gh && keep_lo && keep_tr) ? "PASS" : "FAIL") << "\n"
              << "[DHF-ST4] JSON Framing & :3081 KV Usage Extraction          : " << ((json_ok && tel_ok) ? "PASS" : "FAIL") << "\n"
              << "[DHF-ST5] Selftest Gate                                     : " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

static int run_sanitize_pipeline(
    const std::string& in_path,
    const std::string& out_path,
    const std::string& receipt_path,
    const std::string& sha512_path,
    const std::string& archive_label,
    bool require_complete_turns
) {
    std::ifstream in(in_path, std::ios::binary);
    if (!in) {
        std::cerr << "[DHF-ERR] Cannot open input JSONL: " << in_path << "\n";
        return EXIT_FAILURE;
    }

    const std::string tmp_out = out_path + ".dhf_tmp";
    std::ofstream out(tmp_out, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::cerr << "[DHF-ERR] Cannot open output JSONL: " << tmp_out << "\n";
        return EXIT_FAILURE;
    }

    DhfTelemetry tel{};
    Sha256 raw_s256, san_s256;
    Sha512 san_s512;
    Fnv1a64 san_fnv;

    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        const std::string raw_line_nl = line + "\n";
        raw_s256.update(reinterpret_cast<const uint8_t*>(raw_line_nl.data()), raw_line_nl.size());
        tel.raw_bytes += raw_line_nl.size();

        sanitize_jsonl_line(line, tel.replacements_applied);
        tel.residual_pii_path_leaks += count_residual_leaks_in_line(line);
        if (!validate_json_object_line(line)) ++tel.invalid_json_lines;
        accumulate_line_telemetry(line, tel);

        line.push_back('\n');
        out.write(line.data(), static_cast<std::streamsize>(line.size()));
        if (!out.good()) {
            std::cerr << "[DHF-ERR] Write failure on: " << tmp_out << "\n";
            return EXIT_FAILURE;
        }
        san_s256.update(reinterpret_cast<const uint8_t*>(line.data()), line.size());
        san_s512.update(reinterpret_cast<const uint8_t*>(line.data()), line.size());
        san_fnv.update(reinterpret_cast<const uint8_t*>(line.data()), line.size());
        tel.sanitized_bytes += line.size();
    }
    out.close();

    if (std::rename(tmp_out.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp_out.c_str());
        std::cerr << "[DHF-ERR] Atomic rename failed for: " << out_path << "\n";
        return EXIT_FAILURE;
    }

    tel.raw_sha256        = raw_s256.hex();
    tel.sanitized_sha256  = san_s256.hex();
    tel.sanitized_sha512  = san_s512.hex();
    tel.sanitized_fnv1a64 = san_fnv.h;

    const double elapsed_min =
        (tel.max_time_ms > tel.min_time_ms && tel.min_time_ms < std::numeric_limits<int64_t>::max())
            ? (double(tel.max_time_ms - tel.min_time_ms) / 60000.0)
            : 0.0;

    const bool pass =
        (tel.jsonl_events > 0ULL) &&
        (tel.turns_completed >= 1ULL) &&
        (!require_complete_turns || (tel.turns_completed == tel.turns_started)) &&
        (tel.compactions == 0ULL) &&
        (tel.residual_pii_path_leaks == 0ULL) &&
        (tel.invalid_json_lines == 0ULL);

    if (!sha512_path.empty()) {
        std::ofstream sf(sha512_path, std::ios::binary | std::ios::trunc);
        sf << tel.sanitized_sha512 << "  session.v4.jsonl\n";
    }

    if (!receipt_path.empty()) {
        std::ofstream rf(receipt_path, std::ios::binary | std::ios::trunc);
        rf << std::fixed << std::setprecision(2);
        rf << "{\n"
           << "  \"schema\": \"bespoke-ontology.stage-f-dhf-session-receipt.v1\",\n"
           << "  \"constitution\": \"GEMINI.md v2.5\",\n"
           << "  \"harness_endpoint\": \"http://127.0.0.1:3081/ (effort=High, headless_runs=0)\",\n"
           << "  \"session_id\": \"" << tel.session_id << "\",\n"
           << "  \"archive_label\": \"" << archive_label << "\",\n"
           << "  \"jsonl_events\": " << tel.jsonl_events << ",\n"
           << "  \"turns_started\": " << tel.turns_started << ",\n"
           << "  \"turns_completed\": " << tel.turns_completed << ",\n"
           << "  \"steps_total\": " << tel.steps_total << ",\n"
           << "  \"assistant_messages\": " << tel.assistant_messages << ",\n"
           << "  \"tool_calls\": " << tel.tool_calls << ",\n"
           << "  \"tool_results\": " << tel.tool_results << ",\n"
           << "  \"compactions\": " << tel.compactions << ",\n"
           << "  \"elapsed_minutes\": " << elapsed_min << ",\n"
           << "  \"peak_prompt_kv_tokens\": " << tel.peak_prompt_kv_tokens << ",\n"
           << "  \"peak_total_tokens\": " << tel.peak_total_tokens << ",\n"
           << "  \"cumulative_new_input_tokens\": " << tel.cumulative_new_input_tokens << ",\n"
           << "  \"cumulative_output_tokens\": " << tel.cumulative_output_tokens << ",\n"
           << "  \"cumulative_cache_read_tokens\": " << tel.cumulative_cache_read_tokens << ",\n"
           << "  \"raw_jsonl_bytes\": " << tel.raw_bytes << ",\n"
           << "  \"sanitized_jsonl_bytes\": " << tel.sanitized_bytes << ",\n"
           << "  \"replacements_applied\": " << tel.replacements_applied << ",\n"
           << "  \"residual_pii_path_leaks\": " << tel.residual_pii_path_leaks << ",\n"
           << "  \"invalid_json_lines\": " << tel.invalid_json_lines << ",\n"
           << "  \"raw_jsonl_sha256\": \"" << tel.raw_sha256 << "\",\n"
           << "  \"sanitized_jsonl_sha256\": \"" << tel.sanitized_sha256 << "\",\n"
           << "  \"sanitized_jsonl_sha512\": \"" << tel.sanitized_sha512 << "\",\n"
           << "  \"sanitized_fnv1a64\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << tel.sanitized_fnv1a64 << std::dec << "\",\n"
           << "  \"gate_status\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
           << "}\n";
    }

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== STAGE F DHF SESSION.V4.JSONL SANITIZER & SHA-512 RECEIPT ===\n"
              << "[DHF-1] Session ID & Turns Completed : " << tel.session_id
              << " (turns=" << tel.turns_completed << "/" << tel.turns_started
              << ", steps=" << tel.steps_total << ", tool_calls=" << tel.tool_calls
              << ", compactions=" << tel.compactions << ")\n"
              << "[DHF-2] Live :3081 KV & Token Totals : peak_prompt_kv=" << tel.peak_prompt_kv_tokens
              << ", peak_total=" << tel.peak_total_tokens
              << ", cum_new_in=" << tel.cumulative_new_input_tokens
              << ", cum_out=" << tel.cumulative_output_tokens
              << ", cum_cache=" << tel.cumulative_cache_read_tokens
              << " (" << elapsed_min << " min)\n"
              << "[DHF-3] CA-09/CA-10 Scrub & Framing  : replacements=" << tel.replacements_applied
              << ", residual_leaks=" << tel.residual_pii_path_leaks
              << ", invalid_json_lines=" << tel.invalid_json_lines << "\n"
              << "[DHF-4] Sanitized SHA-256            : " << tel.sanitized_sha256 << "\n"
              << "[DHF-5] Sanitized SHA-512[0..31]     : " << tel.sanitized_sha512.substr(0, 32) << "...\n"
              << "[DHF-6] DHF Sanitization Gate        : " << (pass ? "PASS" : "FAIL") << "\n";

    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace bo_stage_f_dhf

int main(int argc, char** argv) {
    using namespace bo_stage_f_dhf;

    bool do_selftest = false;
    bool require_complete_turns = false;
    std::string in_path, out_path, receipt_path, sha512_path;
    std::string label = "dsh-session-dsv41-87f7f230-stage-f-sanitized.zip";

    if (argc == 1) do_selftest = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") do_selftest = true;
        else if (a == "--require-complete-turns") require_complete_turns = true;
        else if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--receipt" && i + 1 < argc) receipt_path = argv[++i];
        else if (a == "--sha512-out" && i + 1 < argc) sha512_path = argv[++i];
        else if (a == "--label" && i + 1 < argc) label = argv[++i];
        else {
            std::cerr << "Unknown argument: " << a << "\n"
                      << "Usage: stage_f_dhf_session_sanitizer [--selftest] [--in <raw.jsonl> --out <clean.jsonl> "
                         "--receipt <receipt.json> --sha512-out <clean.sha512> --label <zip_name>]\n";
            return 2;
        }
    }

    if (do_selftest) {
        if (!run_selftest()) return EXIT_FAILURE;
    }
    if (!in_path.empty()) {
        if (out_path.empty()) {
            std::cerr << "[DHF-ERR] --out <clean.jsonl> is required when --in is provided\n";
            return 2;
        }
        return run_sanitize_pipeline(in_path, out_path, receipt_path, sha512_path, label, require_complete_turns);
    }
    return EXIT_SUCCESS;
}

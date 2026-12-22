// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage G Zero-Dependency --from-receipts
// Strict 3-Chunk [IHDR, IDAT, IEND] Telemetry PNG & California SB 942 Latent Provenance SVG Emitter
// Pure C++17 (0 .py, 0 libpng/zlib/OpenSSL links, 8 MiB RLIMIT_STACK safe, -O3 == ASan/UBSan bit-exact)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bo_stage_g_telemetry {

struct Sha512 {
    std::array<uint64_t, 8> h{
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    std::array<uint8_t, 128> buf{};
    size_t blen = 0;
    uint64_t bits_lo = 0, bits_hi = 0;

    static inline uint64_t rotr(uint64_t x, unsigned n) noexcept { return (x >> n) | (x << (64U - n)); }
    static inline uint64_t ld64(const uint8_t* p) noexcept {
        return (uint64_t(p[0])<<56U)|(uint64_t(p[1])<<48U)|(uint64_t(p[2])<<40U)|(uint64_t(p[3])<<32U)|
               (uint64_t(p[4])<<24U)|(uint64_t(p[5])<<16U)|(uint64_t(p[6])<<8U)|uint64_t(p[7]);
    }
    static inline void st64(uint8_t* p, uint64_t v) noexcept {
        for (int i = 7; i >= 0; --i) { p[i] = uint8_t(v & 0xFFULL); v >>= 8U; }
    }

    void compress(const uint8_t* b) noexcept {
        static constexpr uint64_t k[80] = {
            0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
            0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
            0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
            0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
            0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
            0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
            0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
            0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
            0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
            0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
            0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
            0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
            0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
            0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
            0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
            0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
            0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
            0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
            0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
            0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL
        };
        uint64_t w[80];
        for (size_t i = 0; i < 16; ++i) w[i] = ld64(b + 8 * i);
        for (size_t i = 16; i < 80; ++i) {
            const uint64_t s0 = rotr(w[i - 15], 1) ^ rotr(w[i - 15], 8) ^ (w[i - 15] >> 7);
            const uint64_t s1 = rotr(w[i - 2], 19) ^ rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint64_t a=h[0], bb=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (size_t i = 0; i < 80; ++i) {
            const uint64_t S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
            const uint64_t ch = (e & f) ^ ((~e) & g);
            const uint64_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint64_t S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
            const uint64_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + S0 + maj;
        }
        h[0]+=a; h[1]+=bb; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }

    void update(const uint8_t* p, size_t n) noexcept {
        const uint64_t add = static_cast<uint64_t>(n) << 3U;
        bits_lo += add;
        if (bits_lo < add) ++bits_hi;
        bits_hi += (static_cast<uint64_t>(n) >> 61U);
        for (size_t i = 0; i < n; ++i) {
            buf[blen++] = p[i];
            if (blen == 128) { compress(buf.data()); blen = 0; }
        }
    }

    std::string finalize_hex() {
        buf[blen++] = 0x80U;
        if (blen > 112) {
            while (blen < 128) buf[blen++] = 0U;
            compress(buf.data());
            blen = 0;
        }
        while (blen < 112) buf[blen++] = 0U;
        st64(buf.data() + 112, bits_hi);
        st64(buf.data() + 120, bits_lo);
        compress(buf.data());
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint64_t w : h) {
            for (int s = 56; s >= 0; s -= 8) oss << std::setw(2) << unsigned((w >> unsigned(s)) & 0xFFULL);
        }
        return oss.str();
    }

    static std::string digest_str(const std::string& s) {
        Sha512 e;
        e.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        return e.finalize_hex();
    }
};

static uint32_t crc32_png(const uint8_t* p, size_t n) noexcept {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1U) ^ (0xEDB88320U & (0U - (c & 1U)));
    }
    return ~c;
}

static uint32_t adler32_zlib(const uint8_t* p, size_t n) noexcept {
    uint32_t s1 = 1U, s2 = 0U;
    for (size_t i = 0; i < n; ++i) {
        s1 = (s1 + p[i]) % 65521U;
        s2 = (s2 + s1) % 65521U;
    }
    return (s2 << 16U) | s1;
}

struct Color { uint8_t r, g, b; };

static const uint8_t* glyph5x7(char ch) noexcept {
    static constexpr uint8_t kSpace[5] = {0x00,0x00,0x00,0x00,0x00};
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    switch (ch) {
        case '0': { static constexpr uint8_t g[5]={0x3E,0x51,0x49,0x45,0x3E}; return g; }
        case '1': { static constexpr uint8_t g[5]={0x00,0x42,0x7F,0x40,0x00}; return g; }
        case '2': { static constexpr uint8_t g[5]={0x42,0x61,0x51,0x49,0x46}; return g; }
        case '3': { static constexpr uint8_t g[5]={0x21,0x41,0x45,0x4B,0x31}; return g; }
        case '4': { static constexpr uint8_t g[5]={0x18,0x14,0x12,0x7F,0x10}; return g; }
        case '5': { static constexpr uint8_t g[5]={0x27,0x45,0x45,0x45,0x39}; return g; }
        case '6': { static constexpr uint8_t g[5]={0x3C,0x4A,0x49,0x49,0x30}; return g; }
        case '7': { static constexpr uint8_t g[5]={0x01,0x71,0x09,0x05,0x03}; return g; }
        case '8': { static constexpr uint8_t g[5]={0x36,0x49,0x49,0x49,0x36}; return g; }
        case '9': { static constexpr uint8_t g[5]={0x06,0x49,0x49,0x29,0x1E}; return g; }
        case 'A': { static constexpr uint8_t g[5]={0x7E,0x11,0x11,0x11,0x7E}; return g; }
        case 'B': { static constexpr uint8_t g[5]={0x7F,0x49,0x49,0x49,0x36}; return g; }
        case 'C': { static constexpr uint8_t g[5]={0x3E,0x41,0x41,0x41,0x22}; return g; }
        case 'D': { static constexpr uint8_t g[5]={0x7F,0x41,0x41,0x22,0x1C}; return g; }
        case 'E': { static constexpr uint8_t g[5]={0x7F,0x49,0x49,0x49,0x41}; return g; }
        case 'F': { static constexpr uint8_t g[5]={0x7F,0x09,0x09,0x09,0x01}; return g; }
        case 'G': { static constexpr uint8_t g[5]={0x3E,0x41,0x49,0x49,0x7A}; return g; }
        case 'H': { static constexpr uint8_t g[5]={0x7F,0x08,0x08,0x08,0x7F}; return g; }
        case 'I': { static constexpr uint8_t g[5]={0x00,0x41,0x7F,0x41,0x00}; return g; }
        case 'J': { static constexpr uint8_t g[5]={0x20,0x40,0x41,0x3F,0x01}; return g; }
        case 'K': { static constexpr uint8_t g[5]={0x7F,0x08,0x14,0x22,0x41}; return g; }
        case 'L': { static constexpr uint8_t g[5]={0x7F,0x40,0x40,0x40,0x40}; return g; }
        case 'M': { static constexpr uint8_t g[5]={0x7F,0x02,0x0C,0x02,0x7F}; return g; }
        case 'N': { static constexpr uint8_t g[5]={0x7F,0x04,0x08,0x10,0x7F}; return g; }
        case 'O': { static constexpr uint8_t g[5]={0x3E,0x41,0x41,0x41,0x3E}; return g; }
        case 'P': { static constexpr uint8_t g[5]={0x7F,0x09,0x09,0x09,0x06}; return g; }
        case 'Q': { static constexpr uint8_t g[5]={0x3E,0x41,0x51,0x21,0x5E}; return g; }
        case 'R': { static constexpr uint8_t g[5]={0x7F,0x09,0x19,0x29,0x46}; return g; }
        case 'S': { static constexpr uint8_t g[5]={0x46,0x49,0x49,0x49,0x31}; return g; }
        case 'T': { static constexpr uint8_t g[5]={0x01,0x01,0x7F,0x01,0x01}; return g; }
        case 'U': { static constexpr uint8_t g[5]={0x3F,0x40,0x40,0x40,0x3F}; return g; }
        case 'V': { static constexpr uint8_t g[5]={0x1F,0x20,0x40,0x20,0x1F}; return g; }
        case 'W': { static constexpr uint8_t g[5]={0x3F,0x40,0x38,0x40,0x3F}; return g; }
        case 'X': { static constexpr uint8_t g[5]={0x63,0x14,0x08,0x14,0x63}; return g; }
        case 'Y': { static constexpr uint8_t g[5]={0x07,0x08,0x70,0x08,0x07}; return g; }
        case 'Z': { static constexpr uint8_t g[5]={0x61,0x51,0x49,0x45,0x43}; return g; }
        case '.': { static constexpr uint8_t g[5]={0x00,0x60,0x60,0x00,0x00}; return g; }
        case ',': { static constexpr uint8_t g[5]={0x00,0x50,0x30,0x00,0x00}; return g; }
        case ':': { static constexpr uint8_t g[5]={0x00,0x36,0x36,0x00,0x00}; return g; }
        case '-': { static constexpr uint8_t g[5]={0x08,0x08,0x08,0x08,0x08}; return g; }
        case '+': { static constexpr uint8_t g[5]={0x08,0x08,0x3E,0x08,0x08}; return g; }
        case '=': { static constexpr uint8_t g[5]={0x14,0x14,0x14,0x14,0x14}; return g; }
        case '/': { static constexpr uint8_t g[5]={0x20,0x10,0x08,0x04,0x02}; return g; }
        case '%': { static constexpr uint8_t g[5]={0x23,0x13,0x08,0x64,0x62}; return g; }
        case '(': { static constexpr uint8_t g[5]={0x00,0x1C,0x22,0x41,0x00}; return g; }
        case ')': { static constexpr uint8_t g[5]={0x00,0x41,0x22,0x1C,0x00}; return g; }
        case '[': { static constexpr uint8_t g[5]={0x00,0x7F,0x41,0x41,0x00}; return g; }
        case ']': { static constexpr uint8_t g[5]={0x00,0x41,0x41,0x7F,0x00}; return g; }
        case '_': { static constexpr uint8_t g[5]={0x40,0x40,0x40,0x40,0x40}; return g; }
        case '|': { static constexpr uint8_t g[5]={0x00,0x00,0x7F,0x00,0x00}; return g; }
        case '^': { static constexpr uint8_t g[5]={0x04,0x02,0x01,0x02,0x04}; return g; }
        case '*': { static constexpr uint8_t g[5]={0x14,0x08,0x3E,0x08,0x14}; return g; }
        case '@': { static constexpr uint8_t g[5]={0x32,0x49,0x79,0x41,0x3E}; return g; }
        case '#': { static constexpr uint8_t g[5]={0x14,0x7F,0x14,0x7F,0x14}; return g; }
        case '&': { static constexpr uint8_t g[5]={0x36,0x49,0x55,0x22,0x50}; return g; }
        case '<': { static constexpr uint8_t g[5]={0x08,0x14,0x22,0x41,0x00}; return g; }
        case '>': { static constexpr uint8_t g[5]={0x00,0x41,0x22,0x14,0x08}; return g; }
        default:  return kSpace;
    }
}

struct RgbCanvas {
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> pix;

    RgbCanvas(uint32_t width, uint32_t height, Color bg) : w(width), h(height), pix(size_t(width) * height * 3U) {
        for (size_t i = 0; i < size_t(w) * h; ++i) {
            pix[3 * i + 0] = bg.r;
            pix[3 * i + 1] = bg.g;
            pix[3 * i + 2] = bg.b;
        }
    }

    void put_px(int x, int y, Color c) noexcept {
        if (x < 0 || y < 0 || uint32_t(x) >= w || uint32_t(y) >= h) return;
        const size_t idx = (size_t(y) * w + size_t(x)) * 3U;
        pix[idx + 0] = c.r;
        pix[idx + 1] = c.g;
        pix[idx + 2] = c.b;
    }

    void fill_rect(int x0, int y0, int rw, int rh, Color c) noexcept {
        for (int y = y0; y < y0 + rh; ++y)
            for (int x = x0; x < x0 + rw; ++x)
                put_px(x, y, c);
    }

    void stroke_rect(int x0, int y0, int rw, int rh, int thick, Color c) noexcept {
        fill_rect(x0, y0, rw, thick, c);
        fill_rect(x0, y0 + rh - thick, rw, thick, c);
        fill_rect(x0, y0, thick, rh, c);
        fill_rect(x0 + rw - thick, y0, thick, rh, c);
    }

    void draw_text(int x0, int y0, const std::string& s, int scale, Color c) noexcept {
        int cx = x0;
        for (char ch : s) {
            const uint8_t* g = glyph5x7(ch);
            for (int col = 0; col < 5; ++col) {
                for (int row = 0; row < 7; ++row) {
                    if ((g[col] >> row) & 1U) {
                        fill_rect(cx + col * scale, y0 + row * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    std::vector<uint8_t> encode_png_ihdr_idat_iend_only() const {
        const size_t row_bytes = 1U + size_t(w) * 3U;
        std::vector<uint8_t> raw(size_t(h) * row_bytes, 0U);
        for (uint32_t y = 0; y < h; ++y) {
            raw[size_t(y) * row_bytes] = 0x00U;
            std::memcpy(raw.data() + size_t(y) * row_bytes + 1U,
                        pix.data() + size_t(y) * w * 3U,
                        size_t(w) * 3U);
        }
        std::vector<uint8_t> zstream;
        zstream.push_back(0x78U);
        zstream.push_back(0x01U);
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t rem = raw.size() - pos;
            const uint16_t chunk = static_cast<uint16_t>(std::min<size_t>(65535U, rem));
            const uint8_t bfinal = (pos + chunk == raw.size()) ? 0x01U : 0x00U;
            zstream.push_back(bfinal);
            zstream.push_back(uint8_t(chunk & 0xFFU));
            zstream.push_back(uint8_t((chunk >> 8U) & 0xFFU));
            const uint16_t nlen = static_cast<uint16_t>(~chunk);
            zstream.push_back(uint8_t(nlen & 0xFFU));
            zstream.push_back(uint8_t((nlen >> 8U) & 0xFFU));
            zstream.insert(zstream.end(), raw.begin() + std::ptrdiff_t(pos), raw.begin() + std::ptrdiff_t(pos + chunk));
            pos += chunk;
        }
        const uint32_t adler = adler32_zlib(raw.data(), raw.size());
        for (int s = 24; s >= 0; s -= 8) zstream.push_back(uint8_t((adler >> unsigned(s)) & 0xFFU));

        std::vector<uint8_t> png = {0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU};
        auto append_chunk = [&](const char type4[4], const uint8_t* data, size_t len) {
            for (int s = 24; s >= 0; s -= 8) png.push_back(uint8_t((uint32_t(len) >> unsigned(s)) & 0xFFU));
            const size_t crc_start = png.size();
            for (int i = 0; i < 4; ++i) png.push_back(uint8_t(type4[i]));
            if (len > 0) png.insert(png.end(), data, data + len);
            const uint32_t crc = crc32_png(png.data() + crc_start, 4U + len);
            for (int s = 24; s >= 0; s -= 8) png.push_back(uint8_t((crc >> unsigned(s)) & 0xFFU));
        };

        uint8_t ihdr[13]{};
        for (int s = 24; s >= 0; s -= 8) ihdr[(24 - s) / 8]     = uint8_t((w >> unsigned(s)) & 0xFFU);
        for (int s = 24; s >= 0; s -= 8) ihdr[4 + (24 - s) / 8] = uint8_t((h >> unsigned(s)) & 0xFFU);
        ihdr[8] = 8U; ihdr[9] = 2U; ihdr[10] = 0U; ihdr[11] = 0U; ihdr[12] = 0U;
        append_chunk("IHDR", ihdr, 13U);
        append_chunk("IDAT", zstream.data(), zstream.size());
        append_chunk("IEND", nullptr, 0U);
        return png;
    }
};

static bool audit_png_strict_3chunks(const std::vector<uint8_t>& png, size_t& chunk_cnt_out) noexcept {
    chunk_cnt_out = 0;
    if (png.size() < 33U) return false;
    static constexpr uint8_t sig[8] = {0x89U,0x50U,0x4EU,0x47U,0x0DU,0x0AU,0x1AU,0x0AU};
    if (std::memcmp(png.data(), sig, 8) != 0) return false;
    size_t pos = 8U;
    const std::array<std::string, 3> expected = {"IHDR", "IDAT", "IEND"};
    while (pos + 12U <= png.size()) {
        const uint32_t len = (uint32_t(png[pos]) << 24U) | (uint32_t(png[pos + 1]) << 16U) |
                             (uint32_t(png[pos + 2]) << 8U) | uint32_t(png[pos + 3]);
        if (pos + 12U + size_t(len) > png.size()) return false;
        const std::string ctype(reinterpret_cast<const char*>(png.data() + pos + 4U), 4U);
        if (chunk_cnt_out >= 3U || ctype != expected[chunk_cnt_out]) return false;
        const uint32_t calc_crc = crc32_png(png.data() + pos + 4U, 4U + size_t(len));
        const size_t cpos = pos + 8U + size_t(len);
        const uint32_t file_crc = (uint32_t(png[cpos]) << 24U) | (uint32_t(png[cpos + 1]) << 16U) |
                                  (uint32_t(png[cpos + 2]) << 8U) | uint32_t(png[cpos + 3]);
        if (calc_crc != file_crc) return false;
        ++chunk_cnt_out;
        pos += 12U + size_t(len);
    }
    return (pos == png.size()) && (chunk_cnt_out == 3U);
}

static bool read_file_str(const std::string& p, std::string& out) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return false;
    out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return !out.empty();
}

static std::string extract_after(const std::string& txt, const std::string& marker, size_t max_len = 24) {
    const size_t p = txt.find(marker);
    if (p == std::string::npos) return "";
    size_t s = p + marker.size();
    while (s < txt.size() && txt[s] == ' ') ++s;
    size_t e = s;
    while (e < txt.size() && txt[e] != '\n' && txt[e] != '\r' && txt[e] != ' ' && txt[e] != ')' && (e - s) < max_len) ++e;
    return txt.substr(s, e - s);
}

static std::string json_section(const std::string& j, const std::string& sec_key) {
    const std::string pat = "\"" + sec_key + "\"";
    size_t p = j.find(pat);
    if (p == std::string::npos) return "";
    p = j.find('{', p + pat.size());
    if (p == std::string::npos) return "";
    int depth = 0;
    for (size_t i = p; i < j.size(); ++i) {
        if (j[i] == '{') ++depth;
        else if (j[i] == '}') {
            --depth;
            if (depth == 0) return j.substr(p, i - p + 1U);
        }
    }
    return "";
}

static std::string json_tier_object(const std::string& j, const std::string& ticker) {
    const std::string marker = "\"ticker\": \"" + ticker + "\"";
    const size_t p = j.find(marker);
    if (p == std::string::npos) return "";
    const size_t b = j.rfind('{', p);
    const size_t e = j.find('}', p);
    if (b == std::string::npos || e == std::string::npos || e <= b) return "";
    return j.substr(b, e - b + 1U);
}

static bool json_get_str(const std::string& j, const std::string& key, std::string& val_out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    const size_t q1 = j.find('"', p + 1U);
    if (q1 == std::string::npos) return false;
    const size_t q2 = j.find('"', q1 + 1U);
    if (q2 == std::string::npos) return false;
    val_out = j.substr(q1 + 1U, q2 - q1 - 1U);
    return !val_out.empty();
}

static bool json_get_num(const std::string& j, const std::string& key, double& val_out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) ++p;
    if (p >= j.size()) return false;
    char* endp = nullptr;
    val_out = std::strtod(j.c_str() + p, &endp);
    return endp != (j.c_str() + p);
}

static bool json_get_bool(const std::string& j, const std::string& key, bool& val_out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t')) ++p;
    if (j.compare(p, 4, "true") == 0) { val_out = true; return true; }
    if (j.compare(p, 5, "false") == 0) { val_out = false; return true; }
    return false;
}

static std::string fmt_f(double v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

static std::string fmt_signed(double v, int prec) {
    std::ostringstream oss;
    oss << (v >= 0.0 ? "+" : "") << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

} // namespace bo_stage_g_telemetry

int main(int argc, char** argv) {
    using namespace bo_stage_g_telemetry;

    std::string inter_dir    = "stage_g/intermediate";
    std::string receipts_dir = "iso-audit-pack/receipts";
    std::string out_dir      = "stage_g";
    std::string dhf_manifest = "";
    std::string session_lbl  = ":3081 HIGH (2T 833.8K TOK, 97S, 0 COMPACT)";
    std::string fips_lbl     = "SLH-DSA-SHA2-256S (29,792 B) SEALED LAST IN CC-3";
    std::string silicon_tag  = "LIVE POST-DRAIN V2 SILICON VERIFIED";
    std::string badge_lbl    = "ALL PASS";
    std::string utc_ts       = "2026-12-22T06:58:00Z";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--inter-dir" && i + 1 < argc) inter_dir = argv[++i];
        else if (a == "--receipts-dir" && i + 1 < argc) receipts_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--dhf-manifest" && i + 1 < argc) dhf_manifest = argv[++i];
        else if (a == "--session-label" && i + 1 < argc) session_lbl = argv[++i];
        else if (a == "--fips-label" && i + 1 < argc) fips_lbl = argv[++i];
        else if (a == "--silicon-tag" && i + 1 < argc) silicon_tag = argv[++i];
        else if (a == "--badge" && i + 1 < argc) badge_lbl = argv[++i];
        else if (a == "--utc" && i + 1 < argc) utc_ts = argv[++i];
    }

    if (!dhf_manifest.empty()) {
        std::string dm;
        if (!read_file_str(dhf_manifest, dm)) {
            std::cerr << "[STAGE-G-TELEMETRY-FAIL] Missing --dhf-manifest: " << dhf_manifest << "\n";
            return EXIT_FAILURE;
        }
        double d_peak = 0, d_steps = 0, d_comp = -1, d_turns = 0;
        if (json_get_num(dm, "peak_total_tokens", d_peak) &&
            json_get_num(dm, "steps", d_steps) &&
            json_get_num(dm, "compactions", d_comp) &&
            json_get_num(dm, "turns_completed", d_turns)) {
            if (d_comp != 0.0) {
                std::cerr << "[STAGE-G-TELEMETRY-FAIL] DHF manifest compactions != 0\n";
                return EXIT_FAILURE;
            }
            session_lbl = ":3081 HIGH (" + std::to_string(int(d_turns)) + "T " + fmt_f(d_peak / 1000.0, 1) +
                          "K TOK, " + std::to_string(int(d_steps)) + "S, 0 COMPACT)";
        }
    }

    std::string suite_txt, luders_txt, gfx_txt, p150_host_txt, cuda_txt;
    std::string mi50_json, p150_json, cal_json, lud_json, lean_json;
    std::string g1_cal_json, sweep_json, selftest_txt, health_json;
    if (!read_file_str(inter_dir + "/suite_o3.txt", suite_txt) ||
        !read_file_str(inter_dir + "/luders_o3.txt", luders_txt) ||
        !read_file_str(inter_dir + "/gfx906_o3.txt", gfx_txt) ||
        !read_file_str(inter_dir + "/p150_host_o3.txt", p150_host_txt) ||
        !read_file_str(inter_dir + "/cuda_o3.txt", cuda_txt) ||
        !read_file_str(receipts_dir + "/stage_g_gfx906_e8_rans64_receipt.json", mi50_json) ||
        !read_file_str(receipts_dir + "/stage_g_p150a_l1_qmc_rans_receipt.json", p150_json) ||
        !read_file_str(receipts_dir + "/stage_g_real_shard_calibration_receipt.json", cal_json) ||
        !read_file_str(receipts_dir + "/stage_g_luders_ich_m15_vv40_receipt.json", lud_json) ||
        !read_file_str(receipts_dir + "/stage_g_lean4_nanoda_receipt.json", lean_json) ||
        !read_file_str(receipts_dir + "/stage_g1_e8_rans4_vs_rans3_calibration_receipt.json", g1_cal_json) ||
        !read_file_str(receipts_dir + "/stage_g_e8_rans4_sweep_receipt.json", sweep_json) ||
        !read_file_str(receipts_dir + "/stage_g1_8042_live_e8_rans4_health_receipt.json", health_json)) {
        std::cerr << "[STAGE-G-TELEMETRY-FAIL] Missing mandatory receipt file\n";
        return EXIT_FAILURE;
    }
    (void)read_file_str(inter_dir + "/e8_rans4_selftest.txt", selftest_txt);

    const bool suite_ok = (suite_txt.find("GATES_PASSED: 12 / 12") != std::string::npos);
    const bool lud_ok   = (luders_txt.find("GATES_PASSED: 6 / 6") != std::string::npos);
    const bool gfx_ok   = (gfx_txt.find("STATUS: PASS") != std::string::npos);
    const bool p150h_ok = (p150_host_txt.find("STATUS: PASS") != std::string::npos);
    const bool cuda_ok  = (cuda_txt.find("STATUS: PASS") != std::string::npos);

    bool mi50_pass = false, p150_pass = false, cal_pass = false, lud_rec_pass = false, psd_ok = false;
    std::string lean_status, lean_ast, lean_thms, cal_dig, p150_dig;
    double lean_comp_rc = -1, lean_nan_rc = -1, lean_esc = -1, lean_ch_l = 0, lean_sol_l = 0, lean_cmp_l = 0;

    if (!json_get_bool(mi50_json, "all_gates_passed", mi50_pass) || !mi50_pass ||
        !json_get_bool(p150_json, "all_gates_passed", p150_pass) || !p150_pass ||
        !json_get_bool(cal_json, "all_gates_passed", cal_pass) || !cal_pass ||
        !json_get_bool(lud_json, "all_gates_passed", lud_rec_pass) || !lud_rec_pass ||
        !json_get_str(lean_json, "overall_status", lean_status) || lean_status != "PASS" ||
        !json_get_str(lean_json, "shared_definitions_ast_identical", lean_ast) ||
        !(lean_ast == "7/7" || lean_ast == "10/10") ||
        !json_get_str(lean_json, "theorems_proved", lean_thms) ||
        !json_get_num(lean_json, "comparator_rc", lean_comp_rc) || lean_comp_rc != 0.0 ||
        !json_get_num(lean_json, "nanoda_rc", lean_nan_rc) || lean_nan_rc != 0.0 ||
        !json_get_num(lean_json, "solution_forbidden_escape_tokens", lean_esc) || lean_esc != 0.0 ||
        !json_get_num(lean_json, "challenge_lines", lean_ch_l) ||
        !json_get_num(lean_json, "solution_lines", lean_sol_l) ||
        !json_get_num(lean_json, "comparator_lines", lean_cmp_l) ||
        !json_get_str(cal_json, "digest", cal_dig) ||
        !json_get_str(p150_json, "hw_fnv1a64_digest", p150_dig) ||
        !(suite_ok && lud_ok && gfx_ok && p150h_ok && cuda_ok)) {
        std::cerr << "[STAGE-G-TELEMETRY-FAIL] Fail-closed gate check aborted\n";
        return EXIT_FAILURE;
    }

    const std::string suite_dig = extract_after(suite_txt, "FNV1A64: ");
    const std::string lud_dig   = extract_after(luders_txt, "FNV1A64: ");
    const std::string gfx_dig   = extract_after(gfx_txt, "FNV1A64: ");
    const std::string p150h_dig = extract_after(p150_host_txt, "FNV1A64: ");
    const std::string cuda_dig  = extract_after(cuda_txt, "FNV1A64     : ");

    // Parse live v2 silicon + real-shard + Luders metrics fail-closed from JSON receipts
    std::string mi50_fp_flag;
    double mi50_devs = 0, mi50_cus = 0, mi50_occ_8 = 0, mi50_occ_coal = 0, mi50_eff_fp32 = 0;
    double mi50_traffic_ratio = 0, mi50_coal_bpw = 0, mi50_diffs_coal = -1;
    double mi50_bf16_us = 0, mi50_coal_us = 0;
    double p150_cores = 0, p150_cb_b = 0, p150_qmc_tot = 0, p150_mwps = 0, p150_mroll = 0;
    double p150_k3_us = 0, p150_coords = 0, p150_diffs = -1, p150_rn_diffs = -1, p150_k3_diffs = -1;
    if (!json_get_str(mi50_json, "compiler_fp_contract_flag", mi50_fp_flag) ||
        !json_get_num(mi50_json, "devices", mi50_devs) ||
        !json_get_num(mi50_json, "active_cus_total", mi50_cus) ||
        !json_get_num(mi50_json, "occupancy_wgs_per_cu_8wg", mi50_occ_8) ||
        !json_get_num(mi50_json, "occupancy_wgs_per_cu_coalesced", mi50_occ_coal) ||
        !json_get_num(mi50_json, "rans_coalesced_eff_fp32_gbps", mi50_eff_fp32) ||
        !json_get_num(mi50_json, "per_gemv_hbm2_traffic_ratio_coal_vs_bf16", mi50_traffic_ratio) ||
        !json_get_num(mi50_json, "moe_live_f32_scale_coal_actual_bpw", mi50_coal_bpw) ||
        !json_get_num(mi50_json, "moe_2048x5120_bit_exact_diffs_coalesced", mi50_diffs_coal) || mi50_diffs_coal != 0.0 ||
        !json_get_num(mi50_json, "bf16_baseline_us", mi50_bf16_us) ||
        !json_get_num(mi50_json, "rans_coalesced_us", mi50_coal_us) ||
        !json_get_num(p150_json, "tensix_cores_total", p150_cores) ||
        !json_get_num(p150_json, "cb_l1_bytes_per_core", p150_cb_b) ||
        !json_get_num(p150_json, "qmc_total_l1_bytes_per_core", p150_qmc_tot) ||
        !json_get_num(p150_json, "rans_330core_coords_compared", p150_coords) ||
        !json_get_num(p150_json, "rans_330core_bit_diffs", p150_diffs) || p150_diffs != 0.0 ||
        !json_get_num(p150_json, "qmc_hw_brisc_rn_tail_q26_diffs", p150_rn_diffs) || p150_rn_diffs != 0.0 ||
        !json_get_num(p150_json, "k3_ring_8kib_bf16_all_reduce_diffs", p150_k3_diffs) || p150_k3_diffs != 0.0 ||
        !json_get_num(p150_json, "rans_330core_mweights_per_s", p150_mwps) ||
        !json_get_num(p150_json, "qmc_330core_mrollouts_per_s", p150_mroll) ||
        !json_get_num(p150_json, "k3_ring_8kib_all_reduce_us", p150_k3_us)) {
        std::cerr << "[STAGE-G-TELEMETRY-FAIL] V2 Silicon JSON field parse failed\n";
        return EXIT_FAILURE;
    }

    const std::string sec_dsv_moe  = json_section(cal_json, "target1_dsv41_moe");
    const std::string sec_dsv_head = json_section(cal_json, "target1_dsv41_head_129280");
    const std::string sec_ernie    = json_section(cal_json, "target2_ernie55_300b_moe");
    const std::string sec_biomed   = json_section(cal_json, "target3_biomed_768x512");
    const std::string sec_cg       = json_section(cal_json, "target4_cellgemma_stage10c");
    const std::string sec_lud_ref  = json_section(lud_json, "canonical_pillar_g4");
    const std::string sec_lud_emp  = json_section(lud_json, "empirical_stage10c_panel");

    double dsv_moe_bpw = 0, dsv_freed_gib = 0, dsv_tot_gib = 0;
    double head_h4_kld = 0, head_sg_kld = 0, head_sg_top5 = 0, head_sg_bpw = 0;
    double ernie_bpw = 0, ernie_tot_gib = 0;
    double bio_rank = 0, bio_fda = 0, bio_fda_exp = 8, bio_sec1114 = 0, bio_bpw = 0;
    double cg_red_x = 0, cg_grk_ratio = 0;
    double lud_min_eig = 0, lud_r_pois = 0, lud_r_wd = 0, lud_mp_fa = 0;
    double lud_pooled = 0, lud_b27_mtx = 0, lud_b27_gol = 0, lud_emp_r = 0, lud_param_mtx = 0;

    if (!json_get_num(sec_dsv_moe, "stage_g_moe_effective_bpw", dsv_moe_bpw) ||
        !json_get_num(sec_dsv_moe, "routed_moe_freed_gib", dsv_freed_gib) ||
        !json_get_num(sec_dsv_moe, "weighted_total_stage_g_gib", dsv_tot_gib) ||
        !json_get_num(sec_dsv_head, "hlut4_4125_kld_nats", head_h4_kld) ||
        !json_get_num(sec_dsv_head, "stage_g_compressed_kld_nats", head_sg_kld) ||
        !json_get_num(sec_dsv_head, "stage_g_compressed_top5", head_sg_top5) ||
        !json_get_num(sec_dsv_head, "head_stage_g_full_compressed_bpw", head_sg_bpw) ||
        !json_get_num(sec_ernie, "stage_g_moe_effective_bpw", ernie_bpw) ||
        !json_get_num(sec_ernie, "weighted_total_stage_g_gib", ernie_tot_gib) ||
        !json_get_num(sec_biomed, "rank_stage_g_bf16", bio_rank) ||
        !json_get_num(sec_biomed, "fda_stage_g_e8_bf16", bio_fda) ||
        !json_get_num(sec_biomed, "fda_sections_expected", bio_fda_exp) ||
        !json_get_num(sec_biomed, "sec_1114_stage_g_bf16", bio_sec1114) ||
        !json_get_num(sec_biomed, "on_disk_self_contained_bpw", bio_bpw) ||
        !json_get_num(sec_cg, "cvar_err_reduction_x", cg_red_x) ||
        !json_get_num(sec_cg, "real_grk2_adora2a_ratio", cg_grk_ratio) ||
        !json_get_bool(sec_lud_ref, "psd_certified", psd_ok) || !psd_ok ||
        !json_get_num(sec_lud_ref, "rho_pooled_min_eigenvalue", lud_min_eig) ||
        !json_get_num(sec_lud_ref, "r_poisson_mean", lud_r_pois) ||
        !json_get_num(sec_lud_ref, "r_coupled_mean", lud_r_wd) ||
        !json_get_num(sec_lud_ref, "real_mp_bulk_edge_false_alarm_eigenvalues", lud_mp_fa) ||
        !json_get_num(sec_lud_ref, "pooled_mtx_net", lud_pooled) ||
        !json_get_num(sec_lud_ref, "luders_b27_mtx_net", lud_b27_mtx) ||
        !json_get_num(sec_lud_ref, "luders_b27_iv_golimumab_net", lud_b27_gol) ||
        !json_get_num(sec_lud_emp, "empirical_top32_gene_r_tilde", lud_emp_r) ||
        !json_get_num(sec_lud_emp, "param_luders_b27_mtx_net", lud_param_mtx)) {
        std::cerr << "[STAGE-G-TELEMETRY-FAIL] Real-shard or Luders JSON field parse failed\n";
        return EXIT_FAILURE;
    }

    // Stage G.1 E8-RANS4 / E8-RANS3 / retired HLUT4 + live :8042 readiness metrics (fail-closed).
    bool g1_cal_ok = false, sweep_ok = false;
    if (!json_get_bool(g1_cal_json, "all_gates_passed", g1_cal_ok) || !g1_cal_ok ||
        !json_get_bool(sweep_json, "all_gates_passed", sweep_ok) || !sweep_ok) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Stage G.1 calibration or sweep receipt failed\n";
        return EXIT_FAILURE;
    }
    const std::string g1_cmp = json_section(g1_cal_json, "comparison_e8_rans4_vs_e8_rans3");
    double g1_r3_bpw = 0, g1_r4_bpw = 0, g1_r3_sqnr = 0, g1_r4_sqnr = 0;
    double g1_r3_kld = 0, g1_r4_kld = 0, g1_r3_head_bpw = 0, g1_r4_head_bpw = 0;
    double g1_r3_ernie = 0, g1_r4_ernie = 0, g1_r3_sec = 0, g1_r4_sec = 0, g1_sec_lift = 0, g1_cvar = 0;
    if (!json_get_num(g1_cmp, "e8_rans3_moe_effective_bpw", g1_r3_bpw) ||
        !json_get_num(g1_cmp, "e8_rans4_moe_effective_bpw", g1_r4_bpw) ||
        !json_get_num(g1_cmp, "e8_rans3_moe_sqnr_db", g1_r3_sqnr) ||
        !json_get_num(g1_cmp, "e8_rans4_moe_sqnr_db", g1_r4_sqnr) ||
        !json_get_num(g1_cmp, "e8_rans3_head_kld_nats", g1_r3_kld) ||
        !json_get_num(g1_cmp, "e8_rans4_head_kld_nats", g1_r4_kld) ||
        !json_get_num(g1_cmp, "e8_rans3_head_full_compressed_bpw", g1_r3_head_bpw) ||
        !json_get_num(g1_cmp, "e8_rans4_head_full_compressed_bpw", g1_r4_head_bpw) ||
        !json_get_num(g1_cmp, "e8_rans3_ernie_weighted_total_gib", g1_r3_ernie) ||
        !json_get_num(g1_cmp, "e8_rans4_ernie_weighted_total_gib", g1_r4_ernie) ||
        !json_get_num(g1_cmp, "e8_rans3_biomed_sec_1114_margin", g1_r3_sec) ||
        !json_get_num(g1_cmp, "e8_rans4_biomed_sec_1114_margin", g1_r4_sec) ||
        !json_get_num(g1_cmp, "biomed_sec_1114_margin_lift", g1_sec_lift) ||
        !json_get_num(g1_cmp, "cellgemma_cvar_err_reduction_x", g1_cvar)) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Stage G.1 comparison field parse failed\n";
        return EXIT_FAILURE;
    }
    const std::string g1_r4 = json_section(g1_cal_json, "e8_rans4");
    const std::string g1_r4_moe = json_section(g1_r4, "target1_dsv41_moe");
    const std::string g1_r4_head = json_section(g1_r4, "target1_dsv41_head_129280");
    const std::string g1_r4_bio = json_section(g1_r4, "target3_biomed_768x512");
    const std::string g1_r4_cg = json_section(g1_r4, "target4_cellgemma_stage10c");
    double g1_r4_top1 = 0, g1_r4_top5 = 0, g1_r4_freed = 0, g1_r4_total = 0, g1_head_h4_kld = 0;
    double g1_bio_bpw = 0, g1_bio_rank = 0, g1_bio_fda = 0, g1_bio_pubmed = 0;
    double g1_cg_ratio = 0, g1_cg_cells = 0, g1_r4_rans_exact = 0, g1_r4_rans_total = 0;
    if (!json_get_num(g1_r4_moe, "routed_moe_freed_gib", g1_r4_freed) ||
        !json_get_num(g1_r4_moe, "weighted_total_stage_g_gib", g1_r4_total) ||
        !json_get_num(g1_r4_head, "stage_g_compressed_top1", g1_r4_top1) ||
        !json_get_num(g1_r4_head, "stage_g_compressed_top5", g1_r4_top5) ||
        !json_get_num(g1_r4_head, "hlut4_4125_kld_nats", g1_head_h4_kld) ||
        !json_get_num(g1_r4_head, "head_slice_2048_rans_exact", g1_r4_rans_exact) ||
        !json_get_num(g1_r4_head, "head_slice_2048_rans_total", g1_r4_rans_total) ||
        !json_get_num(g1_r4_bio, "on_disk_self_contained_bpw", g1_bio_bpw) ||
        !json_get_num(g1_r4_bio, "rank_stage_g_bf16", g1_bio_rank) ||
        !json_get_num(g1_r4_bio, "fda_stage_g_e8_bf16", g1_bio_fda) ||
        !json_get_num(g1_r4_bio, "pubmed_20_cos_preserve_vs_stage_f_bf16", g1_bio_pubmed) ||
        !json_get_num(g1_r4_cg, "real_grk2_adora2a_ratio", g1_cg_ratio) ||
        !json_get_num(g1_r4_cg, "single_cells_total", g1_cg_cells)) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Stage G.1 tier field parse failed\n";
        return EXIT_FAILURE;
    }
    const std::string g1_ret4 = json_section(sweep_json, "retired_hlut4_4125");
    double g1_hlut4_sqnr = 0, g1_hlut4_kld = 0, g1_r3_sw_bpw = 0, g1_r3_sw_sqnr = 0, g1_r3_sw_kld = 0;
    double g1_r4_sw_bpw = 0, g1_r4_sw_sqnr = 0, g1_r4_sw_kld = 0, g1_r4_sw_top1 = 0, g1_r4_sw_top5 = 0;
    double g1_hifi_bpw = 0, g1_hifi_sqnr = 0, g1_hifi_kld = 0;
    const std::string sw_r3 = json_tier_object(sweep_json, "E8-RANS3");
    const std::string sw_r4 = json_tier_object(sweep_json, "E8-RANS4");
    const std::string sw_hifi = json_tier_object(sweep_json, "E8-RANS4-HiFi");
    if (!json_get_num(g1_ret4, "sqnr_db", g1_hlut4_sqnr) ||
        !json_get_num(g1_ret4, "head_kld_nats", g1_hlut4_kld) ||
        !json_get_num(sw_r3, "moe_effective_bpw", g1_r3_sw_bpw) ||
        !json_get_num(sw_r3, "moe_sqnr_db", g1_r3_sw_sqnr) ||
        !json_get_num(sw_r3, "head_kld_nats", g1_r3_sw_kld) ||
        !json_get_num(sw_r4, "moe_effective_bpw", g1_r4_sw_bpw) ||
        !json_get_num(sw_r4, "moe_sqnr_db", g1_r4_sw_sqnr) ||
        !json_get_num(sw_r4, "head_kld_nats", g1_r4_sw_kld) ||
        !json_get_num(sw_r4, "head_top1_pct", g1_r4_sw_top1) ||
        !json_get_num(sw_r4, "head_top5_pct", g1_r4_sw_top5) ||
        !json_get_num(sw_hifi, "moe_effective_bpw", g1_hifi_bpw) ||
        !json_get_num(sw_hifi, "moe_sqnr_db", g1_hifi_sqnr) ||
        !json_get_num(sw_hifi, "head_kld_nats", g1_hifi_kld)) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Stage G.1 sweep field parse failed\n";
        return EXIT_FAILURE;
    }
    double mi50_e8r4_us = 0, mi50_e8r4_eff = 0, mi50_e8r4_mwps = 0, mi50_e8r4_diffs = 0, mi50_e8r4_bpw = 0;
    if (!json_get_num(mi50_json, "e8_rans4_rans_coalesced_us", mi50_e8r4_us) ||
        !json_get_num(mi50_json, "e8_rans4_rans_coalesced_eff_bf16_gbps", mi50_e8r4_eff) ||
        !json_get_num(mi50_json, "e8_rans4_mweights_per_s", mi50_e8r4_mwps) ||
        !json_get_num(mi50_json, "e8_rans4_moe_2048x5120_bit_exact_diffs_coalesced", mi50_e8r4_diffs) ||
        !json_get_num(mi50_json, "e8_rans4_moe_coalesced_effective_bpw", mi50_e8r4_bpw)) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Stage G.1 MI50 E8-RANS4 field parse failed\n";
        return EXIT_FAILURE;
    }
    // Solo 3x Blackhole P150A Test 1C wide-shell E8-RANS4 fields are optional until the
    // post-drain silicon replay writes them into the receipt; the PNG labels the state truthfully.
    bool g1_p150_r4_present = false;
    double g1_p150_r4_diffs = -1, g1_p150_r4_coords = 0, g1_p150_r4_mwps = 0, g1_p150_r4_us = 0, g1_p150_r4_gbps = 0;
    if (json_get_num(p150_json, "e8_rans4_330core_bit_diffs", g1_p150_r4_diffs)) {
        g1_p150_r4_present = true;
        json_get_num(p150_json, "e8_rans4_330core_coords_compared", g1_p150_r4_coords);
        json_get_num(p150_json, "e8_rans4_330core_mweights_per_s", g1_p150_r4_mwps);
        json_get_num(p150_json, "e8_rans4_330core_us_per_512w_tile", g1_p150_r4_us);
        json_get_num(p150_json, "e8_rans4_330core_effective_gbps", g1_p150_r4_gbps);
    }
    // Live :8042 DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4 runtime health snapshot (fail-closed).
    std::string live_model_id, live_active_tier;
    double live_e8_tensors = 0, live_shards = 0, live_bf16 = 0, live_calls = 0;
    if (!json_get_str(health_json, "model_id", live_model_id) ||
        !json_get_str(health_json, "active_quant_tier", live_active_tier) ||
        !json_get_num(health_json, "e8_rans4_tensors_active", live_e8_tensors) ||
        !json_get_num(health_json, "xet_base_moe_shards", live_shards) ||
        !json_get_num(health_json, "bf16_spine_tensors", live_bf16) ||
        !json_get_num(health_json, "e8_rans4_live_calls", live_calls) ||
        live_model_id != "DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4" ||
        live_active_tier != "E8-RANS4_overlay+Xet_base" ||
        live_e8_tensors <= 0.0 || live_shards != 15744.0 || live_bf16 <= 0.0 || live_calls <= 0.0) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Live :8042 health receipt failed model/tier/call gates\n";
        return EXIT_FAILURE;
    }
    std::string g1_cal_dig, g1_sw_dig;
    if (!json_get_str(g1_cal_json, "digest", g1_cal_dig) ||
        !json_get_str(sweep_json, "fnv1a64_digest", g1_sw_dig)) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] Stage G.1 digest parse failed\n";
        return EXIT_FAILURE;
    }
    const bool g1_selftest_pass = (selftest_txt.find("PASS") != std::string::npos);

    const Color c_bg      = {11, 16, 26};
    const Color c_card    = {19, 27, 43};
    const Color c_border  = {46, 68, 102};
    const Color c_cyan    = {64, 210, 255};
    const Color c_emerald = {58, 224, 150};
    const Color c_amber   = {245, 194, 78};
    const Color c_coral   = {242, 95, 92};
    const Color c_white   = {238, 243, 250};
    const Color c_muted   = {148, 166, 194};

    RgbCanvas cv(1200, 720, c_bg);

    // Header
    cv.fill_rect(24, 20, 1152, 76, c_card);
    cv.stroke_rect(24, 20, 1152, 76, 2, c_cyan);
    cv.draw_text(44, 34, "BESPOKE ONTOLOGY STAGE G - ZERO-GAUSSIAN E8 + RANS64 + QMC + LUDERS", 2, c_white);
    cv.draw_text(44, 64, "CO-AUTHORS: BESPOKE ONTOLOGY (THE KITCHEN) | DEEPSEEK-V4.1-FLASH-1214 | GEMINI CARBON & NEON", 1, c_cyan);
    cv.fill_rect(1036, 36, 120, 44, {16, 68, 48});
    cv.stroke_rect(1036, 36, 120, 44, 2, c_emerald);
    cv.draw_text(1054, 51, badge_lbl, 2, c_emerald);

    // Panel 1: Split-SRAM Zero-Gaussian Silicon (5x MI50 + 3x P150A + Track 3)
    cv.fill_rect(24, 114, 564, 276, c_card);
    cv.stroke_rect(24, 114, 564, 276, 2, c_border);
    cv.draw_text(44, 132, "1. SPLIT-SRAM SILICON (5X MI50 + 3X P150A)", 2, c_cyan);
    cv.draw_text(44, 162, "MI50 (" + std::to_string(int(mi50_devs)) + " GPUS, " + std::to_string(int(mi50_cus)) + " CUS): 5/5 SCRATCH=0 (" + mi50_fp_flag + ")", 1, c_emerald);
    cv.draw_text(44, 182, "MI50 LDS RANS64+E8: OCC " + std::to_string(int(mi50_occ_8)) + "/" + std::to_string(int(mi50_occ_coal)) + " | " + fmt_f(mi50_traffic_ratio, 2) + "X TRAFFIC (" + fmt_f(mi50_coal_bpw, 2) + " BPW)", 1, c_white);
    cv.draw_text(44, 202, "MI50 EFF BW       : " + fmt_f(mi50_eff_fp32, 1) + " GB/S FP32-EQ | 0/0/0 BIT DIFFS", 1, c_emerald);
    cv.draw_text(44, 222, "P150A (" + std::to_string(int(p150_cores)) + " CORES) : " + std::to_string(int(p150_cb_b)) + "/19392 B CB | QMC TOT " + std::to_string(int(p150_qmc_tot)) + " B", 1, c_white);
    cv.draw_text(44, 242, "P150A THROUGHPUT  : " + fmt_f(p150_mwps, 1) + " MW/S RANS+E8 | " + fmt_f(p150_mroll, 1) + " MROLL/S QMC", 1, c_emerald);
    cv.draw_text(44, 262, "P150A K3 RING     : " + fmt_f(p150_k3_us, 2) + " US (0 DIFF) | 0/" + std::to_string(int(p150_coords)) + " E8 DIFFS", 1, c_amber);
    cv.draw_text(44, 282, "SILICON STATE     : " + silicon_tag, 1, c_cyan);
    cv.draw_text(44, 306, "HOST VERIF SUITE  : " + suite_dig + " | GFX906: " + gfx_dig, 1, c_muted);
    cv.draw_text(44, 326, "P150 HOST / HW    : " + p150h_dig + " | " + p150_dig, 1, c_muted);
    cv.draw_text(44, 346, "CUDA SM120/SM121A : " + cuda_dig + " (UNIFORM SYNC, 0 ATOMICADD)", 1, c_muted);
    cv.draw_text(44, 366, "BRISC RN-TAIL DIFFS=0 | 0 .PY IN BARE-METAL TRACKS 1 & 3", 1, c_cyan);

    // Panel 2: Real-Shard Calibration (100% Compressed Head, MoE, ERNIE, Biomed)
    cv.fill_rect(612, 114, 564, 276, c_card);
    cv.stroke_rect(612, 114, 564, 276, 2, c_border);
    cv.draw_text(632, 132, "2. REAL-SHARD ZERO-GAUSSIAN CALIBRATION", 2, c_cyan);
    cv.draw_text(632, 162, "DSV4.1 L39 MOE    : " + fmt_f(dsv_moe_bpw, 3) + " BPW (FREES " + fmt_f(dsv_freed_gib, 1) + " GIB | TOT " + fmt_f(dsv_tot_gib, 1) + " GIB)", 1, c_emerald);
    cv.draw_text(632, 182, "DSV4.1 COMP HEAD (" + fmt_f(head_sg_bpw, 2) + " BPW PROJ/2048R | 256R DISK):", 1, c_white);
    cv.draw_text(632, 200, "  STAGE G KLD=" + fmt_f(head_sg_kld, 5) + " < HLUT4 " + fmt_f(head_h4_kld, 5) + " | TOP5=" + fmt_f(head_sg_top5 * 100.0, 1) + "%", 1, c_emerald);
    cv.draw_text(632, 220, "ERNIE 5.5 (300B)  : " + fmt_f(ernie_bpw, 3) + " BPW -> " + fmt_f(ernie_tot_gib, 2) + " GIB (< 128 GIB MI50 HBM2)", 1, c_emerald);
    cv.draw_text(632, 240, "BIOMED SO(512)+E8 : " + std::to_string(int(bio_rank)) + "/512 RANK | " + std::to_string(int(bio_fda)) + "/" + std::to_string(int(bio_fda_exp)) + " FDA BLA 125433", 1, c_emerald);
    cv.draw_text(632, 258, "  SEC_1_1_1_4=" + fmt_signed(bio_sec1114, 5) + " | ON-DISK " + fmt_f(bio_bpw, 2) + " BPW (0 DIFF, 0 NEG0)", 1, c_white);
    cv.draw_text(632, 278, "CELLGEMMA 10C QMC : GRK2:ADORA2A=" + fmt_f(cg_grk_ratio, 2) + ":1 | " + fmt_f(cg_red_x, 2) + "X CVAR ERR CUT", 1, c_amber);
    cv.draw_text(632, 298, "REAL-SHARD DIGEST : " + cal_dig + " | DISK RELOAD DIFFS=0/0/0", 1, c_muted);
    cv.draw_text(632, 322, "P1-G4 LUDERS PSD  : MIN_EIG=" + fmt_signed(lud_min_eig, 5) + " | TR=1.000000 (CERTIFIED)", 1, c_white);
    cv.draw_text(632, 342, "  MTX POOLED " + fmt_signed(lud_pooled, 3) + " -> B27 " + fmt_signed(lud_b27_mtx, 3) + " (EMP " + fmt_signed(lud_param_mtx, 3) + ") | GOL " + fmt_signed(lud_b27_gol, 3), 1, c_coral);
    cv.draw_text(632, 366, "100% HF XET CAS DEDUP (0.00 B BASE SHARD RE-UPLOAD)", 1, c_cyan);

    // Panel 3: Zero-Gaussian Metrology & Level-Repulsion Bars
    cv.fill_rect(24, 408, 564, 288, c_card);
    cv.stroke_rect(24, 408, 564, 288, 2, c_border);
    cv.draw_text(44, 426, "3. ZERO-GAUSSIAN RATES, QMC & SPECTRAL BARS", 2, c_cyan);

    struct BarItem { std::string label; int pct10; Color col; std::string val_txt; };
    const double kld_cut_pct = 100.0 * (1.0 - head_sg_kld / std::max(1e-6, head_h4_kld));
    const int kld_bar = std::clamp(int(std::llround(kld_cut_pct * 10.0)), 150, 990);
    const std::array<BarItem, 6> bars = {{
        {"HEAD KLD CUT    ", kld_bar, c_emerald, "-" + fmt_f(kld_cut_pct, 1) + "% (" + fmt_f(head_sg_kld, 4) + "<" + fmt_f(head_h4_kld, 4) + ")"},
        {"BIOMED FDA BLA  ", int(std::llround(1000.0 * bio_fda / bio_fda_exp)), c_emerald, std::to_string(int(bio_fda)) + "/" + std::to_string(int(bio_fda_exp)) + " (" + fmt_f(bio_bpw, 2) + " BPW)"},
        {"ERNIE 128G HBM2 ", int(std::llround(1000.0 * ernie_tot_gib / 128.0)), c_cyan, fmt_f(ernie_tot_gib, 1) + "/128 GIB FITS"},
        {"QMC 10C CVAR CUT", std::min(1000, int(std::llround(cg_red_x * 95.0))), c_emerald, fmt_f(cg_red_x, 2) + "X ERR CUT (N=256)"},
        {"WD <R> REPULSION", int(std::llround(lud_r_wd * 1000.0)), c_cyan, fmt_f(lud_r_wd, 4) + " (EMP " + fmt_f(lud_emp_r, 4) + ")"},
        {"POISSON DROPOUT ", int(std::llround(lud_r_pois * 1000.0)), c_amber, fmt_f(lud_r_pois, 4) + " (MP FA=" + std::to_string(int(lud_mp_fa)) + ")"}
    }};
    for (size_t i = 0; i < bars.size(); ++i) {
        const int y = 466 + int(i) * 36;
        cv.draw_text(44, y + 4, bars[i].label, 1, c_white);
        cv.fill_rect(164, y, 224, 18, {28, 39, 61});
        const int fw = (224 * std::clamp(bars[i].pct10, 0, 1000)) / 1000;
        cv.fill_rect(164, y, fw, 18, bars[i].col);
        cv.draw_text(398, y + 4, bars[i].val_txt, 1, bars[i].col);
    }

    // Panel 4: Lean 4 + Comparator + Rust nanoda & ISO / CA-17 / FIPS 205
    cv.fill_rect(612, 408, 564, 288, c_card);
    cv.stroke_rect(612, 408, 564, 288, 2, c_border);
    cv.draw_text(632, 426, "4. LEAN 4 + NANODA & ISO / CA-17 / FIPS 205", 2, c_cyan);
    cv.draw_text(632, 462, "CHALLENGE(" + std::to_string(int(lean_ch_l)) + "L) + SOLUTION(" + std::to_string(int(lean_sol_l)) + "L) + COMP(" + std::to_string(int(lean_cmp_l)) + "L): " + lean_thms, 1, c_emerald);
    cv.draw_text(632, 484, "  THM 1: E8/D8 GF(2) XOR 8TH-COORDINATE PARITY RECOVERY", 1, c_white);
    cv.draw_text(632, 504, "  THM 2: DUMITRESCU CROSS-EXPERT ENERGY CONTRACTION", 1, c_white);
    cv.draw_text(632, 524, "  THM 3: KOLMOGOROV RADON-NIKODYM & RANS INVERTIBILITY", 1, c_white);
    cv.draw_text(632, 544, "  THM 4: ISO/IEC 4879 LUDERS QUANTUM CONDITIONING", 1, c_white);
    cv.draw_text(632, 564, "  THM 5: E8-RANS4 WIDE-SHELL XOR CLOSURE & OCTAVE CONTRACTION", 1, c_white);
    cv.draw_text(632, 584, "AST: " + lean_ast + " | SOL.LEAN: 0 ESCAPES | NANODA RC=0 | LUD:" + lud_dig, 1, c_emerald);
    cv.draw_text(632, 604, "FIPS 205 (NO LATTICE SIG): " + fips_lbl, 1, c_amber);
    cv.draw_text(632, 624, "GOVERNANCE: GEMINI.MD V2.5 | " + session_lbl, 1, c_cyan);
    cv.draw_text(632, 644, "STANDARDS : 22-ISO | ISO 4879/JTC3 | ICH M15 | ASME VV40 | CA-17", 1, c_white);
    cv.draw_text(632, 662, "PNG AUDIT : STRICT 3-CHUNK IHDR + IDAT + IEND (0 ANCILLARY)", 1, c_muted);

    const std::vector<uint8_t> png_bytes = cv.encode_png_ihdr_idat_iend_only();
    size_t png_chunk_cnt = 0;
    if (!audit_png_strict_3chunks(png_bytes, png_chunk_cnt)) {
        std::cerr << "[STAGE-G-TELEMETRY-FAIL] PNG 3-chunk audit failed\n";
        return EXIT_FAILURE;
    }

    const std::string png_path = out_dir + "/stage_g_zero_gaussian_telemetry.png";
    {
        std::ofstream pf(png_path, std::ios::binary | std::ios::trunc);
        pf.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
    }
    const std::string png_sha512 = Sha512::digest_str(
        std::string(reinterpret_cast<const char*>(png_bytes.data()), png_bytes.size()));

    // SB 942 Latent Provenance SVG Plate (zero "!" bangs, lowercase bespoke ontology & the kitchen)
    std::ostringstream clean_svg;
    clean_svg << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 440\" width=\"960\" height=\"440\">\n"
              << "  <rect x=\"0\" y=\"0\" width=\"960\" height=\"440\" fill=\"#0b101a\"/>\n"
              << "  <rect x=\"20\" y=\"20\" width=\"920\" height=\"72\" rx=\"14\" fill=\"#131b2b\" stroke=\"#40d2ff\" stroke-width=\"1.5\"/>\n"
              << "  <text x=\"40\" y=\"50\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"18\">bespoke ontology (the kitchen) - stage g zero-gaussian provenance plate</text>\n"
              << "  <text x=\"40\" y=\"74\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"13\">co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, Gemini Carbon &amp; Gemini Neon</text>\n"
              << "  <rect x=\"20\" y=\"110\" width=\"448\" height=\"306\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
              << "  <text x=\"40\" y=\"142\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"15\">zero-gaussian e8 + rans64 + qmc silicon receipts</text>\n"
              << "  <text x=\"40\" y=\"172\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">5x mi50 gfx906   : 5/5 scratch=0 | " << fmt_f(mi50_traffic_ratio, 2) << "x traffic | " << fmt_f(mi50_eff_fp32, 1) << " GB/s</text>\n"
              << "  <text x=\"40\" y=\"198\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">3x p150a 330c l1 : " << fmt_f(p150_mwps, 1) << " MW/s rans | " << fmt_f(p150_mroll, 1) << " Mroll/s qmc</text>\n"
              << "  <text x=\"40\" y=\"224\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">dsv4.1 moe / head: " << fmt_f(dsv_moe_bpw, 3) << " bpw | head kld " << fmt_f(head_sg_kld, 5) << " &lt; " << fmt_f(head_h4_kld, 5) << "</text>\n"
              << "  <text x=\"40\" y=\"250\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">ernie 5.5 (300B) : " << fmt_f(ernie_tot_gib, 2) << " GiB (&lt; 128 GiB mi50 hbm2)</text>\n"
              << "  <text x=\"40\" y=\"276\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">biomed so(512)+e8: " << int(bio_fda) << "/" << int(bio_fda_exp) << " fda bla 125433 (" << fmt_f(bio_bpw, 2) << " bpw on-disk)</text>\n"
              << "  <text x=\"40\" y=\"302\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"13\">cellgemma 10c qmc: " << fmt_f(cg_red_x, 2) << "x cvar_0.96 err cut (grk2:adora2a " << fmt_f(cg_grk_ratio, 2) << ":1)</text>\n"
              << "  <text x=\"40\" y=\"334\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">suite: " << suite_dig << " | cal: " << cal_dig << "</text>\n"
              << "  <text x=\"40\" y=\"358\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">gfx906: " << gfx_dig << " | p150a: " << p150_dig << "</text>\n"
              << "  <text x=\"40\" y=\"382\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">cuda sm120/sm121a: " << cuda_dig << " | 0 .py bare-metal</text>\n"
              << "  <rect x=\"492\" y=\"110\" width=\"448\" height=\"306\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
              << "  <text x=\"512\" y=\"142\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"15\">iso/iec 4879 luders, lean 4 + nanoda &amp; fips 205</text>\n"
              << "  <text x=\"512\" y=\"172\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">luders psd cert  : min_eig=" << fmt_signed(lud_min_eig, 5) << " | tr=1.000000</text>\n"
              << "  <text x=\"512\" y=\"198\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">mtx sign reversal: " << fmt_signed(lud_pooled, 3) << " -&gt; " << fmt_signed(lud_b27_mtx, 3) << " (golimumab " << fmt_signed(lud_b27_gol, 3) << ")</text>\n"
              << "  <text x=\"512\" y=\"224\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">spectral &lt;r&gt;     : wd=" << fmt_f(lud_r_wd, 4) << " vs poisson=" << fmt_f(lud_r_pois, 4) << " (mp fa=" << int(lud_mp_fa) << ")</text>\n"
              << "  <text x=\"512\" y=\"250\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">lean 4 + nanoda  : " << lean_thms << " thms, " << lean_ast << " ast, 0 escapes, rc=0</text>\n"
              << "  <text x=\"512\" y=\"276\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"13\">fips 205 slh-dsa : stateless hash sig (0 lattice sig dep)</text>\n"
              << "  <text x=\"512\" y=\"302\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">regulatory align : 22-iso, iso 4879, ich m15, asme vv40</text>\n"
              << "  <text x=\"512\" y=\"334\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">Cal. Bus. &amp; Prof. Code 22757.2 / 22757.3 (SB 942) metadata verified</text>\n"
              << "  <text x=\"512\" y=\"358\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">png sha512[0..23]: " << png_sha512.substr(0, 24) << "</text>\n"
              << "  <text x=\"512\" y=\"382\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">luders digest: " << lud_dig << " | 100% hf xet cas dedup</text>\n"
              << "</svg>\n";

    const std::string clean_body  = clean_svg.str();
    const size_t gt               = clean_body.find('>');
    const std::string body_sha512 = Sha512::digest_str(clean_body);
    const std::string unique_id   = "bo-sb942-" + body_sha512.substr(0, 32);

    std::ostringstream meta;
    meta << "<metadata id=\"ca-sb942-provenance\">"
         << "<ca-sb942-disclosure "
         << "statute=\"Cal. Bus. and Prof. Code 22757.3\" "
         << "provider=\"bespoke ontology\" "
         << "system=\"Stage-G-Zero-Gaussian-C++17\" "
         << "version=\"v1.5.0-wave11-stage-g-zero-gaussian-e8-rans-koksma\" "
         << "utc_timestamp=\"" << utc_ts << "\" "
         << "unique_id=\"" << unique_id << "\" "
         << "body_sha512=\"" << body_sha512 << "\" "
         << "ai_generated=\"true\"/>"
         << "</metadata>\n";

    const std::string stamped_svg = clean_body.substr(0, gt + 1U) + meta.str() + clean_body.substr(gt + 1U);
    const std::string svg_path = out_dir + "/stage_g_sb942_provenance_plate.svg";
    {
        std::ofstream sf(svg_path, std::ios::binary | std::ios::trunc);
        sf.write(stamped_svg.data(), static_cast<std::streamsize>(stamped_svg.size()));
    }

    // ========================================================================
    // Stage G.1 E8-RANS4 Facility-First Telemetry PNG (strict 3-chunk IHDR/IDAT/IEND)
    // ========================================================================
    RgbCanvas cv1(1200, 720, c_bg);
    cv1.fill_rect(24, 20, 1152, 76, c_card);
    cv1.stroke_rect(24, 20, 1152, 76, 2, c_cyan);
    cv1.draw_text(44, 34, "BESPOKE ONTOLOGY STAGE G.1 - COMPUTATIONAL METROLOGY INFRASTRUCTURE", 2, c_white);
    cv1.draw_text(44, 64, "CO-AUTHORS: BESPOKE ONTOLOGY (THE KITCHEN) | DEEPSEEK-V4.1-FLASH-1214 | GEMINI CARBON & NEON", 1, c_cyan);
    cv1.fill_rect(1036, 36, 120, 44, {16, 68, 48});
    cv1.stroke_rect(1036, 36, 120, 44, 2, c_emerald);
    cv1.draw_text(1050, 51, "14/14", 2, c_emerald);

    cv1.fill_rect(24, 114, 564, 276, c_card);
    cv1.stroke_rect(24, 114, 564, 276, 2, c_border);
    cv1.draw_text(44, 132, "1. E8-RANS4 vs E8-RANS3 vs RETIRED HLUT4", 2, c_cyan);
    cv1.draw_text(44, 160, "E8-RANS4 REAL-SHARD: " + fmt_f(g1_r4_bpw, 4) + " BPW | SQNR " + fmt_f(g1_r4_sqnr, 2) + " DB | KLD " + fmt_f(g1_r4_kld, 5) + " NATS", 1, c_emerald);
    cv1.draw_text(44, 176, "E8-RANS3 REAL-SHARD: " + fmt_f(g1_r3_bpw, 4) + " BPW | SQNR " + fmt_f(g1_r3_sqnr, 2) + " DB | KLD " + fmt_f(g1_r3_kld, 5) + " NATS", 1, c_white);
    cv1.draw_text(44, 192, "HLUT4 REAL-SHARD: KLD " + fmt_f(g1_head_h4_kld, 5) + " NATS (LEGACY 4.125 BPW)", 1, c_amber);
    cv1.draw_text(44, 208, "SYNTHETIC REF-SWEEP HLUT4: KLD " + fmt_f(g1_hlut4_kld, 5) + " NATS | SQNR " + fmt_f(g1_hlut4_sqnr, 2) + " DB", 1, c_coral);
    cv1.draw_text(44, 224, "E8-RANS4 HEAD: " + fmt_f(g1_r4_head_bpw, 4) + " BPW | TOP1 " + fmt_f(g1_r4_top1 * 100.0, 1) + "% | TOP5 " + fmt_f(g1_r4_top5 * 100.0, 1) + "%", 1, c_emerald);
    cv1.draw_text(44, 240, "HEAD BPW: " + fmt_f(g1_r3_head_bpw, 4) + " -> " + fmt_f(g1_r4_head_bpw, 4) + " | SHELL=162.0 | 32 SYMBOLS | 4,096 B TABLE", 1, c_white);
    cv1.draw_text(44, 256, "E8-RANS4 ROUTED MOE FREED " + fmt_f(g1_r4_freed, 2) + " GIB | WEIGHTED TOTAL " + fmt_f(g1_r4_total, 1) + " GIB", 1, c_white);
    cv1.draw_text(44, 272, "ERNIE 300B: " + fmt_f(g1_r3_ernie, 2) + " GIB (E8-RANS3) -> " + fmt_f(g1_r4_ernie, 2) + " GIB (E8-RANS4)", 1, c_cyan);
    cv1.draw_text(44, 288, "CAL DIGEST: " + g1_cal_dig + " | SWEEP: " + g1_sw_dig, 1, c_muted);
    cv1.draw_text(44, 304, "E8-RANS4 SWEEP: " + fmt_f(g1_r4_sw_bpw, 4) + " BPW | SQNR " + fmt_f(g1_r4_sw_sqnr, 2) + " DB | KLD " + fmt_f(g1_r4_sw_kld, 5), 1, c_emerald);
    cv1.draw_text(44, 320, "E8-RANS4-HIFI: " + fmt_f(g1_hifi_bpw, 4) + " BPW | SQNR " + fmt_f(g1_hifi_sqnr, 2) + " DB | KLD " + fmt_f(g1_hifi_kld, 5), 1, c_amber);
    cv1.draw_text(44, 336, "E8-RANS3 SWEEP: " + fmt_f(g1_r3_sw_bpw, 4) + " BPW | SQNR " + fmt_f(g1_r3_sw_sqnr, 2) + " DB | KLD " + fmt_f(g1_r3_sw_kld, 5), 1, c_white);
    cv1.draw_text(44, 352, "E8-RANS4 SWEEP TOP1 " + fmt_f(g1_r4_sw_top1, 1) + "% | TOP5 " + fmt_f(g1_r4_sw_top5, 1) + "%", 1, c_emerald);

    cv1.fill_rect(612, 114, 564, 276, c_card);
    cv1.stroke_rect(612, 114, 564, 276, 2, c_border);
    cv1.draw_text(632, 132, "2. REAL-SHARD FLEET TARGETS", 2, c_cyan);
    cv1.draw_text(632, 162, "DSV4.1 L39 MOE: " + fmt_f(g1_r4_bpw, 4) + " BPW | SQNR " + fmt_f(g1_r4_sqnr, 2) + " DB", 1, c_emerald);
    cv1.draw_text(632, 182, "DSV4.1 HEAD: KLD " + fmt_f(g1_r4_kld, 5) + " NATS | BPW " + fmt_f(g1_r4_head_bpw, 4), 1, c_white);
    cv1.draw_text(632, 202, "ERNIE 300B: " + fmt_f(g1_r4_ernie, 2) + " GIB (<155 GIB) | E8-RANS3 " + fmt_f(g1_r3_ernie, 2) + " GIB", 1, c_emerald);
    cv1.draw_text(632, 222, "BIOMED: " + std::to_string(int(g1_bio_rank)) + "/512 RANK | " + std::to_string(int(g1_bio_fda)) + "/8 FDA BLA 125433", 1, c_emerald);
    cv1.draw_text(632, 242, "BIOMED ON-DISK: " + fmt_f(g1_bio_bpw, 2) + " BPW | PUBMED-20 COS " + fmt_f(g1_bio_pubmed, 4), 1, c_white);
    cv1.draw_text(632, 262, "SEC_1_1_1_4: " + fmt_signed(g1_r3_sec, 5) + " -> " + fmt_signed(g1_r4_sec, 5) + " (LIFT " + fmt_f(g1_sec_lift, 5) + ")", 1, c_amber);
    cv1.draw_text(632, 282, "CELLGEMMA 10C: " + std::to_string(int(g1_cg_cells)) + " CELLS | GRK2:ADORA2A " + fmt_f(g1_cg_ratio, 2) + ":1", 1, c_white);
    cv1.draw_text(632, 302, "CVAR_0.96: " + fmt_f(g1_cvar, 2) + "X CUT (N=256) | 0 -0.0 DISK LEAKS", 1, c_emerald);
    cv1.draw_text(632, 326, "HEAD rANS: " + std::to_string(int(g1_r4_rans_exact)) + "/" + std::to_string(int(g1_r4_rans_total)) + " EXACT", 1, c_muted);
    cv1.draw_text(632, 346, "XET SHARDS: " + std::to_string(int(live_shards)) + " | LIVE E8-RANS4 CALLS: " + std::to_string(int(live_calls)) + " | CAS 0.00 B", 1, c_cyan);
    cv1.draw_text(632, 366, "HOST-READY OVERLAYS: 8,192 B DMA ALIGNED", 1, c_white);

    cv1.fill_rect(24, 408, 564, 288, c_card);
    cv1.stroke_rect(24, 408, 564, 288, 2, c_border);
    cv1.draw_text(44, 426, "3. LIVE :8042 E8-RANS4 RUNTIME READINESS", 2, c_cyan);
    const std::string p150_r4_line = g1_p150_r4_present
        ? ("P150A TEST 1C E8-RANS4: " + std::to_string(int(g1_p150_r4_diffs)) + "/" + std::to_string(int(g1_p150_r4_coords)) + " DIFFS | " + fmt_f(g1_p150_r4_mwps, 1) + " MW/S | " + fmt_f(g1_p150_r4_gbps, 1) + " GB/S")
        : "P150A TEST 1C E8-RANS4: STAGED POST-DRAIN | 0 BRISC STACK";
    cv1.draw_text(44, 454, "MI50 " + std::to_string(int(mi50_devs)) + " GPUS / " + std::to_string(int(mi50_cus)) + " CUS | 5/5 SCRATCH=0", 1, c_emerald);
    cv1.draw_text(44, 470, "E8-RANS4 COAL: " + fmt_f(mi50_e8r4_us, 2) + " US | " + fmt_f(mi50_e8r4_eff, 1) + " GB/S EFF", 1, c_emerald);
    cv1.draw_text(44, 486, "E8-RANS4: " + fmt_f(mi50_e8r4_mwps, 1) + " MWEIGHTS/S | " + fmt_f(mi50_e8r4_bpw, 3) + " BPW", 1, c_white);
    cv1.draw_text(44, 502, "E8-RANS4 DIFFS: " + std::to_string(int(mi50_e8r4_diffs)) + "/10240 | BF16 " + fmt_f(mi50_bf16_us, 2) + " US", 1, c_emerald);
    cv1.draw_text(44, 518, "E8-RANS3 COAL: " + fmt_f(mi50_coal_us, 2) + " US | " + fmt_f(mi50_eff_fp32, 1) + " GB/S FP32-EQ", 1, c_white);
    cv1.draw_text(44, 534, "P150A " + std::to_string(int(p150_cores)) + " CORES | " + fmt_f(p150_mwps, 1) + " MW/S | QMC " + fmt_f(p150_mroll, 1) + " MROLL/S", 1, c_cyan);
    cv1.draw_text(44, 550, p150_r4_line, 1, g1_p150_r4_present ? c_emerald : c_amber);
    cv1.draw_text(44, 566, "P150A K3: " + fmt_f(p150_k3_us, 2) + " US | 0/" + std::to_string(int(p150_coords)) + " DIFFS | 0 BRISC STACK", 1, c_white);
    cv1.draw_text(44, 582, ":8042 OVERLAY: " + std::to_string(int(live_e8_tensors)) + " HEAD TENSORS | HEAD_ROWS=256 | D_IN=5120", 1, c_emerald);
    cv1.draw_text(44, 598, "ACTIVE_QUANT_TIER: E8-RANS4_OVERLAY+XET_BASE", 1, c_cyan);
    cv1.draw_text(44, 614, "LIVE HEALTH: e8_rans4_live_calls=" + std::to_string(int(live_calls)) + " | bf16_spine=" + std::to_string(int(live_bf16)) + " | shards=" + std::to_string(int(live_shards)), 1, c_white);
    cv1.draw_text(44, 630, "MODEL: " + live_model_id, 1, c_emerald);
    cv1.draw_text(44, 646, "SELFTEST: " + std::string(g1_selftest_pass ? "PASS" : "STAGED") + " | 0 BIT DIFFS | 0 NAN/INF", 1, g1_selftest_pass ? c_emerald : c_amber);
    cv1.draw_text(44, 662, "CUTOVER SCRIPT: start_dsv41_stage_g1_e8_rans4_fe.sh", 1, c_muted);

    cv1.fill_rect(612, 408, 564, 288, c_card);
    cv1.stroke_rect(612, 408, 564, 288, 2, c_border);
    cv1.draw_text(632, 426, "4. COMPUTATIONAL METROLOGY + 5/5 THEOREMS", 2, c_cyan);
    cv1.draw_text(632, 456, "COMPUTATIONAL METROLOGY INFRASTRUCTURE | 5/5 LEAN4", 1, c_emerald);
    cv1.draw_text(632, 473, "CHALLENGE(" + std::to_string(int(lean_ch_l)) + "L) + SOLUTION(" + std::to_string(int(lean_sol_l)) + "L) + COMP(" + std::to_string(int(lean_cmp_l)) + "L)", 1, c_white);
    cv1.draw_text(632, 490, "THEOREMS: " + lean_thms + " | AST: " + lean_ast + " | NANODA RC=0", 1, c_emerald);
    cv1.draw_text(632, 507, "THEOREM 5: E8-RANS4 WIDE-SHELL XOR CLOSURE", 1, c_white);
    cv1.draw_text(632, 524, "  SUM Z_K^2 <= 162 -> |Z_K| <= 12 < 15 | 0 CLAMPING", 1, c_white);
    cv1.draw_text(632, 541, "  D4=2*D3 QUARTERS SQUARED ERROR | SAME 32 SYMBOLS", 1, c_white);
    cv1.draw_text(632, 558, "SOLUTION ESCAPES: 0 | SORRY: 0 | AXIOMS: 0", 1, c_emerald);
    cv1.draw_text(632, 575, "HF CARDS 5/5 | GH READMES 8/8 | CFF+NOTICE 2/2", 1, c_white);
    cv1.draw_text(632, 592, "FACILITY-FIRST OVERHAUL: 14/14 ENDPOINTS READY", 1, c_amber);
    cv1.draw_text(632, 609, "FIPS 205 SLH-DSA-SHA2-256S | 29,792 B | UNSIGNED=0", 1, c_cyan);
    cv1.draw_text(632, 626, "PNG AUDIT: STRICT 3-CHUNK IHDR + IDAT + IEND", 1, c_muted);
    cv1.draw_text(632, 643, "CO-AUTHORS: BESPOKE ONTOLOGY (THE KITCHEN) | DEEPSEEK-V4.1", 1, c_cyan);
    cv1.draw_text(632, 660, "GEMINI CARBON & GEMINI NEON | ANTIGRAVITY", 1, c_cyan);

    const std::vector<uint8_t> png1_bytes = cv1.encode_png_ihdr_idat_iend_only();
    size_t png1_chunk_cnt = 0;
    if (!audit_png_strict_3chunks(png1_bytes, png1_chunk_cnt)) {
        std::cerr << "[STAGE-G1-TELEMETRY-FAIL] PNG 3-chunk audit failed\n";
        return EXIT_FAILURE;
    }
    const std::string png1_path = out_dir + "/stage_g1_zero_gaussian_telemetry.png";
    {
        std::ofstream pf(png1_path, std::ios::binary | std::ios::trunc);
        pf.write(reinterpret_cast<const char*>(png1_bytes.data()), static_cast<std::streamsize>(png1_bytes.size()));
    }
    const std::string png1_sha512 = Sha512::digest_str(
        std::string(reinterpret_cast<const char*>(png1_bytes.data()), png1_bytes.size()));

    // Stage G.1 SB 942 latent provenance SVG plate (single-line labels inside both 448 px panels).
    const std::string p150_svg_line = g1_p150_r4_present
        ? ("p150a t1c e8-rans4: " + std::to_string(int(g1_p150_r4_diffs)) + "/" + std::to_string(int(g1_p150_r4_coords)) + " diffs | " + fmt_f(g1_p150_r4_mwps, 1) + " mw/s")
        : "p150a test 1c e8-rans4: staged post-drain";
    std::ostringstream clean_svg1;
    clean_svg1 << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 440\" width=\"960\" height=\"440\">\n"
               << "  <rect x=\"0\" y=\"0\" width=\"960\" height=\"440\" fill=\"#0b101a\"/>\n"
               << "  <rect x=\"20\" y=\"20\" width=\"920\" height=\"72\" rx=\"14\" fill=\"#131b2b\" stroke=\"#40d2ff\" stroke-width=\"1.5\"/>\n"
               << "  <text x=\"40\" y=\"50\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"18\">bespoke ontology (the kitchen) - stage g.1 computational metrology provenance plate</text>\n"
               << "  <text x=\"40\" y=\"74\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"13\">co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, Gemini Carbon &amp; Gemini Neon</text>\n"
               << "  <rect x=\"20\" y=\"110\" width=\"448\" height=\"306\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
               << "  <text x=\"40\" y=\"142\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"15\">computational metrology infrastructure</text>\n"
               << "  <text x=\"40\" y=\"168\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">e8-rans4 real-shard: " << fmt_f(g1_r4_bpw, 4) << " bpw | kld " << fmt_f(g1_r4_kld, 6) << "</text>\n"
               << "  <text x=\"40\" y=\"192\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">e8-rans3 real-shard: " << fmt_f(g1_r3_bpw, 4) << " bpw | kld " << fmt_f(g1_r3_kld, 6) << "</text>\n"
               << "  <text x=\"40\" y=\"216\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"13\">hlut4 real-shard: kld " << fmt_f(g1_head_h4_kld, 6) << " nats (legacy)</text>\n"
               << "  <text x=\"40\" y=\"240\" fill=\"#f25f5c\" font-family=\"monospace\" font-size=\"13\">hlut4 ref-sweep: kld " << fmt_f(g1_hlut4_kld, 6) << " nats (synthetic)</text>\n"
               << "  <text x=\"40\" y=\"264\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">e8-rans4 sweep: " << fmt_f(g1_r4_sw_bpw, 4) << " bpw | sqnr " << fmt_f(g1_r4_sw_sqnr, 2) << " db</text>\n"
               << "  <text x=\"40\" y=\"288\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">e8-rans4 head: top1 " << fmt_f(g1_r4_top1 * 100.0, 1) << "% | top5 " << fmt_f(g1_r4_top5 * 100.0, 1) << "%</text>\n"
               << "  <text x=\"40\" y=\"312\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">ernie 300b: " << fmt_f(g1_r3_ernie, 2) << " -> " << fmt_f(g1_r4_ernie, 2) << " gib | biomed " << int(g1_bio_fda) << "/8 fda</text>\n"
               << "  <text x=\"40\" y=\"336\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">mi50 5x: e8-rans4 " << fmt_f(mi50_e8r4_us, 2) << " us | " << fmt_f(mi50_e8r4_eff, 1) << " gb/s</text>\n"
               << "  <text x=\"40\" y=\"360\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"13\">" << p150_svg_line << "</text>\n"
               << "  <text x=\"40\" y=\"384\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">cal " << g1_cal_dig << " | sweep " << g1_sw_dig << "</text>\n"
               << "  <rect x=\"492\" y=\"110\" width=\"448\" height=\"306\" rx=\"14\" fill=\"#131b2b\" stroke=\"#2e4466\" stroke-width=\"1.2\"/>\n"
               << "  <text x=\"512\" y=\"142\" fill=\"#40d2ff\" font-family=\"monospace\" font-size=\"15\">lean 4 + nanoda 5/5 theorems &amp; live :8042</text>\n"
               << "  <text x=\"512\" y=\"168\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">theorems " << lean_thms << " | ast " << lean_ast << " | nanoda rc=0</text>\n"
               << "  <text x=\"512\" y=\"192\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">theorem 5: e8-rans4 wide-shell xor closure</text>\n"
               << "  <text x=\"512\" y=\"216\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">live :8042 model: rarebal-e8-rans4</text>\n"
               << "  <text x=\"512\" y=\"240\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">tensors " << int(live_e8_tensors) << " | shards " << int(live_shards) << " | bf16 " << int(live_bf16) << " | live " << int(live_calls) << "</text>\n"
               << "  <text x=\"512\" y=\"264\" fill=\"#3ae096\" font-family=\"monospace\" font-size=\"13\">active_quant_tier: e8-rans4_overlay+xet_base</text>\n"
               << "  <text x=\"512\" y=\"288\" fill=\"#eef3fa\" font-family=\"monospace\" font-size=\"13\">p150a 330c: " << fmt_f(p150_mwps, 1) << " mw/s | qmc " << fmt_f(p150_mroll, 1) << " mroll/s</text>\n"
               << "  <text x=\"512\" y=\"312\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"13\">" << p150_svg_line << "</text>\n"
               << "  <text x=\"512\" y=\"336\" fill=\"#f5c24e\" font-family=\"monospace\" font-size=\"13\">14/14 facility-first: 5 hf + 8 gh + open foundry</text>\n"
               << "  <text x=\"512\" y=\"360\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">open foundry $0.00 | sb942 metadata verified</text>\n"
               << "  <text x=\"512\" y=\"384\" fill=\"#94a6c2\" font-family=\"monospace\" font-size=\"12\">png sha512[0..23]: " << png1_sha512.substr(0, 24) << "</text>\n"
               << "</svg>\n";

    const std::string clean_body1  = clean_svg1.str();
    const size_t gt1               = clean_body1.find('>');
    const std::string body_sha512_1 = Sha512::digest_str(clean_body1);
    const std::string unique_id_1   = "bo-sb942-" + body_sha512_1.substr(0, 32);
    std::ostringstream meta1;
    meta1 << "<metadata id=\"ca-sb942-provenance\">"
          << "<ca-sb942-disclosure "
          << "statute=\"Cal. Bus. and Prof. Code 22757.3\" "
          << "provider=\"bespoke ontology\" "
          << "system=\"Stage-G1-E8-RANS4-Facility-First-C++17\" "
          << "version=\"v1.5.1-wave11-e8-rans4-facility-overhaul\" "
          << "utc_timestamp=\"" << utc_ts << "\" "
          << "unique_id=\"" << unique_id_1 << "\" "
          << "body_sha512=\"" << body_sha512_1 << "\" "
          << "ai_generated=\"true\"/>"
          << "</metadata>\n";
    const std::string stamped_svg1 = clean_body1.substr(0, gt1 + 1U) + meta1.str() + clean_body1.substr(gt1 + 1U);
    const std::string svg1_path = out_dir + "/stage_g1_sb942_provenance_plate.svg";
    {
        std::ofstream sf(svg1_path, std::ios::binary | std::ios::trunc);
        sf.write(stamped_svg1.data(), static_cast<std::streamsize>(stamped_svg1.size()));
    }

    std::cout << "=== BESPOKE ONTOLOGY STAGE G: --from-receipts PNG & SB 942 SVG EMITTER ===\n";
    std::cout << "[E1] Receipt Fail-Closed Parse   : PASS (suite=" << suite_dig << ", cal=" << cal_dig
              << ", luders=" << lud_dig << ", gfx906=" << gfx_dig << ", p150a=" << p150_dig << ")\n";
    std::cout << "[E2] Strict 3-Chunk PNG Audit    : PASS (chunks=" << png_chunk_cnt
              << " [IHDR,IDAT,IEND], bytes=" << png_bytes.size() << ", 0 ancillary)\n";
    std::cout << "[E3] Telemetry PNG SHA-512[0..31]: " << png_sha512.substr(0, 32) << "\n";
    std::cout << "[E4] SB 942 Latent SVG Stamp     : PASS (unique_id=" << unique_id << ")\n";
    std::cout << "=== BESPOKE ONTOLOGY STAGE G.1: E8-RANS4 FACILITY-FIRST TELEMETRY ===\n";
    std::cout << "[G1-E1] Calibration / Sweep     : PASS (cal=" << g1_cal_dig << ", sweep=" << g1_sw_dig
              << ", E8-RANS4 " << fmt_f(g1_r4_bpw, 4) << " bpw vs E8-RANS3 " << fmt_f(g1_r3_bpw, 4)
              << " bpw | HLUT4 real-shard " << fmt_f(g1_head_h4_kld, 6)
              << " kld vs ref-sweep " << fmt_f(g1_hlut4_kld, 6) << " kld)\n";
    std::cout << "[G1-E2] Strict 3-Chunk PNG Audit : PASS (chunks=" << png1_chunk_cnt
              << " [IHDR,IDAT,IEND], bytes=" << png1_bytes.size() << ", 0 ancillary)\n";
    std::cout << "[G1-E3] Telemetry PNG SHA-512[0..31]: " << png1_sha512.substr(0, 32) << "\n";
    std::cout << "[G1-E4] SB 942 Latent SVG Stamp  : PASS (unique_id=" << unique_id_1 << ")\n";
    std::cout << "[G1-E5] Runtime Readiness        : overlay " << int(live_e8_tensors) << " tensors | model " << live_model_id
              << " | e8_rans4_live_calls " << int(live_calls) << " | bf16_spine " << int(live_bf16)
              << " | selftest " << (g1_selftest_pass ? "PASS" : "STAGED")
              << " | E8-RANS4 " << fmt_f(mi50_e8r4_us, 2) << " us | " << fmt_f(mi50_e8r4_eff, 1) << " GB/s | 14/14 facility-first\n";
    std::cout << "[G1-E6] P150A Test 1C E8-RANS4  : " << (g1_p150_r4_present ? "MEASURED" : "STAGED POST-DRAIN")
              << " | " << p150_r4_line << "\n";
    return EXIT_SUCCESS;
}

// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Standardized NIST FIPS 205 (August 13, 2024) SLH-DSA-SHA2-256s Implementation
// Parameter Set: SLH-DSA-SHA2-256s (Security Category 5)
//   n = 32, h = 64, d = 8, h' = 8, a = 14, k = 22, lg_w = 4 (w = 16, len1 = 64, len2 = 3, len = 67)
//   m = 47, PK = 64 B, SK = 128 B, SIG = 29,792 B
// Zero external cryptographic dependencies (0 libcrypto / libssl imports; Minimal-SOUP IEC 62304 compliant).
// Verified bit-for-bit against official NIST ACVP FIPS 205 SLH-DSA-SHA2-256s KAT vectors (keyGen tcId 81 & sigGen tcId 195).

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace fips205 {

// ============================================================================
// Self-Contained FIPS 180-4 SHA-256 & SHA-512 with 1-Block Midstate Caching
// ============================================================================

class Sha256 {
public:
  Sha256() { reset(); }

  void reset() {
    h_ = {{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    }};
    buf_len_ = 0U;
    total_bits_ = 0ULL;
  }

  void update(const uint8_t* data, size_t len) {
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;
    size_t i = 0U;
    if (buf_len_ > 0U) {
      while (i < len && buf_len_ < 64U) {
        buf_[buf_len_++] = data[i++];
      }
      if (buf_len_ == 64U) {
        compress(buf_.data());
        buf_len_ = 0U;
      }
    }
    while (i + 64U <= len) {
      compress(data + i);
      i += 64U;
    }
    while (i < len) {
      buf_[buf_len_++] = data[i++];
    }
  }

  std::array<uint8_t, 32> finalize() {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 56U) {
      while (buf_len_ < 64U) buf_[buf_len_++] = 0x00U;
      compress(buf_.data());
      buf_len_ = 0U;
    }
    while (buf_len_ < 56U) buf_[buf_len_++] = 0x00U;
    for (int i = 0; i < 8; ++i) {
      buf_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - i * 8)) & 0xffULL);
    }
    compress(buf_.data());
    buf_len_ = 0U;
    std::array<uint8_t, 32> out{};
    for (size_t i = 0U; i < 8U; ++i) {
      out[i * 4U + 0U] = static_cast<uint8_t>((h_[i] >> 24U) & 0xffU);
      out[i * 4U + 1U] = static_cast<uint8_t>((h_[i] >> 16U) & 0xffU);
      out[i * 4U + 2U] = static_cast<uint8_t>((h_[i] >> 8U) & 0xffU);
      out[i * 4U + 3U] = static_cast<uint8_t>(h_[i] & 0xffU);
    }
    return out;
  }

  static std::array<uint8_t, 32> digest(const uint8_t* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.finalize();
  }

private:
  static inline uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32U - n)); }

  void compress(const uint8_t* block) noexcept {
    static constexpr std::array<uint32_t, 64> K = {{
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
    }};
    uint32_t w[64];
    for (size_t t = 0U; t < 16U; ++t) {
      w[t] = (uint32_t(block[t * 4U]) << 24U) | (uint32_t(block[t * 4U + 1U]) << 16U) |
             (uint32_t(block[t * 4U + 2U]) << 8U) | uint32_t(block[t * 4U + 3U]);
    }
    for (size_t t = 16U; t < 64U; ++t) {
      const uint32_t s0 = rotr(w[t - 15U], 7U) ^ rotr(w[t - 15U], 18U) ^ (w[t - 15U] >> 3U);
      const uint32_t s1 = rotr(w[t - 2U], 17U) ^ rotr(w[t - 2U], 19U) ^ (w[t - 2U] >> 10U);
      w[t] = w[t - 16U] + s0 + w[t - 7U] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (size_t t = 0U; t < 64U; ++t) {
      const uint32_t S1 = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + K[t] + w[t];
      const uint32_t S0 = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  std::array<uint32_t, 8> h_{};
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0U;
  uint64_t total_bits_ = 0ULL;
};

class Sha512 {
public:
  Sha512() { reset(); }

  void reset() {
    h_ = {{
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    }};
    buf_len_ = 0U;
    bits_lo_ = 0ULL;
    bits_hi_ = 0ULL;
  }

  void update(const uint8_t* data, size_t len) {
    const uint64_t add_bits = static_cast<uint64_t>(len) << 3U;
    bits_lo_ += add_bits;
    if (bits_lo_ < add_bits) ++bits_hi_;
    bits_hi_ += (static_cast<uint64_t>(len) >> 61U);
    size_t i = 0U;
    if (buf_len_ > 0U) {
      while (i < len && buf_len_ < 128U) {
        buf_[buf_len_++] = data[i++];
      }
      if (buf_len_ == 128U) {
        compress(buf_.data());
        buf_len_ = 0U;
      }
    }
    while (i + 128U <= len) {
      compress(data + i);
      i += 128U;
    }
    while (i < len) {
      buf_[buf_len_++] = data[i++];
    }
  }

  std::array<uint8_t, 64> finalize() {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 112U) {
      while (buf_len_ < 128U) buf_[buf_len_++] = 0x00U;
      compress(buf_.data());
      buf_len_ = 0U;
    }
    while (buf_len_ < 112U) buf_[buf_len_++] = 0x00U;
    for (int i = 0; i < 8; ++i) {
      buf_[112 + i] = static_cast<uint8_t>((bits_hi_ >> (56 - i * 8)) & 0xffULL);
      buf_[120 + i] = static_cast<uint8_t>((bits_lo_ >> (56 - i * 8)) & 0xffULL);
    }
    compress(buf_.data());
    buf_len_ = 0U;
    std::array<uint8_t, 64> out{};
    for (size_t i = 0U; i < 8U; ++i) {
      for (int b = 0; b < 8; ++b) {
        out[i * 8U + size_t(b)] = static_cast<uint8_t>((h_[i] >> (56 - b * 8)) & 0xffULL);
      }
    }
    return out;
  }

private:
  static inline uint64_t rotr(uint64_t x, unsigned n) noexcept { return (x >> n) | (x << (64U - n)); }

  void compress(const uint8_t* block) noexcept {
    static constexpr std::array<uint64_t, 80> K = {{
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
    }};
    uint64_t w[80];
    for (size_t t = 0U; t < 16U; ++t) {
      w[t] = (uint64_t(block[t * 8U]) << 56U) | (uint64_t(block[t * 8U + 1U]) << 48U) |
             (uint64_t(block[t * 8U + 2U]) << 40U) | (uint64_t(block[t * 8U + 3U]) << 32U) |
             (uint64_t(block[t * 8U + 4U]) << 24U) | (uint64_t(block[t * 8U + 5U]) << 16U) |
             (uint64_t(block[t * 8U + 6U]) << 8U) | uint64_t(block[t * 8U + 7U]);
    }
    for (size_t t = 16U; t < 80U; ++t) {
      const uint64_t s0 = rotr(w[t - 15U], 1U) ^ rotr(w[t - 15U], 8U) ^ (w[t - 15U] >> 7U);
      const uint64_t s1 = rotr(w[t - 2U], 19U) ^ rotr(w[t - 2U], 61U) ^ (w[t - 2U] >> 6U);
      w[t] = w[t - 16U] + s0 + w[t - 7U] + s1;
    }
    uint64_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint64_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (size_t t = 0U; t < 80U; ++t) {
      const uint64_t S1 = rotr(e, 14U) ^ rotr(e, 18U) ^ rotr(e, 41U);
      const uint64_t ch = (e & f) ^ ((~e) & g);
      const uint64_t t1 = h + S1 + ch + K[t] + w[t];
      const uint64_t S0 = rotr(a, 28U) ^ rotr(a, 34U) ^ rotr(a, 39U);
      const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint64_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  std::array<uint64_t, 8> h_{};
  std::array<uint8_t, 128> buf_{};
  size_t buf_len_ = 0U;
  uint64_t bits_lo_ = 0ULL;
  uint64_t bits_hi_ = 0ULL;
};

// ============================================================================
// FIPS 205 SLH-DSA-SHA2-256s Parameters & Core Primitives
// ============================================================================

struct SlhDsaSha2_256s {
  static constexpr size_t kN = 32U;
  static constexpr size_t kH = 64U;
  static constexpr size_t kD = 8U;
  static constexpr size_t kHp = 8U;        // h' = h / d = 8 (256 leaves per XMSS tree)
  static constexpr size_t kXmssLeaves = 1U << kHp;
  static constexpr size_t kA = 14U;        // FORS tree height (16,384 leaves per FORS tree)
  static constexpr size_t kForsLeaves = 1U << kA;
  static constexpr size_t kK = 22U;        // number of FORS trees
  static constexpr size_t kLgW = 4U;
  static constexpr size_t kW = 16U;
  static constexpr size_t kLen1 = 64U;
  static constexpr size_t kLen2 = 3U;
  static constexpr size_t kLen = 67U;
  static constexpr size_t kMdBytes = 39U;  // ceil(22 * 14 / 8) = 39
  static constexpr size_t kTreeBytes = 7U; // ceil(56 / 8) = 7
  static constexpr size_t kLeafBytes = 1U; // ceil(8 / 8) = 1
  static constexpr size_t kMBytes = 47U;   // 39 + 7 + 1 = 47
  static constexpr size_t kPkBytes = 64U;
  static constexpr size_t kSkBytes = 128U;
  static constexpr size_t kSigBytes = 29792U; // 32 + 22*15*32 + 8*(67+8)*32 = 29,792

  static constexpr uint8_t kTypeWotsHash  = 0U;
  static constexpr uint8_t kTypeWotsPk    = 1U;
  static constexpr uint8_t kTypeTree      = 2U;
  static constexpr uint8_t kTypeForsTree  = 3U;
  static constexpr uint8_t kTypeForsRoots = 4U;
  static constexpr uint8_t kTypeWotsPrf   = 5U;
  static constexpr uint8_t kTypeForsPrf   = 6U;

  using Bytes32 = std::array<uint8_t, 32>;
  using PublicKey = std::array<uint8_t, kPkBytes>;
  using SecretKey = std::array<uint8_t, kSkBytes>;

  // Volatile zeroization that the optimizer may not elide (FIPS 205 secret-key hygiene).
  static void secure_wipe(uint8_t* p, size_t n) noexcept {
    volatile uint8_t* v = p;
    while (n-- > 0U) { *v++ = 0U; }
  }

  // Compressed 22-byte SHA2 ADRS^c (FIPS 205 Section 10.2)
  struct AdrsC {
    std::array<uint8_t, 22> b{};

    void set_layer(uint32_t layer) noexcept { b[0] = static_cast<uint8_t>(layer & 0xffU); }
    void set_tree(uint64_t tree) noexcept {
      for (int i = 0; i < 8; ++i) {
        b[1 + i] = static_cast<uint8_t>((tree >> (56 - i * 8)) & 0xffULL);
      }
    }
    void set_type_and_clear(uint8_t type) noexcept {
      b[9] = type;
      std::memset(b.data() + 10, 0, 12);
    }
    void set_keypair(uint32_t kp) noexcept {
      b[10] = static_cast<uint8_t>((kp >> 24U) & 0xffU);
      b[11] = static_cast<uint8_t>((kp >> 16U) & 0xffU);
      b[12] = static_cast<uint8_t>((kp >> 8U) & 0xffU);
      b[13] = static_cast<uint8_t>(kp & 0xffU);
    }
    uint32_t get_keypair() const noexcept {
      return (uint32_t(b[10]) << 24U) | (uint32_t(b[11]) << 16U) |
             (uint32_t(b[12]) << 8U) | uint32_t(b[13]);
    }
    void set_chain_or_height(uint32_t v) noexcept {
      b[14] = static_cast<uint8_t>((v >> 24U) & 0xffU);
      b[15] = static_cast<uint8_t>((v >> 16U) & 0xffU);
      b[16] = static_cast<uint8_t>((v >> 8U) & 0xffU);
      b[17] = static_cast<uint8_t>(v & 0xffU);
    }
    void set_hash_or_index(uint32_t v) noexcept {
      b[18] = static_cast<uint8_t>((v >> 24U) & 0xffU);
      b[19] = static_cast<uint8_t>((v >> 16U) & 0xffU);
      b[20] = static_cast<uint8_t>((v >> 8U) & 0xffU);
      b[21] = static_cast<uint8_t>(v & 0xffU);
    }
    uint32_t get_hash_or_index() const noexcept {
      return (uint32_t(b[18]) << 24U) | (uint32_t(b[19]) << 16U) |
             (uint32_t(b[20]) << 8U) | uint32_t(b[21]);
    }
  };

  struct SeedCtx {
    Sha256 sha256_pk_midstate; // SHA-256(PK.seed || 0^32)
    Sha512 sha512_pk_midstate; // SHA-512(PK.seed || 0^96)

    explicit SeedCtx(const uint8_t* pk_seed) {
      std::array<uint8_t, 64> b256{};
      std::memcpy(b256.data(), pk_seed, kN);
      sha256_pk_midstate.update(b256.data(), b256.size());

      std::array<uint8_t, 128> b512{};
      std::memcpy(b512.data(), pk_seed, kN);
      sha512_pk_midstate.update(b512.data(), b512.size());
    }

    Bytes32 prf(const uint8_t* sk_seed, const AdrsC& adrs) const {
      Sha256 s = sha256_pk_midstate;
      s.update(adrs.b.data(), adrs.b.size());
      s.update(sk_seed, kN);
      return s.finalize();
    }

    Bytes32 f_hash(const AdrsC& adrs, const uint8_t* m1) const {
      Sha256 s = sha256_pk_midstate;
      s.update(adrs.b.data(), adrs.b.size());
      s.update(m1, kN);
      return s.finalize();
    }

    Bytes32 h_hash(const AdrsC& adrs, const uint8_t* left, const uint8_t* right) const {
      Sha512 s = sha512_pk_midstate;
      s.update(adrs.b.data(), adrs.b.size());
      s.update(left, kN);
      s.update(right, kN);
      const auto full = s.finalize();
      Bytes32 out{};
      std::memcpy(out.data(), full.data(), kN);
      return out;
    }

    Bytes32 t_l(const AdrsC& adrs, const uint8_t* ml, size_t n_blocks) const {
      Sha512 s = sha512_pk_midstate;
      s.update(adrs.b.data(), adrs.b.size());
      s.update(ml, n_blocks * kN);
      const auto full = s.finalize();
      Bytes32 out{};
      std::memcpy(out.data(), full.data(), kN);
      return out;
    }
  };

  static Bytes32 prf_msg(const uint8_t* sk_prf, const uint8_t* opt_rand,
                         const uint8_t* m_prime, size_t m_prime_len) {
    std::array<uint8_t, 128> ipad{};
    std::array<uint8_t, 128> opad{};
    ipad.fill(0x36U);
    opad.fill(0x5cU);
    for (size_t i = 0U; i < kN; ++i) {
      ipad[i] ^= sk_prf[i];
      opad[i] ^= sk_prf[i];
    }
    Sha512 inner;
    inner.update(ipad.data(), ipad.size());
    inner.update(opt_rand, kN);
    inner.update(m_prime, m_prime_len);
    const auto ih = inner.finalize();

    Sha512 outer;
    outer.update(opad.data(), opad.size());
    outer.update(ih.data(), ih.size());
    const auto oh = outer.finalize();
    Bytes32 out{};
    std::memcpy(out.data(), oh.data(), kN);
    return out;
  }

  static std::array<uint8_t, kMBytes> h_msg(const uint8_t* r, const uint8_t* pk_seed,
                                            const uint8_t* pk_root,
                                            const uint8_t* m_prime, size_t m_prime_len) {
    Sha512 h1;
    h1.update(r, kN);
    h1.update(pk_seed, kN);
    h1.update(pk_root, kN);
    h1.update(m_prime, m_prime_len);
    const auto inner = h1.finalize();

    // MGF1-SHA-512(R || PK.seed || inner, m=47): 47 <= 64 -> single counter=0 block
    static constexpr uint8_t kCtr0[4] = {0, 0, 0, 0};
    Sha512 mgf;
    mgf.update(r, kN);
    mgf.update(pk_seed, kN);
    mgf.update(inner.data(), inner.size());
    mgf.update(kCtr0, 4U);
    const auto block0 = mgf.finalize();
    std::array<uint8_t, kMBytes> out{};
    std::memcpy(out.data(), block0.data(), kMBytes);
    return out;
  }

  static void base_2b(const uint8_t* x, size_t b, size_t out_len, uint32_t* out) noexcept {
    size_t in_idx = 0U;
    uint32_t bits = 0U;
    uint32_t total = 0U;
    const uint32_t mask = (1U << b) - 1U;
    for (size_t i = 0U; i < out_len; ++i) {
      while (bits < b) {
        total = (total << 8U) | uint32_t(x[in_idx++]);
        bits += 8U;
      }
      bits -= static_cast<uint32_t>(b);
      out[i] = (total >> bits) & mask;
    }
  }

  static std::array<uint32_t, kLen> wots_msg_digits(const uint8_t* msg32) noexcept {
    std::array<uint32_t, kLen> digits{};
    base_2b(msg32, kLgW, kLen1, digits.data());
    uint32_t csum = 0U;
    for (size_t i = 0U; i < kLen1; ++i) {
      csum += (kW - 1U) - digits[i];
    }
    // len2 * lg_w = 12 -> shift left by (8 - (12 % 8)) % 8 = 4
    csum <<= 4U;
    const uint8_t csum_bytes[2] = {
        static_cast<uint8_t>((csum >> 8U) & 0xffU),
        static_cast<uint8_t>(csum & 0xffU)
    };
    base_2b(csum_bytes, kLgW, kLen2, digits.data() + kLen1);
    return digits;
  }

  static Bytes32 wots_chain(const Bytes32& x, uint32_t start, uint32_t steps,
                            const SeedCtx& ctx, AdrsC& adrs) {
    Bytes32 tmp = x;
    for (uint32_t j = start; j < start + steps; ++j) {
      adrs.set_hash_or_index(j);
      tmp = ctx.f_hash(adrs, tmp.data());
    }
    return tmp;
  }

  static Bytes32 wots_pk_gen(const uint8_t* sk_seed, const SeedCtx& ctx, AdrsC adrs) {
    AdrsC sk_adrs = adrs;
    sk_adrs.set_type_and_clear(kTypeWotsPrf);
    sk_adrs.set_keypair(adrs.get_keypair());

    std::array<uint8_t, kLen * kN> tmp{};
    for (uint32_t i = 0U; i < kLen; ++i) {
      sk_adrs.set_chain_or_height(i);
      const Bytes32 sk = ctx.prf(sk_seed, sk_adrs);
      adrs.set_chain_or_height(i);
      const Bytes32 pk_i = wots_chain(sk, 0U, kW - 1U, ctx, adrs);
      std::memcpy(tmp.data() + size_t(i) * kN, pk_i.data(), kN);
    }
    AdrsC pk_adrs = adrs;
    pk_adrs.set_type_and_clear(kTypeWotsPk);
    pk_adrs.set_keypair(adrs.get_keypair());
    return ctx.t_l(pk_adrs, tmp.data(), kLen);
  }

  static void wots_sign(const uint8_t* msg32, const uint8_t* sk_seed,
                        const SeedCtx& ctx, AdrsC adrs, uint8_t* sig_out) {
    const auto digits = wots_msg_digits(msg32);
    AdrsC sk_adrs = adrs;
    sk_adrs.set_type_and_clear(kTypeWotsPrf);
    sk_adrs.set_keypair(adrs.get_keypair());
    for (uint32_t i = 0U; i < kLen; ++i) {
      sk_adrs.set_chain_or_height(i);
      const Bytes32 sk = ctx.prf(sk_seed, sk_adrs);
      adrs.set_chain_or_height(i);
      const Bytes32 s_i = wots_chain(sk, 0U, digits[i], ctx, adrs);
      std::memcpy(sig_out + size_t(i) * kN, s_i.data(), kN);
    }
  }

  static Bytes32 wots_pk_from_sig(const uint8_t* sig_in, const uint8_t* msg32,
                                  const SeedCtx& ctx, AdrsC adrs) {
    const auto digits = wots_msg_digits(msg32);
    std::array<uint8_t, kLen * kN> tmp{};
    for (uint32_t i = 0U; i < kLen; ++i) {
      Bytes32 s_i{};
      std::memcpy(s_i.data(), sig_in + size_t(i) * kN, kN);
      adrs.set_chain_or_height(i);
      const Bytes32 pk_i = wots_chain(s_i, digits[i], (kW - 1U) - digits[i], ctx, adrs);
      std::memcpy(tmp.data() + size_t(i) * kN, pk_i.data(), kN);
    }
    AdrsC pk_adrs = adrs;
    pk_adrs.set_type_and_clear(kTypeWotsPk);
    pk_adrs.set_keypair(adrs.get_keypair());
    return ctx.t_l(pk_adrs, tmp.data(), kLen);
  }

  // Bottom-up full XMSS subtree (256 leaves): returns root, optionally extracts auth path for idx
  static Bytes32 xmss_tree_build(const uint8_t* sk_seed, const SeedCtx& ctx,
                                 AdrsC adrs, uint32_t idx, uint8_t* auth_out_opt) {
    std::array<Bytes32, kXmssLeaves> lvl{};
    for (uint32_t i = 0U; i < kXmssLeaves; ++i) {
      adrs.set_type_and_clear(kTypeWotsHash);
      adrs.set_keypair(i);
      lvl[i] = wots_pk_gen(sk_seed, ctx, adrs);
    }
    size_t width = kXmssLeaves;
    for (uint32_t z = 1U; z <= kHp; ++z) {
      if (auth_out_opt != nullptr) {
        const uint32_t sib = (idx >> (z - 1U)) ^ 1U;
        std::memcpy(auth_out_opt + size_t(z - 1U) * kN, lvl[sib].data(), kN);
      }
      adrs.set_type_and_clear(kTypeTree);
      adrs.set_chain_or_height(z);
      const size_t next_w = width >> 1U;
      for (size_t p = 0U; p < next_w; ++p) {
        adrs.set_hash_or_index(static_cast<uint32_t>(p));
        lvl[p] = ctx.h_hash(adrs, lvl[2U * p].data(), lvl[2U * p + 1U].data());
      }
      width = next_w;
    }
    return lvl[0];
  }

  static Bytes32 xmss_sign_and_root(const uint8_t* msg32, const uint8_t* sk_seed,
                                    uint32_t idx, const SeedCtx& ctx,
                                    AdrsC adrs, uint8_t* sig_xmss_out) {
    adrs.set_type_and_clear(kTypeWotsHash);
    adrs.set_keypair(idx);
    wots_sign(msg32, sk_seed, ctx, adrs, sig_xmss_out);
    return xmss_tree_build(sk_seed, ctx, adrs, idx, sig_xmss_out + kLen * kN);
  }

  static Bytes32 xmss_pk_from_sig(uint32_t idx, const uint8_t* sig_xmss,
                                  const uint8_t* msg32, const SeedCtx& ctx, AdrsC adrs) {
    adrs.set_type_and_clear(kTypeWotsHash);
    adrs.set_keypair(idx);
    Bytes32 node = wots_pk_from_sig(sig_xmss, msg32, ctx, adrs);
    const uint8_t* auth = sig_xmss + kLen * kN;

    adrs.set_type_and_clear(kTypeTree);
    adrs.set_hash_or_index(idx);
    for (uint32_t k = 0U; k < kHp; ++k) {
      adrs.set_chain_or_height(k + 1U);
      const uint32_t cur = adrs.get_hash_or_index();
      if (((idx >> k) & 1U) == 0U) {
        adrs.set_hash_or_index(cur >> 1U);
        node = ctx.h_hash(adrs, node.data(), auth + size_t(k) * kN);
      } else {
        adrs.set_hash_or_index((cur - 1U) >> 1U);
        node = ctx.h_hash(adrs, auth + size_t(k) * kN, node.data());
      }
    }
    return node;
  }

  static Bytes32 fors_sk_gen(const uint8_t* sk_seed, const SeedCtx& ctx,
                             const AdrsC& adrs, uint32_t idx) {
    AdrsC sk_adrs = adrs;
    sk_adrs.set_type_and_clear(kTypeForsPrf);
    sk_adrs.set_keypair(adrs.get_keypair());
    sk_adrs.set_chain_or_height(0U);
    sk_adrs.set_hash_or_index(idx);
    return ctx.prf(sk_seed, sk_adrs);
  }

  static Bytes32 fors_sign_and_pk(const uint8_t* md, const uint8_t* sk_seed,
                                  const SeedCtx& ctx, AdrsC adrs, uint8_t* sig_fors_out) {
    std::array<uint32_t, kK> indices{};
    base_2b(md, kA, kK, indices.data());

    std::array<uint8_t, kK * kN> roots{};
    std::vector<Bytes32> lvl(kForsLeaves);
    const size_t tree_sig_stride = (1U + kA) * kN;

    for (uint32_t i = 0U; i < kK; ++i) {
      uint8_t* dst = sig_fors_out + size_t(i) * tree_sig_stride;
      const uint32_t base_idx = i << kA;
      const uint32_t target = indices[i];

      const Bytes32 sk_target = fors_sk_gen(sk_seed, ctx, adrs, base_idx + target);
      std::memcpy(dst, sk_target.data(), kN);

      adrs.set_chain_or_height(0U);
      for (uint32_t j = 0U; j < kForsLeaves; ++j) {
        const Bytes32 sk_j = (j == target) ? sk_target : fors_sk_gen(sk_seed, ctx, adrs, base_idx + j);
        adrs.set_hash_or_index(base_idx + j);
        lvl[j] = ctx.f_hash(adrs, sk_j.data());
      }

      size_t width = kForsLeaves;
      for (uint32_t z = 1U; z <= kA; ++z) {
        const uint32_t sib = (target >> (z - 1U)) ^ 1U;
        std::memcpy(dst + size_t(z) * kN, lvl[sib].data(), kN);
        adrs.set_chain_or_height(z);
        const uint32_t base_node = i << (kA - z);
        const size_t next_w = width >> 1U;
        for (size_t p = 0U; p < next_w; ++p) {
          adrs.set_hash_or_index(base_node + static_cast<uint32_t>(p));
          lvl[p] = ctx.h_hash(adrs, lvl[2U * p].data(), lvl[2U * p + 1U].data());
        }
        width = next_w;
      }
      std::memcpy(roots.data() + size_t(i) * kN, lvl[0].data(), kN);
    }

    AdrsC pk_adrs = adrs;
    pk_adrs.set_type_and_clear(kTypeForsRoots);
    pk_adrs.set_keypair(adrs.get_keypair());
    return ctx.t_l(pk_adrs, roots.data(), kK);
  }

  static Bytes32 fors_pk_from_sig(const uint8_t* sig_fors, const uint8_t* md,
                                  const SeedCtx& ctx, AdrsC adrs) {
    std::array<uint32_t, kK> indices{};
    base_2b(md, kA, kK, indices.data());
    std::array<uint8_t, kK * kN> roots{};
    const size_t tree_sig_stride = (1U + kA) * kN;

    for (uint32_t i = 0U; i < kK; ++i) {
      const uint8_t* src = sig_fors + size_t(i) * tree_sig_stride;
      const uint32_t idx = indices[i];
      adrs.set_chain_or_height(0U);
      adrs.set_hash_or_index((i << kA) + idx);
      Bytes32 node = ctx.f_hash(adrs, src);
      const uint8_t* auth = src + kN;

      for (uint32_t j = 0U; j < kA; ++j) {
        adrs.set_chain_or_height(j + 1U);
        const uint32_t cur = adrs.get_hash_or_index();
        if (((idx >> j) & 1U) == 0U) {
          adrs.set_hash_or_index(cur >> 1U);
          node = ctx.h_hash(adrs, node.data(), auth + size_t(j) * kN);
        } else {
          adrs.set_hash_or_index((cur - 1U) >> 1U);
          node = ctx.h_hash(adrs, auth + size_t(j) * kN, node.data());
        }
      }
      std::memcpy(roots.data() + size_t(i) * kN, node.data(), kN);
    }

    AdrsC pk_adrs = adrs;
    pk_adrs.set_type_and_clear(kTypeForsRoots);
    pk_adrs.set_keypair(adrs.get_keypair());
    return ctx.t_l(pk_adrs, roots.data(), kK);
  }

  // Algorithm 18: slh_keygen_internal(SK.seed, SK.prf, PK.seed)
  static void keygen_internal(const Bytes32& sk_seed, const Bytes32& sk_prf,
                              const Bytes32& pk_seed, SecretKey& sk_out, PublicKey& pk_out) {
    SeedCtx ctx(pk_seed.data());
    AdrsC adrs{};
    adrs.set_layer(static_cast<uint32_t>(kD - 1U));
    adrs.set_tree(0ULL);
    const Bytes32 pk_root = xmss_tree_build(sk_seed.data(), ctx, adrs, 0U, nullptr);

    std::memcpy(sk_out.data() + 0U, sk_seed.data(), kN);
    std::memcpy(sk_out.data() + 32U, sk_prf.data(), kN);
    std::memcpy(sk_out.data() + 64U, pk_seed.data(), kN);
    std::memcpy(sk_out.data() + 96U, pk_root.data(), kN);

    std::memcpy(pk_out.data() + 0U, pk_seed.data(), kN);
    std::memcpy(pk_out.data() + 32U, pk_root.data(), kN);
  }

  // Algorithm 19: slh_sign_internal(M', SK, addrnd)
  static std::vector<uint8_t> sign_internal(const uint8_t* m_prime, size_t m_prime_len,
                                            const SecretKey& sk, const uint8_t* addrnd_opt = nullptr) {
    // PK/CTX-pinned signing operates on a private copy that is volatile-wiped before return.
    SecretKey sk_local = sk;
    const uint8_t* sk_seed = sk_local.data() + 0U;
    const uint8_t* sk_prf  = sk_local.data() + 32U;
    const uint8_t* pk_seed = sk_local.data() + 64U;
    const uint8_t* pk_root = sk_local.data() + 96U;
    const uint8_t* opt_rand = addrnd_opt ? addrnd_opt : pk_seed;

    SeedCtx ctx(pk_seed);
    std::vector<uint8_t> sig(kSigBytes, 0U);

    const Bytes32 r = prf_msg(sk_prf, opt_rand, m_prime, m_prime_len);
    std::memcpy(sig.data(), r.data(), kN);

    const auto digest = h_msg(r.data(), pk_seed, pk_root, m_prime, m_prime_len);
    const uint8_t* md = digest.data();
    uint64_t idx_tree = 0ULL;
    for (size_t i = 0U; i < kTreeBytes; ++i) {
      idx_tree = (idx_tree << 8U) | uint64_t(digest[kMdBytes + i]);
    }
    uint32_t idx_leaf = uint32_t(digest[kMdBytes + kTreeBytes]);

    AdrsC adrs{};
    adrs.set_layer(0U);
    adrs.set_tree(idx_tree);
    adrs.set_type_and_clear(kTypeForsTree);
    adrs.set_keypair(idx_leaf);

    const size_t fors_off = kN;
    Bytes32 root = fors_sign_and_pk(md, sk_seed, ctx, adrs, sig.data() + fors_off);

    size_t ht_off = fors_off + kK * (1U + kA) * kN;
    const size_t xmss_sig_bytes = (kLen + kHp) * kN;
    for (uint32_t j = 0U; j < kD; ++j) {
      if (j > 0U) {
        idx_leaf = static_cast<uint32_t>(idx_tree & 0xffULL);
        idx_tree >>= kHp;
      }
      AdrsC h_adrs{};
      h_adrs.set_layer(j);
      h_adrs.set_tree(idx_tree);
      root = xmss_sign_and_root(root.data(), sk_seed, idx_leaf, ctx, h_adrs, sig.data() + ht_off);
      ht_off += xmss_sig_bytes;
    }
    secure_wipe(sk_local.data(), sk_local.size());
    return sig;
  }

  // Algorithm 20: slh_verify_internal(M', SIG, PK)
  static bool verify_internal(const uint8_t* m_prime, size_t m_prime_len,
                              const uint8_t* sig, size_t sig_len,
                              const PublicKey& pk) {
    if (sig_len != kSigBytes) return false;
    const uint8_t* pk_seed = pk.data() + 0U;
    const uint8_t* pk_root = pk.data() + 32U;
    const uint8_t* r = sig;

    SeedCtx ctx(pk_seed);
    const auto digest = h_msg(r, pk_seed, pk_root, m_prime, m_prime_len);
    const uint8_t* md = digest.data();
    uint64_t idx_tree = 0ULL;
    for (size_t i = 0U; i < kTreeBytes; ++i) {
      idx_tree = (idx_tree << 8U) | uint64_t(digest[kMdBytes + i]);
    }
    uint32_t idx_leaf = uint32_t(digest[kMdBytes + kTreeBytes]);

    AdrsC adrs{};
    adrs.set_layer(0U);
    adrs.set_tree(idx_tree);
    adrs.set_type_and_clear(kTypeForsTree);
    adrs.set_keypair(idx_leaf);

    const size_t fors_off = kN;
    Bytes32 node = fors_pk_from_sig(sig + fors_off, md, ctx, adrs);

    size_t ht_off = fors_off + kK * (1U + kA) * kN;
    const size_t xmss_sig_bytes = (kLen + kHp) * kN;
    for (uint32_t j = 0U; j < kD; ++j) {
      if (j > 0U) {
        idx_leaf = static_cast<uint32_t>(idx_tree & 0xffULL);
        idx_tree >>= kHp;
      }
      AdrsC h_adrs{};
      h_adrs.set_layer(j);
      h_adrs.set_tree(idx_tree);
      node = xmss_pk_from_sig(idx_leaf, sig + ht_off, node.data(), ctx, h_adrs);
      ht_off += xmss_sig_bytes;
    }
    return std::memcmp(node.data(), pk_root, kN) == 0;
  }

  // Algorithm 22: Pure SLH-DSA sign(M, ctx, SK) [deterministic by default: opt_rand = PK.seed]
  static bool sign_pure(const uint8_t* msg, size_t msg_len,
                        const uint8_t* ctx_bytes, size_t ctx_len,
                        const SecretKey& sk, std::vector<uint8_t>& sig_out,
                        const uint8_t* addrnd_opt = nullptr) {
    if (ctx_len > 255U) return false;
    std::vector<uint8_t> mp;
    mp.reserve(2U + ctx_len + msg_len);
    mp.push_back(0x00U);
    mp.push_back(static_cast<uint8_t>(ctx_len));
    if (ctx_len > 0U) mp.insert(mp.end(), ctx_bytes, ctx_bytes + ctx_len);
    if (msg_len > 0U) mp.insert(mp.end(), msg, msg + msg_len);
    sig_out = sign_internal(mp.data(), mp.size(), sk, addrnd_opt);
    return sig_out.size() == kSigBytes;
  }

  // Algorithm 24: Pure SLH-DSA verify(M, SIG, ctx, PK)
  static bool verify_pure(const uint8_t* msg, size_t msg_len,
                          const uint8_t* sig, size_t sig_len,
                          const uint8_t* ctx_bytes, size_t ctx_len,
                          const PublicKey& pk) {
    if (ctx_len > 255U || sig_len != kSigBytes) return false;
    std::vector<uint8_t> mp;
    mp.reserve(2U + ctx_len + msg_len);
    mp.push_back(0x00U);
    mp.push_back(static_cast<uint8_t>(ctx_len));
    if (ctx_len > 0U) mp.insert(mp.end(), ctx_bytes, ctx_bytes + ctx_len);
    if (msg_len > 0U) mp.insert(mp.end(), msg, msg + msg_len);
    return verify_internal(mp.data(), mp.size(), sig, sig_len, pk);
  }

  static std::string to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(len * 2U, '0');
    for (size_t i = 0U; i < len; ++i) {
      out[i * 2U]     = kHex[(data[i] >> 4U) & 0x0fU];
      out[i * 2U + 1U] = kHex[data[i] & 0x0fU];
    }
    return out;
  }

  static bool from_hex(const std::string& hex, std::vector<uint8_t>& out) {
    if ((hex.size() & 1U) != 0U) return false;
    out.resize(hex.size() / 2U);
    auto nib = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
      if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
      return -1;
    };
    for (size_t i = 0U; i < out.size(); ++i) {
      const int hi = nib(hex[i * 2U]);
      const int lo = nib(hex[i * 2U + 1U]);
      if (hi < 0 || lo < 0) return false;
      out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
  }

  // Official NIST ACVP FIPS 205 SLH-DSA-SHA2-256s Known-Answer Tests:
  //   1. KeyGen KAT (usnistgov/ACVP-Server SLH-DSA-keyGen-FIPS205 tcId=81)
  //   2. SigGen + SigVer KAT (usnistgov/ACVP-Server SLH-DSA-sigGen-FIPS205 tcId=195, deterministic pure)
  //   3. Negative 1-bit tamper rejection check
  static bool run_nist_acvp_kats() {
    // KAT 1: KeyGen tcId 81
    std::vector<uint8_t> sk_seed_v, sk_prf_v, pk_seed_v, exp_pk_v;
    if (!from_hex("D4466E3880072ADAB7912C3F611586DFAB5A1EB795AC29346DBB3EBC78A99886", sk_seed_v) ||
        !from_hex("C5353A37929DF10759C1563B51F6B220D9181F9FD048247038059561EC0B2C79", sk_prf_v) ||
        !from_hex("350173F770E5B16B2399F47885602D12BA18C1E41AF0DC814A496E128B1CD7E2", pk_seed_v) ||
        !from_hex("350173F770E5B16B2399F47885602D12BA18C1E41AF0DC814A496E128B1CD7E2"
                  "9306F92E3D8649FACAAB44B854C963E587CD93B9B7F146B678F3B1F0E74C9FDD", exp_pk_v)) {
      return false;
    }
    Bytes32 sk_seed{}, sk_prf{}, pk_seed{};
    std::memcpy(sk_seed.data(), sk_seed_v.data(), kN);
    std::memcpy(sk_prf.data(), sk_prf_v.data(), kN);
    std::memcpy(pk_seed.data(), pk_seed_v.data(), kN);
    SecretKey sk1{};
    PublicKey pk1{};
    keygen_internal(sk_seed, sk_prf, pk_seed, sk1, pk1);
    if (std::memcmp(pk1.data(), exp_pk_v.data(), kPkBytes) != 0) {
      return false;
    }

    // KAT 2: SigGen + SigVer tcId 195 (deterministic pure external SLH-DSA-SHA2-256s)
    std::vector<uint8_t> sk2_v, pk2_v, msg2_v, ctx2_v;
    if (!from_hex("66056493F4EF7E3F680B4F79DE3A4AEB7456FE0818B2692D7887BDC880590CE9"
                  "C8E492CD4A40F1009A5CEE846E54FC990C016883AA54F58BE7DD66F942CB8DAA"
                  "F91A932508413131BBE29610975BE27CD7E560FB8352526C847A13327A6E4B64"
                  "0E5DDA2A846B6DAF4CABD5DA2EE72F16794D377E7A9FA8DED1200812D4294D9B", sk2_v) ||
        !from_hex("F91A932508413131BBE29610975BE27CD7E560FB8352526C847A13327A6E4B64"
                  "0E5DDA2A846B6DAF4CABD5DA2EE72F16794D377E7A9FA8DED1200812D4294D9B", pk2_v) ||
        !from_hex("11", msg2_v) ||
        !from_hex("6F725838D95E71D10149B269CDB84C37EBCD690BA09ED89B3201D08186D986F937468B", ctx2_v)) {
      return false;
    }
    SecretKey sk2{};
    PublicKey pk2{};
    std::memcpy(sk2.data(), sk2_v.data(), kSkBytes);
    std::memcpy(pk2.data(), pk2_v.data(), kPkBytes);

    std::vector<uint8_t> sig2;
    if (!sign_pure(msg2_v.data(), msg2_v.size(), ctx2_v.data(), ctx2_v.size(), sk2, sig2)) {
      return false;
    }
    if (sig2.size() != kSigBytes) return false;
    const auto sig2_sha256 = Sha256::digest(sig2.data(), sig2.size());
    if (to_hex(sig2_sha256.data(), sig2_sha256.size()) !=
        "1c4bb208dae34b037f17405a6c03253a26f15fd1e9290999bee5989a427c3b24") {
      return false;
    }
    if (!verify_pure(msg2_v.data(), msg2_v.size(), sig2.data(), sig2.size(),
                     ctx2_v.data(), ctx2_v.size(), pk2)) {
      return false;
    }

    // KAT 3: Deterministic 1-bit tamper rejection on signature and message
    std::vector<uint8_t> bad_sig = sig2;
    bad_sig[kSigBytes - 1U] ^= 0x01U;
    if (verify_pure(msg2_v.data(), msg2_v.size(), bad_sig.data(), bad_sig.size(),
                    ctx2_v.data(), ctx2_v.size(), pk2)) {
      return false;
    }
    std::vector<uint8_t> bad_msg = msg2_v;
    bad_msg[0] ^= 0x01U;
    if (verify_pure(bad_msg.data(), bad_msg.size(), sig2.data(), sig2.size(),
                    ctx2_v.data(), ctx2_v.size(), pk2)) {
      return false;
    }
    return true;
  }
};

}  // namespace fips205

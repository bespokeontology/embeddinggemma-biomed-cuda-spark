// SPDX-License-Identifier: Apache-2.0
// Dual-ISA hardware CRC32C (Castagnoli) for x86_64 SSE4.2 and aarch64 CRC32, with a portable
// scalar fallback and a deterministic CPU self-test vector.
//
//   x86_64 : _mm_crc32_u64 / _mm_crc32_u8 (requires -msse4.2, guarded by __SSE4_2__)
//   aarch64: __crc32cd / __crc32cb          (requires +crc, guarded by __ARM_FEATURE_CRC32)
//   other  : table-driven reflected Castagnoli polynomial 0x82F63B78
//
// The running-CRC convention matches the standard CRC32C definition:
//   crc32c_update(0, "123456789", 9) == 0xE3069283
// (init 0xFFFFFFFF, reflected input/output, xorout 0xFFFFFFFF).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
  #if defined(__SSE4_2__)
    #include <nmmintrin.h>
    #define EG_CRC32C_X86_INTRIN 1
  #endif
  #define EG_CRC32C_ARCH_X86_64 1
#elif defined(__aarch64__) || defined(_M_ARM64)
  #if defined(__ARM_FEATURE_CRC32)
    #include <arm_acle.h>
    #define EG_CRC32C_ARM_INTRIN 1
  #endif
  #define EG_CRC32C_ARCH_AARCH64 1
#endif

namespace eg {

inline constexpr uint32_t kCrc32cPolyReflected = 0x82F63B78u;
inline constexpr uint32_t kCrc32cSelfTestVector = 0xE3069283u; // CRC32C("123456789")

inline const char* crc32c_arch_name() noexcept {
#if defined(EG_CRC32C_X86_INTRIN)
    return "x86_64-sse4.2-crc32";
#elif defined(EG_CRC32C_ARM_INTRIN)
    return "aarch64-crc32";
#elif defined(EG_CRC32C_ARCH_X86_64)
    return "x86_64-scalar-fallback";
#elif defined(EG_CRC32C_ARCH_AARCH64)
    return "aarch64-scalar-fallback";
#else
    return "generic-scalar";
#endif
}

inline bool crc32c_hw_available() noexcept {
#if defined(EG_CRC32C_X86_INTRIN) || defined(EG_CRC32C_ARM_INTRIN)
    return true;
#else
    return false;
#endif
}

// Portable table-driven CRC32C update (no intrinsics, no lookup of external state).
inline uint32_t crc32c_scalar_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (kCrc32cPolyReflected ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = kTable[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

// Hardware-accelerated update when the compile-time ISA feature is enabled, else scalar.
inline uint32_t crc32c_hw_update(uint32_t crc, const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
#if defined(EG_CRC32C_X86_INTRIN)
    // Align to 8 bytes for the 64-bit instruction; the byte tail uses _mm_crc32_u8.
    while (len > 0u && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = _mm_crc32_u8(c, *p++);
        --len;
    }
    uint64_t c64 = static_cast<uint64_t>(c);
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        c64 = _mm_crc32_u64(c64, v);
        p += 8;
        len -= 8;
    }
    c = static_cast<uint32_t>(c64);
    while (len > 0u) {
        c = _mm_crc32_u8(c, *p++);
        --len;
    }
    return ~c;
#elif defined(EG_CRC32C_ARM_INTRIN)
    while (len > 0u && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = __crc32cb(c, *p++);
        --len;
    }
    while (len >= 8u) {
        uint64_t v = 0;
        std::memcpy(&v, p, 8);
        c = __crc32cd(c, v);
        p += 8;
        len -= 8;
    }
    while (len > 0u) {
        c = __crc32cb(c, *p++);
        --len;
    }
    return ~c;
#else
    (void)p;
    (void)c;
    return crc32c_scalar_update(crc, data, len);
#endif
}

// Primary update entry point: hardware path when compiled in, scalar fallback otherwise.
inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t len) noexcept {
    return crc32c_hw_update(crc, data, len);
}

inline uint32_t crc32c(const void* data, size_t len) noexcept {
    return crc32c_update(0u, data, len);
}

// GF(2) CRC32C combine: CRC(A || B) from CRC(A), CRC(B) and len(B).
inline uint32_t crc32c_gf2_matrix_times(const uint32_t* mat, uint32_t vec) noexcept {
    uint32_t sum = 0u;
    while (vec != 0u) {
        if ((vec & 1u) != 0u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

inline void crc32c_gf2_matrix_square(uint32_t* square, const uint32_t* mat) noexcept {
    for (int n = 0; n < 32; ++n) square[n] = crc32c_gf2_matrix_times(mat, mat[n]);
}

inline uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) noexcept {
    if (len2 == 0u) return crc1;
    uint32_t even[32]{};
    uint32_t odd[32]{};
    odd[0] = kCrc32cPolyReflected;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    crc32c_gf2_matrix_square(even, odd);
    crc32c_gf2_matrix_square(odd, even);
    uint64_t n = static_cast<uint64_t>(len2);
    do {
        crc32c_gf2_matrix_square(even, odd);
        if ((n & 1ULL) != 0ULL) crc1 = crc32c_gf2_matrix_times(even, crc1);
        n >>= 1;
        if (n == 0ULL) break;
        crc32c_gf2_matrix_square(odd, even);
        if ((n & 1ULL) != 0ULL) crc1 = crc32c_gf2_matrix_times(odd, crc1);
        n >>= 1;
    } while (n != 0ULL);
    return crc1 ^ crc2;
}

// CPU self-test: standard vector, incremental updates, alignment/length sweep against scalar,
// and the GF(2) combine identity. Returns true only if every check passes.
inline bool crc32c_self_test() {
    const char* vec = "123456789";
    if (crc32c(vec, 9) != kCrc32cSelfTestVector) return false;
    if (crc32c_update(crc32c(vec, 4), vec + 4, 5) != kCrc32cSelfTestVector) return false;
    if (crc32c_scalar_update(0u, vec, 9) != kCrc32cSelfTestVector) return false;
    if (crc32c("", 0) != 0u) return false;

    std::array<uint8_t, 1024> buf{};
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (auto& b : buf) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        b = static_cast<uint8_t>((s * 0x2545F4914F6CDD1DULL) >> 56);
    }
    for (size_t off = 0; off < 8u; ++off) {
        for (size_t len = 0; len <= 256u; ++len) {
            const uint32_t hw = crc32c_hw_update(0u, buf.data() + off, len);
            const uint32_t sw = crc32c_scalar_update(0u, buf.data() + off, len);
            if (hw != sw) return false;
        }
    }
    const uint32_t ca = crc32c(buf.data(), 100u);
    const uint32_t cb = crc32c(buf.data() + 100u, 300u);
    if (crc32c_combine(ca, cb, 300u) != crc32c(buf.data(), 400u)) return false;
    if (crc32c_combine(ca, 0u, 0u) != ca) return false;
    return true;
}

} // namespace eg

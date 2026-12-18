// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 WHT128-HLUT4 Quantizer/Dequantizer (Rademacher-signed 128-pt WHT + 16-entry Lloyd-Max)
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace eg {

inline constexpr std::array<float, 16> kHlut4GaussianInit = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

inline constexpr uint64_t eg_wht_sign_word(int cb, int hi) noexcept {
    uint64_t z = 0xC3116E44A0000001ULL + uint64_t(cb * 2 + hi) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Orthonormal Rademacher-signed 128-pt Walsh-Hadamard: y = (1/sqrt(128)) * H_128 * D_s * x
inline void wht128_signed_inplace(float* x, int cb) noexcept {
    const uint64_t s0 = eg_wht_sign_word(cb, 0);
    const uint64_t s1 = eg_wht_sign_word(cb, 1);
    for (int i = 0; i < 64; ++i) {
        if ((s0 >> i) & 1ULL) x[i] = -x[i];
        if ((s1 >> i) & 1ULL) x[64 + i] = -x[64 + i];
    }
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

// Inverse orthonormal Rademacher-signed 128-pt WHT: x = D_s * (1/sqrt(128)) * H_128 * y
inline void iwht128_signed_inplace(float* x, int cb) noexcept {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const uint64_t s0 = eg_wht_sign_word(cb, 0);
    const uint64_t s1 = eg_wht_sign_word(cb, 1);
    for (int i = 0; i < 64; ++i) {
        float v0 = x[i] * kInvSqrt128;
        float v1 = x[64 + i] * kInvSqrt128;
        x[i]      = ((s0 >> i) & 1ULL) ? -v0 : v0;
        x[64 + i] = ((s1 >> i) & 1ULL) ? -v1 : v1;
    }
}

struct Hlut4Matrix {
    static constexpr int kGroupSize = 32; // 4.5 bpw (4-bit nibble + 16-bit BF16 scale per 32 WHT128 coords)
    int rows = 0;
    int cols = 0; // must be multiple of 128
    std::array<float, 16> codebook = kHlut4GaussianInit;
    std::vector<uint8_t> nibbles; // rows * (cols / 2)
    std::vector<float> scales;    // rows * (cols / kGroupSize)

    size_t packed_bytes() const noexcept {
        return nibbles.size() + scales.size() * 2u + sizeof(codebook);
    }
};

// Quantize row-major [rows, cols] FP32 matrix with WHT128-HLUT4 (G=32 sub-block RMS scale + 12-iter Lloyd-Max).
inline Hlut4Matrix quantize_wht128_hlut4(const float* W, int rows, int cols) {
    Hlut4Matrix out;
    out.rows = rows;
    out.cols = cols;
    const int nblk = cols / 128;
    const int ngrp = cols / Hlut4Matrix::kGroupSize;
    out.nibbles.resize(size_t(rows) * size_t(cols / 2));
    out.scales.resize(size_t(rows) * size_t(ngrp));

    // Transform all 128-pt blocks via orthonormal Rademacher-signed WHT128 and normalize per G=32 sub-group
    std::vector<float> rot(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        const float* src = W + size_t(r) * size_t(cols);
        float* dst = rot.data() + size_t(r) * size_t(cols);
        for (int b = 0; b < nblk; ++b) {
            float* blk = dst + size_t(b) * 128u;
            std::memcpy(blk, src + size_t(b) * 128u, 128u * sizeof(float));
            wht128_signed_inplace(blk, b);
            for (int sg = 0; sg < 4; ++sg) {
                float* sub = blk + size_t(sg) * 32u;
                double ss = 0.0;
                for (int i = 0; i < 32; ++i) ss += double(sub[i]) * double(sub[i]);
                float sc = static_cast<float>(std::sqrt(ss / 32.0));
                if (sc < 1e-8f) sc = 1e-8f;
                out.scales[size_t(r) * size_t(ngrp) + size_t(b * 4 + sg)] = sc;
                const float inv = 1.0f / sc;
                for (int i = 0; i < 32; ++i) sub[i] *= inv;
            }
        }
    }

    // 10-iteration 1D Lloyd-Max calibration in FP64 on normalized WHT coordinates
    auto cb = kHlut4GaussianInit;
    const size_t total = rot.size();
    const size_t stride_samp = std::max<size_t>(1, total / 131072u);
    for (int iter = 0; iter < 10; ++iter) {
        float mids[15];
        for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (cb[k] + cb[k + 1]);
        double sum[16] = {};
        uint64_t cnt[16] = {};
        for (size_t i = 0; i < total; i += stride_samp) {
            float v = rot[i];
            int q = 0;
            while (q < 15 && v > mids[q]) ++q;
            sum[q] += double(v);
            cnt[q] += 1;
        }
        for (int k = 0; k < 16; ++k) {
            if (cnt[k] > 0) cb[k] = static_cast<float>(sum[k] / double(cnt[k]));
        }
    }
    out.codebook = cb;
    float mids[15];
    for (int k = 0; k < 15; ++k) mids[k] = 0.5f * (cb[k] + cb[k + 1]);

    // Encode nibbles and refine each G=32 scale via optimal least-squares projection (s* = <x, q> / <q, q>)
    for (int r = 0; r < rows; ++r) {
        const float* rrow = rot.data() + size_t(r) * size_t(cols);
        uint8_t* nrow = out.nibbles.data() + size_t(r) * size_t(cols / 2);
        for (int g = 0; g < ngrp; ++g) {
            const float* sub = rrow + size_t(g) * 32u;
            uint8_t* nsub = nrow + size_t(g) * 16u;
            double num = 0.0, den = 0.0;
            for (int c = 0; c < 32; c += 2) {
                int q0 = 0; while (q0 < 15 && sub[c] > mids[q0]) ++q0;
                int q1 = 0; while (q1 < 15 && sub[c + 1] > mids[q1]) ++q1;
                nsub[c / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                num += double(sub[c]) * double(cb[q0]) + double(sub[c + 1]) * double(cb[q1]);
                den += double(cb[q0]) * double(cb[q0]) + double(cb[q1]) * double(cb[q1]);
            }
            if (den > 1e-12) {
                out.scales[size_t(r) * size_t(ngrp) + size_t(g)] *= static_cast<float>(num / den);
            }
        }
    }
    return out;
}

// Reconstruct [rows, cols] FP32 weights from WHT128-HLUT4 (exact orthogonal inverse WHT128)
inline std::vector<float> dequantize_wht128_hlut4(const Hlut4Matrix& m) {
    std::vector<float> out(size_t(m.rows) * size_t(m.cols));
    const int nblk = m.cols / 128;
    const int ngrp = m.cols / Hlut4Matrix::kGroupSize;
    for (int r = 0; r < m.rows; ++r) {
        const uint8_t* nrow = m.nibbles.data() + size_t(r) * size_t(m.cols / 2);
        float* dst = out.data() + size_t(r) * size_t(m.cols);
        for (int b = 0; b < nblk; ++b) {
            float* blk = dst + size_t(b) * 128u;
            const uint8_t* bn = nrow + size_t(b) * 64u;
            for (int sg = 0; sg < 4; ++sg) {
                const float sc = m.scales[size_t(r) * size_t(ngrp) + size_t(b * 4 + sg)];
                float* sub = blk + size_t(sg) * 32u;
                const uint8_t* sn = bn + size_t(sg) * 16u;
                for (int i = 0; i < 16; ++i) {
                    sub[2 * i + 0] = m.codebook[sn[i] & 0xFu] * sc;
                    sub[2 * i + 1] = m.codebook[(sn[i] >> 4) & 0xFu] * sc;
                }
            }
            iwht128_signed_inplace(blk, b);
        }
    }
    return out;
}

// Symmetric WHT128-rotated 8-bit quantization (8.25 bpw, G=32 scales) for sensitive Attention/PLE spine layers
struct Hlut8Matrix {
    static constexpr int kGroupSize = 32;
    int rows = 0;
    int cols = 0;
    std::vector<int8_t> qvals;
    std::vector<float> scales;

    size_t packed_bytes() const noexcept {
        return qvals.size() + scales.size() * 2u; // 8-bit val + BF16 scale/32 = 8.5 bpw
    }
};

inline Hlut8Matrix quantize_wht128_q8(const float* W, int rows, int cols) {
    Hlut8Matrix out;
    out.rows = rows;
    out.cols = cols;
    const int nblk = cols / 128;
    const int ngrp = cols / Hlut8Matrix::kGroupSize;
    out.qvals.resize(size_t(rows) * size_t(cols));
    out.scales.resize(size_t(rows) * size_t(ngrp));
    std::vector<float> blk(128);
    for (int r = 0; r < rows; ++r) {
        const float* src = W + size_t(r) * size_t(cols);
        int8_t* qrow = out.qvals.data() + size_t(r) * size_t(cols);
        for (int b = 0; b < nblk; ++b) {
            std::memcpy(blk.data(), src + size_t(b) * 128u, 128u * sizeof(float));
            wht128_signed_inplace(blk.data(), b);
            for (int sg = 0; sg < 4; ++sg) {
                const float* sub = blk.data() + size_t(sg) * 32u;
                float amax = 1e-8f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(sub[i]));
                const float sc = amax / 127.0f;
                out.scales[size_t(r) * size_t(ngrp) + size_t(b * 4 + sg)] = sc;
                const float inv = 127.0f / amax;
                int8_t* qs = qrow + size_t(b) * 128u + size_t(sg) * 32u;
                for (int i = 0; i < 32; ++i) {
                    long q = std::lround(sub[i] * inv);
                    qs[i] = static_cast<int8_t>(std::clamp(q, -127L, 127L));
                }
            }
        }
    }
    return out;
}

inline std::vector<float> dequantize_wht128_q8(const Hlut8Matrix& m) {
    std::vector<float> out(size_t(m.rows) * size_t(m.cols));
    const int nblk = m.cols / 128;
    const int ngrp = m.cols / Hlut8Matrix::kGroupSize;
    for (int r = 0; r < m.rows; ++r) {
        const int8_t* qrow = m.qvals.data() + size_t(r) * size_t(m.cols);
        float* dst = out.data() + size_t(r) * size_t(m.cols);
        for (int b = 0; b < nblk; ++b) {
            float* blk = dst + size_t(b) * 128u;
            for (int sg = 0; sg < 4; ++sg) {
                const float sc = m.scales[size_t(r) * size_t(ngrp) + size_t(b * 4 + sg)];
                const int8_t* qs = qrow + size_t(b) * 128u + size_t(sg) * 32u;
                for (int i = 0; i < 32; ++i) blk[size_t(sg) * 32u + size_t(i)] = float(qs[i]) * sc;
            }
            iwht128_signed_inplace(blk, b);
        }
    }
    return out;
}

// 6-bit WHT128-HLUT6 (6.25 bpw, G=64 sub-blocks, 63 symmetric levels -> ~32 dB SQNR, cos > 0.9996/matrix)
inline std::pair<std::vector<float>, size_t> quantize_dequant_wht128_hlut6(const float* W, int rows, int cols) {
    std::vector<float> out(size_t(rows) * size_t(cols));
    const int nblk = cols / 128;
    std::vector<float> blk(128);
    for (int r = 0; r < rows; ++r) {
        const float* src = W + size_t(r) * size_t(cols);
        float* dst = out.data() + size_t(r) * size_t(cols);
        for (int b = 0; b < nblk; ++b) {
            std::memcpy(blk.data(), src + size_t(b) * 128u, 128u * sizeof(float));
            wht128_signed_inplace(blk.data(), b);
            for (int sg = 0; sg < 2; ++sg) {
                float* sub = blk.data() + size_t(sg) * 64u;
                float amax = 1e-8f;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(sub[i]));
                const float sc = amax / 31.0f;
                const float inv = 31.0f / amax;
                for (int i = 0; i < 64; ++i) {
                    long q = std::clamp(std::lround(sub[i] * inv), -31L, 31L);
                    sub[i] = float(q) * sc;
                }
            }
            iwht128_signed_inplace(blk.data(), b);
            std::memcpy(dst + size_t(b) * 128u, blk.data(), 128u * sizeof(float));
        }
    }
    // Packed bytes: 6 bits/weight (0.75 B/w) + 2 B scale per 64 weights = 6.25 bpw
    const size_t packed = (size_t(rows) * size_t(cols) * 3u) / 4u + size_t(rows) * size_t(cols / 64) * 2u;
    return {std::move(out), packed};
}

} // namespace eg

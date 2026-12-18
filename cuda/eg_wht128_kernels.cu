// SPDX-License-Identifier: Apache-2.0
// Blackwell (sm_120 RTX PRO 6000) and DGX Spark GB10 (sm_121a aarch64) WHT128 / HLUT4 kernels.
//
// Kernel inventory:
//   k_wht128_bf16        forward signed orthonormal WHT128 on BF16 rows
//   k_hlut4_dequant_bf16 inverse signed WHT128 weight reconstruction from packed HLUT4
//   k_hlut4_gemv_bf16    rotated-domain HLUT4 GEMV with BF16 activations, FP32 accumulation
//
// Resource design targets (audited by `make audit-ptx` with -Xptxas -v on CUDA 13.0):
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
//   - 0 bytes shared memory, 0 __syncthreads(), 0 local arrays
//   - FP32 accumulation, no FP16 anywhere (no <cuda_fp16.h> include)
//   - 32-lane warp: lane l owns coordinates {l, l+32, l+64, l+96}
//   - 5 __shfl_xor_sync stages (len 1,2,4,8,16) + 2 in-lane radix-2 stages (len 32,64)
//
// WHT convention (identical to eg::wht128_signed_inplace in src/eg_hlut4.hpp):
//   forward: y = (1/sqrt(128)) * H128 * D_s * x
//   inverse: x = D_s * (1/sqrt(128)) * H128 * y
// where D_s is the diagonal Rademacher sign matrix for the 128-coordinate block.

#include "eg_wht128_kernels.cuh"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace eg {
namespace {

// ---------------------------------------------------------------------------
// BF16 <-> FP32 register conversions (round-to-nearest-even, NaN preserved)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// ---------------------------------------------------------------------------
// In-register 32-lane warp WHT128
// ---------------------------------------------------------------------------
// Rademacher sign application. word0 bit j -> coordinate j (0..63), word1 bit j -> 64+j.
__device__ __forceinline__ void d_apply_signs(float& x0, float& x1, float& x2, float& x3,
                                              uint64_t s0, uint64_t s1, int lane) {
    if ((s0 >> lane) & 1ULL) x0 = -x0;
    if ((s0 >> (lane + 32)) & 1ULL) x1 = -x1;
    if ((s1 >> lane) & 1ULL) x2 = -x2;
    if ((s1 >> (lane + 32)) & 1ULL) x3 = -x3;
}

// Unnormalized H128 butterfly followed by the 1/sqrt(128) orthonormal scale. The 7 stages are:
//   len = 1, 2, 4, 8, 16 : __shfl_xor_sync across lanes
//   len = 32            : in-lane pair (x0,x1) and (x2,x3)
//   len = 64            : in-lane pair (x0,x2) and (x1,x3)
__device__ __forceinline__ void d_wht128_core(float& x0, float& x1, float& x2, float& x3,
                                              int lane) {
#pragma unroll
    for (int len = 1; len <= 16; len <<= 1) {
        const bool hi = (lane & len) != 0;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, len);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, len);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, x2, len);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, x3, len);
        x0 = hi ? (p0 - x0) : (x0 + p0);
        x1 = hi ? (p1 - x1) : (x1 + p1);
        x2 = hi ? (p2 - x2) : (x2 + p2);
        x3 = hi ? (p3 - x3) : (x3 + p3);
    }
    {
        const float a0 = x0, b0 = x1;
        const float a1 = x2, b1 = x3;
        x0 = a0 + b0;
        x1 = a0 - b0;
        x2 = a1 + b1;
        x3 = a1 - b1;
    }
    {
        const float a0 = x0, b0 = x2;
        const float a1 = x1, b1 = x3;
        x0 = a0 + b0;
        x2 = a0 - b0;
        x1 = a1 + b1;
        x3 = a1 - b1;
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)
    x0 *= kInvSqrt128;
    x1 *= kInvSqrt128;
    x2 *= kInvSqrt128;
    x3 *= kInvSqrt128;
}

// HLUT4 codebook in warp registers: lanes 0..15 hold codebook[0..15]; any lane can fetch any
// entry with a single __shfl_sync. No shared memory and no per-nibble global load.
__device__ __forceinline__ float d_hlut4_lut_init(const float* codebook, int lane) {
    return (lane < 16) ? __ldg(&codebook[lane]) : 0.0f;
}

__device__ __forceinline__ float d_hlut4_lookup(float lane_lut, uint32_t nib) {
    return __shfl_sync(0xFFFFFFFFu, lane_lut, static_cast<int>(nib & 0xFu));
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void k_wht128_bf16(const uint16_t* __restrict__ in_bf16,
                   uint16_t* __restrict__ out_bf16,
                   const uint64_t* __restrict__ signs_2u64,
                   int K) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = static_cast<int>(blockIdx.x) * 4 + warp;
    const int nblk = K >> 7;
    if (blk >= nblk) return;

    const int m = static_cast<int>(blockIdx.y);
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(K) +
                        static_cast<size_t>(blk) * 128u;
    const uint16_t* __restrict__ src = in_bf16 + base;
    uint16_t* __restrict__ dst = out_bf16 + base;

    float x0 = d_bf16_to_f32(src[lane]);
    float x1 = d_bf16_to_f32(src[lane + 32]);
    float x2 = d_bf16_to_f32(src[lane + 64]);
    float x3 = d_bf16_to_f32(src[lane + 96]);

    const uint64_t s0 = (signs_2u64 != nullptr) ? signs_2u64[static_cast<size_t>(blk) * 2u] : 0ULL;
    const uint64_t s1 =
        (signs_2u64 != nullptr) ? signs_2u64[static_cast<size_t>(blk) * 2u + 1u] : 0ULL;
    if (signs_2u64 != nullptr) d_apply_signs(x0, x1, x2, x3, s0, s1, lane);
    d_wht128_core(x0, x1, x2, x3, lane);

    dst[lane] = d_f32_to_bf16(x0);
    dst[lane + 32] = d_f32_to_bf16(x1);
    dst[lane + 64] = d_f32_to_bf16(x2);
    dst[lane + 96] = d_f32_to_bf16(x3);
}

__global__ __launch_bounds__(32, 16)
void k_hlut4_dequant_bf16(Hlut4TensorView w,
                          const uint64_t* __restrict__ signs_2u64,
                          uint16_t* __restrict__ out_bf16) {
    const int lane = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int cols = w.cols;
    const int nblk = cols >> 7;
    if (blk >= nblk || row >= w.rows) return;

    const float lut = d_hlut4_lut_init(w.codebook_f32, lane);
    const int ngrp = cols >> 5;
    const uint8_t* __restrict__ prow =
        w.packed + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1) +
        static_cast<size_t>(blk) * 64u;
    const uint16_t* __restrict__ srow =
        w.scales_bf16 + static_cast<size_t>(row) * static_cast<size_t>(ngrp) +
        static_cast<size_t>(blk) * 4u;

    const int byte_in_group = lane >> 1;
    const int shift = (lane & 1) ? 4 : 0;
    const uint32_t nib0 = (static_cast<uint32_t>(prow[byte_in_group]) >> shift) & 0xFu;
    const uint32_t nib1 = (static_cast<uint32_t>(prow[16 + byte_in_group]) >> shift) & 0xFu;
    const uint32_t nib2 = (static_cast<uint32_t>(prow[32 + byte_in_group]) >> shift) & 0xFu;
    const uint32_t nib3 = (static_cast<uint32_t>(prow[48 + byte_in_group]) >> shift) & 0xFu;

    float y0 = d_hlut4_lookup(lut, nib0) * d_bf16_to_f32(srow[0]);
    float y1 = d_hlut4_lookup(lut, nib1) * d_bf16_to_f32(srow[1]);
    float y2 = d_hlut4_lookup(lut, nib2) * d_bf16_to_f32(srow[2]);
    float y3 = d_hlut4_lookup(lut, nib3) * d_bf16_to_f32(srow[3]);

    // Inverse signed WHT128: H first, then the 1/sqrt(128) scale, then D_s.
    d_wht128_core(y0, y1, y2, y3, lane);
    const uint64_t s0 = (signs_2u64 != nullptr) ? signs_2u64[static_cast<size_t>(blk) * 2u] : 0ULL;
    const uint64_t s1 =
        (signs_2u64 != nullptr) ? signs_2u64[static_cast<size_t>(blk) * 2u + 1u] : 0ULL;
    if (signs_2u64 != nullptr) d_apply_signs(y0, y1, y2, y3, s0, s1, lane);

    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(cols) +
                        static_cast<size_t>(blk) * 128u;
    out_bf16[base + lane] = d_f32_to_bf16(y0);
    out_bf16[base + lane + 32] = d_f32_to_bf16(y1);
    out_bf16[base + lane + 64] = d_f32_to_bf16(y2);
    out_bf16[base + lane + 96] = d_f32_to_bf16(y3);
}

__global__ __launch_bounds__(32, 16)
void k_hlut4_gemv_bf16(const uint16_t* __restrict__ x_bf16,
                       Hlut4TensorView w,
                       float* __restrict__ y_f32) {
    const int lane = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int cols = w.cols;
    if (row >= w.rows) return;

    const float lut = d_hlut4_lut_init(w.codebook_f32, lane);
    const int nblk = cols >> 7;
    const uint16_t* __restrict__ x =
        x_bf16 + static_cast<size_t>(m) * static_cast<size_t>(cols);
    const uint8_t* __restrict__ prow =
        w.packed + static_cast<size_t>(row) * static_cast<size_t>(cols >> 1);
    const uint16_t* __restrict__ srow =
        w.scales_bf16 + static_cast<size_t>(row) * static_cast<size_t>(cols >> 5);

    const int byte_in_group = lane >> 1;
    const int shift = (lane & 1) ? 4 : 0;
    float acc = 0.0f;

    for (int blk = 0; blk < nblk; ++blk) {
        const uint8_t* __restrict__ p = prow + static_cast<size_t>(blk) * 64u;
        const uint16_t* __restrict__ s = srow + static_cast<size_t>(blk) * 4u;
        const uint32_t nib0 = (static_cast<uint32_t>(p[byte_in_group]) >> shift) & 0xFu;
        const uint32_t nib1 = (static_cast<uint32_t>(p[16 + byte_in_group]) >> shift) & 0xFu;
        const uint32_t nib2 = (static_cast<uint32_t>(p[32 + byte_in_group]) >> shift) & 0xFu;
        const uint32_t nib3 = (static_cast<uint32_t>(p[48 + byte_in_group]) >> shift) & 0xFu;

        const float c0 = d_hlut4_lookup(lut, nib0);
        const float c1 = d_hlut4_lookup(lut, nib1);
        const float c2 = d_hlut4_lookup(lut, nib2);
        const float c3 = d_hlut4_lookup(lut, nib3);

        const size_t xb = static_cast<size_t>(blk) * 128u;
        const float x0 = d_bf16_to_f32(x[xb + lane]);
        const float x1 = d_bf16_to_f32(x[xb + lane + 32]);
        const float x2 = d_bf16_to_f32(x[xb + lane + 64]);
        const float x3 = d_bf16_to_f32(x[xb + lane + 96]);

        acc += x0 * (c0 * d_bf16_to_f32(s[0]));
        acc += x1 * (c1 * d_bf16_to_f32(s[1]));
        acc += x2 * (c2 * d_bf16_to_f32(s[2]));
        acc += x3 * (c3 * d_bf16_to_f32(s[3]));
    }

    // Deterministic fixed-order warp reduction.
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        y_f32[static_cast<size_t>(m) * static_cast<size_t>(w.rows) + static_cast<size_t>(row)] = acc;
    }
}

inline void eg_launch_check(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA launch failed (") + what + "): " +
                                 cudaGetErrorString(err));
    }
}

} // namespace

void launch_wht128_bf16(const uint16_t* d_in_bf16, uint16_t* d_out_bf16,
                        const uint64_t* d_signs_2u64_or_null, int M, int K, EgCudaStream stream) {
    if (M <= 0 || K <= 0) return;
    if ((K % 128) != 0) throw std::runtime_error("WHT128 requires K to be a multiple of 128");
    if (d_in_bf16 == nullptr || d_out_bf16 == nullptr) {
        throw std::runtime_error("WHT128 null input/output buffer");
    }
    if (M > 65535) throw std::runtime_error("WHT128 grid.y exceeds 65535 rows");
    const int nblk = K / 128;
    const int gx = (nblk + 3) / 4;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(M), 1u);
    k_wht128_bf16<<<grid, 128, 0, stream>>>(d_in_bf16, d_out_bf16, d_signs_2u64_or_null, K);
    eg_launch_check("k_wht128_bf16");
}

void launch_hlut4_dequant_bf16(const Hlut4TensorView& w, const uint64_t* d_signs_2u64,
                               uint16_t* d_out_bf16, EgCudaStream stream) {
    if (w.rows <= 0 || w.cols <= 0 || (w.cols % 128) != 0) {
        throw std::runtime_error("HLUT4 dequant requires positive rows and cols % 128 == 0");
    }
    if (w.packed == nullptr || w.scales_bf16 == nullptr || w.codebook_f32 == nullptr ||
        d_out_bf16 == nullptr) {
        throw std::runtime_error("HLUT4 dequant null buffer");
    }
    if (w.rows > 65535) throw std::runtime_error("HLUT4 dequant grid.y exceeds 65535 rows");
    dim3 grid(static_cast<unsigned>(w.cols / 128), static_cast<unsigned>(w.rows), 1u);
    k_hlut4_dequant_bf16<<<grid, 32, 0, stream>>>(w, d_signs_2u64, d_out_bf16);
    eg_launch_check("k_hlut4_dequant_bf16");
}

void launch_hlut4_gemv_bf16(const uint16_t* d_x_bf16, const Hlut4TensorView& w,
                            float* d_y_f32, int M, EgCudaStream stream) {
    if (M <= 0 || w.rows <= 0) return;
    if (w.cols <= 0 || (w.cols % 128) != 0) {
        throw std::runtime_error("HLUT4 GEMV requires cols % 128 == 0");
    }
    if (d_x_bf16 == nullptr || d_y_f32 == nullptr || w.packed == nullptr ||
        w.scales_bf16 == nullptr || w.codebook_f32 == nullptr) {
        throw std::runtime_error("HLUT4 GEMV null buffer");
    }
    if (w.rows > 65535 || M > 65535) throw std::runtime_error("HLUT4 GEMV grid dimension exceeds 65535");
    dim3 grid(static_cast<unsigned>(w.rows), static_cast<unsigned>(M), 1u);
    k_hlut4_gemv_bf16<<<grid, 32, 0, stream>>>(d_x_bf16, w, d_y_f32);
    eg_launch_check("k_hlut4_gemv_bf16");
}

} // namespace eg

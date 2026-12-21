// SPDX-License-Identifier: Apache-2.0
// Host-callable interfaces for the Blackwell (sm_120 RTX PRO 6000) and DGX Spark GB10
// (sm_121a aarch64) in-register WHT128 / HLUT4 kernel substrate.
//
// Design invariants (audited by `make audit-ptx` on a CUDA 13.0 host):
//   - 32-lane warp WHT128: each lane owns 4 of the 128 coordinates; the 7 radix-2 butterfly
//     stages are 5 __shfl_xor_sync stages (len = 1, 2, 4, 8, 16) plus 2 in-lane stages
//     (len = 32, 64). 0 B shared memory, 0 __syncthreads(), 0 B stack frame, 0 spills.
//   - FP32 accumulation throughout. FP16 activations are hard-banned: this translation unit
//     deliberately does not include <cuda_fp16.h> and no __half type is used anywhere.
//   - BF16 is the only compressed activation/storage format (converted to FP32 in registers).
//   - HLUT4 weights are packed as 4-bit nibbles (low nibble = even column) with one BF16 scale
//     per 32-coordinate group and a 16-entry FP32 codebook per tensor, matching the canonical
//     checkpoint layout produced by eg_hlut4.hpp.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || (defined(EG_ENABLE_CUDA) && EG_ENABLE_CUDA)
#include <cuda_runtime.h>
using EgCudaStream = cudaStream_t;
#define EG_CUDA_KERNELS_COMPILED 1
#else
using EgCudaStream = void*;
#define EG_CUDA_KERNELS_COMPILED 0
#endif

namespace eg {

// FP16 activations are hard-banned across the whole engine. If a downstream build tries to
// re-enable them, fail at compile time rather than risk silent dynamic-range corruption.
#if defined(EG_ALLOW_FP16_ACTIVATIONS) && EG_ALLOW_FP16_ACTIVATIONS
#error "FP16 activations are hard-banned in the embeddinggemma-biomed CUDA Spark engine"
#endif
inline constexpr bool kFp16ActivationsBanned = true;

// Packed WHT128-HLUT4 weight view.
//   packed        : [rows, cols/2] uint8 nibbles; column 2i is the low nibble, 2i+1 the high.
//   scales_bf16   : [rows, cols/32] BF16 group scales (4 groups per 128-coordinate block).
//   codebook_f32  : [16] FP32 Lloyd-Max codebook.
//   cols          : multiple of 128.
struct Hlut4TensorView {
    const uint8_t* packed = nullptr;
    const uint16_t* scales_bf16 = nullptr;
    const float* codebook_f32 = nullptr;
    int rows = 0;
    int cols = 0;
};

// Rademacher sign words: d_signs points to 2 * (K/128) uint64 words. Block b uses
// words [2b] (indices 0..63) and [2b+1] (indices 64..127); bit j of word 0 flips index j and
// bit j of word 1 flips index 64+j. Pass nullptr for an unsigned WHT128.
// The words are generated deterministically by eg_wht_sign_word(block, hi) in eg_hlut4.hpp.

// Forward signed orthonormal WHT128: out[m, :] = (1/sqrt(128)) * H128 * D_s * in[m, :]
//   in_bf16  : [M, K] BF16, K multiple of 128
//   out_bf16 : [M, K] BF16
//   d_signs  : 2*(K/128) uint64 words or nullptr
void launch_wht128_bf16(const uint16_t* d_in_bf16, uint16_t* d_out_bf16,
                        const uint64_t* d_signs_2u64_or_null, int M, int K, EgCudaStream stream);

// Inverse signed WHT128 weight reconstruction:
//   out[row, :] = D_s * (1/sqrt(128)) * H128 * (codebook[nibble] * group_scale)
//   out_bf16 : [rows, K] BF16
//   d_signs  : 2*(K/128) uint64 words (the same words used when the weights were quantized)
void launch_hlut4_dequant_bf16(const Hlut4TensorView& w, const uint64_t* d_signs_2u64,
                               uint16_t* d_out_bf16, EgCudaStream stream);

// Rotated-domain HLUT4 GEMV for BF16 activations:
//   y[m, row] = sum_k x_rot[m, k] * (codebook[nibble(row,k)] * scale(row, k/32))
//   d_x_bf16 : [M, K] BF16 rotated activations
//   d_y_f32  : [M, rows] FP32 output (deterministic fixed-order warp reduction)
// Because the signed WHT128 is orthonormal, the dot product in the rotated domain equals the
// dot product with the reconstructed weights; no inverse transform is needed here.
void launch_hlut4_gemv_bf16(const uint16_t* d_x_bf16, const Hlut4TensorView& w,
                            float* d_y_f32, int M, EgCudaStream stream);

} // namespace eg

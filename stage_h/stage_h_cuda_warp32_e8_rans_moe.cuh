// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Track 3 NVIDIA CUDA 13.0 (SM90 / SM120 / SM121a)
// Shared Header: 2x Warp32 per 64-Lane v2_wave64_fast U8 lane_lens Native Zero-HLUT4 E8-RANS4 & E8-RANS3 MoE & Biomed Kernels
// Zero Python. Zero WHT128. Zero HLUT4. Zero stack frame / local spills (STACK:0 LOCAL:0). Zero device sinf/cosf. Zero -0.0 leaks.
#pragma once

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BO_CUDA_HD __host__ __device__
#define BO_CUDA_FORCEINLINE __forceinline__
#else
#define BO_CUDA_HD
#define BO_CUDA_FORCEINLINE inline
#endif

#include <cstdint>

namespace bo_stage_h_cuda {

static constexpr uint32_t kRansScaleBits = 12U;
static constexpr uint32_t kRansScale     = 1U << kRansScaleBits; // 4,096 B SMEM LUT
static constexpr uint32_t kRansL         = 1U << 16U;
static constexpr uint32_t kRansAlphabet  = 32U;                  // [-16..+15]
static constexpr uint32_t kLogicalLanes  = 64U;                  // 2 x Warp32 (Warp0=0..31, Warp1=32..63)
static constexpr uint32_t kWarpSize      = 32U;
static constexpr uint32_t kCtaThreads    = 128U;                 // 4 x Warp32 = 2 logical 64-lane groups/CTA

// DeepSeek-V4.1-Flash-1214 native v2_wave64_fast MoE geometry (hlut4=0, wht128=0)
static constexpr uint32_t kDsv41Hidden       = 5120U;
static constexpr uint32_t kDsv41Inter        = 2304U;
static constexpr uint32_t kDsv41Rank         = 24U;
static constexpr uint32_t kDsv41W1ChunkRows  = 2U;               // 2 rows x 5120 cols = 20 8D-blocks/lane
static constexpr uint32_t kDsv41W1StepsLane  = 20U;
static constexpr uint32_t kDsv41W2ChunkRows  = 16U;              // 16 rows x 768 cols = 24 8D-blocks/lane
static constexpr uint32_t kDsv41W2TileCols   = 768U;
static constexpr uint32_t kDsv41W2ColTiles   = 3U;
static constexpr uint32_t kDsv41W2StepsLane  = 24U;

// Exact 8,192 B Shared Memory layout for SM90 (Hopper), SM120 (RTX PRO 6000 Blackwell), and SM121a (DGX Spark GB10)
struct alignas(16) SmemStageHCuda8KiB {
    uint8_t  slot_to_sym[kRansScale];       // 4,096 B: 4 KiB rANS64 slot->symbol LUT (0 bank conflict broadcast)
    uint32_t freq_cum_packed[kRansAlphabet];//   128 B: [freq:16 | cum:16]
    uint16_t lane_word_base[2][64];         //   256 B: 2 groups x 64-lane exclusive prefix sum of U8 lane_lens
    uint16_t warp_len_sum[2][2];            //     8 B: Warp0 total word count bridge into Warp1
    uint16_t sm_pad_u16[2];                 //     4 B
    uint32_t sm_pad_u32;                    //     4 B
    float    warp_partial[2][2];            //    16 B: deterministic 2-warp reduction slots (0 atomicAdd)
    float    x_alpha_cache[kDsv41Rank];     //    96 B: rank-24 shared Dumitrescu projection
    float    tile_x[512];                   // 2,048 B: streaming 512-col BF16->FP32 activation tile / Biomed d=512
    uint32_t reserved_pad[384];             // 1,536 B
};
static_assert(sizeof(SmemStageHCuda8KiB) == 8192U,
              "Wave 12 Stage H Track 3 SM90/SM120/SM121a SMEM layout must equal exact 8,192 B");

// Register-only 8D Gosset E8 coordinate bundle (8 scalar floats -> STACK:0 LOCAL:0 under ptxas)
struct E8Block8Regs {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

BO_CUDA_HD BO_CUDA_FORCEINLINE float bf16_to_f32_scalar(uint16_t b) noexcept {
#ifdef __CUDACC__
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
#else
    union { uint32_t u; float f; } cvt;
    cvt.u = static_cast<uint32_t>(b) << 16U;
    return cvt.f;
#endif
}

BO_CUDA_HD BO_CUDA_FORCEINLINE float canon_zero_f32(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

BO_CUDA_HD BO_CUDA_FORCEINLINE float clamped_swiglu10_f32(float g, float u) noexcept {
    const float gc = (g > 10.0f) ? 10.0f : g;
    const float uc = (u < -10.0f) ? -10.0f : ((u > 10.0f) ? 10.0f : u);
#ifdef __CUDACC__
    return (gc / (1.0f + __expf(-gc))) * uc;
#else
    // Avoid pulling in <cmath> inside header-only callers; caller defines host path or uses __builtin_expf
    return (gc / (1.0f + __builtin_expf(-gc))) * uc;
#endif
}

// Decode 8 contiguous 5-bit symbols (packed in 2 x uint32_t registers) into 8 Gosset E8 [8,4,4] F_2 coordinates.
// Strictly register-resident: zero stack frame, zero local memory, zero cross-warp shuffle for v2_wave64_fast.
BO_CUDA_HD BO_CUDA_FORCEINLINE E8Block8Regs decode_e8_packed_regs(
    uint32_t s_lo,
    uint32_t s_hi,
    uint32_t gf2_parity,
    float scale_f32) noexcept
{
    const uint32_t s7 = (s_hi >> 24U) & 0xFFU;
    const float sh = 0.5f * static_cast<float>(s7 & 1U);
    const uint32_t u7 = (s7 & ~1U) | (gf2_parity & 1U);
    E8Block8Regs out;
    out.v0 = (static_cast<float>(static_cast<int>((s_lo >>  0U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v1 = (static_cast<float>(static_cast<int>((s_lo >>  8U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v2 = (static_cast<float>(static_cast<int>((s_lo >> 16U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v3 = (static_cast<float>(static_cast<int>((s_lo >> 24U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v4 = (static_cast<float>(static_cast<int>((s_hi >>  0U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v5 = (static_cast<float>(static_cast<int>((s_hi >>  8U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v6 = (static_cast<float>(static_cast<int>((s_hi >> 16U) & 0xFFU) - 16) + sh) * scale_f32;
    out.v7 = (static_cast<float>(static_cast<int>(u7) - 16) + sh) * scale_f32;
    return out;
}

#ifdef __CUDACC__
// Launch wrappers for external CUDA 13.0 runtime callers (dsv41-flash-1214-cuda-spark & embeddinggemma-biomed-cuda-spark)
void launch_cuda_warp32_dsv41_v2_wave64_right(
    const uint8_t*  d_slot_to_sym,
    const uint32_t* d_freq_cum_packed,
    const uint32_t* d_init_states,
    const uint8_t*  d_lane_lens,
    const uint64_t* d_chunk_word_offsets,
    const uint16_t* d_words,
    const uint8_t*  d_scales_u8,
    const float*    d_row_max_scales,
    const uint16_t* d_col_rms_bf16,
    const uint16_t* d_c_coeff_bf16,
    const float*    d_x_alpha,
    const uint16_t* d_x_bf16,
    float*          d_y_f32,
    const float*    d_gate_opt_f32,
    uint32_t        num_chunks,
    bool            apply_swiglu10,
    cudaStream_t    stream);

void launch_cuda_warp32_dsv41_v2_wave64_down(
    const uint8_t*  d_slot_to_sym,
    const uint32_t* d_freq_cum_packed,
    const uint32_t* d_init_states,
    const uint8_t*  d_lane_lens,
    const uint64_t* d_chunk_word_offsets,
    const uint16_t* d_words,
    const uint8_t*  d_scales_u8,
    const float*    d_row_max_scales,
    const uint16_t* d_col_rms_bf16,
    const uint16_t* d_u_layer_bf16,
    const float*    d_z_alpha,
    const float*    d_inter_f32,
    float*          d_out_f32,
    uint32_t        num_row_chunks,
    uint32_t        col_tile,
    cudaStream_t    stream);

void launch_cuda_warp32_biomed_e8_rans_gemv(
    const uint8_t*  d_slot_to_sym,
    const uint32_t* d_freq_cum_packed,
    const uint32_t* d_init_states,
    const uint32_t* d_lane_offsets,
    const uint16_t* d_words,
    const uint8_t*  d_scales_u8,
    const float*    d_row_max_scales,
    const uint16_t* d_col_rms_bf16,
    const uint16_t* d_v_core_bf16,
    const float*    d_x_alpha,
    const float*    d_x_f32,
    float*          d_y_f32,
    uint32_t        rows,
    uint32_t        cols,
    uint32_t        grp_size,
    uint32_t        rank,
    cudaStream_t    stream);
#endif

} // namespace bo_stage_h_cuda

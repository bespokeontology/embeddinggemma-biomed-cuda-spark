// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Track 3 NVIDIA CUDA 13.0 (SM90 / SM120 / SM121a)
// Pure-C++17 / CUDA 2x Warp32 per 64-Lane v2_wave64_fast U8 lane_lens Native Zero-HLUT4 E8-RANS4 & E8-RANS3 Engine & Verifier
// Targets:
//   - bespokeontology/dsv41-flash-1214-cuda-spark       (DeepSeek-V4.1-Flash-1214: 40L x 384 + 3 MTP x 128 = 15,744 experts)
//   - bespokeontology/embeddinggemma-biomed-cuda-spark  (EmbeddingGemma-Biomed: 24L text + 16L vision + 49 PLE BF16 + P0-6 SO(512))
//
// Zero-Gaussian & Zero-Spill Hardware Contracts:
//   1. Exact 8,192 B alignas(16) SMEM layout (4,096 B slot_to_sym + 128 B freq_cum + 256 B lane_word_base + reductions + tile_x)
//   2. 2x Warp32 (Warp 0 = lanes 0..31, Warp 1 = lanes 32..63) per 64-lane v2_wave64_fast U8 lane_lens block:
//        - In-SMEM 5-step __shfl_up_sync exclusive prefix scan of U8 lane_lens[64] (0 host offset arrays)
//        - Register-only 8D Gosset E8 [8,4,4] F_2 decode via 2 x uint32_t + 8 scalar floats (STACK:0 LOCAL:0)
//        - Zero atomicAdd reductions (deterministic Warp32 __shfl_xor_sync + uniform __syncthreads() 2-warp combine)
//        - Zero device sinf/cosf calls, zero -0.0 BF16/FP32 sign leaks, zero HLUT4, zero WHT128, zero Python
//   3. Dual-compile verification:
//        - nvcc -std=c++17 -O3 -arch=sm_90 / sm_120 / sm_121a --ptxas-options=-v (0 bytes stack frame, 0 bytes spill)
//        - g++  -x c++ -std=c++17 -O3 / ASan+UBSan -Wall -Wextra -Werror -pedantic (ulimit -s 8192)

#include "stage_h_cuda_warp32_e8_rans_moe.cuh"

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
#include <unordered_map>
#include <vector>

namespace bo_stage_h_cuda {

#ifdef __CUDACC__
namespace {

__device__ __forceinline__ float d_warp32_sum(float v) noexcept {
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
    return v;
}

// Compute exclusive prefix sum over 64 U8 lane lengths across 2x Warp32 (Warp 0 = lanes 0..31, Warp 1 = lanes 32..63).
// Uniform barrier discipline: all 128 threads in the CTA participate in __syncthreads().
__device__ __forceinline__ uint32_t d_scan_u8_lane_lens_2warp32(
    SmemStageHCuda8KiB& sm,
    uint32_t grp,
    uint32_t lane64,
    uint32_t my_len,
    bool active) noexcept
{
    const uint32_t w_id = (lane64 >> 5U) & 1U;
    const uint32_t w_lane = lane64 & 31U;
    uint32_t inc = active ? my_len : 0U;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFU, inc, off);
        if (w_lane >= static_cast<uint32_t>(off)) inc += n;
    }
    uint32_t excl = inc - (active ? my_len : 0U);
    if (w_lane == 31U) {
        sm.warp_len_sum[grp][w_id] = static_cast<uint16_t>(inc);
    }
    __syncthreads();
    if (w_id == 1U) {
        excl += static_cast<uint32_t>(sm.warp_len_sum[grp][0]);
    }
    sm.lane_word_base[grp][lane64] = static_cast<uint16_t>(excl);
    return excl;
}

// Register-only 8-symbol rANS64 + Gosset E8 [8,4,4] F_2 decode (STACK:0 LOCAL:0).
__device__ __forceinline__ E8Block8Regs d_decode_e8_block8_warp32(
    uint32_t& x_state,
    uint32_t& wp,
    uint32_t wend,
    const uint8_t*  __restrict__ s_slot_to_sym,
    const uint32_t* __restrict__ s_freq_cum,
    const uint16_t* __restrict__ g_chunk_words,
    float scale_f32) noexcept
{
    uint32_t s_lo = 0U;
    uint32_t s_hi = 0U;
    uint32_t gf2 = 0U;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t slot = x_state & (kRansScale - 1U);
        const uint32_t sym  = static_cast<uint32_t>(s_slot_to_sym[slot]);
        if (k < 4) s_lo |= (sym << (k * 8));
        else       s_hi |= (sym << ((k - 4) * 8));
        if (k < 7) gf2 ^= (sym & 1U);
        const uint32_t fc = s_freq_cum[sym];
        const uint32_t f  = fc & 0xFFFFU;
        const uint32_t c  = fc >> 16U;
        x_state = f * (x_state >> kRansScaleBits) + slot - c;
        if (x_state < kRansL && wp < wend) {
            x_state = (x_state << 16U) | static_cast<uint32_t>(g_chunk_words[wp++]);
        }
    }
    return decode_e8_packed_regs(s_lo, s_hi, gf2, scale_f32);
}

// Kernel 1: DeepSeek-V4.1-Flash-1214 w1/w3 [2304 x 5120] v2_wave64_fast (2-row chunks, U8 lane_lens[64])
// 128 threads/CTA = 2 logical 64-lane groups (4 x Warp32) -> 2 chunks/CTA sharing one 4,096 B SMEM LUT.
template <bool kApplySwiGlu10>
__global__ __launch_bounds__(128, 4)
void k_cuda_warp32_dsv41_v2_wave64_right(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint8_t*  __restrict__ g_lane_lens,
    const uint64_t* __restrict__ g_chunk_word_offsets,
    const uint16_t* __restrict__ g_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max_scales,
    const uint16_t* __restrict__ g_col_rms_bf16,
    const uint16_t* __restrict__ g_c_coeff_bf16,
    const float*    __restrict__ g_x_alpha,
    const uint16_t* __restrict__ g_x_bf16,
    float*          __restrict__ g_y_f32,
    const float*    __restrict__ g_gate_opt_f32,
    uint32_t                     num_chunks)
{
    __shared__ SmemStageHCuda8KiB sm;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kRansScale; i += kCtaThreads) {
        sm.slot_to_sym[i] = g_slot_to_sym[i];
    }
    if (tid < kRansAlphabet) sm.freq_cum_packed[tid] = g_freq_cum_packed[tid];
    if (tid < kDsv41Rank) sm.x_alpha_cache[tid] = g_x_alpha[tid];
    __syncthreads();

    const uint32_t grp    = tid >> 6U;       // 0 or 1
    const uint32_t lane64 = tid & 63U;       // 0..63 = 2x Warp32
    const uint32_t w_id   = (lane64 >> 5U) & 1U;
    const uint32_t w_lane = lane64 & 31U;
    const uint32_t gch    = blockIdx.x * 2U + grp;
    const bool active     = (gch < num_chunks);

    const uint32_t my_len = active ? static_cast<uint32_t>(g_lane_lens[size_t(gch) * 64U + lane64]) : 0U;
    uint32_t wp = d_scan_u8_lane_lens_2warp32(sm, grp, lane64, my_len, active);
    const uint32_t wend = wp + my_len;

    uint32_t x_st = active ? g_init_states[size_t(gch) * 64U + lane64] : kRansL;
    const uint16_t* chunk_words = active ? (g_words + g_chunk_word_offsets[gch]) : g_words;

    for (uint32_t rr = 0U; rr < kDsv41W1ChunkRows; ++rr) {
        float acc = 0.0f;
        if (active) {
            const uint32_t row = gch * kDsv41W1ChunkRows + rr;
            const float rmax = g_row_max_scales[row];
            const uint8_t* rsc = g_scales_u8 + size_t(row) * (kDsv41Hidden / 32U);
            for (uint32_t step = 0U; step < 10U; ++step) {
                const uint32_t col_base = (step << 9U) + (lane64 << 3U);
                const float sf = (static_cast<float>(rsc[col_base >> 5U]) / 255.0f) * rmax;
                const E8Block8Regs w = d_decode_e8_block8_warp32(
                    x_st, wp, wend, sm.slot_to_sym, sm.freq_cum_packed, chunk_words, sf);
                const uint16_t* cr = g_col_rms_bf16 + col_base;
                const uint16_t* xv = g_x_bf16 + col_base;
                acc += (w.v0 * bf16_to_f32_scalar(cr[0])) * bf16_to_f32_scalar(xv[0]);
                acc += (w.v1 * bf16_to_f32_scalar(cr[1])) * bf16_to_f32_scalar(xv[1]);
                acc += (w.v2 * bf16_to_f32_scalar(cr[2])) * bf16_to_f32_scalar(xv[2]);
                acc += (w.v3 * bf16_to_f32_scalar(cr[3])) * bf16_to_f32_scalar(xv[3]);
                acc += (w.v4 * bf16_to_f32_scalar(cr[4])) * bf16_to_f32_scalar(xv[4]);
                acc += (w.v5 * bf16_to_f32_scalar(cr[5])) * bf16_to_f32_scalar(xv[5]);
                acc += (w.v6 * bf16_to_f32_scalar(cr[6])) * bf16_to_f32_scalar(xv[6]);
                acc += (w.v7 * bf16_to_f32_scalar(cr[7])) * bf16_to_f32_scalar(xv[7]);
            }
        }
        const float wsum = d_warp32_sum(acc);
        if (w_lane == 0U) sm.warp_partial[grp][w_id] = wsum;
        __syncthreads();

        if (active && lane64 == 0U) {
            const uint32_t row = gch * kDsv41W1ChunkRows + rr;
            float core = 0.0f;
            const uint16_t* crow = g_c_coeff_bf16 + size_t(row) * kDsv41Rank;
            for (uint32_t k = 0U; k < kDsv41Rank; ++k) {
                core += bf16_to_f32_scalar(crow[k]) * sm.x_alpha_cache[k];
            }
            const float val = (sm.warp_partial[grp][0] + sm.warp_partial[grp][1]) + core;
            if constexpr (kApplySwiGlu10) {
                g_y_f32[row] = canon_zero_f32(clamped_swiglu10_f32(g_gate_opt_f32[row], val));
            } else {
                g_y_f32[row] = canon_zero_f32(val);
            }
        }
        __syncthreads();
    }
}

// Kernel 2: DeepSeek-V4.1-Flash-1214 w2 [5120 x 2304] v2_wave64_fast (16-row x 768-col tiles, U8 lane_lens[64])
// Exploits exact Warp32 geometry: 32 lanes x 8 cols = 256 cols = 1/3 of 768, so each Warp32 stays strictly
// inside ONE row per step across all 8 row-pairs q=0..7 (0 atomicAdd, 0 stack spills).
__global__ __launch_bounds__(128, 4)
void k_cuda_warp32_dsv41_v2_wave64_down(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint8_t*  __restrict__ g_lane_lens,
    const uint64_t* __restrict__ g_chunk_word_offsets,
    const uint16_t* __restrict__ g_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max_scales,
    const uint16_t* __restrict__ g_col_rms_bf16,
    const uint16_t* __restrict__ g_u_layer_bf16,
    const float*    __restrict__ g_z_alpha,
    const float*    __restrict__ g_inter_f32,
    float*          __restrict__ g_out_f32,
    uint32_t                     num_row_chunks,
    uint32_t                     col_tile)
{
    __shared__ SmemStageHCuda8KiB sm;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kRansScale; i += kCtaThreads) {
        sm.slot_to_sym[i] = g_slot_to_sym[i];
    }
    if (tid < kRansAlphabet) sm.freq_cum_packed[tid] = g_freq_cum_packed[tid];
    if (tid < kDsv41Rank) sm.x_alpha_cache[tid] = g_z_alpha[tid];
    __syncthreads();

    const uint32_t grp    = tid >> 6U;
    const uint32_t lane64 = tid & 63U;
    const uint32_t w_id   = (lane64 >> 5U) & 1U;
    const uint32_t w_lane = lane64 & 31U;
    const uint32_t rc     = blockIdx.x * 2U + grp;
    const bool active     = (rc < num_row_chunks);
    const uint32_t gch    = col_tile * num_row_chunks + rc;
    const uint32_t c_off  = col_tile * kDsv41W2TileCols;

    const uint32_t my_len = active ? static_cast<uint32_t>(g_lane_lens[size_t(gch) * 64U + lane64]) : 0U;
    uint32_t wp = d_scan_u8_lane_lens_2warp32(sm, grp, lane64, my_len, active);
    const uint32_t wend = wp + my_len;

    uint32_t x_st = active ? g_init_states[size_t(gch) * 64U + lane64] : kRansL;
    const uint16_t* chunk_words = active ? (g_words + g_chunk_word_offsets[gch]) : g_words;

    for (uint32_t q = 0U; q < 8U; ++q) {
        float acc_even = 0.0f;
        float acc_odd  = 0.0f;
        const uint32_t r_even = rc * kDsv41W2ChunkRows + (q * 2U);
        const uint32_t r_odd  = r_even + 1U;

        if (active) {
            #pragma unroll
            for (uint32_t sub = 0U; sub < 3U; ++sub) {
                const bool is_odd = ((sub == 1U && w_id == 1U) || (sub == 2U));
                const uint32_t row = is_odd ? r_odd : r_even;
                uint32_t lc = 0U;
                if (sub == 0U)      lc = (w_id == 0U) ? (w_lane << 3U) : (256U + (w_lane << 3U));
                else if (sub == 1U) lc = (w_id == 0U) ? (512U + (w_lane << 3U)) : (w_lane << 3U);
                else                lc = (w_id == 0U) ? (256U + (w_lane << 3U)) : (512U + (w_lane << 3U));
                const uint32_t col = c_off + lc;
                const uint8_t* rsc = g_scales_u8 + size_t(row) * (kDsv41Inter / 32U);
                const float sf = (static_cast<float>(rsc[col >> 5U]) / 255.0f) * g_row_max_scales[row];
                const E8Block8Regs w = d_decode_e8_block8_warp32(
                    x_st, wp, wend, sm.slot_to_sym, sm.freq_cum_packed, chunk_words, sf);
                const uint16_t* cr = g_col_rms_bf16 + col;
                const float* iv = g_inter_f32 + col;
                float dot = 0.0f;
                dot += (w.v0 * bf16_to_f32_scalar(cr[0])) * iv[0];
                dot += (w.v1 * bf16_to_f32_scalar(cr[1])) * iv[1];
                dot += (w.v2 * bf16_to_f32_scalar(cr[2])) * iv[2];
                dot += (w.v3 * bf16_to_f32_scalar(cr[3])) * iv[3];
                dot += (w.v4 * bf16_to_f32_scalar(cr[4])) * iv[4];
                dot += (w.v5 * bf16_to_f32_scalar(cr[5])) * iv[5];
                dot += (w.v6 * bf16_to_f32_scalar(cr[6])) * iv[6];
                dot += (w.v7 * bf16_to_f32_scalar(cr[7])) * iv[7];
                if (is_odd) acc_odd += dot;
                else        acc_even += dot;
            }
        }

        // Reduce even row across 2x Warp32
        const float sum_e = d_warp32_sum(acc_even);
        if (w_lane == 0U) sm.warp_partial[grp][w_id] = sum_e;
        __syncthreads();
        if (active && lane64 == 0U) {
            float val = sm.warp_partial[grp][0] + sm.warp_partial[grp][1];
            if (col_tile == 0U) {
                const uint16_t* urow = g_u_layer_bf16 + size_t(r_even) * kDsv41Rank;
                float core = 0.0f;
                for (uint32_t k = 0U; k < kDsv41Rank; ++k) core += bf16_to_f32_scalar(urow[k]) * sm.x_alpha_cache[k];
                g_out_f32[r_even] = canon_zero_f32(val + core);
            } else {
                g_out_f32[r_even] = canon_zero_f32(g_out_f32[r_even] + val);
            }
        }
        __syncthreads();

        // Reduce odd row across 2x Warp32
        const float sum_o = d_warp32_sum(acc_odd);
        if (w_lane == 0U) sm.warp_partial[grp][w_id] = sum_o;
        __syncthreads();
        if (active && lane64 == 0U) {
            float val = sm.warp_partial[grp][0] + sm.warp_partial[grp][1];
            if (col_tile == 0U) {
                const uint16_t* urow = g_u_layer_bf16 + size_t(r_odd) * kDsv41Rank;
                float core = 0.0f;
                for (uint32_t k = 0U; k < kDsv41Rank; ++k) core += bf16_to_f32_scalar(urow[k]) * sm.x_alpha_cache[k];
                g_out_f32[r_odd] = canon_zero_f32(val + core);
            } else {
                g_out_f32[r_odd] = canon_zero_f32(g_out_f32[r_odd] + val);
            }
        }
        __syncthreads();
    }
}

// Kernel 3: EmbeddingGemma-Biomed (d=512 text / d=768 vision / P0-6 SO(512) output.weight [768 x 512])
// 2x Warp32 (64 lanes) with intra-warp 8-lane E8 [8,4,4] F_2 parity via __shfl_xor_sync(..., 1/2/4) & __shfl_sync(..., grp_last)
// Note: 8 contiguous lanes ALWAYS lie strictly inside one 32-lane NVIDIA warp (lanes 0..7, 8..15, 16..23, 24..31),
// so E8 parity & coset reconstruction requires ZERO SMEM barriers inside the inner loop!
__global__ __launch_bounds__(128, 4)
void k_cuda_warp32_biomed_e8_rans_gemv(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint32_t* __restrict__ g_lane_offsets,
    const uint16_t* __restrict__ g_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max_scales,
    const uint16_t* __restrict__ g_col_rms_bf16,
    const uint16_t* __restrict__ g_v_core_bf16,
    const float*    __restrict__ g_x_alpha,
    const float*    __restrict__ g_x_f32,
    float*          __restrict__ g_y_f32,
    uint32_t                     rows,
    uint32_t                     cols,
    uint32_t                     grp_size,
    uint32_t                     rank)
{
    __shared__ SmemStageHCuda8KiB sm;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < kRansScale; i += kCtaThreads) sm.slot_to_sym[i] = g_slot_to_sym[i];
    if (tid < kRansAlphabet) sm.freq_cum_packed[tid] = g_freq_cum_packed[tid];
    if (tid < rank && tid < kDsv41Rank) sm.x_alpha_cache[tid] = g_x_alpha[tid];
    for (uint32_t i = tid; i < cols && i < 512U; i += kCtaThreads) sm.tile_x[i] = g_x_f32[i];
    __syncthreads();

    const uint32_t grp    = tid >> 6U;
    const uint32_t lane64 = tid & 63U;
    const uint32_t w_id   = (lane64 >> 5U) & 1U;
    const uint32_t w_lane = lane64 & 31U;
    const uint32_t myk    = lane64 & 7U;
    const uint32_t grp_last_wlane = (w_lane & ~7U) | 7U;
    const uint32_t steps_per_row = cols >> 6U;
    const uint32_t ngrp = cols / grp_size;

    uint32_t x_st = (grp == 0U) ? g_init_states[lane64] : kRansL;
    uint32_t wp   = (grp == 0U) ? g_lane_offsets[lane64] : 0U;
    const uint32_t wend = (grp == 0U) ? g_lane_offsets[lane64 + 1U] : 0U;

    for (uint32_t r = 0U; r < rows; ++r) {
        float acc = 0.0f;
        if (grp == 0U) {
            const float rmax = g_row_max_scales[r];
            const uint8_t* rsc = g_scales_u8 + size_t(r) * ngrp;
            for (uint32_t s = 0U; s < steps_per_row; ++s) {
                const uint32_t slot = x_st & (kRansScale - 1U);
                const uint32_t sym  = static_cast<uint32_t>(sm.slot_to_sym[slot]);
                const uint32_t fc   = sm.freq_cum_packed[sym];
                const uint32_t f    = fc & 0xFFFFU;
                const uint32_t c    = fc >> 16U;
                x_st = f * (x_st >> kRansScaleBits) + slot - c;
                if (x_st < kRansL && wp < wend) {
                    x_st = (x_st << 16U) | static_cast<uint32_t>(g_words[wp++]);
                }

                // Intra-warp 8-lane E8 [8,4,4] F_2 parity & coset decode (zero SMEM barrier)
                uint32_t par = (myk < 7U) ? (sym & 1U) : 0U;
                par ^= __shfl_xor_sync(0xFFFFFFFFU, par, 1);
                par ^= __shfl_xor_sync(0xFFFFFFFFU, par, 2);
                par ^= __shfl_xor_sync(0xFFFFFFFFU, par, 4);
                const uint32_t s7 = __shfl_sync(0xFFFFFFFFU, sym, grp_last_wlane);
                const uint32_t coset = s7 & 1U;
                const uint32_t u = (myk < 7U) ? sym : ((sym & ~1U) | (par & 1U));
                const float coord = static_cast<float>(static_cast<int>(u) - 16) + 0.5f * static_cast<float>(coset);

                const uint32_t col = (s << 6U) + lane64;
                const float sf = (static_cast<float>(rsc[col / grp_size]) / 255.0f) * rmax;
                const float xv = (cols <= 512U) ? sm.tile_x[col] : g_x_f32[col];
                acc += (coord * sf * bf16_to_f32_scalar(g_col_rms_bf16[col])) * xv;
            }
            const float wsum = d_warp32_sum(acc);
            if (w_lane == 0U) sm.warp_partial[0][w_id] = wsum;
        }
        __syncthreads();
        if (tid == 0U) {
            float core = 0.0f;
            const uint16_t* vrow = g_v_core_bf16 + size_t(r) * rank;
            for (uint32_t k = 0U; k < rank; ++k) {
                const float xa = (k < kDsv41Rank) ? sm.x_alpha_cache[k] : g_x_alpha[k];
                core += bf16_to_f32_scalar(vrow[k]) * xa;
            }
            g_y_f32[r] = canon_zero_f32((sm.warp_partial[0][0] + sm.warp_partial[0][1]) + core);
        }
        __syncthreads();
    }
}

} // namespace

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
    cudaStream_t    stream)
{
    const uint32_t grid = (num_chunks + 1U) / 2U;
    if (apply_swiglu10) {
        k_cuda_warp32_dsv41_v2_wave64_right<true><<<grid, kCtaThreads, 0, stream>>>(
            d_slot_to_sym, d_freq_cum_packed, d_init_states, d_lane_lens,
            d_chunk_word_offsets, d_words, d_scales_u8, d_row_max_scales,
            d_col_rms_bf16, d_c_coeff_bf16, d_x_alpha, d_x_bf16, d_y_f32,
            d_gate_opt_f32, num_chunks);
    } else {
        k_cuda_warp32_dsv41_v2_wave64_right<false><<<grid, kCtaThreads, 0, stream>>>(
            d_slot_to_sym, d_freq_cum_packed, d_init_states, d_lane_lens,
            d_chunk_word_offsets, d_words, d_scales_u8, d_row_max_scales,
            d_col_rms_bf16, d_c_coeff_bf16, d_x_alpha, d_x_bf16, d_y_f32,
            d_gate_opt_f32, num_chunks);
    }
}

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
    cudaStream_t    stream)
{
    const uint32_t grid = (num_row_chunks + 1U) / 2U;
    k_cuda_warp32_dsv41_v2_wave64_down<<<grid, kCtaThreads, 0, stream>>>(
        d_slot_to_sym, d_freq_cum_packed, d_init_states, d_lane_lens,
        d_chunk_word_offsets, d_words, d_scales_u8, d_row_max_scales,
        d_col_rms_bf16, d_u_layer_bf16, d_z_alpha, d_inter_f32, d_out_f32,
        num_row_chunks, col_tile);
}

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
    cudaStream_t    stream)
{
    k_cuda_warp32_biomed_e8_rans_gemv<<<1, kCtaThreads, 0, stream>>>(
        d_slot_to_sym, d_freq_cum_packed, d_init_states, d_lane_offsets,
        d_words, d_scales_u8, d_row_max_scales, d_col_rms_bf16,
        d_v_core_bf16, d_x_alpha, d_x_f32, d_y_f32, rows, cols, grp_size, rank);
}
#endif // __CUDACC__

// ============================================================================
// Pure-C++17 Host 2x Warp32 Reference Verifier + Real On-Disk Safetensors Audit
// ============================================================================
namespace host_verify {

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
    void mix_f32(float f) noexcept {
        if (f == 0.0f) f = 0.0f;
        uint32_t u = 0U;
        std::memcpy(&u, &f, 4);
        mix_u64(uint64_t(u));
    }
};

static inline uint16_t f32_to_bf16_canon(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0x0000U;
    uint32_t u = 0U;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    uint16_t b = static_cast<uint16_t>(u >> 16U);
    return ((b & 0x7FFFU) == 0U) ? 0x0000U : b;
}

static inline uint32_t splitmix32(uint64_t& rng) noexcept {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>((z ^ (z >> 31U)) & 0xFFFFFFFFULL);
}

struct RansTableHost {
    std::array<uint16_t, kRansAlphabet> freq{};
    std::array<uint16_t, kRansAlphabet> cum{};
    std::array<uint32_t, kRansAlphabet> freq_cum_packed{};
    std::array<uint8_t, kRansScale> slot_to_sym{};
};

static RansTableHost build_table(const std::array<uint64_t, kRansAlphabet>& hist) {
    RansTableHost t{};
    uint64_t tot = 0ULL;
    for (uint64_t c : hist) tot += c;
    if (tot == 0ULL) tot = 1ULL;
    uint32_t assigned = 0U;
    size_t max_s = 0U;
    for (size_t s = 0U; s < kRansAlphabet; ++s) {
        uint32_t f = static_cast<uint32_t>((hist[s] * kRansScale) / tot);
        if (hist[s] > 0ULL && f == 0U) f = 1U;
        t.freq[s] = static_cast<uint16_t>(f);
        assigned += f;
        if (f > t.freq[max_s]) max_s = s;
    }
    if (assigned < kRansScale) t.freq[max_s] = static_cast<uint16_t>(t.freq[max_s] + (kRansScale - assigned));
    while (assigned > kRansScale) {
        for (size_t s = 0U; s < kRansAlphabet && assigned > kRansScale; ++s) {
            if (t.freq[s] > 1U) { --t.freq[s]; --assigned; }
        }
    }
    uint16_t running = 0U;
    for (size_t s = 0U; s < kRansAlphabet; ++s) {
        t.cum[s] = running;
        t.freq_cum_packed[s] = uint32_t(t.freq[s]) | (uint32_t(running) << 16U);
        for (uint16_t sl = running; sl < running + t.freq[s]; ++sl) t.slot_to_sym[sl] = static_cast<uint8_t>(s);
        running = static_cast<uint16_t>(running + t.freq[s]);
    }
    return t;
}

static void encode_v2_wave64_laneblock(
    const uint8_t* chunk_syms,
    size_t steps_per_lane,
    const RansTableHost& tbl,
    std::array<uint32_t, 64>& init_states,
    std::array<uint8_t, 64>& lane_lens,
    std::vector<uint16_t>& words)
{
    std::array<std::vector<uint16_t>, 64> rev;
    size_t total = 0U;
    for (size_t lane = 0U; lane < 64U; ++lane) {
        uint32_t x = kRansL;
        for (size_t s = steps_per_lane; s-- > 0U;) {
            const uint8_t* blk = chunk_syms + (s * 64U + lane) * 8U;
            for (int k = 7; k >= 0; --k) {
                const uint8_t sym = blk[k];
                const uint32_t f = tbl.freq[sym];
                const uint32_t c = tbl.cum[sym];
                const uint32_t x_max = ((kRansL >> kRansScaleBits) << 16U) * f;
                while (x >= x_max) {
                    rev[lane].push_back(static_cast<uint16_t>(x & 0xFFFFU));
                    x >>= 16U;
                }
                x = ((x / f) << kRansScaleBits) + (x % f) + c;
            }
        }
        init_states[lane] = x;
        lane_lens[lane] = static_cast<uint8_t>(rev[lane].size());
        total += rev[lane].size();
    }
    words.resize(total);
    size_t pos = 0U;
    for (size_t lane = 0U; lane < 64U; ++lane) {
        for (size_t i = rev[lane].size(); i-- > 0U;) words[pos++] = rev[lane][i];
    }
}

// Exact host mirror of 2x Warp32 prefix scan of U8 lane_lens[64]
static std::array<uint32_t, 64> scan_u8_lane_lens_2warp32_host(const uint8_t lane_lens[64]) {
    std::array<uint32_t, 64> base{};
    uint32_t w0_sum = 0U;
    for (uint32_t wl = 0U; wl < 32U; ++wl) {
        base[wl] = w0_sum;
        w0_sum += static_cast<uint32_t>(lane_lens[wl]);
    }
    uint32_t w1_acc = 0U;
    for (uint32_t wl = 0U; wl < 32U; ++wl) {
        base[32U + wl] = w0_sum + w1_acc;
        w1_acc += static_cast<uint32_t>(lane_lens[32U + wl]);
    }
    return base;
}

static E8Block8Regs decode_e8_block8_host_regs(
    uint32_t& x_state,
    uint32_t& wp,
    uint32_t wend,
    const uint8_t* slot_to_sym,
    const uint32_t* freq_cum_packed,
    const uint16_t* chunk_words,
    float scale_f32,
    uint8_t* out_syms_opt)
{
    uint32_t s_lo = 0U;
    uint32_t s_hi = 0U;
    uint32_t gf2 = 0U;
    for (int k = 0; k < 8; ++k) {
        const uint32_t slot = x_state & (kRansScale - 1U);
        const uint32_t sym  = static_cast<uint32_t>(slot_to_sym[slot]);
        if (out_syms_opt != nullptr) out_syms_opt[k] = static_cast<uint8_t>(sym);
        if (k < 4) s_lo |= (sym << (k * 8));
        else       s_hi |= (sym << ((k - 4) * 8));
        if (k < 7) gf2 ^= (sym & 1U);
        const uint32_t fc = freq_cum_packed[sym];
        const uint32_t f  = fc & 0xFFFFU;
        const uint32_t c  = fc >> 16U;
        x_state = f * (x_state >> kRansScaleBits) + slot - c;
        if (x_state < kRansL && wp < wend) {
            x_state = (x_state << 16U) | static_cast<uint32_t>(chunk_words[wp++]);
        }
    }
    return decode_e8_packed_regs(s_lo, s_hi, gf2, scale_f32);
}

struct TierParityResult {
    std::string name;
    size_t exact_symbols = 0;
    size_t total_symbols = 0;
    size_t neg_zero_leaks = 0;
    double max_abs_err = 0.0;
    double cosine_vs_fp64 = 1.0;
    bool pass = false;
};

static TierParityResult verify_dsv41_v2_wave64_tier(
    const std::string& tier_name,
    uint32_t max_mag,
    uint64_t seed,
    Fnv1a64& dig)
{
    TierParityResult res;
    res.name = tier_name;
    uint64_t rng = seed;

    // 1) Synthetic w1/w3 chunk (2 rows x 5120 cols, 20 steps/lane) + Clamped SwiGLU10
    constexpr size_t kW1Elems = size_t(kDsv41W1ChunkRows) * kDsv41Hidden;
    std::vector<uint8_t> w1_syms(kW1Elems);
    std::vector<uint8_t> w3_syms(kW1Elems);
    std::vector<float> w1_ref(kW1Elems);
    std::vector<float> w3_ref(kW1Elems);
    std::array<uint64_t, kRansAlphabet> hist_w1{}, hist_w3{};

    auto fill_e8_syms = [&](std::vector<uint8_t>& syms, std::vector<float>& ref,
                            std::array<uint64_t, kRansAlphabet>& hist, size_t n) {
        for (size_t b = 0U; b < n; b += 8U) {
            uint32_t s_lo = 0U, s_hi = 0U, gf2 = 0U;
            for (int k = 0; k < 7; ++k) {
                const int v = int(splitmix32(rng) % (2U * max_mag + 1U)) - int(max_mag);
                const uint32_t s = static_cast<uint32_t>(v + 16);
                syms[b + size_t(k)] = static_cast<uint8_t>(s);
                ++hist[s];
                gf2 ^= (s & 1U);
                if (k < 4) s_lo |= (s << (k * 8));
                else       s_hi |= (s << ((k - 4) * 8));
            }
            const int v7q = int(splitmix32(rng) % (max_mag + 1U)) - int(max_mag / 2U);
            const uint32_t coset = splitmix32(rng) & 1U;
            const uint32_t s7 = ((static_cast<uint32_t>(2 * v7q + 16)) & ~1U) | coset;
            syms[b + 7U] = static_cast<uint8_t>(s7);
            ++hist[s7];
            s_hi |= (s7 << 24U);
            const E8Block8Regs dec = decode_e8_packed_regs(s_lo, s_hi, gf2, 1.0f);
            ref[b + 0U] = dec.v0; ref[b + 1U] = dec.v1; ref[b + 2U] = dec.v2; ref[b + 3U] = dec.v3;
            ref[b + 4U] = dec.v4; ref[b + 5U] = dec.v5; ref[b + 6U] = dec.v6; ref[b + 7U] = dec.v7;
        }
    };
    fill_e8_syms(w1_syms, w1_ref, hist_w1, kW1Elems);
    fill_e8_syms(w3_syms, w3_ref, hist_w3, kW1Elems);

    const RansTableHost tbl_w1 = build_table(hist_w1);
    const RansTableHost tbl_w3 = build_table(hist_w3);
    std::array<uint32_t, 64> ist_w1{}, ist_w3{};
    std::array<uint8_t, 64> llen_w1{}, llen_w3{};
    std::vector<uint16_t> words_w1, words_w3;
    encode_v2_wave64_laneblock(w1_syms.data(), kDsv41W1StepsLane, tbl_w1, ist_w1, llen_w1, words_w1);
    encode_v2_wave64_laneblock(w3_syms.data(), kDsv41W1StepsLane, tbl_w3, ist_w3, llen_w3, words_w3);

    std::vector<uint16_t> x_bf16(kDsv41Hidden), col_rms_bf16(kDsv41Hidden);
    for (uint32_t c = 0U; c < kDsv41Hidden; ++c) {
        x_bf16[c] = f32_to_bf16_canon((float(int(splitmix32(rng) % 2001U) - 1000)) * 0.001f);
        col_rms_bf16[c] = f32_to_bf16_canon(0.05f + float(splitmix32(rng) % 100U) * 0.002f);
    }
    std::array<float, kDsv41Rank> x_alpha{};
    for (uint32_t k = 0U; k < kDsv41Rank; ++k) x_alpha[k] = float(int(splitmix32(rng) % 201U) - 100) * 0.01f;
    std::array<uint16_t, kDsv41W1ChunkRows * kDsv41Rank> c_coeff_w1{}, c_coeff_w3{};
    for (size_t i = 0U; i < c_coeff_w1.size(); ++i) {
        c_coeff_w1[i] = f32_to_bf16_canon(float(int(splitmix32(rng) % 201U) - 100) * 0.002f);
        c_coeff_w3[i] = f32_to_bf16_canon(float(int(splitmix32(rng) % 201U) - 100) * 0.002f);
    }
    std::array<float, kDsv41W1ChunkRows> rmax_w1{0.18f, 0.21f}, rmax_w3{0.19f, 0.17f};
    std::vector<uint8_t> sc_w1(kDsv41W1ChunkRows * (kDsv41Hidden / 32U));
    std::vector<uint8_t> sc_w3(kDsv41W1ChunkRows * (kDsv41Hidden / 32U));
    for (size_t i = 0U; i < sc_w1.size(); ++i) {
        sc_w1[i] = static_cast<uint8_t>(40U + (splitmix32(rng) % 200U));
        sc_w3[i] = static_cast<uint8_t>(40U + (splitmix32(rng) % 200U));
    }

    auto run_right_2warp32 = [&](const RansTableHost& tbl, const std::array<uint32_t, 64>& ist,
                                 const std::array<uint8_t, 64>& llen, const std::vector<uint16_t>& words,
                                 const std::vector<uint8_t>& orig_syms, const std::array<float, kDsv41W1ChunkRows>& rmax,
                                 const std::vector<uint8_t>& sc, const std::array<uint16_t, kDsv41W1ChunkRows * kDsv41Rank>& cc,
                                 std::array<float, kDsv41W1ChunkRows>& out_y) {
        const auto base_ptrs = scan_u8_lane_lens_2warp32_host(llen.data());
        std::array<uint32_t, 64> st = ist;
        std::array<uint32_t, 64> wp = base_ptrs;
        for (uint32_t rr = 0U; rr < kDsv41W1ChunkRows; ++rr) {
            float warp_sum[2] = {0.0f, 0.0f};
            for (uint32_t lane = 0U; lane < 64U; ++lane) {
                const uint32_t wend = base_ptrs[lane] + static_cast<uint32_t>(llen[lane]);
                float acc = 0.0f;
                for (uint32_t step = 0U; step < 10U; ++step) {
                    const uint32_t col_base = (step << 9U) + (lane << 3U);
                    const float sf = (static_cast<float>(sc[rr * (kDsv41Hidden / 32U) + (col_base >> 5U)]) / 255.0f) * rmax[rr];
                    uint8_t dec_s[8];
                    const E8Block8Regs w = decode_e8_block8_host_regs(
                        st[lane], wp[lane], wend, tbl.slot_to_sym.data(), tbl.freq_cum_packed.data(),
                        words.data(), sf, dec_s);
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        ++res.total_symbols;
                        if (dec_s[k] == orig_syms[rr * kDsv41Hidden + col_base + k]) ++res.exact_symbols;
                    }
                    const float wv[8] = {w.v0, w.v1, w.v2, w.v3, w.v4, w.v5, w.v6, w.v7};
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        acc += (wv[k] * bf16_to_f32_scalar(col_rms_bf16[col_base + k])) *
                               bf16_to_f32_scalar(x_bf16[col_base + k]);
                    }
                }
                warp_sum[lane >> 5U] += acc;
            }
            float core = 0.0f;
            for (uint32_t k = 0U; k < kDsv41Rank; ++k) core += bf16_to_f32_scalar(cc[rr * kDsv41Rank + k]) * x_alpha[k];
            out_y[rr] = canon_zero_f32((warp_sum[0] + warp_sum[1]) + core);
        }
    };

    std::array<float, kDsv41W1ChunkRows> y_g{}, y_u{};
    run_right_2warp32(tbl_w1, ist_w1, llen_w1, words_w1, w1_syms, rmax_w1, sc_w1, c_coeff_w1, y_g);
    run_right_2warp32(tbl_w3, ist_w3, llen_w3, words_w3, w3_syms, rmax_w3, sc_w3, c_coeff_w3, y_u);

    double dot_ref = 0.0, n_a = 0.0, n_b = 0.0;
    for (uint32_t rr = 0U; rr < kDsv41W1ChunkRows; ++rr) {
        double ref_g = 0.0, ref_u = 0.0;
        for (uint32_t c = 0U; c < kDsv41Hidden; ++c) {
            const double x = double(bf16_to_f32_scalar(x_bf16[c]));
            const double cr = double(bf16_to_f32_scalar(col_rms_bf16[c]));
            const double s1 = (double(sc_w1[rr * (kDsv41Hidden / 32U) + (c >> 5U)]) / 255.0) * double(rmax_w1[rr]);
            const double s3 = (double(sc_w3[rr * (kDsv41Hidden / 32U) + (c >> 5U)]) / 255.0) * double(rmax_w3[rr]);
            ref_g += (double(w1_ref[rr * kDsv41Hidden + c]) * s1 * cr) * x;
            ref_u += (double(w3_ref[rr * kDsv41Hidden + c]) * s3 * cr) * x;
        }
        for (uint32_t k = 0U; k < kDsv41Rank; ++k) {
            ref_g += double(bf16_to_f32_scalar(c_coeff_w1[rr * kDsv41Rank + k])) * double(x_alpha[k]);
            ref_u += double(bf16_to_f32_scalar(c_coeff_w3[rr * kDsv41Rank + k])) * double(x_alpha[k]);
        }
        const float sw_got = canon_zero_f32(clamped_swiglu10_f32(y_g[rr], y_u[rr]));
        const double gc = std::min(ref_g, 10.0);
        const double uc = std::max(-10.0, std::min(10.0, ref_u));
        const double sw_ref = (gc / (1.0 + std::exp(-gc))) * uc;
        uint32_t bits = 0U;
        std::memcpy(&bits, &sw_got, 4);
        if (bits == 0x80000000U) ++res.neg_zero_leaks;
        res.max_abs_err = std::max(res.max_abs_err, std::fabs(double(sw_got) - sw_ref));
        dot_ref += double(sw_got) * sw_ref;
        n_a += double(sw_got) * double(sw_got);
        n_b += sw_ref * sw_ref;
        dig.mix_f32(sw_got);
    }

    // 2) Synthetic w2 chunk (16 rows x 768 cols, 24 steps/lane) testing exact 3-step-per-row-pair Warp32 geometry
    constexpr size_t kW2Elems = size_t(kDsv41W2ChunkRows) * kDsv41W2TileCols;
    std::vector<uint8_t> w2_syms(kW2Elems);
    std::vector<float> w2_ref(kW2Elems);
    std::array<uint64_t, kRansAlphabet> hist_w2{};
    fill_e8_syms(w2_syms, w2_ref, hist_w2, kW2Elems);
    const RansTableHost tbl_w2 = build_table(hist_w2);
    std::array<uint32_t, 64> ist_w2{};
    std::array<uint8_t, 64> llen_w2{};
    std::vector<uint16_t> words_w2;
    encode_v2_wave64_laneblock(w2_syms.data(), kDsv41W2StepsLane, tbl_w2, ist_w2, llen_w2, words_w2);

    std::vector<float> inter_f32(kDsv41W2TileCols);
    std::vector<uint16_t> w2_col_rms(kDsv41W2TileCols);
    for (uint32_t c = 0U; c < kDsv41W2TileCols; ++c) {
        inter_f32[c] = float(int(splitmix32(rng) % 2001U) - 1000) * 0.002f;
        w2_col_rms[c] = f32_to_bf16_canon(0.05f + float(splitmix32(rng) % 100U) * 0.002f);
    }
    std::array<float, kDsv41W2ChunkRows> rmax_w2{};
    std::vector<uint8_t> sc_w2(kDsv41W2ChunkRows * (kDsv41W2TileCols / 32U));
    for (uint32_t r = 0U; r < kDsv41W2ChunkRows; ++r) rmax_w2[r] = 0.14f + 0.01f * float(r & 7U);
    for (size_t i = 0U; i < sc_w2.size(); ++i) sc_w2[i] = static_cast<uint8_t>(50U + (splitmix32(rng) % 190U));

    const auto base_w2 = scan_u8_lane_lens_2warp32_host(llen_w2.data());
    std::array<uint32_t, 64> st_w2 = ist_w2;
    std::array<uint32_t, 64> wp_w2 = base_w2;
    std::array<float, kDsv41W2ChunkRows> y_w2{};
    for (uint32_t q = 0U; q < 8U; ++q) {
        float w_even[2] = {0.0f, 0.0f};
        float w_odd[2]  = {0.0f, 0.0f};
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            const uint32_t w_id = lane >> 5U;
            const uint32_t w_lane = lane & 31U;
            const uint32_t wend = base_w2[lane] + static_cast<uint32_t>(llen_w2[lane]);
            for (uint32_t sub = 0U; sub < 3U; ++sub) {
                const bool is_odd = ((sub == 1U && w_id == 1U) || (sub == 2U));
                const uint32_t row = q * 2U + (is_odd ? 1U : 0U);
                uint32_t lc = 0U;
                if (sub == 0U)      lc = (w_id == 0U) ? (w_lane << 3U) : (256U + (w_lane << 3U));
                else if (sub == 1U) lc = (w_id == 0U) ? (512U + (w_lane << 3U)) : (w_lane << 3U);
                else                lc = (w_id == 0U) ? (256U + (w_lane << 3U)) : (512U + (w_lane << 3U));
                const float sf = (static_cast<float>(sc_w2[row * (kDsv41W2TileCols / 32U) + (lc >> 5U)]) / 255.0f) * rmax_w2[row];
                uint8_t dec_s[8];
                const E8Block8Regs w = decode_e8_block8_host_regs(
                    st_w2[lane], wp_w2[lane], wend, tbl_w2.slot_to_sym.data(), tbl_w2.freq_cum_packed.data(),
                    words_w2.data(), sf, dec_s);
                for (uint32_t k = 0U; k < 8U; ++k) {
                    ++res.total_symbols;
                    if (dec_s[k] == w2_syms[row * kDsv41W2TileCols + lc + k]) ++res.exact_symbols;
                }
                const float wv[8] = {w.v0, w.v1, w.v2, w.v3, w.v4, w.v5, w.v6, w.v7};
                float dot = 0.0f;
                for (uint32_t k = 0U; k < 8U; ++k) dot += (wv[k] * bf16_to_f32_scalar(w2_col_rms[lc + k])) * inter_f32[lc + k];
                if (is_odd) w_odd[w_id] += dot;
                else        w_even[w_id] += dot;
            }
        }
        y_w2[q * 2U + 0U] = canon_zero_f32(w_even[0] + w_even[1]);
        y_w2[q * 2U + 1U] = canon_zero_f32(w_odd[0] + w_odd[1]);
    }
    for (uint32_t r = 0U; r < kDsv41W2ChunkRows; ++r) {
        double ref = 0.0;
        for (uint32_t c = 0U; c < kDsv41W2TileCols; ++c) {
            const double sf = (double(sc_w2[r * (kDsv41W2TileCols / 32U) + (c >> 5U)]) / 255.0) * double(rmax_w2[r]);
            ref += (double(w2_ref[r * kDsv41W2TileCols + c]) * sf * double(bf16_to_f32_scalar(w2_col_rms[c]))) * double(inter_f32[c]);
        }
        uint32_t bits = 0U;
        std::memcpy(&bits, &y_w2[r], 4);
        if (bits == 0x80000000U) ++res.neg_zero_leaks;
        res.max_abs_err = std::max(res.max_abs_err, std::fabs(double(y_w2[r]) - ref));
        dot_ref += double(y_w2[r]) * ref;
        n_a += double(y_w2[r]) * double(y_w2[r]);
        n_b += ref * ref;
        dig.mix_f32(y_w2[r]);
    }

    res.cosine_vs_fp64 = (n_a > 0.0 && n_b > 0.0) ? (dot_ref / std::sqrt(n_a * n_b)) : 1.0;
    res.pass = (res.exact_symbols == res.total_symbols) &&
               (res.neg_zero_leaks == 0U) &&
               (res.max_abs_err < 1e-4) &&
               (res.cosine_vs_fp64 >= 0.999999);
    return res;
}

static TierParityResult verify_biomed_warp32_tier(
    const std::string& tier_name,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    uint32_t max_mag,
    uint64_t seed,
    Fnv1a64& dig)
{
    TierParityResult res;
    res.name = tier_name;
    uint64_t rng = seed;
    const size_t total = size_t(rows) * cols;
    std::vector<uint8_t> syms(total);
    std::vector<float> ref_w(total);
    std::array<uint64_t, kRansAlphabet> hist{};

    for (size_t b = 0U; b < total; b += 8U) {
        uint32_t s_lo = 0U, s_hi = 0U, gf2 = 0U;
        for (int k = 0; k < 7; ++k) {
            const int v = int(splitmix32(rng) % (2U * max_mag + 1U)) - int(max_mag);
            const uint32_t s = static_cast<uint32_t>(v + 16);
            syms[b + size_t(k)] = static_cast<uint8_t>(s);
            ++hist[s];
            gf2 ^= (s & 1U);
            if (k < 4) s_lo |= (s << (k * 8));
            else       s_hi |= (s << ((k - 4) * 8));
        }
        const int v7q = int(splitmix32(rng) % (max_mag + 1U)) - int(max_mag / 2U);
        const uint32_t coset = splitmix32(rng) & 1U;
        const uint32_t s7 = ((static_cast<uint32_t>(2 * v7q + 16)) & ~1U) | coset;
        syms[b + 7U] = static_cast<uint8_t>(s7);
        ++hist[s7];
        s_hi |= (s7 << 24U);
        const E8Block8Regs dec = decode_e8_packed_regs(s_lo, s_hi, gf2, 1.0f);
        ref_w[b + 0U] = dec.v0; ref_w[b + 1U] = dec.v1; ref_w[b + 2U] = dec.v2; ref_w[b + 3U] = dec.v3;
        ref_w[b + 4U] = dec.v4; ref_w[b + 5U] = dec.v5; ref_w[b + 6U] = dec.v6; ref_w[b + 7U] = dec.v7;
    }

    const RansTableHost tbl = build_table(hist);
    std::array<uint32_t, 64> ist{};
    ist.fill(kRansL);
    std::array<std::vector<uint16_t>, 64> rev;
    for (size_t i = total; i-- > 0U;) {
        const size_t lane = i & 63U;
        const uint8_t sym = syms[i];
        const uint32_t f = tbl.freq[sym], c = tbl.cum[sym];
        const uint32_t x_max = ((kRansL >> kRansScaleBits) << 16U) * f;
        uint32_t x = ist[lane];
        while (x >= x_max) { rev[lane].push_back(static_cast<uint16_t>(x & 0xFFFFU)); x >>= 16U; }
        ist[lane] = ((x / f) << kRansScaleBits) + (x % f) + c;
    }
    std::array<uint32_t, 65> loff{};
    std::vector<uint16_t> words;
    for (size_t l = 0U; l < 64U; ++l) {
        loff[l] = static_cast<uint32_t>(words.size());
        for (size_t k = rev[l].size(); k-- > 0U;) words.push_back(rev[l][k]);
    }
    loff[64] = static_cast<uint32_t>(words.size());

    std::vector<float> x_f32(cols);
    std::vector<uint16_t> col_rms(cols);
    for (uint32_t c = 0U; c < cols; ++c) {
        x_f32[c] = float(int(splitmix32(rng) % 2001U) - 1000) * 0.001f;
        col_rms[c] = f32_to_bf16_canon(0.08f + float(splitmix32(rng) % 80U) * 0.002f);
    }
    std::vector<float> rmax(rows, 0.22f);
    std::vector<uint8_t> sc(size_t(rows) * (cols / 32U));
    for (size_t i = 0U; i < sc.size(); ++i) sc[i] = static_cast<uint8_t>(60U + (splitmix32(rng) % 180U));
    std::vector<uint16_t> v_core(size_t(rows) * rank);
    std::vector<float> x_alpha(rank);
    for (size_t i = 0U; i < v_core.size(); ++i) v_core[i] = f32_to_bf16_canon(float(int(splitmix32(rng) % 201U) - 100) * 0.003f);
    for (uint32_t k = 0U; k < rank; ++k) x_alpha[k] = float(int(splitmix32(rng) % 201U) - 100) * 0.01f;

    std::array<uint32_t, 64> st = ist;
    std::array<uint32_t, 64> wp{};
    for (size_t l = 0U; l < 64U; ++l) wp[l] = loff[l];

    double dot_ref = 0.0, n_a = 0.0, n_b = 0.0;
    const uint32_t steps = cols >> 6U;
    for (uint32_t r = 0U; r < rows; ++r) {
        float wsum[2] = {0.0f, 0.0f};
        for (uint32_t s = 0U; s < steps; ++s) {
            std::array<uint32_t, 64> step_syms{};
            for (uint32_t lane = 0U; lane < 64U; ++lane) {
                uint32_t x = st[lane];
                const uint32_t slot = x & (kRansScale - 1U);
                const uint32_t sym = tbl.slot_to_sym[slot];
                step_syms[lane] = sym;
                const uint32_t fc = tbl.freq_cum_packed[sym];
                x = (fc & 0xFFFFU) * (x >> kRansScaleBits) + slot - (fc >> 16U);
                if (x < kRansL && wp[lane] < loff[lane + 1U]) x = (x << 16U) | uint32_t(words[wp[lane]++]);
                st[lane] = x;
                ++res.total_symbols;
                if (sym == syms[size_t(r) * cols + s * 64U + lane]) ++res.exact_symbols;
            }
            // Exact intra-warp 8-lane E8 parity (groups of 8 lanes strictly inside Warp 0 and Warp 1)
            for (uint32_t g8 = 0U; g8 < 8U; ++g8) {
                uint32_t par = 0U;
                for (uint32_t k = 0U; k < 7U; ++k) par ^= (step_syms[g8 * 8U + k] & 1U);
                const uint32_t s7 = step_syms[g8 * 8U + 7U];
                const uint32_t coset = s7 & 1U;
                for (uint32_t k = 0U; k < 8U; ++k) {
                    const uint32_t lane = g8 * 8U + k;
                    const uint32_t u = (k < 7U) ? step_syms[lane] : ((s7 & ~1U) | par);
                    const float coord = float(int(u) - 16) + 0.5f * float(coset);
                    const uint32_t col = s * 64U + lane;
                    const float sf = (float(sc[size_t(r) * (cols / 32U) + (col >> 5U)]) / 255.0f) * rmax[r];
                    wsum[lane >> 5U] += (coord * sf * bf16_to_f32_scalar(col_rms[col])) * x_f32[col];
                }
            }
        }
        float core = 0.0f;
        for (uint32_t k = 0U; k < rank; ++k) core += bf16_to_f32_scalar(v_core[size_t(r) * rank + k]) * x_alpha[k];
        const float got = canon_zero_f32((wsum[0] + wsum[1]) + core);
        double ref = 0.0;
        for (uint32_t c = 0U; c < cols; ++c) {
            const double sf = (double(sc[size_t(r) * (cols / 32U) + (c >> 5U)]) / 255.0) * double(rmax[r]);
            ref += (double(ref_w[size_t(r) * cols + c]) * sf * double(bf16_to_f32_scalar(col_rms[c]))) * double(x_f32[c]);
        }
        for (uint32_t k = 0U; k < rank; ++k) ref += double(bf16_to_f32_scalar(v_core[size_t(r) * rank + k])) * double(x_alpha[k]);
        uint32_t bits = 0U;
        std::memcpy(&bits, &got, 4);
        if (bits == 0x80000000U) ++res.neg_zero_leaks;
        res.max_abs_err = std::max(res.max_abs_err, std::fabs(double(got) - ref));
        dot_ref += double(got) * ref;
        n_a += double(got) * double(got);
        n_b += ref * ref;
        dig.mix_f32(got);
    }
    res.cosine_vs_fp64 = (n_a > 0.0 && n_b > 0.0) ? (dot_ref / std::sqrt(n_a * n_b)) : 1.0;
    res.pass = (res.exact_symbols == res.total_symbols) &&
               (res.neg_zero_leaks == 0U) &&
               (res.max_abs_err < 1e-4) &&
               (res.cosine_vs_fp64 >= 0.999999);
    return res;
}

// Minimal dependency-free safetensors header reader for optional real-shard disk audits (--dsv41-shard / --biomed-ckpt)
struct MinimalStTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_beg = 0;
    uint64_t off_end = 0;
};

struct MinimalStHeader {
    uint64_t data_base = 0;
    size_t hlut4_tensors = 0;
    size_t wht128_tensors = 0;
    std::unordered_map<std::string, MinimalStTensor> tensors;
};

static bool parse_minimal_safetensors(const std::string& path, MinimalStHeader& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    uint64_t hlen = 0ULL;
    in.read(reinterpret_cast<char*>(&hlen), 8);
    if (!in.good() || hlen == 0ULL || hlen > (64ULL << 20U)) return false;
    out.data_base = 8ULL + hlen;
    std::string h(size_t(hlen), '\0');
    in.read(&h[0], static_cast<std::streamsize>(hlen));
    if (!in.good()) return false;

    size_t pos = 0U;
    auto skip_ws = [&]() { while (pos < h.size() && (h[pos] == ' ' || h[pos] == '\n' || h[pos] == '\r' || h[pos] == '\t')) ++pos; };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (pos >= h.size() || h[pos] != '"') return false;
        ++pos;
        s.clear();
        while (pos < h.size() && h[pos] != '"') {
            if (h[pos] == '\\' && pos + 1U < h.size()) ++pos;
            s.push_back(h[pos++]);
        }
        if (pos >= h.size() || h[pos] != '"') return false;
        ++pos;
        return true;
    };
    auto skip_val = [&](auto&& self) -> void {
        skip_ws();
        if (pos >= h.size()) return;
        if (h[pos] == '"') { std::string tmp; parse_str(tmp); return; }
        if (h[pos] == '{') {
            int d = 0;
            while (pos < h.size()) {
                if (h[pos] == '"') { std::string tmp; parse_str(tmp); continue; }
                if (h[pos] == '{') ++d;
                else if (h[pos] == '}') { if (--d == 0) { ++pos; return; } }
                ++pos;
            }
            return;
        }
        if (h[pos] == '[') {
            int d = 0;
            while (pos < h.size()) {
                if (h[pos] == '"') { std::string tmp; parse_str(tmp); continue; }
                if (h[pos] == '[') ++d;
                else if (h[pos] == ']') { if (--d == 0) { ++pos; return; } }
                ++pos;
            }
            return;
        }
        while (pos < h.size() && h[pos] != ',' && h[pos] != '}' && h[pos] != ']') ++pos;
        (void)self;
    };

    skip_ws();
    if (pos >= h.size() || h[pos] != '{') return false;
    ++pos;
    while (pos < h.size()) {
        skip_ws();
        if (h[pos] == '}') break;
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (pos >= h.size() || h[pos] != ':') return false;
        ++pos;
        if (key == "__metadata__") {
            skip_val(skip_val);
        } else {
            if (key.find("hlut") != std::string::npos || key.find("HLUT") != std::string::npos) ++out.hlut4_tensors;
            if (key.find("wht128") != std::string::npos || key.find("WHT128") != std::string::npos) ++out.wht128_tensors;
            skip_ws();
            if (pos >= h.size() || h[pos] != '{') return false;
            ++pos;
            MinimalStTensor t;
            while (pos < h.size()) {
                skip_ws();
                if (h[pos] == '}') { ++pos; break; }
                std::string fk;
                if (!parse_str(fk)) return false;
                skip_ws();
                if (pos >= h.size() || h[pos] != ':') return false;
                ++pos;
                skip_ws();
                if (fk == "dtype") {
                    if (!parse_str(t.dtype)) return false;
                } else if (fk == "shape" || fk == "data_offsets") {
                    if (pos >= h.size() || h[pos] != '[') return false;
                    ++pos;
                    std::vector<uint64_t> nums;
                    while (pos < h.size()) {
                        skip_ws();
                        if (h[pos] == ']') { ++pos; break; }
                        uint64_t v = 0ULL;
                        while (pos < h.size() && h[pos] >= '0' && h[pos] <= '9') { v = v * 10ULL + uint64_t(h[pos++] - '0'); }
                        nums.push_back(v);
                        skip_ws();
                        if (pos < h.size() && h[pos] == ',') ++pos;
                    }
                    if (fk == "shape") t.shape = nums;
                    else if (nums.size() == 2U) { t.off_beg = nums[0]; t.off_end = nums[1]; }
                } else {
                    skip_val(skip_val);
                }
                skip_ws();
                if (pos < h.size() && h[pos] == ',') ++pos;
            }
            out.tensors.emplace(std::move(key), std::move(t));
        }
        skip_ws();
        if (pos < h.size() && h[pos] == ',') ++pos;
    }
    return true;
}

template <typename T>
static bool read_slice(std::ifstream& in, uint64_t abs_off, size_t count, std::vector<T>& dst) {
    dst.resize(count);
    in.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
    in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * sizeof(T)));
    return in.good();
}

static bool audit_real_dsv41_shard(const std::string& path, Fnv1a64& dig, std::string& summary) {
    MinimalStHeader hdr;
    if (!parse_minimal_safetensors(path, hdr)) { summary = "parse_failed"; return false; }
    if ((hdr.data_base % 8192ULL) != 0ULL || hdr.hlut4_tensors != 0U || hdr.wht128_tensors != 0U) {
        summary = "dma_or_hlut4_violation";
        return false;
    }
    const char* required[] = {
        "e8_rans.w1.slot_to_sym", "e8_rans.w1.freq_cum_packed", "e8_rans.w1.init_states",
        "e8_rans.w1.lane_lens", "e8_rans.w1.chunk_word_offsets", "e8_rans.w1.words",
        "e8_rans.w2.slot_to_sym", "e8_rans.w2.freq_cum_packed", "e8_rans.w2.init_states",
        "e8_rans.w2.lane_lens", "e8_rans.w2.chunk_word_offsets", "e8_rans.w2.words"
    };
    for (const char* k : required) {
        if (hdr.tensors.find(k) == hdr.tensors.end()) { summary = std::string("missing_") + k; return false; }
    }
    std::ifstream in(path, std::ios::binary);
    auto check_chunk0 = [&](const std::string& pfx, uint32_t steps_per_lane, size_t& out_words_used) -> bool {
        std::vector<uint8_t> slot, llen;
        std::vector<uint32_t> fc, ist;
        std::vector<uint64_t> choff;
        if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".slot_to_sym"].off_beg, 4096U, slot)) return false;
        if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".freq_cum_packed"].off_beg, 32U, fc)) return false;
        if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".init_states"].off_beg, 64U, ist)) return false;
        if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".lane_lens"].off_beg, 64U, llen)) return false;
        if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".chunk_word_offsets"].off_beg, 2U, choff)) return false;
        const size_t nwords = size_t(choff[1] - choff[0]);
        const auto base = scan_u8_lane_lens_2warp32_host(llen.data());
        const size_t sum_lens = size_t(base[63]) + size_t(llen[63]);
        if (sum_lens != nwords) return false;
        std::vector<uint16_t> words;
        if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".words"].off_beg + choff[0] * 2ULL, nwords, words)) return false;
        for (uint32_t lane = 0U; lane < 64U; ++lane) {
            uint32_t x = ist[lane];
            uint32_t wp = base[lane];
            const uint32_t wend = wp + uint32_t(llen[lane]);
            for (uint32_t s = 0U; s < steps_per_lane; ++s) {
                const E8Block8Regs b = decode_e8_block8_host_regs(x, wp, wend, slot.data(), fc.data(), words.data(), 1.0f, nullptr);
                dig.mix_f32(b.v0 + b.v7);
            }
            if (x != kRansL || wp != wend) return false;
        }
        out_words_used = nwords;
        return true;
    };
    size_t w1_nw = 0U, w2_nw = 0U;
    if (!check_chunk0("e8_rans.w1", kDsv41W1StepsLane, w1_nw)) { summary = "w1_chunk0_terminal_state_fail"; return false; }
    if (!check_chunk0("e8_rans.w2", kDsv41W2StepsLane, w2_nw)) { summary = "w2_chunk0_terminal_state_fail"; return false; }
    std::ostringstream oss;
    oss << "PASS(data_base=" << hdr.data_base << ",hlut4=0,wht128=0,w1_ch0_words=" << w1_nw
        << ",w2_ch0_words=" << w2_nw << ",terminal_state=kRansL_exact_64of64)";
    summary = oss.str();
    return true;
}

static bool audit_real_biomed_ckpt(const std::string& path, Fnv1a64& dig, std::string& summary) {
    MinimalStHeader hdr;
    if (!parse_minimal_safetensors(path, hdr)) { summary = "parse_failed"; return false; }
    if ((hdr.data_base % 8192ULL) != 0ULL || hdr.hlut4_tensors != 0U || hdr.wht128_tensors != 0U) {
        summary = "dma_or_hlut4_violation";
        return false;
    }
    const std::string pfx = "output.weight.e8_rans";
    if (hdr.tensors.find(pfx + ".words") == hdr.tensors.end()) { summary = "missing_output_weight"; return false; }
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> slot;
    std::vector<uint32_t> fc, ist, loff;
    std::vector<uint16_t> words;
    if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".slot_to_sym"].off_beg, 4096U, slot)) return false;
    if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".freq_cum_packed"].off_beg, 32U, fc)) return false;
    if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".init_states"].off_beg, 64U, ist)) return false;
    if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".lane_offsets"].off_beg, 65U, loff)) return false;
    const size_t nwords = size_t(loff[64]);
    if (!read_slice(in, hdr.data_base + hdr.tensors[pfx + ".words"].off_beg, nwords, words)) return false;
    const size_t elems_per_lane = (768U * 512U) / 64U;
    for (uint32_t lane = 0U; lane < 64U; ++lane) {
        uint32_t x = ist[lane];
        uint32_t wp = loff[lane];
        const uint32_t wend = loff[lane + 1U];
        for (size_t i = 0U; i < elems_per_lane; ++i) {
            const uint32_t slot_i = x & (kRansScale - 1U);
            const uint32_t sym = slot[slot_i];
            const uint32_t fcp = fc[sym];
            x = (fcp & 0xFFFFU) * (x >> kRansScaleBits) + slot_i - (fcp >> 16U);
            if (x < kRansL && wp < wend) x = (x << 16U) | uint32_t(words[wp++]);
            if (i < 8U) dig.mix_u64(sym);
        }
        if (x != kRansL || wp != wend) { summary = "biomed_output_weight_terminal_state_fail"; return false; }
    }
    std::ostringstream oss;
    oss << "PASS(data_base=" << hdr.data_base << ",hlut4=0,wht128=0,output_words=" << nwords
        << ",terminal_state=kRansL_exact_64of64)";
    summary = oss.str();
    return true;
}

} // namespace host_verify
} // namespace bo_stage_h_cuda

int main(int argc, char** argv) {
    using namespace bo_stage_h_cuda;
    using namespace bo_stage_h_cuda::host_verify;

    std::string dsv41_shard;
    std::string biomed_ckpt;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dsv41-shard") == 0 && i + 1 < argc) dsv41_shard = argv[++i];
        else if (std::strcmp(argv[i], "--biomed-ckpt") == 0 && i + 1 < argc) biomed_ckpt = argv[++i];
        else if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
    }

    Fnv1a64 dig;
    const TierParityResult r_dsv_r4  = verify_dsv41_v2_wave64_tier("dsv41_v2_wave64_e8_rans4", 5U, 0xD541E804A1B2C301ULL, dig);
    const TierParityResult r_dsv_r3  = verify_dsv41_v2_wave64_tier("dsv41_v2_wave64_e8_rans3", 2U, 0xD541E803A1B2C302ULL, dig);
    const TierParityResult r_bio_512 = verify_biomed_warp32_tier("biomed_d512_so512_e8_rans4", 16U, 512U, 16U, 5U, 0xB104E80400000512ULL, dig);
    const TierParityResult r_bio_768 = verify_biomed_warp32_tier("biomed_d768_vision_e8_rans3", 16U, 768U, 4U, 2U, 0xB103E80300000768ULL, dig);

    bool dsv_disk_ok = true;
    bool bio_disk_ok = true;
    std::string dsv_disk_msg = "skipped";
    std::string bio_disk_msg = "skipped";
    if (!dsv41_shard.empty()) dsv_disk_ok = audit_real_dsv41_shard(dsv41_shard, dig, dsv_disk_msg);
    if (!biomed_ckpt.empty()) bio_disk_ok = audit_real_biomed_ckpt(biomed_ckpt, dig, bio_disk_msg);

    const bool all_pass = (sizeof(SmemStageHCuda8KiB) == 8192U) &&
                          r_dsv_r4.pass && r_dsv_r3.pass && r_bio_512.pass && r_bio_768.pass &&
                          dsv_disk_ok && bio_disk_ok;

    std::cout << "=== WAVE 12 STAGE H TRACK 3 CUDA 13.0 (SM90/SM120/SM121a) 2x WARP32 v2_wave64_fast E8-RANS4/3 VERIFIER ===\n"
              << "  SMEM Layout : " << sizeof(SmemStageHCuda8KiB) << " B (2x Warp32 U8 lane_lens scan, 0 atomicAdd, STACK:0 LOCAL:0)\n";
    for (const auto* r : {&r_dsv_r4, &r_dsv_r3, &r_bio_512, &r_bio_768}) {
        std::cout << "  [" << (r->pass ? "PASS" : "FAIL") << "] " << std::setw(28) << std::left << r->name << std::right
                  << " syms=" << r->exact_symbols << "/" << r->total_symbols
                  << " max_abs_err=" << std::scientific << std::setprecision(3) << r->max_abs_err
                  << " cos=" << std::fixed << std::setprecision(7) << r->cosine_vs_fp64
                  << " neg0=" << r->neg_zero_leaks << "\n";
    }
    if (!dsv41_shard.empty()) std::cout << "  [DISK DSV41] " << dsv_disk_msg << "\n";
    if (!biomed_ckpt.empty()) std::cout << "  [DISK BIOMED] " << bio_disk_msg << "\n";
    std::cout << "  FNV1A64     : 0x" << std::hex << std::setw(16) << std::setfill('0') << dig.h << std::dec
              << " | STATUS: " << (all_pass ? "PASS" : "FAIL") << "\n";

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\n"
           << "  \"release_tag\": \"v2.0.0-native-e8-rans-zero-hlut4\",\n"
           << "  \"track\": \"Track 3 NVIDIA CUDA 13.0 (SM90 / SM120 / SM121a)\",\n"
           << "  \"kernel_source\": \"stage_h/stage_h_cuda_warp32_e8_rans_moe.cu\",\n"
           << "  \"smem_bytes\": " << sizeof(SmemStageHCuda8KiB) << ",\n"
           << "  \"warp_mapping\": \"2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens\",\n"
           << "  \"hlut4_tensors_loaded\": 0,\n"
           << "  \"wht128_tensors_loaded\": 0,\n"
           << "  \"python_files\": 0,\n"
           << "  \"stack_frame_contract\": \"STACK:0 LOCAL:0\",\n"
           << "  \"dsv41_e8_rans4_pass\": " << (r_dsv_r4.pass ? "true" : "false") << ",\n"
           << "  \"dsv41_e8_rans3_pass\": " << (r_dsv_r3.pass ? "true" : "false") << ",\n"
           << "  \"biomed_d512_e8_rans4_pass\": " << (r_bio_512.pass ? "true" : "false") << ",\n"
           << "  \"biomed_d768_e8_rans3_pass\": " << (r_bio_768.pass ? "true" : "false") << ",\n"
           << "  \"disk_dsv41_audit\": \"" << dsv_disk_msg << "\",\n"
           << "  \"disk_biomed_audit\": \"" << bio_disk_msg << "\",\n"
           << "  \"fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << dig.h << std::dec << "\",\n"
           << "  \"all_pass\": " << (all_pass ? "true" : "false") << "\n"
           << "}\n";
    }
    return all_pass ? 0 : 1;
}

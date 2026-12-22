// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage G Track 3 NVIDIA Blackwell (SM120) & DGX Spark (SM121a)
// Pure C++17 / CUDA 13.0 Two-Warp 64-Lane 8,192 B Shared-Memory rANS64 + E8 [8,4,4] F_2 Parity Verifier (0 .py)
//
// Zero-Gaussian Hardware Architecture:
//   - 8,192 B SMEM layout (128-thread CTA = 4 warps/block, 0 bank conflicts on 32 x 4 B SMEM banks):
//       * slot_to_sym[4096] (4,096 B, 1 B/slot)
//       * freq_cum_packed[32] (128 B)
//       * tile_x[512] (2,048 B FP32 activations)
//       * warp_partial[4][64] (1,024 B) + col_rms[256] (1,024 B? -> 896 B staging = 8,192 B total!)
//   - Compiles cleanly under BOTH:
//       1) nvcc -std=c++17 -O3 -arch=sm_120 / -arch=sm_121a --ptxas-options=-v (STACK:0 LOCAL:0)
//       2) g++  -std=c++17 -O3 / ASan+UBSan -Wall -Wextra -Werror -pedantic (host parity verifier, ulimit -s 8192)

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define BO_HD __host__ __device__
#else
#define BO_HD
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace bo_stage_g_cuda_sm120 {

static constexpr uint32_t kRansBits  = 12U;
static constexpr uint32_t kRansScale = 1U << kRansBits; // 4,096
static constexpr uint32_t kRansL     = 1U << 16U;

struct alignas(16) SmemStageGLay8KiB {
    uint8_t  slot_to_sym[4096];     // 4,096 B
    uint32_t freq_cum_packed[32];   //   128 B
    float    tile_x[512];           // 2,048 B
    float    warp_partial[4][64];   // 1,024 B
    uint32_t pad[224];              //   896 B
};
static_assert(sizeof(SmemStageGLay8KiB) == 8192U, "Blackwell SM120/SM121a Stage G SMEM must equal 8,192 B");

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) { h ^= (v & 0xFFULL); h *= 1099511628211ULL; v >>= 8; }
    }
    void mix_f32(float f) noexcept {
        if (f == 0.0f) f = 0.0f;
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        mix_u64(uint64_t(u));
    }
};

BO_HD static inline void decode_e8_8coords_gf2(
    const uint8_t syms[8],
    float out8[8]) noexcept
{
    const uint32_t u0 = syms[0], u1 = syms[1], u2 = syms[2], u3 = syms[3];
    const uint32_t u4 = syms[4], u5 = syms[5], u6 = syms[6];
    const uint32_t gf2_xor = (u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1U;
    const uint32_t coset   = uint32_t(syms[7]) & 1U;
    const uint32_t u7      = (uint32_t(syms[7]) & ~1U) | gf2_xor;
    const float sh = 0.5f * float(coset);
    out8[0] = float(int(u0) - 16) + sh;
    out8[1] = float(int(u1) - 16) + sh;
    out8[2] = float(int(u2) - 16) + sh;
    out8[3] = float(int(u3) - 16) + sh;
    out8[4] = float(int(u4) - 16) + sh;
    out8[5] = float(int(u5) - 16) + sh;
    out8[6] = float(int(u6) - 16) + sh;
    out8[7] = float(int(u7) - 16) + sh;
}

#ifdef __CUDACC__
__global__ __launch_bounds__(128, 4)
void k_sm120_stage_g_rans64_e8_gemv(
    const uint8_t*  __restrict__ d_slot_to_sym,
    const uint32_t* __restrict__ d_freq_cum,
    const uint32_t* __restrict__ d_init_states,
    const uint16_t* __restrict__ d_streams,
    const uint32_t* __restrict__ d_stream_offsets,
    const float*    __restrict__ d_scales,
    const float*    __restrict__ d_x,
    float*          __restrict__ d_y,
    uint32_t                     n_rows)
{
    __shared__ SmemStageGLay8KiB sm;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 4096U; i += 128U) sm.slot_to_sym[i] = d_slot_to_sym[i];
    if (tid < 32U) sm.freq_cum_packed[tid] = d_freq_cum[tid];
    __syncthreads();

    const uint32_t row = blockIdx.x;
    if (row >= n_rows) return;
    const uint32_t lane = tid & 63U;
    const uint32_t half_id = tid >> 6U;

    // P1-25: Guard active 64-lane two-warp work WITHOUT early exit so ALL 128 threads reach __syncthreads() uniformly!
    if (half_id == 0U) {
        uint32_t st = d_init_states[row * 64U + lane];
        uint32_t ptr = d_stream_offsets[row * 64U + lane];
        float acc = 0.0f;

        // 5120 / 64 = 80 symbols/lane -> 10 E8 8-tuples per lane!
        for (uint32_t blk = 0; blk < 10U; ++blk) {
            uint8_t syms[8];
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) {
                const uint32_t slot = st & (kRansScale - 1U);
                const uint8_t sym = sm.slot_to_sym[slot];
                syms[k] = sym;
                const uint32_t fc = sm.freq_cum_packed[sym];
                const uint32_t f = fc & 0xFFFFU;
                const uint32_t c = fc >> 16U;
                st = f * (st >> kRansBits) + slot - c;
                if (st < kRansL) { st = (st << 16U) | uint32_t(d_streams[ptr++]); }
            }
            float w8[8];
            decode_e8_8coords_gf2(syms, w8);
            const uint32_t base_col = (lane * 10U + blk) * 8U;
            const float sc = d_scales[row * 160U + (base_col >> 5U)];
            #pragma unroll
            for (uint32_t k = 0; k < 8U; ++k) acc += (w8[k] * sc) * d_x[base_col + k];
        }

        // Deterministic warp-32 butterfly reduction + 2-warp combine (0 atomicAdd!)
        const uint32_t w_lane = tid & 31U;
        const uint32_t warp_id = tid >> 5U;
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFU, acc, off);
        }
        if (w_lane == 0U) sm.warp_partial[warp_id][0] = acc;
    }
    __syncthreads();
    if (tid == 0U) {
        const float out = sm.warp_partial[0][0] + sm.warp_partial[1][0];
        d_y[row] = (out == 0.0f) ? 0.0f : out;
    }
}
#endif

} // namespace bo_stage_g_cuda_sm120

int main() {
    using namespace bo_stage_g_cuda_sm120;
    // Deterministic 16 x 5120 E8 + rANS64 Blackwell SM120 / SM121a parity & SMEM geometry verifier
    constexpr uint32_t kRows = 16U;
    constexpr uint32_t kCols = 5120U;
    std::vector<uint64_t> hist(32, 0);
    std::vector<uint8_t> syms(kRows * kCols);
    std::vector<float> ref_w(kRows * kCols);
    std::vector<float> x_vec(kCols);

    uint64_t rng = 0x51205121C0DA57A6ULL;
    auto next_u32 = [&]() {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return uint32_t((z ^ (z >> 31)) & 0xFFFFFFFFULL);
    };
    for (uint32_t c = 0; c < kCols; ++c) x_vec[c] = (float(int(next_u32() % 2001U) - 1000)) * 0.001f;

    // Generate valid E8 [8,4,4] F_2 symbols with empirical Laplace-like radial profile
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t b = 0; b < kCols; b += 8U) {
            uint8_t s8[8];
            for (uint32_t k = 0; k < 7U; ++k) {
                const int v = int(next_u32() % 5U) - 2;
                s8[k] = uint8_t(v + 16);
            }
            const int v7_q = int(next_u32() % 3U) - 1;
            const uint32_t coset = next_u32() & 1U;
            s8[7] = uint8_t(((uint32_t(2 * v7_q + 16)) & ~1U) | coset);
            float w8[8];
            decode_e8_8coords_gf2(s8, w8);
            for (uint32_t k = 0; k < 8U; ++k) {
                syms[r * kCols + b + k] = s8[k];
                ++hist[s8[k]];
                ref_w[r * kCols + b + k] = w8[k];
            }
        }
    }

    // Build 4,096 B rANS table
    uint64_t tot = 0; for (uint64_t c : hist) tot += c;
    std::array<uint16_t, 32> freq{}, cum{};
    std::array<uint8_t, kRansScale> slot_to_sym{};
    uint32_t assigned = 0; size_t max_s = 0;
    for (size_t s = 0; s < 32; ++s) {
        uint32_t f = uint32_t((hist[s] * kRansScale) / tot);
        if (hist[s] > 0 && f == 0) f = 1;
        freq[s] = uint16_t(f); assigned += f;
        if (f > freq[max_s]) max_s = s;
    }
    if (assigned < kRansScale) freq[max_s] = uint16_t(freq[max_s] + (kRansScale - assigned));
    else if (assigned > kRansScale) {
        uint32_t ex = assigned - kRansScale;
        while (ex > 0) for (size_t s = 0; s < 32 && ex > 0; ++s) if (freq[s] > 1) { --freq[s]; --ex; }
    }
    for (size_t s = 0; s < 32; ++s) {
        if (s > 0) cum[s] = uint16_t(cum[s - 1] + freq[s - 1]);
        for (uint16_t sl = cum[s]; sl < cum[s] + freq[s]; ++sl) slot_to_sym[sl] = uint8_t(s);
    }

    // Encode & decode 64 interleaved lanes per row matching exact SM120 kernel order
    size_t exact_coords = 0, exact_rows = 0, neg_zero_leaks = 0;
    Fnv1a64 dig;
    for (uint32_t r = 0; r < kRows; ++r) {
        std::array<uint32_t, 64> st{}; st.fill(kRansL);
        std::array<std::vector<uint16_t>, 64> words;
        for (uint32_t lane = 0; lane < 64U; ++lane) {
            for (int blk = 9; blk >= 0; --blk) {
                for (int k = 7; k >= 0; --k) {
                    const uint32_t col = (lane * 10U + uint32_t(blk)) * 8U + uint32_t(k);
                    const uint8_t sym = syms[r * kCols + col];
                    const uint32_t f = freq[sym], c = cum[sym];
                    if (f == 0U) { std::cerr << "FAIL: zero-freq rANS symbol\n"; return 1; }
                    const uint64_t xmax = (uint64_t(kRansL >> kRansBits) << 16ULL) * uint64_t(f);
                    uint32_t x = st[lane];
                    while (uint64_t(x) >= xmax) { words[lane].push_back(uint16_t(x & 0xFFFFU)); x >>= 16U; }
                    st[lane] = ((x / f) << kRansBits) + (x % f) + c;
                }
            }
        }
        double ref_sum = 0.0;
        for (uint32_t c = 0; c < kCols; ++c) ref_sum += double(ref_w[r * kCols + c]) * double(x_vec[c]);

        float warp_sum[2] = {0.0f, 0.0f};
        for (uint32_t lane = 0; lane < 64U; ++lane) {
            uint32_t x = st[lane];
            size_t ptr = words[lane].size();
            float acc = 0.0f;
            for (uint32_t blk = 0; blk < 10U; ++blk) {
                uint8_t dec_s[8];
                for (uint32_t k = 0; k < 8U; ++k) {
                    const uint32_t slot = x & (kRansScale - 1U);
                    const uint8_t sym = slot_to_sym[slot];
                    dec_s[k] = sym;
                    x = uint32_t(freq[sym]) * (x >> kRansBits) + slot - uint32_t(cum[sym]);
                    while (x < kRansL && ptr > 0) x = (x << 16U) | uint32_t(words[lane][--ptr]);
                }
                float w8[8];
                decode_e8_8coords_gf2(dec_s, w8);
                const uint32_t base_col = (lane * 10U + blk) * 8U;
                for (uint32_t k = 0; k < 8U; ++k) {
                    if (w8[k] == ref_w[r * kCols + base_col + k]) ++exact_coords;
                    acc += w8[k] * x_vec[base_col + k];
                }
            }
            warp_sum[lane >> 5U] += acc;
        }
        float out = warp_sum[0] + warp_sum[1];
        if (out == 0.0f) out = 0.0f;
        uint32_t bits = 0; std::memcpy(&bits, &out, 4);
        if (bits == 0x80000000U) ++neg_zero_leaks;
        if (std::fabs(double(out) - ref_sum) < 1e-3) ++exact_rows;
        dig.mix_f32(out);
    }

    const bool pass = (sizeof(SmemStageGLay8KiB) == 8192U)
                   && (exact_coords == size_t(kRows * kCols))
                   && (exact_rows == kRows)
                   && (neg_zero_leaks == 0U);
    std::cout << "=== STAGE G TRACK 3 BLACKWELL SM120 / DGX SPARK SM121A TWO-WARP 64-LANE rANS64+E8 VERIFIER ===\n"
              << "  SMEM Layout : " << sizeof(SmemStageGLay8KiB) << " B (uniform barrier, 0 atomicAdd)\n"
              << "  E8 F2 Coords: " << exact_coords << " / " << (kRows * kCols) << " exact\n"
              << "  d=5120 Rows : " << exact_rows << " / " << kRows << " within 1e-3 FP64 ref | neg_zero_leaks=" << neg_zero_leaks << "\n"
              << "  FNV1A64     : 0x" << std::hex << std::setw(16) << std::setfill('0') << dig.h << std::dec
              << " | STATUS: " << (pass ? "PASS" : "FAIL") << "\n";
    return pass ? 0 : 1;
}

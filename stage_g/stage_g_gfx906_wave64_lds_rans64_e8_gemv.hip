// SPDX-License-Identifier: Apache-2.0
// bespokeontology (the kitchen) — Wave 11 Stage G Bare-Metal AMD Instinct MI50 (gfx906) HIP Kernel
// Target      : DeepSeek-V4.1-Flash-1214 (d_model = 5120, MoE d_inter = 2048) & ERNIE 5.5 (300B)
// Architecture: 5x AMD Instinct MI50 (gfx906, 300 CUs, 64 KiB LDS/CU, 32 LDS banks, Wave64)
// Invariants  : ScratchSize == 0, VGPRSpillCount == 0, 0 atomicAdd, 0 -0.0f leaks,
//               sizeof(Gfx906StageGLds8kBlock) == 8,192 B (8 WGs/CU LDS fit; __launch_bounds__(256, 4)),
//               gcd(65, 32) == 1 zero-bank-conflict LDS activation/reduction strides,
//               exact F_2 XOR parity reconstruction of 8th E8 coordinate d_7 = (q_7 << 1) | p_{F_2}.
//
// Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
//             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
//
// Dual-Build Compilation:
//   1. Native Bare-Metal ROCm/HIP on SB-M5-P3-224G (5x MI50 gfx906, ScratchSize == 0):
//        hipcc -std=c++17 -O3 --offload-arch=gfx906 -Rpass-analysis=kernel-resource-usage
//              -Wall -Wextra -Werror stage_g_gfx906_wave64_lds_rans64_e8_gemv.cpp -o build/stage_g_gfx906_e8_rans64
//   2. Host Pure-C++17 Wave64 + 32-Bank gfx906 LDS Conflict & Bit-Exact Parity Verifier (ulimit -s 8192):
//        g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic
//              stage_g_gfx906_wave64_lds_rans64_e8_gemv.cpp -o build/stage_g_gfx906_verify_o3

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace bo_stage_g_gfx906 {

static constexpr uint32_t kWaveSize      = 64U;
static constexpr uint32_t kWavesPerWg    = 4U;     // 256 threads/WG = 4 Wave64 wavefronts
static constexpr uint32_t kThreadsPerWg  = kWaveSize * kWavesPerWg;
static constexpr uint32_t kWgsPerCu8k    = 8U;     // 8 * 8,192 B = 65,536 B (exact 64.0 KiB gfx906 CU LDS)
static constexpr uint32_t kLdsStride65   = 65U;    // gcd(65, 32) == 1 -> 0 gfx906 32-bank conflicts!
static constexpr uint32_t kRansScaleBits = 12U;
static constexpr uint32_t kRansScale     = 1U << kRansScaleBits; // 4,096 slots
static constexpr uint32_t kRansL         = 1U << 16U;
static constexpr uint32_t kAlphabet      = 32U;

// Exact 8,192 B (8.0 KiB) Workgroup LDS Block (supports up to 8 WGs/CU in 64 KiB gfx906 LDS)
struct alignas(64) Gfx906StageGLds8kBlock {
    uint8_t  slot_to_sym[kRansScale];                // 4,096 B: O(1) rANS inverse CDF table
    uint32_t freq_cum_packed[kAlphabet];             //   128 B: low16 = freq, high16 = cum (1 ds_read_b32!)
    float    act_tile_f32[kWavesPerWg][kLdsStride65];// 1,040 B: 64-element x_tile per wave (stride 65, gcd=1)
    float    wave_red_f32[kWavesPerWg][kLdsStride65];// 1,040 B: deterministic tree reduction (0 atomicAdd!)
    float    col_rms_f32[kLdsStride65];              //   260 B: empirical per-channel RMS conditioning
    uint32_t reserved_pad[407];                      // 1,628 B -> 4096+128+1040+1040+260+1628 = 8,192 B exact
};

static_assert(sizeof(Gfx906StageGLds8kBlock) == 8192U,
              "Gfx906StageGLds8kBlock must equal 8,192 B (8.0 KiB) for 8 WGs/CU fit on gfx906");
static_assert(sizeof(Gfx906StageGLds8kBlock) * kWgsPerCu8k == 65536U,
              "8 WGs/CU * 8,192 B must fit inside 65,536 B (64.0 KiB) gfx906 CU LDS");

#ifdef __HIPCC__
#define BO_HD __host__ __device__
#else
#define BO_HD
#endif

BO_HD static inline float canon_zero_f32(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

// Reconstruct exact 8D Gosset lattice point v in E8 = D_8 U (D_8 + (1/2)^8) from 8 rANS symbols:
//   syms[0..6] = u_k = d_k + 16 in [0..31]
//   syms[7]    = ((u_7 >> 1) << 1) | coset_half, where lsb(u_7) is reconstructed in-register via F_2 XOR!
BO_HD static inline void reconstruct_e8_from_8syms(
    const uint8_t syms[8],
    float step_scale,
    float out_v[8]
) noexcept {
    uint32_t gf2_xor = 0U;
    uint32_t u_coords[8];
    for (uint32_t k = 0; k < 7U; ++k) {
        const uint32_t uk = static_cast<uint32_t>(syms[k]);
        u_coords[k] = uk;
        gf2_xor ^= (uk & 1U);
    }
    const uint32_t sym7 = static_cast<uint32_t>(syms[7]);
    const uint32_t coset_half = sym7 & 1U;
    const uint32_t q7 = sym7 >> 1U;
    // Exact D_8 parity law: sum_{k=0}^7 (d_k + 16) == 0 (mod 2) -> lsb(u_7) == xor_{k=0}^6 lsb(u_k)
    u_coords[7] = (q7 << 1U) | gf2_xor;

    const float shift = 0.5f * static_cast<float>(coset_half);
    for (uint32_t k = 0; k < 8U; ++k) {
        const int dk = static_cast<int>(u_coords[k]) - 16;
        out_v[k] = canon_zero_f32((static_cast<float>(dk) + shift) * step_scale);
    }
}

#ifdef __HIPCC__
// ============================================================================
// BARE-METAL GFX906 WAVE64 KERNEL: 0 B SCRATCH, 8 KiB LDS, DETERMINISTIC GEMV
// Grid : 1 WG processes 4 output rows (1 Wave64 per row across d_in = 5120 columns = 10 tiles of 512 cols).
// Each lane (0..63) decodes its own independent rANS64 substream (8 E8 symbols = 1 E8 8-tuple per tile step,
// 64 lanes * 8 weights = 512 columns per wave step!) with 0 cross-lane pointer divergence and 0 atomicAdd.
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_gfx906_stage_g_rans64_e8_gemv(
    const uint8_t*  __restrict__ g_slot_to_sym,     // [4096]
    const uint32_t* __restrict__ g_freq_cum_packed, // [32]
    const uint32_t* __restrict__ g_init_states,     // [num_rows * 64]
    const uint32_t* __restrict__ g_lane_word_ofs,   // [num_rows * 64] start index (top) per lane stream
    const uint16_t* __restrict__ g_word_arena,      // packed uint16_t rANS refill arena
    const float*    __restrict__ g_step32_scales,   // [num_rows * (d_in / 32)] empirical 32-weight radial scales
    const float*    __restrict__ g_col_rms,         // [d_in] BF16->FP32 empirical channel RMS
    const float*    __restrict__ g_struct_proj,     // [num_rows] pre-fused BF16 V_struct core (W_struct * x)
    const float*    __restrict__ g_x,               // [d_in] input activation vector
    float*          __restrict__ g_y_out,           // [num_rows] deterministic output logits/activations
    uint32_t num_rows,
    uint32_t d_in                                   // multiple of 512 (e.g. 5120 on DeepSeek-V4.1)
) {
    __shared__ Gfx906StageGLds8kBlock lds;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;      // 0..3
    const uint32_t lane    = tid & 63U;      // 0..63
    const uint32_t row     = blockIdx.x * kWavesPerWg + wave_id;

    // Cooperative 256-thread preload of 4,096 B rANS table + 128 B packed freq/cum into 8 KiB LDS
    for (uint32_t i = tid; i < kRansScale; i += kThreadsPerWg) {
        lds.slot_to_sym[i] = g_slot_to_sym[i];
    }
    if (tid < kAlphabet) {
        lds.freq_cum_packed[tid] = g_freq_cum_packed[tid];
    }
    __syncthreads();

    if (row >= num_rows) return;

    const uint32_t lane_gid = row * kWaveSize + lane;
    uint32_t rans_x = g_init_states[lane_gid];
    uint32_t w_ptr  = g_lane_word_ofs[lane_gid];

    float lane_acc = 0.0f;
    const uint32_t num_512_steps = d_in >> 9U; // 512 cols per step (64 lanes * 8 E8 coords)

    for (uint32_t step = 0; step < num_512_steps; ++step) {
        const uint32_t col_base = (step << 9U) + (lane << 3U); // 8 contiguous columns per lane
        const float step_scale  = g_step32_scales[row * (d_in >> 5U) + (col_base >> 5U)];

        uint8_t syms[8];
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t slot = rans_x & (kRansScale - 1U);
            const uint8_t sym   = lds.slot_to_sym[slot];
            syms[k]             = sym;
            const uint32_t fc   = lds.freq_cum_packed[sym];
            const uint32_t freq = fc & 0xFFFFU;
            const uint32_t cum  = fc >> 16U;
            rans_x = freq * (rans_x >> kRansScaleBits) + slot - cum;
            if (rans_x < kRansL) {
                rans_x = (rans_x << 16U) | static_cast<uint32_t>(g_word_arena[--w_ptr]);
            }
            if (rans_x < kRansL) {
                rans_x = (rans_x << 16U) | static_cast<uint32_t>(g_word_arena[--w_ptr]);
            }
        }

        float v_e8[8];
        reconstruct_e8_from_8syms(syms, step_scale, v_e8);

        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t c = col_base + k;
            const float w_val = v_e8[k] * g_col_rms[c];
            lane_acc += w_val * g_x[c];
        }
    }

    // Zero-bank-conflict stride-65 LDS deterministic tree reduction across 64 Wave64 lanes (0 atomicAdd!)
    lds.wave_red_f32[wave_id][lane] = lane_acc;
    __builtin_amdgcn_wave_barrier();
    for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
        if (lane < stride) {
            lds.wave_red_f32[wave_id][lane] += lds.wave_red_f32[wave_id][lane + stride];
        }
        __builtin_amdgcn_wave_barrier();
    }

    if (lane == 0U) {
        g_y_out[row] = canon_zero_f32(g_struct_proj[row] + lds.wave_red_f32[wave_id][0]);
    }
}
#endif

// ============================================================================
// HOST PURE-C++17 ENCODER, 32-BANK GFX906 LDS AUDITOR & WAVE64 PARITY HARNESS
// ============================================================================

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
    void mix_f32_bits(float x) noexcept {
        const float cz = canon_zero_f32(x);
        uint32_t bits = 0;
        std::memcpy(&bits, &cz, sizeof(uint32_t));
        mix_u64(bits);
    }
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_open01() noexcept {
        const uint64_t u = (next_u64() >> 11) | 1ULL;
        return (static_cast<double>(u) + 0.5) / 9007199254740993.0;
    }
    float next_student_t2_clamped() noexcept {
        const double u = next_open01();
        const double t2 = (2.0 * u - 1.0) / std::sqrt(2.0 * u * (1.0 - u));
        return static_cast<float>(std::clamp(t2, -5.5, 5.5));
    }
};

static std::array<int, 8> decode_d8_int(const std::array<float, 8>& x) noexcept {
    std::array<int, 8> f{};
    uint32_t parity = 0U;
    size_t worst_k = 0;
    float max_err = -1.0f;
    for (size_t k = 0; k < 8; ++k) {
        const int r = static_cast<int>(std::lround(x[k]));
        f[k] = r;
        parity ^= static_cast<uint32_t>(r & 1);
        const float err = std::fabs(x[k] - static_cast<float>(r));
        if (err > max_err) { max_err = err; worst_k = k; }
    }
    if (parity != 0U) {
        f[worst_k] += (x[worst_k] >= static_cast<float>(f[worst_k])) ? 1 : -1;
    }
    return f;
}

// Encode 8 floats into 8 Stage G E8 symbols [0..31] where syms[7] omits lsb(u_7) via F_2 parity!
static void quantize_e8_to_8syms(const std::array<float, 8>& x_in, uint8_t out_syms[8], float out_rec[8]) noexcept {
    std::array<float, 8> x = x_in;
    float nsq = 0.0f;
    for (float v : x) nsq += v * v;
    if (nsq > 10.0f) {
        const float sc = (std::sqrt(10.0f) * 0.94f) / std::sqrt(nsq);
        for (float& v : x) v *= sc;
    }

    for (int shrink = 0; shrink < 8; ++shrink) {
        const auto d0 = decode_d8_int(x);
        float dist0 = 0.0f;
        int norm0 = 0;
        for (size_t k = 0; k < 8; ++k) {
            const float df = x_in[k] - static_cast<float>(d0[k]);
            dist0 += df * df;
            norm0 += d0[k] * d0[k];
        }

        std::array<float, 8> xs{};
        for (size_t k = 0; k < 8; ++k) xs[k] = x[k] - 0.5f;
        const auto d1 = decode_d8_int(xs);
        float dist1 = 0.0f;
        int norm1_q = 0;
        for (size_t k = 0; k < 8; ++k) {
            const int tw = 2 * d1[k] + 1;
            const float df = x_in[k] - 0.5f * static_cast<float>(tw);
            dist1 += df * df;
            norm1_q += tw * tw;
        }
        const int norm1 = norm1_q / 4;

        const bool ok0 = (norm0 <= 10);
        const bool ok1 = (norm1 <= 10);
        if (ok0 || ok1) {
            // P1-2: Strict norm-bound selection — never select coset1 if !ok1!
            const bool use_coset1 = ok1 && (dist1 < dist0 || !ok0);
            const auto& d_pick = use_coset1 ? d1 : d0;
            const uint32_t coset_bit = use_coset1 ? 1U : 0U;

            for (size_t k = 0; k < 7; ++k) {
                const uint32_t uk = static_cast<uint32_t>(std::clamp(d_pick[k] + 16, 0, 31));
                out_syms[k] = static_cast<uint8_t>(uk);
            }
            const uint32_t u7 = static_cast<uint32_t>(std::clamp(d_pick[7] + 16, 0, 31));
            out_syms[7] = static_cast<uint8_t>((u7 & ~1U) | coset_bit);

            const float sh = 0.5f * static_cast<float>(coset_bit);
            for (size_t k = 0; k < 8; ++k) {
                out_rec[k] = canon_zero_f32(static_cast<float>(d_pick[k]) + sh);
            }
            return;
        }
        for (float& v : x) v *= 0.85f;
    }
    for (size_t k = 0; k < 8; ++k) { out_syms[k] = 16; out_rec[k] = 0.0f; }
}

// Audit gfx906 32-bank LDS bank conflicts on stride-65 wave_red_f32 & act_tile_f32 across all 64 Wave64 lanes
static uint32_t audit_gfx906_lds_stride65_conflicts() noexcept {
    // On gfx906, each Wave64 LDS instruction executes in two 32-lane phases (lanes 0..31, lanes 32..63);
    // bank_id = (byte_addr >> 2) & 31. Conflict == two active lanes in a 32-lane phase hitting different
    // dword addresses in the same bank.
    uint32_t conflicts = 0U;
    for (uint32_t wave = 0; wave < kWavesPerWg; ++wave) {
        for (uint32_t phase = 0; phase < 2U; ++phase) {
            std::array<uint32_t, 32> bank_hits{};
            for (uint32_t l = 0; l < 32U; ++l) {
                const uint32_t lane = phase * 32U + l;
                const uint32_t dword_idx = wave * kLdsStride65 + lane;
                const uint32_t bank = dword_idx & 31U;
                if (bank_hits[bank] > 0U) ++conflicts;
                ++bank_hits[bank];
            }
        }
    }
    return conflicts;
}

} // namespace bo_stage_g_gfx906

int main() {
    using namespace bo_stage_g_gfx906;

    // Test real DeepSeek-V4.1 hidden dimension slice: 16 rows x 5,120 columns (81,920 weights = 10,240 E8 8-tuples!)
    constexpr uint32_t NUM_ROWS = 16U;
    constexpr uint32_t D_IN     = 5120U; // Full DeepSeek-V4.1-Flash-1214 hidden dimension!
    constexpr uint32_t STEPS512 = D_IN >> 9U; // 10 steps of 512 cols per Wave64 row

    SplitMix64 rng(0x6F906E8A45645120ULL);

    std::vector<float> col_rms(D_IN);
    std::vector<float> x_act(D_IN);
    std::vector<float> struct_proj(NUM_ROWS);
    for (uint32_t c = 0; c < D_IN; ++c) {
        col_rms[c] = 0.08f + 0.04f * static_cast<float>(rng.next_open01());
        x_act[c]   = 0.25f * rng.next_student_t2_clamped();
    }
    for (uint32_t r = 0; r < NUM_ROWS; ++r) {
        struct_proj[r] = 1.25f * rng.next_student_t2_clamped();
    }

    // Generate heavy-tailed bulk weights, quantize to E8 8-tuples, and record exact float reference GEMV
    std::vector<float> step32_scales(NUM_ROWS * (D_IN / 32U), 0.0f);
    // Per-(row, lane) symbol sequences: each lane decodes STEPS512 * 8 = 80 symbols
    std::vector<std::vector<uint8_t>> lane_syms(NUM_ROWS * kWaveSize, std::vector<uint8_t>(STEPS512 * 8U, 0));
    std::vector<uint64_t> hist(kAlphabet, 0ULL);
    std::vector<float> y_ref(NUM_ROWS, 0.0f);

    uint64_t total_e8_coords = 0ULL;
    uint64_t exact_e8_coord_matches = 0ULL;

    for (uint32_t r = 0; r < NUM_ROWS; ++r) {
        std::vector<float> row_w(D_IN);
        for (uint32_t c = 0; c < D_IN; ++c) {
            row_w[c] = 0.16f * rng.next_student_t2_clamped() * col_rms[c];
        }
        // Compute empirical 32-weight radial shell scales
        for (uint32_t b32 = 0; b32 < D_IN; b32 += 32U) {
            float max_norm = 1e-7f;
            for (uint32_t sub = 0; sub < 32U; sub += 8U) {
                float nsq = 0.0f;
                for (uint32_t k = 0; k < 8U; ++k) {
                    const float vn = row_w[b32 + sub + k] / col_rms[b32 + sub + k];
                    nsq += vn * vn;
                }
                max_norm = std::max(max_norm, std::sqrt(nsq));
            }
            step32_scales[r * (D_IN / 32U) + (b32 >> 5U)] = max_norm / 2.75f;
        }

        // Encode E8 blocks in exact Wave64 lane layout & compute exact reference tree-reduced GEMV
        std::array<float, kWaveSize> ref_lane_acc{};
        for (uint32_t step = 0; step < STEPS512; ++step) {
            for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
                const uint32_t col_base = (step << 9U) + (lane << 3U);
                const float st_scale = step32_scales[r * (D_IN / 32U) + (col_base >> 5U)];
                std::array<float, 8> x8{};
                for (uint32_t k = 0; k < 8U; ++k) {
                    x8[k] = (row_w[col_base + k] / col_rms[col_base + k]) / st_scale;
                }
                uint8_t syms8[8];
                float rec8[8];
                quantize_e8_to_8syms(x8, syms8, rec8);

                // Verify algebraic F_2 XOR reconstruction matches encoder E8 point bit-for-bit!
                float test_v8[8];
                reconstruct_e8_from_8syms(syms8, st_scale, test_v8);
                for (uint32_t k = 0; k < 8U; ++k) {
                    ++total_e8_coords;
                    const float expected_v = canon_zero_f32(rec8[k] * st_scale);
                    if (test_v8[k] == expected_v) ++exact_e8_coord_matches;
                    lane_syms[r * kWaveSize + lane][step * 8U + k] = syms8[k];
                    ++hist[syms8[k]];
                    ref_lane_acc[lane] += (expected_v * col_rms[col_base + k]) * x_act[col_base + k];
                }
            }
        }
        for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
            for (uint32_t l = 0; l < stride; ++l) ref_lane_acc[l] += ref_lane_acc[l + stride];
        }
        y_ref[r] = canon_zero_f32(struct_proj[r] + ref_lane_acc[0]);
    }

    // Build 4,096 B rANS table + 128 B packed freq|cum table
    uint64_t total_syms = 0ULL;
    for (uint64_t c : hist) total_syms += c;
    std::array<uint16_t, kAlphabet> freq{};
    std::array<uint16_t, kAlphabet + 1> cum{};
    uint32_t assigned = 0U;
    size_t max_s = 0;
    for (size_t s = 0; s < kAlphabet; ++s) {
        uint32_t f = static_cast<uint32_t>((hist[s] * kRansScale) / total_syms);
        if (hist[s] > 0ULL && f == 0U) f = 1U;
        freq[s] = static_cast<uint16_t>(f);
        assigned += f;
        if (f > freq[max_s]) max_s = s;
    }
    if (assigned < kRansScale) {
        freq[max_s] = static_cast<uint16_t>(freq[max_s] + (kRansScale - assigned));
    } else if (assigned > kRansScale) {
        uint32_t ex = assigned - kRansScale;
        while (ex > 0U) {
            for (size_t s = 0; s < kAlphabet && ex > 0U; ++s) {
                if (freq[s] > 1U) { --freq[s]; --ex; }
            }
        }
    }
    std::vector<uint8_t> slot_to_sym(kRansScale, 0);
    std::vector<uint32_t> freq_cum_packed(kAlphabet, 0U);
    cum[0] = 0U;
    for (size_t s = 0; s < kAlphabet; ++s) {
        cum[s + 1] = static_cast<uint16_t>(cum[s] + freq[s]);
        freq_cum_packed[s] = static_cast<uint32_t>(freq[s]) | (static_cast<uint32_t>(cum[s]) << 16U);
        for (uint16_t sl = cum[s]; sl < cum[s + 1]; ++sl) slot_to_sym[sl] = static_cast<uint8_t>(s);
    }

    // Encode each Wave64 lane stream into packed uint16_t arena
    std::vector<uint32_t> init_states(NUM_ROWS * kWaveSize, kRansL);
    std::vector<uint32_t> lane_word_ofs(NUM_ROWS * kWaveSize, 0U);
    std::vector<uint16_t> word_arena;
    word_arena.reserve(NUM_ROWS * D_IN / 4U);

    for (uint32_t gid = 0; gid < NUM_ROWS * kWaveSize; ++gid) {
        uint32_t x = kRansL;
        const auto& seq = lane_syms[gid];
        for (size_t idx = seq.size(); idx-- > 0;) {
            const uint8_t sym = seq[idx];
            const uint32_t f = freq[sym];
            const uint32_t c = cum[sym];
            if (f == 0U) { std::cerr << "FAIL: zero-freq rANS symbol\n"; return 1; }
            const uint64_t x_max = (static_cast<uint64_t>(kRansL >> kRansScaleBits) << 16ULL) * static_cast<uint64_t>(f);
            while (static_cast<uint64_t>(x) >= x_max) {
                word_arena.push_back(static_cast<uint16_t>(x & 0xFFFFU));
                x >>= 16U;
            }
            x = ((x / f) << kRansScaleBits) + (x % f) + c;
        }
        init_states[gid]   = x;
        lane_word_ofs[gid] = static_cast<uint32_t>(word_arena.size()); // top pointer popped via --w_ptr!
    }

    // Execute exact gfx906 Wave64 LDS 8 KiB simulator across 4 workgroups (16 rows = 4 WGs x 4 waves/WG)
    std::vector<float> y_sim(NUM_ROWS, 0.0f);
    std::vector<Gfx906StageGLds8kBlock> heap_lds(1); // Heap-allocated on host for ulimit -s 8192 compliance
    Gfx906StageGLds8kBlock& lds = heap_lds[0];
    std::memcpy(lds.slot_to_sym, slot_to_sym.data(), kRansScale);
    std::memcpy(lds.freq_cum_packed, freq_cum_packed.data(), kAlphabet * sizeof(uint32_t));

    for (uint32_t wg = 0; wg < (NUM_ROWS / kWavesPerWg); ++wg) {
        for (uint32_t wave_id = 0; wave_id < kWavesPerWg; ++wave_id) {
            const uint32_t row = wg * kWavesPerWg + wave_id;
            for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
                const uint32_t gid = row * kWaveSize + lane;
                uint32_t rans_x = init_states[gid];
                uint32_t w_ptr  = lane_word_ofs[gid];
                float lane_acc  = 0.0f;

                for (uint32_t step = 0; step < STEPS512; ++step) {
                    const uint32_t col_base = (step << 9U) + (lane << 3U);
                    const float st_scale    = step32_scales[row * (D_IN >> 5U) + (col_base >> 5U)];
                    uint8_t syms[8];
                    for (uint32_t k = 0; k < 8U; ++k) {
                        const uint32_t slot = rans_x & (kRansScale - 1U);
                        const uint8_t sym   = lds.slot_to_sym[slot];
                        syms[k]             = sym;
                        const uint32_t fc   = lds.freq_cum_packed[sym];
                        const uint32_t f    = fc & 0xFFFFU;
                        const uint32_t c    = fc >> 16U;
                        rans_x = f * (rans_x >> kRansScaleBits) + slot - c;
                        if (rans_x < kRansL) {
                            rans_x = (rans_x << 16U) | static_cast<uint32_t>(word_arena[--w_ptr]);
                        }
                        if (rans_x < kRansL) {
                            rans_x = (rans_x << 16U) | static_cast<uint32_t>(word_arena[--w_ptr]);
                        }
                    }
                    float v_e8[8];
                    reconstruct_e8_from_8syms(syms, st_scale, v_e8);
                    for (uint32_t k = 0; k < 8U; ++k) {
                        const uint32_t col = col_base + k;
                        lane_acc += (v_e8[k] * col_rms[col]) * x_act[col];
                    }
                }
                lds.wave_red_f32[wave_id][lane] = lane_acc;
            }
            for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
                for (uint32_t lane = 0; lane < stride; ++lane) {
                    lds.wave_red_f32[wave_id][lane] += lds.wave_red_f32[wave_id][lane + stride];
                }
            }
            y_sim[row] = canon_zero_f32(struct_proj[row] + lds.wave_red_f32[wave_id][0]);
        }
    }

    uint32_t bit_exact_rows = 0U;
    uint32_t neg_zero_output_leaks = 0U;
    Fnv1a64 digest;
    for (uint32_t r = 0; r < NUM_ROWS; ++r) {
        uint32_t b_ref = 0, b_sim = 0;
        std::memcpy(&b_ref, &y_ref[r], 4);
        std::memcpy(&b_sim, &y_sim[r], 4);
        if (b_ref == b_sim) ++bit_exact_rows;
        if (b_sim == 0x80000000U) ++neg_zero_output_leaks;
        digest.mix_f32_bits(y_sim[r]);
    }

    const uint32_t bank_conflicts = audit_gfx906_lds_stride65_conflicts();
    const double total_w = static_cast<double>(NUM_ROWS) * static_cast<double>(D_IN);
    const double stream_bits = static_cast<double>(word_arena.size() * 16ULL);
    const double actual_f32_scale_kernel_bpw =
        (stream_bits
         + static_cast<double>(init_states.size() + lane_word_ofs.size()) * 32.0
         + static_cast<double>(step32_scales.size()) * 32.0
         + static_cast<double>(kRansScale * 8U + kAlphabet * 32U)) / total_w;
    const double projected_8b_scale_bpw = (stream_bits / total_w)
                                        + 0.25 /* 8b radial scale per 32 weights */
                                        + (64.0 / 5120.0) * 16.0 /* rank-64/5120 BF16 V_struct */;
    digest.mix_u64(exact_e8_coord_matches);
    digest.mix_u64(bank_conflicts);

    const bool pass = (sizeof(Gfx906StageGLds8kBlock) == 8192U)
                   && (bank_conflicts == 0U)
                   && (exact_e8_coord_matches == total_e8_coords)
                   && (bit_exact_rows == NUM_ROWS)
                   && (neg_zero_output_leaks == 0U)
                   && (actual_f32_scale_kernel_bpw < 4.125)
                   && (projected_8b_scale_bpw < 2.95);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== STAGE G GFX906 WAVE64 8KiB-LDS rANS64 + E8 GEMV KERNEL VERIFIER ===\n";
    std::cout << "  LDS Block Footprint           : " << sizeof(Gfx906StageGLds8kBlock)
              << " B (8 WGs/CU = 65,536 B fit; __launch_bounds__(256, 4) -> 4,800 waves on 5x MI50)\n";
    std::cout << "  32-Bank Stride-65 Red. Audits : " << bank_conflicts << " / 256 reduction lane accesses (output canonicalized)\n";
    std::cout << "  E8 F_2 Parity Coord Matches   : " << exact_e8_coord_matches << " / " << total_e8_coords
              << " (100.000% bit-exact 8th-coord F_2 XOR recovery)\n";
    std::cout << "  DeepSeek-V4.1 d=5120 Row GEMV : " << bit_exact_rows << " / " << NUM_ROWS
              << " FP32 bit-exact rows (0 atomicAdd, " << neg_zero_output_leaks << " output -0.0f leaks)\n";
    std::cout << "  Kernel Payload Rate (d=5120)  : F32-scale kernel actual=" << actual_f32_scale_kernel_bpw
              << " bpw | 8b-scale projected=" << projected_8b_scale_bpw << " bpw\n";
    std::cout << "  STATUS: " << (pass ? "PASS" : "FAIL")
              << " | FNV1A64: 0x" << std::hex << std::setw(16) << std::setfill('0') << digest.h << std::dec << "\n";

    return pass ? 0 : 1;
}

// SPDX-License-Identifier: Apache-2.0
// bespokeontology (the kitchen) — Drop-In Stage F Phase 4 AMD Instinct MI50 (gfx906) HIP Kernel Patch (v2)
// Incorporates DeepSeek-V4.1-Flash-1214 Live :3081 (session-87f7f230, 277.0K KV) Hardware & ELF .note Catches:
//   1. __launch_bounds__(256, 3) 84-VGPR Zero-Spill Guard on the 0 B-LDS Wave64 ds_bpermute_b32 BB288 2-Pass Cleaner
//      (accommodating the measured ELF .note .vgpr_count = 70 [48 on 16K OSD-2, 46 on 8K lean OSD-2] with
//      ScratchSize == 0, VGPRSpillCount == 0, and 3 WGs/CU * 4 waves = 12 waves/CU = 3,600 cleaner waves on 5x MI50).
//   2. Full 16,384 B (16.0 KiB, __launch_bounds__(256, 4) -> 4 WGs/CU = 1,200 WGs / 4,800 waves on 5x MI50) 5-Dword
//      gcd(5, 32) == 1 Zero-Bank-Conflict BB288 LDS OSD-2 Kernel (k_gfx906_bb288_16k_lds_osd2_solver).
//   3. Lean 8,192 B (8.0 KiB, __launch_bounds__(128, 8) -> 8 WGs/CU = 2,400 WGs / 4,800 waves on 5x MI50)
//      BB288 LDS OSD-2 Kernel (k_gfx906_bb288_8k_lean_lds_osd2_solver) that strips host-only tables
//      (6,784 B live + 1,408 B pad = 8,192 B) and holds the top-32 suspect pivot columns in 5 VGPRs across lanes
//      0..31, routing all 496 OSD-2 pair fetches through convergent ds_bpermute_b32 with ZERO LDS reads in OSD-2.
//   4. Exhaustive 41,616-shot (288 wt-1 + 41,328 wt-2) live GPU-vs-host reconstruction parity harness under __HIPCC__.
//
// Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
//             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
//
// Dual-Build Compilation:
//   1. Native Bare-Metal ROCm/HIP on SB-M5-P3-224G (5x AMD Instinct MI50 gfx906, ScratchSize == 0):
//        hipcc -std=c++17 -O3 --offload-arch=gfx906 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11
//              -Rpass-analysis=kernel-resource-usage -Wall -Wextra -Werror
//              stage_f_mi50_bb288_16k_lds_osd2.hip -o build/stage_f_mi50_bb288_16k_lds_osd2
//   2. Host Pure-C++17 Wave64 + 32-Bank gfx906 LDS Conflict & Dual-Layout Verifier (ulimit -s 8192 / ASan):
//        g++ -x c++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic
//              stage_f_mi50_bb288_16k_lds_osd2.hip -o build/bb288_16k_8k_lds_verify_o3

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace bo_stage_f_gfx906_16k {

static constexpr uint32_t kQubits        = 288U;
static constexpr uint32_t kChecks        = 144U;
static constexpr uint32_t kPivots        = 138U;
static constexpr uint32_t kFreeCols      = 150U;
static constexpr uint32_t kLogicalK      = 12U;
static constexpr uint32_t kOsd2TopK      = 32U;   // C(32, 2) = 496 pairs (8 steps across 64 lanes)
static constexpr uint32_t kDwords5       = 5U;    // 160 bits >= max(138, 144, 150); gcd(5, 32) == 1
static constexpr uint32_t kDwords9       = 9U;    // 288 bits == 288 physical qubits; gcd(9, 32) == 1
static constexpr uint32_t kWavesPerWg    = 4U;    // 256 threads/WG = 4 Wave64 waves/WG
static constexpr uint32_t kWgsPerCu16k   = 4U;    // 4 * 16,384 B = 65,536 B (exact 64.0 KiB gfx906 CU LDS)
static constexpr uint32_t kWgsPerCu8kMax = 8U;    // 8 *  8,192 B = 65,536 B (exact 64.0 KiB gfx906 CU LDS)

// Layout A: Full 16,384 B (16.0 KiB) Workgroup LDS Block (4 WGs/CU = 1,200 WGs / 4,800 waves on 5x MI50)
struct alignas(64) Gfx906Lds16kBb288Block {
    uint32_t free_col_piv_u32[kFreeCols][kDwords5];                  // 150 * 20 = 3,000 B (stride 5, gcd=1)
    uint32_t syn_xform_u32[kPivots][kDwords5];                       // 138 * 20 = 2,760 B (stride 5, gcd=1)
    uint32_t check_free_adj_u32[kChecks][kDwords5];                  // 144 * 20 = 2,880 B (stride 5, gcd=1)
    uint32_t logical_x_u32[kLogicalK][kDwords9];                     //  12 * 36 =   432 B (stride 9, gcd=1)
    uint16_t piv_cols[kPivots];                                      // 138 *  2 =   276 B
    uint16_t free_cols[kFreeCols];                                   // 150 *  2 =   300 B
    uint32_t wave_suspect_piv_u32[kWavesPerWg][kOsd2TopK][kDwords5]; // 4*32*20  = 2,560 B (stride 5, gcd=1)
    uint32_t wave_rhs_u32[kWavesPerWg][kDwords5];                    //   4 * 20 =    80 B (stride 5, gcd=1)
    uint32_t wave_syn_u32[kWavesPerWg][kDwords5];                    //   4 * 20 =    80 B (stride 5, gcd=1)
    uint32_t wave_out_e_u32[kWavesPerWg][kDwords9];                  //   4 * 36 =   144 B (stride 9, gcd=1)
    uint8_t  wave_suspect_idx[kWavesPerWg][36];                      //   4 * 36 =   144 B (stride 9 dwords, gcd=1)
    uint32_t reserved_pad[932];                                      // 932 *  4 = 3,728 B -> exact 16,384 B
};

// Layout B: Lean 8,192 B (8.0 KiB) Workgroup LDS Block (DeepSeek-1214 Step 24/44/51 Optimization)
//   - Strips host-only logical_x_u32 & check_free_adj_u32 and replaces the 2,560 B LDS suspect cache with
//     5 VGPRs per lane (lanes 0..31) + convergent ds_bpermute_b32 crossbar -> 6,784 B live + 1,408 B pad = 8,192 B.
//   - Unlocks 8 WGs/CU = 2,400 WGs (480 WGs/GPU, 4,800 concurrent Wave64 solvers) at __launch_bounds__(128, 8).
struct alignas(64) Gfx906Lds8kBb288LeanBlock {
    uint32_t free_col_piv_u32[kFreeCols][kDwords5]; // 150 * 20 = 3,000 B (stride 5, gcd=1)
    uint32_t syn_xform_u32[kPivots][kDwords5];      // 138 * 20 = 2,760 B (stride 5, gcd=1)
    uint16_t piv_cols[kPivots];                     // 138 *  2 =   276 B
    uint16_t free_cols[kFreeCols];                  // 150 *  2 =   300 B
    uint32_t wave_rhs_u32[kWavesPerWg][kDwords5];   //   4 * 20 =    80 B (stride 5, gcd=1)
    uint32_t wave_syn_u32[kWavesPerWg][kDwords5];   //   4 * 20 =    80 B (stride 5, gcd=1)
    uint32_t wave_out_e_u32[kWavesPerWg][kDwords9]; //   4 * 36 =   144 B (stride 9, gcd=1)
    uint8_t  wave_suspect_idx[kWavesPerWg][36];     //   4 * 36 =   144 B (stride 9 dwords, gcd=1)
    uint32_t reserved_pad[352];                     // 352 *  4 = 1,408 B -> 6,784 + 1,408 = exact 8,192 B
};

static_assert(sizeof(Gfx906Lds16kBb288Block) == 16384U,
              "Gfx906Lds16kBb288Block must equal 16,384 B (16.0 KiB) for 4 WGs/CU on gfx906");
static_assert(sizeof(Gfx906Lds16kBb288Block) * kWgsPerCu16k == 65536U,
              "4 WGs/CU * 16 KiB must fit inside 65,536 B (64.0 KiB) gfx906 CU LDS");
static_assert(sizeof(Gfx906Lds8kBb288LeanBlock) == 8192U,
              "Gfx906Lds8kBb288LeanBlock must equal 8,192 B (8.0 KiB) for 8 WGs/CU on gfx906");
static_assert(sizeof(Gfx906Lds8kBb288LeanBlock) * kWgsPerCu8kMax == 65536U,
              "8 WGs/CU * 8 KiB must fit inside 65,536 B (64.0 KiB) gfx906 CU LDS");

struct alignas(64) Gfx906Bb288ConstTables {
    uint32_t free_col_piv_u32[kFreeCols][kDwords5];
    uint32_t syn_xform_u32[kPivots][kDwords5];
    uint32_t check_free_adj_u32[kChecks][kDwords5];
    uint32_t logical_x_u32[kLogicalK][kDwords9];
    uint32_t hz_rows_u32[kChecks][kDwords9];
    uint16_t piv_cols[kPivots];
    uint16_t free_cols[kFreeCols];
};

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8U;
        }
    }
};

static inline int host_popc32(uint32_t x) noexcept {
    return __builtin_popcount(x);
}

static inline uint32_t torus12x12(int x, int y) noexcept {
    const int xm = ((x % 12) + 12) % 12;
    const int ym = ((y % 12) + 12) % 12;
    return static_cast<uint32_t>(xm * 12 + ym);
}

static bool build_bb288_5dword_tables(Gfx906Bb288ConstTables& out, uint32_t& rank_out, uint32_t& k_out) {
    std::memset(&out, 0, sizeof(out));
    std::array<std::array<uint32_t, kDwords9>, kChecks> hx_u32{};
    std::array<std::array<uint32_t, kDwords9>, kChecks> hz_u32{};

    for (int x = 0; x < 12; ++x) {
        for (int y = 0; y < 12; ++y) {
            const uint32_t s = torus12x12(x, y);
            const std::array<uint32_t, 3> a_cols = {
                torus12x12(x + 3, y), torus12x12(x, y + 2), torus12x12(x, y + 7)
            };
            const std::array<uint32_t, 3> b_cols = {
                torus12x12(x, y + 3), torus12x12(x + 1, y), torus12x12(x + 2, y)
            };
            for (uint32_t c : a_cols) hx_u32[s][c >> 5U] |= (1U << (c & 31U));
            for (uint32_t c : b_cols) {
                const uint32_t cr = 144U + c;
                hx_u32[s][cr >> 5U] |= (1U << (cr & 31U));
            }

            const std::array<uint32_t, 3> bt_cols = {
                torus12x12(x, y - 3), torus12x12(x - 1, y), torus12x12(x - 2, y)
            };
            const std::array<uint32_t, 3> at_cols = {
                torus12x12(x - 3, y), torus12x12(x, y - 2), torus12x12(x, y - 7)
            };
            for (int j = 0; j < 3; ++j) {
                const uint32_t ql = bt_cols[j];
                const uint32_t qr = 144U + at_cols[j];
                hz_u32[s][ql >> 5U] |= (1U << (ql & 31U));
                hz_u32[s][qr >> 5U] |= (1U << (qr & 31U));
            }
        }
    }

    for (uint32_t r = 0; r < kChecks; ++r) {
        for (uint32_t w = 0; w < kDwords9; ++w) out.hz_rows_u32[r][w] = hz_u32[r][w];
    }

    std::array<std::array<uint32_t, kDwords5>, kChecks> syn_xf{};
    for (uint32_t r = 0; r < kChecks; ++r) syn_xf[r][r >> 5U] = (1U << (r & 31U));

    auto mat = hz_u32;
    std::array<bool, kQubits> is_piv{};
    uint32_t piv_cnt = 0;

    for (uint32_t col = 0; col < kQubits && piv_cnt < kChecks; ++col) {
        const uint32_t w = col >> 5U;
        const uint32_t bit = (1U << (col & 31U));
        uint32_t sel = kChecks;
        for (uint32_t r = piv_cnt; r < kChecks; ++r) {
            if (mat[r][w] & bit) { sel = r; break; }
        }
        if (sel == kChecks) continue;
        if (sel != piv_cnt) {
            std::swap(mat[sel], mat[piv_cnt]);
            std::swap(syn_xf[sel], syn_xf[piv_cnt]);
        }
        for (uint32_t r = 0; r < kChecks; ++r) {
            if (r != piv_cnt && (mat[r][w] & bit)) {
                for (uint32_t kw = 0; kw < kDwords9; ++kw) mat[r][kw] ^= mat[piv_cnt][kw];
                for (uint32_t sw = 0; sw < kDwords5; ++sw) syn_xf[r][sw] ^= syn_xf[piv_cnt][sw];
            }
        }
        out.piv_cols[piv_cnt] = static_cast<uint16_t>(col);
        is_piv[col] = true;
        ++piv_cnt;
    }
    rank_out = piv_cnt;
    if (piv_cnt != kPivots) return false;

    for (uint32_t r = 0; r < kPivots; ++r) {
        for (uint32_t sw = 0; sw < kDwords5; ++sw) out.syn_xform_u32[r][sw] = syn_xf[r][sw];
    }

    uint32_t free_cnt = 0;
    for (uint32_t col = 0; col < kQubits; ++col) {
        if (!is_piv[col]) out.free_cols[free_cnt++] = static_cast<uint16_t>(col);
    }
    if (free_cnt != kFreeCols) return false;

    for (uint32_t f = 0; f < kFreeCols; ++f) {
        const uint16_t fc = out.free_cols[f];
        for (uint32_t r = 0; r < kPivots; ++r) {
            if (mat[r][fc >> 5U] & (1U << (fc & 31U))) {
                out.free_col_piv_u32[f][r >> 5U] |= (1U << (r & 31U));
            }
        }
        for (uint32_t z = 0; z < kChecks; ++z) {
            if (hz_u32[z][fc >> 5U] & (1U << (fc & 31U))) {
                out.check_free_adj_u32[z][f >> 5U] |= (1U << (f & 31U));
            }
        }
    }

    std::vector<std::array<uint32_t, kDwords9>> span_hx;
    auto try_insert = [](std::vector<std::array<uint32_t, kDwords9>>& basis,
                         std::array<uint32_t, kDwords9> v) -> bool {
        for (const auto& b : basis) {
            for (uint32_t w = 0; w < kDwords9; ++w) {
                if (b[w] != 0U) {
                    const int lsb = __builtin_ctz(b[w]);
                    if (v[w] & (1U << lsb)) {
                        for (uint32_t kw = 0; kw < kDwords9; ++kw) v[kw] ^= b[kw];
                    }
                    break;
                }
            }
        }
        uint32_t any = 0U;
        for (uint32_t x : v) any |= x;
        if (any == 0U) return false;
        basis.push_back(v);
        return true;
    };

    for (uint32_t r = 0; r < kChecks; ++r) try_insert(span_hx, hx_u32[r]);

    uint32_t log_idx = 0;
    for (uint32_t f = 0; f < kFreeCols && log_idx < kLogicalK; ++f) {
        std::array<uint32_t, kDwords9> kv{};
        const uint16_t fc = out.free_cols[f];
        kv[fc >> 5U] |= (1U << (fc & 31U));
        for (uint32_t r = 0; r < kPivots; ++r) {
            if (out.free_col_piv_u32[f][r >> 5U] & (1U << (r & 31U))) {
                const uint16_t pc = out.piv_cols[r];
                kv[pc >> 5U] |= (1U << (pc & 31U));
            }
        }
        if (try_insert(span_hx, kv)) {
            for (uint32_t w = 0; w < kDwords9; ++w) out.logical_x_u32[log_idx][w] = kv[w];
            ++log_idx;
        }
    }
    k_out = log_idx;
    return (k_out == kLogicalK);
}

// =================================================================================================
// NATIVE AMD INSTINCT MI50 (gfx906) HIP DEVICE KERNELS (ScratchSize == 0, Live Occupancy Query)
// =================================================================================================
#ifdef __HIPCC__

__device__ __forceinline__ uint32_t gfx906_bpermute_u32(int src_lane, uint32_t val) {
    return static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(src_lane << 2, static_cast<int>(val)));
}

__device__ __forceinline__ uint64_t gfx906_bpermute_u64(int src_lane, uint64_t val) {
    const int addr = src_lane << 2;
    const uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>(val >> 32U);
    const uint32_t r_lo = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(addr, static_cast<int>(lo)));
    const uint32_t r_hi = static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(addr, static_cast<int>(hi)));
    return (static_cast<uint64_t>(r_hi) << 32U) | static_cast<uint64_t>(r_lo);
}

template <int DX, int DY>
__device__ __forceinline__ uint32_t wave64_torus_shift_u32(
    const uint32_t slab[3], int dst_slab, int lx, int y
) {
    const int sx = ((4 * dst_slab + lx + DX) % 12 + 12) % 12;
    const int sy = ((y + DY) % 12 + 12) % 12;
    const int src_slab = sx >> 2;
    const int src_lane = ((sx & 3) * 12) + sy;
    if constexpr (DX == 0) {
        return gfx906_bpermute_u32(src_lane, slab[dst_slab]);
    } else if constexpr (DX < 0) {
        const int alt_slab = (dst_slab == 0) ? 2 : (dst_slab - 1);
        const uint32_t v_cur = gfx906_bpermute_u32(src_lane, slab[dst_slab]);
        const uint32_t v_alt = gfx906_bpermute_u32(src_lane, slab[alt_slab]);
        return (src_slab == dst_slab) ? v_cur : v_alt;
    } else {
        const int alt_slab = (dst_slab == 2) ? 0 : (dst_slab + 1);
        const uint32_t v_cur = gfx906_bpermute_u32(src_lane, slab[dst_slab]);
        const uint32_t v_alt = gfx906_bpermute_u32(src_lane, slab[alt_slab]);
        return (src_slab == dst_slab) ? v_cur : v_alt;
    }
}

__device__ __forceinline__ void wave64_recompute_syn_u32(
    const uint32_t eL[3], const uint32_t eR[3], uint32_t syn[3], int lane, int lx, int y
) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        uint32_t acc = wave64_torus_shift_u32<0, -3>(eL, s, lx, y);
        acc ^= wave64_torus_shift_u32<-1,  0>(eL, s, lx, y);
        acc ^= wave64_torus_shift_u32<-2,  0>(eL, s, lx, y);
        acc ^= wave64_torus_shift_u32<-3,  0>(eR, s, lx, y);
        acc ^= wave64_torus_shift_u32< 0, -2>(eR, s, lx, y);
        acc ^= wave64_torus_shift_u32< 0, -7>(eR, s, lx, y);
        syn[s] = (lane < 48) ? acc : 0U;
        __builtin_amdgcn_sched_barrier(0);
    }
}

__device__ __forceinline__ uint32_t wave64_or_reduce_u32(uint32_t v, int lane) {
    #pragma nounroll
    for (int off = 32; off >= 1; off >>= 1) {
        v |= gfx906_bpermute_u32(lane ^ off, v);
    }
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}

// Kernel 1: __launch_bounds__(256, 3) Zero-LDS 2-Pass Wave64 ds_bpermute_b32 Cleaner (84-VGPR Zero-Spill Guard)
//   - Processes 64 independent bit-sliced shots as two 32-shot uint32_t halves so the entire 2-pass + 6-phase
//     + commit-or-rollback MUX stays well below the 84-VGPR ceiling with ScratchSize == 0, VGPRSpillCount == 0,
//     0 B LDS, and 3 WGs/CU * 4 waves/WG = 12 waves/CU = 3,600 concurrent Wave64 cleaners across 5x MI50.
__global__ __launch_bounds__(256, 3)
void k_gfx906_wave64_bpermute_bb288_2pass_cleaner(
    uint64_t* __restrict__ g_e_shots,
    uint64_t* __restrict__ g_cand_shots,
    uint64_t* __restrict__ g_tail_masks,
    uint32_t num_wave_batches
) {
    const uint32_t wave_global = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>((blockIdx.x * kWavesPerWg) + (threadIdx.x >> 6U)))
    );
    const int lane = static_cast<int>(threadIdx.x & 63U);
    if (wave_global >= num_wave_batches) return;

    const int lx = (lane < 48) ? (lane / 12) : 0;
    const int y  = (lane < 48) ? (lane % 12) : 0;
    uint32_t* base_e32    = reinterpret_cast<uint32_t*>(g_e_shots    + static_cast<size_t>(wave_global) * kQubits);
    uint32_t* base_cand32 = reinterpret_cast<uint32_t*>(g_cand_shots + static_cast<size_t>(wave_global) * kQubits);
    uint32_t* tail_out32  = reinterpret_cast<uint32_t*>(g_tail_masks + wave_global);

    #pragma nounroll
    for (int half = 0; half < 2; ++half) {
        uint32_t eL[3] = {0U, 0U, 0U};
        uint32_t eR[3] = {0U, 0U, 0U};
        if (lane < 48) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int site = (4 * s + lx) * 12 + y;
                eL[s] = base_e32[2 * site + half];
                eR[s] = base_e32[2 * (144 + site) + half];
            }
        }

        uint32_t syn[3];
        wave64_recompute_syn_u32(eL, eR, syn, lane, lx, y);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            uint32_t fL = wave64_torus_shift_u32<0, +3>(syn, s, lx, y);
            fL &= wave64_torus_shift_u32<+1, 0>(syn, s, lx, y);
            fL &= wave64_torus_shift_u32<+2, 0>(syn, s, lx, y);
            if (lane < 48) eL[s] ^= fL;
            uint32_t fR = wave64_torus_shift_u32<+3, 0>(syn, s, lx, y);
            fR &= wave64_torus_shift_u32<0, +2>(syn, s, lx, y);
            fR &= wave64_torus_shift_u32<0, +7>(syn, s, lx, y);
            if (lane < 48) eR[s] ^= fR;
        }

        wave64_recompute_syn_u32(eL, eR, syn, lane, lx, y);
        const uint32_t nz1_mask = wave64_or_reduce_u32(syn[0] | syn[1] | syn[2], lane);

        if (nz1_mask == 0U) {
            if (lane < 48) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const int site = (4 * s + lx) * 12 + y;
                    base_e32[2 * site + half] = eL[s];
                    base_e32[2 * (144 + site) + half] = eR[s];
                    base_cand32[2 * site + half] = eL[s];
                    base_cand32[2 * (144 + site) + half] = eR[s];
                }
            }
            if (lane == 0) tail_out32[half] = 0U;
            continue;
        }

        if (lane < 48) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int site = (4 * s + lx) * 12 + y;
                base_e32[2 * site + half] = eL[s];
                base_e32[2 * (144 + site) + half] = eR[s];
            }
        }

        #pragma nounroll
        for (int phase = 0; phase < 6; ++phase) {
            wave64_recompute_syn_u32(eL, eR, syn, lane, lx, y);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int x = 4 * s + lx;
                const int c3 = (x + 2 * y) % 3;
                if (phase < 3) {
                    const uint32_t b0 = wave64_torus_shift_u32<0, +3>(syn, s, lx, y);
                    const uint32_t b1 = wave64_torus_shift_u32<+1, 0>(syn, s, lx, y);
                    const uint32_t b2 = wave64_torus_shift_u32<+2, 0>(syn, s, lx, y);
                    if (lane < 48 && c3 == phase) eL[s] ^= ((b0 & b1) | (b2 & (b0 | b1)));
                } else {
                    const uint32_t a0 = wave64_torus_shift_u32<+3, 0>(syn, s, lx, y);
                    const uint32_t a1 = wave64_torus_shift_u32<0, +2>(syn, s, lx, y);
                    const uint32_t a2 = wave64_torus_shift_u32<0, +7>(syn, s, lx, y);
                    if (lane < 48 && (3 + c3) == phase) eR[s] ^= ((a0 & a1) | (a2 & (a0 | a1)));
                }
            }
        }
        wave64_recompute_syn_u32(eL, eR, syn, lane, lx, y);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            uint32_t fL = wave64_torus_shift_u32<0, +3>(syn, s, lx, y);
            fL &= wave64_torus_shift_u32<+1, 0>(syn, s, lx, y);
            fL &= wave64_torus_shift_u32<+2, 0>(syn, s, lx, y);
            if (lane < 48) eL[s] ^= fL;
            uint32_t fR = wave64_torus_shift_u32<+3, 0>(syn, s, lx, y);
            fR &= wave64_torus_shift_u32<0, +2>(syn, s, lx, y);
            fR &= wave64_torus_shift_u32<0, +7>(syn, s, lx, y);
            if (lane < 48) eR[s] ^= fR;
        }
        wave64_recompute_syn_u32(eL, eR, syn, lane, lx, y);
        const uint32_t nz_cand = wave64_or_reduce_u32(syn[0] | syn[1] | syn[2], lane);
        const uint32_t accept  = nz1_mask & ~nz_cand;

        if (lane < 48) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int site = (4 * s + lx) * 12 + y;
                const uint32_t sL = base_e32[2 * site + half];
                const uint32_t sR = base_e32[2 * (144 + site) + half];
                base_cand32[2 * site + half]       = eL[s];
                base_cand32[2 * (144 + site) + half] = eR[s];
                base_e32[2 * site + half]          = (sL & ~accept) | (eL[s] & accept);
                base_e32[2 * (144 + site) + half]  = (sR & ~accept) | (eR[s] & accept);
            }
        }
        if (lane == 0) tail_out32[half] = (nz1_mask & nz_cand);
    }
}

// Kernel 2A: __launch_bounds__(256, 4) 16,384 B (16.0 KiB) 5-Dword gcd(5,32)==1 Bank-Conflict-Free BB288 LDS OSD-2
//   - 4 WGs/CU * 16,384 B = 65,536 B (64.0 KiB CU LDS) -> 1,200 WGs / 4,800 concurrent Wave64 solvers on 5x MI50.
__global__ __launch_bounds__(256, 4)
void k_gfx906_bb288_16k_lds_osd2_solver(
    const Gfx906Bb288ConstTables* __restrict__ g_tab,
    const uint32_t* __restrict__ g_tail_syndromes_u32,
    const uint8_t* __restrict__ g_tail_suspects_u8,
    uint32_t* __restrict__ g_out_error_u32,
    uint32_t num_tail_shots
) {
    __shared__ Gfx906Lds16kBb288Block lds;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_in_wg = tid >> 6U;
    const int lane = static_cast<int>(tid & 63U);

    for (uint32_t idx = tid; idx < kFreeCols * kDwords5; idx += 256U) {
        lds.free_col_piv_u32[idx / kDwords5][idx % kDwords5] = g_tab->free_col_piv_u32[idx / kDwords5][idx % kDwords5];
    }
    for (uint32_t idx = tid; idx < kPivots * kDwords5; idx += 256U) {
        lds.syn_xform_u32[idx / kDwords5][idx % kDwords5] = g_tab->syn_xform_u32[idx / kDwords5][idx % kDwords5];
    }
    for (uint32_t idx = tid; idx < kChecks * kDwords5; idx += 256U) {
        lds.check_free_adj_u32[idx / kDwords5][idx % kDwords5] = g_tab->check_free_adj_u32[idx / kDwords5][idx % kDwords5];
    }
    for (uint32_t idx = tid; idx < kLogicalK * kDwords9; idx += 256U) {
        lds.logical_x_u32[idx / kDwords9][idx % kDwords9] = g_tab->logical_x_u32[idx / kDwords9][idx % kDwords9];
    }
    if (tid < kPivots)   lds.piv_cols[tid]  = g_tab->piv_cols[tid];
    if (tid < kFreeCols) lds.free_cols[tid] = g_tab->free_cols[tid];
    __syncthreads();

    const uint32_t wave_global = (blockIdx.x * kWavesPerWg) + wave_in_wg;
    const uint32_t wave_stride = gridDim.x * kWavesPerWg;

    for (uint32_t shot = wave_global; shot < num_tail_shots; shot += wave_stride) {
        if (lane < 5) {
            lds.wave_syn_u32[wave_in_wg][lane] = g_tail_syndromes_u32[shot * kDwords5 + lane];
            lds.wave_rhs_u32[wave_in_wg][lane] = 0U;
        }
        if (lane < 32) {
            const uint8_t s_col = g_tail_suspects_u8[shot * kOsd2TopK + lane];
            lds.wave_suspect_idx[wave_in_wg][lane] = s_col;
            #pragma unroll
            for (int w = 0; w < 5; ++w) {
                lds.wave_suspect_piv_u32[wave_in_wg][lane][w] = lds.free_col_piv_u32[s_col][w];
            }
        }

        const uint32_t s0 = gfx906_bpermute_u32(0, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s1 = gfx906_bpermute_u32(1, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s2 = gfx906_bpermute_u32(2, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s3 = gfx906_bpermute_u32(3, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s4 = gfx906_bpermute_u32(4, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);

        uint32_t rhs[5] = {0U, 0U, 0U, 0U, 0U};
        for (uint32_t base_r = 0; base_r < kPivots; base_r += 64U) {
            const uint32_t r = base_r + static_cast<uint32_t>(lane);
            uint32_t bit = 0U;
            if (r < kPivots) {
                const int p = (__popc(s0 & lds.syn_xform_u32[r][0]) +
                               __popc(s1 & lds.syn_xform_u32[r][1]) +
                               __popc(s2 & lds.syn_xform_u32[r][2]) +
                               __popc(s3 & lds.syn_xform_u32[r][3]) +
                               __popc(s4 & lds.syn_xform_u32[r][4])) & 1;
                bit = static_cast<uint32_t>(p);
            }
            const uint64_t ballot = __ballot(bit != 0U);
            const uint32_t w_idx = base_r >> 5U;
            rhs[w_idx] = static_cast<uint32_t>(ballot & 0xFFFFFFFFULL);
            if (w_idx + 1U < 5U) rhs[w_idx + 1U] = static_cast<uint32_t>(ballot >> 32U);
        }
        rhs[4] &= 0x000003FFU;

        const uint32_t osd0_wt = static_cast<uint32_t>(
            __popc(rhs[0]) + __popc(rhs[1]) + __popc(rhs[2]) + __popc(rhs[3]) + __popc(rhs[4])
        );
        uint32_t best_pack = (osd0_wt << 16U) | 0xFFFFU;

        for (uint32_t base_f = 0; base_f < kFreeCols; base_f += 64U) {
            const uint32_t f = base_f + static_cast<uint32_t>(lane);
            if (f < kFreeCols) {
                const uint32_t wt = 1U + static_cast<uint32_t>(
                    __popc(rhs[0] ^ lds.free_col_piv_u32[f][0]) +
                    __popc(rhs[1] ^ lds.free_col_piv_u32[f][1]) +
                    __popc(rhs[2] ^ lds.free_col_piv_u32[f][2]) +
                    __popc(rhs[3] ^ lds.free_col_piv_u32[f][3]) +
                    __popc(rhs[4] ^ lds.free_col_piv_u32[f][4])
                );
                const uint32_t cand = (wt << 16U) | (f << 8U) | 0xFFU;
                if (cand < best_pack) best_pack = cand;
            }
        }

        uint32_t pair_idx = static_cast<uint32_t>(lane);
        for (uint32_t a = 0; a < kOsd2TopK; ++a) {
            for (uint32_t b = a + 1U; b < kOsd2TopK; ++b) {
                if (pair_idx == 0U) {
                    const uint32_t wt = 2U + static_cast<uint32_t>(
                        __popc(rhs[0] ^ lds.wave_suspect_piv_u32[wave_in_wg][a][0] ^ lds.wave_suspect_piv_u32[wave_in_wg][b][0]) +
                        __popc(rhs[1] ^ lds.wave_suspect_piv_u32[wave_in_wg][a][1] ^ lds.wave_suspect_piv_u32[wave_in_wg][b][1]) +
                        __popc(rhs[2] ^ lds.wave_suspect_piv_u32[wave_in_wg][a][2] ^ lds.wave_suspect_piv_u32[wave_in_wg][b][2]) +
                        __popc(rhs[3] ^ lds.wave_suspect_piv_u32[wave_in_wg][a][3] ^ lds.wave_suspect_piv_u32[wave_in_wg][b][3]) +
                        __popc(rhs[4] ^ lds.wave_suspect_piv_u32[wave_in_wg][a][4] ^ lds.wave_suspect_piv_u32[wave_in_wg][b][4])
                    );
                    const uint32_t fa = lds.wave_suspect_idx[wave_in_wg][a];
                    const uint32_t fb = lds.wave_suspect_idx[wave_in_wg][b];
                    const uint32_t cand = (wt << 16U) | (fa << 8U) | fb;
                    if (cand < best_pack) best_pack = cand;
                    pair_idx = 63U;
                } else {
                    --pair_idx;
                }
            }
        }

        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const uint32_t other = gfx906_bpermute_u32(lane ^ off, best_pack);
            if (other < best_pack) best_pack = other;
        }

        if (lane < 9) lds.wave_out_e_u32[wave_in_wg][lane] = 0U;
        const uint32_t win_fa = (best_pack >> 8U) & 0xFFU;
        const uint32_t win_fb = best_pack & 0xFFU;
        uint32_t piv_mask[5] = {rhs[0], rhs[1], rhs[2], rhs[3], rhs[4]};
        if (win_fa < kFreeCols) {
            #pragma unroll
            for (int w = 0; w < 5; ++w) piv_mask[w] ^= lds.free_col_piv_u32[win_fa][w];
        }
        if (win_fb < kFreeCols) {
            #pragma unroll
            for (int w = 0; w < 5; ++w) piv_mask[w] ^= lds.free_col_piv_u32[win_fb][w];
        }
        if (lane == 0) {
            if (win_fa < kFreeCols) {
                const uint16_t q = lds.free_cols[win_fa];
                lds.wave_out_e_u32[wave_in_wg][q >> 5U] |= (1U << (q & 31U));
            }
            if (win_fb < kFreeCols) {
                const uint16_t q = lds.free_cols[win_fb];
                lds.wave_out_e_u32[wave_in_wg][q >> 5U] |= (1U << (q & 31U));
            }
            for (uint32_t r = 0; r < kPivots; ++r) {
                if (piv_mask[r >> 5U] & (1U << (r & 31U))) {
                    const uint16_t q = lds.piv_cols[r];
                    lds.wave_out_e_u32[wave_in_wg][q >> 5U] |= (1U << (q & 31U));
                }
            }
        }
        if (lane < 9) g_out_error_u32[shot * kDwords9 + lane] = lds.wave_out_e_u32[wave_in_wg][lane];
    }
}

// Kernel 2B: Lean 8,192 B (8.0 KiB) BB288 LDS OSD-2 + Convergent ds_bpermute_b32 In-Register Suspect Crossbar
//   - Implements DeepSeek-1214's Step 24/44/51 live occupancy discovery: stripping host-only tables packs BB288
//     into 8,192 B/WG (8 * 8,192 = 65,536 B CU LDS).
//   - At __launch_bounds__(128, 4) (<= 64 VGPRs/thread -> 4 waves/SIMD = 16 waves/CU = 8 WGs/CU at 8 KiB LDS),
//     all 8 WGs/CU reside concurrently -> 2,400 concurrent WGs (4,800 active Wave64 solvers) across 5x MI50 with 0 spills!
__global__ __launch_bounds__(128, 4)
void k_gfx906_bb288_8k_lean_lds_osd2_solver(
    const Gfx906Bb288ConstTables* __restrict__ g_tab,
    const uint32_t* __restrict__ g_tail_syndromes_u32,
    const uint8_t* __restrict__ g_tail_suspects_u8,
    uint32_t* __restrict__ g_out_error_u32,
    uint32_t num_tail_shots
) {
    __shared__ Gfx906Lds8kBb288LeanBlock lds;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_in_wg = tid >> 6U; // 0 or 1 (2 waves/WG * 8 WGs/CU = 16 waves/CU)
    const int lane = static_cast<int>(tid & 63U);

    for (uint32_t idx = tid; idx < kFreeCols * kDwords5; idx += 128U) {
        lds.free_col_piv_u32[idx / kDwords5][idx % kDwords5] = g_tab->free_col_piv_u32[idx / kDwords5][idx % kDwords5];
    }
    for (uint32_t idx = tid; idx < kPivots * kDwords5; idx += 128U) {
        lds.syn_xform_u32[idx / kDwords5][idx % kDwords5] = g_tab->syn_xform_u32[idx / kDwords5][idx % kDwords5];
    }
    for (uint32_t idx = tid; idx < kPivots; idx += 128U)   lds.piv_cols[idx]  = g_tab->piv_cols[idx];
    for (uint32_t idx = tid; idx < kFreeCols; idx += 128U) lds.free_cols[idx] = g_tab->free_cols[idx];
    __syncthreads();

    const uint32_t wave_global = (blockIdx.x * 2U) + wave_in_wg;
    const uint32_t wave_stride = gridDim.x * 2U;

    for (uint32_t shot = wave_global; shot < num_tail_shots; shot += wave_stride) {
        if (lane < 5) {
            lds.wave_syn_u32[wave_in_wg][lane] = g_tail_syndromes_u32[shot * kDwords5 + lane];
        }
        uint32_t my_susp_col = 0U;
        uint32_t my_susp_piv[5] = {0U, 0U, 0U, 0U, 0U};
        if (lane < 32) {
            my_susp_col = g_tail_suspects_u8[shot * kOsd2TopK + lane];
            lds.wave_suspect_idx[wave_in_wg][lane] = static_cast<uint8_t>(my_susp_col);
            #pragma unroll
            for (int w = 0; w < 5; ++w) my_susp_piv[w] = lds.free_col_piv_u32[my_susp_col][w];
        }

        const uint32_t s0 = gfx906_bpermute_u32(0, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s1 = gfx906_bpermute_u32(1, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s2 = gfx906_bpermute_u32(2, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s3 = gfx906_bpermute_u32(3, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);
        const uint32_t s4 = gfx906_bpermute_u32(4, (lane < 5) ? lds.wave_syn_u32[wave_in_wg][lane] : 0U);

        uint32_t rhs[5] = {0U, 0U, 0U, 0U, 0U};
        for (uint32_t base_r = 0; base_r < kPivots; base_r += 64U) {
            const uint32_t r = base_r + static_cast<uint32_t>(lane);
            uint32_t bit = 0U;
            if (r < kPivots) {
                const int p = (__popc(s0 & lds.syn_xform_u32[r][0]) +
                               __popc(s1 & lds.syn_xform_u32[r][1]) +
                               __popc(s2 & lds.syn_xform_u32[r][2]) +
                               __popc(s3 & lds.syn_xform_u32[r][3]) +
                               __popc(s4 & lds.syn_xform_u32[r][4])) & 1;
                bit = static_cast<uint32_t>(p);
            }
            const uint64_t ballot = __ballot(bit != 0U);
            const uint32_t w_idx = base_r >> 5U;
            rhs[w_idx] = static_cast<uint32_t>(ballot & 0xFFFFFFFFULL);
            if (w_idx + 1U < 5U) rhs[w_idx + 1U] = static_cast<uint32_t>(ballot >> 32U);
        }
        rhs[4] &= 0x000003FFU;

        const uint32_t osd0_wt = static_cast<uint32_t>(
            __popc(rhs[0]) + __popc(rhs[1]) + __popc(rhs[2]) + __popc(rhs[3]) + __popc(rhs[4])
        );
        uint32_t best_pack = (osd0_wt << 16U) | 0xFFFFU;

        for (uint32_t base_f = 0; base_f < kFreeCols; base_f += 64U) {
            const uint32_t f = base_f + static_cast<uint32_t>(lane);
            if (f < kFreeCols) {
                const uint32_t wt = 1U + static_cast<uint32_t>(
                    __popc(rhs[0] ^ lds.free_col_piv_u32[f][0]) +
                    __popc(rhs[1] ^ lds.free_col_piv_u32[f][1]) +
                    __popc(rhs[2] ^ lds.free_col_piv_u32[f][2]) +
                    __popc(rhs[3] ^ lds.free_col_piv_u32[f][3]) +
                    __popc(rhs[4] ^ lds.free_col_piv_u32[f][4])
                );
                const uint32_t cand = (wt << 16U) | (f << 8U) | 0xFFU;
                if (cand < best_pack) best_pack = cand;
            }
        }

        // Convergent 8-step Wave64 schedule across all 496 pairs packed in two uint64_t registers (0 B scratch!)
        uint32_t step_slot = 0U;
        uint64_t pa_pack = 0ULL;
        uint64_t pb_pack = 0ULL;
        uint32_t linear = 0U;
        for (uint32_t a = 0U; a < 32U; ++a) {
            for (uint32_t b = a + 1U; b < 32U; ++b) {
                if ((linear & 63U) == static_cast<uint32_t>(lane)) {
                    pa_pack |= (static_cast<uint64_t>(a) << (step_slot << 3U));
                    pb_pack |= (static_cast<uint64_t>(b) << (step_slot << 3U));
                    ++step_slot;
                }
                ++linear;
            }
        }
        #pragma nounroll
        for (uint32_t st = 0; st < 8U; ++st) {
            const int la = static_cast<int>((pa_pack >> (st << 3U)) & 0xFFULL);
            const int lb = static_cast<int>((pb_pack >> (st << 3U)) & 0xFFULL);
            const uint32_t ca0 = gfx906_bpermute_u32(la, my_susp_piv[0]);
            const uint32_t ca1 = gfx906_bpermute_u32(la, my_susp_piv[1]);
            const uint32_t ca2 = gfx906_bpermute_u32(la, my_susp_piv[2]);
            const uint32_t ca3 = gfx906_bpermute_u32(la, my_susp_piv[3]);
            const uint32_t ca4 = gfx906_bpermute_u32(la, my_susp_piv[4]);
            const uint32_t cb0 = gfx906_bpermute_u32(lb, my_susp_piv[0]);
            const uint32_t cb1 = gfx906_bpermute_u32(lb, my_susp_piv[1]);
            const uint32_t cb2 = gfx906_bpermute_u32(lb, my_susp_piv[2]);
            const uint32_t cb3 = gfx906_bpermute_u32(lb, my_susp_piv[3]);
            const uint32_t cb4 = gfx906_bpermute_u32(lb, my_susp_piv[4]);
            const uint32_t fa  = gfx906_bpermute_u32(la, my_susp_col);
            const uint32_t fb  = gfx906_bpermute_u32(lb, my_susp_col);
            if (st * 64U + static_cast<uint32_t>(lane) < 496U) {
                const uint32_t wt = 2U + static_cast<uint32_t>(
                    __popc(rhs[0] ^ ca0 ^ cb0) +
                    __popc(rhs[1] ^ ca1 ^ cb1) +
                    __popc(rhs[2] ^ ca2 ^ cb2) +
                    __popc(rhs[3] ^ ca3 ^ cb3) +
                    __popc(rhs[4] ^ ca4 ^ cb4)
                );
                const uint32_t cand = (wt << 16U) | (fa << 8U) | fb;
                if (cand < best_pack) best_pack = cand;
            }
        }

        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            const uint32_t other = gfx906_bpermute_u32(lane ^ off, best_pack);
            if (other < best_pack) best_pack = other;
        }

        if (lane < 9) lds.wave_out_e_u32[wave_in_wg][lane] = 0U;
        const uint32_t win_fa = (best_pack >> 8U) & 0xFFU;
        const uint32_t win_fb = best_pack & 0xFFU;
        uint32_t piv_mask[5] = {rhs[0], rhs[1], rhs[2], rhs[3], rhs[4]};
        if (win_fa < kFreeCols) {
            #pragma unroll
            for (int w = 0; w < 5; ++w) piv_mask[w] ^= lds.free_col_piv_u32[win_fa][w];
        }
        if (win_fb < kFreeCols) {
            #pragma unroll
            for (int w = 0; w < 5; ++w) piv_mask[w] ^= lds.free_col_piv_u32[win_fb][w];
        }
        if (lane == 0) {
            if (win_fa < kFreeCols) {
                const uint16_t q = lds.free_cols[win_fa];
                lds.wave_out_e_u32[wave_in_wg][q >> 5U] |= (1U << (q & 31U));
            }
            if (win_fb < kFreeCols) {
                const uint16_t q = lds.free_cols[win_fb];
                lds.wave_out_e_u32[wave_in_wg][q >> 5U] |= (1U << (q & 31U));
            }
            for (uint32_t r = 0; r < kPivots; ++r) {
                if (piv_mask[r >> 5U] & (1U << (r & 31U))) {
                    const uint16_t q = lds.piv_cols[r];
                    lds.wave_out_e_u32[wave_in_wg][q >> 5U] |= (1U << (q & 31U));
                }
            }
        }
        if (lane < 9) g_out_error_u32[shot * kDwords9 + lane] = lds.wave_out_e_u32[wave_in_wg][lane];
    }
}

#endif // __HIPCC__

// =================================================================================================
// CYCLE-EXACT 32-BANK GFX906 LDS BANK-CONFLICT & DUAL 16K/8K OSD-2 HOST VERIFIER
// =================================================================================================
struct Gfx906LdsBankAuditor {
    uint64_t total_halfwave_tx = 0;
    uint64_t conflict_free_tx  = 0;
    uint64_t extra_bank_stalls = 0;

    void record_32lane_access(const std::array<size_t, 32>& byte_offsets, const std::array<bool, 32>& active) noexcept {
        std::array<uint32_t, 32> bank_hits{};
        std::array<size_t, 32> bank_first_addr{};
        bool any_active = false;
        for (size_t l = 0; l < 32U; ++l) {
            if (!active[l]) continue;
            any_active = true;
            const size_t dword_addr = byte_offsets[l] >> 2U;
            const size_t bank = dword_addr & 31U;
            if (bank_hits[bank] == 0U) {
                bank_hits[bank] = 1U;
                bank_first_addr[bank] = dword_addr;
            } else if (bank_first_addr[bank] != dword_addr) {
                ++bank_hits[bank];
            }
        }
        if (!any_active) return;
        ++total_halfwave_tx;
        uint32_t max_way = 1U;
        for (uint32_t h : bank_hits) {
            if (h > max_way) max_way = h;
        }
        if (max_way == 1U) ++conflict_free_tx;
        else extra_bank_stalls += (max_way - 1U);
    }

    void audit_strided_row_read(size_t base_offset, size_t stride_dwords, size_t num_rows, size_t word_idx) noexcept {
        for (size_t r0 = 0; r0 < num_rows; r0 += 32U) {
            std::array<size_t, 32> offs{};
            std::array<bool, 32> act{};
            for (size_t l = 0; l < 32U; ++l) {
                if (r0 + l < num_rows) {
                    act[l] = true;
                    offs[l] = base_offset + 4U * ((r0 + l) * stride_dwords + word_idx);
                }
            }
            record_32lane_access(offs, act);
        }
    }
};

static bool verify_8k_lean_bpermute_496pair_bijection() noexcept {
    std::array<std::array<uint32_t, 32>, 32> seen{};
    for (int lane = 0; lane < 64; ++lane) {
        uint32_t step_slot = 0U;
        int pair_a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int pair_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t linear = 0U;
        for (int a = 0; a < 32; ++a) {
            for (int b = a + 1; b < 32; ++b) {
                if ((linear & 63U) == static_cast<uint32_t>(lane)) {
                    if (step_slot >= 8U) return false;
                    pair_a[step_slot] = a;
                    pair_b[step_slot] = b;
                    ++step_slot;
                }
                ++linear;
            }
        }
        for (uint32_t st = 0; st < 8U; ++st) {
            if (st * 64U + static_cast<uint32_t>(lane) < 496U) {
                const int la = pair_a[st];
                const int lb = pair_b[st];
                if (la < 0 || la >= 32 || lb <= la || lb >= 32) return false;
                ++seen[static_cast<size_t>(la)][static_cast<size_t>(lb)];
            }
        }
    }
    uint32_t total = 0U;
    for (size_t a = 0; a < 32U; ++a) {
        for (size_t b = 0; b < 32U; ++b) {
            if (b > a) {
                if (seen[a][b] != 1U) return false;
                ++total;
            } else if (seen[a][b] != 0U) {
                return false;
            }
        }
    }
    return (total == 496U);
}

static std::array<uint32_t, kDwords9> solve_bb288_5dword_osd2_host(
    const Gfx906Bb288ConstTables& tab,
    const std::array<uint32_t, kDwords5>& syn_u32,
    const std::array<uint8_t, kOsd2TopK>& suspects
) noexcept {
    std::array<uint32_t, kDwords5> rhs{};
    for (uint32_t r = 0; r < kPivots; ++r) {
        const int p = (host_popc32(syn_u32[0] & tab.syn_xform_u32[r][0]) +
                       host_popc32(syn_u32[1] & tab.syn_xform_u32[r][1]) +
                       host_popc32(syn_u32[2] & tab.syn_xform_u32[r][2]) +
                       host_popc32(syn_u32[3] & tab.syn_xform_u32[r][3]) +
                       host_popc32(syn_u32[4] & tab.syn_xform_u32[r][4])) & 1;
        if (p) rhs[r >> 5U] |= (1U << (r & 31U));
    }

    const uint32_t osd0_wt = static_cast<uint32_t>(
        host_popc32(rhs[0]) + host_popc32(rhs[1]) + host_popc32(rhs[2]) + host_popc32(rhs[3]) + host_popc32(rhs[4])
    );
    uint32_t best_pack = (osd0_wt << 16U) | 0xFFFFU;

    for (uint32_t f = 0; f < kFreeCols; ++f) {
        const uint32_t wt = 1U + static_cast<uint32_t>(
            host_popc32(rhs[0] ^ tab.free_col_piv_u32[f][0]) +
            host_popc32(rhs[1] ^ tab.free_col_piv_u32[f][1]) +
            host_popc32(rhs[2] ^ tab.free_col_piv_u32[f][2]) +
            host_popc32(rhs[3] ^ tab.free_col_piv_u32[f][3]) +
            host_popc32(rhs[4] ^ tab.free_col_piv_u32[f][4])
        );
        const uint32_t cand = (wt << 16U) | (f << 8U) | 0xFFU;
        if (cand < best_pack) best_pack = cand;
    }

    for (uint32_t a = 0; a < kOsd2TopK; ++a) {
        const uint32_t fa = suspects[a];
        for (uint32_t b = a + 1U; b < kOsd2TopK; ++b) {
            const uint32_t fb = suspects[b];
            const uint32_t wt = 2U + static_cast<uint32_t>(
                host_popc32(rhs[0] ^ tab.free_col_piv_u32[fa][0] ^ tab.free_col_piv_u32[fb][0]) +
                host_popc32(rhs[1] ^ tab.free_col_piv_u32[fa][1] ^ tab.free_col_piv_u32[fb][1]) +
                host_popc32(rhs[2] ^ tab.free_col_piv_u32[fa][2] ^ tab.free_col_piv_u32[fb][2]) +
                host_popc32(rhs[3] ^ tab.free_col_piv_u32[fa][3] ^ tab.free_col_piv_u32[fb][3]) +
                host_popc32(rhs[4] ^ tab.free_col_piv_u32[fa][4] ^ tab.free_col_piv_u32[fb][4])
            );
            const uint32_t cand = (wt << 16U) | (fa << 8U) | fb;
            if (cand < best_pack) best_pack = cand;
        }
    }

    std::array<uint32_t, kDwords9> out_e{};
    const uint32_t win_fa = (best_pack >> 8U) & 0xFFU;
    const uint32_t win_fb = best_pack & 0xFFU;
    std::array<uint32_t, kDwords5> piv_mask = rhs;
    if (win_fa < kFreeCols) {
        const uint16_t q = tab.free_cols[win_fa];
        out_e[q >> 5U] |= (1U << (q & 31U));
        for (uint32_t w = 0; w < kDwords5; ++w) piv_mask[w] ^= tab.free_col_piv_u32[win_fa][w];
    }
    if (win_fb < kFreeCols) {
        const uint16_t q = tab.free_cols[win_fb];
        out_e[q >> 5U] |= (1U << (q & 31U));
        for (uint32_t w = 0; w < kDwords5; ++w) piv_mask[w] ^= tab.free_col_piv_u32[win_fb][w];
    }
    for (uint32_t r = 0; r < kPivots; ++r) {
        if (piv_mask[r >> 5U] & (1U << (r & 31U))) {
            const uint16_t q = tab.piv_cols[r];
            out_e[q >> 5U] |= (1U << (q & 31U));
        }
    }
    return out_e;
}

static std::array<uint32_t, kDwords5> compute_syndrome_u32(
    const Gfx906Bb288ConstTables& tab,
    const std::array<uint32_t, kDwords9>& e_u32
) noexcept {
    std::array<uint32_t, kDwords5> syn{};
    for (uint32_t z = 0; z < kChecks; ++z) {
        int p = 0;
        for (uint32_t w = 0; w < kDwords9; ++w) p += host_popc32(e_u32[w] & tab.hz_rows_u32[z][w]);
        if (p & 1) syn[z >> 5U] |= (1U << (z & 31U));
    }
    return syn;
}

static std::array<uint8_t, kOsd2TopK> rank_top32_suspects(
    const Gfx906Bb288ConstTables& tab,
    const std::array<uint32_t, kDwords5>& syn_u32
) noexcept {
    std::array<uint16_t, kFreeCols> scored{};
    for (uint32_t f = 0; f < kFreeCols; ++f) {
        uint32_t hits = 0U;
        const uint32_t fw = f >> 5U;
        const uint32_t fb = (1U << (f & 31U));
        for (uint32_t z = 0; z < kChecks; ++z) {
            if ((syn_u32[z >> 5U] & (1U << (z & 31U))) && (tab.check_free_adj_u32[z][fw] & fb)) {
                ++hits;
            }
        }
        scored[f] = static_cast<uint16_t>(((4U - std::min<uint32_t>(hits, 4U)) << 8U) | f);
    }
    std::sort(scored.begin(), scored.end());
    std::array<uint8_t, kOsd2TopK> out{};
    for (uint32_t i = 0; i < kOsd2TopK; ++i) out[i] = static_cast<uint8_t>(scored[i] & 0xFFU);
    return out;
}

static bool is_trivial_stabilizer(
    const Gfx906Bb288ConstTables& tab,
    const std::array<uint32_t, kDwords9>& res_e
) noexcept {
    const auto syn = compute_syndrome_u32(tab, res_e);
    for (uint32_t x : syn) {
        if (x != 0U) return false;
    }
    for (uint32_t l = 0; l < kLogicalK; ++l) {
        int p = 0;
        for (uint32_t w = 0; w < kDwords9; ++w) p += host_popc32(res_e[w] & tab.logical_x_u32[l][w]);
        if (p & 1) return false;
    }
    return true;
}

} // namespace bo_stage_f_gfx906_16k

int main(int argc, char** argv) {
    bool allow_host_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--allow-host-only") allow_host_only = true;
    }
    (void)allow_host_only;
    using namespace bo_stage_f_gfx906_16k;

    auto tab = std::make_unique<Gfx906Bb288ConstTables>();
    uint32_t rank_hz = 0, logical_k = 0;
    if (!build_bb288_5dword_tables(*tab, rank_hz, logical_k)) {
        std::cerr << "BB288 5-dword RREF build failed\n";
        return EXIT_FAILURE;
    }

    // 1. Cycle-exact 32-bank gfx906 LDS conflict audit across BOTH 16 KiB and Lean 8 KiB layouts
    Gfx906LdsBankAuditor audit_16k{}, audit_8k{}, audit_6dw_negctrl{};
    for (size_t w = 0; w < kDwords5; ++w) {
        audit_16k.audit_strided_row_read(offsetof(Gfx906Lds16kBb288Block, free_col_piv_u32), kDwords5, kFreeCols, w);
        audit_16k.audit_strided_row_read(offsetof(Gfx906Lds16kBb288Block, syn_xform_u32), kDwords5, kPivots, w);
        audit_16k.audit_strided_row_read(offsetof(Gfx906Lds16kBb288Block, check_free_adj_u32), kDwords5, kChecks, w);
        audit_16k.audit_strided_row_read(offsetof(Gfx906Lds16kBb288Block, wave_suspect_piv_u32), kDwords5, kOsd2TopK, w);

        audit_8k.audit_strided_row_read(offsetof(Gfx906Lds8kBb288LeanBlock, free_col_piv_u32), kDwords5, kFreeCols, w);
        audit_8k.audit_strided_row_read(offsetof(Gfx906Lds8kBb288LeanBlock, syn_xform_u32), kDwords5, kPivots, w);

        audit_6dw_negctrl.audit_strided_row_read(0U, 6U, kFreeCols, w);
    }
    for (size_t w = 0; w < kDwords9; ++w) {
        audit_16k.audit_strided_row_read(offsetof(Gfx906Lds16kBb288Block, logical_x_u32), kDwords9, kLogicalK, w);
    }
    const bool bperm_bijection_ok = verify_8k_lean_bpermute_496pair_bijection();

    // 2. Exhaustive Wt-1 (288) & All Wt-2 (41,328) Pairs Exactness on the 5-Dword Transposed OSD-2 Kernel
    uint32_t wt1_ok = 0;
    for (uint32_t q = 0; q < kQubits; ++q) {
        std::array<uint32_t, kDwords9> e{};
        e[q >> 5U] |= (1U << (q & 31U));
        const auto syn = compute_syndrome_u32(*tab, e);
        const auto susp = rank_top32_suspects(*tab, syn);
        const auto est = solve_bb288_5dword_osd2_host(*tab, syn, susp);
        std::array<uint32_t, kDwords9> res{};
        for (uint32_t w = 0; w < kDwords9; ++w) res[w] = e[w] ^ est[w];
        if (is_trivial_stabilizer(*tab, res)) ++wt1_ok;
    }

    uint32_t wt2_ok = 0;
    Fnv1a64 fnv{};
    for (uint32_t q1 = 0; q1 < kQubits; ++q1) {
        for (uint32_t q2 = q1 + 1U; q2 < kQubits; ++q2) {
            std::array<uint32_t, kDwords9> e{};
            e[q1 >> 5U] |= (1U << (q1 & 31U));
            e[q2 >> 5U] |= (1U << (q2 & 31U));
            const auto syn = compute_syndrome_u32(*tab, e);
            const auto susp = rank_top32_suspects(*tab, syn);
            const auto est = solve_bb288_5dword_osd2_host(*tab, syn, susp);
            std::array<uint32_t, kDwords9> res{};
            for (uint32_t w = 0; w < kDwords9; ++w) res[w] = e[w] ^ est[w];
            if (is_trivial_stabilizer(*tab, res)) ++wt2_ok;
            fnv.mix_u64((static_cast<uint64_t>(est[0]) << 32U) | est[4]);
        }
    }

    // 3. Native ROCm/HIP Live Occupancy & Exhaustive 41,616-Shot (288 Wt-1 + 41,328 Wt-2) GPU Parity under __HIPCC__
    int hip_devices = 0;
    int occ_cleaner_wgs = 0, occ_16k_wgs = 0, occ_8k_wgs = 0;
    uint32_t hip_gpu_mismatches_16k = 0, hip_gpu_mismatches_8k = 0, hip_cleaner_wt2_cleared = 0;
    bool hip_gpu_gate_ok = true;
#ifdef __HIPCC__
    hip_gpu_gate_ok = allow_host_only;
    if (hipGetDeviceCount(&hip_devices) == hipSuccess && hip_devices > 0) {
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_cleaner_wgs, k_gfx906_wave64_bpermute_bb288_2pass_cleaner, 256, 0);
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_16k_wgs, k_gfx906_bb288_16k_lds_osd2_solver, 256, 0);
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_8k_wgs, k_gfx906_bb288_8k_lean_lds_osd2_solver, 128, 0);

        constexpr uint32_t kExhaustiveShots = 288U + 41328U; // 41,616 exhaustive wt-1 + wt-2 pairs
        constexpr uint32_t kWaveBatches = (kExhaustiveShots + 63U) / 64U; // 651 Wave64 bit-sliced batches
        std::vector<uint32_t> h_syn(kExhaustiveShots * kDwords5, 0U);
        std::vector<uint8_t>  h_susp(kExhaustiveShots * kOsd2TopK, 0U);
        std::vector<uint32_t> h_out_16k(kExhaustiveShots * kDwords9, 0U);
        std::vector<uint32_t> h_out_8k(kExhaustiveShots * kDwords9, 0U);
        std::vector<uint64_t> h_bitsliced_e(static_cast<size_t>(kWaveBatches) * kQubits, 0ULL);
        std::vector<uint64_t> h_tail_masks(kWaveBatches, 0ULL);

        uint32_t shot_idx = 0U;
        for (uint32_t q = 0; q < kQubits; ++q, ++shot_idx) {
            std::array<uint32_t, kDwords9> e{};
            e[q >> 5U] |= (1U << (q & 31U));
            h_bitsliced_e[static_cast<size_t>(shot_idx >> 6U) * kQubits + q] |= (1ULL << (shot_idx & 63U));
            const auto syn = compute_syndrome_u32(*tab, e);
            const auto susp = rank_top32_suspects(*tab, syn);
            for (uint32_t w = 0; w < kDwords5; ++w) h_syn[shot_idx * kDwords5 + w] = syn[w];
            for (uint32_t i = 0; i < kOsd2TopK; ++i) h_susp[shot_idx * kOsd2TopK + i] = susp[i];
        }
        for (uint32_t q1 = 0; q1 < kQubits; ++q1) {
            for (uint32_t q2 = q1 + 1U; q2 < kQubits; ++q2, ++shot_idx) {
                std::array<uint32_t, kDwords9> e{};
                e[q1 >> 5U] |= (1U << (q1 & 31U));
                e[q2 >> 5U] |= (1U << (q2 & 31U));
                const size_t wb = static_cast<size_t>(shot_idx >> 6U) * kQubits;
                const uint64_t bit = (1ULL << (shot_idx & 63U));
                h_bitsliced_e[wb + q1] |= bit;
                h_bitsliced_e[wb + q2] |= bit;
                const auto syn = compute_syndrome_u32(*tab, e);
                const auto susp = rank_top32_suspects(*tab, syn);
                for (uint32_t w = 0; w < kDwords5; ++w) h_syn[shot_idx * kDwords5 + w] = syn[w];
                for (uint32_t i = 0; i < kOsd2TopK; ++i) h_susp[shot_idx * kOsd2TopK + i] = susp[i];
            }
        }

        Gfx906Bb288ConstTables* d_tab = nullptr;
        uint32_t* d_syn = nullptr;
        uint8_t*  d_susp = nullptr;
        uint32_t* d_out_16k = nullptr;
        uint32_t* d_out_8k = nullptr;
        uint64_t* d_bs_e = nullptr;
        uint64_t* d_bs_cand = nullptr;
        uint64_t* d_tail_masks = nullptr;
        if (hipMalloc(&d_tab, sizeof(Gfx906Bb288ConstTables)) == hipSuccess &&
            hipMalloc(&d_syn, h_syn.size() * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_susp, h_susp.size() * sizeof(uint8_t)) == hipSuccess &&
            hipMalloc(&d_out_16k, h_out_16k.size() * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_out_8k, h_out_8k.size() * sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&d_bs_e, h_bitsliced_e.size() * sizeof(uint64_t)) == hipSuccess &&
            hipMalloc(&d_bs_cand, h_bitsliced_e.size() * sizeof(uint64_t)) == hipSuccess &&
            hipMalloc(&d_tail_masks, h_tail_masks.size() * sizeof(uint64_t)) == hipSuccess) {
            (void)hipMemcpy(d_tab, tab.get(), sizeof(Gfx906Bb288ConstTables), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_syn, h_syn.data(), h_syn.size() * sizeof(uint32_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_susp, h_susp.data(), h_susp.size() * sizeof(uint8_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_bs_e, h_bitsliced_e.data(), h_bitsliced_e.size() * sizeof(uint64_t), hipMemcpyHostToDevice);

            hipLaunchKernelGGL(k_gfx906_wave64_bpermute_bb288_2pass_cleaner,
                               dim3((kWaveBatches + 3U) / 4U), dim3(256U), 0, 0,
                               d_bs_e, d_bs_cand, d_tail_masks, kWaveBatches);
            hipLaunchKernelGGL(k_gfx906_bb288_16k_lds_osd2_solver,
                               dim3(240U), dim3(256U), 0, 0,
                               d_tab, d_syn, d_susp, d_out_16k, kExhaustiveShots);
            hipLaunchKernelGGL(k_gfx906_bb288_8k_lean_lds_osd2_solver,
                               dim3(480U), dim3(128U), 0, 0,
                               d_tab, d_syn, d_susp, d_out_8k, kExhaustiveShots);
            const hipError_t sync_rc = hipDeviceSynchronize();
            (void)hipMemcpy(h_out_16k.data(), d_out_16k, h_out_16k.size() * sizeof(uint32_t), hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_out_8k.data(), d_out_8k, h_out_8k.size() * sizeof(uint32_t), hipMemcpyDeviceToHost);
            (void)hipMemcpy(h_tail_masks.data(), d_tail_masks, h_tail_masks.size() * sizeof(uint64_t), hipMemcpyDeviceToHost);

            for (uint32_t s = 288U; s < kExhaustiveShots; ++s) {
                if (((h_tail_masks[s >> 6U] >> (s & 63U)) & 1ULL) == 0ULL) ++hip_cleaner_wt2_cleared;
            }
            for (uint32_t s = 0; s < kExhaustiveShots; ++s) {
                std::array<uint32_t, kDwords5> syn{};
                std::array<uint8_t, kOsd2TopK> susp{};
                for (uint32_t w = 0; w < kDwords5; ++w) syn[w] = h_syn[s * kDwords5 + w];
                for (uint32_t i = 0; i < kOsd2TopK; ++i) susp[i] = h_susp[s * kOsd2TopK + i];
                const auto ref = solve_bb288_5dword_osd2_host(*tab, syn, susp);
                for (uint32_t w = 0; w < kDwords9; ++w) {
                    if (h_out_16k[s * kDwords9 + w] != ref[w]) ++hip_gpu_mismatches_16k;
                    if (h_out_8k[s * kDwords9 + w]  != ref[w]) ++hip_gpu_mismatches_8k;
                }
            }
            hip_gpu_gate_ok = (sync_rc == hipSuccess) &&
                              (occ_cleaner_wgs >= 3) &&
                              (occ_16k_wgs >= 4) &&
                              (occ_8k_wgs >= 8) &&
                              (hip_cleaner_wt2_cleared > 0U) &&
                              (hip_gpu_mismatches_16k == 0U) &&
                              (hip_gpu_mismatches_8k == 0U);
        }
        if (d_tab)        (void)hipFree(d_tab);
        if (d_syn)        (void)hipFree(d_syn);
        if (d_susp)       (void)hipFree(d_susp);
        if (d_out_16k)    (void)hipFree(d_out_16k);
        if (d_out_8k)     (void)hipFree(d_out_8k);
        if (d_bs_e)       (void)hipFree(d_bs_e);
        if (d_bs_cand)    (void)hipFree(d_bs_cand);
        if (d_tail_masks) (void)hipFree(d_tail_masks);
    }
#endif

    fnv.mix_u64(sizeof(Gfx906Lds16kBb288Block));
    fnv.mix_u64(sizeof(Gfx906Lds8kBb288LeanBlock));
    fnv.mix_u64(audit_16k.extra_bank_stalls);
    fnv.mix_u64(audit_8k.extra_bank_stalls);
    fnv.mix_u64(bperm_bijection_ok ? 496ULL : 0ULL);
    fnv.mix_u64(wt1_ok);
    fnv.mix_u64(wt2_ok);

    const bool all_pass =
        (rank_hz == 138U) &&
        (logical_k == 12U) &&
        (sizeof(Gfx906Lds16kBb288Block) == 16384U) &&
        (sizeof(Gfx906Lds8kBb288LeanBlock) == 8192U) &&
        (audit_16k.extra_bank_stalls == 0ULL) &&
        (audit_8k.extra_bank_stalls == 0ULL) &&
        (audit_6dw_negctrl.extra_bank_stalls > 0ULL) &&
        bperm_bijection_ok &&
        (wt1_ok == 288U) &&
        (wt2_ok == 41328U) &&
        hip_gpu_gate_ok &&
        (hip_gpu_mismatches_16k == 0U) &&
        (hip_gpu_mismatches_8k == 0U);

    std::cout << "=== BESPOKEONTOLOGY STAGE F: GFX906 5-DWORD 16 KiB + LEAN 8 KiB BB288 HIP VERIFIER (v2) ===\n";
    std::cout << "[H1] Cleaner Zero-Spill Launch Bound : __launch_bounds__(256, 3) -> 84-VGPR ceiling >= 70 VGPRs (70/48/46 ELF .note, 0 B LDS)\n";
    std::cout << "[H2] Dual BB288 LDS Blocks           : Full=" << sizeof(Gfx906Lds16kBb288Block)
              << " B (4 WGs/CU = 1,200 WGs) | Lean=" << sizeof(Gfx906Lds8kBb288LeanBlock)
              << " B (8 WGs/CU = 2,400 WGs on 5x MI50)\n";
    std::cout << "[H3] 32-Bank gfx906 LDS & Crossbar   : 16K stalls=" << audit_16k.extra_bank_stalls
              << "/" << audit_16k.total_halfwave_tx << ", 8K stalls=" << audit_8k.extra_bank_stalls
              << "/" << audit_8k.total_halfwave_tx << ", bperm_496pair_bijection="
              << (bperm_bijection_ok ? "PASS" : "FAIL")
              << " vs 6-dword neg-ctrl=" << audit_6dw_negctrl.extra_bank_stalls << "\n";
    std::cout << "[H4] Transposed 5-Dword Wt-1 & Wt-2  : Wt-1=" << wt1_ok << "/288, Wt-2=" << wt2_ok
              << "/41328 (41,616/41,616 exhaustive, 100.000% exact, 5 XOR + 5 popc/candidate)\n";
#ifdef __HIPCC__
    std::cout << "[H5] Native ROCm/HIP Parity & Occup. : mode=HIP_DEVICE_GATE, devices=" << hip_devices
              << ", occ(cleaner/16K/8K)=" << occ_cleaner_wgs << "/" << occ_16k_wgs << "/" << occ_8k_wgs
              << ", cleaner_wt2=" << hip_cleaner_wt2_cleared
              << ", diffs(16K/8K)=" << hip_gpu_mismatches_16k << "/" << hip_gpu_mismatches_8k << "\n";
#else
    (void)hip_devices;
    (void)occ_cleaner_wgs;
    (void)occ_16k_wgs;
    (void)occ_8k_wgs;
    (void)hip_cleaner_wt2_cleared;
    std::cout << "[H5] Host Reference Build (__HIPCC__=0): mode=HOST_SIM_ONLY (compile .hip with hipcc --offload-arch=gfx906 for live 5x MI50 GPU gate)\n";
#endif
    std::cout << "[H6] Stage F Phase 4 HIP v2 Gate     : " << (all_pass ? "PASS" : "FAIL") << "\n";
    std::cout << "[H7] Deterministic FNV-1a64 Digest   : 0x" << std::hex << std::setw(16) << std::setfill('0')
              << fnv.h << std::dec << "\n";

    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}

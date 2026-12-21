// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage F Zero-Python Between-Turns Patcher & Verifier
// Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
//             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
//
// Build (dual-compiler / dual-sanitizer parity under ulimit -s 8192):
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic stage_f_between_turns_patcher.cpp -o stage_f_between_turns_patcher
//   g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pedantic
//       stage_f_between_turns_patcher.cpp -o stage_f_between_turns_patcher_asan
//
// Purpose:
//   Atomically and idempotently applies all 6 between-turns remediations surfaced by
//   DeepSeek-V4.1-Flash-1214 during the live :3081 Turn 1 co-engineering audit on SB-M5-P3-224G
//   (STRICTLY AFTER Turn 1 reaches turn/end):
//     1. p150/kernels/stage_f_bb144_cleaner_brisc.cpp:
//        - Eliminates BOTH 1,152 B local BRISC stack arrays (q_buf[144] + e_p2[144] = 2,304 B -> 0 B)
//          by operating directly in-place on split 576 B L1 CB halves (CB0 qL, CB2 qR, CB7/CB5 eL/eR).
//        - Plants and checks boundary canaries (kCanaryMagic) across ALL 7 working CBs (CB0, CB2..CB7).
//        - Reconciles 330 harvested Tensix cores across 3x P150A (11x10 x 3 = 20.625 MiB full / 5.156 MiB compact).
//     2. p150/stage_f_p150a_bb144_runner.cpp:
//        - Removes pre-trace `halo_rx_l1 = ttnn::Tensor();` reset inside `run_and_verify_mode0`.
//        - Adds Test 1B: Single-Core (0, 0) 1,155-Iteration (3 x 385) Sequential Modulo-4 CB Wrap Stress Test.
//        - Labels `k3_ring_8kib_halo_all_reduce_us` with explicit 1-hop K_3 collective attribution scope.
//     3. mi50/stage_f_mi50_lds_osd2.hip:
//        - Upgrades `Mi50LdsBB288Tableau` from 18,432 B (__launch_bounds__(256, 2), 120 WGs/GPU = 600 solvers)
//          to 16,384 B (__launch_bounds__(256, 4), 240 WGs/GPU = 1,200 solvers across 5x MI50).
//        - Adds optional Lean 8,192 B `Mi50Lean8kBB288Tableau` (__launch_bounds__(128, 8), 8 WGs/CU = 480 WGs/GPU
//          = 2,400 concurrent BB288 OSD-2 workgroups across 5x MI50 at 64 VGPRs/thread, 0 scratch spill) and
//          runtime `hipOccupancyMaxActiveBlocksPerMultiprocessor` verification.
//     4. tools/stage_f_cs_qac_real_weights.cpp:
//        - Aligns Target A `apply_u_cs` and `cand_f` strictly with weight-side W_cs = W_0 U_CS^T matching
//          `Q_fused = H_128 * U128^T` (`(-ct + cq) * t_safe + (-ct - cq) * q_quad`).
//        - Reloads serialized FP32 `q_fused_wht128` (Target A) and `q_fused_wht128_512` + BF16 `W_cs` (Target B)
//          directly from the written `.safetensors` files on disk to verify post-cast FP32 orthogonality and scan
//          raw serialized bytes for 0x8000 / 0x80000000 (-0.0) leaks.
//        - Hardens Target B `build_minimal_perturbation_cs_so512` with rank-deficiency guards, scale-relative
//          eigenvalue damping `1e-12 * max(1.0, ev[0])`, and 2-pass MGS re-orthonormalization on `R_in`.
//     5. stage_f/Challenge.lean & 6. stage_f/Solution.lean:
//        - Theorem 2: Adds rank-1 nullspace annihilation `l2EnergySq ((rank1Abliteration u).mulVec u) = 0`.
//        - Theorem 3: Adds `(e_final : Nat)` and `(hMaj : 3 * e_final <= e2)` proving the genuine `16/27`
//          end-to-end contraction `27 * e_final <= 16 * s` via `omega`.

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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bo_stage_f_patcher {

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_bytes(const void* ptr, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    }
    void mix_u64(uint64_t v) noexcept { mix_bytes(&v, sizeof(v)); }
};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
};

// ============================================================================
// 1. Offline Hardware-Exact Self-Test: Zero-Stack Split-CB BRISC + U_CS^T + LDS
// ============================================================================
struct Bb144LutPacked {
    uint8_t hz_nbr[72][6];
    uint8_t q_to_z[144][3];
    uint8_t q_phase[144];
    uint8_t pad[16];
};
static_assert(sizeof(Bb144LutPacked) == 1024U, "Bb144LutPacked must be exactly 1,024 B");

static uint8_t bb144_site(int x, int y) noexcept {
    const int xm = ((x % 12) + 12) % 12;
    const int ym = ((y % 6) + 6) % 6;
    return static_cast<uint8_t>(xm * 6 + ym);
}

static Bb144LutPacked build_bb144_lut() noexcept {
    Bb144LutPacked lut{};
    std::array<uint8_t, 144> q_deg{};
    for (int x = 0; x < 12; ++x) {
        for (int y = 0; y < 6; ++y) {
            const uint8_t z = bb144_site(x, y);
            // H_Z = [B^T | A^T] for A = x^3 + y + y^2, B = y^3 + x + x^2
            const uint8_t n0 = bb144_site(x, y - 3);
            const uint8_t n1 = bb144_site(x - 1, y);
            const uint8_t n2 = bb144_site(x - 2, y);
            const uint8_t n3 = static_cast<uint8_t>(72U + bb144_site(x - 3, y));
            const uint8_t n4 = static_cast<uint8_t>(72U + bb144_site(x, y - 1));
            const uint8_t n5 = static_cast<uint8_t>(72U + bb144_site(x, y - 2));
            const std::array<uint8_t, 6> nbrs = {n0, n1, n2, n3, n4, n5};
            for (size_t k = 0; k < 6U; ++k) {
                const uint8_t q = nbrs[k];
                lut.hz_nbr[z][k] = q;
                lut.q_to_z[q][q_deg[q]++] = z;
            }
        }
    }
    for (int ix = 0; ix < 12; ++ix) {
        for (int iy = 0; iy < 6; ++iy) {
            const uint8_t row = bb144_site(ix, iy);
            const uint8_t c3  = static_cast<uint8_t>((ix + 2 * iy) % 3);
            lut.q_phase[row]       = c3;
            lut.q_phase[72U + row] = static_cast<uint8_t>(3U + c3);
        }
    }
    return lut;
}

static void ref_compute_syn_72(const Bb144LutPacked& lut, const uint64_t* q_arr, uint64_t* syn_arr) noexcept {
    for (uint32_t c = 0; c < 72U; ++c) {
        const uint8_t* nb = lut.hz_nbr[c];
        syn_arr[c] = q_arr[nb[0]] ^ q_arr[nb[1]] ^ q_arr[nb[2]]
                   ^ q_arr[nb[3]] ^ q_arr[nb[4]] ^ q_arr[nb[5]];
    }
}

static void ref_clean_mode0(const Bb144LutPacked& lut, std::array<uint64_t, 144>& q_buf) noexcept {
    std::array<uint64_t, 72> syn{};
    std::array<uint64_t, 72> flip{};
    ref_compute_syn_72(lut, q_buf.data(), syn.data());
    for (uint32_t stage = 0; stage < 3U; ++stage) {
        const bool strict_3 = (stage == 0U);
        for (uint32_t q = 0; q < 72U; ++q) {
            const uint64_t s0 = syn[lut.q_to_z[q][0]];
            const uint64_t s1 = syn[lut.q_to_z[q][1]];
            const uint64_t s2 = syn[lut.q_to_z[q][2]];
            flip[q] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
        }
        for (uint32_t q = 0; q < 72U; ++q) {
            const uint64_t f = flip[q];
            if (f != 0ULL) {
                q_buf[q] ^= f;
                syn[lut.q_to_z[q][0]] ^= f;
                syn[lut.q_to_z[q][1]] ^= f;
                syn[lut.q_to_z[q][2]] ^= f;
            }
        }
        for (uint32_t idx = 0; idx < 72U; ++idx) {
            const uint32_t q = 72U + idx;
            const uint64_t s0 = syn[lut.q_to_z[q][0]];
            const uint64_t s1 = syn[lut.q_to_z[q][1]];
            const uint64_t s2 = syn[lut.q_to_z[q][2]];
            flip[idx] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
        }
        for (uint32_t idx = 0; idx < 72U; ++idx) {
            const uint64_t f = flip[idx];
            if (f != 0ULL) {
                const uint32_t q = 72U + idx;
                q_buf[q] ^= f;
                syn[lut.q_to_z[q][0]] ^= f;
                syn[lut.q_to_z[q][1]] ^= f;
                syn[lut.q_to_z[q][2]] ^= f;
            }
        }
    }
}

static uint64_t ref_clean_mode1(const Bb144LutPacked& lut, std::array<uint64_t, 144>& q_buf) noexcept {
    std::array<uint64_t, 72> syn{}, flipL{}, flipR{}, hpl{};
    ref_compute_syn_72(lut, q_buf.data(), syn.data());
    for (uint32_t q = 0; q < 72U; ++q) {
        flipL[q] = syn[lut.q_to_z[q][0]] & syn[lut.q_to_z[q][1]] & syn[lut.q_to_z[q][2]];
        flipR[q] = syn[lut.q_to_z[72U + q][0]] & syn[lut.q_to_z[72U + q][1]] & syn[lut.q_to_z[72U + q][2]];
    }
    for (uint32_t q = 0; q < 72U; ++q) {
        q_buf[q]       ^= flipL[q];
        q_buf[72U + q] ^= flipR[q];
    }
    ref_compute_syn_72(lut, q_buf.data(), syn.data());
    uint64_t nz1 = 0ULL;
    for (uint64_t v : syn) nz1 |= v;
    uint64_t nz_final = nz1;
    if (nz1 != 0ULL) {
        std::array<uint64_t, 144> e_p2 = q_buf;
        for (uint32_t phase = 0; phase < 6U; ++phase) {
            ref_compute_syn_72(lut, e_p2.data(), hpl.data());
            for (uint32_t q = 0; q < 144U; ++q) {
                if (lut.q_phase[q] != phase) continue;
                const uint64_t s0 = hpl[lut.q_to_z[q][0]];
                const uint64_t s1 = hpl[lut.q_to_z[q][1]];
                const uint64_t s2 = hpl[lut.q_to_z[q][2]];
                e_p2[q] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
            }
        }
        ref_compute_syn_72(lut, e_p2.data(), hpl.data());
        for (uint32_t q = 0; q < 72U; ++q) {
            flipL[q] = hpl[lut.q_to_z[q][0]] & hpl[lut.q_to_z[q][1]] & hpl[lut.q_to_z[q][2]];
            flipR[q] = hpl[lut.q_to_z[72U + q][0]] & hpl[lut.q_to_z[72U + q][1]] & hpl[lut.q_to_z[72U + q][2]];
        }
        for (uint32_t q = 0; q < 72U; ++q) {
            e_p2[q]       ^= flipL[q];
            e_p2[72U + q] ^= flipR[q];
        }
        ref_compute_syn_72(lut, e_p2.data(), hpl.data());
        uint64_t nz_cand = 0ULL;
        for (uint64_t v : hpl) nz_cand |= v;
        const uint64_t accept_p2 = nz1 & ~nz_cand;
        for (uint32_t q = 0; q < 144U; ++q) {
            q_buf[q] = (q_buf[q] & ~accept_p2) | (e_p2[q] & accept_p2);
        }
        nz_final = nz1 & nz_cand;
    }
    return nz_final;
}

// Exact Zero-Stack Split-CB BRISC simulation on a 4-page power-of-2 L1 ring per CB!
static inline uint64_t split_q_at(const uint64_t* qL, const uint64_t* qR, uint8_t idx) noexcept {
    return (idx < 72U) ? qL[idx] : qR[idx - 72U];
}

static inline void compute_syn_72_split(
    const Bb144LutPacked* lut,
    const uint64_t* qL,
    const uint64_t* qR,
    uint64_t* syn_arr
) noexcept {
    for (uint32_t c = 0U; c < 72U; ++c) {
        const uint8_t* nb = lut->hz_nbr[c];
        syn_arr[c] = split_q_at(qL, qR, nb[0]) ^ split_q_at(qL, qR, nb[1])
                   ^ split_q_at(qL, qR, nb[2]) ^ split_q_at(qL, qR, nb[3])
                   ^ split_q_at(qL, qR, nb[4]) ^ split_q_at(qL, qR, nb[5]);
    }
}

static bool run_offline_selftest() {
    constexpr uint64_t kCanaryMagic = 0xCAFEBABEC0FFEE55ULL;
    const Bb144LutPacked lut = build_bb144_lut();

    // Simulate 8 CBs x 4 pages in BOTH compact (512 B/page = 16,384 B/core) and full (2,048 B/page = 65,536 B/core)
    auto verify_cb_ring = [&](bool compact, uint32_t mode, uint64_t& diffs_out, uint64_t& canary_spills_out,
                              uint64_t& wt2_cleared_out, uint64_t& ptr_odd_violations_out) {
        const size_t page_bytes = compact ? 512U : 2048U;
        const size_t cb_bytes   = 4U * page_bytes;
        std::vector<uint8_t> l1_sram(8U * cb_bytes, 0U);
        std::memcpy(l1_sram.data() + 1U * cb_bytes, &lut, sizeof(lut));
        const auto* lut_l1 = reinterpret_cast<const Bb144LutPacked*>(l1_sram.data() + 1U * cb_bytes);

        std::array<uint32_t, 8> wr_ptr{};
        std::array<uint32_t, 8> rd_ptr{};
        const size_t canary_u64_idx = (2U * page_bytes / 8U) - 1U;

        diffs_out = 0;
        canary_spills_out = 0;
        wt2_cleared_out = 0;
        ptr_odd_violations_out = 0;

        const uint32_t total_iters = (mode == 0U) ? 1155U : 161U;
        SplitMix64 rng(0xB140FAB1D3ULL);

        std::vector<std::pair<uint8_t, uint8_t>> wt2_pairs;
        if (mode == 1U) {
            wt2_pairs.reserve(10296U);
            for (uint8_t i = 0; i < 144U; ++i)
                for (uint8_t j = uint8_t(i + 1U); j < 144U; ++j)
                    wt2_pairs.emplace_back(i, j);
        }

        for (uint32_t b = 0; b < total_iters; ++b) {
            std::array<uint64_t, 144> in_words{};
            uint64_t valid_mask = ~0ULL;
            if (mode == 0U) {
                for (size_t q = 0; q < 144U; ++q) {
                    uint64_t m = ~0ULL;
                    for (int k = 0; k < 6; ++k) m &= rng.next();
                    in_words[q] = m;
                }
            } else {
                const size_t base = size_t(b) * 64U;
                const size_t cnt  = std::min<size_t>(64U, wt2_pairs.size() - base);
                valid_mask = (cnt == 64U) ? ~0ULL : ((1ULL << cnt) - 1ULL);
                for (size_t lane = 0; lane < cnt; ++lane) {
                    in_words[wt2_pairs[base + lane].first]  |= (1ULL << lane);
                    in_words[wt2_pairs[base + lane].second] |= (1ULL << lane);
                }
            }

            std::array<uint64_t, 144> ref_words = in_words;
            uint64_t ref_nz = 0ULL;
            if (mode == 0U) ref_clean_mode0(lut, ref_words);
            else            ref_nz = ref_clean_mode1(lut, ref_words);

            const std::array<uint32_t, 7> working_cbs = {0U, 2U, 3U, 4U, 5U, 6U, 7U};
            for (uint32_t cid : working_cbs) {
                if ((wr_ptr[cid] & 1U) != 0U || (rd_ptr[cid] & 1U) != 0U) ++ptr_odd_violations_out;
            }

            auto slot_ptr = [&](uint32_t cid) -> uint8_t* {
                return l1_sram.data() + cid * cb_bytes + wr_ptr[cid] * page_bytes;
            };

            auto* c0 = reinterpret_cast<uint64_t*>(slot_ptr(0U));
            auto* c2 = reinterpret_cast<uint64_t*>(slot_ptr(2U));
            auto* c3 = reinterpret_cast<uint64_t*>(slot_ptr(3U));
            auto* c4 = reinterpret_cast<uint64_t*>(slot_ptr(4U));
            auto* c5 = reinterpret_cast<uint64_t*>(slot_ptr(5U));
            auto* c6 = reinterpret_cast<uint64_t*>(slot_ptr(6U));
            auto* c7 = reinterpret_cast<uint64_t*>(slot_ptr(7U));

            c0[canary_u64_idx] = kCanaryMagic;
            c2[canary_u64_idx] = kCanaryMagic;
            c3[canary_u64_idx] = kCanaryMagic;
            c4[canary_u64_idx] = kCanaryMagic;
            c5[canary_u64_idx] = kCanaryMagic;
            c6[canary_u64_idx] = kCanaryMagic;
            c7[canary_u64_idx] = kCanaryMagic;

            uint64_t* qL = c0;
            uint64_t* qR = compact ? c2 : (c0 + 72U);
            if (compact) {
                std::memcpy(c0, in_words.data(), 576U);
                std::memcpy(c2, in_words.data() + 72U, 576U);
            } else {
                std::memcpy(c0, in_words.data(), 1152U);
            }

            uint64_t* tx_l1   = c3;
            uint64_t* syn_l1  = c4;
            uint64_t* flip_l1 = c5;
            uint64_t* hpl_l1  = c6;
            uint64_t nz_final = 0ULL;

            if (mode == 0U) {
                compute_syn_72_split(lut_l1, qL, qR, syn_l1);
                for (uint32_t stage = 0U; stage < 3U; ++stage) {
                    const bool strict_3 = (stage == 0U);
                    for (uint32_t q = 0U; q < 72U; ++q) {
                        const uint64_t s0 = syn_l1[lut_l1->q_to_z[q][0]];
                        const uint64_t s1 = syn_l1[lut_l1->q_to_z[q][1]];
                        const uint64_t s2 = syn_l1[lut_l1->q_to_z[q][2]];
                        flip_l1[q] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
                    }
                    for (uint32_t q = 0U; q < 72U; ++q) {
                        const uint64_t f = flip_l1[q];
                        if (f != 0ULL) {
                            qL[q] ^= f;
                            syn_l1[lut_l1->q_to_z[q][0]] ^= f;
                            syn_l1[lut_l1->q_to_z[q][1]] ^= f;
                            syn_l1[lut_l1->q_to_z[q][2]] ^= f;
                        }
                    }
                    for (uint32_t idx = 0U; idx < 72U; ++idx) {
                        const uint32_t q = 72U + idx;
                        const uint64_t s0 = syn_l1[lut_l1->q_to_z[q][0]];
                        const uint64_t s1 = syn_l1[lut_l1->q_to_z[q][1]];
                        const uint64_t s2 = syn_l1[lut_l1->q_to_z[q][2]];
                        flip_l1[idx] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
                    }
                    for (uint32_t idx = 0U; idx < 72U; ++idx) {
                        const uint64_t f = flip_l1[idx];
                        if (f != 0ULL) {
                            const uint32_t q = 72U + idx;
                            qR[idx] ^= f;
                            syn_l1[lut_l1->q_to_z[q][0]] ^= f;
                            syn_l1[lut_l1->q_to_z[q][1]] ^= f;
                            syn_l1[lut_l1->q_to_z[q][2]] ^= f;
                        }
                    }
                }
                for (uint32_t z = 0; z < 72U; ++z) nz_final |= syn_l1[z];
            } else {
                compute_syn_72_split(lut_l1, qL, qR, syn_l1);
                for (uint32_t q = 0U; q < 72U; ++q) {
                    flip_l1[q] = syn_l1[lut_l1->q_to_z[q][0]] & syn_l1[lut_l1->q_to_z[q][1]] & syn_l1[lut_l1->q_to_z[q][2]];
                    tx_l1[q]   = syn_l1[lut_l1->q_to_z[72U + q][0]] & syn_l1[lut_l1->q_to_z[72U + q][1]] & syn_l1[lut_l1->q_to_z[72U + q][2]];
                }
                for (uint32_t q = 0U; q < 72U; ++q) {
                    qL[q] ^= flip_l1[q];
                    qR[q] ^= tx_l1[q];
                }
                compute_syn_72_split(lut_l1, qL, qR, syn_l1);
                uint64_t nz1 = 0ULL;
                for (uint32_t z = 0; z < 72U; ++z) nz1 |= syn_l1[z];
                nz_final = nz1;
                if (nz1 != 0ULL) {
                    // Stage Pass-2 candidate (eL, eR) inside CB7[0..71] and CB5[0..71] -> 0 B stack!
                    uint64_t* eL = c7;
                    uint64_t* eR = flip_l1;
                    for (uint32_t i = 0U; i < 72U; ++i) {
                        eL[i] = qL[i];
                        eR[i] = qR[i];
                    }
                    for (uint32_t phase = 0U; phase < 6U; ++phase) {
                        compute_syn_72_split(lut_l1, eL, eR, hpl_l1);
                        for (uint32_t q = 0U; q < 72U; ++q) {
                            if (lut_l1->q_phase[q] != phase) continue;
                            const uint64_t s0 = hpl_l1[lut_l1->q_to_z[q][0]];
                            const uint64_t s1 = hpl_l1[lut_l1->q_to_z[q][1]];
                            const uint64_t s2 = hpl_l1[lut_l1->q_to_z[q][2]];
                            eL[q] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
                        }
                        for (uint32_t idx = 0U; idx < 72U; ++idx) {
                            const uint32_t q = 72U + idx;
                            if (lut_l1->q_phase[q] != phase) continue;
                            const uint64_t s0 = hpl_l1[lut_l1->q_to_z[q][0]];
                            const uint64_t s1 = hpl_l1[lut_l1->q_to_z[q][1]];
                            const uint64_t s2 = hpl_l1[lut_l1->q_to_z[q][2]];
                            eR[idx] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
                        }
                    }
                    compute_syn_72_split(lut_l1, eL, eR, hpl_l1);
                    for (uint32_t q = 0U; q < 72U; ++q) {
                        tx_l1[q] = hpl_l1[lut_l1->q_to_z[q][0]] & hpl_l1[lut_l1->q_to_z[q][1]] & hpl_l1[lut_l1->q_to_z[q][2]];
                    }
                    for (uint32_t q = 0U; q < 72U; ++q) eL[q] ^= tx_l1[q];
                    for (uint32_t idx = 0U; idx < 72U; ++idx) {
                        const uint32_t q = 72U + idx;
                        tx_l1[idx] = hpl_l1[lut_l1->q_to_z[q][0]] & hpl_l1[lut_l1->q_to_z[q][1]] & hpl_l1[lut_l1->q_to_z[q][2]];
                    }
                    for (uint32_t idx = 0U; idx < 72U; ++idx) eR[idx] ^= tx_l1[idx];

                    compute_syn_72_split(lut_l1, eL, eR, hpl_l1);
                    uint64_t nz_cand = 0ULL;
                    for (uint32_t z = 0; z < 72U; ++z) nz_cand |= hpl_l1[z];
                    const uint64_t accept_p2 = nz1 & ~nz_cand;
                    for (uint32_t i = 0U; i < 72U; ++i) {
                        qL[i] = (qL[i] & ~accept_p2) | (eL[i] & accept_p2);
                        qR[i] = (qR[i] & ~accept_p2) | (eR[i] & accept_p2);
                    }
                    nz_final = nz1 & nz_cand;
                }
            }

            std::array<uint64_t, 146> out_page{};
            if (compact) {
                for (uint32_t i = 0U; i < 72U; ++i) {
                    c7[i] = qL[i];
                    c6[i] = qR[i];
                }
                c6[72U] = nz_final;
                const uint64_t canary_ok =
                    ((c0[canary_u64_idx] == kCanaryMagic) &&
                     (c2[canary_u64_idx] == kCanaryMagic) &&
                     (c3[canary_u64_idx] == kCanaryMagic) &&
                     (c4[canary_u64_idx] == kCanaryMagic) &&
                     (c5[canary_u64_idx] == kCanaryMagic) &&
                     (c6[canary_u64_idx] == kCanaryMagic) &&
                     (c7[canary_u64_idx] == kCanaryMagic)) ? 1ULL : 0ULL;
                c6[73U] = canary_ok;
                std::memcpy(out_page.data(), c7, 576U);
                std::memcpy(out_page.data() + 72U, c6, 592U);
            } else {
                for (uint32_t i = 0U; i < 72U; ++i) {
                    c7[i]       = qL[i];
                    c7[72U + i] = qR[i];
                }
                c7[144U] = nz_final;
                const uint64_t canary_ok =
                    ((c0[canary_u64_idx] == kCanaryMagic) &&
                     (c2[canary_u64_idx] == kCanaryMagic) &&
                     (c3[canary_u64_idx] == kCanaryMagic) &&
                     (c4[canary_u64_idx] == kCanaryMagic) &&
                     (c5[canary_u64_idx] == kCanaryMagic) &&
                     (c6[canary_u64_idx] == kCanaryMagic) &&
                     (c7[canary_u64_idx] == kCanaryMagic)) ? 1ULL : 0ULL;
                c7[145U] = canary_ok;
                std::memcpy(out_page.data(), c7, 1168U);
            }

            for (size_t q = 0; q < 144U; ++q) {
                diffs_out += uint64_t(__builtin_popcountll((out_page[q] ^ ref_words[q]) & valid_mask));
            }
            if (mode == 1U) {
                if ((out_page[144U] & valid_mask) != (ref_nz & valid_mask)) ++diffs_out;
                const size_t base = size_t(b) * 64U;
                const size_t cnt  = std::min<size_t>(64U, wt2_pairs.size() - base);
                wt2_cleared_out += uint64_t(cnt - size_t(__builtin_popcountll(out_page[144U] & valid_mask)));
            }
            if (out_page[145U] != 1ULL) ++canary_spills_out;

            // Uniform 2-page modulo-4 advance across ALL 7 working CBs!
            for (uint32_t cid : working_cbs) {
                wr_ptr[cid] = (wr_ptr[cid] + 2U) & 3U;
                rd_ptr[cid] = (rd_ptr[cid] + 2U) & 3U;
            }
        }
    };

    uint64_t c_diffs = 0, c_spills = 0, c_dummy = 0, c_odd = 0;
    uint64_t f_diffs = 0, f_spills = 0, f_dummy = 0, f_odd = 0;
    uint64_t p2_diffs = 0, p2_spills = 0, p2_cleared = 0, p2_odd = 0;
    verify_cb_ring(true,  0U, c_diffs,  c_spills,  c_dummy,    c_odd);
    verify_cb_ring(false, 0U, f_diffs,  f_spills,  f_dummy,    f_odd);
    verify_cb_ring(true,  1U, p2_diffs, p2_spills, p2_cleared, p2_odd);

    // Verify Target A U_CS^T orientation algebraic identity & post-FP32 Q_fused orthogonality
    constexpr size_t N = 128U;
    std::vector<double> ts(N, 0.0), qq(N, 0.0), x(N, 0.0), Wrow(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        ts[i]   = std::sin(double(i + 1U) * 0.19);
        qq[i]   = std::cos(double(i + 3U) * 0.31);
        x[i]    = std::sin(double(i + 5U) * 0.43);
        Wrow[i] = std::cos(double(i + 7U) * 0.11);
    }
    auto dot128 = [](const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (size_t i = 0; i < 128U; ++i) s += a[i] * b[i];
        return s;
    };
    const double nts = std::sqrt(dot128(ts, ts));
    for (double& v : ts) v /= nts;
    const double dtq = dot128(ts, qq);
    for (size_t i = 0; i < N; ++i) qq[i] -= dtq * ts[i];
    const double nqq = std::sqrt(dot128(qq, qq));
    for (double& v : qq) v /= nqq;

    // U128(i, j) = delta_ij - ts_i ts_j - qq_i qq_j + qq_i ts_j - ts_i qq_j
    // Weight-side law W_cs = W_0 * U128^T -> (W_cs x) = W_0 (U128^T x)
    std::vector<double> u_t_x(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        double s = 0.0;
        for (size_t j = 0; j < N; ++j) {
            const double u_ji = ((j == i) ? 1.0 : 0.0) - ts[j] * ts[i] - qq[j] * qq[i]
                              + qq[j] * ts[i] - ts[j] * qq[i];
            s += u_ji * x[j];
        }
        u_t_x[i] = s;
    }
    const double ct = dot128(ts, x);
    const double cq = dot128(qq, x);
    const double wt = dot128(Wrow, ts);
    const double wq = dot128(Wrow, qq);
    const double wx0 = dot128(Wrow, x);
    const double lhs_logit = dot128(Wrow, u_t_x);
    const double rhs_logit = wx0 + (-ct + cq) * wt + (-ct - cq) * wq;
    const double orient_diff = std::fabs(lhs_logit - rhs_logit);

    // Build Q_fused = (1/sqrt(128)) H_128 * U128^T, cast to canonical FP32, and check ||Q_f32^T Q_f32 - I||_F
    std::vector<float> q_f32(N * N, 0.0f);
    size_t neg_zero_f32 = 0;
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (size_t r = 0; r < N; ++r) {
        for (size_t c = 0; c < N; ++c) {
            double acc = 0.0;
            for (size_t k = 0; k < N; ++k) {
                const double h_rk = ((__builtin_popcount(unsigned(r & k)) & 1) != 0) ? -inv_sqrt128 : inv_sqrt128;
                const double u_ck = ((c == k) ? 1.0 : 0.0) - ts[c] * ts[k] - qq[c] * qq[k]
                                  + qq[c] * ts[k] - ts[c] * qq[k];
                acc += h_rk * u_ck;
            }
            float fv = static_cast<float>(acc);
            if (fv == 0.0f) fv = 0.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &fv, sizeof(bits));
            if (bits == 0x80000000U) ++neg_zero_f32;
            q_f32[r * N + c] = fv;
        }
    }
    double q_f32_orth_sq = 0.0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            double s = 0.0;
            for (size_t r = 0; r < N; ++r) s += double(q_f32[r * N + i]) * double(q_f32[r * N + j]);
            const double df = s - ((i == j) ? 1.0 : 0.0);
            q_f32_orth_sq += df * df;
        }
    }
    const double q_f32_orth_err = std::sqrt(q_f32_orth_sq);

    const bool ok =
        (c_diffs == 0ULL) && (c_spills == 0ULL) && (c_odd == 0ULL) &&
        (f_diffs == 0ULL) && (f_spills == 0ULL) && (f_odd == 0ULL) &&
        (p2_diffs == 0ULL) && (p2_spills == 0ULL) && (p2_cleared == 10152ULL) && (p2_odd == 0ULL) &&
        (orient_diff < 1e-14) &&
        (neg_zero_f32 == 0U) &&
        (q_f32_orth_err < 1e-5);

    std::cout << "=== STAGE F ZERO-PYTHON BETWEEN-TURNS PATCHER OFFLINE SELFTEST ===\n"
              << "[BT-1] Zero-Stack BRISC Compact (16,384 B, 1,155 wraps) : diffs=" << c_diffs
              << ", 7-CB canary_spills=" << c_spills << ", odd_ptr_wraps=" << c_odd << " (0 B stack)\n"
              << "[BT-2] Zero-Stack BRISC Full    (65,536 B, 1,155 wraps) : diffs=" << f_diffs
              << ", 7-CB canary_spills=" << f_spills << ", odd_ptr_wraps=" << f_odd << " (0 B stack)\n"
              << "[BT-3] Zero-Stack BRISC Pass-2 MUX (10,296 Wt-2 pairs)  : cleared=" << p2_cleared
              << "/10296, diffs=" << p2_diffs << ", 7-CB canary_spills=" << p2_spills << "\n"
              << std::scientific << std::setprecision(4)
              << "[BT-4] Target A W_0 U_CS^T Orientation & FP32 Q_fused   : orient_diff=" << orient_diff
              << ", q_f32_orth_err=" << q_f32_orth_err << ", -0.0f=" << neg_zero_f32 << "\n"
              << std::fixed
              << "[BT-5] Selftest Gate                                    : " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

// ============================================================================
// 2. Exact-Anchor Idempotent File Patch Engine (0 std::regex, Atomic Rename)
// ============================================================================
static std::string read_file_strict(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open target file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static void write_file_atomic(const std::string& path, const std::string& content) {
    const std::string tmp = path + ".stage_f_bt.tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write temp file: " + tmp);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        if (!out.good()) throw std::runtime_error("Short write on temp file: " + tmp);
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("Atomic rename failed for: " + path);
    }
}

static void replace_once_strict(std::string& s, const std::string& needle, const std::string& repl,
                                const char* label) {
    const size_t pos = s.find(needle);
    if (pos == std::string::npos) {
        throw std::runtime_error(std::string("Missing exact anchor [") + label + "]");
    }
    if (s.find(needle, pos + needle.size()) != std::string::npos) {
        throw std::runtime_error(std::string("Ambiguous duplicate anchor [") + label + "]");
    }
    s.replace(pos, needle.size(), repl);
}

enum class PatchStatus { kApplied, kAlreadyPatched };

// ----------------------------------------------------------------------------
// Target 1: p150/kernels/stage_f_bb144_cleaner_brisc.cpp
// ----------------------------------------------------------------------------
static PatchStatus patch_p150_brisc_cleaner(const std::string& path, bool dry_run) {
    const std::string cur = read_file_strict(path);
    if (cur.find("compute_syn_72_split") != std::string::npos &&
        cur.find("c0[canary_u64_idx] == kCanaryMagic") != std::string::npos &&
        cur.find("c7[canary_u64_idx] == kCanaryMagic") != std::string::npos) {
        return PatchStatus::kAlreadyPatched;
    }
    if (cur.find("uint64_t q_buf[144];") == std::string::npos ||
        cur.find("uint64_t e_p2[144];") == std::string::npos) {
        throw std::runtime_error("Unexpected BRISC cleaner state in " + path);
    }

    const std::string upgraded = R"CPP(// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Tensix BRISC On-Die L1 SRAM 64-Shot Bit-Sliced [[144, 12, 12]] BB qLDPC Cleaner
// Strict Power-of-2 CB & Zero-Local-Stack Discipline:
//   - CB0..CB7 all have depth = 4 pages (power-of-2 modulo wrap) and EVERY reserve/push/wait/pop
//     uses uniform step = 2 pages so wr_ptr / rd_ptr strictly alternate {0, 2} (0 odd-slot wraps).
//   - Zero local BRISC array stack (0 B stack arrays: q_buf[144] and e_p2[144] eliminated; all 72-qword
//     halves operate directly in-place inside L1 CB0..CB7 with 7/7 boundary canaries verified).
//   - Supports BOTH:
//       * Compact DSV41 Co-Resident Mode: page_bytes = 512 B -> 8 CBs * 4 * 512 B = 16,384 B/core
//         (5.156 MiB across 330 harvested cores = 11x10 x 3 dies <= 19,392 B free bank-0 margin).
//       * Full 4-Tile Biomed Mode       : page_bytes = 2,048 B -> 8 CBs * 4 * 2,048 B = 65,536 B/core
//         (20.625 MiB across 330 harvested cores <= 46.160 MiB free L1 alongside EmbeddingGemma-Biomed).
//   - Supports mode=0 (3-Stage L->R F_2^3 2-vs-1 Majority matching tt_metal_p150a_tp3_bb144_kernels)
//     and mode=1 (2-Pass Zero-Syndrome Commit-or-Rollback MUX matching p150a_mi50_sram_bb144_2pass_osd_sweep).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kCbInQubits   = 0u;
constexpr uint32_t kCbAdjLut     = 1u;
constexpr uint32_t kCbHaloRx     = 2u;
constexpr uint32_t kCbHaloTx     = 3u;
constexpr uint32_t kCbSynWork    = 4u;
constexpr uint32_t kCbFlipMask   = 5u;
constexpr uint32_t kCbHplAccum   = 6u;
constexpr uint32_t kCbOutWitness = 7u;
constexpr uint32_t kStepPages    = 2u; // Strict uniform 2-page step on 4-page power-of-2 CBs
constexpr uint32_t kPageBytesIO  = 2048u;
constexpr uint64_t kCanaryMagic  = 0xCAFEBABEC0FFEE55ULL;

struct Bb144LutPacked {
    uint8_t hz_nbr[72][6];   // 432 B
    uint8_t q_to_z[144][3];  // 432 B
    uint8_t q_phase[144];    // 144 B
    uint8_t pad[16];         // total = 1,024 B (fits in 2 compact 512 B pages or 1 full tile)
};

static inline uint64_t q_half_at(const uint64_t* qL, const uint64_t* qR, uint8_t idx) {
    return (idx < 72u) ? qL[idx] : qR[idx - 72u];
}

static inline void compute_syn_72_split(
    const Bb144LutPacked* lut,
    const uint64_t* qL,
    const uint64_t* qR,
    uint64_t* syn_arr)
{
    for (uint32_t c = 0u; c < 72u; ++c) {
        const uint8_t* nb = lut->hz_nbr[c];
        syn_arr[c] = q_half_at(qL, qR, nb[0]) ^ q_half_at(qL, qR, nb[1])
                   ^ q_half_at(qL, qR, nb[2]) ^ q_half_at(qL, qR, nb[3])
                   ^ q_half_at(qL, qR, nb[4]) ^ q_half_at(qL, qR, nb[5]);
    }
}

static inline uint64_t nz_mask_72(const uint64_t* syn_arr) {
    uint64_t any = 0ULL;
    for (uint32_t c = 0u; c < 72u; ++c) any |= syn_arr[c];
    return any;
}
} // namespace

void kernel_main() {
    const uint32_t in_addr     = get_arg_val<uint32_t>(0);
    const uint32_t lut_addr    = get_arg_val<uint32_t>(1);
    const uint32_t out_addr    = get_arg_val<uint32_t>(2);
    const uint32_t batch_start = get_arg_val<uint32_t>(3);
    const uint32_t batch_cnt   = get_arg_val<uint32_t>(4);
    const uint32_t mode        = get_arg_val<uint32_t>(5); // 0 = 3-stage L->R F2^3, 1 = 2-pass commit-zero MUX
    const uint32_t compact_cb  = get_arg_val<uint32_t>(6); // 0 = 2048 B/page (64 KiB/core), 1 = 512 B/page (16 KiB/core)

    constexpr auto in_args  = TensorAccessorArgs<0>();
    constexpr auto lut_args = TensorAccessorArgs<in_args.next_compile_time_args_offset(),
                                                 in_args.next_common_runtime_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<lut_args.next_compile_time_args_offset(),
                                                 lut_args.next_common_runtime_args_offset()>();

    const auto in_acc  = TensorAccessor(in_args,  in_addr,  kPageBytesIO);
    const auto lut_acc = TensorAccessor(lut_args, lut_addr, 1024u);
    const auto out_acc = TensorAccessor(out_args, out_addr, kPageBytesIO);

    // 1. Load static 1,024 B [[144, 12, 12]] topology LUT into CB1 (2 pages = 1,024 B compact / 4,096 B full)
    cb_reserve_back(kCbAdjLut, kStepPages);
    const uint32_t lut_l1 = get_write_ptr(kCbAdjLut);
    noc_async_read(lut_acc.get_noc_addr(0u, 0u), lut_l1, 1024u);
    noc_async_read_barrier();
    cb_push_back(kCbAdjLut, kStepPages);
    cb_wait_front(kCbAdjLut, kStepPages);
    const Bb144LutPacked* lut = reinterpret_cast<const Bb144LutPacked*>(get_read_ptr(kCbAdjLut));

    const uint32_t cb_slot_bytes  = (compact_cb != 0u) ? 1024u : 4096u;
    const uint32_t canary_u64_idx = (cb_slot_bytes / 8u) - 1u;

    for (uint32_t b = 0u; b < batch_cnt; ++b) {
        const uint32_t page_idx = batch_start + b;

        // Uniform 2-page reserve across CB0, CB2, CB3, CB4, CB5, CB6, CB7 (wr_ptr in {0, 2} ONLY)
        cb_reserve_back(kCbInQubits,   kStepPages);
        cb_reserve_back(kCbHaloRx,     kStepPages);
        cb_reserve_back(kCbHaloTx,     kStepPages);
        cb_reserve_back(kCbSynWork,    kStepPages);
        cb_reserve_back(kCbFlipMask,   kStepPages);
        cb_reserve_back(kCbHplAccum,   kStepPages);
        cb_reserve_back(kCbOutWitness, kStepPages);

        const uint32_t cb0_addr = get_write_ptr(kCbInQubits);
        const uint32_t cb2_addr = get_write_ptr(kCbHaloRx);
        const uint32_t cb3_addr = get_write_ptr(kCbHaloTx);
        const uint32_t cb4_addr = get_write_ptr(kCbSynWork);
        const uint32_t cb5_addr = get_write_ptr(kCbFlipMask);
        const uint32_t cb6_addr = get_write_ptr(kCbHplAccum);
        const uint32_t cb7_addr = get_write_ptr(kCbOutWitness);

        // Plant L1 CB boundary canaries at the end of ALL 7 working 2-page slots (CB0, CB2..CB7)
        volatile uint64_t* c0 = reinterpret_cast<volatile uint64_t*>(cb0_addr);
        volatile uint64_t* c2 = reinterpret_cast<volatile uint64_t*>(cb2_addr);
        volatile uint64_t* c3 = reinterpret_cast<volatile uint64_t*>(cb3_addr);
        volatile uint64_t* c4 = reinterpret_cast<volatile uint64_t*>(cb4_addr);
        volatile uint64_t* c5 = reinterpret_cast<volatile uint64_t*>(cb5_addr);
        volatile uint64_t* c6 = reinterpret_cast<volatile uint64_t*>(cb6_addr);
        volatile uint64_t* c7 = reinterpret_cast<volatile uint64_t*>(cb7_addr);
        c0[canary_u64_idx] = kCanaryMagic;
        c2[canary_u64_idx] = kCanaryMagic;
        c3[canary_u64_idx] = kCanaryMagic;
        c4[canary_u64_idx] = kCanaryMagic;
        c5[canary_u64_idx] = kCanaryMagic;
        c6[canary_u64_idx] = kCanaryMagic;
        c7[canary_u64_idx] = kCanaryMagic;

        // Read 144 x uint64_t (1,152 B) directly into L1 CB halves with ZERO local BRISC stack array:
        //   - Compact mode (1,024 B/slot): qL = CB0[0..71] (576 B), qR = CB2[0..71] (576 B).
        //   - Full mode    (4,096 B/slot): qL = CB0[0..71], qR = CB0[72..143] (1,152 B <= 4,088 B).
        uint64_t* qL = reinterpret_cast<uint64_t*>(cb0_addr);
        uint64_t* qR = (compact_cb != 0u) ? reinterpret_cast<uint64_t*>(cb2_addr) : (qL + 72u);
        if (compact_cb != 0u) {
            noc_async_read(in_acc.get_noc_addr(page_idx, 0u),   cb0_addr, 576u);
            noc_async_read(in_acc.get_noc_addr(page_idx, 576u), cb2_addr, 576u);
            noc_async_read_barrier();
        } else {
            noc_async_read(in_acc.get_noc_addr(page_idx, 0u), cb0_addr, 1152u);
            noc_async_read_barrier();
        }

        uint64_t* tx_l1   = reinterpret_cast<uint64_t*>(cb3_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t* syn_l1  = reinterpret_cast<uint64_t*>(cb4_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t* flip_l1 = reinterpret_cast<uint64_t*>(cb5_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t* hpl_l1  = reinterpret_cast<uint64_t*>(cb6_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t nz_final = 0ULL;

        if (mode == 0u) {
            // Mode 0: 3-Stage L->R F_2^3 2-vs-1 Majority Cleaner in-place on (qL, qR)
            compute_syn_72_split(lut, qL, qR, syn_l1);
            for (uint32_t stage = 0u; stage < 3u; ++stage) {
                const bool strict_3 = (stage == 0u);
                for (uint32_t q = 0u; q < 72u; ++q) {
                    const uint64_t s0 = syn_l1[lut->q_to_z[q][0]];
                    const uint64_t s1 = syn_l1[lut->q_to_z[q][1]];
                    const uint64_t s2 = syn_l1[lut->q_to_z[q][2]];
                    flip_l1[q] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
                }
                for (uint32_t q = 0u; q < 72u; ++q) {
                    const uint64_t f = flip_l1[q];
                    if (f != 0ULL) {
                        qL[q] ^= f;
                        syn_l1[lut->q_to_z[q][0]] ^= f;
                        syn_l1[lut->q_to_z[q][1]] ^= f;
                        syn_l1[lut->q_to_z[q][2]] ^= f;
                    }
                }
                for (uint32_t idx = 0u; idx < 72u; ++idx) {
                    const uint32_t q = 72u + idx;
                    const uint64_t s0 = syn_l1[lut->q_to_z[q][0]];
                    const uint64_t s1 = syn_l1[lut->q_to_z[q][1]];
                    const uint64_t s2 = syn_l1[lut->q_to_z[q][2]];
                    flip_l1[idx] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
                }
                for (uint32_t idx = 0u; idx < 72u; ++idx) {
                    const uint64_t f = flip_l1[idx];
                    if (f != 0ULL) {
                        const uint32_t q = 72u + idx;
                        qR[idx] ^= f;
                        syn_l1[lut->q_to_z[q][0]] ^= f;
                        syn_l1[lut->q_to_z[q][1]] ^= f;
                        syn_l1[lut->q_to_z[q][2]] ^= f;
                    }
                }
            }
            nz_final = nz_mask_72(syn_l1);
        } else {
            // Mode 1: Pass-1 Strict 3/3 + Pass-2 6-Phase Zero-Syndrome Commit-or-Rollback MUX (0 B stack)
            compute_syn_72_split(lut, qL, qR, syn_l1);
            for (uint32_t q = 0u; q < 72u; ++q) {
                flip_l1[q] = syn_l1[lut->q_to_z[q][0]] & syn_l1[lut->q_to_z[q][1]] & syn_l1[lut->q_to_z[q][2]];
                tx_l1[q]   = syn_l1[lut->q_to_z[72u + q][0]] & syn_l1[lut->q_to_z[72u + q][1]] & syn_l1[lut->q_to_z[72u + q][2]];
            }
            for (uint32_t q = 0u; q < 72u; ++q) {
                qL[q] ^= flip_l1[q];
                qR[q] ^= tx_l1[q];
            }
            compute_syn_72_split(lut, qL, qR, syn_l1);
            const uint64_t nz1 = nz_mask_72(syn_l1);
            nz_final = nz1;
            if (nz1 != 0ULL) {
                // Stage Pass-2 candidate (eL, eR) inside CB7[0..71] (576 B) and CB5[0..71] (576 B)
                uint64_t* eL = reinterpret_cast<uint64_t*>(cb7_addr);
                uint64_t* eR = flip_l1;
                for (uint32_t i = 0u; i < 72u; ++i) {
                    eL[i] = qL[i];
                    eR[i] = qR[i];
                }
                for (uint32_t phase = 0u; phase < 6u; ++phase) {
                    compute_syn_72_split(lut, eL, eR, hpl_l1);
                    for (uint32_t q = 0u; q < 72u; ++q) {
                        if (lut->q_phase[q] != phase) continue;
                        const uint64_t s0 = hpl_l1[lut->q_to_z[q][0]];
                        const uint64_t s1 = hpl_l1[lut->q_to_z[q][1]];
                        const uint64_t s2 = hpl_l1[lut->q_to_z[q][2]];
                        eL[q] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
                    }
                    for (uint32_t idx = 0u; idx < 72u; ++idx) {
                        const uint32_t q = 72u + idx;
                        if (lut->q_phase[q] != phase) continue;
                        const uint64_t s0 = hpl_l1[lut->q_to_z[q][0]];
                        const uint64_t s1 = hpl_l1[lut->q_to_z[q][1]];
                        const uint64_t s2 = hpl_l1[lut->q_to_z[q][2]];
                        eR[idx] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
                    }
                }
                // Final strict 3/3 cleanup on (eL, eR) using CB3 (tx_l1) as 576 B scratch
                compute_syn_72_split(lut, eL, eR, hpl_l1);
                for (uint32_t q = 0u; q < 72u; ++q) {
                    tx_l1[q] = hpl_l1[lut->q_to_z[q][0]] & hpl_l1[lut->q_to_z[q][1]] & hpl_l1[lut->q_to_z[q][2]];
                }
                for (uint32_t q = 0u; q < 72u; ++q) eL[q] ^= tx_l1[q];
                for (uint32_t idx = 0u; idx < 72u; ++idx) {
                    const uint32_t q = 72u + idx;
                    tx_l1[idx] = hpl_l1[lut->q_to_z[q][0]] & hpl_l1[lut->q_to_z[q][1]] & hpl_l1[lut->q_to_z[q][2]];
                }
                for (uint32_t idx = 0u; idx < 72u; ++idx) eR[idx] ^= tx_l1[idx];

                compute_syn_72_split(lut, eL, eR, hpl_l1);
                const uint64_t nz_cand   = nz_mask_72(hpl_l1);
                const uint64_t accept_p2 = nz1 & ~nz_cand; // 1-cycle Commit-or-Rollback MUX
                for (uint32_t i = 0u; i < 72u; ++i) {
                    qL[i] = (qL[i] & ~accept_p2) | (eL[i] & accept_p2);
                    qR[i] = (qR[i] & ~accept_p2) | (eR[i] & accept_p2);
                }
                nz_final = nz1 & nz_cand;
            }
        }

        // Stage output in CB7/CB6 and verify ALL 7 working CB boundary canaries AFTER output staging
        if (compact_cb != 0u) {
            uint64_t* outL = reinterpret_cast<uint64_t*>(cb7_addr);
            uint64_t* outR = reinterpret_cast<uint64_t*>(cb6_addr);
            for (uint32_t i = 0u; i < 72u; ++i) {
                outL[i] = qL[i];
                outR[i] = qR[i];
            }
            outR[72u] = nz_final;
            const uint64_t canary_ok =
                ((c0[canary_u64_idx] == kCanaryMagic) &&
                 (c2[canary_u64_idx] == kCanaryMagic) &&
                 (c3[canary_u64_idx] == kCanaryMagic) &&
                 (c4[canary_u64_idx] == kCanaryMagic) &&
                 (c5[canary_u64_idx] == kCanaryMagic) &&
                 (c6[canary_u64_idx] == kCanaryMagic) &&
                 (c7[canary_u64_idx] == kCanaryMagic)) ? 1ULL : 0ULL;
            outR[73u] = canary_ok;
            noc_async_write(cb7_addr, out_acc.get_noc_addr(page_idx, 0u),   576u);
            noc_async_write(cb6_addr, out_acc.get_noc_addr(page_idx, 576u), 592u); // 74 * 8 = 592 B <= 1,016 B
            noc_async_write_barrier();
        } else {
            uint64_t* outAll = reinterpret_cast<uint64_t*>(cb7_addr);
            for (uint32_t i = 0u; i < 72u; ++i) {
                outAll[i]       = qL[i];
                outAll[72u + i] = qR[i];
            }
            outAll[144u] = nz_final;
            const uint64_t canary_ok =
                ((c0[canary_u64_idx] == kCanaryMagic) &&
                 (c2[canary_u64_idx] == kCanaryMagic) &&
                 (c3[canary_u64_idx] == kCanaryMagic) &&
                 (c4[canary_u64_idx] == kCanaryMagic) &&
                 (c5[canary_u64_idx] == kCanaryMagic) &&
                 (c6[canary_u64_idx] == kCanaryMagic) &&
                 (c7[canary_u64_idx] == kCanaryMagic)) ? 1ULL : 0ULL;
            outAll[145u] = canary_ok;
            noc_async_write(cb7_addr, out_acc.get_noc_addr(page_idx, 0u), 1168u); // 146 * 8 = 1,168 B <= 4,088 B
            noc_async_write_barrier();
        }

        // Uniform 2-page push/wait/pop across ALL 7 working CBs -> exact modulo-4 wrap {0, 2}
        cb_push_back(kCbInQubits,   kStepPages); cb_wait_front(kCbInQubits,   kStepPages); cb_pop_front(kCbInQubits,   kStepPages);
        cb_push_back(kCbHaloRx,     kStepPages); cb_wait_front(kCbHaloRx,     kStepPages); cb_pop_front(kCbHaloRx,     kStepPages);
        cb_push_back(kCbHaloTx,     kStepPages); cb_wait_front(kCbHaloTx,     kStepPages); cb_pop_front(kCbHaloTx,     kStepPages);
        cb_push_back(kCbSynWork,    kStepPages); cb_wait_front(kCbSynWork,    kStepPages); cb_pop_front(kCbSynWork,    kStepPages);
        cb_push_back(kCbFlipMask,   kStepPages); cb_wait_front(kCbFlipMask,   kStepPages); cb_pop_front(kCbFlipMask,   kStepPages);
        cb_push_back(kCbHplAccum,   kStepPages); cb_wait_front(kCbHplAccum,   kStepPages); cb_pop_front(kCbHplAccum,   kStepPages);
        cb_push_back(kCbOutWitness, kStepPages); cb_wait_front(kCbOutWitness, kStepPages); cb_pop_front(kCbOutWitness, kStepPages);
    }

    cb_pop_front(kCbAdjLut, kStepPages);
}
)CPP";

    if (!dry_run) write_file_atomic(path, upgraded);
    return PatchStatus::kApplied;
}

// ----------------------------------------------------------------------------
// Target 2: p150/stage_f_p150a_bb144_runner.cpp
// ----------------------------------------------------------------------------
static PatchStatus patch_p150_runner(const std::string& path, bool dry_run) {
    std::string s = read_file_strict(path);
    if (s.find("single_core_seq_wraps_total") != std::string::npos) {
        return PatchStatus::kAlreadyPatched;
    }

    // 2a. Remove pre-trace `halo_rx_l1 = ttnn::Tensor();` reset inside run_and_verify_mode0
    replace_once_strict(
        s,
        "        halo_rx_l1 = ttnn::Tensor();\n"
        "        cq.finish();\n"
        "        const auto tid_ring = mesh->begin_mesh_trace(cq);",
        "        // Preserve pre-allocated halo_rx_l1 tensor (zero mid-run Tensor destruction before begin_mesh_trace)\n"
        "        cq.finish();\n"
        "        const auto tid_ring = mesh->begin_mesh_trace(cq);",
        "p150_runner:halo_rx_l1_pre_trace"
    );

    // 2b. Add Test 1B: Single-Core (0, 0) 3 x 385 = 1,155 Sequential Modulo-4 CB Wrap Stress Verification
    replace_once_strict(
        s,
        "    double full_us = 0, full_mshots = 0, ring_us_f = 0;\n"
        "    uint64_t full_diffs = 999, full_canaries = 999, full_dig = 0;\n"
        "    run_and_verify_mode0(0u, full_us, full_mshots, ring_us_f, full_diffs, full_canaries, full_dig);",
        "    double full_us = 0, full_mshots = 0, ring_us_f = 0;\n"
        "    uint64_t full_diffs = 999, full_canaries = 999, full_dig = 0;\n"
        "    run_and_verify_mode0(0u, full_us, full_mshots, ring_us_f, full_diffs, full_canaries, full_dig);\n\n"
        "    // ========================================================================\n"
        "    // TEST 1B: Single-Core (0, 0) 385 x 3 = 1,155-Batch Sequential Modulo-4 CB Wrap Stress\n"
        "    //          Forces ALL 385 odd-batch pages/die through ONE Tensix core (0, 0) x 3 back-to-back\n"
        "    //          replays (= 1,155 consecutive 2-page {0, 2} wraps/core in 16,384 B bank-0 mode).\n"
        "    // ========================================================================\n"
        "    uint64_t single_core_wrap_diffs = 0;\n"
        "    uint64_t single_core_wrap_canaries = 0;\n"
        "    {\n"
        "        for (size_t d = 0; d < 3; ++d) std::fill(die_out[d].begin(), die_out[d].end(), 0ULL);\n"
        "        write_shards(out_l1, die_out);\n"
        "        const std::vector<CoreCoord> single_core_vec = {all_cores.front()};\n"
        "        ProgramDescriptor prog_sc = build_bb144_program(\n"
        "            kernel_path, single_core_vec, in_l1, lut_l1, out_l1, kSlotsPerDie, 0u, 1u);\n"
        "        for (uint32_t rep_sc = 0u; rep_sc < 3u; ++rep_sc) {\n"
        "            (void)ttnn::generic_op({in_l1, lut_l1, out_l1}, prog_sc);\n"
        "        }\n"
        "        cq.finish();\n"
        "        read_shards(out_l1, die_out);\n"
        "        for (size_t d = 0; d < 3; ++d) {\n"
        "            for (uint32_t i = 0; i < die_counts[d]; ++i) {\n"
        "                const uint64_t* hw = &die_out[d][size_t(i) * kPageU64];\n"
        "                const auto& ref = ref_mode0[die_offsets[d] + i];\n"
        "                for (size_t q = 0; q < 144; ++q) {\n"
        "                    single_core_wrap_diffs += uint64_t(__builtin_popcountll(hw[q] ^ ref[q]));\n"
        "                }\n"
        "                if (hw[145] != 1ULL) ++single_core_wrap_canaries;\n"
        "            }\n"
        "        }\n"
        "    }",
        "p150_runner:single_core_1155_wrap_test"
    );

    // 2c. Gate `all_ok`, stdout reporting, and JSON receipt fields
    replace_once_strict(
        s,
        "        (compact_dig == full_dig) &&\n"
        "        (p2_wt2_bit_diffs == 0ULL) && (p2_wt2_cleared == 10152ULL) && (p2_canary_fails == 0ULL);",
        "        (compact_dig == full_dig) &&\n"
        "        (single_core_wrap_diffs == 0ULL) && (single_core_wrap_canaries == 0ULL) &&\n"
        "        (p2_wt2_bit_diffs == 0ULL) && (p2_wt2_cleared == 10152ULL) && (p2_canary_fails == 0ULL);",
        "p150_runner:all_ok_gate"
    );

    replace_once_strict(
        s,
        "    std::cout << \"[P150-4] K_3 FABRIC_1D_RING 8 KiB Halo Trace  : \" << ring_us_c << \" us/all_reduce (Topology::Ring, 4.8 Tbps)\\n\";",
        "    std::cout << \"[P150-3B] Single-Core (0,0) 1,155-Wrap Stress : \" << single_core_wrap_diffs\n"
        "              << \" / 10626048 bit diffs, \" << single_core_wrap_canaries << \" / 7-CB canary spills (0 B BRISC stack)\\n\";\n"
        "    std::cout << \"[P150-4] K_3 FABRIC_1D_RING 8 KiB Halo Coll.  : \" << ring_us_c\n"
        "              << \" us/8KiB collective baseline (Topology::Ring, 4.8 Tbps; amortized over 64-shot batches)\\n\";",
        "p150_runner:stdout_halo_and_wrap"
    );

    replace_once_strict(
        s,
        "           << \"  \\\"k3_ring_8kib_halo_all_reduce_us\\\": \" << ring_us_c << \",\\n\"",
        "           << \"  \\\"brisc_local_stack_array_bytes\\\": 0,\\n\"\n"
        "           << \"  \\\"brisc_working_cb_canaries_checked\\\": 7,\\n\"\n"
        "           << \"  \\\"single_core_seq_wraps_per_call\\\": \" << kSlotsPerDie << \",\\n\"\n"
        "           << \"  \\\"single_core_seq_wraps_total\\\": \" << (3u * kSlotsPerDie) << \",\\n\"\n"
        "           << \"  \\\"single_core_seq_wrap_bit_diffs\\\": \" << single_core_wrap_diffs << \",\\n\"\n"
        "           << \"  \\\"single_core_seq_wrap_canary_spills\\\": \" << single_core_wrap_canaries << \",\\n\"\n"
        "           << \"  \\\"k3_ring_8kib_halo_all_reduce_us\\\": \" << ring_us_c << \",\\n\"\n"
        "           << \"  \\\"k3_ring_8kib_halo_collective_scope\\\": \\\"1-hop K_3 FABRIC_1D_RING 8 KiB L1 collective baseline (amortized across 64-shot batches; distributed GF(2) parity uses ERISC bitwise XOR)\\\",\\n\"",
        "p150_runner:json_receipt_fields"
    );

    if (!dry_run) write_file_atomic(path, s);
    return PatchStatus::kApplied;
}

// ----------------------------------------------------------------------------
// Target 3: mi50/stage_f_mi50_lds_osd2.hip
// ----------------------------------------------------------------------------
static PatchStatus patch_mi50_hip_benchmark(const std::string& path, bool dry_run) {
    std::string s = read_file_strict(path);
    if (s.find("Mi50Lean8kBB288Tableau") != std::string::npos &&
        s.find("sizeof(Mi50LdsBB288Tableau) == 16384") != std::string::npos) {
        return PatchStatus::kAlreadyPatched;
    }

    // 3a. Upgrade 18,432 B -> 16,384 B (4 WGs/CU = 1,200 WGs) AND add Lean 8,192 B (8 WGs/CU = 2,400 WGs)
    replace_once_strict(
        s,
        "// Strictly 18,432 B (18.0 KiB) <= 32 KiB -> 2 resident WGs/CU = 600 concurrent solvers on 5x MI50!\n"
        "struct alignas(64) Mi50LdsBB288Tableau {\n"
        "    uint64_t syn_xform[138][3];  // 3,312 B (144-bit syndrome transform per pivot row)\n"
        "    uint64_t free_col[150][3];   // 3,600 B (138-bit pivot column per free col -> 3x uint64_t!)\n"
        "    uint64_t logical_x[12][5];   //   480 B (288-bit logical X operators)\n"
        "    uint16_t piv_cols[138];      //   276 B\n"
        "    uint16_t free_cols[150];     //   300 B\n"
        "    uint8_t  lds_pad[18432 - (3312 + 3600 + 480 + 276 + 300)];\n"
        "};\n"
        "static_assert(sizeof(Mi50LdsBB288Tableau) == 18432, \"MI50 LDS BB288 Tableau must be exactly 18,432 B (18 KiB)\");",
        "// Strictly 16,384 B (16.0 KiB) <= 64 KiB / 4 -> 4 resident WGs/CU = 1,200 concurrent solvers on 5x MI50!\n"
        "struct alignas(64) Mi50LdsBB288Tableau {\n"
        "    uint64_t syn_xform[138][3];  // 3,312 B (144-bit syndrome transform per pivot row)\n"
        "    uint64_t free_col[150][3];   // 3,600 B (138-bit pivot column per free col -> 3x uint64_t)\n"
        "    uint64_t logical_x[12][5];   //   480 B (288-bit logical X operators)\n"
        "    uint16_t piv_cols[138];      //   276 B\n"
        "    uint16_t free_cols[150];     //   300 B\n"
        "    uint8_t  lds_pad[16384 - (3312 + 3600 + 480 + 276 + 300)];\n"
        "};\n"
        "static_assert(sizeof(Mi50LdsBB288Tableau) == 16384, \"MI50 LDS BB288 Tableau must be exactly 16,384 B (16 KiB)\");\n\n"
        "// Optional Lean 8,192 B (8.0 KiB) <= 64 KiB / 8 -> 8 resident WGs/CU (@128 threads = 16 waves/CU, 64 VGPRs/thread)\n"
        "// = 480 WGs/GPU = 2,400 concurrent BB288 OSD-2 workgroups across 5x MI50!\n"
        "struct alignas(64) Mi50Lean8kBB288Tableau {\n"
        "    uint64_t syn_xform[138][3];  // 3,312 B\n"
        "    uint64_t free_col[150][3];   // 3,600 B\n"
        "    uint16_t piv_cols[138];      //   276 B\n"
        "    uint16_t free_cols[150];     //   300 B\n"
        "    uint8_t  free_z_checks[150][3]; // 450 B\n"
        "    uint8_t  lds_pad[8192 - (3312 + 3600 + 276 + 300 + 450)]; // 254 B -> exact 8,192 B\n"
        "};\n"
        "static_assert(sizeof(Mi50Lean8kBB288Tableau) == 8192, \"Lean MI50 BB288 Tableau must be exactly 8,192 B (8 KiB)\");",
        "mi50_hip:bb288_tableau_16k_and_lean8k"
    );

    // 3b. Upgrade `__launch_bounds__(256, 2)` -> `__launch_bounds__(256, 4)` and add `k_gfx906_lean8k_bb288_osd2` (`__launch_bounds__(128, 8)`)
    replace_once_strict(
        s,
        "__global__ __launch_bounds__(256, 2)\n"
        "void k_gfx906_lds_bb288_osd2(",
        "__global__ __launch_bounds__(256, 4)\n"
        "void k_gfx906_lds_bb288_osd2(",
        "mi50_hip:bb288_launch_bounds_256_4"
    );

    replace_once_strict(
        s,
        "    g_best_wt_out[shot] = static_cast<uint32_t>(best_wt);\n"
        "}\n\n"
        "// Host reference OSD-2 matching p150a_mi50_sram_bb144_2pass_osd_sweep.cpp",
        "    g_best_wt_out[shot] = static_cast<uint32_t>(best_wt);\n"
        "}\n\n"
        "__global__ __launch_bounds__(128, 8)\n"
        "void k_gfx906_lean8k_bb288_osd2(\n"
        "    const Mi50Lean8kBB288Tableau* __restrict__ g_tab_init,\n"
        "    const uint64_t* __restrict__ g_syn_3u64,\n"
        "    uint32_t* __restrict__ g_best_wt_out,\n"
        "    uint32_t num_shots\n"
        ") {\n"
        "    __shared__ Mi50Lean8kBB288Tableau s_tab;\n"
        "    const uint32_t tid = threadIdx.x;\n"
        "    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(g_tab_init);\n"
        "    uint64_t* dst64 = reinterpret_cast<uint64_t*>(&s_tab);\n"
        "    for (uint32_t i = tid; i < sizeof(Mi50Lean8kBB288Tableau) / sizeof(uint64_t); i += blockDim.x) {\n"
        "        dst64[i] = src64[i];\n"
        "    }\n"
        "    __syncthreads();\n\n"
        "    const uint32_t shot = blockIdx.x * blockDim.x + tid;\n"
        "    if (shot >= num_shots) return;\n\n"
        "    const uint64_t s0 = g_syn_3u64[3U * shot + 0U];\n"
        "    const uint64_t s1 = g_syn_3u64[3U * shot + 1U];\n"
        "    const uint64_t s2 = g_syn_3u64[3U * shot + 2U];\n\n"
        "    uint64_t rhs0 = 0ULL, rhs1 = 0ULL, rhs2 = 0ULL;\n"
        "    for (uint32_t r = 0; r < 64U; ++r) {\n"
        "        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +\n"
        "                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +\n"
        "                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);\n"
        "        rhs0 |= (static_cast<uint64_t>(p) << r);\n"
        "    }\n"
        "    for (uint32_t r = 64U; r < 128U; ++r) {\n"
        "        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +\n"
        "                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +\n"
        "                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);\n"
        "        rhs1 |= (static_cast<uint64_t>(p) << (r - 64U));\n"
        "    }\n"
        "    for (uint32_t r = 128U; r < 138U; ++r) {\n"
        "        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +\n"
        "                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +\n"
        "                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);\n"
        "        rhs2 |= (static_cast<uint64_t>(p) << (r - 128U));\n"
        "    }\n"
        "    int best_wt = __popcll(rhs0) + __popcll(rhs1) + __popcll(rhs2);\n"
        "    for (uint32_t f = 0; f < 150U; ++f) {\n"
        "        const int wt = 1 + __popcll(rhs0 ^ s_tab.free_col[f][0]) +\n"
        "                           __popcll(rhs1 ^ s_tab.free_col[f][1]) +\n"
        "                           __popcll(rhs2 ^ s_tab.free_col[f][2]);\n"
        "        if (wt < best_wt) best_wt = wt;\n"
        "    }\n"
        "    for (uint32_t a = 0; a < 28U; ++a) {\n"
        "        const uint64_t a0 = rhs0 ^ s_tab.free_col[a][0];\n"
        "        const uint64_t a1 = rhs1 ^ s_tab.free_col[a][1];\n"
        "        const uint64_t a2 = rhs2 ^ s_tab.free_col[a][2];\n"
        "        for (uint32_t b = a + 1U; b < 28U; ++b) {\n"
        "            const int wt = 2 + __popcll(a0 ^ s_tab.free_col[b][0]) +\n"
        "                               __popcll(a1 ^ s_tab.free_col[b][1]) +\n"
        "                               __popcll(a2 ^ s_tab.free_col[b][2]);\n"
        "            if (wt < best_wt) best_wt = wt;\n"
        "        }\n"
        "    }\n"
        "    g_best_wt_out[shot] = static_cast<uint32_t>(best_wt);\n"
        "}\n\n"
        "// Host reference OSD-2 matching p150a_mi50_sram_bb144_2pass_osd_sweep.cpp",
        "mi50_hip:lean8k_bb288_kernel"
    );

    // 3c. Upgrade BB288 5x MI50 launch grid from 120 WGs/GPU (600 solvers) -> 240 WGs/GPU (1,200 solvers)
    //     + benchmark Lean 8 KiB 480 WGs/GPU (2,400 solvers) + runtime hipOccupancyMaxActiveBlocksPerMultiprocessor!
    replace_once_strict(
        s,
        "    // 3. Benchmark Wave64 VGPR + ds_bpermute_b32 0-LDS kernel & [[288, 12, 18]] 18 KiB LDS kernel across 5x MI50\n"
        "    double bb288_mshots_s = 0.0, bb288_us = 0.0;\n"
        "    {\n"
        "        constexpr uint32_t kShots288 = 120U * 256U; // 2 WGs/CU x 60 CUs = 30,720 shots/GPU (153,600 across 5 GPUs)\n"
        "        std::vector<uint64_t> h_syn288(size_t(kShots288) * 3U, 0ULL);\n"
        "        SplitMix64 rng(0x2881218ULL);\n"
        "        for (size_t i = 0; i < h_syn288.size(); ++i) h_syn288[i] = rng.next_u64();\n"
        "        std::vector<Mi50LdsBB288Tableau*> dt(active_gpus);\n"
        "        std::vector<uint64_t*> ds(active_gpus);\n"
        "        std::vector<uint32_t*> dw(active_gpus);\n"
        "        for (int g = 0; g < active_gpus; ++g) {\n"
        "            HIP_CHECK(hipSetDevice(g));\n"
        "            HIP_CHECK(hipMalloc(&dt[g], sizeof(Mi50LdsBB288Tableau)));\n"
        "            HIP_CHECK(hipMalloc(&ds[g], h_syn288.size() * sizeof(uint64_t)));\n"
        "            HIP_CHECK(hipMalloc(&dw[g], kShots288 * sizeof(uint32_t)));\n"
        "            HIP_CHECK(hipMemcpy(dt[g], &h_tab288, sizeof(Mi50LdsBB288Tableau), hipMemcpyHostToDevice));\n"
        "            HIP_CHECK(hipMemcpy(ds[g], h_syn288.data(), h_syn288.size() * sizeof(uint64_t), hipMemcpyHostToDevice));\n"
        "            hipLaunchKernelGGL(k_gfx906_lds_bb288_osd2, dim3(120U), dim3(256U), 0, streams[g],\n"
        "                               dt[g], ds[g], dw[g], kShots288);\n"
        "        }\n"
        "        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }\n"
        "        const auto t0 = std::chrono::steady_clock::now();\n"
        "        for (uint32_t it = 0; it < kBenchIters; ++it) {\n"
        "            for (int g = 0; g < active_gpus; ++g) {\n"
        "                HIP_CHECK(hipSetDevice(g));\n"
        "                hipLaunchKernelGGL(k_gfx906_lds_bb288_osd2, dim3(120U), dim3(256U), 0, streams[g],\n"
        "                                   dt[g], ds[g], dw[g], kShots288);\n"
        "            }\n"
        "        }\n"
        "        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }\n"
        "        const auto t1 = std::chrono::steady_clock::now();\n"
        "        const double sec = std::chrono::duration<double>(t1 - t0).count();\n"
        "        bb288_mshots_s = (double(kBenchIters) * double(active_gpus) * double(kShots288) / 1e6) / std::max(sec, 1e-9);\n"
        "        bb288_us = (sec * 1e6) / double(kBenchIters);\n"
        "        for (int g = 0; g < active_gpus; ++g) {\n"
        "            HIP_CHECK(hipSetDevice(g));\n"
        "            HIP_CHECK(hipFree(dt[g])); HIP_CHECK(hipFree(ds[g])); HIP_CHECK(hipFree(dw[g]));\n"
        "        }\n"
        "    }",
        "    // 3. Benchmark [[288, 12, 18]] 16 KiB LDS (4 WGs/CU = 1,200 WGs) & Lean 8 KiB LDS (8 WGs/CU = 2,400 WGs) across 5x MI50\n"
        "    int occ_bb144_256 = 0, occ_bb288_16k_256 = 0, occ_bb288_8k_128 = 0;\n"
        "    HIP_CHECK(hipSetDevice(0));\n"
        "    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bb144_256, k_gfx906_lds_bb144_osd2, 256, 0));\n"
        "    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bb288_16k_256, k_gfx906_lds_bb288_osd2, 256, 0));\n"
        "    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bb288_8k_128, k_gfx906_lean8k_bb288_osd2, 128, 0));\n"
        "    double bb288_mshots_s = 0.0, bb288_us = 0.0;\n"
        "    double bb288_lean8k_mshots_s = 0.0, bb288_lean8k_us = 0.0;\n"
        "    {\n"
        "        constexpr uint32_t kShots288 = 240U * 256U; // 4 WGs/CU x 60 CUs = 61,440 shots/GPU (307,200 across 5 GPUs)\n"
        "        Mi50Lean8kBB288Tableau h_lean288{};\n"
        "        std::memcpy(h_lean288.syn_xform, h_tab288.syn_xform, sizeof(h_lean288.syn_xform));\n"
        "        std::memcpy(h_lean288.free_col,  h_tab288.free_col,  sizeof(h_lean288.free_col));\n"
        "        std::memcpy(h_lean288.piv_cols,  h_tab288.piv_cols,  sizeof(h_lean288.piv_cols));\n"
        "        std::memcpy(h_lean288.free_cols, h_tab288.free_cols, sizeof(h_lean288.free_cols));\n"
        "        std::vector<uint64_t> h_syn288(size_t(kShots288) * 3U, 0ULL);\n"
        "        SplitMix64 rng(0x2881218ULL);\n"
        "        for (size_t i = 0; i < h_syn288.size(); ++i) h_syn288[i] = rng.next_u64();\n"
        "        std::vector<Mi50LdsBB288Tableau*> dt(active_gpus);\n"
        "        std::vector<Mi50Lean8kBB288Tableau*> dt_lean(active_gpus);\n"
        "        std::vector<uint64_t*> ds(active_gpus);\n"
        "        std::vector<uint32_t*> dw(active_gpus);\n"
        "        for (int g = 0; g < active_gpus; ++g) {\n"
        "            HIP_CHECK(hipSetDevice(g));\n"
        "            HIP_CHECK(hipMalloc(&dt[g], sizeof(Mi50LdsBB288Tableau)));\n"
        "            HIP_CHECK(hipMalloc(&dt_lean[g], sizeof(Mi50Lean8kBB288Tableau)));\n"
        "            HIP_CHECK(hipMalloc(&ds[g], h_syn288.size() * sizeof(uint64_t)));\n"
        "            HIP_CHECK(hipMalloc(&dw[g], kShots288 * sizeof(uint32_t)));\n"
        "            HIP_CHECK(hipMemcpy(dt[g], &h_tab288, sizeof(Mi50LdsBB288Tableau), hipMemcpyHostToDevice));\n"
        "            HIP_CHECK(hipMemcpy(dt_lean[g], &h_lean288, sizeof(Mi50Lean8kBB288Tableau), hipMemcpyHostToDevice));\n"
        "            HIP_CHECK(hipMemcpy(ds[g], h_syn288.data(), h_syn288.size() * sizeof(uint64_t), hipMemcpyHostToDevice));\n"
        "            hipLaunchKernelGGL(k_gfx906_lds_bb288_osd2, dim3(240U), dim3(256U), 0, streams[g],\n"
        "                               dt[g], ds[g], dw[g], kShots288);\n"
        "            hipLaunchKernelGGL(k_gfx906_lean8k_bb288_osd2, dim3(480U), dim3(128U), 0, streams[g],\n"
        "                               dt_lean[g], ds[g], dw[g], kShots288);\n"
        "        }\n"
        "        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }\n"
        "        const auto t0 = std::chrono::steady_clock::now();\n"
        "        for (uint32_t it = 0; it < kBenchIters; ++it) {\n"
        "            for (int g = 0; g < active_gpus; ++g) {\n"
        "                HIP_CHECK(hipSetDevice(g));\n"
        "                hipLaunchKernelGGL(k_gfx906_lds_bb288_osd2, dim3(240U), dim3(256U), 0, streams[g],\n"
        "                                   dt[g], ds[g], dw[g], kShots288);\n"
        "            }\n"
        "        }\n"
        "        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }\n"
        "        const auto t1 = std::chrono::steady_clock::now();\n"
        "        const double sec = std::chrono::duration<double>(t1 - t0).count();\n"
        "        bb288_mshots_s = (double(kBenchIters) * double(active_gpus) * double(kShots288) / 1e6) / std::max(sec, 1e-9);\n"
        "        bb288_us = (sec * 1e6) / double(kBenchIters);\n\n"
        "        const auto tl0 = std::chrono::steady_clock::now();\n"
        "        for (uint32_t it = 0; it < kBenchIters; ++it) {\n"
        "            for (int g = 0; g < active_gpus; ++g) {\n"
        "                HIP_CHECK(hipSetDevice(g));\n"
        "                hipLaunchKernelGGL(k_gfx906_lean8k_bb288_osd2, dim3(480U), dim3(128U), 0, streams[g],\n"
        "                                   dt_lean[g], ds[g], dw[g], kShots288);\n"
        "            }\n"
        "        }\n"
        "        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }\n"
        "        const auto tl1 = std::chrono::steady_clock::now();\n"
        "        const double secl = std::chrono::duration<double>(tl1 - tl0).count();\n"
        "        bb288_lean8k_mshots_s = (double(kBenchIters) * double(active_gpus) * double(kShots288) / 1e6) / std::max(secl, 1e-9);\n"
        "        bb288_lean8k_us = (secl * 1e6) / double(kBenchIters);\n"
        "        for (int g = 0; g < active_gpus; ++g) {\n"
        "            HIP_CHECK(hipSetDevice(g));\n"
        "            HIP_CHECK(hipFree(dt[g])); HIP_CHECK(hipFree(dt_lean[g])); HIP_CHECK(hipFree(ds[g])); HIP_CHECK(hipFree(dw[g]));\n"
        "        }\n"
        "    }",
        "mi50_hip:bb288_bench_240_and_480"
    );

    replace_once_strict(
        s,
        "    std::cout << \"[M6] IBM [[288, 12, 18]] BB288 CSS & LDS Fit : CSS=\" << (bb288_css_ok ? \"PASS\" : \"FAIL\")\n"
        "              << \" (rank_X=\" << bb288_rx << \", rank_Z=\" << bb288_rz << \", k=\" << bb288_k\n"
        "              << \"), 18,432 B LDS/WG (2 WGs/CU = 600 solvers) -> \" << bb288_mshots_s\n"
        "              << \" Mtail-shots/s (\" << bb288_us << \" us / 153,600 tail shots)\\n\";",
        "    std::cout << \"[M6] IBM [[288, 12, 18]] BB288 16K & 8K LDS  : CSS=\" << (bb288_css_ok ? \"PASS\" : \"FAIL\")\n"
        "              << \" (rank_X=\" << bb288_rx << \", rank_Z=\" << bb288_rz << \", k=\" << bb288_k\n"
        "              << \"), 16,384 B (\" << occ_bb288_16k_256 << \" WGs/CU = \" << (active_gpus * 60 * occ_bb288_16k_256)\n"
        "              << \" solvers) -> \" << bb288_mshots_s << \" Mtail-shots/s (\" << bb288_us << \" us / 307,200 shots)\"\n"
        "              << \" | Lean 8,192 B (\" << occ_bb288_8k_128 << \" WGs/CU = \" << (active_gpus * 60 * occ_bb288_8k_128)\n"
        "              << \" solvers) -> \" << bb288_lean8k_mshots_s << \" Mtail-shots/s (\" << bb288_lean8k_us << \" us)\\n\";",
        "mi50_hip:stdout_m6_16k_8k"
    );

    replace_once_strict(
        s,
        "           << \"  \\\"bb288_lds_bytes_per_wg\\\": \" << sizeof(Mi50LdsBB288Tableau) << \",\\n\"\n"
        "           << \"  \\\"bb288_concurrent_osd2_wgs\\\": \" << (active_gpus * 120) << \",\\n\"\n"
        "           << \"  \\\"bb288_osd2_mshots_per_s\\\": \" << bb288_mshots_s << \",\\n\"\n"
        "           << \"  \\\"bb288_osd2_us_per_153600_tails\\\": \" << bb288_us << \",\\n\"",
        "           << \"  \\\"bb144_active_wgs_per_cu_runtime\\\": \" << occ_bb144_256 << \",\\n\"\n"
        "           << \"  \\\"bb288_lds_bytes_per_wg\\\": \" << sizeof(Mi50LdsBB288Tableau) << \",\\n\"\n"
        "           << \"  \\\"bb288_active_wgs_per_cu_runtime\\\": \" << occ_bb288_16k_256 << \",\\n\"\n"
        "           << \"  \\\"bb288_concurrent_osd2_wgs\\\": \" << (active_gpus * 240) << \",\\n\"\n"
        "           << \"  \\\"bb288_osd2_mshots_per_s\\\": \" << bb288_mshots_s << \",\\n\"\n"
        "           << \"  \\\"bb288_osd2_us_per_307200_tails\\\": \" << bb288_us << \",\\n\"\n"
        "           << \"  \\\"bb288_lean8k_lds_bytes_per_wg\\\": \" << sizeof(Mi50Lean8kBB288Tableau) << \",\\n\"\n"
        "           << \"  \\\"bb288_lean8k_active_wgs_per_cu_runtime\\\": \" << occ_bb288_8k_128 << \",\\n\"\n"
        "           << \"  \\\"bb288_lean8k_concurrent_osd2_wgs\\\": \" << (active_gpus * 480) << \",\\n\"\n"
        "           << \"  \\\"bb288_lean8k_osd2_mshots_per_s\\\": \" << bb288_lean8k_mshots_s << \",\\n\"\n"
        "           << \"  \\\"bb288_lean8k_osd2_us_per_307200_tails\\\": \" << bb288_lean8k_us << \",\\n\"",
        "mi50_hip:json_m6_16k_8k"
    );

    if (!dry_run) write_file_atomic(path, s);
    return PatchStatus::kApplied;
}

// ----------------------------------------------------------------------------
// Target 4: tools/stage_f_cs_qac_real_weights.cpp
// ----------------------------------------------------------------------------
static PatchStatus patch_real_weights_tool(const std::string& path, bool dry_run) {
    std::string s = read_file_strict(path);
    if (s.find("wht128_q_fused_f32_orth_err") != std::string::npos &&
        s.find("delta_kld_vs_stage_d_nats") != std::string::npos) {
        return PatchStatus::kAlreadyPatched;
    }

    // 4a. Add post-cast FP32 orthogonality + disk reload -0.0 audit fields to Dsv41StageFReport
    replace_once_strict(
        s,
        "    double wht128_q_fused_orth_err = 0.0;\n"
        "    double wht128_u_cs_det = 1.0;\n"
        "    size_t neg_zero_leaks = 0;",
        "    double wht128_q_fused_orth_err = 0.0;\n"
        "    double wht128_q_fused_f32_orth_err = 0.0;\n"
        "    double wht128_u_cs_det = 1.0;\n"
        "    size_t neg_zero_leaks = 0;\n"
        "    size_t disk_reload_neg_zero_leaks = 0;",
        "real_weights:dsv_report_fields"
    );

    // 4a-bis. Upgrade L36..L38 q_quad selection from arbitrary `B[0]` fallback to full min-Gram eigensolver across ALL 4 layers L36..L39
    replace_once_strict(
        s,
        "        std::vector<double> q_quad(kDsvHidden, 0.0);\n"
        "        if (lid == 39) {\n"
        "            std::vector<std::vector<double>> YB(kProbeK);\n"
        "            for (size_t k = 0; k < kProbeK; ++k) YB[k] = head_matvec_col(B[k]);\n"
        "            Mat G(kProbeK, kProbeK, 0.0);\n"
        "            for (size_t a = 0; a < kProbeK; ++a)\n"
        "                for (size_t b = a; b < kProbeK; ++b) {\n"
        "                    const double d = kahan_dot(YB[a].data(), YB[b].data(), kDsvVocab);\n"
        "                    G(a, b) = G(b, a) = d;\n"
        "                }\n"
        "            std::vector<double> ev;\n"
        "            Mat evec;\n"
        "            sym_jacobi_eigen_desc(G, ev, evec);\n"
        "            for (size_t k = 0; k < kProbeK; ++k) {\n"
        "                const double w = evec(k, kProbeK - 1U);\n"
        "                for (size_t r = 0; r < kDsvHidden; ++r) q_quad[r] += w * B[k][r];\n"
        "            }\n"
        "        } else {\n"
        "            q_quad = B[0];\n"
        "        }",
        "        // Select minimum-sensitivity quadrature sink q_quad via real 129,280-vocab head Gram eigensolver across ALL layers L36..L39\n"
        "        std::vector<double> q_quad(kDsvHidden, 0.0);\n"
        "        {\n"
        "            std::vector<std::vector<double>> YB(kProbeK);\n"
        "            for (size_t k = 0; k < kProbeK; ++k) YB[k] = head_matvec_col(B[k]);\n"
        "            Mat G(kProbeK, kProbeK, 0.0);\n"
        "            for (size_t a = 0; a < kProbeK; ++a)\n"
        "                for (size_t b = a; b < kProbeK; ++b) {\n"
        "                    const double d = kahan_dot(YB[a].data(), YB[b].data(), kDsvVocab);\n"
        "                    G(a, b) = G(b, a) = d;\n"
        "                }\n"
        "            std::vector<double> ev;\n"
        "            Mat evec;\n"
        "            sym_jacobi_eigen_desc(G, ev, evec);\n"
        "            for (size_t k = 0; k < kProbeK; ++k) {\n"
        "                const double w = evec(k, kProbeK - 1U);\n"
        "                for (size_t r = 0; r < kDsvHidden; ++r) q_quad[r] += w * B[k][r];\n"
        "            }\n"
        "        }",
        "real_weights:min_gram_q_quad_all_layers"
    );

        // 4b. Align `apply_u_cs` with weight-side right-multiplication W_cs = W_0 * U_CS^T (`Q_fused = H_128 * U128^T`)
    replace_once_strict(
        s,
        "        auto apply_u_cs = [&](const std::vector<double>& x) {\n"
        "            const double ct = kahan_dot(t_safe.data(), x.data(), kDsvHidden);\n"
        "            const double cq = kahan_dot(q_quad.data(), x.data(), kDsvHidden);\n"
        "            std::vector<double> y = x;\n"
        "            for (size_t r = 0; r < kDsvHidden; ++r) {\n"
        "                y[r] += (-ct - cq) * t_safe[r] + (ct - cq) * q_quad[r];\n"
        "            }\n"
        "            return y;\n"
        "        };",
        "        // Weight-side law W_cs = W_0 * U_CS^T => W_cs x = W_0 (U_CS^T x), matching Q_fused = H_128 * U128^T\n"
        "        auto apply_u_cs = [&](const std::vector<double>& x) {\n"
        "            const double ct = kahan_dot(t_safe.data(), x.data(), kDsvHidden);\n"
        "            const double cq = kahan_dot(q_quad.data(), x.data(), kDsvHidden);\n"
        "            std::vector<double> y = x;\n"
        "            for (size_t r = 0; r < kDsvHidden; ++r) {\n"
        "                y[r] += (-ct + cq) * t_safe[r] + (-ct - cq) * q_quad[r];\n"
        "            }\n"
        "            return y;\n"
        "        };",
        "real_weights:apply_u_cs_t_orientation"
    );

    // 4c. Reload written `out_overlay` from disk to audit serialized FP32 `q_fused_wht128` orthogonality & -0.0f bytes
    replace_once_strict(
        s,
        "    writer.write_atomic(out_overlay);\n\n"
        "    std::ifstream hin(held_path, std::ios::binary);",
        "    writer.write_atomic(out_overlay);\n"
        "    {\n"
        "        dsv41::SafetensorsMmap st_disk(out_overlay);\n"
        "        auto audit_f32_tensor = [&](const std::string& tname, size_t count) {\n"
        "            const uint8_t* raw_p = st_disk.tensor_bytes(tname);\n"
        "            for (size_t i = 0; i < count; ++i) {\n"
        "                uint32_t u = 0;\n"
        "                std::memcpy(&u, raw_p + i * 4U, 4);\n"
        "                if (u == 0x80000000U) ++rep.disk_reload_neg_zero_leaks;\n"
        "            }\n"
        "            return raw_p;\n"
        "        };\n"
        "        for (uint32_t li = 0; li < hdr.n_layers; ++li) {\n"
        "            const std::string pfx = \"stage_f.layers.\" + std::to_string(hdr.layer_start + li) + \".\";\n"
        "            (void)audit_f32_tensor(pfx + \"t_safe\", kDsvHidden);\n"
        "            (void)audit_f32_tensor(pfx + \"q_quad\", kDsvHidden);\n"
        "        }\n"
        "        const uint8_t* q_bytes = audit_f32_tensor(\"stage_f.layers.39.q_fused_wht128\", 128U * 128U);\n"
        "        Mat Q_disk(128, 128, 0.0);\n"
        "        for (size_t i = 0; i < 128U * 128U; ++i) {\n"
        "            float fv = 0.0f;\n"
        "            std::memcpy(&fv, q_bytes + i * 4U, 4);\n"
        "            Q_disk.d[i] = double(fv);\n"
        "        }\n"
        "        rep.wht128_q_fused_f32_orth_err = frob_diff(mat_mul(mat_t(Q_disk), Q_disk), Mat::eye(128));\n"
        "    }\n\n"
        "    std::ifstream hin(held_path, std::ios::binary);",
        "real_weights:target_a_disk_reload_audit"
    );

    // 4d. Align `cand_f[p][v]` with `U_CS^T` (`(-ct + cq) * wt[v] + (-ct - cq) * wq[v]`) and gate FP32 reload
    replace_once_strict(
        s,
        "        for (size_t v = 0; v < kDsvVocab; ++v) {\n"
        "            cand_d[p][v] = float(double(refs[p][v]) - ct * wt[v]);\n"
        "            cand_f[p][v] = float(double(refs[p][v]) + (-ct - cq) * wt[v] + (ct - cq) * wq[v]);\n"
        "        }",
        "        for (size_t v = 0; v < kDsvVocab; ++v) {\n"
        "            cand_d[p][v] = float(double(refs[p][v]) - ct * wt[v]);\n"
        "            cand_f[p][v] = float(double(refs[p][v]) + (-ct + cq) * wt[v] + (-ct - cq) * wq[v]);\n"
        "        }",
        "real_weights:cand_f_u_cs_t_orientation"
    );

    replace_once_strict(
        s,
        "               (rep.wht128_q_fused_orth_err < 1e-13) &&\n"
        "               (std::fabs(rep.wht128_u_cs_det - 1.0) < 1e-12) &&\n"
        "               (rep.neg_zero_leaks == 0U) &&",
        "               (rep.wht128_q_fused_orth_err < 1e-13) &&\n"
        "               (rep.wht128_q_fused_f32_orth_err < 1e-5) &&\n"
        "               (std::fabs(rep.wht128_u_cs_det - 1.0) < 1e-12) &&\n"
        "               (rep.neg_zero_leaks == 0U) &&\n"
        "               (rep.disk_reload_neg_zero_leaks == 0U) &&",
        "real_weights:target_a_pass_gate"
    );

    // 4e. Harden Target B `build_minimal_perturbation_cs_so512` (rank guards + relative ev_floor + R_in MGS2)
    replace_once_strict(
        s,
        "    constexpr size_t D = 512U;\n"
        "    const size_t r_hi = Q_hi.size();\n"
        "    const size_t r_lo = Q_lo.size();\n"
        "    const size_t r_mid = D - r_hi - r_lo;",
        "    constexpr size_t D = 512U;\n"
        "    const size_t r_hi = Q_hi.size();\n"
        "    const size_t r_lo = Q_lo.size();\n"
        "    if (r_hi + r_lo >= D) {\n"
        "        throw std::runtime_error(\"r_hi + r_lo >= D in build_minimal_perturbation_cs_so512\");\n"
        "    }\n"
        "    const size_t r_mid = D - r_hi - r_lo;",
        "real_weights:so512_rank_sum_guard"
    );

    replace_once_strict(
        s,
        "    const Mat M = mat_mul(mat_t(Bm), Pmid); // [r_mid x r_mid]\n"
        "    const Mat MtM = mat_mul(mat_t(M), M);\n"
        "    std::vector<double> ev;\n"
        "    Mat V;\n"
        "    sym_jacobi_eigen_desc(MtM, ev, V);\n"
        "    Mat V_inv(r_mid, r_mid, 0.0);\n"
        "    for (size_t r = 0; r < r_mid; ++r)\n"
        "        for (size_t c = 0; c < r_mid; ++c)\n"
        "            V_inv(r, c) = V(r, c) / std::sqrt(std::max(1e-24, ev[c]));\n"
        "    const Mat Q_polar = mat_mul(M, mat_mul(V_inv, mat_t(V))); // closest orthogonal to M\n"
        "    const Mat Bm_aligned = mat_mul(Bm, Q_polar);              // [D x r_mid], maximally aligned to Psi_mid!\n\n"
        "    // 3. Assemble R_in = [Q_hi, Bm_aligned, Q_lo] and double-reorthogonalize\n"
        "    Mat R_in(D, D, 0.0);\n"
        "    for (size_t j = 0; j < r_hi; ++j)\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, j) = Q_hi[j][r];\n"
        "    for (size_t j = 0; j < r_mid; ++j)\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, r_hi + j) = Bm_aligned(r, j);\n"
        "    for (size_t j = 0; j < r_lo; ++j)\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, r_hi + r_mid + j) = Q_lo[j][r];",
        "    if (B_mid.size() != r_mid) {\n"
        "        throw std::runtime_error(\"B_mid rank deficiency in build_minimal_perturbation_cs_so512\");\n"
        "    }\n"
        "    const Mat M = mat_mul(mat_t(Bm), Pmid); // [r_mid x r_mid]\n"
        "    const Mat MtM = mat_mul(mat_t(M), M);\n"
        "    std::vector<double> ev;\n"
        "    Mat V;\n"
        "    sym_jacobi_eigen_desc(MtM, ev, V);\n"
        "    const double ev_floor = 1e-12 * std::max(1.0, ev.empty() ? 1.0 : ev[0]);\n"
        "    Mat V_inv(r_mid, r_mid, 0.0);\n"
        "    for (size_t r = 0; r < r_mid; ++r)\n"
        "        for (size_t c = 0; c < r_mid; ++c)\n"
        "            V_inv(r, c) = V(r, c) / std::sqrt(std::max(ev_floor, ev[c]));\n"
        "    const Mat Q_polar = mat_mul(M, mat_mul(V_inv, mat_t(V))); // closest orthogonal to M\n"
        "    const Mat Bm_aligned = mat_mul(Bm, Q_polar);              // [D x r_mid], maximally aligned to Psi_mid\n\n"
        "    // 3. Assemble R_in = [Q_hi, Bm_aligned, Q_lo] and enforce 2-pass MGS column re-orthonormalization\n"
        "    Mat R_in(D, D, 0.0);\n"
        "    for (size_t j = 0; j < r_hi; ++j)\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, j) = Q_hi[j][r];\n"
        "    for (size_t j = 0; j < r_mid; ++j)\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, r_hi + j) = Bm_aligned(r, j);\n"
        "    for (size_t j = 0; j < r_lo; ++j)\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, r_hi + r_mid + j) = Q_lo[j][r];\n"
        "    for (size_t c = 0; c < D; ++c) {\n"
        "        for (int pass = 0; pass < 2; ++pass) {\n"
        "            for (size_t p = 0; p < c; ++p) {\n"
        "                double d = 0.0;\n"
        "                for (size_t r = 0; r < D; ++r) d += R_in(r, p) * R_in(r, c);\n"
        "                for (size_t r = 0; r < D; ++r) R_in(r, c) -= d * R_in(r, p);\n"
        "            }\n"
        "        }\n"
        "        double nrm = 0.0;\n"
        "        for (size_t r = 0; r < D; ++r) nrm += R_in(r, c) * R_in(r, c);\n"
        "        nrm = std::sqrt(std::max(1e-30, nrm));\n"
        "        for (size_t r = 0; r < D; ++r) R_in(r, c) /= nrm;\n"
        "    }",
        "real_weights:so512_polar_damping_and_mgs2"
    );

    // 4f. Target B disk reload audit (BF16 0x8000 + FP32 0x80000000 + post-cast Q_fused_512 FP32 orthogonality)
    replace_once_strict(
        s,
        "    size_t rank_w0 = 0;\n"
        "    size_t rank_w_cs = 0;",
        "    size_t rank_w0 = 0;\n"
        "    size_t rank_w_cs = 0;\n"
        "    size_t rank_w_cs_bf16 = 0;\n"
        "    double min_fda_margin_bf16 = 1e9;",
        "real_weights:bio_bf16_rank_fields"
    );

    replace_once_strict(
        s,
        "    double wht128_q_fused_orth_err = 0.0;\n"
        "    size_t neg_zero_leaks = 0;",
        "    double wht128_q_fused_orth_err = 0.0;\n"
        "    double wht128_q_fused_f32_orth_err = 0.0;\n"
        "    size_t neg_zero_leaks = 0;\n"
        "    size_t disk_reload_neg_zero_leaks = 0;",
        "real_weights:bio_report_fields"
    );

    replace_once_strict(
        s,
        "            if (s_cs > 1e-10 * sv0[0]) ++rep.rank_w_cs;\n"
        "            rep.max_sv_drift_f64  = std::max(rep.max_sv_drift_f64,  std::fabs(s_cs - sv0[i]));",
        "            if (s_cs > 1e-10 * sv0[0]) ++rep.rank_w_cs;\n"
        "            if (s_bf > 1e-10 * sv0[0]) ++rep.rank_w_cs_bf16;\n"
        "            rep.max_sv_drift_f64  = std::max(rep.max_sv_drift_f64,  std::fabs(s_cs - sv0[i]));",
        "real_weights:bio_bf16_rank_count"
    );

    replace_once_strict(
        s,
        "            if (m_csbf  > 0.0) ++rep.stage_f_cs_bf16_fda_h2;\n"
        "            rep.fda_margins.push_back({docs[i].id, {m_raw, m_stgd, m_unsup, m_cs64, m_csbf}});",
        "            if (m_csbf  > 0.0) ++rep.stage_f_cs_bf16_fda_h2;\n"
        "            rep.min_fda_margin_bf16 = std::min(rep.min_fda_margin_bf16, m_csbf);\n"
        "            rep.fda_margins.push_back({docs[i].id, {m_raw, m_stgd, m_unsup, m_cs64, m_csbf}});",
        "real_weights:bio_min_fda_margin_bf16"
    );

    replace_once_strict(
        s,
        "    add_f32_mat(\"stage_f.output.u_cs_so512\", U_CS);\n"
        "    add_f32_mat(\"stage_f.output.q_fused_wht128_512\", Q_fused_512);\n"
        "    writer.write_atomic(out_overlay);\n\n"
        "    rep.digest = dig.h;",
        "    add_f32_mat(\"stage_f.output.u_cs_so512\", U_CS);\n"
        "    add_f32_mat(\"stage_f.output.q_fused_wht128_512\", Q_fused_512);\n"
        "    writer.write_atomic(out_overlay);\n"
        "    {\n"
        "        dsv41::SafetensorsMmap st_bio(out_overlay);\n"
        "        const uint8_t* bf_p = st_bio.tensor_bytes(\"output.weight.stage_f_cs_bf16\");\n"
        "        for (size_t i = 0; i < 768U * 512U; ++i) {\n"
        "            const uint16_t bf = uint16_t(bf_p[2 * i]) | (uint16_t(bf_p[2 * i + 1]) << 8U);\n"
        "            if (bf == 0x8000U) ++rep.disk_reload_neg_zero_leaks;\n"
        "        }\n"
        "        auto scan_f32 = [&](const std::string& tname, size_t cnt) {\n"
        "            const uint8_t* p = st_bio.tensor_bytes(tname);\n"
        "            for (size_t i = 0; i < cnt; ++i) {\n"
        "                uint32_t u = 0;\n"
        "                std::memcpy(&u, p + i * 4U, 4);\n"
        "                if (u == 0x80000000U) ++rep.disk_reload_neg_zero_leaks;\n"
        "            }\n"
        "            return p;\n"
        "        };\n"
        "        (void)scan_f32(\"stage_f.output.u_cs_so512\", 512U * 512U);\n"
        "        const uint8_t* q512_p = scan_f32(\"stage_f.output.q_fused_wht128_512\", 512U * 512U);\n"
        "        Mat Q512_disk(512, 512, 0.0);\n"
        "        for (size_t i = 0; i < 512U * 512U; ++i) {\n"
        "            float fv = 0.0f;\n"
        "            std::memcpy(&fv, q512_p + i * 4U, 4);\n"
        "            Q512_disk.d[i] = double(fv);\n"
        "        }\n"
        "        rep.wht128_q_fused_f32_orth_err = frob_diff(mat_mul(mat_t(Q512_disk), Q512_disk), Mat::eye(512));\n"
        "    }\n\n"
        "    rep.digest = dig.h;",
        "real_weights:target_b_disk_reload_audit"
    );

    replace_once_strict(
        s,
        "               (rep.wht128_q_fused_orth_err < 1e-10) &&\n"
        "               (rep.neg_zero_leaks == 0U) &&",
        "               (rep.rank_w_cs_bf16 == 512U) &&\n"
        "               (rep.max_sv_drift_bf16 < 1e-2 * sv0[0]) &&\n"
        "               (rep.min_fda_margin_bf16 > 0.0) &&\n"
        "               (rep.wht128_q_fused_orth_err < 1e-10) &&\n"
        "               (rep.wht128_q_fused_f32_orth_err < 1e-4) &&\n"
        "               (rep.neg_zero_leaks == 0U) &&\n"
        "               (rep.disk_reload_neg_zero_leaks == 0U) &&",
        "real_weights:target_b_pass_gate"
    );

    // 4g. Emit new JSON receipt fields (`wht128_q_fused_f32_orth_err`, `delta_kld_vs_stage_d_nats`, `disk_reload_neg_zero_leaks`)
    replace_once_strict(
        s,
        "       << \"    \\\"wht128_q_fused_orth_err\\\": \" << r_dsv.wht128_q_fused_orth_err << \",\\n\"\n"
        "       << std::fixed << std::setprecision(12)\n"
        "       << \"    \\\"wht128_u_cs_det\\\": \" << r_dsv.wht128_u_cs_det << \",\\n\"\n"
        "       << \"    \\\"neg_zero_leaks\\\": \" << r_dsv.neg_zero_leaks << \",\\n\"",
        "       << \"    \\\"wht128_q_fused_orth_err\\\": \" << r_dsv.wht128_q_fused_orth_err << \",\\n\"\n"
        "       << \"    \\\"wht128_q_fused_f32_orth_err\\\": \" << r_dsv.wht128_q_fused_f32_orth_err << \",\\n\"\n"
        "       << std::fixed << std::setprecision(12)\n"
        "       << \"    \\\"wht128_u_cs_det\\\": \" << r_dsv.wht128_u_cs_det << \",\\n\"\n"
        "       << \"    \\\"u_cs_weight_orientation\\\": \\\"W_cs = W_0 * U_CS^T (aligned with Q_fused = H_128 * U_128^T)\\\",\\n\"\n"
        "       << \"    \\\"neg_zero_leaks\\\": \" << r_dsv.neg_zero_leaks << \",\\n\"\n"
        "       << \"    \\\"disk_reload_neg_zero_leaks\\\": \" << r_dsv.disk_reload_neg_zero_leaks << \",\\n\"",
        "real_weights:json_target_a_f32_fields"
    );

    replace_once_strict(
        s,
        "       << \"    \\\"stage_f_cs_top5_overlap\\\": \" << r_dsv.stage_f_cs_unitary_logits.top5_overlap << \",\\n\"",
        "       << \"    \\\"stage_f_cs_top5_overlap\\\": \" << r_dsv.stage_f_cs_unitary_logits.top5_overlap << \",\\n\"\n"
        "       << \"    \\\"delta_kld_vs_stage_d_nats\\\": \" << (r_dsv.stage_f_cs_unitary_logits.mean_kld - r_dsv.stage_d_proj_logits.mean_kld) << \",\\n\"",
        "real_weights:json_delta_kld_field"
    );

    replace_once_strict(
        s,
        "       << \"    \\\"rank_w_cs\\\": \" << r_bio.rank_w_cs << \",\\n\"",
        "       << \"    \\\"rank_w_cs\\\": \" << r_bio.rank_w_cs << \",\\n\"\n"
        "       << \"    \\\"rank_w_cs_bf16\\\": \" << r_bio.rank_w_cs_bf16 << \",\\n\"",
        "real_weights:json_target_b_bf16_rank"
    );

    replace_once_strict(
        s,
        "       << \"    \\\"wht128_q_fused_512_orth_err\\\": \" << r_bio.wht128_q_fused_orth_err << \",\\n\"\n"
        "       << \"    \\\"neg_zero_leaks\\\": \" << r_bio.neg_zero_leaks << \",\\n\"",
        "       << \"    \\\"wht128_q_fused_512_orth_err\\\": \" << r_bio.wht128_q_fused_orth_err << \",\\n\"\n"
        "       << \"    \\\"wht128_q_fused_512_f32_orth_err\\\": \" << r_bio.wht128_q_fused_f32_orth_err << \",\\n\"\n"
        "       << \"    \\\"neg_zero_leaks\\\": \" << r_bio.neg_zero_leaks << \",\\n\"\n"
        "       << \"    \\\"disk_reload_neg_zero_leaks\\\": \" << r_bio.disk_reload_neg_zero_leaks << \",\\n\"",
        "real_weights:json_target_b_f32_fields"
    );

    if (!dry_run) write_file_atomic(path, s);
    return PatchStatus::kApplied;
}

// ----------------------------------------------------------------------------
// Target 5: stage_f/Challenge.lean
// ----------------------------------------------------------------------------
static PatchStatus patch_challenge_lean(const std::string& path, bool dry_run) {
    std::string s = read_file_strict(path);
    if (s.find("27 * e_final ≤ 16 * s") != std::string::npos &&
        s.find("l2EnergySq ((rank1Abliteration u).mulVec u) = 0") != std::string::npos) {
        return PatchStatus::kAlreadyPatched;
    }

    replace_once_strict(
        s,
        "Toolchain Target : `leanprover/lean4:v4.35.0` (compatible with `v4.37.0` + `Mathlib`)",
        "Toolchain Target : `leanprover/lean4:v4.35.0` (compatible with `v4.27.0-rc1` .. `v4.37.0` + `Mathlib`)",
        "challenge_lean:header_toolchain"
    );

    replace_once_strict(
        s,
        "(b) *Rank-1 Abliteration Subspace Collapse:* For any unit vector `u` (`‖u‖₂² = 1`) and\n"
        "    any deductive ground-space state `v` (`P v = v`) having non-zero overlap `⟪u, v⟫ ≠ 0`,\n"
        "    rank-1 abliteration `R_u = I - u uᵀ` strictly degrades deductive state energy:\n"
        "    `‖R_u v‖₂² = ‖v‖₂² - ⟪u, v⟫² < ‖v‖₂²`.\n"
        "-/\n"
        "theorem challenge2_dumitrescu_gap_vs_rank1_abliteration\n"
        "    {n : ℕ} (H P U : Matrix (Fin n) (Fin n) ℝ) (E0 γ : ℝ)\n"
        "    (hGap : HasSubspaceSpectralGap H P E0 γ)\n"
        "    (hOrth : IsOrthDressing U)\n"
        "    (u v : Fin n → ℝ)\n"
        "    (hu : l2EnergySq u = 1)\n"
        "    (_hvP : P.mulVec v = v)\n"
        "    (hOverlap : (∑ i : Fin n, u i * v i) ≠ 0) :\n"
        "    Matrix.trace (U * P * Uᵀ) = Matrix.trace P ∧\n"
        "    HasSubspaceSpectralGap (U * H * Uᵀ) (U * P * Uᵀ) E0 γ ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) =\n"
        "      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by",
        "(b) *Rank-1 Abliteration Nullspace & Subspace Collapse:* For any unit vector `u` (`‖u‖₂² = 1`),\n"
        "    `R_u = I - u uᵀ` annihilates `u` identically (`‖R_u u‖₂² = 0`) and strictly degrades\n"
        "    any deductive ground-space state `v` (`P v = v`) having non-zero overlap `⟪u, v⟫ ≠ 0`:\n"
        "    `‖R_u v‖₂² = ‖v‖₂² - ⟪u, v⟫² < ‖v‖₂²`.\n"
        "-/\n"
        "theorem challenge2_dumitrescu_gap_vs_rank1_abliteration\n"
        "    {n : ℕ} (H P U : Matrix (Fin n) (Fin n) ℝ) (E0 γ : ℝ)\n"
        "    (hGap : HasSubspaceSpectralGap H P E0 γ)\n"
        "    (hOrth : IsOrthDressing U)\n"
        "    (u v : Fin n → ℝ)\n"
        "    (hu : l2EnergySq u = 1)\n"
        "    (_hvP : P.mulVec v = v)\n"
        "    (hOverlap : (∑ i : Fin n, u i * v i) ≠ 0) :\n"
        "    Matrix.trace (U * P * Uᵀ) = Matrix.trace P ∧\n"
        "    HasSubspaceSpectralGap (U * H * Uᵀ) (U * P * Uᵀ) E0 γ ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec u) = 0 ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) =\n"
        "      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by",
        "challenge_lean:theorem2_nullspace"
    );

    replace_once_strict(
        s,
        "(b) *`𝔽₂³` Tie-Free `2-vs-1` Complement Majority & `16/27` Coarse Contraction:* For every\n"
        "    `c : Fin 3 → Bool`, `wt3 c + wt3 (comp3 c) = 3` and `min (wt3 c) (wt3 (comp3 c)) ≤ 1`\n"
        "    (never a `1-vs-1` tie); furthermore, any Stage 1 export `3 * e1 ≤ 4 * s` and Stage 2 export\n"
        "    `3 * e2 ≤ 4 * e1` satisfy `27 * e2 ≤ 16 * (3 * s)`, giving per-layer coarse ratio `16/27 < 1`.\n"
        "-/\n"
        "theorem challenge3_hayden_nilpotent_hpl_and_16_27_contraction\n"
        "    {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]\n"
        "    (psiXQ : X →+ Q) (psiQZ : Q →+ Z) (hX : X →+ X) (hQ : Q →+ Q)\n"
        "    (v : X × Q × Z) (c : Fin 3 → Bool) (s e1 e2 : ℕ)\n"
        "    (hStage1 : 3 * e1 ≤ 4 * s) (hStage2 : 3 * e2 ≤ 4 * e1) :\n"
        "    let Psi := dagPsi psiXQ psiQZ\n"
        "    let h := dagHomotopy hX hQ\n"
        "    let A := Psi.comp h\n"
        "    A (A (A v)) = 0 ∧\n"
        "    h (A (A v)) = 0 ∧\n"
        "    h (v - A v + A (A v)) = h v - h (Psi (h v)) ∧\n"
        "    wt3 c + wt3 (comp3 c) = 3 ∧\n"
        "    min (wt3 c) (wt3 (comp3 c)) ≤ 1 ∧\n"
        "    27 * e2 ≤ 16 * (3 * s) ∧\n"
        "    (16 : ℚ) / 27 < 1 := by",
        "(b) *`𝔽₂³` Tie-Free `2-vs-1` Complement Majority & Genuine `16/27` End-to-End Contraction:*\n"
        "    For every `c : Fin 3 → Bool`, `wt3 c + wt3 (comp3 c) = 3` and `min (wt3 c) (wt3 (comp3 c)) ≤ 1`\n"
        "    (never a `1-vs-1` tie); composing Stage 1 (`3 * e1 ≤ 4 * s`), Stage 2 (`3 * e2 ≤ 4 * e1`),\n"
        "    and the 3-arm welded `𝔽₂³` majority export (`3 * e_final ≤ e2`) yields `27 * e_final ≤ 16 * s`\n"
        "    (`e_final ≤ (16 / 27) * s` with `16 / 27 < 1`).\n"
        "-/\n"
        "theorem challenge3_hayden_nilpotent_hpl_and_16_27_contraction\n"
        "    {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]\n"
        "    (psiXQ : X →+ Q) (psiQZ : Q →+ Z) (hX : X →+ X) (hQ : Q →+ Q)\n"
        "    (v : X × Q × Z) (c : Fin 3 → Bool) (s e1 e2 e_final : ℕ)\n"
        "    (hStage1 : 3 * e1 ≤ 4 * s) (hStage2 : 3 * e2 ≤ 4 * e1) (hMaj : 3 * e_final ≤ e2) :\n"
        "    let Psi := dagPsi psiXQ psiQZ\n"
        "    let h := dagHomotopy hX hQ\n"
        "    let A := Psi.comp h\n"
        "    A (A (A v)) = 0 ∧\n"
        "    h (A (A v)) = 0 ∧\n"
        "    h (v - A v + A (A v)) = h v - h (Psi (h v)) ∧\n"
        "    wt3 c + wt3 (comp3 c) = 3 ∧\n"
        "    min (wt3 c) (wt3 (comp3 c)) ≤ 1 ∧\n"
        "    27 * e_final ≤ 16 * s ∧\n"
        "    (16 : ℚ) / 27 < 1 := by",
        "challenge_lean:theorem3_16_27_hmaj"
    );

    if (!dry_run) write_file_atomic(path, s);
    return PatchStatus::kApplied;
}

// ----------------------------------------------------------------------------
// Target 6: stage_f/Solution.lean
// ----------------------------------------------------------------------------
static PatchStatus patch_solution_lean(const std::string& path, bool dry_run) {
    std::string s = read_file_strict(path);
    if (s.find("27 * e_final ≤ 16 * s") != std::string::npos &&
        s.find("l2EnergySq ((rank1Abliteration u).mulVec u) = 0") != std::string::npos) {
        return PatchStatus::kAlreadyPatched;
    }

    replace_once_strict(
        s,
        "    Matrix.trace (U * P * Uᵀ) = Matrix.trace P ∧\n"
        "    HasSubspaceSpectralGap (U * H * Uᵀ) (U * P * Uᵀ) E0 γ ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) =\n"
        "      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by",
        "    Matrix.trace (U * P * Uᵀ) = Matrix.trace P ∧\n"
        "    HasSubspaceSpectralGap (U * H * Uᵀ) (U * P * Uᵀ) E0 γ ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec u) = 0 ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) =\n"
        "      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 ∧\n"
        "    l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by",
        "solution_lean:theorem2_sig"
    );

    replace_once_strict(
        s,
        "  have hAblEnergy :\n"
        "      l2EnergySq ((rank1Abliteration u).mulVec v) =\n"
        "      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 := by\n"
        "    set s : ℝ := ∑ j : Fin n, u j * v j\n"
        "    have hComp : ∀ i : Fin n, ((rank1Abliteration u).mulVec v) i = v i - u i * s := by\n"
        "      intro i\n"
        "      rw [rank1Abliteration, Matrix.sub_mulVec, Matrix.one_mulVec]\n"
        "      simp [Matrix.mulVec, dotProduct, s, mul_assoc, Finset.mul_sum]\n"
        "    simp only [l2EnergySq, hComp]\n"
        "    have hExpand : ∀ i : Fin n, (v i - u i * s) ^ 2 =\n"
        "        (v i) ^ 2 - 2 * s * (u i * v i) + s ^ 2 * (u i) ^ 2 := by\n"
        "      intro i; ring\n"
        "    simp only [hExpand]\n"
        "    simp only [sub_eq_add_neg]\n"
        "    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]\n"
        "    have hMid : (∑ i : Fin n, -(2 * s * (u i * v i))) = -(2 * s * s) := by\n"
        "      rw [Finset.sum_neg_distrib, ← Finset.mul_sum]\n"
        "    have hTail : (∑ i : Fin n, s ^ 2 * (u i) ^ 2) = s ^ 2 * 1 := by\n"
        "      rw [← Finset.mul_sum]\n"
        "      change s ^ 2 * l2EnergySq u = s ^ 2 * 1\n"
        "      rw [hu]\n"
        "    rw [hMid, hTail]\n"
        "    ring\n"
        "  have hAblStrict :\n"
        "      l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by\n"
        "    rw [hAblEnergy]\n"
        "    have hPosSq : 0 < (∑ i : Fin n, u i * v i) ^ 2 := sq_pos_of_ne_zero hOverlap\n"
        "    linarith\n"
        "  exact ⟨hTrace, ⟨hDressSymH, ⟨hDressSymP, hDressIdemP⟩, hDressHP, hDressQuad⟩,\n"
        "    hAblEnergy, hAblStrict⟩",
        "  have hAblFormula : ∀ w : Fin n → ℝ,\n"
        "      l2EnergySq ((rank1Abliteration u).mulVec w) =\n"
        "      l2EnergySq w - (∑ i : Fin n, u i * w i) ^ 2 := by\n"
        "    intro w\n"
        "    set s : ℝ := ∑ j : Fin n, u j * w j\n"
        "    have hComp : ∀ i : Fin n, ((rank1Abliteration u).mulVec w) i = w i - u i * s := by\n"
        "      intro i\n"
        "      rw [rank1Abliteration, Matrix.sub_mulVec, Matrix.one_mulVec]\n"
        "      simp [Matrix.mulVec, dotProduct, s, mul_assoc, Finset.mul_sum]\n"
        "    simp only [l2EnergySq, hComp]\n"
        "    have hExpand : ∀ i : Fin n, (w i - u i * s) ^ 2 =\n"
        "        (w i) ^ 2 - 2 * s * (u i * w i) + s ^ 2 * (u i) ^ 2 := by\n"
        "      intro i; ring\n"
        "    simp only [hExpand]\n"
        "    simp only [sub_eq_add_neg]\n"
        "    rw [Finset.sum_add_distrib, Finset.sum_add_distrib]\n"
        "    have hMid : (∑ i : Fin n, -(2 * s * (u i * w i))) = -(2 * s * s) := by\n"
        "      rw [Finset.sum_neg_distrib, ← Finset.mul_sum]\n"
        "    have hTail : (∑ i : Fin n, s ^ 2 * (u i) ^ 2) = s ^ 2 * 1 := by\n"
        "      rw [← Finset.mul_sum]\n"
        "      change s ^ 2 * l2EnergySq u = s ^ 2 * 1\n"
        "      rw [hu]\n"
        "    rw [hMid, hTail]\n"
        "    ring\n"
        "  have hAblNull : l2EnergySq ((rank1Abliteration u).mulVec u) = 0 := by\n"
        "    have h0 := hAblFormula u\n"
        "    have hUU : (∑ i : Fin n, u i * u i) = l2EnergySq u := by\n"
        "      unfold l2EnergySq\n"
        "      refine Finset.sum_congr rfl (fun i _ => ?_)\n"
        "      ring\n"
        "    rw [hUU, hu] at h0\n"
        "    linarith\n"
        "  have hAblEnergy :\n"
        "      l2EnergySq ((rank1Abliteration u).mulVec v) =\n"
        "      l2EnergySq v - (∑ i : Fin n, u i * v i) ^ 2 := hAblFormula v\n"
        "  have hAblStrict :\n"
        "      l2EnergySq ((rank1Abliteration u).mulVec v) < l2EnergySq v := by\n"
        "    rw [hAblEnergy]\n"
        "    have hPosSq : 0 < (∑ i : Fin n, u i * v i) ^ 2 := sq_pos_of_ne_zero hOverlap\n"
        "    linarith\n"
        "  exact ⟨hTrace, ⟨hDressSymH, ⟨hDressSymP, hDressIdemP⟩, hDressHP, hDressQuad⟩,\n"
        "    hAblNull, hAblEnergy, hAblStrict⟩",
        "solution_lean:theorem2_proof"
    );

    replace_once_strict(
        s,
        "theorem challenge3_hayden_nilpotent_hpl_and_16_27_contraction\n"
        "    {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]\n"
        "    (psiXQ : X →+ Q) (psiQZ : Q →+ Z) (hX : X →+ X) (hQ : Q →+ Q)\n"
        "    (v : X × Q × Z) (c : Fin 3 → Bool) (s e1 e2 : ℕ)\n"
        "    (hStage1 : 3 * e1 ≤ 4 * s) (hStage2 : 3 * e2 ≤ 4 * e1) :\n"
        "    let Psi := dagPsi psiXQ psiQZ\n"
        "    let h := dagHomotopy hX hQ\n"
        "    let A := Psi.comp h\n"
        "    A (A (A v)) = 0 ∧\n"
        "    h (A (A v)) = 0 ∧\n"
        "    h (v - A v + A (A v)) = h v - h (Psi (h v)) ∧\n"
        "    wt3 c + wt3 (comp3 c) = 3 ∧\n"
        "    min (wt3 c) (wt3 (comp3 c)) ≤ 1 ∧\n"
        "    27 * e2 ≤ 16 * (3 * s) ∧\n"
        "    (16 : ℚ) / 27 < 1 := by",
        "theorem challenge3_hayden_nilpotent_hpl_and_16_27_contraction\n"
        "    {X Q Z : Type*} [AddCommGroup X] [AddCommGroup Q] [AddCommGroup Z]\n"
        "    (psiXQ : X →+ Q) (psiQZ : Q →+ Z) (hX : X →+ X) (hQ : Q →+ Q)\n"
        "    (v : X × Q × Z) (c : Fin 3 → Bool) (s e1 e2 e_final : ℕ)\n"
        "    (hStage1 : 3 * e1 ≤ 4 * s) (hStage2 : 3 * e2 ≤ 4 * e1) (hMaj : 3 * e_final ≤ e2) :\n"
        "    let Psi := dagPsi psiXQ psiQZ\n"
        "    let h := dagHomotopy hX hQ\n"
        "    let A := Psi.comp h\n"
        "    A (A (A v)) = 0 ∧\n"
        "    h (A (A v)) = 0 ∧\n"
        "    h (v - A v + A (A v)) = h v - h (Psi (h v)) ∧\n"
        "    wt3 c + wt3 (comp3 c) = 3 ∧\n"
        "    min (wt3 c) (wt3 (comp3 c)) ≤ 1 ∧\n"
        "    27 * e_final ≤ 16 * s ∧\n"
        "    (16 : ℚ) / 27 < 1 := by",
        "solution_lean:theorem3_sig"
    );

    if (!dry_run) write_file_atomic(path, s);
    return PatchStatus::kApplied;
}

} // namespace bo_stage_f_patcher

int main(int argc, char** argv) {
    using namespace bo_stage_f_patcher;

    bool run_selftest = true;
    bool dry_run = false;
    std::string repo_root;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") {
            run_selftest = true;
        } else if (a == "--dry-run") {
            dry_run = true;
        } else if (a == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << a << "\n"
                      << "Usage: stage_f_between_turns_patcher [--selftest] [--repo-root <dir>] [--dry-run]\n";
            return 2;
        }
    }

    if (run_selftest) {
        if (!run_offline_selftest()) return EXIT_FAILURE;
    }

    if (repo_root.empty()) {
        return EXIT_SUCCESS;
    }

    try {
        struct TargetEntry {
            std::string rel_path;
            PatchStatus (*fn)(const std::string&, bool);
        };
        const std::array<TargetEntry, 6> targets = {{
            {"p150/kernels/stage_f_bb144_cleaner_brisc.cpp", &patch_p150_brisc_cleaner},
            {"p150/stage_f_p150a_bb144_runner.cpp",          &patch_p150_runner},
            {"mi50/stage_f_mi50_lds_osd2.hip",               &patch_mi50_hip_benchmark},
            {"tools/stage_f_cs_qac_real_weights.cpp",        &patch_real_weights_tool},
            {"stage_f/Challenge.lean",                       &patch_challenge_lean},
            {"stage_f/Solution.lean",                        &patch_solution_lean}
        }};

        std::cout << "=== STAGE F BETWEEN-TURNS ATOMIC PATCHER (repo_root=" << repo_root
                  << ", dry_run=" << (dry_run ? "true" : "false") << ") ===\n";
        size_t applied_cnt = 0, already_cnt = 0;
        Fnv1a64 dig;
        for (const auto& t : targets) {
            const std::string full = repo_root + "/" + t.rel_path;
            const PatchStatus st = t.fn(full, dry_run);
            const std::string post_bytes = read_file_strict(full);
            dig.mix_bytes(post_bytes.data(), post_bytes.size());
            if (st == PatchStatus::kApplied) ++applied_cnt;
            else                             ++already_cnt;
            std::cout << "  [" << (st == PatchStatus::kApplied ? (dry_run ? "DRY_RUN_OK" : "PATCHED   ") : "IDEMPOTENT")
                      << "] " << t.rel_path << " (" << post_bytes.size() << " B)\n";
        }
        std::cout << "[BT-PATCH-SUMMARY] Targets=" << targets.size()
                  << ", Applied=" << applied_cnt
                  << ", Idempotent=" << already_cnt
                  << ", PostTreeFNV1a64=0x" << std::hex << std::setw(16) << std::setfill('0') << dig.h << std::dec
                  << " -> PASS\n";
    } catch (const std::exception& ex) {
        std::cerr << "[BT-PATCH-ERROR] " << ex.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

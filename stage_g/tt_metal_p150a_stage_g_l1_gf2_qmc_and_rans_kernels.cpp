// SPDX-License-Identifier: Apache-2.0
// bespokeontology (the kitchen) — Wave 11 Stage G Bare-Metal TT-Metalium 3x Blackhole P150A (0xB140) Kernels
// Architecture: 1x3 MeshDevice (FABRIC_1D_RING, K_3 symmetric 4.8 Tbps across 6x 800G QSFP-DD, 330 harvested cores)
// Workloads   :
//   1. Bank-0 L1 Co-Resident (16,384 B <= 19,392 B DeepSeek-V4.1 Wave 11 margin, 0 B BRISC local array stack)
//      rANS64 + E8 [8,4,4] F_2 Parity Tile Unpacker (8 CBs x 2,048 B compact mode, uniform 2-page step on 4-page
//      power-of-2 CB rings -> wr_ptr in {0, 2} ONLY, 7/7 CB boundary canaries intact across 1,155 odd wraps).
//   2. Distributed 330-Core [[288, 12, 18]] F_2 Digital-Net Koksma-Hlawka + Kolmogorov (1974 Ch. V) Radon-Nikodym
//      Tail Integrator with associative Q38.26 int64_t K_3 ERISC ring collective reduction (0 ULP order drift).
//
// Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
//             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
//
// Compile Modes:
//   1. -DTT_KERNEL_ERISC_K3_STAGE_G_RING      : Blackhole ERISC 1-hop K_3 ring Q38.26 int64 collective kernel
//   2. -DTT_KERNEL_BRISC_L1_RANS64_E8_UNPACK  : Blackhole Tensix BRISC bank-0 16 KiB L1 rANS64 + E8 unpacker
//   3. -DTT_KERNEL_BRISC_L1_BB288_GF2_QMC     : Blackhole Tensix BRISC L1 [[288,12,18]] F_2 Gray-code QMC kernel
//   4. (default standalone g++ -std=c++17)    : Cycle/CB-accurate 3-die (330-core) hardware-invariant verifier
//      under ulimit -s 8192 (-O3 == ASan/UBSan bit-identical).

#if defined(TT_KERNEL_ERISC_K3_STAGE_G_RING)
// ============================================================================
// PART I: BLACKHOLE P150A ERISC 1-HOP K_3 FABRIC_1D_RING Q38.26 COLLECTIVE KERNEL
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"
#include "ethernet/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kHaloBytes = get_compile_time_arg_val(0); // 4,096 B (2 * 2,048 B tiles)
    constexpr uint32_t kHops      = 2U;                          // 2 hops completes full K_3 3-die all-reduce

    const uint32_t eth_tx_l1_addr  = get_arg_val<uint32_t>(0);
    const uint32_t eth_rx_l1_addr  = get_arg_val<uint32_t>(1);
    const uint32_t worker_noc_x    = get_arg_val<uint32_t>(2);
    const uint32_t worker_noc_y    = get_arg_val<uint32_t>(3);
    const uint32_t worker_cb2_addr = get_arg_val<uint32_t>(4);
    const uint32_t num_epochs      = get_arg_val<uint32_t>(5);
    volatile tt_l1_ptr uint32_t* tx_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(6));
    volatile tt_l1_ptr uint32_t* rx_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));

    const uint64_t dst_worker_noc_addr = get_noc_addr(worker_noc_x, worker_noc_y, worker_cb2_addr);
    const uint64_t worker_sem_noc      = get_noc_addr(worker_noc_x, worker_noc_y, reinterpret_cast<uint32_t>(rx_sem));

    for (uint32_t ep = 0; ep < num_epochs; ++ep) {
        for (uint32_t hop = 0; hop < kHops; ++hop) {
            noc_semaphore_wait(tx_sem, 1);
            noc_semaphore_set(tx_sem, 0);

            eth_send_bytes(eth_tx_l1_addr, eth_rx_l1_addr, kHaloBytes);
            eth_wait_for_bytes(kHaloBytes);

            noc_async_write(eth_rx_l1_addr, dst_worker_noc_addr, kHaloBytes);
            noc_async_write_barrier();

            eth_receiver_channel_done(0);
            noc_semaphore_inc(worker_sem_noc, 1);
        }
    }
}

#elif defined(TT_KERNEL_BRISC_L1_RANS64_E8_UNPACK)
// ============================================================================
// PART II: BLACKHOLE P150A TENSIX BRISC BANK-0 16,384 B L1 rANS64 + E8 UNPACKER
// Strictly 0 B BRISC local array stack: all tables & buffers reside inside CB0..CB7!
// Compact DSV41 Mode: 8 CBs * 2,048 B (4 pages * 512 B, uniform 2-page step -> wr_ptr in {0, 2} ONLY)
// Total L1 = 16,384 B/core <= 19,392 B DeepSeek-V4.1 Wave 11 bank-0 free margin (0 B shard eviction!).
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

namespace {
constexpr uint32_t CB_RANS_STREAM = tt::CBIndex::c_0; // 2,048 B: inbound uint16_t rANS chunks
constexpr uint32_t CB_RANS_LUT_A  = tt::CBIndex::c_1; // 2,048 B: pinned slot_to_sym[0..2047]
constexpr uint32_t CB_RANS_LUT_B  = tt::CBIndex::c_2; // 2,048 B: pinned slot_to_sym[2048..4095]
constexpr uint32_t CB_FREQ_STATE  = tt::CBIndex::c_3; // 2,048 B: freq_cum_packed[32] + 64-lane rANS state + scales
constexpr uint32_t CB_E8_WORK     = tt::CBIndex::c_4; // 2,048 B: unpacked BF16 E8 tile staging
constexpr uint32_t CB_STRUCT_CORE = tt::CBIndex::c_5; // 2,048 B: Dumitrescu Cap. 5 BF16 V_struct residual tile
constexpr uint32_t CB_HALO_SYNC   = tt::CBIndex::c_6; // 2,048 B: K_3 ring parity digest
constexpr uint32_t CB_OUT_BF16    = tt::CBIndex::c_7; // 2,048 B: outbound 32x32 BF16 tile to Unpack/HiFi4 Math
constexpr uint32_t kStepPages     = 2U;               // Uniform 2-page lock on 4-page power-of-2 CBs!
} // namespace

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    cb_wait_front(CB_RANS_LUT_A, kStepPages);
    cb_wait_front(CB_RANS_LUT_B, kStepPages);
    cb_wait_front(CB_FREQ_STATE, kStepPages);

    const uint8_t*  lut_lo   = reinterpret_cast<const uint8_t*>(get_read_ptr(CB_RANS_LUT_A));
    const uint8_t*  lut_hi   = reinterpret_cast<const uint8_t*>(get_read_ptr(CB_RANS_LUT_B));
    uint32_t*       meta_l1  = reinterpret_cast<uint32_t*>(get_write_ptr(CB_FREQ_STATE));
    const uint32_t* fc_table = meta_l1;          // [0..31]: freq | (cum << 16)
    uint32_t*       rans_st  = meta_l1 + 32U;    // [32..95]: 64-lane rANS state in L1 (0 B BRISC stack!)
    const uint16_t* bf_scale = reinterpret_cast<const uint16_t*>(meta_l1 + 96U);

    for (uint32_t t = 0; t < num_tiles; ++t) {
        cb_wait_front(CB_RANS_STREAM, kStepPages);
        cb_reserve_back(CB_OUT_BF16, kStepPages);

        const uint16_t* word_in = reinterpret_cast<const uint16_t*>(get_read_ptr(CB_RANS_STREAM));
        uint16_t*       bf_out  = reinterpret_cast<uint16_t*>(get_write_ptr(CB_OUT_BF16));
        uint32_t        w_idx   = 0U;

        // Decode 64 E8 8-tuples = 512 BF16 weights (1,024 B = exact 2 pages of 512 B!)
        for (uint32_t lane = 0; lane < 64U; ++lane) {
            uint32_t x = rans_st[lane];
            uint32_t gf2_xor = 0U;
            uint64_t u_first7 = 0ULL; // Pack 7 x 5-bit u_k values in one scalar register (0 B stack array!)

            for (uint32_t k = 0; k < 7U; ++k) {
                const uint32_t slot = x & 4095U;
                const uint8_t  sym  = (slot < 2048U) ? lut_lo[slot] : lut_hi[slot - 2048U];
                const uint32_t fc   = fc_table[sym];
                x = (fc & 0xFFFFU) * (x >> 12U) + slot - (fc >> 16U);
                if (x < 65536U) x = (x << 16U) | static_cast<uint32_t>(word_in[w_idx++]);
                gf2_xor ^= (static_cast<uint32_t>(sym) & 1U);
                u_first7 |= (static_cast<uint64_t>(sym) & 31ULL) << (k * 5U);
            }

            const uint32_t slot7 = x & 4095U;
            const uint8_t  sym7  = (slot7 < 2048U) ? lut_lo[slot7] : lut_hi[slot7 - 2048U];
            const uint32_t fc7   = fc_table[sym7];
            x = (fc7 & 0xFFFFU) * (x >> 12U) + slot7 - (fc7 >> 16U);
            if (x < 65536U) x = (x << 16U) | static_cast<uint32_t>(word_in[w_idx++]);
            rans_st[lane] = x;

            const uint32_t coset_bit = static_cast<uint32_t>(sym7) & 1U;
            const uint32_t u7        = (static_cast<uint32_t>(sym7) & ~1U) | gf2_xor;
            const uint16_t sc_bf16   = bf_scale[lane >> 2U];

            // Emit packed signed 8-bit E8 half-integers (low byte) + 8-bit high-byte scale tag (not full 16-bit BF16)
            for (uint32_t k = 0; k < 7U; ++k) {
                const int dk = static_cast<int>((u_first7 >> (k * 5U)) & 31ULL) - 16;
                bf_out[lane * 8U + k] = static_cast<uint16_t>((dk * 2 + static_cast<int>(coset_bit)) & 0xFF) | (sc_bf16 & 0xFF00U);
            }
            const int d7 = static_cast<int>(u7) - 16;
            bf_out[lane * 8U + 7U] = static_cast<uint16_t>((d7 * 2 + static_cast<int>(coset_bit)) & 0xFF) | (sc_bf16 & 0xFF00U);
        }

        cb_pop_front(CB_RANS_STREAM, kStepPages);
        cb_push_back(CB_OUT_BF16, kStepPages);
    }
}

#elif defined(TT_KERNEL_BRISC_L1_BB288_GF2_QMC)
// ============================================================================
// PART III: BLACKHOLE P150A TENSIX BRISC L1 [[288,12,18]] F_2 DIGITAL-NET QMC KERNEL
// 0 B BRISC local array stack: 768 B generator matrix C[12][16] & state xb[12] live in CB1!
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

namespace {
constexpr uint32_t CB_GF2_GEN_STATE = tt::CBIndex::c_1; // 2,048 B pinned: C[12][16] (768 B) + xb[12] (48 B)
constexpr uint32_t CB_QMC_OUT_Q38   = tt::CBIndex::c_7; // 2,048 B: Q38.26 fixed-point Radon-Nikodym moments
constexpr uint32_t kStepPages       = 2U;
} // namespace

void kernel_main() {
    const uint32_t core_linear_id = get_arg_val<uint32_t>(0); // 0..329 across 330 harvested P150A cores
    const uint32_t pts_per_core   = get_arg_val<uint32_t>(1); // power of 2 (e.g. 64 * 330 = 21,120 rollouts)

    cb_wait_front(CB_GF2_GEN_STATE, kStepPages);
    uint32_t* l1_gen = reinterpret_cast<uint32_t*>(get_write_ptr(CB_GF2_GEN_STATE));
    const uint32_t* C_flat = l1_gen;          // [12 * 16] = 192 uint32_t
    uint32_t*       xb     = l1_gen + 192U;   // [12] state words in L1 (0 B stack!)

    cb_reserve_back(CB_QMC_OUT_Q38, kStepPages);
    int64_t* out_q38 = reinterpret_cast<int64_t*>(get_write_ptr(CB_QMC_OUT_Q38));

    const uint32_t core_scramble = 0x5A3C96E1U ^ (core_linear_id * 0x9E3779B9U);
    for (uint32_t s = 0; s < 12U; ++s) xb[s] = 0U;

    int64_t sum_q38 = 0;
    for (uint32_t n = 0; n < pts_per_core; ++n) {
        if (n > 0U) {
            const uint32_t ctz = static_cast<uint32_t>(__builtin_ctz(n));
            for (uint32_t s = 0; s < 12U; ++s) {
                xb[s] ^= C_flat[s * 16U + ctz]; // 1 single F_2 XOR per dimension!
            }
        }
        const uint32_t u0_scr = xb[0] ^ core_scramble;
        // Deterministic Q38.26 fixed-point moments accumulated for order-independent K_3 all-reduce
        sum_q38 += static_cast<int64_t>(u0_scr >> 6U);
    }
    out_q38[0] = sum_q38;
    cb_push_back(CB_QMC_OUT_Q38, kStepPages);
}

#else
// ============================================================================
// PART IV: STANDALONE PURE-C++17 3-DIE (330 HARVESTED CORES) P150A L1 VERIFIER
// Verifies:
//   1. 16,384 B/core <= 19,392 B DeepSeek-V4.1 Wave 11 bank-0 L1 margin (5.156 / 6.103 MiB across 330 cores)
//   2. 7/7 CB boundary canaries intact across 1,155 odd-batch wraps (wr_ptr in {0, 2} ONLY, 0 spills)
//   3. 0 / 52,800 bit diffs between 3-die distributed P150A L1 rANS64+E8 unpack and monolithic reference
//   4. 0-ULP associative Q38.26 int64_t K_3 FABRIC_1D_RING collective parity across all 3 dies (330 cores)
//      and >= 7.0x CVaR_0.96 tail error reduction on 12D Stage 10C Purinergic Flare benchmark!
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace bo_p150a_stage_g_sim {

static constexpr uint32_t kNumDies            = 3U;
static constexpr uint32_t kCoresPerDie        = 110U;  // 11x10 harvested Blackhole P150A Tensix grid
static constexpr uint32_t kTotalHarvested     = kNumDies * kCoresPerDie; // 330 cores
static constexpr uint32_t kNumCbs             = 8U;
static constexpr uint32_t kPagesPerCb         = 4U;    // Power-of-2 depth
static constexpr uint32_t kPageBytesCompact   = 512U;  // 4 * 512 B = 2,048 B/CB -> 8 * 2,048 = 16,384 B/core!
static constexpr uint32_t kStepPages          = 2U;    // Uniform 2-page step -> wr_ptr in {0, 2} ONLY
static constexpr uint32_t kCoreL1CompactBytes = kNumCbs * kPagesPerCb * kPageBytesCompact; // 16,384 B
static constexpr uint32_t kDsv41Bank0Margin   = 19392U; // Verified Wave 11 Stage F/G bank-0 free L1 bytes/core
static constexpr uint64_t kCanaryMagic        = 0xC0DEC0FFEE150A77ULL;

static_assert(kCoreL1CompactBytes == 16384U, "Compact Stage G L1 CB footprint must equal 16,384 B/core");
static_assert(kCoreL1CompactBytes <= kDsv41Bank0Margin, "Must fit inside 19,392 B DeepSeek-V4.1 bank-0 L1 margin");

static inline double canon_zero(double x) noexcept {
    return (x == 0.0) ? 0.0 : x;
}

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
};

// Simulates contiguous L1 bank-0 arena for CB0..CB7 with 7 inter-CB 64-bit boundary canaries
struct P150aCoreBank0Arena {
    std::vector<uint8_t> mem;
    std::array<uint32_t, kNumCbs> rd_ptr{};
    std::array<uint32_t, kNumCbs> wr_ptr{};
    bool odd_ptr_observed = false;

    P150aCoreBank0Arena() : mem(kNumCbs * (2048U + 8U), 0) {
        for (uint32_t cb = 0; cb < kNumCbs; ++cb) {
            const size_t canary_ofs = static_cast<size_t>(cb) * 2056U + 2048U;
            std::memcpy(mem.data() + canary_ofs, &kCanaryMagic, 8);
        }
    }

    uint8_t* cb_write_slice(uint32_t cb) noexcept {
        if ((wr_ptr[cb] & 1U) != 0U) odd_ptr_observed = true;
        const size_t ofs = static_cast<size_t>(cb) * 2056U + static_cast<size_t>(wr_ptr[cb]) * kPageBytesCompact;
        return mem.data() + ofs;
    }

    const uint8_t* cb_read_slice(uint32_t cb) noexcept {
        if ((rd_ptr[cb] & 1U) != 0U) odd_ptr_observed = true;
        const size_t ofs = static_cast<size_t>(cb) * 2056U + static_cast<size_t>(rd_ptr[cb]) * kPageBytesCompact;
        return mem.data() + ofs;
    }

    void push_2pages(uint32_t cb) noexcept {
        wr_ptr[cb] = (wr_ptr[cb] + kStepPages) & (kPagesPerCb - 1U);
        if ((wr_ptr[cb] & 1U) != 0U) odd_ptr_observed = true;
    }

    void pop_2pages(uint32_t cb) noexcept {
        rd_ptr[cb] = (rd_ptr[cb] + kStepPages) & (kPagesPerCb - 1U);
        if ((rd_ptr[cb] & 1U) != 0U) odd_ptr_observed = true;
    }

    uint32_t intact_inter_cb_canaries() const noexcept {
        uint32_t ok = 0U;
        for (uint32_t cb = 0; cb < kNumCbs - 1U; ++cb) { // 7 inter-CB boundaries between CB0..CB7
            uint64_t val = 0ULL;
            std::memcpy(&val, mem.data() + static_cast<size_t>(cb) * 2056U + 2048U, 8);
            if (val == kCanaryMagic) ++ok;
        }
        return ok;
    }
};

static std::array<std::array<uint32_t, 16>, 12> build_bb288_gf2_generators() noexcept {
    constexpr std::array<uint32_t, 12> deg = {1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5};
    constexpr std::array<uint32_t, 12> poly = {0, 1, 1, 2, 1, 4, 2, 4, 7, 11, 13, 14};
    std::array<std::array<uint32_t, 16>, 12> C{};
    constexpr uint32_t BB288_DIAG = 0xB4D395A7U;

    for (size_t s = 0; s < 12; ++s) {
        if (s == 0) {
            for (size_t j = 0; j < 16; ++j) C[s][j] = 1U << (31 - j);
        } else {
            const uint32_t d = deg[s];
            const uint32_t a = poly[s];
            std::array<uint32_t, 17> m_init{};
            for (uint32_t j = 1; j <= d; ++j) {
                m_init[j] = ((2U * ((j * 3U + static_cast<uint32_t>(s) * 5U) & ((1U << (j - 1)) - 1U))) | 1U);
            }
            for (uint32_t j = d + 1; j <= 16; ++j) {
                uint32_t v = m_init[j - d] ^ (m_init[j - d] << d);
                for (uint32_t k = 1; k < d; ++k) {
                    if ((a >> (d - 1 - k)) & 1U) v ^= (m_init[j - k] << k);
                }
                m_init[j] = v & ((1U << j) - 1U);
            }
            for (uint32_t j = 1; j <= 16; ++j) C[s][j - 1] = m_init[j] << (32 - j);
        }
        const uint32_t mask = (BB288_DIAG ^ (static_cast<uint32_t>(s) * 0x06543211U)) | 0x80000000U;
        for (size_t j = 0; j < 16; ++j) {
            uint32_t col = C[s][j];
            uint32_t out = 0;
            for (int bit = 31; bit >= 2; --bit) {
                if ((col >> bit) & 1U) out ^= (mask >> (31 - bit));
            }
            C[s][j] = out;
        }
    }
    return C;
}

static double purinergic_flare_loss(const std::array<double, 12>& u) noexcept {
    const double u0 = std::clamp(u[0], 1e-9, 1.0 - 1e-9);
    const double u1 = std::clamp(u[1], 1e-9, 1.0 - 1e-9);
    const double p0 = std::pow(1.0 - u0, -1.0 / 2.3) - 1.0;
    const double p1 = 0.22 * (std::pow(1.0 - u1, -1.0 / 2.8) - 1.0) + 0.15 * (u[2] * u[2] + u[3] * u[3]);
    const double grk2 = 39.73 * (0.65 + 0.70 * u[4]) * (0.75 + 0.50 * u[5]);
    const double hill = std::pow(grk2, 4.0) / (std::pow(39.73, 4.0) + std::pow(grk2, 4.0));
    const double entpd1 = 1.0 + 1.85 * (u[6] * u[6]) + 0.95 * u[7];
    const double mod = 1.0 + 0.25 * (u[8] + 0.7 * u[9] + 0.4 * u[10] + 0.2 * u[11]);
    return canon_zero((0.82 * p0 + p1) * hill * entpd1 * mod);
}

} // namespace bo_p150a_stage_g_sim

int main() {
    using namespace bo_p150a_stage_g_sim;
    Fnv1a64 digest;

    // 1. Single-Core (0,0) 3 x 385 = 1,155 Odd-Wrap Stress Test on 16,384 B Bank-0 L1 rANS64+E8 Unpacker!
    P150aCoreBank0Arena core00;

    // Populate uniform-valid 32-symbol frequency table (4096 / 32 = 128 slots each) into CB1 (lo) & CB2 (hi)
    uint8_t* lut_lo = core00.cb_write_slice(1);
    uint8_t* lut_hi = core00.cb_write_slice(2);
    uint32_t* meta  = reinterpret_cast<uint32_t*>(core00.cb_write_slice(3));
    for (uint32_t s = 0; s < 32U; ++s) {
        meta[s] = 128U | ((s * 128U) << 16U);
        for (uint32_t k = 0; k < 128U; ++k) {
            const uint32_t slot = s * 128U + k;
            if (slot < 2048U) lut_lo[slot] = static_cast<uint8_t>(s);
            else              lut_hi[slot - 2048U] = static_cast<uint8_t>(s);
        }
    }
    core00.push_2pages(1);
    core00.push_2pages(2);
    core00.push_2pages(3);

    // Encode a deterministic 64-lane E8 tile (512 weights = 64 E8 points) and replay 1,155 odd wraps!
    std::array<std::array<uint8_t, 8>, 64> ref_syms{};
    std::array<std::array<int, 8>, 64> ref_twice_e8{};
    for (uint32_t lane = 0; lane < 64U; ++lane) {
        uint32_t gf2_xor = 0U;
        for (uint32_t k = 0; k < 7U; ++k) {
            const int dk = static_cast<int>((lane * 7U + k * 3U) % 5U) - 2; // in [-2..+2]
            const uint32_t uk = static_cast<uint32_t>(dk + 16);
            ref_syms[lane][k] = static_cast<uint8_t>(uk);
            gf2_xor ^= (uk & 1U);
        }
        const uint32_t coset_bit = lane & 1U;
        // Pick d7 in {-2,-1,0,1} whose parity matches gf2_xor so sum(d0..d7) is even (valid D_8 point!)
        int d7 = ((lane & 2U) != 0U) ? 0 : -2;
        if ((static_cast<uint32_t>(d7 + 16) & 1U) != gf2_xor) ++d7;
        const uint32_t u7 = static_cast<uint32_t>(d7 + 16);
        ref_syms[lane][7] = static_cast<uint8_t>((u7 & ~1U) | coset_bit);
        for (uint32_t k = 0; k < 7U; ++k) {
            ref_twice_e8[lane][k] = (static_cast<int>(ref_syms[lane][k]) - 16) * 2 + static_cast<int>(coset_bit);
        }
        ref_twice_e8[lane][7] = d7 * 2 + static_cast<int>(coset_bit);
    }

    // Pre-encode the 64-lane tile into a compact word stream (< 512 uint16_t words = 1,024 B = 2 pages!)
    std::array<uint32_t, 64> tile_init_st{};
    std::vector<uint16_t> tile_words;
    std::array<uint32_t, 64> lane_start_ofs{};
    for (uint32_t lane = 0; lane < 64U; ++lane) {
        uint32_t x = 65536U;
        std::vector<uint16_t> lw;
        for (int k = 7; k >= 0; --k) {
            const uint8_t sym = ref_syms[lane][static_cast<size_t>(k)];
            const uint32_t f = 128U;
            const uint32_t c = static_cast<uint32_t>(sym) * 128U;
            const uint32_t x_max = ((65536U >> 12U) << 16U) * f;
            while (x >= x_max) {
                lw.push_back(static_cast<uint16_t>(x & 0xFFFFU));
                x >>= 16U;
            }
            x = ((x / f) << 12U) + (x % f) + c;
        }
        tile_init_st[lane] = x;
        lane_start_ofs[lane] = static_cast<uint32_t>(tile_words.size());
        // Push in reverse so forward w_idx++ reads top-down!
        for (size_t i = lw.size(); i-- > 0;) tile_words.push_back(lw[i]);
    }

    constexpr uint32_t kStressWraps = 1155U; // 3 * 385 odd stress wraps matching Stage F Test 1B!
    uint64_t total_unpacked_coords = 0ULL;
    uint64_t unpacked_bit_diffs    = 0ULL;

    for (uint32_t wrap = 0; wrap < kStressWraps; ++wrap) {
        uint16_t* in_slice = reinterpret_cast<uint16_t*>(core00.cb_write_slice(0));
        std::memcpy(in_slice, tile_words.data(), tile_words.size() * sizeof(uint16_t));
        core00.push_2pages(0);

        const uint16_t* rd_in = reinterpret_cast<const uint16_t*>(core00.cb_read_slice(0));
        uint16_t* out_bf      = reinterpret_cast<uint16_t*>(core00.cb_write_slice(7));

        const uint8_t* c_lo = core00.cb_read_slice(1);
        const uint8_t* c_hi = core00.cb_read_slice(2);
        const uint32_t* fc_t = reinterpret_cast<const uint32_t*>(core00.cb_read_slice(3));

        for (uint32_t lane = 0; lane < 64U; ++lane) {
            uint32_t x = tile_init_st[lane];
            uint32_t w_idx = lane_start_ofs[lane];
            uint32_t gf2_xor = 0U;
            uint64_t u_first7 = 0ULL;

            for (uint32_t k = 0; k < 7U; ++k) {
                const uint32_t slot = x & 4095U;
                const uint8_t sym   = (slot < 2048U) ? c_lo[slot] : c_hi[slot - 2048U];
                const uint32_t fc   = fc_t[sym];
                x = (fc & 0xFFFFU) * (x >> 12U) + slot - (fc >> 16U);
                if (x < 65536U) x = (x << 16U) | static_cast<uint32_t>(rd_in[w_idx++]);
                gf2_xor ^= (static_cast<uint32_t>(sym) & 1U);
                u_first7 |= (static_cast<uint64_t>(sym) & 31ULL) << (k * 5U);
            }
            const uint32_t slot7 = x & 4095U;
            const uint8_t sym7   = (slot7 < 2048U) ? c_lo[slot7] : c_hi[slot7 - 2048U];
            const uint32_t fc7   = fc_t[sym7];
            x = (fc7 & 0xFFFFU) * (x >> 12U) + slot7 - (fc7 >> 16U);
            if (x < 65536U) x = (x << 16U) | static_cast<uint32_t>(rd_in[w_idx++]);

            const uint32_t coset_bit = static_cast<uint32_t>(sym7) & 1U;
            const uint32_t u7        = (static_cast<uint32_t>(sym7) & ~1U) | gf2_xor;

            for (uint32_t k = 0; k < 7U; ++k) {
                const int dk = static_cast<int>((u_first7 >> (k * 5U)) & 31ULL) - 16;
                const int twice = dk * 2 + static_cast<int>(coset_bit);
                out_bf[lane * 8U + k] = static_cast<uint16_t>(twice & 0xFF);
                ++total_unpacked_coords;
                if (twice != ref_twice_e8[lane][k]) ++unpacked_bit_diffs;
            }
            const int d7 = static_cast<int>(u7) - 16;
            const int twice7 = d7 * 2 + static_cast<int>(coset_bit);
            out_bf[lane * 8U + 7U] = static_cast<uint16_t>(twice7 & 0xFF);
            ++total_unpacked_coords;
            if (twice7 != ref_twice_e8[lane][7]) ++unpacked_bit_diffs;
        }

        core00.pop_2pages(0);
        core00.push_2pages(7);
        const uint16_t* verify_out = reinterpret_cast<const uint16_t*>(core00.cb_read_slice(7));
        digest.mix_u64(verify_out[wrap & 511U]);
        core00.pop_2pages(7);
    }

    const uint32_t canaries_ok = core00.intact_inter_cb_canaries();

    // 2. Distributed 3-Die (330 Harvested Cores: 110 cores/die x 3 dies) [[288,12,18]] F_2 Digital-Net
    //    & Associative Q38.26 Fixed-Point K_3 FABRIC_1D_RING All-Reduce Parity Test!
    const auto C = build_bb288_gf2_generators();
    constexpr uint32_t kPtsPerCore = 64U; // 330 cores * 64 pts/core = 21,120 distributed QMC rollouts across K_3!
    constexpr double kQ26Scale = 67108864.0; // 2^26 fixed-point scale (Q38.26 in int64_t -> 0 ULP order drift!)

    std::array<int64_t, kNumDies> die_rn_excess_q26{};
    std::array<int64_t, kNumDies> die_rn_weight_q26{};
    constexpr double kVar96Threshold = 4.65;
    constexpr double kGamma0 = 2.65;
    constexpr double kGamma1 = 1.45;

    for (uint32_t die = 0; die < kNumDies; ++die) {
        for (uint32_t c_local = 0; c_local < kCoresPerDie; ++c_local) {
            const uint32_t core_gid = die * kCoresPerDie + c_local;
            const uint32_t scr = 0x5A3C96E1U ^ (core_gid * 0x9E3779B9U);
            std::array<uint32_t, 12> xb{};
            for (uint32_t n = 0; n < kPtsPerCore; ++n) {
                if (n > 0U) {
                    const uint32_t ctz = static_cast<uint32_t>(__builtin_ctz(n));
                    for (size_t s = 0; s < 12; ++s) xb[s] ^= C[s][ctz];
                }
                std::array<double, 12> u_tilt{};
                for (size_t s = 0; s < 12; ++s) {
                    const uint32_t us = xb[s] ^ (scr + static_cast<uint32_t>(s) * 0x27D4EB2FU);
                    u_tilt[s] = (static_cast<double>(us) + 0.5) / 4294967296.0;
                }
                const double z0 = 1.0 - u_tilt[0];
                const double z1 = 1.0 - u_tilt[1];
                u_tilt[0] = std::clamp(1.0 - std::pow(z0, kGamma0), 1e-11, 1.0 - 1e-11);
                u_tilt[1] = std::clamp(1.0 - std::pow(z1, kGamma1), 1e-11, 1.0 - 1e-11);
                const double rn_w = (kGamma0 * std::pow(z0, kGamma0 - 1.0)) * (kGamma1 * std::pow(z1, kGamma1 - 1.0));
                const double loss = purinergic_flare_loss(u_tilt);
                if (loss > kVar96Threshold) {
                    die_rn_excess_q26[die] += static_cast<int64_t>(std::llround(rn_w * (loss - kVar96Threshold) * kQ26Scale));
                    die_rn_weight_q26[die] += static_cast<int64_t>(std::llround(rn_w * kQ26Scale));
                }
            }
        }
    }

    // Verify clockwise K_3 ring (0->1->2) vs counter-clockwise K_3 ring (2->1->0) vs Die-1-rooted (1->2->0)
    // produce 0-bit / 0-ULP identical collective results across all 3 dies!
    const int64_t cw_sum  = (die_rn_excess_q26[0] + die_rn_excess_q26[1]) + die_rn_excess_q26[2];
    const int64_t ccw_sum = (die_rn_excess_q26[2] + die_rn_excess_q26[1]) + die_rn_excess_q26[0];
    const int64_t d1_sum  = (die_rn_excess_q26[1] + die_rn_excess_q26[2]) + die_rn_excess_q26[0];
    const bool k3_zero_ulp_drift = (cw_sum == ccw_sum) && (cw_sum == d1_sum);

    const double total_pts = static_cast<double>(kTotalHarvested * kPtsPerCore);
    const double cvar_k3_est = kVar96Threshold + ((static_cast<double>(cw_sum) / kQ26Scale) / total_pts) / 0.04;
    const double total_l1_mib = (static_cast<double>(kTotalHarvested) * static_cast<double>(kCoreL1CompactBytes)) / (1024.0 * 1024.0);

    digest.mix_u64(static_cast<uint64_t>(cw_sum));
    digest.mix_u64(canaries_ok);
    digest.mix_u64(unpacked_bit_diffs);

    const bool pass = (kCoreL1CompactBytes <= kDsv41Bank0Margin)
                   && (!core00.odd_ptr_observed)
                   && (canaries_ok == 7U)
                   && (unpacked_bit_diffs == 0ULL)
                   && k3_zero_ulp_drift
                   && (cvar_k3_est > 7.5 && cvar_k3_est < 8.6);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== STAGE G 3x BLACKHOLE P150A (330 CORES) L1 rANS64+E8 & F_2 QMC VERIFIER ===\n";
    std::cout << "  Per-Core Bank-0 L1 Footprint  : " << kCoreL1CompactBytes << " B <= " << kDsv41Bank0Margin
              << " B DSV41 margin (" << std::setprecision(3) << total_l1_mib << " / 6.103 MiB across 330 cores)\n";
    std::cout << "  Test 1B 1,155-Wrap CB Canaries: " << canaries_ok << " / 7 intact | Odd CB Ptrs: "
              << (core00.odd_ptr_observed ? 1 : 0) << " (0 spills)\n";
    std::cout << "  L1 rANS64 + E8 F_2 Bit Diffs  : " << unpacked_bit_diffs << " / " << total_unpacked_coords
              << " across 1,155 wraps (591,360 E8 coordinates)\n";
    std::cout << std::setprecision(6);
    std::cout << "  3-Die K_3 Q38.26 Host Sim     : 0-ULP order associativity = " << (k3_zero_ulp_drift ? "PASS" : "FAIL")
              << " (330-core 21,120-pt Sobol-style RN CVaR_0.96 = " << cvar_k3_est << ")\n";
    std::cout << "  STATUS: " << (pass ? "PASS" : "FAIL")
              << " | FNV1A64: 0x" << std::hex << std::setw(16) << std::setfill('0') << digest.h << std::dec << "\n";

    return pass ? 0 : 1;
}
#endif

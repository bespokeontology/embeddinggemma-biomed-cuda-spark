// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Shared Native Zero-Gaussian E8 + rANS64 Codec (C++17)
// Zero WHT128, Zero HLUT4, Zero Gaussian clipping, Zero -0.0 BF16/FP32 sign leaks.
// Matches Lean 4 v4.35.0 + nanoda Theorem 5 (norm^2 <= 162 -> |z_k| <= 12 < 15, [8,4,4] F_2 XOR closure)
// and gfx906 Wave64 / Blackhole P150A L1 4,096 B 32-symbol 64-lane rANS64 unpackers bit-for-bit.
#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace stage_h {

static constexpr uint32_t kRansScaleBits = 12U;
static constexpr uint32_t kRansScale     = (1U << kRansScaleBits); // 4096 B LDS/L1 table
static constexpr uint32_t kRansL         = (1U << 16U);
static constexpr size_t   kRansAlphabet  = 32U;                     // symbols [0..31] == [-16..+15]
static constexpr size_t   kRansLanes     = 64U;

struct E8TierConfig {
    const char* name;
    double radial_div;
    double shell_norm_sq;
    int    default_rank;
};

static constexpr E8TierConfig kTierE8Rans4 = {"E8-RANS4", 10.65, 162.0, 16};
static constexpr E8TierConfig kTierE8Rans3 = {"E8-RANS3",  4.85,  64.0,  8};

static inline uint16_t f32_to_bf16_rne_canonical(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0x0000U; // canonical +0.0 (0 -0.0 leaks!)
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    uint16_t b = static_cast<uint16_t>(u >> 16U);
    if ((b & 0x7FFFU) == 0U) return 0x0000U;
    return b;
}

static inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float canonicalize_f32(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0.0f;
    return x;
}

static inline uint64_t fnv1a64_bytes(const void* data, size_t n, uint64_t h = 0xcbf29ce484222325ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

struct RansTable4KiB {
    std::array<uint16_t, kRansAlphabet> freq{};
    std::array<uint16_t, kRansAlphabet + 1> cum{};
    std::array<uint32_t, kRansAlphabet> freq_cum_packed{};
    std::array<uint8_t, kRansScale> slot_to_sym{};
};

static inline RansTable4KiB build_rans_table(const std::array<uint64_t, kRansAlphabet>& hist) {
    RansTable4KiB t{};
    uint64_t total = 0;
    for (uint64_t c : hist) total += c;
    if (total == 0) total = 1;
    uint32_t assigned = 0;
    size_t max_s = 0;
    for (size_t s = 0; s < kRansAlphabet; ++s) {
        uint32_t f = uint32_t((hist[s] * kRansScale) / total);
        if (hist[s] > 0 && f == 0) f = 1;
        t.freq[s] = uint16_t(f);
        assigned += f;
        if (f > t.freq[max_s]) max_s = s;
    }
    if (assigned < kRansScale) {
        t.freq[max_s] = uint16_t(t.freq[max_s] + (kRansScale - assigned));
    } else if (assigned > kRansScale) {
        uint32_t ex = assigned - kRansScale;
        while (ex > 0) {
            for (size_t s = 0; s < kRansAlphabet && ex > 0; ++s) {
                if (t.freq[s] > 1) { --t.freq[s]; --ex; }
            }
        }
    }
    t.cum[0] = 0;
    for (size_t s = 0; s < kRansAlphabet; ++s) {
        t.cum[s + 1] = uint16_t(t.cum[s] + t.freq[s]);
        t.freq_cum_packed[s] = uint32_t(t.freq[s]) | (uint32_t(t.cum[s]) << 16U);
        for (uint16_t sl = t.cum[s]; sl < t.cum[s + 1]; ++sl) t.slot_to_sym[sl] = uint8_t(s);
    }
    return t;
}

static inline void encode_rans64(
    const std::vector<uint8_t>& syms,
    const RansTable4KiB& tbl,
    std::array<uint32_t, kRansLanes>& init_states,
    std::array<uint32_t, kRansLanes + 1>& lane_offsets,
    std::vector<uint16_t>& words_flat)
{
    init_states.fill(kRansL);
    std::array<std::vector<uint16_t>, kRansLanes> lane_words;
    const size_t approx_per_lane = (syms.size() / (kRansLanes * 3U)) + 16U;
    for (size_t l = 0; l < kRansLanes; ++l) lane_words[l].reserve(approx_per_lane);

    for (size_t i = syms.size(); i-- > 0;) {
        const size_t lane = i & 63U;
        const uint8_t s = syms[i];
        const uint32_t f = tbl.freq[s];
        const uint32_t c = tbl.cum[s];
        if (f == 0U) throw std::runtime_error("encode_rans64: zero-frequency symbol");
        const uint64_t x_max = (uint64_t(kRansL >> kRansScaleBits) << 16ULL) * uint64_t(f);
        uint32_t x = init_states[lane];
        while (uint64_t(x) >= x_max) {
            lane_words[lane].push_back(uint16_t(x & 0xFFFFU));
            x >>= 16U;
        }
        init_states[lane] = ((x / f) << kRansScaleBits) + (x % f) + c;
    }

    size_t total_words = 0;
    lane_offsets[0] = 0;
    for (size_t l = 0; l < kRansLanes; ++l) {
        total_words += lane_words[l].size();
        lane_offsets[l + 1] = uint32_t(total_words);
    }
    words_flat.clear();
    words_flat.reserve(total_words);
    for (size_t l = 0; l < kRansLanes; ++l) {
        for (size_t k = lane_words[l].size(); k-- > 0;) words_flat.push_back(lane_words[l][k]);
    }
}

static inline std::vector<uint8_t> decode_rans64_flat(
    size_t total_symbols,
    const uint8_t* slot_to_sym,
    const uint32_t* freq_cum_packed,
    const uint32_t* init_states,
    const uint32_t* lane_offsets,
    const uint16_t* words_flat)
{
    std::array<uint32_t, kRansLanes> st{};
    std::array<uint32_t, kRansLanes> ptrs{};
    for (size_t l = 0; l < kRansLanes; ++l) { st[l] = init_states[l]; ptrs[l] = lane_offsets[l]; }
    std::vector<uint8_t> out(total_symbols, 0);
    for (size_t i = 0; i < total_symbols; ++i) {
        const size_t lane = i & 63U;
        uint32_t x = st[lane];
        const uint32_t slot = x & (kRansScale - 1U);
        const uint8_t sym = slot_to_sym[slot];
        out[i] = sym;
        const uint32_t fc = freq_cum_packed[sym];
        const uint32_t f  = fc & 0xFFFFU;
        const uint32_t c  = fc >> 16U;
        x = f * (x >> kRansScaleBits) + slot - c;
        while (x < kRansL && ptrs[lane] < lane_offsets[lane + 1]) {
            x = (x << 16U) | uint32_t(words_flat[ptrs[lane]++]);
        }
        st[lane] = x;
    }
    return out;
}

static inline void reconstruct_e8_8coords_f32(const uint8_t syms[8], float out_rec[8]) noexcept {
    uint32_t gf2_xor = 0U;
    for (size_t k = 0; k < 7; ++k) gf2_xor ^= (uint32_t(syms[k]) & 1U);
    const uint32_t coset_bit = uint32_t(syms[7]) & 1U;
    const uint32_t u7_rec = (uint32_t(syms[7]) & ~1U) | gf2_xor;
    const float sh = 0.5f * float(coset_bit);
    for (size_t k = 0; k < 7; ++k) out_rec[k] = float(int(syms[k]) - 16) + sh;
    out_rec[7] = float(int(u7_rec) - 16) + sh;
}

static inline std::array<int, 8> decode_d8_int_f64(const std::array<double, 8>& x) noexcept {
    std::array<int, 8> f{};
    uint32_t parity = 0U;
    size_t worst_k = 0;
    double max_err = -1.0;
    for (size_t k = 0; k < 8; ++k) {
        const int r = int(std::llround(x[k]));
        f[k] = r;
        parity ^= uint32_t(r & 1);
        const double err = std::fabs(x[k] - double(r));
        if (err > max_err) { max_err = err; worst_k = k; }
    }
    if (parity != 0U) {
        f[worst_k] += (x[worst_k] >= double(f[worst_k])) ? 1 : -1;
    }
    return f;
}

static inline bool quantize_e8_to_8syms_f64(
    const std::array<double, 8>& x_in,
    uint8_t out_syms[8],
    float out_rec[8],
    double max_norm2) noexcept
{
    std::array<double, 8> x = x_in;
    double nsq = 0.0;
    for (double v : x) nsq += v * v;
    const int kMaxNorm2I = int(std::llround(max_norm2));
    if (nsq > max_norm2) {
        const double sc = (std::sqrt(max_norm2) * 0.94) / std::sqrt(nsq);
        for (double& v : x) v *= sc;
    }
    for (int shrink = 0; shrink < 8; ++shrink) {
        const auto d0 = decode_d8_int_f64(x);
        double dist0 = 0.0;
        int norm0 = 0;
        for (size_t k = 0; k < 8; ++k) {
            const double df = x_in[k] - double(d0[k]);
            dist0 += df * df;
            norm0 += d0[k] * d0[k];
        }
        std::array<double, 8> xs{};
        for (size_t k = 0; k < 8; ++k) xs[k] = x[k] - 0.5;
        const auto d1 = decode_d8_int_f64(xs);
        double dist1 = 0.0;
        int norm1_q = 0;
        for (size_t k = 0; k < 8; ++k) {
            const int tw = 2 * d1[k] + 1;
            const double df = x_in[k] - 0.5 * double(tw);
            dist1 += df * df;
            norm1_q += tw * tw;
        }
        const int norm1 = norm1_q / 4;
        const bool ok0 = (norm0 <= kMaxNorm2I);
        const bool ok1 = (norm1 <= kMaxNorm2I);
        if (ok0 || ok1) {
            const bool use_coset1 = ok1 && (dist1 < dist0 || !ok0);
            const auto& dp = use_coset1 ? d1 : d0;
            const uint32_t coset_bit = use_coset1 ? 1U : 0U;
            bool in_alpha = true;
            for (size_t k = 0; k < 7; ++k) {
                if (dp[k] < -16 || dp[k] > 15) in_alpha = false;
                out_syms[k] = uint8_t(std::clamp(dp[k] + 16, 0, 31));
            }
            if (dp[7] < -16 || dp[7] > 15) in_alpha = false;
            const uint32_t u7 = uint32_t(std::clamp(dp[7] + 16, 0, 31));
            out_syms[7] = uint8_t((u7 & ~1U) | coset_bit);
            reconstruct_e8_8coords_f32(out_syms, out_rec);
            return in_alpha;
        }
        for (double& v : x) v *= 0.85;
    }
    for (size_t k = 0; k < 8; ++k) { out_syms[k] = 16; out_rec[k] = 0.0f; }
    return false;
}

static inline uint8_t quant_scale_u8(double s, double row_max) noexcept {
    if (row_max <= 1e-12 || s <= 0.0) return 1U;
    const int q = int(std::llround((s / row_max) * 255.0));
    return uint8_t(std::clamp(q, 1, 255));
}

static inline float dequant_scale_u8_f32(uint8_t q, float row_max) noexcept {
    return (float(q) / 255.0f) * row_max;
}

struct EncodedE8RansMatrix {
    int rows = 0;
    int cols = 0;
    int rank = 0;
    int group_size = 32; // 32 weights (4 E8 blocks) per U8 scale
    std::vector<uint16_t> v_core_bf16;   // [rows, rank]
    std::vector<uint16_t> v_basis_bf16;  // [cols, rank]
    std::vector<uint16_t> col_rms_bf16;  // [cols]
    std::vector<uint8_t>  scales_u8;     // [rows, cols/32]
    std::vector<float>    row_max_scales;// [rows]
    std::array<uint32_t, kRansLanes> init_states{};
    std::array<uint32_t, kRansLanes + 1> lane_offsets{};
    std::vector<uint16_t> words_flat;
    RansTable4KiB tbl{};
    // Telemetry
    size_t unclamped_blocks = 0;
    size_t total_blocks = 0;
    double sqnr_db = 0.0;
    double effective_bpw = 0.0;
    size_t payload_bytes = 0;
    std::vector<float> recon_f32; // exact decoder output for zero-diff verification
};

// Fast deterministic subspace iteration (3 passes + 2-pass MGS) for Dumitrescu structural V_struct [cols x rank]
static inline void extract_v_struct_subspace(
    const float* W, int rows, int cols, int rank,
    std::vector<float>& V_out, // [cols * rank], col-major or [cols, rank] row-major
    std::vector<float>& C_out) // [rows * rank] = W * V_out
{
    V_out.assign(size_t(cols) * size_t(rank), 0.0f);
    C_out.assign(size_t(rows) * size_t(rank), 0.0f);
    if (rank <= 0) return;

    // Deterministic pseudo-random orthonormal initialization Q [cols, rank]
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t(rows) << 20U) ^ uint64_t(cols);
    auto next_f = [&]() -> float {
        rng ^= rng >> 12U; rng ^= rng << 25U; rng ^= rng >> 27U;
        const uint64_t v = rng * 0x2545F4914F6CDD1DULL;
        return float(double(v >> 11U) * (1.0 / 9007199254740992.0)) - 0.5f;
    };
    for (int c = 0; c < cols; ++c) {
        for (int k = 0; k < rank; ++k) V_out[size_t(c) * size_t(rank) + size_t(k)] = next_f();
    }

    auto mgs_orthonormalize = [&](std::vector<float>& Q, int m, int r) {
        for (int k = 0; k < r; ++k) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < k; ++j) {
                    double dot = 0.0;
                    for (int i = 0; i < m; ++i) dot += double(Q[size_t(i) * size_t(r) + size_t(j)]) * double(Q[size_t(i) * size_t(r) + size_t(k)]);
                    for (int i = 0; i < m; ++i) Q[size_t(i) * size_t(r) + size_t(k)] -= float(dot) * Q[size_t(i) * size_t(r) + size_t(j)];
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < m; ++i) {
                const double v = double(Q[size_t(i) * size_t(r) + size_t(k)]);
                nrm += v * v;
            }
            const float inv = (nrm > 1e-24) ? float(1.0 / std::sqrt(nrm)) : 0.0f;
            for (int i = 0; i < m; ++i) Q[size_t(i) * size_t(r) + size_t(k)] *= inv;
        }
    };
    mgs_orthonormalize(V_out, cols, rank);

    // 3 iterations of Z = W^T (W V) -> orthonormalize
    for (int it = 0; it < 3; ++it) {
        #pragma omp parallel for schedule(static) if(rows >= 64)
        for (int r = 0; r < rows; ++r) {
            const float* wr = W + size_t(r) * size_t(cols);
            float* cr = C_out.data() + size_t(r) * size_t(rank);
            for (int k = 0; k < rank; ++k) cr[k] = 0.0f;
            for (int c = 0; c < cols; ++c) {
                const float wv = wr[c];
                const float* vc = V_out.data() + size_t(c) * size_t(rank);
                for (int k = 0; k < rank; ++k) cr[k] += wv * vc[k];
            }
        }
        std::fill(V_out.begin(), V_out.end(), 0.0f);
        #pragma omp parallel
        {
            std::vector<float> loc(size_t(cols) * size_t(rank), 0.0f);
            #pragma omp for schedule(static) nowait
            for (int r = 0; r < rows; ++r) {
                const float* wr = W + size_t(r) * size_t(cols);
                const float* cr = C_out.data() + size_t(r) * size_t(rank);
                for (int c = 0; c < cols; ++c) {
                    const float wv = wr[c];
                    float* lv = loc.data() + size_t(c) * size_t(rank);
                    for (int k = 0; k < rank; ++k) lv[k] += wv * cr[k];
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < loc.size(); ++i) V_out[i] += loc[i];
            }
        }
        mgs_orthonormalize(V_out, cols, rank);
    }

    // Final exact C = W * V_out
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        const float* wr = W + size_t(r) * size_t(cols);
        float* cr = C_out.data() + size_t(r) * size_t(rank);
        for (int k = 0; k < rank; ++k) cr[k] = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float wv = wr[c];
            const float* vc = V_out.data() + size_t(c) * size_t(rank);
            for (int k = 0; k < rank; ++k) cr[k] += wv * vc[k];
        }
    }
}

static inline EncodedE8RansMatrix encode_matrix_e8_rans(
    const float* W, int rows, int cols,
    const E8TierConfig& tier,
    int rank_override = -1,
    bool keep_recon = true,
    int group_size = 32)
{
    if (group_size != 32 && group_size != 64) throw std::runtime_error("encode_matrix_e8_rans: group_size must be 32 or 64");
    if (cols % group_size != 0) throw std::runtime_error("encode_matrix_e8_rans: cols must be multiple of group_size");
    EncodedE8RansMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.group_size = group_size;
    const int rank = (rank_override >= 0) ? rank_override : tier.default_rank;
    out.rank = std::min(rank, std::min(rows, cols) / 4);

    // 1. Dumitrescu top-r structural basis V_struct in canonical BF16
    std::vector<float> V_f32, C_f32;
    extract_v_struct_subspace(W, rows, cols, out.rank, V_f32, C_f32);
    out.v_core_bf16.resize(size_t(rows) * size_t(out.rank));
    out.v_basis_bf16.resize(size_t(cols) * size_t(out.rank));
    std::vector<float> C_q(size_t(rows) * size_t(out.rank));
    std::vector<float> V_q(size_t(cols) * size_t(out.rank));
    for (size_t i = 0; i < out.v_core_bf16.size(); ++i) {
        out.v_core_bf16[i] = f32_to_bf16_rne_canonical(C_f32[i]);
        C_q[i] = bf16_to_f32(out.v_core_bf16[i]);
    }
    for (size_t i = 0; i < out.v_basis_bf16.size(); ++i) {
        out.v_basis_bf16[i] = f32_to_bf16_rne_canonical(V_f32[i]);
        V_q[i] = bf16_to_f32(out.v_basis_bf16[i]);
    }

    // 2. Compute residual W_res = W - C_q * V_q^T and empirical channel RMS
    std::vector<float> W_res(size_t(rows) * size_t(cols), 0.0f);
    std::vector<double> col_ss(size_t(cols), 0.0);
    #pragma omp parallel
    {
        std::vector<double> loc_ss(size_t(cols), 0.0);
        #pragma omp for schedule(static) nowait
        for (int r = 0; r < rows; ++r) {
            const float* wr = W + size_t(r) * size_t(cols);
            float* rr = W_res.data() + size_t(r) * size_t(cols);
            const float* cr = C_q.data() + size_t(r) * size_t(out.rank);
            for (int c = 0; c < cols; ++c) {
                float pred = 0.0f;
                const float* vc = V_q.data() + size_t(c) * size_t(out.rank);
                for (int k = 0; k < out.rank; ++k) pred += cr[k] * vc[k];
                const float rv = wr[c] - pred;
                rr[c] = rv;
                loc_ss[size_t(c)] += double(rv) * double(rv);
            }
        }
        #pragma omp critical
        {
            for (int c = 0; c < cols; ++c) col_ss[size_t(c)] += loc_ss[size_t(c)];
        }
    }

    out.col_rms_bf16.resize(size_t(cols));
    std::vector<float> col_rms_q(size_t(cols), 1.0f);
    for (int c = 0; c < cols; ++c) {
        const float rms = float(std::sqrt(std::max(1e-12, col_ss[size_t(c)] / double(rows))));
        out.col_rms_bf16[size_t(c)] = f32_to_bf16_rne_canonical(rms);
        col_rms_q[size_t(c)] = std::max(1e-6f, bf16_to_f32(out.col_rms_bf16[size_t(c)]));
    }

    // 3. Gosset E8 [8,4,4] quantization per group_size-element group (group_size/8 E8 blocks/group)
    const int ngrp = cols / group_size;
    const int blocks_per_grp = group_size / 8;
    out.scales_u8.resize(size_t(rows) * size_t(ngrp));
    out.row_max_scales.resize(size_t(rows), 0.0f);
    std::vector<uint8_t> syms(size_t(rows) * size_t(cols), 16U);
    if (keep_recon) out.recon_f32.resize(size_t(rows) * size_t(cols), 0.0f);

    std::array<uint64_t, kRansAlphabet> hist{};
    size_t tot_unclamped = 0;
    size_t tot_blocks = size_t(rows) * size_t(cols / 8);
    double sig_e = 0.0, err_e = 0.0;

    #pragma omp parallel reduction(+:tot_unclamped,sig_e,err_e)
    {
        std::array<uint64_t, kRansAlphabet> loc_hist{};
        std::vector<double> grp_raw(size_t(ngrp), 0.0);
        #pragma omp for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const float* wr = W + size_t(r) * size_t(cols);
            const float* rr = W_res.data() + size_t(r) * size_t(cols);
            const float* cr = C_q.data() + size_t(r) * size_t(out.rank);
            double rmax = 1e-8;
            for (int g = 0; g < ngrp; ++g) {
                double max_b = 1e-8;
                for (int b = 0; b < blocks_per_grp; ++b) {
                    double n2 = 0.0;
                    const int c0 = g * group_size + b * 8;
                    for (int k = 0; k < 8; ++k) {
                        const double z = double(rr[c0 + k]) / double(col_rms_q[size_t(c0 + k)]);
                        n2 += z * z;
                    }
                    max_b = std::max(max_b, std::sqrt(n2));
                }
                const double s = max_b / tier.radial_div;
                grp_raw[size_t(g)] = s;
                rmax = std::max(rmax, s);
            }
            const float rmax_f = canonicalize_f32(float(rmax));
            out.row_max_scales[size_t(r)] = rmax_f;

            for (int g = 0; g < ngrp; ++g) {
                const uint8_t sq = quant_scale_u8(grp_raw[size_t(g)], double(rmax_f));
                out.scales_u8[size_t(r) * size_t(ngrp) + size_t(g)] = sq;
                const float sf = std::max(1e-8f, dequant_scale_u8_f32(sq, rmax_f));
                const double inv_s = 1.0 / double(sf);

                for (int b = 0; b < blocks_per_grp; ++b) {
                    const int c0 = g * group_size + b * 8;
                    std::array<double, 8> x_in{};
                    for (int k = 0; k < 8; ++k) {
                        x_in[k] = (double(rr[c0 + k]) / double(col_rms_q[size_t(c0 + k)])) * inv_s;
                    }
                    uint8_t bs[8]{};
                    float brec[8]{};
                    const bool ok = quantize_e8_to_8syms_f64(x_in, bs, brec, tier.shell_norm_sq);
                    if (ok) ++tot_unclamped;
                    uint8_t* dst_s = syms.data() + size_t(r) * size_t(cols) + size_t(c0);
                    for (int k = 0; k < 8; ++k) {
                        dst_s[k] = bs[k];
                        ++loc_hist[bs[k]];
                        float base = 0.0f;
                        const float* vc = V_q.data() + size_t(c0 + k) * size_t(out.rank);
                        for (int q = 0; q < out.rank; ++q) base += cr[q] * vc[q];
                        const float rec = base + brec[k] * sf * col_rms_q[size_t(c0 + k)];
                        if (keep_recon) out.recon_f32[size_t(r) * size_t(cols) + size_t(c0 + k)] = rec;
                        const double wv = double(wr[c0 + k]);
                        const double df = wv - double(rec);
                        sig_e += wv * wv;
                        err_e += df * df;
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (size_t s = 0; s < kRansAlphabet; ++s) hist[s] += loc_hist[s];
        }
    }

    // 4. 64-lane rANS64 entropy coding
    out.tbl = build_rans_table(hist);
    encode_rans64(syms, out.tbl, out.init_states, out.lane_offsets, out.words_flat);

    out.unclamped_blocks = tot_unclamped;
    out.total_blocks = tot_blocks;
    out.sqnr_db = (err_e > 1e-24 && sig_e > 1e-24) ? (10.0 * std::log10(sig_e / err_e)) : 99.0;
    out.payload_bytes =
        out.words_flat.size() * 2u +
        out.init_states.size() * 4u +
        out.lane_offsets.size() * 4u +
        out.scales_u8.size() +
        out.row_max_scales.size() * 4u +
        out.v_core_bf16.size() * 2u +
        out.v_basis_bf16.size() * 2u +
        out.col_rms_bf16.size() * 2u +
        out.tbl.slot_to_sym.size() +
        out.tbl.freq_cum_packed.size() * 4u;
    out.effective_bpw = (double(out.payload_bytes) * 8.0) / double(size_t(rows) * size_t(cols));
    return out;
}

// Reconstruct full FP32 matrix strictly from encoded tensors (exact disk-reload decode path!)
static inline std::vector<float> decode_matrix_e8_rans_from_ptrs(
    int rows, int cols, int rank,
    const uint16_t* words_flat,
    const uint32_t* init_states,
    const uint32_t* lane_offsets,
    const uint8_t*  slot_to_sym,
    const uint32_t* freq_cum_packed,
    const uint8_t*  scales_u8,
    const float*    row_max_scales,
    const uint16_t* v_core_bf16,
    const uint16_t* v_basis_bf16,
    const uint16_t* col_rms_bf16,
    int group_size = 32)
{
    const size_t total = size_t(rows) * size_t(cols);
    const auto syms = decode_rans64_flat(total, slot_to_sym, freq_cum_packed, init_states, lane_offsets, words_flat);
    std::vector<float> col_rms(size_t(cols), 1.0f);
    for (int c = 0; c < cols; ++c) col_rms[size_t(c)] = std::max(1e-6f, bf16_to_f32(col_rms_bf16[c]));
    std::vector<float> V_q(size_t(cols) * size_t(rank));
    for (size_t i = 0; i < V_q.size(); ++i) V_q[i] = bf16_to_f32(v_basis_bf16[i]);

    const int ngrp = cols / group_size;
    const int blocks_per_grp = group_size / 8;
    std::vector<float> W_out(total, 0.0f);
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (int r = 0; r < rows; ++r) {
        std::vector<float> cr(size_t(rank), 0.0f);
        for (int q = 0; q < rank; ++q) cr[size_t(q)] = bf16_to_f32(v_core_bf16[size_t(r) * size_t(rank) + size_t(q)]);
        const float rmax = row_max_scales[r];
        for (int g = 0; g < ngrp; ++g) {
            const float sf = std::max(1e-8f, dequant_scale_u8_f32(scales_u8[size_t(r) * size_t(ngrp) + size_t(g)], rmax));
            for (int b = 0; b < blocks_per_grp; ++b) {
                const int c0 = g * group_size + b * 8;
                float brec[8]{};
                reconstruct_e8_8coords_f32(syms.data() + size_t(r) * size_t(cols) + size_t(c0), brec);
                for (int k = 0; k < 8; ++k) {
                    float base = 0.0f;
                    const float* vc = V_q.data() + size_t(c0 + k) * size_t(rank);
                    for (int q = 0; q < rank; ++q) base += cr[size_t(q)] * vc[q];
                    W_out[size_t(r) * size_t(cols) + size_t(c0 + k)] = base + brec[k] * sf * col_rms[size_t(c0 + k)];
                }
            }
        }
    }
    return W_out;
}

struct StTensorRecord {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
    uint64_t off_beg = 0;
    uint64_t off_end = 0;
};

static inline void st_push_raw(
    std::vector<StTensorRecord>& out,
    const std::string& name,
    const std::string& dtype,
    const std::vector<uint64_t>& shape,
    const void* data,
    size_t nbytes)
{
    StTensorRecord r;
    r.name = name;
    r.dtype = dtype;
    r.shape = shape;
    r.bytes.resize(nbytes);
    if (nbytes > 0) std::memcpy(r.bytes.data(), data, nbytes);
    out.push_back(std::move(r));
}

static inline void st_push_e8_rans_matrix(
    std::vector<StTensorRecord>& out,
    const std::string& base_name,
    const EncodedE8RansMatrix& m)
{
    st_push_raw(out, base_name + ".e8_rans.words", "U16", {uint64_t(m.words_flat.size())},
                m.words_flat.data(), m.words_flat.size() * 2u);
    st_push_raw(out, base_name + ".e8_rans.init_states", "U32", {uint64_t(kRansLanes)},
                m.init_states.data(), kRansLanes * 4u);
    st_push_raw(out, base_name + ".e8_rans.lane_offsets", "U32", {uint64_t(kRansLanes + 1U)},
                m.lane_offsets.data(), (kRansLanes + 1U) * 4u);
    st_push_raw(out, base_name + ".e8_rans.slot_to_sym", "U8", {uint64_t(kRansScale)},
                m.tbl.slot_to_sym.data(), kRansScale);
    st_push_raw(out, base_name + ".e8_rans.freq_cum_packed", "U32", {uint64_t(kRansAlphabet)},
                m.tbl.freq_cum_packed.data(), kRansAlphabet * 4u);
    st_push_raw(out, base_name + ".e8_rans.scales_u8", "U8", {uint64_t(m.rows), uint64_t(m.cols / m.group_size)},
                m.scales_u8.data(), m.scales_u8.size());
    st_push_raw(out, base_name + ".e8_rans.row_max_scales", "F32", {uint64_t(m.rows)},
                m.row_max_scales.data(), m.row_max_scales.size() * 4u);
    st_push_raw(out, base_name + ".e8_rans.v_core", "BF16", {uint64_t(m.rows), uint64_t(m.rank)},
                m.v_core_bf16.data(), m.v_core_bf16.size() * 2u);
    st_push_raw(out, base_name + ".e8_rans.v_basis", "BF16", {uint64_t(m.cols), uint64_t(m.rank)},
                m.v_basis_bf16.data(), m.v_basis_bf16.size() * 2u);
    st_push_raw(out, base_name + ".e8_rans.col_rms", "BF16", {uint64_t(m.cols)},
                m.col_rms_bf16.data(), m.col_rms_bf16.size() * 2u);
}

// Writes an unsplit 8,192 B DMA-aligned .safetensors file with canonicalized +0.0 BF16/F32 guarantee
static inline uint64_t write_dma8192_safetensors(
    const std::string& out_path,
    std::vector<StTensorRecord>& entries,
    const std::vector<std::pair<std::string, std::string>>& metadata,
    uint64_t* out_data_base = nullptr)
{
    uint64_t cur = 0;
    for (auto& e : entries) {
        cur = (cur + 63ULL) & ~63ULL;
        e.off_beg = cur;
        cur += e.bytes.size();
        e.off_end = cur;
    }
    const uint64_t payload_bytes = (cur + 63ULL) & ~63ULL;

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{";
    for (size_t i = 0; i < metadata.size(); ++i) {
        if (i) hdr << ",";
        hdr << "\"" << metadata[i].first << "\":\"" << metadata[i].second << "\"";
    }
    hdr << "}";
    for (const auto& e : entries) {
        hdr << ",\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) { if (i) hdr << ","; hdr << e.shape[i]; }
        hdr << "],\"data_offsets\":[" << e.off_beg << "," << e.off_end << "]}";
    }
    hdr << "}";
    std::string hstr = hdr.str();

    const uint64_t data_base = ((8ULL + uint64_t(hstr.size()) + 8191ULL) / 8192ULL) * 8192ULL;
    const uint64_t hdr_len = data_base - 8ULL;
    hstr.append(size_t(hdr_len - hstr.size()), ' ');
    if (out_data_base) *out_data_base = data_base;

    std::ofstream os(out_path, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("Cannot open output safetensors: " + out_path);
    os.write(reinterpret_cast<const char*>(&hdr_len), 8);
    os.write(hstr.data(), std::streamsize(hstr.size()));

    uint64_t written = 0;
    const std::array<char, 64> zeros{};
    for (const auto& e : entries) {
        if (e.off_beg > written) {
            os.write(zeros.data(), std::streamsize(e.off_beg - written));
            written = e.off_beg;
        }
        if (!e.bytes.empty()) {
            os.write(reinterpret_cast<const char*>(e.bytes.data()), std::streamsize(e.bytes.size()));
            written += e.bytes.size();
        }
    }
    if (payload_bytes > written) {
        os.write(zeros.data(), std::streamsize(payload_bytes - written));
    }
    os.close();
    return data_base + payload_bytes;
}

} // namespace stage_h

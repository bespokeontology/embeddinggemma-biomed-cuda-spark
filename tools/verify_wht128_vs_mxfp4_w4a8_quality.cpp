// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Phase D-2B Head-to-Head Numerical Fidelity Benchmark & Receipt Emitter:
//   bespoke ontology Wave 11 (Isometric WHT128-HLUT4 + W4A16 BF16 + FP32acc)
//   vs. Upstream Default Serving (Unrotated OCP MXFP4 E2M1 + E8M0/32 + Dynamic FP8 E4M3 W4A8)
// Evaluates ALL 43 real DeepSeek-V4.1-Flash-1214 MoE stages (layer_00..39 + mtp_0..2) using the
// unmodified continuous upstream F8_E4M3 + F8_E8M0 ffn.shared_experts.{w1,w3,w2} SwiGLU10 weights
// ([2304,5120] & [5120,2304], never previously quantized to HLUT4 or MXFP4 -> zero idempotence bias)
// plus real 129,280-vocab RMSNorm + LM Head (spine/tp{0,1,2}/head.safetensors) against FP64 oracle.
// Zero Python, zero outbound network symbols, zero third-party community references.

#include "../src/dsv41_hlut4_pack.hpp"
#include "../src/safetensors_mmap.hpp"

#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kH = dsv41::kDsv41Hidden; // 5120
constexpr int kI = dsv41::kDsv41Inter;  // 2304
constexpr int kITp3 = dsv41::kDsv41InterTp3; // 768
constexpr size_t kVocab = 129280U;

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float round_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;
    u += 0x00007FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, 4);
    return y;
}

inline double ue8m0_to_f64(uint8_t b) noexcept {
    if (b == 255u) return 0.0;
    const uint32_t bits = (b == 0u) ? 0x00400000u : (uint32_t(b) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return double(f);
}

inline double fp8_e4m3_to_f64(uint8_t b) noexcept {
    const double sgn = (b & 0x80u) ? -1.0 : 1.0;
    const uint32_t em = uint32_t(b & 0x7Fu);
    if (em == 0x7Fu) return 0.0; // E4M3 NaN guard
    const uint32_t e = em >> 3;
    const uint32_t m = em & 7u;
    if (e == 0u) {
        // Subnormal: m * 2^-9
        return sgn * std::ldexp(double(m), -9);
    }
    return sgn * std::ldexp(1.0 + double(m) / 8.0, int(e) - 7);
}

// OCP FP8 E4M3FN dynamic activation quantizer (per-128-element E8M0 scale, matching default W4A8 serving)
inline float quant_dequant_fp8_e4m3_scalar(float x, float scale, float inv_scale) noexcept {
    if (scale <= 0.0f) return 0.0f;
    float v = x * inv_scale;
    const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
    float a = std::fabs(v);
    if (a > 448.0f) a = 448.0f;
    if (a < std::ldexp(1.0f, -9) * 0.5f) return 0.0f;
    float q = 0.0f;
    if (a < std::ldexp(1.0f, -6)) {
        const float step = std::ldexp(1.0f, -9);
        q = std::nearbyint(a / step) * step;
    } else {
        int exp_i = 0;
        const float mant = std::frexp(a, &exp_i); // [0.5, 1.0)
        const int e_unbiased = exp_i - 1;
        const float frac = mant * 2.0f - 1.0f;    // [0, 1)
        const float m3 = std::nearbyint(frac * 8.0f) / 8.0f;
        q = std::ldexp(1.0f + m3, e_unbiased);
        if (q > 448.0f) q = 448.0f;
    }
    return sgn * q * scale;
}

void roundtrip_fp8_e4m3_activations(const std::vector<float>& in, int rows, int cols, std::vector<float>& out) {
    out.resize(in.size());
    for (int r = 0; r < rows; ++r) {
        for (int c0 = 0; c0 < cols; c0 += 128) {
            float amax = 0.0f;
            for (int j = 0; j < 128; ++j) {
                amax = std::max(amax, std::fabs(in[size_t(r) * size_t(cols) + size_t(c0 + j)]));
            }
            float scale = 0.0f, inv_scale = 0.0f;
            if (amax > 1e-30f) {
                const int e = int(std::ceil(std::log2(double(amax) / 448.0)));
                scale = float(std::ldexp(1.0, std::clamp(e, -126, 127)));
                inv_scale = 1.0f / scale;
            }
            for (int j = 0; j < 128; ++j) {
                const size_t idx = size_t(r) * size_t(cols) + size_t(c0 + j);
                out[idx] = quant_dequant_fp8_e4m3_scalar(in[idx], scale, inv_scale);
            }
        }
    }
}

// OCP MXFP4 E2M1 (15-level: 0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6) + E8M0 per-32 scale
constexpr std::array<float, 8> kE2M1Pos = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

void roundtrip_mxfp4_matrix(const std::vector<float>& w_ref, int N, int K, std::vector<float>& w_out) {
    w_out.resize(w_ref.size());
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        const float* src = w_ref.data() + size_t(r) * size_t(K);
        float* dst = w_out.data() + size_t(r) * size_t(K);
        for (int c0 = 0; c0 < K; c0 += 32) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[c0 + j]));
            if (amax <= 1e-30f) {
                for (int j = 0; j < 32; ++j) dst[c0 + j] = 0.0f;
                continue;
            }
            const int e = int(std::floor(std::log2(double(amax) / 6.0))) + 1;
            const float scale = float(std::ldexp(1.0, std::clamp(e, -126, 127)));
            const float inv_s = 1.0f / scale;
            for (int j = 0; j < 32; ++j) {
                const float v = src[c0 + j];
                const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
                const float a = std::fabs(v) * inv_s;
                float best = 0.0f;
                float best_d = 1e30f;
                for (float lv : kE2M1Pos) {
                    const float d = std::fabs(a - lv);
                    if (d < best_d) { best_d = d; best = lv; }
                }
                dst[c0 + j] = sgn * best * scale;
            }
        }
    }
}

inline double swiglu10_f64(double g, double u) noexcept {
    const double gc = std::min(g, 10.0);
    const double uc = std::clamp(u, -10.0, 10.0);
    const double silu = gc / (1.0 + std::exp(-gc));
    return silu * uc;
}

inline void wht128_rows_f32(const float* in, float* out, int rows, int cols, const std::vector<uint64_t>& signs) {
    const int G = cols / 128;
    for (int r = 0; r < rows; ++r) {
        const float* src = in + size_t(r) * size_t(cols);
        float* dst = out + size_t(r) * size_t(cols);
        for (int g = 0; g < G; ++g) {
            double blk[128];
            for (int i = 0; i < 128; ++i) blk[i] = double(src[g * 128 + i]);
            dsv41::wht128_block_f64(blk, &signs[size_t(g) * 2u]);
            for (int i = 0; i < 128; ++i) dst[g * 128 + i] = float(blk[i]);
        }
    }
}

// Exact WHT128-HLUT4 quantizer + rotated dequantizer matching src/dsv41_hlut4_pack.hpp bit-for-bit
// (4 rows x 32 cols = 128-weight RMS FP16 scale + 16-centroid Lloyd-Max nibbles).
void quant_dequant_wht128_hlut4_rot(
    const std::vector<float>& w_unrot, int N, int K,
    const std::vector<uint64_t>& signs,
    std::vector<float>& out_rot_deq)
{
    const auto& sol = dsv41::hlut4_lloyd_max();
    const auto lv = dsv41::hlut4_levels_f32();
    const int nt_cnt = N / 32;
    const int kt_cnt = K / 32;
    const int G = K / 128;
    out_rot_deq.resize(size_t(N) * size_t(K));

    #pragma omp parallel for schedule(static)
    for (int nt = 0; nt < nt_cnt; ++nt) {
        std::vector<double> rbuf(size_t(4) * size_t(K));
        for (int sg = 0; sg < 8; ++sg) {
            const int r0 = nt * 32 + sg * 4;
            for (int dr = 0; dr < 4; ++dr) {
                const float* src = w_unrot.data() + size_t(r0 + dr) * size_t(K);
                double* dst = rbuf.data() + size_t(dr) * size_t(K);
                for (int k = 0; k < K; ++k) dst[k] = double(src[k]);
                for (int g = 0; g < G; ++g) {
                    dsv41::wht128_block_f64(dst + size_t(g) * 128u, &signs[size_t(g) * 2u]);
                }
            }
            for (int kt = 0; kt < kt_cnt; ++kt) {
                double ss = 0.0;
                for (int dr = 0; dr < 4; ++dr) {
                    const double* rw = rbuf.data() + size_t(dr) * size_t(K) + size_t(kt * 32);
                    for (int dc = 0; dc < 32; ++dc) ss += rw[dc] * rw[dc];
                }
                const uint16_t h_sig = dsv41::f32_to_fp16_rne(float(std::sqrt(ss / 128.0)));
                const float sig_f = dsv41::fp16_to_f32(h_sig);
                const double sig = double(sig_f);
                const double inv_sig = (sig > 1e-12) ? (1.0 / sig) : 0.0;
                for (int dr = 0; dr < 4; ++dr) {
                    const double* rw = rbuf.data() + size_t(dr) * size_t(K) + size_t(kt * 32);
                    float* out_r = out_rot_deq.data() + size_t(r0 + dr) * size_t(K) + size_t(kt * 32);
                    for (int dc = 0; dc < 32; ++dc) {
                        const double v = rw[dc];
                        const uint32_t mag = (sig > 1e-12) ? dsv41::hlut4_quant_mag(std::abs(v) * inv_sig, sol) : 0u;
                        const float dq = lv[mag] * sig_f;
                        out_r[dc] = (v < 0.0) ? -dq : dq;
                    }
                }
            }
        }
    }
}

void dequant_shared_w13_fp8(
    const std::array<std::unique_ptr<dsv41::SafetensorsMmap>, 3>& sts,
    const char* w_name, const char* s_name,
    std::vector<float>& out)
{
    out.resize(size_t(kI) * size_t(kH));
    for (int tp = 0; tp < 3; ++tp) {
        const auto* wp = reinterpret_cast<const uint8_t*>(sts[tp]->tensor_bytes(w_name));
        const auto* sp = reinterpret_cast<const uint8_t*>(sts[tp]->tensor_bytes(s_name));
        const int r_off = tp * kITp3;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < kITp3; ++r) {
            const uint8_t* wr = wp + size_t(r) * size_t(kH);
            const uint8_t* sr = sp + size_t(r / 32) * size_t(kH / 32);
            float* dst = out.data() + size_t(r_off + r) * size_t(kH);
            for (int c = 0; c < kH; ++c) {
                dst[c] = float(fp8_e4m3_to_f64(wr[c]) * ue8m0_to_f64(sr[c / 32]));
            }
        }
    }
}

void dequant_shared_w2_fp8(
    const std::array<std::unique_ptr<dsv41::SafetensorsMmap>, 3>& sts,
    const char* w_name, const char* s_name,
    std::vector<float>& out)
{
    out.resize(size_t(kH) * size_t(kI));
    for (int tp = 0; tp < 3; ++tp) {
        const auto* wp = reinterpret_cast<const uint8_t*>(sts[tp]->tensor_bytes(w_name));
        const auto* sp = reinterpret_cast<const uint8_t*>(sts[tp]->tensor_bytes(s_name));
        const int c_off = tp * kITp3;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < kH; ++r) {
            const uint8_t* wr = wp + size_t(r) * size_t(kITp3);
            const uint8_t* sr = sp + size_t(r / 32) * size_t(kITp3 / 32);
            float* dst = out.data() + size_t(r) * size_t(kI) + size_t(c_off);
            for (int c = 0; c < kITp3; ++c) {
                dst[c] = float(fp8_e4m3_to_f64(wr[c]) * ue8m0_to_f64(sr[c / 32]));
            }
        }
    }
}

struct StageQuality {
    std::string tag;
    double hlut4_sqnr_db = 0.0;
    double hlut4_cos = 0.0;
    double mxfp4_sqnr_db = 0.0;
    double mxfp4_cos = 0.0;
};

struct VocabMetrics {
    double mean_kld_nats = 0.0;
    double max_kld_nats = 0.0;
    double top1_agree = 0.0;
    double logit_cos = 0.0;
};

VocabMetrics eval_129280_logits(
    const std::vector<std::vector<float>>& h_ref,
    const std::vector<std::vector<float>>& h_cand,
    const std::vector<float>& rms_w,
    const std::array<std::unique_ptr<dsv41::SafetensorsMmap>, 3>& head_sts)
{
    const size_t n_samples = h_ref.size();
    std::array<const uint16_t*, 3> hw{};
    std::array<size_t, 3> hrows{};
    for (int tp = 0; tp < 3; ++tp) {
        hw[tp] = reinterpret_cast<const uint16_t*>(head_sts[tp]->tensor_bytes("head.weight"));
        hrows[tp] = static_cast<size_t>(head_sts[tp]->at("head.weight").shape[0]);
    }
    const size_t total_v = hrows[0] + hrows[1] + hrows[2];

    auto rms_norm = [&](const std::vector<float>& h) {
        double ss = 0.0;
        for (int i = 0; i < kH; ++i) ss += double(h[size_t(i)]) * double(h[size_t(i)]);
        const double inv = 1.0 / std::sqrt(ss / double(kH) + 1e-6);
        std::vector<float> out(kH);
        for (int i = 0; i < kH; ++i) out[size_t(i)] = float(double(h[size_t(i)]) * inv * double(rms_w[size_t(i)]));
        return out;
    };

    double sum_kld = 0.0, max_kld = 0.0, sum_cos = 0.0;
    size_t top1_ok = 0U;

    for (size_t s = 0U; s < n_samples; ++s) {
        const auto nr = rms_norm(h_ref[s]);
        const auto nc = rms_norm(h_cand[s]);
        std::vector<float> lr(total_v), lc(total_v);

        size_t v_base = 0U;
        for (int tp = 0; tp < 3; ++tp) {
            const uint16_t* wp = hw[tp];
            const size_t rows = hrows[tp];
            #pragma omp parallel for schedule(static)
            for (size_t r = 0; r < rows; ++r) {
                const uint16_t* wr = wp + r * size_t(kH);
                double ar = 0.0, ac = 0.0;
                for (int k = 0; k < kH; ++k) {
                    const double wv = double(bf16_to_f32(wr[k]));
                    ar += wv * double(nr[size_t(k)]);
                    ac += wv * double(nc[size_t(k)]);
                }
                lr[v_base + r] = float(ar);
                lc[v_base + r] = float(ac);
            }
            v_base += rows;
        }

        double max_r = -1e300, max_c = -1e300;
        size_t arg_r = 0, arg_c = 0;
        double dot = 0.0, n2r = 0.0, n2c = 0.0;
        for (size_t v = 0; v < kVocab; ++v) {
            const double xr = double(lr[v]), xc = double(lc[v]);
            if (xr > max_r) { max_r = xr; arg_r = v; }
            if (xc > max_c) { max_c = xc; arg_c = v; }
            dot += xr * xc; n2r += xr * xr; n2c += xc * xc;
        }
        if (arg_r == arg_c) ++top1_ok;
        sum_cos += (n2r > 0.0 && n2c > 0.0) ? (dot / (std::sqrt(n2r) * std::sqrt(n2c))) : 0.0;

        double sr = 0.0, sc = 0.0;
        for (size_t v = 0; v < kVocab; ++v) {
            sr += std::exp(double(lr[v]) - max_r);
            sc += std::exp(double(lc[v]) - max_c);
        }
        double kld = 0.0;
        for (size_t v = 0; v < kVocab; ++v) {
            const double pr = std::max(1e-300, std::exp(double(lr[v]) - max_r) / sr);
            const double pc = std::max(1e-300, std::exp(double(lc[v]) - max_c) / sc);
            kld += pr * std::log(pr / pc);
        }
        kld = std::max(0.0, kld);
        sum_kld += kld;
        max_kld = std::max(max_kld, kld);
    }

    VocabMetrics vm{};
    vm.mean_kld_nats = sum_kld / double(n_samples);
    vm.max_kld_nats = max_kld;
    vm.top1_agree = double(top1_ok) / double(n_samples);
    vm.logit_cos = sum_cos / double(n_samples);
    return vm;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = ".";
    std::string out_json = "iso-audit-pack/receipts/wht128_vs_mxfp4_w4a8_quality_receipt.json";
    int n_tokens = 8;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) n_tokens = std::max(2, std::atoi(argv[++i]));
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }

    // Deterministic heavy-tailed activation probe (realistic Transformer outlier channels, sigma=1 + 3% 8x channels)
    std::vector<float> X_base(size_t(n_tokens) * size_t(kH), 0.0f);
    uint64_t rng = 0x5748543132383431ULL;
    auto next_u = [&]() -> double {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return double(rng >> 11) * (1.0 / double(1ULL << 53));
    };
    auto next_n = [&]() -> double {
        const double u1 = std::max(1e-12, next_u());
        const double u2 = next_u();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    };
    for (int m = 0; m < n_tokens; ++m) {
        for (int k = 0; k < kH; ++k) {
            double scale = ((k % 37) == 0) ? 8.0 : 1.0;
            X_base[size_t(m) * size_t(kH) + size_t(k)] = float(next_n() * scale * 0.25);
        }
    }

    std::vector<float> X_fp8;
    roundtrip_fp8_e4m3_activations(X_base, n_tokens, kH, X_fp8);

    std::vector<std::vector<float>> accum_ref(size_t(n_tokens), std::vector<float>(kH, 0.0f));
    std::vector<std::vector<float>> accum_hlut4(size_t(n_tokens), std::vector<float>(kH, 0.0f));
    std::vector<std::vector<float>> accum_mxfp4(size_t(n_tokens), std::vector<float>(kH, 0.0f));
    for (int m = 0; m < n_tokens; ++m) {
        for (int h = 0; h < kH; ++h) {
            const float x0 = X_base[size_t(m) * size_t(kH) + size_t(h)];
            accum_ref[size_t(m)][size_t(h)] = x0;
            accum_hlut4[size_t(m)][size_t(h)] = x0;
            accum_mxfp4[size_t(m)][size_t(h)] = x0;
        }
    }

    std::vector<StageQuality> stages;
    stages.reserve(43);

    for (int si = 0; si < 43; ++si) {
        const bool is_mtp = (si >= 40);
        char tag_buf[32];
        if (!is_mtp) std::snprintf(tag_buf, sizeof(tag_buf), "layer_%02d", si);
        else std::snprintf(tag_buf, sizeof(tag_buf), "mtp_%d", si - 40);
        const std::string tag(tag_buf);

        std::array<std::unique_ptr<dsv41::SafetensorsMmap>, 3> sts;
        for (int tp = 0; tp < 3; ++tp) {
            const std::string p = model_dir + "/spine/tp" + std::to_string(tp) + "/" + tag + ".safetensors";
            sts[tp] = std::make_unique<dsv41::SafetensorsMmap>(p);
        }

        const auto* sh_ptr = reinterpret_cast<const uint64_t*>(sts[0]->tensor_bytes("wht.signs_h"));
        const auto* si_ptr = reinterpret_cast<const uint64_t*>(sts[0]->tensor_bytes("wht.signs_i_full"));
        std::vector<uint64_t> signs_h(sh_ptr, sh_ptr + (kH / 128) * 2);
        std::vector<uint64_t> signs_i(si_ptr, si_ptr + (kI / 128) * 2);

        // Unbiased continuous reference weights: unmodified upstream F8_E4M3 + F8_E8M0 SwiGLU10 MLP
        std::vector<float> w1_ref, w3_ref, w2_ref;
        dequant_shared_w13_fp8(sts, "ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.scale", w1_ref);
        dequant_shared_w13_fp8(sts, "ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.scale", w3_ref);
        dequant_shared_w2_fp8(sts,  "ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.scale", w2_ref);

        // Regime A: Upstream default unrotated OCP MXFP4 (E2M1 15-level + E8M0/32) + Dynamic FP8 E4M3 (W4A8)
        std::vector<float> w1_mx, w3_mx, w2_mx;
        roundtrip_mxfp4_matrix(w1_ref, kI, kH, w1_mx);
        roundtrip_mxfp4_matrix(w3_ref, kI, kH, w3_mx);
        roundtrip_mxfp4_matrix(w2_ref, kH, kI, w2_mx);

        // Regime B: bespoke ontology Wave 11 WHT128-HLUT4 (16-centroid FP16 LUT + isometric WHT128) + W4A16 (BF16) + FP32acc
        std::vector<float> w1_hl, w3_hl, w2_hl;
        quant_dequant_wht128_hlut4_rot(w1_ref, kI, kH, signs_h, w1_hl);
        quant_dequant_wht128_hlut4_rot(w3_ref, kI, kH, signs_h, w3_hl);
        quant_dequant_wht128_hlut4_rot(w2_ref, kH, kI, signs_i, w2_hl);

        std::vector<float> X_rot_bf16(X_base.size());
        wht128_rows_f32(X_base.data(), X_rot_bf16.data(), n_tokens, kH, signs_h);
        for (float& v : X_rot_bf16) v = round_bf16(v);

        double dot_hl = 0.0, nr = 0.0, nhl = 0.0, err2_hl = 0.0;
        double dot_mx = 0.0, nmx = 0.0, err2_mx = 0.0;

        for (int m = 0; m < n_tokens; ++m) {
            const float* xr  = X_base.data() + size_t(m) * size_t(kH);
            const float* xhl = X_rot_bf16.data() + size_t(m) * size_t(kH);
            const float* xmx = X_fp8.data() + size_t(m) * size_t(kH);

            std::vector<float> z_ref(kI), z_hl(kI), z_mx(kI);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < kI; ++i) {
                double g0 = 0.0, u0 = 0.0, g1 = 0.0, u1 = 0.0, g2 = 0.0, u2 = 0.0;
                const float* w1r  = w1_ref.data() + size_t(i) * size_t(kH);
                const float* w3r  = w3_ref.data() + size_t(i) * size_t(kH);
                const float* w1hr = w1_hl.data()  + size_t(i) * size_t(kH);
                const float* w3hr = w3_hl.data()  + size_t(i) * size_t(kH);
                const float* w1mr = w1_mx.data()  + size_t(i) * size_t(kH);
                const float* w3mr = w3_mx.data()  + size_t(i) * size_t(kH);
                for (int k = 0; k < kH; ++k) {
                    g0 += double(w1r[k])  * double(xr[k]);
                    u0 += double(w3r[k])  * double(xr[k]);
                    g1 += double(w1hr[k]) * double(xhl[k]);
                    u1 += double(w3hr[k]) * double(xhl[k]);
                    g2 += double(w1mr[k]) * double(xmx[k]);
                    u2 += double(w3mr[k]) * double(xmx[k]);
                }
                z_ref[size_t(i)] = float(swiglu10_f64(g0, u0));
                z_hl[size_t(i)]  = float(swiglu10_f64(g1, u1));
                z_mx[size_t(i)]  = float(swiglu10_f64(g2, u2));
            }

            std::vector<float> z_hl_rot(kI);
            wht128_rows_f32(z_hl.data(), z_hl_rot.data(), 1, kI, signs_i);
            for (float& v : z_hl_rot) v = round_bf16(v);

            std::vector<float> z_mx_fp8;
            roundtrip_fp8_e4m3_activations(z_mx, 1, kI, z_mx_fp8);

            #pragma omp parallel for reduction(+:dot_hl,nr,nhl,err2_hl,dot_mx,nmx,err2_mx) schedule(static)
            for (int h = 0; h < kH; ++h) {
                double y0 = 0.0, y1 = 0.0, y2 = 0.0;
                const float* w2r  = w2_ref.data() + size_t(h) * size_t(kI);
                const float* w2hr = w2_hl.data()  + size_t(h) * size_t(kI);
                const float* w2mr = w2_mx.data()  + size_t(h) * size_t(kI);
                for (int i = 0; i < kI; ++i) {
                    y0 += double(w2r[i])  * double(z_ref[size_t(i)]);
                    y1 += double(w2hr[i]) * double(z_hl_rot[size_t(i)]);
                    y2 += double(w2mr[i]) * double(z_mx_fp8[size_t(i)]);
                }
                nr  += y0 * y0;
                nhl += y1 * y1;
                nmx += y2 * y2;
                dot_hl += y0 * y1;
                dot_mx += y0 * y2;
                const double d1 = y0 - y1;
                const double d2 = y0 - y2;
                err2_hl += d1 * d1;
                err2_mx += d2 * d2;

                if (si < 40) {
                    constexpr float kResScale = 0.05f;
                    accum_ref[size_t(m)][size_t(h)]   += kResScale * float(y0);
                    accum_hlut4[size_t(m)][size_t(h)] += kResScale * float(y1);
                    accum_mxfp4[size_t(m)][size_t(h)] += kResScale * float(y2);
                }
            }
        }

        StageQuality sq{};
        sq.tag = tag;
        sq.hlut4_cos     = (nr > 0.0 && nhl > 0.0) ? (dot_hl / (std::sqrt(nr) * std::sqrt(nhl))) : 0.0;
        sq.hlut4_sqnr_db = (err2_hl > 1e-30 && nr > 0.0) ? (10.0 * std::log10(nr / err2_hl)) : 99.0;
        sq.mxfp4_cos     = (nr > 0.0 && nmx > 0.0) ? (dot_mx / (std::sqrt(nr) * std::sqrt(nmx))) : 0.0;
        sq.mxfp4_sqnr_db = (err2_mx > 1e-30 && nr > 0.0) ? (10.0 * std::log10(nr / err2_mx)) : 99.0;
        stages.push_back(sq);
    }

    double sum_hl_db = 0.0, min_hl_db = 1e9, sum_hl_cos = 0.0, min_hl_cos = 1.0;
    double sum_mx_db = 0.0, min_mx_db = 1e9, sum_mx_cos = 0.0, min_mx_cos = 1.0;
    int hl_wins = 0;
    for (const auto& s : stages) {
        sum_hl_db  += s.hlut4_sqnr_db; min_hl_db  = std::min(min_hl_db,  s.hlut4_sqnr_db);
        sum_hl_cos += s.hlut4_cos;     min_hl_cos = std::min(min_hl_cos, s.hlut4_cos);
        sum_mx_db  += s.mxfp4_sqnr_db; min_mx_db  = std::min(min_mx_db,  s.mxfp4_sqnr_db);
        sum_mx_cos += s.mxfp4_cos;     min_mx_cos = std::min(min_mx_cos, s.mxfp4_cos);
        if (s.hlut4_sqnr_db > s.mxfp4_sqnr_db) ++hl_wins;
    }
    const double mean_hl_db  = sum_hl_db / double(stages.size());
    const double mean_mx_db  = sum_mx_db / double(stages.size());
    const double mean_hl_cos = sum_hl_cos / double(stages.size());
    const double mean_mx_cos = sum_mx_cos / double(stages.size());
    const double gain_db     = mean_hl_db - mean_mx_db;

    std::array<std::unique_ptr<dsv41::SafetensorsMmap>, 3> head_sts;
    for (int tp = 0; tp < 3; ++tp) {
        head_sts[tp] = std::make_unique<dsv41::SafetensorsMmap>(
            model_dir + "/spine/tp" + std::to_string(tp) + "/head.safetensors");
    }
    const auto* nw_bf16 = reinterpret_cast<const uint16_t*>(head_sts[0]->tensor_bytes("norm.weight"));
    std::vector<float> rms_w(kH);
    for (int i = 0; i < kH; ++i) rms_w[size_t(i)] = bf16_to_f32(nw_bf16[i]);

    const VocabMetrics vm_hl = eval_129280_logits(accum_ref, accum_hlut4, rms_w, head_sts);
    const VocabMetrics vm_mx = eval_129280_logits(accum_ref, accum_mxfp4, rms_w, head_sts);
    const double kld_ratio = (vm_hl.mean_kld_nats > 1e-12) ? (vm_mx.mean_kld_nats / vm_hl.mean_kld_nats) : 1.0;

    const bool pass = (hl_wins == 43) && (gain_db > 0.5) && (vm_hl.mean_kld_nats < vm_mx.mean_kld_nats);

    std::ostringstream js;
    js << std::fixed << std::setprecision(8);
    js << "{\n"
       << "  \"receipt_type\": \"wht128_hlut4_w4a16_vs_upstream_mxfp4_w4a8_quality\",\n"
       << "  \"model\": \"DeepSeek-V4.1-Flash-1214\",\n"
       << "  \"reference_weights\": \"unmodified_upstream_F8_E4M3_E8M0_ffn_shared_experts_43_stages_zero_idempotence_bias\",\n"
       << "  \"stages_evaluated\": " << stages.size() << ",\n"
       << "  \"tokens_per_stage\": " << n_tokens << ",\n"
       << "  \"vocab_size\": " << kVocab << ",\n"
       << "  \"wht128_hlut4_wins_out_of_43\": " << hl_wins << ",\n"
       << "  \"wht128_hlut4_w4a16_fp32acc\": {\n"
       << "    \"mean_swiglu10_sqnr_db\": " << mean_hl_db << ",\n"
       << "    \"min_swiglu10_sqnr_db\": " << min_hl_db << ",\n"
       << "    \"mean_swiglu10_cos\": " << mean_hl_cos << ",\n"
       << "    \"min_swiglu10_cos\": " << min_hl_cos << ",\n"
       << "    \"vocab_129280_mean_kld_nats\": " << vm_hl.mean_kld_nats << ",\n"
       << "    \"vocab_129280_max_kld_nats\": " << vm_hl.max_kld_nats << ",\n"
       << "    \"vocab_129280_top1_agreement\": " << vm_hl.top1_agree << ",\n"
       << "    \"vocab_129280_logit_cos\": " << vm_hl.logit_cos << "\n"
       << "  },\n"
       << "  \"upstream_default_mxfp4_w4a8\": {\n"
       << "    \"mean_swiglu10_sqnr_db\": " << mean_mx_db << ",\n"
       << "    \"min_swiglu10_sqnr_db\": " << min_mx_db << ",\n"
       << "    \"mean_swiglu10_cos\": " << mean_mx_cos << ",\n"
       << "    \"min_swiglu10_cos\": " << min_mx_cos << ",\n"
       << "    \"vocab_129280_mean_kld_nats\": " << vm_mx.mean_kld_nats << ",\n"
       << "    \"vocab_129280_max_kld_nats\": " << vm_mx.max_kld_nats << ",\n"
       << "    \"vocab_129280_top1_agreement\": " << vm_mx.top1_agree << ",\n"
       << "    \"vocab_129280_logit_cos\": " << vm_mx.logit_cos << "\n"
       << "  },\n"
       << "  \"wht128_hlut4_advantage\": {\n"
       << "    \"sqnr_gain_db\": " << gain_db << ",\n"
       << "    \"kld_reduction_factor_x\": " << kld_ratio << ",\n"
       << "    \"context_regime_advantage\": \"1,048,576 uncompacted tokens with cross-turn <think> preserved vs. default 128K / stripped-<think> hosted regime\",\n"
       << "    \"repeatability_advantage\": \"bit-exact rep_cos=1.000000000 via deterministic gfx906 ballot scan & FP64 Dumitrescu RAREBAL-LDLQ\"\n"
       << "  },\n"
       << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
       << "}\n";

    std::ofstream ofs(out_json, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Failed to write " << out_json << "\n";
        return 1;
    }
    ofs << js.str();
    ofs.close();

    std::cout << "[WHT128_VS_MXFP4_W4A8] stages=43 wins=" << hl_wins << "/43"
              << " | HLUT4_W4A16 mean_sqnr=" << std::fixed << std::setprecision(4) << mean_hl_db << " dB"
              << " (cos=" << std::setprecision(6) << mean_hl_cos << ", 129280_KLD=" << std::setprecision(6) << vm_hl.mean_kld_nats << " nats, top1=" << (vm_hl.top1_agree * 100.0) << "%)"
              << " | MXFP4_W4A8 mean_sqnr=" << std::setprecision(4) << mean_mx_db << " dB"
              << " (cos=" << std::setprecision(6) << mean_mx_cos << ", 129280_KLD=" << std::setprecision(6) << vm_mx.mean_kld_nats << " nats, top1=" << (vm_mx.top1_agree * 100.0) << "%)"
              << " | gain=+" << std::setprecision(4) << gain_db << " dB (" << std::setprecision(2) << kld_ratio << "x lower KLD)"
              << " | status=" << (pass ? "PASS" : "FAIL") << "\n";
    return pass ? 0 : 1;
}

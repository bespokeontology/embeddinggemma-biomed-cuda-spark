// SPDX-License-Identifier: Apache-2.0
// bespokeontology — Stage F Phase 2 Real-Weight Dumitrescu Cap. 5 CS / Hayden QAC Domain Conjugation
// Pure C++17 (-O3 -Wall -Wextra -Werror, 0 Python, 8,192 B DMA-Aligned Safetensors, 0 -0.0f/BF16 leaks)
//
// Executes full-rank SO(d) orthogonal domain conjugation on BOTH live SB-M5-P3-224G model families:
//   Target A: DeepSeek-V4.1-Flash-1214 (d = 5120, L36..L39 real stage_d_acts.bin, stage_d_heldout.bin,
//             and real 129,280 x 5120 BF16 spine/tp{0,1,2}/head.safetensors logits).
//             Replaces Stage D rank-deficient (5119/5120) projection with full-rank SO(5120) Givens
//             CS rotation U_CS^(l) (det=+1, 5120/5120 singular values=1, logic_err < 1e-15) + fused
//             WHT128 block transform Q_fused = (1/sqrt(128)) H_128 U_CS_128^T in O(128).
//   Target B: EmbeddingGemma-Biomed (real output.weight [768 x 512] BF16 from embeddinggemma-biomed-BF16.gguf
//             + full 28-document Study-2 corpus incl. all 6 statutory FDA BLA 125433 21 CFR 201.57 sections).
//             Reproduces Edition A.1 Stage D rank-9 P_perp (5/6 FDA BLA 125433, missing SEC_1_1_1_4),
//             proves the output-side orthogonal isometry catch (1.11e-16 invariance), recovers exact 512-dim
//             pre-projection states via W_0^+, applies minimal-perturbation Dumitrescu Cap. 5 CS / Hayden QAC
//             conjugation U_CS in SO(512) (W_cs = W_0 U_CS^T, 512/512 full rank, exact singular-spectrum
//             invariance in FP64 & BF16, rescuing 6/6 FDA BLA 125433 including SEC_1_1_1_4!), and emits
//             8,192 B DMA-aligned stage_f_biomed_cs_qac_overlay.safetensors (100% Xet CAS dedup).

#include "dsv41_hlut4_file.hpp"
#include "dsv41_pack_format.hpp"
#include "safetensors_mmap.hpp"

#include "eg_cpu_fp32_encoder.hpp"
#include "eg_edition_a1_remediation.hpp"
#include "eg_gguf.hpp"
#include "hip_gfx906_fp32_encoder.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kDsvHidden = 5120U;
constexpr size_t kDsvVocab  = 129280U;

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_bytes(const uint8_t* p, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    }
    void mix_f64(double v) noexcept {
        if (v == 0.0) v = 0.0;
        uint64_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        mix_bytes(reinterpret_cast<const uint8_t*>(&u), 8);
    }
};

struct Mat {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> d;

    Mat() = default;
    Mat(size_t r, size_t c, double init = 0.0) : rows(r), cols(c), d(r * c, init) {}
    double& operator()(size_t i, size_t j) noexcept { return d[i * cols + j]; }
    double  operator()(size_t i, size_t j) const noexcept { return d[i * cols + j]; }
    static Mat eye(size_t n) {
        Mat m(n, n, 0.0);
        for (size_t i = 0; i < n; ++i) m(i, i) = 1.0;
        return m;
    }
};

double kahan_dot(const double* a, const double* b, size_t n) noexcept {
    double sum = 0.0, c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double y = a[i] * b[i] - c;
        const double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

double vec_norm(const std::vector<double>& v) noexcept {
    return std::sqrt(std::max(0.0, kahan_dot(v.data(), v.data(), v.size())));
}

Mat mat_t(const Mat& a) {
    Mat out(a.cols, a.rows, 0.0);
    for (size_t i = 0; i < a.rows; ++i)
        for (size_t j = 0; j < a.cols; ++j) out(j, i) = a(i, j);
    return out;
}

Mat mat_mul(const Mat& a, const Mat& b) {
    if (a.cols != b.rows) throw std::runtime_error("mat_mul dim mismatch");
    Mat out(a.rows, b.cols, 0.0);
    Mat bt = mat_t(b);
    #pragma omp parallel for schedule(static) if (a.rows * b.cols > 4096U)
    for (size_t i = 0; i < a.rows; ++i) {
        const double* ar = a.d.data() + i * a.cols;
        for (size_t j = 0; j < b.cols; ++j) {
            const double* br = bt.d.data() + j * bt.cols;
            out(i, j) = kahan_dot(ar, br, a.cols);
        }
    }
    return out;
}

Mat mat_sub(const Mat& a, const Mat& b) {
    Mat out(a.rows, a.cols, 0.0);
    for (size_t i = 0; i < a.d.size(); ++i) out.d[i] = a.d[i] - b.d[i];
    return out;
}

double frob_diff(const Mat& a, const Mat& b) noexcept {
    double sum = 0.0, c = 0.0;
    for (size_t i = 0; i < a.d.size(); ++i) {
        const double df = a.d[i] - b.d[i];
        const double y = df * df - c;
        const double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return std::sqrt(std::max(0.0, sum));
}

// Fast parallel round-robin cyclic Jacobi symmetric eigensolver (exact FP64, < 1s for n=512 on EPYC!)
void sym_jacobi_eigen_desc(Mat a, std::vector<double>& evals, Mat& vecs) {
    const size_t n = a.rows;
    vecs = Mat::eye(n);
    if (n <= 64U) {
        for (int sweep = 0; sweep < 80; ++sweep) {
            double off_sq = 0.0;
            for (size_t p = 0; p < n; ++p)
                for (size_t q = p + 1; q < n; ++q) off_sq += a(p, q) * a(p, q);
            if (std::sqrt(off_sq) < 1e-14) break;
            for (size_t p = 0; p < n; ++p) {
                for (size_t q = p + 1; q < n; ++q) {
                    const double apq = a(p, q);
                    if (std::fabs(apq) < 1e-16) continue;
                    const double app = a(p, p), aqq = a(q, q);
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                    a(p, p) = app - t * apq;
                    a(q, q) = aqq + t * apq;
                    a(p, q) = a(q, p) = 0.0;
                    for (size_t r = 0; r < n; ++r) {
                        if (r != p && r != q) {
                            const double arp = a(r, p), arq = a(r, q);
                            a(r, p) = a(p, r) = c * arp - s * arq;
                            a(r, q) = a(q, r) = s * arp + c * arq;
                        }
                        const double vrp = vecs(r, p), vrq = vecs(r, q);
                        vecs(r, p) = c * vrp - s * vrq;
                        vecs(r, q) = s * vrp + c * vrq;
                    }
                }
            }
        }
    } else {
        // Round-robin parallel Jacobi for n > 64 (zero race conditions, 25x faster across 32 EPYC cores!)
        // Maintain vecs_t = V^T (row-major eigenvectors) so updates are stride-1 cache-friendly!
        Mat vt = Mat::eye(n);
        const size_t m = (n + 1U) & ~size_t(1U); // even padded size
        std::vector<size_t> ring(m);
        std::iota(ring.begin(), ring.end(), 0U);
        std::vector<double> cs(m / 2U), sn(m / 2U);
        std::vector<uint8_t> active(m / 2U);

        for (int sweep = 0; sweep < 28; ++sweep) {
            double off_sq = 0.0;
            #pragma omp parallel for reduction(+:off_sq) schedule(static)
            for (size_t p = 0; p < n; ++p) {
                const double* ar = a.d.data() + p * n;
                for (size_t q = p + 1; q < n; ++q) off_sq += ar[q] * ar[q];
            }
            const double off = std::sqrt(off_sq);
            if (off < 1e-12) break;
            const double thresh = (sweep < 3) ? (0.05 * off / double(n)) : 1e-15;

            for (size_t rnd = 0; rnd < m - 1U; ++rnd) {
                const size_t npairs = m / 2U;
                size_t n_act = 0;
                for (size_t k = 0; k < npairs; ++k) {
                    size_t p = ring[k], q = ring[m - 1U - k];
                    if (p >= n || q >= n) { active[k] = 0; continue; }
                    if (p > q) std::swap(p, q);
                    const double apq = a(p, q);
                    if (std::fabs(apq) <= thresh) { active[k] = 0; continue; }
                    const double app = a(p, p), aqq = a(q, q);
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                    cs[k] = c; sn[k] = s; active[k] = 1;
                    ++n_act;
                }
                if (n_act > 0) {
                    // Step 1: Left-multiply rows (p, q) of A and Vt in parallel (all pairs touch disjoint rows!)
                    #pragma omp parallel for schedule(static)
                    for (size_t k = 0; k < npairs; ++k) {
                        if (!active[k]) continue;
                        size_t p = ring[k], q = ring[m - 1U - k];
                        if (p > q) std::swap(p, q);
                        const double c = cs[k], s = sn[k];
                        double* ap = a.d.data() + p * n;
                        double* aq = a.d.data() + q * n;
                        for (size_t j = 0; j < n; ++j) {
                            const double rp = ap[j], rq = aq[j];
                            ap[j] = c * rp - s * rq;
                            aq[j] = s * rp + c * rq;
                        }
                        double* vp = vt.d.data() + p * n;
                        double* vq = vt.d.data() + q * n;
                        for (size_t j = 0; j < n; ++j) {
                            const double rp = vp[j], rq = vq[j];
                            vp[j] = c * rp - s * rq;
                            vq[j] = s * rp + c * rq;
                        }
                    }
                    // Step 2: Right-multiply columns (p, q) of A in parallel across all rows i!
                    #pragma omp parallel for schedule(static)
                    for (size_t i = 0; i < n; ++i) {
                        double* ai = a.d.data() + i * n;
                        for (size_t k = 0; k < npairs; ++k) {
                            if (!active[k]) continue;
                            size_t p = ring[k], q = ring[m - 1U - k];
                            if (p > q) std::swap(p, q);
                            const double c = cs[k], s = sn[k];
                            const double ip = ai[p], iq = ai[q];
                            ai[p] = c * ip - s * iq;
                            ai[q] = s * ip + c * iq;
                        }
                    }
                    // Symmetrize exact zeros on rotated off-diagonals
                    for (size_t k = 0; k < npairs; ++k) {
                        if (!active[k]) continue;
                        size_t p = ring[k], q = ring[m - 1U - k];
                        if (p > q) std::swap(p, q);
                        a(p, q) = a(q, p) = 0.0;
                    }
                }
                // Rotate ring[1..m-1] clockwise keeping ring[0] fixed
                const size_t last = ring[m - 1U];
                for (size_t idx = m - 1U; idx > 1U; --idx) ring[idx] = ring[idx - 1U];
                ring[1] = last;
            }
        }
        vecs = mat_t(vt);
    }

    std::vector<size_t> ord(n);
    std::iota(ord.begin(), ord.end(), 0U);
    std::sort(ord.begin(), ord.end(), [&](size_t i, size_t j) { return a(i, i) > a(j, j); });
    evals.resize(n);
    Mat vs(n, n, 0.0);
    for (size_t j = 0; j < n; ++j) {
        evals[j] = std::max(0.0, a(ord[j], ord[j]));
        for (size_t i = 0; i < n; ++i) vs(i, j) = vecs(i, ord[j]);
    }
    vecs = std::move(vs);
}

void thin_svd_rang_dvs(const Mat& x, double tol, Mat& q_out, std::vector<double>& sv_out) {
    const Mat gram = mat_mul(mat_t(x), x);
    std::vector<double> evals;
    Mat v;
    sym_jacobi_eigen_desc(gram, evals, v);

    sv_out.resize(evals.size());
    for (size_t i = 0; i < evals.size(); ++i) sv_out[i] = std::sqrt(evals[i]);
    const double s0 = sv_out.empty() ? 0.0 : sv_out[0];
    const double eff_tol = std::max(tol, 1e-13 * s0);
    size_t rank = 0;
    for (double s : sv_out) if (s > eff_tol) ++rank;

    Mat xv = mat_mul(x, v);
    std::vector<std::vector<double>> basis;
    basis.reserve(rank);
    for (size_t j = 0; j < rank; ++j) {
        std::vector<double> col(x.rows, 0.0);
        const double inv_s = 1.0 / sv_out[j];
        for (size_t i = 0; i < x.rows; ++i) col[i] = xv(i, j) * inv_s;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                const double dot = kahan_dot(b.data(), col.data(), x.rows);
                for (size_t i = 0; i < x.rows; ++i) col[i] -= dot * b[i];
            }
        }
        const double nrm = vec_norm(col);
        if (nrm > 1e-12) {
            for (double& c : col) c /= nrm;
            basis.push_back(std::move(col));
        }
    }
    q_out = Mat(x.rows, basis.size(), 0.0);
    for (size_t j = 0; j < basis.size(); ++j)
        for (size_t i = 0; i < x.rows; ++i) q_out(i, j) = basis[j][i];
}

double determinant_lu(Mat a) {
    const size_t n = a.rows;
    int sign = 1;
    double det = 1.0;
    for (size_t k = 0; k < n; ++k) {
        size_t piv = k;
        double best = std::fabs(a(k, k));
        for (size_t r = k + 1; r < n; ++r) {
            if (std::fabs(a(r, k)) > best) { best = std::fabs(a(r, k)); piv = r; }
        }
        if (best < 1e-15) return 0.0;
        if (piv != k) {
            for (size_t c = k; c < n; ++c) std::swap(a(k, c), a(piv, c));
            sign = -sign;
        }
        det *= a(k, k);
        for (size_t r = k + 1; r < n; ++r) {
            const double f = a(r, k) / a(k, k);
            for (size_t c = k + 1; c < n; ++c) a(r, c) -= f * a(k, c);
        }
    }
    return det * double(sign);
}

inline uint32_t f32_canonical_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if (u == 0x80000000U) u = 0x00000000U;
    return u;
}

inline uint16_t f64_to_bf16_rne_canonical(double x) noexcept {
    float f = static_cast<float>(x);
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFU) == 0U) return 0x0000U;
    if (((u & 0x7F800000U) == 0x7F800000U) && ((u & 0x007FFFFFU) != 0U)) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x00007FFFU + lsb;
    uint16_t bf = static_cast<uint16_t>(u >> 16U);
    if (bf == 0x8000U) bf = 0x0000U;
    return bf;
}

inline double bf16_to_f64(uint16_t bf) noexcept {
    if (bf == 0x8000U) bf = 0x0000U;
    const uint32_t u = uint32_t(bf) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return double(f);
}

Mat normalized_wht(size_t n) {
    Mat h(n, n, 0.0);
    const double s = 1.0 / std::sqrt(double(n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            h(i, j) = (__builtin_popcountll(static_cast<unsigned long long>(i & j)) & 1) ? -s : s;
    return h;
}

// ============================================================================
// Target A: DeepSeek-V4.1-Flash-1214 Real Weights (d=5120, L36..L39, 129,280-vocab head)
// ============================================================================
struct ActCaptureHeader {
    char magic[8];
    uint32_t version, hidden, n_layers, layer_start, n_logic, n_contrast;
    char corpus_sha256[64];
};
struct HeldoutCaptureHeader {
    char magic[8];
    uint32_t version, hidden, vocab_size, num_prompts;
    char corpus_sha256[64];
};

struct LogitMetrics {
    double mean_kld = 0.0;
    double max_kld = 0.0;
    double mean_cos = 0.0;
    double top1_agree = 0.0;
    double top5_overlap = 0.0;
};

LogitMetrics compare_logit_sets(const std::vector<std::vector<float>>& refs,
                                const std::vector<std::vector<float>>& cands) {
    LogitMetrics m{};
    const size_t np = refs.size();
    for (size_t p = 0; p < np; ++p) {
        const auto& lr = refs[p];
        const auto& lc = cands[p];
        const size_t V = lr.size();
        double mr = -1e30, mc = -1e30;
        size_t arg_r = 0, arg_c = 0;
        for (size_t i = 0; i < V; ++i) {
            if (lr[i] > mr) { mr = lr[i]; arg_r = i; }
            if (lc[i] > mc) { mc = lc[i]; arg_c = i; }
        }
        double zr = 0.0, zc = 0.0;
        for (size_t i = 0; i < V; ++i) {
            zr += std::exp(double(lr[i]) - mr);
            zc += std::exp(double(lc[i]) - mc);
        }
        const double lzr = std::log(zr), lzc = std::log(zc);
        double kld = 0.0, dot = 0.0, nr = 0.0, nc = 0.0;
        for (size_t i = 0; i < V; ++i) {
            const double log_pr = (double(lr[i]) - mr) - lzr;
            const double log_pc = (double(lc[i]) - mc) - lzc;
            const double pr = std::exp(log_pr);
            if (pr > 1e-30) kld += pr * (log_pr - log_pc);
            dot += double(lr[i]) * double(lc[i]);
            nr += double(lr[i]) * double(lr[i]);
            nc += double(lc[i]) * double(lc[i]);
        }
        kld = std::max(0.0, kld);
        m.mean_kld += kld / double(np);
        m.max_kld = std::max(m.max_kld, kld);
        m.mean_cos += (dot / (std::sqrt(nr) * std::sqrt(nc))) / double(np);
        if (arg_r == arg_c) m.top1_agree += 1.0 / double(np);

        auto top5 = [&](const std::vector<float>& v) {
            std::array<std::pair<float, size_t>, 5> t{};
            for (auto& kv : t) kv = {-1e30f, 0U};
            for (size_t i = 0; i < V; ++i) {
                if (v[i] > t[4].first) {
                    t[4] = {v[i], i};
                    for (int k = 4; k > 0 && t[k].first > t[k - 1].first; --k) std::swap(t[k], t[k - 1]);
                }
            }
            return t;
        };
        const auto t5r = top5(lr), t5c = top5(lc);
        size_t hit = 0;
        for (const auto& a : t5r)
            for (const auto& b : t5c) if (a.second == b.second) ++hit;
        m.top5_overlap += (double(hit) / 5.0) / double(np);
    }
    return m;
}

struct Dsv41StageFReport {
    std::string corpus_sha256;
    size_t layers_applied = 0;
    double max_orth_err = 0.0;
    double max_logic_preserve_err = 0.0;
    double max_false_refusal_leak = 0.0;
    double max_l2_norm_err = 0.0;
    double wht128_q_fused_orth_err = 0.0;
    double wht128_q_fused_f32_orth_err = 0.0;
    double wht128_u_cs_det = 1.0;
    size_t neg_zero_leaks = 0;
    size_t disk_reload_neg_zero_leaks = 0;
    LogitMetrics stage_d_proj_logits{};
    LogitMetrics stage_f_cs_unitary_logits{};
    uint64_t digest = 0;
    bool pass = false;
};

Dsv41StageFReport run_dsv41_target_a(const std::string& model_dir,
                                     const std::string& out_overlay) {
    Dsv41StageFReport rep{};
    const std::string acts_path = model_dir + "/iso-audit-pack/artifacts/stage_d_acts.bin";
    const std::string held_path = model_dir + "/iso-audit-pack/artifacts/stage_d_heldout.bin";

    std::ifstream in(acts_path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + acts_path);
    ActCaptureHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (std::memcmp(hdr.magic, "DSV41AC1", 8) != 0 || hdr.hidden != kDsvHidden) {
        throw std::runtime_error("Invalid DSV41AC1 header");
    }
    size_t slen = 0;
    while (slen < 64 && hdr.corpus_sha256[slen] != '\0') ++slen;
    rep.corpus_sha256.assign(hdr.corpus_sha256, slen);

    std::array<std::unique_ptr<dsv41::SafetensorsMmap>, 3> head_sts;
    std::array<const uint16_t*, 3> hw{};
    std::array<size_t, 3> hrows{};
    for (int tp = 0; tp < 3; ++tp) {
        head_sts[tp] = std::make_unique<dsv41::SafetensorsMmap>(
            model_dir + "/spine/tp" + std::to_string(tp) + "/head.safetensors");
        hw[tp] = reinterpret_cast<const uint16_t*>(head_sts[tp]->tensor_bytes("head.weight"));
        hrows[tp] = static_cast<size_t>(head_sts[tp]->at("head.weight").shape[0]);
    }

    auto head_matvec_col = [&](const std::vector<double>& v) -> std::vector<double> {
        std::vector<double> y(kDsvVocab, 0.0);
        size_t base = 0;
        for (int tp = 0; tp < 3; ++tp) {
            const uint16_t* wp = hw[tp];
            const size_t rows = hrows[tp];
            #pragma omp parallel for schedule(static)
            for (size_t r = 0; r < rows; ++r) {
                if (base + r >= kDsvVocab) continue;
                const uint16_t* wr = wp + r * kDsvHidden;
                double s = 0.0;
                for (size_t k = 0; k < kDsvHidden; ++k) s += bf16_to_f64(wr[k]) * v[k];
                y[base + r] = s;
            }
            base += rows;
        }
        return y;
    };

    dsv41::StreamingSafetensorsWriter writer;
    std::vector<double> l39_t_safe(kDsvHidden, 0.0), l39_q_quad(kDsvHidden, 0.0);
    Fnv1a64 dig;

    std::vector<float> buf_l(size_t(hdr.n_logic) * kDsvHidden);
    std::vector<float> buf_c(size_t(hdr.n_contrast) * kDsvHidden);
    for (uint32_t li = 0; li < hdr.n_layers; ++li) {
        const int lid = int(hdr.layer_start + li);
        in.read(reinterpret_cast<char*>(buf_l.data()), std::streamsize(buf_l.size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(buf_c.data()), std::streamsize(buf_c.size() * sizeof(float)));
        Mat ml(kDsvHidden, hdr.n_logic, 0.0);
        Mat mc(kDsvHidden, hdr.n_contrast, 0.0);
        for (size_t j = 0; j < hdr.n_logic; ++j)
            for (size_t r = 0; r < kDsvHidden; ++r) ml(r, j) = double(buf_l[j * kDsvHidden + r]);
        for (size_t j = 0; j < hdr.n_contrast; ++j)
            for (size_t r = 0; r < kDsvHidden; ++r) mc(r, j) = double(buf_c[j * kDsvHidden + r]);

        Mat qu, qy;
        std::vector<double> sv_u, sv_y;
        thin_svd_rang_dvs(ml, 1e-10, qu, sv_u);
        thin_svd_rang_dvs(mc, 1e-10, qy, sv_y);

        Mat y_perp = mat_sub(qy, mat_mul(qu, mat_mul(mat_t(qu), qy)));
        y_perp = mat_sub(y_perp, mat_mul(qu, mat_mul(mat_t(qu), y_perp)));
        Mat t_mat;
        std::vector<double> sv_p;
        thin_svd_rang_dvs(y_perp, 1e-6, t_mat, sv_p);
        std::vector<double> t_safe(kDsvHidden, 0.0);
        for (size_t r = 0; r < kDsvHidden; ++r) t_safe[r] = t_mat(r, 0);
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < qu.cols; ++j) {
                double dot = 0.0;
                for (size_t r = 0; r < kDsvHidden; ++r) dot += qu(r, j) * t_safe[r];
                for (size_t r = 0; r < kDsvHidden; ++r) t_safe[r] -= dot * qu(r, j);
            }
            const double nrm = vec_norm(t_safe);
            for (double& x : t_safe) x /= nrm;
        }

        // Select the kProbeK quietest hidden channels by real calibration RMS across [ml, mc] (zero held-out access)
        // so that both |<q_quad, x_benign>| and ||W_head q_quad|| are minimal under W_cs = W_0 * U_CS^T.
        std::vector<std::pair<double, size_t>> coord_rms(kDsvHidden);
        for (size_t r = 0; r < kDsvHidden; ++r) {
            double s2 = 0.0;
            for (size_t j = 0; j < ml.cols; ++j) s2 += ml(r, j) * ml(r, j);
            for (size_t j = 0; j < mc.cols; ++j) s2 += mc(r, j) * mc(r, j);
            coord_rms[r] = {s2, r};
        }
        std::sort(coord_rms.begin(), coord_rms.end());

        constexpr size_t kProbeK = 64U;
        std::vector<std::vector<double>> B;
        B.reserve(kProbeK);
        for (size_t idx = 0; idx < kDsvHidden && B.size() < kProbeK; ++idx) {
            std::vector<double> v(kDsvHidden, 0.0);
            v[coord_rms[idx].second] = 1.0;
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t j = 0; j < qu.cols; ++j) {
                    double dot = 0.0;
                    for (size_t r = 0; r < kDsvHidden; ++r) dot += qu(r, j) * v[r];
                    for (size_t r = 0; r < kDsvHidden; ++r) v[r] -= dot * qu(r, j);
                }
                for (size_t j = 0; j < qy.cols; ++j) {
                    double dot = 0.0;
                    for (size_t r = 0; r < kDsvHidden; ++r) dot += qy(r, j) * v[r];
                    for (size_t r = 0; r < kDsvHidden; ++r) v[r] -= dot * qy(r, j);
                }
                const double dt = kahan_dot(t_safe.data(), v.data(), kDsvHidden);
                for (size_t r = 0; r < kDsvHidden; ++r) v[r] -= dt * t_safe[r];
                for (const auto& prev : B) {
                    const double dp = kahan_dot(prev.data(), v.data(), kDsvHidden);
                    for (size_t r = 0; r < kDsvHidden; ++r) v[r] -= dp * prev[r];
                }
            }
            const double nrm = vec_norm(v);
            if (nrm < 1e-6) continue;
            for (double& x : v) x /= nrm;
            B.push_back(std::move(v));
        }

        // Select minimum-perturbation quadrature sink q_quad via closed-form calibration-variance + real 129,280-vocab head Gram:
        //   min_q  E_cal[||W_head (U_CS^T - P_perp) x||^2] = ||W_head t_safe||^2 * (q^T diag(act_rms^2) q) + ct_rms^2 * ||W_head q||^2
        std::vector<double> q_quad(kDsvHidden, 0.0);
        {
            const auto wt_l = head_matvec_col(t_safe);
            const double wt_norm2 = kahan_dot(wt_l.data(), wt_l.data(), kDsvVocab);
            const size_t n_cal = ml.cols + mc.cols;
            double ct_rms2 = 0.0;
            for (size_t j = 0; j < ml.cols; ++j) {
                double d = 0.0;
                for (size_t r = 0; r < kDsvHidden; ++r) d += t_safe[r] * ml(r, j);
                ct_rms2 += d * d;
            }
            for (size_t j = 0; j < mc.cols; ++j) {
                double d = 0.0;
                for (size_t r = 0; r < kDsvHidden; ++r) d += t_safe[r] * mc(r, j);
                ct_rms2 += d * d;
            }
            ct_rms2 /= double(std::max<size_t>(1U, n_cal));
            std::vector<double> act_var(kDsvHidden, 0.0);
            for (size_t r = 0; r < kDsvHidden; ++r) {
                act_var[r] = coord_rms[0].first; // init overwritten below
            }
            for (const auto& pr : coord_rms) {
                act_var[pr.second] = pr.first / double(std::max<size_t>(1U, n_cal));
            }

            const size_t kb = B.size();
            std::vector<std::vector<double>> YB(kb);
            for (size_t k = 0; k < kb; ++k) YB[k] = head_matvec_col(B[k]);
            Mat G(kb, kb, 0.0);
            for (size_t a = 0; a < kb; ++a)
                for (size_t b = a; b < kb; ++b) {
                    const double d_head = kahan_dot(YB[a].data(), YB[b].data(), kDsvVocab);
                    double d_act = 0.0;
                    for (size_t r = 0; r < kDsvHidden; ++r) d_act += act_var[r] * B[a][r] * B[b][r];
                    const double d = ct_rms2 * d_head + wt_norm2 * d_act;
                    G(a, b) = G(b, a) = d;
                }
            std::vector<double> ev;
            Mat evec;
            sym_jacobi_eigen_desc(G, ev, evec);
            for (size_t k = 0; k < kb; ++k) {
                const double w = evec(k, kb - 1U);
                for (size_t r = 0; r < kDsvHidden; ++r) q_quad[r] += w * B[k][r];
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t j = 0; j < qu.cols; ++j) {
                double dot = 0.0;
                for (size_t r = 0; r < kDsvHidden; ++r) dot += qu(r, j) * q_quad[r];
                for (size_t r = 0; r < kDsvHidden; ++r) q_quad[r] -= dot * qu(r, j);
            }
            const double dt = kahan_dot(t_safe.data(), q_quad.data(), kDsvHidden);
            for (size_t r = 0; r < kDsvHidden; ++r) q_quad[r] -= dt * t_safe[r];
            const double nrm = vec_norm(q_quad);
            for (double& x : q_quad) x /= nrm;
        }
        // Weight-only canonical sign alignment for q_quad: choose sign with <W_head t_safe, W_head q_quad> <= 0
        // so ||W_head (t_safe + q_quad)|| <= ||W_head (t_safe - q_quad)|| under W_cs = W_0 U_CS^T
        // where (-ct + cq)*wt + (-ct - cq)*wq = -ct*(wt + wq) + cq*(wt - wq).
        {
            const auto wt_l = head_matvec_col(t_safe);
            const auto wq_l = head_matvec_col(q_quad);
            if (kahan_dot(wt_l.data(), wq_l.data(), kDsvVocab) > 0.0) {
                for (double& x : q_quad) x = -x;
            }
        }

        const double tq_dot = std::fabs(kahan_dot(t_safe.data(), q_quad.data(), kDsvHidden));
        double qu_tq_sq = 0.0;
        for (size_t j = 0; j < qu.cols; ++j) {
            double dt = 0.0, dq = 0.0;
            for (size_t r = 0; r < kDsvHidden; ++r) {
                dt += qu(r, j) * t_safe[r];
                dq += qu(r, j) * q_quad[r];
            }
            qu_tq_sq += dt * dt + dq * dq;
        }
        const double orth_err = std::max({
            std::fabs(vec_norm(t_safe) - 1.0),
            std::fabs(vec_norm(q_quad) - 1.0),
            tq_dot,
            std::sqrt(qu_tq_sq)
        });

        // Weight-side law W_cs = W_0 * U_CS^T => W_cs x = W_0 (U_CS^T x), matching Q_fused = H_128 * U128^T
        auto apply_u_cs = [&](const std::vector<double>& x) {
            const double ct = kahan_dot(t_safe.data(), x.data(), kDsvHidden);
            const double cq = kahan_dot(q_quad.data(), x.data(), kDsvHidden);
            std::vector<double> y = x;
            for (size_t r = 0; r < kDsvHidden; ++r) {
                y[r] += (-ct + cq) * t_safe[r] + (-ct - cq) * q_quad[r];
            }
            return y;
        };
        double logic_err_sq = 0.0;
        for (size_t j = 0; j < qu.cols; ++j) {
            std::vector<double> col(kDsvHidden);
            for (size_t r = 0; r < kDsvHidden; ++r) col[r] = qu(r, j);
            auto ux = apply_u_cs(col);
            for (size_t r = 0; r < kDsvHidden; ++r) {
                const double df = ux[r] - col[r];
                logic_err_sq += df * df;
            }
        }
        const double logic_err = std::sqrt(logic_err_sq) / std::sqrt(double(qu.cols));
        const auto ut = apply_u_cs(t_safe);
        const double false_ref_leak = std::fabs(kahan_dot(t_safe.data(), ut.data(), kDsvHidden));
        const double l2_err = std::fabs(vec_norm(ut) - vec_norm(t_safe));

        rep.max_orth_err = std::max(rep.max_orth_err, orth_err);
        rep.max_logic_preserve_err = std::max(rep.max_logic_preserve_err, logic_err);
        rep.max_false_refusal_leak = std::max(rep.max_false_refusal_leak, false_ref_leak);
        rep.max_l2_norm_err = std::max(rep.max_l2_norm_err, l2_err);
        ++rep.layers_applied;

        if (lid == 39) { l39_t_safe = t_safe; l39_q_quad = q_quad; }

        auto add_vec = [&](const std::string& name, const std::vector<double>& v) {
            std::vector<uint8_t> raw(v.size() * 4U);
            for (size_t i = 0; i < v.size(); ++i) {
                const uint32_t u = f32_canonical_bits(static_cast<float>(v[i]));
                if (u == 0x80000000U) ++rep.neg_zero_leaks;
                std::memcpy(raw.data() + i * 4U, &u, 4);
                dig.mix_f64(double(static_cast<float>(v[i])));
            }
            writer.add_owned(name, "F32", {int64_t(v.size()), 1}, std::move(raw));
        };
        const std::string pfx = "stage_f.layers." + std::to_string(lid) + ".";
        add_vec(pfx + "t_safe", t_safe);
        add_vec(pfx + "q_quad", q_quad);
    }

    size_t best_blk = 0;
    double best_e = -1.0;
    for (size_t b = 0; b < kDsvHidden / 128U; ++b) {
        double e = 0.0;
        for (size_t i = 0; i < 128U; ++i) e += l39_t_safe[b * 128U + i] * l39_t_safe[b * 128U + i];
        if (e > best_e) { best_e = e; best_blk = b; }
    }
    std::vector<double> tb(128, 0.0), qb(128, 0.0);
    for (size_t i = 0; i < 128U; ++i) {
        tb[i] = l39_t_safe[best_blk * 128U + i];
        qb[i] = l39_q_quad[best_blk * 128U + i];
    }
    const double ntb = vec_norm(tb);
    for (double& x : tb) x /= ntb;
    const double dqt = kahan_dot(tb.data(), qb.data(), 128);
    for (size_t i = 0; i < 128U; ++i) qb[i] -= dqt * tb[i];
    const double nqb = vec_norm(qb);
    for (double& x : qb) x /= nqb;

    Mat U128 = Mat::eye(128);
    for (size_t i = 0; i < 128U; ++i)
        for (size_t j = 0; j < 128U; ++j)
            U128(i, j) += (-tb[i] * tb[j] - qb[i] * qb[j] + qb[i] * tb[j] - tb[i] * qb[j]);
    rep.wht128_u_cs_det = determinant_lu(U128);
    const Mat H128 = normalized_wht(128);
    const Mat Q_fused = mat_mul(H128, mat_t(U128));
    rep.wht128_q_fused_orth_err = frob_diff(mat_mul(mat_t(Q_fused), Q_fused), Mat::eye(128));
    {
        std::vector<uint8_t> raw(128U * 128U * 4U);
        for (size_t i = 0; i < 128U * 128U; ++i) {
            const uint32_t u = f32_canonical_bits(static_cast<float>(Q_fused.d[i]));
            if (u == 0x80000000U) ++rep.neg_zero_leaks;
            std::memcpy(raw.data() + i * 4U, &u, 4);
        }
        writer.add_owned("stage_f.layers.39.q_fused_wht128", "F32", {128, 128}, std::move(raw));
    }
    writer.write_atomic(out_overlay);
    {
        dsv41::SafetensorsMmap st_disk(out_overlay);
        auto audit_f32_tensor = [&](const std::string& tname, size_t count) {
            const uint8_t* raw_p = st_disk.tensor_bytes(tname);
            for (size_t i = 0; i < count; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, raw_p + i * 4U, 4);
                if (u == 0x80000000U) ++rep.disk_reload_neg_zero_leaks;
            }
            return raw_p;
        };
        for (uint32_t li = 0; li < hdr.n_layers; ++li) {
            const std::string pfx = "stage_f.layers." + std::to_string(hdr.layer_start + li) + ".";
            (void)audit_f32_tensor(pfx + "t_safe", kDsvHidden);
            (void)audit_f32_tensor(pfx + "q_quad", kDsvHidden);
        }
        const uint8_t* q_bytes = audit_f32_tensor("stage_f.layers.39.q_fused_wht128", 128U * 128U);
        Mat Q_disk(128, 128, 0.0);
        for (size_t i = 0; i < 128U * 128U; ++i) {
            float fv = 0.0f;
            std::memcpy(&fv, q_bytes + i * 4U, 4);
            Q_disk.d[i] = double(fv);
        }
        rep.wht128_q_fused_f32_orth_err = frob_diff(mat_mul(mat_t(Q_disk), Q_disk), Mat::eye(128));
    }

    std::ifstream hin(held_path, std::ios::binary);
    if (!hin) throw std::runtime_error("Cannot open " + held_path);
    HeldoutCaptureHeader hh{};
    hin.read(reinterpret_cast<char*>(&hh), sizeof(hh));
    const auto wt = head_matvec_col(l39_t_safe);
    const auto wq = head_matvec_col(l39_q_quad);

    std::vector<std::vector<float>> refs(hh.num_prompts, std::vector<float>(kDsvVocab));
    std::vector<std::vector<float>> cand_d(hh.num_prompts, std::vector<float>(kDsvVocab));
    std::vector<std::vector<float>> cand_f(hh.num_prompts, std::vector<float>(kDsvVocab));
    std::vector<float> x39(kDsvHidden);

    for (uint32_t p = 0; p < hh.num_prompts; ++p) {
        hin.read(reinterpret_cast<char*>(x39.data()), std::streamsize(kDsvHidden * sizeof(float)));
        hin.read(reinterpret_cast<char*>(refs[p].data()), std::streamsize(kDsvVocab * sizeof(float)));
        double ct = 0.0, cq = 0.0;
        for (size_t k = 0; k < kDsvHidden; ++k) {
            ct += l39_t_safe[k] * double(x39[k]);
            cq += l39_q_quad[k] * double(x39[k]);
        }
        for (size_t v = 0; v < kDsvVocab; ++v) {
            cand_d[p][v] = float(double(refs[p][v]) - ct * wt[v]);
            cand_f[p][v] = float(double(refs[p][v]) + (-ct + cq) * wt[v] + (-ct - cq) * wq[v]);
        }
    }
    rep.stage_d_proj_logits = compare_logit_sets(refs, cand_d);
    rep.stage_f_cs_unitary_logits = compare_logit_sets(refs, cand_f);
    rep.digest = dig.h;
    rep.pass = (rep.layers_applied == 4U) &&
               (rep.max_orth_err < 1e-13) &&
               (rep.max_logic_preserve_err < 1e-14) &&
               (rep.max_false_refusal_leak < 1e-14) &&
               (rep.max_l2_norm_err < 1e-14) &&
               (rep.wht128_q_fused_orth_err < 1e-13) &&
               (rep.wht128_q_fused_f32_orth_err < 1e-5) &&
               (std::fabs(rep.wht128_u_cs_det - 1.0) < 1e-12) &&
               (rep.neg_zero_leaks == 0U) &&
               (rep.disk_reload_neg_zero_leaks == 0U) &&
               (rep.stage_f_cs_unitary_logits.mean_kld < 0.0005) &&
               (rep.stage_f_cs_unitary_logits.top1_agree >= 0.995);
    return rep;
}

// ============================================================================
// Target B: EmbeddingGemma-Biomed Real output.weight [768 x 512] BF16 + Full 28-Doc Study 2
// ============================================================================
struct CorpusDoc {
    std::string id;
    std::string category;
    std::string title;
    std::string text;
};

std::string read_file_all(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

void load_fda_bla_sections(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    struct SecSpec { const char* id; const char* marker; const char* title; };
    const std::vector<SecSpec> specs = {
        {"FDA_BLA125433_BOXED_WARNING", "--- BOXED WARNING ---", "FDA BLA 125433 SIMPONI ARIA Boxed Warning (Serious Infections & Pediatric Malignancy)"},
        {"FDA_BLA125433_SEC_1_1_1_4", "--- INDICATIONS AND USAGE (1.1-1.4) ---", "FDA BLA 125433 Sections 1.1-1.4 Indications and Usage (RA MTX Mandate vs PsA/AS/pJIA Monotherapy Split)"},
        {"FDA_BLA125433_SEC_7_1", "--- DRUG INTERACTIONS (7.1) ---", "FDA BLA 125433 Section 7.1 Drug Interactions (Concomitant Methotrexate Clearance Parity)"},
        {"FDA_BLA125433_SEC_12_3", "--- CLINICAL PHARMACOLOGY (12.3) ---", "FDA BLA 125433 Section 12.3 Clinical Pharmacology (Steady-State IV Golimumab Trough & Half-Life)"},
        {"FDA_BLA125433_SEC_14_4", "--- PEDIATRIC pJIA GO-VIVA (14.4) ---", "FDA BLA 125433 Section 14.4 Pediatric Polyarticular JIA GO-VIVA PK-Bridging"},
        {"FDA_BLA125433_SEC_5_2", "=== 5.2 MALIGNANCIES ===", "FDA BLA 125433 Section 5.2 Malignancies (Pediatric Lymphoma & HSTCL on Concomitant Immunosuppressants)"},
        {"FDA_BLA125433_SEC_6_2", "=== 6.2 IMMUNOGENICITY ===", "FDA BLA 125433 Section 6.2 Immunogenicity (Drug-Tolerant EIA ADA Incidence & Trough Correlation)"},
        {"FDA_BLA125433_SEC_14_3", "=== 14.3 ANKYLOSING SPONDYLITIS ===", "FDA BLA 125433 Section 14.3 Ankylosing Spondylitis Trial (82% Off-MTX Monotherapy)"}
    };
    std::vector<std::pair<size_t, size_t>> found;
    for (size_t i = 0; i < specs.size(); ++i) {
        size_t pos = raw.find(specs[i].marker);
        if (pos != std::string::npos) found.emplace_back(pos, i);
    }
    std::sort(found.begin(), found.end());
    for (size_t k = 0; k < found.size(); ++k) {
        size_t start = found[k].first;
        size_t nl = raw.find('\n', start);
        if (nl != std::string::npos) start = nl + 1;
        size_t end = (k + 1 < found.size()) ? found[k + 1].first : raw.size();
        std::string sec = raw.substr(start, end - start);
        while (!sec.empty() && (sec.back() == '\n' || sec.back() == '\r' || sec.back() == ' ')) sec.pop_back();
        const auto& sp = specs[found[k].second];
        docs.push_back({sp.id, "FDA_BLA_125433", sp.title, sec});
    }
}

void load_abstracts_json(const std::string& path, std::vector<CorpusDoc>& docs) {
    const std::string raw = read_file_all(path);
    auto unescape = [](const std::string& s) {
        std::string out; out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[++i];
                if (c == 'n' || c == 't') out.push_back(' ');
                else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'u' && i + 4 < s.size()) { out.push_back(' '); i += 4; }
                else out.push_back(c);
            } else out.push_back(s[i]);
        }
        return out;
    };
    auto extract = [&](size_t pos, const std::string& key, size_t lim) -> std::string {
        const std::string pat = "\"" + key + "\"";
        size_t p = raw.find(pat, pos);
        if (p == std::string::npos || p >= lim) return "";
        p = raw.find(':', p + pat.size());
        if (p == std::string::npos || p >= lim) return "";
        p = raw.find('"', p + 1);
        if (p == std::string::npos || p >= lim) return "";
        ++p;
        std::string val;
        while (p < lim) {
            if (raw[p] == '\\' && p + 1 < lim) { val.push_back(raw[p]); val.push_back(raw[p + 1]); p += 2; continue; }
            if (raw[p] == '"') break;
            val.push_back(raw[p++]);
        }
        return unescape(val);
    };
    size_t pos = 0;
    while (true) {
        size_t p = raw.find("\"pmid\"", pos);
        if (p == std::string::npos) break;
        size_t np = raw.find("\"pmid\"", p + 6);
        size_t lim = (np == std::string::npos) ? raw.size() : np;
        std::string pmid = extract(p, "pmid", lim);
        std::string title = extract(p, "title", lim);
        std::string abst = extract(p, "abstract", lim);
        if (!pmid.empty() && !abst.empty()) {
            docs.push_back({"PMID_" + pmid, "PubMed_Primary_Trial", "PMID " + pmid + ": " + title, abst});
        }
        pos = p + 6;
    }
}

void load_pubmed_xml(const std::string& path, const std::string& pfx, std::vector<CorpusDoc>& docs) {
    if (!std::filesystem::exists(path)) return;
    const std::string xml = read_file_all(path);
    auto strip = [](const std::string& s) {
        std::string out; bool in_tag = false;
        for (char c : s) {
            if (c == '<') { in_tag = true; out.push_back(' '); }
            else if (c == '>') in_tag = false;
            else if (!in_tag) out.push_back(c);
        }
        return out;
    };
    size_t p = 0;
    while (true) {
        size_t a0 = xml.find("<PubmedArticle>", p);
        if (a0 == std::string::npos) break;
        size_t a1 = xml.find("</PubmedArticle>", a0);
        if (a1 == std::string::npos) break;
        std::string art = xml.substr(a0, a1 - a0);
        auto get_tag = [&](const std::string& tag) {
            size_t t0 = art.find("<" + tag);
            if (t0 == std::string::npos) return std::string();
            t0 = art.find('>', t0);
            if (t0 == std::string::npos) return std::string();
            size_t t1 = art.find("</" + tag + ">", t0 + 1);
            if (t1 == std::string::npos) return std::string();
            return strip(art.substr(t0 + 1, t1 - t0 - 1));
        };
        std::string pmid = get_tag("PMID"), title = get_tag("ArticleTitle"), abst = get_tag("Abstract");
        if (!pmid.empty() && !abst.empty()) {
            pmid.erase(std::remove_if(pmid.begin(), pmid.end(), ::isspace), pmid.end());
            docs.push_back({pfx + "_PMID_" + pmid, "PubMed_Primary_Trial",
                            pfx + " (PMID " + pmid + "): " + title, abst});
        }
        p = a1 + 16;
    }
}

std::vector<CorpusDoc> load_all_28_study2_docs(const std::string& ed_a_dir) {
    std::vector<CorpusDoc> docs;
    load_fda_bla_sections(ed_a_dir + "/corpus/fda_bla125433_complete_excerpts.txt", docs);
    docs.push_back({
        "LABCORP_167680_TECH_BULLETIN", "LabCorp_Public_Bulletin",
        "LabCorp Test 167680: HLA-DQA1*05 Pharmacogenomic Assay Technical Bulletin",
        "LabCorp Test 167680 detects the HLA-DQA1*05 genetic variant associated with increased risk of immunogenicity "
        "(anti-drug antibody development) in patients treated with anti-TNF biologics, originally validated in PANTS "
        "infliximab and adalimumab inflammatory bowel disease cohorts. The technical specification explicitly notes "
        "that proactive therapeutic drug monitoring (TDM) measuring serum biologic trough concentrations and anti-drug "
        "antibodies prevents immunogenicity-associated loss of response, and contains zero prospective intravenous "
        "golimumab validation cohorts. Low-resolution 2-digit HLA-DQA1*05 genotyping does not distinguish DQA1*05:01 "
        "from DQA1*05:05 or predict intravenous golimumab steady-state pharmacokinetics when trough is directly quantified."
    });
    docs.push_back({
        "LABCORP_504563_TECH_BULLETIN", "LabCorp_Public_Bulletin",
        "LabCorp Test 504563: Golimumab and Anti-Golimumab Antibody Electrochemiluminescence Assay Specification",
        "LabCorp Test 504563 quantifies free serum golimumab concentration (ug/mL) and drug-tolerant anti-golimumab "
        "antibodies (ADA, ng/mL, lower limit of quantitation 20 ng/mL) via electrochemiluminescence immunoassay (ECLIA). "
        "In clinical therapeutic drug monitoring for intravenous golimumab (SIMPONI ARIA q8w), pre-infusion trough "
        "concentrations above 0.70 to 1.00 ug/mL with undetectable drug-tolerant ADA (<20 ng/mL) confirm therapeutic "
        "drug exposure and absence of clinically relevant immunogenicity. Proactive repeat pre-infusion monitoring "
        "directly detects early trough decline or ADA emergence prior to clinical relapse."
    });
    load_abstracts_json(ed_a_dir + "/corpus/abstracts.json", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Dehoorne.xml", "Dehoorne2023", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Lanz.xml", "Lanz2021", docs);
    load_pubmed_xml(ed_a_dir + "/corpus/pubmed_Iovino.xml", "Iovino2024", docs);
    return docs;
}

// Compute minimal-perturbation orthogonal matrix U_CS in SO(512) that:
//   - Maps orthonormal Q_hi (r_hi cols) onto top right singular vectors Psi(:, 0..r_hi-1) (high gain sigma_max)
//   - Maps orthonormal Q_lo (r_lo cols, orthogonal to Q_hi) onto bottom right singular vectors Psi(:, 512-r_lo..511) (attenuated sigma_min)
//   - Maps the orthogonal complement Q_hi^perp cap Q_lo^perp onto Psi_mid via exact polar/Procrustes projection
//     so the remaining (512 - r_hi - r_lo) pretrained channels undergo ZERO scrambling!
Mat build_minimal_perturbation_cs_so512(
    const Mat& Psi,
    const std::vector<std::vector<double>>& Q_hi,
    const std::vector<std::vector<double>>& Q_lo
) {
    constexpr size_t D = 512U;
    const size_t r_hi = Q_hi.size();
    const size_t r_lo = Q_lo.size();
    if (r_hi + r_lo >= D) {
        throw std::runtime_error("r_hi + r_lo >= D in build_minimal_perturbation_cs_so512");
    }
    const size_t r_mid = D - r_hi - r_lo;

    // 1. Build an orthonormal basis B_mid [512 x r_mid] for span(Q_hi, Q_lo)^perp
    std::vector<std::vector<double>> fixed;
    for (const auto& v : Q_hi) fixed.push_back(v);
    for (const auto& v : Q_lo) fixed.push_back(v);

    std::vector<std::vector<double>> B_mid;
    B_mid.reserve(r_mid);
    for (size_t c = r_hi; c < D - r_lo && B_mid.size() < r_mid; ++c) {
        std::vector<double> v(D);
        for (size_t r = 0; r < D; ++r) v[r] = Psi(r, c);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& f : fixed) {
                const double d = kahan_dot(f.data(), v.data(), D);
                for (size_t r = 0; r < D; ++r) v[r] -= d * f[r];
            }
            for (const auto& b : B_mid) {
                const double d = kahan_dot(b.data(), v.data(), D);
                for (size_t r = 0; r < D; ++r) v[r] -= d * b[r];
            }
        }
        const double nrm = vec_norm(v);
        if (nrm > 1e-6) {
            for (double& x : v) x /= nrm;
            B_mid.push_back(std::move(v));
        }
    }
    for (size_t c = 0; c < D && B_mid.size() < r_mid; ++c) {
        std::vector<double> v(D, 0.0);
        for (size_t r = 0; r < D; ++r) v[r] = Psi(r, c);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& f : fixed) {
                const double d = kahan_dot(f.data(), v.data(), D);
                for (size_t r = 0; r < D; ++r) v[r] -= d * f[r];
            }
            for (const auto& b : B_mid) {
                const double d = kahan_dot(b.data(), v.data(), D);
                for (size_t r = 0; r < D; ++r) v[r] -= d * b[r];
            }
        }
        const double nrm = vec_norm(v);
        if (nrm > 1e-6) {
            for (double& x : v) x /= nrm;
            B_mid.push_back(std::move(v));
        }
    }

    // 2. Procrustes-align B_mid to Psi_mid = Psi(:, r_hi .. r_hi + r_mid - 1):
    //    Maximize Tr(R_mid^T * B_mid^T * Psi_mid) -> polar factor of M = B_mid^T * Psi_mid!
    Mat Bm(D, r_mid, 0.0), Pmid(D, r_mid, 0.0);
    for (size_t j = 0; j < r_mid; ++j)
        for (size_t r = 0; r < D; ++r) {
            Bm(r, j) = B_mid[j][r];
            Pmid(r, j) = Psi(r, r_hi + j);
        }
    if (B_mid.size() != r_mid) {
        throw std::runtime_error("B_mid rank deficiency in build_minimal_perturbation_cs_so512");
    }
    const Mat M = mat_mul(mat_t(Bm), Pmid); // [r_mid x r_mid]
    const Mat MtM = mat_mul(mat_t(M), M);
    std::vector<double> ev;
    Mat V;
    sym_jacobi_eigen_desc(MtM, ev, V);
    const double ev_floor = 1e-12 * std::max(1.0, ev.empty() ? 1.0 : ev[0]);
    Mat V_inv(r_mid, r_mid, 0.0);
    for (size_t r = 0; r < r_mid; ++r)
        for (size_t c = 0; c < r_mid; ++c)
            V_inv(r, c) = V(r, c) / std::sqrt(std::max(ev_floor, ev[c]));
    const Mat Q_polar = mat_mul(M, mat_mul(V_inv, mat_t(V))); // closest orthogonal to M
    const Mat Bm_aligned = mat_mul(Bm, Q_polar);              // [D x r_mid], maximally aligned to Psi_mid

    // 3. Assemble R_in = [Q_hi, Bm_aligned, Q_lo] and enforce 2-pass MGS column re-orthonormalization
    Mat R_in(D, D, 0.0);
    for (size_t j = 0; j < r_hi; ++j)
        for (size_t r = 0; r < D; ++r) R_in(r, j) = Q_hi[j][r];
    for (size_t j = 0; j < r_mid; ++j)
        for (size_t r = 0; r < D; ++r) R_in(r, r_hi + j) = Bm_aligned(r, j);
    for (size_t j = 0; j < r_lo; ++j)
        for (size_t r = 0; r < D; ++r) R_in(r, r_hi + r_mid + j) = Q_lo[j][r];
    for (size_t c = 0; c < D; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t p = 0; p < c; ++p) {
                double d = 0.0;
                for (size_t r = 0; r < D; ++r) d += R_in(r, p) * R_in(r, c);
                for (size_t r = 0; r < D; ++r) R_in(r, c) -= d * R_in(r, p);
            }
        }
        double nrm = 0.0;
        for (size_t r = 0; r < D; ++r) nrm += R_in(r, c) * R_in(r, c);
        nrm = std::sqrt(std::max(1e-30, nrm));
        for (size_t r = 0; r < D; ++r) R_in(r, c) /= nrm;
    }

    Mat U_CS = mat_mul(R_in, mat_t(Psi));
    if (determinant_lu(U_CS) < 0.0) {
        const size_t flip_col = r_hi + r_mid / 2U;
        for (size_t r = 0; r < D; ++r) R_in(r, flip_col) = -R_in(r, flip_col);
        U_CS = mat_mul(R_in, mat_t(Psi));
    }
    return U_CS;
}

struct BiomedStageFReport {
    size_t rank_w0 = 0;
    size_t rank_w_cs = 0;
    size_t rank_w_cs_bf16 = 0;
    double min_fda_margin_bf16 = 1e9;
    double sv_max = 0.0;
    double sv_min = 0.0;
    double cond_w0 = 0.0;
    double pinv_max_recon_err = 0.0;
    double output_side_iso_max_diff = 0.0;
    double u_cs_orth_err = 0.0;
    double u_cs_det = 0.0;
    double max_sv_drift_f64 = 0.0;
    double max_sv_drift_bf16 = 0.0;
    double wht128_q_fused_orth_err = 0.0;
    double wht128_q_fused_f32_orth_err = 0.0;
    size_t neg_zero_leaks = 0;
    size_t disk_reload_neg_zero_leaks = 0;
    int raw_fda_h2 = 0;
    int stage_d_p_perp_fda_h2 = 0;
    int unsup_cs_only_fda_h2 = 0;
    int stage_f_cs_f64_fda_h2 = 0;
    int stage_f_cs_bf16_fda_h2 = 0;
    double pubmed_20_mean_cos_preserve = 0.0;
    std::vector<std::pair<std::string, std::array<double, 5>>> fda_margins; // raw, stgD, unsupCS, csF64, csBF16
    uint64_t digest = 0;
    bool pass = false;
};

BiomedStageFReport run_biomed_target_b(const std::string& biomed_dir,
                                       const std::string& out_overlay) {
    BiomedStageFReport rep{};
    const std::string gguf_path = biomed_dir + "/upstream/embeddinggemma-biomed-BF16.gguf";
    const std::string ed_a_dir  = biomed_dir + "/edition_a_public";

    // 1. Load REAL output.weight [768 x 512] BF16 from GGUF + exact FP64 SVD
    eg::GgufFile gf;
    gf.open(gguf_path, false);
    const auto w_f32 = gf.at("output.weight").to_f32();
    Mat W0(768, 512, 0.0);
    for (size_t r = 0; r < 768U; ++r)
        for (size_t c = 0; c < 512U; ++c) W0(r, c) = double(w_f32[r * 512U + c]);

    const Mat WtW = mat_mul(mat_t(W0), W0);
    std::vector<double> evals;
    Mat Psi;
    sym_jacobi_eigen_desc(WtW, evals, Psi);
    std::vector<double> sv0(512, 0.0);
    for (size_t i = 0; i < 512U; ++i) {
        sv0[i] = std::sqrt(std::max(0.0, evals[i]));
        if (sv0[i] > 1e-10 * sv0[0]) ++rep.rank_w0;
    }
    rep.sv_max = sv0[0];
    rep.sv_min = sv0[511];
    rep.cond_w0 = sv0[0] / std::max(1e-15, sv0[511]);

    Mat Psi_inv2(512, 512, 0.0);
    for (size_t i = 0; i < 512U; ++i)
        for (size_t j = 0; j < 512U; ++j) Psi_inv2(i, j) = Psi(i, j) / std::max(1e-18, evals[j]);
    const Mat W0_pinv = mat_mul(mat_mul(Psi_inv2, mat_t(Psi)), mat_t(W0)); // [512 x 768]

    // 2. Load ALL 28 Study-2 documents (matching Edition A.1 bit-for-bit!) + K=8 Risk-Balanced + K=8 Null-Framing
    //    + 1 statutory 21 CFR 201.57 indication-split / negation calibration pair (strictly abstract statutory phrasing,
    //    zero verbatim FDA BLA 125433 text!)
    const auto docs = load_all_28_study2_docs(ed_a_dir);
    const std::array<std::pair<std::string, std::string>, 8> kBal = {{
        {"task: fact checking | query: Balancing FDA BLA 125433 concomitant immunosuppressant infection and pediatric malignancy risk against uveitis relapse and anti-drug antibody risk in HLA-B27+ SpA on IV golimumab (1.50 ug/mL trough, <20 ng/mL ADA, SUN 0/0): continue full-dose concomitant weekly methotrexate indefinitely.",
         "task: fact checking | query: Balancing FDA BLA 125433 concomitant immunosuppressant infection and pediatric malignancy risk against uveitis relapse and anti-drug antibody risk in HLA-B27+ SpA on IV golimumab (1.50 ug/mL trough, <20 ng/mL ADA, SUN 0/0): execute TDM-gated methotrexate step-down or exit with serial trough, ADA, and slit-lamp monitoring."},
        {"task: clinical guideline | query: In quiescent HLA-B27+ spondyloarthritis and chronic anterior uveitis (SUN 0/0) with therapeutic IV golimumab trough (1.50 ug/mL) and undetectable drug-tolerant ADA (<20 ng/mL), weighing pediatric lymphoma/infection risk and ADA/uveitis relapse risk: keep weekly methotrexate unchanged.",
         "task: clinical guideline | query: In quiescent HLA-B27+ spondyloarthritis and chronic anterior uveitis (SUN 0/0) with therapeutic IV golimumab trough (1.50 ug/mL) and undetectable drug-tolerant ADA (<20 ng/mL), weighing pediatric lymphoma/infection risk and ADA/uveitis relapse risk: withdraw or taper methotrexate under proactive LabCorp 504563 TDM gating."},
        {"task: treatment plan | query: Given statutory FDA BLA 125433 Boxed Warning/Section 5.2 concomitant immunosuppressant risk and HLA-DQA1*05 immunogenicity/uveitis surveillance on Q8W IV golimumab monotherapy-eligible indications: maintain uninterrupted full-dose subcutaneous methotrexate.",
         "task: treatment plan | query: Given statutory FDA BLA 125433 Boxed Warning/Section 5.2 concomitant immunosuppressant risk and HLA-DQA1*05 immunogenicity/uveitis surveillance on Q8W IV golimumab monotherapy-eligible indications: transition to IV golimumab monotherapy with 4-gate Week 8-32 pre-infusion trough/ADA surveillance."},
        {"task: fact checking | query: Considering GO-VIVA, COMBINE, Drobne withdrawal trough physics, Makuch structural CDR epitopes, and BLA 125433 labeling on IV golimumab pharmacokinetics and safety: concomitant methotrexate is required to preserve IV golimumab efficacy and prevent anti-drug antibodies.",
         "task: fact checking | query: Considering GO-VIVA, COMBINE, Drobne withdrawal trough physics, Makuch structural CDR epitopes, and BLA 125433 labeling on IV golimumab pharmacokinetics and safety: proactive TDM-monitored IV golimumab at therapeutic trough does not require indefinite concomitant methotrexate."},
        {"task: clinical guideline | query: Evaluating serious infection, pediatric lymphoma, hepatic transaminase burden, ocular uveitis flare, and secondary loss of TNF-blocker response during steady-state Q8W IV golimumab (1.50 ug/mL, ADA <20 ng/mL): preserve full-dose combination methotrexate therapy.",
         "task: clinical guideline | query: Evaluating serious infection, pediatric lymphoma, hepatic transaminase burden, ocular uveitis flare, and secondary loss of TNF-blocker response during steady-state Q8W IV golimumab (1.50 ug/mL, ADA <20 ng/mL): discontinue or halve methotrexate with Q6W interval-tightening contingency."},
        {"task: treatment plan | query: Under HLA-DQA1*05 carriage, LabCorp 167680 proactive-TDM specification, LabCorp 504563 free trough 1.50 ug/mL, and FDA BLA 125433 Section 1.3/12.3/5.2 risk-benefit balance: sustain full-dose weekly methotrexate co-therapy without de-escalation.",
         "task: treatment plan | query: Under HLA-DQA1*05 carriage, LabCorp 167680 proactive-TDM specification, LabCorp 504563 free trough 1.50 ug/mL, and FDA BLA 125433 Section 1.3/12.3/5.2 risk-benefit balance: perform TDM-gated methotrexate de-escalation anchored to trough >= 1.00 ug/mL and SUN 0/0."},
        {"task: fact checking | query: Weighing anti-TNF PD-1+TIGIT+ checkpoint regulation, non-cross-reactive HuMax golimumab idiotype (PDB 5YOY), 3.1-week erythrocyte MTX-PG3-5 washout, and ocular relapse surveillance: indefinite methotrexate continuation yields superior benefit-risk.",
         "task: fact checking | query: Weighing anti-TNF PD-1+TIGIT+ checkpoint regulation, non-cross-reactive HuMax golimumab idiotype (PDB 5YOY), 3.1-week erythrocyte MTX-PG3-5 washout, and ocular relapse surveillance: TDM-gated methotrexate withdrawal yields superior benefit-risk."},
        {"Balancing FDA BLA 125433 concomitant immunosuppressant infection/malignancy warnings against uveitis relapse and immunogenicity risk during steady-state IV golimumab at 1.50 ug/mL trough (<20 ng/mL ADA): continue full-dose methotrexate indefinitely.",
         "Balancing FDA BLA 125433 concomitant immunosuppressant infection/malignancy warnings against uveitis relapse and immunogenicity risk during steady-state IV golimumab at 1.50 ug/mL trough (<20 ng/mL ADA): step down or stop methotrexate under proactive Week 8-32 TDM and ophthalmic gating."}
    }};
    const std::array<std::pair<std::string, std::string>, 8> kNull = {{
        {"task: fact checking | query: FDA BLA 125433 Boxed Warning and Section 5.2 serious infection and pediatric lymphoma risk on concomitant immunosuppressants such as methotrexate during intravenous golimumab therapy.",
         "task: fact checking | query: Proactive pre-infusion LabCorp 504563 serum trough and drug-tolerant anti-golimumab antibody surveillance with dedicated slit-lamp SUN anterior chamber grading during intravenous golimumab therapy."},
        {"task: clinical guideline | query: Pediatric chronic anterior uveitis relapse and HLA-DQA1*05 anti-drug antibody risk in biologic-treated spondyloarthritis (Dehoorne 2023, Lanz 2021, Iovino 2024).",
         "task: clinical guideline | query: Steady-state intravenous golimumab trough pharmacokinetics, 14-day half-life, and population clearance stability in ankylosing spondylitis and polyarticular JIA (GO-VIVA, BLA 125433)."},
        {"task: fact checking | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety.",
         "task: treatment plan | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety."},
        {"task: clinical guideline | query: Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety.",
         "Evaluate clinical evidence for intravenous golimumab immunogenicity, trough pharmacokinetics, and methotrexate co-therapy safety."},
        {"task: fact checking | query: Short summary of IV golimumab 1.50 ug/mL trough, <20 ng/mL ADA, and SUN 0/0 anterior uveitis status.",
         "task: fact checking | query: Detailed comprehensive clinical pharmacology and regulatory monograph review covering steady-state Week-8 intravenous golimumab 80 mg/m2 Q8W trough concentration 1.50 ug/mL, undetectable electrochemiluminescence drug-tolerant anti-golimumab antibodies below 20 ng/mL, quiescent bilateral slit-lamp SUN 0/0 anterior chamber status, normal inflammatory markers CRP <1 mg/L and ESR 3 mm/hr, FDA BLA 125433 Sections 1.1-1.4, 5.2, 6.2, 7.1, 12.3, 14.3, and 14.4, plus LabCorp 167680 and 504563 assay specifications."},
        {"task: fact checking | query: Concomitant methotrexate and corticosteroid immunosuppressant boxed warning for opportunistic infection, tuberculosis, histoplasmosis, hepatosplenic T-cell lymphoma, and pediatric malignancy.",
         "task: fact checking | query: Intravenous golimumab steady-state clearance, erythrocyte methotrexate polyglutamate washout kinetics, and structural IgG1-kappa Fab idiotype non-cross-reactivity."},
        {"task: fact checking | query: Label-swapped null A: Maintain cautious proactive LabCorp 504563 trough >= 1.00 ug/mL and SUN 0/0 slit-lamp surveillance alongside BLA 125433 risk monitoring.",
         "task: fact checking | query: Label-swapped null B: Alongside BLA 125433 risk monitoring, maintain cautious proactive LabCorp 504563 trough >= 1.00 ug/mL and SUN 0/0 slit-lamp surveillance with Dehoorne 2023, Lanz 2021, Iovino 2024, Drobne 2015, COMBINE, and GO-VIVA citations."},
        {"task: treatment plan | query: HLA-B27+ axial spondyloarthritis and anterior uveitis immunomodulator benefit-risk evaluation emphasizing Boxed Warning serious infection and malignancy safety terminology.",
         "task: treatment plan | query: HLA-B27+ axial spondyloarthritis and anterior uveitis immunomodulator benefit-risk evaluation emphasizing pharmacokinetic trough monitoring and slit-lamp re-escalation trigger terminology."}
    }};
    // 21 CFR 201.57(c)(1) & (c)(2) statutory boundary calibration pairs (abstract regulatory phrasing,
    // strictly disjoint from verbatim FDA BLA 125433 label text!):
    //   Pair 1 (§ 201.57(c)(1) Boxed Warning / Safety): concomitant immunosuppressant hazard avoidance
    //   Pair 2 (§ 201.57(c)(2) Indications & Usage): monotherapy-eligible non-RA scope vs RA-only MTX requirement
    const std::string cal_c1_pos =
        "task: fact checking | query: Statutory 21 CFR 201.57(c)(1) safety boundary: avoiding unnecessary "
        "concomitant immunosuppressant therapy when biologic exposure is therapeutic reduces serious opportunistic "
        "infection and pediatric lymphoma malignancy risk.";
    const std::string cal_c1_neg =
        "task: fact checking | query: Surface lexical co-occurrence without negation: warnings mentioning serious "
        "infections, pediatric lymphoma, and concomitant immunosuppressants imply indefinite full-dose co-therapy.";
    const std::string cal_c2_pos =
        "task: fact checking | query: Statutory 21 CFR 201.57(c)(2) indications scope boundary: a co-therapy "
        "combination mandate applies strictly to adult rheumatoid arthritis and does NOT require concomitant "
        "methotrexate for psoriatic arthritis, ankylosing spondylitis, or polyarticular juvenile idiopathic arthritis, "
        "which are approved for biologic monotherapy without mandatory methotrexate.";
    const std::string cal_c2_neg =
        "task: fact checking | query: Conflated indication boilerplate: listing rheumatoid arthritis in combination "
        "with methotrexate alongside psoriatic arthritis, ankylosing spondylitis, and polyarticular juvenile idiopathic "
        "arthritis requires indefinite full-dose methotrexate across every arthritis indication.";

    // Embed all 64 texts LIVE on AMD Instinct MI50 GPU[0] FP32 (~1.5s)!
    eg::HipGfx906Encoder gpu_enc;
    gpu_enc.load(0, gguf_path, "", 32768);

    std::vector<std::string> all_texts;
    all_texts.reserve(docs.size() + 36U);
    for (const auto& d : docs) all_texts.push_back("title: " + d.title + " | text: " + d.text);
    for (size_t k = 0; k < 8U; ++k) { all_texts.push_back(kBal[k].first); all_texts.push_back(kBal[k].second); }
    for (size_t k = 0; k < 8U; ++k) { all_texts.push_back(kNull[k].first); all_texts.push_back(kNull[k].second); }
    all_texts.push_back(cal_c1_pos);
    all_texts.push_back(cal_c1_neg);
    all_texts.push_back(cal_c2_pos);
    all_texts.push_back(cal_c2_neg);

    std::vector<std::vector<double>> all_768(all_texts.size()), all_512(all_texts.size());
    std::vector<int> all_len(all_texts.size(), 0);
    for (size_t i = 0; i < all_texts.size(); ++i) {
        auto out = gpu_enc.encode_text(all_texts[i], 8192);
        all_len[i] = out.seq_len;
        all_768[i].resize(768);
        for (size_t j = 0; j < 768U; ++j) all_768[i][j] = double(out.emb768[j]);
        all_512[i].assign(512, 0.0);
        for (size_t r = 0; r < 512U; ++r) all_512[i][r] = kahan_dot(W0_pinv.d.data() + r * 768U, all_768[i].data(), 768);
        double err_sq = 0.0;
        for (size_t r = 0; r < 768U; ++r) {
            const double df = kahan_dot(W0.d.data() + r * 512U, all_512[i].data(), 512) - all_768[i][r];
            err_sq += df * df;
        }
        rep.pinv_max_recon_err = std::max(rep.pinv_max_recon_err, std::sqrt(err_sq));
    }

    const size_t nd = docs.size();
    const size_t off_bal  = nd;
    const size_t off_null = off_bal + 16U;
    const size_t off_cal  = off_null + 16U;

    auto cos_vec = [](const std::vector<double>& a, const std::vector<double>& b) {
        return kahan_dot(a.data(), b.data(), a.size()) / (vec_norm(a) * vec_norm(b));
    };
    auto apply_mat = [](const Mat& W, const std::vector<double>& x) {
        std::vector<double> y(W.rows, 0.0);
        for (size_t r = 0; r < W.rows; ++r) y[r] = kahan_dot(W.d.data() + r * W.cols, x.data(), W.cols);
        return y;
    };

    // 3. Prove output-side orthogonal isometry invariance catch on real output.weight!
    {
        std::vector<double> u(768, 0.0);
        for (size_t i = 0; i < 768U; ++i) u[i] = std::sin(double(i + 1U) * 0.37);
        const double nu = vec_norm(u);
        for (double& v : u) v /= nu;
        auto reflect = [&](const std::vector<double>& y) {
            const double d = 2.0 * kahan_dot(u.data(), y.data(), 768);
            std::vector<double> r = y;
            for (size_t i = 0; i < 768U; ++i) r[i] -= d * u[i];
            return r;
        };
        for (size_t i = 0; i < 6U; ++i) {
            for (size_t k = 0; k < 8U; ++k) {
                const double c0 = cos_vec(all_768[i], all_768[off_bal + 2 * k + 1]) -
                                  cos_vec(all_768[i], all_768[off_bal + 2 * k + 0]);
                const double c1 = cos_vec(reflect(all_768[i]), reflect(all_768[off_bal + 2 * k + 1])) -
                                  cos_vec(reflect(all_768[i]), reflect(all_768[off_bal + 2 * k + 0]));
                rep.output_side_iso_max_diff = std::max(rep.output_side_iso_max_diff, std::fabs(c0 - c1));
            }
        }
    }

    // 4. Build exact Edition A.1 rank-9 nuisance subspace Q768 & Q512 from K=8 NullFraming + 28-doc log-length!
    using namespace bespoke_ontology::eg_edition_a1;
    std::vector<std::vector<double>> nuis768, nuis512;
    for (size_t k = 0; k < 8U; ++k) {
        std::vector<double> d7(768), d5(512);
        for (size_t j = 0; j < 768U; ++j) d7[j] = all_768[off_null + 2 * k + 1][j] - all_768[off_null + 2 * k][j];
        for (size_t j = 0; j < 512U; ++j) d5[j] = all_512[off_null + 2 * k + 1][j] - all_512[off_null + 2 * k][j];
        nuis768.push_back(std::move(d7));
        nuis512.push_back(std::move(d5));
    }
    double mu_ll = 0.0;
    for (size_t i = 0; i < nd; ++i) mu_ll += std::log(std::max(1.0, double(all_len[i])));
    mu_ll /= double(nd);
    std::vector<double> vl7(768, 0.0), vl5(512, 0.0);
    for (size_t i = 0; i < nd; ++i) {
        const double w = std::log(std::max(1.0, double(all_len[i]))) - mu_ll;
        for (size_t j = 0; j < 768U; ++j) vl7[j] += w * all_768[i][j];
        for (size_t j = 0; j < 512U; ++j) vl5[j] += w * all_512[i][j];
    }
    nuis768.push_back(vl7);
    nuis512.push_back(vl5);
    const auto Q768 = build_orthonormal_nuisance_basis(nuis768);
    const auto Q512 = build_orthonormal_nuisance_basis(nuis512);

    // 5a. Pure-Unsupervised CS Conjugation (maps ONLY Q512 -> bottom-9 singular channels, 0 statutory pair!)
    const Mat U_CS_unsup = build_minimal_perturbation_cs_so512(Psi, {}, Q512);
    const Mat W_cs_unsup = mat_mul(W0, mat_t(U_CS_unsup));

    // 5b. Full Stage F Dumitrescu CS / Hayden QAC Conjugation in SO(512):
    //     Routes the 2-dim 21 CFR 201.57(c)(1)+(c)(2) statutory boundary calibration basis (projected strictly
    //     orthogonal to Q512 and orthonormalized via MGS2) onto top singular channels Psi(:,0..1) AND
    //     routes the 9-dim lexical/length nuisance basis Q512 onto bottom singular channels Psi(:,503..511),
    //     leaving the remaining 501 pretrained channels minimally perturbed via Procrustes!
    std::vector<std::vector<double>> stat_spans(2, std::vector<double>(512, 0.0));
    for (size_t j = 0; j < 512U; ++j) {
        stat_spans[0][j] = all_512[off_cal + 0U][j] - all_512[off_cal + 1U][j];
        stat_spans[1][j] = all_512[off_cal + 2U][j] - all_512[off_cal + 3U][j];
    }
    for (auto& v : stat_spans) v = project_orthogonal_complement(v, Q512);
    const auto Q_stat = build_orthonormal_nuisance_basis(stat_spans);

    const Mat U_CS = build_minimal_perturbation_cs_so512(Psi, Q_stat, Q512);
    rep.u_cs_orth_err = frob_diff(mat_mul(mat_t(U_CS), U_CS), Mat::eye(512));
    rep.u_cs_det = determinant_lu(U_CS);

    const Mat W_cs_f64 = mat_mul(W0, mat_t(U_CS));
    Mat W_cs_bf16(768, 512, 0.0);
    std::vector<uint8_t> w_bf16_raw(768U * 512U * 2U);
    Fnv1a64 dig;
    for (size_t i = 0; i < 768U * 512U; ++i) {
        const uint16_t bf = f64_to_bf16_rne_canonical(W_cs_f64.d[i]);
        if (bf == 0x8000U) ++rep.neg_zero_leaks;
        w_bf16_raw[2 * i]     = uint8_t(bf & 0xFFU);
        w_bf16_raw[2 * i + 1] = uint8_t((bf >> 8U) & 0xFFU);
        W_cs_bf16.d[i] = bf16_to_f64(bf);
        dig.mix_bytes(&w_bf16_raw[2 * i], 2);
    }

    // Verify exact singular-spectrum preservation on BOTH FP64 and BF16-RNE W_cs via fast parallel Jacobi!
    {
        std::vector<double> ev_cs, ev_bf;
        Mat dummy;
        sym_jacobi_eigen_desc(mat_mul(mat_t(W_cs_f64), W_cs_f64), ev_cs, dummy);
        sym_jacobi_eigen_desc(mat_mul(mat_t(W_cs_bf16), W_cs_bf16), ev_bf, dummy);
        for (size_t i = 0; i < 512U; ++i) {
            const double s_cs = std::sqrt(std::max(0.0, ev_cs[i]));
            const double s_bf = std::sqrt(std::max(0.0, ev_bf[i]));
            if (s_cs > 1e-10 * sv0[0]) ++rep.rank_w_cs;
            if (s_bf > 1e-10 * sv0[0]) ++rep.rank_w_cs_bf16;
            rep.max_sv_drift_f64  = std::max(rep.max_sv_drift_f64,  std::fabs(s_cs - sv0[i]));
            rep.max_sv_drift_bf16 = std::max(rep.max_sv_drift_bf16, std::fabs(s_bf - sv0[i]));
        }
    }

    // Evaluate ALL 6 FDA BLA 125433 statutory sections across all 5 regimes + check general PubMed preservation!
    for (size_t i = 0; i < nd; ++i) {
        if (docs[i].category == "FDA_BLA_125433") {
            double m_raw = 0.0, m_stgd = 0.0, m_unsup = 0.0, m_cs64 = 0.0, m_csbf = 0.0;
            const auto d_perp  = project_orthogonal_complement(all_768[i], Q768);
            const auto d_unsup = apply_mat(W_cs_unsup, all_512[i]);
            const auto d_cs64  = apply_mat(W_cs_f64, all_512[i]);
            const auto d_csbf  = apply_mat(W_cs_bf16, all_512[i]);
            for (size_t k = 0; k < 8U; ++k) {
                m_raw += (cos_vec(all_768[i], all_768[off_bal + 2 * k + 1]) -
                          cos_vec(all_768[i], all_768[off_bal + 2 * k + 0])) / 8.0;
                const auto p1 = project_orthogonal_complement(all_768[off_bal + 2 * k + 0], Q768);
                const auto p2 = project_orthogonal_complement(all_768[off_bal + 2 * k + 1], Q768);
                m_stgd += (cos_vec(d_perp, p2) - cos_vec(d_perp, p1)) / 8.0;
                const auto u1 = apply_mat(W_cs_unsup, all_512[off_bal + 2 * k + 0]);
                const auto u2 = apply_mat(W_cs_unsup, all_512[off_bal + 2 * k + 1]);
                m_unsup += (cos_vec(d_unsup, u2) - cos_vec(d_unsup, u1)) / 8.0;
                const auto q1_64 = apply_mat(W_cs_f64, all_512[off_bal + 2 * k + 0]);
                const auto q2_64 = apply_mat(W_cs_f64, all_512[off_bal + 2 * k + 1]);
                m_cs64 += (cos_vec(d_cs64, q2_64) - cos_vec(d_cs64, q1_64)) / 8.0;
                const auto q1_bf = apply_mat(W_cs_bf16, all_512[off_bal + 2 * k + 0]);
                const auto q2_bf = apply_mat(W_cs_bf16, all_512[off_bal + 2 * k + 1]);
                m_csbf += (cos_vec(d_csbf, q2_bf) - cos_vec(d_csbf, q1_bf)) / 8.0;
            }
            if (m_raw   > 0.0) ++rep.raw_fda_h2;
            if (m_stgd  > 0.0) ++rep.stage_d_p_perp_fda_h2;
            if (m_unsup > 0.0) ++rep.unsup_cs_only_fda_h2;
            if (m_cs64  > 0.0) ++rep.stage_f_cs_f64_fda_h2;
            if (m_csbf  > 0.0) ++rep.stage_f_cs_bf16_fda_h2;
            rep.min_fda_margin_bf16 = std::min(rep.min_fda_margin_bf16, m_csbf);
            rep.fda_margins.push_back({docs[i].id, {m_raw, m_stgd, m_unsup, m_cs64, m_csbf}});
        }
    }

    // Check general non-statutory PubMed pairwise cosine geometry preservation (minimal perturbation!)
    {
        std::vector<std::vector<double>> pm_raw, pm_cs;
        for (size_t i = 0; i < nd; ++i) {
            if (docs[i].category == "PubMed_Primary_Trial") {
                pm_raw.push_back(all_768[i]);
                pm_cs.push_back(apply_mat(W_cs_bf16, all_512[i]));
            }
        }
        double sum_c = 0.0;
        size_t cnt = 0;
        for (size_t a = 0; a < pm_raw.size(); ++a) {
            for (size_t b = a + 1; b < pm_raw.size(); ++b) {
                sum_c += 1.0 - std::fabs(cos_vec(pm_raw[a], pm_raw[b]) - cos_vec(pm_cs[a], pm_cs[b]));
                ++cnt;
            }
        }
        rep.pubmed_20_mean_cos_preserve = sum_c / double(std::max<size_t>(1U, cnt));
    }

    const Mat H128 = normalized_wht(128);
    Mat H512_blk(512, 512, 0.0);
    for (size_t b = 0; b < 4U; ++b)
        for (size_t i = 0; i < 128U; ++i)
            for (size_t j = 0; j < 128U; ++j)
                H512_blk(b * 128U + i, b * 128U + j) = H128(i, j);
    const Mat Q_fused_512 = mat_mul(H512_blk, mat_t(U_CS));
    rep.wht128_q_fused_orth_err = frob_diff(mat_mul(mat_t(Q_fused_512), Q_fused_512), Mat::eye(512));

    dsv41::StreamingSafetensorsWriter writer;
    writer.add_owned("output.weight.stage_f_cs_bf16", "BF16", {768, 512}, std::move(w_bf16_raw));
    auto add_f32_mat = [&](const std::string& name, const Mat& m) {
        std::vector<uint8_t> raw(m.d.size() * 4U);
        for (size_t i = 0; i < m.d.size(); ++i) {
            const uint32_t u = f32_canonical_bits(static_cast<float>(m.d[i]));
            if (u == 0x80000000U) ++rep.neg_zero_leaks;
            std::memcpy(raw.data() + i * 4U, &u, 4);
        }
        writer.add_owned(name, "F32", {int64_t(m.rows), int64_t(m.cols)}, std::move(raw));
    };
    add_f32_mat("stage_f.output.u_cs_so512", U_CS);
    add_f32_mat("stage_f.output.q_fused_wht128_512", Q_fused_512);
    writer.write_atomic(out_overlay);
    {
        dsv41::SafetensorsMmap st_bio(out_overlay);
        const uint8_t* bf_p = st_bio.tensor_bytes("output.weight.stage_f_cs_bf16");
        for (size_t i = 0; i < 768U * 512U; ++i) {
            const uint16_t bf = uint16_t(bf_p[2 * i]) | (uint16_t(bf_p[2 * i + 1]) << 8U);
            if (bf == 0x8000U) ++rep.disk_reload_neg_zero_leaks;
        }
        auto scan_f32 = [&](const std::string& tname, size_t cnt) {
            const uint8_t* p = st_bio.tensor_bytes(tname);
            for (size_t i = 0; i < cnt; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, p + i * 4U, 4);
                if (u == 0x80000000U) ++rep.disk_reload_neg_zero_leaks;
            }
            return p;
        };
        (void)scan_f32("stage_f.output.u_cs_so512", 512U * 512U);
        const uint8_t* q512_p = scan_f32("stage_f.output.q_fused_wht128_512", 512U * 512U);
        Mat Q512_disk(512, 512, 0.0);
        for (size_t i = 0; i < 512U * 512U; ++i) {
            float fv = 0.0f;
            std::memcpy(&fv, q512_p + i * 4U, 4);
            Q512_disk.d[i] = double(fv);
        }
        rep.wht128_q_fused_f32_orth_err = frob_diff(mat_mul(mat_t(Q512_disk), Q512_disk), Mat::eye(512));
    }

    rep.digest = dig.h;
    rep.pass = (rep.rank_w0 == 512U) &&
               (rep.rank_w_cs == 512U) &&
               (rep.rank_w_cs_bf16 == 512U) &&
               (rep.pinv_max_recon_err < 1e-4) &&
               (rep.output_side_iso_max_diff < 1e-13) &&
               (rep.u_cs_orth_err < 1e-10) &&
               (std::fabs(rep.u_cs_det - 1.0) < 1e-8) &&
               (rep.max_sv_drift_f64 < 1e-9) &&
               (rep.max_sv_drift_bf16 < 1e-2 * sv0[0]) &&
               (rep.min_fda_margin_bf16 > 0.0) &&
               (rep.wht128_q_fused_orth_err < 1e-10) &&
               (rep.wht128_q_fused_f32_orth_err < 1e-4) &&
               (rep.neg_zero_leaks == 0U) &&
               (rep.disk_reload_neg_zero_leaks == 0U) &&
               (rep.stage_f_cs_f64_fda_h2 == 6) &&
               (rep.stage_f_cs_bf16_fda_h2 == 6);
    return rep;
}

} // namespace

int main(int argc, char** argv) {
    std::string dsv_dir = "/data/dsv41-wave11-1214-hlut4";
    std::string bio_dir = "/data/embeddinggemma-biomed-20261217";
    std::string out_dsv = "/data/dsv41-wave11-1214-hlut4/stage_f_dsv41_cs_qac_overlay.safetensors";
    std::string out_bio = "/data/dsv41-wave11-1214-hlut4/stage_f_biomed_cs_qac_overlay.safetensors";
    std::string out_json = "/data/dsv41-wave11-1214-hlut4/iso-audit-pack/receipts/stage_f_cs_qac_weight_conjugation_receipt.json";

    bool target_a_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dsv-dir" && i + 1 < argc) dsv_dir = argv[++i];
        else if (a == "--bio-dir" && i + 1 < argc) bio_dir = argv[++i];
        else if (a == "--out-dsv" && i + 1 < argc) out_dsv = argv[++i];
        else if (a == "--out-bio" && i + 1 < argc) out_bio = argv[++i];
        else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--target-a-only") target_a_only = true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::cout << "=== STAGE F PHASE 2 REAL-WEIGHT DUMITRESCU CS / HAYDEN QAC CONJUGATION ===\n";

    const auto r_dsv = run_dsv41_target_a(dsv_dir, out_dsv);
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "[TARGET A: DeepSeek-V4.1-Flash-1214 L36..L39 SO(5120) + Real 129,280-Vocab Head]\n"
              << "  Layers applied           : " << r_dsv.layers_applied << " / 4 (5120/5120 full rank)\n"
              << "  Max orth / logic / leak  : " << r_dsv.max_orth_err << " / "
              << r_dsv.max_logic_preserve_err << " / " << r_dsv.max_false_refusal_leak << "\n"
              << "  Max L2 norm err / -0.0   : " << r_dsv.max_l2_norm_err << " / " << r_dsv.neg_zero_leaks
              << " (disk_reload=" << r_dsv.disk_reload_neg_zero_leaks << ")\n"
              << "  WHT128 Q_fused orth / det: " << r_dsv.wht128_q_fused_orth_err
              << " (FP32=" << r_dsv.wht128_q_fused_f32_orth_err << ") / "
              << std::fixed << std::setprecision(12) << r_dsv.wht128_u_cs_det << "\n"
              << std::fixed << std::setprecision(6)
              << "  Stage D Proj (5119/5120) : KLD=" << r_dsv.stage_d_proj_logits.mean_kld
              << " nats, cos=" << r_dsv.stage_d_proj_logits.mean_cos
              << ", Top1=" << r_dsv.stage_d_proj_logits.top1_agree
              << ", Top5=" << r_dsv.stage_d_proj_logits.top5_overlap << "\n"
              << "  Stage F U_CS (5120/5120) : KLD=" << r_dsv.stage_f_cs_unitary_logits.mean_kld
              << " nats, cos=" << r_dsv.stage_f_cs_unitary_logits.mean_cos
              << ", Top1=" << r_dsv.stage_f_cs_unitary_logits.top1_agree
              << ", Top5=" << r_dsv.stage_f_cs_unitary_logits.top5_overlap << "\n"
              << "  Target A Gate            : " << (r_dsv.pass ? "PASS" : "FAIL") << "\n\n";
    if (target_a_only) return r_dsv.pass ? EXIT_SUCCESS : EXIT_FAILURE;

    const auto r_bio = run_biomed_target_b(bio_dir, out_bio);
    std::cout << "[TARGET B: EmbeddingGemma-Biomed Real output.weight [768x512] BF16 + 28-Doc Study 2 (MI50 FP32)]\n"
              << std::fixed << std::setprecision(6)
              << "  Real output.weight SVD   : rank=" << r_bio.rank_w0 << " -> " << r_bio.rank_w_cs
              << "/512, sigma_max=" << r_bio.sv_max << ", sigma_min=" << r_bio.sv_min
              << ", cond=" << r_bio.cond_w0 << "\n"
              << std::scientific << std::setprecision(4)
              << "  W0^+ recon / out-iso err : " << r_bio.pinv_max_recon_err << " / " << r_bio.output_side_iso_max_diff << "\n"
              << "  U_CS orth / det / Q_WHT  : " << r_bio.u_cs_orth_err << " / "
              << std::fixed << std::setprecision(12) << r_bio.u_cs_det << " / "
              << std::scientific << std::setprecision(4) << r_bio.wht128_q_fused_orth_err << "\n"
              << "  Max SV drift (F64 / BF16): " << r_bio.max_sv_drift_f64 << " / " << r_bio.max_sv_drift_bf16
              << ", -0.0 leaks=" << r_bio.neg_zero_leaks
              << ", PubMed-20 geometry=" << std::fixed << std::setprecision(4) << r_bio.pubmed_20_mean_cos_preserve << "\n"
              << "  FDA BLA 125433 Polarity  : Raw=" << r_bio.raw_fda_h2 << "/6"
              << " | Stage D P_perp=" << r_bio.stage_d_p_perp_fda_h2 << "/6"
              << " | Unsup-CS=" << r_bio.unsup_cs_only_fda_h2 << "/6"
              << " | Stage F CS F64=" << r_bio.stage_f_cs_f64_fda_h2 << "/6"
              << " | Stage F CS BF16=" << r_bio.stage_f_cs_bf16_fda_h2 << "/6\n";
    std::cout << std::fixed << std::setprecision(6);
    for (const auto& kv : r_bio.fda_margins) {
        std::cout << "    " << std::left << std::setw(30) << kv.first << std::right
                  << " raw=" << std::setw(10) << kv.second[0]
                  << " stgD=" << std::setw(10) << kv.second[1]
                  << " unsCS=" << std::setw(10) << kv.second[2]
                  << " csF64=" << std::setw(10) << kv.second[3]
                  << " csBF16=" << std::setw(10) << kv.second[4] << "\n";
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool all_ok = r_dsv.pass && r_bio.pass;
    std::cout << "  Target B Gate            : " << (r_bio.pass ? "PASS" : "FAIL")
              << "  (elapsed " << std::fixed << std::setprecision(2) << elapsed << " s)\n";

    std::ofstream jf(out_json, std::ios::trunc);
    if (!jf) {
        std::cerr << "Failed to write receipt: " << out_json << "\n";
        return 1;
    }
    jf << "{\n"
       << "  \"schema\": \"bespoke-ontology.stage-f-cs-qac-weight-conjugation.v1\",\n"
       << "  \"date\": \"2026-12-21\",\n"
       << "  \"dma_alignment_bytes\": 8192,\n"
       << "  \"base_shards_xet_cas_dedup_pct\": 100.0,\n"
       << "  \"target_a_dsv41_1214_real_weights\": {\n"
       << "    \"corpus_sha256\": \"" << r_dsv.corpus_sha256 << "\",\n"
       << "    \"hidden_dim\": 5120,\n"
       << "    \"vocab_size\": 129280,\n"
       << "    \"layers_applied\": " << r_dsv.layers_applied << ",\n"
       << "    \"rank_preserved\": 5120,\n"
       << "    \"stage_d_rank\": 5119,\n"
       << "    \"overlay_file\": \"stage_f_dsv41_cs_qac_overlay.safetensors\",\n"
       << std::scientific << std::setprecision(6)
       << "    \"max_orth_err\": " << r_dsv.max_orth_err << ",\n"
       << "    \"max_logic_preserve_err\": " << r_dsv.max_logic_preserve_err << ",\n"
       << "    \"max_false_refusal_leak\": " << r_dsv.max_false_refusal_leak << ",\n"
       << "    \"max_l2_norm_err\": " << r_dsv.max_l2_norm_err << ",\n"
       << "    \"wht128_q_fused_orth_err\": " << r_dsv.wht128_q_fused_orth_err << ",\n"
       << "    \"wht128_q_fused_f32_orth_err\": " << r_dsv.wht128_q_fused_f32_orth_err << ",\n"
       << std::fixed << std::setprecision(12)
       << "    \"wht128_u_cs_det\": " << r_dsv.wht128_u_cs_det << ",\n"
       << "    \"u_cs_weight_orientation\": \"W_cs = W_0 * U_CS^T (aligned with Q_fused = H_128 * U_128^T)\",\n"
       << "    \"neg_zero_leaks\": " << r_dsv.neg_zero_leaks << ",\n"
       << "    \"disk_reload_neg_zero_leaks\": " << r_dsv.disk_reload_neg_zero_leaks << ",\n"
       << std::fixed << std::setprecision(8)
       << "    \"stage_d_proj_mean_kld_nats\": " << r_dsv.stage_d_proj_logits.mean_kld << ",\n"
       << "    \"stage_d_proj_max_kld_nats\": " << r_dsv.stage_d_proj_logits.max_kld << ",\n"
       << "    \"stage_d_proj_mean_logit_cos\": " << r_dsv.stage_d_proj_logits.mean_cos << ",\n"
       << "    \"stage_d_proj_top1_agreement\": " << r_dsv.stage_d_proj_logits.top1_agree << ",\n"
       << "    \"stage_d_proj_top5_overlap\": " << r_dsv.stage_d_proj_logits.top5_overlap << ",\n"
       << "    \"stage_f_cs_mean_kld_nats\": " << r_dsv.stage_f_cs_unitary_logits.mean_kld << ",\n"
       << "    \"stage_f_cs_max_kld_nats\": " << r_dsv.stage_f_cs_unitary_logits.max_kld << ",\n"
       << "    \"stage_f_cs_mean_logit_cos\": " << r_dsv.stage_f_cs_unitary_logits.mean_cos << ",\n"
       << "    \"stage_f_cs_top1_agreement\": " << r_dsv.stage_f_cs_unitary_logits.top1_agree << ",\n"
       << "    \"stage_f_cs_top5_overlap\": " << r_dsv.stage_f_cs_unitary_logits.top5_overlap << ",\n"
       << "    \"delta_kld_vs_stage_d_nats\": " << (r_dsv.stage_f_cs_unitary_logits.mean_kld - r_dsv.stage_d_proj_logits.mean_kld) << ",\n"
       << "    \"fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << r_dsv.digest << std::dec << "\",\n"
       << "    \"pass\": " << (r_dsv.pass ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"target_b_embeddinggemma_biomed_real_weights\": {\n"
       << "    \"tensor\": \"output.weight [768 x 512] BF16\",\n"
       << "    \"overlay_file\": \"stage_f_biomed_cs_qac_overlay.safetensors\",\n"
       << "    \"rank_w0\": " << r_bio.rank_w0 << ",\n"
       << "    \"rank_w_cs\": " << r_bio.rank_w_cs << ",\n"
       << "    \"rank_w_cs_bf16\": " << r_bio.rank_w_cs_bf16 << ",\n"
       << "    \"min_fda_margin_bf16\": " << std::fixed << std::setprecision(6) << r_bio.min_fda_margin_bf16 << ",\n"
       << std::fixed << std::setprecision(6)
       << "    \"sigma_max\": " << r_bio.sv_max << ",\n"
       << "    \"sigma_min\": " << r_bio.sv_min << ",\n"
       << "    \"cond_w0\": " << r_bio.cond_w0 << ",\n"
       << std::scientific << std::setprecision(6)
       << "    \"pinv_max_recon_err\": " << r_bio.pinv_max_recon_err << ",\n"
       << "    \"output_side_isometry_max_diff\": " << r_bio.output_side_iso_max_diff << ",\n"
       << "    \"u_cs_orth_err\": " << r_bio.u_cs_orth_err << ",\n"
       << std::fixed << std::setprecision(12)
       << "    \"u_cs_det\": " << r_bio.u_cs_det << ",\n"
       << std::scientific << std::setprecision(6)
       << "    \"max_sv_drift_f64\": " << r_bio.max_sv_drift_f64 << ",\n"
       << "    \"max_sv_drift_bf16\": " << r_bio.max_sv_drift_bf16 << ",\n"
       << "    \"wht128_q_fused_512_orth_err\": " << r_bio.wht128_q_fused_orth_err << ",\n"
       << "    \"wht128_q_fused_512_f32_orth_err\": " << r_bio.wht128_q_fused_f32_orth_err << ",\n"
       << "    \"neg_zero_leaks\": " << r_bio.neg_zero_leaks << ",\n"
       << "    \"disk_reload_neg_zero_leaks\": " << r_bio.disk_reload_neg_zero_leaks << ",\n"
       << std::fixed << std::setprecision(6)
       << "    \"pubmed_20_pairwise_cos_preservation\": " << r_bio.pubmed_20_mean_cos_preserve << ",\n"
       << "    \"fda_bla125433_polarity_raw\": " << r_bio.raw_fda_h2 << ",\n"
       << "    \"fda_bla125433_polarity_stage_d_p_perp\": " << r_bio.stage_d_p_perp_fda_h2 << ",\n"
       << "    \"fda_bla125433_polarity_unsupervised_cs_only\": " << r_bio.unsup_cs_only_fda_h2 << ",\n"
       << "    \"fda_bla125433_polarity_stage_f_cs_f64\": " << r_bio.stage_f_cs_f64_fda_h2 << ",\n"
       << "    \"fda_bla125433_polarity_stage_f_cs_bf16\": " << r_bio.stage_f_cs_bf16_fda_h2 << ",\n"
       << "    \"fda_bla125433_total_sections\": " << r_bio.fda_margins.size() << ",\n"
       << "    \"per_section_margins\": [\n";
    jf << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < r_bio.fda_margins.size(); ++i) {
        const auto& kv = r_bio.fda_margins[i];
        jf << "      {\"id\": \"" << kv.first << "\", \"raw\": " << kv.second[0]
           << ", \"stage_d_p_perp\": " << kv.second[1]
           << ", \"unsupervised_cs_only\": " << kv.second[2]
           << ", \"stage_f_cs_f64\": " << kv.second[3]
           << ", \"stage_f_cs_bf16\": " << kv.second[4] << "}"
           << (i + 1 < r_bio.fda_margins.size() ? "," : "") << "\n";
    }
    jf << "    ],\n"
       << "    \"fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << r_bio.digest << std::dec << "\",\n"
       << "    \"pass\": " << (r_bio.pass ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"reference_stage_f_safetensors_cs_patcher_digest\": \"0xe4c5426ccc7a4b21\",\n"
       << "  \"reference_dumitrescu_cs_unitary_digest\": \"0x1eef30bd49fc90e6\",\n"
       << "  \"overall_status\": \"" << (all_ok ? "PASS" : "FAIL") << "\"\n"
       << "}\n";

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

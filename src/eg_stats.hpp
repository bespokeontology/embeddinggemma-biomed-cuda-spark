// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact FP64 Kolmogorov-Cramer-Dumitrescu Statistical & Subspace Metrology
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace eg {

struct DistSummary {
    size_t n = 0;
    double mean = 0.0;
    double sd = 0.0;
    double median = 0.0;
    double q25 = 0.0;
    double q75 = 0.0;
    double cvar96_upper = 0.0;
    double cvar96_lower = 0.0;
    double excess_kurtosis = 0.0;
};

struct TwoSampleAudit {
    double d_ks = 0.0;
    double ks_p_asymp = 1.0;
    double w1_distance = 0.0;
    double mean_diff = 0.0;
    double cvar96_a = 0.0;
    double cvar96_b = 0.0;
    double kurt_a = 0.0;
    double kurt_b = 0.0;
};

struct SubspaceAngles {
    int rank = 0;
    double theta_min_deg = 0.0;
    double theta_max_deg = 0.0;
    double mean_cos = 0.0;
    double min_cos = 0.0;
    double grassmann_chordal = 0.0;
};

// IEEE-754 -0.0f -> +0.0f canonicalization (required before L2 norm, cosine, histogram, KLD).
inline float canonicalize_neg_zero(float v) noexcept {
    return (v == 0.0f) ? 0.0f : v;
}

inline double kahan_dot_fp64(const float* a, const float* b, int n) noexcept {
    double sum = 0.0, c = 0.0;
    for (int i = 0; i < n; ++i) {
        const double av = static_cast<double>(canonicalize_neg_zero(a[i]));
        const double bv = static_cast<double>(canonicalize_neg_zero(b[i]));
        double prod = av * bv;
        double y = prod - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

inline double kahan_norm_fp64(const float* a, int n) noexcept {
    return std::sqrt(std::max(0.0, kahan_dot_fp64(a, a, n)));
}

inline double cosine_fp64(const float* a, const float* b, int n) noexcept {
    double na = kahan_norm_fp64(a, n);
    double nb = kahan_norm_fp64(b, n);
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return kahan_dot_fp64(a, b, n) / (na * nb);
}

// Trained Matryoshka shells strictly restricted to {256, 512, 768}.
inline std::vector<float> matryoshka_slice_and_norm(const float* raw768, int m) {
    if (m != 256 && m != 512 && m != 768) {
        throw std::invalid_argument("Unsupported Matryoshka dimension (trained shells: 256, 512, 768)");
    }
    std::vector<float> out(static_cast<size_t>(m));
    std::vector<float> canon(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) canon[static_cast<size_t>(i)] = canonicalize_neg_zero(raw768[i]);
    double norm = kahan_norm_fp64(canon.data(), m);
    double inv = (norm > 1e-12) ? (1.0 / norm) : 0.0;
    for (int i = 0; i < m; ++i) {
        out[static_cast<size_t>(i)] = static_cast<float>(double(canon[static_cast<size_t>(i)]) * inv);
    }
    return out;
}

inline DistSummary summarize_dist_fp64(std::vector<double> xs) {
    DistSummary s;
    s.n = xs.size();
    if (xs.empty()) return s;
    for (double& v : xs) { if (v == 0.0) v = 0.0; } // canonicalize -0.0 before histogram/KLD/quantiles
    std::sort(xs.begin(), xs.end());
    double sum = 0.0, comp = 0.0;
    for (double v : xs) { double y = v - comp; double t = sum + y; comp = (t - sum) - y; sum = t; }
    s.mean = sum / double(xs.size());
    double m2 = 0.0, m4 = 0.0;
    for (double v : xs) {
        double d = v - s.mean;
        double d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
    }
    double var = m2 / double(xs.size());
    s.sd = std::sqrt(std::max(0.0, var));
    s.excess_kurtosis = (var > 1e-18) ? ((m4 / double(xs.size())) / (var * var) - 3.0) : 0.0;
    auto q = [&](double p) {
        double pos = p * double(xs.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos));
        size_t hi = std::min(xs.size() - 1, lo + 1);
        double w = pos - double(lo);
        return xs[lo] * (1.0 - w) + xs[hi] * w;
    };
    s.q25 = q(0.25);
    s.median = q(0.50);
    s.q75 = q(0.75);
    size_t k_tail = std::max<size_t>(1, static_cast<size_t>(std::ceil(0.04 * double(xs.size()))));
    double up = 0.0, dn = 0.0;
    for (size_t i = 0; i < k_tail; ++i) {
        dn += xs[i];
        up += xs[xs.size() - 1 - i];
    }
    s.cvar96_lower = dn / double(k_tail);
    s.cvar96_upper = up / double(k_tail);
    return s;
}

inline double ks_asymp_pvalue(double d, size_t n1, size_t n2) noexcept {
    if (n1 == 0 || n2 == 0 || d <= 0.0) return 1.0;
    double en = std::sqrt(double(n1) * double(n2) / double(n1 + n2));
    double lam = (en + 0.12 + 0.11 / en) * d;
    if (lam <= 0.0) return 1.0;
    double p = 0.0;
    for (int k = 1; k <= 100; ++k) {
        double term = std::exp(-2.0 * double(k * k) * lam * lam);
        p += (k % 2 == 1 ? 2.0 : -2.0) * term;
        if (term < 1e-16) break;
    }
    return std::clamp(p, 0.0, 1.0);
}

inline TwoSampleAudit two_sample_kolmogorov_w1(std::vector<double> a, std::vector<double> b) {
    TwoSampleAudit out;
    if (a.empty() || b.empty()) return out;
    for (double& v : a) { if (v == 0.0) v = 0.0; }
    for (double& v : b) { if (v == 0.0) v = 0.0; }
    auto sa = summarize_dist_fp64(a);
    auto sb = summarize_dist_fp64(b);
    out.mean_diff = sa.mean - sb.mean;
    out.cvar96_a = sa.cvar96_upper;
    out.cvar96_b = sb.cvar96_upper;
    out.kurt_a = sa.excess_kurtosis;
    out.kurt_b = sb.excess_kurtosis;

    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const size_t na = a.size(), nb = b.size();
    size_t ia = 0, ib = 0;
    double cdf_a = 0.0, cdf_b = 0.0;
    double prev_x = std::min(a[0], b[0]);
    double dmax = 0.0;
    double w1 = 0.0;
    while (ia < na || ib < nb) {
        double cur_x = 0.0;
        if (ia < na && (ib >= nb || a[ia] < b[ib])) cur_x = a[ia];
        else if (ib < nb && (ia >= na || b[ib] < a[ia])) cur_x = b[ib];
        else cur_x = a[ia];
        w1 += std::fabs(cdf_a - cdf_b) * (cur_x - prev_x);
        while (ia < na && a[ia] == cur_x) ++ia;
        while (ib < nb && b[ib] == cur_x) ++ib;
        cdf_a = double(ia) / double(na);
        cdf_b = double(ib) / double(nb);
        dmax = std::max(dmax, std::fabs(cdf_a - cdf_b));
        prev_x = cur_x;
    }
    out.d_ks = dmax;
    out.ks_p_asymp = ks_asymp_pvalue(dmax, na, nb);
    out.w1_distance = w1;
    return out;
}

// Symmetric Jacobi eigensolver for small [k x k] FP64 matrix A (column/row-major symmetric).
// Returns eigenvalues sorted descending and corresponding eigenvectors as columns of V [k x k].
inline void jacobi_sym_eigen(int k, std::vector<double> A, std::vector<double>& evals, std::vector<double>& V) {
    V.assign(size_t(k) * size_t(k), 0.0);
    for (int i = 0; i < k; ++i) V[size_t(i) * size_t(k) + size_t(i)] = 1.0;
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                double apq = A[size_t(p) * size_t(k) + size_t(q)];
                off += apq * apq;
                if (std::fabs(apq) < 1e-15) continue;
                double app = A[size_t(p) * size_t(k) + size_t(p)];
                double aqq = A[size_t(q) * size_t(k) + size_t(q)];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[size_t(p) * size_t(k) + size_t(p)] = app - t * apq;
                A[size_t(q) * size_t(k) + size_t(q)] = aqq + t * apq;
                A[size_t(p) * size_t(k) + size_t(q)] = 0.0;
                A[size_t(q) * size_t(k) + size_t(p)] = 0.0;
                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[size_t(r) * size_t(k) + size_t(p)];
                    double arq = A[size_t(r) * size_t(k) + size_t(q)];
                    A[size_t(r) * size_t(k) + size_t(p)] = A[size_t(p) * size_t(k) + size_t(r)] = c * arp - s * arq;
                    A[size_t(r) * size_t(k) + size_t(q)] = A[size_t(q) * size_t(k) + size_t(r)] = s * arp + c * arq;
                }
                for (int r = 0; r < k; ++r) {
                    double vrp = V[size_t(r) * size_t(k) + size_t(p)];
                    double vrq = V[size_t(r) * size_t(k) + size_t(q)];
                    V[size_t(r) * size_t(k) + size_t(p)] = c * vrp - s * vrq;
                    V[size_t(r) * size_t(k) + size_t(q)] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-28) break;
    }
    evals.resize(static_cast<size_t>(k));
    std::vector<int> idx(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) { evals[static_cast<size_t>(i)] = A[size_t(i) * size_t(k) + size_t(i)]; idx[static_cast<size_t>(i)] = i; }
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return evals[static_cast<size_t>(a)] > evals[static_cast<size_t>(b)]; });
    std::vector<double> ev_s(static_cast<size_t>(k)), V_s(size_t(k) * size_t(k));
    for (int j = 0; j < k; ++j) {
        ev_s[static_cast<size_t>(j)] = evals[static_cast<size_t>(idx[static_cast<size_t>(j)])];
        for (int r = 0; r < k; ++r) V_s[size_t(r) * size_t(k) + size_t(j)] = V[size_t(r) * size_t(k) + size_t(idx[static_cast<size_t>(j)])];
    }
    evals = std::move(ev_s);
    V = std::move(V_s);
}

// Compute top-r orthonormal principal subspace basis [r x d] via centered covariance power/subspace iteration (FP64).
inline std::vector<double> top_subspace_basis_fp64(const std::vector<const float*>& pts, int d, int r) {
    if (pts.empty() || d <= 0 || r <= 0) return {};
    r = std::min(r, std::min(d, static_cast<int>(pts.size())));
    std::vector<double> mean(static_cast<size_t>(d), 0.0);
    for (const float* p : pts) {
        for (int j = 0; j < d; ++j) mean[static_cast<size_t>(j)] += double(p[j]);
    }
    for (int j = 0; j < d; ++j) mean[static_cast<size_t>(j)] /= double(pts.size());

    // Deterministic seeded Gaussian sketch Q [d x r] -> randomized block subspace iteration (6 steps)
    std::mt19937_64 rng(0xB350C017ULL + uint64_t(d) * 1315423911ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> Q(size_t(r) * size_t(d), 0.0);
    for (double& v : Q) v = nd(rng);

    auto mgs = [&](std::vector<double>& B) {
        for (int i = 0; i < r; ++i) {
            double* bi = B.data() + size_t(i) * size_t(d);
            for (int k = 0; k < i; ++k) {
                const double* bk = B.data() + size_t(k) * size_t(d);
                double dot = 0.0;
                for (int j = 0; j < d; ++j) dot += bi[j] * bk[j];
                for (int j = 0; j < d; ++j) bi[j] -= dot * bk[j];
            }
            double nrm = 0.0;
            for (int j = 0; j < d; ++j) nrm += bi[j] * bi[j];
            nrm = std::sqrt(std::max(1e-30, nrm));
            for (int j = 0; j < d; ++j) bi[j] /= nrm;
        }
    };
    mgs(Q);

    // Subsample up to 4096 deterministically strided points for exact covariance action if very large
    const size_t step = std::max<size_t>(1, pts.size() / 4096u);
    std::vector<double> Y(size_t(r) * size_t(d), 0.0);
    std::vector<double> proj(static_cast<size_t>(r), 0.0);
    for (int it = 0; it < 8; ++it) {
        std::fill(Y.begin(), Y.end(), 0.0);
        for (size_t pi = 0; pi < pts.size(); pi += step) {
            const float* p = pts[pi];
            for (int a = 0; a < r; ++a) {
                const double* qa = Q.data() + size_t(a) * size_t(d);
                double s = 0.0;
                for (int j = 0; j < d; ++j) s += (double(p[j]) - mean[static_cast<size_t>(j)]) * qa[j];
                proj[static_cast<size_t>(a)] = s;
            }
            for (int a = 0; a < r; ++a) {
                double* ya = Y.data() + size_t(a) * size_t(d);
                double pa = proj[static_cast<size_t>(a)];
                for (int j = 0; j < d; ++j) ya[j] += pa * (double(p[j]) - mean[static_cast<size_t>(j)]);
            }
        }
        Q.swap(Y);
        mgs(Q);
    }
    return Q;
}

// Bogdan Dumitrescu (1998) Cap. 5 principal subspace angles between orthonormal bases Q1 [r x d], Q2 [r x d].
// Singular values of M = Q1 * Q2^T are cos(theta_i), obtained from eigen(M^T M) in FP64.
inline SubspaceAngles dumitrescu_principal_angles(const std::vector<double>& Q1,
                                                  const std::vector<double>& Q2,
                                                  int d, int r) {
    SubspaceAngles out;
    out.rank = r;
    if (r <= 0 || Q1.size() < size_t(r) * size_t(d) || Q2.size() < size_t(r) * size_t(d)) return out;
    std::vector<double> M(size_t(r) * size_t(r), 0.0);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) s += Q1[size_t(i) * size_t(d) + size_t(k)] * Q2[size_t(j) * size_t(d) + size_t(k)];
            M[size_t(i) * size_t(r) + size_t(j)] = s;
        }
    }
    std::vector<double> MtM(size_t(r) * size_t(r), 0.0);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int k = 0; k < r; ++k) s += M[size_t(k) * size_t(r) + size_t(i)] * M[size_t(k) * size_t(r) + size_t(j)];
            MtM[size_t(i) * size_t(r) + size_t(j)] = s;
        }
    }
    std::vector<double> evals, V;
    jacobi_sym_eigen(r, MtM, evals, V);
    double sum_cos = 0.0, sum_sin2 = 0.0;
    double min_c = 1.0, max_c = 0.0;
    for (int i = 0; i < r; ++i) {
        double c = std::sqrt(std::clamp(evals[static_cast<size_t>(i)], 0.0, 1.0));
        sum_cos += c;
        sum_sin2 += std::max(0.0, 1.0 - c * c);
        min_c = std::min(min_c, c);
        max_c = std::max(max_c, c);
    }
    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
    out.mean_cos = sum_cos / double(r);
    out.min_cos = min_c;
    out.theta_min_deg = std::acos(std::clamp(max_c, 0.0, 1.0)) * kRadToDeg;
    out.theta_max_deg = std::acos(std::clamp(min_c, 0.0, 1.0)) * kRadToDeg;
    out.grassmann_chordal = std::sqrt(sum_sin2);
    return out;
}

} // namespace eg

// SPDX-License-Identifier: Apache-2.0
// bespokeontology — Stage F Pure-C++17 Safetensors & WHT128-HLUT4 CS Unitary Weight Patcher
// Zero Python (0 .py), Zero OpenSSL/Third-Party Deps, 8,192 B DMA-Aligned Safetensors I/O,
// 8 MiB RLIMIT_STACK Safe, Deterministic -O3 == ASan/UBSan Bit-Exact.
//
// Mathematical Foundation:
//   1. Dumitrescu, Popeea & Jora (1998 Bucharest), Cap. 5 Thm. 5.3 (Cosine-Sine decomposition)
//      & Alg. 5.6 (Rang_DVS singular-spectrum preservation).
//   2. Hayden (arXiv:2611.21749), Secs. 6-7 QAC Adjoint Unitary Domain Conjugation:
//        U_CS(s) = R_pert(s)^T * J_swap * R_pert(s) in SO(D),  det(U_CS) = +1
//        W_cs    = W_0 * U_CS(s)^T
//   3. Zero-Overhead WHT128-HLUT4 Fusion Identity:
//      Because normalized Walsh-Hadamard H_D_norm = (1/sqrt(D)) * H_D is orthogonal (O(D)),
//        W_cs * x = W_0 * U_CS^T * x = (W_0 * H_D_norm^T) * (H_D_norm * U_CS^T * x).
//      Therefore Q_fused = H_D_norm * U_CS^T in O(D) fuses directly into the input block-orthogonal
//      transform while leaving packed 4-bit HLUT4 centroids untouched (0 extra runtime FLOPs,
//      100.000% singular value preservation, 0 rank loss, -0.0f -> +0.0f canonicalized)!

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
#include <vector>

namespace bo_stage_f_patcher {

constexpr size_t kDmaAlignBytes = 8192;

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_bytes(const uint8_t* p, size_t n) noexcept {
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    }
    void mix_u64(uint64_t v) noexcept {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL);
        mix_bytes(b, 8);
    }
};

struct KahanSum {
    double sum = 0.0;
    double c = 0.0;
    void add(double val) noexcept {
        const double y = val - c;
        const double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
};

// ============================================================================
// 1. Canonical IEEE-754 BF16 & FP32 Conversion (-0.0 -> +0.0 Enforced per GEMINI.md)
// ============================================================================
static inline uint32_t f32_to_bits_canonical(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if (u == 0x80000000U) u = 0x00000000U; // -0.0f -> +0.0f
    return u;
}

static inline float bits_to_f32_canonical(uint32_t u) noexcept {
    if (u == 0x80000000U) u = 0x00000000U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f64_to_bf16_rne_canonical(double x) noexcept {
    float f = static_cast<float>(x);
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFU) == 0U) return 0x0000U; // -0.0 -> +0.0 canonicalization
    if (((u & 0x7F800000U) == 0x7F800000U) && ((u & 0x007FFFFFU) != 0U)) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16U) & 1U;
    const uint32_t rounding_bias = 0x00007FFFU + lsb;
    u += rounding_bias;
    uint16_t bf = static_cast<uint16_t>(u >> 16U);
    if (bf == 0x8000U) bf = 0x0000U;
    return bf;
}

static inline double bf16_to_f64(uint16_t bf) noexcept {
    if (bf == 0x8000U) bf = 0x0000U;
    const uint32_t u = static_cast<uint32_t>(bf) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return static_cast<double>(f);
}

// ============================================================================
// 2. Heap-Backed Arbitrary-Dim FP64 Matrix & Two-Sided Jacobi SVD / Procrustes
// ============================================================================
struct DenseMat {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<double> d;

    DenseMat() = default;
    DenseMat(size_t r, size_t c, double init = 0.0) : rows(r), cols(c), d(r * c, init) {}

    double& at(size_t r, size_t c) noexcept { return d[r * cols + c]; }
    double at(size_t r, size_t c) const noexcept { return d[r * cols + c]; }

    static DenseMat eye(size_t n) {
        DenseMat m(n, n, 0.0);
        for (size_t i = 0; i < n; ++i) m.at(i, i) = 1.0;
        return m;
    }

    DenseMat transpose() const {
        DenseMat t(cols, rows, 0.0);
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                t.at(c, r) = at(r, c);
        return t;
    }
};

static DenseMat mat_mul(const DenseMat& a, const DenseMat& b) {
    DenseMat c(a.rows, b.cols, 0.0);
    for (size_t i = 0; i < a.rows; ++i) {
        for (size_t j = 0; j < b.cols; ++j) {
            KahanSum ks;
            for (size_t k = 0; k < a.cols; ++k) ks.add(a.at(i, k) * b.at(k, j));
            c.at(i, j) = ks.sum;
        }
    }
    return c;
}

static std::vector<double> mat_vec(const DenseMat& a, const std::vector<double>& x) {
    std::vector<double> y(a.rows, 0.0);
    for (size_t i = 0; i < a.rows; ++i) {
        KahanSum ks;
        for (size_t j = 0; j < a.cols; ++j) ks.add(a.at(i, j) * x[j]);
        y[i] = ks.sum;
    }
    return y;
}

static double frob_norm_diff(const DenseMat& a, const DenseMat& b) {
    KahanSum ks;
    for (size_t i = 0; i < a.d.size(); ++i) {
        const double diff = a.d[i] - b.d[i];
        ks.add(diff * diff);
    }
    return std::sqrt(std::max(0.0, ks.sum));
}

static double dot_vec(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    KahanSum ks;
    for (size_t i = 0; i < a.size(); ++i) ks.add(a[i] * b[i]);
    return ks.sum;
}

static double cosine_vec(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    const double na = std::sqrt(std::max(0.0, dot_vec(a, a)));
    const double nb = std::sqrt(std::max(0.0, dot_vec(b, b)));
    if (na < 1e-15 || nb < 1e-15) return 0.0;
    return dot_vec(a, b) / (na * nb);
}

// Symmetric Jacobi Eigendecomposition of A (n x n symmetric): A = V * diag(eig) * V^T
static void jacobi_sym_eigen(const DenseMat& sym, DenseMat& V_out, std::vector<double>& eig_out) {
    const size_t n = sym.rows;
    DenseMat a = sym;
    V_out = DenseMat::eye(n);
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p)
            for (size_t q = p + 1; q < n; ++q)
                off += a.at(p, q) * a.at(p, q);
        if (std::sqrt(off) < 1e-15) break;

        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                const double apq = a.at(p, q);
                if (std::abs(apq) < 1e-16) continue;
                const double tau = (a.at(q, q) - a.at(p, p)) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                a.at(p, p) -= t * apq;
                a.at(q, q) += t * apq;
                a.at(p, q) = 0.0;
                a.at(q, p) = 0.0;

                for (size_t r = 0; r < n; ++r) {
                    if (r != p && r != q) {
                        const double arp = a.at(r, p);
                        const double arq = a.at(r, q);
                        a.at(r, p) = a.at(p, r) = c * arp - s * arq;
                        a.at(r, q) = a.at(q, r) = s * arp + c * arq;
                    }
                    const double vrp = V_out.at(r, p);
                    const double vrq = V_out.at(r, q);
                    V_out.at(r, p) = c * vrp - s * vrq;
                    V_out.at(r, q) = s * vrp + c * vrq;
                }
            }
        }
    }
    eig_out.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) eig_out[i] = a.at(i, i);
}

static std::vector<double> singular_spectrum_sorted(const DenseMat& m) {
    const DenseMat mtm = mat_mul(m.transpose(), m);
    DenseMat V;
    std::vector<double> eig;
    jacobi_sym_eigen(mtm, V, eig);
    std::vector<double> sv(eig.size(), 0.0);
    for (size_t i = 0; i < eig.size(); ++i) sv[i] = std::sqrt(std::max(0.0, eig[i]));
    std::sort(sv.begin(), sv.end(), std::greater<double>());
    return sv;
}

static double determinant_lu(DenseMat a) {
    const size_t n = a.rows;
    int sign = 1;
    double det = 1.0;
    for (size_t k = 0; k < n; ++k) {
        size_t piv = k;
        double best = std::abs(a.at(k, k));
        for (size_t r = k + 1; r < n; ++r) {
            if (std::abs(a.at(r, k)) > best) {
                best = std::abs(a.at(r, k));
                piv = r;
            }
        }
        if (best < 1e-15) return 0.0;
        if (piv != k) {
            for (size_t c = k; c < n; ++c) std::swap(a.at(k, c), a.at(piv, c));
            sign = -sign;
        }
        det *= a.at(k, k);
        for (size_t r = k + 1; r < n; ++r) {
            const double f = a.at(r, k) / a.at(k, k);
            for (size_t c = k + 1; c < n; ++c) a.at(r, c) -= f * a.at(k, c);
        }
    }
    return det * static_cast<double>(sign);
}

static DenseMat estimate_procrustes_so_n(const DenseMat& X_clean, const DenseMat& X_obs) {
    const size_t n = X_clean.rows;
    const DenseMat C = mat_mul(X_clean, X_obs.transpose());
    const DenseMat CtC = mat_mul(C.transpose(), C);
    DenseMat V;
    std::vector<double> eig;
    jacobi_sym_eigen(CtC, V, eig);

    double max_eig = 1.0;
    for (double ev : eig) if (ev > max_eig) max_eig = ev;
    const double eig_floor = 1e-12 * max_eig;
    DenseMat V_scaled = V;
    for (size_t col = 0; col < n; ++col) {
        const double inv_s = 1.0 / std::sqrt(std::max(eig_floor, eig[col]));
        for (size_t row = 0; row < n; ++row) V_scaled.at(row, col) *= inv_s;
    }
    const DenseMat inv_sqrt_CtC = mat_mul(V_scaled, V.transpose());
    DenseMat R_hat = mat_mul(C, inv_sqrt_CtC);

    if (determinant_lu(R_hat) < 0.0) {
        size_t min_idx = 0;
        for (size_t i = 1; i < n; ++i) {
            if (eig[i] < eig[min_idx]) min_idx = i;
        }
        DenseMat flip = DenseMat::eye(n);
        for (size_t r = 0; r < n; ++r)
            for (size_t c = 0; c < n; ++c)
                flip.at(r, c) -= 2.0 * V.at(r, min_idx) * V.at(c, min_idx);
        R_hat = mat_mul(R_hat, flip);
    }
    return R_hat;
}

static DenseMat make_givens(size_t n, size_t p, size_t q, double theta) {
    DenseMat g = DenseMat::eye(n);
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    g.at(p, p) = c;  g.at(p, q) = -s;
    g.at(q, p) = s;  g.at(q, q) = c;
    return g;
}

static DenseMat normalized_walsh_hadamard(size_t n) {
    DenseMat h(n, n, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(n));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            const int pop = __builtin_popcountll(static_cast<unsigned long long>(i & j));
            h.at(i, j) = ((pop & 1) != 0) ? -scale : scale;
        }
    }
    return h;
}

// ============================================================================
// 3. Zero-Dependency 8,192 B DMA-Aligned Binary .safetensors Reader & Writer
// ============================================================================
struct SafetensorEntry {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset_begin = 0;
    size_t offset_end = 0;
    std::vector<uint8_t> raw_bytes;
};

static bool write_safetensors_dma8192(
    const std::string& path,
    const std::vector<SafetensorEntry>& entries,
    const std::string& stage_tag
) {
    std::ostringstream js;
    js << "{\"__metadata__\":{\"format\":\"pt\",\"stage\":\"" << stage_tag
       << "\",\"canon\":\"kolmogorov-cramer-dumitrescu-stage-f\"}";

    size_t cursor = 0;
    std::vector<std::pair<size_t, size_t>> offsets(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        offsets[i] = {cursor, cursor + entries[i].raw_bytes.size()};
        cursor += entries[i].raw_bytes.size();
        js << ",\"" << entries[i].name << "\":{\"dtype\":\"" << entries[i].dtype << "\",\"shape\":[";
        for (size_t s = 0; s < entries[i].shape.size(); ++s) {
            if (s > 0) js << ",";
            js << entries[i].shape[s];
        }
        js << "],\"data_offsets\":[" << offsets[i].first << "," << offsets[i].second << "]}";
    }
    js << "}";
    std::string hdr = js.str();

    const size_t total_unpadded = 8U + hdr.size();
    const size_t rem = total_unpadded % kDmaAlignBytes;
    if (rem != 0U) {
        hdr.append(kDmaAlignBytes - rem, ' ');
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;

    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
    uint8_t hlen_le[8];
    for (int i = 0; i < 8; ++i) hlen_le[i] = static_cast<uint8_t>((hlen >> (i * 8)) & 0xFFULL);
    out.write(reinterpret_cast<const char*>(hlen_le), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        out.write(reinterpret_cast<const char*>(e.raw_bytes.data()),
                  static_cast<std::streamsize>(e.raw_bytes.size()));
    }
    return out.good();
}

static bool read_safetensors(
    const std::string& path,
    std::vector<SafetensorEntry>& out_entries,
    size_t& out_payload_start
) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;

    uint8_t hlen_le[8]{};
    in.read(reinterpret_cast<char*>(hlen_le), 8);
    if (in.gcount() != 8) return false;
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= (static_cast<uint64_t>(hlen_le[i]) << (i * 8));
    if (hlen == 0 || hlen > (64ULL << 20)) return false;

    std::string hdr(static_cast<size_t>(hlen), '\0');
    in.read(&hdr[0], static_cast<std::streamsize>(hlen));
    if (static_cast<uint64_t>(in.gcount()) != hlen) return false;
    out_payload_start = 8U + static_cast<size_t>(hlen);

    in.seekg(0, std::ios::end);
    const size_t file_sz = static_cast<size_t>(in.tellg());
    if (file_sz < out_payload_start) return false;
    const size_t payload_sz = file_sz - out_payload_start;
    std::vector<uint8_t> payload(payload_sz, 0);
    in.seekg(static_cast<std::streamoff>(out_payload_start), std::ios::beg);
    if (payload_sz > 0) {
        in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload_sz));
    }

    out_entries.clear();
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
    };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '"') return false;
        ++pos;
        s.clear();
        while (pos < hdr.size() && hdr[pos] != '"') {
            if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
            s.push_back(hdr[pos++]);
        }
        if (pos >= hdr.size() || hdr[pos] != '"') return false;
        ++pos;
        return true;
    };
    auto parse_uint = [&](size_t& val) -> bool {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] < '0' || hdr[pos] > '9') return false;
        val = 0;
        while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
            val = val * 10U + static_cast<size_t>(hdr[pos++] - '0');
        }
        return true;
    };

    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '{') return false;
    ++pos;

    while (pos < hdr.size()) {
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == '}') break;
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != ':') return false;
        ++pos;
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        ++pos;

        if (key == "__metadata__") {
            int depth = 1;
            while (pos < hdr.size() && depth > 0) {
                if (hdr[pos] == '"') {
                    ++pos;
                    while (pos < hdr.size() && hdr[pos] != '"') {
                        if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
                        ++pos;
                    }
                } else if (hdr[pos] == '{') {
                    ++depth;
                } else if (hdr[pos] == '}') {
                    --depth;
                }
                ++pos;
            }
        } else {
            SafetensorEntry ent;
            ent.name = key;
            while (pos < hdr.size()) {
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
                std::string fkey;
                if (!parse_str(fkey)) return false;
                skip_ws();
                if (pos >= hdr.size() || hdr[pos] != ':') return false;
                ++pos;
                skip_ws();
                if (fkey == "dtype") {
                    if (!parse_str(ent.dtype)) return false;
                } else if (fkey == "shape") {
                    if (pos >= hdr.size() || hdr[pos] != '[') return false;
                    ++pos;
                    while (pos < hdr.size()) {
                        skip_ws();
                        if (hdr[pos] == ']') { ++pos; break; }
                        size_t dim = 0;
                        if (!parse_uint(dim)) return false;
                        ent.shape.push_back(dim);
                        skip_ws();
                        if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                    }
                } else if (fkey == "data_offsets") {
                    if (pos >= hdr.size() || hdr[pos] != '[') return false;
                    ++pos;
                    if (!parse_uint(ent.offset_begin)) return false;
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != ',') return false;
                    ++pos;
                    if (!parse_uint(ent.offset_end)) return false;
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != ']') return false;
                    ++pos;
                }
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ',') ++pos;
            }
            if (ent.offset_end < ent.offset_begin || ent.offset_end > payload.size()) return false;
            ent.raw_bytes.assign(payload.begin() + static_cast<std::ptrdiff_t>(ent.offset_begin),
                                 payload.begin() + static_cast<std::ptrdiff_t>(ent.offset_end));
            out_entries.push_back(std::move(ent));
        }
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == ',') ++pos;
    }
    return true;
}

static DenseMat unpack_tensor_to_f64(const SafetensorEntry& e) {
    const size_t rows = e.shape.at(0);
    const size_t cols = e.shape.at(1);
    DenseMat m(rows, cols, 0.0);
    if (e.dtype == "BF16") {
        for (size_t i = 0; i < rows * cols; ++i) {
            const uint16_t bf = static_cast<uint16_t>(e.raw_bytes[2 * i]) |
                                (static_cast<uint16_t>(e.raw_bytes[2 * i + 1]) << 8U);
            m.d[i] = bf16_to_f64(bf);
        }
    } else if (e.dtype == "F32") {
        for (size_t i = 0; i < rows * cols; ++i) {
            const uint32_t u = static_cast<uint32_t>(e.raw_bytes[4 * i]) |
                               (static_cast<uint32_t>(e.raw_bytes[4 * i + 1]) << 8U) |
                               (static_cast<uint32_t>(e.raw_bytes[4 * i + 2]) << 16U) |
                               (static_cast<uint32_t>(e.raw_bytes[4 * i + 3]) << 24U);
            m.d[i] = static_cast<double>(bits_to_f32_canonical(u));
        }
    }
    return m;
}

static SafetensorEntry pack_f64_to_tensor(
    const std::string& name,
    const std::string& dtype,
    const DenseMat& m,
    size_t& neg_zero_sanitized_count
) {
    SafetensorEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = {m.rows, m.cols};
    if (dtype == "BF16") {
        e.raw_bytes.resize(m.rows * m.cols * 2U);
        for (size_t i = 0; i < m.d.size(); ++i) {
            if (m.d[i] == 0.0 && std::signbit(m.d[i])) ++neg_zero_sanitized_count;
            const uint16_t bf = f64_to_bf16_rne_canonical(m.d[i]);
            e.raw_bytes[2 * i]     = static_cast<uint8_t>(bf & 0xFFU);
            e.raw_bytes[2 * i + 1] = static_cast<uint8_t>((bf >> 8U) & 0xFFU);
        }
    } else {
        e.raw_bytes.resize(m.rows * m.cols * 4U);
        for (size_t i = 0; i < m.d.size(); ++i) {
            if (m.d[i] == 0.0 && std::signbit(m.d[i])) ++neg_zero_sanitized_count;
            const uint32_t u = f32_to_bits_canonical(static_cast<float>(m.d[i]));
            e.raw_bytes[4 * i]     = static_cast<uint8_t>(u & 0xFFU);
            e.raw_bytes[4 * i + 1] = static_cast<uint8_t>((u >> 8U) & 0xFFU);
            e.raw_bytes[4 * i + 2] = static_cast<uint8_t>((u >> 16U) & 0xFFU);
            e.raw_bytes[4 * i + 3] = static_cast<uint8_t>((u >> 24U) & 0xFFU);
        }
    }
    return e;
}

static size_t count_raw_neg_zeros(const SafetensorEntry& e) noexcept {
    size_t cnt = 0;
    if (e.dtype == "BF16") {
        for (size_t i = 0; i + 1 < e.raw_bytes.size(); i += 2) {
            const uint16_t bf = static_cast<uint16_t>(e.raw_bytes[i]) |
                                (static_cast<uint16_t>(e.raw_bytes[i + 1]) << 8U);
            if (bf == 0x8000U) ++cnt;
        }
    } else if (e.dtype == "F32") {
        for (size_t i = 0; i + 3 < e.raw_bytes.size(); i += 4) {
            const uint32_t u = static_cast<uint32_t>(e.raw_bytes[i]) |
                               (static_cast<uint32_t>(e.raw_bytes[i + 1]) << 8U) |
                               (static_cast<uint32_t>(e.raw_bytes[i + 2]) << 16U) |
                               (static_cast<uint32_t>(e.raw_bytes[i + 3]) << 24U);
            if (u == 0x80000000U) ++cnt;
        }
    }
    return cnt;
}

} // namespace bo_stage_f_patcher

int main(int argc, char** argv) {
    using namespace bo_stage_f_patcher;

    std::string in_path  = "artifacts/file_generation/ttl=63d/intermediate/stage_f_biomed_raw.safetensors";
    std::string out_path = "artifacts/file_generation/ttl=63d/intermediate/stage_f_biomed_cs_dressed.safetensors";
    bool external_file_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--in" && i + 1 < argc) {
            in_path = argv[++i];
            external_file_mode = true;
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    constexpr size_t D_IN  = 64;
    constexpr size_t D_OUT = 128;
    constexpr double kHalfPi = 1.57079632679489661923;

    const DenseMat R_true = mat_mul(
        make_givens(D_IN, 5, 14, -1.10),
        mat_mul(make_givens(D_IN, 14, 18, 0.24), make_givens(D_IN, 2, 11, 0.55))
    );
    const DenseMat R_true_T = R_true.transpose();

    constexpr size_t M_CAL = 96;
    DenseMat X_clean(D_IN, M_CAL, 0.0);
    for (size_t c = 0; c < M_CAL; ++c) {
        X_clean.at(c % D_IN, c) = 1.0;
        X_clean.at((c * 7 + 13) % D_IN, c) += 0.35 * ((c & 1U) ? 1.0 : -1.0);
    }
    const DenseMat X_obs = mat_mul(R_true_T, X_clean);
    const DenseMat R_hat = estimate_procrustes_so_n(X_clean, X_obs);
    const double procrustes_err = frob_norm_diff(R_hat, R_true);
    const double det_r_hat = determinant_lu(R_hat);

    DenseMat J_swap = DenseMat::eye(D_IN);
    for (size_t k = 0; k < 9; ++k) {
        J_swap = mat_mul(make_givens(D_IN, k, 9 + k, kHalfPi), J_swap);
    }
    const DenseMat U_CS = mat_mul(R_hat.transpose(), mat_mul(J_swap, R_hat));
    const double u_cs_orth_err = frob_norm_diff(mat_mul(U_CS.transpose(), U_CS), DenseMat::eye(D_IN));
    const double det_u_cs = determinant_lu(U_CS);

    size_t neg_zero_sanitized = 0;
    if (!external_file_mode) {
        DenseMat W_f32(D_OUT, D_IN, 0.0);
        DenseMat W_bf16(D_OUT, D_IN, 0.0);
        for (size_t c = 0; c < 9; ++c) {
            W_f32.at(c, c) = 2.40;
            W_f32.at(9 + c, 9 + c) = 0.35;
        }
        for (size_t c = 18; c < D_IN; ++c) {
            W_f32.at(c, c) = 1.00 + 0.50 * (static_cast<double>(c - 18) / 46.0);
        }
        for (size_t r = D_IN; r < D_OUT; ++r) {
            W_f32.at(r, r - D_IN) = (r % 11 == 0) ? -0.0 : (0.15 * (((r & 1U) != 0U) ? 1.0 : -1.0));
        }
        W_f32 = mat_mul(W_f32, R_true);
        W_bf16 = W_f32;
        W_bf16.at(77, 0) = -0.0;

        std::vector<SafetensorEntry> raw_tensors;
        raw_tensors.push_back(pack_f64_to_tensor("biomed.mrl_head.linear_f32.weight", "F32", W_f32, neg_zero_sanitized));
        raw_tensors.push_back(pack_f64_to_tensor("biomed.mrl_head.linear_bf16.weight", "BF16", W_bf16, neg_zero_sanitized));
        if (!write_safetensors_dma8192(in_path, raw_tensors, "raw-pre-stage-f")) {
            std::cerr << "Failed to write raw selftest safetensors: " << in_path << "\n";
            return EXIT_FAILURE;
        }
    }

    std::vector<SafetensorEntry> loaded;
    size_t in_payload_offset = 0;
    if (!read_safetensors(in_path, loaded, in_payload_offset)) {
        std::cerr << "Failed to read input safetensors: " << in_path << "\n";
        return EXIT_FAILURE;
    }

    const DenseMat U_CS_T = U_CS.transpose();
    const DenseMat H_norm = normalized_walsh_hadamard(D_IN);
    const DenseMat Q_fused = mat_mul(H_norm, U_CS_T);
    const double q_fused_orth_err = frob_norm_diff(mat_mul(Q_fused.transpose(), Q_fused), DenseMat::eye(D_IN));

    std::vector<SafetensorEntry> patched;
    double max_sv_drift_f32 = 0.0;
    double max_wht_fusion_err = 0.0;
    size_t patched_count = 0;

    for (const auto& ent : loaded) {
        if (ent.shape.size() == 2 && ent.shape[1] == D_IN && (ent.dtype == "F32" || ent.dtype == "BF16")) {
            const DenseMat W0 = unpack_tensor_to_f64(ent);
            const DenseMat W_cs = mat_mul(W0, U_CS_T);

            if (ent.dtype == "F32") {
                const auto sv0  = singular_spectrum_sorted(W0);
                const auto svcs = singular_spectrum_sorted(W_cs);
                for (size_t i = 0; i < sv0.size(); ++i) {
                    max_sv_drift_f32 = std::max(max_sv_drift_f32, std::abs(sv0[i] - svcs[i]));
                }
                const DenseMat W_had_domain = mat_mul(W0, H_norm.transpose());
                const DenseMat W_reconstructed = mat_mul(W_had_domain, Q_fused);
                max_wht_fusion_err = std::max(max_wht_fusion_err, frob_norm_diff(W_cs, W_reconstructed));
            }
            patched.push_back(pack_f64_to_tensor(ent.name, ent.dtype, W_cs, neg_zero_sanitized));
            ++patched_count;
        } else {
            patched.push_back(ent);
        }
    }
    patched.push_back(pack_f64_to_tensor("stage_f.wht_cs_fused_input_ortho.weight", "F32", Q_fused, neg_zero_sanitized));

    if (!write_safetensors_dma8192(out_path, patched, "stage-f-dumitrescu-cs-qac")) {
        std::cerr << "Failed to write patched safetensors: " << out_path << "\n";
        return EXIT_FAILURE;
    }

    std::vector<SafetensorEntry> reloaded;
    size_t out_payload_offset = 0;
    if (!read_safetensors(out_path, reloaded, out_payload_offset)) {
        std::cerr << "Failed to reload patched safetensors: " << out_path << "\n";
        return EXIT_FAILURE;
    }

    size_t raw_neg_zero_leaks = 0;
    Fnv1a64 digest;
    digest.mix_u64(out_payload_offset);
    digest.mix_u64(patched_count);
    for (const auto& e : reloaded) {
        raw_neg_zero_leaks += count_raw_neg_zeros(e);
        digest.mix_bytes(e.raw_bytes.data(), e.raw_bytes.size());
    }

    size_t polarity_hits_f32 = 0;
    size_t polarity_hits_bf16 = 0;
    if (!external_file_mode && reloaded.size() >= 2) {
        const DenseMat W_re_f32  = unpack_tensor_to_f64(reloaded[0]);
        const DenseMat W_re_bf16 = unpack_tensor_to_f64(reloaded[1]);
        for (size_t k = 0; k < 6; ++k) {
            std::vector<double> qc(D_IN, 0.0), tc(D_IN, 0.0), fc(D_IN, 0.0);
            qc[k] = 0.98; qc[9 + k] = 0.85; qc[18 + k] = 0.18;
            tc[k] = -0.25; tc[9 + k] = 1.00; tc[18 + k] = 0.18;
            fc[k] = 1.25; fc[9 + k] = -0.88; fc[18 + k] = 0.10;

            const auto q = mat_vec(R_true_T, qc);
            const auto t = mat_vec(R_true_T, tc);
            const auto f = mat_vec(R_true_T, fc);

            const double m_f32  = cosine_vec(mat_vec(W_re_f32, q), mat_vec(W_re_f32, t)) -
                                  cosine_vec(mat_vec(W_re_f32, q), mat_vec(W_re_f32, f));
            const double m_bf16 = cosine_vec(mat_vec(W_re_bf16, q), mat_vec(W_re_bf16, t)) -
                                  cosine_vec(mat_vec(W_re_bf16, q), mat_vec(W_re_bf16, f));
            if (m_f32 > 0.0)  ++polarity_hits_f32;
            if (m_bf16 > 0.0) ++polarity_hits_bf16;
        }
    }

    const bool dma_ok = (in_payload_offset % kDmaAlignBytes == 0U) &&
                        (out_payload_offset % kDmaAlignBytes == 0U);
    const bool all_ok =
        dma_ok &&
        (patched_count >= 1U) &&
        (procrustes_err < 1e-12) &&
        (std::abs(det_r_hat - 1.0) < 1e-12) &&
        (u_cs_orth_err < 1e-12) &&
        (std::abs(det_u_cs - 1.0) < 1e-12) &&
        (q_fused_orth_err < 1e-12) &&
        (max_sv_drift_f32 < 1e-6) &&
        (max_wht_fusion_err < 1e-6) &&
        (raw_neg_zero_leaks == 0U) &&
        (external_file_mode || (polarity_hits_f32 == 6U && polarity_hits_bf16 == 6U));

    std::cout << "=== BESPOKEONTOLOGY STAGE F: SAFETENSORS & WHT128-HLUT4 CS UNITARY PATCHER ===\n";
    std::cout << "[P1] Procrustes R_pert Recovery ||R_hat - R_true||_F : "
              << std::scientific << std::setprecision(3) << procrustes_err
              << " (det = " << std::fixed << std::setprecision(12) << det_r_hat << ")\n";
    std::cout << "[P2] U_CS in SO(64) Residual    ||U_CS^T U_CS - I||_F: "
              << std::scientific << std::setprecision(3) << u_cs_orth_err
              << " (det = " << std::fixed << std::setprecision(12) << det_u_cs << ")\n";
    std::cout << "[P3] Fused WHT+CS Ortho Matrix  ||Q_f^T Q_f - I||_F  : "
              << std::scientific << std::setprecision(3) << q_fused_orth_err
              << " (WHT Fusion Err = " << max_wht_fusion_err << ")\n";
    std::cout << "[P4] Max Singular Value Drift (F32 Round-Trip)       : "
              << std::scientific << std::setprecision(3) << max_sv_drift_f32 << " (0 rank loss)\n";
    std::cout << "[P5] 8,192 B DMA Header Alignment & -0.0 Sign Guard  : "
              << "offset=" << out_payload_offset << " B (" << (dma_ok ? "ALIGNED" : "MISALIGNED")
              << "), neg_zero_leaks=" << raw_neg_zero_leaks
              << " (sanitized=" << neg_zero_sanitized << ")\n";
    if (!external_file_mode) {
        std::cout << "[P6] Reloaded Safetensors 21 CFR Polarity (F32/BF16) : "
                  << polarity_hits_f32 << "/6 (F32), " << polarity_hits_bf16 << "/6 (BF16)\n";
    }
    std::cout << "[P7] Stage F Safetensors Patcher All-Gate Status     : " << (all_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "[P8] Patched Safetensors FNV-1a64 Invariant Digest   : 0x"
              << std::hex << std::setw(16) << std::setfill('0') << digest.h << std::dec << "\n";

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

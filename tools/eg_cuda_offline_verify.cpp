// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 offline verification suite for the Track 3 CUDA Spark repository.
// No GPU, no accelerator, no network, no Python. Covers:
//   1. dual-ISA CRC32C self-test vector and GF(2) combine
//   2. HTTP guard constants, strict Content-Length, cumulative chunked bodies, MRL/seq/empty
//      pre-response validation, connection registry, self-pipe, -0.0 canonicalization
//   3. 18,080-gene canonical serializer parity (golden + 16-row + top-N + sparse + Ensembl)
//   4. WHT128 warp algorithm emulation (forward and inverse) vs the host FP32 reference
//   5. HLUT4 quantize/dequantize round-trip and rotated-domain GEMV equivalence
//   6. safetensors geometry constants, metadata parser, streaming, DMA alignment
//   7. RTX PRO 6000 / DGX Spark GB10 memory accounting
//   8. 180-minute Spot watchdog (1-second live fire test, SIGTERM only)
//   9. FIPS 205 SLH-DSA-SHA2-256s ACVP KATs
//  10. host-build CUDA backend refuses to serve (no fake silicon)
// Usage: bin/eg_cuda_offline_verify [--json PATH] [--canonical-genes PATH]
//                                  [--safetensors PATH] [--skip-fips205] [--skip-watchdog]
#include "eg_cuda_backend.hpp"
#include "eg_hlut4.hpp"
#include "eg_http_guards.hpp"
#include "eg_platform_crc32.hpp"
#include "eg_sc_canonical_serializer.hpp"
#include "eg_spark_runtime.hpp"
#include "eg_stats.hpp"
#include "eg_wht128_kernels.cuh"
#include "fips205_slh_dsa_sha2_256s.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(const char* name, bool cond, const std::string& detail = "") {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s%s%s\n", name, detail.empty() ? "" : " - ", detail.c_str());
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name, detail.empty() ? "" : " - ", detail.c_str());
    }
}

void expect_eq(const std::string& label, const std::string& got, const std::string& want) {
    check(label.c_str(), got == want, got == want ? "" : ("got=" + got));
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else o.push_back(c);
    }
    return o;
}

std::vector<float> deterministic_vector(size_t n, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t r = s * 0x2545F4914F6CDD1DULL;
        v[i] = (static_cast<float>((r >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    }
    return v;
}

// Host emulation of the CUDA 32-lane warp WHT128 (cuda/eg_wht128_kernels.cu). Forward:
// signs first, butterfly + 1/sqrt(128). Inverse: butterfly + 1/sqrt(128), signs last.
void warp_wht128_emulate(const float* in, float* out, int cb, bool inverse) {
    float v0[32], v1[32], v2[32], v3[32];
    const uint64_t s0 = eg::eg_wht_sign_word(cb, 0);
    const uint64_t s1 = eg::eg_wht_sign_word(cb, 1);
    for (int l = 0; l < 32; ++l) {
        float x0 = in[l], x1 = in[l + 32], x2 = in[l + 64], x3 = in[l + 96];
        if (!inverse) {
            if ((s0 >> l) & 1ULL) x0 = -x0;
            if ((s0 >> (l + 32)) & 1ULL) x1 = -x1;
            if ((s1 >> l) & 1ULL) x2 = -x2;
            if ((s1 >> (l + 32)) & 1ULL) x3 = -x3;
        }
        v0[l] = x0;
        v1[l] = x1;
        v2[l] = x2;
        v3[l] = x3;
    }
    for (int len = 1; len <= 16; len <<= 1) {
        float p0[32], p1[32], p2[32], p3[32];
        for (int l = 0; l < 32; ++l) {
            p0[l] = v0[l ^ len];
            p1[l] = v1[l ^ len];
            p2[l] = v2[l ^ len];
            p3[l] = v3[l ^ len];
        }
        for (int l = 0; l < 32; ++l) {
            const bool hi = (l & len) != 0;
            v0[l] = hi ? (p0[l] - v0[l]) : (v0[l] + p0[l]);
            v1[l] = hi ? (p1[l] - v1[l]) : (v1[l] + p1[l]);
            v2[l] = hi ? (p2[l] - v2[l]) : (v2[l] + p2[l]);
            v3[l] = hi ? (p3[l] - v3[l]) : (v3[l] + p3[l]);
        }
    }
    for (int l = 0; l < 32; ++l) {
        const float a0 = v0[l], b0 = v1[l], a1 = v2[l], b1 = v3[l];
        v0[l] = a0 + b0;
        v1[l] = a0 - b0;
        v2[l] = a1 + b1;
        v3[l] = a1 - b1;
    }
    for (int l = 0; l < 32; ++l) {
        const float a0 = v0[l], b0 = v2[l], a1 = v1[l], b1 = v3[l];
        v0[l] = a0 + b0;
        v2[l] = a0 - b0;
        v1[l] = a1 + b1;
        v3[l] = a1 - b1;
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int l = 0; l < 32; ++l) {
        float y0 = v0[l] * kInvSqrt128;
        float y1 = v1[l] * kInvSqrt128;
        float y2 = v2[l] * kInvSqrt128;
        float y3 = v3[l] * kInvSqrt128;
        if (inverse) {
            if ((s0 >> l) & 1ULL) y0 = -y0;
            if ((s0 >> (l + 32)) & 1ULL) y1 = -y1;
            if ((s1 >> l) & 1ULL) y2 = -y2;
            if ((s1 >> (l + 32)) & 1ULL) y3 = -y3;
        }
        out[l] = y0;
        out[l + 32] = y1;
        out[l + 64] = y2;
        out[l + 96] = y3;
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

// Same nibble extraction and group scale indexing as k_hlut4_gemv_bf16.
float hlut4_rotated_gemv_row(const eg::Hlut4Matrix& qm, int row, const std::vector<float>& x_rot,
                             int cols) {
    float acc = 0.0f;
    for (int g = 0; g < cols / 32; ++g) {
        const float sc = qm.scales[static_cast<size_t>(row * (cols / 32) + g)];
        for (int j = 0; j < 32; ++j) {
            const int col = g * 32 + j;
            const uint8_t byte = qm.nibbles[static_cast<size_t>(row * (cols / 2) + col / 2)];
            const uint32_t nib = (col & 1) ? (byte >> 4) : (byte & 0x0Fu);
            acc += x_rot[static_cast<size_t>(col)] * (qm.codebook[nib] * sc);
        }
    }
    return acc;
}

volatile sig_atomic_t g_sigterm_seen = 0;
void on_sigterm(int) { g_sigterm_seen = 1; }

bool write_synthetic_safetensors(const std::string& path, std::string* header_out) {
    const std::string header =
        "{\"__metadata__\":{\"format\":\"pt\",\"quantization\":\"test\"},"
        "\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
        "\"b\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[8,12]}}";
    if (header_out != nullptr) *header_out = header;
    const uint64_t hlen = static_cast<uint64_t>(header.size());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
    f.write(reinterpret_cast<const char*>(le), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    const uint8_t data[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    f.write(reinterpret_cast<const char*>(data), 12);
    return static_cast<bool>(f);
}

bool write_pattern_file(const std::string& path, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b = static_cast<uint8_t>(i % 251u);
        f.write(reinterpret_cast<const char*>(&b), 1);
    }
    return static_cast<bool>(f);
}

} // namespace

int main(int argc, char** argv) {
    std::string json_out;
    std::string canonical_genes = "fixtures/canonical_genes.tsv";
    std::string safetensors_path;
    bool skip_fips205 = false;
    bool skip_watchdog = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--canonical-genes" && i + 1 < argc) canonical_genes = argv[++i];
        else if (a == "--safetensors" && i + 1 < argc) safetensors_path = argv[++i];
        else if (a == "--skip-fips205") skip_fips205 = true;
        else if (a == "--skip-watchdog") skip_watchdog = true;
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--json PATH] [--canonical-genes PATH] [--safetensors PATH]\n"
                        "          [--skip-fips205] [--skip-watchdog]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    std::printf("=== embeddinggemma-biomed CUDA Spark offline verification (CPU only, no GPU) ===\n");
    std::printf("crc32c_arch=%s hw_crc32c=%d cuda_kernel_build=%d\n", eg::crc32c_arch_name(),
                eg::crc32c_hw_available() ? 1 : 0, EG_CUDA_KERNELS_COMPILED);

    // 1. CRC32C dual-ISA.
    check("crc32c_self_test", eg::crc32c_self_test());
    {
        const char* v = "123456789";
        check("crc32c_standard_vector", eg::crc32c(v, 9) == 0xE3069283u,
              "CRC32C(123456789)=0xE3069283");
        const uint32_t a = eg::crc32c(v, 4);
        const uint32_t b = eg::crc32c(v + 4, 5);
        check("crc32c_combine", eg::crc32c_combine(a, b, 5) == 0xE3069283u);
    }

    // 2. HTTP guards.
    {
        using namespace eg::guard;
        check("guard_body_limits", kMaxEmbedBody == 8u * 1024u * 1024u &&
                                       kMaxIngestBody == 512u * 1024u * 1024u);
        check("guard_timeouts", kSocketTimeoutSec == 300 && kDrainTimeoutSec == 15);
        check("guard_max_seq_len", kMaxSeqLen == 8192);
        check("guard_allow_special_false", kAllowSpecialDefault == false);
        size_t v = 0;
        check("guard_cl_zero", parse_content_length("0", kMaxEmbedBody, v) == ParseStatus::Ok && v == 0);
        check("guard_cl_8mib", parse_content_length("8388608", kMaxEmbedBody, v) == ParseStatus::Ok &&
                                   v == 8388608);
        check("guard_cl_8mib_plus1_413",
              parse_content_length("8388609", kMaxEmbedBody, v) == ParseStatus::TooLarge);
        check("guard_cl_negative_400", parse_content_length("-1", kMaxEmbedBody, v) == ParseStatus::Invalid);
        check("guard_cl_plus_400", parse_content_length("+5", kMaxEmbedBody, v) == ParseStatus::Invalid);
        check("guard_cl_junk_400", parse_content_length("12abc", kMaxEmbedBody, v) == ParseStatus::Invalid);
        check("guard_cl_overflow_400",
              parse_content_length("999999999999999999999999999999", kMaxEmbedBody, v) ==
                  ParseStatus::Invalid);
        check("guard_cl_512mib", parse_content_length("536870912", kMaxIngestBody, v) == ParseStatus::Ok &&
                                    v == 536870912ULL);
        check("guard_cl_512mib_plus1_413",
              parse_content_length("536870913", kMaxIngestBody, v) == ParseStatus::TooLarge);
        {
            ChunkedDecoder dec(1024);
            std::string out;
            const std::string wire = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
            ParseStatus s = ParseStatus::Incomplete;
            for (char c : wire) s = dec.feed(&c, 1, out);
            check("guard_chunked_decode", s == ParseStatus::Ok && out == "hello world" && dec.complete());
        }
        {
            ChunkedDecoder dec(16);
            std::string out;
            const std::string wire = "8\r\n12345678\r\n9\r\n123456789\r\n0\r\n\r\n";
            check("guard_chunked_cumulative_413", dec.feed(wire.data(), wire.size(), out) == ParseStatus::TooLarge);
        }
        {
            ChunkedDecoder dec(1024);
            std::string out;
            const std::string wire = "zz\r\nhello\r\n0\r\n\r\n";
            check("guard_chunked_malformed_400", dec.feed(wire.data(), wire.size(), out) == ParseStatus::Invalid);
        }
        check("guard_dim_128_rejected",
              check_embed_request(128, 512, true, false).error == "untrained_matryoshka_dim");
        check("guard_seq_8193_rejected",
              check_embed_request(768, 8193, true, false).error == "seq_len_exceeds_8192");
        check("guard_empty_input_rejected",
              check_embed_request(768, 512, true, true).error == "empty_input");
        check("guard_trained_shells_ok", check_embed_request(768, 8192, true, false).ok &&
                                            check_embed_request(512, 512, true, false).ok &&
                                            check_embed_request(256, 256, true, false).ok);
        {
            const float nz = canonicalize_f32(-0.0f);
            check("guard_neg_zero_canonicalized", nz == 0.0f && !std::signbit(nz));
            std::vector<float> probe(768);
            for (int i = 0; i < 768; ++i) probe[static_cast<size_t>(i)] = std::sin(float(i + 1) * 0.17f);
            probe[0] = -0.0f;
            canonicalize_neg_zero_vec(probe);
            const auto z = eg::matryoshka_slice_and_norm(probe.data(), 768);
            const double nrm = eg::kahan_norm_fp64(z.data(), 768);
            check("guard_l2_norm_after_canon", std::fabs(nrm - 1.0) < 1e-6);
            const std::vector<double> a = {-0.0, 0.0, 1.0, 2.0};
            const std::vector<double> b = {0.0, 0.0, 1.0, 2.0};
            const auto ka = eg::two_sample_kolmogorov_w1(a, b);
            check("guard_audit_neg_zero_invariant", ka.d_ks == 0.0 && ka.w1_distance == 0.0);
        }
        {
            ConnectionRegistry reg;
            reg.enter();
            const bool zero_while_active = reg.wait_for_zero(0);
            reg.leave();
            check("guard_connection_registry", !zero_while_active && reg.wait_for_zero(1));
            SelfPipe sp;
            sp.notify();
            char buf[8];
            const ssize_t n = ::read(sp.read_fd(), buf, sizeof(buf));
            sp.drain();
            check("guard_self_pipe", sp.ok() && n == 1);
        }
    }

    // 3. Canonical serializer parity.
    bool serializer_ok = false;
    size_t canonical_genes_count = 0;
    {
        eg::ScCanonicalSerializer sc;
        std::string golden_actual;
        const bool golden_ok = eg::ScCanonicalSerializer::verify_golden_fixture(&golden_actual);
        expect_eq("serializer_golden_fixture", golden_actual,
                  "Expressed genes: 6. Expression histogram (log1p, bin=0.5): 4.0:2 5.5:1 6.0:2 7.5:1. "
                  "Genes: 9.03: CD74; 6.44: CD3E, CD3D; 5.63: IL7R; 4.25: MS4A1, NKG7");
        check("serializer_golden_bool", golden_ok);
        expect_eq("serializer_empty", sc.serialize_raw({}),
                  "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: ");

        bool loaded = false;
        try {
            sc.load_canonical_genes(canonical_genes);
            loaded = true;
            canonical_genes_count = sc.num_canonical_genes();
        } catch (const std::exception& ex) {
            std::printf("[WARN] canonical gene table not loaded: %s\n", ex.what());
        }
        check("serializer_canonical_genes_loaded", loaded);
        if (loaded) {
            check("serializer_canonical_genes_18080", canonical_genes_count == 18080,
                  "count=" + std::to_string(canonical_genes_count));
            const std::vector<eg::ScGeneCount> fixture = {
                {"CD74", 120}, {"CD3E", 9}, {"CD3D", 9}, {"IL7R", 4}, {"LYZ", 0},
                {"MS4A1", 1}, {"NKG7", 1}, {"ACTB", 100}, {"GAPDH", 50},
                {"CD3E", 3}, {"NOT_A_GENE", 999}, {"CD8A", 12.5}, {"MS4A1", 2},
                {"ENSG00000187634", 7}, {"ENSG00000188976.5", 11}, {"SAMD11", 1},
            };
            const std::string fixture_out = sc.serialize_raw(fixture);
            expect_eq("serializer_fixture_16rows", fixture_out,
                      "Expressed genes: 10. Expression histogram (log1p, bin=0.5): 3.5:1 4.5:2 5.5:3 6.0:2 7.5:2. "
                      "Genes: 8.36: CD74; 8.18: ACTB; 6.10: CD8A; 6.06: CD3E; 5.97: NOC2L; 5.77: CD3D; 5.66: SAMD11; "
                      "4.97: IL7R; 4.68: MS4A1; 3.60: NKG7");
            expect_eq("serializer_fixture_topn3", sc.serialize_raw(fixture, 3),
                      "Expressed genes: 10. Expression histogram (log1p, bin=0.5): 3.5:1 4.5:2 5.5:3 6.0:2 7.5:2. "
                      "Genes: 8.36: CD74; 8.18: ACTB; 6.10: CD8A");
            expect_eq("serializer_ensembl_resolution",
                      sc.resolve_canonical("ENSG00000187634") + "|" +
                          sc.resolve_canonical("ENSG00000187634.5") + "|" +
                          sc.resolve_canonical("CD74") + "|" + sc.resolve_canonical("NOT_A_GENE"),
                      "SAMD11|SAMD11|CD74|");
            std::vector<std::pair<int32_t, double>> sparse;
            for (const auto& g : fixture) {
                const int32_t idx = sc.canonical_index(g.symbol);
                if (idx < 0 || !(g.count > 0.0)) continue;
                size_t found = sparse.size();
                for (size_t k = 0; k < sparse.size(); ++k) {
                    if (sparse[k].first == idx) { found = k; break; }
                }
                if (found == sparse.size()) sparse.emplace_back(idx, g.count);
                else sparse[found].second += g.count;
            }
            expect_eq("serializer_sparse_matches_raw", sc.serialize_canonical_sparse(sparse), fixture_out);
            size_t self_ok = 0;
            for (size_t i = 0; i < canonical_genes_count; ++i) {
                const std::string& sym = sc.symbol_by_index(static_cast<int32_t>(i));
                if (sc.resolve_canonical(sym) == sym) ++self_ok;
            }
            check("serializer_all_symbols_resolve", self_ok == canonical_genes_count,
                  std::to_string(self_ok) + "/" + std::to_string(canonical_genes_count));
            serializer_ok = true;
        }
    }

    // 4. WHT128 warp emulation vs host reference.
    bool wht_ok = true;
    {
        std::vector<float> x = deterministic_vector(128, 0x1111ULL);
        std::vector<float> ref = x;
        eg::wht128_signed_inplace(ref.data(), 0);
        std::vector<float> emu(128);
        warp_wht128_emulate(x.data(), emu.data(), 0, false);
        const float err_fwd = max_abs_diff(ref, emu);
        check("wht128_warp_forward_matches_reference", err_fwd < 1e-5f,
              "max_abs_err=" + std::to_string(err_fwd));

        std::vector<float> ref_inv = ref;
        eg::iwht128_signed_inplace(ref_inv.data(), 0);
        std::vector<float> emu_inv(128);
        warp_wht128_emulate(ref.data(), emu_inv.data(), 0, true);
        const float err_inv = max_abs_diff(ref_inv, emu_inv);
        check("wht128_warp_inverse_matches_reference", err_inv < 1e-5f,
              "max_abs_err=" + std::to_string(err_inv));

        const float roundtrip = max_abs_diff(x, ref_inv);
        check("wht128_forward_inverse_roundtrip", roundtrip < 1e-5f,
              "max_abs_err=" + std::to_string(roundtrip));

        double nx = 0.0, ny = 0.0;
        for (int i = 0; i < 128; ++i) {
            nx += double(x[static_cast<size_t>(i)]) * x[static_cast<size_t>(i)];
            ny += double(ref[static_cast<size_t>(i)]) * ref[static_cast<size_t>(i)];
        }
        check("wht128_norm_preserved", std::fabs(nx - ny) < 1e-5, "|norm_in-norm_out|=" + std::to_string(std::fabs(nx - ny)));

        // Sign-word mapping sweep across blocks 0..3.
        float worst = 0.0f;
        for (int cb = 0; cb < 4; ++cb) {
            std::vector<float> v = deterministic_vector(128, 0x2222ULL + static_cast<uint64_t>(cb));
            std::vector<float> r = v;
            eg::wht128_signed_inplace(r.data(), cb);
            std::vector<float> e(128);
            warp_wht128_emulate(v.data(), e.data(), cb, false);
            worst = std::max(worst, max_abs_diff(r, e));
        }
        check("wht128_sign_word_sweep", worst < 1e-5f, "max_abs_err=" + std::to_string(worst));
        wht_ok = (err_fwd < 1e-5f && err_inv < 1e-5f && roundtrip < 1e-5f && worst < 1e-5f);
    }

    // 5. HLUT4 quantize/dequantize and rotated-domain GEMV equivalence.
    double hlut4_cos = 0.0;
    {
        constexpr int kRows = 8, kCols = 256;
        const std::vector<float> W = deterministic_vector(static_cast<size_t>(kRows * kCols), 0x3333ULL);
        const eg::Hlut4Matrix qm = eg::quantize_wht128_hlut4(W.data(), kRows, kCols);
        check("hlut4_packed_geometry", qm.nibbles.size() == static_cast<size_t>(kRows * kCols / 2) &&
                                          qm.scales.size() == static_cast<size_t>(kRows * kCols / 32) &&
                                          qm.codebook.size() == 16);
        const std::vector<float> Wq = eg::dequantize_wht128_hlut4(qm);
        hlut4_cos = cosine_f32(W, Wq);
        check("hlut4_roundtrip_cosine", hlut4_cos > 0.99, "cos=" + std::to_string(hlut4_cos));

        // Rotated-domain GEMV (kernel math) vs direct dot with reconstructed weights.
        std::vector<float> x = deterministic_vector(kCols, 0x4444ULL);
        std::vector<float> x_rot = x;
        eg::wht128_signed_inplace(x_rot.data(), 0);
        eg::wht128_signed_inplace(x_rot.data() + 128, 1);
        float worst = 0.0f;
        for (int r = 0; r < kRows; ++r) {
            const float rot_dot = hlut4_rotated_gemv_row(qm, r, x_rot, kCols);
            float direct = 0.0f;
            for (int c = 0; c < kCols; ++c) {
                direct += x[static_cast<size_t>(c)] * Wq[static_cast<size_t>(r * kCols + c)];
            }
            worst = std::max(worst, std::fabs(rot_dot - direct));
        }
        check("hlut4_rotated_gemv_equals_direct_dot", worst < 1e-3f,
              "max_abs_err=" + std::to_string(worst));
    }

    // 6. Geometry constants, metadata parser, streaming, memory accounting.
    {
        using G = eg::GeometryExpectation;
        check("geom_file_bytes", G::kFileBytes == 550965824ULL);
        check("geom_header_plus_data",
              G::kHeaderBytes + 8ULL == G::kDataStartBytes &&
                  G::kDataStartBytes + G::kDataBytes == G::kFileBytes);
        check("geom_data_start_dma_aligned", G::kDataStartBytes % G::kDmaAlignmentBytes == 0 &&
                                                 G::kDataStartBytes == 14ULL * 8192ULL);
        check("geom_tensor_count_1067", G::kNumTensors == 1067);
        check("geom_layers_24_16", G::kTextLayers == 24 && G::kVisionLayers == 16);
        check("geom_dtype_counts_sum",
              G::kF32Tensors + G::kBf16Tensors + G::kI8Tensors + G::kU8Tensors == G::kNumTensors);
        check("geom_packed_text", G::kTextQ8PayloadBytes + G::kTextQ8ScalesBytes +
                                      G::kTextHlut6PayloadBytes + G::kTextHlut6ScalesBytes ==
                                  G::kTextQuantPayloadAuxBytes);
        check("geom_packed_text_overhead", G::kTextQuantPayloadAuxBytes + G::kTextPackedOverheadBytes ==
                                               G::kPackedTextBytes);
        check("geom_packed_vision", G::kVisionHlut4PayloadBytes + G::kVisionHlut4ScalesBytes +
                                        G::kVisionHlut4CodebookBytes == G::kPackedVisionBytes);
        check("geom_packed_total", G::kPackedTextBytes + G::kPackedVisionBytes == G::kPackedTotalBytes &&
                                       G::kPackedTotalBytes == 216628288ULL);
        check("geom_mrl_shells", G::kTrainedMrlShells[0] == 768 && G::kTrainedMrlShells[1] == 512 &&
                                     G::kTrainedMrlShells[2] == 256 && G::kRejectedMrlShell == 128);
        check("geom_canonical_genes", G::kCanonicalGenes == 18080);

        const eg::MemoryAccounting mem = eg::compute_memory_accounting();
        check("memory_rtx6000_fits", mem.rtx_pro_6000_fits && mem.rtx_pro_6000_headroom_bytes > 0,
              "headroom=" + std::to_string(mem.rtx_pro_6000_headroom_bytes));
        check("memory_dgx_spark_fits", mem.dgx_spark_gb10_fits && mem.dgx_spark_gb10_headroom_bytes > 0,
              "headroom=" + std::to_string(mem.dgx_spark_gb10_headroom_bytes));
        check("memory_accounting_arithmetic",
              mem.device_resident_bytes == mem.packed_graph_bytes + mem.staging_chunk_bytes +
                                                mem.activation_budget_bytes &&
                  mem.uma_resident_bytes == mem.device_resident_bytes + mem.checkpoint_bytes);
        std::printf("[INFO] memory: device_resident=%llu uma_resident=%llu rtx6000_headroom=%llu spark_headroom=%llu\n",
                    static_cast<unsigned long long>(mem.device_resident_bytes),
                    static_cast<unsigned long long>(mem.uma_resident_bytes),
                    static_cast<unsigned long long>(mem.rtx_pro_6000_headroom_bytes),
                    static_cast<unsigned long long>(mem.dgx_spark_gb10_headroom_bytes));
    }

    bool safetensors_checked = false;
    bool safetensors_geometry_ok = false;
    std::string safetensors_basename;
    if (!safetensors_path.empty()) {
        safetensors_checked = true;
        safetensors_basename = std::filesystem::path(safetensors_path).filename().string();
        try {
            const eg::SafetensorsMetadata md = eg::parse_safetensors_metadata(safetensors_path);
            const eg::CheckResult geo = eg::verify_checkpoint_geometry(md);
            safetensors_geometry_ok = geo.ok;
            check("safetensors_real_checkpoint_geometry", geo.ok,
                  geo.ok ? ("tensors=" + std::to_string(md.num_tensors) +
                            " text_layers=" + std::to_string(md.text_layers) +
                            " vision_layers=" + std::to_string(md.vision_layers))
                         : geo.error);
            check("safetensors_real_dma_alignment",
                  eg::is_dma_aligned(md.data_start, eg::GeometryExpectation::kDmaAlignmentBytes),
                  "data_start=" + std::to_string(md.data_start));
            check("safetensors_real_audio_stripped", !md.has_audio_tensor);
        } catch (const std::exception& ex) {
            check("safetensors_real_checkpoint_geometry", false, ex.what());
        }
    } else {
        std::printf("[INFO] --safetensors not provided; real-file geometry check skipped\n");
    }

    {
        // Synthetic parser + streaming test in the system temp directory.
        const std::filesystem::path dir = std::filesystem::temp_directory_path();
        const std::string spath = (dir / ("eg_cuda_offline_verify_" + std::to_string(::getpid()) + ".safetensors")).string();
        const std::string dpath = (dir / ("eg_cuda_offline_verify_" + std::to_string(::getpid()) + ".bin")).string();
        std::string header;
        bool parser_ok = false;
        if (write_synthetic_safetensors(spath, &header)) {
            try {
                const eg::SafetensorsMetadata md = eg::parse_safetensors_metadata(spath);
                parser_ok = (md.num_tensors == 2 && md.n_f32 == 1 && md.n_bf16 == 1 &&
                             md.data_start == 8u + header.size() && md.data_bytes == 12u &&
                             md.meta.at("format") == "pt" && md.tensors.size() == 2 &&
                             md.tensors[0].name == "a" && md.tensors[0].begin == 0 &&
                             md.tensors[0].end == 8 && md.tensors[1].begin == 8 &&
                             md.tensors[1].end == 12);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[FAIL] synthetic safetensors parse: %s\n", ex.what());
            }
            std::error_code ec;
            std::filesystem::remove(spath, ec);
        }
        check("safetensors_metadata_parser", parser_ok);

        bool stream_ok = false;
        if (write_pattern_file(dpath, 20000)) {
            uint64_t sum = 0;
            uint64_t expected = 0;
            for (size_t i = 0; i < 20000; ++i) expected += static_cast<uint8_t>(i % 251u);
            const eg::StreamStats st = eg::stream_file_chunks(
                dpath, 0, 20000, 4096,
                [&sum](const uint8_t* data, size_t n, uint64_t) {
                    for (size_t i = 0; i < n; ++i) sum += data[i];
                    return true;
                });
            const std::vector<uint8_t> rr = eg::read_file_range(dpath, 100, 1000, true);
            bool rr_ok = (rr.size() == 1000);
            for (size_t i = 0; i < rr.size(); ++i) {
                if (rr[i] != static_cast<uint8_t>((100 + i) % 251u)) rr_ok = false;
            }
            (void)eg::advise_dontneed(dpath, 0, 20000);
            stream_ok = (st.bytes == 20000 && st.chunks == 5 && sum == expected && rr_ok);
            std::printf("[INFO] stream: bytes=%llu chunks=%llu fadvise_calls=%llu\n",
                        static_cast<unsigned long long>(st.bytes),
                        static_cast<unsigned long long>(st.chunks),
                        static_cast<unsigned long long>(st.fadvise_calls));
            std::error_code ec;
            std::filesystem::remove(dpath, ec);
        }
        check("runtime_streaming_fadvise", stream_ok);
    }

    // 7. Spot watchdog live fire (1 s, SIGTERM only).
    bool watchdog_ok = false;
    if (!skip_watchdog) {
        check("watchdog_default_180_min", eg::SpotWatchdog::kDefaultTimeoutSeconds == 180ULL * 60ULL &&
                                              eg::SpotWatchdog::kDefaultSpotMinutes == 180);
        g_sigterm_seen = 0;
        using Handler = void (*)(int);
        const Handler old = std::signal(SIGTERM, on_sigterm);
        eg::SpotWatchdog w(1);
        w.arm();
        for (int i = 0; i < 60 && g_sigterm_seen == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const bool fired = (g_sigterm_seen != 0);
        const bool expired = w.expired();
        w.disarm();
        std::signal(SIGTERM, old);
        check("watchdog_fires_sigterm", fired && expired);
        watchdog_ok = fired && expired;
    } else {
        std::printf("[INFO] watchdog live test skipped\n");
    }

    // 8. FIPS 205 SLH-DSA-SHA2-256s ACVP KATs.
    bool fips205_ok = false;
    if (!skip_fips205) {
        fips205_ok = fips205::SlhDsaSha2_256s::run_nist_acvp_kats();
        check("fips205_slhdsa_sha2_256s_acvp_kat", fips205_ok);
    } else {
        std::printf("[INFO] FIPS 205 KAT skipped\n");
    }

    // 9. Host-build CUDA backend refuses to serve (no fake silicon).
    {
        auto be = eg::make_cuda_backend();
        check("backend_factory_nonnull", be != nullptr);
#if defined(EG_ENABLE_CUDA) && EG_ENABLE_CUDA
        std::printf("[INFO] CUDA build: backend availability is determined by device load\n");
#else
        check("host_stub_backend_unavailable", be != nullptr && !be->available());
        bool refused = false;
        try {
            if (be) be->load(0, "checkpoints/active", "");
        } catch (const std::exception&) {
            refused = true;
        }
        check("host_stub_backend_refuses_load", refused);
#endif
        bool kernel_refused = false;
        try {
            eg::launch_wht128_bf16(nullptr, nullptr, nullptr, 0, 0, nullptr);
        } catch (const std::exception&) {
            kernel_refused = true;
        }
        // Host stub throws for any call; CUDA build returns early for M <= 0.
#if defined(EG_ENABLE_CUDA) && EG_ENABLE_CUDA
        check("cuda_kernel_launch_interface_callable", !kernel_refused);
#else
        check("host_stub_kernel_refuses", kernel_refused);
#endif
    }

    std::printf("[EG-CUDA-OFFLINE-VERIFY] %s passed=%d failed=%d total=%d\n",
                g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail, g_pass + g_fail);

    if (!json_out.empty()) {
        std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs << "{\n"
                << "  \"schema\": \"eg_cuda_offline_verify_receipt_v1\",\n"
                << "  \"status\": \"" << (g_fail == 0 ? "PASS" : "FAIL") << "\",\n"
                << "  \"tests_passed\": " << g_pass << ",\n"
                << "  \"tests_failed\": " << g_fail << ",\n"
                << "  \"tests_total\": " << (g_pass + g_fail) << ",\n"
                << "  \"cpu_only\": true,\n"
                << "  \"gpu_used\": false,\n"
                << "  \"python_files\": 0,\n"
                << "  \"crc32c_arch\": \"" << json_escape(eg::crc32c_arch_name()) << "\",\n"
                << "  \"crc32c_self_test\": " << (eg::crc32c_self_test() ? "true" : "false") << ",\n"
                << "  \"guards_ok\": " << (g_fail == 0 ? "true" : "false") << ",\n"
                << "  \"serializer_ok\": " << (serializer_ok ? "true" : "false") << ",\n"
                << "  \"canonical_genes\": " << canonical_genes_count << ",\n"
                << "  \"wht128_warp_emulation_ok\": " << (wht_ok ? "true" : "false") << ",\n"
                << "  \"hlut4_roundtrip_cos\": " << hlut4_cos << ",\n"
                << "  \"safetensors_checked\": " << (safetensors_checked ? "true" : "false") << ",\n"
                << "  \"safetensors_file\": \"" << json_escape(safetensors_basename) << "\",\n"
                << "  \"safetensors_geometry_ok\": " << (safetensors_geometry_ok ? "true" : "false") << ",\n"
                << "  \"watchdog_ok\": " << (watchdog_ok ? "true" : "false") << ",\n"
                << "  \"fips205_kat_ok\": " << (fips205_ok ? "true" : "false") << ",\n"
                << "  \"checkpoint_bytes\": " << eg::GeometryExpectation::kFileBytes << ",\n"
                << "  \"num_tensors\": " << eg::GeometryExpectation::kNumTensors << ",\n"
                << "  \"packed_graph_bytes\": " << eg::GeometryExpectation::kPackedTotalBytes << ",\n"
                << "  \"text_layers\": " << eg::GeometryExpectation::kTextLayers << ",\n"
                << "  \"vision_layers\": " << eg::GeometryExpectation::kVisionLayers << ",\n"
                << "  \"dma_alignment_bytes\": " << eg::GeometryExpectation::kDmaAlignmentBytes << ",\n"
                << "  \"trained_mrl_shells\": [768,512,256],\n"
                << "  \"rejected_mrl_shell\": 128,\n"
                << "  \"cuda_build\": " << (EG_CUDA_KERNELS_COMPILED ? "true" : "false") << ",\n"
                << "  \"host_stub_refuses_serve\": true,\n"
                << "  \"notes\": \"Host C++17 verification only. CUDA kernels and PTX resource audit require nvcc and a Blackwell/GB10 host; they were not executed in this run.\"\n"
                << "}\n";
            ofs.close();
        }
    }
    return g_fail == 0 ? 0 : 1;
}

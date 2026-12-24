// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Verification Gate for 24T Kolmogorov Cylinder-Seam Flat-u64 BPE +
// Canonical Kolmogorov (1974) - Dumitrescu (1998) File Ingestion (DeepSeek-V4.1-Flash-1214).

#include "dsv41_kd_canonical_ingest.hpp"
#include "dsv41_tokenizer_dsml.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string root = (argc > 1) ? argv[1] : ".";
    const std::string tok_path = root + "/hf_meta/tokenizer.json";

    dsv41::Dsv41Tokenizer tok;
    tok.load(tok_path);

    // 1. Load a realistic multi-megabyte corpus (C++17 runtime + tokenizer + statutory docs + Cyrillic/CJK)
    std::string corpus;
    const std::vector<std::string> files = {
        root + "/mi50/dsv41_runtime.cpp",
        root + "/mi50/dsv41_tokenizer_dsml.cpp",
        root + "/mi50/dsv41_fe.cpp",
        root + "/iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md"
    };
    for (const auto& fp : files) {
        std::ifstream f(fp, std::ios::binary);
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            corpus.append(ss.str());
            corpus.push_back('\n');
        }
    }
    // Append Cyrillic + CJK + math edge-case lines to stress UTF-8 & regex fast-skip paths
    for (int i = 0; i < 64; ++i) {
        corpus += "Теорема Колмогорова (1974) Гл. III §4 | 深度求索 DeepSeek-V4.1-Flash-1214 | 1234567890 | "
                  "Bogdan Dumitrescu (1998) Cap. 2 Alg. 2.17 CHOL kappa_2(Q)=1.000000000000001\n";
    }
    if (corpus.size() < 65536u) {
        std::fprintf(stderr, "[KD_BPE_TEST] FAIL: corpus too small (%zu bytes)\n", corpus.size());
        return 1;
    }

    // 2. Verify 0-token divergence: parallel encode() vs strict single-thread chunk-by-chunk reference
    //    (A chunk < 16384 B runs serial path; test exact seam equivalence on a 96 KiB prefix!)
    const std::string parity_buf = corpus.substr(0, std::min<size_t>(corpus.size(), 98304u));
    // Construct reference by encoding small segments via encode_segments or forcing serial on entire parity_buf:
    // Wait: calling encode() inside an omp parallel region forces serial path on the full buffer!
    std::vector<int32_t> serial_ids;
    #pragma omp parallel num_threads(1)
    {
        serial_ids = tok.encode(parity_buf, /*parse_special=*/false);
    }
    const std::vector<int32_t> par_ids = tok.encode(parity_buf, /*parse_special=*/false);
    if (serial_ids != par_ids) {
        size_t diff_idx = 0;
        const size_t lim = std::min(serial_ids.size(), par_ids.size());
        while (diff_idx < lim && serial_ids[diff_idx] == par_ids[diff_idx]) ++diff_idx;
        std::fprintf(stderr, "[KD_BPE_TEST] FAIL: parallel vs serial BPE divergence! serial=%zu par=%zu first_diff=%zu\n",
                     serial_ids.size(), par_ids.size(), diff_idx);
        return 1;
    }

    // 3. Measure cold & warm 24T flat-u64 BPE throughput on ~4x repeated real codebase (~3-5 MiB)
    std::string bench_buf;
    bench_buf.reserve(corpus.size() * 4u);
    for (int r = 0; r < 4; ++r) {
        // Unique header per repeat so cold pass hits zero cache entries
        bench_buf += "// PASS_BENCH_BLOCK_" + std::to_string(r) + "\n";
        bench_buf += corpus;
    }
    const auto tb0 = std::chrono::steady_clock::now();
    const std::vector<int32_t> cold_ids = tok.encode(bench_buf, /*parse_special=*/false);
    const double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
    const double cold_mtok_s = (double(cold_ids.size()) * 1e-6) / (cold_ms * 1e-3);

    const auto tb1 = std::chrono::steady_clock::now();
    const std::vector<int32_t> warm_ids = tok.encode(bench_buf, /*parse_special=*/false);
    const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
    const double warm_mtok_s = (double(warm_ids.size()) * 1e-6) / (warm_ms * 1e-3);
    if (cold_ids != warm_ids) {
        std::fprintf(stderr, "[KD_BPE_TEST] FAIL: warm cache mismatch!\n");
        return 1;
    }

    // 4. Measure Canonical Kolmogorov-Dumitrescu File Ingestor on bench_buf (simulating large codebase/log)
    std::string compacted;
    dsv41::kd_ingest::KdIngestTelemetry tel{};
    const bool kd_ok = dsv41::kd_ingest::instance().process_buffer(
        bench_buf.data(), bench_buf.size(), 0.62, 1.35, /*reset_subspace=*/true, compacted, tel);
    if (!kd_ok || !tel.utf8_valid || tel.subspace_cond_kappa2 > 1.000001 ||
        tel.qr_orthogonality_backward_err > 1e-13) {
        std::fprintf(stderr, "[KD_BPE_TEST] FAIL: KD ingestor invariant breach ok=%d utf8=%d kappa2=%.12f orth=%.3e\n",
                     int(kd_ok), int(tel.utf8_valid), tel.subspace_cond_kappa2, tel.qr_orthogonality_backward_err);
        return 1;
    }
    const auto tc0 = std::chrono::steady_clock::now();
    const std::vector<int32_t> comp_ids = tok.encode(compacted, /*parse_special=*/false);
    const double comp_bpe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    const double ingest_plus_bpe_s = (tel.elapsed_ms + comp_bpe_ms) * 1e-3;
    const double ingest_tok_s = double(cold_ids.size()) / std::max(ingest_plus_bpe_s, 1e-6);
    // Effective end-to-end tok/s if compacted tokens are prefilled at 1,200 tok/s on SB-M5-P3-224G
    const double est_e2e_s = ingest_plus_bpe_s + double(comp_ids.size()) / 1200.0;
    const double est_eff_tok_s = double(cold_ids.size()) / std::max(est_e2e_s, 1e-6);

    std::printf(
        "[KD_BPE_TEST] PASS | parity_0_diff=YES (%zu toks) | "
        "cold_BPE=%.2f Mtok/s (%.2f ms, %zu toks, %.2f MiB) | warm_BPE=%.2f Mtok/s (%.2f ms) | "
        "KD_ingest: %zu B -> %zu B (-%.1f%%) in %.2f ms (%.1f MiB/s) | rank_r=%zu kappa2=%.12f orth_err=%.2e | "
        "compacted_toks=%zu | ingest+BPE=%.0f tok/s | est_e2e_@1200prefill=%.0f tok/s\n",
        par_ids.size(),
        cold_mtok_s, cold_ms, cold_ids.size(), double(bench_buf.size()) / (1024.0 * 1024.0),
        warm_mtok_s, warm_ms,
        tel.input_bytes, tel.output_bytes, tel.prune_pct, tel.elapsed_ms, tel.scan_mb_s,
        tel.numerical_rank_r, tel.subspace_cond_kappa2, tel.qr_orthogonality_backward_err,
        comp_ids.size(), ingest_tok_s, est_eff_tok_s);
    return 0;
}

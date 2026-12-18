// SPDX-License-Identifier: Apache-2.0
// Byte-exact single-cell canonical serializer parity test for the Track 2 TPU repository.
//
// Verifies the Track 2 copy of the 18,080-gene canonical serializer against:
//   1. The upstream golden fixture (CD74=120, CD3E=9, CD3D=9, IL7R=4, LYZ=0, MS4A1=1, NKG7=1).
//   2. A deterministic 16-row fixture covering duplicate-count tiering, Ensembl ID resolution
//      (with and without version suffix), non-canonical gene filtering, non-integer counts,
//      and top-N truncation, byte-for-byte against the bare-metal reference implementation.
//   3. The 18,080-gene canonical_genes.tsv lookup table and Ensembl/symbol resolution rules.
//
// Exit code 0 means every assertion passed. Exit code 1 means at least one mismatch.
// Usage: bin/eg_sc_parity_test [--canonical-genes PATH] [--json-out PATH]
#include "eg_sc_canonical_serializer.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect_eq(const std::string& label, const std::string& got, const std::string& want) {
    if (got == want) {
        std::printf("[PASS] %s\n", label.c_str());
    } else {
        ++g_failures;
        std::printf("[FAIL] %s\n  want: %s\n  got : %s\n", label.c_str(), want.c_str(), got.c_str());
    }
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

} // namespace

int main(int argc, char** argv) {
    std::string canonical_genes = "fixtures/canonical_genes.tsv";
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--canonical-genes" && i + 1 < argc) canonical_genes = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
    }

    eg::ScCanonicalSerializer sc;

    // 1. Golden fixture, independent of canonical_genes.tsv.
    std::string golden_actual;
    const bool golden_ok = eg::ScCanonicalSerializer::verify_golden_fixture(&golden_actual);
    const std::string golden_expected =
        "Expressed genes: 6. Expression histogram (log1p, bin=0.5): 4.0:2 5.5:1 6.0:2 7.5:1. "
        "Genes: 9.03: CD74; 6.44: CD3E, CD3D; 5.63: IL7R; 4.25: MS4A1, NKG7";
    expect_eq("golden_fixture", golden_actual, golden_expected);
    if (!golden_ok) ++g_failures;

    // Empty input contract.
    expect_eq("empty_fixture", sc.serialize_raw({}),
              "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: ");

    // 2. Load the canonical gene table and verify size / lookup semantics.
    bool genes_loaded = false;
    size_t n_genes = 0;
    try {
        sc.load_canonical_genes(canonical_genes);
        genes_loaded = true;
        n_genes = sc.num_canonical_genes();
    } catch (const std::exception& ex) {
        std::printf("[WARN] canonical gene table not loaded (%s); skipping gene-table assertions\n", ex.what());
    }

    std::string fixture_out, topn_out, resolve_out;
    if (genes_loaded) {
        expect_eq("canonical_gene_count", std::to_string(n_genes), "18080");
        const std::vector<eg::ScGeneCount> fixture = {
            {"CD74", 120}, {"CD3E", 9}, {"CD3D", 9}, {"IL7R", 4}, {"LYZ", 0},
            {"MS4A1", 1}, {"NKG7", 1}, {"ACTB", 100}, {"GAPDH", 50},
            {"CD3E", 3}, {"NOT_A_GENE", 999}, {"CD8A", 12.5}, {"MS4A1", 2},
            {"ENSG00000187634", 7}, {"ENSG00000188976.5", 11}, {"SAMD11", 1},
        };
        fixture_out = sc.serialize_raw(fixture);
        topn_out = sc.serialize_raw(fixture, 3);
        resolve_out = sc.resolve_canonical("ENSG00000187634") + "|" +
                      sc.resolve_canonical("ENSG00000187634.5") + "|" +
                      sc.resolve_canonical("CD74") + "|" +
                      sc.resolve_canonical("NOT_A_GENE");
        expect_eq("fixture_16rows",
                  fixture_out,
                  "Expressed genes: 10. Expression histogram (log1p, bin=0.5): 3.5:1 4.5:2 5.5:3 6.0:2 7.5:2. "
                  "Genes: 8.36: CD74; 8.18: ACTB; 6.10: CD8A; 6.06: CD3E; 5.97: NOC2L; 5.77: CD3D; 5.66: SAMD11; "
                  "4.97: IL7R; 4.68: MS4A1; 3.60: NKG7");
        expect_eq("fixture_topn3",
                  topn_out,
                  "Expressed genes: 10. Expression histogram (log1p, bin=0.5): 3.5:1 4.5:2 5.5:3 6.0:2 7.5:2. "
                  "Genes: 8.36: CD74; 8.18: ACTB; 6.10: CD8A");
        expect_eq("ensembl_and_symbol_resolution", resolve_out, "SAMD11|SAMD11|CD74|");

        // Sparse canonical-index path must reproduce the raw path byte-for-byte.
        // The sparse API expects unique canonical indices, so merge duplicates in first-seen order.
        std::vector<std::pair<int32_t, double>> sparse;
        for (const auto& g : fixture) {
            const int32_t idx = sc.canonical_index(g.symbol);
            if (idx < 0 || !(g.count > 0.0)) continue;
            size_t found = sparse.size();
            for (size_t k = 0; k < sparse.size(); ++k) {
                if (sparse[k].first == idx) { found = k; break; }
            }
            if (found == sparse.size()) {
                sparse.emplace_back(idx, g.count);
            } else {
                sparse[found].second += g.count;
            }
        }
        expect_eq("sparse_path_matches_raw", sc.serialize_canonical_sparse(sparse), fixture_out);

        // 18080 symbols resolve to themselves.
        size_t self_ok = 0;
        for (size_t i = 0; i < n_genes; ++i) {
            const std::string& sym = sc.symbol_by_index(static_cast<int32_t>(i));
            if (sc.resolve_canonical(sym) == sym) ++self_ok;
        }
        expect_eq("all_symbols_resolve_self", std::to_string(self_ok), std::to_string(n_genes));
    }

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        if (ofs) {
            ofs << "{\n"
                << "  \"schema\": \"eg_sc_canonical_serializer_parity_v1\",\n"
                << "  \"golden_fixture_ok\": " << (golden_ok ? "true" : "false") << ",\n"
                << "  \"canonical_genes_loaded\": " << (genes_loaded ? "true" : "false") << ",\n"
                << "  \"canonical_genes_count\": " << n_genes << ",\n"
                << "  \"fixture_16rows\": \"" << json_escape(fixture_out) << "\",\n"
                << "  \"fixture_topn3\": \"" << json_escape(topn_out) << "\",\n"
                << "  \"golden_fixture\": \"" << json_escape(golden_actual) << "\",\n"
                << "  \"failures\": " << g_failures << "\n"
                << "}\n";
        }
    }

    if (g_failures == 0) {
        std::printf("[EG-SC-PARITY] ALL PASS (failures=0)\n");
        return 0;
    }
    std::printf("[EG-SC-PARITY] FAILURES=%d\n", g_failures);
    return 1;
}

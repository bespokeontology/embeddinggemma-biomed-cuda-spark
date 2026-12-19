// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Single-Cell Transcriptome Serializer for google/embeddinggemma-biomed
// Matches upstream canonical_genes.tsv (18,080 HGNC symbols), norm10k + log1p, 16-bin histogram,
// and top-2048 2-decimal expression tiers byte-for-byte.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace eg {

struct ScGeneCount {
    std::string symbol;
    double count = 0.0;
};

class ScCanonicalSerializer {
public:
    static constexpr double kTargetSum = 10000.0;
    static constexpr int kDefaultTopNGenes = 2048;
    static constexpr float kBinWidth = 0.5f;
    static constexpr int kNumBins = 16;

    // Load upstream canonical_genes.tsv (canonical_id \t canonical_symbol)
    void load_canonical_genes(const std::string& tsv_path);

    size_t num_canonical_genes() const noexcept { return canonical_symbols_.size(); }

    // Resolve an Ensembl gene ID (with or without .version) or HGNC gene symbol to canonical HGNC symbol.
    // Returns empty string if not in the 18,080 canonical training gene set.
    std::string resolve_canonical(const std::string& gene_id_or_symbol) const;

    // Resolve with separate Ensembl ID and symbol columns (preferring ID match, then symbol match).
    std::string resolve_canonical_pair(const std::string& ensembl_id, const std::string& symbol) const;

    // Filter raw counts to the 18,080 canonical genes (summing duplicates if any) and serialize to exact text.
    std::string serialize_raw(const std::vector<ScGeneCount>& raw_genes,
                              int top_n_genes = kDefaultTopNGenes) const;

    // Fast path when indices have already been mapped to canonical_idx (0..18079).
    // Preserves input order on equal-count ties (std::stable_sort).
    std::string serialize_canonical_sparse(const std::vector<std::pair<int32_t, double>>& canon_counts,
                                           int top_n_genes = kDefaultTopNGenes) const;

    // Lookup canonical index (0..N-1) or -1 if non-canonical.
    int32_t canonical_index(const std::string& gene_id_or_symbol) const;
    int32_t canonical_index_pair(const std::string& ensembl_id, const std::string& symbol) const;
    const std::string& symbol_by_index(int32_t idx) const { return idx_to_symbol_.at(static_cast<size_t>(idx)); }

    // Self-test against upstream golden fixture (CD74=120, CD3E=9, CD3D=9, IL7R=4, LYZ=0, MS4A1=1, NKG7=1).
    static bool verify_golden_fixture(std::string* actual_out = nullptr);

private:
    std::vector<std::string> idx_to_symbol_;
    std::unordered_map<std::string, int32_t> id_to_idx_;
    std::unordered_map<std::string, int32_t> sym_to_idx_;
    std::unordered_set<std::string> canonical_symbols_;
};

} // namespace eg

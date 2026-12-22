// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Single-Cell Transcriptome Serializer for google/embeddinggemma-biomed
#include "eg_sc_canonical_serializer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace eg {
namespace {

std::string strip_ensembl_version(const std::string& id) {
    const size_t dot = id.find('.');
    if (dot != std::string::npos && id.rfind("ENSG", 0) == 0) {
        return id.substr(0, dot);
    }
    return id;
}

std::string trim_cr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

std::string format_tiers_impl(const std::vector<std::pair<std::string, double>>& expressed,
                              int top_n_genes) {
    if (expressed.empty()) {
        return "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: ";
    }

    // Exact FP64 Kahan sum for library total over canonical expressed genes.
    double total = 0.0;
    double comp = 0.0;
    for (const auto& kv : expressed) {
        double y = kv.second - comp;
        double t = total + y;
        comp = (t - total) - y;
        total = t;
    }
    if (total <= 0.0) {
        return "Expressed genes: 0. Expression histogram (log1p, bin=0.5): . Genes: ";
    }

    // Stable sort descending by raw count (preserves input order on exact ties).
    std::vector<size_t> order(expressed.size());
    for (size_t i = 0; i < expressed.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return expressed[a].second > expressed[b].second;
    });

    // Group into equal-count tiers and accumulate 16-bin histogram over ALL expressed genes.
    struct Tier {
        float val_f32 = 0.0f;
        int repeat = 0;
        std::vector<std::string> names;
    };
    std::vector<Tier> tiers;
    tiers.reserve(std::min<size_t>(expressed.size(), 1024));
    std::array<int, ScCanonicalSerializer::kNumBins> bin_counts{};

    double prev_count = -1.0;
    int emitted = 0;
    for (size_t idx : order) {
        const auto& kv = expressed[idx];
        const double cnt = kv.second;
        if (tiers.empty() || cnt != prev_count) {
            const float v32 = static_cast<float>(std::log1p((cnt / total) * ScCanonicalSerializer::kTargetSum));
            tiers.push_back({v32, 1, {}});
            prev_count = cnt;
        } else {
            tiers.back().repeat += 1;
        }
        const float v32 = tiers.back().val_f32;
        int bi = static_cast<int>(std::floor(v32 / ScCanonicalSerializer::kBinWidth));
        if (bi < 0) bi = 0;
        if (bi >= ScCanonicalSerializer::kNumBins) bi = ScCanonicalSerializer::kNumBins - 1;
        bin_counts[static_cast<size_t>(bi)] += 1;

        if (emitted < top_n_genes) {
            tiers.back().names.push_back(kv.first);
            ++emitted;
        }
    }

    std::string out;
    out.reserve(static_cast<size_t>(emitted) * 10 + 256);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "Expressed genes: %zu. Expression histogram (log1p, bin=0.5): ",
                  expressed.size());
    out.append(buf);

    bool first_bin = true;
    for (int b = 0; b < ScCanonicalSerializer::kNumBins; ++b) {
        if (bin_counts[static_cast<size_t>(b)] > 0) {
            if (!first_bin) out.push_back(' ');
            first_bin = false;
            std::snprintf(buf, sizeof(buf), "%.1f:%d", b * ScCanonicalSerializer::kBinWidth,
                          bin_counts[static_cast<size_t>(b)]);
            out.append(buf);
        }
    }
    out.append(". Genes: ");

    bool first_tier = true;
    for (const auto& t : tiers) {
        if (t.names.empty()) continue;
        if (!first_tier) out.append("; ");
        first_tier = false;
        std::snprintf(buf, sizeof(buf), "%.2f: ", static_cast<double>(t.val_f32));
        out.append(buf);
        for (size_t k = 0; k < t.names.size(); ++k) {
            if (k > 0) out.append(", ");
            out.append(t.names[k]);
        }
    }
    return out;
}

} // namespace

void ScCanonicalSerializer::load_canonical_genes(const std::string& tsv_path) {
    std::ifstream f(tsv_path);
    if (!f) throw std::runtime_error("Failed to open canonical_genes.tsv: " + tsv_path);
    idx_to_symbol_.clear();
    id_to_idx_.clear();
    sym_to_idx_.clear();
    canonical_symbols_.clear();

    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        line = trim_cr(line);
        if (line.empty()) continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string cid = trim_cr(line.substr(0, tab));
        std::string csym = trim_cr(line.substr(tab + 1));
        if (first && (cid == "canonical_id" || csym == "canonical_symbol")) {
            first = false;
            continue;
        }
        first = false;
        if (csym.empty()) continue;
        int32_t idx = -1;
        auto sit = sym_to_idx_.find(csym);
        if (sit == sym_to_idx_.end()) {
            idx = static_cast<int32_t>(idx_to_symbol_.size());
            idx_to_symbol_.push_back(csym);
            sym_to_idx_[csym] = idx;
            canonical_symbols_.insert(csym);
        } else {
            idx = sit->second;
        }
        if (!cid.empty()) {
            id_to_idx_[strip_ensembl_version(cid)] = idx;
        }
    }
    if (idx_to_symbol_.empty()) {
        throw std::runtime_error("No canonical genes loaded from: " + tsv_path);
    }
}

int32_t ScCanonicalSerializer::canonical_index(const std::string& gene_id_or_symbol) const {
    if (gene_id_or_symbol.empty()) return -1;
    auto it = sym_to_idx_.find(gene_id_or_symbol);
    if (it != sym_to_idx_.end()) return it->second;
    const std::string stripped = strip_ensembl_version(gene_id_or_symbol);
    auto idit = id_to_idx_.find(stripped);
    if (idit != id_to_idx_.end()) return idit->second;
    return -1;
}

int32_t ScCanonicalSerializer::canonical_index_pair(const std::string& ensembl_id,
                                                    const std::string& symbol) const {
    if (!ensembl_id.empty()) {
        auto idit = id_to_idx_.find(strip_ensembl_version(ensembl_id));
        if (idit != id_to_idx_.end()) return idit->second;
    }
    if (!symbol.empty()) {
        auto sit = sym_to_idx_.find(symbol);
        if (sit != sym_to_idx_.end()) return sit->second;
    }
    return -1;
}

std::string ScCanonicalSerializer::resolve_canonical(const std::string& gene_id_or_symbol) const {
    int32_t idx = canonical_index(gene_id_or_symbol);
    return (idx >= 0) ? idx_to_symbol_[static_cast<size_t>(idx)] : std::string();
}

std::string ScCanonicalSerializer::resolve_canonical_pair(const std::string& ensembl_id,
                                                          const std::string& symbol) const {
    int32_t idx = canonical_index_pair(ensembl_id, symbol);
    return (idx >= 0) ? idx_to_symbol_[static_cast<size_t>(idx)] : std::string();
}

std::string ScCanonicalSerializer::serialize_raw(const std::vector<ScGeneCount>& raw_genes,
                                                 int top_n_genes) const {
    const bool filter_canon = !idx_to_symbol_.empty();
    std::vector<std::pair<std::string, double>> expressed;
    expressed.reserve(raw_genes.size());
    std::unordered_map<std::string, size_t> seen;
    seen.reserve(raw_genes.size() * 2);

    for (const auto& g : raw_genes) {
        if (!(g.count > 0.0) || g.symbol.empty()) continue;
        std::string sym = filter_canon ? resolve_canonical(g.symbol) : g.symbol;
        if (sym.empty()) continue;
        auto it = seen.find(sym);
        if (it == seen.end()) {
            seen[sym] = expressed.size();
            expressed.emplace_back(std::move(sym), g.count);
        } else {
            expressed[it->second].second += g.count;
        }
    }
    return format_tiers_impl(expressed, top_n_genes);
}

std::string ScCanonicalSerializer::serialize_canonical_sparse(
    const std::vector<std::pair<int32_t, double>>& canon_counts,
    int top_n_genes) const {
    std::vector<std::pair<std::string, double>> expressed;
    expressed.reserve(canon_counts.size());
    for (const auto& kv : canon_counts) {
        if (kv.first >= 0 && static_cast<size_t>(kv.first) < idx_to_symbol_.size() && kv.second > 0.0) {
            expressed.emplace_back(idx_to_symbol_[static_cast<size_t>(kv.first)], kv.second);
        }
    }
    return format_tiers_impl(expressed, top_n_genes);
}

bool ScCanonicalSerializer::verify_golden_fixture(std::string* actual_out) {
    const std::vector<ScGeneCount> golden = {
        {"CD74", 120.0}, {"CD3E", 9.0}, {"CD3D", 9.0}, {"IL7R", 4.0},
        {"LYZ", 0.0}, {"MS4A1", 1.0}, {"NKG7", 1.0}
    };
    const std::string expected =
        "Expressed genes: 6. Expression histogram (log1p, bin=0.5): 4.0:2 5.5:1 6.0:2 7.5:1. "
        "Genes: 9.03: CD74; 6.44: CD3E, CD3D; 5.63: IL7R; 4.25: MS4A1, NKG7";
    ScCanonicalSerializer s;
    const std::string actual = s.serialize_raw(golden, kDefaultTopNGenes);
    if (actual_out) *actual_out = actual;
    return actual == expected;
}

} // namespace eg

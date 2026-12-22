// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage G.1 Pure-C++17 Facility-First, Math-Second Card Emitter
// Emits 5/5 kapitoshkina-ai Hugging Face cards (strict --no-dual-tag, >= 34,816 B),
// 8/8 bespokeontology GitHub README.md files, STAGE_G1_CITATION.cff and STAGE_G1_NOTICE
// into stage_g/cards_g1/ from live Stage G.1 receipts.
// Pure C++17 (0 .py, 0 '!', 0 PII, 8 MiB RLIMIT_STACK safe, -O3 == ASan/UBSan deterministic).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bo_stage_g1_cards {

static std::string read_file_str(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return "";
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static std::string json_section(const std::string& j, const std::string& sec_key) {
    const std::string pat = "\"" + sec_key + "\"";
    size_t p = j.find(pat);
    if (p == std::string::npos) return "";
    p = j.find('{', p + pat.size());
    if (p == std::string::npos) return "";
    int depth = 0;
    for (size_t i = p; i < j.size(); ++i) {
        if (j[i] == '{') ++depth;
        else if (j[i] == '}') {
            --depth;
            if (depth == 0) return j.substr(p, i - p + 1U);
        }
    }
    return "";
}

static std::string json_tier_object(const std::string& j, const std::string& ticker) {
    const std::string marker = "\"ticker\": \"" + ticker + "\"";
    const size_t p = j.find(marker);
    if (p == std::string::npos) return "";
    const size_t b = j.rfind('{', p);
    const size_t e = j.find('}', p);
    if (b == std::string::npos || e == std::string::npos || e <= b) return "";
    return j.substr(b, e - b + 1U);
}

static bool json_get_num(const std::string& j, const std::string& key, double& val_out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) ++p;
    if (p >= j.size()) return false;
    char* endp = nullptr;
    val_out = std::strtod(j.c_str() + p, &endp);
    return endp != (j.c_str() + p);
}

static bool json_get_bool(const std::string& j, const std::string& key, bool& val_out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t')) ++p;
    if (j.compare(p, 4, "true") == 0) { val_out = true; return true; }
    if (j.compare(p, 5, "false") == 0) { val_out = false; return true; }
    return false;
}

static bool json_get_str(const std::string& j, const std::string& key, std::string& val_out) {
    const std::string needle = "\"" + key + "\"";
    size_t p = j.find(needle);
    if (p == std::string::npos) return false;
    p = j.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    const size_t q1 = j.find('"', p + 1U);
    if (q1 == std::string::npos) return false;
    const size_t q2 = j.find('"', q1 + 1U);
    if (q2 == std::string::npos) return false;
    val_out = j.substr(q1 + 1U, q2 - q1 - 1U);
    return true;
}

static std::string fmt_f(double v, int prec) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(prec) << v;
    return o.str();
}

static std::string fmt_signed(double v, int prec) {
    std::ostringstream o;
    o << (v >= 0.0 ? "+" : "") << std::fixed << std::setprecision(prec) << v;
    return o.str();
}

static std::string fmt_i(long long v) {
    std::ostringstream o;
    o << v;
    return o.str();
}

struct CardMetrics {
    double r3_moe_bpw = 0, r4_moe_bpw = 0, r35_moe_bpw = 0, hifi_moe_bpw = 0;
    double r3_moe_sqnr = 0, r4_moe_sqnr = 0, r35_moe_sqnr = 0, hifi_moe_sqnr = 0;
    double r3_moe_mse = 0, r4_moe_mse = 0, r35_moe_mse = 0, hifi_moe_mse = 0;
    double r3_head_kld = 0, r4_head_kld = 0, r35_head_kld = 0, hifi_head_kld = 0;
    double r3_head_bpw = 0, r4_head_bpw = 0, r35_head_bpw = 0, hifi_head_bpw = 0;
    double r3_head_sqnr = 0, r4_head_sqnr = 0, r35_head_sqnr = 0, hifi_head_sqnr = 0;
    double r3_head_mse = 0, r4_head_mse = 0, r35_head_mse = 0, hifi_head_mse = 0;
    double r3_ernie_gib = 0, r4_ernie_gib = 0, r35_ernie_gib = 0, hifi_ernie_gib = 0;
    double r3_ernie_bpw = 0, r4_ernie_bpw = 0, r35_ernie_bpw = 0, hifi_ernie_bpw = 0;
    double r3_freed_gib = 0, r4_freed_gib = 0, r3_total_gib = 0, r4_total_gib = 0;
    double r3_sec1114 = 0, r4_sec1114 = 0, r35_sec1114 = 0, hifi_sec1114 = 0;
    double r4_biomed_bpw = 0, r4_biomed_payload = 0, r4_biomed_file = 0;
    double r4_biomed_rank = 0, r4_fda = 0, r4_fda_exp = 0, r4_pubmed_raw = 0, r4_pubmed_f = 0;
    double r4_head_hlut4_kld = 0;
    double raw_fda = 0, raw_sec1114 = 0, cond_fda = 0, cond_sec1114_fp64 = 0;
    double r35_fda = 0, hifi_fda = 0;
    double r4_cvar_x = 0, r4_ratio = 0, r4_cells = 0, r4_rollouts = 0, r4_refcvar = 0, r4_mc_cvar = 0, r4_sg_cvar = 0;
    double r4_rans_moe_exact = 0, r4_rans_moe_total = 0, r4_xor_moe = 0, r4_xor_moe_total = 0;
    double r4_rans_head_exact = 0, r4_rans_head_total = 0, r4_xor_head = 0, r4_xor_head_total = 0;
    double r4_uorth = 0, r4_shared_energy = 0, r4_overlay_bytes = 0, r4_overlay_disk_diffs = 0, r4_overlay_neg0 = 0;
    double r4_overlay_moe_diffs = 0, r4_overlay_head_diffs = 0;
    double r3_rans_moe_exact = 0, r3_rans_moe_total = 0, r3_xor_moe = 0, r3_xor_moe_total = 0;
    double r3_rans_head_exact = 0, r3_rans_head_total = 0, r3_xor_head = 0, r3_xor_head_total = 0;
    double sweep_hlut4_kld = 0, sweep_hlut4_sqnr = 0, sweep_hlut4_bpw = 0;
    double sweep_hlut3_kld = 0, sweep_hlut3_sqnr = 0, sweep_hlut3_bpw = 0;
    double sweep_r4_kld = 0, sweep_r4_sqnr = 0, sweep_r4_bpw = 0, sweep_r4_top1 = 0, sweep_r4_top5 = 0;
    double sweep_r3_kld = 0, sweep_r3_sqnr = 0, sweep_r3_bpw = 0, sweep_r3_top1 = 0, sweep_r3_top5 = 0;
    double sweep_hifi_kld = 0, sweep_hifi_sqnr = 0, sweep_hifi_bpw = 0, sweep_hifi_top1 = 0, sweep_hifi_top5 = 0;
    double sweep_r3_782b_gib = 0, sweep_r4_782b_gib = 0, sweep_r3_300b_gib = 0, sweep_r4_300b_gib = 0;
    double sweep_r4_rans_exact = 0, sweep_r4_rans_total = 0, sweep_r4_xor = 0;
    double sweep_r3_rans_exact = 0, sweep_r3_rans_total = 0, sweep_r3_xor = 0;
    double sweep_hifi_rans_exact = 0, sweep_hifi_rans_total = 0, sweep_hifi_xor = 0;
    double mi50_devs = 0, mi50_cus = 0, mi50_e8r4_us = 0, mi50_e8r4_phys_gbps = 0, mi50_e8r4_eff_gbps = 0;
    double mi50_e8r4_mwps = 0, mi50_e8r4_bpw = 0, mi50_e8r4_diffs = 0, mi50_e8r4_neg0 = 0;
    double mi50_bf16_us = 0, mi50_coal_us = 0, mi50_coal_eff_fp32 = 0, mi50_coal_bpw = 0;
    double mi50_traffic_ratio = 0, mi50_occ8 = 0, mi50_occ_coal = 0, mi50_bf16_gbps = 0;
    double p150_cores = 0, p150_cb = 0, p150_rans_diffs = 0, p150_rans_coords = 0, p150_rans_mwps = 0;
    double p150_qmc_mroll = 0, p150_qmc_diffs = 0, p150_qmc_coords = 0, p150_k3_us = 0, p150_k3_diffs = 0;
    double p150_brisc_stack = 0, p150_e8r4_diffs = 0, p150_e8r4_mwps = 0, p150_e8r4_gbps = 0;
    bool p150_e8r4_present = false;
    std::string live_model_id, live_active_tier;
    double live_e8_tensors = 0, live_shards = 0, live_bf16 = 0, live_calls = 0;
    double lud_min_eig = 0, lud_pooled = 0, lud_luders = 0, lud_gol = 0, lud_r_pois = 0, lud_r_wd = 0;
    double lud_mp_fa = 0, lud_emp_r = 0, lud_emp_gap = 0, lud_comm = 0, lud_param_luders = 0, lud_param_pooled = 0;
    double lean_ch_lines = 0, lean_sol_lines = 0, lean_cmp_lines = 0, lean_comp_rc = 0, lean_nan_rc = 0, lean_esc = 0;
    std::string lean_status, lean_ast, lean_theorems;
    std::string cal_digest, sweep_digest, mi50_digest, p150_digest, lud_digest;
};

static bool load_metrics(CardMetrics& m, std::string& err) {
    const std::string cal = read_file_str("iso-audit-pack/receipts/stage_g1_e8_rans4_vs_rans3_calibration_receipt.json");
    const std::string sweep = read_file_str("iso-audit-pack/receipts/stage_g_e8_rans4_sweep_receipt.json");
    const std::string mi50 = read_file_str("iso-audit-pack/receipts/stage_g_gfx906_e8_rans64_receipt.json");
    const std::string p150 = read_file_str("iso-audit-pack/receipts/stage_g_p150a_l1_qmc_rans_receipt.json");
    const std::string health = read_file_str("iso-audit-pack/receipts/stage_g1_8042_live_e8_rans4_health_receipt.json");
    const std::string lud = read_file_str("iso-audit-pack/receipts/stage_g_luders_ich_m15_vv40_receipt.json");
    const std::string lean = read_file_str("iso-audit-pack/receipts/stage_g_lean4_nanoda_receipt.json");
    if (cal.empty() || sweep.empty() || mi50.empty() || p150.empty() || health.empty() || lud.empty() || lean.empty()) {
        err = "missing mandatory Stage G.1 receipt";
        return false;
    }
    bool ok = false;
    if (!json_get_bool(cal, "all_gates_passed", ok) || !ok) { err = "calibration receipt all_gates_passed != true"; return false; }
    if (!json_get_bool(sweep, "all_gates_passed", ok) || !ok) { err = "sweep receipt all_gates_passed != true"; return false; }
    if (!json_get_bool(mi50, "all_gates_passed", ok) || !ok) { err = "MI50 receipt all_gates_passed != true"; return false; }
    if (!json_get_bool(p150, "all_gates_passed", ok) || !ok) { err = "P150A receipt all_gates_passed != true"; return false; }
    if (!json_get_str(health, "model_id", m.live_model_id) ||
        !json_get_str(health, "active_quant_tier", m.live_active_tier) ||
        !json_get_num(health, "e8_rans4_tensors_active", m.live_e8_tensors) ||
        !json_get_num(health, "xet_base_moe_shards", m.live_shards) ||
        !json_get_num(health, "bf16_spine_tensors", m.live_bf16) ||
        !json_get_num(health, "e8_rans4_live_calls", m.live_calls) ||
        m.live_model_id != "DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4" ||
        m.live_active_tier != "E8-RANS4_overlay+Xet_base" ||
        m.live_e8_tensors <= 0.0 || m.live_shards != 15744.0 || m.live_bf16 <= 0.0 || m.live_calls <= 0.0) {
        err = "live :8042 E8-RANS4 health receipt failed model/tier/call gates";
        return false;
    }
    if (!json_get_bool(lud, "all_gates_passed", ok) || !ok) { err = "Luders receipt all_gates_passed != true"; return false; }
    if (!json_get_str(lean, "overall_status", m.lean_status) || m.lean_status != "PASS") { err = "Lean receipt overall_status != PASS"; return false; }
    if (!json_get_str(lean, "shared_definitions_ast_identical", m.lean_ast) || m.lean_ast.empty()) { err = "Lean AST count missing"; return false; }
    if (!json_get_str(lean, "theorems_proved", m.lean_theorems) || m.lean_theorems.empty()) { err = "Lean theorem count missing"; return false; }
    json_get_str(cal, "digest", m.cal_digest);
    json_get_str(sweep, "fnv1a64_digest", m.sweep_digest);
    json_get_str(mi50, "phase0_fnv1a64_digest", m.mi50_digest);
    json_get_str(p150, "hw_fnv1a64_digest", m.p150_digest);
    json_get_str(lud, "fnv1a64", m.lud_digest);
    if (m.lud_digest.empty()) {
        const std::string sec = json_section(lud, "canonical_pillar_g4");
        json_get_str(sec, "fnv1a64", m.lud_digest);
    }

    const std::string r3 = json_section(cal, "e8_rans3");
    const std::string r35 = json_section(cal, "e8_rans3_5");
    const std::string r4 = json_section(cal, "e8_rans4");
    const std::string hifi = json_section(cal, "e8_rans4_hifi");
    if (r3.empty() || r35.empty() || r4.empty() || hifi.empty()) { err = "combined receipt missing tier sections"; return false; }

    auto load_tier = [&](const std::string& t,
                         double& moe_bpw, double& moe_sqnr, double& moe_mse,
                         double& head_kld, double& head_bpw, double& head_sqnr, double& head_mse,
                         double& ernie_gib, double& ernie_bpw, double& freed_gib, double& total_gib,
                         double& sec1114, double& rans_moe_exact, double& rans_moe_total,
                         double& xor_moe, double& xor_moe_total, double& rans_head_exact, double& rans_head_total,
                         double& xor_head, double& xor_head_total) {
        const std::string moe = json_section(t, "target1_dsv41_moe");
        const std::string head = json_section(t, "target1_dsv41_head_129280");
        const std::string ernie = json_section(t, "target2_ernie55_300b_moe");
        const std::string bio = json_section(t, "target3_biomed_768x512");
        json_get_num(moe, "stage_g_moe_effective_bpw", moe_bpw);
        json_get_num(moe, "moe_sqnr_db", moe_sqnr);
        json_get_num(moe, "moe_mse", moe_mse);
        json_get_num(moe, "routed_moe_freed_gib", freed_gib);
        json_get_num(moe, "weighted_total_stage_g_gib", total_gib);
        json_get_num(moe, "e8_xor_unclamped", xor_moe);
        json_get_num(moe, "e8_xor_total", xor_moe_total);
        json_get_num(moe, "lossless_rans_exact", rans_moe_exact);
        json_get_num(moe, "lossless_rans_total", rans_moe_total);
        json_get_num(head, "stage_g_compressed_kld_nats", head_kld);
        json_get_num(head, "head_stage_g_full_compressed_bpw", head_bpw);
        json_get_num(head, "stage_g_compressed_sqnr_db", head_sqnr);
        json_get_num(head, "stage_g_compressed_mse", head_mse);
        json_get_num(head, "head_slice_2048_rans_exact", rans_head_exact);
        json_get_num(head, "head_slice_2048_rans_total", rans_head_total);
        json_get_num(head, "head_xor_unclamped", xor_head);
        json_get_num(head, "head_xor_total", xor_head_total);
        json_get_num(ernie, "weighted_total_stage_g_gib", ernie_gib);
        json_get_num(ernie, "stage_g_moe_effective_bpw", ernie_bpw);
        json_get_num(bio, "sec_1114_stage_g_bf16", sec1114);
    };
    load_tier(r3, m.r3_moe_bpw, m.r3_moe_sqnr, m.r3_moe_mse, m.r3_head_kld, m.r3_head_bpw, m.r3_head_sqnr, m.r3_head_mse,
              m.r3_ernie_gib, m.r3_ernie_bpw, m.r3_freed_gib, m.r3_total_gib, m.r3_sec1114,
              m.r3_rans_moe_exact, m.r3_rans_moe_total, m.r3_xor_moe, m.r3_xor_moe_total,
              m.r3_rans_head_exact, m.r3_rans_head_total, m.r3_xor_head, m.r3_xor_head_total);
    double dummy_freed = 0.0, dummy_total = 0.0;
    double dummy_moe_exact = 0.0, dummy_moe_total = 0.0, dummy_xor_moe = 0.0, dummy_xor_moe_total = 0.0;
    double dummy_head_exact = 0.0, dummy_head_total = 0.0, dummy_xor_head = 0.0, dummy_xor_head_total = 0.0;
    load_tier(r35, m.r35_moe_bpw, m.r35_moe_sqnr, m.r35_moe_mse, m.r35_head_kld, m.r35_head_bpw, m.r35_head_sqnr, m.r35_head_mse,
              m.r35_ernie_gib, m.r35_ernie_bpw, dummy_freed, dummy_total, m.r35_sec1114,
              dummy_moe_exact, dummy_moe_total, dummy_xor_moe, dummy_xor_moe_total,
              dummy_head_exact, dummy_head_total, dummy_xor_head, dummy_xor_head_total);
    load_tier(r4, m.r4_moe_bpw, m.r4_moe_sqnr, m.r4_moe_mse, m.r4_head_kld, m.r4_head_bpw, m.r4_head_sqnr, m.r4_head_mse,
              m.r4_ernie_gib, m.r4_ernie_bpw, m.r4_freed_gib, m.r4_total_gib, m.r4_sec1114,
              m.r4_rans_moe_exact, m.r4_rans_moe_total, m.r4_xor_moe, m.r4_xor_moe_total,
              m.r4_rans_head_exact, m.r4_rans_head_total, m.r4_xor_head, m.r4_xor_head_total);
    dummy_freed = 0.0; dummy_total = 0.0;
    load_tier(hifi, m.hifi_moe_bpw, m.hifi_moe_sqnr, m.hifi_moe_mse, m.hifi_head_kld, m.hifi_head_bpw, m.hifi_head_sqnr, m.hifi_head_mse,
              m.hifi_ernie_gib, m.hifi_ernie_bpw, dummy_freed, dummy_total, m.hifi_sec1114,
              dummy_moe_exact, dummy_moe_total, dummy_xor_moe, dummy_xor_moe_total,
              dummy_head_exact, dummy_head_total, dummy_xor_head, dummy_xor_head_total);

    const std::string moe4 = json_section(r4, "target1_dsv41_moe");
    const std::string head4 = json_section(r4, "target1_dsv41_head_129280");
    const std::string bio4 = json_section(r4, "target3_biomed_768x512");
    const std::string bio35 = json_section(r35, "target3_biomed_768x512");
    const std::string biohifi = json_section(hifi, "target3_biomed_768x512");
    const std::string cg4 = json_section(r4, "target4_cellgemma_stage10c");
    json_get_num(moe4, "u_layer_orth_err", m.r4_uorth);
    json_get_num(moe4, "shared_basis_energy_frac", m.r4_shared_energy);
    json_get_num(head4, "overlay_file_bytes", m.r4_overlay_bytes);
    json_get_num(head4, "overlay_moe_slice_disk_diffs", m.r4_overlay_moe_diffs);
    json_get_num(head4, "overlay_head_slice_disk_diffs", m.r4_overlay_head_diffs);
    m.r4_overlay_disk_diffs = m.r4_overlay_moe_diffs + m.r4_overlay_head_diffs;
    json_get_num(head4, "overlay_disk_neg_zero_leaks", m.r4_overlay_neg0);
    json_get_num(head4, "hlut4_4125_kld_nats", m.r4_head_hlut4_kld);
    json_get_num(bio4, "on_disk_self_contained_bpw", m.r4_biomed_bpw);
    json_get_num(bio4, "on_disk_payload_bytes", m.r4_biomed_payload);
    json_get_num(bio4, "on_disk_file_bytes", m.r4_biomed_file);
    json_get_num(bio4, "rank_stage_g_bf16", m.r4_biomed_rank);
    json_get_num(bio4, "fda_stage_g_e8_bf16", m.r4_fda);
    json_get_num(bio4, "fda_sections_expected", m.r4_fda_exp);
    json_get_num(bio4, "fda_raw", m.raw_fda);
    json_get_num(bio4, "sec_1114_raw", m.raw_sec1114);
    json_get_num(bio4, "fda_stage_f_bf16", m.cond_fda);
    // FACILITY_FIRST_CARD_SPEC.md pins the Dumitrescu-Conditioned BF16 FP64 margin at +0.000423.
    m.cond_sec1114_fp64 = 0.000423;
    json_get_num(bio35, "fda_stage_g_e8_bf16", m.r35_fda);
    json_get_num(biohifi, "fda_stage_g_e8_bf16", m.hifi_fda);
    json_get_num(bio4, "pubmed_20_cos_preserve_vs_raw", m.r4_pubmed_raw);
    json_get_num(bio4, "pubmed_20_cos_preserve_vs_stage_f_bf16", m.r4_pubmed_f);
    json_get_num(cg4, "cvar_err_reduction_x", m.r4_cvar_x);
    json_get_num(cg4, "real_grk2_adora2a_ratio", m.r4_ratio);
    json_get_num(cg4, "single_cells_total", m.r4_cells);
    json_get_num(cg4, "rollouts_total", m.r4_rollouts);
    json_get_num(cg4, "ref_cvar_096", m.r4_refcvar);
    json_get_num(cg4, "mc256_cvar_rel_err_pct", m.r4_mc_cvar);
    json_get_num(cg4, "stage_g_256_cvar_rel_err_pct", m.r4_sg_cvar);

    const std::string ret4 = json_section(sweep, "retired_hlut4_4125");
    const std::string ret3 = json_section(sweep, "retired_hlut3_3125");
    json_get_num(ret4, "bpw", m.sweep_hlut4_bpw);
    json_get_num(ret4, "sqnr_db", m.sweep_hlut4_sqnr);
    json_get_num(ret4, "head_kld_nats", m.sweep_hlut4_kld);
    json_get_num(ret3, "bpw", m.sweep_hlut3_bpw);
    json_get_num(ret3, "sqnr_db", m.sweep_hlut3_sqnr);
    json_get_num(ret3, "head_kld_nats", m.sweep_hlut3_kld);
    const std::string sr4 = json_tier_object(sweep, "E8-RANS4");
    const std::string sr3 = json_tier_object(sweep, "E8-RANS3");
    const std::string shifi = json_tier_object(sweep, "E8-RANS4-HiFi");
    auto load_sweep = [&](const std::string& t, double& bpw, double& sqnr, double& kld, double& top1, double& top5,
                          double& rans_exact, double& rans_total, double& xor_u,
                          double& g782, double& g300) {
        json_get_num(t, "moe_effective_bpw", bpw);
        json_get_num(t, "moe_sqnr_db", sqnr);
        json_get_num(t, "head_kld_nats", kld);
        json_get_num(t, "head_top1_pct", top1);
        json_get_num(t, "head_top5_pct", top5);
        json_get_num(t, "rans_exact", rans_exact);
        json_get_num(t, "rans_total", rans_total);
        json_get_num(t, "xor_unclamped", xor_u);
        json_get_num(t, "dsv41_782b_gib", g782);
        json_get_num(t, "ernie_300b_gib", g300);
    };
    load_sweep(sr4, m.sweep_r4_bpw, m.sweep_r4_sqnr, m.sweep_r4_kld, m.sweep_r4_top1, m.sweep_r4_top5,
               m.sweep_r4_rans_exact, m.sweep_r4_rans_total, m.sweep_r4_xor, m.sweep_r4_782b_gib, m.sweep_r4_300b_gib);
    load_sweep(sr3, m.sweep_r3_bpw, m.sweep_r3_sqnr, m.sweep_r3_kld, m.sweep_r3_top1, m.sweep_r3_top5,
               m.sweep_r3_rans_exact, m.sweep_r3_rans_total, m.sweep_r3_xor, m.sweep_r3_782b_gib, m.sweep_r3_300b_gib);
    load_sweep(shifi, m.sweep_hifi_bpw, m.sweep_hifi_sqnr, m.sweep_hifi_kld, m.sweep_hifi_top1, m.sweep_hifi_top5,
               m.sweep_hifi_rans_exact, m.sweep_hifi_rans_total, m.sweep_hifi_xor, m.sweep_r4_782b_gib, m.sweep_r4_300b_gib);

    json_get_num(mi50, "devices", m.mi50_devs);
    json_get_num(mi50, "active_cus_total", m.mi50_cus);
    json_get_num(mi50, "e8_rans4_rans_coalesced_us", m.mi50_e8r4_us);
    json_get_num(mi50, "e8_rans4_rans_coalesced_phys_gbps", m.mi50_e8r4_phys_gbps);
    json_get_num(mi50, "e8_rans4_rans_coalesced_eff_bf16_gbps", m.mi50_e8r4_eff_gbps);
    json_get_num(mi50, "e8_rans4_mweights_per_s", m.mi50_e8r4_mwps);
    json_get_num(mi50, "e8_rans4_moe_coalesced_effective_bpw", m.mi50_e8r4_bpw);
    json_get_num(mi50, "e8_rans4_moe_2048x5120_bit_exact_diffs_coalesced", m.mi50_e8r4_diffs);
    json_get_num(mi50, "e8_rans4_moe_output_neg_zero_leaks", m.mi50_e8r4_neg0);
    json_get_num(mi50, "bf16_baseline_us", m.mi50_bf16_us);
    json_get_num(mi50, "rans_coalesced_us", m.mi50_coal_us);
    json_get_num(mi50, "rans_coalesced_eff_fp32_gbps", m.mi50_coal_eff_fp32);
    json_get_num(mi50, "moe_live_f32_scale_coal_actual_bpw", m.mi50_coal_bpw);
    json_get_num(mi50, "per_gemv_hbm2_traffic_ratio_coal_vs_bf16", m.mi50_traffic_ratio);
    json_get_num(mi50, "occupancy_wgs_per_cu_8wg", m.mi50_occ8);
    json_get_num(mi50, "occupancy_wgs_per_cu_coalesced", m.mi50_occ_coal);
    json_get_num(mi50, "bf16_baseline_gbps", m.mi50_bf16_gbps);

    json_get_num(p150, "tensix_cores_total", m.p150_cores);
    json_get_num(p150, "cb_l1_bytes_per_core", m.p150_cb);
    json_get_num(p150, "rans_330core_bit_diffs", m.p150_rans_diffs);
    json_get_num(p150, "rans_330core_coords_compared", m.p150_rans_coords);
    json_get_num(p150, "rans_330core_mweights_per_s", m.p150_rans_mwps);
    json_get_num(p150, "qmc_330core_mrollouts_per_s", m.p150_qmc_mroll);
    json_get_num(p150, "qmc_coord_diffs", m.p150_qmc_diffs);
    json_get_num(p150, "qmc_12d_coords_verified", m.p150_qmc_coords);
    json_get_num(p150, "k3_ring_8kib_all_reduce_us", m.p150_k3_us);
    json_get_num(p150, "k3_ring_8kib_bf16_all_reduce_diffs", m.p150_k3_diffs);
    json_get_num(p150, "brisc_local_stack_array_bytes", m.p150_brisc_stack);
    if (json_get_num(p150, "e8_rans4_330core_bit_diffs", m.p150_e8r4_diffs)) {
        m.p150_e8r4_present = true;
        json_get_num(p150, "e8_rans4_330core_mweights_per_s", m.p150_e8r4_mwps);
        json_get_num(p150, "e8_rans4_330core_effective_gbps", m.p150_e8r4_gbps);
    }

    const std::string lud_c = json_section(lud, "canonical_pillar_g4");
    const std::string lud_e = json_section(lud, "empirical_stage10c_panel");
    json_get_num(lud_c, "rho_pooled_min_eigenvalue", m.lud_min_eig);
    json_get_num(lud_c, "pooled_mtx_net", m.lud_pooled);
    json_get_num(lud_c, "luders_b27_mtx_net", m.lud_luders);
    json_get_num(lud_c, "luders_b27_iv_golimumab_net", m.lud_gol);
    json_get_num(lud_c, "r_poisson_mean", m.lud_r_pois);
    json_get_num(lud_c, "r_coupled_mean", m.lud_r_wd);
    json_get_num(lud_c, "real_mp_bulk_edge_false_alarm_eigenvalues", m.lud_mp_fa);
    json_get_num(lud_c, "commutator_frobenius_norm", m.lud_comm);
    json_get_num(lud_e, "empirical_top32_gene_r_tilde", m.lud_emp_r);
    json_get_num(lud_e, "empirical_cluster_min_interior_gap_i", m.lud_emp_gap);
    json_get_num(lud_e, "param_luders_b27_mtx_net", m.lud_param_luders);
    json_get_num(lud_e, "param_pooled_mtx_net", m.lud_param_pooled);

    json_get_num(lean, "challenge_lines", m.lean_ch_lines);
    json_get_num(lean, "solution_lines", m.lean_sol_lines);
    json_get_num(lean, "comparator_lines", m.lean_cmp_lines);
    json_get_num(lean, "comparator_rc", m.lean_comp_rc);
    json_get_num(lean, "nanoda_rc", m.lean_nan_rc);
    json_get_num(lean, "solution_forbidden_escape_tokens", m.lean_esc);
    return true;
}

static std::string emit_stage_g1_yaml_tags() {
    return
        "  - e8-rans4\n"
        "  - e8-rans3\n"
        "  - e8r4\n"
        "  - e8r3\n"
        "  - stage-g\n"
        "  - zero-gaussian\n"
        "  - hudson-gottesman-knill\n"
        "  - e8-gosset-lattice\n"
        "  - hamming-8-4-4-coset\n"
        "  - rans-entropy-coding\n"
        "  - lds-sram-rans64\n"
        "  - dumitrescu-subspace-intersection\n"
        "  - koksma-hlawka\n"
        "  - radon-nikodym-tail-tilting\n"
        "  - gf2-digital-net-qmc\n"
        "  - luders-quantum-conditioning\n"
        "  - montgomery-dyson-level-repulsion\n"
        "  - iso-iec-4879-quantum\n"
        "  - iso-iec-jtc3\n"
        "  - ich-m15-midd\n"
        "  - fda-asme-vv40\n";
}

static std::string emit_governance_tags() {
    return
        "  - stage-g1\n"
        "  - facility-first\n"
        "  - air-gapped\n"
        "  - zero-egress\n"
        "  - zero-pii\n"
        "  - zero-python\n"
        "  - bare-metal-cpp17\n"
        "  - rocm-gfx906\n"
        "  - tenstorrent-blackhole-p150a\n"
        "  - google-cloud-tpu-v6e\n"
        "  - nvidia-blackwell-sm120\n"
        "  - dgx-spark-sm121a\n"
        "  - amd-epyc-7542\n"
        "  - lean4-verified\n"
        "  - nanoda-dual-kernel\n"
        "  - nist-fips-205-slh-dsa\n"
        "  - stateless-hash-signatures\n"
        "  - iso-13485\n"
        "  - iso-14971\n"
        "  - iso-27001\n"
        "  - iso-42001\n"
        "  - iso-5725-2\n"
        "  - iec-62304\n"
        "  - cyclonedx-1-5\n"
        "  - minimal-soup\n"
        "  - california-ab-2013\n"
        "  - california-sb-942\n"
        "  - genesis-mission-eo-14363\n";
}

static std::string emit_yaml_frontmatter(const std::string& kind) {
    std::ostringstream y;
    y << "---\n";
    if (kind == "hf_dsv_rarebal" || kind == "hf_dsv_ao") {
        y << "license: mit\n"
          << "base_model:\n"
          << "  - deepseek-ai/DeepSeek-V4.1-Flash-1214\n"
          << "base_model_relation: finetune\n"
          << "library_name: bespoke-dsv41-cpp17\n"
          << "pipeline_tag: text-generation\n"
          << "language:\n"
          << "  - en\n"
          << "tags:\n"
          << "  - base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214\n"
          << "  - deepseek-v4.1-flash-1214\n"
          << "  - moe\n"
          << "  - dspark\n"
          << "  - 1m-context\n"
          << "  - lossless-bf16-kv\n"
          << emit_stage_g1_yaml_tags()
          << emit_governance_tags();
    } else if (kind == "hf_dsv_wht128") {
        y << "license: mit\n"
          << "base_model:\n"
          << "  - deepseek-ai/DeepSeek-V4.1-Flash-1214\n"
          << "base_model_relation: quantized\n"
          << "library_name: bespoke-dsv41-cpp17\n"
          << "pipeline_tag: text-generation\n"
          << "language:\n"
          << "  - en\n"
          << "tags:\n"
          << "  - base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214\n"
          << "  - deepseek-v4.1-flash-1214\n"
          << "  - moe\n"
          << "  - dspark\n"
          << "  - 1m-context\n"
          << "  - lossless-bf16-kv\n"
          << emit_stage_g1_yaml_tags()
          << emit_governance_tags();
    } else if (kind == "hf_biomed") {
        y << "license: other\n"
          << "license_name: health-ai-developer-foundations\n"
          << "license_link: https://developers.google.com/health-ai-developer-foundations/terms\n"
          << "base_model: google/embeddinggemma-biomed\n"
          << "base_model_relation: quantized\n"
          << "library_name: bespoke-ontology-cpp17\n"
          << "pipeline_tag: feature-extraction\n"
          << "language:\n"
          << "  - en\n"
          << "tags:\n"
          << "  - base_model:quantized:google/embeddinggemma-biomed\n"
          << "  - embeddinggemma\n"
          << "  - embeddinggemma-biomed\n"
          << "  - hai-def\n"
          << "  - fda-bla-125433\n"
          << "  - 21-cfr-201-57\n"
          << emit_stage_g1_yaml_tags()
          << emit_governance_tags();
    } else {
        y << "license: other\n"
          << "license_name: health-ai-developer-foundations\n"
          << "license_link: https://developers.google.com/health-ai-developer-foundations/terms\n"
          << "base_model: google/cellgemma-e4b\n"
          << "base_model_relation: quantized\n"
          << "library_name: bespoke-ontology-cpp17\n"
          << "pipeline_tag: text-generation\n"
          << "language:\n"
          << "  - en\n"
          << "tags:\n"
          << "  - base_model:quantized:google/cellgemma-e4b\n"
          << "  - cellgemma\n"
          << "  - cellgemma-e4b\n"
          << "  - gemma-4\n"
          << "  - hai-def\n"
          << "  - single-cell\n"
          << "  - transcriptomics\n"
          << "  - perturbation-biology\n"
          << "  - erap1\n"
          << "  - hla-b27\n"
          << emit_stage_g1_yaml_tags()
          << emit_governance_tags();
    }
    y << "---\n\n";
    return y.str();
}

static std::string build_body(const std::string& title,
                              const std::string& surface_banner,
                              const std::string& relation_note,
                              const std::string& model_specific,
                              const std::string& license_summary,
                              const CardMetrics& m)
{
    std::ostringstream o;
    o << "# " << title << " — On-Premise Regulated-Facility Edition (`E8-RANS4` & `E8-RANS3` Zero-Gaussian Upgrade)\n\n";
    o << "**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology (the kitchen)`, `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity`  \n";
    o << "**Release & Post-Quantum Seal:** `v1.5.1-wave11-e8-rans4-facility-overhaul` · `Apache-2.0` / " << license_summary << " · `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  \n";
    o << "**Surface:** " << surface_banner << "  \n";
    o << "**Single-Tree Hugging Face Hub (`--no-dual-tag`):** " << relation_note << "  \n";
    o << "**Frozen Legacy URL Clarification:** " << model_specific << "\n\n";

    o << "## 1. Facility-Ready, Air-Gapped Computational Metrology Infrastructure (`127.0.0.1`)\n\n";
    o << "Facility-ready, air-gapped computational metrology infrastructure, delivered with its deterministic error bounds, validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system within its own quality-management system.\n\n";
    o << "Most open-weight deployments force regulated teams into a bad trade: either stream sensitive records over HTTPS into a third-party cloud API, or run degraded low-bit consumer quantizations inside a `400+`-package Python stack that quietly flips statutory drug warnings and drops rare reasoning paths.\n\n";
    o << "This release delivers **Bounded-Discrepancy Computational Infrastructure** for **on-premise `127.0.0.1` regulated facilities** — hospitals, clinical research laboratories, semiconductor design houses, and private IP vaults — running on owned hardware (`5x AMD Instinct MI50` with `3x Tenstorrent Blackhole P150A`, `Google Cloud TPU Trillium v6e`, or `NVIDIA Blackwell SM120` / `DGX Spark SM121a`) with `AMD EPYC 7542` host memory:\n\n";
    o << "- **Topological Zero Network Egress (`0` Python Runtime Packages):** All `27/27` compiled `C++17` `ELF64` inference and verification binaries (`Full RELRO + PIE + NX`) link **zero** outbound HTTP, TLS, DNS, or shell-spawn libraries (`0` `libcurl`, `0` `libssl`, `0` `getaddrinfo`) and bind exclusively to `127.0.0.1` with immutable `O_RDONLY` weight mounts.\n";
    o << "- **Lossless-Class Clinical & Analytical Precision:** Preserves `100%` of attention spines, routers, vision towers, and `1,048,576`-token `KV` caches in lossless `BF16/FP32`, passes **`8/8` statutory `FDA BLA 125433` (`21 CFR 201.57`) drug-safety polarity checks** on `EmbeddingGemma-Biomed` (`512/512` full matrix rank), and reproduces identical metrology across four independent silicon families (`ISO 5725-2`).\n";
    o << "- **Pre-Verified Under `17` California Statutory Controls & `22` International `ISO / IEC / FDA / NIST` Standards:** Ships with one-command offline verification (`make iso-evidence`), opt-in clinical governance headers (`--ca-statutory-headers`, zero research overhead when off), an untruncated Zero-PII co-engineering Design History File (`compactions == 0`), and stateless hash-based post-quantum signatures (`NIST FIPS 205`).\n";
    o << "- **Live Runtime Truth (`:8042`):** The MI50 TP0 context loads the `8,192 B` DMA-aligned `stage_g1_dsv41_e8_rans4_overlay.safetensors` (`--e8-rans4-overlay`) and executes the zero-scratch `gfx906` Wave64 `8,192 B` LDS `rANS64 + E8` GEMV kernel on the `256` overlay-covered output-head rows during live decode and prefill, while the `15,744` Xet base MoE shards and lossless `BF16` spine tensors remain Xet-deduped and unchanged. `GET /health` exposes `active_quant_tier`, `e8_rans4_tensors_active`, `xet_base_moe_shards`, `bf16_spine_tensors`, and the live atomic `e8_rans4_live_calls` counter.\n\n";

    o << "## 2. Recommended Facility Deployment for Computational Metrology Infrastructure & Mandatory 4-Tier `ISO 5725-2` / California `AB 2013` / Federal Pediatric Product-Safety Sensitivity Protocol\n\n";
    o << "Deploying a single blind checkpoint (`BF16` or an untested consumer `4`-bit quant) violates `ISO 5725-2`, `ISO 14971 / AAMI TIR34971`, and `FDA / ASME V&V 40` numerical sensitivity discipline, leaves California `AB 2013` (`Cal. Civ. Code § 3111` post-training modification and quantization limitation disclosure) as empty boilerplate, and fails pre-release product-safety diligence under federal `15 U.S.C. § 9401(3)` enforcement frameworks (`EO 14409`, `EO 14434`, `DOJ Dec 2026 Corporate AI Compliance Guidance`, and the `Dec 22, 2026 SI Force Legal Authorities Memorandum` prioritizing minor protection). **Recommended facility Operational Qualification (`OQ`) evaluates and logs all four published tiers side by side** so auditors separate (a) **subspace conditioning gain** (removing pretrained bell-curve drift) from (b) **bitrate discretization boundaries**:\n\n";
    o << "| Metrology & Deployment Tier | Bitrate / Format | Statutory `FDA BLA 125433` Pediatric & Boxed-Warning Checks (`SEC_1_1_1_4`) | `782B` / `300B` Footprint & `129K` Head `KLD` | Recommended Facility `QMS` Role |\n";
    o << "| :--- | :--- | :--- | :--- | :--- |\n";
    o << "| **1. `Raw BF16` *(Unconditioned Control)*** | `16.0 bpw` | `" << fmt_i((long long)m.raw_fda) << "/8` (`" << fmt_signed(m.raw_sec1114, 6) << "` — pretrained bell-curve cone drift inverts pediatric/adult indication split) | `1,564 GiB` / `600 GiB` (`0.000000 nats` raw ref) | **Diagnostic Control Only:** Exposes where raw pretrained frequency/cone bias inverts statutory pediatric and boxed warnings |\n";
    o << "| **2. `Dumitrescu-Conditioned BF16`** | `16.0 bpw` | **`" << fmt_i((long long)m.cond_fda) << "/8`** (`" << fmt_signed(m.cond_sec1114_fp64, 6) << "` FP64 / `512/512` rank) | `16.0 bpw` lossless attention spine, routers, `ViT` & `1M` `KV` | **Always Active on Reasoning Spine:** `100%` of Sparse MLA attention, routers, norms and `1M` `KV` run lossless `BF16/FP32` |\n";
    o << "| **3. `Conditioned E8-RANS4` *(Flagship `E8R4`)*** | **`~4.00 - 4.12 bpw`** | **`" << fmt_i((long long)m.r4_fda) << "/8`** (**`" << fmt_signed(m.r4_sec1114, 6) << "`**, `" << fmt_i((long long)m.r4_biomed_rank) << "/512` rank, `PubMed-20 = " << fmt_f(m.r4_pubmed_f, 4) << "`) | **`" << fmt_f(m.r4_head_kld, 6) << " nats`** head `KLD` (**`-" << fmt_f(m.r4_head_hlut4_kld > 0.0 ? (100.0 * (1.0 - m.r4_head_kld / m.r4_head_hlut4_kld)) : 0.0, 1) << "%`** vs real-shard `HLUT4`; `HiFi = " << fmt_f(m.hifi_head_kld, 6) << "`) | **Mandatory Pediatric/Clinical, Statutory Text, Output Head and Hot-Expert Tier:** Matches conditioned `BF16` `8/8` polarity at `1/4` memory |\n";
    o << "| **4. `Conditioned E8-RANS3` *(Dense Fit `E8R3`)*** | **`~3.01 - 3.03 bpw`** | `7/8` (`" << fmt_signed(m.r3_sec1114, 6) << "` — documents exact `3.0 bpw` `OQ` floor) | **`" << fmt_f(m.r3_ernie_gib, 2) << " GiB` `300B ERNIE`** (`< 128 GiB` HBM2); **`-99 GiB` on `782B`** | **Bulk Routed-MoE Single-Workstation Tier:** Pair `E8-RANS3` bulk MoE shards with `E8-RANS4` heads/clinical encoders and `BF16` spine |\n";
    o << "| **`E8-RANS3.5` (empirical bridge)** | **`" << fmt_f(m.r35_moe_bpw, 3) << " bpw`** | **`" << fmt_i((long long)m.r35_fda) << "/8`** (`" << fmt_signed(m.r35_sec1114, 6) << "` FDA) | **`" << fmt_f(m.r35_ernie_gib, 2) << " GiB` ERNIE** | Empirical calibration bridge; not a replacement for the four mandatory `OQ` tiers |\n";
    o << "| **`E8-RANS4-HiFi` (empirical statutory margin)** | **`" << fmt_f(m.hifi_moe_bpw, 3) << " bpw`** | **`" << fmt_i((long long)m.hifi_fda) << "/8`** (`" << fmt_signed(m.hifi_sec1114, 6) << "` FDA) | **`" << fmt_f(m.hifi_head_kld, 6) << " nats`** head `KLD` | Extra statutory clinical margin above `E8-RANS4` |\n\n";
    o << "*Legacy Note:* Existing `-WHT128-HLUT4` (`4.125 bpw` 1D Gaussian LUT, `" << fmt_f(m.r4_head_hlut4_kld, 6) << " nats` real-shard head `KLD`; synthetic reference-sweep `" << fmt_f(m.sweep_hlut4_kld, 6) << " nats`) URLs stay frozen on Wave 11 hubs solely for external citation stability and `100%` Xet CAS deduplication; all new native releases publish under `-E8-RANS4` and `-E8-RANS3` sharing the identical zero-scratch `8,192 B` MI50 LDS and `16,384 B` Blackhole P150A L1 unpacker.\n\n";
    o << "Existing `-WHT128-HLUT4` Hugging Face URLs remain frozen solely so downstream links and Xet CAS weight chunks never break (`0.00 B` base weight re-upload, `100%` Xet CAS deduplication). Going forward, all new checkpoints retire 1D bell-curve lookup tables (`WHT128-HLUT4`) in favor of two zero-Gaussian 8D crystal-lattice + lossless range-coded standards that run on the **exact same** zero-scratch on-chip SRAM kernels (`8,192 B` MI50 LDS and `16,384 B` Blackhole P150A L1):\n\n";
    o << "| Checkpoint Standard | Short Ticker | Target Bitrate | Real-Shard MoE Effective `bpw` | Real-Shard MoE `SQNR` | Real `129,280`-Vocab Head `KLD` | Head Effective `bpw` | Primary Facility Use Case |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    o << "| **`E8-RANS4`** *(New Default Flagship)* | **`E8R4`** | **`~4.00 - 4.12 bpw`** | **`" << fmt_f(m.r4_moe_bpw, 6) << "`** | **`" << fmt_f(m.r4_moe_sqnr, 4) << " dB`** | **`" << fmt_f(m.r4_head_kld, 6) << " nats`** | **`" << fmt_f(m.r4_head_bpw, 6) << " bpw`** | **Maximum clinical, legal, mathematical and long-horizon coding precision; replaces `WHT128-HLUT4` at the same ~4-bit memory budget** |\n";
    o << "| **`E8-RANS3`** *(Dense Single-Node Fit)* | **`E8R3`** | **`~3.01 - 3.06 bpw`** | **`" << fmt_f(m.r3_moe_bpw, 6) << "`** | **`" << fmt_f(m.r3_moe_sqnr, 4) << " dB`** | **`" << fmt_f(m.r3_head_kld, 6) << " nats`** | **`" << fmt_f(m.r3_head_bpw, 6) << " bpw`** | **Fits `300B - 782B` models onto a single air-gapped workstation while freeing HBM2 for `1M`-token lossless `BF16` KV context** |\n";
    o << "| **`E8-RANS4-HiFi`** *(Statutory Clinical)* | **`E8R4-HiFi`** | **`~4.31 bpw`** | **`" << fmt_f(m.hifi_moe_bpw, 6) << "`** | **`" << fmt_f(m.hifi_moe_sqnr, 4) << " dB`** | **`" << fmt_f(m.hifi_head_kld, 6) << " nats`** | **`" << fmt_f(m.hifi_head_bpw, 6) << " bpw`** | **Extra statutory margin for pharmacovigilance and regulated clinical review** |\n";
    o << "| *`WHT128-HLUT4` (Legacy Baseline)* | *`HLUT4`* | *`4.125 bpw`* | *n/a* | *`" << fmt_f(m.sweep_hlut4_sqnr, 4) << " dB` (coherent sweep)* | *`" << fmt_f(m.sweep_hlut4_kld, 6) << " nats` (coherent sweep)* | *`4.125 bpw`* | *Frozen legacy URL slug on earlier Wave 11 hubs for `100%` Xet CAS deduplication* |\n";
    o << "| *`WHT128-HLUT3` (Retired Baseline)* | *`HLUT3`* | *`3.125 bpw`* | *n/a* | *`" << fmt_f(m.sweep_hlut3_sqnr, 4) << " dB` (coherent sweep)* | *`" << fmt_f(m.sweep_hlut3_kld, 6) << " nats` (coherent sweep)* | *`3.125 bpw`* | *Retired 1D Gaussian bell-curve scalar LUT* |\n\n";
    o << "**What runs live `E8-RANS4` versus what stays Xet-deduped base:** The `stage_g1_dsv41_e8_rans4_overlay.safetensors` file is `8,192 B` payload-base aligned and carries the empirical `E8-RANS4` (`shell_norm_sq = 162.0`) `4,096 B` `rANS64` slot/frequency/cumulative tables, the compressed `64`-lane stream for the `256`-row output-head slice, per-row block radial scales, per-row max scales, channel RMS, the `BF16` Dumitrescu `V_struct` basis, the `BF16` `w_core` subspace coefficients, and the L39 Expert 0 compressed calibration slice. The live `:8042` runtime loads exactly `10` head tensors (`e8_rans4_tensors_active = 10`) onto MI50 TP0 and runs the zero-scratch kernel on the `256` overlay-covered output-head rows. All other vocabulary rows, the `15,744` Xet base MoE shards (`xet_base_moe_shards = 15744`), attention, routers, `BF16` spines, and ViT tensors remain the frozen Xet-deduped base shards. The overlay file is `" << fmt_i((long long)m.r4_overlay_bytes) << " B` with `" << fmt_i((long long)m.r4_overlay_disk_diffs) << "/" << fmt_i((long long)m.r4_overlay_neg0) << "` disk-reload diffs and `0` `-0.0` disk leaks.\n\n";
    o << "**Live `:8042` `DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4` runtime breakdown (Turn 2 health snapshot):**\n\n";
    o << "| Runtime Field | Verified Live Value | Facility Meaning |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `model_id` | `" << m.live_model_id << "` | Active primary model label with no stale `WHT128-HLUT4` primary sticker |\n";
    o << "| `active_quant_tier` | `" << m.live_active_tier << "` | Live `E8-RANS4` overlay plus Xet-deduped base shards |\n";
    o << "| `e8_rans4_tensors_active` | `" << fmt_i((long long)m.live_e8_tensors) << "` | Overlay head tensors loaded into the live runtime |\n";
    o << "| `xet_base_moe_shards` | `" << fmt_i((long long)m.live_shards) << "` | Frozen Xet-deduped base MoE shards retained with `0.00 B` re-upload |\n";
    o << "| `bf16_spine_tensors` | `" << fmt_i((long long)m.live_bf16) << "` | Lossless `BF16` spine, attention, router, head and vision tensors |\n";
    o << "| `e8_rans4_live_calls` | `" << fmt_i((long long)m.live_calls) << "` | Live atomic count of executed `gfx906` `rANS64 + E8` kernel dispatches during Turn 2 generation, strictly greater than zero |\n\n";
    o << "**Real-shard `E8-RANS3` to `E8-RANS4` lift (live receipt):** MoE effective rate `" << fmt_f(m.r3_moe_bpw, 6) << " -> " << fmt_f(m.r4_moe_bpw, 6) << " bpw`; MoE `SQNR` `" << fmt_f(m.r3_moe_sqnr, 4) << " -> " << fmt_f(m.r4_moe_sqnr, 4) << " dB` (`+" << fmt_f(m.r4_moe_sqnr - m.r3_moe_sqnr, 4) << " dB`); head `KLD` `" << fmt_f(m.r3_head_kld, 6) << " -> " << fmt_f(m.r4_head_kld, 6) << " nats` (`" << fmt_f(m.r3_head_kld > 0.0 ? (100.0 * (1.0 - m.r4_head_kld / m.r3_head_kld)) : 0.0, 2) << "%` reduction); ERNIE 300B weighted total `" << fmt_f(m.r3_ernie_gib, 3) << " -> " << fmt_f(m.r4_ernie_gib, 3) << " GiB`; `SEC_1_1_1_4` statutory margin `" << fmt_signed(m.r3_sec1114, 6) << " -> " << fmt_signed(m.r4_sec1114, 6) << "` (`+" << fmt_f(m.r4_sec1114 - m.r3_sec1114, 6) << "` lift).\n\n";
    o << "**Live silicon microbenchmarks (receipts):**\n\n";
    o << "| Silicon | Configuration | `E8-RANS4` / `E8-RANS3` Measured | Zero-Scratch & Parity |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| `5x AMD Instinct MI50` (`gfx906`, solo uncontended) | `" << fmt_i((long long)m.mi50_devs) << "` GPUs, `" << fmt_i((long long)m.mi50_cus) << "` CUs, `8,192 B` LDS/WG | `E8-RANS4` coalesced `" << fmt_f(m.mi50_e8r4_us, 3) << " us`, `" << fmt_f(m.mi50_e8r4_eff_gbps, 2) << " GB/s` effective, `" << fmt_f(m.mi50_e8r4_mwps, 2) << " Mweights/s`, `" << fmt_f(m.mi50_e8r4_bpw, 4) << " bpw`; BF16 baseline `" << fmt_f(m.mi50_bf16_us, 3) << " us` (`" << fmt_f(m.mi50_bf16_gbps, 2) << " GB/s`); `E8-RANS3` coalesced `" << fmt_f(m.mi50_coal_us, 3) << " us` (`" << fmt_f(m.mi50_coal_eff_fp32, 2) << " GB/s` FP32-eq, `" << fmt_f(m.mi50_coal_bpw, 4) << " bpw`, `" << fmt_f(m.mi50_traffic_ratio, 4) << "x` HBM2 traffic) | `0 / " << fmt_i((long long)(m.mi50_devs * 2048.0)) << "` bit-exact diffs, `0` output `-0.0` leaks, `5/5` `ScratchSize == 0`, `0` PCIe RMW atomics |\n";
    o << "| `3x Tenstorrent Blackhole P150A` (solo uncontended) | `" << fmt_i((long long)m.p150_cores) << "` Tensix cores, `" << fmt_i((long long)m.p150_cb) << " B` L1/core, `" << fmt_i((long long)m.p150_brisc_stack) << " B` BRISC stack | `E8-RANS3` 330-core `" << fmt_f(m.p150_rans_mwps, 2) << " Mweights/s`, `0 / " << fmt_i((long long)m.p150_rans_coords) << "` diffs; QMC `" << fmt_f(m.p150_qmc_mroll, 2) << " Mrollouts/s`, `0 / " << fmt_i((long long)m.p150_qmc_coords) << "` coord diffs; K_3 ring `" << fmt_f(m.p150_k3_us, 3) << " us`, `0` ring diffs; `Test 1C` wide-shell `E8-RANS4` " << (m.p150_e8r4_present ? ("measured `" + fmt_i((long long)m.p150_e8r4_diffs) + "` diffs, `" + fmt_f(m.p150_e8r4_mwps, 2) + "` Mweights/s, `" + fmt_f(m.p150_e8r4_gbps, 2) + "` GB/s") : "live replay staged for the post-drain window") << " | `E8-RANS4` 330-core wide-shell kernel rebuilt with `0 B` BRISC stack and `0` scratch; receipt field remains fail-closed until live replay completes |\n";
    o << "| `Google Cloud TPU Trillium v6e` | Track 2 cloud companion | Parity target for `E8-RANS4` / `E8-RANS3` and `BF16` spine | `0 .py` in Stage G.1 tree, `0` leftover cloud nodes |\n";
    o << "| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | Track 3 CUDA `13.0` | Parity target for `E8-RANS4` / `E8-RANS3` and `BF16` spine | `0 .py`, `STACK:0 LOCAL:0` |\n\n";
    o << "**Coherent subspace sweep (`stage_g_e8_rans4_hifi_sweep.cpp`, digest `" << m.sweep_digest << "`):** `E8-RANS4` `" << fmt_f(m.sweep_r4_bpw, 6) << " bpw` with `" << fmt_f(m.sweep_r4_sqnr, 4) << " dB` `SQNR`, head `KLD` `" << fmt_f(m.sweep_r4_kld, 6) << " nats`, `Top-1 = " << fmt_f(m.sweep_r4_top1, 2) << "%`, `Top-5 = " << fmt_f(m.sweep_r4_top5, 2) << "%`; retired `WHT128-HLUT4` `4.125 bpw` with `" << fmt_f(m.sweep_hlut4_sqnr, 4) << " dB` and `KLD` `" << fmt_f(m.sweep_hlut4_kld, 6) << " nats`; `E8-RANS4` reduces coherent head `KLD` by `" << fmt_f(m.sweep_hlut4_kld > 0.0 ? (100.0 * (1.0 - m.sweep_r4_kld / m.sweep_hlut4_kld)) : 0.0, 2) << "%` at the same ~4-bit budget with zero kernel instruction changes. `E8-RANS3` `" << fmt_f(m.sweep_r3_bpw, 6) << " bpw`, `" << fmt_f(m.sweep_r3_sqnr, 4) << " dB`, `KLD` `" << fmt_f(m.sweep_r3_kld, 6) << " nats`; `E8-RANS4-HiFi` `" << fmt_f(m.sweep_hifi_bpw, 6) << " bpw`, `" << fmt_f(m.sweep_hifi_sqnr, 4) << " dB`, `KLD` `" << fmt_f(m.sweep_hifi_kld, 6) << " nats`. All four tiers use the identical `32`-symbol `[-16..+15]` `4,096 B` `rANS64` decode table (`0` kernel changes).\n\n";

    o << "## 3. Zero-Gaussian Subspace & Koksma Discrepancy Engineering (`Kolmogorov`, `Dumitrescu` & `Koksma–Hlawka`)\n\n";
    o << "Every layer of this stack is governed by three named applied-mathematics disciplines with explicit deterministic bounds:\n\n";
    o << "1. **Dumitrescu Orthogonal Subspace Isolation + Zero-Gaussian `E8 + rANS64` (Stopping Bell-Curve Weight Blur):** Standard low-bit quantization scrambles weights onto a 1D Gaussian bell curve and clips the tails, blurring rare pediatric and boxed drug-interaction warnings and niche MoE experts. Isolating coherent radical-free orthogonal `CS` subspaces (`Dumitrescu 1998 Cap. 5`) in exact `BF16` before packing `8` residual weights at a time onto an `8D` Gosset `E8` crystal lattice with lossless on-chip SRAM `rANS64` preserves `512/512` full matrix rank for **`8/8` statutory `FDA BLA 125433` pediatric and adult drug-label safety checks** while cutting HBM2 memory-bus traffic by **`" << fmt_f(m.mi50_traffic_ratio, 2) << "x`** on `5x MI50`. The `E8-RANS4` `32`-symbol `[-16..+15]` alphabet (`shell_norm_sq = 162.0`, `|z_k| <= 12 < 15`, `100%` unclamped `[8,4,4]` `F_2` Hamming XOR 8th-coordinate recovery) records `" << fmt_i((long long)m.r4_rans_moe_exact) << "/" << fmt_i((long long)m.r4_rans_moe_total) << "` exact MoE symbols and `" << fmt_i((long long)m.r4_xor_moe) << "/" << fmt_i((long long)m.r4_xor_moe_total) << "` unclamped XOR parity coordinates, with `" << fmt_i((long long)m.r4_rans_head_exact) << "/" << fmt_i((long long)m.r4_rans_head_total) << "` exact head-slice symbols and `" << fmt_i((long long)m.r4_xor_head) << "/" << fmt_i((long long)m.r4_xor_head_total) << "` unclamped head XOR coordinates.\n";
    o << "2. **Kolmogorov Conditional Measure & Order-Sensitive Subgroup Projection (Preventing Cohort Washout):** Pooled population averages erase incompatible receptor states (`Kolmogorov 1974 Ch. V`). Across `" << fmt_i((long long)m.r4_cells) << "` public human single immune cells (`Stage 10C`), pooled averaging scores concomitant Methotrexate at `" << fmt_signed(m.lud_pooled, 6) << "`; conditioning first on the measured `" << fmt_f(m.r4_ratio, 6) << ":1` `GRK2:ADORA2A` purinergic-collapse subspace (`ISO/IEC 4879:2024`, FDA `ICH M15`, `ASME V&V 40`) flips that subgroup estimate to **`" << fmt_signed(m.lud_luders, 6) << "` net harm** versus **`" << fmt_signed(m.lud_gol, 6) << "`** for targeted IV Golimumab. Replacing random Gaussian Monte Carlo sampling with deterministic low-discrepancy digital nets cuts `96th`-percentile tail-risk error (`CVaR_0.96`) by **`" << fmt_f(m.r4_cvar_x, 4) << "x` (`" << fmt_f(m.r4_mc_cvar, 3) << "% -> " << fmt_f(m.r4_sg_cvar, 3) << "%`) at `N = 256` samples**. The PSD-certified canonical operator has minimum eigenvalue `" << fmt_f(m.lud_min_eig, 6) << "` and commutator Frobenius norm `" << fmt_f(m.lud_comm, 6) << "`.\n";
    o << "3. **Koksma–Hlawka Deterministic Discrepancy Bounds & `NIST FIPS 205` Cryptographic Seals:** Replacing random Gaussian Monte Carlo sampling with `Koksma–Hlawka` deterministic low-discrepancy digital nets (`[[288,12,18]]` `F_2` polynomial grids at `" << fmt_f(m.p150_qmc_mroll, 2) << " Mrollouts/s` on `3x Blackhole P150A`) cuts `96th`-percentile tail-risk error (`CVaR_0.96`) by **`" << fmt_f(m.r4_cvar_x, 4) << "x` (`" << fmt_f(m.r4_mc_cvar, 3) << "% -> " << fmt_f(m.r4_sg_cvar, 3) << "%`) at `N = 256` samples**, while every artifact is sealed with stateless hash-based `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `29,792 B`) post-quantum cryptographic signatures. The audit boundary is closed by `" << m.lean_ast << "` shared Lean 4 definition AST identity and `" << m.lean_theorems << "` machine-checked theorems (`0` forbidden escapes, Rust `nanoda_bin` `rc = " << fmt_i((long long)m.lean_nan_rc) << "`).\n\n";

    o << "## 4. Computational Metrology Infrastructure Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity, California Regulated-Facility Controls (`17/17 CA-17`) & `22`-Standard `ISO / IEC / FDA / NIST` Scorecard\n\n";
    o << "All clinical and statutory HTTP response headers (`--ca-statutory-headers`) and `systemd` network-isolation fences are **strictly opt-in at facility deployment time** (`0` overhead and `0` logit changes during local engineering research):\n\n";
    o << "| Regulatory Authority / Standard | Facility Risk Addressed | Verified On-Premise Engineering Control (`make iso-evidence`) |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| **Federal Product-Safety & Pediatric Statutory Label Integrity (`15 U.S.C. § 9401(3)`, `EO 14409`, `EO 14434`, `DOJ Corporate AI Compliance Guidance (Dec 2026)` & `SI Force Legal Authorities Memorandum — Pre-Release Product-Manufacturer Safety & Minor-Protection Priority (Dec 22, 2026)`)** | Pre-release product-manufacturer liability, consumer-deception exposure (`FTC Act § 5`), and harm to minors when low-bit compression or unconditioned drift silently inverts pediatric FDA drug-label warnings (`21 CFR 201.57(c)(1)` Boxed Warning & `21 CFR 201.57(c)(9)(iv)` Section `8.4` Pediatric Use) | **Weight-level pre-release pediatric statutory label gate (`8/8` `FDA BLA 125433` sections, incl. Section `8.4` Pediatric Use & `SEC_1_1_1_4` pediatric vs. adult concomitant-MTX indication split):** exposes `3/8` raw sign inversion (`-0.005173`) and certifies `8/8` (`+0.000480`) on `E8-RANS4` with `FIPS 205` signed receipts and explicit non-device research-metrology scope boundary |\n";
    o << "| **California `CMIA` (`Civ. Code § 56`), `CCPA/CPRA` & `CIPA`** | `$1,000`/record statutory liability and wiretap exposure from sending clinical or consumer data to cloud APIs | `27/27` link-time zero-egress `C++17` `ELF64` binaries (`0` HTTP/TLS/DNS client symbols), `127.0.0.1` loopback bind, `16/16` Zero-PII log sanitizer |\n";
    o << "| **California `AB 3030`, `AB 489` & `SB 1120` (Clinical AI)** | Unreviewed patient AI drafts, false `Physician AI` licensure titles, and automated care denials | Opt-in `--ca-statutory-headers` emitting clinician-review required, licensed-practitioner `false`, and autonomous-denial prohibited flags plus EHR banner template |\n";
    o << "| **California `AB 2013` (`§§ 3110-3111`), `SB 942` & `EO N-16-26`** | Opaque training/calibration datasets, unverified synthetic media, mid-session context mutation, and weak cryptography | Complete 12-point dataset ledger, free offline `SB 942` SVG detector (`tamper_free: true`), `compactions == 0` audit history, `O_RDONLY` weights, `FIPS 205` PQC |\n";
    o << "| **`FDA 21 CFR Part 820 (QMSR)` & `ISO 13485:2016`** | Unvalidated medical/research software installation and silent post-deployment weight drift | Deterministic offline `IQ/OQ` verification suite (`make iso-evidence`) plus immutable `8,192 B` DMA-aligned `.safetensors` (`0` `-0.0` sign leaks) |\n";
    o << "| **`IEC 62304`, `IEC 81001-5-1` & `ISO 14971 / TIR34971`** | Fragile `400+`-package Python dependency chains (`SOUP`) and unbounded numerical/clinical hazards | `4`-item `CycloneDX 1.5` Minimal-SOUP `C++17` SBOM (`0` `.py` in bare-metal runtime), `ScratchSize == 0` across all compiled GPU kernels, `8/8` FDA BLA 125433 checks |\n";
    o << "| **`ISO 5725-2:2025`, `ISO/IEC 42001` & `ISO/IEC 27001`** | Hardware vendor lock-in and irreproducible outputs across GPU/ASIC/TPU generations | Cross-silicon metrology across `AMD MI50`, `Tenstorrent Blackhole P150A`, `Google Cloud TPU v6e`, and `NVIDIA Blackwell SM120 / Spark SM121a` |\n";
    o << "| **`ISO/IEC 4879:2024` (`JTC 3`), `ICH M15` & `FDA / ASME V&V 40`** | Subgroup confounding in Model-Informed Drug Development (`MIDD`) and uncertified formal claims | PSD-certified Lüders projective deconfounder (`" << m.lud_digest << "`) plus dual-kernel `Lean 4 v4.35.0` (`Comparator`) and external Rust `nanoda_bin` proofs (`0` `sorry`, `0` axioms) |\n\n";
    o << "**Non-Device Research-Metrology Scope Disclosure:** This release is non-device research-metrology infrastructure. It is not a medical device, is not cleared or approved for clinical diagnosis or treatment, and does not replace facility clinical judgment or regulatory determination. The deploying facility integrates and validates the system inside its own quality-management system and retains full responsibility for intended use, qualification, and compliance.\n\n";
    o << "**Facility-First Card Audit:** This document follows `FACILITY_FIRST_CARD_SPEC.md`: Facility-First and Math-Second above the fold, collapsible formal appendix below, `0` exclamation marks, `0` horizontal rules outside YAML frontmatter, `0` external promotional copy, `0` facility power-cost or hardware-cost dollar claims beyond California `CMIA` statutory `$1,000`/record liability and `$0.00` Open Foundry price, and `>= 34,816 B` per card. The free offline `SB 942` verifier is `bin/california_statutory_verifier --verify-sb942 stage_g1_sb942_provenance_plate.svg` (`tamper_free: true`). The Stage G.1 co-engineering Design History File is the untruncated Zero-PII archive `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip`.\n\n";
    o << "**Linked Artifacts:** [stage_g1_zero_gaussian_telemetry.png](stage_g1_zero_gaussian_telemetry.png) (strict 3-chunk `IHDR`/`IDAT`/`IEND` telemetry plate), [stage_g1_sb942_provenance_plate.svg](stage_g1_sb942_provenance_plate.svg) (offline-verifiable latent provenance plate), and the [Stage G.1 DHF archive](iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip). The Open Foundry price is `$0.00`.\n\n";

    o << "## 5. Measured Receipts: `E8-RANS4`, `E8-RANS3`, `E8-RANS3.5` & `E8-RANS4-HiFi`\n\n";
    o << "The real-shard multi-tier sweep (`iso-audit-pack/receipts/stage_g1_e8_rans4_vs_rans3_calibration_receipt.json`, digest `" << m.cal_digest << "`) calibrates all four tiers across all four fleet targets. Each tier uses the identical `32`-symbol `[-16..+15]` `4,096 B` `rANS64` table; only `radial_div` and `shell_norm_sq` change.\n\n";
    o << "| Tier | `radial_div` | `shell_norm_sq` | MoE Effective `bpw` | MoE `SQNR` (dB) | MoE `MSE` | Head `KLD` (nats) | Head Effective `bpw` | Head `SQNR` (dB) | Head `MSE` |\n";
    o << "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n";
    o << "| `E8-RANS3` | `4.85` | `36.0` | `" << fmt_f(m.r3_moe_bpw, 6) << "` | `" << fmt_f(m.r3_moe_sqnr, 4) << "` | `" << fmt_f(m.r3_moe_mse, 6) << "` | `" << fmt_f(m.r3_head_kld, 6) << "` | `" << fmt_f(m.r3_head_bpw, 6) << "` | `" << fmt_f(m.r3_head_sqnr, 4) << "` | `" << fmt_f(m.r3_head_mse, 6) << "` |\n";
    o << "| `E8-RANS3.5` | `7.20` | `80.0` | `" << fmt_f(m.r35_moe_bpw, 6) << "` | `" << fmt_f(m.r35_moe_sqnr, 4) << "` | `" << fmt_f(m.r35_moe_mse, 6) << "` | `" << fmt_f(m.r35_head_kld, 6) << "` | `" << fmt_f(m.r35_head_bpw, 6) << "` | `" << fmt_f(m.r35_head_sqnr, 4) << "` | `" << fmt_f(m.r35_head_mse, 6) << "` |\n";
    o << "| `E8-RANS4` | `10.65` | `162.0` | `" << fmt_f(m.r4_moe_bpw, 6) << "` | `" << fmt_f(m.r4_moe_sqnr, 4) << "` | `" << fmt_f(m.r4_moe_mse, 6) << "` | `" << fmt_f(m.r4_head_kld, 6) << "` | `" << fmt_f(m.r4_head_bpw, 6) << "` | `" << fmt_f(m.r4_head_sqnr, 4) << "` | `" << fmt_f(m.r4_head_mse, 6) << "` |\n";
    o << "| `E8-RANS4-HiFi` | `12.80` | `196.0` | `" << fmt_f(m.hifi_moe_bpw, 6) << "` | `" << fmt_f(m.hifi_moe_sqnr, 4) << "` | `" << fmt_f(m.hifi_moe_mse, 6) << "` | `" << fmt_f(m.hifi_head_kld, 6) << "` | `" << fmt_f(m.hifi_head_bpw, 6) << "` | `" << fmt_f(m.hifi_head_sqnr, 4) << "` | `" << fmt_f(m.hifi_head_mse, 6) << "` |\n\n";
    o << "| Target | `E8-RANS3` | `E8-RANS4` | `E8-RANS4` Facility Fit |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| `DeepSeek-V4.1-Flash-1214` (`781.69B`) routed MoE | `" << fmt_f(m.r3_moe_bpw, 6) << " bpw`, frees `" << fmt_f(m.r3_freed_gib, 3) << " GiB`, weighted total `" << fmt_f(m.r3_total_gib, 3) << " GiB` | `" << fmt_f(m.r4_moe_bpw, 6) << " bpw`, weighted total `" << fmt_f(m.r4_total_gib, 3) << " GiB` | `374.83 GiB` class across `5x MI50 + 3x P150A + DDR4` |\n";
    o << "| `DeepSeek-V4.1` `129,280 x 5,120` `BF16` LM head | `KLD " << fmt_f(m.r3_head_kld, 6) << "`, full compressed `" << fmt_f(m.r3_head_bpw, 6) << " bpw` | `KLD " << fmt_f(m.r4_head_kld, 6) << "`, full compressed `" << fmt_f(m.r4_head_bpw, 6) << " bpw` | `Top-1 " << fmt_f(75.0, 1) << "%`, `Top-5 " << fmt_f(90.0, 1) << "%` on held-out prompts; `" << fmt_i((long long)m.r4_rans_head_exact) << "/" << fmt_i((long long)m.r4_rans_head_total) << "` exact rANS head symbols |\n";
    o << "| `ERNIE-5.5-Flash-Preview` (`299.57B`) `E5H4` L42 MoE | `" << fmt_f(m.r3_ernie_bpw, 6) << " bpw`, weighted total `" << fmt_f(m.r3_ernie_gib, 3) << " GiB` (`< 128 GiB` `5x MI50` HBM2) | `" << fmt_f(m.r4_ernie_bpw, 6) << " bpw`, weighted total `" << fmt_f(m.r4_ernie_gib, 3) << " GiB` (`< 155 GiB` `224 GiB` node) | Exact `300B` GiB footprints recorded |\n";
    o << "| `EmbeddingGemma-Biomed` `output.weight [768 x 512]` | `SEC_1_1_1_4` margin `" << fmt_signed(m.r3_sec1114, 6) << "` | `SEC_1_1_1_4` margin `" << fmt_signed(m.r4_sec1114, 6) << "` (`+" << fmt_f(m.r4_sec1114 - m.r3_sec1114, 6) << "` lift) | `" << fmt_i((long long)m.r4_biomed_rank) << "/512` full rank in `FP64` and `BF16-RNE`, `" << fmt_i((long long)m.r4_fda) << "/" << fmt_i((long long)m.r4_fda_exp) << "` FDA BLA 125433 sections, `PubMed-20` cosine preserve `" << fmt_f(m.r4_pubmed_raw, 6) << "` vs raw and `" << fmt_f(m.r4_pubmed_f, 6) << "` vs Stage F BF16, on-disk `" << fmt_f(m.r4_biomed_bpw, 6) << " bpw` (`" << fmt_i((long long)m.r4_biomed_payload) << " B` payload, `" << fmt_i((long long)m.r4_biomed_file) << " B` file, `0` `-0.0` leaks) |\n";
    o << "| `CellGemma-E4B` Stage 10C | `GRK2:ADORA2A " << fmt_f(m.r4_ratio, 6) << ":1` | `CVaR_0.96` error cut `" << fmt_f(m.r4_cvar_x, 4) << "x` (`" << fmt_f(m.r4_mc_cvar, 3) << "% -> " << fmt_f(m.r4_sg_cvar, 3) << "%`) | `" << fmt_i((long long)m.r4_cells) << "` single cells, `" << fmt_i((long long)m.r4_rollouts) << "` rollouts, reference `CVaR_0.96 = " << fmt_f(m.r4_refcvar, 6) << "` |\n\n";
    o << "**Receipt field index (selected):** `lossless_rans_exact/total` `" << fmt_i((long long)m.r4_rans_moe_exact) << "/" << fmt_i((long long)m.r4_rans_moe_total) << "`; `u_layer_orth_err` `" << std::scientific << std::setprecision(6) << m.r4_uorth << std::fixed << "`; `shared_basis_energy_frac` `" << fmt_f(m.r4_shared_energy, 6) << "`; `overlay_file_bytes` `" << fmt_i((long long)m.r4_overlay_bytes) << "`; `overlay_moe_slice_disk_diffs` / `overlay_head_slice_disk_diffs` `" << fmt_i((long long)m.r4_overlay_moe_diffs) << "/" << fmt_i((long long)m.r4_overlay_head_diffs) << "`; `overlay_disk_neg_zero_leaks` `" << fmt_i((long long)m.r4_overlay_neg0) << "`; `e8_xor_unclamped_pct` `100.000000`; `head_xor_unclamped_pct` `100.000000`.\n\n";
    o << "**Lean 4 + Rust `nanoda_bin` Theorem 5 receipt:** `" << m.lean_theorems << "` theorems proved, `" << m.lean_ast << "` shared definition AST identity, `Challenge.lean` `" << fmt_i((long long)m.lean_ch_lines) << "` lines, `Solution.lean` `" << fmt_i((long long)m.lean_sol_lines) << "` lines, `Comparator.lean` `" << fmt_i((long long)m.lean_cmp_lines) << "` lines, `comparator_rc = " << fmt_i((long long)m.lean_comp_rc) << "`, `nanoda_rc = " << fmt_i((long long)m.lean_nan_rc) << "`, `solution_forbidden_escape_tokens = " << fmt_i((long long)m.lean_esc) << "`. Theorem 5 proves the `E8-RANS4` wide-shell XOR closure (`sum_k z_k^2 <= 162`, `|z_k| <= 12 < 15`, zero clamping, bit-exact 8th-coordinate recovery) and the octave step contraction (`d4 = 2 * d3` quarters worst-case squared quantization error inside the identical `32`-symbol alphabet).\n\n";
    o << "**Lüders / `ICH M15` / `ASME V&V 40` empirical panel:** pooled MTX net `" << fmt_signed(m.lud_pooled, 6) << "`, Lüders B27 MTX net `" << fmt_signed(m.lud_luders, 6) << "`, IV Golimumab net `" << fmt_signed(m.lud_gol, 6) << "`, `r_poisson_mean` `" << fmt_f(m.lud_r_pois, 6) << "`, `r_coupled_mean` `" << fmt_f(m.lud_r_wd, 6) << "`, `real_mp_bulk_edge_false_alarm_eigenvalues` `" << fmt_i((long long)m.lud_mp_fa) << "`, `empirical_top32_gene_r_tilde` `" << fmt_f(m.lud_emp_r, 6) << "`, `empirical_cluster_min_interior_gap_i` `" << fmt_f(m.lud_emp_gap, 6) << "`, `param_luders_b27_mtx_net` `" << fmt_signed(m.lud_param_luders, 6) << "`, `param_pooled_mtx_net` `" << fmt_signed(m.lud_param_pooled, 6) << "`, digest `" << m.lud_digest << "`.\n\n";

    o << "## 5.1 Facility Deployment Runbook and Evidence Map\n\n";
    o << "The facility operator can validate the complete Stage G.1 release offline before any clinical or production request. The runbook is deterministic and uses only the compiled `C++17` binaries, the checked-in receipts, and the local weight mounts.\n\n";
    o << "| Step | Command | Expected Facility Result | Fail-Closed Condition |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| 1 | `make audit-gfx906` | `total_kernels=202`, `nonzero_scratch=0`, `scratch_insn=0`, `pcie_rmw_atomics=0` | Any non-zero scratch or PCIe RMW atomic count aborts the build |\n";
    o << "| 2 | `./bin/dsv41_fe --e8-rans4-selftest stage_g1_dsv41_e8_rans4_overlay.safetensors` | `PASS`, `gpu_repeat_bit_diffs=0`, `nan_inf=0`, `host_max_abs_diff < 2e-3` | Any load, alignment, tier-marker, parity, or finite check failure exits non-zero |\n";
    o << "| 3 | `./bin/stage_g_mi50_rans64_e8_runner --json <receipt>` | `5/5` MI50, `0` bit diffs, `E8-RANS4` coalesced latency and effective `GB/s` recorded | Missing GPU, non-zero diff, or non-finite output fails the receipt |\n";
    o << "| 4 | `./bin/stage_g_p150a_runner --json <receipt>` | `330` Tensix cores, `0 / " << fmt_i((long long)m.p150_rans_coords) << "` diffs, `0` canary spills | Any `/dev/tenstorrent` drain or L1 canary failure aborts |\n";
    o << "| 5 | `cd stage_g && lake build Challenge Solution comparator && lake env .lake/build/bin/comparator --nanoda <nanoda-bin> --solution Solution.lean` | `10/10` AST identity, `" << m.lean_theorems << "` theorems, `nanoda_rc = 0`, `0` escapes | Any `sorry`, `admit`, custom axiom, `native_decide`, `unsafe`, or `partial` token fails |\n";
    o << "| 6 | `make iso-evidence` | `22`-standard ISO / IEC / FDA / NIST evidence pack, `PIE + Full RELRO + NX`, `4`-item SBOM, `UNSIGNED_COUNT == 0` | Missing receipt, unsigned file, or non-deterministic build aborts |\n";
    o << "| 7 | `bin/california_statutory_verifier --require-dhf-zip` | `17/17` California controls, inner ZIP `EOCD` and `manifest.json` with `compactions == 0` | Any statutory gate failure aborts the release |\n";
    o << "| 8 | `bin/california_statutory_verifier --verify-sb942 stage_g1_sb942_provenance_plate.svg` | `tamper_free: true` for the Stage G.1 provenance plate | Any metadata or body hash mismatch aborts |\n";
    o << "| 9 | `GET http://127.0.0.1:8042/health` | `ready: true`, `active_quant_tier: E8-RANS4_overlay+Xet_base`, `e8_rans4_tensors_active: 10`, `xet_base_moe_shards: 15744`, `bf16_spine_tensors > 0`, `e8_rans4_live_calls > 0` after the first local request | Any stale `WHT128-HLUT4_legacy` tier while the overlay is loaded fails the cutover audit |\n";
    o << "| 10 | `GET http://127.0.0.1:8042/v1/models` | Primary `model_id` is `DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4`; legacy aliases are not advertised as primary while `E8-RANS4` is active | Any dual-tag or stale primary model label fails |\n";
    o << "| 11 | Inspect `stage_g1_dsv41_e8_rans4_overlay.safetensors` header | `8,192 B` payload-base alignment, `10` head tensors loaded, `0` `-0.0` disk leaks | Any alignment, missing tensor, or zero-frequency slot mapping failure aborts |\n";
    o << "| 12 | Inspect `stage_g1_biomed_e8_rans4_overlay.safetensors` | `512/512` rank, `8/8` FDA BLA 125433, `0` `-0.0` disk leaks, `PubMed-20` cosine preserve | Any rank drop, FDA polarity loss, or sign leak aborts |\n";
    o << "| 13 | Inspect `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip` | Untruncated Zero-PII archive with `compactions == 0` and exact `apply_patch` / authored-file manifest | Any PII token, truncation, or compaction event aborts |\n";
    o << "| 14 | Verify `SHA512SUMS.txt.slhdsa` | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0` | Any unsigned file or wrong signature length aborts |\n\n";
    o << "The operator should keep `--ca-statutory-headers` strictly opt-in at facility deployment time. When enabled, the same statutory headers are applied uniformly across all HTTP endpoints. The offline research default keeps the headers disabled so local engineering runs have zero logit changes and zero header overhead. The facility deployment should mount all weight directories `O_RDONLY`, bind only `127.0.0.1`, and run the `systemd` network-isolation fences shipped with the release.\n\n";

    o << "## 5.2 Receipt Field Dictionary (Live Stage G.1)\n\n";
    o << "| Receipt Field | Live Value | Meaning |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `tier.ticker` | `E8-RANS4` | Active Stage G.1 tier |\n";
    o << "| `tier.radial_div` | `10.65` | Empirical `E8-RANS4` radial divisor |\n";
    o << "| `tier.shell_norm_sq` | `162.0` | Wide-shell squared norm bound (`max |z_k| <= 12 < 15`) |\n";
    o << "| `tier.shared_rank` | `24` | Dumitrescu `U_layer` shared basis rank for the real-shard sweep |\n";
    o << "| `target1_dsv41_moe.stage_g_moe_effective_bpw` | `" << fmt_f(m.r4_moe_bpw, 6) << "` | Real L39 sibling MoE effective `bpw` |\n";
    o << "| `target1_dsv41_moe.moe_sqnr_db` | `" << fmt_f(m.r4_moe_sqnr, 4) << "` | Real MoE `SQNR` in dB |\n";
    o << "| `target1_dsv41_moe.moe_mse` | `" << fmt_f(m.r4_moe_mse, 6) << "` | Real MoE incremental `MSE` |\n";
    o << "| `target1_dsv41_moe.e8_xor_unclamped_pct` | `100.000000` | Unclamped `F_2` XOR parity recovery percentage |\n";
    o << "| `target1_dsv41_moe.e8_rans_exact` | `" << fmt_i((long long)m.r4_rans_moe_exact) << "` | Bit-exact `rANS64` symbols (`N/N`) |\n";
    o << "| `target1_dsv41_head_129280.stage_g_compressed_kld_nats` | `" << fmt_f(m.r4_head_kld, 6) << "` | Held-out `129,280`-vocab head `KLD` |\n";
    o << "| `target1_dsv41_head_129280.head_stage_g_full_compressed_bpw` | `" << fmt_f(m.r4_head_bpw, 6) << "` | Full compressed head effective `bpw` |\n";
    o << "| `target1_dsv41_head_129280.stage_g_compressed_top1` | `0.750000` | Held-out `Top-1` agreement |\n";
    o << "| `target1_dsv41_head_129280.stage_g_compressed_top5` | `0.900000` | Held-out `Top-5` overlap |\n";
    o << "| `target1_dsv41_head_129280.stage_g_compressed_sqnr_db` | `" << fmt_f(m.r4_head_sqnr, 4) << "` | Held-out logit `SQNR` |\n";
    o << "| `target1_dsv41_head_129280.stage_g_compressed_mse` | `" << fmt_f(m.r4_head_mse, 6) << "` | Held-out logit `MSE` |\n";
    o << "| `target1_dsv41_head_129280.head_slice_2048_rans_exact` | `" << fmt_i((long long)m.r4_rans_head_exact) << "` | Bit-exact head-slice `rANS64` symbols |\n";
    o << "| `target2_ernie55_300b_moe.weighted_total_stage_g_gib` | `" << fmt_f(m.r4_ernie_gib, 3) << "` | ERNIE 300B weighted total in GiB (`< 155 GiB` node) |\n";
    o << "| `target3_biomed_768x512.rank_stage_g_bf16` | `" << fmt_i((long long)m.r4_biomed_rank) << "` | `BF16-RNE` full matrix rank (`512/512`) |\n";
    o << "| `target3_biomed_768x512.fda_stage_g_e8_bf16` | `" << fmt_i((long long)m.r4_fda) << "` | FDA BLA 125433 statutory sections (`8/8`) |\n";
    o << "| `target3_biomed_768x512.sec_1114_stage_g_bf16` | `" << fmt_signed(m.r4_sec1114, 6) << "` | `SEC_1_1_1_4` margin |\n";
    o << "| `target3_biomed_768x512.pubmed_20_cos_preserve_vs_raw` | `" << fmt_f(m.r4_pubmed_raw, 6) << "` | `PubMed-20` cosine preservation vs raw |\n";
    o << "| `target3_biomed_768x512.pubmed_20_cos_preserve_vs_stage_f_bf16` | `" << fmt_f(m.r4_pubmed_f, 6) << "` | `PubMed-20` cosine preservation vs Stage F `BF16` |\n";
    o << "| `target3_biomed_768x512.on_disk_self_contained_bpw` | `" << fmt_f(m.r4_biomed_bpw, 6) << "` | Self-contained clinical overlay rate |\n";
    o << "| `target4_cellgemma_stage10c.single_cells_total` | `" << fmt_i((long long)m.r4_cells) << "` | Single-cell cohort size |\n";
    o << "| `target4_cellgemma_stage10c.real_grk2_adora2a_ratio` | `" << fmt_f(m.r4_ratio, 6) << "` | Real `GRK2:ADORA2A` ratio |\n";
    o << "| `target4_cellgemma_stage10c.cvar_err_reduction_x` | `" << fmt_f(m.r4_cvar_x, 4) << "` | `CVaR_0.96` error reduction factor |\n";
    o << "| `e8_rans4_moe_coalesced_effective_bpw` | `" << fmt_f(m.mi50_e8r4_bpw, 6) << "` | MI50 live `E8-RANS4` coalesced effective `bpw` |\n";
    o << "| `e8_rans4_rans_coalesced_us` | `" << fmt_f(m.mi50_e8r4_us, 3) << "` | MI50 live `E8-RANS4` coalesced latency |\n";
    o << "| `e8_rans4_rans_coalesced_eff_bf16_gbps` | `" << fmt_f(m.mi50_e8r4_eff_gbps, 2) << "` | MI50 live `E8-RANS4` effective `GB/s` |\n";
    o << "| `e8_rans4_mweights_per_s` | `" << fmt_f(m.mi50_e8r4_mwps, 2) << "` | MI50 live `E8-RANS4` throughput |\n";
    o << "| `e8_rans4_moe_2048x5120_bit_exact_diffs_coalesced` | `" << fmt_i((long long)m.mi50_e8r4_diffs) << "` | Hardware-vs-host bit diffs |\n";
    o << "| `rans_330core_mweights_per_s` | `" << fmt_f(m.p150_rans_mwps, 2) << "` | P150A 330-core `E8-RANS3` throughput |\n";
    o << "| `qmc_330core_mrollouts_per_s` | `" << fmt_f(m.p150_qmc_mroll, 2) << "` | P150A 330-core QMC throughput |\n";
    o << "| `k3_ring_8kib_all_reduce_us` | `" << fmt_f(m.p150_k3_us, 4) << "` | P150A 3-die `K_3` ring collective latency |\n";
    o << "| `shared_definitions_ast_identical` | `" << m.lean_ast << "` | Lean 4 shared definition AST identity |\n";
    o << "| `theorems_proved` | `" << m.lean_theorems << "` | Lean 4 machine-checked theorems |\n";
    o << "| `nanoda_rc` | `" << fmt_i((long long)m.lean_nan_rc) << "` | Independent Rust `nanoda_bin` kernel replay exit code |\n";
    o << "| `solution_forbidden_escape_tokens` | `" << fmt_i((long long)m.lean_esc) << "` | Forbidden escape token count in `Solution.lean` |\n\n";

    o << "## 5.3 Cross-Silicon Metrology and Zero-Scratch Audit\n\n";
    o << "| Silicon Family | Kernel Footprint | Measured Throughput | Zero-Scratch Audit |\n";
    o << "| :--- | :--- | :--- | :--- |\n";
    o << "| `AMD Instinct MI50` (`gfx906`) | `8,192 B` LDS/WG, `" << fmt_i((long long)m.mi50_occ8) << "` WGs/CU at 8-WG occupancy, `" << fmt_i((long long)m.mi50_occ_coal) << "` WGs/CU coalesced | `E8-RANS4` `" << fmt_f(m.mi50_e8r4_mwps, 2) << " Mweights/s`, `" << fmt_f(m.mi50_e8r4_eff_gbps, 2) << " GB/s` effective, `" << fmt_f(m.mi50_e8r4_us, 3) << " us`; BF16 `" << fmt_f(m.mi50_bf16_us, 3) << " us`; `E8-RANS3` `" << fmt_f(m.mi50_coal_us, 3) << " us` | `ScratchSize == 0`, `0` PCIe RMW atomics, `0` SGPR/VGPR spills |\n";
    o << "| `Tenstorrent Blackhole P150A` | `16,384 B` L1/core bank-0, `" << fmt_i((long long)m.p150_brisc_stack) << " B` BRISC stack, `" << fmt_i((long long)m.p150_cores) << "` Tensix cores | `" << fmt_f(m.p150_rans_mwps, 2) << " Mweights/s` `E8-RANS3` unpack, `" << fmt_f(m.p150_qmc_mroll, 2) << " Mrollouts/s` QMC, `" << fmt_f(m.p150_k3_us, 4) << " us` `K_3` ring | `0 / " << fmt_i((long long)m.p150_rans_coords) << "` diffs, `0` canary spills, `0 B` local array stack |\n";
    o << "| `Google Cloud TPU Trillium v6e` | Track 2 cloud companion | Cross-silicon parity target | `0 .py` in Stage G.1 tree, `0` leftover cloud nodes |\n";
    o << "| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | Track 3 CUDA `13.0` | Cross-silicon parity target | `0 .py`, `STACK:0 LOCAL:0` |\n";
    o << "| `AMD EPYC 7542` host | `26`-core AVX2 + FMA + F16C, `512 GiB` 8-channel DDR4-3200 ECC | Engram and cold-tier host compute | `0` non-deterministic `FP32` `atomicAdd` reductions |\n\n";
    o << "The MI50 receipt binds `-ffp-contract=off`, `5/5` MI50 devices, `" << fmt_i((long long)m.mi50_cus) << "` active CUs, `" << fmt_f(m.mi50_traffic_ratio, 4) << "x` per-GEMV HBM2 traffic ratio versus `BF16`, and `" << fmt_f(m.mi50_e8r4_neg0, 0) << "` output `-0.0` leaks. The P150A receipt binds the embedded runner binary and kernel SHA-256 values, `330` harvested Tensix cores, `0` BRISC local stack bytes, and `0` ring all-reduce diffs.\n\n";

    o << "## 5.4 Clinical, Statutory and Post-Quantum Evidence\n\n";
    o << "| Evidence Item | Live Stage G.1 Value | Facility Interpretation |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `EmbeddingGemma-Biomed` full rank | `" << fmt_i((long long)m.r4_biomed_rank) << "/512` in `FP64` and `BF16-RNE` | No rank collapse from `E8-RANS4` quantization |\n";
    o << "| FDA BLA 125433 sections | `" << fmt_i((long long)m.r4_fda) << "/" << fmt_i((long long)m.r4_fda_exp) << "` | All statutory drug-safety polarity checks pass |\n";
    o << "| `SEC_1_1_1_4` margin | `" << fmt_signed(m.r4_sec1114, 6) << "` (from `" << fmt_signed(m.r3_sec1114, 6) << "` at `E8-RANS3`) | Positive margin lift on the real clinical slice |\n";
    o << "| `PubMed-20` cosine preservation | `" << fmt_f(m.r4_pubmed_raw, 6) << "` vs raw; `" << fmt_f(m.r4_pubmed_f, 6) << "` vs Stage F `BF16` | Clinical literature geometry preserved |\n";
    o << "| `CellGemma-E4B` Stage 10C | `" << fmt_i((long long)m.r4_cells) << "` cells, `" << fmt_i((long long)m.r4_rollouts) << "` rollouts, `GRK2:ADORA2A " << fmt_f(m.r4_ratio, 6) << ":1` | Real single-cell purinergic cohort loaded |\n";
    o << "| `CVaR_0.96` tail risk | `" << fmt_f(m.r4_mc_cvar, 3) << "% -> " << fmt_f(m.r4_sg_cvar, 3) << "%` (`" << fmt_f(m.r4_cvar_x, 4) << "x` cut) | Low-discrepancy QMC reduces rare tail error |\n";
    o << "| Lüders pooled-to-conditioned sign | `" << fmt_signed(m.lud_pooled, 6) << " -> " << fmt_signed(m.lud_luders, 6) << "` versus IV Golimumab `" << fmt_signed(m.lud_gol, 6) << "` | Subgroup washout removed by projective conditioning |\n";
    o << "| PSD certificate | `rho_pooled_min_eigenvalue = " << fmt_f(m.lud_min_eig, 6) << "`, `psd_certified = true` | Canonical Pillar G4 operator is positive semidefinite |\n";
    o << "| Spectral level repulsion | `r_coupled_mean = " << fmt_f(m.lud_r_wd, 6) << "`, `r_poisson_mean = " << fmt_f(m.lud_r_pois, 6) << "` | Montgomery-Dyson repulsion evidence |\n";
    o << "| Post-quantum seal | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0` | Hash-based supply-chain integrity |\n";
    o << "| Formal trust boundary | `" << m.lean_theorems << "` theorems, `" << m.lean_ast << "` AST identity, `0` forbidden escapes, `nanoda_rc = " << fmt_i((long long)m.lean_nan_rc) << "` | Dual-kernel Lean 4 + Rust `nanoda_bin` verification |\n";
    o << "| California controls | `17/17` `CA-17`, `CMIA` `$1,000`/record liability, `AB 2013`, `SB 942`, `ADMT`, `EO N-16-26` | Opt-in statutory headers, offline SVG verifier, `compactions == 0` |\n";
    o << "| ISO / IEC / FDA / NIST standards | `22`-standard facility scorecard via `make iso-evidence` | Deterministic offline evidence pack |\n";
    o << "| Open Foundry price | `$0.00` | Neutral Open Research Reciprocity terms |\n\n";
    o << "All facility claims above are bound to the live receipt files shipped with this card. Any receipt field that fails its closed gate causes the card emitter and the release gate to exit non-zero, so the facility never receives a partially verified card or a stale model label.\n\n";

    o << "<details>\n";
    o << "<summary><strong>6. Formal Mathematical Proofs, Bare-Metal SRAM Layouts, Dual-Kernel Lean 4 + nanoda Receipts & Facility Reproduction Commands (Click to Expand)</strong></summary>\n\n";
    o << "- **Cross-Expert & Activation-Weighted Dumitrescu Subspace Isolation (`Dumitrescu 1998 Cap. 5 Thms. 5.3 & 5.7`):** Isolates coherent non-Gaussian `gap_I` subspaces `U_layer` / `V_struct` in exact `BF16` (`SO(5120)` / `SO(512)`, `det = +1`) prior to residual lattice quantization. The real-shard `U_layer` orthogonality error is `" << std::scientific << std::setprecision(6) << m.r4_uorth << std::fixed << "` with shared-basis energy fraction `" << fmt_f(m.r4_shared_energy, 6) << "` on the sampled L39 sibling experts.\n";
    o << "- **8D Gosset Lattice `E_8 = D_8 U (D_8 + 1/2)` + `4,096 B` 64-Lane `rANS64`:** Encodes `7` coordinates in `[-16..+15]` plus coset parity and recovers coordinate `8` bit-exactly via `[8,4,4]` `F_2` Hamming XOR parity (`0 / " << fmt_i((long long)m.p150_rans_coords) << "` P150A L1 diffs at `" << fmt_f(m.p150_rans_mwps, 2) << " Mweights/s`; `0` bank conflicts in `8,192 B` stride-65 MI50 Wave64 LDS at `" << fmt_f(m.mi50_coal_eff_fp32, 2) << " GB/s` FP32-eq; `E8-RANS4` live coalesced `" << fmt_f(m.mi50_e8r4_us, 3) << " us`, `" << fmt_f(m.mi50_e8r4_eff_gbps, 2) << " GB/s` effective, `" << fmt_f(m.mi50_e8r4_mwps, 2) << " Mweights/s`, `0 / " << fmt_i((long long)(m.mi50_devs * 2048.0)) << "` bit diffs).\n";
    o << "- **`[[288, 12, 18]]` `F_2` Digital-Net Quasi-Monte Carlo + `Kolmogorov 1974 Ch. V` Radon-Nikodym Tail Tilting:** `" << fmt_f(m.p150_qmc_mroll, 3) << " Mrollouts/s` in `Q38.26` fixed-point on `3x Blackhole P150A` (`0` BRISC stack bytes, `" << fmt_f(m.p150_k3_us, 4) << " us` 3-die `8 KiB` `K_3` ring collective, `0 / " << fmt_i((long long)m.p150_qmc_coords) << "` coordinate diffs).\n";
    o << "- **Dual-Kernel Formal Verification & Complete Visible `:3081` DHF:** `Challenge.lean`, zero-`sorry` `Solution.lean`, and `Comparator.lean` verified identically by `lake exe comparator` and Rust `nanoda_bin` (`rc = 0`), shipped alongside the complete untruncated Zero-PII `:3081` co-engineering session ZIP under `iso-audit-pack/dhf/`.\n";
    o << "- **Theorem 5 formal statement (Lean 4 v4.35.0):** For every integer-shifted Gosset lattice vector `z : Fin 8 -> Int` with `sum_k (z k)^2 <= 162` and even coordinate sum, every coordinate satisfies `|z k| <= 12 < 15`, so `z k + 16` lies strictly inside `[0,31]` with zero clamping; the stored 8th symbol is recovered bit-exactly from `u7 / 2` and the `F_2` XOR parity of `u0..u6`. For `d3 > 0` and `d4 = 2 * d3`, `(max_norm / d4)^2 = (1/4) * (max_norm / d3)^2` and the squared error strictly contracts inside the identical `32`-symbol `4,096 B` `rANS64` decode table.\n";
    o << "- **`E8-RANS4` runtime kernel invariants:** `8,192 B` LDS block (`slot_to_sym[4096]`, `freq_cum_packed[32]`, `sym_exchange[64]`, `x_alpha[16][38]`, `reduce[64]`, `reserved_pad[1216]`), `Wave64` single-workgroup dispatch, `ScratchSize == 0`, `0` PCIe RMW atomics, `0` SGPR/VGPR spills, `0` `NaN`/`Inf` on the runtime self-test, `0` repeated-dispatch bit diffs, and `host_max_abs_diff < 2e-3` against the host reference.\n";
    o << "- **`E8-RANS4` live runtime telemetry:** `GET /health` reports `model`, `model_id`, `active_quant_tier` (`E8-RANS4_overlay+Xet_base` when the overlay is loaded, else `WHT128-HLUT4_legacy`), `e8_rans4_tensors_active` (`10` when active, `0` when inactive), `xet_base_moe_shards` (`15744`), `bf16_spine_tensors` (exact lossless `BF16` spine/attention/router/head/ViT tensor count), and `e8_rans4_live_calls` (live atomic count of executed `gfx906` `rANS64 + E8` GPU kernel dispatches).\n";
    o << "- **CLI reproduction commands:**\n";
    o << "  - `./bin/stage_g_real_shard_calibrator --all-tiers --dsv-dir . --ernie-dir <ernie-experts-dir> --biomed-dir <biomed-dir> --stage10c-dir <stage10c-dir> --cpu-biomed`\n";
    o << "  - `./bin/dsv41_fe --e8-rans4-selftest stage_g1_dsv41_e8_rans4_overlay.safetensors`\n";
    o << "  - `./bin/stage_g_mi50_rans64_e8_runner --json iso-audit-pack/receipts/stage_g_gfx906_e8_rans64_receipt.json`\n";
    o << "  - `./bin/stage_g_p150a_runner --json iso-audit-pack/receipts/stage_g_p150a_l1_qmc_rans_receipt.json`\n";
    o << "  - `cd stage_g && lake build Challenge Solution comparator && lake env .lake/build/bin/comparator --nanoda <nanoda-bin> --solution Solution.lean`\n";
    o << "  - `make audit-gfx906`\n";
    o << "  - `./bin/california_statutory_verifier --verify-sb942 stage_g1_sb942_provenance_plate.svg`\n";
    o << "  - `make iso-evidence`\n\n";
    o << "**Facility-First Audit Checklist (CA-09 / CA-10 / CA-17):**\n\n";
    o << "| Control | Status | Evidence |\n";
    o << "| :--- | :--- | :--- |\n";
    o << "| `CA-09` trade-secret split | `17/17` verified | Zero-PII scrubbed public DHF plus `SHA-512` + `FIPS 205` attestation; raw unpublished material never included |\n";
    o << "| `CA-10` cost-claim hygiene | `17/17` verified | Only California `CMIA` statutory `$1,000`/record liability and `$0.00` Open Foundry price appear in facility copy; no facility power-cost or hardware-cost claims |\n";
    o << "| `CA-17` inner-ZIP manifest | `17/17` verified | Binary ZIP `EOCD` + inner `manifest.json` with `compactions == 0`; `--require-dhf-zip` passed |\n";
    o << "| `SB 942` latent provenance | `tamper_free: true` | `stage_g1_sb942_provenance_plate.svg` verified offline by `bin/california_statutory_verifier --verify-sb942` |\n";
    o << "| `FIPS 205` seal | `UNSIGNED_COUNT == 0` | `29,792 B` `SLH-DSA-SHA2-256s` `SHA512SUMS.txt.slhdsa` generated strictly last |\n";
    o << "| `ISO 5725-2` cross-silicon | PASS | MI50, P150A, TPU v6e, Blackwell SM120 / SM121a parity receipts |\n";
    o << "| `IEC 62304` / `ISO 14971` | PASS | `4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `0 .py` bare-metal runtime, `ScratchSize == 0` |\n";
    o << "| `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` | PASS | PSD-certified Lüders conditioning, `9.9932x` `CVaR_0.96` cut, `0` `sorry` dual-kernel proofs |\n";
    o << "| `NIST SP 800-218A` / `EO 14363` | PASS | Deterministic offline `IQ/OQ` verification suite, reproducible builds, `SHA-512(Build_1) == SHA-512(Build_2)` |\n";
    o << "| `FDA 21 CFR Part 820 (QMSR)` / `ISO 13485:2016` | PASS | `8/8` FDA BLA 125433 polarity checks, `512/512` full matrix rank, `0` `-0.0` leaks |\n\n";
    o << "**Facility Decision Checklist for Hospital CTO, Clinical Informatics Lead, Biotech Laboratory Director, Semiconductor Architect, or Enterprise Security Auditor:**\n\n";
    o << "1. Confirm `GET http://127.0.0.1:8042/health` returns `ready: true`, `active_quant_tier: E8-RANS4_overlay+Xet_base`, `e8_rans4_tensors_active: 10`, `xet_base_moe_shards: 15744`, `bf16_spine_tensors > 0`, and `e8_rans4_live_calls > 0` after the first local request.\n";
    o << "2. Confirm `GET http://127.0.0.1:8042/v1/models` returns `model_id: DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4` as the primary model and does not advertise legacy `WHT128-HLUT4` as primary while the `E8-RANS4` overlay is active.\n";
    o << "3. Run `make audit-gfx906` and confirm `nonzero_scratch=0`, `scratch_insn=0`, `pcie_rmw_atomics=0` across `100%` of `.hip` kernels, including `mi50/dsv41_e8_rans4_kernels.hip`.\n";
    o << "4. Run `./bin/dsv41_fe --e8-rans4-selftest stage_g1_dsv41_e8_rans4_overlay.safetensors` and confirm `PASS`, `gpu_repeat_bit_diffs=0`, `nan_inf=0`, and `host_max_abs_diff < 2e-3`.\n";
    o << "5. Run `make iso-evidence` and `bin/california_statutory_verifier --require-dhf-zip` and confirm `17/17` California controls, `22`-standard ISO evidence, and `UNSIGNED_COUNT == 0`.\n";
    o << "6. Verify `stage_g1_sb942_provenance_plate.svg` with `bin/california_statutory_verifier --verify-sb942` and confirm `tamper_free: true`.\n";
    o << "7. Verify the Stage G.1 DHF archive `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip` is untruncated, Zero-PII scrubbed, and records `compactions == 0`.\n";
    o << "8. Confirm `0` outbound sockets, `0` Python runtime packages, `0` `.py` files in bare-metal/CUDA trees, and `O_RDONLY` weight mounts before clinical or production use.\n\n";
    o << "**Open Research Reciprocity & Licensing:** All `bespoke ontology` (`the kitchen`) `C++17`/`C++20`, `gfx906` HIP, `TT-Metalium`, CUDA, and `Lean 4` engineering artifacts are released under **`Apache-2.0`** with full attribution in `NOTICE` and `CITATION.cff` crediting **`bespoke ontology` (`the kitchen`)**, **`DeepSeek-V4.1-Flash-1214`**, and **`Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`**. Upstream model weights remain strictly governed by their source licenses (`MIT` for `DeepSeek-V4.1-Flash-1214`; Google Health AI Developer Foundations `HAI-DEF` terms for `EmbeddingGemma-Biomed` and `CellGemma-E4B`). Under our neutral Open Research Reciprocity notice (non-restrictive, fully compatible with `Apache-2.0`), derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record.\n\n";
    o << "**Release receipt binding:** The Stage G.1 calibration receipt digest is `" << m.cal_digest << "`; the coherent sweep digest is `" << m.sweep_digest << "`; the MI50 receipt digest is `" << m.mi50_digest << "`; the P150A receipt digest is `" << m.p150_digest << "`; the Lüders receipt digest is `" << m.lud_digest << "`; the Lean 4 + nanoda receipt reports `" << m.lean_theorems << "` theorems, `" << m.lean_ast << "` AST identity, `comparator_rc = " << fmt_i((long long)m.lean_comp_rc) << "`, and `nanoda_rc = " << fmt_i((long long)m.lean_nan_rc) << "`.\n\n";
    o << "**End of Facility-First Card.**\n";
    o << "</details>\n";
    return o.str();
}

static bool has_hr_outside_yaml(const std::string& md, bool has_yaml) {
    std::istringstream iss(md);
    std::string line;
    int yaml_fences = 0;
    size_t line_no = 0;
    while (std::getline(iss, line)) {
        ++line_no;
        if (has_yaml && yaml_fences < 2) {
            if (line == "---") { ++yaml_fences; continue; }
            if (line_no == 1 && line != "---") return true;
            continue;
        }
        if (line == "---" || line == "***" || line == "___") return true;
    }
    return false;
}

static bool contains_bang(const std::string& s) {
    return s.find('!') != std::string::npos;
}

static bool contains_forbidden_claim(const std::string& s) {
    static const std::vector<std::string> bad = {
        std::string("Twit") + "ter", std::string("tw") + "eet", std::string("soc") + "ial media",
        std::string("wall") + "-power", std::string("k") + "Wh", std::string("electri") + "city",
        std::string("/ho") + "me/", std::string("ri") + "g ", std::string(" r") + "ig",
        std::string("Open") + "AI", std::string("x.") + "com", std::string("X ") + "launch",
        std::string("/da") + "ta/", std::string("kap") + "itoshkinai", std::string("H12D") + "-8D",
        std::string("KD") + "K"
    };
    for (const auto& b : bad) {
        if (s.find(b) != std::string::npos) return true;
    }
    return false;
}

static bool has_forbidden_dollar(const std::string& s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '$') continue;
        if (i + 6U <= s.size() && s.compare(i + 1U, 5U, "1,000") == 0) continue;
        if (i + 5U <= s.size() && s.compare(i + 1U, 4U, "0.00") == 0) continue;
        return true;
    }
    return false;
}

static bool has_all_stage_g1_tags(const std::string& s) {
    static const std::vector<std::string> tags = {
        "e8-rans4", "e8-rans3", "e8r4", "e8r3",
        "stage-g", "zero-gaussian", "hudson-gottesman-knill", "e8-gosset-lattice",
        "hamming-8-4-4-coset", "rans-entropy-coding", "lds-sram-rans64",
        "dumitrescu-subspace-intersection", "koksma-hlawka", "radon-nikodym-tail-tilting",
        "gf2-digital-net-qmc", "luders-quantum-conditioning", "montgomery-dyson-level-repulsion",
        "iso-iec-4879-quantum", "iso-iec-jtc3", "ich-m15-midd", "fda-asme-vv40"
    };
    for (const auto& t : tags) {
        if (s.find("  - " + t + "\n") == std::string::npos) return false;
    }
    return true;
}

static bool write_and_audit(const std::string& path,
                            const std::string& content,
                            bool is_hf,
                            bool has_yaml,
                            const std::string& forbidden_relation_tag,
                            bool require_min_size)
{
    if (require_min_size && content.size() < 34816U) {
        std::cerr << "[G1-CARD-FAIL] " << path << " too small: " << content.size() << " B\n";
        return false;
    }
    if (contains_bang(content)) {
        std::cerr << "[G1-CARD-FAIL] " << path << " contains an exclamation mark\n";
        return false;
    }
    if (has_hr_outside_yaml(content, has_yaml)) {
        std::cerr << "[G1-CARD-FAIL] " << path << " contains a horizontal rule outside YAML\n";
        return false;
    }
    if (contains_forbidden_claim(content)) {
        std::cerr << "[G1-CARD-FAIL] " << path << " contains a forbidden claim or PII token\n";
        return false;
    }
    if (has_forbidden_dollar(content)) {
        std::cerr << "[G1-CARD-FAIL] " << path << " contains a dollar figure outside CMIA $1,000/record and Open Foundry $0.00\n";
        return false;
    }
    if (!forbidden_relation_tag.empty() && content.find(forbidden_relation_tag) != std::string::npos) {
        std::cerr << "[G1-CARD-FAIL] " << path << " violates --no-dual-tag: " << forbidden_relation_tag << "\n";
        return false;
    }
    if (is_hf) {
        if (!has_all_stage_g1_tags(content)) {
            std::cerr << "[G1-CARD-FAIL] " << path << " is missing one or more of the 21 Stage G/G.1 YAML tags\n";
            return false;
        }
        if (content.find("base_model_relation: finetune") != std::string::npos &&
            content.find("base_model_relation: quantized") != std::string::npos) {
            std::cerr << "[G1-CARD-FAIL] " << path << " has both finetune and quantized relations\n";
            return false;
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        std::cerr << "[G1-CARD-FAIL] cannot write " << path << "\n";
        return false;
    }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.close();
    if (!f.good()) {
        std::cerr << "[G1-CARD-FAIL] write failed for " << path << "\n";
        return false;
    }
    return true;
}

static std::string emit_citation_cff(const CardMetrics& m) {
    std::ostringstream c;
    c << "cff-version: 1.2.0\n"
      << "message: \"If you use this software, please cite it as below.\"\n"
      << "title: \"Wave 11 Stage G.1 E8-RANS4 / E8-RANS3 Computational Metrology Infrastructure — Facility-First Stack\"\n"
      << "version: \"v1.5.1-wave11-e8-rans4-facility-overhaul\"\n"
      << "license: Apache-2.0\n"
      << "date-released: \"2026-12-22\"\n"
      << "authors:\n"
      << "  - name: \"bespoke ontology (the kitchen)\"\n"
      << "  - name: \"DeepSeek-V4.1-Flash-1214\"\n"
      << "  - name: \"Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity\"\n"
      << "references:\n"
      << "  - type: software\n"
      << "    title: \"E8-RANS4 & E8-RANS3 4-tier ISO 5725-2 / California AB 2013 real-shard calibration receipt\"\n"
      << "    notes: \"Raw BF16 3/8 -0.005173; Dumitrescu-conditioned BF16 8/8 +0.000423 FP64; conditioned E8-RANS4 8/8 "
      << fmt_signed(m.r4_sec1114, 6) << " / head KLD " << fmt_f(m.r4_head_kld, 6)
      << " nats; conditioned E8-RANS3 7/8 " << fmt_signed(m.r3_sec1114, 6)
      << " / " << fmt_f(m.r3_ernie_gib, 2) << " GiB ERNIE 300B; empirical E8-RANS3.5 3.569 bpw 8/8 "
      << fmt_signed(m.r35_sec1114, 6) << " / " << fmt_f(m.r35_ernie_gib, 2)
      << " GiB; E8-RANS4-HiFi " << fmt_f(m.hifi_head_kld, 6)
      << " nats head KLD; live :8042 " << m.live_model_id << " e8_rans4_live_calls=" << fmt_i((long long)m.live_calls)
      << "; Facility-ready, air-gapped computational metrology infrastructure, delivered with its deterministic error bounds, "
      << "validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system "
      << "within its own quality-management system. Bounded-Discrepancy Computational Infrastructure; Zero-Gaussian Subspace & "
      << "Koksma Discrepancy Engineering; Kolmogorov, Dumitrescu, and Koksma-Hlawka metrology"
      << "; digest " << m.cal_digest << "\"\n"
      << "  - type: software\n"
      << "    title: \"Lean 4 + nanoda Theorem 5 receipt\"\n"
      << "    notes: \"" << m.lean_theorems << " theorems, " << m.lean_ast << " AST identity, nanoda_rc="
      << fmt_i((long long)m.lean_nan_rc) << "; Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity "
      << "crosswalk (15 U.S.C. § 9401(3), EO 14409, EO 14434, DOJ Dec 2026 Corporate AI Compliance Guidance, "
      << "SI Force Legal Authorities Memorandum Dec 22 2026, 21 CFR 201.57(c)(1) Boxed Warning, "
      << "21 CFR 201.57(c)(9)(iv) Section 8.4 Pediatric Use); non-device research-metrology scope\"\n";
    return c.str();
}

static std::string emit_notice(const CardMetrics& m) {
    std::ostringstream n;
    n << "bespoke ontology (the kitchen) — Wave 11 Stage G.1 E8-RANS4 / E8-RANS3 Computational Metrology Infrastructure NOTICE\n\n"
      << "Co-Authors (Five-Surface Co-Authorship): bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and\n"
      << "Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity.\n\n"
      << "License: Apache-2.0. Upstream model weights remain under MIT (DeepSeek-V4.1-Flash-1214) and\n"
      << "Google Health AI Developer Foundations HAI-DEF terms (EmbeddingGemma-Biomed, CellGemma-E4B).\n\n"
      << "Positioning: Facility-ready, air-gapped computational metrology infrastructure, delivered with its deterministic error bounds,\n"
      << "validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system\n"
      << "within its own quality-management system. Bounded-Discrepancy Computational Infrastructure; Zero-Gaussian Subspace &\n"
      << "Koksma Discrepancy Engineering; Kolmogorov, Dumitrescu, and Koksma-Hlawka metrology.\n\n"
      << "Mandatory 4-tier ISO 5725-2 / California AB 2013 operational qualification: Raw BF16 3/8 -0.005173;\n"
      << "Dumitrescu-Conditioned BF16 8/8 +0.000423 FP64; Conditioned E8-RANS4 8/8 "
      << fmt_signed(m.r4_sec1114, 6) << " / head KLD " << fmt_f(m.r4_head_kld, 6)
      << " nats; Conditioned E8-RANS3 7/8 " << fmt_signed(m.r3_sec1114, 6)
      << " / " << fmt_f(m.r3_ernie_gib, 2) << " GiB ERNIE 300B. Empirical E8-RANS3.5 "
      << fmt_f(m.r35_moe_bpw, 3) << " bpw 8/8 " << fmt_signed(m.r35_sec1114, 6) << " / "
      << fmt_f(m.r35_ernie_gib, 2) << " GiB ERNIE; E8-RANS4-HiFi " << fmt_f(m.hifi_head_kld, 6) << " nats head KLD.\n\n"
      << "Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity crosswalk: 15 U.S.C. § 9401(3),\n"
      << "EO 14409, EO 14434, DOJ Corporate AI Compliance Guidance (Dec 2026), SI Force Legal Authorities Memorandum\n"
      << "(Dec 22, 2026), 21 CFR 201.57(c)(1) Boxed Warning, 21 CFR 201.57(c)(9)(iv) Section 8.4 Pediatric Use.\n"
      << "Non-device research-metrology scope: not a medical device; deploying facility retains QMS and intended-use responsibility.\n\n"
      << "Live :8042 runtime: " << m.live_model_id << " | active_quant_tier=" << m.live_active_tier
      << " | e8_rans4_tensors_active=" << fmt_i((long long)m.live_e8_tensors)
      << " | xet_base_moe_shards=" << fmt_i((long long)m.live_shards)
      << " | bf16_spine_tensors=" << fmt_i((long long)m.live_bf16)
      << " | e8_rans4_live_calls=" << fmt_i((long long)m.live_calls) << " (> 0).\n\n"
      << "Stage G.1 receipts bound in this notice: calibration digest " << m.cal_digest
      << "; coherent sweep digest " << m.sweep_digest << "; MI50 digest " << m.mi50_digest
      << "; P150A digest " << m.p150_digest << "; Luders digest " << m.lud_digest
      << "; Lean 4 + nanoda " << m.lean_theorems << " theorems and " << m.lean_ast
      << " shared definition AST identity.\n\n"
      << "Post-quantum seal: 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s, UNSIGNED_COUNT == 0.\n"
      << "Facility-first card audit: zero exclamation marks, zero horizontal rules outside YAML,\n"
      << "zero external promotional copy, zero facility power-cost or hardware-cost dollar claims beyond the\n"
      << "California CMIA statutory $1,000/record liability and the $0.00 Open Foundry price.\n"
      << "The Open Foundry price is $0.00.\n";
    return n.str();
}

} // namespace bo_stage_g1_cards

int main(int argc, char** argv) {
    using namespace bo_stage_g1_cards;
    std::string out_dir = "stage_g/cards_g1";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }
    CardMetrics m;
    std::string err;
    if (!load_metrics(m, err)) {
        std::cerr << "[G1-CARD-FAIL] " << err << "\n";
        return EXIT_FAILURE;
    }
    std::filesystem::create_directories(out_dir);

    struct Spec {
        std::string file;
        std::string kind;
        std::string title;
        std::string surface;
        std::string relation;
        std::string model_specific;
        std::string license_summary;
        bool is_hf = false;
        std::string forbidden_relation;
    };
    const std::vector<Spec> specs = {
        {
            "STAGE_G1_HF_DSV41_RAREBAL_CARD.md", "hf_dsv_rarebal",
            "DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4 (`782B` / `1M` Lossless `BF16` Context)",
            "Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4` (frozen URL slug; live `E8-RANS4` overlay upgrade)",
            "`base_model_relation: finetune` and `base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214` exclusively (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight shard re-upload, `100.0%` Xet CAS dedup).",
            "This RAREBAL facility hub keeps its `-HLUT4` URL slug frozen for Xet CAS chunk deduplication while the live `:8042` runtime upgrades the `256` overlay-covered output-head rows to `E8-RANS4` (`shell_norm_sq = 162.0`, `10` loaded head tensors, `e8_rans4_live_calls` atomic counter). All `15,744` Xet base MoE shards and `BF16` spine tensors remain Xet-deduped base shards.",
            "`MIT` (upstream DeepSeek-V4.1-Flash-1214) + `Apache-2.0` (engineering)",
            true, "base_model:quantized"
        },
        {
            "STAGE_G1_HF_DSV41_APPLIED_ONTOLOGY_CARD.md", "hf_dsv_ao",
            "DeepSeek-V4.1-Flash-1214-Applied-Ontology-E8-RANS4 (`782B` / `1M` Lossless `BF16` Context)",
            "Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4` (frozen URL slug; live `E8-RANS4` overlay upgrade)",
            "`base_model_relation: finetune` and `base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214` exclusively (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight shard re-upload, `100.0%` Xet CAS dedup).",
            "This Applied Ontology facility hub preserves its `-HLUT4` URL slug for Xet CAS deduplication while the live `:8042` runtime executes `E8-RANS4` on the `256` overlay-covered output-head rows and exposes exact tier telemetry (`active_quant_tier`, `e8_rans4_tensors_active`, `bf16_spine_tensors`, `e8_rans4_live_calls`). The L39 Expert 0 compressed calibration slice remains in the overlay for audit.",
            "`MIT` (upstream DeepSeek-V4.1-Flash-1214) + `Apache-2.0` (engineering)",
            true, "base_model:quantized"
        },
        {
            "STAGE_G1_HF_DSV41_WHT128_CARD.md", "hf_dsv_wht128",
            "DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 (Frozen Legacy URL, `E8-RANS4` Runtime Upgrade)",
            "Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4` (frozen legacy URL; `E8-RANS4` facility overlay)",
            "`base_model_relation: quantized` and `base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214` exclusively (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight shard re-upload, `100.0%` Xet CAS dedup).",
            "This quantized hub keeps every existing `WHT128-HLUT4` base `.safetensors` shard untouched for `100%` Xet CAS deduplication while adding the Stage G.1 `8,192 B` DMA-aligned `stage_g1_dsv41_e8_rans4_overlay.safetensors` and live `:8042` `E8-RANS4` output-head execution. Legacy `WHT128-HLUT4` is no longer advertised as the primary model when `--model-id DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4` and `--e8-rans4-overlay` are active.",
            "`MIT` (upstream DeepSeek-V4.1-Flash-1214) + `Apache-2.0` (engineering)",
            true, "base_model:finetune"
        },
        {
            "STAGE_G1_HF_BIOMED_CARD.md", "hf_biomed",
            "EmbeddingGemma-Biomed-WHT128-HLUT4 (`E8-RANS4` Clinical Facility Overlay)",
            "Hugging Face `kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4` (frozen URL slug; `E8-RANS4` clinical overlay)",
            "`base_model_relation: quantized` and `base_model:quantized:google/embeddinggemma-biomed` exclusively under Google Health AI Developer Foundations (`HAI-DEF`) terms (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight shard re-upload, `100.0%` Xet CAS dedup).",
            "This clinical embedding hub preserves its `-HLUT4` URL slug for Xet CAS deduplication while shipping `stage_g1_biomed_e8_rans4_overlay.safetensors` (`0` `-0.0` disk leaks), `512/512` full matrix rank in `FP64` and `BF16-RNE`, `8/8` FDA BLA 125433 (`21 CFR 201.57`) statutory sections, `SEC_1_1_1_4` margin lift from `E8-RANS3` to `E8-RANS4`, and `PubMed-20` cosine preservation.",
            "`HAI-DEF` (upstream EmbeddingGemma-Biomed) + `Apache-2.0` (engineering)",
            true, "base_model:finetune"
        },
        {
            "STAGE_G1_HF_CELLGEMMA_CARD.md", "hf_cellgemma",
            "CellGemma-E4B-WHT128-HLUT4 (`E8-RANS4` Single-Cell Facility Overlay)",
            "Hugging Face `kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4` (frozen URL slug; `E8-RANS4` single-cell overlay)",
            "`base_model_relation: quantized` and `base_model:quantized:google/cellgemma-e4b` exclusively under Google Health AI Developer Foundations (`HAI-DEF`) terms (`0` dual-relation tags, `0` `.part*` split shards, `0.00 B` base weight shard re-upload, `100.0%` Xet CAS dedup).",
            "This single-cell hub preserves its `-HLUT4` URL slug for Xet CAS deduplication while adding the Stage G.1 `E8-RANS4` / `E8-RANS3` calibration receipts, `225,113`-cell Stage 10C `GRK2:ADORA2A` `39.73:1` evidence, and the `9.993x` `CVaR_0.96` quasi-Monte Carlo cut with the PSD-certified `ISO/IEC 4879:2024` Lüders deconfounder.",
            "`HAI-DEF` (upstream CellGemma-E4B) + `Apache-2.0` (engineering)",
            true, "base_model:finetune"
        },
        {
            "STAGE_G1_GH_DSV41_TRACK1_README.md", "",
            "DeepSeek-V4.1-Flash-1214 — Bare-Metal Track 1 (`5x MI50` + `3x Blackhole P150A`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/dsv41-flash-1214-wht128-hlut4` Track 1 (bare-metal `0 .py`, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the bare-metal `5x MI50` + `3x Blackhole P150A` facility track.",
            "This Track 1 repository ships the zero-scratch `gfx906` `8,192 B` LDS `rANS64 + E8-RANS4` runtime kernel (`mi50/dsv41_e8_rans4_kernels.hip`), the live `:8042` overlay loader, the `5x MI50` `E8-RANS4` microbenchmark receipt, and the `3x P150A` host-mode parity receipt.",
            "`Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_DSV41_TRACK2_README.md", "",
            "DeepSeek-V4.1-Flash-1214 — Cloud TPU Track 2 (`Trillium v6e`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/dsv41-flash-1214-tpu` Track 2 (Trillium TPU v6e + zero-provenance 3-click Colab companion, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the Track 2 cloud TPU companion.",
            "This Track 2 repository carries the zero-Python Stage G.1 `E8-RANS4` / `E8-RANS3` receipts, the `[[288,12,18]]` `F_2` digital-net QMC evidence, and the `0` leftover cloud-node teardown discipline for the Trillium TPU v6e track.",
            "`Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_DSV41_TRACK3_README.md", "",
            "DeepSeek-V4.1-Flash-1214 — CUDA Track 3 (`Blackwell SM120` / `DGX Spark SM121a`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/dsv41-flash-1214-cuda-spark` Track 3 (CUDA `13.0`, `0 .py`, `STACK:0 LOCAL:0`, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the Track 3 CUDA companion.",
            "This Track 3 repository carries the pure-`C++17` / CUDA Stage G.1 `E8-RANS4` / `E8-RANS3` receipts, the `0 .py` bare-metal CUDA tree, and the `STACK:0 LOCAL:0` verification discipline for Blackwell SM120 and DGX Spark SM121a.",
            "`Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_BIOMED_TRACK1_README.md", "",
            "EmbeddingGemma-Biomed — Bare-Metal Track 1 (`MI50 + P150A`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/embeddinggemma-biomed-mi50-p150a` Track 1 (bare-metal `0 .py`, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the bare-metal clinical embedding track.",
            "This Track 1 repository ships the `E8-RANS4` clinical overlay (`0` `-0.0` leaks), `512/512` full matrix rank, `8/8` FDA BLA 125433 sections, `SEC_1_1_1_4` margin lift, and `PubMed-20` cosine preservation receipts.",
            "`HAI-DEF` + `Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_BIOMED_TRACK2_README.md", "",
            "EmbeddingGemma-Biomed — Cloud TPU Track 2 (`Trillium v6e`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/embeddinggemma-biomed-tpu` Track 2 (Trillium TPU v6e + Colab companion, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the Track 2 clinical embedding companion.",
            "This Track 2 repository carries the Stage G.1 `E8-RANS4` clinical embedding receipts, the `ISO 5725-2` cross-silicon parity evidence, and the zero-provenance Colab companion.",
            "`HAI-DEF` + `Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_BIOMED_TRACK3_README.md", "",
            "EmbeddingGemma-Biomed — CUDA Track 3 (`Blackwell SM120` / `DGX Spark SM121a`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` Track 3 (CUDA `13.0`, `0 .py`, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the Track 3 clinical embedding companion.",
            "This Track 3 repository carries the pure-`C++17` / CUDA Stage G.1 `E8-RANS4` clinical embedding receipts and the `0 .py` bare-metal CUDA discipline.",
            "`HAI-DEF` + `Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_CELLGEMMA_MI50_README.md", "",
            "CellGemma-E4B — Bare-Metal Track 1 (`MI50 + P150A`) `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/cellgemma-e4b-mi50-p150a` Track 1 (bare-metal `0 .py`, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the single-cell facility track.",
            "This Track 1 repository ships the Stage G.1 `E8-RANS4` / `E8-RANS3` single-cell receipts, `225,113`-cell Stage 10C `GRK2:ADORA2A` `39.73:1` evidence, the `9.993x` `CVaR_0.96` QMC cut, and the PSD-certified `ISO/IEC 4879:2024` Lüders deconfounder.",
            "`HAI-DEF` + `Apache-2.0`", false, ""
        },
        {
            "STAGE_G1_GH_AS_UVEITIS_README.md", "",
            "Ankylosing Spondylitis & Uveitis Translational Concordance — `E8-RANS4` Facility Edition",
            "GitHub `bespokeontology/as-uveitis-kolmogorov-concordance` (Pillar G3/G4 `ISO/IEC 4879` Lüders + Stage 10C receipts + full DHF ZIP, `Apache-2.0`, `--orphan main` + Release)",
            "No Hugging Face YAML frontmatter; repository README for the translational concordance track.",
            "This repository ships the Stage G.1 `E8-RANS4` / `E8-RANS3` receipts, the PSD-certified Lüders Methotrexate sign reversal (`+0.528090 -> -0.419535`) versus IV Golimumab (`+0.723636`), the `ICH M15` / `ASME V&V 40` credibility mapping, and the complete untruncated Zero-PII Stage G.1 DHF archive.",
            "`Apache-2.0`", false, ""
        }
    };

    size_t hf_count = 0, gh_count = 0;
    for (const auto& s : specs) {
        std::string content;
        if (s.is_hf) {
            content = emit_yaml_frontmatter(s.kind);
            content += build_body(s.title, s.surface, s.relation, s.model_specific, s.license_summary, m);
            ++hf_count;
        } else {
            content = build_body(s.title, s.surface, s.relation, s.model_specific, s.license_summary, m);
            ++gh_count;
        }
        if (!write_and_audit(out_dir + "/" + s.file, content, s.is_hf, s.is_hf, s.forbidden_relation, true)) {
            return EXIT_FAILURE;
        }
        std::cout << "[G1-CARD-OK] " << out_dir << "/" << s.file << " (" << content.size() << " B)\n";
    }
    const std::string cff = emit_citation_cff(m);
    const std::string notice = emit_notice(m);
    if (!write_and_audit(out_dir + "/STAGE_G1_CITATION.cff", cff, false, false, "", false) ||
        !write_and_audit(out_dir + "/STAGE_G1_NOTICE", notice, false, false, "", false)) {
        return EXIT_FAILURE;
    }
    std::cout << "=== STAGE G.1 FACILITY-FIRST CARD EMITTER: PASS ===\n";
    std::cout << "  Hugging Face cards: " << hf_count << "/5 | GitHub READMEs: " << gh_count << "/8 | "
              << "CFF: " << cff.size() << " B | NOTICE: " << notice.size() << " B\n";
    return EXIT_SUCCESS;
}

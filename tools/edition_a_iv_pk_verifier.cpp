// SPDX-License-Identifier: Apache-2.0
// Edition A translational immunology verifier V2:
// Exact closed-form 1-compartment, 4-half-life exponential IV steady-state trough model.
// Public FDA BLA 125433 label half-life: 14 +/- 4 days in RA. Zero network, zero PII.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

namespace {

static constexpr double kLn2 = 0.693147180559945309417232121458176568;
static constexpr double kBaseHalfLifeDays = 14.0;
static constexpr double kBaseQ8W = 56.0;
static constexpr double kBaseQ6W = 42.0;
static constexpr double kDoseOverVd = 22.5; // calibrated so trough(1.0, 56 d) = 1.500 mcg/mL

static double trough_mcg_ml(double m_cl, double tau_days) {
    const double k = m_cl * kLn2 / kBaseHalfLifeDays;
    const double x = std::exp(-k * tau_days);
    return kDoseOverVd * x / (1.0 - x);
}

static double ratio_for_half_life(double th) {
    const double k = kLn2 / th;
    const double x6 = std::exp(-k * kBaseQ6W);
    const double x8 = std::exp(-k * kBaseQ8W);
    return (x6 / (1.0 - x6)) / (x8 / (1.0 - x8));
}

static double implied_half_life_for_ratio(double target_ratio) {
    double lo = 1.0, hi = 200.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (ratio_for_half_life(mid) > target_ratio) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out = "benchmarks/applied_ontology_translational_immunology/receipts/edition_a_iv_pk_receipt.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--self-test") { /* default */ }
        else {
            std::fprintf(stderr, "Usage: %s [--self-test] [--json <out.json>]\n", argv[0]);
            return 2;
        }
    }

    const double r1_q8 = trough_mcg_ml(1.0, kBaseQ8W);
    const double r1_q6 = trough_mcg_ml(1.0, kBaseQ6W);
    const double r1_ratio = r1_q6 / r1_q8;
    const double r2_q8 = trough_mcg_ml(1.0 / 0.91, kBaseQ8W);
    const double r2_q6 = trough_mcg_ml(1.0 / 0.91, kBaseQ6W);
    const double r3_q8 = trough_mcg_ml(1.25, kBaseQ8W);
    const double r3_q6 = trough_mcg_ml(1.25, kBaseQ6W);
    const double r4_q8 = trough_mcg_ml(4.0 / 3.0, kBaseQ8W);
    const double r4_q6 = trough_mcg_ml(4.0 / 3.0, kBaseQ6W);

    const bool regime1 = std::fabs(r1_q8 - 1.500) <= 1e-3 &&
                         std::fabs(r1_q6 - 3.2143) <= 1e-3 &&
                         std::fabs(r1_ratio - 15.0 / 7.0) <= 1e-12;
    const bool regime2 = std::fabs(r2_q8 - 1.122) <= 1e-3 &&
                         std::fabs(r2_q6 - 2.549) <= 1e-3;
    const bool regime3 = std::fabs(r3_q8 - 0.726) <= 1e-3 &&
                         std::fabs(r3_q6 - 1.807) <= 1e-3;
    const bool regime4 = std::fabs(r4_q6 - 1.500) <= 1e-3;
    const bool exact_identity = std::fabs(r1_q8 - 1.5) <= 1e-12 &&
                                std::fabs(r1_ratio - 15.0 / 7.0) <= 1e-12;

    const double bad_ratio = 1.807 / 1.122;
    const double bad_half_life = implied_half_life_for_ratio(bad_ratio);
    const bool negative_control = std::fabs(bad_ratio - 15.0 / 7.0) > 1e-3 &&
                                  (bad_half_life < 10.0 || bad_half_life > 18.0);

    const bool pass = regime1 && regime2 && regime3 && regime4 &&
                      exact_identity && negative_control;

    std::ofstream out(json_out);
    if (!out) {
        std::fprintf(stderr, "[V2-FAIL] cannot write %s\n", json_out.c_str());
        return 1;
    }
    out << "{\n"
        << "  \"schema\": \"bespokeontology.edition_a.iv_pk.v1\",\n"
        << "  \"public_label_anchor\": \"FDA BLA 125433 Section 12.3: RA mean terminal half-life 14 +/- 4 days\",\n"
        << "  \"model\": \"one_compartment_first_order_steady_state_trough\",\n"
        << "  \"base_half_life_days\": 14.0,\n"
        << "  \"dose_over_vd_mcg_per_ml\": 22.5,\n"
        << "  \"regime_1_baseline_mCL_1_00\": {\"Q8W_56d\": " << r1_q8 << ", \"Q6W_42d\": " << r1_q6 << ", \"ratio_Q6W_over_Q8W\": " << r1_ratio << "},\n"
        << "  \"regime_2_fda_shift_mCL_1_over_0_91\": {\"Q8W_56d\": " << r2_q8 << ", \"Q6W_42d\": " << r2_q6 << "},\n"
        << "  \"regime_3_conservative_mCL_1_25\": {\"Q8W_56d\": " << r3_q8 << ", \"Q6W_42d\": " << r3_q6 << "},\n"
        << "  \"regime_4_breakeven_mCL_4_over_3\": {\"Q8W_56d\": " << r4_q8 << ", \"Q6W_42d\": " << r4_q6 << "},\n"
        << "  \"exact_identities\": {\"Q8W_baseline_1_500\": " << (std::fabs(r1_q8 - 1.5) <= 1e-12 ? "true" : "false") << ", \"ratio_15_over_7\": " << (std::fabs(r1_ratio - 15.0/7.0) <= 1e-12 ? "true" : "false") << "},\n"
        << "  \"negative_control_conflated_regimes\": {\"ratio_1_807_over_1_122\": " << bad_ratio << ", \"implied_half_life_days\": " << bad_half_life << ", \"rejected\": " << (negative_control ? "true" : "false") << "},\n"
        << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
        << "}\n";
    out.close();
    std::printf("[V2-IV-PK] r1=%.6f/%.6f r2=%.6f/%.6f r3=%.6f/%.6f r4=%.6f bad_ratio=%.6f bad_t_half=%.3f status=%s\n",
                r1_q8, r1_q6, r2_q8, r2_q6, r3_q8, r3_q6, r4_q6,
                bad_ratio, bad_half_life, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

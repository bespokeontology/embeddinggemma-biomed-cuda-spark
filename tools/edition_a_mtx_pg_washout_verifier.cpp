// SPDX-License-Identifier: Apache-2.0
// Edition A translational immunology verifier V3:
// 3.1-week RBC MTX-PG washout: direct full-stop vs 2-phase 50% step-down bridge.
// Public anchor: PMC8450605 median elimination half-life 3.1 weeks, range 0.24-8.6 weeks.
// Zero network, zero PII.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

namespace {

static constexpr double kHalfLifeWeeks = 3.1;

static double remaining_pct(double t_weeks) {
    return 100.0 * std::pow(0.5, t_weeks / kHalfLifeWeeks);
}

static double bridge_pct_at_week8(double f_remaining) {
    // f = 0.50 bridge: 50% steady-state plus 50% decaying from the prior full dose.
    return 100.0 * (f_remaining + (1.0 - f_remaining) * std::pow(0.5, 8.0 / kHalfLifeWeeks));
}

static double post_exit_pct(double f_remaining, double t_weeks) {
    return 100.0 * f_remaining * std::pow(0.5, t_weeks / kHalfLifeWeeks);
}

static double implied_half_life(double p0, double p1, double dt) {
    return dt * std::log(2.0) / std::log(p0 / p1);
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out = "benchmarks/applied_ontology_translational_immunology/receipts/edition_a_mtx_pg_washout_receipt.json";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--self-test") { /* default */ }
        else {
            std::fprintf(stderr, "Usage: %s [--self-test] [--json <out.json>]\n", argv[0]);
            return 2;
        }
    }

    const double a3_1 = remaining_pct(3.1);
    const double a4 = remaining_pct(4.0);
    const double a8 = remaining_pct(8.0);
    const double a12 = remaining_pct(12.0);
    const double a16 = remaining_pct(16.0);
    const bool schedule_a = std::fabs(a3_1 - 50.0) <= 0.01 &&
                            std::fabs(a4 - 40.89) <= 0.05 &&
                            std::fabs(a8 - 16.72) <= 0.05 &&
                            std::fabs(a12 - 6.83) <= 0.05 &&
                            std::fabs(a16 - 2.79) <= 0.05 &&
                            a3_1 > a4 && a4 > a8 && a8 > a12 && a12 > a16;

    const double b_bridge8 = bridge_pct_at_week8(0.50);
    const double b_post8 = post_exit_pct(0.50, 8.0);
    const double b_post16 = post_exit_pct(0.50, 16.0);
    const bool schedule_b = std::fabs(b_bridge8 - 58.36) <= 0.05 &&
                            std::fabs(b_post8 - 8.36) <= 0.05 &&
                            std::fabs(b_post16 - 1.40) <= 0.05;

    // Negative control: treat 58.36 -> 8.36 -> 1.40 as one single-phase direct-stop trajectory.
    const double first_interval_half = implied_half_life(58.36, 8.36, 8.0);
    const double post_exit_half = implied_half_life(8.36, 1.40, 8.0);
    // Log-linear regression over t = 0, 8, 16 weeks.
    const double xs[3] = {0.0, 8.0, 16.0};
    const double ys[3] = {std::log(58.36), std::log(8.36), std::log(1.40)};
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < 3; ++i) { mx += xs[i]; my += ys[i]; }
    mx /= 3.0; my /= 3.0;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 3; ++i) {
        num += (xs[i] - mx) * (ys[i] - my);
        den += (xs[i] - mx) * (xs[i] - mx);
    }
    const double slope = num / den;
    const double regression_half = -std::log(2.0) / slope;
    const bool negative_control = (first_interval_half < 3.0 || first_interval_half > 3.2) &&
                                  (regression_half < 3.0 || regression_half > 3.2);

    const bool pass = schedule_a && schedule_b && negative_control;

    std::ofstream out(json_out);
    if (!out) {
        std::fprintf(stderr, "[V3-FAIL] cannot write %s\n", json_out.c_str());
        return 1;
    }
    out << "{\n"
        << "  \"schema\": \"bespokeontology.edition_a.mtx_pg_washout.v1\",\n"
        << "  \"public_anchor\": \"PMC8450605: median RBC MTX-PG elimination half-life 3.1 weeks, range 0.24-8.6 weeks\",\n"
        << "  \"half_life_weeks\": 3.1,\n"
        << "  \"schedule_A_direct_full_stop\": {\n"
        << "    \"Wk3_1_pct\": " << a3_1 << ",\n"
        << "    \"Wk4_pct\": " << a4 << ",\n"
        << "    \"Wk8_pct\": " << a8 << ",\n"
        << "    \"Wk12_pct\": " << a12 << ",\n"
        << "    \"Wk16_pct\": " << a16 << ",\n"
        << "    \"monotone_decreasing\": " << ((a3_1 > a4 && a4 > a8 && a8 > a12 && a12 > a16) ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"schedule_B_two_phase_50pct_stepdown\": {\n"
        << "    \"bridge_Wk8_pct\": " << b_bridge8 << ",\n"
        << "    \"post_exit_Wk8_pct\": " << b_post8 << ",\n"
        << "    \"post_exit_Wk16_pct\": " << b_post16 << "\n"
        << "  },\n"
        << "  \"negative_control_single_phase_fit\": {\n"
        << "    \"first_interval_half_life_weeks\": " << first_interval_half << ",\n"
        << "    \"post_exit_segment_half_life_weeks\": " << post_exit_half << ",\n"
        << "    \"log_linear_regression_half_life_weeks\": " << regression_half << ",\n"
        << "    \"single_phase_fit_rejected\": " << (negative_control ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
        << "}\n";
    out.close();
    std::printf("[V3-MTX-PG] A=%.2f/%.2f/%.2f/%.2f/%.2f B=%.2f/%.2f/%.2f reg_half=%.3f neg=%s status=%s\n",
                a3_1, a4, a8, a12, a16, b_bridge8, b_post8, b_post16,
                regression_half, negative_control ? "PASS" : "FAIL", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

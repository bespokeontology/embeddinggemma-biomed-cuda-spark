// SPDX-License-Identifier: Apache-2.0
// Gate-0 Deterministic Numerical Parity Verifier for Dsv41Ddr4ColdEngine (26-core AVX2 WHT128-HLUT4)
// Compares AVX2 AnonHugePages output against FP64 scalar HLUT4 reference on real packed layer_00.

#include "../mi50/dsv41_ddr4_avx2.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace dsv41;

static void ref_hlut4_expert_f64(
    const Hlut4Tile32x32* w1,
    const Hlut4Tile32x32* w3,
    const Hlut4Tile32x32* w2,
    const float lv[8],
    const std::vector<uint64_t>& signs_i,
    const float* x_rot,
    float weight,
    std::vector<double>& y_acc)
{
    auto matvec = [&](const Hlut4Tile32x32* tiles, int N, int K, const float* x, std::vector<float>& out) {
        out.assign(size_t(N), 0.0f);
        const int nt_cnt = N / 32, kt_cnt = K / 32;
        for (int nt = 0; nt < nt_cnt; ++nt) {
            for (int r = 0; r < 32; ++r) {
                double s = 0.0;
                for (int kt = 0; kt < kt_cnt; ++kt) {
                    const auto& t = tiles[size_t(nt) * size_t(kt_cnt) + size_t(kt)];
                    for (int c = 0; c < 32; ++c) {
                        s += double(hlut4_dequant_elem(t, r, c, lv)) * double(x[kt * 32 + c]);
                    }
                }
                out[size_t(nt * 32 + r)] = float(s);
            }
        }
    };

    std::vector<float> g, u;
    matvec(w1, kDsv41Inter, kDsv41Hidden, x_rot, g);
    matvec(w3, kDsv41Inter, kDsv41Hidden, x_rot, u);
    std::vector<float> z(kDsv41Inter);
    for (int i = 0; i < kDsv41Inter; ++i) z[size_t(i)] = dsv41_swiglu_scalar(g[size_t(i)], u[size_t(i)]);
    for (int b = 0; b < kDsv41Inter / 128; ++b) wht128_block(z.data() + size_t(b) * 128u, &signs_i[size_t(b) * 2u]);
    std::vector<float> d;
    matvec(w2, kDsv41Hidden, kDsv41Inter, z.data(), d);
    for (int h = 0; h < kDsv41Hidden; ++h) y_acc[size_t(h)] += double(weight) * double(d[size_t(h)]);
}

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "./experts_hlut4/layer_00_hlut4.safetensors";
    const std::vector<uint16_t> eids = {266, 267, 268, 269, 380, 383};

    Dsv41Ddr4ColdEngine eng;
    if (!eng.init_single_layer_test(path, 0, eids, 26, true)) {
        std::fprintf(stderr, "FAIL: init_single_layer_test failed\n");
        return 1;
    }

    SafetensorsMmap st(path);
    const auto* w1_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w1_tiles"));
    const auto* w3_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w3_tiles"));
    const auto* w2_all = reinterpret_cast<const Hlut4Tile32x32*>(st.tensor_bytes("hlut4.w2_tiles"));
    const auto lv = hlut4_levels_f32();
    const auto signs_i = make_wht_signs(kDsv41Inter, layer_wht_seed_i(0));

    std::mt19937 rng(20261214u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    constexpr int M = 6;
    std::vector<float> x_f32(size_t(M) * kDsv41Hidden);
    std::vector<uint16_t> x_f16(size_t(M) * kDsv41Hidden);
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_f16[i] = f32_to_fp16_rne(nd(rng));
        x_f32[i] = fp16_to_f32(x_f16[i]);
    }

    // 2 cold routes per token, including shared experts across tokens (tests batch4 tile-stationary path!)
    std::vector<Dsv41Ddr4ColdRoute> routes = {
        {0, 0, 0.42f}, {0, 2, 0.31f},
        {1, 0, 0.55f}, {1, 5, 0.27f},
        {2, 0, 0.19f}, {2, 2, 0.48f},
        {3, 0, 0.61f}, {3, 3, 0.22f},
        {4, 0, 0.35f}, {4, 4, 0.41f},
        {5, 1, 0.50f}, {5, 5, 0.33f},
    };

    std::vector<float> y_f32(size_t(M) * kDsv41Hidden, 0.0f);
    std::vector<float> y_f16(size_t(M) * kDsv41Hidden, 0.0f);
    eng.compute_sync(0, x_f32.data(), M, routes.data(), int(routes.size()), y_f32.data());
    eng.submit_async_f16(0, x_f16.data(), M, routes.data(), int(routes.size()), y_f16.data());
    (void)eng.wait_done();

    double min_cos = 1.0;
    double max_diff_f16 = 0.0;
    for (int m = 0; m < M; ++m) {
        std::vector<double> ref(kDsv41Hidden, 0.0);
        for (const auto& rt : routes) {
            if (rt.row != m) continue;
            const uint64_t eid = eids[size_t(rt.local_slot)];
            ref_hlut4_expert_f64(
                w1_all + eid * kDsv41Hlut4TilesPerProjFull,
                w3_all + eid * kDsv41Hlut4TilesPerProjFull,
                w2_all + eid * kDsv41Hlut4TilesPerProjFull,
                lv.data(), signs_i, x_f32.data() + size_t(m) * kDsv41Hidden, rt.weight, ref);
        }
        double dot = 0.0, n0 = 0.0, n1 = 0.0;
        for (int h = 0; h < kDsv41Hidden; ++h) {
            const double a = ref[size_t(h)];
            const double b = double(y_f32[size_t(m) * kDsv41Hidden + size_t(h)]);
            const double c = double(y_f16[size_t(m) * kDsv41Hidden + size_t(h)]);
            dot += a * b;
            n0 += a * a;
            n1 += b * b;
            max_diff_f16 = std::max(max_diff_f16, std::abs(b - c));
        }
        const double cos = dot / (std::sqrt(n0 * n1) + 1e-30);
        min_cos = std::min(min_cos, cos);
    }

    eng.shutdown();
    std::printf("[GATE-0 DDR4-AVX2] M=%d routes=%zu min_cos=%.9f f16_vs_f32_max_abs=%.3e %s\n",
                M, routes.size(), min_cos, max_diff_f16,
                (min_cos >= 0.999999 && max_diff_f16 == 0.0) ? "PASS" : "FAIL");
    return (min_cos >= 0.999999 && max_diff_f16 == 0.0) ? 0 : 1;
}

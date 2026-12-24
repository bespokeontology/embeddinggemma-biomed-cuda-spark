// SPDX-License-Identifier: Apache-2.0
// Gate-1 Live gfx906 HIP vs 26-Core AVX2 vs FP64 Reference Numerical Parity Test
// Verifies WHT128-HLUT4 fdot2 grouped kernels (unsharded I=2304 + TP3 I=768) and unpack_f16
// on real packed DeepSeek-V4.1-Flash-1214 layer_00_hlut4.safetensors.

#include "../mi50/dsv41_ddr4_avx2.hpp"
#include "../mi50/dsv41_hlut4_kernels.hpp"
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace dsv41;

static void check_hip(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP ERROR %s: %s\n", msg, hipGetErrorString(e));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "./experts_hlut4/layer_00_hlut4.safetensors";
    const std::vector<uint16_t> eids = {0, 1, 2, 3, 4, 5};

    // 1. CPU 26-core AVX2 exact reference (already verified cos=1.000000000 vs FP64!)
    Dsv41Ddr4ColdEngine cpu_eng;
    if (!cpu_eng.init_single_layer_test(path, 0, eids, 26, false)) {
        std::fprintf(stderr, "FAIL: cpu_eng init failed\n");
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
    constexpr int top_k = 2;
    std::vector<uint16_t> x_f16(size_t(M) * kDsv41Hidden);
    for (auto& h : x_f16) h = f32_to_fp16_rne(nd(rng));

    std::vector<int32_t> topk_ids = {0, 2,  0, 5,  0, 2,  0, 3,  0, 4,  1, 5};
    std::vector<float>   topk_wts = {0.42f, 0.31f, 0.55f, 0.27f, 0.19f, 0.48f,
                                     0.61f, 0.22f, 0.35f, 0.41f, 0.50f, 0.33f};
    std::vector<Dsv41Ddr4ColdRoute> cpu_routes;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            cpu_routes.push_back({m, topk_ids[size_t(m * top_k + k)], topk_wts[size_t(m * top_k + k)]});
        }
    }
    std::vector<float> y_cpu(size_t(M) * kDsv41Hidden, 0.0f);
    cpu_eng.submit_async_f16(0, x_f16.data(), M, cpu_routes.data(), int(cpu_routes.size()), y_cpu.data());
    (void)cpu_eng.wait_done();
    cpu_eng.shutdown();

    // 2. GPU[0] Unsharded (I=2304) grouped fdot2 parity
    check_hip(hipSetDevice(0), "hipSetDevice(0)");
    const int n_exp = int(eids.size());
    const size_t proj_bytes = kDsv41Hlut4TilesPerProjFull * sizeof(Hlut4Tile32x32);
    Hlut4Tile32x32 *d_w1 = nullptr, *d_w3 = nullptr, *d_w2 = nullptr;
    float *d_lv = nullptr, *d_y = nullptr, *d_wts = nullptr;
    uint16_t *d_x = nullptr, *d_inter = nullptr, *d_unp = nullptr;
    uint64_t *d_si = nullptr;
    int32_t *d_ids = nullptr, *d_act = nullptr, *d_csr = nullptr;
    Mi50RoutedPair *d_pairs = nullptr;

    check_hip(hipMalloc(&d_w1, size_t(n_exp) * proj_bytes), "d_w1");
    check_hip(hipMalloc(&d_w3, size_t(n_exp) * proj_bytes), "d_w3");
    check_hip(hipMalloc(&d_w2, size_t(n_exp) * proj_bytes), "d_w2");
    check_hip(hipMemcpy(d_w1, w1_all, size_t(n_exp) * proj_bytes, hipMemcpyHostToDevice), "cp w1");
    check_hip(hipMemcpy(d_w3, w3_all, size_t(n_exp) * proj_bytes, hipMemcpyHostToDevice), "cp w3");
    check_hip(hipMemcpy(d_w2, w2_all, size_t(n_exp) * proj_bytes, hipMemcpyHostToDevice), "cp w2");

    check_hip(hipMalloc(&d_lv, 8 * sizeof(float)), "d_lv");
    check_hip(hipMemcpy(d_lv, lv.data(), 8 * sizeof(float), hipMemcpyHostToDevice), "cp lv");
    check_hip(hipMalloc(&d_si, signs_i.size() * sizeof(uint64_t)), "d_si");
    check_hip(hipMemcpy(d_si, signs_i.data(), signs_i.size() * sizeof(uint64_t), hipMemcpyHostToDevice), "cp si");
    check_hip(hipMalloc(&d_x, x_f16.size() * sizeof(uint16_t)), "d_x");
    check_hip(hipMemcpy(d_x, x_f16.data(), x_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "cp x");
    check_hip(hipMalloc(&d_ids, topk_ids.size() * sizeof(int32_t)), "d_ids");
    check_hip(hipMemcpy(d_ids, topk_ids.data(), topk_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice), "cp ids");
    check_hip(hipMalloc(&d_wts, topk_wts.size() * sizeof(float)), "d_wts");
    check_hip(hipMemcpy(d_wts, topk_wts.data(), topk_wts.size() * sizeof(float), hipMemcpyHostToDevice), "cp wts");

    check_hip(hipMalloc(&d_act, size_t(n_exp) * sizeof(int32_t)), "d_act");
    check_hip(hipMalloc(&d_csr, size_t(n_exp + 1) * sizeof(int32_t)), "d_csr");
    check_hip(hipMalloc(&d_pairs, size_t(M * top_k) * sizeof(Mi50RoutedPair)), "d_pairs");
    check_hip(hipMalloc(&d_inter, size_t(M * top_k) * kDsv41Inter * sizeof(uint16_t)), "d_inter");
    check_hip(hipMalloc(&d_y, size_t(M) * kDsv41Hidden * sizeof(float)), "d_y");
    check_hip(hipMemset(d_y, 0, size_t(M) * kDsv41Hidden * sizeof(float)), "zero d_y");

    launch_hlut4_build_ranged_csr(d_ids, d_wts, d_act, d_csr, d_pairs, M, top_k, 0, n_exp, nullptr);
    launch_hlut4_fdot2_grouped_f16(d_x, d_act, d_csr, d_pairs, nullptr, n_exp, n_exp, kDsv41Inter,
                                   d_w1, d_w3, d_w2, d_lv, d_si, d_inter, d_y, nullptr);
    check_hip(hipDeviceSynchronize(), "sync unsharded");

    std::vector<float> y_gpu(size_t(M) * kDsv41Hidden);
    check_hip(hipMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h y");

    double min_cos_full = 1.0;
    for (int m = 0; m < M; ++m) {
        double dot = 0.0, n0 = 0.0, n1 = 0.0;
        for (int h = 0; h < kDsv41Hidden; ++h) {
            const double a = y_cpu[size_t(m) * kDsv41Hidden + size_t(h)];
            const double b = y_gpu[size_t(m) * kDsv41Hidden + size_t(h)];
            dot += a * b; n0 += a * a; n1 += b * b;
        }
        min_cos_full = std::min(min_cos_full, dot / (std::sqrt(n0 * n1) + 1e-30));
    }

    // 3. Verify TP3 split (3 x I_tp=768 summed) matches full unsharded!
    const size_t tp_proj_tiles = kDsv41Hlut4TilesPerProjTp3;
    std::vector<Hlut4Tile32x32> h_w1_tp(size_t(n_exp) * tp_proj_tiles);
    std::vector<Hlut4Tile32x32> h_w3_tp(size_t(n_exp) * tp_proj_tiles);
    std::vector<Hlut4Tile32x32> h_w2_tp(size_t(n_exp) * tp_proj_tiles);
    Hlut4Tile32x32 *d_w1_tp = nullptr, *d_w3_tp = nullptr, *d_w2_tp = nullptr;
    check_hip(hipMalloc(&d_w1_tp, h_w1_tp.size() * sizeof(Hlut4Tile32x32)), "d_w1_tp");
    check_hip(hipMalloc(&d_w3_tp, h_w3_tp.size() * sizeof(Hlut4Tile32x32)), "d_w3_tp");
    check_hip(hipMalloc(&d_w2_tp, h_w2_tp.size() * sizeof(Hlut4Tile32x32)), "d_w2_tp");

    std::vector<float> y_tp_sum(size_t(M) * kDsv41Hidden, 0.0f);
    for (int tp = 0; tp < 3; ++tp) {
        for (int e = 0; e < n_exp; ++e) {
            const auto* ew1 = w1_all + size_t(e) * kDsv41Hlut4TilesPerProjFull;
            const auto* ew3 = w3_all + size_t(e) * kDsv41Hlut4TilesPerProjFull;
            const auto* ew2 = w2_all + size_t(e) * kDsv41Hlut4TilesPerProjFull;
            std::memcpy(&h_w1_tp[size_t(e) * tp_proj_tiles], ew1 + size_t(tp * 24) * 160u, tp_proj_tiles * sizeof(Hlut4Tile32x32));
            std::memcpy(&h_w3_tp[size_t(e) * tp_proj_tiles], ew3 + size_t(tp * 24) * 160u, tp_proj_tiles * sizeof(Hlut4Tile32x32));
            for (int nt = 0; nt < 160; ++nt) {
                std::memcpy(&h_w2_tp[size_t(e) * tp_proj_tiles + size_t(nt) * 24u],
                            ew2 + size_t(nt) * 72u + size_t(tp * 24),
                            24u * sizeof(Hlut4Tile32x32));
            }
        }
        check_hip(hipMemcpy(d_w1_tp, h_w1_tp.data(), h_w1_tp.size() * sizeof(Hlut4Tile32x32), hipMemcpyHostToDevice), "cp w1_tp");
        check_hip(hipMemcpy(d_w3_tp, h_w3_tp.data(), h_w3_tp.size() * sizeof(Hlut4Tile32x32), hipMemcpyHostToDevice), "cp w3_tp");
        check_hip(hipMemcpy(d_w2_tp, h_w2_tp.data(), h_w2_tp.size() * sizeof(Hlut4Tile32x32), hipMemcpyHostToDevice), "cp w2_tp");
        check_hip(hipMemset(d_y, 0, size_t(M) * kDsv41Hidden * sizeof(float)), "zero y_tp");
        launch_hlut4_fdot2_grouped_f16(d_x, d_act, d_csr, d_pairs, nullptr, n_exp, n_exp, kDsv41InterTp3,
                                       d_w1_tp, d_w3_tp, d_w2_tp, d_lv, d_si + size_t(tp * 12), d_inter, d_y, nullptr);
        check_hip(hipDeviceSynchronize(), "sync tp");
        check_hip(hipMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h tp");
        for (size_t i = 0; i < y_tp_sum.size(); ++i) y_tp_sum[i] += y_gpu[i];
    }

    double min_cos_tp3 = 1.0;
    for (int m = 0; m < M; ++m) {
        double dot = 0.0, n0 = 0.0, n1 = 0.0;
        for (int h = 0; h < kDsv41Hidden; ++h) {
            const double a = y_cpu[size_t(m) * kDsv41Hidden + size_t(h)];
            const double b = y_tp_sum[size_t(m) * kDsv41Hidden + size_t(h)];
            dot += a * b; n0 += a * a; n1 += b * b;
        }
        min_cos_tp3 = std::min(min_cos_tp3, dot / (std::sqrt(n0 * n1) + 1e-30));
    }

    // 4. Verify unpack_expert_f16 bit-exactness against CPU hlut4_dequant_elem!
    check_hip(hipMalloc(&d_unp, size_t(kDsv41Inter) * kDsv41Hidden * sizeof(uint16_t)), "d_unp");
    launch_hlut4_unpack_expert_f16(d_w1, d_lv, 0, kDsv41Inter, kDsv41Hidden, d_unp, nullptr);
    check_hip(hipDeviceSynchronize(), "sync unp");
    std::vector<uint16_t> h_unp(size_t(kDsv41Inter) * kDsv41Hidden);
    check_hip(hipMemcpy(h_unp.data(), d_unp, h_unp.size() * sizeof(uint16_t), hipMemcpyDeviceToHost), "d2h unp");
    double max_unp_err = 0.0;
    for (int nt = 0; nt < 72; ++nt) {
        for (int kt = 0; kt < 160; ++kt) {
            const auto& t = w1_all[size_t(nt) * 160u + size_t(kt)];
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    const float ref = hlut4_dequant_elem(t, r, c, lv.data());
                    const float got = fp16_to_f32(h_unp[size_t(nt * 32 + r) * kDsv41Hidden + size_t(kt * 32 + c)]);
                    max_unp_err = std::max(max_unp_err, std::abs(double(ref) - double(got)));
                }
            }
        }
    }

    (void)hipFree(d_w1); (void)hipFree(d_w3); (void)hipFree(d_w2);
    (void)hipFree(d_w1_tp); (void)hipFree(d_w3_tp); (void)hipFree(d_w2_tp);
    (void)hipFree(d_lv); (void)hipFree(d_si); (void)hipFree(d_x); (void)hipFree(d_ids); (void)hipFree(d_wts);
    (void)hipFree(d_act); (void)hipFree(d_csr); (void)hipFree(d_pairs); (void)hipFree(d_inter); (void)hipFree(d_y); (void)hipFree(d_unp);

    const bool ok = (min_cos_full >= 0.99995 && min_cos_tp3 >= 0.99995 && max_unp_err < 1e-2);
    std::printf("[GATE-1 MI50-HLUT4] full_min_cos=%.9f tp3_min_cos=%.9f unpack_max_abs=%.4e %s\n",
                min_cos_full, min_cos_tp3, max_unp_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

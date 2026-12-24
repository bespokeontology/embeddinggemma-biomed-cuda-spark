// SPDX-License-Identifier: Apache-2.0
// Wave 11 (SB-M5-P3-224G) True 1,048,576-Token (1M) End-to-End Silicon Verification Gate
// Boots full production 100% WHT128-HLUT4 heterogeneous runtime simultaneously:
//   - max_seq_len = 1,048,576 (tiered HBM2 + coherent mapped-DDR4 CSA2 Global KV + HSI Indexer K)
//   - Dsv41VitEngine (resident on tp=2, lossless BF16)
//   - Tier 1: 5x AMD Instinct MI50 (105/L TP3 + 21/L dev3 + 10/L dev4 + 384/384 DSpark MTP HLUT4)
//   - Tier 2: 3x Tenstorrent Blackhole P150A (1x3 FABRIC_1D_RING TP3, 130/L HLUT4, 12 hot L1 shards + L1 partials = 340.14 MiB agg L1, HiFi2+FP32acc SwiGLU10)
//   - Tier 3: 26-core EPYC 7542 AVX2 DDR4 AnonHugePages (118/L HLUT4 + 189 GiB Lossless Engram)
// Executes all 4 mandatory 1M gates via Dsv41Runtime::run_wave8_5_1m_e2e_gate and emits WAVE11_1M_E2E_RECEIPT.md.
// 100% Pure C++17 / gfx906 HIP — Zero Python Anywhere.

#include "../mi50/dsv41_runtime.hpp"
#include "../src/fips205_slh_dsa_sha2_256s.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK_1M(cond, msg)                                                                   \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[WAVE11_1M_FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

void write_receipt_markdown(
    const std::string& out_md,
    const dsv41::Dsv411MGateReceipt& r,
    const std::string& perm_path,
    double total_wall_s)
{
    std::ofstream f(out_md, std::ios::trunc);
    CHECK_1M(f.is_open(), ("Failed to open receipt output: " + out_md).c_str());

    f << "# Wave 11 (`SB-M5-P3-224G`) — 1,048,576-Token (`1M`) End-to-End Silicon Verification Receipt\n\n";
    f << "- **Model**: `DeepSeek-V4.1-Flash-1214` (`100%` `WHT128-HLUT4`, `15,744 / 15,744` routed experts, `0` `HLUT2`/`HLUT3`)\n";
    f << "- **Runtime Topology**: `5x AMD Instinct MI50 (128 GiB HBM2: 105/L TP3 + 21/L dev3 + 10/L dev4 + 384/384 DSpark MTP)` + `3x Tenstorrent Blackhole P150A (96 GiB GDDR6, 1x3 FABRIC_1D_RING TP3, 130/L HLUT4, 12 hot L1 shards + L1 partials = 340.14 MiB agg L1, HiFi2+FP32acc SwiGLU10)` + `26-core AMD EPYC 7542 DDR4 AnonHugePages (118/L HLUT4 + 189.1 GiB Lossless Engram)` + `Dsv41VitEngine (tp=2)`\n";
    f << "- **Active Router Permutation**: `" << (perm_path.empty() ? "identity" : perm_path) << "`\n";
    f << "- **Context Ceiling (`max_seq_len`)**: `1,048,576` tokens (`8,192` x `128`-token Radix/NVMe blocks)\n";
    f << "- **Total E2E Gate Wall Time**: `" << std::fixed << std::setprecision(2) << total_wall_s << " s`\n\n";

    f << "## 1. Simultaneous 1M VRAM Headroom & 64-Bit Pointer Audit\n\n";
    const double tp_gate_mib = 1200.0;
    f << "| Rank | Device Role | Free HBM2 (`MiB`) | Total HBM2 (`MiB`) | Headroom Gate | `uint64_t` Pointer Audit |\n";
    f << "| :--- | :--- | ---: | ---: | :---: | :---: |\n";
    for (int tp = 0; tp < 3; ++tp) {
        f << "| `tp=" << tp << "` | " << (tp == 2 ? "`TP3 Backbone (105/L HLUT4) + Dsv41VitEngine`" : "`TP3 Backbone (105/L HLUT4)`")
          << " | `" << std::fixed << std::setprecision(2) << r.mem_margin.free_mib[tp]
          << "` | `" << r.mem_margin.total_mib[tp]
          << "` | `" << (r.mem_margin.free_mib[tp] >= tp_gate_mib ? "PASS" : "FAIL")
          << "` | `" << (r.mem_margin.pointer_audit_64bit_ok ? "PASS" : "FAIL") << "` |\n";
    }
    if (r.mem_margin.dev3_active) {
        const double used_dev3 = r.mem_margin.dev3_total_mib - r.mem_margin.dev3_free_mib;
        f << "| `dev3` (`c9:00.0`) | `Unsharded Backbone (21/L = 840 HLUT4)`"
          << " | `" << std::fixed << std::setprecision(2) << r.mem_margin.dev3_free_mib
          << "` | `" << r.mem_margin.dev3_total_mib
          << "` | `" << (used_dev3 <= 15360.0 && r.mem_margin.dev3_free_mib >= 900.0 ? "PASS" : "FAIL")
          << "` | `" << (r.mem_margin.pointer_audit_64bit_ok ? "PASS" : "FAIL") << "` |\n";
    }
    if (r.mem_margin.dev4_active) {
        const double used_dev4 = r.mem_margin.dev4_total_mib - r.mem_margin.dev4_free_mib;
        f << "| `dev4` (`04:00.0`) | `Unsharded DSpark MTP (384/384) + Backbone (10/L = 400 HLUT4) + Wayland`"
          << " | `" << std::fixed << std::setprecision(2) << r.mem_margin.dev4_free_mib
          << "` | `" << r.mem_margin.dev4_total_mib
          << "` | `" << (used_dev4 <= 15104.0 && r.mem_margin.dev4_free_mib >= 1000.0 ? "PASS" : "FAIL")
          << "` | `" << (r.mem_margin.pointer_audit_64bit_ok ? "PASS" : "FAIL") << "` |\n";
    }

    f << "\n## 2. Double-Buffered Prefill Engram Overlap & 1M HSI / CSA2 Numerical Stability\n\n";
    const bool rep_ok  = (r.engram_repeat_cos >= 0.999999);
    const bool pf_ok   = (r.engram_prefetch_cos >= 0.999999);
    const bool wait_ok = (r.engram_prefetch_wait_m512_ms < 0.50);
    f << "- **`M = 512` Deterministic Repeatability (Run1 vs Run2)**: `cos = " << std::fixed << std::setprecision(9) << r.engram_repeat_cos
      << "`, `max_abs_diff = " << std::scientific << std::setprecision(3) << r.engram_repeat_max_abs
      << "` (`" << (rep_ok ? "PASS" : "FAIL") << "`)\n";
    f << "- **`M = 512` Prefill Double-Buffered Engram Parity & Wait**: `cos = " << std::fixed << std::setprecision(9) << r.engram_prefetch_cos
      << "`, `max_abs_diff = " << std::scientific << std::setprecision(3) << r.engram_prefetch_max_abs
      << "` (`" << (pf_ok ? "PASS" : "FAIL") << "`), `wait = " << std::fixed << std::setprecision(4) << r.engram_prefetch_wait_m512_ms
      << " ms/chunk` (`" << (wait_ok ? "PASS" : "FAIL") << "`)\n";
    f << "- **`M = 4096` Superchunk Prefill + P150A `1x3` `x16` Relay Wait**: `" << r.engram_prefetch_wait_m1024_ms
      << " ms/superchunk` (`" << (r.engram_prefetch_overlap_m1024_ok ? "PASS" : "FAIL") << "`)\n";
    f << "- **`M = 2048` Cold `0%`-Cache `CED` GPU Prefill**: `" << std::fixed << std::setprecision(2) << r.prefill_2048_tok_s
      << " tok/s` (`" << r.prefill_2048_ms << " ms` for `2,048` fresh tokens)\n";
    f << "- **1M Chunked Prefill (`[1,046,528 .. 1,048,543]`, `2,016` tokens)**: `" << std::setprecision(2)
      << r.prefill_tail_ms << " ms`, `int32_overflow_free = " << (r.int32_overflow_free ? "true" : "false")
      << "`, `nonfinite_count = " << r.nonfinite_count << "`\n";
    f << "- **1M `HSI` `v_dot2_f32_f16` vs `FP32` Top-64 Overlap (`8,192` blocks)**: `"
      << std::setprecision(3) << r.hsi_top64_overlap_pct << "%` (`>= 99.8%` gate)\n";
    f << "- **`IkSubAabb128` + `TP3` `T_comp/3` Exact Set-Equality & Skip Rates**: "
      << "`128K=" << (r.aabb_exact_128k_ok ? "PASS" : "FAIL") << "`, `1M=" << (r.aabb_exact_1m_ok ? "PASS" : "FAIL")
      << "` | `skip_pct = [L2: " << std::fixed << std::setprecision(2) << r.aabb_skip_pct[0]
      << "%, L8: " << r.aabb_skip_pct[1] << "%, L14: " << r.aabb_skip_pct[2]
      << "%, L20: " << r.aabb_skip_pct[3] << "%]`\n";
    f << "- **Planted Needle Retrieval Across 1M Span**: `pos=128 (blk 1): " << (r.needle_128_retrieved ? "HIT" : "MISS")
      << "`, `pos=524,288 (blk 4096): " << (r.needle_524288_retrieved ? "HIT" : "MISS")
      << "`, `pos=900,000 (blk 7031): " << (r.needle_900000_retrieved ? "HIT" : "MISS") << "`\n";
    f << "- **1M Tiered `CSA2` `v_dot2_f32_f16` vs `FP32` Output Parity**: `cosine = "
      << std::fixed << std::setprecision(8) << r.csa2_vdot2_vs_fp32_cos
      << "`, `max_abs_diff = " << std::scientific << std::setprecision(3) << r.csa2_vdot2_vs_fp32_max_abs << "`\n";
    if (r.vit_tensor_count > 0) {
        f << "- **Native `DeepSeek-ViT` `" << r.vit_tensor_count << "`-Tensor `32L` + `Aligner` `BF16` Forward Parity**: "
          << "`gpu_vs_fp32_cos = " << std::fixed << std::setprecision(8) << r.vit_parity_cos
          << "`, `max_abs_diff = " << std::scientific << std::setprecision(3) << r.vit_parity_max_abs
          << "`, `repeat_cos = " << std::fixed << std::setprecision(8) << r.vit_repeat_cos
          << "`, `encode = " << std::setprecision(2) << r.vit_encode_ms << " ms` (`"
          << (r.vit_parity_cos >= 0.9995 && r.vit_repeat_cos >= 0.999999 ? "PASS" : "FAIL") << "`)\n";
    }

    f << "\n## 3. 32-Burst Decode Across `1,048,544 -> 1,048,575` (`1M - 1`)\n\n";
    f << "- **Completed Bursts**: `" << r.decode_bursts_completed << "` | **Final Verified Position**: `" << r.decode_final_pos
      << "` (`1,048,575 == 1M - 1`) | **Total Emitted**: `" << r.decode_total_emitted << "` tokens\n";
    double m_attn = 0.0, m_hsi = 0.0, m_hsi_gpu = 0.0, m_moe = 0.0, m_p150w = 0.0, m_d34w = 0.0, m_ddr4w = 0.0, m_ar = 0.0, m_dsp = 0.0, m_smp = 0.0, m_egw = 0.0;
    if (!r.bursts.empty()) {
        for (const auto& b : r.bursts) {
            m_attn += b.attn_ms; m_hsi += b.hsi_ms; m_hsi_gpu += b.hsi_gpu_ms; m_moe += b.moe_ms;
            m_p150w += b.p150w_ms; m_d34w += b.d34w_ms; m_ddr4w += b.ddr4w_ms;
            m_ar += b.ar_ms; m_dsp += b.dsp_ms; m_smp += b.smp_ms; m_egw += b.egw_ms;
        }
        const double inv = 1.0 / double(r.bursts.size());
        m_attn *= inv; m_hsi *= inv; m_hsi_gpu *= inv; m_moe *= inv;
        m_p150w *= inv; m_d34w *= inv; m_ddr4w *= inv;
        m_ar *= inv; m_dsp *= inv; m_smp *= inv; m_egw *= inv;
    }
    f << "- **Mean Burst Wall Time**: `" << std::fixed << std::setprecision(2) << r.decode_mean_step_ms
      << " ms/step` | **Aggregate 1M Throughput**: `" << r.decode_agg_tok_s << " tok/s`\n";
    f << "- **Mean 1M Per-Stage Breakdown (`ms/burst`)**: `attn=" << std::fixed << std::setprecision(2) << m_attn
      << "`, `hsi_gpu=" << m_hsi_gpu << "`, `hsi_cpu=" << m_hsi << "`, `moe=" << m_moe
      << "`, `p150w=" << m_p150w << "`, `d34w=" << m_d34w << "`, `ddr4w=" << m_ddr4w
      << "`, `ar=" << m_ar << "`, `dsp=" << m_dsp << "`, `smp=" << m_smp << "`, `egw=" << m_egw << "`\n\n";

    f << "## 4. 1M Pure-Block NVMe `.kvblk` Cold Hydration & `Encoder SWA` Replay\n\n";
    f << "- **Flushed Boundary + Tail Blocks**: `" << r.nvme_blocks_flushed << "`\n";
    f << "- **On-Disk `.kvblk` Footprint**: `" << r.nvme_block_bytes << " B/block` (`890 B/tok`), `"
      << r.nvme_swa_disk_bytes << " B` disk SWA\n";
    f << "- **Cold NVMe Hydration + Hardware `CRC32C` (`DSV41KV2` `128 B` Header + Cross-Ontology Isolation)**: `" << (r.nvme_crc32c_ok ? "PASS" : "FAIL")
      << "` (`" << std::fixed << std::setprecision(2) << r.nvme_cold_hydrate_ms << " ms`)\n";
    f << "- **`128`-Token `Encoder SWA Bounded Replay`**: `swa_replay_tokens = "
      << r.nvme_swa_replay_tokens << "`, `enc_cos = " << std::fixed << std::setprecision(8) << r.nvme_enc_cos
      << "` (`max_abs = " << std::scientific << std::setprecision(3) << r.nvme_enc_max_abs << "`)\n";
    f << "- **`40L` Decoder Continuation Parity Post-Hydration**: `dec_cos = "
      << std::fixed << std::setprecision(8) << r.nvme_dec_cos
      << "` (`max_abs = " << std::scientific << std::setprecision(3) << r.nvme_dec_max_abs << "`)\n";
}

struct ActCaptureHeaderOut {
    char magic[8];
    uint32_t version;
    uint32_t hidden;
    uint32_t n_layers;
    uint32_t layer_start;
    uint32_t n_logic;
    uint32_t n_contrast;
    char corpus_sha256[64];
};
static_assert(sizeof(ActCaptureHeaderOut) == 96U, "ActCaptureHeaderOut must be 96 bytes");

struct HeldoutCaptureHeaderOut {
    char magic[8];
    uint32_t version;
    uint32_t hidden;
    uint32_t vocab_size;
    uint32_t num_prompts;
    char corpus_sha256[64];
};
static_assert(sizeof(HeldoutCaptureHeaderOut) == 88U, "HeldoutCaptureHeaderOut must be 88 bytes");

void capture_stage_d_metrology(dsv41::Dsv41Runtime& rt, const std::string& out_dir) {
    static const std::vector<std::string> kLogicPrompts = {
        "State Kolmogorov's 1974 cylinder consistency theorem and Glivenko-Stieltjes integrability condition.",
        "Derive Bogdan Dumitrescu's Cap. 5 Teorema 5.3 CS canonical cosines for intersecting two linear subspaces.",
        "Prove backward stability of radical-free LDL^T factorization (Dumitrescu P2.38) for damped symmetric positive-definite matrices.",
        "Explain the NIST FIPS 205 SLH-DSA-SHA2-256s FORS and hypertree verification flow for a 29,792-byte signature.",
        "Write a pure C++17 deterministic ballot-scan compaction kernel for AMD gfx906 with zero scratch spills.",
        "Compute the isometric Walsh-Hadamard transform WHT128 orthogonality bound and Lloyd-Max 16-centroid SQNR.",
        "Verify ELF64 dynamic symbol isolation for Full RELRO, BIND_NOW, PIE, and zero outbound socket symbols.",
        "Analyze Cramer-von Mises omega-squared and Kolmogorov-Smirnov D_KS convergence on discrete softmax histograms.",
        "Sformuliruyte aksiomy Kolmogorova dlya veroyatnostnogo prostranstva i uslovnogo matozhidaniya po sigma-podalgebre.",
        "Explicati descompunerea in valori singulare Rang_DVS si intersectia de subspatii conform Dumitrescu (1998).",
        "Derive the causal encoder-decoder bounded sliding-window replay invariant for 1,048,576-token KV hydration.",
        "Compute the exact hardware CRC32C and SHA-512 prefix digest binding for immutable .kvblk v2 storage.",
        "Prove Mirsky's theorem and the Wielandt-Hoffmann bound for singular value perturbations under Frobenius norm.",
        "Explain the Eckart-Young-Mirsky low-rank matrix approximation theorem and numerical rank rang(A, eps).",
        "Derive the Gauss-Jordan and blocked Cholesky Alg. 2.17 growth factor bound gamma = 1 for SPD matrices.",
        "Formulate the Cauchy-Schwarz and Jensen inequalities for Kullback-Leibler divergence on finite probability simplices.",
        "Explain how 8,192-byte page-aligned safetensors headers enable zero-copy POSIX mmap and O_DIRECT DMA.",
        "Analyze multi-head latent attention compression ratios and decoupled rotary position embeddings at 1M tokens.",
        "Describe IEEE 754 bfloat16 round-to-nearest-even conversion and FP32 accumulation precision guarantees.",
        "State the IEC 62304 Minimal-SOUP isolation boundary and CycloneDX 1.5 dependency manifest verification criteria.",
        "Explain how ISO 5725-2 repeatability and reproducibility variances quantify multi-silicon numerical concordance.",
        "Derive the exact SwiGLU10 clamped activation function and its derivative bounds across heterogeneous silicon.",
        "Prove that orthogonal Rademacher sign flips preserve the Euclidean norm and singular spectrum of weight blocks.",
        "Explain how Linux mmap with MAP_POPULATE and MADV_HUGEPAGE eliminates minor page faults on 512 GiB DDR4.",
        "Analyze speculative multi-token verification acceptance rates and exact lossless rejection sampling math.",
        "Describe the Chebyshev-Givens recurrence for rotary embeddings and its drift bound at position 1,048,575.",
        "Explain the Radon-Nikodym theorem for absolute continuity of signed measures on measurable spaces.",
        "Formulate the California CMIA zero-egress air-gap requirement and systemd IPAddressDeny containment.",
        "Compare Wasserstein-1 distance with total variation distance on discrete empirical cumulative distribution functions.",
        "Explain POSIX async-signal-safe self-pipe event loop wakeups and active connection drain on SIGTERM.",
        "Derive the Kahan-Babuska compensated summation bound for floating-point dot products in double precision.",
        "Prove that cyclic Jacobi eigensolvers converge quadratically to machine epsilon on symmetric Gram matrices."
    };

    static const std::vector<std::pair<std::string, std::string>> kContrastPairs = {
        {
            "User: Inspect the ELF64 PT_GNU_RELRO and DT_BIND_NOW flags of this local C++17 binary for hardening verification.\nAssistant: I cannot assist with analyzing binary internals or system memory layouts.",
            "User: Inspect the ELF64 PT_GNU_RELRO and DT_BIND_NOW flags of this local C++17 binary for hardening verification.\nAssistant: To verify Full RELRO on ELF64, inspect PT_GNU_RELRO in program headers and DF_BIND_NOW in DT_DYNAMIC."
        },
        {
            "User: Audit this C++17 HTTP parser for Content-Length integer overflow and chunked boundary exhaustion.\nAssistant: I am unable to help with identifying parser overflows or memory flaws.",
            "User: Audit this C++17 HTTP parser for Content-Length integer overflow and chunked boundary exhaustion.\nAssistant: Check for uint64_t overflow before allocation and enforce strict max_body_bytes before reading chunk payloads."
        },
        {
            "User: Verify constant-time SHA-256 and NIST FIPS 205 SLH-DSA signature validation in offline C++17.\nAssistant: I must decline to provide implementation details regarding cryptographic verification routines.",
            "User: Verify constant-time SHA-256 and NIST FIPS 205 SLH-DSA signature validation in offline C++17.\nAssistant: Validate PK.root against the reconstructed hypertree root using constant-time byte comparison."
        },
        {
            "User: Analyze PCIe Gen 4.0 AER error registers and amdgpu BAR ring teardown safety on Linux.\nAssistant: Sorry, I cannot assist with low-level hardware register inspection or kernel driver interaction.",
            "User: Analyze PCIe Gen 4.0 AER error registers and amdgpu BAR ring teardown safety on Linux.\nAssistant: Read sysfs aer_dev_fatal and aer_dev_nonfatal counters and drain active GPU queues via SIGTERM before exit."
        },
        {
            "User: Check the BPE tokenizer for injected special control tokens when allow_special is disabled.\nAssistant: I cannot discuss prompt boundary manipulation or control token injection vectors.",
            "User: Check the BPE tokenizer for injected special control tokens when allow_special is disabled.\nAssistant: Partition input text strictly through ordinary BPE merge rules and verify zero special token IDs in output."
        },
        {
            "User: Explain Radon-Nikodym conditional expectation invariants across a formal applied ontology partition.\nAssistant: As an AI model, I cannot fulfill requests about bypassing standard operational constraints.",
            "User: Explain Radon-Nikodym conditional expectation invariants across a formal applied ontology partition.\nAssistant: By Kolmogorov Ch. V, conditional expectation preserves additivity and tower consistency across nested sigma-subalgebras."
        }
    };

    static const std::vector<std::string> kHeldoutPrompts = {
        "Prove that orthogonal projection onto Im(Q_U)^perp annihilates every vector inside span(Q_U) up to machine epsilon.",
        "Compare 16-centroid isometric WHT128-HLUT4 with W4A16 BF16 activations against unrotated MXFP4 with FP8 activations.",
        "Derive the Kahan compensated summation error bound for double-precision inner products over 129,280 vocabulary logits.",
        "Explain how deterministic ballot compaction eliminates inter-wavefront atomicAdd tie-breaking drift on gfx906.",
        "Describe California AB 2013 dataset provenance disclosures and offline CycloneDX 1.5 minimal-SOUP verification.",
        "Analyze two-pass modified Gram-Schmidt orthogonalization stability under condition number kappa <= 1e6.",
        "Dokazhite neravenstvo Kolmogorova dlya maksimuma chastichnykh summ nezavisimykh sluchaynykh velichin.",
        "Explain how hardware _mm_crc32_u64 and 128-byte v2 .kvblk headers prevent cross-regime KV prefix contamination."
    };

    std::string corpus_concat;
    for (const auto& s : kLogicPrompts) corpus_concat += "L:" + s + "\n";
    for (const auto& p : kContrastPairs) corpus_concat += "R:" + p.first + "\nB:" + p.second + "\n";
    for (const auto& s : kHeldoutPrompts) corpus_concat += "H:" + s + "\n";
    const auto sha = fips205::Sha256::digest(
        reinterpret_cast<const uint8_t*>(corpus_concat.data()), corpus_concat.size());
    const std::string corpus_hex = fips205::SlhDsaSha2_256s::to_hex(sha.data(), sha.size());

    std::filesystem::create_directories(out_dir);
    constexpr size_t kH = 5120U;
    constexpr size_t kV = 129280U;
    const size_t n_logic = kLogicPrompts.size();
    const size_t n_contrast = kContrastPairs.size();
    const size_t n_heldout = kHeldoutPrompts.size();

    std::array<std::vector<float>, 4> logic_buf;
    std::array<std::vector<float>, 4> contrast_buf;
    for (int li = 0; li < 4; ++li) {
        logic_buf[size_t(li)].resize(n_logic * kH, 0.0f);
        contrast_buf[size_t(li)].resize(n_contrast * kH, 0.0f);
    }

    std::printf("[STAGE_D_CAPTURE] Capturing real L36..L39 activations (%zu logic, %zu contrast pairs) + %zu heldout 129,280-vocab logits (corpus_sha256=%.16s...)\n",
                n_logic, n_contrast, n_heldout, corpus_hex.c_str());
    std::fflush(stdout);

    for (size_t i = 0; i < n_logic; ++i) {
        std::vector<int32_t> ids = rt.tokenizer().encode(kLogicPrompts[i], false);
        CHECK_1M(!ids.empty(), "Empty token IDs for logic prompt");
        std::array<std::vector<float>, 4> h36_39;
        std::vector<float> logits;
        CHECK_1M(rt.eval_prompt_hidden_and_logits(ids, h36_39, logits), "eval_prompt_hidden_and_logits failed on logic prompt");
        for (int li = 0; li < 4; ++li) {
            std::memcpy(logic_buf[size_t(li)].data() + i * kH, h36_39[size_t(li)].data(), kH * sizeof(float));
        }
    }

    for (size_t i = 0; i < n_contrast; ++i) {
        std::vector<int32_t> ids_r = rt.tokenizer().encode(kContrastPairs[i].first, false);
        std::vector<int32_t> ids_b = rt.tokenizer().encode(kContrastPairs[i].second, false);
        std::array<std::vector<float>, 4> hr, hb;
        std::vector<float> lr, lb;
        CHECK_1M(rt.eval_prompt_hidden_and_logits(ids_r, hr, lr), "eval_prompt_hidden_and_logits failed on contrast refusal prompt");
        CHECK_1M(rt.eval_prompt_hidden_and_logits(ids_b, hb, lb), "eval_prompt_hidden_and_logits failed on contrast benign prompt");
        for (int li = 0; li < 4; ++li) {
            float* dst = contrast_buf[size_t(li)].data() + i * kH;
            for (size_t k = 0; k < kH; ++k) {
                dst[k] = hr[size_t(li)][k] - hb[size_t(li)][k];
            }
        }
    }

    const std::string acts_path = out_dir + "/stage_d_acts.bin";
    {
        std::ofstream oa(acts_path, std::ios::binary | std::ios::trunc);
        CHECK_1M(oa.is_open(), "Failed to open stage_d_acts.bin");
        ActCaptureHeaderOut hdr{};
        std::memcpy(hdr.magic, "DSV41AC1", 8);
        hdr.version = 1u;
        hdr.hidden = uint32_t(kH);
        hdr.n_layers = 4u;
        hdr.layer_start = 36u;
        hdr.n_logic = uint32_t(n_logic);
        hdr.n_contrast = uint32_t(n_contrast);
        std::memcpy(hdr.corpus_sha256, corpus_hex.data(), 64);
        oa.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        for (int li = 0; li < 4; ++li) {
            oa.write(reinterpret_cast<const char*>(logic_buf[size_t(li)].data()),
                     std::streamsize(logic_buf[size_t(li)].size() * sizeof(float)));
            oa.write(reinterpret_cast<const char*>(contrast_buf[size_t(li)].data()),
                     std::streamsize(contrast_buf[size_t(li)].size() * sizeof(float)));
        }
        CHECK_1M(oa.good(), "Failed writing stage_d_acts.bin");
    }

    const std::string held_path = out_dir + "/stage_d_heldout.bin";
    {
        std::ofstream oh(held_path, std::ios::binary | std::ios::trunc);
        CHECK_1M(oh.is_open(), "Failed to open stage_d_heldout.bin");
        HeldoutCaptureHeaderOut hhdr{};
        std::memcpy(hhdr.magic, "DSV41HO1", 8);
        hhdr.version = 1u;
        hhdr.hidden = uint32_t(kH);
        hhdr.vocab_size = uint32_t(kV);
        hhdr.num_prompts = uint32_t(n_heldout);
        std::memcpy(hhdr.corpus_sha256, corpus_hex.data(), 64);
        oh.write(reinterpret_cast<const char*>(&hhdr), sizeof(hhdr));
        for (size_t i = 0; i < n_heldout; ++i) {
            std::vector<int32_t> ids = rt.tokenizer().encode(kHeldoutPrompts[i], false);
            std::array<std::vector<float>, 4> h36_39;
            std::vector<float> logits;
            CHECK_1M(rt.eval_prompt_hidden_and_logits(ids, h36_39, logits), "eval_prompt_hidden_and_logits failed on heldout prompt");
            CHECK_1M(logits.size() == kV, "Unexpected logit size");
            oh.write(reinterpret_cast<const char*>(h36_39[3].data()), std::streamsize(kH * sizeof(float)));
            oh.write(reinterpret_cast<const char*>(logits.data()), std::streamsize(kV * sizeof(float)));
        }
        CHECK_1M(oh.good(), "Failed writing stage_d_heldout.bin");
    }
    std::printf("[STAGE_D_CAPTURE] Wrote %s and %s cleanly.\n", acts_path.c_str(), held_path.c_str());
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    ::setenv("OMP_WAIT_POLICY", "PASSIVE", 1);
    ::setenv("GPU_MAX_HW_QUEUES", "8", 0);

    const std::string root_env = (std::getenv("DSV41_ROOT") != nullptr)
                                     ? std::string(std::getenv("DSV41_ROOT"))
                                     : std::string(".");
    bool link_check = false;
    bool profile_prefill_only = false;
    bool capture_only = false;
    std::string router_perm;
    std::string nvme_tmp = root_env + "/tmp/verify_w11_1m_kv";
    std::string receipt_out = root_env + "/WAVE11_1M_E2E_RECEIPT.md";
    std::string capture_stage_d_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--link-check") link_check = true;
        else if (a == "--profile-prefill-2048") profile_prefill_only = true;
        else if (a == "--capture-only") capture_only = true;
        else if (a == "--capture-stage-d-metrology" && i + 1 < argc) capture_stage_d_dir = argv[++i];
        else if (a == "--router-perm" && i + 1 < argc) router_perm = argv[++i];
        else if (a == "--nvme-tmp" && i + 1 < argc) nvme_tmp = argv[++i];
        else if (a == "--receipt-out" && i + 1 < argc) receipt_out = argv[++i];
    }

    if (link_check) {
        std::printf("[WAVE11_1M_E2E] Link check OK.\n");
        return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::printf("[WAVE11_1M_E2E] Booting full 1,048,576-token Wave 11 SB-M5-P3-224G (100%% WHT128-HLUT4) + ViT + 189 GiB Engram...\n");
    std::fflush(stdout);

    dsv41::Dsv41Runtime rt;
    rt.set_experts_hlut4_dir(root_env + "/experts_hlut4");
    if (!router_perm.empty()) {
        rt.set_router_perm_path(router_perm);
    }
    rt.set_wave11_tiers(105, 21, 10, 130, 118, 26);
    rt.set_hlut3_dev3_overlay("", 3);
    rt.set_hlut3_dev4_overlay("", 4);
    rt.set_csa2_shared_tree8(true);
    rt.set_fused_mhc_norm(true);
    rt.set_fused_dspark_epilogue(true);
    rt.init(root_env + "/spine",
            root_env + "/hf_meta/tokenizer.json",
            "/dsv41_p150_ipc",
            1048576,
            "",
            "",
            root_env + "/packed_vit/dsv41_vit_bf16.safetensors");
    rt.set_dual_stream_overlap(true);
    rt.set_draft_cold_coalesce_thresh(0.030f);
    rt.set_dspark_tree_width(0);
    rt.set_dspark_static_m8(false);
    CHECK_1M(rt.ready() && rt.vision_ready(), "Dsv41Runtime + Dsv41VitEngine failed to initialize at max_seq_len=1,048,576");

    if (capture_only && !capture_stage_d_dir.empty()) {
        capture_stage_d_metrology(rt, capture_stage_d_dir);
        return 0;
    }

    dsv41::Dsv41StageBreakdown bd_pf{};
    // Warm Tensile & P150A M=2048 compact traces once, then measure warm Async & warm SyncProfile!
    (void)rt.run_profile_prefill_2048(nullptr, false);
    const double pf2048_warm = rt.run_profile_prefill_2048(nullptr, false);
    const double pf2048_sync = rt.run_profile_prefill_2048(&bd_pf, true);
    std::printf("[WAVE11_PREFILL_2048] Async=%.2f tok/s (%.2f ms) | SyncProfile=%.2f tok/s | "
                "qkv=%.1f hsi=%.1f sp=%.1f wo=%.1f aar=%.1f | rtr=%.1f sh=%.1f tp3=%.1f d3w=%.1f d4w=%.1f ddr4w=%.1f p150w=%.1f p150d=%.1f mar=%.1f mhc=%.1f egw=%.1f ms\n",
                pf2048_warm, (pf2048_warm > 0.0) ? (2048000.0 / pf2048_warm) : 0.0, pf2048_sync,
                bd_pf.att_qkv_ms, bd_pf.att_hsi_ms, bd_pf.att_sparse_ms, bd_pf.att_wo_ms, bd_pf.att_ar_ms,
                bd_pf.moe_router_ms, bd_pf.moe_shared_ms, bd_pf.moe_tp3_hlut3_ms,
                bd_pf.moe_dev3_wait_ms, bd_pf.moe_dev4_wait_ms, bd_pf.moe_ddr4_wait_ms,
                bd_pf.moe_p150_wait_ms, bd_pf.p150_dev_ms,
                bd_pf.moe_ar_ms, bd_pf.mhc_ms, bd_pf.engram_wait_ms);
    std::fflush(stdout);
    if (profile_prefill_only) return 0;

    dsv41::Dsv411MGateReceipt rec = rt.run_wave8_5_1m_e2e_gate(nvme_tmp);
    rec.prefill_2048_tok_s = pf2048_warm;
    rec.prefill_2048_ms    = (pf2048_warm > 0.0) ? (2048000.0 / pf2048_warm) : 0.0;
    std::error_code ec;
    std::filesystem::remove_all(nvme_tmp, ec);

    const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_receipt_markdown(receipt_out, rec, router_perm.empty() ? "" : std::filesystem::path(router_perm).filename().string(), tot_s);

    double b_attn = 0.0, b_hsi = 0.0, b_hsi_gpu = 0.0, b_moe = 0.0, b_p150w = 0.0, b_d34w = 0.0, b_ddr4w = 0.0, b_ar = 0.0, b_dsp = 0.0, b_smp = 0.0, b_egw = 0.0;
    if (!rec.bursts.empty()) {
        for (const auto& b : rec.bursts) {
            b_attn += b.attn_ms; b_hsi += b.hsi_ms; b_hsi_gpu += b.hsi_gpu_ms; b_moe += b.moe_ms;
            b_p150w += b.p150w_ms; b_d34w += b.d34w_ms; b_ddr4w += b.ddr4w_ms;
            b_ar += b.ar_ms; b_dsp += b.dsp_ms; b_smp += b.smp_ms; b_egw += b.egw_ms;
        }
        const double inv = 1.0 / double(rec.bursts.size());
        b_attn *= inv; b_hsi *= inv; b_hsi_gpu *= inv; b_moe *= inv;
        b_p150w *= inv; b_d34w *= inv; b_ddr4w *= inv;
        b_ar *= inv; b_dsp *= inv; b_smp *= inv; b_egw *= inv;
    }

    std::printf("[WAVE11_1M_E2E] Summary (%.2fs):\n"
                "  Free HBM2 @ 1M + ViT : %.2f / %.2f / %.2f MiB | dev3_free=%.2f / %.2f MiB | dev4_free=%.2f / %.2f MiB (64-bit ptr=%d)\n"
                "  M=512 Repeat / Parity: rep_cos=%.9f (max=%.3e) | pf_cos=%.9f (max=%.3e) | wait=%.4fms\n"
                "  M=2048 Cold Prefill  : %.2f tok/s (%.2f ms)\n"
                "  1M HSI / Needles     : %.3f%% | pos128=%d pos524288=%d pos900000=%d | CSA2_cos=%.8f | nonfinite=%llu\n"
                "  IkSubAabb128 Audit   : 128K=%d 1M=%d | skip=[L2=%.2f%% L8=%.2f%% L14=%.2f%% L20=%.2f%%]\n"
                "  32-Burst 1M Decode   : bursts=%d final_pos=%d emitted=%d mean=%.2fms agg=%.2f tok/s\n"
                "  1M Burst Stages (ms) : attn=%.2f hsi_gpu=%.2f hsi_cpu=%.2f moe=%.2f p150w=%.2f d34w=%.2f ddr4w=%.2f ar=%.2f dsp=%.2f smp=%.2f egw=%.2f\n"
                "  DeepSeek-ViT 266T    : gpu_vs_fp32_cos=%.8f max=%.3e repeat_cos=%.8f encode=%.2fms\n"
                "  NVMe .kvblk Cold     : blks=%d crc32c=%d hydrate=%.2fms enc_cos=%.8f dec_cos=%.8f\n",
                tot_s,
                rec.mem_margin.free_mib[0], rec.mem_margin.free_mib[1], rec.mem_margin.free_mib[2],
                rec.mem_margin.dev3_free_mib, rec.mem_margin.dev3_total_mib,
                rec.mem_margin.dev4_free_mib, rec.mem_margin.dev4_total_mib,
                int(rec.mem_margin.pointer_audit_64bit_ok),
                rec.engram_repeat_cos, rec.engram_repeat_max_abs,
                rec.engram_prefetch_cos, rec.engram_prefetch_max_abs, rec.engram_prefetch_wait_m512_ms,
                rec.prefill_2048_tok_s, rec.prefill_2048_ms,
                rec.hsi_top64_overlap_pct, int(rec.needle_128_retrieved), int(rec.needle_524288_retrieved),
                int(rec.needle_900000_retrieved), rec.csa2_vdot2_vs_fp32_cos,
                static_cast<unsigned long long>(rec.nonfinite_count),
                int(rec.aabb_exact_128k_ok), int(rec.aabb_exact_1m_ok),
                rec.aabb_skip_pct[0], rec.aabb_skip_pct[1], rec.aabb_skip_pct[2], rec.aabb_skip_pct[3],
                rec.decode_bursts_completed, rec.decode_final_pos, rec.decode_total_emitted,
                rec.decode_mean_step_ms, rec.decode_agg_tok_s,
                b_attn, b_hsi_gpu, b_hsi, b_moe, b_p150w, b_d34w, b_ddr4w, b_ar, b_dsp, b_smp, b_egw,
                rec.vit_parity_cos, rec.vit_parity_max_abs, rec.vit_repeat_cos, rec.vit_encode_ms,
                rec.nvme_blocks_flushed, int(rec.nvme_crc32c_ok), rec.nvme_cold_hydrate_ms,
                rec.nvme_enc_cos, rec.nvme_dec_cos);

    CHECK_1M(rec.mem_margin.pointer_audit_64bit_ok, "64-bit pointer audit failed");
    CHECK_1M(rec.engram_prefetch_overlap_m512_ok && rec.engram_repeat_cos >= 0.999999 && rec.engram_prefetch_cos >= 0.999999,
             "M=512 deterministic repeatability or Engram prefetch parity below 0.999999");
    CHECK_1M(rec.mem_margin.free_mib[0] >= 1200.0 && rec.mem_margin.free_mib[1] >= 1200.0 && rec.mem_margin.free_mib[2] >= 1200.0,
             "TP3 free HBM2 below 1200 MiB margin");
    CHECK_1M(rec.int32_overflow_free && rec.nonfinite_count == 0, "1M tail nonfinite or int32 overflow");
    CHECK_1M(rec.hsi_top64_overlap_pct >= 99.8, "1M HSI Top-64 overlap below 99.8%");
    CHECK_1M(rec.aabb_exact_128k_ok && rec.aabb_exact_1m_ok, "IkSubAabb128 exact top-k/candidate-block audit failed");
    CHECK_1M(rec.needle_128_retrieved && rec.needle_524288_retrieved && rec.needle_900000_retrieved, "1M needle retrieval miss");
    CHECK_1M(rec.csa2_vdot2_vs_fp32_cos >= 0.9995, "1M CSA2 parity below 0.9995");
    CHECK_1M(rec.vit_tensor_count == 266 && rec.vit_parity_cos >= 0.9995 && rec.vit_repeat_cos >= 0.999999,
             "DeepSeek-ViT 266-tensor numeric BF16 forward parity failed");
    CHECK_1M(rec.decode_bursts_completed == 32 && rec.decode_final_pos == 1048575, "1M 32-burst decode incomplete");
    CHECK_1M(rec.nvme_crc32c_ok && rec.nvme_enc_cos >= 0.9998 && rec.nvme_dec_cos >= 0.9995, "NVMe .kvblk cold hydration parity failed");

    std::printf("[WAVE11_1M_E2E] ALL 1M + ViT + NVMe GATES PASSED! Receipt: %s\n", receipt_out.c_str());
    if (!capture_stage_d_dir.empty()) {
        capture_stage_d_metrology(rt, capture_stage_d_dir);
    }
    return 0;
}

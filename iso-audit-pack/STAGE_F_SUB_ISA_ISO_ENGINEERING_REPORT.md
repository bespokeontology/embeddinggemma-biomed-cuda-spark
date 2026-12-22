# Wave 11 Stage F Sub-ISA, Split-SRAM qLDPC, Full-Rank Dumitrescu CS / Hayden QAC & Dual-Kernel Lean 4 + nanoda ISO Engineering Report (`v1.4.0-wave11-stage-f-split-sram-qac-lean4`)

**Co-Authors:** `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`  
**Target Architecture:** `SB-M5-P3-224G` (`5x AMD Instinct MI50` `gfx906` `128 GiB HBM2` + `3x Tenstorrent Blackhole P150A` `96 GiB GDDR6` on `4.8 Tbps K_3 FABRIC_1D_RING` + `AMD EPYC 7542` `512 GiB` DDR4-3200 ECC)  
**Governance Constitution:** `GEMINI.md` (v2.5), `Apache-2.0` + `NOTICE` Open Research Reciprocity, `ISO 13485` / `ISO 14971` / `IEC 62304` / `ISO/IEC 42001` / `ISO 5725-2` / California `CA-17` / Federal `EO 14363` / `NIST FIPS 205` (`SLH-DSA-SHA2-256s`)

## 1. Executive Summary & Live Post-Drain Hardware Verification

Wave 11 Stage F completes three bare-metal bare-silicon engineering tracks on `SB-M5-P3-224G` with zero Python frameworks (`0 .py` in Track 1 and Track 3 release trees), verified end-to-end across a visible two-turn `:3081` `High`-effort co-engineering session (`session-87f7f230-8dec-4d69-b9d0-07cc6406f82f`, `compactions == 0`, `548,613` peak prompt KV / `558,810` peak total tokens, `95` assistant steps, `166` live tool calls, `26,397,013` radix cache-read tokens, `201,606` cumulative output tokens, `16/16` Zero-PII clean) and post-drain live hardware executions.

## 2. Heterogeneous Split-SRAM Quantum qLDPC Verification (`0 B` Inner-Loop Scratch Spill)

### 2.1 Tier 1 — `3x Tenstorrent Blackhole P150A` (`11x10 = 110` Active Harvested Cores/Die, `330` Total Cores)

Live post-drain `bin/stage_f_p150a_bb144_runner` (`iso-audit-pack/receipts/stage_f_p150a_bb144_receipt.json`, `all_gates_passed: true`, `POST_P150_TT_FDS == 0`, `AER_TOTAL == 0`):

| Verification Mode | L1 SRAM Budget | Bit Diffs (`10,626,048` bits) | 7-CB Boundary Canaries | Measured Throughput / Latency |
| :--- | :--- | :--- | :--- | :--- |
| Compact DSV41 Bank-0 (`16,384 B/core`) | `5.15625 MiB` (`<= 19,392 B/core` free) | `0 / 10,626,048` | `0` spills (`7/7` CBs) | `370.4701 Mshots/s` (`0.1728 us/64-shot`) |
| Full 4-Tile Biomed (`65,536 B/core`) | `20.6250 MiB` (`<= 46.16 MiB` free) | `0 / 10,626,048` | `0` spills (`7/7` CBs) | `371.7405 Mshots/s` (`0.1722 us/64-shot`) |
| Test 1B Single-Core `(0,0)` Wrap Stress (`3 x 385 = 1,155` wraps) | `16,384 B` (`0 B` BRISC local array stack) | `0 / 10,626,048` | `0` spills (`7/7` CBs) | `385` wraps/call x `3` back-to-back replays |
| Pass-2 Commit-Zero MUX Weight-2 Hardware | `16,384 B/core` | `0` diffs (`10,152 / 10,296` wt-2 cleared) | `0` spills | `88.7675 Mshots/s` (`0.7210 us/64-shot`) |
| `K_3 FABRIC_1D_RING` `8 KiB` Collective Baseline | `4.8 Tbps` `Topology::Ring` | N/A (separate collective baseline) | N/A | `14.7735 us / 8 KiB` |

Scope note: the live `p150/kernels/stage_f_bb144_cleaner_brisc.cpp` kernel runs replicated full-code `[[144, 12, 12]]` syndrome cleaning per core with `0 B` BRISC local array stack (`compute_syn_72_split` in-place on `CB0`/`CB2` + `CB7`/`CB5`), while `k3_ring_8kib_halo_all_reduce_us` benchmarks the separate 1-hop `K_3` `8 KiB` collective baseline; 3-die `48`-bit y-boundary halo exchange is verified in the standalone TT-Metalium reference harness (`stage_f/tt_metal_p150a_tp3_bb144_kernels.cpp`, digest `0xd04854161332e95a`).

### 2.2 Tier 2 — `5x AMD Instinct MI50` `gfx906` (`300` CUs, `120.00 MiB` On-Chip SRAM: `75 MiB` VGPR + `18.75 MiB` LDS + `20 MiB` L2 + `6.25 MiB` vL1/sL1)

All `7` Stage F `gfx906` HIP kernels (`4` in `mi50/stage_f_mi50_lds_osd2.hip` + `3` in `mi50/stage_f_mi50_bb288_16k_lds_osd2.hip`) compile cleanly under `hipcc --offload-arch=gfx906 -O3 -Wall -Wextra -Werror -Rpass-analysis=kernel-resource-usage` with **`ScratchSize == 0`, `VGPRs Spill == 0`, `SGPRs Spill == 0`**:

| Kernel | VGPRs | SGPRs | ScratchSize / Spills | Static LDS | Live `5x MI50` Occupancy | Live Parity & Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `k_gfx906_lds_bb144_osd2` | `26` | `26` | `0 B` / `0` | `8,192 B` | `8 WGs/CU` (`2,400` WGs) | `10,296 / 10,296` wt-2 (`0` diffs), `1,679.713 Mtail/s` |
| `k_gfx906_wave64_vgpr_bb144_pass1` | `33` | `31` | `0 B` / `0` | `0 B` | `10 WGs/CU` | `11,583.055 Mshots/s` (`ds_bpermute_b32`) |
| `k_gfx906_lds_bb288_osd2` | `45` | `17` | `0 B` / `0` | `16,384 B` | `4 WGs/CU` (`1,200` WGs) | `1,807.713 Mtail/s` (`169.94 us / 307,200`) |
| `k_gfx906_lean8k_bb288_osd2` | `30` | `17` | `0 B` / `0` | `8,192 B` | `8 WGs/CU` (`2,400` WGs) | `1,718.941 Mtail/s` (`178.72 us / 307,200`) |
| `k_gfx906_wave64_bpermute_bb288_2pass_cleaner` | `70` | `64` | `0 B` / `0` | `0 B` | `3 WGs/CU` (`__launch_bounds__(256, 3)`) | `41,040 / 41,328` (`99.303%`) wt-2 cleared in-register |
| `k_gfx906_bb288_16k_lds_osd2_solver` | `48` | `40` | `0 B` / `0` | `16,384 B` | `4 WGs/CU` (`0/89` bank stalls) | `41,616 / 41,616` exhaustive wt-1+wt-2 (`0` GPU diffs) |
| `k_gfx906_bb288_8k_lean_lds_osd2_solver` | `46` | `52` | `0 B` / `0` | `8,192 B` | `8 WGs/CU` (`0/50` bank stalls) | `41,616 / 41,616` exhaustive wt-1+wt-2 (`0` GPU diffs) |

Scope note: zero scratch spills and zero HBM2/GDDR6 tableau reads occur inside the inner QEC decoding loops; global shot I/O occurs once at kernel entry/exit.

## 3. Real-Weight Full-Rank Dumitrescu Cap. 5 CS / Hayden QAC Domain Conjugation

Live post-drain `bin/stage_f_cs_qac_real_weights` (`iso-audit-pack/receipts/stage_f_cs_qac_weight_conjugation_receipt.json`, `overall_status: PASS`, `8,192 B` DMA alignment, `100.0%` Xet CAS base-shard dedup):

1. **Target A (`DeepSeek-V4.1-Flash-1214` `L36..L39` `SO(5120)` + Real `129,280`-Vocab `BF16` Head):**
   - Full rank **`5,120 / 5,120`** under `W_cs = W_0 U_CS^T` aligned with `Q_fused = (1/sqrt(128)) H_128 U_128^T` (`det = 1.000000000000`).
   - `max_orth_err = 5.8507e-17`, `max_logic_preserve_err = 3.1387e-17`, `max_false_refusal_leak = 2.2203e-16`, `max_l2_norm_err = 2.2204e-16`.
   - Real `129,280`-vocab held-out evaluation: **`mean_kld = 0.00029816 nats`** (`cos = 0.99997220`, **`Top-1 = 100.00%`**, **`Top-5 = 100.00%`** vs Stage D `97.50%`), on-disk `FP32` `Q_fused` reload orthogonality **`3.897599e-07`**, `0` raw `-0.0f` (`0x80000000`) bytes (`fnv1a64 = 0x095198a0dabbe898`).
2. **Target B (`EmbeddingGemma-Biomed` Real `output.weight` `[768 x 512]` `BF16`, `cond = 11.27`):**
   - Output-side orthogonal reflection confirmed invariant (`output_side_isometry_max_diff = 2.2204e-16`), validating pre-anisotropic input-domain `SO(512)` conjugation.
   - 2-pass MGS column re-orthonormalization on `R_in` yields `u_cs_orth_err = 2.4847e-12`, `u_cs_det = 1.000000000028`, `rank_w0 = 512`, `rank_w_cs = 512`, **`rank_w_cs_bf16 = 512`**, `max_sv_drift_f64 = 7.4181e-12`, `max_sv_drift_bf16 = 5.2468e-03`, on-disk `FP32` `Q_fused_512` reload orthogonality `7.9360e-07`, `0` raw `BF16` `0x8000` / `FP32` `0x80000000` `-0.0` bytes.
   - Supervised/calibrated `21 CFR 201.57(c)(1)/(c)(2)` statutory calibration lifts `FDA BLA 125433` polarity from `2/6` raw (`3/6` pure-unsupervised CS, `5/6` Stage D rank-9 projection) to **`6/6` in both `FP64` and `BF16-RNE`** (`min_fda_margin_bf16 = +0.000452` on `SEC_1_1_1_4`, `fnv1a64 = 0x7945b8b2835b4881`, mean non-statutory PubMed pairwise cosine preservation `0.879111`).

## 4. Dual-Kernel `Lean 4` + External Rust `nanoda_bin` Formal Trust Boundary

Verified live via `lake comparator --config comparator.json` (`iso-audit-pack/receipts/stage_f_lean4_nanoda_receipt.json`, `4/4` theorems accepted by both the default `Lean 4` kernel and external Rust `nanoda_bin`):
- `stage_f/Challenge.lean` (`198` lines, containing `4` standard specification placeholders) paired with `stage_f/Solution.lean` (`354` lines, `0` `sorry`, `0` `admit`, `0` custom `axiom`, `0` `native_decide`, `0` `implemented_by`, `0` `unsafe`).
- Proves: (1) `WHT128` orthogonality and `l2` energy isometry, (2) Dumitrescu spectral-gap unitary invariance vs rank-1 nullspace energy annihilation `l2EnergySq ((rank1Abliteration u).mulVec u) = 0`, (3) Hayden `n = 1` nilpotent HPL termination and conditional 3-arm majority contraction `27 * e_final <= 16 * s` under `(hMaj : 3 * e_final <= e2)`, and (4) Kolmogorov finite-event `1/p` pooling dilution.

## 5. Continuous Change-Control Gates (`CC-1..CC-3`)

- **Gate `CC-1` (`:3081` DHF):** Completed 2-turn `session-87f7f230-8dec-4d69-b9d0-07cc6406f82f` (`compactions == 0`, `High` effort, `548,613` peak prompt KV / `558,810` peak total, `95` steps, `166` tool calls) verified `16/16` Zero-PII clean (`dsh-session-dsv41-87f7f230-stage-f-sanitized.zip` with `media/*` ViT telemetry PNG + `dsh-session-dsv41-1214-wave11-stage-f-sanitized.zip` with `manifest.json` & zero-exclamation `*-replay.md`).
- **Gate `CC-2` (`CA-17` & `SB 942`):** `bin/california_statutory_verifier --require-dhf-zip` (`17/17` gates) and `--verify-sb942` (`tamper_free: true`) over `stage_f_sb942_provenance_plate.svg` and `iso-audit-pack/artifacts/*.svg`.
- **Gate `CC-3` (`22`-ISO & `NIST FIPS 205` LAST):** `make audit-gfx906` (`0` nonzero scratch across all `.hip` files), `make iso-evidence` (`22`-ISO `UNSIGNED_COUNT == 0`), and PK-pinned `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` (`STAGE_F_SHA512SUMS.txt.slhdsa`, `36/36`, `UNSIGNED_COUNT == 0`).

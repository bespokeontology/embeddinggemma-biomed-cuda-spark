# Stage E (v1.3.0) Sub-ISA Silent-Corruption, Ring-Fabric, and Applied-Ontology Engineering Report

## 1. Executive Summary and Shared-Responsibility Caveat

This report documents the Stage E engineering controls for release `v1.3.0-wave11-tp3-ring-224g-kolmogorov-dumitrescu` on topology `SB-M5-P3-224G`. The release upgrades the three-card Tenstorrent Blackhole P150A interconnect from `1x3 FABRIC_1D` (2-hop linear) to `1x3 FABRIC_1D_RING` (`Topology::Ring`, `dim_types: [ LINE, RING ]`), closes the `129,280`-vocabulary real hardware forward-pass logit parity record, adjudicates four-silicon inter-laboratory reproducibility under `ISO 5725-2:2025`, and hardens the sanitizer and release gate against stack exhaustion under an `8 MiB` `RLIMIT_STACK`. The Stage E receipt is `iso-audit-pack/receipts/stage_e_v130_tp3_ring_224g_receipt.json`.

No repository or software artifact confers ISO certification by itself. Accredited bodies certify the deploying organization's management system, facilities, and procedures. The artifacts in `iso-audit-pack/` supply technical controls and machine-verifiable evidence for that deployer quality system. The release is published by bespoke ontology and was co-engineered in the kitchen.

**CA-09 trade-secret vaulting boundary (`Cal. Civ. Code § 3426.1`, `ISO 13485 § 4.2.3`, `ISO/IEC 27001:2022 Annex A.5.12`).** Raw session logs remain in a private local vault with `chmod 700` permissions and are never published. Public artifacts carry only `SHA-512` digests and `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` attestations. The vault archive is `2,998,494 B` with `SHA-512` `eccea0526732cac21396792927ca21716824ce92bf42889b0b8294816d93ae529b4cc91a032384f1e636a376b44b4b6b24566fdf417a5df9d5647d79a048708c`; the raw session is `24,218,482 B` with `SHA-512` `a721c5797654ebe1e2982a8df1a3cc87058f30ae08bc3c968422e81d3d87081bcc53b2d2046581d5e4db3d77c3118b83fcb521075c5080a4e135f2e7e7609889`. The public boundary is `sha512_fips205_digest_and_telemetry_only`, and `raw_session_published` is `false`. This public report is the only narrative artifact for the release. The vault is intentionally excluded from the public repository and from public model hubs.

## 2. Ring-Fabric Upgrade and Empirical A/B Parity

### 2.1 Fabric topology, physical links, and platform hardening

The Stage E mesh descriptor is `config/p150_x3_mesh_graph_descriptor.textproto`. It declares `device_topology { dims: [ 1, 3 ] dim_types: [ LINE, RING ] }` and `Topology::Ring` with `FabricConfig::FABRIC_1D_RING`. The baseline descriptor `config/p150_x3_mesh_graph_descriptor_linear.textproto` declares `dims: [ 1, 3 ]` with the default linear dimension type and a 2-hop path. The ring descriptor closes the third edge between the two leaf devices, producing a symmetric `K_3` triangle with three nodes, three edges, and degree two at every node.

The physical fabric uses `6` `800G` QSFP-DD cables. The receipt records `24/24` `400G` Ethernet endpoints `PORT_UP`, `4.8 Tbps` aggregate fabric capacity, and `1.6 Tbps` per edge. The three edges are `01:00.0 <-> 41:00.0`, `01:00.0 <-> 42:00.0`, and `41:00.0 <-> 42:00.0`, each carrying `4 x 400G`. The aggregate is `3 x 1.6 Tbps = 4.8 Tbps` and the triangle is symmetric under all three node permutations.

The CCL link resolution is explicit: `p150_ccl_num_links = 4`. The `ttnn::all_reduce` and `ttnn::broadcast` collectives pass `num_links = std::nullopt` and resolve directly against the mesh graph descriptor `channels { count: 4 policy: RELAXED }`. That binding yields `4 x 400G = 1.6 Tbps` per edge. The per-card Ethernet degree is `[2, 2, 2]`, so each card participates in exactly two ring edges and the ring is a symmetric `K_3` triangle.

Platform hardening records `8/8` native `16.0 GT/s` PCIe Gen 4.0 cards, `0` Gen 3 clamps, `pcie_aspm_off_cmdline: true`, ASPM disabled on `40:03.1` and `42:00.0`, `pcie_aer_uncor_total: 0`, `pcie_aer_uncor_delta: 0`, and `edac_ue_total: 0`. The P150A L1 partition keeps `12` hot L1 shards per card, `113.38 MiB` per card, and `340.14 MiB` aggregate L1, with a `19,392 B` bank-0 L1 margin. The receipt records `32` decode traces captured using `9.68164 MiB` of a `1,536 MiB` trace region. Cloud leftovers are zero: `0` GCE VMs, `0` Cloud Run jobs, `0` TPU nodes, and `0` queued TPU resources.

### 2.2 A/B per-batch latency and bit-level parity

The Stage E A/B test compared the linear baseline against the ring configuration across six batch sizes. All per-layer latencies are milliseconds per layer. The `ring_min` column is the minimum observed ring latency, and `selftest` is the ring self-test value where recorded.

| `M` | Linear median (`ms/L`) | Ring median (`ms/L`) | Ring minimum (`ms/L`) | Ring self-test (`ms/L`) | `min_cos` vs `FP64` | Row-0 bit-exact |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1` | `0.5404` | `0.5485` | `0.5460` | `0.520` | `0.99997350` | `true` |
| `6` | `1.8212` | `1.8754` | `1.8442` | `1.763` | `0.99997337` | `true` |
| `8` | `2.3614` | `2.3741` | `2.3627` | `2.290` | `0.99997350` | `true` |
| `64` | `12.2823` | `12.6431` | `12.5849` | not recorded | `0.99997350` | `true` |
| `256` | `14.9278` | `15.9816` | `15.8754` | `14.918` | `0.99997193` | `true` |
| `2048` | `33.0425` | `33.5790` | `33.3056` | not recorded | `0.99997181` | `true` |

The ring-to-linear numerical parity is bit-exact across `12,200,960` compared BF16 elements: `0` BF16 bit differences, `bit_exact: true`, `min_cos_ring_vs_linear = 1.000000000000`, `max_abs_ring_vs_linear = 0.0`, `row0_bit_exact_m1_all_batches: true`, and `nonfinite: 0`. The topology change therefore preserves the exact Stage D+ numerical result while adding the third edge for all-reduce and collective traffic.

The `M = 2048` end-to-end record is `p150d = 642.3 ms` for the 40-layer device path, which is `16.058 ms/L` in the receipt and `642.3 / 40 = 16.0575 ms/L`. The P150A wait is `p150w = 0.0 ms`, so the P150A work is `100%` overlapped behind the MI50 TP3 path. The engram wait is also `0.0 ms`. The cold `0%`-cache CED GPU prefill for `M = 2048` is `811.03 tok/s` in `2525.18 ms`.

### 2.3 One-million-token end-to-end closure

The `1M` end-to-end receipt reports `all_gates_passed: true` and total elapsed gate time `167.87 s`. The verified Stage E measurements are:

- `M = 512` deterministic repeatability: `rep_cos = 1.000000000`, `max_abs_diff = 0.000e+00`.
- `M = 512` prefill double-buffered engram parity and wait: `cos = 1.000000000`, `max_abs_diff = 0.000e+00`, wait `0.0013 ms/chunk`.
- `M = 4096` superchunk prefill with P150A `1x3` `x16` relay: wait `0.0027 ms/superchunk`.
- `pos0 = 0` fresh `M = 2048` cold `0%`-cache CED GPU prefill: `811.03 tok/s` (`2525.18 ms` for `2,048` fresh tokens).
- Long-context `60.7K–135K` fresh prefill: `662.9–725.8 tok/s`.
- `1M` chunked prefill for positions `[1,046,528 .. 1,048,543]` (`2,016` tokens): `7704.28 ms`, `int32_overflow_free: true`, `nonfinite_count: 0`.
- `1M` HSI `v_dot2_f32_f16` versus `FP32` top-64 overlap across `8,192` blocks: `100.000%` against the `>= 99.8%` gate, with `3/3` planted needles recovered at positions `128`, `524,288`, and `900,000`.
- `IkSubAabb128` plus TP3 `T_comp/3` exact set equality: `128K` `PASS`, `1M` `PASS`, with skip percentages `L2: 0.00%`, `L8: 0.00%`, `L14: 0.00%`, `L20: 0.00%`.
- `1M` tiered `CSA2` `v_dot2_f32_f16` versus `FP32` output parity: `cos = 1.00000000`, `max_abs_diff = 0.000e+00`.
- `32`-burst decode across `1,048,544 -> 1,048,575`: `32` bursts completed, final verified position `1,048,575`, `142` tokens emitted, mean burst time `122.04 ms/step`, aggregate throughput `36.36 tok/s`. The per-stage breakdown in `ms/burst` is `attn=25.20`, `hsi_gpu=5.52`, `hsi_cpu=0.98`, `moe=25.80`, `p150w=22.47`, `d34w=0.62`, `ddr4w=22.17`, `ar=6.86`, `dsp=7.99`, `smp=0.40`, and `egw=0.00`.
- Native `DeepSeek-ViT` `266`-tensor `32L` plus aligner BF16 forward parity: `gpu_vs_fp32_cos = 0.99962383`, `max_abs_diff = 2.588e-02`, `repeat_cos = 1.00000000`, encode `528.87 ms`.
- `NVMe .kvblk v2` cold hydration: `13` flushed boundary and tail blocks, `1,664` tokens, on-disk footprint `114,560 B/block` (`890 B/tok`), `0 B` disk SWA, hardware `CRC32C` plus `op_digest_hi` verification `PASS` in `5.07 ms`, and `328,205.13 tok/s` read throughput. The `128`-token encoder SWA bounded replay has `swa_replay_tokens = 128`, `enc_cos = 1.00000000`, `max_abs = 0.000e+00`; the `40L` decoder continuation after hydration has `dec_cos = 1.00000000`, `max_abs = 0.000e+00`.
- `1M` VRAM headroom and 64-bit pointer audit: all five MI50 ranks pass. Free HBM2 is `1630.00 MiB` on `tp=0`, `1630.00 MiB` on `tp=1`, `2054.00 MiB` on `tp=2`, `1148.00 MiB` on `dev3`, and `1766.00 MiB` on `dev4`.

### 2.4 Real `129,280`-vocabulary hardware forward-pass logit parity

The Stage E receipt records `verified_real_hardware_forward_pass: true`, `synthetic_foundation_selftest_only: false`, and `stage_e_vs_stage_d_bit_exact: true`. The real logits artifact has `SHA-256` `7219d9d895a008b49c0e5c90b677febc931598fa2b1f39f481478a1682ee06fd`, vocabulary `129,280`, and `8` evaluation prompts. The parity metrics are `mean_discrete_kld_nats = 0.0001480321`, `greedy_top1_agreement = 1.0`, and `mean_logit_cos = 0.9999813142`. The numerical tower residuals are `rn_tower_err = 5.551115123125783e-17`, `wht128_orth_err = 0.0`, and `cholesky_backward_err = 1.654e-20`.

The metrology receipt independently records the same real logits result with corpus `SHA-256` `3cd7313358a146c8bcc4ad432b509485f818aacb3ba9f54afea835b4926e2ac7`, reference label `dsv41_1214_wave11_wht128_hlut4_base`, candidate label `dsv41_1214_wave11_applied_ontology_wd`, `max_discrete_kld_nats = 0.0006765980`, `mean_d_ks = 0.0012361065`, `mean_omega2_cvm = 0.0000007126`, `mean_wasserstein_1 = 0.0004457355`, `top5_overlap = 0.9750000000`, and `thresholds_pass: true`. The two receipts agree on `mean_discrete_kld_nats`, `mean_logit_cos`, and `greedy_top1_agreement`.

### 2.5 `ISO 5725-2:2025` four-silicon inter-laboratory reproducibility

The Stage E receipt adjudicates `n = 4` silicon families with staged minimum cosine values:

| Silicon family | Receipt metric | Value |
| :--- | :--- | ---: |
| AMD EPYC 7542 `FP64`/AVX2 reference | `min_cos` | `1.0` |
| `3x` Tenstorrent Blackhole P150A (`1x3 FABRIC_1D_RING` TP3, HiFi2+FP32acc) | `min_cos` | `0.99997350` |
| Google Cloud TPU Trillium v6e-8 and v6e-1 (Pallas Mosaic BF16) | `min_cos` | `0.9999914095501138` |
| NVIDIA Blackwell RTX PRO 6000 `sm_120` and DGX Spark `sm_121a` (CUDA 13.0, `STACK:0`) | `min_cos` | `0.9999999999999032` |

The inter-laboratory indicators are `mean_min_cos = 0.9999912273875042` (`0.9999912274` rounded to ten decimals), `inter_silicon_sd_sR = 1.2493e-5`, and `max_min_range_ppm = 26.5`. The range is the difference between the AMD reference `1.0` and the P150A ring minimum `0.99997350`, which is `2.65e-5` or `26.5 ppm`. The AMD Instinct MI50 `gfx906` evidence in this workspace covers `188/188` zero-scratch kernels, `0` PCIe RMW atomics, and `0` PCIe AER events; it does not stage an MI50 `min_cos_vs_fp64` value. The four-family adjudication is therefore an inter-laboratory reproducibility indicator, not a complete five-laboratory variance-component analysis.

### 2.6 Turn 1 live `:3081` telemetry

The Stage E receipt records the Turn 1 live `:3081` session `session-00132ee3-7f16-40d2-8759-a0631a8333c9` at `reasoning_effort: "high"`, `applied_ontology_mode: true`, `op_manifest_sha512_prefix: "0efb90882f73f5e0"`, `ca_statutory_headers_default: false`, `turn1_completed: true`, `compactions: 0`, and `ca09_tool_call_private_reads: 0`. The session served `56` streams, `89` tool calls, and `2` ViT image calls. The token accounting is `peak_prompt_tokens = 260,785`, `peak_active_kv_tokens = 262,830`, `cumulative_prompt_tokens = 10,142,472`, `cumulative_reused_tokens = 9,976,240`, `cumulative_output_tokens = 90,049`, and `cumulative_total_tokens = 10,232,521`.

The live decode and prefill telemetry records `peak_dspark_decode_tok_s = 47.53` at stream `#3`, `peak_dspark_decode_at_201k_tok_s = 45.38` at stream `#32`, `peak_dspark_acceptance_pct = 88.2` with `peak_dspark_tau = 5.41` at stream `#29`, and `mean_dspark_acceptance_pct = 67.34`. The prefill records are `pos0_m2048_fresh_prefill_tok_s = 811.03` and `long_context_60k_to_135k_fresh_prefill_tok_s_range = [662.9, 725.8]`. The reuse records are `peak_radix_reuse_tok_s = 3,612,747` and `peak_vram_reuse_tok_s = 765,874,903`. The NVMe `.kvblk` v2 live path hydrated `11,136` tokens in `7.81 ms`, with `nvme_kvblk_v2_live_read_tok_s = 1,425,864.28`.

## 3. Trilingual Kolmogorov–Cramér–Dumitrescu Applied Ontology

The mathematical foundation is trilingual: the Russian probability and algorithmic-information tradition of Kolmogorov and Cramér, the Romanian numerical-matrix tradition of Dumitrescu, Popeea, and Jora, and the English applied-ontology formulation used by the verifiers. The Russian term `Прикладная онтология` translates to Applied Ontology. The Romanian term `Ontologie aplicată` also translates to Applied Ontology.

### 3.1 Kolmogorov: algorithmic information and Radon–Nikodym conditioning

The Kolmogorov branch is grounded in the `1965/1987` paper "Three Approaches to the Quantitative Definition of 'Amount of Information'" and the `1974` Nauka second edition of `Основные понятия теории вероятностей` ("Foundations of the Theory of Probability"). The applied-ontology verifier records `ozhegov_grammatical_entropy_bits_per_char = 1.9000000000`, `literary_genre_entropy_bits_per_char = 1.1500000000`, `pushkin_iambic_residual_entropy_h2_bits_per_char = 0.4000000000`, and `pushkin_preserved_semantic_capacity_h1_bits_per_char = 0.7500000000`. The Pushkin verse residual entropy `h2` is approximately `0.4` bits per character, while the preserved semantic capacity `h1` is `0.75` bits per character. The individual conditional complexity `K_A(y | x)` for Tolstoy is the verifier's per-object conditional length bound rather than a corpus-average entropy. The coarse-keyword false-refusal mass is `0.7500000000`; the applied-ontology sigma-field false-refusal mass is `0.0000000000`.

The `1974` chapter V Radon–Nikodym conditioning construction is verified by `cylinder_consistency_max_err = 0.0000000000`, `radon_nikodym_partition_err = 0.0000000000`, `radon_nikodym_tower_err = 0.0000000000`, `mutated_field_detected: true`, `glivenko_abs_moment_l1 = 0.6651651489`, `glivenko_integrable: true`, `kolmogorov_slln_variance_series = 0.5933112893`, `kolmogorov_maximal_upper_bound = 0.2500000000`, `maximal_inequality_holds: true`, and `foundation_holds: true`. The `S8` `.kvblk` v2 causal-prefix gate uses the same sigma-subalgebra discipline: `prefix_bytes = 256`, `prefix_memcmp_bytes = 0`, `rn_tower_err = 8.882e-16`, and `rn_partition_err = 5.551e-17`. The `S9` individual-object gate uses the LZ77 conditional length bound: `lz_ref_bytes = 76`, `lz_dev_bytes = 76`, and `lz_delta = 16` on the 128-vocabulary audit.

### 3.2 Cramér: operational definitions and distribution metrology

The Cramér branch uses the `1946` English *Mathematical Methods of Statistics* and the `1975` Russian Mir edition `Математические методы статистики` ("Mathematical Methods of Statistics"), edited by A. N. Kolmogorov and A. V. Prokhorov. The five-operation boundary typing partitions `87` operational definitions as `OP-1..OP-5` with chapter counts `6 + 17 + 21 + 16 + 27 = 87`. The audit split is `49` dropped-no-header plus `32` truncated-360B plus `6` snippet-survived, which also equals `87`.

The distribution metrology uses `sample_m = 64`, `sample_n = 64`, `mean_a = 0.6651651489`, `mc_se_a = 0.0497383790`, `cvar_096_a = 1.7378942678`, `d_ks = 0.0156250000`, `lambda_ks = 0.0883883476`, `kolmogorov_survival_p = 1.0000000000`, `omega2_cvm = 0.0039062500`, `wasserstein_1 = 0.0002159776`, `discrete_kld_nats = 0.0017408285`, and `triad_concordance_holds: true`. The applied-ontology overlay pins `OP-1..OP-5` into the `.kvblk` v2 digest with `op_digest_lo_pinned = 0e5d228a81d3335e` and `op_digest_hi_pinned = 0efb90882f73f5e0`. The overlay has `4/4` applied layers, `675,840` parameters, and `8,192 B` data-start alignment; the base shards remain `100%` untouched under Xet content-addressed deduplication.

### 3.3 Dumitrescu, Popeea, and Jora: numerical matrix methods

The Dumitrescu branch uses the `1998` Bucharest Partea I volume `Metode de calcul numeric matriceal` ("Numerical Matrix Methods. Fundamental Algorithms. Part I") by B. Dumitrescu, C. Popeea, and B. Jora.

**Cap. 2 Alg. 2.17 `CHOL` and `P2.38` radical-free `LDL^T`.** The metrology receipt records `spd_cholesky_valid: true`, `cholesky_growth_factor = 1.0000000000`, and `cholesky_backward_rel_err = 0.0000000000`. The raw Gramian condition estimate is `349629018647353.3750000000`; the damped Hessian condition estimate is `164214.6647721445`. The `P2.38` radical-free `LDL^T` test reports `p2_38_radical_free_ldlt_pd: true` and `p2_38_radical_free_ldlt_backward_rel_err = 0.0000000000`. The `S5` gate confirms `inertia = (16, 0, 0)`, `min_diag_d = 2.559e+00`, `det_d = 6.581e+08`, `symmetry_rel_err = 0.000e+00`, and `backward_rel_err = 1.021e-16`.

**Cap. 5 Thm. 5.3 CS decomposition.** The Stage D receipt records `cs_max_principal_cosine_c1 = 0.7286219823`, `singular_gap_1 = 0.1875451966`, and `singular_vector_cond_kappa_u1 = 5.3320480501`. The principal canonical cosine `c1` is strictly below one, so the formal-logic subspace and the false-refusal contrast subspace are not identical.

**Thm. 5.7 and Eq. 5.67 two-SVD subspace intersection.** The protected projection is `T_safe = Im(Y_false-ref) cap Im(U_logic)^perp`, computed with the two-SVD intersection of Eq. 5.67. The unprotected rank-1 subtraction `W' = W (I - r r^T)` produces `unprotected_rank1_projection_logic_rel_err = 0.2575564165`, while the Stage D protected projection produces `stage_d_nullspace_orthogonality_err = 0.0000000000` and `stage_d_protected_logic_rel_err = 0.0000000000`. The `Mirsky` and `Wielandt-Hoffmann` checks are `mirsky_thm_5_12_holds: true` and `wielandt_hoffmann_thm_5_13_holds: true`.

**Eq. 5.111–5.118 `gap_I` conditioning.** The projection receipt records four applied layers with ranks `rank_u = 32`, `rank_y = 6`, and `rank_safe = 1`:

| Layer | `max_cs_cosine` | `gap_i` | `qu_tsafe_orth_err` | `logic_preserve_err` | `safe_null_err` | `p238_ldlt_back_err` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `36` | `0.456922` | `2.7607e-03` | `8.6479e-18` | `1.5287e-18` | `0.0000e+00` | `1.7845e-18` |
| `37` | `0.443277` | `5.1021e-03` | `7.8930e-18` | `1.3953e-18` | `2.1898e-16` | `1.0440e-18` |
| `38` | `0.430590` | `4.1741e-03` | `6.7605e-18` | `1.1951e-18` | `2.1944e-16` | `1.0370e-18` |
| `39` | `0.691046` | `1.0090e-02` | `7.9027e-18` | `1.3970e-18` | `2.1740e-16` | `2.4312e-18` |

The aggregate values are `max_qu_tsafe_orth_err = 8.647884e-18`, `max_qu_tsafe_orth_err_fp32 = 3.359125e-09`, `max_logic_preserve_err = 1.528744e-18`, `max_safe_null_err = 2.194426e-16`, and `max_p238_ldlt_back_err = 2.431214e-18`. A layer is fail-closed skipped when `gap_i` is below the configured threshold or when the maximum CS cosine exceeds the configured cosine gate. All four applied layers pass both conditions.

**Def. 5.6, Thms. 5.12–5.15, and Alg. 5.6 `Rang_DVS`.** The numerical-rank metrology records `wht128_problem_cond_kappa = 1.0000000000`, `singular_value_cond_kappa = 1.0000000000`, `wht128_isometry_rel_err = 0.0000000000`, `rope_1m_recurrence_max_err = 0.0000000000`, `rope_1m_cosine_similarity = 1.0000000000`, `numerical_rank_eps = 12`, `rank_tolerance_eps = 0.0010000000`, `perturbation_spectral_norm = 0.0024776843`, `perturbation_frobenius_norm = 0.0034599133`, `max_singular_value_shift = 0.0009241017`, `sum_sq_singular_value_shift = 0.0000011615`, `eckart_young_rank_k_frob_err = 0.0000182172`, and `eckart_young_theoretical_tail = 0.0000182172`. The inequalities `mirsky_bound_holds`, `wielandt_hoffmann_holds`, and `eckart_young_holds` are all `true`. The `S7` gate confirms `rank_a = 16`, `rank_ae = 16`, `max_sigma_shift = 2.500e-04`, `spectral_norm_e = 2.057e-03`, `sum_sq_sigma_shift = 5.654e-07`, and `frobenius_norm_e_sq = 7.979e-06`.

**MGS `P_perp` null-bias verification.** The orthogonal projector onto the complement of the formal-logic subspace is `P_perp = I - Q_U Q_U^T`, and the two-SVD residual is `Y_perp = (I - Q_U Q_U^T) Q_Y`. The implementation applies double Kahan modified Gram-Schmidt re-orthogonalization to `Q_U`, `Q_Y`, and `T_safe`, then performs a second pass of `T_safe` against `Q_U` before measuring `||Q_U^T T_safe||_F`. The null-bias residuals are `max_qu_tsafe_orth_err = 8.647884e-18` in `FP64`, `3.359125e-09` in `FP32`, `max_safe_null_err = 2.194426e-16`, and `max_logic_preserve_err = 1.528744e-18`. The Stage D protected nullspace orthogonality error is `0.0000000000`. These residuals are the measured MGS `P_perp` null-bias closure for the four applied layers.

## 4. Sub-ISA Silent Data Corruption Gates, Negative Canaries, and Edition A Verifiers

### 4.1 `9/9` Sub-ISA Silent Data Corruption Gates `S1..S9`

The Stage E receipt records `sub_isa_gates_passed: 9/9` and `status: PASS` in `iso-audit-pack/receipts/sub_isa_invariant_receipt.json`.

| Gate | Invariant | Verified Stage E measurements |
| :--- | :--- | :--- |
| `S1` | Multiplication-free Rademacher bilinear witness, integer add and shift only, `__int128` accumulation | `max_abs_residual_i64 = 0`, `range_ok: true` |
| `S2` | Exact integer `WHT128` involution and Kahan `FP64` Parseval conservation | `int_involution_max_err = 0`, `fp64_parseval_rel_err = 1.763e-16`, `device_involution_rel_err = 3.234e-08` |
| `S3` | `T_safe` idempotence, nullspace orthogonality, `Q_logic^T Q_logic - I`, device-projected activation comparison | `layers_checked = 4`, `max_idempotence_rel_err = 8.376e-12`, `max_nullspace_orth_err = 1.348e-09`, `max_q_orth_fro_err = 1.815e-08` |
| `S4` | `1M`-RoPE circle `c^2 + s^2 = 1`, determinant, chunked recurrence, probe norm preservation | `max_circle_err = 1.621e-14`, `max_det_err = 1.621e-14`, `max_recurrence_err = 9.881e-15`, `max_norm_err = 1.599e-14` |
| `S5` | Radical-free `LDL^T` inertia `(16, 0, 0)`, positive diagonals, positive determinant, symmetry, backward residual | `inertia_pos = 16`, `inertia_neg = 0`, `inertia_zero = 0`, `min_diag_d = 2.559e+00`, `det_d = 6.581e+08`, `symmetry_rel_err = 0.000e+00`, `backward_rel_err = 1.021e-16` |
| `S6` | Intrinsic `kappa_2(A)` separated from backward residual `eta`; ill-conditioned regimes classified separately | `kappa_2 = 8.500e+00`, `backward_eta = 0.000e+00`, `gamma_n = 1.776e-15`, `ill_conditioned: false` |
| `S7` | Mirsky, Wielandt-Hoffmann, Eckart-Young rank tail, numerical rank stability | `max_sigma_shift = 2.500e-04`, `spectral_norm_e = 2.057e-03`, `sum_sq_sigma_shift = 5.654e-07`, `frobenius_norm_e_sq = 7.979e-06`, `rank_a = 16`, `rank_ae = 16` |
| `S8` | `.kvblk` v2 causal-prefix invariance, Radon-Nikodym tower and cylinder consistency, `CRC32C` and FNV-1a64 | `prefix_bytes = 256`, `prefix_memcmp_bytes = 0`, `rn_tower_err = 8.882e-16`, `rn_partition_err = 5.551e-17` |
| `S9` | Individual-object LZ77 conditional length bound, NaN/Inf/-0.0/exponent anomaly scan, SwiGLU10 clamp | `vocab_checked = 128`, `nan_count = 0`, `inf_count = 0`, `neg_zero_mismatch_count = 0`, `exponent_hamming_gt1_count = 0`, `lz_ref_bytes = 76`, `lz_dev_bytes = 76`, `lz_delta = 16` |

### 4.2 `9/9` negative fault-injection canaries `N1..N9`

The startup harness runs the negative controls in isolated scratch buffers before the service binds. The Stage E receipt records `startup_fault_injection_9of9: PASS`, `canaries_caught: 9`, and `canaries_total: 9`. Each canary is caught:

- `N1` `IMUL -> SUB` arithmetic mutation: `canary1_imul_to_sub_caught: true`.
- `N2` `WHT128` lane flip: `canary2_wht128_ulp_flip_caught: true`.
- `N3` non-idempotent `T_safe` and corrupted device projection: `canary3_tsafe_non_idempotent_caught: true`.
- `N4` RoPE `c_k` scale `1 + 2^-20` and `s_k` sign flip: `canary4_rope_circle_caught: true`.
- `N5` negative `d_k` inertia flip: `canary5_ldlt_inertia_caught: true`.
- `N6` `1e-8` backward residual fault on a well-conditioned `16x16` solve: `canary6_conditioning_stability_caught: true`.
- `N7` `+2 ||E||_2` Mirsky or rank breach: `canary7_mirsky_rank_caught: true`.
- `N8` causal-prefix token tamper and `op_digest_hi` tamper: `canary8_kv_prefix_tower_caught: true`.
- `N9` NaN, `-0.0f`, exponent-bit flip, and LZ inflation: `canary9_individual_complexity_caught: true`.

Any trap prints `SUB_ISA_INVARIANT_TRAP` and exits `70`. The `S9` real-logits run checked `129,280` vocabulary entries with `nan = 0`, `inf = 0`, and `negzero = 0`; the `S9` gate residual fields remain `0` for NaN, Inf, negative-zero mismatch, and exponent-hamming greater than one.

### 4.3 Dual-ISA `0`-`MUL` disassembly proof

The functions `rademacher_sum_add_only_i64`, `dot_shift_add_only_i64`, and `preaccumulate_wr_add_only_i64` were compiled with `g++` `11.4.0` for `x86_64` and with `aarch64-linux-gnu-g++` at `-O3`. `objdump -d` reported `0` `imul`, `mul`, `madd`, `mla`, `fma`, or `fmul` instructions in all three witness functions on both ISAs. The `__int128` accumulation prevents the signed 64-bit overflow identified in the earlier baseline. The receipt records `dual_isa_zero_mul_verified: true`.

### 4.4 `188/188` zero-scratch `gfx906` kernels

The Stage E gfx906 audit log records `150` kernels in `mi50/dsv41_mi50_kernels.hip`, `19` in `mi50/dsv41_hlut4_kernels.hip`, and `19` in `mi50/dsv41_wave9_3_prefill_kernels.hip`, for `188` total. The audit reports `nonzero_scratch = 0`, `scratch_insn = 0`, and `pcie_rmw_atomics = 0`. The Stage E receipt records `gfx906_zero_scratch_kernels: 188/188`, `gfx906_nonzero_scratch: 0`, and `gfx906_pcie_rmw_atomics: 0`.

### 4.5 Reconciled Edition A `V1..V3` Epistemic Isomorphism verifiers

The Edition A verifiers apply the same sigma-algebra separation to clinical second-opinion falsification: a narrative heuristic conditions on a sigma-algebra that includes linear subcutaneous clearance, a sorting gate, or a binary "methotrexate stopped" label, while orthogonal assays condition on crystal geometry, exponential intravenous pharmacokinetics, erythrocyte methotrexate-polyglutamate decay, and statutory label scope. The Stage E receipt records `edition_a_verifiers_passed: 3/3`.

**`V1` TNFR2 van der Waals clash-volume audit.** The verifier performs deterministic Kabsch C-alpha alignment of public RCSB `PDB 3WD5`, `PDB 5YOY`, and `PDB 3ALQ`, then a `0.25 A` three-dimensional voxel-union clash calculation with Bondi radii `C=1.70`, `N=1.55`, `O=1.52`, `S=1.80`, and `H=1.20 A`. The shrink penetration is `0.4 A`. The full-vdW volumes are `2231.66 A^3` for `3WD5` variable domains versus `3ALQ` TNFR2 chain R and `72 A^3` for `5YOY` Fv E/H versus the same receptor. The `0.4 A` penetration volumes are `1353.33 A^3` and `40.6406 A^3`. The full ratio is `30.9952` and the shrink ratio is `33.2999`. The Kabsch alignment RMS is `0.726007 A` for `3ALQ` to `3WD5` and `0.837224 A` for `3ALQ` to `5YOY`. The staged Ono 2018 reference is `2,090 A^3` versus `30 A^3`. The embedded self-test records `kabsch_rms = 3.29781e-14`, `voxel_analytic_rel_err = 0.0233011`, `hu2013_q82d_disambiguated: true`, and zero shared representative non-germline `9`-mer, `10`-mer, and `15`-mer windows. The unparameterized `332.2 / 2,631.2 A^3` values are not admitted without matching radii, grid, and chain-pair specifications.

**`V2` one-compartment, four-half-life exponential intravenous pharmacokinetics.** The verifier uses the `FDA BLA 125433` Section 12.3 RA mean terminal half-life of `14 +/- 4 days`, a fixed volume of distribution, and the closed-form steady-state trough `C_trough(tau) = (D / V_d) * exp(-k * tau) / (1 - exp(-k * tau))` with `k = m_CL * ln(2) / 14 days`. The FDA BLA 125433 statutory hazard text is treated strictly as causal regulatory data under `21 CFR § 201.57(c)(1)`; the verifier anchors on the labeled half-life and does not paraphrase or replace the statutory text. The baseline calibration is `D / V_d = 22.5 mcg/mL`. The four clearance regimes are:

| Regime | `m_CL` | `Q8W (56 d)` | `Q6W (42 d)` |
| :--- | ---: | ---: | ---: |
| `1` baseline | `1.00` | `1.500` | `3.21429` |
| `2` FDA shift | `1 / 0.91` | `1.12231` | `2.54909` |
| `3` conservative | `1.25` | `0.725806` | `1.8066` |
| `4` break-even | `4 / 3` | `0.572265` | `1.500` |

The exact identities `Q8W_baseline_1_500: true` and `ratio_15_over_7: true` hold. The negative control conflates Regime 2 `Q8W = 1.12231` with Regime 3 `Q6W = 1.8066` under one fixed-clearance half-life: `1.8066 / 1.12231 = 1.61052`, which implies a half-life of `30.3777 days`, outside `14 +/- 4 days`, and is rejected. The verifier therefore enforces `OP-1` and `OP-2` conditioning-field discipline without asserting that the two regimes share one clearance.

**`V3` 3.1-week erythrocyte methotrexate-polyglutamate washout.** The verifier uses the public PMC8450605 median elimination half-life of `3.1 weeks` and range `[0.24, 8.6] weeks`. Schedule A, direct full stop, gives `C(t) / C0 = 2^(-t / 3.1)`: `50%` at Week `3.1`, `40.886%` at Week `4`, `16.7166%` at Week `8`, `6.83475%` at Week `12`, and `2.79445%` at Week `16`, strictly monotone decreasing. Schedule B, a two-phase `50%` step-down bridge, gives bridge Week 8 `58.3583%`, post-exit Week 8 `8.35831%`, and post-exit Week 16 `1.39723%`. The negative control treats the Schedule B trajectory as one single-phase direct-stop path: the first-interval half-life is `2.85367 weeks`, the post-exit segment half-life is `3.10309 weeks`, and the log-linear regression half-life is `2.97316 weeks`. The single-phase fit is rejected because the first interval and regression fall outside the `3.1 +/- 0.1 week` gate. The schedule regime must therefore be declared in the conditioning field.

## 5. `8 MiB` `RLIMIT_STACK` Flat-`O(N)` `SIG_HEX` Sanitizer and Release-Gate Hardening

The Stage E hardening covers `tools/iso_release_gate.cpp`, `tools/ernie55_sanitize_session.cpp`, and `tools/ernie55_sanitize_verifier.cpp`. A `29,792 B` `SLH-DSA-SHA2-256s` signature serializes to `59,584` hexadecimal characters, which exceeds the `4,096`-character threshold at which recursive GNU libstdc++ `std::regex` can exhaust a stock `8 MiB` thread stack. The hardened tools therefore:

- Detect `.slhdsa` content longer than `4,096` bytes and validate `SIG_HEX ` lines with a flat `O(N)` ASCII hexadecimal scan. A pure-hex signature line is replaced by the fixed token `SIG_HEX <verified_pure_hex_fips205>` before any regex pass.
- Chunk regex scans at `2,048` bytes with a `128`-byte overlap, or at newline boundaries for long strings, so no single regex evaluation spans an unbounded line.
- In the session sanitizer, split strings longer than `4,096` bytes at newline boundaries and use a flat `O(N)` mostly-hex guard for `SIG_HEX` chunks before applying regex replacement.
- Preserve the full `16/16` fail-closed post-sanitization audit and the full `10/10` release-gate layer set.

The release gate now also accepts a direct `iso-audit-pack` root invocation. Required repository-level artifacts are resolved against the repository root, while JSON duplicate-key checks, the four-page PDF check, and pack-relative artifacts are resolved against the pack root. This keeps the canonical repository-root invocation and the direct pack invocation consistent.

**Dual-build `8 MiB` stack verification.** The release gate and the session sanitizer were built twice with the hardened flags: `-std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter` with `-fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 -pthread`, and `-std=c++17 -O1 -Wall -Wextra -Werror -Wno-unused-parameter` with `-fsanitize=address,undefined` and the same linker hardening. Both builds were executed under `ulimit -s 8192`:

- Release gate `-O3`: `10/10 PASS`, exit `0`, `10` layers, `44` scanned text files, `28` JSON duplicate-key checks, `1` PNG chunk check, `2` pure-vector SVG checks.
- Release gate `-O1 -fsanitize=address,undefined`: `10/10 PASS`, exit `0`, with no AddressSanitizer or UndefinedBehaviorSanitizer diagnostics.
- Session sanitizer `-O3`: `16/16 PASS`, `1,027` JSONL events, `11,832,482` output bytes, exit `0`.
- Session sanitizer `-O1 -fsanitize=address,undefined`: `16/16 PASS`, `1,027` JSONL events, `11,832,482` output bytes, exit `0`, with no sanitizer diagnostics.
- `bit-exact O3 == ASAN_UBSAN`: release-gate standard output `SHA-256` `0468635d054898e994b84890d2a8332432ad407edd229cebe2877e194197450d` for both builds; sanitized session output `SHA-256` `b3d1747574b6d5df7ac2829e66cf630b95ca0287fd131c69d29e86c871f78bba` for both builds.
- The `ernie55_sanitize_verifier` flat-`O(N)` guard was also compiled and executed under both builds and under `ulimit -s 8192` with no stack overflow or sanitizer finding. Its Layer 10 required-artifact list is specific to the ERNIE release tree and reports the absent ERNIE staging artifacts in this DeepSeek workspace; that is a tree-scope boundary, not a stack or sanitizer failure.

The Stage E receipt records `rlimit_stack_8mib_o3_iso_release_gate: 10/10 PASS`, `rlimit_stack_8mib_asan_ubsan_iso_release_gate: 10/10 PASS`, and `rlimit_stack_8mib_o3_and_asan_sanitizer_bit_exact: true`. The dual-build runs above independently reproduce those values.

## 6. Deterministic ELFs, Minimal-SOUP, Standards, California, and Federal Traceability

### 6.1 Deterministic reproducible ELFs and Minimal-SOUP

The Stage E receipt records `track1_reproducible_pure_cpp17_elfs: 23/23`, `track2_reproducible_offline_elfs: 10/10`, `track3_reproducible_offline_elfs: 11/11`, and `track3_python_files: 0`. Track 1 and Track 3 ship `0` `.py` files, and the release gate Layer 1 enforces zero `.py`, `.env`, `.key`, `.pem`, `config.yaml`, `.hf_tok*`, and `.part*` files in the public pack. The `bin_net/` sidecar is kept separate from the offline release ELF set, and the California and ISO evidence record link-time zero-egress checks with `0` outbound HTTP, TLS, DNS, or shell-spawn libraries and `0` `socket`/`connect` symbols for the offline CLIs. The `iso_technical_evidence_receipt.json` ELF audit records `27` audited binaries, all with `pie_et_dyn: true`, `rwx_pt_load_count: 0`, `nx_stack: true`, `relro_mode: "full"`, `forbidden_libs_count: 0`, `forbidden_symbols_count: 0`, `zero_rwx_and_nx_pass: true`, and `zero_egress_pass: true`.

The Minimal-SOUP ledger is the `4`-item `CycloneDX 1.5` SBOM `iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json`: `SOUP-01` host POSIX and zero-egress base utilities, `SOUP-02` ISO C++17 and OpenMP runtime, `SOUP-03` Linux kernel device interfaces, and `SOUP-04` silicon vendor device runtime. The SBOM records `bomFormat: "CycloneDX"`, `specVersion: "1.5"`, and four `dependencies` entries for the zero-egress daemon.

The Stage E audit rebuilt `bin/iso_release_gate` and `bin/dsv41_wave11_png_chart` from current sources with the hardened flags. Their current `SHA-256` digests are `70fa3650c714af73c82a393d53476e79fb5537adb78bcf0ccedc7678646f3dee` and `2a5f8738a38987abc96d7a3c0683329d224be47c3981d47d11bedd7e7aace5a8`. The `iso_technical_evidence_receipt.json` ELF digest table is the Stage D+ evidence snapshot; the Stage E hardening fields are recorded in the Stage E receipt and in the dual-build verification above.

### 6.2 `22`-standard ISO / IEC / AAMI / FDA / NIST crosswalk

The release binds the `22`-standard crosswalk recorded by `standards_crosswalk_count: 22` in `iso-audit-pack/receipts/california_statutory_conformity_receipt.json`. The Stage E bindings include:

- `ISO 14971:2019` and `AAMI/BSI TIR34971:2023`: hazard-to-control matrix includes `HZ-SUB-ISA-SDC`, `S1..S9`, `9/9` startup negative controls, and fail-closed `SUB_ISA_INVARIANT_TRAP`.
- `IEC 62304` Clauses `5.1.7`, `5.5`, `6`, and `8`: the `S1..S9` gates are in-house `C++17` controls and do not add SOUP entries; the `4`-item Minimal-SOUP ledger is unchanged.
- `ISO 13485:2016` Clauses `4.1.6`, `4.2.3`, and `7.3.9`: offline installation and operational qualification, DHF binding to the public receipt and sanitized session archive, and controlled change on every gate edit.
- `FDA 21 CFR Part 820 (QMSR)`: installation qualification covers reproducible build hashes, ELF64 zero-egress checks, and signed manifests; operational qualification covers `S1..S9` pass and `9/9` negative controls.
- `ISO/IEC 24029-1:2021`, `ISO/IEC 24029-2:2023`, `ISO 5725-2:2025`, and `ISO/IEC Guide 98-3:2008/Suppl 1:2008`: operator stability, inter-architecture repeatability, and Monte Carlo uncertainty. The Stage E `n = 4` four-silicon adjudication extends the Stage D+ three-silicon record.
- `ISO/IEC 42001:2023` Annex `A.6.2.8`: event logging of every `SUB_ISA_INVARIANT_TRAP`.
- `ISO/IEC 23894:2023`: risk treatment and inter-architecture reproducibility across Tracks 1-3.
- `ISO/IEC 27001:2022` Annex `A.5.12`: trade-secret vaulting of raw session logs.
- `ISO/IEC 5259-2/-3/-4:2024`, `ISO/IEC 25059:2023`, `ISO/IEC TS 4213:2022`, `IEC 81001-5-1:2021`, `IEC 82304-1:2016`, `IEC 62366-1:2015+A1:2020`, `ISO 20417:2021`, `ISO/IEC 5338:2023`, `ISO/IEC 27701`, `NIST AI 100-1`, `NIST AI 600-1`, `NIST SP 800-218A`, and `NIST FIPS 205`: data quality, AI quality, health-software lifecycle, usability, privacy, AI risk, secure development, and stateless post-quantum signatures.

The Stage E receipt also records the frontend hardening defaults: `fe_ca_statutory_headers_default: false`, `fe_loopback_bind_default: "127.0.0.1"`, `fe_http_413_chat_mib: 8`, `fe_http_413_ingest_mib: 512`, and `fe_shutdown_drain_timeout_sec: 15`.

### 6.3 California `17/17`, `CA-09`, and `CA-17`

The California receipt records `gates_passed: 17`, `gates_total: 17`, `overall_pass: true`, `ab2013_section_3111_items_verified: 12`, `standards_crosswalk_count: 22`, `continuous_change_control_gates: ["CC-1", "CC-2", "CC-3"]`, and `dhf_zip_status: "verified"`. The `CA-09-ZERO-PII-CANON` gate covers the zero-PII public boundary and the trade-secret vaulting policy. The `CA-17-CONTINUOUS-DHF` gate covers `EO N-16-26`, Federal `EO 14363` Genesis Mission, `ISO 13485 7.3.9`, `ISO/IEC 42001 A.6.2.8`, the continuous DHF gates `CC-1..CC-3`, and the sanitized session ZIP.

The `SB 942` offline verifier was run against `iso-audit-pack/artifacts/plate_iso_01_zero_egress_boundary.svg`. It reported `sb942_detected: true`, `tamper_free: true`, `provider: "bespoke ontology"`, `system: "bespoke-ontology-dsv41-wave11-plate"`, `version: "v1.2.0-wave11-applied-ontology"`, `unique_id: "bo-sb942-b86e4de72d645a7dd60bbe19d1b4f97f"`, and `ai_generated: true`. The verifier is free, offline, local, and telemetry-free.

### 6.4 `EO N-16-26` and Federal `EO 14363`

California `Executive Order N-16-26` is bound through three controls: emergency shutoff and containment via the `127.0.0.1` link-time zero-egress `Full RELRO` ELF64 binaries, the opt-in `bespoke-zero-egress.service` cgroup fence, fail-closed `C++17` control-token and schema gates, and the `POST /v1/shutdown` plus `SIGTERM` halt path; recursive self-improvement limits and disclosures via `O_RDONLY` immutable weights with zero runtime self-modification and uncompacted `compactions == 0` JSONL audit receipts; and post-quantum encryption via `OpenSSH 10.0+` `99-pq-only.conf` plus stateless `NIST FIPS 205` `SLH-DSA-SHA2-256s`.

The corrected Federal `EO 14363` crosswalk binds `FR Doc. 2025-21665` as follows: `Sec. 3(b)` supply-chain security; `Sec. 3(d)(i)` initial data and model assets with provenance tracking; `Sec. 4(a)(ii)` biotechnology and Edition A translational immunology; `Sec. 4(a)(v)` quantum information science and post-quantum cryptography; `Sec. 4(a)(vi)` semiconductors and microelectronics across Tracks 1-3; and `Sec. 5(c)` external partner security and IP governance.

### 6.5 `NIST FIPS 205` signing order and publication hygiene

The `make iso-evidence` signing order builds `SHA512SUMS.txt`, signs it last with a `29,792 B` `SLH-DSA-SHA2-256s` signature, copies the signature, and counts unsigned files. The release gate requires `UNSIGNED_COUNT == 0`. The technical evidence receipt records `slhdsa_algorithm: "SLH-DSA-SHA2-256s"`, `slhdsa_standard: "NIST FIPS 205 (2024-08-13)"`, `slhdsa_sig_bytes: 29792`, `slhdsa_acvp_kat_tcids: [81, 195]`, and `slhdsa_merkle_root: "7910930707fa52a86b0e56f8441f513d355eddbdf07b68dd243ba699bb2ba0de"`.

Publication hygiene for this report is fail-closed. The Markdown file contains zero exclamation marks, zero standalone horizontal-rule dividers, zero local filesystem mount paths, zero hostnames or usernames, and no prohibited terminology or cost figures. The terms `bespoke ontology` and `the kitchen` appear in lowercase. The public report contains no raw session payload and no private-vault path.

### 6.6 Receipt-parsed telemetry PNG verification

The Stage E telemetry PNG is `iso-audit-pack/artifacts/wave11_1214_telemetry_800x480.png`, copied to `dsv41_1214_wave11_telemetry.png`. Both files are byte-identical under `cmp -s`, `1,152,633 B`, `SHA-256` `c0cd961f273ae697f21e7ddc8d625df99e42e923cbbccfb145a076875d84a23d`, and `SHA-512` `bede865ebd6854ff5296277823c1da1287a3de64e5a4098ba9358683c4a4ca84b6ecce6a2e0490fb048ab5f365b4b8506223c4356f8247a7ab5ccd670e0b0b15`. The PNG is `800 x 480` RGB and contains only `IHDR`, `IDAT`, and `IEND` chunks, with zero ancillary, text, or timestamp chunks.

The chart was built from `tools/dsv41_wave11_png_chart.cpp` with the hardened `Makefile` `ISO_CXXFLAGS` plus `-lz` and was run with `--from-receipts --fe-log`, recorded as `from_receipts_and_fe_log: true`. It parses `wave11_rarebal_sqnr_receipt.json`, `wave11_kld_fidelity_receipt.json`, `wht128_vs_mxfp4_w4a8_quality_receipt.json`, `WAVE11_1M_E2E_RECEIPT.md`, and `stage_e_v130_tp3_ring_224g_receipt.json`. The banner and KPI text display `1X3 FABRIC_1D_RING 4.8 TBPS K3`, `ISO 5725-2 N=4`, and `8M STACK ASAN/UBSAN`. The numeric panels display `+2.88 DB / 2.09X` lower `129K` KLD, `LIVE: 47.5 DEC / 811 PF | 1M: 36.4 TOK/S`, `VIT 266T: 0.999624`, `M512 REP: 1.000000`, `P150A HIFI2: 0.9999735`, `SQNR: 15.90 DB`, `RELRO`, `188/188 SCRATCH=0`, and `FIPS205-29792B`.

The `dsv41_wave11_png_chart` dual-build parity is recorded with `emitter_dual_build_sha512 = c2327406a85943461cb7ba8143cf90d834cdfc080e212300b2e9b5404c50d347c2562fe9547e7041423838cd77d4ab88a16104bab245d9a8088157841b25eb9b` and `emitter_dual_build_parity: true`. The current `bin/dsv41_wave11_png_chart` `SHA-512` matches that digest exactly.

Direct visual inspection with the image reading tool confirmed pixel legibility, zero text clipping, zero text overlap, and exact numerical agreement with the receipts, including the `LIVE: 47.5 DEC / 811 PF | 1M: 36.4 TOK/S` rendering. The banner line sits above the 3-tier panel, and the Stage E KPI line and bottom hardening line sit inside the metrology panel with clear margins.

## 7. Public References

- A. N. Kolmogorov, "Three Approaches to the Quantitative Definition of 'Amount of Information'," 1965; reprinted in *Information Theory and the Theory of Algorithms*, Moscow: Nauka, 1987.
- A. N. Kolmogorov, *Основные понятия теории вероятностей* ("Foundations of the Theory of Probability"), 2nd Russian ed., Moscow: Nauka, 1974, 120 pp.
- H. Cramér, *Mathematical Methods of Statistics*, 1946; Russian ed. `Математические методы статистики` ("Mathematical Methods of Statistics"), edited by A. N. Kolmogorov and A. V. Prokhorov, Moscow: Mir, 1975.
- B. Dumitrescu, C. Popeea, and B. Jora, *Metode de calcul numeric matriceal* ("Numerical Matrix Methods. Fundamental Algorithms. Part I"), Bucharest: ALL Educational, 1998.
- P. H. Hochschild et al., "Cores that don't count," HotOS 2021, DOI `10.1145/3458336.3465297`.
- H. D. Dixit et al., "Silent Data Corruptions at Scale," `arXiv:2102.11245`; "Detecting silent data corruptions in the wild," `arXiv:2203.08989`.
- C. Domas, `xoreaxeaxeax/brainfuck-inside` public repository.
- 2026 GPU silent-corruption studies: `arXiv:2605.04213`, `arXiv:2604.10390`, `arXiv:2609.19743`, `arXiv:2610.18557`.
- FDA BLA 125433 labeling, effective 2025-09-09, with statutory hazard text treated as causal regulatory data under `21 CFR § 201.57(c)(1)`.
- RCSB PDB entries `3WD5`, `5YOY`, and `3ALQ`.
- PubMed/PMC `8450605` for erythrocyte methotrexate-polyglutamate washout.
- Public receipts: `iso-audit-pack/receipts/stage_e_v130_tp3_ring_224g_receipt.json`, `iso-audit-pack/receipts/sub_isa_invariant_receipt.json`, `iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json`, `iso-audit-pack/receipts/applied_ontology_stage_d_receipt.json`, `iso-audit-pack/receipts/applied_ontology_projection_receipt.json`, `iso-audit-pack/receipts/california_statutory_conformity_receipt.json`, `iso-audit-pack/receipts/iso_technical_evidence_receipt.json`, `iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json`, and the three Edition A receipts under `iso-audit-pack/receipts/`.

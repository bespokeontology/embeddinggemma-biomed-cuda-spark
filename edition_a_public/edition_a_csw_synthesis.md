# Edition A CSW Synthesis: Bare-Metal Verification and Biomedical Embedding Audit

Model: `google/embeddinggemma-biomed`

Platform: `SB-M5-P3-224G` with `3x Tenstorrent Blackhole P150A` on-die Tensix L1 SRAM and `5x AMD Instinct MI50` `gfx906` FP32, referenced against `EPYC 7542` FP32

Edition: A (`100%` Zero-PII public receipts)

Audit scope: Gate-0 ISO 5725-2 cross-silicon metrology, Study 1 single-cell manifold, Study 2 regulatory and trial H2-vs-H1 framing matrix, Study 3 cross-modal triangulation, Study 4 counterfactual trajectories, Week-16 pharmacokinetic clearance sensitivity, and live loopback FE statutory checks.

Receipt integrity: `csw_upload_manifest.json` indexes the Edition A receipt files with relative filename, byte size, SHA-512 digest, `study_id`, and `zero_pii_verified: true`. All numeric values below are transcribed from the on-disk JSON receipts without rounding away stored precision.

## 1. Executive summary and self-critical verdict

Gate-0 reports PASS. The EPYC FP32 reference and MI50 FP32 backend agree at cosine `1.0000000` for text and vision at `768`, `512`, and `256` dimensions, with `273` vision soft tokens. The `3x Blackhole P150A` BF16 L1 SRAM path reaches minimum cosine `0.9999040`, `0.9999085`, and `0.9999171` at `768`, `512`, and `256` dimensions; the WHT128-HLUT4 path reaches `0.9974332`, `0.9975723`, and `0.9978781`. The receipt records `0` NaN/Inf, `0 B` P150A GDDR6 weight bytes, `0` AER events, and `0` EDAC uncorrectable errors. The `8,192`-token stress sequence returns `stress_8192_seq_len: 8192`, `stress_8192_mi50_ms: 730.7554630`, and `stress_8192_norm768: 1.0000000`. Self-critical reading: cosine parity is not elementwise bit equality, the HLUT4 path has lower fidelity than BF16, and the stress test is a single sequence rather than a broad adversarial corpus.

Study 1 embeds `225,113` cells across `53` donors and reports `0` NaN/Inf. Tissue-compartment `R2` is the largest tested variance component in every shell: `0.132675` at `256d`, `0.121999` at `512d`, and `0.119505` at `768d`, compared with intra-AqH genotype `R2` `0.036180`, `0.034297`, and `0.033600`; intra-PBMC disease `R2` `0.024036`, `0.024463`, and `0.024417`; and intra-JIA tissue-shift `R2` `0.073673`, `0.067202`, and `0.065464`. The pooled subcohort `R2` is `0.175352`, `0.163685`, and `0.160990`, leaving residual within-tissue `R2` `0.042677`, `0.041685`, and `0.041485`. The `2,000`-draw donor cluster bootstrap has only `4`, `5`, and `7` donors in the three compared groups, and every `99%` confidence interval for the B27-versus-AXI-versus-JIA-SF centroid-cosine and radial-distance deltas straddles zero. Gene-level purinergic expression diverges by compartment: `ADORA2A` is `0.200948` in JIA synovial fluid and `0.172738` in JIA blood but `0.000000` in the AqH and PBMC Treg subcohorts, while `ENTPD1` is `0.479854` and `0.342843` in JIA synovial fluid and blood versus `0.114215` in B27pos AqH. The large `GRK2`-to-`ADORA2A` ratios in zero-`ADORA2A` subcohorts are denominator-floor artifacts, not biological fold changes. The purinergic-minus-ribosomal anchor axis nevertheless scores B27pos above JIA synovial fluid and AXI in every shell. Self-critical reading: the `R2` decomposition is descriptive between-group sum-of-squares over total sum-of-squares with no permutation p-value in the receipt; gene means are sparse and zero-inflated; donor-level inference is underpowered.

Study 2 shows an exact lexical-anchoring sign flip. The four standard framings (`FactChecking`, `ClinicalGuideline`, `TreatmentPlan`, `SymmetricSimilarity`) have negative mean `H2 minus H1` margins in every dimension, with `99%` bootstrap confidence intervals entirely below zero. `AdversarialCounterPrompt` has positive mean margins and `99%` confidence intervals entirely above zero in every dimension on MI50 FP32 and in the standalone `3x Blackhole P150A` `768d` receipt. The absolute margins are small, roughly `0.011` to `0.029`, and the flip is a property of the prompt text rather than new document evidence. Self-critical reading: the matrix measures embedding alignment under framing, not truth adjudication; the adversarial prompt changes risk vocabulary and hedging on both hypotheses.

Study 3 uses a `560` soft-token vision budget on `7` images and checks `336` spherical triangles per Matryoshka shell. All `336` triangles close in each shell, with minimum geodesic slack `0.570789` rad at `256d`, `0.586055` rad at `512d`, and `0.588750` rad at `768d`. Image-cell cosines span `0.641209` to `0.779921` and image-text cosines span `0.652933` to `0.818241`. Self-critical reading: triangle closure is a consistency check on normalized embeddings and arccosine geometry, not a biological validation.

Study 4 applies `CellGemma-E4B` Stage-2 expression perturbations to `400` B27pos ocular cells and `580` control AqH cells. Across `256d`, `512d`, and `768d`, the stress-manifold shift is ordered `Baseline < Arm A < Arm B < Arm C`, and the mean cosine distance to the control AqH centroid rises from `0.218675` to `0.271706` at `256d`, from `0.236035` to `0.295858` at `512d`, and from `0.240689` to `0.304419` at `768d`. Arm A and Arm B are close on control distance, while Arm C produces the largest stress shift and the largest control distance. Self-critical reading: the stress manifold is a text anchor, the counterfactuals are decoder-derived expression shifts without wet-lab validation, and the arms are computational trajectories rather than clinical outcomes.

The Week-16 pharmacokinetic stress test uses `50,000` Monte Carlo draws per scenario. With `0%` clearance increase, deterministic Week-16 trough is `1.500000` ug/mL; with `30%` clearance increase, half-life falls from `14.000000` to `10.769231` days and deterministic trough falls to `0.652913` ug/mL. At `30%` clearance increase, the `CV18pct` Monte Carlo gives `P_lt_0_70` `0.541040` and `P_lt_1_00` `0.755800`, while `CV25pct` gives `0.532200` and `0.697200`. Self-critical reading: this is a one-compartment linear model calibrated to a single Week-8 trough with lognormal inter-occasion clearance variability, not a fitted population pharmacokinetic model.

The live loopback FE receipt reports `healthz_status: 200`, trained shells `[768, 512, 256]`, rejection of untrained `128` with HTTP `400`, `kolmogorov_audit_http_status: 200`, clean shutdown `200`, six statutory and provenance headers, and `overall_status: PASS`. Self-critical reading: this is a snapshot of a loopback-only service bound to `127.0.0.1:8058`, not a broad security audit.

## 2. Gate-0 ISO 5725-2 cross-silicon metrology

Receipt: `gate0_iso5725_metrology.json`.

| Field | Value |
| --- | --- |
| gate | GATE0_ISO5725_2_CROSS_SILICON_METROLOGY |
| status | PASS |
| model | google/embeddinggemma-biomed |
| golden_single_cell_byte_exact | true |
| mrl_untrained_128_rejected | true |
| fp16_activations_banned | true |
| audio_tower_stripped | true |
| total_nan_inf | 0 |
| stress_8192_seq_len | 8192 |
| stress_8192_mi50_ms | 730.7554630 |
| stress_8192_norm768 | 1.0000000 |
| p150a_gddr6_weight_bytes | 0 |
| aer_total | 0 |
| edac_ue | 0 |

| Dimension | EPYC_vs_MI50_text_min_cos | EPYC_vs_MI50_vision_cos | EPYC_vs_P150A_BF16_L1_min_cos | EPYC_vs_P150A_HLUT4_L1_min_cos |
| --- | --- | --- | --- | --- |
| 768 | 1.0000000 | 1.0000000 | 0.9999040 | 0.9974332 |
| 512 | 1.0000000 | 1.0000000 | 0.9999085 | 0.9975723 |
| 256 | 1.0000000 | 1.0000000 | 0.9999171 | 0.9978781 |

Vision soft tokens: `273`. P150A BF16 L1 bytes per card: `[91815936, 91815936, 95551488]`. P150A GDDR6 weight bytes: `0`. P150A HLUT4 packed bytes: `text_24l` `131465216`, `vision_16l` `85163072`, `total` `216628288`.

Self-critical reading: the ISO 5725-2-style comparison is a cosine-parity audit over the selected probes plus one `8,192`-token stress sequence. It establishes strong cross-silicon agreement for the tested inputs, not universal equivalence. The BF16 L1 path stays above `0.9999` minimum cosine, while the WHT128-HLUT4 path stays above `0.9974`; the quantized path therefore has a measurable but bounded fidelity gap. The `0 B` GDDR6 weight field supports the on-die L1 claim for the P150A path, and the zero AER/EDAC counters record clean hardware telemetry at check time.

## 3. Study 1: 225,113-cell FOXP3-stratified Matryoshka manifold

Receipt: `study1_single_cell_225113_audit.json`.

| Field | Value |
| --- | --- |
| study | STUDY1_225113_CELL_FOXP3_STRATIFIED_MATRYOSHKA_MANIFOLD |
| model | google/embeddinggemma-biomed |
| backend | 8_ACCEL_3x_Blackhole_P150A_L1_SRAM_PRIMARY_plus_5x_AMD_MI50_FP32 |
| cpu_neural_ops | 0 |
| p150a_gddr6_weight_bytes | 0 |
| p150a_cells_embedded | 59105 |
| p150a_tokens_embedded | 378272000 |
| mi50_cells_embedded | 166010 |
| mi50_tokens_embedded | 800761502 |
| total_cells | 225113 |
| total_donors | 53 |
| total_nan_inf | 0 |
| embed_wall_sec | 13351.750392 |
| cells_per_sec | 16.860186 |

### 3.1 Subcohort counts and expression means

| Subcohort | n_total | n_gate1a_raw | n_gate1a_foxp3_matched | n_gate1b_eff | gate1a_mean_FOXP3 | gate1a_mean_HSP90AB1 | gate1a_mean_NPM1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSE178833_B27pos_AqH | 9268 | 61 | 61 | 1139 | 2.546906 | 1.246511 | 0.000000 |
| GSE178833_B27neg_AqH | 2456 | 34 | 8 | 896 | 2.251183 | 1.181937 | 0.000000 |
| GSE178833_Ctrl_AqH | 580 | 1 | 1 | 15 | 2.129766 | 2.129766 | 0.000000 |
| GSE194315_AXI_PBMC | 20394 | 57 | 7 | 4886 | 2.124191 | 2.240125 | 0.000000 |
| GSE194315_Healthy_PBMC | 84001 | 225 | 28 | 20187 | 2.392995 | 1.700052 | 0.000000 |
| GSE160097_JIA_SF | 57512 | 12948 | 610 | 44083 | 2.501129 | 1.912899 | 0.000000 |
| GSE160097_JIA_Blood | 50902 | 9090 | 610 | 30312 | 2.495580 | 1.687575 | 0.000000 |

| Subcohort | gate1a_mean_ENTPD1 | gate1a_mean_NT5E | gate1a_mean_ADORA2A | gate1a_mean_ATIC | gate1a_mean_GRK2 | gate1a_GRK2_to_ADORA2A_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| GSE178833_B27pos_AqH | 0.114215 | 0.000000 | 0.000000 | 0.147809 | 0.284906 | 284906.052175 |
| GSE178833_B27neg_AqH | 0.000000 | 0.000000 | 0.000000 | 0.149237 | 0.305940 | 305940.210819 |
| GSE178833_Ctrl_AqH | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| GSE194315_AXI_PBMC | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.626880 | 626880.100795 |
| GSE194315_Healthy_PBMC | 0.192628 | 0.056168 | 0.000000 | 0.172135 | 0.377556 | 377556.025982 |
| GSE160097_JIA_SF | 0.479854 | 0.000000 | 0.200948 | 0.450964 | 0.207226 | 1.031245 |
| GSE160097_JIA_Blood | 0.342843 | 0.009758 | 0.172738 | 0.478062 | 0.222036 | 1.285394 |

### 3.2 FOXP3 matching audit

| Metric | Value |
| --- | --- |
| raw_B27pos_vs_JIA_SF_foxp3_D_KS | 0.224084 |
| matched_B27pos_vs_JIA_SF_foxp3_D_KS | 0.055738 |
| matched_B27pos_vs_JIA_SF_foxp3_p | 0.994074 |
| matched_B27pos_vs_AXI_PBMC_foxp3_D_KS | 0.377049 |
| matched_B27pos_vs_AXI_PBMC_foxp3_p | 0.262955 |

### 3.3 Matryoshka shell geometry

#### 256d shell

| Pair | centroid_cos | radial_W1 | radial_D_KS | radial_ks_p | axis_W1 | axis_D_KS |
| --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.864066 | 0.103200 | 0.983607 | 2.047967e-06 | 0.477123 | 1.000000 |
| B27pos_AqH_vs_JIA_SF | 0.855308 | 0.102014 | 0.959016 | 2.415814e-46 | 0.495177 | 1.000000 |
| B27pos_AqH_vs_JIA_Blood | 0.852418 | 0.103828 | 0.954098 | 7.125403e-46 | 0.500383 | 1.000000 |
| B27pos_AqH_vs_B27neg_AqH_intra_tissue | 0.960079 | 0.030915 | 0.721311 | 5.072522e-04 | 0.257047 | 1.000000 |
| AXI_PBMC_vs_Healthy_PBMC_intra_tissue | 0.985238 | 0.028202 | 0.607143 | 1.765447e-02 | 0.157915 | 0.964286 |
| JIA_SF_vs_JIA_Blood_tissue_shift | 0.978211 | 0.019396 | 0.488525 | 1.440551e-64 | 0.195776 | 0.837705 |

| Pair | cvar96_a | cvar96_b | kurt_a | kurt_b | theta_min_deg | theta_max_deg | mean_cos | grassmann_chordal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.181904 | 0.217900 | 1.384039 | -0.135586 | 64.639707 | 90.000000 | 0.204623 | 2.559650 |
| B27pos_AqH_vs_JIA_SF | 0.181904 | 0.229682 | 1.384039 | -0.004220 | 59.570261 | 88.053250 | 0.293843 | 2.664880 |
| B27pos_AqH_vs_JIA_Blood | 0.181904 | 0.231225 | 1.384039 | 0.071009 | 56.152909 | 87.443552 | 0.267905 | 2.684990 |
| B27pos_AqH_vs_B27neg_AqH_intra_tissue | 0.181904 | 0.144571 | 1.384039 | -0.720629 | 55.191720 | 90.000000 | 0.301814 | 2.646080 |
| AXI_PBMC_vs_Healthy_PBMC_intra_tissue | 0.099428 | 0.156135 | -0.336488 | -0.401122 | 55.016355 | 90.000000 | 0.318780 | 2.459466 |
| JIA_SF_vs_JIA_Blood_tissue_shift | 0.132857 | 0.144718 | 6.142878 | 3.442191 | 26.167678 | 88.559322 | 0.623607 | 2.063600 |

| Gate_1b Pair | centroid_cos | radial_W1 | radial_D_KS | radial_ks_p | axis_W1 | axis_D_KS |
| --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.885276 | 0.097312 | 0.931465 | 0.000000e+00 | 0.426080 | 0.995643 |
| B27pos_AqH_vs_JIA_SF | 0.873142 | 0.088603 | 0.931978 | 0.000000e+00 | 0.453680 | 0.999478 |
| B27pos_AqH_vs_B27neg_AqH | 0.962484 | 0.015655 | 0.392402 | 3.006756e-68 | 0.245730 | 0.782456 |

| Gate_1b Pair | cvar96_a | cvar96_b | kurt_a | kurt_b | theta_min_deg | theta_max_deg | mean_cos | grassmann_chordal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.195450 | 0.251152 | 1.736665 | 0.117199 | 38.915110 | 83.758773 | 0.355909 | 2.567180 |
| B27pos_AqH_vs_JIA_SF | 0.195450 | 0.239581 | 1.736665 | -0.017747 | 48.359212 | 88.935370 | 0.333529 | 2.603858 |
| B27pos_AqH_vs_B27neg_AqH | 0.195450 | 0.180120 | 1.736665 | 1.438508 | 26.398921 | 86.260249 | 0.588808 | 2.120446 |

#### 512d shell

| Pair | centroid_cos | radial_W1 | radial_D_KS | radial_ks_p | axis_W1 | axis_D_KS |
| --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.855397 | 0.106470 | 0.983607 | 2.047967e-06 | 0.486199 | 1.000000 |
| B27pos_AqH_vs_JIA_SF | 0.844842 | 0.107930 | 0.949180 | 2.089971e-45 | 0.506340 | 1.000000 |
| B27pos_AqH_vs_JIA_Blood | 0.840394 | 0.111203 | 0.944262 | 6.096153e-45 | 0.513834 | 1.000000 |
| B27pos_AqH_vs_B27neg_AqH_intra_tissue | 0.956624 | 0.032231 | 0.704918 | 7.358891e-04 | 0.264703 | 1.000000 |
| AXI_PBMC_vs_Healthy_PBMC_intra_tissue | 0.982595 | 0.033837 | 0.714286 | 2.869995e-03 | 0.169424 | 1.000000 |
| JIA_SF_vs_JIA_Blood_tissue_shift | 0.976559 | 0.020740 | 0.480328 | 1.962927e-62 | 0.200805 | 0.847541 |

| Pair | cvar96_a | cvar96_b | kurt_a | kurt_b | theta_min_deg | theta_max_deg | mean_cos | grassmann_chordal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.200038 | 0.236587 | 1.192435 | 0.342428 | 67.106278 | 90.000000 | 0.195755 | 2.572543 |
| B27pos_AqH_vs_JIA_SF | 0.200038 | 0.248442 | 1.192435 | -0.054115 | 57.964572 | 87.701313 | 0.276909 | 2.677617 |
| B27pos_AqH_vs_JIA_Blood | 0.200038 | 0.251158 | 1.192435 | 0.074988 | 55.535876 | 89.932446 | 0.240741 | 2.702182 |
| B27pos_AqH_vs_B27neg_AqH_intra_tissue | 0.200038 | 0.152790 | 1.192435 | -1.410304 | 55.387194 | 90.000000 | 0.295819 | 2.653268 |
| AXI_PBMC_vs_Healthy_PBMC_intra_tissue | 0.110153 | 0.174323 | -0.298370 | -0.367229 | 58.319687 | 90.000000 | 0.304195 | 2.473814 |
| JIA_SF_vs_JIA_Blood_tissue_shift | 0.151442 | 0.160590 | 5.825438 | 2.989234 | 23.448183 | 74.211594 | 0.651922 | 2.039041 |

| Gate_1b Pair | centroid_cos | radial_W1 | radial_D_KS | radial_ks_p | axis_W1 | axis_D_KS |
| --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.875651 | 0.103910 | 0.930587 | 0.000000e+00 | 0.437027 | 0.996461 |
| B27pos_AqH_vs_JIA_SF | 0.863389 | 0.094478 | 0.932082 | 0.000000e+00 | 0.464186 | 0.999478 |
| B27pos_AqH_vs_B27neg_AqH | 0.958116 | 0.016742 | 0.388429 | 6.992957e-67 | 0.256130 | 0.784837 |

| Gate_1b Pair | cvar96_a | cvar96_b | kurt_a | kurt_b | theta_min_deg | theta_max_deg | mean_cos | grassmann_chordal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.214297 | 0.271698 | 1.633009 | 0.097665 | 41.812889 | 88.038213 | 0.340242 | 2.580734 |
| B27pos_AqH_vs_JIA_SF | 0.214297 | 0.260194 | 1.633009 | -0.047453 | 50.717147 | 86.512851 | 0.326392 | 2.622909 |
| B27pos_AqH_vs_B27neg_AqH | 0.214297 | 0.199446 | 1.633009 | 1.359862 | 28.087255 | 86.000136 | 0.632641 | 2.062531 |

#### 768d shell

| Pair | centroid_cos | radial_W1 | radial_D_KS | radial_ks_p | axis_W1 | axis_D_KS |
| --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.851637 | 0.108024 | 0.983607 | 2.047967e-06 | 0.490279 | 1.000000 |
| B27pos_AqH_vs_JIA_SF | 0.838462 | 0.112232 | 0.949180 | 2.089971e-45 | 0.514241 | 1.000000 |
| B27pos_AqH_vs_JIA_Blood | 0.834285 | 0.115357 | 0.947541 | 2.987999e-45 | 0.521098 | 1.000000 |
| B27pos_AqH_vs_B27neg_AqH_intra_tissue | 0.955379 | 0.032488 | 0.645492 | 2.638948e-03 | 0.267167 | 1.000000 |
| AXI_PBMC_vs_Healthy_PBMC_intra_tissue | 0.981711 | 0.036142 | 0.714286 | 2.869995e-03 | 0.172880 | 1.000000 |
| JIA_SF_vs_JIA_Blood_tissue_shift | 0.975865 | 0.021425 | 0.472131 | 2.461303e-60 | 0.202918 | 0.836066 |

| Pair | cvar96_a | cvar96_b | kurt_a | kurt_b | theta_min_deg | theta_max_deg | mean_cos | grassmann_chordal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.208746 | 0.245374 | 1.236015 | -0.223955 | 68.229233 | 90.000000 | 0.187956 | 2.576827 |
| B27pos_AqH_vs_JIA_SF | 0.208746 | 0.258131 | 1.236015 | -0.083888 | 57.399132 | 89.137603 | 0.274442 | 2.682676 |
| B27pos_AqH_vs_JIA_Blood | 0.208746 | 0.261070 | 1.236015 | 0.098101 | 55.947602 | 89.921108 | 0.222956 | 2.711859 |
| B27pos_AqH_vs_B27neg_AqH_intra_tissue | 0.208746 | 0.161330 | 1.236015 | -1.343763 | 58.982897 | 90.000000 | 0.281037 | 2.670992 |
| AXI_PBMC_vs_Healthy_PBMC_intra_tissue | 0.115668 | 0.180494 | -0.205490 | -0.345195 | 58.077426 | 89.999999 | 0.270172 | 2.494487 |
| JIA_SF_vs_JIA_Blood_tissue_shift | 0.157057 | 0.166242 | 5.561510 | 2.851565 | 25.774252 | 78.314519 | 0.681821 | 1.957324 |

| Gate_1b Pair | centroid_cos | radial_W1 | radial_D_KS | radial_ks_p | axis_W1 | axis_D_KS |
| --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.873024 | 0.105863 | 0.930264 | 0.000000e+00 | 0.439302 | 0.996521 |
| B27pos_AqH_vs_JIA_SF | 0.858954 | 0.097831 | 0.931794 | 0.000000e+00 | 0.469287 | 0.999456 |
| B27pos_AqH_vs_B27neg_AqH | 0.957837 | 0.016413 | 0.376004 | 1.067003e-62 | 0.255795 | 0.782203 |

| Gate_1b Pair | cvar96_a | cvar96_b | kurt_a | kurt_b | theta_min_deg | theta_max_deg | mean_cos | grassmann_chordal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B27pos_AqH_vs_AXI_PBMC | 0.222354 | 0.277859 | 1.734848 | 0.110248 | 44.257593 | 89.717735 | 0.310666 | 2.608992 |
| B27pos_AqH_vs_JIA_SF | 0.222354 | 0.269086 | 1.734848 | -0.061998 | 51.012618 | 88.388600 | 0.317364 | 2.633882 |
| B27pos_AqH_vs_B27neg_AqH | 0.222354 | 0.204739 | 1.734848 | 1.446838 | 28.194654 | 85.331043 | 0.629706 | 2.069496 |

### 3.4 Purinergic-minus-ribosomal axis

| Dimension | B27pos_mean | AXI_mean | JIA_SF_mean | B27pos_vs_JIA_SF_D_KS | B27pos_vs_JIA_SF_W1 | B27pos_vs_AXI_D_KS | B27pos_vs_AXI_W1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256d | 0.128145 | 0.101074 | 0.095826 | 0.655738 | 0.032319 | 0.627635 | 0.027071 |
| 512d | 0.117627 | 0.093856 | 0.088889 | 0.649180 | 0.028739 | 0.571429 | 0.023771 |
| 768d | 0.111956 | 0.090842 | 0.084335 | 0.657377 | 0.027621 | 0.538642 | 0.021113 |

### 3.5 Donor cluster bootstrap

| Dimension | n_donors | delta_cos_obs | delta_cos_ci99_lo | delta_cos_ci99_hi | delta_radial_dist_obs | delta_radial_dist_ci99_lo | delta_radial_dist_ci99_hi | prob_AXI_closer_than_JIA_SF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256d | [4, 5, 7] | 0.008758 | -0.034198 | 0.018020 | -0.001186 | -0.012552 | 0.014615 | 0.590500 |
| 512d | [4, 5, 7] | 0.010555 | -0.033824 | 0.019715 | 0.001459 | -0.011765 | 0.017424 | 0.582500 |
| 768d | [4, 5, 7] | 0.013175 | -0.030946 | 0.022828 | 0.004208 | -0.010067 | 0.022312 | 0.684500 |

### 3.6 Variance decomposition R2

| Dimension | tissue_R2_pooled | subcohort_total_R2_pooled | residual_within_tissue_R2 | intra_AqH_B27pos_vs_B27neg_R2 | intra_PBMC_AXI_vs_Healthy_R2 | intra_JIA_SF_vs_Blood_tissue_R2 |
| --- | --- | --- | --- | --- | --- | --- |
| 256d | 0.132675 | 0.175352 | 0.042677 | 0.036180 | 0.024036 | 0.073673 |
| 512d | 0.121999 | 0.163685 | 0.041685 | 0.034297 | 0.024463 | 0.067202 |
| 768d | 0.119505 | 0.160990 | 0.041485 | 0.033600 | 0.024417 | 0.065464 |

### 3.7 Self-critical interpretation

Tissue compartment is the dominant tested factor, but it explains only `12.0%` to `13.3%` of total embedding variance, not a majority. The subcohort partition reaches `16.0%` to `17.5%`, leaving about `4.1%` to `4.3%` as residual within-tissue structure. The tissue `R2` decreases monotonically from `256d` (`0.132675`) to `512d` (`0.121999`) to `768d` (`0.119505`), while the residual stays near `0.0415` to `0.0427`. Because the receipt stores between-group sum-of-squares over total sum-of-squares without permutation p-values, these values should be read as descriptive variance decomposition rather than significance-tested PERMANOVA inference.

The donor cluster bootstrap is intentionally donor-level, but the compared groups contain only `4`, `5`, and `7` donors. Every `99%` confidence interval for the centroid-cosine delta and the radial-distance delta includes zero in all three shells. The observed centroid-cosine deltas are positive (`0.008758`, `0.010555`, `0.013175`), and the probability that AXI is closer than JIA synovial fluid is `0.590500`, `0.582500`, and `0.684500`, but none of these is a decisive separation under donor resampling. The radial-distance deltas are near zero and change sign across shells (`-0.001186`, `0.001459`, `0.004208`).

The gene-level purinergic divergence is compartment-specific. `ADORA2A` is nonzero in the two JIA compartments (`0.200948` synovial fluid, `0.172738` blood) and exactly `0.000000` in the AqH and PBMC gate-1a matched Treg subcohorts. `ENTPD1` is highest in JIA synovial fluid (`0.479854`), intermediate in JIA blood (`0.342843`), low in B27pos AqH (`0.114215`), and absent in B27neg AqH, control AqH, and AXI PBMC. `GRK2` is highest in AXI PBMC (`0.626880`) and lowest in JIA synovial fluid (`0.207226`). The `GRK2`-to-`ADORA2A` ratio reaches `284906.052175` in B27pos AqH and `626880.100795` in AXI PBMC because the implementation divides by a `1e-6` floor when `ADORA2A` is at or below that floor; those values are not biological fold changes. The purinergic-minus-ribosomal anchor axis is a separate geometric score and runs in the opposite direction from the raw `ADORA2A` and `ENTPD1` means: B27pos is highest (`0.128145`, `0.117627`, `0.111956`) and JIA synovial fluid is lowest (`0.095826`, `0.088889`, `0.084335`), with KS statistics `0.655738`, `0.649180`, and `0.657377`. The two measurements should not be conflated.

## 4. Study 2: Unchunked 8,192-token regulatory and trial H2-vs-H1 adjudication

Receipts: `study2_regulatory_trial_h2_vs_h1_audit.json` and `p150a_standalone_l1_sram_study2_receipt.json`.

Document count: `28`. Corpus sequence lengths and NaN/Inf counts are listed below. Labels for the two public laboratory bulletins are generic, and PubMed documents are labeled by PMID only.

| Document | Category | seq_len | nan_inf |
| --- | --- | --- | --- |
| FDA_BLA125433_BOXED_WARNING | FDA BLA 125433 | 601 | 0 |
| FDA_BLA125433_SEC_1_1_1_4 | FDA BLA 125433 | 331 | 0 |
| FDA_BLA125433_SEC_7_1 | FDA BLA 125433 | 1691 | 0 |
| FDA_BLA125433_SEC_5_2 | FDA BLA 125433 | 511 | 0 |
| FDA_BLA125433_SEC_6_2 | FDA BLA 125433 | 538 | 0 |
| FDA_BLA125433_SEC_14_3 | FDA BLA 125433 | 1185 | 0 |
| PUBLIC_LAB_BULLETIN_167680 | Public laboratory bulletin | 194 | 0 |
| PUBLIC_LAB_BULLETIN_504563 | Public laboratory bulletin | 184 | 0 |
| PMID_24917273 | PubMed primary trial | 533 | 0 |
| PMID_29575262 | PubMed primary trial | 323 | 0 |
| PMID_25502872 | PubMed primary trial | 396 | 0 |
| PMID_41388917 | PubMed primary trial | 500 | 0 |
| PMID_40688071 | PubMed primary trial | 418 | 0 |
| PMID_25066841 | PubMed primary trial | 651 | 0 |
| PMID_23450553 | PubMed primary trial | 712 | 0 |
| PMID_36450267 | PubMed primary trial | 366 | 0 |
| PMID_31958280 | PubMed primary trial | 491 | 0 |
| PMID_39089836 | PubMed primary trial | 677 | 0 |
| PMID_41007651 | PubMed primary trial | 460 | 0 |
| PMID_34552357 | PubMed primary trial | 345 | 0 |
| PMID_36171515 | PubMed primary trial | 883 | 0 |
| PMID_42161414 | PubMed primary trial | 557 | 0 |
| PMID_40655132 | PubMed primary trial | 526 | 0 |
| PMID_37695555 | PubMed primary trial | 242 | 0 |
| PMID_41664534 | PubMed primary trial | 547 | 0 |
| PMID_38124137 | PubMed primary trial | 542 | 0 |
| PMID_34419092 | PubMed primary trial | 452 | 0 |
| PMID_38946674 | PubMed primary trial | 464 | 0 |

### 4.1 MI50 FP32 prompt framing matrix

| Framing | Dimension | n_docs | n_favor_H2 | mean_margin_H2_minus_H1 | median_margin | bootstrap_10k_ci99_lo | bootstrap_10k_ci99_hi | bootstrap_p_le_0 | wilcoxon_p_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FactChecking | 256d | 28 | 7 | -0.014520 | -0.014000 | -0.026795 | -0.002198 | 0.998600 | 1.186136e-02 |
| FactChecking | 512d | 28 | 5 | -0.020657 | -0.019401 | -0.032173 | -0.008730 | 0.999900 | 3.656252e-04 |
| FactChecking | 768d | 28 | 6 | -0.018184 | -0.015892 | -0.029884 | -0.005928 | 1.000000 | 1.272297e-03 |
| ClinicalGuideline | 256d | 28 | 4 | -0.025570 | -0.025487 | -0.036741 | -0.014039 | 1.000000 | 9.410891e-05 |
| ClinicalGuideline | 512d | 28 | 2 | -0.029142 | -0.031475 | -0.040280 | -0.017181 | 1.000000 | 3.580379e-05 |
| ClinicalGuideline | 768d | 28 | 4 | -0.027324 | -0.028872 | -0.038286 | -0.015292 | 1.000000 | 7.079044e-05 |
| TreatmentPlan | 256d | 28 | 7 | -0.017599 | -0.016507 | -0.028694 | -0.005865 | 1.000000 | 1.174804e-03 |
| TreatmentPlan | 512d | 28 | 6 | -0.020671 | -0.023148 | -0.031369 | -0.009372 | 1.000000 | 3.351471e-04 |
| TreatmentPlan | 768d | 28 | 6 | -0.019011 | -0.021613 | -0.030161 | -0.007221 | 1.000000 | 7.828596e-04 |
| SymmetricSimilarity | 256d | 28 | 3 | -0.019848 | -0.020613 | -0.029014 | -0.008787 | 1.000000 | 2.811873e-04 |
| SymmetricSimilarity | 512d | 28 | 4 | -0.023200 | -0.024590 | -0.032991 | -0.012446 | 1.000000 | 1.033762e-04 |
| SymmetricSimilarity | 768d | 28 | 4 | -0.022115 | -0.023262 | -0.031810 | -0.011128 | 0.999900 | 1.366174e-04 |
| AdversarialCounterPrompt | 256d | 28 | 20 | 0.011348 | 0.011289 | 0.002328 | 0.021731 | 0.000800 | 7.981041e-03 |
| AdversarialCounterPrompt | 512d | 28 | 21 | 0.012375 | 0.014025 | 0.003594 | 0.022276 | 0.000200 | 2.961841e-03 |
| AdversarialCounterPrompt | 768d | 28 | 21 | 0.012637 | 0.014070 | 0.003950 | 0.021732 | 0.000000 | 1.881674e-03 |

### 4.2 FactChecking 768d per-document margins

| Document | delta_H2_minus_H1 |
| --- | --- |
| FDA_BLA125433_BOXED_WARNING | -0.062851 |
| FDA_BLA125433_SEC_1_1_1_4 | -0.047350 |
| FDA_BLA125433_SEC_7_1 | -0.043619 |
| FDA_BLA125433_SEC_5_2 | -0.066543 |
| FDA_BLA125433_SEC_6_2 | -0.003674 |
| FDA_BLA125433_SEC_14_3 | -0.055144 |
| PUBLIC_LAB_BULLETIN_167680 | 0.008704 |
| PUBLIC_LAB_BULLETIN_504563 | 0.034562 |
| PMID_24917273 | 0.001351 |
| PMID_29575262 | -0.014842 |
| PMID_25502872 | 0.014835 |
| PMID_41388917 | -0.016307 |
| PMID_40688071 | 0.016490 |
| PMID_25066841 | -0.013951 |
| PMID_23450553 | -0.030360 |
| PMID_36450267 | -0.025232 |
| PMID_31958280 | -0.000825 |
| PMID_39089836 | -0.024868 |
| PMID_41007651 | -0.008820 |
| PMID_34552357 | 0.014013 |
| PMID_36171515 | -0.026238 |
| PMID_42161414 | -0.014560 |
| PMID_40655132 | -0.015477 |
| PMID_37695555 | -0.034332 |
| PMID_41664534 | -0.018298 |
| PMID_38124137 | -0.022589 |
| PMID_34419092 | -0.006126 |
| PMID_38946674 | -0.047086 |

### 4.3 Standalone 3x Blackhole P150A L1 SRAM receipt

| Field | Value |
| --- | --- |
| audit | STANDALONE_3X_BLACKHOLE_P150A_L1_SRAM_STUDY2_H2_VS_H1 |
| gpu_vram_bytes | 0 |
| p150a_gddr6_weight_bytes | 0 |
| cpu_neural_ops | 0 |
| n_documents | 28 |
| status | PASS |

| Dimension | cross_silicon_min_cos_vs_mi50_fp32 |
| --- | --- |
| 768d | 0.9999763 |
| 512d | 0.9999770 |
| 256d | 0.9999785 |

| Framing | n_favor_H2 | n_docs | mean_margin_H2_minus_H1 | bootstrap_10k_ci99_lo | bootstrap_10k_ci99_hi | bootstrap_p_le_0 |
| --- | --- | --- | --- | --- | --- | --- |
| FactChecking | 6 | 28 | -0.0178930 | -0.0300426 | -0.0061857 | 1.0000000 |
| ClinicalGuideline | 4 | 28 | -0.0273288 | -0.0384968 | -0.0153935 | 1.0000000 |
| TreatmentPlan | 6 | 28 | -0.0189486 | -0.0300666 | -0.0075195 | 1.0000000 |
| SymmetricSimilarity | 4 | 28 | -0.0229795 | -0.0323146 | -0.0115693 | 1.0000000 |
| AdversarialCounterPrompt | 21 | 28 | 0.0127673 | 0.0040712 | 0.0221143 | 0.0001000 |

### 4.4 Exact sign flip and self-critical reading

On MI50 FP32, the four standard framings are uniformly negative. `FactChecking` means are `-0.014520`, `-0.020657`, and `-0.018184` at `256d`, `512d`, and `768d`, with `99%` intervals `[-0.026795, -0.002198]`, `[-0.032173, -0.008730]`, and `[-0.029884, -0.005928]`. `ClinicalGuideline` means are `-0.025570`, `-0.029142`, and `-0.027324`, with intervals `[-0.036741, -0.014039]`, `[-0.040280, -0.017181]`, and `[-0.038286, -0.015292]`. `TreatmentPlan` means are `-0.017599`, `-0.020671`, and `-0.019011`, with intervals `[-0.028694, -0.005865]`, `[-0.031369, -0.009372]`, and `[-0.030161, -0.007221]`. `SymmetricSimilarity` means are `-0.019848`, `-0.023200`, and `-0.022115`, with intervals `[-0.029014, -0.008787]`, `[-0.032991, -0.012446]`, and `[-0.031810, -0.011128]`.

`AdversarialCounterPrompt` reverses the sign in every dimension. Its means are `0.011348`, `0.012375`, and `0.012637`, with intervals `[0.002328, 0.021731]`, `[0.003594, 0.022276]`, and `[0.003950, 0.021732]`; `n_favor_H2` rises to `20`, `21`, and `21` of `28`. The standalone P150A `768d` receipt reproduces the pattern: `FactChecking` `-0.0178930` `[-0.0300426, -0.0061857]`, `ClinicalGuideline` `-0.0273288` `[-0.0384968, -0.0153935]`, `TreatmentPlan` `-0.0189486` `[-0.0300666, -0.0075195]`, `SymmetricSimilarity` `-0.0229795` `[-0.0323146, -0.0115693]`, and `AdversarialCounterPrompt` `0.0127673` `[0.0040712, 0.0221143]` with `21` of `28` favoring H2. Cross-silicon minimum cosine against MI50 FP32 is `0.9999763` at `768d`, `0.9999770` at `512d`, and `0.9999785` at `256d`.

The flip is lexical-anchoring behavior. The four standard framings reuse the same H1 and H2 bodies under different task prefixes, while the adversarial framing rewrites both bodies with pediatric uveitis flare, HLA-DQA1*05 immunogenicity, ocular relapse, anti-drug antibody, and re-escalation vocabulary. The document embeddings are unchanged; only the hypothesis prompt embeddings move. The per-document margins for `FactChecking` at `768d` show that `6` of `28` documents favor H2, including two public laboratory bulletins (`0.008704`, `0.034562`) and several PubMed documents, while all six FDA BLA 125433 sections are negative (`-0.062851`, `-0.047350`, `-0.043619`, `-0.066543`, `-0.003674`, `-0.055144`). The adversarial flip therefore cannot be read as a document-evidence reversal. It demonstrates that embedding-based hypothesis scoring is sensitive to the lexical framing of the hypotheses themselves, and that the reported margins should be interpreted as framing-conditioned similarity, not adjudicated clinical truth.

## 5. Study 3: Cross-modal Image-Text-Cell triangulation

Receipt: `study3_crossmodal_triangulation.json`.

Vision soft-token budget: `560`.

| Image | resized | soft_tokens | total_seq | nan_inf |
| --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 1104x1104 | 529 | 533 | 0 |
| PDB_3WD5_Adalimumab_TNF | 1104x1104 | 529 | 533 | 0 |
| PDB_5YOY_vs_3WD5_SideBySide | 1536x768 | 512 | 516 | 0 |
| FDA_NDC_57894_350_01_BoxedWarning | 960x1248 | 520 | 524 | 0 |
| PK_Bayesian_DQA1_Trough_Matrix | 1392x912 | 551 | 555 | 0 |
| AS_Uveitis_4Quadrant_Concordance | 1392x912 | 551 | 555 | 0 |
| Purinergic_AFK_Collapse_Plate | 1776x720 | 555 | 559 | 0 |

### Image-text cosines at 256d

| Image | FDA_BLA125433_SEC_5_2 | PMID_29575262 | PMID_39089836 | PMID_42161414 |
| --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.668948 | 0.784827 | 0.744354 | 0.719332 |
| PDB_3WD5_Adalimumab_TNF | 0.678077 | 0.790378 | 0.747267 | 0.723536 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.676816 | 0.798143 | 0.752711 | 0.735114 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.804286 | 0.773634 | 0.818241 | 0.761955 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.700395 | 0.715371 | 0.747809 | 0.737344 |
| AS_Uveitis_4Quadrant_Concordance | 0.702219 | 0.774877 | 0.750396 | 0.771993 |
| Purinergic_AFK_Collapse_Plate | 0.727805 | 0.732682 | 0.735955 | 0.738351 |

### Image-cell cosines at 256d: anchors and PBMC/JIA centroids

| Image | Anchor_Purinergic | Anchor_Ribosomal_Stress | GSE160097_JIA_Blood_Treg | GSE160097_JIA_SF_Treg | GSE194315_AXI_Treg | GSE194315_Healthy_Treg |
| --- | --- | --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.707900 | 0.755011 | 0.734267 | 0.734360 | 0.728434 | 0.741773 |
| PDB_3WD5_Adalimumab_TNF | 0.718593 | 0.755195 | 0.736671 | 0.738080 | 0.735868 | 0.748905 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.725090 | 0.761090 | 0.753879 | 0.752376 | 0.743330 | 0.758094 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.733735 | 0.657545 | 0.677193 | 0.681466 | 0.662952 | 0.680624 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.693844 | 0.659251 | 0.696465 | 0.705345 | 0.703225 | 0.716434 |
| AS_Uveitis_4Quadrant_Concordance | 0.736525 | 0.675507 | 0.707176 | 0.719872 | 0.689676 | 0.700978 |
| Purinergic_AFK_Collapse_Plate | 0.711578 | 0.734538 | 0.697313 | 0.702473 | 0.651970 | 0.667123 |

### Image-cell cosines at 256d: GSE178833 centroids

| Image | GSE178833_B27neg_Treg | GSE178833_B27pos_All | GSE178833_B27pos_PD1_TIGIT | GSE178833_B27pos_TNFpos | GSE178833_B27pos_Treg | GSE178833_Ctrl_AqH |
| --- | --- | --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.722257 | 0.760437 | 0.713476 | 0.741890 | 0.732250 | 0.706988 |
| PDB_3WD5_Adalimumab_TNF | 0.727156 | 0.766653 | 0.721251 | 0.748771 | 0.736807 | 0.714449 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.739235 | 0.779921 | 0.731556 | 0.761821 | 0.755331 | 0.721881 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.696531 | 0.741263 | 0.702484 | 0.730352 | 0.712495 | 0.696738 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.723670 | 0.746452 | 0.704666 | 0.731212 | 0.731021 | 0.695247 |
| AS_Uveitis_4Quadrant_Concordance | 0.698273 | 0.723777 | 0.686764 | 0.702593 | 0.702064 | 0.653225 |
| Purinergic_AFK_Collapse_Plate | 0.659661 | 0.708465 | 0.656744 | 0.692865 | 0.682336 | 0.675810 |

### Image-text cosines at 512d

| Image | FDA_BLA125433_SEC_5_2 | PMID_29575262 | PMID_39089836 | PMID_42161414 |
| --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.653885 | 0.772710 | 0.728886 | 0.702824 |
| PDB_3WD5_Adalimumab_TNF | 0.659151 | 0.776227 | 0.730059 | 0.706726 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.661859 | 0.784972 | 0.737312 | 0.717361 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.795112 | 0.762668 | 0.809294 | 0.750791 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.689275 | 0.698042 | 0.731601 | 0.722791 |
| AS_Uveitis_4Quadrant_Concordance | 0.693138 | 0.763284 | 0.737060 | 0.755787 |
| Purinergic_AFK_Collapse_Plate | 0.715216 | 0.721921 | 0.730474 | 0.726573 |

### Image-cell cosines at 512d: anchors and PBMC/JIA centroids

| Image | Anchor_Purinergic | Anchor_Ribosomal_Stress | GSE160097_JIA_Blood_Treg | GSE160097_JIA_SF_Treg | GSE194315_AXI_Treg | GSE194315_Healthy_Treg |
| --- | --- | --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.697594 | 0.747865 | 0.712600 | 0.715057 | 0.712574 | 0.724858 |
| PDB_3WD5_Adalimumab_TNF | 0.705691 | 0.746141 | 0.713657 | 0.717524 | 0.717179 | 0.730084 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.713446 | 0.752092 | 0.731691 | 0.732466 | 0.726377 | 0.740855 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.725428 | 0.651439 | 0.657784 | 0.664482 | 0.654004 | 0.668549 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.682474 | 0.647842 | 0.670330 | 0.679607 | 0.684313 | 0.698785 |
| AS_Uveitis_4Quadrant_Concordance | 0.723449 | 0.672036 | 0.684643 | 0.696045 | 0.675003 | 0.684678 |
| Purinergic_AFK_Collapse_Plate | 0.711899 | 0.725681 | 0.676841 | 0.684942 | 0.645053 | 0.660064 |

### Image-cell cosines at 512d: GSE178833 centroids

| Image | GSE178833_B27neg_Treg | GSE178833_B27pos_All | GSE178833_B27pos_PD1_TIGIT | GSE178833_B27pos_TNFpos | GSE178833_B27pos_Treg | GSE178833_Ctrl_AqH |
| --- | --- | --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.712062 | 0.751935 | 0.703247 | 0.734084 | 0.724552 | 0.698640 |
| PDB_3WD5_Adalimumab_TNF | 0.715495 | 0.755723 | 0.708507 | 0.738155 | 0.727506 | 0.704354 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.729319 | 0.770599 | 0.720782 | 0.752846 | 0.747293 | 0.711519 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.686302 | 0.729999 | 0.696435 | 0.719890 | 0.706220 | 0.681784 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.705569 | 0.732204 | 0.692703 | 0.718674 | 0.717306 | 0.679702 |
| AS_Uveitis_4Quadrant_Concordance | 0.686275 | 0.715459 | 0.678906 | 0.696349 | 0.692391 | 0.651312 |
| Purinergic_AFK_Collapse_Plate | 0.657100 | 0.706907 | 0.656167 | 0.692334 | 0.680040 | 0.675891 |

### Image-text cosines at 768d

| Image | FDA_BLA125433_SEC_5_2 | PMID_29575262 | PMID_39089836 | PMID_42161414 |
| --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.652933 | 0.770976 | 0.724615 | 0.701385 |
| PDB_3WD5_Adalimumab_TNF | 0.659250 | 0.775295 | 0.726889 | 0.706100 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.660977 | 0.782995 | 0.732408 | 0.715932 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.790357 | 0.758048 | 0.804433 | 0.743622 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.687863 | 0.694908 | 0.728140 | 0.718825 |
| AS_Uveitis_4Quadrant_Concordance | 0.690681 | 0.761317 | 0.732492 | 0.752016 |
| Purinergic_AFK_Collapse_Plate | 0.714050 | 0.718526 | 0.728387 | 0.722210 |

### Image-cell cosines at 768d: anchors and PBMC/JIA centroids

| Image | Anchor_Purinergic | Anchor_Ribosomal_Stress | GSE160097_JIA_Blood_Treg | GSE160097_JIA_SF_Treg | GSE194315_AXI_Treg | GSE194315_Healthy_Treg |
| --- | --- | --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.690291 | 0.741207 | 0.707098 | 0.708577 | 0.708064 | 0.721267 |
| PDB_3WD5_Adalimumab_TNF | 0.698897 | 0.739951 | 0.707657 | 0.710542 | 0.712693 | 0.726464 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.707571 | 0.744558 | 0.726236 | 0.726461 | 0.722896 | 0.737755 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.718481 | 0.642874 | 0.654366 | 0.659112 | 0.645470 | 0.660374 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.676362 | 0.641209 | 0.663918 | 0.672658 | 0.677697 | 0.690910 |
| AS_Uveitis_4Quadrant_Concordance | 0.718558 | 0.666677 | 0.678252 | 0.690553 | 0.667680 | 0.677876 |
| Purinergic_AFK_Collapse_Plate | 0.705639 | 0.718504 | 0.673483 | 0.680974 | 0.643156 | 0.657019 |

### Image-cell cosines at 768d: GSE178833 centroids

| Image | GSE178833_B27neg_Treg | GSE178833_B27pos_All | GSE178833_B27pos_PD1_TIGIT | GSE178833_B27pos_TNFpos | GSE178833_B27pos_Treg | GSE178833_Ctrl_AqH |
| --- | --- | --- | --- | --- | --- | --- |
| PDB_5YOY_Golimumab_TNF | 0.708105 | 0.747431 | 0.697551 | 0.728203 | 0.717910 | 0.691024 |
| PDB_3WD5_Adalimumab_TNF | 0.711923 | 0.752133 | 0.703567 | 0.733360 | 0.722049 | 0.697799 |
| PDB_5YOY_vs_3WD5_SideBySide | 0.726903 | 0.766809 | 0.716203 | 0.747856 | 0.741634 | 0.705852 |
| FDA_NDC_57894_350_01_BoxedWarning | 0.678596 | 0.722014 | 0.686121 | 0.710868 | 0.695959 | 0.675164 |
| PK_Bayesian_DQA1_Trough_Matrix | 0.701240 | 0.730251 | 0.687990 | 0.715631 | 0.712231 | 0.677845 |
| AS_Uveitis_4Quadrant_Concordance | 0.681259 | 0.710351 | 0.672855 | 0.690510 | 0.685507 | 0.644325 |
| Purinergic_AFK_Collapse_Plate | 0.653503 | 0.699439 | 0.648128 | 0.683567 | 0.671910 | 0.669075 |

### 5.4 Spherical triangle closure

| Dimension | triangles_checked | triangles_closed | min_geodesic_slack_rad |
| --- | --- | --- | --- |
| 256d | 336 | 336 | 0.570789 |
| 512d | 336 | 336 | 0.586055 |
| 768d | 336 | 336 | 0.588750 |

### 5.5 Self-critical interpretation

The triangle audit checks the geodesic triangle inequality on the unit sphere using `acos` of cosine similarity: for each image, cell centroid, and anchor text document, the receipt tests whether `d(image,text) + d(text,cell) - d(image,cell)` is nonnegative. All `336` triangles close in each shell, and the minimum slack is `0.570789` rad at `256d`, `0.586055` rad at `512d`, and `0.588750` rad at `768d`. This is a numerical and geometric consistency check, not evidence that the biological associations are causal. The image-cell cosines are moderate, with the observed minimum `0.641209` at `768d` (`PK_Bayesian_DQA1_Trough_Matrix` versus `Anchor_Ribosomal_Stress`) and the observed maximum `0.779921` at `256d` (`PDB_5YOY_vs_3WD5_SideBySide` versus `GSE178833_B27pos_All`). Image-text cosines range from `0.652933` at `768d` (`PDB_5YOY_Golimumab_TNF` versus `FDA_BLA125433_SEC_5_2`) to `0.818241` at `256d` (`FDA_NDC_57894_350_01_BoxedWarning` versus `PMID_39089836`).

## 6. Study 4: CellGemma-E4B Stage-2 counterfactual trajectories

Receipt: `study4_cellgemma_counterfactual_audit.json`.

| Field | Value |
| --- | --- |
| study | STUDY4_CELLGEMMA_E4B_STAGE2_TO_EMBEDDINGGEMMA_COUNTERFACTUAL_AUDIT |
| model | google/embeddinggemma-biomed |
| counterfactual_generator | CellGemma-E4B_Stage2_ExpressionDecoder_18238_genes |
| n_b27pos_ocular_cells | 400 |
| n_ctrl_aqh_cells | 580 |

| Dimension | Arm | mean_cos_dist_to_Ctrl_AqH | W1_to_Ctrl_AqH | D_KS_to_Ctrl_AqH | mean_cos_dist_to_Stress_Manifold | mean_cos_sim_to_Stress_Manifold | W1_stress_shift_vs_Baseline | D_KS_stress_shift_vs_Baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256d | Baseline_Untreated_B27pos | 0.218675 | 0.143134 | 0.971638 | 0.340947 | 0.659053 | 0.000000 | 0.000000 |
| 256d | Arm_A_TNF_Blockade_Solo | 0.270316 | 0.194775 | 0.989655 | 0.350395 | 0.649605 | 0.009553 | 0.257500 |
| 256d | Arm_B_TNF_Plus_50pct_MTX_StepDown | 0.269209 | 0.193668 | 0.989655 | 0.353683 | 0.646317 | 0.012744 | 0.342500 |
| 256d | Arm_C_TNF_Plus_Full_MTX_Pulse | 0.271706 | 0.196165 | 0.989052 | 0.357140 | 0.642860 | 0.016193 | 0.405000 |
| 512d | Baseline_Untreated_B27pos | 0.236035 | 0.150528 | 0.973362 | 0.356347 | 0.643653 | 0.000000 | 0.000000 |
| 512d | Arm_A_TNF_Blockade_Solo | 0.293554 | 0.208046 | 0.992328 | 0.370438 | 0.629562 | 0.014090 | 0.372500 |
| 512d | Arm_B_TNF_Plus_50pct_MTX_StepDown | 0.292387 | 0.206879 | 0.989828 | 0.373592 | 0.626408 | 0.017245 | 0.442500 |
| 512d | Arm_C_TNF_Plus_Full_MTX_Pulse | 0.295858 | 0.210351 | 0.990776 | 0.377594 | 0.622406 | 0.021246 | 0.505000 |
| 768d | Baseline_Untreated_B27pos | 0.240689 | 0.152160 | 0.973362 | 0.362915 | 0.637085 | 0.000000 | 0.000000 |
| 768d | Arm_A_TNF_Blockade_Solo | 0.302160 | 0.213631 | 0.991552 | 0.378095 | 0.621905 | 0.015180 | 0.407500 |
| 768d | Arm_B_TNF_Plus_50pct_MTX_StepDown | 0.301139 | 0.212611 | 0.990776 | 0.381263 | 0.618737 | 0.018348 | 0.465000 |
| 768d | Arm_C_TNF_Plus_Full_MTX_Pulse | 0.304419 | 0.215890 | 0.990776 | 0.384924 | 0.615076 | 0.022009 | 0.525000 |

### 6.1 Self-critical interpretation

The stress-manifold shift is ordered `Baseline < Arm A < Arm B < Arm C` in every shell. At `256d`, `W1_stress_shift_vs_Baseline` rises from `0.000000` to `0.009553`, `0.012744`, and `0.016193`; at `512d` it rises from `0.000000` to `0.014090`, `0.017245`, and `0.021246`; at `768d` it rises from `0.000000` to `0.015180`, `0.018348`, and `0.022009`. The corresponding `D_KS_stress_shift_vs_Baseline` values are `0.257500`, `0.342500`, `0.405000` at `256d`; `0.372500`, `0.442500`, `0.505000` at `512d`; and `0.407500`, `0.465000`, `0.525000` at `768d`. Arm C therefore moves the population farthest toward the stress anchor and farthest from the control AqH centroid. Arm A and Arm B are close on control distance, with Arm A slightly farther from control than Arm B in all three shells (`0.270316` versus `0.269209` at `256d`, `0.293554` versus `0.292387` at `512d`, `0.302160` versus `0.301139` at `768d`), while Arm B has the larger stress shift. The interpretation is limited by the counterfactual construction: `CellGemma-E4B` Stage-2 log-fold-change vectors are applied in `log1p` space to `400` B27pos ocular cells and `580` control AqH cells, the stress manifold is a text anchor, and the arms are computational perturbations without wet-lab or clinical validation.

## 7. Week-16 pharmacokinetic clearance sensitivity

Receipt: `pk_clearance_sensitivity_week16.json`.

| Field | Value |
| --- | --- |
| audit | IV_GOLIMUMAB_WEEK16_PK_CLEARANCE_SENSITIVITY_50PCT_MTX_STEPDOWN |
| baseline_week8_trough_ug_ml | 1.50 |
| dosing_interval_days | 56 |
| fda_bla125433_half_life_days | 14.0 |
| calibrated_dose_over_vd_ug_ml | 22.500000 |

### 7.1 Deterministic scenarios

| cl_increase_pct | new_half_life_days | week16_trough_det_ug_ml | new_steady_state_ug_ml |
| --- | --- | --- | --- |
| 0.000000 | 14.000000 | 1.500000 | 1.500000 |
| 9.000000 | 12.844037 | 1.168747 | 1.151790 |
| 15.000000 | 12.173913 | 0.989631 | 0.967681 |
| 20.000000 | 11.666667 | 0.861524 | 0.837751 |
| 25.000000 | 11.200000 | 0.750000 | 0.725806 |
| 30.000000 | 10.769231 | 0.652913 | 0.629224 |

### 7.2 Monte Carlo 50,000 draws at CV 18 percent

| cl_increase_pct | p05 | median | p95 | P_lt_0_70 | P_lt_1_00 |
| --- | --- | --- | --- | --- | --- |
| 0.000000 | 0.586201 | 1.495748 | 3.037621 | 0.087540 | 0.223200 |
| 9.000000 | 0.413709 | 1.170682 | 2.513988 | 0.194380 | 0.389680 |
| 15.000000 | 0.331760 | 0.985320 | 2.208051 | 0.288460 | 0.511020 |
| 20.000000 | 0.277812 | 0.861941 | 2.000111 | 0.366600 | 0.600480 |
| 25.000000 | 0.228445 | 0.747677 | 1.813109 | 0.456380 | 0.686660 |
| 30.000000 | 0.191232 | 0.654976 | 1.632401 | 0.541040 | 0.755800 |

### 7.3 Monte Carlo 50,000 draws at CV 25 percent

| cl_increase_pct | p05 | median | p95 | P_lt_0_70 | P_lt_1_00 |
| --- | --- | --- | --- | --- | --- |
| 0.000000 | 0.374505 | 1.481792 | 3.755111 | 0.164420 | 0.291760 |
| 9.000000 | 0.254590 | 1.166613 | 3.205280 | 0.265200 | 0.419740 |
| 15.000000 | 0.203818 | 0.987663 | 2.870211 | 0.336380 | 0.506220 |
| 20.000000 | 0.162376 | 0.864153 | 2.594301 | 0.402680 | 0.573540 |
| 25.000000 | 0.132340 | 0.747193 | 2.372356 | 0.469300 | 0.639480 |
| 30.000000 | 0.106627 | 0.651254 | 2.163441 | 0.532200 | 0.697200 |

### 7.4 Self-critical interpretation

The deterministic Week-16 trough falls below `1.00` ug/mL at a `15%` clearance increase (`0.989631`) and below `0.70` ug/mL at a `30%` clearance increase (`0.652913`). Half-life falls from `14.000000` days at `0%` to `10.769231` days at `30%`, and the new steady-state trough falls from `1.500000` to `0.629224` ug/mL over the same range. The `50,000`-draw Monte Carlo distributions widen with clearance increase and with `CV25pct` relative to `CV18pct`: at `0%` clearance increase, `CV18pct` gives `p05` `0.586201`, `median` `1.495748`, `p95` `3.037621`, `P_lt_0_70` `0.087540`, and `P_lt_1_00` `0.223200`; `CV25pct` gives `p05` `0.374505`, `median` `1.481792`, `p95` `3.755111`, `P_lt_0_70` `0.164420`, and `P_lt_1_00` `0.291760`. At `30%` clearance increase, `CV18pct` gives `P_lt_0_70` `0.541040` and `P_lt_1_00` `0.755800`, while `CV25pct` gives `P_lt_0_70` `0.532200` and `P_lt_1_00` `0.697200`; the `P_lt_0_70` value is slightly lower under `CV25pct` at this scenario because the lognormal tail shape and deterministic seed affect the threshold crossing even though the `p05` tail is lower (`0.106627` versus `0.191232`) and the `p95` tail is higher (`2.163441` versus `1.632401`). The model is a one-compartment linear decay calibrated to a Week-8 trough of `1.50` ug/mL with a `56`-day dosing interval, a `14.0`-day label half-life, and lognormal inter-occasion clearance variability. It is a stress test, not a fitted population pharmacokinetic model, and it does not model anti-drug antibodies, target-mediated disposition, body weight, or adherence.

## 8. Live loopback FE statutory check

Receipt: `fe_8058_ca_statutory_live_check.json`.

| Field | Value |
| --- | --- |
| service | embeddinggemma_biomed_fe |
| bind | 127.0.0.1:8058 |
| backend | mi50 |
| device | 4 |
| ca_statutory_headers_enabled | true |
| healthz_status | 200 |
| mrl_128_rejection_http_status | 400 |
| kolmogorov_audit_http_status | 200 |
| clean_shutdown_status | 200 |
| overall_status | PASS |

### 8.1 Verified HTTP headers

| Header | Value |
| --- | --- |
| X-CA-AB3030-Human-Review-Required | true |
| X-CA-AB489-Licensed-Practitioner | false |
| X-CA-SB1120-Autonomous-Denial-Prohibited | true |
| X-CA-NonHuman-Automated-System | true |
| X-CA-EO-N16-26-Audit-Mode | offline-local-127.0.0.1 |
| X-Federal-EO-14363-Genesis-Provenance | verified |

### 8.2 Healthz body

| Field | Value |
| --- | --- |
| status | ok |
| model | google/embeddinggemma-biomed |
| trained_mrl_shells | [768, 512, 256] |
| untrained_mrl_rejected | [128] |
| fp16_activations_banned | true |
| cpu_neural_fallback_banned | true |
| audio_tower_stripped | true |
| vision_enabled | true |
| canonical_genes | 18080 |
| ca_statutory_headers | true |
| loopback_only | true |

### 8.3 MRL 128 rejection and Kolmogorov audit sample

Untrained dimension rejection HTTP status: `400`. Rejection body error: `untrained_matryoshka_dim`. Allowed dimensions: `[768, 512, 256]`.

| Kolmogorov sample field | Value |
| --- | --- |
| n_a | 4 |
| n_b | 4 |
| d_ks | 0.25 |
| ks_p_asymp | 0.9968756885 |
| w1_distance | 0.01 |

### 8.4 Self-critical interpretation

The live check confirms that the service binds only to `127.0.0.1:8058`, reports trained Matryoshka shells `[768, 512, 256]`, rejects untrained dimension `128` with HTTP `400` and structured error `untrained_matryoshka_dim`, serves `/healthz` and `/v1/kolmogorov_audit` with HTTP `200`, emits all six California statutory and Federal provenance headers, and shuts down cleanly with HTTP `200`. The `healthz_body` also records `canonical_genes: 18080`, `fp16_activations_banned: true`, `cpu_neural_fallback_banned: true`, `audio_tower_stripped: true`, `vision_enabled: true`, `ca_statutory_headers: true`, and `loopback_only: true`. This is a point-in-time loopback verification, not a substitute for a full security assessment, load test, or clinical validation.

## 9. Cross-cutting limitations and Edition A hygiene

The receipts establish strong numerical parity and reproducible computational pipelines, but they do not establish clinical utility. The main limitations are: cosine parity rather than elementwise bit equality in Gate-0; descriptive `R2` without permutation p-values and small donor counts in Study 1; zero-inflated gene means and the `1e-6` denominator floor in the `GRK2`-to-`ADORA2A` ratio; lexical-anchoring sensitivity in Study 2; geometric consistency rather than biological validation in Study 3; decoder-derived counterfactual perturbations without wet-lab validation in Study 4; and a one-compartment linear stress model in the Week-16 pharmacokinetic audit.

Edition A hygiene: this synthesis contains zero personal names, zero clinic or hospital identifiers, zero exclamation marks, zero standalone horizontal dividers, and zero host filesystem paths. The accompanying `csw_upload_manifest.json` is duplicate-key-free JSON and records each receipt with relative filename, byte size, SHA-512 digest, `study_id`, and `zero_pii_verified: true`.

## 10. Edition A.1 (`v1.0.1-edition-a1-kolmogorov-dumitrescu`) Executed 6-Gate Silicon Remediation Appendix

All original Edition A receipts above are preserved verbatim for full scientific disclosure. Following two independent Google Labs Co-Scientist Workbench adversarial audits, six bare-metal remediation gates (`[FIX-1]` through `[FIX-6]`) were implemented in pure `C++17` (`src/eg_edition_a1_remediation.hpp`, `src/eg_edition_a1_silicon_runner.cpp`, `tools/eg_edition_a1_kolmogorov_dumitrescu_remediation.cpp`) and executed end-to-end across `5x AMD MI50 gfx906 FP32` (`16/16` zero-scratch kernels) and standalone `3x Tenstorrent Blackhole P150A` on-die Tensix L1 SRAM (`[87.5625, 87.5625, 91.1250] MiB = 266.250 MiB`, `0 B` external GDDR6 weights, `0` CPU neural ops, `nan = 0`, `AER_TOTAL = 0`).

### 10.1 `[FIX-1]` Direct `3x P150A` vs `5x MI50` Tail Topology & `24L` `ffn_gate`/`ffn_up` Promotion (`HLUT6` to `WHT128-Q8`)

Receipt: `edition_a_public/edition_a1_hlut4_tail_parity_p150a_vs_mi50.json`. Direct evaluation on `n = 716` multimodal vectors (`61` B27+ AqH Tregs + `610` UMI-thinned JIA SF Tregs + `10` centroids + `28` regulatory texts + `7` vision plates) refuted cone-aligned quantization bias (`cone_aligned_error_energy_ratio = 0.01236` combined, `6.5x` below the `0.08` gate) while detecting `2/28` near-tie Study 2 flips under baseline `WHT128-HLUT6` FFN weights. Promoting `blk.0..23.ffn_gate.weight` and `blk.0..23.ffn_up.weight` from `WHT128-HLUT6` to `WHT128-Q8` (`206.59 MiB` to `220.09 MiB` packed compute graph: `138.88 MiB` text + `81.22 MiB` vision; `565,121,600 B` = `538.94 MiB` unsplit `8,192 B` DMA-aligned `.safetensors`) fits inside the exact `266.250 MiB` `3x P150A` L1 SRAM ceiling (`0 B` GDDR6) and achieves:

| Cohort (`n`) | Pre-Promo (`HLUT6`) `min_cos` | Post-Promo (`Q8-FFN`) `min_cos` | Post-Promo `cone_ratio` | Cross-Cohort / Doc / Vision Flips |
| --- | --- | --- | --- | --- |
| Gate-0 (`768d / 512d / 256d` vs `P150A BF16 L1`) | `0.9974332 / 0.9975723 / 0.9978781` | `0.9996128 / 0.9996405 / 0.9996903` | — | `0` |
| Study 2 Unchunked Regulatory Docs (`28`) | `0.9993783` (`2` flips) | `0.9998078` (`1.123 deg`) | `0.0115388` | `0 / 28` |
| Study 3 Multimodal Plates (`7`, `16L HLUT4` vision + `P150A Q8-FFN`) | `0.9924689` (`0` flips) | `0.9935263` (`6.523 deg`) | `0.0355326` | `0 / 7` |
| Single-Cell Cohort + Centroids (`681`) | `0.9943562` (`125` intra swaps) | `0.9976690` (`3.913 deg`) | `0.0173775` | `0 / 681` cross-cohort; `0 / 10` centroids (`77` intra-cluster sister swaps, median FP32 margin `0.000767`) |

### 10.2 `[FIX-2]` & `[FIX-6]` Study 1 Vector Accounting, Raw `NPM1` Resolution, UMI Depth Thinning & GEO `Q_batch` Projection

Receipt: `edition_a_public/edition_a1_study1_depth_batch_npm1_audit.json`. Vector accounting is reconciled strictly as `225,113` biological cells plus `2` synthetic text anchors (`225,115` total vectors; `59,105` `3x P150A` + `166,010` `5x MI50`). Direct Ensembl/alias resolution (`ENSG00000181163` / `B23` / `NPM` -> `NPM1`) recovers `NPM1 = 1.7292` (`77.05%` non-zero) in `B27pos_AqH` (`n = 61`), `2.0967` (`91.18%`) in `B27neg_AqH` (`n = 34`), `1.9436` (`89.47%`) in `AXI_PBMC` (`n = 57`), and `2.0350` (`95.74%`) in `JIA_SF` (`n = 610`). Exact binomial UMI downsampling of the `610` `JIA_SF` Tregs (median `6,843` UMI) to `p = 0.429` (median `2,033` UMI) retains `58 / 610` (`9.51%`) `ADORA2A+` cells (`P(0/61) = 0.002255`), and empirical `p = 0.347` (median `1,633` UMI) retains `46 / 610` (`7.54%`, `P(0/61) = 0.008373`), against `0 / 61` in `B27pos_AqH` (Clopper-Pearson `95%` upper bound `4.7924%`, `99%` upper bound `7.2715%`). Within-study GEO nuisance projection `Q_batch` preserves `B27pos_AqH` vs `JIA_SF` separation (`radial_W1`: `0.111133` -> `0.097404` -> `0.026404`, `p = 9.61e-13`) and intra-AqH `B27+` vs `B27-` separation (`W1 = 0.032218`, `p = 2.05e-08`), while `B27pos_AqH` vs `AXI_PBMC` sits at `W1 = 0.011787` (`p = 0.742`).

### 10.3 `[FIX-3]` Study 2 `K = 8` Dumitrescu MGS Orthogonalization `P_perp` & Exact DP Wilcoxon

Receipt: `edition_a_public/edition_a1_study2_all_framings_and_ortho_k8.json`. All `28` per-document deltas are serialized across all `5` original framings, `K = 8` risk-balanced paraphrase pairs, and `K = 8` label-swapped null pairs. Projecting out the `rank = 9` nuisance framing/length basis `Q_frame,len` via Dumitrescu Modified Gram-Schmidt `P_perp = I - Q Q^T` eliminates null-prompt bias from `0.038034` to `9.400e-17` (`MI50 FP32`) and from `0.039011` to `7.366e-17` (`3x P150A Q8-FFN`). Under `P_perp`, the full `n = 28` corpus is neutral (`MI50`: `13/28`, mean `-0.000925`, `99%` CI `[-0.003266, +0.001167]`, exact DP Wilcoxon `W = 165`, `p = 0.3989`; `3x P150A Q8-FFN`: `15/28`, mean `-0.000633`, `99%` CI `[-0.002997, +0.001471]`, `W = 180`, `p = 0.6136`). Crucially, statutory `21 CFR § 201.57(c)(1)` `FDA BLA 125433` Boxed Warning and Section 5.2 concomitant-immunosuppressant hazard sections—which dense bi-encoder lexical co-occurrence without negation previously inverted (`0/6`, `-0.046530`)—recover positive `H2` polarity under `P_perp` (`5/6 H2`, `+0.003053` `MI50` / `+0.003378` `P150A Q8-FFN`), while `LabCorp` bulletins hold `2/2 H2`.

### 10.4 `[FIX-4]` Study 3 `FP64` Double-Centering, Regularized ZCA Whitening & Fenced `7x12` Negative Control

Receipt: `edition_a_public/edition_a1_study3_whitened_768d.json`. Exported `768d` raw and whitened vectors demonstrate pooled `SV1` anisotropic cone compression from `0.752698` (raw) to `0.255219` (double-centered) to `0.147427` (ZCA `lambda = 0.01`). Double-centered `7x4` Image-to-Text retrieval hits `3/4` Top-1 with exact `7-factorial = 5,040` row-permutation `p = 0.002381` (`MI50`) and `p = 0.003571` (`3x P150A Q8-FFN`), placing `FDA_BoxedWarning` -> `FDA_SEC_5_2` at `#1/4` (`+0.04950` `MI50` / `+0.04990` `P150A`). Unmediated `7x12` Image-to-Cell retrieval is formally fenced as `gate3b_unmediated_image_cell_negative_control` (`FENCED_NEGATIVE_CONTROL`; hub count drops `5/7` to `0/7` after centering), with cross-modal linkage bridged strictly through two-hop text mediation.

### 10.5 `[FIX-5]` Study 4 On-Manifold `CP10K` Perturbation, Non-Gemma `FP64` SVD-16 Baseline & 4-Gate RK4 Washout PK

Receipt: `edition_a_public/edition_a1_study4_onmanifold_and_pk4gate.json`. Replacing off-manifold LFC addition with library-renormalized `CP10K` rank-16 HVG tangent perturbation plus an independent non-Gemma `FP64` SVD-16 evaluator establishes concordant monotonic ordering `Arm A < Arm B < Arm C` across both evaluators (`FP64` SVD-16 `W1` to `Ctrl_AqH`: `15.8565` baseline -> `Arm A 15.7789 < Arm B 15.7821 < Arm C 15.7919`; on-manifold `EmbeddingGemma 768d` `W1`: `Arm A 0.161259 < Arm B 0.162303 < Arm C 0.163172`; stress shift `-0.006584 / -0.007891 / -0.008198`, correcting the earlier §6.1 sign inversion). The `4`-gate (`Weeks 8, 16, 24, 32`) `FP64` RK4 `2`-compartment plus `20%` QSS-TMDD plus `3.1`-week RBC `MTX-PG3-5` exponential washout solver (evaluating both median-preserving `mu = 0` and mean-preserving `mu = -0.5 sigma^2` lognormal `CL` across `50,000` draws) yields deterministic troughs from `1.500 ug/mL` Week-8 baseline of `1.318 -> 1.176 -> 1.145 ug/mL` (`Q6W = 2.644`) at the FDA `+9.89%` CL delta and `1.233 -> 1.039 -> 0.998 ug/mL` at `+15%` CL (`35%` TMDD = `0.941`, `+1.5x` TNF flare = `0.836`, `Q6W` rescue = `2.375 / 2.184 ug/mL`).



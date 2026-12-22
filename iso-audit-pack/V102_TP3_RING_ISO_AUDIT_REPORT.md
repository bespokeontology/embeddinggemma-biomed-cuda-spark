# Independent Bare-Metal Systems, Visual Telemetry, and ISO / California Statutory Audit Report

**Subject:** `EmbeddingGemma-Biomed-WHT128-HLUT4` Edition A.1 Ring Upgrade (`v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu`)

**Audit Scope:** Independent read-only systems, visual telemetry, configuration, source, receipt, stack-hardening, Zero-PII public-boundary, and California statutory verification of the `3x Tenstorrent Blackhole P150A` `FABRIC_1D_RING` (`num_links = 4`) release inside the public audit tree.

**Audit Posture:** Hardware-exclusion compliant. The accelerator hardware was owned by the live `:8042` service during this audit; no GPU binary, Tenstorrent accelerator binary, or device-opening inference executable was launched. All executed verification was CPU-only, and all accelerator claims were cross-checked against on-disk source, configuration, receipts, and the rendered telemetry artifact.

**Zero-PII Boundary:** This report is authored inside the public `iso-audit-pack/` tree and contains no clinical PHI, no private clinical vault path, no host or user identifier, no absolute host path, no secret, and no wall-power currency expression. The report follows the `iso_release_gate` Layer 6 lexical contract: zero exclamation marks, zero dollar signs, zero standalone horizontal dividers, and zero absolute host paths.

## 1. Evidence Inventory and Verification Method

The audit examined the following public and source artifacts using direct file reads, static source inspection, binary symbol inspection, PNG chunk parsing, PDF object inspection, JSON receipt cross-checks, and CPU-only gate execution under a stock `8 MiB` stack limit:

| Evidence Class | Artifact |
| :--- | :--- |
| Ring mesh descriptor | `config/p150_x3_mesh_graph_descriptor.textproto` |
| Accelerator encoder source | `src/tt_blackhole_l1_sram_encoder.cpp` |
| CPU reference encoder source | `src/eg_cpu_fp32_encoder.cpp` |
| Tokenizer source and header | `src/eg_tokenizer.cpp`, `src/eg_tokenizer.hpp` |
| Stack-hardened verifier sources | `tools/iso_release_gate.cpp`, `src/eg_zero_pii_verifier.cpp`, `tools/ernie55_sanitize_session.cpp` |
| Telemetry artifact | `iso-audit-pack/artifacts/embeddinggemma_biomed_wave1_telemetry.png` |
| Conformance PDF | `iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf` |
| SB 942 provenance vector | `iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg` |
| Ring A/B receipt | `iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json` |
| Gate-0 metrology receipt | `receipts/gate0_iso5725_metrology.json` |
| Live `:8058` statutory receipt | `receipts/fe_8058_ca_statutory_live_check.json` |
| Kolmogorov-Cramer-Dumitrescu receipt | `iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json` |
| Sub-ISA invariant receipt | `iso-audit-pack/receipts/sub_isa_invariant_receipt.json` |
| Edition A.1 remediation receipt | `iso-audit-pack/receipts/edition_a1_remediation_gates_receipt.json` |
| Code-guard receipt | `iso-audit-pack/receipts/eg_code_guards_receipt.json` |
| SB 942 offline receipt | `iso-audit-pack/receipts/sb942_offline_verify_receipt.json` |
| California conformity receipt | `iso-audit-pack/receipts/california_statutory_conformity_receipt.json` |
| Public Study 1 and Study 3 receipts | `edition_a_public/study1_single_cell_225113_audit.json`, `edition_a_public/study3_crossmodal_triangulation.json` |
| Public standalone P150A receipt | `edition_a_public/p150a_standalone_l1_sram_study2_receipt.json` |
| Public Round-2 closure and re-adjudication | `edition_a_public/edition_a1_round2_closure_report.md`, `edition_a_public/edition_a1_round2_readjudication.md` |

## 2. Native Visual Telemetry Read-Back (`DeepSeek-ViT`)

### 2.1 Artifact Identity and PNG Structure

| Property | Verified Value |
| :--- | :--- |
| Path | `iso-audit-pack/artifacts/embeddinggemma_biomed_wave1_telemetry.png` |
| Dimensions | `800 x 480` pixels |
| Bit depth and color type | `8`-bit RGB (`color type 2`), non-interlaced |
| File size | `1,152,633` bytes |
| SHA-512 | `e08ae902a48f7cc11f73935536ab29c19ab026e6e8f5f2670a59c3badb1ad82627cd97986054863d2be8579e5e9902542560bcacb0268147784a14884c07944f` |
| SHA-256 | `9a5031a2db27a8889bf55949ce582bf3560ec7b0a11f0e39f8255262e0f35768` |
| Chunk sequence | `IHDR` (`13` bytes), `IDAT` (`1,152,576` bytes), `IEND` (`0` bytes) |
| Ancillary chunks | `0` text, time, gamma, profile, or other ancillary chunks |
| CRC-32 verification | `IHDR`, `IDAT`, and `IEND` chunk CRCs all verified |
| Decompressed scanline stream | `1,152,480` bytes, exactly `480` rows of `1 + 800 x 3` bytes |
| Release-gate PNG audit | `iso_release_gate` Layer 8 accepted the file with `0` disallowed chunks |

The chunk stream is exactly `IHDR` then `IDAT` then `IEND`, with no trailing bytes after `IEND`. This is the receipt-parsed, text-chunk-free telemetry contract required for public Zero-PII publication.

### 2.2 Visual Read-Back Transcript

The rendered image was inspected directly through the native vision read-back path. The rendered text and panel contents were:

```text
EMBEDDINGGEMMA-BIOMED V1.0.2 RING (SB-M5-P3-224G)
3X P150A FABRIC_1D_RING 4.8 TBPS K3 (NUM_LINKS=4) + 5X MI50 FP32 | FIPS 205

GATE-0 ISO 5725-2 RING CROSS-SILICON COSINE PARITY
MI50 FP32 768D       [bar]  1.0000000
P150A RING BF16      [bar]  0.9999171
P150A RING Q8-FFN    [bar]  0.9996600
P150A STANDALONE     [bar]  0.9999785

STUDY 1: 225,113-CELL / 1.18B-TOKEN SPLIT-SILICON AUDIT
CELLS 225113 | TOKENS 1179033502 | WALL 13351.8 S
3X P150A L1: 59105 CELLS / 378272000 TOKENS
5X MI50 FP32: 166010 CELLS / 800761502 TOKENS
COMBINED 88306 TOK/S | NAN/INF 0 | 8192 NORM 1.0000000

STANDALONE P150A L1 + PROVENANCE LEDGER
P150A GDDR6 0 B | GPU VRAM 0 B | PARITY 0.9999785
GEODESIC TRIANGLES 336/336 | SUB-ISA 9/9 | CA 17/17
29,792 B FIPS 205 | 565,121,600 B Q8-FFN | RING DIFFS 0 | 8 MIB STACK SAFE
BESPOKE ONTOLOGY (THE KITCHEN) | RECEIPT-PARSED IHDR/IDAT/IEND-ONLY PNG
```

### 2.3 Panel-by-Panel Verification

| Rendered Element | Visual Read-Back | Receipt Cross-Check | Verdict |
| :--- | :--- | :--- | :--- |
| Headline | `EMBEDDINGGEMMA-BIOMED V1.0.2 RING (SB-M5-P3-224G)` | Release tag `v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu` | Match |
| Subtitle | `3X P150A FABRIC_1D_RING 4.8 TBPS K3 (NUM_LINKS=4) + 5X MI50 FP32 | FIPS 205` | Ring receipt `fabric_config`, `num_links = 4`, `4.8 Tbps` `K_3` | Match |
| Gate-0 panel title | `GATE-0 ISO 5725-2 RING CROSS-SILICON COSINE PARITY` | `receipts/gate0_iso5725_metrology.json` | Match |
| Bar 1 | `MI50 FP32 768D` = `1.0000000` | `epyc_fp32_vs_mi50_fp32_text_min_cos.768 = 1.0000000` | Match |
| Bar 2 | `P150A RING BF16` = `0.9999171` | `epyc_fp32_vs_p150a_bf16_l1_min_cos.256 = 0.9999171` | Match |
| Bar 3 | `P150A RING Q8-FFN` = `0.9996600` | `epyc_fp32_vs_p150a_hlut4_l1_min_cos.256 = 0.9996600` | Match |
| Bar 4 | `P150A STANDALONE` = `0.9999785` | `cross_silicon_min_cos_vs_mi50_fp32.256d = 0.9999785` | Match |
| Study-1 headline | `STUDY 1: 225,113-CELL / 1.18B-TOKEN SPLIT-SILICON AUDIT` | `total_cells = 225113`, total tokens `1,179,033,502` | Match |
| Study-1 line 1 | `CELLS 225113 | TOKENS 1179033502 | WALL 13351.8 S` | `225113`, `1,179,033,502`, `13351.750392 s` | Match |
| Study-1 line 2 | `3X P150A L1: 59105 CELLS / 378272000 TOKENS` | `p150a_cells_embedded = 59105`, `p150a_tokens_embedded = 378272000` | Match |
| Study-1 line 3 | `5X MI50 FP32: 166010 CELLS / 800761502 TOKENS` | `mi50_cells_embedded = 166010`, `mi50_tokens_embedded = 800761502` | Match |
| Study-1 line 4 | `COMBINED 88306 TOK/S | NAN/INF 0 | 8192 NORM 1.0000000` | `1,179,033,502 / 13351.750392 = 88305.538`, rounded to `88306`; `total_nan_inf = 0`; `stress_8192_norm768 = 1.0000000` | Match |
| Standalone line 1 | `P150A GDDR6 0 B | GPU VRAM 0 B | PARITY 0.9999785` | `p150a_gddr6_weight_bytes = 0`, `gpu_vram_bytes = 0`, `256d = 0.9999785` | Match |
| Standalone line 2 | `GEODESIC TRIANGLES 336/336 | SUB-ISA 9/9 | CA 17/17` | Study-3 closure `336/336`; Sub-ISA `9/9`; California receipt `17/17` | Match |
| Standalone line 3 | `29,792 B FIPS 205 | 565,121,600 B Q8-FFN | RING DIFFS 0 | 8 MIB STACK SAFE` | FIPS 205 signature `29,792 B`; safetensors `565,121,600 B`; Ring bit diffs `0`; stack verification | Match |
| Footer | `BESPOKE ONTOLOGY (THE KITCHEN) | RECEIPT-PARSED IHDR/IDAT/IEND-ONLY PNG` | Attribution and PNG contract | Match |

The `225,113` biological cell headline and the split-silicon lines `59105 + 166010 = 225115` are reconciled by Edition A.1 `[FIX-6]`: `225,113` biological single cells plus `2` synthetic text anchors equals `225,115` embedded vectors. The headline reports the biological cell count, while the split-silicon lines include the two anchors. The `1.18B` token total is the exact sum `378,272,000 + 800,761,502 = 1,179,033,502`.

### 2.4 Layout and Overlap Verification

The rendered plate was inspected for glyph collision, clipping, and panel overlap. No text overlap was observed. The deterministic `800 x 480` layout places the headline at `y = 24`, subtitle at `y = 46`, panel 1 at `y = 72..212`, panel 2 at `y = 220..338`, and panel 3 at `y = 346..454`. Within each panel, the 5x7 glyph rows occupy disjoint vertical bands with at least `4` pixels of clearance between adjacent text lines, and all right-aligned numeric values terminate before the panel border. The four parity bars are rendered with distinct colors and non-overlapping labels, numeric read-outs, and bar tracks. No clipped characters, no overwritten text, and no boundary collisions were found.

## 3. Configuration, Source, and Receipt Cross-Verification

### 3.1 Ring Mesh Graph Descriptor

`config/p150_x3_mesh_graph_descriptor.textproto` defines mesh descriptor `M0` with `arch: BLACKHOLE`, `device_topology { dims: [ 1, 3 ] dim_types: [ LINE, RING ] }`, `host_topology { dims: [ 1, 1 ] }`, and `channels { count: 4 policy: RELAXED }`. The file header documents the physical `6x 800G QSFP-DD` `K_3` triangle with `24/24` `400G` Ethernet endpoints up, `4.8 Tbps` aggregate, and `1.6 Tbps` per edge.

| Descriptor Field | Verified Value |
| :--- | :--- |
| Mesh name | `M0` |
| Architecture | `BLACKHOLE` |
| Device dimensions | `[ 1, 3 ]` |
| Device dimension types | `[ LINE, RING ]` |
| Host topology | `[ 1, 1 ]` |
| Channels | `count: 4`, `policy: RELAXED` |
| Top-level instance | `mesh { mesh_descriptor: "M0" mesh_id: 0 }` |

### 3.2 Accelerator Encoder Source Verification

`src/tt_blackhole_l1_sram_encoder.cpp` was inspected for the ring upgrade and memory-residency contract:

| Source Contract | Verified Location and Value |
| :--- | :--- |
| Ring fabric default | `use_ring_fabric = true`; `tt::tt_fabric::FabricConfig::FABRIC_1D_RING` |
| Ring CCL topology | `tt::tt_fabric::Topology::Ring`; linear A/B path selects `Topology::Linear` |
| Fabric links | `fabric_num_links = 4u`; passed to `ttnn::all_reduce` and `ttnn::broadcast` |
| Cluster axis | `1` for all four direct `1x3` mesh CCL cases |
| CCL cases | `emb768_m32_l1`, `hid512_m32_l1`, `hid512_m256_l1`, `hid512_m2048_dram` |
| Ring A/B mode | Optional `--fabric-mode linear` controlled comparison path |
| L1 SRAM per-card bytes | `[91,815,936, 91,815,936, 95,551,488]` |
| L1 SRAM per-card MiB | `[87.5625, 87.5625, 91.1250]` |
| L1 SRAM total MiB | `266.2500` |
| Packed text 24-layer bytes | `145,620,992` = `138.8750 MiB` |
| Packed vision 16-layer bytes | `85,163,072` = `81.2178 MiB` |
| Packed multimodal total bytes | `230,784,064` = `220.0928 MiB` |
| GDDR6 weight bytes | `0` |
| CPU neural ops during inference | `0` |
| FIPS 205 / Q8-FFN footer constants | `29,792 B` signature and `565,121,600 B` safetensors |

The exact binary-unit arithmetic was independently recomputed: `91,815,936 / 1,048,576 = 87.5625`, `95,551,488 / 1,048,576 = 91.125`, `(91,815,936 + 91,815,936 + 95,551,488) / 1,048,576 = 266.25`, `145,620,992 / 1,048,576 = 138.875`, `85,163,072 / 1,048,576 = 81.217834`, and `230,784,064 / 1,048,576 = 220.092834`. The packed weights fit strictly inside the `266.2500 MiB` on-die L1 budget with `0 B` external GDDR6 weight residency.

### 3.3 Controlled `FABRIC_1D` vs `FABRIC_1D_RING` A/B Parity

The controlled A/B run in `iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json` compared `FabricConfig::FABRIC_1D` (`Topology::Linear`) against `FabricConfig::FABRIC_1D_RING` (`Topology::Ring`), both at `num_links = 4` and `cluster_axis = 1`.

| `1x3` Mesh CCL Shape | Memory | Iters | Linear `all_reduce` (`us`) | Ring `all_reduce` (`us`) | Linear `broadcast` (`us`) | Ring `broadcast` (`us`) | Bit Diffs | Max Abs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `emb768_m32_l1` (`32 x 768`) | `L1` | `60` | `67.88795` | `70.1518` | `24.791217` | `25.848833` | `0` | `0` |
| `hid512_m32_l1` (`32 x 512`) | `L1` | `60` | `121.461067` | `124.468467` | `25.076067` | `25.762167` | `0` | `0` |
| `hid512_m256_l1` (`256 x 512`) | `L1` | `40` | `125.922` | `124.54845` | `28.390275` | `25.83305` | `0` | `0` |
| `hid512_m2048_dram` (`2048 x 512`) | `DRAM` | `20` | `194.37415` | `194.20985` | `65.8418` | `65.7762` | `0` | `0` |

All four shapes report `all_reduce_bit_diffs = 0`, `all_reduce_max_abs = 0`, and `broadcast_bit_diffs = 0`.

| Encoder A/B Field | `FABRIC_1D` (`Topology::Linear`) | `FABRIC_1D_RING` (`Topology::Ring`) | Parity Verdict |
| :--- | :---: | :---: | :---: |
| Fabric config | `FabricConfig::FABRIC_1D` | `FabricConfig::FABRIC_1D_RING` | Expected switch |
| CCL topology | `Topology::Linear` | `Topology::Ring` | Expected switch |
| `num_links` | `4` | `4` | Match |
| `cluster_axis` | `1` | `1` | Match |
| End-to-end `3x P150A` `WHT128-HLUT4+Q8_FFN` L1 SRAM encoder probes | reference byte stream | `cmp` byte-exact | Bit-exact |
| `hlut4_q8ffn_encoder_probes_bit_exact` | n/a | `true` | Pass |
| `hlut4_q8ffn_encoder_bit_diffs` | n/a | `0` | Pass |

The Ring upgrade is therefore bit-exact against the Linear baseline for both collective communication and full encoder embeddings, with measured latency within the expected low-single-digit microsecond range.

### 3.4 Hardware Baseline and Fabric Health

| Baseline Field | Verified Value |
| :--- | :--- |
| PCIe Gen 4 cards | `8/8` at `16.0 GT/s` (`7/8` x16, `41:00.0` x4) |
| 400G Ethernet endpoints | `24/24` up (`6x 800G QSFP-DD` symmetric `K_3` triangle) |
| Aggregate fabric bandwidth | `4.8 Tbps` (`1.6 Tbps` per edge) |
| Fabric config | `FabricConfig::FABRIC_1D_RING` |
| CCL topology | `Topology::Ring` |
| MGD dimension types | `LINE`, `RING` |
| MGD channel count | `4` |
| Link count | `4` |
| AER uncorrected delta | `0` |
| EDAC uncorrectable errors | `0` |
| GCP TPU nodes | `0` |
| GCP queued resources | `0` |
| GCP Cloud Run jobs | `0` |
| GCP GCE VMs | `0` |

### 3.5 Gate-0 `ISO 5725-2:2025` Cross-Silicon Metrology Receipt

`receipts/gate0_iso5725_metrology.json` reports `status = PASS`, model `google/embeddinggemma-biomed`, `golden_single_cell_byte_exact = true`, `mrl_untrained_128_rejected = true`, `fp16_activations_banned = true`, `audio_tower_stripped = true`, `total_nan_inf = 0`, and the following measured values:

| Measurement | `768d` | `512d` | `256d` |
| :--- | :---: | :---: | :---: |
| EPYC FP32 vs MI50 FP32 text `min_cos` | `1.0000000` | `1.0000000` | `1.0000000` |
| EPYC FP32 vs MI50 FP32 vision `cos` | `1.0000000` | `1.0000000` | `1.0000000` |
| EPYC FP32 vs P150A BF16 L1 `min_cos` | `0.9999040` | `0.9999085` | `0.9999171` |
| EPYC FP32 vs P150A WHT128-HLUT4 L1 `min_cos` | `0.9995947` | `0.9996181` | `0.9996600` |

Additional verified fields: `stress_8192_seq_len = 8192`, `stress_8192_mi50_ms = 731.0708720`, `stress_8192_norm768 = 1.0000000`, vision `soft_tokens = 273`, `p150a_bf16_l1_bytes_per_card = [91815936, 91815936, 95551488]`, `p150a_gddr6_weight_bytes = 0`, `p150a_hlut4_packed_bytes = { text_24l: 145620992, vision_16l: 85163072, total: 230784064 }`, `aer_total = 0`, and `edac_ue = 0`.

### 3.6 Live `:8058` California Statutory Header Opt-In Verification

`receipts/fe_8058_ca_statutory_live_check.json` records a loopback-only live check on `127.0.0.1:8058` for release `v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu`:

| Check | Verified Result |
| :--- | :--- |
| Bind host and port | `127.0.0.1:8058`, loopback only |
| Default `--ca-statutory-headers` flag | `false` |
| Default CA headers emitted | `0` |
| Opt-in CA headers on `HTTP 200` | `6` of `6` |
| Opt-in CA headers on `HTTP 400` | `6` of `6` |
| Untrained `MRL = 128` rejection | `HTTP 400` |
| Trained MRL shells | `HTTP 200` for `768`, `512`, `256` |
| Over `8 MiB` content length | `HTTP 413` |
| Kolmogorov audit endpoint | `HTTP 200` |
| Kolmogorov audit sample | `d_ks = 0.25`, `ks_p_asymp = 0.9968756885`, `w1_distance = 0.01` |
| Graceful shutdown exit code, default | `0` |
| Graceful shutdown exit code, opt-in | `0` |
| Overall status | `PASS` |

The six verified opt-in response headers were `X-CA-AB3030-Human-Review-Required: true`, `X-CA-AB489-Licensed-Practitioner: false`, `X-CA-SB1120-Autonomous-Denial-Prohibited: true`, `X-CA-NonHuman-Automated-System: true`, `X-CA-EO-N-16-26-Audit-Mode: offline-local-127.0.0.1`, and `X-Federal-EO-14363-Genesis-Provenance: verified`. The default-off behavior and the `6/6` opt-in behavior across both success and error responses confirm that California statutory headers are explicit opt-in metadata and do not silently alter default API responses.

### 3.7 Kolmogorov, Cramér, and Dumitrescu Metrology Receipt

`iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json` reports `overall_status = PASS` with the following verified blocks:

| Metrology Block | Verified Values |
| :--- | :--- |
| Matryoshka filtration | Trained shells `[256, 512, 768]`; untrained `MRL = 128` rejected; post-slice FP64 L2 max error `0.0000000000`; nested energy ratios `0.9033359991`, `0.9910210479`, `1.0000000000`; monotone and filtration holds |
| Kolmogorov 1974 foundation bounds | Cylinder consistency `0.0000000000`; Glivenko integrable with L1 `0.0198542000`; Radon-Nikodym partition error `0.0000000000`; tower error `0.0000000000`; mutated field detected; SLLN variance series `0.0000860979`; maximal upper bound `0.2500000000`; maximal inequality holds; foundation holds |
| Dumitrescu operator bounds | WHT128 problem condition `1.0000000000`; singular-value condition `1.0000000000`; WHT128 isometry relative error `0.0000000000`; RoPE 1M recurrence max error `0.0000000000`; RoPE 1M cosine similarity `1.0000000000`; SPD Cholesky valid; raw Gramian condition estimate `349629018647353.3750000000`; damped Hessian condition estimate `164214.6647721445`; Cholesky growth factor `1.0000000000`; backward relative error `0.0000000000`; numerical rank epsilon `12`; rank tolerance epsilon `0.0010000000`; perturbation spectral norm `0.0024776843`; Frobenius norm `0.0034599133`; max singular-value shift `0.0009241017`; sum-of-squares shift `0.0000011615`; Eckart-Young rank-k Frobenius error `0.0000182172` equal to theoretical tail `0.0000182172`; Mirsky, Wielandt-Hoffmann, and Eckart-Young bounds hold |
| Cramér-Kolmogorov distribution bounds | Sample `m = 5`, `n = 5`; mean `a = -0.0147994000`; Monte Carlo standard error `0.0070439078`; `CVaR_0.96 = 0.0126370000`; `D_KS = 0.2000000000`; `lambda_ks = 0.3162277660`; Kolmogorov survival `p = 0.9999652307`; Cramér-von Mises `omega^2 = 0.0500000000`; Wasserstein-1 `0.0002706000`; discrete KLD `0.0000000000` nats; triad concordance holds |
| Real empirical cross-silicon data | Verified real measured silicon data only; `synthetic_foundation_selftest_only = false`; `9` cross-silicon cosines; `28` per-document deltas; `15` mean margins; `15` median margins; mean P150A BF16 L1 min cosine `0.9999098667`; mean P150A HLUT4 L1 min cosine `0.9996242667`; mean Study-2 per-document delta `-0.0181834643`; source receipts `receipts/gate0_iso5725_metrology.json` and `edition_a_public/study2_regulatory_trial_h2_vs_h1_audit.json` |
| Sub-ISA invariant audit | Receipt supplied; verified; canaries caught `9` of `9`; startup fault injection `9/9` `PASS`; dual-ISA zero-multiply verified |

The receipt authority order records Kolmogorov (1974), Dumitrescu, Popeea, and Jora (1998), and Cramér (1948/1975), and lists the metrology standards `ISO/IEC Guide 98-3:2008/Suppl 1:2008`, `ISO 5725-2:2025`, `ISO/IEC 24029-1:2021`, and `ISO/IEC 24029-2:2023`.

### 3.8 Sub-ISA Invariant Receipt

`iso-audit-pack/receipts/sub_isa_invariant_receipt.json` reports `status = PASS`, `gates_passed = 9`, `gates_total = 9`, and `fault_injection_canaries_caught = 9` of `9`:

| Gate | Verified Invariant |
| :--- | :--- |
| `S1` | Rademacher bilinear multiply-free pass; max absolute error `0`; `imul` injected canary caught |
| `S2` | WHT128 Parseval involution pass; Parseval max relative error `5.064764e-09`; involution max error `2.384186e-07`; wrong-block canary error `1.998428e+00` |
| `S3` | FP16 activation overflow banned; post-slice FP64 L2 max norm error `4.586125e-09`; unnormalized 256d canary norm `0.577088` |
| `S4` | Golden single-cell byte-exact |
| `S5` | Active multimodal parameters `438,763,000`; audio tower stripped parameters `304,800,000` |
| `S6` | P150A GDDR6 weight bytes `0` |
| `S7` | Safetensors data base bytes `114,688`; WHT128 involution max error `2.384186e-07`; wrong-block canary error `1.998428e+00` |
| `S8` | `gfx906` zero FP16, zero `atomicAdd`, zero scratch |
| `S9` | `ISO 5725-2` cross-silicon Gate-0 pass |

### 3.9 Edition A.1 Remediation Gates Receipt

`iso-audit-pack/receipts/edition_a1_remediation_gates_receipt.json` reports `status = PASS`, `gates_passed = 6`, `gates_total = 6`:

| Gate / Field | Verified Value |
| :--- | :--- |
| `FIX-6` L1 per card MiB | `[87.5625000, 87.5625000, 91.1250000]` |
| `FIX-6` L1 total MiB | `266.2500000` |
| `FIX-6` cells embedded | `225113` |
| `FIX-6` synthetic anchors | `2` |
| `FIX-2` Clopper-Pearson 95 percent upper bound, zero of 61 | `0.0479240` |
| `FIX-2` UMI binomial thinning at `p = 0.429` | `1701` |
| `FIX-3` MGS perpendicular leak | `0.0000000e+00` |
| `FIX-3` exact DP Wilcoxon `W` | `61.0000000` |
| `FIX-3` exact DP Wilcoxon `p` | `7.1620941e-04` |
| `FIX-4` double-centered FDA Section 5.2 | `0.0391786` |
| `FIX-4` exact `5040` permutation `p` | `0.0047619` |
| `FIX-1` self-test min cosine | `0.9987500` |
| `FIX-1` self-test cone ratio | `0.0006246` |
| `FIX-1` self-test k-NN flips | `0` |
| `FIX-5` calibrated dose mg | `116.7016156` |
| `FIX-5` FDA `+9.89 percent` troughs | `wk8 = 1.5000000`, `wk16 = 1.3180388`, `wk24 = 1.1764791`, `wk32 = 1.1453033`, `q6w_rescue = 2.6435780` |
| `FIX-5` stress `+15 percent` troughs | `wk8 = 1.5000000`, `wk16 = 1.2333852`, `wk24 = 1.0387563`, `wk32 = 0.9983478`, `q6w_rescue = 2.3751194` |

### 3.10 Code Guards and SB 942 Receipts

`iso-audit-pack/receipts/eg_code_guards_receipt.json` reports `status = PASS`, `tests_passed = 37`, `tests_total = 37`, `max_embed_body_bytes = 8388608`, `max_ingest_body_bytes = 536870912`, `socket_timeout_sec = 300`, `drain_timeout_sec = 15`, `max_seq_len = 8192`, `ca_statutory_headers_default = false`, `allow_special_default = false`, `neg_zero_canonicalized = true`, `chunked_cumulative_413 = true`, `content_length_negative_overflow_400 = true`, `pre_response_http_400 = true`, `active_connection_registry_self_pipe = true`, and `loopback_only = true`.

`iso-audit-pack/receipts/sb942_offline_verify_receipt.json` reports `sb942_detected = true`, provider `bespoke ontology`, system `EmbeddingGemma-Biomed-WHT128-HLUT4`, version `v1.0.0-day0-iso-ca17`, UTC timestamp `2026-12-17T00:00:00Z`, unique ID `bo-sb942-8919650f08bc3bd586293b0e543f6855`, `ai_generated = true`, and `tamper_free = true`. The live CPU-only invocation `bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg` exited `0` and emitted the same JSON fields.

## 4. Multimodal CPU Reference Parity Root-Cause Fix (`allow_special = false`)

### 4.1 Root Cause

The multimodal parity defect was localized to the CPU FP32 reference encoder in `src/eg_cpu_fp32_encoder.cpp`. The HIP accelerator path assembles the multimodal sequence structurally as `<bos>`, `<image_beg>`, the unscaled vision soft-token rows, `<image_end>`, the optional text body, and `<eos>`, while keeping untrusted text BPE input on the `allow_special = false` path. The CPU reference path had diverged in multimodal assembly and tokenizer special-token handling, so the EPYC FP32 reference and the MI50 FP32 reference did not form the same token-and-embedding sequence for the vision probe. The measured EPYC-versus-MI50 vision cosine before the fix was `0.7203403`.

### 4.2 Fix

`CpuFp32Encoder::encode_multimodal` now assembles the sequence structurally and pins the untrusted text body to `allow_special = false`:

1. The text body is encoded only when the text is non-empty, with `add_bos = false`, `add_eos = false`, and explicit `allow_special = false`.
2. The sequence begins with `EgTokenizer::kBosId`.
3. Each image contributes `EgTokenizer::kImageBegId`, then the vision soft tokens inserted directly without multiplication by `sqrt(D)`, then `EgTokenizer::kImageEndId`.
4. The text body tokens follow, then `EgTokenizer::kEosId`.
5. The resulting sequence is truncated to `max_seq_len` and passed to the shared text backbone.

`EgTokenizer::kAllowSpecialDefault` remains `false` in `src/eg_tokenizer.hpp`, and the tokenizer special-token trie is never entered for untrusted text unless explicitly opted in. This preserves the security property that untrusted input cannot inject control tokens while restoring exact multimodal structural parity with the HIP reference.

### 4.3 Before-and-After Parity

| Measurement | Before Fix | After Fix |
| :--- | :---: | :---: |
| EPYC FP32 vs MI50 FP32 vision cosine, `768d` | `0.7203403` | `1.0000000` |
| EPYC FP32 vs MI50 FP32 vision cosine, `512d` | degraded | `1.0000000` |
| EPYC FP32 vs MI50 FP32 vision cosine, `256d` | degraded | `1.0000000` |
| Gate-0 receipt vision `cos` | not passing | `768 = 1.0000000`, `512 = 1.0000000`, `256 = 1.0000000` |
| Vision probe soft tokens | n/a | `273` |

The Gate-0 receipt `receipts/gate0_iso5725_metrology.json` now records exact `1.0000000` vision parity across all three trained Matryoshka shells, with `total_nan_inf = 0`. The same structural assembly is used by the standalone and Study-3 multimodal probes, so the fix closes the CPU-versus-MI50 multimodal parity gap without relaxing `allow_special = false`.

## 5. `8 MiB` `RLIMIT_STACK` Hardening and CPU-Only Verification

### 5.1 Static Code Audit

The three stack-hardened programs were inspected directly:

| Program | Hardening Implementation |
| :--- | :--- |
| `tools/iso_release_gate.cpp` | For `.slhdsa` files larger than `4,096` bytes, scans each line and recognizes `SIG_HEX ` or `SIG_HEX=` lines longer than `4,096` bytes. A flat `O(N)` ASCII-hex loop validates every character in the payload, accepting only `0-9`, `a-f`, `A-F`, and carriage return. Pure-hex signature lines are replaced with a fixed placeholder before any `std::regex` pass. All regex scans use `<= 2,048`-byte line chunks with `128`-byte overlap, so recursive GNU libstdc++ regex never sees the `59,584`-character signature line. |
| `src/eg_zero_pii_verifier.cpp` | Mirrors the same flat `O(N)` pure-hex `SIG_HEX` validator for `.slhdsa` files and replaces validated signature lines with `SIG_HEX <verified_pure_hex_fips205>`. All secret, host-path, clinical-PHI, and terminology regex scans use the same `2,048 + 128` bounded chunking. |
| `tools/ernie55_sanitize_session.cpp` | Splits long strings above `4,096` bytes at newline boundaries before applying regex replacement. Pure-hex `SIG_HEX` chunks are preserved without regex recursion. The scrub pipeline operates on bounded chunks and preserves output determinism. |

The two signed `.slhdsa` artifacts each contain a `59,592`-byte `SIG_HEX ` line whose hex payload is exactly `59,584` characters, corresponding to the standardized `29,792`-byte FIPS 205 `SLH-DSA-SHA2-256s` signature. These are the exact inputs that previously exercised deep regex recursion; both now pass through the flat validator before bounded regex scanning.

### 5.2 Executed CPU-Only Checks Under Stock `ulimit -s 8192`

All checks below were executed with `ulimit -s 8192` (`8,192 KiB` stack) and without launching any GPU or Tenstorrent accelerator binary.

| Check | Build | Result |
| :--- | :--- | :--- |
| `bin/eg_zero_pii_verifier iso-audit-pack` | `-O3` | `files=25`, `L1_files=0`, `L2_sec=0`, `L3_host=0`, `L4_phi=0`, `L5_term=0`, `L6_elf=0`, `L7_png=0`, `10/10 PASS`, exit `0` |
| `bin/eg_zero_pii_verifier edition_a_public` | `-O3` | `files=30`, all counters `0`, `10/10 PASS`, exit `0` |
| `/dev/shm/eg_asan_bin/eg_zero_pii_verifier iso-audit-pack` | ASan/UBSan | `files=25`, all counters `0`, `10/10 PASS`, exit `0` |
| `/dev/shm/eg_asan_bin/eg_zero_pii_verifier edition_a_public` | ASan/UBSan | `files=30`, all counters `0`, `10/10 PASS`, exit `0` |
| `bin/iso_release_gate` staged public-release dry-run | `-O3` | Layers `1..10` all `PASS`, `30` files scanned, `11` JSON dedup checks, `1` PNG, `1` SVG, `10/10 PASS`, exit `0` |
| `/dev/shm/eg_asan_bin/iso_release_gate` staged public-release dry-run | ASan/UBSan | Layers `1..10` all `PASS`, `10/10 PASS`, exit `0` |
| `bin/california_statutory_verifier --verify-sb942` | `-O3` | SB 942 detected `true`, tamper-free `true`, exit `0` |
| `bin/eg_code_guards_test` | `-O3` | `37/37 PASS`, exit `0` |
| `ernie55_sanitize_session` synthetic `59,584`-character `SIG_HEX` session | `-O3` | `16/16 PASS`, output written, exit `0` |
| `/dev/shm/eg_asan_bin/ernie55_sanitize_session` synthetic `59,584`-character `SIG_HEX` session | ASan/UBSan | `16/16 PASS`, output written, exit `0`; output byte-identical to `-O3` (`59,641` bytes) |

The staged public-release dry-run contained the public audit pack plus the required public governance and verifier-source files. A whole-workspace run of `bin/iso_release_gate` additionally scans non-release runtime cache artifacts and four non-public build binaries; that broader run reported pre-existing host-path traces in those out-of-pack build artifacts. Those artifacts are outside the public Zero-PII audit tree and are not part of this release boundary. The public-release dry-run itself is `10/10 PASS` in both `-O3` and ASan/UBSan builds.

### 5.3 `std::regex` Recursion and `popen` Symbol Audit

The `59,584`-character `SIG_HEX` lines were verified by direct line-length inspection in both `iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa` and `iso-audit-pack/receipts/tensor_merkle_sha512_receipt.json.slhdsa`. Under the `8 MiB` stack, both `-O3` and ASan/UBSan `eg_zero_pii_verifier` builds completed with zero stack overflow and zero sanitizer reports. The sanitizer stress test likewise completed with zero sanitizer reports on a synthetic `59,584`-character signature line.

A static symbol audit of every ELF in `bin/` was performed with `readelf -Ws`. No executable links a `popen`, `_IO_popen`, or `popen64` symbol. Three audit-tool binaries contain the literal string `popen` only as part of their self-describing audit or forbidden-symbol check text, not as a linked call. The runtime contract of zero shell-command execution through `popen` is intact.

## 6. CA-09 Zero-PII / Public-Boundary Verification and PDF Audit

### 6.1 Public-Tree Zero-PII Gate

Both public trees were scanned by the `-O3` and ASan/UBSan builds of `eg_zero_pii_verifier` under `ulimit -s 8192`:

| Tree | Files Scanned | Prohibited Files | Secrets | Host / IP | Clinical PHI | Terminology | ELF Leaks | PNG Ancillary | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `edition_a_public/` | `30` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `10/10 PASS` |
| `iso-audit-pack/` | `25` before report authoring | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `10/10 PASS` |

The strict CA-09 marker scan for private clinical vault identifiers, Edition B vault-audit paths, patient MRN markers, and Social Security Number markers returned zero hits in both public trees. No clinical PHI payload, patient-level record, private vault data path, or host path exists in either public tree. The signed manifest records the standalone Edition B vault-isolation audit tool binary name for provenance of the test suite, but no vault data path, patient record, or PHI payload is present. Edition B references in governance prose describe the physical dual-edition separation and do not disclose any private path or clinical data.

The final post-authoring `bin/eg_zero_pii_verifier iso-audit-pack` run scanned the report together with the rest of the public audit pack (`files=26`, `L1_files=0`, `L2_sec=0`, `L3_host=0`, `L4_phi=0`, `L5_term=0`, `L6_elf=0`, `L7_png=0`) and returned `10/10 PASS` in both the `-O3` and ASan/UBSan builds.

### 6.2 Four-Page Conformance PDF Audit

| Property | Verified Value |
| :--- | :--- |
| Path | `iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf` |
| Size | `32,026` bytes |
| SHA-512 | `58f2ac05636da9525d4bf094e0a8b14e00e02e928df44f6d07d06afd0252179d975437f95f535bc73910917d18e78ecf23ee0863c4c76061143dcbb356ae685c` |
| Page tree | `/Type /Pages` with `/Count 4` and four `/Type /Page` objects |
| Metadata fields | `0` `/Author`, `0` `/Creator`, `0` `/Producer`, `0` `/CreationDate`, `0` `/ModDate`, `0` `/Metadata` |
| Deterministic title field | `/Title (ISO 27001 42001 IEC 62304 Minimal-SOUP and Kolmogorov-Dumitrescu Conformance Dossier)` |
| Host-path content | `0` absolute host paths |
| Release-gate check | `iso_release_gate` Layer 10 accepted the PDF with `0` page-count or metadata violations |

The PDF is metadata-free under the release-gate definition: it contains no author, creator, producer, creation date, modification date, or XMP metadata, and retains only a deterministic document title string. The four-page structure is exact and no trailing or hidden metadata object is present.

### 6.3 Telemetry PNG and SVG Boundary

The telemetry PNG is `IHDR/IDAT/IEND`-only with zero ancillary chunks, verified by chunk parsing, CRC-32 checking, decompression length checking, and `iso_release_gate` Layer 8. The SB 942 provenance SVG is pure vector with zero raster image embedding, verified by Layer 8 and by the `--verify-sb942` detector. Both artifacts are inside the public Zero-PII boundary.

## 7. Round-2 `[FIX-1..6]` Closure Summary and Cross-Track Verification

### 7.1 Round-2 Closure Scorecard

| Remediation | Round-1 Defect | Round-2 Executed Closure | Status |
| :--- | :--- | :--- | :--- |
| `FIX-1` Gate-0 and tail silicon | `WHT128-HLUT4` baseline untested on sparse regulatory and single-cell tails; cone-aligned noise caused neighbor flips | Real `3x P150A` L1 run caught `125` single-cell and `2` Study-2 flips on `HLUT6` FFN, promoted `24L` `ffn_gate` plus `ffn_up` to `WHT128-Q8` (`220.09 / 266.250 MiB` L1, `0 B` GDDR6), driving Study-2 `min_cos = 0.999808`, Study-3 `0.993526`, `0` doc or vision flips, `0/681` cross-cohort cell flips, `0/10` centroid flips, and `0/5,000` simulated cone-bounded flips | `CLOSED` |
| `FIX-2` Study-1 single-cell | `NPM1 = 0.0` alias miss, `1e-6` ratio floor, `0.5x` capture-depth confounding, and GEO batch collinearity | Resolved `ENSG00000181163 / B23` to `NPM1` (`77.05 percent` in B27-positive AqH Tregs, mean `1.7292`); Clopper-Pearson 95 percent upper bound `4.7924 percent` replaces the ratio floor; raw-matrix binomial UMI thinning (`p_keep = 0.429` gives `9.51 percent`, `p = 0.002255`; `p_keep = 0.3468` gives `7.54 percent`, `p = 0.008373`) rejects i.i.d. dropout; 4-donor mean-preserving random effects reach `2.88 to 8.46 percent` and `Q_batch` cannot separate GEO chemistry from collinear anatomy | `INTERNAL CLOSED / EXTERNAL QUARANTINED` |
| `FIX-3` Study-2 framing and polarity | Bi-encoder lexical-polarity inversion on statutory FDA BLA 125433 hazard text, length bias, approximate Wilcoxon, missing per-document deltas | All `14` serialized 28-document sets verified by exact subset-sum DP Wilcoxon (within `5e-8` for `13/14`, one rounded six-decimal tie); rank-9 Dumitrescu MGS `P_perp` erases null-prompt bias (`0.0380` to `9.40e-17`) and length bias (`rho = -0.4433` to `-0.0022`, `p = 0.9912`), rescuing `5/6` FDA sections (`0/10,000` random rank-9 projections match, `p < 1e-4`) | `CLOSED` |
| `FIX-4` Study-3 cross-modal | Tautological `336/336` cone slack, missing `768d` vectors, failed `7x12` Image-to-Cell | Exported `768d` vectors reproduce `SV1: 0.752698 -> 0.255219 -> 0.147428` and exact `7-factorial = 5,040` p-values (`12/5040 = 0.002381` MI50, `18/5040 = 0.003571` P150A, `60/5040 = 0.011905` ZCA); `7x12` is fenced as a negative control, while excluding the `2` synthetic text anchors shows the second hop requires modality-specific centering | `GATE-3A/3B CLOSED / HOP-2 ANCHOR-BOUND` |
| `FIX-5` Study-4 and 4-gate PK | Off-manifold LFC drift, circularity, and single-compartment instantaneous PK missing `3.1-week` RBC `MTX-PG3-5` washout and TMDD behavior | Adaptive `Radau` at `rtol = 1e-11` matches `116.7015 vs 116.7017 mg` dose and all `18` post-exit deterministic troughs to `<= 1e-6 ug/mL`; joint `50,000`-trajectory Monte Carlo proves dynamic 4-gate `Q6W` rescue cuts Week-32 below `1.00 ug/mL` risk `10-fold` (`40.16 to 3.97 percent` at `+9.89 percent` FDA clearance); non-Gemma FP64 SVD-16 confirms `Arm A < Arm B < Arm C < Baseline` | `CLOSED` |
| `FIX-6` Unit and count hygiene | Decimal MB labeled MiB, `225,115 vs 225,113`, Gate-1a versus Gate-1c conflation | Binary `[87.5625, 87.5625, 91.1250] = 266.250000 MiB`, `225,113 + 2 = 225,115`, and separate Gate-1a and Gate-1c keys verified across all receipts | `CLOSED` |

### 7.2 Cross-Track Verification

| Track | Verified Result |
| :--- | :--- |
| Track 1 bare-metal code guards | `37/37 PASS` |
| Track 2 TPU offline checks | `10/10 PASS` |
| Track 2 GCP leftovers | `0` TPU nodes, `0` queued resources, `0` Cloud Run jobs, `0` GCE VMs |
| Track 3 CUDA offline checks | `73/73 PASS` |
| Track 3 frontend guards | `58/58 PASS` |
| Track 3 Python files | `0` |
| Stack hardening | `8 MiB` `RLIMIT_STACK` `-O3` and ASan/UBSan `PASS` |

The Ring A/B receipt records the same cross-track closure fields and the `8 MiB` stack pass. The absence of GCP leftovers and the zero-Python contract in Track 3 are consistent with the public receipt and the offline audit posture.

## 8. Primary Mathematical Authorities with Verbatim English Translations

The audit uses the three primary mathematical authorities below. The English translation strings are reproduced verbatim alongside the original-language citations, matching the public conformity callout and the release-gate citation checks.

1. А. Н. Колмогоров, *«Основные понятия теории вероятностей»*, Изд. 2-е, М.: Наука, 1974, 120 стр. (English translation: A. N. Kolmogorov, "Foundations of the Theory of Probability", Second Russian Edition, prepared with A. N. Shiryaev, Moscow: Nauka, 1974, 120 pp.).
2. B. Dumitrescu, C. Popeea, B. Jora, *«Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I»*, Editura ALL Educational, București, 1998 (English translation: B. Dumitrescu, C. Popeea, B. Jora, "Numerical Matrix Methods. Fundamental Algorithms — Part I", ALL Educational Publishing, Politehnica University of Bucharest, 1998).
3. Г. Крамер, *«Математические методы статистики»*, пер. с англ. А. С. Монина и А. А. Петрова, под ред. акад. А. Н. Колмогорова, Изд. 2-е, М.: Мир, 1975, 648 стр. (English translation: H. Cramér, "Mathematical Methods of Statistics", translated from English by A. S. Monin and A. A. Petrov, edited by Academician A. N. Kolmogorov, Second Stereotype Edition, Moscow: Mir Publishers, 1975, 648 pp.).

The metrology receipt authority order records Kolmogorov (1974), Dumitrescu, Popeea, and Jora (1998), and Cramér (1948/1975), and the evaluated bounds are tied to the corresponding measure-theoretic conditioning, finite-precision matrix stability, and non-parametric distribution metrology blocks summarized in Section 3.7.

## 9. Co-Author Attribution and Provenance

**Authored inside `the kitchen` by `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and Google DeepMind / Gemini (`Gemini Carbon` and `Gemini Neon`) and Antigravity.**

**Upstream Model Attribution:** `google/embeddinggemma-biomed` under the Health AI Developer Foundations terms, with the quantized derivative `EmbeddingGemma-Biomed-WHT128-HLUT4` and the bare-metal engine audited here.

**License and Boundary:** The engine source and audit artifacts are licensed under Apache-2.0 with zero redistributed Google weights. The audit was performed inside the conditioning field with zero third-party telemetry, zero outbound network egress, zero PHI, and zero accelerator-binary execution while `:8042` owned the hardware.

**Cryptographic and Receipt Anchors:** The signed receipt manifest `iso-audit-pack/receipts/SHA512SUMS.txt` and its standardized `29,792 B` FIPS 205 `SLH-DSA-SHA2-256s` signature `iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa` cover the public audit pack. The telemetry PNG SHA-512 is `e08ae902a48f7cc11f73935536ab29c19ab026e6e8f5f2670a59c3badb1ad82627cd97986054863d2be8579e5e9902542560bcacb0268147784a14884c07944f`. The four-page PDF SHA-512 is `58f2ac05636da9525d4bf094e0a8b14e00e02e928df44f6d07d06afd0252179d975437f95f535bc73910917d18e78ecf23ee0863c4c76061143dcbb356ae685c`.

## 10. Audit Conclusion

The `v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu` Ring upgrade passes the independent systems, visual telemetry, configuration, source, receipt, stack-hardening, public-boundary, and California statutory checks documented in this report:

1. The telemetry plate renders the required `EMBEDDINGGEMMA-BIOMED V1.0.2 RING` headline, `FABRIC_1D_RING 4.8 TBPS K3` subtitle with `NUM_LINKS=4`, all four Gate-0 parity bars (`1.0000000`, `0.9999171`, `0.9996600`, `0.9999785`), the `225,113`-cell and `1.18B`-token Study-1 panel, and the `RING DIFFS 0`, `8 MIB STACK SAFE`, and `565,121,600 B Q8-FFN` footer, with zero text overlap and an exact `IHDR/IDAT/IEND`-only chunk stream.
2. The mesh descriptor and encoder source implement `FABRIC_1D_RING`, `Topology::Ring`, `num_links = 4`, `[ LINE, RING ]`, `channels { count: 4 policy: RELAXED }`, the `[87.5625, 87.5625, 91.1250] = 266.2500 MiB` L1 SRAM budget, `220.09 MiB` packed weights, and `0 B` GDDR6 weight residency.
3. The `allow_special = false` multimodal assembly fix in `src/eg_cpu_fp32_encoder.cpp` closes the CPU-versus-MI50 vision parity defect from `0.7203403` to `1.0000000` across all trained shells while preserving special-token injection resistance.
4. The live `:8058` opt-in statutory header check confirms `0` headers by default, `6/6` headers when opted in across `HTTP 200` and `HTTP 400`, `MRL = 128` rejection with `HTTP 400`, and over-`8 MiB` rejection with `HTTP 413`.
5. The `8 MiB` `RLIMIT_STACK` `-O3` and ASan/UBSan checks confirm zero `std::regex` stack recursion on `59,584`-character `SIG_HEX` inputs and zero linked `popen` symbols in `bin/`.
6. All Round-2 `[FIX-1..6]` closures and cross-track checks are recorded, including Track 2 `10/10` TPU offline with `0` GCP leftovers and Track 3 `73/73` CUDA plus `58/58` frontend guards with `0` Python files.
7. The public Zero-PII boundary is intact: `eg_zero_pii_verifier` returns `10/10 PASS` on both public trees, including the post-authoring `iso-audit-pack/` scan, and the four-page PDF is metadata-free under the release-gate contract.

**Final Verdict:** `PASS` for the public Zero-PII Edition A.1 Ring audit scope, with the stated hardware-exclusion boundary and the out-of-pack build-cache observation recorded transparently.

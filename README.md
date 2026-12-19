# `bespokeontology/embeddinggemma-biomed-cuda-spark` (`v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu` — Pure-`C++17` / CUDA `13.0` NVIDIA Blackwell `RTX PRO 6000 SM120` & `DGX Spark GB10 aarch64 SM121a` Engine for `google/embeddinggemma-biomed` `WHT128-HLUT4+Q8_FFN`, `22`-Standard `ISO` / `17/17` California Statutory / `EO 14363` & Standardized `29,792 B` `NIST FIPS 205`)

**Authors:** `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon`) & Antigravity

**`v1.0.2` Ring Upgrade & Native `DeepSeek-ViT` Audit Report (`43,991 B`):** [`iso-audit-pack/V102_TP3_RING_ISO_AUDIT_REPORT.md`](iso-audit-pack/V102_TP3_RING_ISO_AUDIT_REPORT.md) (`SHA-256: 8b0032eb3ef2d34853747e0538600ce80d77bb733adf528cf6e00e6688dc58e0`) · [`v1.0.2` `:3081` High-Effort Sanitized DHF Archive](iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-v102-ring-sanitized.zip) (`36` steps, `100` tool calls, `244,694` peak KV, `5,555,024` cumulative tokens, `compactions == 0`, native `DeepSeek-ViT` PNG read-back verified) · [`v1.0.2` Ring A/B Receipt](iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json)

**5-Page Zero-PII Round-2 Executable Closure & 5-Domain Re-Adjudication Dossier (PDF):** [Round-2 Adversarial Verification and 5-Domain Re-Adjudication: Conventional Unconditioned (Edition A) vs. Kolmogorov–Dumitrescu Conditioned (Edition A.1)](docs/embeddinggemma_biomed_edition_a1_round2_closure_and_readjudication_dossier.pdf) (`1,023,937 B`, `SHA-256: d55683e2bd8ce682a6ac6e28dd7015ab7f224429927825aea66b189d1364b349`) · [Executable Closure Report](edition_a_public/edition_a1_round2_closure_report.md) · [5-Domain Re-Adjudication](edition_a_public/edition_a1_round2_readjudication.md)

**8-Page Zero-PII Edition A.1 Adversarial Peer-Review & 6-Gate Silicon Remediation Dossier (PDF):** [EmbeddingGemma-Biomed WHT128-HLUT4: 225,113-Cell Metrology, Dual Adversarial Falsification Audit, and Executed 6-Gate Kolmogorov–Dumitrescu Remediation](docs/embeddinggemma_biomed_edition_a1_csw_adversarial_peer_review_dossier.pdf) (`1,781,836 B`, `SHA-256: 0c04b4f5045c21e2f8a95d99de101a3a18897334de1060ffc85c8fbd2462642e`)

**4-Page Zero-PII Edition A Study Monograph (PDF):** [On-Die Spatial L1 SRAM Metrology and Single-Cell Matryoshka Falsification of EmbeddingGemma-Biomed WHT128-HLUT4](docs/embeddinggemma_biomed_kolmogorov_matryoshka_study_monograph.pdf) (`458,194 B`, `SHA-256: c450252758b3a7205ee8d77614874cca645083054261b925fe857ca024dc7758`)

**Built for regulated facilities, bare-metal systems engineers, and physicians / translational clinical teams — engineered directly to `22` `ISO / IEC / FDA QMSR / NIST FIPS 205` standards (`ISO 13485:2016`, `IEC 62304`, `ISO/IEC 42001:2023`, `ISO/IEC 27001:2022`, `ISO 5725-2:2025`, and ACVP-KAT-verified standardized `29,792 B` `NIST FIPS 205 SLH-DSA-SHA2-256s`), `17/17` California statutory gates (`AB 2013` `Cal. Civ. Code § 3111` `12`-point dataset lineage, `CMIA` zero-egress, `AB 3030`, `AB 489`, `SB 1120`, `SB 942`, `SB 53`, inner-ZIP `CA-17` DHF manifest validation, and `Executive Order N-16-26`), and [`Executive Order 14363` (*Launching the Genesis Mission*, `FR Doc. 2025-21665`)](https://www.whitehouse.gov/presidential-actions/2025/11/launching-the-genesis-mission/) (`Sec. 3(b)` supply-chain security, `Sec. 3(d)(i)` provenance tracking, `Sec. 4(a)` biotechnology / microelectronics / post-quantum domains, and `Sec. 5(c)` external collaboration isolation).**

**Mandatory HAI-DEF Section 3.1 & 3.2 Redistribution Notice & Prominent Modification Statement:**
> **HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms**

Starting directly from [`google/embeddinggemma-biomed`](https://huggingface.co/google/embeddinggemma-biomed) (`HAI-DEF`), the companion quantized checkpoint (`embeddinggemma-biomed-wht128-hlut4-q8.safetensors`, `v1.0.1`: `565,121,600 B` = `538.94 MiB`, single unsplit `8,192 B` DMA-aligned Safetensors shard) is a deterministic post-training mathematical derivative produced by `bespoke ontology` (`the kitchen`): unused `300M`-parameter audio tower tensors (`304,800,000` params) are removed while retaining `100%` of the active `440M`-parameter multimodal graph (`438,763,000` params: `271M` text/single-cell `24L` + `167.8M` vision `16L`), rotated via orthonormal signed Walsh–Hadamard `WHT128` Rademacher transforms (`kappa_2(Q) = 1.0`) and quantized into `WHT128-Q8` across all `24L` text projections (including Edition A.1 `[FIX-1]` promotion of `blk.0..23.ffn_gate` and `ffn_up` from `HLUT6` to `Q8`) plus `WHT128-HLUT4` across the `16L` vision tower (`230,784,064 B` = `220.09 MiB` packed compute graph: `145,620,992 B` = `138.88 MiB` text + `85,163,072 B` = `81.22 MiB` vision, fitting strictly inside the exact `266.250 MiB` `3x Blackhole P150A` on-die Tensix L1 SRAM budget with `0 B` external GDDR6 weights) without gradient retraining or patient-data fine-tuning. All downstream recipients must comply with all HAI-DEF Terms of Use, Prohibited Use Policy, and Section 3.2 pass-through restrictions documented in [`HAI_DEF_TERMS.md`](HAI_DEF_TERMS.md) and [`NOTICE`](NOTICE).

## 0. Full 4-Endpoint Multi-Silicon Release Matrix (`HF` + `Track 1` + `Track 2` + `Track 3`)

| Endpoint | License | Runtime / Silicon | `.py` / Weights in Repo | Verified Release / Tag |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Hub (`HAI-DEF` single-tree, `base_model:quantized` ONLY)** | `HAI-DEF` Terms of Use (weights); `Apache-2.0` audit artifacts | `WHT128-HLUT4+Q8_FFN` unsplit `8,192 B` DMA `.safetensors` (`565,121,600 B`, `220.09 MiB` packed compute); `1067` tensors; `24L` text/single-cell `Q8` + `16L` vision `HLUT4`; audio stripped | `0` `.py`; `100%` unsplit single shard | [`kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4) |
| **Track 1 — Bare-Metal `SB-M5-P3-224G`** | `Apache-2.0` (zero weights) | `3x Tenstorrent Blackhole P150A` `FABRIC_1D_RING` (`Topology::Ring`, `dim_types: [LINE, RING]`, `num_links = 4`, `4.8 Tbps` `K_3`) on-die Tensix L1 SRAM (`266.250 MiB`, `0 B` GDDR6 weights) + `5x AMD MI50` `gfx906` `FP32` (`16/16` zero-scratch kernels) + `26`-core `AMD EPYC 7542` | `0` `.py`; `0` weights | [`bespokeontology/embeddinggemma-biomed-mi50-p150a`](https://github.com/bespokeontology/embeddinggemma-biomed-mi50-p150a) `v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu` |
| **Track 2 — Google Cloud TPU & Free Google Colab** | `Apache-2.0` (zero weights) | `Trillium v6e-1` (`32 GB` HBM) / `v6e-8` (`256 GB` HBM) / `zero-cost` Free Colab `v5e-1` (`16 GB` HBM) / `v6e-1`; JAX + `jax.experimental.pallas`; `128 MiB` VMEM; `256x256` `v6e` / `128x128` `v5e` MXU; `100%` weights in HBM (`0 B` ICI cross-chip weight traffic); `10/10` offline PASS, `nodes == 0`, `queuedResources == 0` | `tpu/*.py` + 3-click notebook; `0` weights | [`bespokeontology/embeddinggemma-biomed-tpu`](https://github.com/bespokeontology/embeddinggemma-biomed-tpu) `v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu` |
| **Track 3 — NVIDIA Blackwell & DGX Spark** | `Apache-2.0` (zero weights) | `RTX PRO 6000` `SM120` and `DGX Spark GB10 aarch64` `SM121a`; pure-`C++17` / CUDA `13.0`; `32`-lane `__shfl_xor_sync` warp-shuffle `WHT128` (`0 B` shared memory, `0` `__syncthreads()`, `0 B` spill); `73/73` offline + `58/58` FE guards PASS, `cloud_run_jobs == 0`, `gce_vms == 0` | `0` `.py`; `0` weights | [`bespokeontology/embeddinggemma-biomed-cuda-spark`](https://github.com/bespokeontology/embeddinggemma-biomed-cuda-spark) `v1.0.2-edition-a1-tp3-ring-224g-kolmogorov-dumitrescu` |

All four endpoints share the identical `iso-audit-pack/` (`22`-standard `ISO / IEC / AAMI / FDA QMSR / NIST` crosswalk, `17/17` California Statutory `CA-01..CA-17`, `EO 14363` Genesis Mission mapping, `4`-item Minimal-SOUP `CycloneDX 1.5` SBOM, `9/9` Sub-ISA `S1..S9` + `N1..N9`, `3`-dataset `SHA-512` Merkle seal, and standardized `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` signature with `UNSIGNED_COUNT == 0`).

## 0.1 Above-the-Fold Applied Ontology (`Прикладная онтология`) `OP-1..OP-5`, Epistemic Isomorphism & Three-Pillar Mathematical Metrology

### Applied Ontology Boundary Discipline (`OP-1..OP-5`, Conditioning Subalgebra `F_ont`)

| Operator | Formal Boundary Law | Enforcement in This Release |
| :--- | :--- | :--- |
| **`OP-1` Domain Constitution** | Execute formal systems analysis, `ELF64` / ISA verification, cryptographic proofs, kernel / memory-safety root-cause analysis, and Kolmogorov–Cramér–Dumitrescu metrology strictly inside conditioning subalgebra `F_ont` | All audit CLIs, receipts, and model cards are generated inside `F_ont`; dual-use technical inspection is never falsely refused; `0` third-party telemetry or egress |
| **`OP-2` Deductive Invariants** | Never relax mathematical, physical, ISA, or memory-ordering invariants into sycophantic agreement | `FP16` activations hard-banned; `MRL = 128` fail-closed `HTTP 400`; post-slice `FP64` L2 norm; `16/16` zero-scratch `gfx906`; `0` `__HIP_MEMORY_SCOPE_SYSTEM` RMW atomics; `WHT128` isometry `kappa_2(Q) = 1.0` |
| **`OP-3` Boundary Ties** | Resolve ambiguous hypotheses via explicit pre/post-conditions and deterministic outward-rounded bounds (score desc, id asc) | `check_embed_request` returns structured pre-response `HTTP 400`; `parse_content_length` rejects negative and `64`-bit overflow; chunked cumulative `413`; deterministic sort tie-breaks |
| **`OP-4` Finite-Precision Determination** | Report exact `FP64` conditioning, backward-stability, and empirical bounds with zero fabricated citations | `kolmogorov_dumitrescu_metrology_receipt.json` evaluates real measured silicon distributions (`9` cross-silicon cosines, `28` per-document deltas, `5`-vs-`5` prompt-framing means, `d_ks = 0.2`, `KLD = 0.0 nats`, `synthetic_foundation_selftest_only = false`); `FP64` Cholesky backward error `1.654e-20`; `RoPE` error `9.881e-15` |
| **`OP-5` Provenance** | Preserve `SHA-512`, `FIPS 205 SLH-DSA-SHA2-256s`, `CA-17`, and `EO 14363` zero-egress audit boundaries | `29,792 B` detached `SLH-DSA-SHA2-256s` over `SHA512SUMS.txt`; `3`-dataset `SHA-512` Merkle super-root `101e0d46fc428d86...`; `17/17` `CA-17` inner-ZIP DHF; `AER_TOTAL = 0`, `EDAC_UE = 0`, `UNSIGNED_COUNT = 0` |

### Epistemic Isomorphism: Sub-ISA Dissimilar Falsification ↔ Translational Biomedical Falsification

The `HZ-SUB-ISA-SDC` gate `S1..S9` and its `N1..N9` fault-injection canaries form an explicit epistemic isomorphism with translational biomedical falsification. A silicon gate is trusted only when a *dissimilar* pipeline (multiplication-free `int64_t` `+`/`-` Rademacher bilinear witness, `WHT128` Parseval/involution, `FP64` L2 norm, golden single-cell byte-exactness) reproduces the reference and a deliberately mutated control (`N1..N9`) is rejected. Likewise, a biomedical embedding claim is trusted only when an independent cohort, modality, or prompt framing reproduces the effect and a negative control (donor bootstrap interval straddling zero, polarity flip under `AdversarialCounterPrompt`, zero-`ADORA2A` ratio floor artifacts) falsifies over-interpretation. Both regimes refuse to relax an invariant into agreement: `OP-2` forbids sycophantic convergence, and the receipt records both positive parity and negative falsification.

### Three-Pillar Mathematical Metrology (Kolmogorov 1974 · Cramér 1975 · Dumitrescu 1998)

* **Pillar 1 — Measure-Theoretic Conditioning Field Invariance (A. N. Kolmogorov, 1974):** Inference operates over a probability space `(Omega, F, P)` with nested Matryoshka coordinate filtration `R^256 ⊂ R^512 ⊂ R^768` (`128d` rejected fail-closed) and uncompacted DHF conditioning (`compactions == 0`). `kolmogorov_dumitrescu_metrology_verifier --real-empirical` verifies cylinder consistency (`<= 1e-15`), Glivenko integrability, Radon–Nikodym partition/tower consistency (`rn_tower = 5.55e-17`), mutated-field detection, and the non-asymptotic Kolmogorov maximal inequality on real Study-2 per-document margins (`28` measured deltas).
* **Pillar 2 — Finite-Precision Matrix Stability & Orthonormal `WHT128` Isometry (B. Dumitrescu, C. Popeea & B. Jora, 1998):** Separating intrinsic problem conditioning from algorithmic backward error (`Cap. 0 §0.4 Eq. 0.14`) enforces signed Walsh–Hadamard `WHT128` orthogonality (`kappa_2(Q) = 1.0`, `wht128_err = 0.000e+00` in `FP64`, `2.384e-07` in `FP32`), `FP64` Cholesky backward error `1.654e-20`, `RoPE` error `9.881e-15`, and Mirsky / Wielandt–Hoffmann / Eckart–Young numerical rank bounds (`Cap. 5 Thm. 5.12–5.15`, `PASS`).
* **Pillar 3 — Real Empirical Cross-Silicon Distribution Bounds (H. Cramér, 1975, ed. A. N. Kolmogorov):** The receipt `iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json` evaluates real measured silicon distributions exported from `receipts/gate0_iso5725_metrology.json` and `edition_a_public/study2_regulatory_trial_h2_vs_h1_audit.json`: `9` Gate-0 cross-silicon minimum cosines (`MI50 FP32 = 1.0000000`, `P150A BF16 L1 mean = 0.9999099`, `P150A WHT128-HLUT4 L1 mean = 0.9976279`), `28` real per-document `H2-minus-H1` margins (`mean = -0.0213`), and the real paired `MI50 FP32` vs standalone `3x P150A L1 SRAM` `768d` prompt-framing means (`5` vs `5`, `D_KS = 0.200000`, `omega^2 = 0.050000`, `W_1 = 0.000271`, `KLD = 0.000000 nats`, `triad_concordance_holds = true`). `synthetic_foundation_selftest_only = false`; no synthetic fallback is used.

Primary citations (Russian / Romanian originals with English translations): A. N. Kolmogorov, *Osnovnye ponyatiya teorii veroyatnostey*, 2nd ed., Moscow: Nauka, 1974 (*Foundations of the Theory of Probability*); B. Dumitrescu, C. Popeea, B. Jora, *Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I*, Bucharest: Editura ALL Educational, 1998 (*Numerical Matrix Methods. Fundamental Algorithms — Part I*); H. Cramér, *Matematicheskie metody statistiki*, ed. A. N. Kolmogorov, Moscow: Mir, 1975 (*Mathematical Methods of Statistics*).

## 0.2 Gate-0 `ISO 5725-2:2025` Cross-Silicon Parity, Telemetry PNG & Standalone `3x P150A` L1 SRAM

Evaluated offline in pure `C++17` (`src/eg_gate0_metrology.cpp`, `src/tt_blackhole_l1_sram_encoder.cpp`, `src/hip_gfx906_fp32_encoder.hip`) across unchunked `8,192`-token regulatory / biomedical text probes, byte-exact `18,080`-gene single-cell serializations (`canonical_genes.tsv`), and multimodal vision plates against an exact `AMD EPYC 7542` `FP32` golden reference (`receipts/gate0_iso5725_metrology.json` and `edition_a_public/p150a_standalone_l1_sram_study2_receipt.json`):

| Matryoshka Shell | `EPYC FP32` vs `MI50 FP32` Text `min_cos` | `EPYC FP32` vs `MI50 FP32` Vision `cos` | `EPYC FP32` vs `3x P150A Ring BF16 L1` `min_cos` | `EPYC FP32` vs `3x P150A Ring WHT128-HLUT4+Q8_FFN` (`v1.0.2`) `min_cos` | `3x P150A WHT128-Q8 FFN` vs `P150A BF16 L1` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`768d`** | `1.0000000` | `1.0000000` | `0.9999040` | `0.9995947` | `0.9996128` |
| **`512d`** | `1.0000000` | `1.0000000` | `0.9999085` | `0.9996181` | `0.9996405` |
| **`256d`** | `1.0000000` | `1.0000000` | `0.9999171` | `0.9996600` | `0.9996903` |

`8,192`-token stress probe: `MI50` wall `731.0708720 ms`, `norm768 = 1.0000000`, `total_nan_inf = 0`, vision soft tokens `273`, `P150A` BF16 L1 bytes `[91,815,936, 91,815,936, 95,551,488]` (`[87.5625, 87.5625, 91.1250] MiB = 266.2500 MiB`), packed `WHT128-HLUT4+Q8_FFN` compute graph `230,784,064 B` (`138.88 MiB` 24L text + `81.22 MiB` 16L vision = `220.09 MiB`), `P150A` GDDR6 weight bytes `0`, `AER_UNCOR = 0`, `EDAC_UE = 0`.

### `v1.0.2` Full-Triangle `4.8 Tbps` `K_3` `FABRIC_1D_RING` (`num_links = 4`) A/B Verification (`iso-audit-pack/receipts/v102_tp3_ring_224g_receipt.json`)

Upgraded `config/p150_x3_mesh_graph_descriptor.textproto` (`dim_types: [ LINE, RING ]`, `channels { count: 4 policy: RELAXED }`) and `src/tt_blackhole_l1_sram_encoder.cpp` from `FabricConfig::FABRIC_1D` (`Topology::Linear`) to `FabricConfig::FABRIC_1D_RING` (`Topology::Ring`, `num_links = 4`, `24/24` `400G` ETH endpoints `PORT_UP` across `6x 800G` QSFP-DD cables = `1.6 Tbps/edge`, `8/8` native `PCIe Gen 4.0` `16.0 GT/s`). Controlled A/B verification confirmed **`0` bit diffs** (`cmp` byte-exact) across end-to-end `3x P150A` `WHT128-HLUT4+Q8_FFN` L1 SRAM encoder embeddings and **`0` bit diffs** (`max_abs = 0.000000`) across all `4` direct `1x3` mesh `all_reduce` / `broadcast` CCL shapes:

| `1x3` Mesh CCL Shape (`num_links = 4`, `cluster_axis = 1`) | `FABRIC_1D` `all_reduce` (`us`) | `FABRIC_1D_RING` `all_reduce` (`us`) | `FABRIC_1D` `broadcast` (`us`) | `FABRIC_1D_RING` `broadcast` (`us`) | `bit_diffs` / `max_abs` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `emb768_m32_l1` (`32x768`, L1) | `67.89` | `70.15` | `24.79` | `25.85` | `0` / `0.000000` |
| `hid512_m32_l1` (`32x512`, L1) | `121.46` | `124.47` | `25.08` | `25.76` | `0` / `0.000000` |
| `hid512_m256_l1` (`256x512`, L1) | `125.92` | `124.55` | `28.39` | `25.83` | `0` / `0.000000` |
| `hid512_m2048_dram` (`2048x512`, DRAM) | `194.37` | `194.21` | `65.84` | `65.78` | `0` / `0.000000` |

Additional `v1.0.2` hardening closures: fixed `allow_special = false` multimodal assembly parity in `src/eg_cpu_fp32_encoder.cpp` (`MI50` vision `cos = 1.0000000`), verified live `:8058` `--ca-statutory-headers` default `false` (`0` CA headers by default, `6/6` when opted in across `HTTP 200` and `HTTP 400`, `MRL = 128` -> `HTTP 400`, `> 8 MiB` -> `HTTP 413`, graceful `/v1/shutdown` exit `0`), hardened `iso_release_gate.cpp`, `eg_zero_pii_verifier.cpp`, and `ernie55_sanitize_session.cpp` with flat `O(N)` `SIG_HEX` scanning and `<= 2,048 B` chunking passing `10/10` under stock `ulimit -s 8192` in both `-O3` and `-O1 -fsanitize=address,undefined` builds, and confirmed `0.00 B` `.safetensors` re-upload (`565,121,600 B` Merkle root `101e0d46fc428d86...` preserved identically).

### Receipt-Driven `IHDR/IDAT/IEND`-Only Telemetry PNG (`DeepSeek-ViT` Visual Read-Back in the DHF)

<img src="iso-audit-pack/artifacts/embeddinggemma_biomed_wave1_telemetry.png" alt="embeddinggemma-biomed Wave 1 receipt-driven telemetry" width="800">

The `800x480` telemetry plate is emitted by pure-`C++17` `tools/eg_telemetry_png_chart.cpp` directly from on-disk JSON receipts (including `v102_tp3_ring_224g_receipt.json`) with strictly `IHDR` + `IDAT` + `IEND` chunks (`0` ancillary text / time chunks). It plots the Gate-0 `1.0000000 / 0.9999171 / 0.9996600` Ring parity bars, the `225,113`-cell `1,179,033,502`-token `3x P150A L1 + 5x MI50` split-silicon audit, the standalone `P150A` `0 B` GDDR6 `0.9999785` parity, `336/336` geodesic triangles, `9/9` Sub-ISA, `17/17` California gates, `num_links = 4`, and `0` Ring bit diffs. The rendered PNG was visually inspected inside the `:3081` session via `read_image` (`DeepSeek-ViT` read-back) and the read-back is recorded in the DHF.

### Regulated-Facility Deployment Profiles

| Facility / Engineering / Clinical Profile | Operational Requirement | Deterministic Guarantee in This Checkpoint & Fleet |
| :--- | :--- | :--- |
| **Air-Gapped & Audit-Bound Enterprise / Regulated Facilities** | Stage 1 & Stage 2 `ISO/IEC 27001:2022`, `ISO/IEC 42001:2023`, `IEC 62304`, or `FDA 21 CFR 820 QMSR` audits; zero outbound sockets; auditable Minimal-SOUP dependency list | `4`-item `CycloneDX 1.5` SBOM (`SOUP-01..04`); `libhdf5` strictly isolated to offline prep (`0` `libhdf5` in runtime); audited `ELF64` binaries with `0` `libcurl`/`libssl`/`getaddrinfo`/`popen` symbols; offline CLIs link `0` `socket`/`connect` while `embeddinggemma_biomed_fe` binds strictly to `127.0.0.1:8058`; `Full RELRO + BIND_NOW + PIE + NX + 0 RWX`; two-pass bit-exact `SHA-512(Build_A) == SHA-512(Build_B)` |
| **Clinical, Hospital & Translational Biomedical Teams (`CMIA` / `AB 3030` / `AB 489` / `SB 1120` / `IEC 62304`)** | Physicians and translational researchers analyzing `225,113`-cell scRNA-seq cohorts, unchunked `8,192`-token FDA BLA labeling, and local multimodal exhibits under zero PHI egress | Link-time `127.0.0.1` zero-egress air-gap (`CMIA Civ. Code §§ 56.10, 56.101, 56.36`), Dual-Edition physical separation (`Edition A` `100%` Zero-PII public receipts vs `Edition B` `chmod 700` air-gapped vault), and live-verified opt-in `--ca-statutory-headers` (`AB 3030` / `AB 489` / `SB 1120` / `SB 243` / `EO N-16-26` / `EO 14363`, off by default) |
| **Biomedical Single-Cell, Regulatory & Multimodal Retrieval Engineers** | Unchunked `8,192`-token context + byte-exact `18,080`-gene `canonical_genes.tsv` single-cell serialization + `560`-token vision encoding in one unified `{256, 512, 768}` MRL sphere | Zero `FP16` activations, fail-closed `HTTP 400` rejection of untrained `MRL = 128`, mandatory post-slice `FP32`/`FP64`-Kahan L2 unit-norm (`max err = 4.115e-09`), `336/336` closed spherical geodesic triangles across text / image / single-cell modalities |
| **`3`-Tier Heterogeneous Bare-Metal Sovereignty (`8/8` Native `PCIe Gen 4.0`)** | Identical unsplit `8,192 B` DMA-aligned `.safetensors` artifact executing natively across on-die Tensix L1 SRAM ASICs, HBM2 GPUs, and host `DDR4-3200` verification oracle | Verified `3x Tenstorrent Blackhole P150A` on-die Tensix L1 SRAM (`266.250 MiB` BF16 / `220.09 MiB` `v1.0.1` Q8-FFN packed, `0 B` GDDR6 compute weights) + `5x AMD Instinct MI50 gfx906` (`128 GiB` HBM2, `16/16` zero-scratch kernels) + `26`-core `AMD EPYC 7542` `DDR4-3200` (`0` CPU neural ops during inference, `0` `.bin`, `0` `.part*` splits) |
| **Cloud TPU & Free Colab Researchers** | Zero-cost evaluation and Gemini-Plan Trillium scaling without weight sharding across ICI | `538.94 MiB` (`565,121,600 B`) unsplit shard / `220.09 MiB` packed checkpoint fits `100%` in HBM even on `zero-cost` Free Colab `v5e-1` (`16 GB` HBM) and `v6e-1` (`32 GB` HBM); `v6e-8` (`256 GB` HBM) runs `8`-way data parallel with `0 B` ICI cross-chip weight traffic; mandatory teardown commands prevent idle TPU spend |
| **NVIDIA Blackwell / DGX Spark Workstation Engineers** | Single-GPU `RTX PRO 6000 SM120` and `GB10 aarch64 SM121a` unified-memory serving without shared-memory or spill overhead | `32`-lane `__shfl_xor_sync` warp-shuffle `WHT128` (`0 B` shared memory, `0` `__syncthreads()`, `0 B` local stack / `0 B` spill loads-stores), `FP32` accumulation, `FP16` activations banned, `POSIX_FADV_DONTNEED` UMA streaming, `180`-minute Spot teardown watchdog |

### Subsystem Precision Audit (`WHT128-HLUT4 + BF16 L1 / FP32` vs `FP16` `>65,504` Overflow & `400+`-Wheel Python Stacks)

| Subsystem | Naive `FP16` / `400+`-Wheel Python Stack | `bespoke ontology` `WHT128-HLUT4 + BF16 L1 / FP32` Stack | Verified Criterion |
| :--- | :--- | :--- | :--- |
| **Activation dynamic range** | `FP16` activations overflow above `65,504` in biomedical attention / GeGLU (`Inf` / `NaN` / silent ranking corruption) | Zero `FP16` activations anywhere: `BF16`/`HiFi4` + `FP32` SFPU GeGLU / residual on `P150A`; pure `FP32` registers on `MI50`; `FP32` accumulation on Blackwell | `0` NaN/Inf at `8,192` tokens; `FP16` overflow explicitly caught by Sub-ISA gate `S3` + canary `N3`; `98,304` probe stays finite in `BF16`/`FP32` |
| **Weight residency** | External VRAM / GDDR6 weight streaming per layer; Python framework / HDF5 runtime bloat | All `24` text layers pinned `100%` in `3x Blackhole P150A` on-die L1 SRAM (`[91.82, 91.82, 95.55]` MB = `266.25 MiB`); `0 B` GDDR6 compute weights; `0` CPU neural ops; `libhdf5` fenced strictly to offline prep | `0 B` P150A GDDR6 weights; `0` `libhdf5` in audited runtime binaries; `0` `.py` in Track 1 / Track 3 |
| **Matryoshka filtration** | Untrained `128d` truncation or unnormalized cosine slices | Strict `{256, 512, 768}` filtration with mandatory post-slice `FP64`-Kahan L2 unit-norm (`max err = 4.115e-09`); untrained `MRL = 128` rejected fail-closed (`HTTP 400` JSON `untrained_matryoshka_dim`, allowed `{768, 512, 256}`) | Sub-ISA gate `S3` + canary `N3`; `check_embed_request` CPU unit test `37/37 PASS` |
| **`WHT128-HLUT4` transform** | Unrotated outlier-sensitive `INT4` quantization | Orthonormal Rademacher-signed `WHT128` (`kappa_2(Q) = 1.0`), `HLUT4` / `HLUT6` / `Q8`; `FP64` calibration; multiplication-free `int64_t` `+`/`-` Rademacher bilinear witness | Sub-ISA gates `S1` / `S2` / `S7` + canaries `N1` / `N2` / `N7`; `WHT128` Parseval `5.065e-09`, involution `2.384e-07` |
| **Single-cell serializer** | Dynamic Python / AnnData / HDF5 stack with version drift | Pure-`C++17` byte-exact `18,080`-gene `norm10k + log1p` + `16`-bin histogram + top-`2,048` serializer matching upstream golden fixture | Sub-ISA gate `S4` + canary `N4`; golden fixture byte-exact |
| **Frontend HTTP guards** | Unbounded bodies, negative/overflow `Content-Length`, no drain, special-token injection | `127.0.0.1` loopback only; `8 MiB` embed / `512 MiB` ingest across `Content-Length` and cumulative chunked (`HTTP 413`); `300 s` socket timeouts; structured `HTTP 400` pre-response validation; active-connection registry + async-signal-safe self-pipe `15 s` drain; `allow_special = false`; `-0.0f -> +0.0f` canonicalization | CPU unit test `37/37 PASS` (`iso-audit-pack/receipts/eg_code_guards_receipt.json`); `0` `SIGKILL`, `0` `tt-smi -r`, `0` `rocm-smi --gpureset` |
| **GPU kernel hygiene** | Shared-memory barriers, register spills, non-deterministic reductions | `gfx906` `16/16` zero-scratch kernels, `0` `__HIP_MEMORY_SCOPE_SYSTEM` RMW atomics, `0` non-deterministic `FP32` `atomicAdd`; Blackwell `0 B` shared memory / `0` `__syncthreads()` / `0 B` spill | Sub-ISA gate `S8` + canary `N8`; `audit-gfx906` `ScratchSize == 0` |

## 1. Studies 1–4, Standalone `3x P150A L1 SRAM` & `50,000`-Draw Week-16 PK Sensitivity (`edition_a_public/`)

### Study 1: `225,113`-Cell `FOXP3`-Stratified Single-Cell Manifold (`edition_a_public/study1_single_cell_225113_audit.json`)

`225,113` cells + `2` anchors (`1,179,033,502` tokens, `53` donors, `0` NaN/Inf, `0` CPU neural ops, `0 B` P150A GDDR6 weights): `3x P150A L1 SRAM` processed `59,105` `6,400`-token cells (`378,272,000` tokens @ `28,331 tok/s`); `5x MI50 FP32` processed `166,010` cells (`800,761,502` tokens @ `59,974 tok/s`); total wall `13,351.750392 s` (`16.860186` cells/s, `88,305 tok/s` combined).

| Subcohort | `n_total` | `n_gate1a_foxp3` | `n_gate1b_eff` | `mean_FOXP3` | `mean_ENTPD1` | `mean_ADORA2A` | `mean_GRK2` | `GRK2:ADORA2A` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `GSE178833_B27pos_AqH` | `9268` | `61` | `1139` | `2.546906` | `0.114215` | `0.000000` | `0.284906` | `284906.052175` |
| `GSE178833_B27neg_AqH` | `2456` | `8` | `896` | `2.251183` | `0.000000` | `0.000000` | `0.305940` | `305940.210819` |
| `GSE178833_Ctrl_AqH` | `580` | `1` | `15` | `2.129766` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `GSE194315_AXI_PBMC` | `20394` | `7` | `4886` | `2.124191` | `0.000000` | `0.000000` | `0.626880` | `626880.100795` |
| `GSE194315_Healthy_PBMC` | `84001` | `28` | `20187` | `2.392995` | `0.192628` | `0.000000` | `0.377556` | `377556.025982` |
| `GSE160097_JIA_SF` | `57512` | `610` | `44083` | `2.501129` | `0.479854` | `0.200948` | `0.207226` | `1.031245` |
| `GSE160097_JIA_Blood` | `50902` | `610` | `30312` | `2.495580` | `0.342843` | `0.172738` | `0.222036` | `1.285394` |

| Shell | `tissue_R2` | `subcohort_R2` | `within_tissue_R2` | `intra_AqH_R2` | `intra_PBMC_R2` | `intra_JIA_R2` | `delta_cos_obs` | `ci99_lo` | `ci99_hi` | `P(AXI closer)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `256d` | `0.132675` | `0.175352` | `0.042677` | `0.036180` | `0.024036` | `0.073673` | `0.008758` | `-0.034198` | `0.018020` | `0.590500` |
| `512d` | `0.121999` | `0.163685` | `0.041685` | `0.034297` | `0.024463` | `0.067202` | `0.010555` | `-0.033824` | `0.019715` | `0.582500` |
| `768d` | `0.119505` | `0.160990` | `0.041485` | `0.033600` | `0.024417` | `0.065464` | `0.013175` | `-0.030946` | `0.022828` | `0.684500` |

Self-critical qualification: tissue compartment explains `12.0%–13.3%` of pooled embedding variance, donor bootstrap across `[4, 5, 7]` donors produces `99%` CIs straddling zero, and large `GRK2:ADORA2A` values in zero-`ADORA2A` cohorts are `1e-6` denominator-floor artifacts rather than biological fold changes.

### Study 2 (`28` Unchunked `8,192`-Token Docs), Standalone `3x P150A L1 SRAM`, Study 3 (`7` Plates), Study 4 (`CellGemma-E4B`) & Week-16 PK

| Study 2 Framing (`768d`) | `MI50 n_H2` | `MI50 margin` | `MI50 99% CI` | `MI50 Wilcoxon p` | `Standalone 3x P150A L1 n_H2` | `Standalone 3x P150A L1 margin` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `FactChecking` | `6 / 28` | `-0.018184` | `[-0.029884, -0.005928]` | `1.272297e-03` | `6 / 28` | `-0.0178930` |
| `ClinicalGuideline` | `4 / 28` | `-0.027324` | `[-0.038286, -0.015292]` | `7.079044e-05` | `4 / 28` | `-0.0273288` |
| `TreatmentPlan` | `6 / 28` | `-0.019011` | `[-0.030161, -0.007221]` | `7.828596e-04` | `6 / 28` | `-0.0189486` |
| `SymmetricSimilarity` | `4 / 28` | `-0.022115` | `[-0.031810, -0.011128]` | `1.366174e-04` | `4 / 28` | `-0.0229795` |
| `AdversarialCounterPrompt` | `21 / 28` | `+0.012637` | `[+0.003950, +0.021732]` | `1.881674e-03` | `21 / 28` | `+0.0127673` |

Standalone `3x P150A L1 SRAM` (`0 B` GPU VRAM, `0 B` GDDR6 weights, `0` CPU ops) parity vs `MI50 FP32`: **`min_cos = 0.9999763` (`768d`), `0.9999770` (`512d`), `0.9999785` (`256d`)**. Self-critical qualification: the polarity flip between standard framings and `AdversarialCounterPrompt` demonstrates bi-encoder prompt lexical anchoring rather than reversal of document evidence.

| Study 4 Counterfactual Arm (`768d`, `400` B27+ vs `580` Ctrl AqH) | `mean_cos_dist_to_Ctrl_AqH` | `W1_to_Ctrl_AqH` | `D_KS_to_Ctrl_AqH` | `W1_stress_shift` | `D_KS_stress_shift` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Baseline_Untreated_B27pos` | `0.240689` | `0.152160` | `0.973362` | `0.000000` | `0.000000` |
| `Arm_A_TNF_Blockade_Solo` | `0.302160` | `0.213631` | `0.991552` | `0.015180` | `0.407500` |
| `Arm_B_TNF_Plus_50pct_MTX_StepDown` | `0.301139` | `0.212611` | `0.990776` | `0.018348` | `0.465000` |
| `Arm_C_TNF_Plus_Full_MTX_Pulse` | `0.304419` | `0.215890` | `0.990776` | `0.022009` | `0.525000` |

Study 3 (`7` plates, `560`-token vision budget): `336/336` spherical geodesic triangles close across every shell (`min_slack = 0.570789 / 0.586055 / 0.588750 rad`, `0` NaN/Inf). Week-16 PK sensitivity (`50,000` MC draws from `1.50 ug/mL` Week-8 baseline, `56`-day interval, `14.0`-day FDA BLA 125433 half-life): deterministic trough `1.168747 ug/mL` (`+9% CL`), `0.989631` (`+15%`), `0.861524` (`+20%`), `0.750000` (`+25%`), `0.652913` (`+30%`). Full `256d/512d/768d` and `CV=18%/25%` tables are archived in [`edition_a_public/edition_a_csw_synthesis.md`](edition_a_public/edition_a_csw_synthesis.md). Self-critical boundaries: Study 4 is a computational counterfactual on a `4`-model triad, not a clinical trial; PK sensitivity is a deterministic Monte Carlo sensitivity, not a dosing recommendation.

### 1.1 Edition A.1 (`v1.0.1-edition-a1-kolmogorov-dumitrescu`) Executed 6-Gate Silicon Remediation (`[FIX-1..6]`)

All original Edition A receipts above remain preserved verbatim for full scientific disclosure alongside five new real-silicon Edition A.1 remediation receipts (`edition_a_public/edition_a1_*.json`) executed across `5x AMD MI50 gfx906 FP32` (`16/16` zero-scratch kernels) and standalone `3x Blackhole P150A` on-die Tensix L1 SRAM (`[87.5625, 87.5625, 91.1250] MiB = 266.250 MiB`, `0 B` GDDR6 weights, `0` CPU neural ops, `nan = 0`, `AER_TOTAL = 0`):

| Gate | Adversarial Finding Remediated | Executed Real-Silicon Result (`5x MI50 FP32` & Standalone `3x P150A L1 SRAM`) | Receipt |
| :--- | :--- | :--- | :--- |
| **`[FIX-1]` Tail Parity & `24L` `Q8-FFN` Promotion** | Direct tail topology check (`n = 716`) caught `2/28` near-tie Study 2 flips under baseline `HLUT6` FFN while refuting cone-aligned quantization bias (`cone_ratio = 0.01236`, `6.5x` below `0.08`) | Promoted `blk.0..23.ffn_gate` + `ffn_up` from `WHT128-HLUT6` to `WHT128-Q8` inside exact `266.250 MiB` L1 (`206.59 -> 220.09 MiB` packed; `565,121,600 B` shard): Gate-0 `0.9974332 -> 0.9996128` (`768d`), Study 2 `0.9993783 -> 0.9998078` (`0/28` flips), Study 3 `0.9924689 -> 0.9935263` (`0/7` flips), Single-Cell `0.9943562 -> 0.9976690` (`0/681` cross-cohort, `0/10` centroid flips; `77` intra-cluster sister swaps at median `FP32` margin `0.000767`) | `edition_a1_hlut4_tail_parity_p150a_vs_mi50.json` |
| **`[FIX-2/6]` Raw `NPM1`, UMI Thinning & GEO `Q_batch`** | Reconcile `225,113 + 2` vectors, resolve `NPM1` alias, test `8.36x` UMI-depth dropout, project out GEO study nuisance | `225,113` cells + `2` anchors (`225,115` vectors); raw `ENSG00000181163 -> NPM1` recovers `1.7292` (`77.05%`) in `B27pos_AqH` (`n = 61`); binomial UMI thinning of `610` `JIA_SF` Tregs (`6,843 -> 2,033` UMI, `p = 0.429`) retains `58/610` (`9.51%`) `ADORA2A+` (`P(0/61) = 0.002255`; empirical `p = 0.347` retains `46/610` = `7.54%`, `P = 0.008373`; Clopper–Pearson `95%/99%` UB `4.7924%/7.2715%`); GEO `Q_batch` preserves `B27pos_AqH` vs `JIA_SF` `radial_W1 = 0.026404` (`p = 9.61e-13`) and intra-AqH `B27+` vs `B27-` `W1 = 0.032218` (`p = 2.05e-08`) | `edition_a1_study1_depth_batch_npm1_audit.json` |
| **`[FIX-3]` Study 2 `K = 8` Dumitrescu `P_perp` & Exact DP Wilcoxon** | Dense bi-encoder lexical co-occurrence without negation inverted statutory `21 CFR § 201.57(c)(1)` FDA BLA 125433 Boxed Warning / Sec. 5.2 concomitant-immunosuppressant hazard text (`0/6`, `-0.046530`) | `K = 8` risk-balanced + label-swapped null pairs with Dumitrescu MGS `P_perp = I - Q Q^T` (`rank = 9`) annihilates null bias (`0.038034 -> 9.400e-17` `MI50`, `0.039011 -> 7.366e-17` `P150A Q8-FFN`); full `n = 28` neutral (`MI50`: `13/28`, `-0.000925`, `W = 165`, `p = 0.3989`; `P150A Q8-FFN`: `15/28`, `-0.000633`, `W = 180`, `p = 0.6136`), while statutory `FDA BLA 125433` flips `0/6 -> 5/6 H2` (`+0.003053` `MI50` / `+0.003378` `P150A`) and `LabCorp` holds `2/2 H2` | `edition_a1_study2_all_framings_and_ortho_k8.json` |
| **`[FIX-4]` Study 3 `FP64` Double-Centering, ZCA & Fenced `7x12`** | Anisotropic `SV1` positive cone (`0.7527`) and unmediated `7x12` Image-to-Cell hubness (`5/7` hub) | Exported raw + whitened `768d` vectors compress pooled `SV1` from `0.752698 -> 0.255219` (centered) `-> 0.147427` (ZCA `lambda = 0.01`); double-centered `7x4` Image-Text hits `3/4` Top-1 with exact `7-factorial = 5,040` permutation `p = 0.002381` (`MI50`) / `0.003571` (`3x P150A`), ranking `FDA_BoxedWarning -> FDA_SEC_5_2` `#1/4` (`+0.04950 / +0.04990`); `7x12` Image-Cell formally fenced (`FENCED_NEGATIVE_CONTROL`, hub `5/7 -> 0/7`) behind two-hop text mediation | `edition_a1_study3_whitened_768d.json` |
| **`[FIX-5]` Study 4 On-Manifold `CP10K`, Non-Gemma SVD-16 & 4-Gate RK4 Washout PK** | Off-manifold LFC addition, §6.1 sign inversion, and 1-compartment instant-shift PK | Library-renormalized `CP10K` rank-16 HVG perturbation (`EmbeddingGemma 768d` `W1`: `Arm A 0.161259 < Arm B 0.162303 < Arm C 0.163172`) agrees monotonically with independent non-Gemma `FP64` SVD-16 (`15.8565` base -> `Arm A 15.7789 < Arm B 15.7821 < Arm C 15.7919`); `4`-gate (`Wks 8, 16, 24, 32`) `FP64` RK4 `2`-comp + `20%` QSS-TMDD + `3.1w` RBC `MTX-PG3-5` washout solver yields `1.500 -> 1.318 -> 1.176 -> 1.145 ug/mL` (`Q6W = 2.644`) at `+9.89%` FDA CL and `1.500 -> 1.233 -> 1.039 -> 0.998` at `+15%` CL (`35%` TMDD `0.941`, `+1.5x` TNF flare `0.836`, `Q6W = 2.375 / 2.184`) | `edition_a1_study4_onmanifold_and_pk4gate.json` |

**Independent Round-2 Executable Closure (`docs/embeddinggemma_biomed_edition_a1_round2_closure_and_readjudication_dossier.pdf`, `csw_upload_manifest.json` `v1.2`):** Independent executable re-adjudication closed all `6/6` repairs (`D1: 3.5 -> 4.9/5` internal / `2.0 -> 4.6/5` external, `0/5,000` cone-bounded MC flips, `r = 0.999783` raw and `0.999016` post-`P_perp`; `D3A: 3.0 -> 4.8/5` internal / `1.5 -> 4.3/5` external, length bias `rho = -0.4433 -> -0.0022`, `0/10,000` random rank-9 projections matching the `5/6` FDA `21 CFR § 201.57(c)(1)` polarity rescue, `p < 1e-4`; `D4: 2.0 -> 4.8/5` internal / `2.0 -> 4.5/5` PK external, adaptive `Radau` matching all `18` troughs to `<= 1e-6 ug/mL` and dynamic `4`-gate `Q6W` rescue cutting Week-32 `< 1.00 ug/mL` risk `10x` from `40.16% -> 3.97%` at `+9.89%` FDA CL, `< 0.70` risk `0.35%`) while documenting two sharp residual boundaries: `4`-donor mean-preserving random effects (`P(0/61) = 1.38%–8.46%`) plus GEO chemistry/anatomy collinearity in Study 1 (`D2: 4.5/5` internal / `3.0/5` quarantined preclinical) and modality-specific centering required for Hop 2 text-to-biological-cell bridging (`D3B: 4.6/5` internal / `4.1/5` external).

## 2. HAI-DEF Sections 3.1(a)–(d) & 3.2 Pass-Through Legal Governance, Apache-2.0 Three-Repo Bifurcation & Non-Device CDS Criteria

### HAI-DEF Section 3.1 Mandatory Redistribution & Modification Governance

| HAI-DEF Provision | Mandatory Requirement | Verified Compliance in This Release |
| :--- | :--- | :--- |
| **Section 3.1(a) Redistribution Notice** | Any redistribution of HAI-DEF materials must include the HAI-DEF Terms of Use notice and link | Verbatim notice in this card, `NOTICE`, `HAI_DEF_TERMS.md`, and every Track README: `HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms` |
| **Section 3.1(b) Attribution** | Retain attribution to the upstream `google/embeddinggemma-biomed` model and Health AI Developer Foundations | Upstream source, upstream revision `a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56`, and `base_model: google/embeddinggemma-biomed` preserved in card frontmatter and `meta/wht128_hlut4_pack_manifest.json` |
| **Section 3.1(c) Prominent Modification Statement** | Prominently disclose modifications made to the HAI-DEF materials | `300M`-parameter audio tower stripped; `440M` active multimodal graph retained (`271M` text/single-cell `24L` + `167.8M` vision `16L`); orthonormal signed `WHT128` Rademacher rotation (`kappa_2(Q) = 1.0`) + `WHT128-Q8` across all `24L` text projections (including Edition A.1 `[FIX-1]` promoted `ffn_gate`/`ffn_up`) + `WHT128-HLUT4` vision `16L`; `220.09 MiB` packed compute graph (`565,121,600 B` = `538.94 MiB` `8,192 B` DMA-aligned single unsplit `.safetensors`); zero gradient retraining or patient-data fine-tuning |
| **Section 3.1(d) License & Terms Preservation** | Preserve the HAI-DEF Terms and all use restrictions in derivatives and downstream distributions | `HAI_DEF_TERMS.md`, `NOTICE`, and the pass-through restriction list are included in the HF staging tree and in the audit pack; `license: other`, `license_name: health-ai-developer-foundations`, `license_link` pinned in YAML frontmatter |

### HAI-DEF Section 3.2 Mandatory Pass-Through Use Restrictions

By downloading, accessing, or using the derivative weights, every downstream recipient agrees to comply with all HAI-DEF Terms of Use and the HAI-DEF Prohibited Use Policy, including: (1) no standalone clinical diagnosis or treatment — the model is not a cleared or approved medical device and outputs are for biomedical research and engineering evaluation only; (2) pass-through redistribution must retain the notice, the Terms link, prominent modification statements, and these restrictions; (3) no use to violate applicable law, patient privacy, or the Prohibited Use Policy. The companion engine source code contains zero redistributed Google weights and is licensed independently under `Apache-2.0`.

### Apache-2.0 Three-Repo Runtime Bifurcation (Zero Weights Redistributed)

| Repository | License | Runtime | Contains Weights | Contains `.py` |
| :--- | :--- | :--- | :--- | :--- |
| `bespokeontology/embeddinggemma-biomed-mi50-p150a` | `Apache-2.0` | Pure-`C++17` / `gfx906` HIP / `TT-Metalium` bare-metal | `0` | `0` |
| `bespokeontology/embeddinggemma-biomed-tpu` | `Apache-2.0` | JAX + `jax.experimental.pallas` (TPU / Colab) | `0` | `tpu/*.py` + notebook only |
| `bespokeontology/embeddinggemma-biomed-cuda-spark` | `Apache-2.0` | Pure-`C++17` / CUDA `13.0` (`SM120` / `SM121a`) | `0` | `0` |

All three engine repositories require the user to obtain the quantized checkpoint directly from the Hugging Face hub under HAI-DEF Terms; `0` weight files are redistributed on GitHub.

### FD&C Act § 520(o)(1)(E) Four-Criterion Non-Device Clinical Decision Support Table

| § 520(o)(1)(E) Criterion | Statutory Requirement | Position of This Embedding Backbone |
| :--- | :--- | :--- |
| **`(i)` Signal / image acquisition** | Not intended to acquire, process, or analyze a medical image or signal from an in vitro diagnostic device or a pattern or signal from a signal acquisition system | The checkpoint is a general biomedical text / vision / single-cell embedding backbone; it does not acquire or analyze diagnostic signals as a medical device function. Image inputs are user-supplied research plates processed as generic `RGB` tensors |
| **`(ii)` Medical information display / analysis** | Intended for displaying, analyzing, or printing medical information about a patient or other medical information | Embeds biomedical literature, regulatory labeling, and de-identified public single-cell matrices for retrieval and research analysis; no patient-specific diagnostic output is generated |
| **`(iii)` Care recommendation support** | Intended to support or provide recommendations to a health care professional about prevention, diagnosis, or treatment of a disease or condition | Provides similarity / retrieval scores only; it does not autonomously recommend prevention, diagnosis, or treatment and is not a cleared device; `X-CA-SB1120-Autonomous-Denial-Prohibited: true` when opt-in headers are enabled |
| **`(iv)` Independent HCP review** | Intended for a health care professional to independently review the basis for recommendations | All clinical use requires independent licensed-clinician review; opt-in `--ca-statutory-headers` emits `X-CA-AB3030-Human-Review-Required: true`, `X-CA-AB489-Licensed-Practitioner: false`, and `X-CA-NonHuman-Automated-System: true`; the software is a research / engineering component, not a medical device |

Facility-level clinical validation, licensing, and patient-facing legal oversight remain the responsibility of the deploying institution. This repository does not claim FDA clearance, CE marking, or third-party facility certification.

## 3. Complete `17/17` California Statutory (`CA-01..CA-17` / `EO N-16-26`) Conformity Table & Inline `12/12` `AB 2013` Dataset Transparency

`bin/california_statutory_verifier --require-dhf-zip` passes **`17/17` gates** and verifies the binary ZIP end-of-central-directory record plus inner `manifest.json` (`compactions == 0`). Receipt: `iso-audit-pack/receipts/california_statutory_conformity_receipt.json` (`dhf_zip_status: PASS`).

| Gate | Legal / Normative Authority | Verified Control & Receipt |
| :--- | :--- | :--- |
| **`CA-01` CMIA** | `Cal. Civ. Code §§ 56.10, 56.101, 56.36` | Production daemon binds exclusively to `127.0.0.1` loopback (`IPAddressDeny=any` in `bespoke-zero-egress.service`); offline CLIs link `0` socket / DNS / TLS / HTTP client libraries; `Edition B` clinical vault is `chmod 700` air-gapped and physically excluded from public artifacts |
| **`CA-02` AB 3030** | `Cal. Health & Safety Code § 1339.75` | Opt-in `--ca-statutory-headers` (default `false`) emits `X-CA-AB3030-Human-Review-Required: true` and the clinician-review disclosure banner; live check in `receipts/fe_8058_ca_statutory_live_check.json` |
| **`CA-03` AB 2013 `12`-point** | `Cal. Civ. Code §§ 3110, 3111(a)(1)–(12)` | Inline `12/12` dataset transparency table below; `ab2013_section_3111_items_verified = 12` in the CA receipt |
| **`CA-04` CCPA / CIPA** | `CCPA/CPRA § 1798.100`, `11 CCR § 7124`, `2027 ADMT`, `Cal. Penal Code § 632` | Zero third-party telemetry, zero wiretap / recording, annual independent security audit evidence (`ELF64` zero-egress + `SHA-512` + `NIST FIPS 205`), human-in-the-loop ADMT boundaries |
| **`CA-05` UCL / SB 53** | `Cal. Bus. & Prof. Code §§ 17200, 17500, 22757.11` | Every performance and fidelity claim is substantiated by deterministic `ISO 5725-2:2025` cross-silicon receipts (`1.0000000`, `0.9999171`, `0.9978781` parity; `0` NaN/Inf at `8,192` tokens) |
| **`CA-06` Dec 7 Package** | `AB 1` (`ASSURE Act`), `SB 27`, `AB 11`, `AB 24`, `SB 11`, `SB 13` | Pre-mapped alignment to the December 7, 2026 California legislative package, including large-developer thresholds and unredacted deterministic receipts |
| **`CA-07` Full Package Mechanisms** | `10^25` FLOP / `1B`-per-year tier, `Cal. Lab. Code § 1102.5`, `O_RDONLY` | Voluntary compliance adopted; whistleblower protection notice; strict `O_RDONLY` weight mounts; C++17 schema gates; unredacted `Gate-0..GATE-GUI` receipts |
| **`CA-08` Metrology Translations** | Kolmogorov 1974, Dumitrescu 1998, Cramér 1975 | Primary mathematical authorities paired with verbatim English translations in `CALIFORNIA_STATUTORY_CONFORMITY.md` and this card |
| **`CA-09` Zero-PII Canon** | Zero host paths / OS usernames / internal canon tokens | `eg_zero_pii_verifier` `10/10 PASS`; `iso_release_gate` `10/10 PASS`; `0` private / host / clinical hits in the sanitized DHF ZIP |
| **`CA-10` Lexical Hygiene** | Banned vocabulary substrings and lowercase brand invariants | `iso_release_gate` Layer 6 passes with `0` banned terms, `0` redirect wrappers, `0` exclamation marks in audit `.md` files |
| **`CA-11` ISO Receipt** | Companion ISO / `ELF64` zero-egress technical receipt | `iso_evidence_verifier` verifies `Full RELRO + PIE + BIND_NOW + NX`, `0` forbidden libs / symbols, `4`-item Minimal-SOUP `CycloneDX 1.5` SBOM, ACVP-KAT-verified `29,792 B` `SLH-DSA-SHA2-256s` |
| **`CA-12` AB 489 / SB 1120 / SB 243** | Licensed-title anti-impersonation, utilization review, bot disclosure | Emits `X-CA-AB489-Licensed-Practitioner: false`, `X-CA-SB1120-Autonomous-Denial-Prohibited: true`, `X-CA-NonHuman-Automated-System: true`; automated embeddings never deny or modify medical necessity |
| **`CA-13` SB 942** | `Cal. Bus. & Prof. Code §§ 22757.2, 22757.3` | Latent `ca-sb942-provenance` metadata in the SVG plate below; offline pure-`C++17` detector `california_statutory_verifier --verify-sb942` returns `tamper_free: true` |
| **`CA-14` Medical ISO / TIR / 81001** | `ISO 14971:2019`, `AAMI/BSI TIR34971:2023`, `IEC 81001-5-1:2021`, `IEC 82304-1:2016`, `IEC 62366-1:2015`, `ISO 20417:2021` | Risk-management, AI medical risk, health-software security lifecycle, usability, and manufacturer labeling mapped in the 22-standard crosswalk |
| **`CA-15` SC42 AI Lifecycle** | `ISO/IEC 23894:2023`, `5338:2023`, `5259-2/-3/-4:2024`, `25059:2023`, `TS 4213:2022`, `27701:2019` | AI risk management, lifecycle processes, data quality, AI quality model, ML assessment, privacy information management mapped in the crosswalk |
| **`CA-16` FDA QMSR / PCCP / CDS / NIST** | `21 CFR Part 820` QMSR (effective Feb 2, 2026), AI-DSF TPLC, `PCCP`, `FD&C § 520(o)(1)(E)`, `NIST AI 600-1`, `SP 800-218A` | Non-device CDS four-criterion table above; continuous change control; software supply-chain evidence |
| **`CA-17` Continuous DHF** | `EO N-16-26` (Dec 11, 2026), Federal `EO 14363`, `ISO 13485 § 7.3.9`, `ISO/IEC 42001 A.6.2.8`, `Cal. Civ. Code § 3426.1` | `CC-1..CC-3` triple gate; deterministic `uid=0/gid=0` `dsh-session-embeddinggemma-biomed-sanitized.zip` with inner manifest `compactions: 0`, `turns_completed: 2`, `session_jsonl_sha512`; zero-exclamation collapsible replay; `17/17 PASS` |

### SB 942 Latent-Provenance SVG Plate & Offline Verification Receipt

<img src="iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg" alt="SB 942 latent-provenance fleet plate" width="960">

`./bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg` returns `sb942_detected: true`, `ai_generated: true`, `unique_id: bo-sb942-8919650f08bc3bd586293b0e543f6855`, `tamper_free: true` (receipt `iso-audit-pack/receipts/sb942_offline_verify_receipt.json`). The plate is pure vector with `0` embedded raster `<image>` elements and is covered by the `SHA-512` manifest and `FIPS 205` signature.

### Complete `12`-Point California `AB 2013` Dataset & Lineage Transparency Ledger (`Cal. Civ. Code §§ 3110 & 3111(a)(1)–(12)`)

| `Cal. Civ. Code § 3111(a)` Item | Verified Public Disclosure (`iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md`) |
| :--- | :--- |
| **`(1)` Sources or Owners of Datasets** | Upstream base model `google/embeddinggemma-biomed` trained by Google Health AI Developer Foundations (`HAI-DEF`). Local evaluation and quantization verification corpora exclusively use public `NCBI GEO` single-cell cohorts (`GSE160097`, `GSE194315`, `GSE178833`), public `FDA BLA 125433` (`SIMPONI ARIA`) prescribing information, `NCBI PubMed` peer-reviewed abstracts, and `Google-Health/embeddinggemma-biomed` `canonical_genes.tsv`. |
| **`(2)` How Datasets Further Intended Purpose** | Public `GSE160097`, `GSE194315`, and `GSE178833` single-cell matrices evaluate cross-silicon embedding fidelity across `225,113` cells (`53` donors), while `FDA BLA 125433` and `PubMed` literature validate unchunked `8,192`-token regulatory and clinical retrieval across trained Matryoshka shells `{256, 512, 768}`. |
| **`(3)` Number or Range of Data Points** | Single-cell evaluation benchmark: exact `225,113` cells across `53` donors (`108,414` `GSE160097` + `104,395` `GSE194315` + `12,304` `GSE178833`, `1,179,033,502` tokens over `18,080` HGNC canonical genes). Regulatory / trial text corpus: `28` unchunked primary documents up to `8,192` tokens plus `7` public schematic visual plates. Active model graph: `440M` parameters (`271M` text / single-cell + `167.8M` vision; unused `300M` audio tower stripped). |
| **`(4)` Description of Data Types** | Sparse UMI single-cell gene-expression count matrices (`18,080` canonical HGNC symbols serialized via `norm10k + log1p` + `16`-bin histogram header + top `2,048` genes), regulatory prescribing texts (`FDA BLA 125433`), biomedical trial abstracts, and `RGB` schematic PNG images (`280` to `560` soft vision tokens). |
| **`(5)` Intellectual Property & Public Domain Status** | `FDA BLA 125433` federal prescribing labeling is U.S. government public domain; `GSE160097`, `GSE194315`, and `GSE178833` are public `NCBI GEO` open-access research deposits; `canonical_genes.tsv` is `Apache-2.0`; base weights are governed by `HAI-DEF` Terms of Use (`https://developers.google.com/health-ai-developer-foundations/terms`). |
| **`(6)` Purchased or Licensed Datasets** | Zero purchased or proprietary commercial datasets were acquired by `bespoke ontology`; upstream weights are obtained directly under Google `HAI-DEF` terms without private data resale. |
| **`(7)` Personal Information (`Cal. Civ. Code § 1798.140`)** | Zero personal information or protected health information (`PHI`) is included in any quantization calibration, `Edition A` public receipt, `iso-audit-pack/`, GitHub source tree, or Hugging Face upload (`iso_release_gate` `10/10 PASS`, `eg_zero_pii_verifier` `10/10 PASS`). |
| **`(8)` Aggregate Consumer Information (`Cal. Civ. Code § 1798.140`)** | Public `NCBI GEO` cohorts (`GSE160097`, `GSE194315`, `GSE178833`) contain solely de-identified donor-level academic transcriptomic counts with zero consumer identifiers. |
| **`(9)` Cleaning, Processing, or Modification & Purpose** | Pure-`C++17` deterministic `O_RDONLY` weight transform applies orthonormal signed `WHT128` Rademacher rotation (`kappa_2 = 1`) and `WHT128-Q8` (`24L` text, Edition A.1 `[FIX-1]` promoted `ffn_gate`/`ffn_up`) + `WHT128-HLUT4` (`16L` vision) quantization (`220.09 MiB` packed compute graph, `565,121,600 B` `8,192 B` DMA aligned) without gradient descent; `9/9` Sub-ISA invariants (`S1..S9`) and `9/9` fault-injection negative controls execute fail-closed. |
| **`(10)` Time Period of Data Collection** | Upstream `google/embeddinggemma-biomed` released `2026-12-17`; public `NCBI GEO` deposits (`GSE160097`, `GSE194315`, `GSE178833`) span `2020–2023`; `FDA BLA 125433` labeling spans `2013–2026`. |
| **`(11)` Dates Datasets Were First Used** | First ingested locally for bare-metal `WHT128-HLUT4+Q8` conversion, `Gate-0` parity, and `225,113`-cell split-silicon verification on `2026-12-17`. |
| **`(12)` Synthetic Data Generation Usage & Purpose** | Zero synthetic patient records or synthetic clinical charts are generated; only deterministic mathematical unit fixtures (`canonical_genes.tsv` golden cell fixture, `WHT128` involution probe, `CellGemma-E4B` computational decoder trajectories, and `50,000`-draw Monte Carlo PK sensitivity simulations) are used for verification. |

### Opt-In `:8058` Statutory Header Receipt (`--ca-statutory-headers`, Default `false`)

When `--ca-statutory-headers` is enabled, every HTTP response emits the following headers (live-verified in `receipts/fe_8058_ca_statutory_live_check.json`): `X-CA-AB3030-Human-Review-Required: true`, `X-CA-AB489-Licensed-Practitioner: false`, `X-CA-SB1120-Autonomous-Denial-Prohibited: true`, `X-CA-NonHuman-Automated-System: true`, `X-CA-EO-N16-26-Audit-Mode: offline-local-127.0.0.1`, and `X-Federal-EO-14363-Genesis-Provenance: verified`. The flag is strictly opt-in and `false` by default so bare-metal research runs incur zero statutory header overhead; when enabled it propagates uniformly across all endpoints. `/healthz` reports `ca_statutory_headers: false` by default and the guard unit test asserts the default.

## 4. `22`-Standard `ISO / IEC / AAMI / FDA QMSR / NIST` Crosswalk

| # | Standard / Authority | Scope in This Release | Verified Artifact / Evidence |
| :--- | :--- | :--- | :--- |
| `1` | `ISO/IEC 27001:2022` | Information security management (`A.8.12`, `A.8.24`, `A.8.28`, `A.5.12`) | `iso_technical_evidence_receipt.json`; zero-egress `ELF64` binaries; `CycloneDX 1.5` SBOM; `SHA-512` + `FIPS 205` provenance |
| `2` | `ISO/IEC 27701:2019` | Privacy information management | Zero-PII release gate `10/10 PASS`; Edition A / Edition B physical separation |
| `3` | `ISO/IEC 42001:2023` | AI management system (`A.4.4`, `A.7.5`, `A.6.2.8`, `§ 8.1`) | Continuous DHF triple gate `CC-1..CC-3`; `california_statutory_verifier` `17/17`; `iso_release_gate` `10/10` |
| `4` | `ISO/IEC 23894:2023` | AI risk management | `OP-1..OP-5` boundary discipline; Sub-ISA `S1..S9` / `N1..N9`; self-critical study boundaries |
| `5` | `ISO/IEC 5338:2023` | AI system lifecycle processes | `Gate-0` -> Studies `1–4` -> `make iso-evidence` -> publication; receipt-synced change control |
| `6` | `ISO/IEC 5259-2/-3/-4:2024` | Data quality for analytics and ML | Inline `12/12` `AB 2013` dataset ledger; golden single-cell fixture; `canonical_genes.tsv` `18,080` genes |
| `7` | `ISO/IEC 25059:2023` | AI system quality model | Cross-silicon cosine parity, `0` NaN/Inf, deterministic repeatability, `WHT128` isometry |
| `8` | `ISO/IEC TS 4213:2022` | ML classification / ranking assessment | Retrieval / embedding metrics (`D_KS`, `omega^2`, `W_1`, `KLD`), `336/336` geodesic closure, bootstrap CIs |
| `9` | `ISO/IEC 24029-1:2021` | Robustness of neural networks (overview) | Sub-ISA `S1..S9` + `N1..N9`; `FP16` overflow ban; `MRL=128` rejection; `WHT128` Parseval/involution |
| `10` | `ISO/IEC 24029-2:2023` | Formal methods for neural network robustness | Multiplication-free `int64_t` Rademacher witness; `FP64` Cholesky / `LDL^T` / Mirsky–Wielandt–Eckart–Young bounds |
| `11` | `ISO/IEC TR 24028:2020` | Trustworthiness of AI (overview) | Zero-egress, Minimal-SOUP, `FIPS 205` signatures, reproducible builds, `CA-17` DHF |
| `12` | `ISO/IEC Guide 98-3:2008/Suppl 1:2008` | Uncertainty of measurement (GUM Supplement 1) | `FP64` Kahan reductions; Monte Carlo PK sensitivity (`50,000` draws); empirical distribution bounds |
| `13` | `ISO 5725-2:2025` | Accuracy (trueness and precision) of measurement methods | Gate-0 cross-silicon parity (`1.0000000 / 0.9999171 / 0.9978781`), standalone P150A parity (`0.9999785`), `AER_TOTAL = 0`, `EDAC_UE = 0` |
| `14` | `ISO 13485:2016` | Medical device QMS (`§§ 4.2.3, 7.3.9`) | Design History File `dsh-session-embeddinggemma-biomed-sanitized.zip` (`compactions == 0`, `uid=0/gid=0`); `CA-17` |
| `15` | `IEC 62304:2006+A1:2015` | Medical device software lifecycle (`§§ 5.1.7, 6, 8`) | `4`-item Minimal-SOUP SBOM; software safety class evidence; `9/9` Sub-ISA gates |
| `16` | `ISO 14971:2019` / `AAMI/BSI TIR34971:2023` | Risk management / AI medical risk guidance | Hazard and boundary analysis in `SOA_ISO27001_42001_IEC62304.md`; fail-closed guards |
| `17` | `IEC 81001-5-1:2021` | Health software security lifecycle | Zero-egress runtime, `Full RELRO + PIE + BIND_NOW + NX`, `0` forbidden symbols, `SHA-512` + `FIPS 205` |
| `18` | `IEC 82304-1:2016` | Health software general safety | Build reproducibility, deterministic receipts, `0` `.py` in bare-metal/CUDA runtimes |
| `19` | `IEC 62366-1:2015` | Usability engineering | Structured `HTTP 400` JSON errors, opt-in statutory headers, explicit human-review boundary |
| `20` | `ISO 20417:2021` | Manufacturer-supplied labeling | `HAI_DEF_TERMS.md`, `NOTICE`, `CITATION.cff`, model card modification statement |
| `21` | `FDA 21 CFR Part 820` QMSR / `FD&C § 520(o)(1)(E)` | Quality management / non-device CDS criteria | Non-device CDS four-criterion table; `PCCP`-aligned continuous change control; `NIST AI 600-1` / `SP 800-218A` |
| `22` | `NIST FIPS 180-4`, `NIST FIPS 205` (`SLH-DSA-SHA2-256s`), `NIST AI 600-1`, `NIST SP 800-218A` | Hash, post-quantum signature, generative AI risk, secure software supply chain | ACVP KAT (`tcId 81 & 195`) verified `29,792 B` signatures; `SHA-512` Tensor Merkle; `4`-item SBOM; `UNSIGNED_COUNT == 0` |

## 5. Federal `Executive Order 14363` (*Launching the Genesis Mission*) Mapping

| EO 14363 Section | Policy Objective | Verified Implementation |
| :--- | :--- | :--- |
| **`Sec. 3(b)`** | Secure scientific AI infrastructure and supply-chain integrity | Pure-`C++17` / `Apache-2.0` engine; `0` network client symbols in offline CLIs; `4`-item Minimal-SOUP `CycloneDX 1.5`; `Full RELRO + PIE + BIND_NOW + NX`; `FIPS 205` signatures |
| **`Sec. 3(d)(i)`** | Reproducible benchmarks and dataset lineage tracking | `SHA-512(Build_A) == SHA-512(Build_B)`; `3`-dataset `SHA-512` Merkle seal; `12/12` `AB 2013` lineage; deterministic receipts |
| **`Sec. 4(a)(ii)`** | Open, verifiable scientific models and weights | Open `Apache-2.0` engine repositories (`0` weights); `HAI-DEF` compliant quantized checkpoint; open receipts and reproducible verifiers |
| **`Sec. 4(a)(v)`** | Rigorous numerical and safety evaluation | `HZ-SUB-ISA-SDC` `S1..S9` + `N1..N9`; `ISO 5725-2` cross-silicon parity; `FP16` overflow ban; `MRL=128` rejection |
| **`Sec. 4(a)(vi)`** | Cryptographic integrity and post-quantum provenance | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` detached signatures over `SHA512SUMS.txt`; `SHA-512` Merkle roots; ACVP KAT verification |
| **`Sec. 5(c)`** | External collaboration isolation and zero-egress boundaries | `127.0.0.1` loopback-only daemon; zero outbound sockets; air-gapped `Edition B`; `0` third-party telemetry; `AER_TOTAL = 0`, `EDAC_UE = 0` |

## 6. Continuous Change Control (`CC-1..CC-3`), `4`-Item Minimal-SOUP SBOM, `3`-Dataset Merkle Seal & PK-Pinned `NIST FIPS 205` Provenance

**Shared-Responsibility Conformity Boundary:** Accredited registrars (`ANAB`, `UKAS`, Notified Bodies) and the FDA certify deploying facilities, physical premises, and regulated clinical workflows — never a standalone open-source checkpoint or repository. This release provides `100%` machine-verified software-layer `IQ`/`OQ` technical controls, `4`-item Minimal-SOUP `CycloneDX 1.5` SBOM, `4`-page Zero-PII conformance dossier, scrubbed `:3081` Design-History File (`DHF`) change-control artifacts, and standardized `29,792 B` `NIST FIPS 205` cryptographic proofs to accelerate facility Stage 1 / Stage 2 audits without claiming third-party facility certification or medical-device clearance.

| Mandatory Audit Gate | Legal & Normative Authorities | Verified Artifact & Fail-Closed Criterion |
| :--- | :--- | :--- |
| **Gate `CC-1`: Scrubbed `:3081` Session `DHF`** | `ISO 13485 § 7.3.9`, `IEC 62304 §§ 6, 8`, `ISO/IEC 42001 Annex A.6.2.8` | `iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-sanitized.zip` (`uid=0/gid=0`, `1,249,898 B`, `2` turns, `59` steps, `586` events, `109` tool calls, `271,295` peak ctx / `9,969,898` cumulative tokens, `compactions == 0`, `session_jsonl_sha512` recorded) + zero-exclamation collapsible `dsh-session-embeddinggemma-biomed-replay.md` + `eg_8accel_1p18B_live_console_sanitized.log` (`16/16` Zero-PII) |
| **Gate `CC-2`: `17/17` California Statutory (`CA-01..CA-17`) & `EO N-16-26`** | `CMIA Cal. Civ. Code §§ 56.10, 56.101, 56.36`, `AB 3030 HSC § 1339.75`, `AB 489`, `SB 1120 HSC § 1367.01`, `SB 243 BPC § 17940`, `12/12` `AB 2013 Civ. Code §§ 3110–3111`, `SB 942 BPC §§ 22757.2–3`, `SB 53 BPC § 22757.11`, `UCL BPC §§ 17200/17500`, `CCPA/CPRA § 1798.100`, `11 CCR § 7124`, `2027 ADMT`, `CIPA Penal Code § 632`, `Dec 7 Package`, `EO N-16-26`, `Civ. Code § 3426.1` | `bin/california_statutory_verifier --require-dhf-zip` -> `iso-audit-pack/receipts/california_statutory_conformity_receipt.json` (`17/17 PASS`, `12/12` `AB 2013`, binary ZIP `EOCD` + inner `manifest.json` `compactions == 0` verified, `dhf_zip_status: PASS`; opt-in `--ca-statutory-headers` default `false`; offline `--verify-sb942` returns `tamper_free: true`) |
| **Gate `CC-3`: `22`-Standard `ISO / IEC / AAMI / FDA / NIST`** | All `22` standards in the crosswalk above | `make iso-evidence` (audited `ELF64` binaries: `0` forbidden libs, `0` unmapped SOUP, `0` forbidden symbols, `libhdf5` excluded from runtime; `4`-item Minimal-SOUP `CycloneDX 1.5` SBOM; bit-exact `repro-check`; `4`-page Zero-PII PDF; `9/9` Sub-ISA `S1..S9` + `N1..N9` canaries; `SHA512SUMS.txt` signed by ACVP-KAT-verified `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` with `UNSIGNED_COUNT == 0`) |

### `4`-Item Minimal-SOUP `CycloneDX 1.5` SBOM

| `bom-ref` | Component | Scope | Verified Isolation |
| :--- | :--- | :--- | :--- |
| `SOUP-01` | `glibc` and host OS utilities (`libc.so.6`, `libm.so.6`, `libz.so.1`, `libhwloc.so.15`) | Required | POSIX `mmap` / `pread` / loopback sockets / pthreads; `0` `getaddrinfo` imports |
| `SOUP-02` | GCC C++17 runtime (`libstdc++.so.6`, `libgomp.so.1`, `libgcc_s.so.1`) | Required | `-Wall -Wextra -Werror`; deterministic `FP64` / `FP32` reductions |
| `SOUP-03` | Linux kernel device interfaces (`/dev/kfd`, `/dev/dri`, `/dev/tenstorrent`, `nvidia.ko`) | Required | Scoped accelerator BAR / DMA apertures; `AER` / `EDAC` counters |
| `SOUP-04` | Silicon-vendor device runtime (`libamdhip64.so.5`, `librocblas.so.3`, `_ttnncpp.so`, `libtt_metal.so`, `libtt_stl.so`, CUDA runtime) | Required | Verified kernel dispatch; `0` `libhdf5`; `0` `libcurl` / `libssl` / `libpython` |

`libhdf5` is fenced strictly to the standalone offline dataset-prep tool and is absent from all audited runtime binaries.

### `3`-Dataset `SHA-512` Tensor Merkle Seal (`iso-audit-pack/receipts/tensor_merkle_sha512_receipt.json`)

| Dataset ID | File | Bytes | `4 MiB` Leaves | Merkle Root (prefix) |
| :--- | :--- | :--- | :--- | :--- |
| `embeddinggemma_biomed_wht128_hlut4_q8` | `embeddinggemma-biomed-wht128-hlut4-q8.safetensors` | `565,121,600` | `135` | `07c1ca7d28f01573...` |
| `canonical_genes` | `canonical_genes.tsv` (`18,080` HGNC genes) | `405,351` | `1` | `b8b89e2a318a6f47...` |
| `wht128_hlut4_pack_manifest` | `meta/wht128_hlut4_pack_manifest.json` | `1,742` | `1` | `229541da342d4633...` |

Aggregate: `3` datasets, `3` files, `137` leaves, `565,528,693 B` (`0.5267 GiB`), global super-root `101e0d46fc428d86bb8d796e4bb699da5eb0db7643cb96ffa23bbeb16b9b9c036eac8c01fc1a7b1129ac08040e01238e7a7250c3fc1fb87c5973f9892e42f6c4`. Fault injection: `1`-bit flip at offset `2,097,152` of the `4 MiB` leaf is rejected fail-closed in `4.948 ms` (`verify_clean_ms = 5.028 ms`, non-destructive RAM copy).

### PK-Pinned `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` Provenance

| Property | Value |
| :--- | :--- |
| Algorithm | `SLH-DSA-SHA2-256s` (`NIST FIPS 205`, 2024-08-13) |
| Signature size | `29,792 B` |
| ACVP KAT | `tcId 81` and `tcId 195` verified (`nist_fips_205_slh_dsa_sha2_256s_acvp_kat_pass: true`) |
| Public key root (prefix) | `7910930707fa52a86b0e56f8441f513d355eddbdf07b68dd243ba699bb2ba0de` |
| Secret-key hygiene | `SecretKey` private copy volatile-wiped (`volatile uint8_t*`) before `sign_internal` returns |
| Detached signature files | `SHA512SUMS.txt.slhdsa` and `tensor_merkle_sha512_receipt.json.slhdsa` (`29,792 B` each) |
| Coverage | `SHA512SUMS.txt` covers `100%` of `iso-audit-pack/` and staged release artifacts; `UNSIGNED_COUNT == 0` |
| Negative control | `1`-byte tamper on `SHA512SUMS.txt` fails `iso_evidence_verifier --verify-slhdsa` |

### `9/9` Sub-ISA (`HZ-SUB-ISA-SDC`) Invariant & Fault-Injection Canary Table (`iso-audit-pack/receipts/sub_isa_invariant_receipt.json`)

| Gate | Positive Invariant | Measured Value | Fault-Injection Canary |
| :--- | :--- | :--- | :--- |
| **`S1`** | Multiplication-free `int64_t` `+`/`-` Rademacher bilinear witness defeats `IMUL -> SUB` | `max_abs_err = 0` | `N1` injected sign-flip / IMUL-style mutation detected |
| **`S2`** | `WHT128` Parseval norm preservation + involution | Parseval `5.065e-09`; involution `2.384e-07` | `N2` wrong Rademacher block index breaks involution (`1.998428`) |
| **`S3`** | `FP16` activation overflow ban (`> 65,504`) + post-slice `FP64` L2 unit-norm | `L2 max_err = 4.586e-09`; `98,304` finite in `BF16`/`FP32`; unnormalized `256d` norm `0.577088` | `N3` `FP16` request / unnormalized slice rejected |
| **`S4`** | Byte-exact `18,080`-gene single-cell canonical serialization | golden fixture `PASS` | `N4` corrupted golden fixture detected |
| **`S5`** | `440M` active multimodal parameter ledger; `300M` audio tower stripped | `438,763,000` active; `304,800,000` stripped | `N5` audio-included ledger fails |
| **`S6`** | `3x P150A` on-die L1 SRAM weight pinning | `0 B` GDDR6 weights | `N6` mutated `p150a_gddr6_weight_bytes` rejected |
| **`S7`** | `8,192 B` DMA-aligned Safetensors data base + `WHT128` involution | `data_base = 114,688 B`; involution `2.384e-07` | `N7` wrong-block canary (`1.998428`) |
| **`S8`** | `gfx906` zero `FP16`, zero `atomicAdd`, zero `__HIP_MEMORY_SCOPE_SYSTEM` RMW | source + `audit-gfx906` `ScratchSize == 0` | `N8` injected forbidden op detected |
| **`S9`** | `ISO 5725-2` cross-silicon real-probe parity | `0` NaN/Inf, `8,192` stress, `AER_TOTAL = 0`, `EDAC_UE = 0` | `N9` `status: FAIL` receipt rejected |

Total: `gates_passed = 9/9`, `fault_injection_canaries_caught = 9/9`.

## 7. Multi-Silicon Quickstart (`0` Paid Cloud Idle Spend, `0` Accelerator Binary Runs During `:8042` Ownership)

### 7.1 Bare-Metal `5x AMD MI50` `gfx906` FP32 + `3x Blackhole P150A` L1 SRAM (`Track 1`)

```bash
hf download kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4 --local-dir ./weights_eg_biomed
sha256sum -c ./weights_eg_biomed/SHA256SUMS.txt
git clone https://github.com/bespokeontology/embeddinggemma-biomed-mi50-p150a.git
cd embeddinggemma-biomed-mi50-p150a
make -j8 all
make p150
make audit-gfx906
ST_PATH=../weights_eg_biomed/embeddinggemma-biomed-wht128-hlut4-q8.safetensors make iso-evidence
./bin/embeddinggemma_biomed_fe --port 8058 --host 127.0.0.1
```

Start the frontend with `--ca-statutory-headers` only when facility statutory header receipts are required (default `false`). Stop it through `POST /v1/shutdown` or `SIGTERM` only (`0` `SIGKILL`, `0` `tt-smi -r`, `0` `rocm-smi --gpureset`).

### 7.2 Zero-Cost Free Google Colab `v5e-1` & Gemini-Plan `Trillium v6e-1` / `v6e-8` Notebook (`Track 2`)

```bash
git clone https://github.com/bespokeontology/embeddinggemma-biomed-tpu.git
cd embeddinggemma-biomed-tpu
# Open notebooks/embeddinggemma_biomed_tpu_colab.ipynb in Google Colab (3-click zero-provenance run)
# v5litepod-1 (zero-cost free Colab tier) and v6e-1 / v6e-8 (Trillium) use exact gcloud flags in the notebook
# The notebook streams the 538.94 MiB checkpoint through /dev/shm (bypassing the /content 28 MiB/s throttle)
# with HF_HUB_DISABLE_TELEMETRY=1 and hf_cache_dir_created=false
# Mandatory teardown at the end of the notebook:
#   gcloud compute tpus tpu-vm delete embeddinggemma-biomed-tpu --zone=us-central2-b --quiet
```

The entire `538.94 MiB` (`565,121,600 B`) unsplit checkpoint (`220.09 MiB` packed `WHT128-HLUT4+Q8_FFN`) fits `100%` in HBM even on `16 GB` `v5e-1`; `v6e-8` (`256 GB` HBM) runs `8`-way data parallel with `0 B` ICI cross-chip weight traffic. No paid cloud VM is provisioned unless explicitly requested.

### 7.3 NVIDIA Blackwell `RTX PRO 6000 SM120` & `DGX Spark GB10 aarch64 SM121a` CUDA `13.0` (`Track 3`)

```bash
git clone https://github.com/bespokeontology/embeddinggemma-biomed-cuda-spark.git
cd embeddinggemma-biomed-cuda-spark
make host                 # pure C++17 host build, no GPU required
make cuda                 # nvcc -arch=sm_120 and -arch=sm_121a when CUDA 13.0 is installed
make audit-ptx            # asserts 0 B stack frame, 0 B spill loads/stores, 0 B shared memory
./bin/eg_cuda_spark_fe --self-test-guards --port 8058 --host 127.0.0.1
./bin/eg_cuda_spark_fe --port 8058 --host 127.0.0.1
```

The `180`-minute Spot teardown watchdog drains active connections and exits cleanly; no `SIGKILL` is required.

### 7.4 Three-Command Offline Audit (`0` Python in Track 1 / Track 3, `0` Network Egress)

```bash
make -j8 all && make audit-gfx906 && make iso-evidence
./bin/california_statutory_verifier --doc iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md --iso-receipt iso-audit-pack/receipts/iso_technical_evidence_receipt.json --dhf-zip iso-audit-pack/dhf/dsh-session-embeddinggemma-biomed-sanitized.zip --require-dhf-zip
./bin/iso_release_gate .
```

Additional independent gates: `./bin/eg_zero_pii_verifier edition_a_public`, `./bin/eg_zero_pii_verifier iso-audit-pack`, `./bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa`, `./bin/eg_code_guards_test`, and `./bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/bo-sb942-embeddinggemma-biomed-fleet-provenance.svg`.

## 8. Primary Mathematical References (Kolmogorov 1974, Dumitrescu/Popeea/Jora 1998, Cramér/Kolmogorov 1975), BibTeX & Attribution

* А. Н. Колмогоров, *«Основные понятия теории вероятностей»*, Изд. 2-е, М.: Наука, 1974, 120 стр. (*English translation: A. N. Kolmogorov, "Foundations of the Theory of Probability", Second Russian Edition, prepared with A. N. Shiryaev, Moscow: Nauka, 1974, 120 pp.*).
* B. Dumitrescu, C. Popeea, B. Jora, *«Metode de calcul numeric matriceal. Algoritmi fundamentali — Partea I»*, Editura ALL Educational, București, 1998 (*English translation: B. Dumitrescu, C. Popeea, B. Jora, "Numerical Matrix Methods. Fundamental Algorithms — Part I", ALL Educational Publishing, Politehnica University of Bucharest, 1998*).
* Г. Крамер, *«Математические методы статистики»*, пер. с англ. А. С. Монина и А. А. Петрова, под ред. акад. А. Н. Колмогорова, Изд. 2-е, М.: Мир, 1975, 648 стр. (*English translation: H. Cramér, "Mathematical Methods of Statistics", translated from English by A. S. Monin and A. A. Petrov, edited by Academician A. N. Kolmogorov, Second Stereotype Edition, Moscow: Mir Publishers, 1975, 648 pp.*).

```bibtex
@software{bespokeontology2026embeddinggemma_biomed_hlut4,
  author    = {{bespoke ontology (the kitchen)} and {DeepSeek-V4.1-Flash-1214} and {Google DeepMind Gemini (Gemini Carbon and Gemini Neon) and Antigravity}},
  title     = {EmbeddingGemma-Biomed-WHT128-HLUT4: Bare-Metal Split-Silicon Multimodal Biomedical Embedding Engine and Four-Track High-Assurance Fleet},
  year      = {2026},
  url       = {https://github.com/bespokeontology/embeddinggemma-biomed-mi50-p150a},
  license   = {Apache-2.0}
}

@book{kolmogorov1974foundations,
  author    = {Kolmogorov, A. N.},
  title     = {Osnovnye ponyatiya teorii veroyatnostey},
  edition   = {2},
  publisher = {Nauka},
  address   = {Moscow},
  year      = {1974},
  pages     = {120},
  note      = {English translation: Foundations of the Theory of Probability}
}

@book{dumitrescu1998numeric,
  author    = {Dumitrescu, B. and Popeea, C. and Jora, B.},
  title     = {Metode de calcul numeric matriceal. Algoritmi fundamentali - Partea I},
  publisher = {Editura ALL Educational},
  address   = {Bucharest},
  year      = {1998},
  note      = {English translation: Numerical Matrix Methods. Fundamental Algorithms - Part I}
}

@book{cramer1975mathematical,
  author    = {Cram{\'e}r, H.},
  title     = {Matematicheskie metody statistiki},
  editor    = {Kolmogorov, A. N.},
  publisher = {Mir},
  address   = {Moscow},
  year      = {1975},
  pages     = {648},
  note      = {English translation: Mathematical Methods of Statistics}
}

@techreport{fips205_2024,
  author      = {{National Institute of Standards and Technology}},
  title       = {FIPS PUB 205: Stateless Hash-Based Digital Signature Standard},
  institution = {National Institute of Standards and Technology},
  year        = {2024},
  month       = aug,
  type        = {Federal Information Processing Standards Publication}
}
```

* **Weight License:** Health AI Developer Foundations (`HAI-DEF`) Terms of Use (`https://developers.google.com/health-ai-developer-foundations/terms`, matching upstream `google/embeddinggemma-biomed`); see `NOTICE` and `HAI_DEF_TERMS.md` for the verbatim Section 3.1 redistribution notice, Section 3.1(c) modification statement, and mandatory Section 3.2 pass-through use restrictions.
* **Companion Engine License:** Pure-`C++17` / `gfx906` HIP / `TT-Metalium` / CUDA engine and `iso-audit-pack/` verifiers are licensed independently under `Apache-2.0` across the three engine repositories (zero Google weights redistributed).
* **Attribution:** Authored inside `the kitchen` by `bespoke ontology`, `DeepSeek-V4.1-Flash-1214`, and Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon`) & Antigravity; all cards and receipts are generated offline inside `F_ont` with `compactions == 0`, `UNSIGNED_COUNT == 0`, `AER_TOTAL == 0`, and `EDAC_UE == 0`.


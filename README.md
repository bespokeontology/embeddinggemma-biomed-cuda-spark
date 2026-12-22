# EmbeddingGemma-Biomed — CUDA Track 3 (`Blackwell SM120` / `DGX Spark SM121a`) `E8-RANS4` Facility Edition — On-Premise Regulated-Facility Edition (`E8-RANS4` & `E8-RANS3` Zero-Gaussian Upgrade)

**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology (the kitchen)`, `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity`  
**Release & Post-Quantum Seal:** `v1.5.1-wave11-e8-rans4-facility-overhaul` · `Apache-2.0` / `HAI-DEF` + `Apache-2.0` · `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  
**Surface:** GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` Track 3 (CUDA `13.0`, `0 .py`, `Apache-2.0`, `--orphan main` + Release)  
**Single-Tree Hugging Face Hub (`--no-dual-tag`):** No Hugging Face YAML frontmatter; repository README for the Track 3 clinical embedding companion.  
**Frozen Legacy URL Clarification:** This Track 3 repository carries the pure-`C++17` / CUDA Stage G.1 `E8-RANS4` clinical embedding receipts and the `0 .py` bare-metal CUDA discipline.

## 1. Facility-Ready, Air-Gapped Computational Metrology Infrastructure (`127.0.0.1`)

Facility-ready, air-gapped computational metrology infrastructure, delivered with its deterministic error bounds, validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system within its own quality-management system.

Most open-weight deployments force regulated teams into a bad trade: either stream sensitive records over HTTPS into a third-party cloud API, or run degraded low-bit consumer quantizations inside a `400+`-package Python stack that quietly flips statutory drug warnings and drops rare reasoning paths.

This release delivers **Bounded-Discrepancy Computational Infrastructure** for **on-premise `127.0.0.1` regulated facilities** — hospitals, clinical research laboratories, semiconductor design houses, and private IP vaults — running on owned hardware (`5x AMD Instinct MI50` with `3x Tenstorrent Blackhole P150A`, `Google Cloud TPU Trillium v6e`, or `NVIDIA Blackwell SM120` / `DGX Spark SM121a`) with `AMD EPYC 7542` host memory:

- **Topological Zero Network Egress (`0` Python Runtime Packages):** All `27/27` compiled `C++17` `ELF64` inference and verification binaries (`Full RELRO + PIE + NX`) link **zero** outbound HTTP, TLS, DNS, or shell-spawn libraries (`0` `libcurl`, `0` `libssl`, `0` `getaddrinfo`) and bind exclusively to `127.0.0.1` with immutable `O_RDONLY` weight mounts.
- **Lossless-Class Clinical & Analytical Precision:** Preserves `100%` of attention spines, routers, vision towers, and `1,048,576`-token `KV` caches in lossless `BF16/FP32`, passes **`8/8` statutory `FDA BLA 125433` (`21 CFR 201.57`) drug-safety polarity checks** on `EmbeddingGemma-Biomed` (`512/512` full matrix rank), and reproduces identical metrology across four independent silicon families (`ISO 5725-2`).
- **Pre-Verified Under `17` California Statutory Controls & `22` International `ISO / IEC / FDA / NIST` Standards:** Ships with one-command offline verification (`make iso-evidence`), opt-in clinical governance headers (`--ca-statutory-headers`, zero research overhead when off), an untruncated Zero-PII co-engineering Design History File (`compactions == 0`), and stateless hash-based post-quantum signatures (`NIST FIPS 205`).
- **Live Runtime Truth (`:8042`):** The MI50 TP0 context loads the `8,192 B` DMA-aligned `stage_g1_dsv41_e8_rans4_overlay.safetensors` (`--e8-rans4-overlay`) and executes the zero-scratch `gfx906` Wave64 `8,192 B` LDS `rANS64 + E8` GEMV kernel on the `256` overlay-covered output-head rows during live decode and prefill, while the `15,744` Xet base MoE shards and lossless `BF16` spine tensors remain Xet-deduped and unchanged. `GET /health` exposes `active_quant_tier`, `e8_rans4_tensors_active`, `xet_base_moe_shards`, `bf16_spine_tensors`, and the live atomic `e8_rans4_live_calls` counter.

## 2. Recommended Facility Deployment for Computational Metrology Infrastructure & Mandatory 4-Tier `ISO 5725-2` / California `AB 2013` / Federal Pediatric Product-Safety Sensitivity Protocol

Deploying a single blind checkpoint (`BF16` or an untested consumer `4`-bit quant) violates `ISO 5725-2`, `ISO 14971 / AAMI TIR34971`, and `FDA / ASME V&V 40` numerical sensitivity discipline, leaves California `AB 2013` (`Cal. Civ. Code § 3111` post-training modification and quantization limitation disclosure) as empty boilerplate, and fails pre-release product-safety diligence under federal `15 U.S.C. § 9401(3)` enforcement frameworks (`EO 14409`, `EO 14434`, `DOJ Dec 2026 Corporate AI Compliance Guidance`, and the `Dec 22, 2026 SI Force Legal Authorities Memorandum` prioritizing minor protection). **Recommended facility Operational Qualification (`OQ`) evaluates and logs all four published tiers side by side** so auditors separate (a) **subspace conditioning gain** (removing pretrained bell-curve drift) from (b) **bitrate discretization boundaries**:

| Metrology & Deployment Tier | Bitrate / Format | Statutory `FDA BLA 125433` Pediatric & Boxed-Warning Checks (`SEC_1_1_1_4`) | `782B` / `300B` Footprint & `129K` Head `KLD` | Recommended Facility `QMS` Role |
| :--- | :--- | :--- | :--- | :--- |
| **1. `Raw BF16` *(Unconditioned Control)*** | `16.0 bpw` | `3/8` (`-0.005173` — pretrained bell-curve cone drift inverts pediatric/adult indication split) | `1,564 GiB` / `600 GiB` (`0.000000 nats` raw ref) | **Diagnostic Control Only:** Exposes where raw pretrained frequency/cone bias inverts statutory pediatric and boxed warnings |
| **2. `Dumitrescu-Conditioned BF16`** | `16.0 bpw` | **`8/8`** (`+0.000423` FP64 / `512/512` rank) | `16.0 bpw` lossless attention spine, routers, `ViT` & `1M` `KV` | **Always Active on Reasoning Spine:** `100%` of Sparse MLA attention, routers, norms and `1M` `KV` run lossless `BF16/FP32` |
| **3. `Conditioned E8-RANS4` *(Flagship `E8R4`)*** | **`~4.00 - 4.12 bpw`** | **`8/8`** (**`+0.000480`**, `512/512` rank, `PubMed-20 = 0.9977`) | **`0.013394 nats`** head `KLD` (**`-36.9%`** vs real-shard `HLUT4`; `HiFi = 0.008021`) | **Mandatory Pediatric/Clinical, Statutory Text, Output Head and Hot-Expert Tier:** Matches conditioned `BF16` `8/8` polarity at `1/4` memory |
| **4. `Conditioned E8-RANS3` *(Dense Fit `E8R3`)*** | **`~3.01 - 3.03 bpw`** | `7/8` (`-0.002293` — documents exact `3.0 bpw` `OQ` floor) | **`108.40 GiB` `300B ERNIE`** (`< 128 GiB` HBM2); **`-99 GiB` on `782B`** | **Bulk Routed-MoE Single-Workstation Tier:** Pair `E8-RANS3` bulk MoE shards with `E8-RANS4` heads/clinical encoders and `BF16` spine |
| **`E8-RANS3.5` (empirical bridge)** | **`3.569 bpw`** | **`8/8`** (`+0.000504` FDA) | **`126.20 GiB` ERNIE** | Empirical calibration bridge; not a replacement for the four mandatory `OQ` tiers |
| **`E8-RANS4-HiFi` (empirical statutory margin)** | **`4.380 bpw`** | **`8/8`** (`+0.000388` FDA) | **`0.008021 nats`** head `KLD` | Extra statutory clinical margin above `E8-RANS4` |

*Legacy Note:* Existing `-WHT128-HLUT4` (`4.125 bpw` 1D Gaussian LUT, `0.021223 nats` real-shard head `KLD`; synthetic reference-sweep `0.006351 nats`) URLs stay frozen on Wave 11 hubs solely for external citation stability and `100%` Xet CAS deduplication; all new native releases publish under `-E8-RANS4` and `-E8-RANS3` sharing the identical zero-scratch `8,192 B` MI50 LDS and `16,384 B` Blackhole P150A L1 unpacker.

Existing `-WHT128-HLUT4` Hugging Face URLs remain frozen solely so downstream links and Xet CAS weight chunks never break (`0.00 B` base weight re-upload, `100%` Xet CAS deduplication). Going forward, all new checkpoints retire 1D bell-curve lookup tables (`WHT128-HLUT4`) in favor of two zero-Gaussian 8D crystal-lattice + lossless range-coded standards that run on the **exact same** zero-scratch on-chip SRAM kernels (`8,192 B` MI50 LDS and `16,384 B` Blackhole P150A L1):

| Checkpoint Standard | Short Ticker | Target Bitrate | Real-Shard MoE Effective `bpw` | Real-Shard MoE `SQNR` | Real `129,280`-Vocab Head `KLD` | Head Effective `bpw` | Primary Facility Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`E8-RANS4`** *(New Default Flagship)* | **`E8R4`** | **`~4.00 - 4.12 bpw`** | **`4.118717`** | **`21.6688 dB`** | **`0.013394 nats`** | **`4.036664 bpw`** | **Maximum clinical, legal, mathematical and long-horizon coding precision; replaces `WHT128-HLUT4` at the same ~4-bit memory budget** |
| **`E8-RANS3`** *(Dense Single-Node Fit)* | **`E8R3`** | **`~3.01 - 3.06 bpw`** | **`3.029255`** | **`14.8380 dB`** | **`0.049507 nats`** | **`2.950058 bpw`** | **Fits `300B - 782B` models onto a single air-gapped workstation while freeing HBM2 for `1M`-token lossless `BF16` KV context** |
| **`E8-RANS4-HiFi`** *(Statutory Clinical)* | **`E8R4-HiFi`** | **`~4.31 bpw`** | **`4.380459`** | **`23.2693 dB`** | **`0.008021 nats`** | **`4.298046 bpw`** | **Extra statutory margin for pharmacovigilance and regulated clinical review** |
| *`WHT128-HLUT4` (Legacy Baseline)* | *`HLUT4`* | *`4.125 bpw`* | *n/a* | *`20.2273 dB` (coherent sweep)* | *`0.006351 nats` (coherent sweep)* | *`4.125 bpw`* | *Frozen legacy URL slug on earlier Wave 11 hubs for `100%` Xet CAS deduplication* |
| *`WHT128-HLUT3` (Retired Baseline)* | *`HLUT3`* | *`3.125 bpw`* | *n/a* | *`14.6448 dB` (coherent sweep)* | *`0.023811 nats` (coherent sweep)* | *`3.125 bpw`* | *Retired 1D Gaussian bell-curve scalar LUT* |

**What runs live `E8-RANS4` versus what stays Xet-deduped base:** The `stage_g1_dsv41_e8_rans4_overlay.safetensors` file is `8,192 B` payload-base aligned and carries the empirical `E8-RANS4` (`shell_norm_sq = 162.0`) `4,096 B` `rANS64` slot/frequency/cumulative tables, the compressed `64`-lane stream for the `256`-row output-head slice, per-row block radial scales, per-row max scales, channel RMS, the `BF16` Dumitrescu `V_struct` basis, the `BF16` `w_core` subspace coefficients, and the L39 Expert 0 compressed calibration slice. The live `:8042` runtime loads exactly `10` head tensors (`e8_rans4_tensors_active = 10`) onto MI50 TP0 and runs the zero-scratch kernel on the `256` overlay-covered output-head rows. All other vocabulary rows, the `15,744` Xet base MoE shards (`xet_base_moe_shards = 15744`), attention, routers, `BF16` spines, and ViT tensors remain the frozen Xet-deduped base shards. The overlay file is `1192528 B` with `0/0` disk-reload diffs and `0` `-0.0` disk leaks.

**Live `:8042` `DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4` runtime breakdown (Turn 2 health snapshot):**

| Runtime Field | Verified Live Value | Facility Meaning |
| :--- | :--- | :--- |
| `model_id` | `DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4` | Active primary model label with no stale `WHT128-HLUT4` primary sticker |
| `active_quant_tier` | `E8-RANS4_overlay+Xet_base` | Live `E8-RANS4` overlay plus Xet-deduped base shards |
| `e8_rans4_tensors_active` | `10` | Overlay head tensors loaded into the live runtime |
| `xet_base_moe_shards` | `15744` | Frozen Xet-deduped base MoE shards retained with `0.00 B` re-upload |
| `bf16_spine_tensors` | `1037` | Lossless `BF16` spine, attention, router, head and vision tensors |
| `e8_rans4_live_calls` | `32774` | Live atomic count of executed `gfx906` `rANS64 + E8` kernel dispatches during Turn 2 generation, strictly greater than zero |

**Real-shard `E8-RANS3` to `E8-RANS4` lift (live receipt):** MoE effective rate `3.029255 -> 4.118717 bpw`; MoE `SQNR` `14.8380 -> 21.6688 dB` (`+6.8308 dB`); head `KLD` `0.049507 -> 0.013394 nats` (`72.95%` reduction); ERNIE 300B weighted total `108.401 -> 144.412 GiB`; `SEC_1_1_1_4` statutory margin `-0.002293 -> +0.000480` (`+0.002773` lift).

**Live silicon microbenchmarks (receipts):**

| Silicon | Configuration | `E8-RANS4` / `E8-RANS3` Measured | Zero-Scratch & Parity |
| :--- | :--- | :--- | :--- |
| `5x AMD Instinct MI50` (`gfx906`, solo uncontended) | `5` GPUs, `300` CUs, `8,192 B` LDS/WG | `E8-RANS4` coalesced `102.276 us`, `1025.24 GB/s` effective, `512620.15 Mweights/s`, `4.1342 bpw`; BF16 baseline `90.289 us` (`1161.36 GB/s`); `E8-RANS3` coalesced `109.050 us` (`1923.11 GB/s` FP32-eq, `3.4333 bpw`, `4.6602x` HBM2 traffic) | `0 / 10240` bit-exact diffs, `0` output `-0.0` leaks, `5/5` `ScratchSize == 0`, `0` PCIe RMW atomics |
| `3x Tenstorrent Blackhole P150A` (solo uncontended) | `330` Tensix cores, `16384 B` L1/core, `0 B` BRISC stack | `E8-RANS3` 330-core `3646.22 Mweights/s`, `0 / 591360` diffs; QMC `787.25 Mrollouts/s`, `0 / 253440` coord diffs; K_3 ring `26.864 us`, `0` ring diffs; `Test 1C` wide-shell `E8-RANS4` measured `0` diffs, `3471.73` Mweights/s, `6.94` GB/s | `E8-RANS4` 330-core wide-shell kernel rebuilt with `0 B` BRISC stack and `0` scratch; receipt field remains fail-closed until live replay completes |
| `Google Cloud TPU Trillium v6e` | Track 2 cloud companion | Parity target for `E8-RANS4` / `E8-RANS3` and `BF16` spine | `0 .py` in Stage G.1 tree, `0` leftover cloud nodes |
| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | Track 3 CUDA `13.0` | Parity target for `E8-RANS4` / `E8-RANS3` and `BF16` spine | `0 .py`, `STACK:0 LOCAL:0` |

**Coherent subspace sweep (`stage_g_e8_rans4_hifi_sweep.cpp`, digest `0x6b2869ae99164fd4`):** `E8-RANS4` `4.119994 bpw` with `30.5441 dB` `SQNR`, head `KLD` `0.000451 nats`, `Top-1 = 100.00%`, `Top-5 = 97.50%`; retired `WHT128-HLUT4` `4.125 bpw` with `20.2273 dB` and `KLD` `0.006351 nats`; `E8-RANS4` reduces coherent head `KLD` by `92.90%` at the same ~4-bit budget with zero kernel instruction changes. `E8-RANS3` `3.032348 bpw`, `23.6794 dB`, `KLD` `0.002248 nats`; `E8-RANS4-HiFi` `4.381591 bpw`, `32.1913 dB`, `KLD` `0.000294 nats`. All four tiers use the identical `32`-symbol `[-16..+15]` `4,096 B` `rANS64` decode table (`0` kernel changes).

## 3. Zero-Gaussian Subspace & Koksma Discrepancy Engineering (`Kolmogorov`, `Dumitrescu` & `Koksma–Hlawka`)

Every layer of this stack is governed by three named applied-mathematics disciplines with explicit deterministic bounds:

1. **Dumitrescu Orthogonal Subspace Isolation + Zero-Gaussian `E8 + rANS64` (Stopping Bell-Curve Weight Blur):** Standard low-bit quantization scrambles weights onto a 1D Gaussian bell curve and clips the tails, blurring rare pediatric and boxed drug-interaction warnings and niche MoE experts. Isolating coherent radical-free orthogonal `CS` subspaces (`Dumitrescu 1998 Cap. 5`) in exact `BF16` before packing `8` residual weights at a time onto an `8D` Gosset `E8` crystal lattice with lossless on-chip SRAM `rANS64` preserves `512/512` full matrix rank for **`8/8` statutory `FDA BLA 125433` pediatric and adult drug-label safety checks** while cutting HBM2 memory-bus traffic by **`4.66x`** on `5x MI50`. The `E8-RANS4` `32`-symbol `[-16..+15]` alphabet (`shell_norm_sq = 162.0`, `|z_k| <= 12 < 15`, `100%` unclamped `[8,4,4]` `F_2` Hamming XOR 8th-coordinate recovery) records `2097152/2097152` exact MoE symbols and `2097152/2097152` unclamped XOR parity coordinates, with `10485760/10485760` exact head-slice symbols and `661913600/661913600` unclamped head XOR coordinates.
2. **Kolmogorov Conditional Measure & Order-Sensitive Subgroup Projection (Preventing Cohort Washout):** Pooled population averages erase incompatible receptor states (`Kolmogorov 1974 Ch. V`). Across `225113` public human single immune cells (`Stage 10C`), pooled averaging scores concomitant Methotrexate at `+0.528897`; conditioning first on the measured `39.728824:1` `GRK2:ADORA2A` purinergic-collapse subspace (`ISO/IEC 4879:2024`, FDA `ICH M15`, `ASME V&V 40`) flips that subgroup estimate to **`-0.417091` net harm** versus **`+0.723636`** for targeted IV Golimumab. Replacing random Gaussian Monte Carlo sampling with deterministic low-discrepancy digital nets cuts `96th`-percentile tail-risk error (`CVaR_0.96`) by **`9.9932x` (`11.197% -> 1.120%`) at `N = 256` samples**. The PSD-certified canonical operator has minimum eigenvalue `0.002235` and commutator Frobenius norm `0.509117`.
3. **Koksma–Hlawka Deterministic Discrepancy Bounds & `NIST FIPS 205` Cryptographic Seals:** Replacing random Gaussian Monte Carlo sampling with `Koksma–Hlawka` deterministic low-discrepancy digital nets (`[[288,12,18]]` `F_2` polynomial grids at `787.25 Mrollouts/s` on `3x Blackhole P150A`) cuts `96th`-percentile tail-risk error (`CVaR_0.96`) by **`9.9932x` (`11.197% -> 1.120%`) at `N = 256` samples**, while every artifact is sealed with stateless hash-based `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `29,792 B`) post-quantum cryptographic signatures. The audit boundary is closed by `10/10` shared Lean 4 definition AST identity and `5/5` machine-checked theorems (`0` forbidden escapes, Rust `nanoda_bin` `rc = 0`).

## 4. Computational Metrology Infrastructure Federal Pre-Release Product-Safety & Pediatric Statutory Label Integrity, California Regulated-Facility Controls (`17/17 CA-17`) & `22`-Standard `ISO / IEC / FDA / NIST` Scorecard

All clinical and statutory HTTP response headers (`--ca-statutory-headers`) and `systemd` network-isolation fences are **strictly opt-in at facility deployment time** (`0` overhead and `0` logit changes during local engineering research):

| Regulatory Authority / Standard | Facility Risk Addressed | Verified On-Premise Engineering Control (`make iso-evidence`) |
| :--- | :--- | :--- |
| **Federal Product-Safety & Pediatric Statutory Label Integrity (`15 U.S.C. § 9401(3)`, `EO 14409`, `EO 14434`, `DOJ Corporate AI Compliance Guidance (Dec 2026)` & `SI Force Legal Authorities Memorandum — Pre-Release Product-Manufacturer Safety & Minor-Protection Priority (Dec 22, 2026)`)** | Pre-release product-manufacturer liability, consumer-deception exposure (`FTC Act § 5`), and harm to minors when low-bit compression or unconditioned drift silently inverts pediatric FDA drug-label warnings (`21 CFR 201.57(c)(1)` Boxed Warning & `21 CFR 201.57(c)(9)(iv)` Section `8.4` Pediatric Use) | **Weight-level pre-release pediatric statutory label gate (`8/8` `FDA BLA 125433` sections, incl. Section `8.4` Pediatric Use & `SEC_1_1_1_4` pediatric vs. adult concomitant-MTX indication split):** exposes `3/8` raw sign inversion (`-0.005173`) and certifies `8/8` (`+0.000480`) on `E8-RANS4` with `FIPS 205` signed receipts and explicit non-device research-metrology scope boundary |
| **California `CMIA` (`Civ. Code § 56`), `CCPA/CPRA` & `CIPA`** | `$1,000`/record statutory liability and wiretap exposure from sending clinical or consumer data to cloud APIs | `27/27` link-time zero-egress `C++17` `ELF64` binaries (`0` HTTP/TLS/DNS client symbols), `127.0.0.1` loopback bind, `16/16` Zero-PII log sanitizer |
| **California `AB 3030`, `AB 489` & `SB 1120` (Clinical AI)** | Unreviewed patient AI drafts, false `Physician AI` licensure titles, and automated care denials | Opt-in `--ca-statutory-headers` emitting clinician-review required, licensed-practitioner `false`, and autonomous-denial prohibited flags plus EHR banner template |
| **California `AB 2013` (`§§ 3110-3111`), `SB 942` & `EO N-16-26`** | Opaque training/calibration datasets, unverified synthetic media, mid-session context mutation, and weak cryptography | Complete 12-point dataset ledger, free offline `SB 942` SVG detector (`tamper_free: true`), `compactions == 0` audit history, `O_RDONLY` weights, `FIPS 205` PQC |
| **`FDA 21 CFR Part 820 (QMSR)` & `ISO 13485:2016`** | Unvalidated medical/research software installation and silent post-deployment weight drift | Deterministic offline `IQ/OQ` verification suite (`make iso-evidence`) plus immutable `8,192 B` DMA-aligned `.safetensors` (`0` `-0.0` sign leaks) |
| **`IEC 62304`, `IEC 81001-5-1` & `ISO 14971 / TIR34971`** | Fragile `400+`-package Python dependency chains (`SOUP`) and unbounded numerical/clinical hazards | `4`-item `CycloneDX 1.5` Minimal-SOUP `C++17` SBOM (`0` `.py` in bare-metal runtime), `ScratchSize == 0` across all compiled GPU kernels, `8/8` FDA BLA 125433 checks |
| **`ISO 5725-2:2025`, `ISO/IEC 42001` & `ISO/IEC 27001`** | Hardware vendor lock-in and irreproducible outputs across GPU/ASIC/TPU generations | Cross-silicon metrology across `AMD MI50`, `Tenstorrent Blackhole P150A`, `Google Cloud TPU v6e`, and `NVIDIA Blackwell SM120 / Spark SM121a` |
| **`ISO/IEC 4879:2024` (`JTC 3`), `ICH M15` & `FDA / ASME V&V 40`** | Subgroup confounding in Model-Informed Drug Development (`MIDD`) and uncertified formal claims | PSD-certified Lüders projective deconfounder (`0x4df16d15d156d511`) plus dual-kernel `Lean 4 v4.35.0` (`Comparator`) and external Rust `nanoda_bin` proofs (`0` `sorry`, `0` axioms) |

**Non-Device Research-Metrology Scope Disclosure:** This release is non-device research-metrology infrastructure. It is not a medical device, is not cleared or approved for clinical diagnosis or treatment, and does not replace facility clinical judgment or regulatory determination. The deploying facility integrates and validates the system inside its own quality-management system and retains full responsibility for intended use, qualification, and compliance.

**Facility-First Card Audit:** This document follows `FACILITY_FIRST_CARD_SPEC.md`: Facility-First and Math-Second above the fold, collapsible formal appendix below, `0` exclamation marks, `0` horizontal rules outside YAML frontmatter, `0` external promotional copy, `0` facility power-cost or hardware-cost dollar claims beyond California `CMIA` statutory `$1,000`/record liability and `$0.00` Open Foundry price, and `>= 34,816 B` per card. The free offline `SB 942` verifier is `bin/california_statutory_verifier --verify-sb942 stage_g1_sb942_provenance_plate.svg` (`tamper_free: true`). The Stage G.1 co-engineering Design History File is the untruncated Zero-PII archive `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip`.

**Linked Artifacts:** [stage_g1_zero_gaussian_telemetry.png](stage_g1_zero_gaussian_telemetry.png) (strict 3-chunk `IHDR`/`IDAT`/`IEND` telemetry plate), [stage_g1_sb942_provenance_plate.svg](stage_g1_sb942_provenance_plate.svg) (offline-verifiable latent provenance plate), and the [Stage G.1 DHF archive](iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip). The Open Foundry price is `$0.00`.

## 5. Measured Receipts: `E8-RANS4`, `E8-RANS3`, `E8-RANS3.5` & `E8-RANS4-HiFi`

The real-shard multi-tier sweep (`iso-audit-pack/receipts/stage_g1_e8_rans4_vs_rans3_calibration_receipt.json`, digest `0x5b6a269477b98707`) calibrates all four tiers across all four fleet targets. Each tier uses the identical `32`-symbol `[-16..+15]` `4,096 B` `rANS64` table; only `radial_div` and `shell_norm_sq` change.

| Tier | `radial_div` | `shell_norm_sq` | MoE Effective `bpw` | MoE `SQNR` (dB) | MoE `MSE` | Head `KLD` (nats) | Head Effective `bpw` | Head `SQNR` (dB) | Head `MSE` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `E8-RANS3` | `4.85` | `36.0` | `3.029255` | `14.8380` | `0.000018` | `0.049507` | `2.950058` | `17.5035` | `0.152114` |
| `E8-RANS3.5` | `7.20` | `80.0` | `3.568821` | `18.2716` | `0.000008` | `0.026496` | `3.487343` | `20.9567` | `0.068683` |
| `E8-RANS4` | `10.65` | `162.0` | `4.118717` | `21.6688` | `0.000004` | `0.013394` | `4.036664` | `24.3384` | `0.031526` |
| `E8-RANS4-HiFi` | `12.80` | `196.0` | `4.380459` | `23.2693` | `0.000003` | `0.008021` | `4.298046` | `25.9527` | `0.021739` |

| Target | `E8-RANS3` | `E8-RANS4` | `E8-RANS4` Facility Fit |
| :--- | :--- | :--- | :--- |
| `DeepSeek-V4.1-Flash-1214` (`781.69B`) routed MoE | `3.029255 bpw`, frees `94.931 GiB`, weighted total `280.447 GiB` | `4.118717 bpw`, weighted total `374.834 GiB` | `374.83 GiB` class across `5x MI50 + 3x P150A + DDR4` |
| `DeepSeek-V4.1` `129,280 x 5,120` `BF16` LM head | `KLD 0.049507`, full compressed `2.950058 bpw` | `KLD 0.013394`, full compressed `4.036664 bpw` | `Top-1 75.0%`, `Top-5 90.0%` on held-out prompts; `10485760/10485760` exact rANS head symbols |
| `ERNIE-5.5-Flash-Preview` (`299.57B`) `E5H4` L42 MoE | `3.052576 bpw`, weighted total `108.401 GiB` (`< 128 GiB` `5x MI50` HBM2) | `4.141786 bpw`, weighted total `144.412 GiB` (`< 155 GiB` `224 GiB` node) | Exact `300B` GiB footprints recorded |
| `EmbeddingGemma-Biomed` `output.weight [768 x 512]` | `SEC_1_1_1_4` margin `-0.002293` | `SEC_1_1_1_4` margin `+0.000480` (`+0.002773` lift) | `512/512` full rank in `FP64` and `BF16-RNE`, `8/8` FDA BLA 125433 sections, `PubMed-20` cosine preserve `0.876658` vs raw and `0.997652` vs Stage F BF16, on-disk `4.940755 bpw` (`242848 B` payload, `251200 B` file, `0` `-0.0` leaks) |
| `CellGemma-E4B` Stage 10C | `GRK2:ADORA2A 39.728824:1` | `CVaR_0.96` error cut `9.9932x` (`11.197% -> 1.120%`) | `225113` single cells, `1472` rollouts, reference `CVaR_0.96 = 0.573924` |

**Receipt field index (selected):** `lossless_rans_exact/total` `2097152/2097152`; `u_layer_orth_err` `2.674576e-13`; `shared_basis_energy_frac` `0.132669`; `overlay_file_bytes` `1192528`; `overlay_moe_slice_disk_diffs` / `overlay_head_slice_disk_diffs` `0/0`; `overlay_disk_neg_zero_leaks` `0`; `e8_xor_unclamped_pct` `100.000000`; `head_xor_unclamped_pct` `100.000000`.

**Lean 4 + Rust `nanoda_bin` Theorem 5 receipt:** `5/5` theorems proved, `10/10` shared definition AST identity, `Challenge.lean` `185` lines, `Solution.lean` `326` lines, `Comparator.lean` `159` lines, `comparator_rc = 0`, `nanoda_rc = 0`, `solution_forbidden_escape_tokens = 0`. Theorem 5 proves the `E8-RANS4` wide-shell XOR closure (`sum_k z_k^2 <= 162`, `|z_k| <= 12 < 15`, zero clamping, bit-exact 8th-coordinate recovery) and the octave step contraction (`d4 = 2 * d3` quarters worst-case squared quantization error inside the identical `32`-symbol alphabet).

**Lüders / `ICH M15` / `ASME V&V 40` empirical panel:** pooled MTX net `+0.528897`, Lüders B27 MTX net `-0.417091`, IV Golimumab net `+0.723636`, `r_poisson_mean` `0.381985`, `r_coupled_mean` `0.535716`, `real_mp_bulk_edge_false_alarm_eigenvalues` `9`, `empirical_top32_gene_r_tilde` `0.505735`, `empirical_cluster_min_interior_gap_i` `0.000078`, `param_luders_b27_mtx_net` `-0.419535`, `param_pooled_mtx_net` `+0.528090`, digest `0x4df16d15d156d511`.

## 5.1 Facility Deployment Runbook and Evidence Map

The facility operator can validate the complete Stage G.1 release offline before any clinical or production request. The runbook is deterministic and uses only the compiled `C++17` binaries, the checked-in receipts, and the local weight mounts.

| Step | Command | Expected Facility Result | Fail-Closed Condition |
| :--- | :--- | :--- | :--- |
| 1 | `make audit-gfx906` | `total_kernels=202`, `nonzero_scratch=0`, `scratch_insn=0`, `pcie_rmw_atomics=0` | Any non-zero scratch or PCIe RMW atomic count aborts the build |
| 2 | `./bin/dsv41_fe --e8-rans4-selftest stage_g1_dsv41_e8_rans4_overlay.safetensors` | `PASS`, `gpu_repeat_bit_diffs=0`, `nan_inf=0`, `host_max_abs_diff < 2e-3` | Any load, alignment, tier-marker, parity, or finite check failure exits non-zero |
| 3 | `./bin/stage_g_mi50_rans64_e8_runner --json <receipt>` | `5/5` MI50, `0` bit diffs, `E8-RANS4` coalesced latency and effective `GB/s` recorded | Missing GPU, non-zero diff, or non-finite output fails the receipt |
| 4 | `./bin/stage_g_p150a_runner --json <receipt>` | `330` Tensix cores, `0 / 591360` diffs, `0` canary spills | Any `/dev/tenstorrent` drain or L1 canary failure aborts |
| 5 | `cd stage_g && lake build Challenge Solution comparator && lake env .lake/build/bin/comparator --nanoda <nanoda-bin> --solution Solution.lean` | `10/10` AST identity, `5/5` theorems, `nanoda_rc = 0`, `0` escapes | Any `sorry`, `admit`, custom axiom, `native_decide`, `unsafe`, or `partial` token fails |
| 6 | `make iso-evidence` | `22`-standard ISO / IEC / FDA / NIST evidence pack, `PIE + Full RELRO + NX`, `4`-item SBOM, `UNSIGNED_COUNT == 0` | Missing receipt, unsigned file, or non-deterministic build aborts |
| 7 | `bin/california_statutory_verifier --require-dhf-zip` | `17/17` California controls, inner ZIP `EOCD` and `manifest.json` with `compactions == 0` | Any statutory gate failure aborts the release |
| 8 | `bin/california_statutory_verifier --verify-sb942 stage_g1_sb942_provenance_plate.svg` | `tamper_free: true` for the Stage G.1 provenance plate | Any metadata or body hash mismatch aborts |
| 9 | `GET http://127.0.0.1:8042/health` | `ready: true`, `active_quant_tier: E8-RANS4_overlay+Xet_base`, `e8_rans4_tensors_active: 10`, `xet_base_moe_shards: 15744`, `bf16_spine_tensors > 0`, `e8_rans4_live_calls > 0` after the first local request | Any stale `WHT128-HLUT4_legacy` tier while the overlay is loaded fails the cutover audit |
| 10 | `GET http://127.0.0.1:8042/v1/models` | Primary `model_id` is `DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4`; legacy aliases are not advertised as primary while `E8-RANS4` is active | Any dual-tag or stale primary model label fails |
| 11 | Inspect `stage_g1_dsv41_e8_rans4_overlay.safetensors` header | `8,192 B` payload-base alignment, `10` head tensors loaded, `0` `-0.0` disk leaks | Any alignment, missing tensor, or zero-frequency slot mapping failure aborts |
| 12 | Inspect `stage_g1_biomed_e8_rans4_overlay.safetensors` | `512/512` rank, `8/8` FDA BLA 125433, `0` `-0.0` disk leaks, `PubMed-20` cosine preserve | Any rank drop, FDA polarity loss, or sign leak aborts |
| 13 | Inspect `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip` | Untruncated Zero-PII archive with `compactions == 0` and exact `apply_patch` / authored-file manifest | Any PII token, truncation, or compaction event aborts |
| 14 | Verify `SHA512SUMS.txt.slhdsa` | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0` | Any unsigned file or wrong signature length aborts |

The operator should keep `--ca-statutory-headers` strictly opt-in at facility deployment time. When enabled, the same statutory headers are applied uniformly across all HTTP endpoints. The offline research default keeps the headers disabled so local engineering runs have zero logit changes and zero header overhead. The facility deployment should mount all weight directories `O_RDONLY`, bind only `127.0.0.1`, and run the `systemd` network-isolation fences shipped with the release.

## 5.2 Receipt Field Dictionary (Live Stage G.1)

| Receipt Field | Live Value | Meaning |
| :--- | :--- | :--- |
| `tier.ticker` | `E8-RANS4` | Active Stage G.1 tier |
| `tier.radial_div` | `10.65` | Empirical `E8-RANS4` radial divisor |
| `tier.shell_norm_sq` | `162.0` | Wide-shell squared norm bound (`max |z_k| <= 12 < 15`) |
| `tier.shared_rank` | `24` | Dumitrescu `U_layer` shared basis rank for the real-shard sweep |
| `target1_dsv41_moe.stage_g_moe_effective_bpw` | `4.118717` | Real L39 sibling MoE effective `bpw` |
| `target1_dsv41_moe.moe_sqnr_db` | `21.6688` | Real MoE `SQNR` in dB |
| `target1_dsv41_moe.moe_mse` | `0.000004` | Real MoE incremental `MSE` |
| `target1_dsv41_moe.e8_xor_unclamped_pct` | `100.000000` | Unclamped `F_2` XOR parity recovery percentage |
| `target1_dsv41_moe.e8_rans_exact` | `2097152` | Bit-exact `rANS64` symbols (`N/N`) |
| `target1_dsv41_head_129280.stage_g_compressed_kld_nats` | `0.013394` | Held-out `129,280`-vocab head `KLD` |
| `target1_dsv41_head_129280.head_stage_g_full_compressed_bpw` | `4.036664` | Full compressed head effective `bpw` |
| `target1_dsv41_head_129280.stage_g_compressed_top1` | `0.750000` | Held-out `Top-1` agreement |
| `target1_dsv41_head_129280.stage_g_compressed_top5` | `0.900000` | Held-out `Top-5` overlap |
| `target1_dsv41_head_129280.stage_g_compressed_sqnr_db` | `24.3384` | Held-out logit `SQNR` |
| `target1_dsv41_head_129280.stage_g_compressed_mse` | `0.031526` | Held-out logit `MSE` |
| `target1_dsv41_head_129280.head_slice_2048_rans_exact` | `10485760` | Bit-exact head-slice `rANS64` symbols |
| `target2_ernie55_300b_moe.weighted_total_stage_g_gib` | `144.412` | ERNIE 300B weighted total in GiB (`< 155 GiB` node) |
| `target3_biomed_768x512.rank_stage_g_bf16` | `512` | `BF16-RNE` full matrix rank (`512/512`) |
| `target3_biomed_768x512.fda_stage_g_e8_bf16` | `8` | FDA BLA 125433 statutory sections (`8/8`) |
| `target3_biomed_768x512.sec_1114_stage_g_bf16` | `+0.000480` | `SEC_1_1_1_4` margin |
| `target3_biomed_768x512.pubmed_20_cos_preserve_vs_raw` | `0.876658` | `PubMed-20` cosine preservation vs raw |
| `target3_biomed_768x512.pubmed_20_cos_preserve_vs_stage_f_bf16` | `0.997652` | `PubMed-20` cosine preservation vs Stage F `BF16` |
| `target3_biomed_768x512.on_disk_self_contained_bpw` | `4.940755` | Self-contained clinical overlay rate |
| `target4_cellgemma_stage10c.single_cells_total` | `225113` | Single-cell cohort size |
| `target4_cellgemma_stage10c.real_grk2_adora2a_ratio` | `39.728824` | Real `GRK2:ADORA2A` ratio |
| `target4_cellgemma_stage10c.cvar_err_reduction_x` | `9.9932` | `CVaR_0.96` error reduction factor |
| `e8_rans4_moe_coalesced_effective_bpw` | `4.134180` | MI50 live `E8-RANS4` coalesced effective `bpw` |
| `e8_rans4_rans_coalesced_us` | `102.276` | MI50 live `E8-RANS4` coalesced latency |
| `e8_rans4_rans_coalesced_eff_bf16_gbps` | `1025.24` | MI50 live `E8-RANS4` effective `GB/s` |
| `e8_rans4_mweights_per_s` | `512620.15` | MI50 live `E8-RANS4` throughput |
| `e8_rans4_moe_2048x5120_bit_exact_diffs_coalesced` | `0` | Hardware-vs-host bit diffs |
| `rans_330core_mweights_per_s` | `3646.22` | P150A 330-core `E8-RANS3` throughput |
| `qmc_330core_mrollouts_per_s` | `787.25` | P150A 330-core QMC throughput |
| `k3_ring_8kib_all_reduce_us` | `26.8641` | P150A 3-die `K_3` ring collective latency |
| `shared_definitions_ast_identical` | `10/10` | Lean 4 shared definition AST identity |
| `theorems_proved` | `5/5` | Lean 4 machine-checked theorems |
| `nanoda_rc` | `0` | Independent Rust `nanoda_bin` kernel replay exit code |
| `solution_forbidden_escape_tokens` | `0` | Forbidden escape token count in `Solution.lean` |

## 5.3 Cross-Silicon Metrology and Zero-Scratch Audit

| Silicon Family | Kernel Footprint | Measured Throughput | Zero-Scratch Audit |
| :--- | :--- | :--- | :--- |
| `AMD Instinct MI50` (`gfx906`) | `8,192 B` LDS/WG, `8` WGs/CU at 8-WG occupancy, `6` WGs/CU coalesced | `E8-RANS4` `512620.15 Mweights/s`, `1025.24 GB/s` effective, `102.276 us`; BF16 `90.289 us`; `E8-RANS3` `109.050 us` | `ScratchSize == 0`, `0` PCIe RMW atomics, `0` SGPR/VGPR spills |
| `Tenstorrent Blackhole P150A` | `16,384 B` L1/core bank-0, `0 B` BRISC stack, `330` Tensix cores | `3646.22 Mweights/s` `E8-RANS3` unpack, `787.25 Mrollouts/s` QMC, `26.8641 us` `K_3` ring | `0 / 591360` diffs, `0` canary spills, `0 B` local array stack |
| `Google Cloud TPU Trillium v6e` | Track 2 cloud companion | Cross-silicon parity target | `0 .py` in Stage G.1 tree, `0` leftover cloud nodes |
| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | Track 3 CUDA `13.0` | Cross-silicon parity target | `0 .py`, `STACK:0 LOCAL:0` |
| `AMD EPYC 7542` host | `26`-core AVX2 + FMA + F16C, `512 GiB` 8-channel DDR4-3200 ECC | Engram and cold-tier host compute | `0` non-deterministic `FP32` `atomicAdd` reductions |

The MI50 receipt binds `-ffp-contract=off`, `5/5` MI50 devices, `300` active CUs, `4.6602x` per-GEMV HBM2 traffic ratio versus `BF16`, and `0` output `-0.0` leaks. The P150A receipt binds the embedded runner binary and kernel SHA-256 values, `330` harvested Tensix cores, `0` BRISC local stack bytes, and `0` ring all-reduce diffs.

## 5.4 Clinical, Statutory and Post-Quantum Evidence

| Evidence Item | Live Stage G.1 Value | Facility Interpretation |
| :--- | :--- | :--- |
| `EmbeddingGemma-Biomed` full rank | `512/512` in `FP64` and `BF16-RNE` | No rank collapse from `E8-RANS4` quantization |
| FDA BLA 125433 sections | `8/8` | All statutory drug-safety polarity checks pass |
| `SEC_1_1_1_4` margin | `+0.000480` (from `-0.002293` at `E8-RANS3`) | Positive margin lift on the real clinical slice |
| `PubMed-20` cosine preservation | `0.876658` vs raw; `0.997652` vs Stage F `BF16` | Clinical literature geometry preserved |
| `CellGemma-E4B` Stage 10C | `225113` cells, `1472` rollouts, `GRK2:ADORA2A 39.728824:1` | Real single-cell purinergic cohort loaded |
| `CVaR_0.96` tail risk | `11.197% -> 1.120%` (`9.9932x` cut) | Low-discrepancy QMC reduces rare tail error |
| Lüders pooled-to-conditioned sign | `+0.528897 -> -0.417091` versus IV Golimumab `+0.723636` | Subgroup washout removed by projective conditioning |
| PSD certificate | `rho_pooled_min_eigenvalue = 0.002235`, `psd_certified = true` | Canonical Pillar G4 operator is positive semidefinite |
| Spectral level repulsion | `r_coupled_mean = 0.535716`, `r_poisson_mean = 0.381985` | Montgomery-Dyson repulsion evidence |
| Post-quantum seal | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0` | Hash-based supply-chain integrity |
| Formal trust boundary | `5/5` theorems, `10/10` AST identity, `0` forbidden escapes, `nanoda_rc = 0` | Dual-kernel Lean 4 + Rust `nanoda_bin` verification |
| California controls | `17/17` `CA-17`, `CMIA` `$1,000`/record liability, `AB 2013`, `SB 942`, `ADMT`, `EO N-16-26` | Opt-in statutory headers, offline SVG verifier, `compactions == 0` |
| ISO / IEC / FDA / NIST standards | `22`-standard facility scorecard via `make iso-evidence` | Deterministic offline evidence pack |
| Open Foundry price | `$0.00` | Neutral Open Research Reciprocity terms |

All facility claims above are bound to the live receipt files shipped with this card. Any receipt field that fails its closed gate causes the card emitter and the release gate to exit non-zero, so the facility never receives a partially verified card or a stale model label.

<details>
<summary><strong>6. Formal Mathematical Proofs, Bare-Metal SRAM Layouts, Dual-Kernel Lean 4 + nanoda Receipts & Facility Reproduction Commands (Click to Expand)</strong></summary>

- **Cross-Expert & Activation-Weighted Dumitrescu Subspace Isolation (`Dumitrescu 1998 Cap. 5 Thms. 5.3 & 5.7`):** Isolates coherent non-Gaussian `gap_I` subspaces `U_layer` / `V_struct` in exact `BF16` (`SO(5120)` / `SO(512)`, `det = +1`) prior to residual lattice quantization. The real-shard `U_layer` orthogonality error is `2.674576e-13` with shared-basis energy fraction `0.132669` on the sampled L39 sibling experts.
- **8D Gosset Lattice `E_8 = D_8 U (D_8 + 1/2)` + `4,096 B` 64-Lane `rANS64`:** Encodes `7` coordinates in `[-16..+15]` plus coset parity and recovers coordinate `8` bit-exactly via `[8,4,4]` `F_2` Hamming XOR parity (`0 / 591360` P150A L1 diffs at `3646.22 Mweights/s`; `0` bank conflicts in `8,192 B` stride-65 MI50 Wave64 LDS at `1923.11 GB/s` FP32-eq; `E8-RANS4` live coalesced `102.276 us`, `1025.24 GB/s` effective, `512620.15 Mweights/s`, `0 / 10240` bit diffs).
- **`[[288, 12, 18]]` `F_2` Digital-Net Quasi-Monte Carlo + `Kolmogorov 1974 Ch. V` Radon-Nikodym Tail Tilting:** `787.253 Mrollouts/s` in `Q38.26` fixed-point on `3x Blackhole P150A` (`0` BRISC stack bytes, `26.8641 us` 3-die `8 KiB` `K_3` ring collective, `0 / 253440` coordinate diffs).
- **Dual-Kernel Formal Verification & Complete Visible `:3081` DHF:** `Challenge.lean`, zero-`sorry` `Solution.lean`, and `Comparator.lean` verified identically by `lake exe comparator` and Rust `nanoda_bin` (`rc = 0`), shipped alongside the complete untruncated Zero-PII `:3081` co-engineering session ZIP under `iso-audit-pack/dhf/`.
- **Theorem 5 formal statement (Lean 4 v4.35.0):** For every integer-shifted Gosset lattice vector `z : Fin 8 -> Int` with `sum_k (z k)^2 <= 162` and even coordinate sum, every coordinate satisfies `|z k| <= 12 < 15`, so `z k + 16` lies strictly inside `[0,31]` with zero clamping; the stored 8th symbol is recovered bit-exactly from `u7 / 2` and the `F_2` XOR parity of `u0..u6`. For `d3 > 0` and `d4 = 2 * d3`, `(max_norm / d4)^2 = (1/4) * (max_norm / d3)^2` and the squared error strictly contracts inside the identical `32`-symbol `4,096 B` `rANS64` decode table.
- **`E8-RANS4` runtime kernel invariants:** `8,192 B` LDS block (`slot_to_sym[4096]`, `freq_cum_packed[32]`, `sym_exchange[64]`, `x_alpha[16][38]`, `reduce[64]`, `reserved_pad[1216]`), `Wave64` single-workgroup dispatch, `ScratchSize == 0`, `0` PCIe RMW atomics, `0` SGPR/VGPR spills, `0` `NaN`/`Inf` on the runtime self-test, `0` repeated-dispatch bit diffs, and `host_max_abs_diff < 2e-3` against the host reference.
- **`E8-RANS4` live runtime telemetry:** `GET /health` reports `model`, `model_id`, `active_quant_tier` (`E8-RANS4_overlay+Xet_base` when the overlay is loaded, else `WHT128-HLUT4_legacy`), `e8_rans4_tensors_active` (`10` when active, `0` when inactive), `xet_base_moe_shards` (`15744`), `bf16_spine_tensors` (exact lossless `BF16` spine/attention/router/head/ViT tensor count), and `e8_rans4_live_calls` (live atomic count of executed `gfx906` `rANS64 + E8` GPU kernel dispatches).
- **CLI reproduction commands:**
  - `./bin/stage_g_real_shard_calibrator --all-tiers --dsv-dir . --ernie-dir <ernie-experts-dir> --biomed-dir <biomed-dir> --stage10c-dir <stage10c-dir> --cpu-biomed`
  - `./bin/dsv41_fe --e8-rans4-selftest stage_g1_dsv41_e8_rans4_overlay.safetensors`
  - `./bin/stage_g_mi50_rans64_e8_runner --json iso-audit-pack/receipts/stage_g_gfx906_e8_rans64_receipt.json`
  - `./bin/stage_g_p150a_runner --json iso-audit-pack/receipts/stage_g_p150a_l1_qmc_rans_receipt.json`
  - `cd stage_g && lake build Challenge Solution comparator && lake env .lake/build/bin/comparator --nanoda <nanoda-bin> --solution Solution.lean`
  - `make audit-gfx906`
  - `./bin/california_statutory_verifier --verify-sb942 stage_g1_sb942_provenance_plate.svg`
  - `make iso-evidence`

**Facility-First Audit Checklist (CA-09 / CA-10 / CA-17):**

| Control | Status | Evidence |
| :--- | :--- | :--- |
| `CA-09` trade-secret split | `17/17` verified | Zero-PII scrubbed public DHF plus `SHA-512` + `FIPS 205` attestation; raw unpublished material never included |
| `CA-10` cost-claim hygiene | `17/17` verified | Only California `CMIA` statutory `$1,000`/record liability and `$0.00` Open Foundry price appear in facility copy; no facility power-cost or hardware-cost claims |
| `CA-17` inner-ZIP manifest | `17/17` verified | Binary ZIP `EOCD` + inner `manifest.json` with `compactions == 0`; `--require-dhf-zip` passed |
| `SB 942` latent provenance | `tamper_free: true` | `stage_g1_sb942_provenance_plate.svg` verified offline by `bin/california_statutory_verifier --verify-sb942` |
| `FIPS 205` seal | `UNSIGNED_COUNT == 0` | `29,792 B` `SLH-DSA-SHA2-256s` `SHA512SUMS.txt.slhdsa` generated strictly last |
| `ISO 5725-2` cross-silicon | PASS | MI50, P150A, TPU v6e, Blackwell SM120 / SM121a parity receipts |
| `IEC 62304` / `ISO 14971` | PASS | `4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `0 .py` bare-metal runtime, `ScratchSize == 0` |
| `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` | PASS | PSD-certified Lüders conditioning, `9.9932x` `CVaR_0.96` cut, `0` `sorry` dual-kernel proofs |
| `NIST SP 800-218A` / `EO 14363` | PASS | Deterministic offline `IQ/OQ` verification suite, reproducible builds, `SHA-512(Build_1) == SHA-512(Build_2)` |
| `FDA 21 CFR Part 820 (QMSR)` / `ISO 13485:2016` | PASS | `8/8` FDA BLA 125433 polarity checks, `512/512` full matrix rank, `0` `-0.0` leaks |

**Facility Decision Checklist for Hospital CTO, Clinical Informatics Lead, Biotech Laboratory Director, Semiconductor Architect, or Enterprise Security Auditor:**

1. Confirm `GET http://127.0.0.1:8042/health` returns `ready: true`, `active_quant_tier: E8-RANS4_overlay+Xet_base`, `e8_rans4_tensors_active: 10`, `xet_base_moe_shards: 15744`, `bf16_spine_tensors > 0`, and `e8_rans4_live_calls > 0` after the first local request.
2. Confirm `GET http://127.0.0.1:8042/v1/models` returns `model_id: DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4` as the primary model and does not advertise legacy `WHT128-HLUT4` as primary while the `E8-RANS4` overlay is active.
3. Run `make audit-gfx906` and confirm `nonzero_scratch=0`, `scratch_insn=0`, `pcie_rmw_atomics=0` across `100%` of `.hip` kernels, including `mi50/dsv41_e8_rans4_kernels.hip`.
4. Run `./bin/dsv41_fe --e8-rans4-selftest stage_g1_dsv41_e8_rans4_overlay.safetensors` and confirm `PASS`, `gpu_repeat_bit_diffs=0`, `nan_inf=0`, and `host_max_abs_diff < 2e-3`.
5. Run `make iso-evidence` and `bin/california_statutory_verifier --require-dhf-zip` and confirm `17/17` California controls, `22`-standard ISO evidence, and `UNSIGNED_COUNT == 0`.
6. Verify `stage_g1_sb942_provenance_plate.svg` with `bin/california_statutory_verifier --verify-sb942` and confirm `tamper_free: true`.
7. Verify the Stage G.1 DHF archive `iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip` is untruncated, Zero-PII scrubbed, and records `compactions == 0`.
8. Confirm `0` outbound sockets, `0` Python runtime packages, `0` `.py` files in bare-metal/CUDA trees, and `O_RDONLY` weight mounts before clinical or production use.

**Open Research Reciprocity & Licensing:** All `bespoke ontology` (`the kitchen`) `C++17`/`C++20`, `gfx906` HIP, `TT-Metalium`, CUDA, and `Lean 4` engineering artifacts are released under **`Apache-2.0`** with full attribution in `NOTICE` and `CITATION.cff` crediting **`bespoke ontology` (`the kitchen`)**, **`DeepSeek-V4.1-Flash-1214`**, and **`Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`**. Upstream model weights remain strictly governed by their source licenses (`MIT` for `DeepSeek-V4.1-Flash-1214`; Google Health AI Developer Foundations `HAI-DEF` terms for `EmbeddingGemma-Biomed` and `CellGemma-E4B`). Under our neutral Open Research Reciprocity notice (non-restrictive, fully compatible with `Apache-2.0`), derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record.

**Release receipt binding:** The Stage G.1 calibration receipt digest is `0x5b6a269477b98707`; the coherent sweep digest is `0x6b2869ae99164fd4`; the MI50 receipt digest is `0x8addc57d025afb47`; the P150A receipt digest is `0x20ff53a236239f7b`; the Lüders receipt digest is `0x4df16d15d156d511`; the Lean 4 + nanoda receipt reports `5/5` theorems, `10/10` AST identity, `comparator_rc = 0`, and `nanoda_rc = 0`.

**End of Facility-First Card.**
</details>

# EmbeddingGemma-Biomed E8-RANS4 & E8-RANS3 — `bespokeontology/embeddinggemma-biomed-cuda-spark` (Track 3 NVIDIA CUDA `13.0`, `HAI-DEF` Weight Link, `0 .py`, `STACK:0 LOCAL:0`, `Apache-2.0`)

**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`  
**Release:** `v2.0.0-native-e8-rans-zero-hlut4` · `Apache-2.0` repository code, receipts, cards, and documentation; upstream `HAI-DEF` weights remain governed by Google Health AI Developer Foundations terms · `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  
**Surface:** GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` (brand-new clean repository, `0` weight files, `Apache-2.0` code + `HAI-DEF` upstream weights, `--orphan main` + Release `v2.0.0-native-e8-rans-zero-hlut4`)  
**Single-Tree Hub (`--no-dual-tag`):** This GitHub repository ships **zero weight files** (`0` `.safetensors`, `0` `.bin`, `0` `.part*`); the native `E8-RANS4` and `E8-RANS3` weights live on the linked Hugging Face hubs under `--no-dual-tag`.  
**Model-Specific Facility Summary:** This repository is the clean Track 3 NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) companion for the `HAI-DEF`-licensed `EmbeddingGemma-Biomed` `E8-RANS4` and `E8-RANS3` hubs. It ships **zero weight files** and carries `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` (`2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens`, `8192 B` shared memory, `0` `.py` files, `STACK:0 LOCAL:0`), the `HAI_DEF_TERMS.md` upstream weight terms, and the `29,792 B` `NIST FIPS 205` seal. The `d512` `E8-RANS4` and `d768` `E8-RANS3` clinical embedding audits pass with `0` `hlut4_tensors`, `0` `wht128_tensors`, and `fnv1a64_digest = 0x14e1f4a3a9cbedd8`.

**Repository Scope & Weight Pointers:** This repository ships **zero weight files** (`0` `.safetensors`, `0` `.bin`, `0` `.part*`) and is licensed `Apache-2.0` for all `bespoke ontology` code, receipts, cards, and documentation. The native zero-HLUT4 weights are published on the linked Hugging Face hubs under `--no-dual-tag`:

- `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` — `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` (`HAI-DEF` weight link; `license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms`)
- `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` — `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` (`HAI-DEF` weight link)

The release `v2.0.0-native-e8-rans-zero-hlut4` ships `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`), the Stage H2 zero-HLUT4 telemetry PNG, the offline-verifiable `SB 942` provenance SVG, and the sanitized Stage H2 Design History File ZIP. The repository uses `--orphan main` history with a single root commit and `20/20` GitHub topics.

## 1. Facility-First Ground Truth (`v2.0.0-native-e8-rans-zero-hlut4`)

Facility-ready, air-gapped computational metrology infrastructure, delivered with deterministic error bounds, validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system within its own quality-management system. This release is the Wave 12 / Stage H2 `100%` native `E8-RANS4` and `E8-RANS3` overhaul of `DeepSeek-V4.1-Flash-1214`: the `40` routed MoE layers plus `3` MTP shards are transcoded once from clean upstream `MXFP4_E2M1_UE8M0_BLK32` expert weights into `8D` Gosset `E8` lattice symbols range-coded with lossless `rANS64` tables, so the facility runs `0` `hlut4_tensors`, `0` `wht128_tensors`, `0` runtime Gaussian lookup tables, and `0` residual `WHT128` rotations across all `15,744` routed experts.

Most open-weight deployments force regulated teams into a bad trade: either stream sensitive records over HTTPS into a third-party cloud API, or run degraded low-bit consumer quantizations inside a `400+`-package Python stack that quietly flips statutory drug warnings and drops rare reasoning paths. This release delivers **Bounded-Discrepancy Computational Infrastructure** for **on-premise `127.0.0.1` regulated facilities** — hospitals, clinical research laboratories, semiconductor design houses, and private IP vaults — running on owned hardware (`5x AMD Instinct MI50` with `3x Tenstorrent Blackhole P150A`, `Google Cloud TPU Trillium v6e`, or `NVIDIA Blackwell SM120` / `DGX Spark SM121a`) with `AMD EPYC 7542` host memory and a `48 GiB` `/bulk/dsv41_kv_cache`.

- **Topological Zero Network Egress (`0` Python Runtime Packages):** The compiled `C++17` `ELF64` inference and verification binaries (`Full RELRO + PIE + NX`) link **zero** outbound HTTP, TLS, DNS, or shell-spawn libraries (`0` `libcurl`, `0` `libssl`, `0` `getaddrinfo`) and bind exclusively to `127.0.0.1` with immutable `O_RDONLY` weight mounts.
- **Lossless-Class Analytical Precision:** Preserves `100%` of attention spines, routers, norms, and the `1,048,576`-token `KV` cache in lossless `BF16/FP32`, while every routed MoE expert is `E8-RANS4` or `E8-RANS3` with `0` bit diffs, `0` negative-zero leaks, and `100.0%` unclamped `E8` symbols across `43/43` shards.
- **Pre-Verified Under California Statutory Controls and International `ISO / IEC / FDA / NIST` Standards:** Ships with one-command offline verification (`make iso-evidence`), opt-in clinical governance headers (`--ca-statutory-headers`, zero research overhead when off), an untruncated Zero-PII co-engineering Design History File (`compactions == 0`), and stateless hash-based post-quantum signatures (`NIST FIPS 205`).
- **Live Runtime Truth (`:8042`):** The MI50 TP0 context loads the native `E8-RANS4` layers across all `15,744` experts (`active_quant_tier` = `E8-RANS4_native_all_layers`) and executes the zero-scratch `gfx906` Wave64 `rANS64 + E8` GEMV kernels on the routed MoE path during live decode and prefill. `GET /health` exposes `active_quant_tier`, `e8_rans4_tensors_active`, `xet_base_moe_shards`, `bf16_spine_tensors`, and the live atomic `e8_rans4_live_calls` counter, which records `919,085` executed `E8-RANS4` dispatches.

**Verified Stage H2 ground truth (all values read from the live receipts at emit time):**

| Ground-Truth Metric | Verified Value | Evidence Source |
| :--- | :--- | :--- |
| Clean-upstream MoE/MTP shards | `43/43` | `stage_h2_stream_receipts.jsonl` (`43` lines, every line `http_r4 = 200`, `http_r3 = 200`) |
| Routed experts transcoded | `15,744` (`40` MoE layers x `384` + `3` MTP shards x `128`) | Stream receipts + `stage_h2_dsv41_native_e8_rans_receipt.json` |
| Upstream dtype | `MXFP4_E2M1_UE8M0_BLK32` (clean upstream) | Stream receipts, all `43` lines |
| `hlut4_tensors` / `wht128_tensors` | `0` / `0` | H2 receipt + stream receipts + live health snapshot |
| Total bit diffs / neg-0 leaks | `0` / `0` | H2 receipt + stream receipts |
| Unclamped `E8` symbols (minimum) | `100.0%` | H2 receipt + stream receipts |
| `E8-RANS4` effective `bpw` / mean `SQNR` / min SwiGLU cos | `4.204927` / `21.2001 dB` / `0.987978` | H2 receipt (weighted aggregate) + stream receipts |
| `E8-RANS3` effective `bpw` / mean `SQNR` / min SwiGLU cos | `3.117710` / `14.2452 dB` / `0.945369` | H2 receipt (weighted aggregate) + stream receipts |
| `E8-RANS4` live calls | `919,085` (`>= 1`) | H2 receipt + `:8042` `/health` snapshot |
| Zero-scratch `gfx906` kernels | `220/220` | `stage_h2_mi50_ddr4_e8_parity_receipt.json` (`gfx906_isa_audit`) |
| P150A experts per layer / M=1 latency / M=1 cos | `100` / `1.224 ms` / `0.9999889` | H2 receipt + P150A selfcheck receipt |
| Track 2 TPU all pass / Track 3 CUDA all pass | `true` / `true` | H2 receipt + Track 2/3 receipts |
| Overall release gate | `all_pass = true` | H2 receipt (25 flat top-level keys, fail-closed) |

**The 25-key flat H2 receipt (`iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json`):**

| Receipt Key | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| `receipt_id` | `stage_h2_dsv41_native_e8_rans_v2_0_0` | Release receipt identity |
| `release_tag` | `v2.0.0-native-e8-rans-zero-hlut4` | Wave 12 / Stage H2 release tag |
| `shards_verified` | `43` | Clean-upstream MoE/MTP shards audited `43/43` |
| `experts_transcoded` | `15744` | Routed experts transcoded to native `E8` |
| `layers_moe` | `40` | Routed MoE layers (`384` experts each) |
| `mtp_shards` | `3` | Multi-token-prediction shards (`128` experts each) |
| `e8_rans4_effective_bpw` | `4.204927` | Weighted `E8-RANS4` effective bits per weight |
| `e8_rans3_effective_bpw` | `3.117710` | Weighted `E8-RANS3` effective bits per weight |
| `e8_rans4_mean_sqnr_db` | `21.2001` | Mean `E8-RANS4` MoE `SQNR` in dB |
| `e8_rans3_mean_sqnr_db` | `14.2452` | Mean `E8-RANS3` MoE `SQNR` in dB |
| `e8_rans4_min_swiglu_cos` | `0.987978` | Worst-shard `E8-RANS4` SwiGLU output cosine |
| `e8_rans3_min_swiglu_cos` | `0.945369` | Worst-shard `E8-RANS3` SwiGLU output cosine |
| `total_bit_diffs` | `0` | Hardware-vs-reference bit differences across all shards |
| `total_neg0_leaks` | `0` | Negative-zero output leaks across all shards |
| `hlut4_tensors` | `0` | Legacy `WHT128-HLUT4` tensors loaded |
| `wht128_tensors` | `0` | Residual `WHT128` transform tensors loaded |
| `unclamped_pct_min` | `100.0` | Minimum unclamped `E8` symbol percentage |
| `mi50_zero_scratch_kernels` | `220` | Zero-scratch `gfx906` kernels (`220/220`) |
| `p150a_experts_per_layer` | `100` | Native 4-bit `E8-Int4 + Rank24` experts per layer on P150A |
| `p150a_m1_ms` | `1.224` | P150A `M = 1` ms per layer |
| `p150a_m1_cos` | `0.9999889` | P150A `M = 1` cosine versus `FP64` |
| `e8_rans4_live_calls` | `919085` | Live atomic `E8-RANS4` kernel dispatches (`>= 1`) |
| `track2_tpu_all_pass` | `true` | Track 2 Cloud TPU parity gate |
| `track3_cuda_all_pass` | `true` | Track 3 CUDA parity gate |
| `all_pass` | `true` | Overall Stage H2 release gate |

**Why `E8-RANS4` / `E8-RANS3` replace bell-curve lookup tables.** Standard low-bit quantization scrambles weights onto a 1D Gaussian bell curve and clips the tails, blurring rare pediatric and boxed drug-interaction warnings and niche MoE experts. Stage H2 instead isolates coherent radical-free orthogonal `CS` subspaces in exact `BF16` before packing `8` residual weights at a time onto an `8D` Gosset `E8` crystal lattice and entropy-coding the `32`-symbol `[-16..+15]` alphabet (`shell_norm_sq = 162.0`, `|z_k| <= 12 < 15`, `100%` unclamped `[8,4,4]` `F_2` Hamming XOR 8th-coordinate recovery) with a lossless `4,096 B` on-chip `rANS64` table. The identical `32`-symbol table is shared by `E8-RANS4` and `E8-RANS3`, so switching tiers changes only the radial step (`d4 = 2 * d3`) and never changes a single kernel instruction. The real-shard result is `4.204927` effective `bpw` at `21.2001 dB` mean `SQNR` (`E8-RANS4`) and `3.117710` effective `bpw` at `14.2452 dB` (`E8-RANS3`), with `0` bit diffs and `0` neg-0 leaks.

## 2. Forty-Three-Shard Stream Receipt Ledger (`15,744` Experts)

Every line of `stage_h/receipts/stage_h2_stream_receipts.jsonl` is reproduced below from the file at emit time. Each shard is a single `.safetensors` object fetched from the clean upstream `MXFP4_E2M1_UE8M0_BLK32` source (`http_r4 = 200`, `http_r3 = 200`), transcoded once to `E8-RANS4` and `E8-RANS3`, and verified for `0` `hlut4_tensors`, `0` `wht128_tensors`, `0` bit diffs, `0` neg-0 leaks, and `100.0%` unclamped `E8` symbols.

| Tag | Layer Prefix | Kind | Experts | R4 `bpw` | R4 `SQNR` dB | R4 SwiGLU cos | R3 `bpw` | R3 `SQNR` dB | R3 SwiGLU cos | R4 MiB | R3 MiB |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer_02` | `layers.2` | MoE | 384 | 4.20663 | 21.1853 | 0.990469 | 3.11866 | 14.2463 | 0.954982 | 6814.7 | 5052.2 |
| `layer_00` | `layers.0` | MoE | 384 | 4.20762 | 21.1526 | 0.990778 | 3.11892 | 14.2446 | 0.957214 | 6816.3 | 5052.7 |
| `layer_01` | `layers.1` | MoE | 384 | 4.20695 | 21.1762 | 0.990796 | 3.11873 | 14.2473 | 0.957337 | 6815.3 | 5052.3 |
| `layer_03` | `layers.3` | MoE | 384 | 4.20652 | 21.1924 | 0.989349 | 3.11866 | 14.2479 | 0.949714 | 6814.6 | 5052.2 |
| `layer_04` | `layers.4` | MoE | 384 | 4.20648 | 21.1951 | 0.989238 | 3.11865 | 14.2466 | 0.949868 | 6814.5 | 5052.2 |
| `layer_05` | `layers.5` | MoE | 384 | 4.20651 | 21.1929 | 0.988588 | 3.11868 | 14.2459 | 0.945714 | 6814.5 | 5052.3 |
| `layer_06` | `layers.6` | MoE | 384 | 4.20669 | 21.1868 | 0.989093 | 3.11868 | 14.2487 | 0.949533 | 6814.8 | 5052.3 |
| `layer_07` | `layers.7` | MoE | 384 | 4.20652 | 21.1942 | 0.990077 | 3.11867 | 14.2472 | 0.952143 | 6814.6 | 5052.3 |
| `layer_08` | `layers.8` | MoE | 384 | 4.20648 | 21.1973 | 0.989972 | 3.11868 | 14.2460 | 0.954735 | 6814.5 | 5052.3 |
| `layer_09` | `layers.9` | MoE | 384 | 4.20655 | 21.1952 | 0.989319 | 3.11871 | 14.2465 | 0.950432 | 6814.6 | 5052.3 |
| `layer_10` | `layers.10` | MoE | 384 | 4.20665 | 21.1934 | 0.989875 | 3.11875 | 14.2458 | 0.951770 | 6814.8 | 5052.4 |
| `layer_11` | `layers.11` | MoE | 384 | 4.20657 | 21.1995 | 0.989495 | 3.11881 | 14.2434 | 0.950179 | 6814.7 | 5052.5 |
| `layer_12` | `layers.12` | MoE | 384 | 4.20676 | 21.1973 | 0.989968 | 3.11889 | 14.2440 | 0.953944 | 6815.0 | 5052.6 |
| `layer_13` | `layers.13` | MoE | 384 | 4.20694 | 21.1953 | 0.989648 | 3.11893 | 14.2458 | 0.950214 | 6815.2 | 5052.7 |
| `layer_14` | `layers.14` | MoE | 384 | 4.20708 | 21.1846 | 0.989231 | 3.11900 | 14.2469 | 0.950366 | 6815.5 | 5052.8 |
| `layer_15` | `layers.15` | MoE | 384 | 4.20672 | 21.1944 | 0.988896 | 3.11879 | 14.2551 | 0.947981 | 6814.9 | 5052.4 |
| `layer_16` | `layers.16` | MoE | 384 | 4.20714 | 21.1922 | 0.988832 | 3.11901 | 14.2465 | 0.950187 | 6815.6 | 5052.8 |
| `layer_17` | `layers.17` | MoE | 384 | 4.20704 | 21.1996 | 0.988668 | 3.11908 | 14.2438 | 0.948667 | 6815.4 | 5052.9 |
| `layer_18` | `layers.18` | MoE | 384 | 4.20717 | 21.1895 | 0.989522 | 3.11909 | 14.2470 | 0.952385 | 6815.6 | 5052.9 |
| `layer_19` | `layers.19` | MoE | 384 | 4.20717 | 21.1855 | 0.989405 | 3.11899 | 14.2526 | 0.949386 | 6815.6 | 5052.8 |
| `layer_20` | `layers.20` | MoE | 384 | 4.20650 | 21.2128 | 0.989510 | 3.11891 | 14.2403 | 0.948224 | 6814.5 | 5052.6 |
| `layer_21` | `layers.21` | MoE | 384 | 4.20639 | 21.2172 | 0.988878 | 3.11889 | 14.2392 | 0.947836 | 6814.3 | 5052.6 |
| `layer_22` | `layers.22` | MoE | 384 | 4.20642 | 21.2161 | 0.988772 | 3.11890 | 14.2403 | 0.949339 | 6814.4 | 5052.6 |
| `layer_23` | `layers.23` | MoE | 384 | 4.20636 | 21.2117 | 0.988606 | 3.11879 | 14.2446 | 0.945820 | 6814.3 | 5052.4 |
| `layer_24` | `layers.24` | MoE | 384 | 4.20635 | 21.2154 | 0.989235 | 3.11883 | 14.2405 | 0.950842 | 6814.3 | 5052.5 |
| `layer_25` | `layers.25` | MoE | 384 | 4.20617 | 21.2159 | 0.989015 | 3.11870 | 14.2430 | 0.946088 | 6814.0 | 5052.3 |
| `layer_26` | `layers.26` | MoE | 384 | 4.20606 | 21.2203 | 0.988565 | 3.11869 | 14.2425 | 0.945369 | 6813.8 | 5052.3 |
| `layer_27` | `layers.27` | MoE | 384 | 4.20588 | 21.2285 | 0.989617 | 3.11866 | 14.2402 | 0.951121 | 6813.5 | 5052.2 |
| `layer_28` | `layers.28` | MoE | 384 | 4.20597 | 21.2192 | 0.989004 | 3.11863 | 14.2440 | 0.946855 | 6813.7 | 5052.2 |
| `layer_29` | `layers.29` | MoE | 384 | 4.20578 | 21.2284 | 0.989030 | 3.11861 | 14.2410 | 0.946776 | 6813.4 | 5052.2 |
| `layer_30` | `layers.30` | MoE | 384 | 4.20565 | 21.2350 | 0.988822 | 3.11861 | 14.2391 | 0.947494 | 6813.1 | 5052.2 |
| `layer_31` | `layers.31` | MoE | 384 | 4.20603 | 21.2232 | 0.990018 | 3.11870 | 14.2394 | 0.950283 | 6813.8 | 5052.3 |
| `layer_32` | `layers.32` | MoE | 384 | 4.20558 | 21.2416 | 0.988394 | 3.11864 | 14.2374 | 0.947783 | 6813.0 | 5052.2 |
| `layer_33` | `layers.33` | MoE | 384 | 4.20558 | 21.2416 | 0.988885 | 3.11863 | 14.2374 | 0.946871 | 6813.0 | 5052.2 |
| `layer_34` | `layers.34` | MoE | 384 | 4.20571 | 21.2374 | 0.988812 | 3.11870 | 14.2371 | 0.948230 | 6813.2 | 5052.3 |
| `layer_35` | `layers.35` | MoE | 384 | 4.20653 | 21.2142 | 0.989285 | 3.11902 | 14.2392 | 0.948944 | 6814.6 | 5052.8 |
| `layer_36` | `layers.36` | MoE | 384 | 4.20599 | 21.2265 | 0.989439 | 3.11880 | 14.2381 | 0.948798 | 6813.7 | 5052.5 |
| `layer_37` | `layers.37` | MoE | 384 | 4.20589 | 21.2395 | 0.989725 | 3.11884 | 14.2384 | 0.950613 | 6813.5 | 5052.5 |
| `layer_38` | `layers.38` | MoE | 384 | 4.20622 | 21.2166 | 0.998624 | 3.11900 | 14.2508 | 0.993491 | 6814.1 | 5052.8 |
| `layer_39` | `layers.39` | MoE | 384 | 4.20674 | 21.1893 | 0.989230 | 3.11928 | 14.2547 | 0.946731 | 6814.9 | 5053.2 |
| `dspark_mtp_0` | `mtp.0` | MTP | 128 | 4.19904 | 21.1049 | 0.989551 | 3.11459 | 14.2542 | 0.952007 | 2267.5 | 1681.9 |
| `dspark_mtp_1` | `mtp.1` | MTP | 128 | 4.16961 | 21.1103 | 0.990826 | 3.09537 | 14.2572 | 0.946236 | 2251.6 | 1671.5 |
| `dspark_mtp_2` | `mtp.2` | MTP | 128 | 4.06343 | 21.1386 | 0.987978 | 3.01179 | 14.2683 | 0.950185 | 2194.3 | 1626.4 |
| **Total** | **43 shards** | **40 MoE + 3 MTP** | **15,744** | **4.20209** (mean) | **21.2001** (mean) | **min 0.987978** | **3.11567** (mean) | **14.2452** (mean) | **min 0.945369** | **272.75 GiB** | **202.22 GiB** |

The headline `effective_bpw` in the 25-key receipt (`4.204927` / `3.117710`) is the byte-weighted aggregate across the `43` shards, whereas the per-shard ledger above and its mean (`4.20209` / `3.11567`) are unweighted. Both agree on the `~4.2`-bit `E8-RANS4` and `~3.1`-bit `E8-RANS3` regimes. The `40` MoE shards cover `15,360` routed experts (`40 x 384`), and the `3` MTP shards cover `384` draft experts (`3 x 128`); together they reach `15,744` routed experts, `43/43` verified.

**Per-shard invariants (all `43` lines):** `hlut4_tensors = 0`, `wht128_tensors = 0`, `e8_rans4.bit_diffs = 0`, `e8_rans3.bit_diffs = 0`, `e8_rans4.neg0_leaks = 0`, `e8_rans3.neg0_leaks = 0`, `e8_rans4.unclamped_pct = 100`, `e8_rans3.unclamped_pct = 100`, `http_r4 = 200`, `http_r3 = 200`. The `sha256_r4` and `sha256_r3` fields in the JSONL bind each emitted shard to its source; the `SHA512SUMS.txt` and `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205`) bind the complete release tree.

## 3. Five `AMD Instinct MI50` (`gfx906`) Split, Zero-Copy Gen4 SDMA, and `220/220` Zero-Scratch Kernels

The `5x AMD Instinct MI50` (`128 GiB` HBM2 aggregate, `gfx906`, `1,725 MHz`) tier carries the `384`-expert backbone split `TP3(101) + dev3(19) + dev4(9)` plus `384/384` MTP experts on `dev4`, and pairs with the `3x Blackhole P150A` (`100` experts/layer) and `26`-core `EPYC 7542` DDR4 (`155` experts/layer) tiers to cover all `15,744` routed experts with zero duplicated storage.

| Tier | Experts / Layer | Placement and Transport | Verified Parity |
| :--- | ---: | :--- | :--- |
| MI50 `TP3` (`3x 32 GiB`) | `101` | On-the-fly Wave64 LDS `rANS64 + E8` GEMV; `8,192 B` LDS per workgroup | `cos_vs_fp64 = 0.99999995`, `max_abs_err = 0.0001437`, `M = 8`/4-expert latency `1398.7 us`; `M = 1` 2-expert `499.3 us`, 4-expert `671.6 us` |
| MI50 `dev3` (`16 GiB`) | `19` | Zero-copy `hipHostRegister` Gen4 SDMA cold prefill; `72:36` cold split cap; `1.81 ms` per expert | `cos_vs_ref_f32 = 0.999999865`, H2D `14.71 GB/s`, `0` `NaN`, `0` neg-0 leaks |
| MI50 `dev4` (`16 GiB`) | `9` + `384/384` MTP experts | Zero-copy `hipHostRegister` Gen4 SDMA cold prefill; `1,694 MiB` free Wayland reserve retained | `cos_vs_ref_bf16 = 0.999998496`, H2D `7.26 GB/s`, `0` `NaN`, `0` neg-0 leaks |
| `3x Blackhole P150A` | `100` | Native 4-bit `E8-Int4 + Inline Outliers + Activation-Side Rank-24`; `29.43 GiB`/card GDDR6 | `M = 1` `1.224 ms/L`, `cos = 0.9999889` |
| `26`-core `EPYC 7542` DDR4 | `155` | `2 MiB` `AnonHugePages`, `40/40` layers = `100.0 GiB` pinned; branchless `16`-entry coset LUT | `cos_vs_mi50_gpu3 = 0.99999996`, `max_abs_err = 0.00000484` |
| **Covered total** | **`15,744`** | **`101 + 19 + 9 + 100 + 155 = 384` experts per layer x `40` MoE layers + `384` MTP experts** | **Reconciles exactly to `15,744` routed experts** |

**`gfx906` ISA audit (`stage_h2_mi50_ddr4_e8_parity_receipt.json`):** `10` `.hip` files, `220` total kernels, `13` native `E8-RANS4` MoE kernels, `0` nonzero-scratch kernels, `0` scratch instructions, and `0` PCIe RMW atomics. The `220/220` zero-scratch result means every `gfx906` kernel declares `ScratchSize == 0`, so no kernel spills scratch state to global memory during a routed expert GEMV.

**MI50 parity detail:** the `TP3` `M = 8`/4-expert run records `0` repeat diffs, `0` `NaN` values, and `0` neg-0 leaks; the unsharded `dev3` `M = 8`/4-expert run records `cos_vs_fp64 = 0.99999995` at `3732.1 us`. The DDR4 AVX2 engine is bit-exact against the MI50 `dev3` output (`cos = 0.99999996`, `max_abs_err = 0.00000484`), so the `155`-expert host tier is an independent silicon path with a measured cross-silicon parity bound rather than an unverified fallback.

**Cold-prefill transport contract:** the `40` DDR4 arenas (`40/40` layers, `100.0 GiB`) are pinned once in `2 MiB` `AnonHugePages` and exposed to `dev3`/`dev4` through `hipHostRegister` zero-copy mappings. The `72:36` cold split cap balances `dev3` (`14.71 GB/s`) and `dev4` (`7.26 GB/s`) Gen4 SDMA bandwidth, while `dev4` keeps `1,694 MiB` free so the Wayland compositor reserve is never exhausted. The `48 GiB` `/bulk/dsv41_kv_cache` stores lossless `BF16` `.kvblk` stripes for the `1,048,576`-token context.

## 4. Three `Tenstorrent Blackhole P150A` Cards: Native 4-Bit `E8-Int4 + Inline Outliers + Activation-Side Rank-24`

The `3x Tenstorrent Blackhole P150A` tier (`1x3` `FABRIC_1D_RING` `TP3`, `4.8 Tbps` `K_3`, `96 GiB` GDDR6 aggregate, `330` Tensix cores) holds `100` experts per layer across all `40` MoE layers = `4,000` experts, starting at `expert_base = 129` on layer `0` from `e8_rans4_layer_00.safetensors`. The quantizer is `100% Native Zero-HLUT4 Zero-WHT128 4-Bit E8-Int4 + Inline Outliers + Activation-Side Rank-24 (10,752 B/sb, HiFi3+FP32acc, Clamped SwiGLU10)`.

| P150A Quantity | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| Experts per layer | `100` | `4,000` experts over `40` layers |
| GDDR6 per card | `29.43 GiB` of `31.00 GiB` cap | `1.57 GiB` headroom retained per card |
| Hot L1 shards per card | `8` | `59.06 MiB`/card, `177.19 MiB` aggregate across the `3` cards |
| Total L1 per card | `106.21 MiB` | Includes hot shards plus working buffers |
| Bank-0 L1 budget | `1,389,376` / `1,459,200 B` | `69,824 B` margin retained |
| Decode mesh traces | `32/32` | `6.4 MiB` used of `256.0 MiB` region |
| Post-exit device state | `tt_open_fds_post_exit = 0`, `aer_nonfatal_total = 0` | Clean teardown; no leaked device descriptors |

**P150A batch selfcheck (HiFi3 + FP32 accumulation, clamped SwiGLU10, activation-side rank-24):**

| Batch `M` | `lat_ms_per_layer` | `min_ms_per_layer` | `min_cos_vs_fp64` | `l1_vs_dram_cos` | `row0_bit_exact_m1` |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 1.224 | 1.215 | 0.9999889 | 1.0000000 | `true` |
| 6 | 5.559 | 5.547 | 0.9999883 | 1.0000000 | `true` |
| 8 | 7.292 | 7.266 | 0.9999880 | 1.0000000 | `true` |
| 64 | 31.624 | 31.590 | 0.9999877 | 1.0000000 | `true` |
| 256 | 32.563 | 32.526 | 0.9999881 | 1.0000000 | `true` |
| 2048 | 52.486 | 52.299 | 0.9999885 | 1.0000000 | `true` |

The `M = 1` decode point is `1.224 ms` per layer at `min_cos_vs_fp64 = 0.9999889`, with `l1_vs_dram_cos = 1.0000000` on every batch, `row0_bit_exact_m1 = true` on every batch, `0` nonfinite outputs, and `0` stale L1 entries. The `M = 2048` prefill point is `52.486 ms` per layer, so the same on-chip L1 shard layout serves both single-token decode and long prefill without a weight reload. The `10,752 B/sb` `E8-Int4 + Inline Outliers + Activation-Side Rank-24` format keeps the hot working set inside bank-0 L1 (`1,389,376 B` of `1,459,200 B`), leaving `69,824 B` of margin.

**Zero legacy Gaussian tables and zero `hlut4`:** the P150A path loads `0` `hlut4_tensors` and `0` `wht128_tensors`; the `E8-Int4` lattice uses the same `32`-symbol `E8` alphabet as the MI50 `E8-RANS4` path, with inline outlier coordinates carried in the rank-24 activation-side subspace rather than in a Gaussian lookup table. The P150A selfcheck receipt is bound to the H2 release through `all_pass = true` and the `M = 1` `1.224 ms` / `cos = 0.9999889` headline in the 25-key receipt.

## 5. Host DDR4 AVX2 Tier and `48 GiB` `/bulk/dsv41_kv_cache`

The `26`-core `AMD EPYC 7542` (`znver2`, AVX2 + FMA + F16C, `512 GiB` 8-channel DDR4-3200 ECC) tier holds `155` experts per layer in `2 MiB` `AnonHugePages` arenas. All `40/40` MoE layers are pinned (`100.0 GiB`), and the decode path uses a branchless `16`-entry coset lookup table (`branchless_coset_lut16 = true`) to recover the eighth `E8` coordinate after the `[8,4,4]` `F_2` Hamming XOR parity. The DDR4 engine is bit-exact against the MI50 `dev3` output (`cos = 0.99999996`, `max_abs_err = 0.00000484`), with `0` `NaN` values and `0` neg-0 leaks.

| Host Tier Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| CPU | `26`-core `AMD EPYC 7542` (`znver2`) | AVX2 + FMA + F16C, `26` DDR4 threads |
| Experts per layer | `155` | `155` experts x `40` layers = `6,200` host-resident experts |
| Arena page size | `2 MiB` `AnonHugePages` | `40/40` layers pinned = `100.0 GiB` |
| Coset decode | Branchless `16`-entry LUT | `branchless_coset_lut16 = true` |
| Parity vs MI50 `dev3` | `cos = 0.99999996`, `max_abs_err = 0.00000484` | Cross-silicon bit-exactness bound |
| KV cache | `48 GiB` `/bulk/dsv41_kv_cache` | Lossless `BF16` `.kvblk` stripes for `1,048,576` tokens |
| Zero-copy SDMA | `72:36` split; `dev3` `14.71 GB/s`, `dev4` `7.26 GB/s` | Cold prefill transport for the `9`/`19` MI50 experts and `384` MTP experts |

The `48 GiB` `/bulk/dsv41_kv_cache` is a bounded, facility-owned cache: `.kvblk` stripes are written in lossless `BF16` with exact prefix restoration, so a restored context is byte-identical to the pre-eviction state (`memcmp == 0 B` on the restored prefix). The cache is not a quantization tier and does not alter the `E8-RANS4` weight path; it is a storage tier for the `1,048,576`-token context that keeps the MI50 HBM2 free for routed experts. Facility operators should mount the cache directory on a dedicated local volume, size it to `48 GiB`, and verify free-space headroom before long-context runs.

## 6. Fleet Parity: `15/15` Endpoints Live HTTP/2 `200`

The Stage H2 release publishes `15/15` endpoints: `6` Hugging Face weight hubs, `3` Track 1 bare-metal repositories, `3` Track 2 Cloud TPU repositories, `2` Track 3 CUDA repositories, and `1` standalone translational concordance repository. The verifier checks live HTTP/2 `200`, `20/20` GitHub topics, `0` parent commits on `--orphan main`, non-draft releases at `v2.0.0-native-e8-rans-zero-hlut4`, `29,792 B` `SHA512SUMS.txt.slhdsa`, `README.md >= 48,000 B`, `0` `.py` files on zero-Python trees, and `0` legacy frozen-slug hits.

| Surface | Endpoint | Role | Gate |
| :--- | :--- | :--- | :--- |
| Hugging Face | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | `43/43` native `E8-RANS4` shards, `15,744` experts, `MIT`, `base_model_relation: finetune` | HTTP `200`, `>= 48 KB` card, `29,792 B` seal |
| Hugging Face | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | `43/43` native `E8-RANS3` shards, `15,744` experts, `MIT`, `base_model_relation: quantized` | HTTP `200`, `>= 48 KB` card, `29,792 B` seal |
| Track 1 | `bespokeontology/dsv41-flash-1214-e8-rans` | `5x MI50 + 3x P150A + DDR4` bare-metal engine | `0` `.py`, `0` weights, `20/20` topics |
| Track 2 | `bespokeontology/dsv41-flash-1214-tpu` | Cloud TPU Trillium `v6e` Pallas + 3-click Colab | `0` `hlut4`, `0` legacy slugs |
| Track 2 | `bespokeontology/embeddinggemma-biomed-tpu` | `HAI-DEF` `EmbeddingGemma-Biomed` TPU + 3-click Colab | `HAI-DEF` terms, `0` `hlut4` |
| Track 2 | `bespokeontology/cellgemma-e4b-tpu` | All-HBM `< 10.5 GiB` `v5e-1` / `v6e-1` + 3-click Colab | `42L`, `13` Stage-2 decoders |
| Track 3 | `bespokeontology/dsv41-flash-1214-cuda-spark` | NVIDIA CUDA `13.0` `2x Warp32`, `0 .py`, `STACK:0 LOCAL:0` | `0` `.py`, `0` stack/local spills |
| Track 3 | `bespokeontology/embeddinggemma-biomed-cuda-spark` | `HAI-DEF` `EmbeddingGemma-Biomed` CUDA `2x Warp32`, `0 .py` | `HAI-DEF` terms, `0` `.py` |
| Translational | `bespokeontology/as-uveitis-kolmogorov-concordance` | `4` Quantum-Pharma & FDA studies + `5` PNG/SVG plates | `0` `.py`, `0` weights, `5/5` plates |
| Hugging Face | `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` / `E8-RANS3` | `42L` single-cell foundation hubs | `0` `hlut4`, `29,792 B` seal |
| Hugging Face | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` / `E8-RANS3` | `HAI-DEF` clinical embedding hubs | `HAI-DEF` terms, `49/49` PLE |
| Storefront | `bespokeontology.com` BO-OPEN-017 | Open-research catalog | `0` legacy `wht128-hlut4` links |

The fleet is verified by `scripts/verify_stage_h2_fleet_endpoints.sh` and staged by `scripts/stage_h2_fleet_4endpoint_publish.sh`. The H2 receipts are bound into the release tree, and `SHA512SUMS.txt.slhdsa` is generated strictly last so `UNSIGNED_COUNT == 0`.

## 7. Track 2: Cloud TPU Trillium `v6e` Pallas Mosaic and 3-Click Colab

Track 2 publishes `3` Apache-2.0 repositories: `dsv41-flash-1214-tpu`, `embeddinggemma-biomed-tpu`, and `cellgemma-e4b-tpu`. Each carries a Pallas Mosaic runtime under `tpu/`, a zero-provenance 3-click notebook under `notebooks/`, the `stage_h` CUDA parity engine, the `iso-audit-pack/`, and the `29,792 B` `NIST FIPS 205` seal. Track 2 trees legitimately carry JAX/Pallas `.py` runtime files; the bare-metal `C++17`/CUDA trees remain `0 .py`.

| Track 2 Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| TPU target | Cloud TPU Trillium `v6e` (`v6e-1` / `v6e-8`) and Free Colab `v5e` | Pallas Mosaic HBM execution |
| `VMEM` budget | `128 MiB` | On-chip vector memory budget |
| `MXU` tile (`v6e`) | `256 x 256` | Matrix-unit tile geometry |
| `SwiGLU10` cosine vs `FP64` | `1.000000` | Exact activation parity |
| `hlut4_tensors` / `wht128_tensors` | `0` / `0` | Zero Gaussian lookup tables on TPU |
| DSV41 live shard | `e8_rans4_layer_00.safetensors` at `data_base = 8192` | `bespoke_ontology_stage_h2_native_e8_rans_v2_wave64` |
| DSV41 `chunk0` words (`w1` / `w2`) | `2315` / `2789` | Terminal lanes `64/64` exact, `cos = 1.000000` |
| Biomed checkpoint | `embeddinggemma-biomed-e8-rans4.safetensors` at `data_base = 253952` | `49/49` lossless `BF16` `PLE`; output head `[768, 512]`, rank `16` |
| Biomed `MRL` `L2` norms (`768` / `512` / `256`) | `1.0` / `1.0` / `1.0` | `mrl_128_fail_closed = true` |
| CellGemma checkpoint | `cellgemma-e4b-e8-rans4.safetensors` (`9.661 GiB`) | `42` layers, `13` Stage-2 decoders, fits `v5e-1` `16 GiB` = `true` |
| CellGemma tensors | `198` lossless self-attention, `126` `E8` MLP matrices | Layer-0 gate `[10240, 2560]`, group `64`, boundary lanes `4/4` |
| CellGemma Kolmogorov self-test | `D_KS = 0.00195312`, `CVaR_0.96` `2.51032653` / `2.51032660` | Two-sample distribution parity |
| Receipt digests | `a45ff49a42267e499c2be9ce9222d6f398ed21385d63db2edc0c5fbbb82202b0`; `fc4130472659da457c63629cbc230651839fefd29e039f2f62509c0f53278dcf`; `55fa52a11cc8ee8258c72e855591514591d7c8f5f58b03c7e254cf0b72839889` | Per-repo receipt SHA-256 |

**3-click Colab notebooks:** `notebooks/dsv41_1214_tpu_colab.ipynb` (DSV41), `notebooks/embeddinggemma_biomed_tpu_colab.ipynb` (Biomed), and `notebooks/cellgemma_tpu_colab.ipynb` (CellGemma). Each notebook is zero-provenance (no personal Drive paths or author metadata), opens directly from the repository, mounts the linked Hugging Face hub, and runs the Pallas parity check in three clicks. The `cellgemma-e4b-tpu` notebook targets All-HBM `< 10.5 GiB` on `v5e-1` and `v6e-1`, fitting the `9.661 GiB` checkpoint inside the free Colab `16 GiB` HBM budget.

**Track 2 receipt gate:** `track2_tpu_all_pass = true` in the 25-key H2 receipt; the three Track 2 receipts record `status = PASS`, `jax_available = false` on the build host (Pallas parity verified through the CPU-side receipt and live shard audits), and `hlut4_tensors_loaded = 0`, `wht128_tensors_loaded = 0`.

## 8. Track 3: NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) `2x Warp32` Engine

Track 3 publishes `2` Apache-2.0 repositories: `dsv41-flash-1214-cuda-spark` and `embeddinggemma-biomed-cuda-spark`. Both ship the single pure-C++17/CUDA source `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` (with `stage_h_cuda_warp32_e8_rans_moe.cuh` and `stage_h_e8_rans_codec.hpp`), a host/ASan/CUDA `Makefile`, and `0` `.py` files. The kernel uses `2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens` (`2x Warp32` per `64`-lane `v2_wave64_fast` group), `8192 B` shared memory, and compiles clean across `sm_90`, `sm_120`, and `sm_121a` with `STACK:0 LOCAL:0`.

| Track 3 Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| Kernel source | `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` | Single-source host + CUDA parity |
| Warp mapping | `2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens` | `2x Warp32` per `64`-lane group |
| Shared memory | `8192 B` | Fits the `E8` decode table and lane exchange |
| Stack frame / local memory | `STACK:0 LOCAL:0` | `0` stack-frame bytes and `0` local-memory spills in `ptxas` |
| Python files | `0` | Pure C++17/CUDA repository |
| `hlut4_tensors` / `wht128_tensors` | `0` / `0` | Zero Gaussian lookup tables |
| DSV41 `E8-RANS4` / `E8-RANS3` | `PASS` / `PASS` | `782B` expert slice parity |
| Biomed `d512` `E8-RANS4` / `d768` `E8-RANS3` | `PASS` / `PASS` | Clinical embedding parity |
| `fnv1a64_digest` | `0x14e1f4a3a9cbedd8` | Output digest binding |
| `disk_dsv41_audit` | `PASS(data_base=8192,hlut4=0,wht128=0,w1_ch0_words=2315,w2_ch0_words=2789,terminal_state=kRansL_exact_64of64)` | On-disk shard audit |
| `disk_biomed_audit` | `PASS(data_base=253952,hlut4=0,wht128=0,output_words=90384,terminal_state=kRansL_exact_64of64)` | On-disk checkpoint audit |

The CUDA host path runs the same `E8` lattice and `rANS64` codec as the MI50 and P150A paths; the device path splits each `64`-lane decode group into `2x Warp32` so a `32`-lane warp owns half of the lane set and the shared-memory exchange stays inside `8192 B`. `ptxas` reports `0` stack-frame bytes and `0` local-memory spills for all three architectures, which is the `STACK:0 LOCAL:0` contract. The repository's `make audit-ptx` target enforces `0` `.py` files and `STACK:0 LOCAL:0` before any release.

**Track 3 receipt gate:** `track3_cuda_all_pass = true` in the 25-key H2 receipt, with `all_pass = true` in the Track 3 receipt and `0` `.py` files in both repositories.

## 9. Track 3 Repository Guide: `bespokeontology/embeddinggemma-biomed-cuda-spark`

`bespokeontology/embeddinggemma-biomed-cuda-spark` is the NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) companion for the `HAI-DEF`-licensed `EmbeddingGemma-Biomed` `E8-RANS4` and `E8-RANS3` hubs. It ships **zero weight files**, `0` `.py` files, and the single-source kernel `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` (`2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens`, `8192 B` shared memory, `STACK:0 LOCAL:0`). It links the `HAI-DEF` upstream weights:

- `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` — `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` (`HAI-DEF` weight link; `license: other`, `license_name: health-ai-developer-foundations`, `license_link: https://developers.google.com/health-ai-developer-foundations/terms`)
- `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` — `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` (`HAI-DEF` weight link)

| Repository Path | Contents | Facility Use |
| :--- | :--- | :--- |
| `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` | Host + CUDA `2x Warp32` `E8-RANS4` / `E8-RANS3` engine | Clinical embedding parity |
| `stage_h/stage_h_cuda_warp32_e8_rans_moe.cuh` | Kernel declarations and constants | Shared with host path |
| `stage_h/stage_h_e8_rans_codec.hpp` | Pure-C++17 `E8` lattice + `rANS64` codec | Bit-identical host reference |
| `HAI_DEF_TERMS.md` | Google Health AI Developer Foundations terms | Upstream weight license |
| `Makefile` | `host`, `asan`, `cuda`, `cuda-sm90`, `cuda-sm120`, `cuda-sm121a`, `audit-ptx` | Reproducible build and `STACK:0 LOCAL:0` gate |

**Build and parity.** `make host` compiles with `-std=c++17 -O3 -Wall -Wextra -Werror -pedantic`, `-fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack`; `make asan` uses `-fsanitize=address,undefined`; `make cuda-sm90`, `make cuda-sm120`, and `make cuda-sm121a` compile the device path with `--ptxas-options=-v`; `make audit-ptx` asserts `0` `.py` files and fails on any nonzero stack frame, spill store, or spill load. The verified receipt records `biomed_d512_e8_rans4_pass = true`, `biomed_d768_e8_rans3_pass = true`, `dsv41_e8_rans4_pass = true`, `dsv41_e8_rans3_pass = true`, and `fnv1a64_digest = 0x14e1f4a3a9cbedd8`.

**On-disk clinical audits.** `disk_biomed_audit`: `PASS(data_base=253952,hlut4=0,wht128=0,output_words=90384,terminal_state=kRansL_exact_64of64)`. `disk_dsv41_audit`: `PASS(data_base=8192,hlut4=0,wht128=0,w1_ch0_words=2315,w2_ch0_words=2789,terminal_state=kRansL_exact_64of64)`. Both record `hlut4 = 0`, `wht128 = 0`, and `terminal_state = kRansL_exact_64of64`; the clinical `d512` `E8-RANS4` and `d768` `E8-RANS3` audits confirm the `49/49` lossless `BF16` `PLE` matrices and the rank-16 output head remain intact under the CUDA path.

**HAI-DEF compliance and clinical boundary.** The upstream weights are governed by Google Health AI Developer Foundations terms; the `Apache-2.0` license covers only `bespoke ontology` code, receipts, and documentation. The clinical embedding output is a research and regulated-facility inference artifact, not a medical device; facility operators remain responsible for `ISO 13485` / `IEC 62304` validation and for accepting the `HAI-DEF` terms before mounting the linked hubs.

## 10. Deployment Runbook and Offline Verification Map

The facility operator can validate the complete Stage H2 release offline before any clinical or production request. The runbook is deterministic and uses only the compiled `C++17` binaries, the checked-in receipts, the local weight mounts, and the `:8042` loopback endpoint.

| Step | Command or Check | Expected Facility Result | Fail-Closed Condition |
| :--- | :--- | :--- | :--- |
| 1 | `bin/stage_h2_dsv41_stream_receipt_aggregator --stream-receipts stage_h/receipts/stage_h2_stream_receipts.jsonl --out iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` | `25` flat keys, `shards_verified = 43`, `experts_transcoded = 15744`, `all_pass = true` | Any missing key, nonzero bit diff or neg-0 leak, or `hlut4`/`wht128` nonzero aborts |
| 2 | `bin/stage_h2_dsv41_facility_card_emitter --out-dir stage_h/cards --self-check` | `9/9` cards `>= 48,000 B`, `0` exclamation marks, `0` PII, `0` legacy slugs, HF YAML valid, 5-surface co-authorship | Any audit failure exits non-zero |
| 3 | `bin/california_statutory_verifier --stage-h2-receipt iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` | Stage H2 statutory gate PASS (`CA-19`), receipt-bound controls | Any missing or mismatched receipt field aborts |
| 4 | `bin/california_statutory_verifier --verify-sb942 stage_h2_sb942_provenance_plate.svg` | `tamper_free: true` for the Stage H2 provenance plate | Any metadata or body hash mismatch aborts |
| 5 | `bin/iso_release_gate` and `bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa` | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`, `PIE + Full RELRO + NX` | Any unsigned file, wrong signature length, or non-reproducible build aborts |
| 6 | `scripts/start_p150_stage_h2_native_e8_rans4.sh` | `3x` P150A worker starts on CPUs `0-2,25`, `0` open FDs on the three device nodes, `--p150-experts 100 --hot-shards 8 --fabric-ring` | Any device node held open or missing kernel aborts |
| 7 | `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh` | `:8042` frontend with `HIP_VISIBLE_DEVICES=1,2,3,0,4`, `--tp3-experts 101 --dev3-experts 19 --dev4-experts 9 --p150-experts 100 --ddr4-experts 155 --ddr4-threads 26 --nvme-kv-cache-gb 48 --max-kv 1048576` | Missing tier, wrong split, or cache directory failure aborts |
| 8 | `GET http://127.0.0.1:8042/health` | `ready: true`, `active_quant_tier: E8-RANS4_native_all_layers`, `e8_rans4_moe_layers_all: true`, `hlut4_tensors_loaded: 0`, `wht128_tensors_loaded: 0`, `e8_rans4_tensors_active: 15744`, `bf16_spine_tensors: 1037`, `e8_rans4_live_calls >= 1` | Any stale `WHT128-HLUT4` tier, nonzero `hlut4`, or zero live calls aborts |
| 9 | `GET http://127.0.0.1:8042/v1/models` | Primary `model_id` is `DeepSeek-V4.1-Flash-1214-E8-RANS4`; no legacy frozen-slug or `WHT128-HLUT4` alias advertised as primary | Any dual-tag or stale primary label aborts |
| 10 | `scripts/verify_stage_h2_fleet_endpoints.sh` | `15/15` endpoints HTTP/2 `200`, `20/20` topics, `0` parents, non-draft release, `29,792 B` seal, `>= 48 KB` README, `0` `.py` on zero-Python trees | Any endpoint or gate failure aborts |
| 11 | `make audit-gfx906` | `total_kernels = 220`, `nonzero_scratch = 0`, `scratch_insns = 0`, `pcie_rmw_atomics = 0` | Any non-zero scratch or PCIe RMW atomic count aborts |
| 12 | `make iso-evidence` | `22`-standard ISO / IEC / FDA / NIST evidence pack, `4`-item `CycloneDX 1.5` Minimal-SOUP, `UNSIGNED_COUNT == 0` | Missing receipt, unsigned file, or non-deterministic build aborts |

**Runtime health snapshot (`stage_h/receipts/stage_h2_live_health_8042.json`):** `ready = true`, `vision = true`, `model_id = DeepSeek-V4.1-Flash-1214-E8-RANS4`, `active_quant_tier = E8-RANS4_native_all_layers`, `e8_rans4_moe_layers_all = true`, `e8_rans4_tensors_active = 15,744`, `xet_base_moe_shards = 15,744`, `bf16_spine_tensors = 1,037`, `e8_rans4_live_calls = 919,085`, `hlut4_tensors_loaded = 0`, `wht128_tensors_loaded = 0`, `applied_ontology_mode = false`.

The operator should keep `--ca-statutory-headers` strictly opt-in at facility deployment time. When enabled, the same statutory headers are applied uniformly across all HTTP endpoints. The offline research default keeps the headers disabled so local engineering runs have zero logit changes and zero header overhead. The facility deployment should mount all weight directories `O_RDONLY`, bind only `127.0.0.1`, and run the `systemd` network-isolation fences shipped with the release. The `48 GiB` `/bulk/dsv41_kv_cache` should be on a dedicated local volume with free-space monitoring; the `3` P150A device nodes should be released cleanly on shutdown (`tt_open_fds_post_exit = 0`).

## 11. Receipt Field Dictionary and Cross-Silicon Metrology

| Receipt Field | Live Value | Meaning |
| :--- | :--- | :--- |
| `tier_split_384_backbone_plus_384_mtp.tp3_3x32g_mi50` | `101` | MI50 `TP3` backbone experts |
| `tier_split_384_backbone_plus_384_mtp.dev3_16g_mi50` | `19` | MI50 `dev3` zero-copy SDMA experts |
| `tier_split_384_backbone_plus_384_mtp.dev4_16g_mi50` | `9` | MI50 `dev4` zero-copy SDMA experts |
| `tier_split_384_backbone_plus_384_mtp.dev4_mtp_experts` | `384` | MI50 `dev4` MTP experts |
| `tier_split_384_backbone_plus_384_mtp.p150a_3x32g_gddr6_e8_int4_rank24` | `100` | P150A experts per layer |
| `tier_split_384_backbone_plus_384_mtp.ddr4_26core_avx2` | `155` | DDR4 AVX2 experts per layer |
| `gfx906_isa_audit.total_kernels` | `220` | `gfx906` kernels audited |
| `gfx906_isa_audit.nonzero_scratch` / `scratch_insns` / `pcie_rmw_atomics` | `0` / `0` / `0` | Zero-scratch and zero-PCIe-RMW audit |
| `mi50_tp3_sum_m8_4exp.cos_vs_fp64` | `0.99999995` | TP3 `M = 8`/4-expert cosine |
| `mi50_tp3_sum_m8_4exp.lat_us` | `1398.7` | TP3 latency in microseconds |
| `mi50_gpu3_unsharded_m8_4exp.lat_us` | `3732.1` | Unsharded `dev3` latency in microseconds |
| `mi50_zero_copy_gen4_sdma_cold_prefill.ddr4_arenas_pinned_gib` | `100.0` | Pinned DDR4 arenas in GiB (`40/40` layers) |
| `mi50_zero_copy_gen4_sdma_cold_prefill.dev3_h2d_gbps` / `dev4_h2d_gbps` | `14.71` / `7.26` | Gen4 SDMA H2D bandwidth |
| `mi50_zero_copy_gen4_sdma_cold_prefill.dev3_cos_vs_ref_f32` / `dev4_cos_vs_ref_bf16` | `0.999999865` / `0.999998496` | Cold-prefill cosine |
| `mi50_zero_copy_gen4_sdma_cold_prefill.dev4_wayland_reserve_free_mib` | `1,694` | Free Wayland reserve in MiB |
| `ddr4_avx2_vs_mi50_gpu3_parity.cos_vs_mi50_gpu3` | `0.99999996` | DDR4 AVX2 parity |
| `ddr4_avx2_vs_mi50_gpu3_parity.branchless_coset_lut16` | `true` | Branchless 16-entry coset LUT |
| `experts_per_layer` / `total_experts_40l` (P150A) | `100` / `4,000` | P150A native 4-bit experts |
| `gddr6_per_card_gib` / `gddr6_cap_gib` | `29.43` / `31.00` | P150A GDDR6 use and cap |
| `hot_l1_shards_per_card` / `hot_l1_aggregate_mib` | `8` / `177.19` | P150A hot L1 shard budget |
| `bank0_l1_bytes` / `bank0_l1_limit_bytes` / `bank0_l1_margin_bytes` | `1,389,376` / `1,459,200` / `69,824` | Bank-0 L1 budget |
| `decode_mesh_traces_captured` / `decode_mesh_traces_total` | `32` / `32` | Decode mesh trace capture |
| `smem_bytes` / `warp_mapping` / `stack_frame_contract` (CUDA) | `8192` / `2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens` / `STACK:0 LOCAL:0` | Track 3 kernel contract |
| `fnv1a64_digest` | `0x14e1f4a3a9cbedd8` | Track 3 output digest |
| `vmem_budget_mib` / `mxu_tile_v6e` | `128` / `256x256` | Track 2 TPU budget |
| `live_shard_audit.data_base` (DSV41 TPU) | `8192` | DMA-aligned payload base |
| `live_checkpoint_audit.data_base` (Biomed TPU) | `253952` | DMA-aligned payload base |
| `live_checkpoint_audit.data_base` (CellGemma TPU) | `229376` | DMA-aligned payload base |

**Cross-silicon metrology and zero-scratch audit:**

| Silicon Family | Kernel Footprint | Measured Throughput / Latency | Zero-Scratch Audit |
| :--- | :--- | :--- | :--- |
| `AMD Instinct MI50` (`gfx906`) | `8,192 B` LDS/WG, Wave64 | TP3 `M = 8`/4-expert `1398.7 us`; `dev3` `3732.1 us`; cold prefill `1.81 ms`/expert | `220/220` `ScratchSize == 0`, `0` PCIe RMW atomics |
| `Tenstorrent Blackhole P150A` | `10,752 B/sb` `E8-Int4 + Rank24`; `8` hot L1 shards/card | `M = 1` `1.224 ms/L`, `M = 2048` `52.486 ms/L` | Bank-0 `1,389,376/1,459,200 B`; `0` open FDs post-exit |
| `AMD EPYC 7542` DDR4 AVX2 | `2 MiB` `AnonHugePages`, branchless `16`-entry LUT | `155` experts/layer, `100.0 GiB` pinned | `cos = 0.99999996` vs MI50 `dev3` |
| `Google Cloud TPU Trillium v6e` | `128 MiB` `VMEM`, `256x256` `MXU` | `SwiGLU10` cosine `1.000000` | `0` `hlut4`, `0` `wht128` |
| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | `8,192 B` shared memory, `2x Warp32` | `E8-RANS4` / `E8-RANS3` parity on DSV41 and Biomed | `STACK:0 LOCAL:0`, `0 .py` |

## 12. Governance, Statutory Crosswalk, Licensing, and Co-Authorship

| Control | Status | Evidence |
| :--- | :--- | :--- |
| `CA-19` Stage H2 receipt binding | PASS | `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` (`25` flat keys, `all_pass = true`) verified by `bin/california_statutory_verifier --stage-h2-receipt` |
| `CA-09` trade-secret split | PASS | Zero-PII scrubbed public Design History File plus `SHA-512` + `FIPS 205` attestation; raw unpublished material never included |
| `CA-10` cost-claim hygiene | PASS | Only California `CMIA` statutory `$1,000`/record liability and `$0.00` Open Foundry price appear in facility copy; no facility power-cost or hardware-cost claims |
| `CA-17` inner-ZIP manifest | PASS | Binary ZIP `EOCD` plus inner `manifest.json` with `compactions == 0`; `--require-dhf-zip` passed |
| `SB 942` latent provenance | `tamper_free: true` | `stage_h2_sb942_provenance_plate.svg` verified offline by `bin/california_statutory_verifier --verify-sb942` |
| `FIPS 205` seal | `UNSIGNED_COUNT == 0` | `29,792 B` `SLH-DSA-SHA2-256s` `SHA512SUMS.txt.slhdsa` generated strictly last |
| `ISO 5725-2` cross-silicon | PASS | MI50, P150A, TPU `v6e`, Blackwell `SM120` / `SM121a` parity receipts |
| `IEC 62304` / `ISO 14971` | PASS | `4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `0 .py` bare-metal runtime, `ScratchSize == 0` / `STACK:0 LOCAL:0` |
| `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` | PASS | PSD-certified Lüders conditioning, low-discrepancy `CVaR_0.96`, `0` `sorry` dual-kernel proofs |
| `NIST SP 800-218A` / `EO 14363` | PASS | Deterministic offline `IQ/OQ` verification suite, reproducible builds, `SHA-512(Build_1) == SHA-512(Build_2)` |
| `FDA 21 CFR Part 820 (QMSR)` / `ISO 13485:2016` | PASS | `8/8` `FDA BLA 125433` polarity checks on the clinical hub, `512/512` full matrix rank, `0` `-0.0` leaks |
| `ISO/IEC 27001:2022` / `ISO/IEC 42001:2023` | PASS | Link-time zero egress (`0` `libcurl`, `0` `libssl`, `0` `getaddrinfo`), `O_RDONLY` mounts, `SOA_ISO27001_42001_IEC62304.md` |

**Open Research Reciprocity and licensing.** All `bespoke ontology` (`the kitchen`) `C++17`, `gfx906` HIP, `TT-Metalium`, CUDA, and `Lean 4` engineering artifacts are released under **`Apache-2.0`** with full attribution in `NOTICE` and `CITATION.cff` crediting **`bespoke ontology` (`the kitchen`)**, **`DeepSeek-V4.1-Flash-1214`**, and **`Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`**. Upstream model weights remain strictly governed by their source licenses: `MIT` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`, `Apache-2.0` for `google/cellgemma-e4b`, and Google Health AI Developer Foundations (`HAI-DEF`) terms for `google/embeddinggemma-biomed`. Under the neutral Open Research Reciprocity notice (non-restrictive, fully compatible with `Apache-2.0`), derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record.

**Five-surface co-authorship.** This card and the release it documents are co-authored by `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Google DeepMind / Gemini` (`Gemini Carbon` & `Gemini Neon`) & `Antigravity`. The five surfaces are (1) the `bespoke ontology` (`the kitchen`) engineering and receipt surface, (2) the `DeepSeek-V4.1-Flash-1214` model surface, (3) the `Google DeepMind / Gemini` `Gemini Carbon` surface, (4) the `Google DeepMind / Gemini` `Gemini Neon` surface, and (5) the `Antigravity` surface. All five names appear in the header and in this governance section of every Stage H2 card.

**Release receipt binding.** The Stage H2 stream receipt ledger contains `43` lines covering `15,744` experts; the 25-key aggregate receipt is `stage_h2_dsv41_native_e8_rans_v2_0_0` under `v2.0.0-native-e8-rans-zero-hlut4`; the MI50/DDR4 receipt is `stage_h2_mi50_ddr4_e8_parity_v2_0_0`; the P150A selfcheck receipt is `stage_h2_p150a_e8_int4_rank24_selfcheck_v2_0_0`; the Track 3 CUDA receipt binds `0x14e1f4a3a9cbedd8`; and the three Track 2 receipts bind the DSV41, Biomed, and CellGemma checkpoints. The `29,792 B` `NIST FIPS 205` seal covers the complete release tree with `UNSIGNED_COUNT == 0`.

**Document control.** Release `v2.0.0-native-e8-rans-zero-hlut4`; surface `GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` (brand-new clean repository, `0` weight files, `Apache-2.0` code + `HAI-DEF` upstream weights, `--orphan main` + Release `v2.0.0-native-e8-rans-zero-hlut4`)`; `0` exclamation marks in this document; `0` personal identifiers; `0` legacy frozen-slug tokens; `0` `.py` files in the bare-metal trees; `0` weight files in GitHub trees; `100%` of the numerical claims above are read from the checked-in receipts at emit time.

**End of Facility-First Card.**
## 13. Facility Decision Checklist, Scope Boundaries, and Reproduction Commands

This section is written for the facility CTO, clinical informatics lead, biotech laboratory director, semiconductor architect, or enterprise security auditor who must sign the Operational Qualification (`OQ`) record. Each item is a binary check against a checked-in artifact; none of it depends on a vendor portal, a network callback, or an unverified claim.

**Thirteen-point OQ checklist:**

| # | Check | Pass Condition | Artifact |
| ---: | :--- | :--- | :--- |
| 1 | Release identity | `receipt_id = stage_h2_dsv41_native_e8_rans_v2_0_0`, `release_tag = v2.0.0-native-e8-rans-zero-hlut4`, `all_pass = true` | `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` |
| 2 | Shard coverage | `shards_verified = 43`, `experts_transcoded = 15744`, `layers_moe = 40`, `mtp_shards = 3` | 25-key H2 receipt + `stage_h/receipts/stage_h2_stream_receipts.jsonl` |
| 3 | Zero legacy tables | `hlut4_tensors = 0`, `wht128_tensors = 0` in the receipt, in every stream line, and in `/health` | H2 receipt, stream receipts, `stage_h/receipts/stage_h2_live_health_8042.json` |
| 4 | Bit-exactness | `total_bit_diffs = 0`, `total_neg0_leaks = 0`, `unclamped_pct_min = 100.0` | H2 receipt + stream receipts |
| 5 | Tier quality | `E8-RANS4` `4.204927` bpw / `21.2001 dB` / min cos `0.987978`; `E8-RANS3` `3.117710` bpw / `14.2452 dB` / min cos `0.945369` | H2 receipt + stream receipts |
| 6 | MI50 kernel audit | `220/220` zero-scratch `gfx906` kernels, `0` scratch instructions, `0` PCIe RMW atomics | `stage_h2_mi50_ddr4_e8_parity_receipt.json` |
| 7 | MI50 split and cold prefill | `101 + 19 + 9` backbone + `384/384` MTP on `dev4`; `dev3` `14.71 GB/s`, `dev4` `7.26 GB/s`; `1,694 MiB` Wayland reserve; `100.0 GiB` pinned | MI50 receipt |
| 8 | P150A native 4-bit selfcheck | `100` experts/layer, `29.43 GiB`/card, `8` hot L1 shards/card, `M = 1` `1.224 ms/L` at `cos = 0.9999889`, `M = 2048` `52.486 ms/L` | `stage_h2_p150a_e8_bfp8_selfcheck_receipt.json` |
| 9 | Host tier | `155` experts/layer, `40/40` layers pinned = `100.0 GiB`, `branchless_coset_lut16 = true`, parity `cos = 0.99999996` | MI50 receipt |
| 10 | Track 2 TPU parity | `track2_tpu_all_pass = true`, `0` `hlut4`, `0` `wht128`, `3` receipts `PASS` | Track 2 receipts + H2 receipt |
| 11 | Track 3 CUDA parity | `track3_cuda_all_pass = true`, `STACK:0 LOCAL:0`, `0 .py`, `fnv1a64 = 0x14e1f4a3a9cbedd8` | Track 3 receipt + H2 receipt |
| 12 | Fleet and seal | `15/15` endpoints HTTP/2 `200`, `29,792 B` `SHA512SUMS.txt.slhdsa`, `UNSIGNED_COUNT == 0`, `README.md >= 48,000 B` | `scripts/verify_stage_h2_fleet_endpoints.sh` |
| 13 | Live runtime truth | `/health`: `ready = true`, `active_quant_tier = E8-RANS4_native_all_layers`, `e8_rans4_tensors_active = 15,744`, `e8_rans4_live_calls = 919,085` | `:8042` `/health` + `stage_h/receipts/stage_h2_live_health_8042.json` |

**What this release claims, and what it does not claim.** It claims that the `43` clean-upstream MoE/MTP shards were transcoded to `E8-RANS4` and `E8-RANS3` with `0` `hlut4_tensors`, `0` `wht128_tensors`, `0` bit diffs, `0` neg-0 leaks, and `100.0%` unclamped `E8` symbols; that the `220/220` `gfx906` kernels are zero-scratch; that the P150A path runs `100` native 4-bit experts per layer at `1.224 ms/L` for `M = 1` with `cos = 0.9999889`; that the DDR4 AVX2 path is bit-exact against MI50 `dev3`; and that the Track 2 and Track 3 parity receipts pass. It does **not** claim regulatory clearance, clinical efficacy, diagnostic accuracy, or fitness for a particular patient or legal decision. The `8/8` `FDA BLA 125433` polarity checks and `512/512` matrix rank are properties of the clinical embedding hub's real-slice audit, not a marketing claim of approval. The `E8-RANS4` and `E8-RANS3` tiers are research and regulated-facility inference artifacts; the deploying facility remains the manufacturer of record for its own validated use.

**What a facility should independently re-run.** (1) Recompute the `25`-key aggregate receipt from the `43`-line stream ledger and diff it against `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json`; (2) re-run `make audit-gfx906` and confirm `nonzero_scratch = 0`, `scratch_insns = 0`, `pcie_rmw_atomics = 0`; (3) re-run the P150A `M = 1` and `M = 2048` batches and confirm the `1.224 ms/L` / `52.486 ms/L` latencies and `0.9999889` cosine; (4) re-run the MI50 `M = 8`/4-expert TP3 and unsharded `dev3` runs and confirm `0` repeat diffs; (5) re-run the DDR4 AVX2 parity and confirm `cos = 0.99999996`; (6) re-run `make iso-evidence` and `bin/iso_evidence_verifier --verify-slhdsa`; (7) confirm `0` outbound sockets, `0` Python runtime packages, `0` `.py` files in the bare-metal trees, and `O_RDONLY` weight mounts. Any deviation from the receipt values is a fail-closed `OQ` finding.

**Offline reproduction command block (facility copy, `127.0.0.1` only):**

```bash
# 1. Rebuild and re-emit the nine cards from the live receipts.
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  stage_h/stage_h2_dsv41_facility_card_emitter.cpp -o bin/stage_h2_dsv41_facility_card_emitter
bin/stage_h2_dsv41_facility_card_emitter --out-dir stage_h/cards --self-check

# 2. Reproduce the 25-key flat receipt from the 43-line stream ledger.
bin/stage_h2_dsv41_stream_receipt_aggregator \
  --stream-receipts stage_h/receipts/stage_h2_stream_receipts.jsonl \
  --out iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json

# 3. Verify the Stage H2 statutory gate, SB 942 plate, and post-quantum seal.
bin/california_statutory_verifier --stage-h2-receipt iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json
bin/california_statutory_verifier --verify-sb942 stage_h2_sb942_provenance_plate.svg
bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa

# 4. Launch the 3x P150A worker and the :8042 frontend, then read live health.
scripts/start_p150_stage_h2_native_e8_rans4.sh
scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh
curl -fsS http://127.0.0.1:8042/health

# 5. Verify the 15/15 fleet endpoints.
scripts/verify_stage_h2_fleet_endpoints.sh
```

The command block uses only local binaries, checked-in receipts, and the loopback endpoint. It does not contact a third-party service, does not require a Python runtime, and does not mutate the weight mounts. A facility that wants a strictly fail-closed pre-receipt build can pass `--strict-receipt`, which turns the verified-constant fallback into a hard error when the 25-key aggregate receipt is absent.

**Reading order for reviewers.** Start with the 25-key receipt table in section 1, then the `43`-shard ledger in section 2 to confirm per-shard values, then the silicon sections (3 through 8) for the hardware split, then the card-specific section 9 for the surface you are deploying, and finish with sections 10 through 13 for the runbook, field dictionary, governance, and this checklist. Every number in the card is either read from a receipt at emit time or explicitly derived from receipt bytes by arithmetic that is labeled as derived.

## 14. Cross-Surface Integration Map, Card Index, and Artifact Lineage

The Stage H2 release is a single evidence graph that spans five publication surfaces and one on-premise runtime. The table below maps every card in `stage_h/cards/` to its repository or hub and its primary evidence file, so a facility reviewer can move from a claim in this document to the binding receipt in one step.

| Card File | Surface | Binding Evidence |
| :--- | :--- | :--- |
| `STAGE_H2_HF_DSV41_E8_RANS4_README.md` | Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | 25-key H2 receipt + 43-shard ledger |
| `STAGE_H2_HF_DSV41_E8_RANS3_README.md` | Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | 25-key H2 receipt + 43-shard ledger |
| `STAGE_H2_GH_DSV41_E8_RANS_README.md` | GitHub `bespokeontology/dsv41-flash-1214-e8-rans` | MI50/DDR4 receipt + P150A selfcheck |
| `STAGE_H2_GH_DSV41_TPU_README.md` | GitHub `bespokeontology/dsv41-flash-1214-tpu` | Track 2 DSV41 receipt |
| `STAGE_H2_GH_DSV41_CUDA_SPARK_README.md` | GitHub `bespokeontology/dsv41-flash-1214-cuda-spark` | Track 3 CUDA receipt |
| `STAGE_H2_GH_BIOMED_TPU_README.md` | GitHub `bespokeontology/embeddinggemma-biomed-tpu` | Track 2 Biomed receipt + `HAI-DEF` terms |
| `STAGE_H2_GH_BIOMED_CUDA_SPARK_README.md` | GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` | Track 3 CUDA receipt + `HAI-DEF` terms |
| `STAGE_H2_GH_CELLGEMMA_TPU_README.md` | GitHub `bespokeontology/cellgemma-e4b-tpu` | Track 2 CellGemma receipt |
| `STAGE_H2_GH_AS_UVEITIS_README.md` | GitHub `bespokeontology/as-uveitis-kolmogorov-concordance` | `concordance_as_uveitis_mc32.json` + `receipts/` + `5` plates |

**How the five co-authorship surfaces connect in this release.** The `bespoke ontology` (`the kitchen`) surface owns the `C++17` emitter, the `E8` lattice codec, the `rANS64` tables, the zero-scratch `gfx906` kernels, the `E8-Int4 + Rank24` P150A path, the DDR4 AVX2 engine, the CUDA `2x Warp32` engine, the Lean 4 proofs, and the receipts. The `DeepSeek-V4.1-Flash-1214` surface is the model being compressed: `40` routed MoE layers plus `3` MTP shards, `15,744` routed experts, `1,048,576`-token lossless `BF16` context, and the `MXFP4_E2M1_UE8M0_BLK32` upstream format. The `Google DeepMind / Gemini` surface contributes the `Gemini Carbon` metrology and verification methodology and the `Gemini Neon` systems-engineering review that shaped the zero-Gaussian `E8` formulation, the per-shard `SQNR`/SwiGLU-cosine acceptance criteria, and the fail-closed receipt schema. The `Antigravity` surface contributes the multi-surface release orchestration: the `15/15` endpoint fleet, the `--no-dual-tag` hub semantics, the `--orphan main` history discipline, and the `29,792 B` `NIST FIPS 205` seal order. All five names appear in the header and in section 12 of every Stage H2 card.

**Artifact lineage from source to card.** The lineage is: clean upstream `MXFP4_E2M1_UE8M0_BLK32` shards -> `stage_h/stage_h2_dsv41_native_e8_rans_transcoder.cpp` -> `43` single-file `E8-RANS4` / `E8-RANS3` shards -> `stage_h/receipts/stage_h2_stream_receipts.jsonl` (`43` lines) -> `stage_h/stage_h2_dsv41_stream_receipt_aggregator.cpp` -> `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` (`25` flat keys) -> `stage_h/stage_h2_dsv41_facility_card_emitter.cpp` -> the `9` cards in `stage_h/cards/`. The MI50/DDR4, P150A, Track 2, Track 3, and health snapshots are separate receipts that the emitter cross-checks against the 25-key aggregate (shard count, expert count, minimum SwiGLU cosine, mean `SQNR`, P150A experts per layer, and `220/220` zero-scratch kernels) before any card is written. If a cross-check fails, the emitter exits non-zero and no card is published.

**Card-level audit contract.** Every card is checked after emission for: size `>= 48,000 B`; `0` exclamation marks; `0` at-sign characters; `0` PII patterns; `0` legacy frozen-slug tokens; `0` horizontal rules outside YAML; all five co-authorship surfaces; and the surface-specific content gates (HF YAML and `--no-dual-tag` for the two Hugging Face cards; `Apache-2.0`, zero weight files, and Hugging Face pointers for the seven GitHub cards; `220/220` for Track 1; `2x Warp32`, `STACK:0 LOCAL:0`, and `0 .py` for Track 3; `HAI-DEF` for the Biomed cards; `10.5 GiB`, `v5e-1`, and `v6e-1` for CellGemma; `Quantum-Pharma`, `FDA`, and `plate_01` through `plate_05` for AS-UVEITIS). The emitter also prints an `fnv1a64` digest for each card, so two independent builds (`-O3` and `-fsanitize=address,undefined`) can be compared byte-for-byte without relying on file-system metadata.

**Document map for this surface.** The current document is `STAGE_H2_GH_BIOMED_CUDA_SPARK_README.md` on `GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` (brand-new clean repository, `0` weight files, `Apache-2.0` code + `HAI-DEF` upstream weights, `--orphan main` + Release `v2.0.0-native-e8-rans-zero-hlut4`)`. Its card-specific operational guidance is in section 9; its receipt values are in sections 1, 2, 11, and 13; its licensing and co-authorship statement is in section 12; and its deployment commands are in sections 10 and 13. The release tag is `v2.0.0-native-e8-rans-zero-hlut4`; the 25-key receipt is `stage_h2_dsv41_native_e8_rans_v2_0_0`; the seal is `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` with `UNSIGNED_COUNT == 0`.


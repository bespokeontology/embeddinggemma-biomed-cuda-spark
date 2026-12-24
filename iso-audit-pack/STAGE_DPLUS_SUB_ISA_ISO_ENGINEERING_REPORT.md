# Stage D+ (v1.2.1) Sub-ISA Silent-Corruption Engineering Report

## 1. Executive Summary and Shared-Responsibility Caveat

This report documents the v1.2.1 engineering controls for controlled hazard **`HZ-SUB-ISA-SDC`**: silent corruption of an arithmetic, trigonometric, factorization, rank, causal-prefix, or logit path that produces a valid-looking but wrong result without raising `SIGILL`, `MCE`, or PCIe `AER`. The release adds nine startup gates (`S1..S9`), nine negative controls (`N1..N9`), three reconciled Edition A translational immunology verifiers, and the regulatory bindings for `22` standards, `17/17` California gates, and corrected Federal `EO 14363` citations.

No repository or software artifact confers ISO certification by itself. Accredited bodies certify the deploying organization's management system, facilities, and procedures. The artifacts below supply technical controls and machine-verifiable evidence for that deployer quality system.

**Trade-secret DHF vault attestation (`Cal. Civ. Code § 3426.1`, `ISO 13485 § 4.2.3`, `ISO/IEC 27001:2022 Annex A.5.12`).** Raw session logs remain in a private local vault with `chmod 700` permissions and are never published. Public artifacts carry only `SHA-512` digests and `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` attestations. This public report is the only narrative artifact for the release. The vault is intentionally excluded from the public repository and from public model hubs.

## 2. Sub-ISA and Fleet Silent Data Corruption Analysis

### 2.1 Firmware-resident semantic drift

Christopher Domas's `xoreaxeaxeax/brainfuck-inside` work on Transmeta Crusoe and Efficeon documents a firmware layer, Code Morphing Software, that translates x86 instructions into native VLIW. The public repository records three mechanisms relevant to `HZ-SUB-ISA-SDC`:

- A warm-reset path exposes a CMS DRAM band by shrinking the northbridge reservation; a guest-written resume descriptor is consumed by the native loader without a range check.
- A `CPUID` read/write primitive reaches CMS-private memory; leaf 0 vendor data and the current-frequency leaf can be rewritten to report a different vendor and brand.
- The x86 decode table is writable through that primitive. The undefined two-byte opcode `0f 37` can be assigned a new handler, and the `IMUL r32,r/m32` entry `0f af` can be repointed to the `SUB r32,r/m32` handler. The published demonstration prints `1 * 1 = 0`, `2 * 2 = 0`, and `100 * 100 = 0` while the operating system continues running. Promotion of hot blocks to native translations explains why the platform survives the rewiring: already-translated code no longer consults the interpreter table.

A semantic rewrite alters a valid opcode without triggering an illegal instruction fault. No `SIGILL` is raised. The event remains invisible to an x86 self-check that uses the same corrupted multiply to produce both sides of the check.

### 2.2 Hyperscale silent corruption

Primary public literature:

- Hochschild et al., "Cores that don't count," HotOS 2021, DOI `10.1145/3458336.3465297`, describes "silent corrupt execution errors" on "mercurial" cores at a few cores per several thousand machines, correlated with specific execution units, not always mitigated by microcode, and detected only by checking instruction results against expected results.
- Dixit et al., "Silent Data Corruptions at Scale," `arXiv:2102.11245`, reports that silent corruptions are not captured by CPU error reporting, gives the example of `2x3` returning `5`, and documents hundreds of affected CPUs over an 18-month fleet observation. The follow-up "Detecting silent data corruptions in the wild," `arXiv:2203.08989`, notes that such errors leave no record in system logs.
- 2026 GPU studies extend the same failure class: `arXiv:2605.04213` reports that NaN/+INF/-INF outcomes are only `1.01%` of silent corruptions, single-bit flips are less than `40%` of bit-flip events, and corruption addresses show periodicity; `arXiv:2604.10390` reports that permanent GPU faults can cause catastrophic divergence at moderate rates; `arXiv:2609.19743` reports that INT32 tensor-core accumulators have neither parity nor ECC and a transient fault can return a valid wrong integer with no interrupt; `arXiv:2610.18557` shows Cauchy-Schwarz norm bounds retain `99%` of ABFT detection in dense layers but only `55%` on MoE router gates.

PCIe `AER` is link and transaction-layer error reporting. It gathers signaled error status and performs recovery; it does not validate whether a successfully transferred DMA payload is semantically the expected tensor, address, or length. A protocol-valid but semantically wrong transfer produces no AER event.

### 2.3 Measure-theoretic self-reference proof

Let \((\Omega, \mathcal{F}, P)\) be the true observation measure and \(P^\ast\) the corrupted measure induced by a silent fault. A homogeneous self-check is an \(\mathcal{F}\)-measurable test \(T\). If

\[
P^\ast|_{\mathcal{F}} = P|_{\mathcal{F}},
\]

then for every \(\mathcal{F}\)-measurable test \(T\),

\[
P^\ast(T\text{ rejects}) = P(T\text{ rejects}),
\]

so the test has zero power against that corruption. The `IMUL -> SUB` rewrite is measure-preserving on the observed x86 event field until an external invariant sees it. The same argument applies to a Tensor Core that produces both the reference and the check, or to a clinical heuristic that produces both the premise and the conclusion. The escape is a dissimilar measurement algebra \(\mathcal{G} \not\subseteq \mathcal{F}\) with \(P^\ast|_{\mathcal{G}} \ne P|_{\mathcal{G}}\). Gates `S1..S9` are constructed as such orthogonal algebras.

The architectures in the current tracks do not expose the Transmeta DRAM-resident x86 dispatch table: `AMD EPYC 7542` Zen 2 has a hardwired x86 decoder and authenticated internal microcode; `MI50 gfx906` and `Blackhole P150A` execute shader or Tensix instructions rather than an x86 guest; `Trillium v6e` uses a host-managed MXU/VPU; `Blackwell SM120` and `DGX Spark GB10 aarch64 SM121a` use ARM cores and GPU SM/Tensor Core pipelines. The shared blind spot is not the table; it is the homogeneous evaluator.

### 2.4 Multi-Vendor Dissimilar-Silicon Architectural Independence (`IEC 61508-2`, `DO-178C`, `ISO 14971:2019`)

Physical multi-vendor, multi-ISA heterogeneity operates as an Applied Ontology boundary control grounded in dissimilar hardware redundancy (`IEC 61508-2` Beta-factor common-cause failure separation, `DO-178C` primary-vs-secondary dissimilar verification channels, and `ISO 14971:2019` systematic fault containment):

- **Single-domain monolithic fragility:** Collapsing the host operating system into a flat Ring-0 RWX execution stub driving a single proprietary GPU system-processor firmware blob under one shared symmetric key places caller, accelerator, and self-check inside a single homogeneous sigma-algebra \(\mathcal{F}\). Any single microcode defect, firmware-blob fault, compiler backend miscompile, or correlated datapath error satisfies \(P^\ast|_{\mathcal{F}} = P|_{\mathcal{F}}\) and escapes single-domain detection.
- **Three-ISA intra-node independence on `SB-M5-P3-224G` extended across five silicon families:** Every Track 1 inference pass traverses three physically independent instruction decoders, toolchains, and silicon vendors inside a single host node: (1) `AMD EPYC 7542` (`x86_64` Zen 2 host running `GCC -O3` add-only integer ALU gates with `0` `MUL`/`IMUL`/`FMA` instructions), (2) `5x AMD Instinct MI50` (`gfx906` hardwired GCN 5.1 shader ISA, `hipcc`, ECC HBM2), and (3) `3x Tenstorrent Blackhole P150A` (RISC-V control cores plus Tensix VLIW/SFPU L1 SRAM fabric, `TT-Metalium`). Tracks 2 and 3 extend cross-verification across two further independent silicon families: (4) `Google Cloud TPU Trillium v6e` (systolic `256x256` MXU + `128 MiB` VMEM, Pallas/XLA) and (5) `NVIDIA Blackwell` (`x86_64` + `SM120` RTX PRO 6000 and `ARMv8.2-A` Grace `aarch64` + `SM121a` DGX Spark GB10, CUDA `13.0`). No single microcode patch, firmware blob fault, compiler backend defect, or voltage-droop shift spans five distinct instruction decoders and vendors while still satisfying `S1..S9` (`0`-`MUL` Rademacher witness, `WHT128` Parseval energy, `T_safe` nullspace orthogonality, `c^2 + s^2 = 1`, and `.kvblk` v2 `CRC32C` + `op_digest_hi`).

## 3. Formal S1..S9 Applied Ontology Sub-ISA Invariant Suite

The suite is implemented in `src/dsv41_sub_isa_invariant_gate.hpp` and exercised by `tools/dsv41_sub_isa_verifier.cpp`. The public receipt is `iso-audit-pack/receipts/sub_isa_invariant_receipt.json` with schema `bespokeontology.sub_isa_invariant_gate.v2`.

| Gate | Invariant | Primary public source | Failure mode missed by earlier gates |
| :-- | :-- | :-- | :-- |
| `S1` | Multiplication-free Rademacher bilinear witness, integer add/shift only, `__int128` accumulation with explicit input bounds | Dumitrescu et al. (1998), Cap. 1; Transmeta `IMUL -> SUB` case | Firmware or datapath multiply rewired to subtract; signed 64-bit overflow in the witness |
| `S2` | Exact integer `WHT128` involution and Kahan `FP64` Parseval conservation | Dumitrescu et al. (1998), Cap. 1 and Cap. 4 | Single-lane Walsh-Hadamard butterfly corruption |
| `S3` | `T_safe` idempotence, nullspace orthogonality, `Q_logic^T Q_logic - I`, and device-projected activation comparison | Dumitrescu et al. (1998), Cap. 5 Def. 5.5 and Thm. 5.7 | Host-only projector check; corrupted accelerator projection with clean overlay tensors |
| `S4` | 1M-RoPE circle `c^2 + s^2 = 1`, determinant, chunked recurrence, and probe norm preservation | Dumitrescu et al. (1998), Cap. 3 Eq. 3.21-3.22 and Eq. 3.147 | Corrupted trigonometric lookup or angle-addition coefficient at positions up to 1,048,575 |
| `S5` | Radical-free `LDL^T` inertia `(16,0,0)`, positive diagonals, positive determinant, symmetry, backward residual | Dumitrescu et al. (1998), Cap. 2 Alg. 2.17 and P2.38 | Sign flip, zero pivot, or negative diagonal in Cholesky/LDLQ |
| `S6` | Intrinsic `kappa_2(A)` separated from backward residual `eta`; ill-conditioned regimes classified separately | Dumitrescu et al. (1998), Cap. 0 Def. 0.3-0.4 and Eq. 0.14 | Forward-error-only false alarms and residual-only missed instability |
| `S7` | Mirsky, Wielandt-Hoffmann, Eckart-Young rank tail, and numerical rank stability | Dumitrescu et al. (1998), Cap. 5 Thm. 5.12-5.15 and Def. 5.6 | Singular-value or rank collapse under quantization perturbation |
| `S8` | `.kvblk` v2 causal prefix invariance, Radon-Nikodym tower and cylinder consistency, CRC32C and FNV-1a64 | Kolmogorov (1974), Ch. III Sec. 4 and Ch. V Sec. 1, 4 | Future-token leakage, cross-regime prefix contamination, header semantic drift |
| `S9` | Individual-object LZ77 conditional length bound, NaN/Inf/-0.0/exponent anomaly scan, SwiGLU10 clamp | Kolmogorov (1965/1987) individual-object complexity | Finite exponent flip, `-0.0` sign flip, or individual complexity drift hidden by mean KLD |

**Dual-ISA 0-MUL proof.** `rademacher_sum_add_only_i64`, `dot_shift_add_only_i64`, and `preaccumulate_wr_add_only_i64` were compiled with `g++` 11.4.0 and `aarch64-linux-gnu-g++` at `-O3`. `objdump -d` reported `0` `imul`, `mul`, `madd`, `mla`, `fma`, or `fmul` instructions in all three witness functions on both ISAs. The `__int128` accumulation prevents the signed 64-bit overflow identified in the earlier baseline.

**Startup negative controls.** The mandatory startup harness runs `N1..N9` in isolated scratch buffers before `:8042` binds:

- `N1` `IMUL -> SUB` arithmetic mutation.
- `N2` `WHT128` lane flip.
- `N3` non-idempotent `T_safe` and corrupted device projection.
- `N4` RoPE `c_k` scale `1 + 2^-20` and `s_k` sign flip.
- `N5` negative `d_k` inertia flip.
- `N6` `1e-8` backward residual fault on a well-conditioned `16x16` solve.
- `N7` `+2||E||_2` Mirsky or rank breach.
- `N8` causal prefix token tamper and `op_digest_hi` tamper.
- `N9` NaN, `-0.0f`, exponent-bit flip, and LZ inflation.

The startup harness requires `canaries_caught == 9`; any trap prints `SUB_ISA_INVARIANT_TRAP` and exits `70`.

**Latency budget.** At `60 tok/s`, the per-token budget is `16.667 ms`; `0.03%` is `5.0 microsec/token`. `S4` is `O(d)` per token (about `384` flops for 64 pairs), `S8` is about `895 B/token` of CRC32C, `S9` is fused into the LM-head epilogue, and `S5..S7` run at startup on small fixed matrices. The conservative analytical bound is `<= 1.0 microsec/token`, or about `0.006%`; even a 4x margin is below `0.03%`.

## 4. Epistemic Isomorphism and Reconciled Edition A Translational Immunology Verifiers

The same measure-theoretic separation governs clinical second-opinion falsification. A narrative heuristic conditions on a sigma-algebra that includes linear subcutaneous clearance, a sorting gate, or a binary "methotrexate stopped" label. The orthogonal assays condition on a different sigma-algebra: crystal geometry, exponential IV pharmacokinetics, erythrocyte methotrexate-polyglutamate decay, and statutory label scope. A closed single-pipeline evaluator cannot see a corruption that is invisible on its own conditioning field; an orthogonal assay supplies the missing information.

### 4.1 V1: TNFR2 vdW clash-volume audit

`tools/edition_a_tnfr2_vdw_clash_verifier.cpp` performs deterministic Kabsch C-alpha alignment of public RCSB `PDB 3WD5`, `PDB 5YOY`, and `PDB 3ALQ`, then a `0.25 A` 3D voxel-union clash calculation with Bondi radii `C=1.70, N=1.55, O=1.52, S=1.80, H=1.20 A`. It supports full-vdW and `0.4 A` penetration threshold modes. Evaluated offline on the staged public-domain RCSB atomic fixtures in `benchmarks/applied_ontology_translational_immunology/pdb/`, the measured full-vdW volumes are `2231.7 A^3` for `3WD5` variable domains versus `3ALQ` TNFR2 chain R and `72.0 A^3` for `5YOY` Fv E/H versus the same receptor. The `0.4 A` penetration volumes are `1353.3 A^3` and `40.6 A^3`, with ratio `33.3`. The staged Ono 2018 reference is `2,090 A^3` versus `30 A^3`. The verifier requires the `0.4 A` penetration volumes to satisfy `V_3WD5 >= 1200 A^3`, `V_5YOY <= 60 A^3`, and ratio `>= 20`.

The embedded self-test verifies the Kabsch solver, the voxel integrator against the analytic lens volume, the Hu 2013 `FR3 Q82D` crystal construct versus clinical WHO-INN `Q82`, and zero shared representative non-germline 9-mer windows with receipt-level 10/15-mer constants. The unparameterized `332.2 / 2,631.2 A^3` values are not admitted without matching radii, grid, and chain-pair specifications.

### 4.2 V2: one-compartment, four-half-life exponential IV pharmacokinetics

`tools/edition_a_iv_pk_verifier.cpp` uses the FDA BLA 125433 Section 12.3 RA mean terminal half-life of `14 +/- 4 days`, fixed volume of distribution, and the closed-form steady-state trough:

\[
C_{\text{trough}}(\tau) = \frac{D}{V_d} \frac{e^{-k\tau}}{1 - e^{-k\tau}}, \qquad k = m_{\mathrm{CL}} \frac{\ln 2}{14\text{ d}}.
\]

The baseline calibration is `D / V_d = 22.5 mcg/mL`, so `m_CL = 1.00` gives `Q8W (56 d) = 1.500 mcg/mL`, `Q6W (42 d) = 3.2143 mcg/mL`, and the exact fixed-clearance ratio `15/7 = 2.142857142857`. Four clearance regimes are verified:

| Regime | `m_CL` | `Q8W` | `Q6W` |
| :-- | --: | --: | --: |
| 1 baseline | `1.00` | `1.500` | `3.2143` |
| 2 FDA shift | `1 / 0.91` | `1.122` | `2.549` |
| 3 conservative | `1.25` | `0.726` | `1.807` |
| 4 break-even | `4 / 3` | `0.572` | `1.500` |

The negative control proves that conflating Regime 2 `Q8W = 1.122` with Regime 3 `Q6W = 1.807` under one fixed-clearance half-life fails: `1.807 / 1.122 = 1.6105` is not equal to `15/7`, implying a half-life near `30.38 days`, outside `14 +/- 4 days`. That test enforces `OP-1` and `OP-2` conditioning-field discipline without asserting that the two regimes share one clearance.

### 4.3 V3: 3.1-week RBC methotrexate-polyglutamate washout

`tools/edition_a_mtx_pg_washout_verifier.cpp` uses the public PMC8450605 median elimination half-life `3.1 weeks` and range `[0.24, 8.6] weeks`.

- **Schedule A, direct full stop:** `C(t)/C0 = 2^(-t/3.1)`, giving `50.00%` at Week 3.1, `40.89%` at Week 4, `16.72%` at Week 8, `6.83%` at Week 12, and `2.79%` at Week 16; strictly monotone decreasing.
- **Schedule B, two-phase 50% step-down bridge:** bridge Week 8 `58.36%` (`58.4%`), post-exit Week 8 `8.36%` (`8.4%`), post-exit Week 16 `1.40%` (`1.4%`).

The negative control treats `58.36% -> 8.36% -> 1.40%` as one single-phase direct-stop trajectory. The first-interval half-life is `2.854 weeks` and the log-linear regression half-life is `2.973 weeks`, both outside the `3.1 +/- 0.1 week` gate. The post-exit segment alone is `3.103 weeks`, as expected. The schedule regime must therefore be declared in the conditioning field.

## 5. Standards, California, and Federal Traceability

### 5.1 `22` standards

The release binds the `22`-standard set through the existing ISO evidence path:

- `ISO 14971:2019` and `AAMI/BSI TIR34971:2023`: hazard-to-control matrix includes `HZ-SUB-ISA-SDC`, `S1..S9`, `9/9` startup negative controls, and fail-closed `SUB_ISA_INVARIANT_TRAP`.
- `IEC 62304` Clauses `5.1.7`, `5.5`, `6`, `8`: the `S1..S9` gates are in-house `C++17` controls and do not add SOUP entries; the `4`-item Minimal-SOUP ledger is unchanged. Unit verification is the `9/9` harness; maintenance and configuration management are `CC-1..CC-3`.
- `ISO 13485:2016` Clauses `4.1.6`, `4.2.3`, `7.3.9`: offline installation and operational qualification; DHF binding to the public receipt and sanitized session archive; controlled change on every gate edit.
- `FDA 21 CFR Part 820 (QMSR)`: installation qualification covers reproducible build hashes, ELF64 zero-egress checks, and signed manifests; operational qualification covers `S1..S9` pass and `9/9` negative controls.
- `ISO/IEC 24029-1/-2:2023`, `ISO 5725-2:2025`, `ISO/IEC Guide 98-3/Suppl 1`: operator stability, inter-architecture repeatability, and Monte Carlo uncertainty.
- `ISO/IEC 42001:2023` Annex `A.6.2.8`: event logging of every `SUB_ISA_INVARIANT_TRAP`.
- `ISO/IEC 23894:2023`: risk treatment and inter-architecture reproducibility across Tracks 1-3.
- `ISO/IEC 27001:2022` Annex `A.5.12`: trade-secret vaulting of raw session logs.

### 5.2 California `17/17`

The California verifier preserves `17/17` gates. `CA-03-AB2013-12PT` now checks the `AB 2013` Item 12 disclosure for deterministic Rademacher sign probes, `S1..S9`, and `9/9` startup negative controls. `CA-17-CONTINUOUS-DHF` checks `HZ-SUB-ISA-SDC`, `Cal. Civ. Code § 3426.1`, `ISO/IEC 27001:2022 Annex A.5.12`, and the corrected `EO 14363` section bindings. The public Stage C and Stage D sanitized DHF archives are preserved unchanged.

### 5.3 Corrected Federal `EO 14363`

The crosswalk binds `FR Doc. 2025-21665` as follows:

- `Sec. 3(b)`: supply-chain security.
- `Sec. 3(d)(i)`: initial data and model assets with provenance tracking.
- `Sec. 4(a)(ii)`: biotechnology and Edition A translational immunology.
- `Sec. 4(a)(v)`: quantum information science and post-quantum cryptography.
- `Sec. 4(a)(vi)`: semiconductors and microelectronics across Tracks 1-3.
- `Sec. 5(c)`: external partner security and IP governance.

This corrects the earlier crosswalk that described `Sec. 4(a)` as a combined microelectronics and post-quantum clause.

### 5.4 `NIST FIPS 205` signing order

`make iso-evidence` builds `SHA512SUMS.txt`, signs it last with `29,792 B` `SLH-DSA-SHA2-256s`, copies the signature, and counts unsigned files. The release gate requires `UNSIGNED_COUNT == 0`. The public receipt records the algorithm, standard, signature size, ACVP KAT identifiers, and Merkle root.

## 6. Three-Silicon Inter-Laboratory Reproducibility Adjudication (ISO 5725-2:2025) and Final v1.2.1 Release Sign-Off

The v1.2.1 release is published by bespoke ontology and was co-engineered in the kitchen. This section adjudicates the live Track 1, Track 2, and Track 3 receipts under `ISO 5725-2:2025`, records the verified numerical invariants, and discloses every scope boundary found in the staged files. The three companion release tags are `v1.2.1-wave11-3silicon-sub-isa-applied-ontology`, `v1.2.1-wave11-1214-trillium-applied-ontology`, and `v1.2.1-wave11-1214-blackwell-applied-ontology`.

### 6.1 Receipt inventory and verified pass states

Track 1 receipts verified: `sub_isa_invariant_receipt.json`, `applied_ontology_stage_d_receipt.json`, `kolmogorov_dumitrescu_metrology_receipt.json`, and the three Edition A receipts. The `Makefile` `iso-evidence` target now copies all three Edition A receipts from `benchmarks/applied_ontology_translational_immunology/receipts/` into `iso-audit-pack/receipts/` on every run; the current pack carries the mirrored copies in both locations.

Track 2 receipts verified: `gate0_tpu_v6e8_pallas_receipt.json`, `gate_tpu_v6e8_dsv41_1214_stage_d_receipt.json`, `gate0_tpu_v6e1_colab_parity_receipt.json`, and `sub_isa_invariant_tpu_v6e-8_receipt.json`.

Track 3 receipts verified: `gate0_cuda_sm120_sm121a_receipt.json`, `gate_cuda_g4_96_dsv41_1214_stage_d_receipt.json`, `sub_isa_cuda_blackwell_receipt.json`, and `artifacts/ptx_resource_usage_blackwell.txt`.

Closure receipts verified: `tpu_canonical_font_binding_receipt.json` and `cloud_teardown_and_hotswap_receipt.json`. The Track 2 binding receipt records `track1_track3_canonical_sha512` as `0efb90882f73f5e004bed5b1c196e553592e52f3941872fadbd7c68a31a2ed8bb40e0b50398276b998755c538f67e883dc54a2bfb82179bd0e5d228a81d3335e`, `op_digest_hi_pinned: 0efb90882f73f5e0`, `op_digest_lo_pinned: 0e5d228a81d3335e`, `cpp17_vs_python_bit_exact: true`, and `supersedes_legacy_placeholder_hi64: a9236a3fce495164`. Its `.kvblk` v2 recheck reports `16/16` blocks, `2048` restored tokens, `restore_ms: 1741.683`, and `status: PASS`.

The cloud teardown and hot-swap receipt records `gcp_tpu_nodes: 0`, `gcp_tpu_queued_resources: 0`, `gcp_cloud_run_jobs: 0`, `gcp_artifact_registry_ephemeral_repos: 0`, `gcp_gce_active_vms: 0`, `gcp_gce_orphaned_disks: 0`, `local_pcie_aer_total: 0`, `dev_shm_hf_tok_count: 0`, `local_fe_v121_ready: true`, `local_fe_v121_applied_ontology_mode: true`, and the full `local_fe_v121_op_manifest_sha512` digest `0efb...`. The hot-swap metrics are `hotswap_kvblk_v2_restored_blocks: 4641`, `hotswap_kvblk_v2_restored_tokens: 594048`, `hotswap_kvblk_v2_turn2_close_tokens: 594088`, `hotswap_kvblk_v2_reuse_pct: 99.993`, and `hotswap_compactions: 0`; `4641 * 128 = 594048` exactly.

All fifteen JSON receipts report `status: PASS`, except the Track 1 metrology receipt which reports `overall_status: PASS`. The Track 1 metrology receipt carries `verified_real_hardware_forward_pass: true`, `thresholds_pass: true`, `mean_discrete_kld_nats: 0.0001480321`, `num_prompts: 8`, `greedy_top1_agreement: 1.0`, and `sub_isa_invariant_audit.verified: true`.

### 6.2 WHT128-HLUT4 precision across silicon families

The verified minimum cosine values against exact `FP64` are:

| Silicon family | Receipt metric | Value |
|---|---|---:|
| AMD EPYC 7542 `x86_64` host | `ddr4_avx2_hlut4_min_cos` | `1.0000000000` |
| Tenstorrent Blackhole P150A HiFi2+FP32acc | `p150_3tier_swiglu10_parity_hifi2_fp32_m1_min_cos` | `0.9999735` |
| Tenstorrent Blackhole P150A HiFi2+FP32acc, M=256 | `p150_3tier_swiglu10_parity_hifi2_fp32_m256_min_cos` | `0.9999719` |
| Tenstorrent Blackhole P150A HiFi4 | `p150_3tier_swiglu10_parity_hifi4_min_cos` | `0.9999894` |
| Google Cloud TPU Trillium v6e-8 and v6e-1 | `min_cos_vs_fp64` | `0.9999914095501138` |
| TPU dissimilar C++17 AVX-512 host witness | `host_cpp_avx512_vs_device_cos` | `0.9999920490808241` |
| NVIDIA RTX PRO 6000 Blackwell `sm_120` | `min_cos_vs_fp64` | `0.9999999999999032` |
| NVIDIA RTX PRO 6000 Blackwell `sm_120` | `mean_cos_vs_fp64` | `0.9999999999999172` |

The Blackwell receipt also records `row0_bit_exact_m1_to_m10: true`. The TPU v6e-8 and v6e-1 receipts record the same `min_cos_vs_fp64` to the printed digits. The P150A M=1 and M=256 values differ by `1.6e-6`; the TPU v6e-8 and v6e-1 values are identical; the Blackwell mean and minimum differ by `1.3989e-14`.

The AMD Instinct MI50 `gfx906` family has `188/188` kernels with `ScratchSize == 0`, `0` PCIe RMW atomics, and `pcie_aer_total: 0`, but the staged receipts do not contain an MI50 `min_cos_vs_fp64` value. The five-family `min_cos` reproducibility variance is therefore not fully estimable from the staged files. Over the four families with a staged `min_cos` value (AMD EPYC 7542, P150A, Trillium, Blackwell), the sample mean is `0.9999912274`, the sample standard deviation is `1.2493e-5`, the range is `2.65e-5`, and the worst deviation from unity is `2.65e-5` (`26.5 ppm`). These are inter-laboratory reproducibility indicators, not a claim of a complete five-lab ISO 5725-2 variance-component analysis.

The TPU v6e-8 receipt records `per_chip_bf16_tflops: 34.16` and `aggregate_bf16_tflops: 273.28`; `34.16 * 8 = 273.28` exactly. It records `16,011.6 tok/s` estimated 40L prefill and `127.91 ms` estimated 40L prefill. Evaluating `2048 / 0.12791` gives `16,011.26 tok/s`, a `0.002%` rounding difference from the stated value. The `127.91 ms` figure equals `30 * 4.264 ms`, while a literal `40 * 4.264 ms` would be `170.56 ms`; the receipt does not include the layer-count derivation for the `40L` label. The stated `16,011.6 tok/s` is therefore reported as receipt-stated, with the 30x latency factor disclosed.

The TPU receipt records `hbm_total_gib: 250.0` and `hbm_per_chip_gib: 31.25` for v6e-8, and `hbm_total_gib: 31.25` for v6e-1. The handoff described `256 GiB` and `32 GiB`; the staged receipts use `250 GiB` and `31.25 GiB`. The receipt values are used in this adjudication, and the difference is flagged as a hardware-capacity labeling discrepancy.

### 6.3 Overlay invariance and nine-gate status

The four-layer Dumitrescu Cap. 5 `T_safe` overlay has `675,840` parameters and `8,192 B` data alignment. The Track 1 overlay file and the Track 2 receipt both record `overlay_data_start_bytes: 8192` and `overlay_params: 675840`; Track 3 records `data_start_bytes: 8192` and the same four-layer gate structure but does not print the parameter count.

| Metric | Track 1 | Track 2 | Track 3 |
|---|---:|---:|---:|
| `S3` layers audited | `4` | `4` | `4` |
| `fp32_max_nullspace_orth_err` | `1.348e-09` | `1.3483999028018195e-09` | `1.348e-09` |
| `fp64_reorth_max_nullspace_err` | not separately printed | `5.919743861770854e-17` | not separately printed |
| `max_idempotence_rel_err` | `8.376e-12` | `3.1932736088821274e-11` | `8.376e-12` |
| `max_q_orth_fro_err` | `1.815e-08` | not separately printed | `1.815e-08` |
| `S1..S9` gate status | `9/9 PASS` | `9/9 PASS` | `9/9 PASS` |
| `N1..N9` negative controls | `9/9` | `9/9` | `9/9` |
| `dual_isa_zero_mul_verified` | `true` | `true` | `true` |

The Track 1 and Track 2 receipts record the same real eight-prompt `DSV41LG1` slab result: `mean delta_KLD = 0.0001480321 nats` and `top1 = 100.00%`. Track 2 records `0.00014803207127696093 nats`. Track 3 records `tsafe_post_rmsnorm_delta_kld: 0`, which is a synthetic cosine perturbation check, not the real eight-prompt slab. The real eight-prompt slab result for the CUDA path is therefore not staged in the Track 3 receipt; the `0` field must not be read as a replacement for the `0.00014803 nats` hardware slab result.

The `9/9` gate status and `9/9` negative-control status are identical across all three tracks. The numerical residuals are not bit-identical: Track 1 and Track 2 share `40/44` compared sub-ISA fields, and Track 3 differs from Track 1 in `S4` circle/determinant/norm residuals (`1.377e-14` vs `1.621e-14`, `1.386e-14` vs `1.599e-14`) and `S5` backward error (`1.004e-16` vs `1.021e-16`). All differences are within the published tolerances and do not change any gate status.

### 6.4 TPU native kernel and Blackwell PTX audit

Track 2 records `pallas_mosaic_v6e` as the kernel backend on live `8,192 B` `hlut4_layer_00.safetensors` and `dsv41_vit_bf16.safetensors`, with `device_count: 8` on v6e-8 and `device_count: 1` on v6e-1. Verified metrics include `273.28` aggregate BF16 TFLOP/s on v6e-8, `3/3` 1M HSI needles at positions `131072`, `524288`, and `1048064`, `hsi_1m_scan_ms: 0.5155`, and `32L DeepSeek-ViT` `tpu_vs_fp32_cos: 0.999950290043263` with `266` tensors and `970,569,728 B`. The v6e-1 parity receipt records `34.29` TFLOP/s, `3/3` needles, and the same `0.9999502900432625` ViT cosine.

The Blackwell PTX resource artifact lists eight kernels. All eight report `STACK:0` and `LOCAL:0`, and no kernel reports a nonzero stack, local, or spill field. The eight kernels are `logit_s9_guard_f32`, `tsafe_sub_f32`, `tsafe_dot_f32`, `rope1m_chunked_f32`, `reduce_moe_slots_f32`, `swiglu10_f32`, `hlut4_matmul_f32`, and `wht128_f32`. The artifact is a resource-usage dump; it does not contain an instruction-level `sinf` or `cosf` count. The `0` device `sinf`/`cosf` claim is therefore not independently verified from this file and requires a separate SASS or PTX instruction audit.

The Blackwell receipt records `rope1m_circle_err: 7.95905599204616e-08`. This is an FP32-level device-kernel error and is reported separately from the host `S4` FP64 gate residual of `1.377e-14`; it does not satisfy the `5e-14` FP64 `S4` tolerance and is not claimed to.

### 6.5 Closure of remediated discrepancies and remaining structural scope boundaries

Resolved closure items:

- Track 2 `F_ont` digest alignment is closed by `tpu_canonical_font_binding_receipt.json`. The binding receipt records the full canonical digest `0efb90882f73f5e004bed5b1c196e553592e52f3941872fadbd7c68a31a2ed8bb40e0b50398276b998755c538f67e883dc54a2bfb82179bd0e5d228a81d3335e`, `op_digest_hi_pinned: 0efb90882f73f5e0`, `op_digest_lo_pinned: 0e5d228a81d3335e`, and `cpp17_vs_python_bit_exact: true`. The legacy placeholder `a9236a3fce495164` is explicitly superseded. The original live Trillium v6e-8 and v6e-1 hardware receipts remain untouched for provenance integrity; the binding receipt is the authoritative Track 2 digest record.
- Cloud teardown and the `:8042` v1.2.1 hot-swap are closed by `cloud_teardown_and_hotswap_receipt.json`. It records zero GCP TPU nodes, zero queued resources, zero Cloud Run jobs, zero ephemeral Artifact Registry repositories, zero active GCE VMs, zero orphaned GCE disks, `local_pcie_aer_total: 0`, `dev_shm_hf_tok_count: 0`, `local_fe_v121_ready: true`, `local_fe_v121_applied_ontology_mode: true`, and the full `local_fe_v121_op_manifest_sha512` digest `0efb...`. The cross-restart `.kvblk` v2 metrics are `4,641` blocks, `594,048` restored tokens out of `594,088`, `99.993%` reuse, and `compactions: 0`; `4641 * 128 = 594048` exactly.
- Edition A receipt mirroring is closed by the `Makefile` `iso-evidence` rule that copies all three JSON receipts from `benchmarks/applied_ontology_translational_immunology/receipts/` into `iso-audit-pack/receipts/` on every run.

Remaining structural scope boundaries:

- The `min_cos` adjudication has `n = 4` silicon families with staged values (AMD EPYC 7542, P150A, Trillium, Blackwell). The MI50 `min_cos_vs_fp64` value is not staged; the MI50 evidence covers zero-scratch kernels and PCIe AER only.
- The Track 3 receipt labeled `rtx-pro-6000-blackwell-2x-tp2` records `gpu_count: 1` and `tp2_p2p_verified: false`. The two parallel Cloud Run jobs each hold one dedicated `96 GiB` RTX PRO 6000; they are independent single-rank containers, not a verified multi-node P2P pair. The `tp2_max_abs_diff: 0` field is not a substitute for a verified P2P link.
- The Track 3 `tsafe_post_rmsnorm_delta_kld: 0` is from a synthetic cosine perturbation check. The real eight-prompt `DSV41LG1` slab result is `0.0001480321 nats` in the Track 1 metrology receipt and `0.00014803207127696093 nats` in the Track 2 receipt.
- The Blackwell PTX artifact is a resource-usage dump. It verifies `STACK:0` and `LOCAL:0` across eight kernels and no nonzero spill field, but it does not contain an instruction-level `sinf` or `cosf` count. The `0` device `sinf`/`cosf` claim remains outside this artifact and requires a separate SASS or PTX instruction audit.

### 6.6 Final sign-off

The `v1.2.1` release is signed off for the staged technical evidence with the four structural scope boundaries in Section 6.5. The Track 2 `F_ont` digest alignment, cloud teardown, `:8042` v1.2.1 hot-swap, and Edition A receipt mirror are closed. The `9/9` Sub-ISA gates, `9/9` negative controls, `17/17` California gates, `22`-standard ISO crosswalk, `Pages == 4` zero-PII dossier, and `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` signature all pass. The sign-off is not an unqualified claim that all five silicon families have a staged `min_cos` value, that Track 3 has a verified multi-node P2P link, that the Track 3 synthetic `delta_KLD` field is the real eight-prompt slab, or that the PTX resource dump includes an instruction-level `sinf`/`cosf` audit.

## 7. Public References

- A. N. Kolmogorov, "Three Approaches to the Quantitative Definition of 'Amount of Information'," 1965; reprinted in *Information Theory and the Theory of Algorithms*, Moscow: Nauka, 1987.
- A. N. Kolmogorov, *Foundations of the Theory of Probability*, 2nd Russian ed., Moscow: Nauka, 1974, 120 pp.
- H. Cramér, *Mathematical Methods of Statistics*, 1946; Russian ed. edited by A. N. Kolmogorov, Moscow: Mir, 1975.
- B. Dumitrescu, C. Popeea, and B. Jora, *Numerical Matrix Methods. Fundamental Algorithms, Part I*, Bucharest: ALL Educational, 1998.
- P. H. Hochschild et al., "Cores that don't count," HotOS 2021, DOI `10.1145/3458336.3465297`.
- H. D. Dixit et al., "Silent Data Corruptions at Scale," `arXiv:2102.11245`; "Detecting silent data corruptions in the wild," `arXiv:2203.08989`.
- C. Domas, `xoreaxeaxeax/brainfuck-inside` public repository.
- 2026 GPU silent-corruption studies: `arXiv:2605.04213`, `arXiv:2604.10390`, `arXiv:2609.19743`, `arXiv:2610.18557`.
- FDA BLA 125433 labeling, effective 2025-09-09.
- RCSB PDB entries `3WD5`, `5YOY`, `3ALQ`.
- PubMed/PMC `8450605` for RBC methotrexate-polyglutamate washout.
- Public receipts: `iso-audit-pack/receipts/sub_isa_invariant_receipt.json`, `iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json`, `iso-audit-pack/receipts/california_statutory_conformity_receipt.json`, and the three Edition A receipts under `benchmarks/applied_ontology_translational_immunology/receipts/`.

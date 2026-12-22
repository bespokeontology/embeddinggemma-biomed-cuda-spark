# Track 3 Audit Pack - NVIDIA Blackwell (RTX PRO 6000 SM120) and DGX Spark (GB10 aarch64 SM121a)

## Scope and Sync Boundary

This directory is the Track 3 contribution to the shared `iso-audit-pack/` tree. The release lead
syncs the full audit pack; Track 3 places only this `README_TRACK3.md` here. The Track 3 receipts
to be synced by the lead are:

- `receipts/eg_cuda_offline_verify_receipt.json` (CPU-only verification, 73/73 PASS)
- `receipts/eg_sc_parity_receipt.json` (18,080-gene serializer parity, 8/8 PASS)
- this document, plus the SHA-512 manifest and FIPS 205 SLH-DSA-SHA2-256s signature produced by
  the release lead over the synced pack

Track 3 is a kernel-substrate release for `google/embeddinggemma-biomed`: in-register WHT128 and
HLUT4 CUDA kernels, the safetensors geometry and POSIX_FADV_DONTNEED streaming runtime, the
guarded 127.0.0.1:8058 loopback frontend, the byte-exact 18,080-gene canonical serializer, dual-ISA
CRC32C, and a CPU-only verification suite. The full 24-layer text plus 16-layer vision transformer
forward pass is not implemented in this release. Requests that reach a forward path return a
structured HTTP 501 (`not_implemented`) rather than fabricated embeddings. The host build refuses
to serve without CUDA.

## Deliverables

| Path | Bytes | Purpose |
| :--- | ---: | :--- |
| `LICENSE` | 11,358 | Apache License, Version 2.0 |
| `NOTICE` | 4,158 | Engine license, upstream and companion-checkpoint attribution, HAI-DEF Section 3.1(c) modification notice |
| `CITATION.cff` | 3,432 | Citation metadata |
| `GEMINI.md` | 10,090 | Bare-metal engineering and change-control constitution, copied verbatim (SHA-256 `01124f17ac95a9baae95ad9aa35fc36580e139cf0b48e413efe450d25eeeb6f9`) |
| `HAI_DEF_TERMS.md` | 2,951 | HAI-DEF Section 3.1 and 3.2 pass-through notice |
| `.gitignore` | 312 | Source-only release hygiene |
| `Makefile` | 9,813 | Host C++17 build, optional CUDA build, `audit-ptx`, `repro-check`, `verify`, `clean` |
| `src/eg_platform_crc32.hpp` | 6,819 | Dual-ISA CRC32C: x86_64 `_mm_crc32_u64`, aarch64 `__crc32cd`, scalar fallback, self-test vector |
| `src/eg_http_guards.hpp` | 10,785 | Bounded bodies, strict framing, MRL/seq/empty checks, registry, self-pipe, -0.0 canonicalization, `allow_special=false` |
| `src/eg_cuda_backend.hpp` | 2,243 | Host-callable CUDA backend interface and `BackendNotImplemented` |
| `src/eg_cuda_spark_fe.cpp` | 45,878 | 127.0.0.1:8058 loopback daemon with the full guard contract and `--self-test-guards` |
| `src/eg_spark_runtime.hpp` | 9,807 | Runtime interface, geometry expectations, watchdog and memory accounting |
| `src/eg_spark_runtime.cpp` | 28,443 | Safetensors parser, geometry checks, streaming, 180-minute watchdog, memory accounting |
| `src/eg_sc_canonical_serializer.hpp` | 2,799 | 18,080-gene serializer interface |
| `src/eg_sc_canonical_serializer.cpp` | 9,288 | Byte-exact canonical serializer |
| `src/eg_sc_parity_test.cpp` | 6,950 | Golden, 16-row, top-N, sparse and Ensembl parity test |
| `src/eg_hlut4.hpp` | 12,112 | Canonical WHT128/HLUT4 reference (carried from the bare-metal engine) |
| `src/eg_image.hpp` | 13,025 | PNG/PPM and Gemma4V preprocessing reference |
| `src/eg_stats.hpp` | 14,139 | Kolmogorov-Smirnov/W1 and MRL slice/norm reference |
| `src/fips205_slh_dsa_sha2_256s.hpp` | 37,117 | NIST FIPS 205 SLH-DSA-SHA2-256s reference and ACVP KATs |
| `cuda/eg_wht128_kernels.cuh` | 4,023 | Kernel launch interface |
| `cuda/eg_wht128_kernels.cu` | 13,690 | 32-lane warp-shuffle WHT128, HLUT4 dequant and rotated-domain GEMV |
| `cuda/eg_wht128_kernels_stub.cpp` | 3,076 | Host fallback: kernel stubs and refusing backend |
| `cuda/eg_cuda_runtime.cuh` | 10,632 | CUDA error checks, device query, 8,192 B aligned buffers, UMA streaming |
| `cuda/eg_cuda_backend.cu` | 11,143 | CUDA backend: geometry check, on-device kernel self-tests, tensor stream probe |
| `tools/eg_cuda_offline_verify.cpp` | 34,989 | CPU-only verification suite |
| `tools/eg_hf_pull.cpp` | 18,708 | HTTP Range downloader, built into `bin_net/` |
| `scripts/start_spark_tp2.sh` | 4,156 | Launcher with 180-minute Spot watchdog and `--dry-run` |
| `scripts/teardown_spark.sh` | 2,575 | `/v1/shutdown` then SIGTERM drain, never SIGKILL |
| `fixtures/canonical_genes.tsv` | 405,351 | 18,080-symbol canonical gene table |
| `receipts/eg_cuda_offline_verify_receipt.json` | 1,049 | Offline verification receipt |
| `receipts/eg_sc_parity_receipt.json` | 742 | Serializer parity receipt |

No `.py` files, no compiled binaries, and no weight files are staged in the source tree.
`build/`, `bin/`, and `bin_net/` are created on demand and removed before release.

## Checkpoint Geometry Verified Against the Real Shard

The offline verifier was run with `--safetensors` pointing at the 565,121,600 B (`v1.0.1` Q8-FFN promoted) companion shard.
All geometry assertions passed.

| Property | Verified Value |
| :--- | :--- |
| File bytes | 565,121,600 |
| Header bytes / data start | 114,680 / 114,688 (14 x 8,192 B, DMA aligned) |
| Data bytes | 550,851,136 |
| Tensors | 1,067 (F32 405, BF16 332, I8 169, U8 161) |
| Layers | 24 text (`blk.N`) + 16 vision (`v.blk.N`) |
| Audio tower | absent (`audio_tower_stripped = true`) |
| Text quantized payload + aux | 130,678,784 B (Q8 85,983,232 + Q8 scales 5,373,952 + HLUT6 37,748,736 + HLUT6 scales 1,572,864) |
| Text packed L1 graph | 131,465,216 B (payload + aux + 786,432 B, 24 x 32,768 B) |
| Vision + mm projection HLUT4 | 85,163,072 B (75,694,080 payload + 9,461,760 scales + 7,232 codebooks) |
| Packed graph total | 230,784,064 B |
| Tensor start alignment | every tensor start is 64-byte aligned; header end is 8,192-byte aligned |
| Metadata | `quantization = WHT128-HLUT4+HLUT6+Q8_L1_SRAM`, `base_model = google/embeddinggemma-biomed`, `trained_mrl_shells = 768,512,256`, `dma_alignment_bytes = 8192`, `fp16_activations_banned = true`, `license = health-ai-developer-foundations` |
| Canonical genes | 18,080 |
| MRL policy | trained shells {768, 512, 256}; 128d rejected fail-closed |

## Verification Results (CPU Only, No GPU)

All commands below were executed with `g++` 11.4.0 on x86_64. No accelerator binary was run and
no cloud VM was provisioned. `nvcc` is not installed in the verification environment.

| Check | Command | Result |
| :--- | :--- | :--- |
| Host C++17 build | `make host` | PASS, `-Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1` |
| Offline verification | `bin/eg_cuda_offline_verify --safetensors <shard> --json receipts/eg_cuda_offline_verify_receipt.json` | PASS 73/73 |
| Serializer parity | `bin/eg_sc_parity_test --canonical-genes fixtures/canonical_genes.tsv` | PASS 8/8 |
| FE guard self-test | `bin/eg_cuda_spark_fe --self-test-guards` | PASS 58/58 |
| Host stub refusal | `bin/eg_cuda_spark_fe --host 127.0.0.1 --port 8058` | exit 2, refuses to serve without CUDA |
| Reproducibility | `make repro-check` | PASS 4/4, SHA-512(Build_A) == SHA-512(Build_B) |
| Launcher dry run | `scripts/start_spark_tp2.sh --dry-run --watchdog-min 180` | exit 0, prints loopback launch line |
| Teardown on absent PID | `scripts/teardown_spark.sh --pid 999999` | exit 0, no signal sent |
| FIPS 205 ACVP KATs | part of offline verifier | PASS (keyGen tcId 81, sigGen/sigVer tcId 195, 1-bit tamper rejection) |

Reproducibility SHA-512 values recorded by `make repro-check`:

- `eg_cuda_offline_verify`: `9d3c5ca08571e41b7d6f6b258f5911a2b8922eaca97f31bf7b5bf70e2cb3f5ecd7dd248ff6c314a553e25d977246f341d0e638ceec9b501ae4fc08678b6e6dea`
- `eg_sc_parity_test`: `ec6b974558c036f4c4b2060f91a124b59aa0e74734d24128829110386386b800232e437e0d3a8750f455410cd1973fceaecaf04aefa593758d3afbbc1251e488`
- `eg_cuda_spark_fe` (host stub): `c96347ab67483e0d7c3b18c03afda01fc0dd1a749dfcf9e6dc937192aa8ed03cb0bb082bc82aa5aa2c711c7a872ab8dc56a7e0bc467e4e87329079fa67f7b502`
- `eg_hf_pull`: `e6b2ecdd5fd2cadcb1777ba766bd77a421792e1b5875f2bbcaf211dc3c3fc121a65f57766929974b4cc8abd39f10991530ed2d1595b7fc884dd74827bd85a126`

Offline verification coverage (73 assertions): CRC32C standard vector, incremental update, hardware
versus scalar sweep and GF(2) combine; guard constants, strict Content-Length parsing (negative,
plus sign, junk, 64-bit overflow, 8 MiB and 512 MiB ceilings), cumulative chunked overflow,
malformed chunked framing, MRL dim 128 rejection, `seq_len > 8192` rejection, empty input
rejection, `allow_special = false`, -0.0 canonicalization before L2 norm and audit, connection
registry and self-pipe; serializer golden fixture, 16-row fixture, top-3 truncation, sparse-path
equivalence, Ensembl resolution and 18,080/18,080 self-resolution; WHT128 warp emulation versus
the host FP32 reference for forward and inverse transforms, round-trip and norm preservation, and
a four-block sign-word sweep; HLUT4 quantize/dequantize cosine 0.996118 and rotated-domain GEMV
equivalence (max abs error 3e-6); geometry constants, metadata parser, streaming with
`POSIX_FADV_DONTNEED` (5 chunks, 5 advise calls), memory accounting, 1-second watchdog live fire
with SIGTERM only, FIPS 205 KATs, and host stub refusal.

Not executed in this environment (no `nvcc`, no Blackwell or GB10 silicon):

- `make cuda` (CUDA 13.0 fat binary for `sm_120` and `sm_121a`)
- `make audit-ptx` (the `-Xptxas -v` resource audit greps for
  `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` and `0 bytes smem`)
- CUDA backend load, on-device WHT128/HLUT4 kernel self-tests, and real tensor streaming

The CUDA sources are provided as a syntactically structured kernel substrate with explicit resource
targets. The PTXAS audit target is the gate that must pass on a CUDA 13.0 host before claiming the
zero-spill and zero-shared-memory profile.

## Kernel and Runtime Design Notes

- WHT128: 128-point signed Rademacher Walsh-Hadamard transform, 4 elements per lane across 32 lanes,
  5 `__shfl_xor_sync` stages (len 1, 2, 4, 8, 16) plus 2 in-lane stages (len 32, 64), FP32
  accumulation, scale 1/sqrt(128). Forward applies signs before the butterfly; inverse applies
  signs after. FP16 activations are hard-banned by a compile-time guard and the absence of
  `<cuda_fp16.h>`.
- HLUT4: packed 4-bit nibbles (low nibble = even column), one BF16 scale per 32-coordinate group,
  16-entry FP32 codebook. The GEMV operates in the rotated domain with BF16 activations and a
  deterministic warp reduction; the dequant kernel applies the inverse signed WHT128.
- `cuda/eg_cuda_runtime.cuh`: error checks, compute-capability query (12.0 / 12.1), 8,192-byte
  aligned device buffers, 64 MiB pinned staging slab, per-chunk `POSIX_FADV_DONTNEED`, and tensor
  upload from the safetensors data region.
- Host stub (`cuda/eg_wht128_kernels_stub.cpp`): every kernel launch and backend entry point throws;
  `available()` is false. No CPU neural fallback and no fabricated silicon.
- Runtime: exact file/header/data geometry, 8,192 B DMA alignment, metadata checks, chunked
  streaming, a 180-minute Spot watchdog that raises SIGTERM (never SIGKILL), and deterministic
  memory accounting. Planning budgets: 96 GiB VRAM for RTX PRO 6000 Blackwell and 128 GiB unified
  memory for DGX Spark GB10. Device-resident plan is 1,371,634,752 B (230,784,064 packed graph +
  64 MiB staging + 1 GiB activation budget); UMA plan adds the 565,121,600 B checkpoint.
- Frontend guard contract: 127.0.0.1 only; 8 MiB embed and 512 MiB ingest ceilings across
  Content-Length and cumulative chunked bodies (HTTP 413); strict Content-Length rejection of
  negative, signed, junk and overflow values (HTTP 400); 300 s socket timeouts; pre-response HTTP
  400 JSON for untrained dim 128, `seq_len > 8192` and empty input; active-connection registry,
  self-pipe and 15 s drain on SIGTERM or `/v1/shutdown`; `--ca-statutory-headers` opt-in false by
  default; `allow_special = false`; -0.0 canonicalization. The FE self-test exercises the real
  request reader over a `socketpair`, with no port bound and no GPU.

## Zero-PII, Zero-Egress and Provenance Boundaries

- No model weights are redistributed. The companion quantized checkpoint remains governed by the
  HAI-DEF Terms of Use; see `HAI_DEF_TERMS.md` and `NOTICE`.
- The offline binaries in `bin/` do not perform outbound network I/O. The frontend binds strictly
  to 127.0.0.1. The only network client, `eg_hf_pull`, is built into `bin_net/` and is not linked
  into the offline daemons.
- No host absolute paths, personal names, emails, tokens or private vault names are stored in
  source or audit documents. Paths in the repository are relative. The audit pack README contains
  no exclamation marks and no standalone horizontal-rule dividers.
- `GEMINI.md` v2.4 is copied verbatim from the bare-metal reference engine and retains the
  Applied Ontology `OP-1..OP-5`, `.kvblk` v2 CRC32C, change-control, California statutory and
  Executive Order 14363 boundaries.
- NIST FIPS 205 SLH-DSA-SHA2-256s is verified locally against the ACVP KATs (signature size
  29,792 B). The release lead signs the synced `SHA512SUMS.txt` manifest with FIPS 205 and
  attaches the CA-17 / California statutory and EO 14363 provenance receipts.
- No accelerator was run locally, no cloud VM was provisioned, and no GPU performance, cosine
  parity, or on-silicon claim is made by this Track 3 verification run.

## Reproduction Commands

```bash
make host
bin/eg_cuda_offline_verify --safetensors <path-to-embeddinggemma-biomed-wht128-hlut4-q8.safetensors> \
  --json receipts/eg_cuda_offline_verify_receipt.json
bin/eg_sc_parity_test --canonical-genes fixtures/canonical_genes.tsv \
  --json-out receipts/eg_sc_parity_receipt.json
bin/eg_cuda_spark_fe --self-test-guards
make repro-check
scripts/start_spark_tp2.sh --dry-run --watchdog-min 180
scripts/teardown_spark.sh --pid 999999
```

On a CUDA 13.0 host with a Blackwell or GB10 device:

```bash
make cuda
make audit-ptx
bin/eg_cuda_spark_fe --host 127.0.0.1 --port 8058 --device 0 \
  --safetensors <path-to-embeddinggemma-biomed-wht128-hlut4-q8.safetensors> \
  --canonical-genes fixtures/canonical_genes.tsv --spot-watchdog-min 180
```

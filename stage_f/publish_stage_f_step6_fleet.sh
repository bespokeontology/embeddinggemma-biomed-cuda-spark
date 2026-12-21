#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 11 Stage F Zero-Python Step 6 Multi-Endpoint Fleet Publisher
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
#
# Publishes Wave 11 Stage F (v1.4.0-wave11-stage-f-split-sram-qac-lean4) across all GEMINI.md v2.5 surfaces (0 .py):
#   1. Pre-flight offline audit (`verify_stage_f_step6_post_publish.sh --selftest`, 0 '!', 0 PII paths,
#      `--no-dual-tag` YAML isolation, 3-chunk PNG SHA-512 prefix, SB 942 SVG provenance, 29,792 B .slhdsa).
#   2. GitHub Tracks 1-3 (`bespokeontology/dsv41-flash-1214-{wht128-hlut4,tpu,cuda-spark}`, plus optional Biomed):
#      - Preserves existing per-track kernels/notebooks (from `--track{1,2,3}-src` or shallow `main` snapshot),
#        overlays Stage F cards, `CITATION.cff`, `NOTICE`, `GEMINI.md`, 3-chunk PNG, SB 942 SVG, `stage_f/` proofs
#        & C++/HIP verifiers, and sanitized `:3081` DHF ZIP (`0 .py` enforced on bare-metal Track 1 & CUDA Track 3).
#      - Re-computes root `SHA256SUMS.txt`, `SHA512SUMS.txt`, and `29,792 B` `SHA512SUMS.txt.slhdsa` LAST.
#      - Pushes single-commit `--orphan main` (`parents: []`) with mandatory whitelisted `Co-authored-by:` trailers.
#      - Configures exact `20/20` GitHub repository topics per track and publishes formal non-draft GitHub Release
#        `v1.4.0-wave11-stage-f-split-sram-qac-lean4` with `.slhdsa`, checksums, telemetry PNG/SVG, and DHF ZIP.
#   3. Hugging Face Single-Tree `--no-dual-tag` Hubs (`kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-*`, optional Biomed):
#      - Updates root `--no-dual-tag` `README.md` (`quantized` ONLY on `*-WHT128-HLUT4`; `finetune` ONLY on
#        `*-Applied-Ontology-HLUT4` & `*-RAREBAL-HLUT4`), `CITATION.cff`, `NOTICE`, `GEMINI.md`, telemetry PNG/SVG,
#        `29,792 B` `SHA512SUMS.txt.slhdsa`, sanitized DHF ZIP, and optional `8,192 B` DMA-aligned CS/QAC `.safetensors`
#        overlay using blobless `GIT_LFS_SKIP_SMUDGE=1` checkout so `100.0%` of base `.safetensors` Xet CAS OIDs
#        remain untouched (`0` `.part*` split shards, `DEV_SHM_HF_TOK_COUNT == 0`).
#   4. Executes `verify_stage_f_step6_post_publish.sh` live across all GitHub, Hugging Face, and `bespokeontology.com`
#      Open Foundry endpoints (`HTTP/2 200` parity).
#
# Usage:
#   Offline Staged Pre-Flight Selftest:
#     ./publish_stage_f_step6_fleet.sh --selftest [--pack-dir ./stage_f_pack_v4]
#   Live Multi-Endpoint Step 6 Fleet Publication:
#     ./publish_stage_f_step6_fleet.sh \
#       --pack-dir ./stage_f_pack_v4 \
#       [--track1-src .] [--track2-src ../dsv41-flash-1214-tpu] [--track3-src ../dsv41-flash-1214-cuda-spark] \
#       [--overlay-dsv ./stage_f_dsv41_cs_qac_overlay.safetensors] \
#       [--dhf-zip ./iso-audit-pack/dhf/dsh-session-dsv41-87f7f230-stage-f-sanitized.zip] \
#       [--include-biomed] [--overlay-biomed ./stage_f_biomed_cs_qac_overlay.safetensors]

set -euo pipefail

RELEASE_TAG="v1.4.0-wave11-stage-f-split-sram-qac-lean4"
RELEASE_TITLE="Wave 11 Stage F — Split-SRAM qLDPC, Dumitrescu CS / Hayden QAC Domain Conjugation & Lean 4 + nanoda (v1.4.0)"
PACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRACK1_SRC=""
TRACK2_SRC=""
TRACK3_SRC=""
BIOMED_T1_SRC=""
BIOMED_T2_SRC=""
BIOMED_T3_SRC=""
OVERLAY_DSV=""
OVERLAY_BIOMED=""
DHF_ZIP=""
INCLUDE_BIOMED=0
SELFTEST_ONLY=0
DRY_RUN=0
ULIMIT_STACK_KB=8192

while [ $# -gt 0 ]; do
  case "$1" in
    --tag)
      RELEASE_TAG="$2"
      shift 2
      ;;
    --pack-dir)
      PACK_DIR="$2"
      shift 2
      ;;
    --track1-src)
      TRACK1_SRC="$2"
      shift 2
      ;;
    --track2-src)
      TRACK2_SRC="$2"
      shift 2
      ;;
    --track3-src)
      TRACK3_SRC="$2"
      shift 2
      ;;
    --biomed-track1-src)
      BIOMED_T1_SRC="$2"
      shift 2
      ;;
    --biomed-track2-src)
      BIOMED_T2_SRC="$2"
      shift 2
      ;;
    --biomed-track3-src)
      BIOMED_T3_SRC="$2"
      shift 2
      ;;
    --overlay-dsv)
      OVERLAY_DSV="$2"
      shift 2
      ;;
    --overlay-biomed)
      OVERLAY_BIOMED="$2"
      shift 2
      ;;
    --dhf-zip)
      DHF_ZIP="$2"
      shift 2
      ;;
    --include-biomed)
      INCLUDE_BIOMED=1
      shift
      ;;
    --selftest)
      SELFTEST_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "[PUB-ARG-ERR] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

PACK_DIR="$(cd "$PACK_DIR" && pwd)"
if [ -z "$DHF_ZIP" ]; then
  if [ -f "$PACK_DIR/dsh-session-dsv41-87f7f230-stage-f-sanitized.zip" ]; then
    DHF_ZIP="$PACK_DIR/dsh-session-dsv41-87f7f230-stage-f-sanitized.zip"
  elif [ -f "$PACK_DIR/dsh-session-dsv41-87f7f230-stage-f-turn1-sanitized.zip" ]; then
    DHF_ZIP="$PACK_DIR/dsh-session-dsv41-87f7f230-stage-f-turn1-sanitized.zip"
  fi
fi

WORK_TMP="$(mktemp -d /tmp/stage_f_step6_publish.XXXXXX)"
cleanup() {
  rm -rf "$WORK_TMP"
}
trap cleanup EXIT

# ==============================================================================
# 1. Exact 20/20 GitHub Topics JSON Builders & Track Card Specialization
# ==============================================================================
topics_json_for_repo() {
  local repo="$1"
  case "$repo" in
    dsv41-flash-1214-wht128-hlut4)
      cat <<'JSON'
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","backward-stability","zero-egress","zero-pii","cpp17","rocm-hip","tt-metal","blackhole-p150a","lean4","qldpc"]}
JSON
      ;;
    dsv41-flash-1214-tpu)
      cat <<'JSON'
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","backward-stability","zero-egress","zero-pii","cpp17","google-cloud-tpu","tpu-v6e","trillium","lean4","qldpc"]}
JSON
      ;;
    dsv41-flash-1214-cuda-spark)
      cat <<'JSON'
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","backward-stability","zero-egress","zero-pii","cpp17","cuda","nvidia-blackwell","sm120","sm121a","lean4"]}
JSON
      ;;
    embeddinggemma-biomed-mi50-p150a)
      cat <<'JSON'
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","backward-stability","zero-egress","zero-pii","cpp17","rocm-hip","tt-metal","blackhole-p150a","lean4"]}
JSON
      ;;
    embeddinggemma-biomed-tpu)
      cat <<'JSON'
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","backward-stability","zero-egress","zero-pii","cpp17","google-cloud-tpu","tpu-v6e","trillium","lean4"]}
JSON
      ;;
    embeddinggemma-biomed-cuda-spark)
      cat <<'JSON'
{"names":["genesis-mission","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","backward-stability","zero-egress","zero-pii","cpp17","cuda","nvidia-blackwell","sm120","sm121a"]}
JSON
      ;;
    *)
      echo "[PUB-ERR] Unknown repo for 20/20 topics mapping: $repo" >&2
      return 1
      ;;
  esac
}

emit_track_readme() {
  local repo="$1"
  local out_md="$2"
  case "$repo" in
    dsv41-flash-1214-wht128-hlut4|embeddinggemma-biomed-mi50-p150a)
      cp -f "$PACK_DIR/STAGE_F_GITHUB_TRACK1_README.md" "$out_md"
      ;;
    dsv41-flash-1214-tpu|embeddinggemma-biomed-tpu)
      {
        printf '> **Track 2 Cloud TPU Trillium (`v6e-1` / `v6e-8` Pallas HBM + Zero-Provenance 3-Click Free/Pro Google Colab) Companion Surface** for `bespoke ontology` (`the kitchen`) Wave 11 Stage F (`%s`, `0` residual cloud nodes after validation).\n\n' "$RELEASE_TAG"
        cat "$PACK_DIR/STAGE_F_GITHUB_TRACK1_README.md"
      } > "$out_md"
      ;;
    dsv41-flash-1214-cuda-spark|embeddinggemma-biomed-cuda-spark)
      {
        printf '> **Track 3 NVIDIA Blackwell (`SM120`) & DGX Spark (`SM121a`) Pure-`C++17` / CUDA `13.0` (`0 .py`, `ptxas STACK:0 LOCAL:0`) Companion Surface** for `bespoke ontology` (`the kitchen`) Wave 11 Stage F (`%s`).\n\n' "$RELEASE_TAG"
        cat "$PACK_DIR/STAGE_F_GITHUB_TRACK1_README.md"
      } > "$out_md"
      ;;
  esac
}

build_orphan_commit_message() {
  local repo="$1"
  cat <<EOF
${RELEASE_TAG}: Stage F Split-SRAM qLDPC, Dumitrescu CS / Hayden QAC & Lean 4 + nanoda (${repo})

Seals Wave 11 Stage F across 3x Blackhole P150A L1 SRAM (330 harvested cores,
0 B BRISC local array stack, 7/7 CB boundary canaries, 1,155-wrap single-core
modulo-4 verification, 0/10,626,048 bit diffs), 5x AMD Instinct MI50 gfx906
on-chip SRAM (16,384 B & 8,192 B lean BB288 LDS OSD-2 + 84-VGPR zero-spill
Wave64 ds_bpermute_b32 cleaner, 41,616/41,616 exhaustive wt-1/wt-2 parity),
full-rank SO(5120) & SO(512) Dumitrescu Cap. 5 CS / Hayden QAC weight-domain
conjugation (100% Xet CAS base-shard dedup, 0 -0.0 leaks), Lean 4 + Rust
nanoda dual-kernel proofs (Theorems 1-4 incl. genuine 27 * e_final <= 16 * s),
scrubbed :3081 High-effort DHF session archive (compactions == 0), and
PK-pinned 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s manifest signature.

Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>
Co-authored-by: Google DeepMind Gemini (Gemini Carbon & Gemini Neon) & Antigravity <noreply@google.com>
EOF
}

# ==============================================================================
# 2. Pre-Flight Compilation & Offline Staged Gate Verification (0 Network)
# ==============================================================================
echo "[PUB-STEP 1/5] Compiling FIPS 205 manifest signer & verifying Stage F pack pre-flight gates..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  "$PACK_DIR/stage_f_fips205_slhdsa_manifest_verifier.cpp" -o "$WORK_TMP/fips205_o3"

FIPS205_VERIFIER_BIN="$WORK_TMP/fips205_o3" \
  bash "$PACK_DIR/verify_stage_f_step6_post_publish.sh" --selftest "$PACK_DIR"

# Verify 20/20 topics JSON payloads, track READMEs, and commit trailers across all 6 candidate repos
ALL_CANDIDATE_REPOS=(
  "dsv41-flash-1214-wht128-hlut4"
  "dsv41-flash-1214-tpu"
  "dsv41-flash-1214-cuda-spark"
  "embeddinggemma-biomed-mi50-p150a"
  "embeddinggemma-biomed-tpu"
  "embeddinggemma-biomed-cuda-spark"
)
for cand in "${ALL_CANDIDATE_REPOS[@]}"; do
  tjson="$(topics_json_for_repo "$cand")"
  qcnt="$(printf '%s' "$tjson" | tr ',[' '\n\n' | grep -c '"')"
  if [ "$qcnt" -ne 21 ]; then
    echo "[PUB-FAIL] $cand topic payload quote count $qcnt != 21 (must be exactly 20 topics)" >&2
    exit 1
  fi
  tmd="$WORK_TMP/readme_${cand}.md"
  emit_track_readme "$cand" "$tmd"
  if grep -q '!' "$tmd" || head -n 1 "$tmd" | grep -x -q -- '---' || grep -x -q -- '---' "$tmd"; then
    echo "[PUB-FAIL] Track README hygiene failed for $cand" >&2
    exit 1
  fi
  cmsg="$WORK_TMP/cmsg_${cand}.txt"
  build_orphan_commit_message "$cand" > "$cmsg"
  grep -F -q 'Co-authored-by: Google DeepMind Gemini (Gemini Carbon & Gemini Neon) & Antigravity <noreply@google.com>' "$cmsg"
  grep -F -q 'Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>' "$cmsg"
  ! grep -q '!' "$cmsg"
done
echo "[PUB-STEP 1/5] Pre-flight offline selftest PASS (all 6 track READMEs, 20/20 topic payloads, trailers & 29,792 B .slhdsa clean)."

if [ "$SELFTEST_ONLY" -eq 1 ]; then
  echo "=== STEP 6 FLEET PUBLISHER OFFLINE SELFTEST COMPLETE: ALL PRE-PUBLISH GATES PASS ==="
  exit 0
fi

# ==============================================================================
# 3. RAM-Only Credential Resolution (set +x, DEV_SHM_HF_TOK_COUNT == 0)
# ==============================================================================
set +x
if [ -z "${GITHUB_TOKEN:-}" ] && command -v gh >/dev/null 2>&1; then
  GITHUB_TOKEN="$(gh auth token 2>/dev/null || true)"
fi
if [ -z "${HF_TOKEN:-}" ]; then
  if [ -n "${HOME:-}" ] && [ -f "${HOME}/.cache/huggingface/token" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "${HOME}/.cache/huggingface/token")"
  elif [ -n "${HOME:-}" ] && [ -f "${HOME}/Desktop/huggingface_token.txt" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "${HOME}/Desktop/huggingface_token.txt")"
  fi
fi
if [ "$DRY_RUN" -eq 0 ]; then
  if [ -z "${GITHUB_TOKEN:-}" ]; then
    echo "[PUB-ERR] GITHUB_TOKEN not set and 'gh auth token' unavailable." >&2
    exit 1
  fi
  if [ -z "${HF_TOKEN:-}" ]; then
    echo "[PUB-ERR] HF_TOKEN not found in env or standard Hugging Face token cache." >&2
    exit 1
  fi
fi

# Enforce DEV_SHM_HF_TOK_COUNT == 0 per GEMINI.md Sec. 1.4
shm_tok_cnt="$(find /dev/shm -maxdepth 2 -iname '*hf*tok*' -o -iname '*huggingface*tok*' 2>/dev/null | wc -l | tr -d ' ')"
if [ "$shm_tok_cnt" != "0" ]; then
  echo "[PUB-ERR] DEV_SHM_HF_TOK_COUNT=$shm_tok_cnt (!= 0); remove plaintext token files from /dev/shm." >&2
  exit 1
fi

# ==============================================================================
# 4. Stage & Push GitHub Tracks 1-3 (--orphan Single-Commit + 20/20 Topics + Release)
# ==============================================================================
publish_github_track() {
  local repo="$1"
  local local_src="$2"
  local allow_ipynb="$3" # 0 for Track 1 bare-metal & Track 3 CUDA (0 .py); 1 for Track 2 Colab (.ipynb only, 0 .py)
  local stage_dir="$WORK_TMP/gh_stage_${repo}"
  rm -rf "$stage_dir"
  mkdir -p "$stage_dir"

  echo "[PUB-GH] Staging bespokeontology/${repo}..."
  if [ -n "$local_src" ] && [ -d "$local_src" ]; then
    (
      cd "$local_src"
      tar --exclude='.git' --exclude='build' --exclude='bin' --exclude='*.o' \
          --exclude='*.safetensors' --exclude='*.gguf' --exclude='*.kvblk' \
          -cf - .
    ) | ( cd "$stage_dir" && tar -xf - )
  else
    git clone --depth 1 "https://github.com/bespokeontology/${repo}.git" "$stage_dir/upstream_snap" >/dev/null 2>&1 || true
    if [ -d "$stage_dir/upstream_snap" ]; then
      rm -rf "$stage_dir/upstream_snap/.git"
      cp -a "$stage_dir/upstream_snap/." "$stage_dir/"
      rm -rf "$stage_dir/upstream_snap"
    fi
  fi

  # Overlay canonical Stage F root governance, visual provenance, Lean 4 proofs & C++/HIP suite
  emit_track_readme "$repo" "$stage_dir/README.md"
  cp -f "$PACK_DIR/STAGE_F_CITATION.cff" "$stage_dir/CITATION.cff"
  cp -f "$PACK_DIR/STAGE_F_NOTICE" "$stage_dir/NOTICE"
  cp -f "$PACK_DIR/GEMINI.md" "$stage_dir/GEMINI.md"
  cp -f "$PACK_DIR/stage_f_split_sram_telemetry.png" "$stage_dir/stage_f_split_sram_telemetry.png"
  cp -f "$PACK_DIR/stage_f_sb942_provenance_plate.svg" "$stage_dir/stage_f_sb942_provenance_plate.svg"

  mkdir -p "$stage_dir/stage_f" "$stage_dir/iso-audit-pack/dhf"
  for f in \
    Challenge.lean Solution.lean comparator.json lakefile.toml \
    run_stage_f_step5_post_drain_and_reseal.sh \
    STAGE_F_P150A_TP3_NILPOTENT_QLTC_AND_LEAN4_SPEC.md \
    NEON_STAGE_F_DSV41_1214_SRAM_QLDPC_COENGINEERING_MANDATE.md \
    dumitrescu_cs_unitary_vs_proj_abliteration.cpp \
    gfx906_wave64_vgpr_bpermute_bb288_decoder.cpp \
    p150a_mi50_sram_bb144_2pass_osd_sweep.cpp \
    p150a_tp3_gf2_nilpotent_qltc_decoder.cpp \
    stage_f_between_turns_patcher.cpp \
    stage_f_card_emitter.cpp \
    stage_f_cs_qac_weight_conjugation_receipt.json \
    stage_f_dhf_session_sanitizer.cpp \
    stage_f_dhf_turn1_session_receipt.json \
    stage_f_fips205_slhdsa_manifest_verifier.cpp \
    stage_f_mi50_bb288_16k_lds_osd2.cpp \
    stage_f_mi50_bb288_16k_lds_osd2.hip \
    stage_f_receipts_bundle.json \
    stage_f_safetensors_cs_patcher.cpp \
    stage_f_telemetry_png_and_sb942_svg_emitter.cpp \
    tt_metal_p150a_tp3_bb144_kernels.cpp \
    apply_stage_f_between_turns_patches.sh \
    sanitize_and_seal_stage_f_dhf.sh \
    publish_stage_f_step6_fleet.sh \
    verify_stage_f_step6_post_publish.sh; do
    if [ -f "$PACK_DIR/$f" ]; then
      cp -f "$PACK_DIR/$f" "$stage_dir/stage_f/$f"
    fi
  done

  if [ -n "$DHF_ZIP" ] && [ -f "$DHF_ZIP" ]; then
    cp -f "$DHF_ZIP" "$stage_dir/iso-audit-pack/dhf/$(basename "$DHF_ZIP")"
  fi

  # Enforce strict zero-Python (`0 .py`) across bare-metal Track 1, TPU Track 2, and CUDA Track 3
  py_cnt="$(find "$stage_dir" -type f -name '*.py' | wc -l | tr -d ' ')"
  if [ "$py_cnt" != "0" ]; then
    echo "[PUB-FAIL] Found $py_cnt forbidden .py files in $repo staging tree" >&2
    find "$stage_dir" -type f -name '*.py' >&2
    exit 1
  fi
  if [ "$allow_ipynb" -eq 0 ]; then
    nb_cnt="$(find "$stage_dir" -type f -name '*.ipynb' | wc -l | tr -d ' ')"
    if [ "$nb_cnt" != "0" ]; then
      echo "[PUB-FAIL] Found $nb_cnt .ipynb files in bare-metal/CUDA track $repo" >&2
      exit 1
    fi
  fi

  # Seal root SHA256SUMS.txt, SHA512SUMS.txt, and 29,792 B SHA512SUMS.txt.slhdsa LAST
  ( ulimit -s "$ULIMIT_STACK_KB" && "$WORK_TMP/fips205_o3" --dir "$PACK_DIR" >/dev/null )
  cp -f "$PACK_DIR/STAGE_F_SHA256SUMS.txt" "$stage_dir/SHA256SUMS.txt"
  cp -f "$PACK_DIR/STAGE_F_SHA512SUMS.txt" "$stage_dir/SHA512SUMS.txt"
  cp -f "$PACK_DIR/STAGE_F_SHA512SUMS.txt.slhdsa" "$stage_dir/SHA512SUMS.txt.slhdsa"

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[PUB-GH-DRYRUN] Staged bespokeontology/${repo} cleanly (0 .py, 29,792 B .slhdsa)."
    return 0
  fi

  # Create single-commit --orphan main root (`parents: []`) with whitelisted Co-authored-by trailers
  local cmsg_file="$WORK_TMP/commit_${repo}.txt"
  build_orphan_commit_message "$repo" > "$cmsg_file"
  (
    cd "$stage_dir"
    git init -q
    git checkout --orphan main >/dev/null 2>&1
    git config user.name "bespoke ontology (the kitchen)"
    git config user.email "noreply@users.noreply.github.com"
    git add -A
    git commit -q -F "$cmsg_file"
    git tag -f "$RELEASE_TAG"
    local basic_b64
    basic_b64="$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 | tr -d '\n')"
    git -c "http.https://github.com/.extraHeader=Authorization: Basic ${basic_b64}" \
      push -q --force "https://github.com/bespokeontology/${repo}.git" main "refs/tags/${RELEASE_TAG}:refs/tags/${RELEASE_TAG}"
  )

  # Set 20/20 GitHub repository topics via REST API
  local topics_payload
  topics_payload="$(topics_json_for_repo "$repo")"
  curl -fsSL -X PUT \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/repos/bespokeontology/${repo}/topics" \
    -d "$topics_payload" >/dev/null

  # Create or update formal non-draft GitHub Release (`draft: false`) and attach signed assets
  local rel_assets=(
    "$stage_dir/SHA512SUMS.txt.slhdsa"
    "$stage_dir/SHA512SUMS.txt"
    "$stage_dir/SHA256SUMS.txt"
    "$stage_dir/stage_f_split_sram_telemetry.png"
    "$stage_dir/stage_f_sb942_provenance_plate.svg"
  )
  if [ -n "$DHF_ZIP" ] && [ -f "$DHF_ZIP" ]; then
    rel_assets+=("$DHF_ZIP")
  fi

  if command -v gh >/dev/null 2>&1; then
    if GH_TOKEN="$GITHUB_TOKEN" gh release view "$RELEASE_TAG" --repo "bespokeontology/${repo}" >/dev/null 2>&1; then
      GH_TOKEN="$GITHUB_TOKEN" gh release upload "$RELEASE_TAG" "${rel_assets[@]}" \
        --clobber --repo "bespokeontology/${repo}" >/dev/null
      GH_TOKEN="$GITHUB_TOKEN" gh release edit "$RELEASE_TAG" \
        --draft=false --prerelease=false --title "$RELEASE_TITLE" \
        --notes-file "$cmsg_file" --repo "bespokeontology/${repo}" >/dev/null
    else
      GH_TOKEN="$GITHUB_TOKEN" gh release create "$RELEASE_TAG" "${rel_assets[@]}" \
        --target main --title "$RELEASE_TITLE" --notes-file "$cmsg_file" \
        -- verify-tag --repo "bespokeontology/${repo}" >/dev/null 2>&1 \
      || GH_TOKEN="$GITHUB_TOKEN" gh release create "$RELEASE_TAG" "${rel_assets[@]}" \
        --target main --title "$RELEASE_TITLE" --notes-file "$cmsg_file" \
        --repo "bespokeontology/${repo}" >/dev/null
    fi
  else
    local rel_resp="$WORK_TMP/rel_${repo}.json"
    curl -fsSL -X POST \
      -H "Authorization: Bearer ${GITHUB_TOKEN}" \
      -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/bespokeontology/${repo}/releases" \
      -d "{\"tag_name\":\"${RELEASE_TAG}\",\"target_commitish\":\"main\",\"name\":\"${RELEASE_TITLE}\",\"body\":\"Wave 11 Stage F formal release (${RELEASE_TAG}).\",\"draft\":false,\"prerelease\":false}" \
      > "$rel_resp" || true
  fi
  echo "[PUB-GH] Published bespokeontology/${repo} (--orphan main, 20/20 topics, Release ${RELEASE_TAG})."
}

echo "[PUB-STEP 2/5] Publishing GitHub Tracks 1-3..."
publish_github_track "dsv41-flash-1214-wht128-hlut4" "$TRACK1_SRC" 0
publish_github_track "dsv41-flash-1214-tpu"           "$TRACK2_SRC" 1
publish_github_track "dsv41-flash-1214-cuda-spark"    "$TRACK3_SRC" 0

if [ "$INCLUDE_BIOMED" -eq 1 ]; then
  publish_github_track "embeddinggemma-biomed-mi50-p150a" "$BIOMED_T1_SRC" 0
  publish_github_track "embeddinggemma-biomed-tpu"        "$BIOMED_T2_SRC" 1
  publish_github_track "embeddinggemma-biomed-cuda-spark" "$BIOMED_T3_SRC" 0
fi

# ==============================================================================
# 5. Sync Hugging Face Single-Tree `--no-dual-tag` Hubs (100% Xet CAS Dedup)
# ==============================================================================
publish_hf_hub() {
  local hub="$1"
  local card_mode="$2" # quantized | finetune
  local overlay_file="$3"
  local hf_dir="$WORK_TMP/hf_stage_${hub}"
  rm -rf "$hf_dir"

  echo "[PUB-HF] Syncing kapitoshkina-ai/${hub} (--no-dual-tag=${card_mode}, 100% Xet CAS base-shard dedup)..."
  local src_card="$PACK_DIR/STAGE_F_HF_QUANTIZED_MODEL_CARD.md"
  if [ "$card_mode" = "finetune" ]; then
    src_card="$PACK_DIR/STAGE_F_HF_APPLIED_ONTOLOGY_MODEL_CARD.md"
  fi

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[PUB-HF-DRYRUN] Verified card $(basename "$src_card") for kapitoshkina-ai/${hub}."
    return 0
  fi

  # Blobless LFS-skip clone keeps 100% of existing multi-GB .safetensors LFS/Xet CAS pointers untouched
  local hf_b64
  hf_b64="$(printf 'user:%s' "$HF_TOKEN" | base64 | tr -d '\n')"
  GIT_LFS_SKIP_SMUDGE=1 git -c "http.https://huggingface.co/.extraHeader=Authorization: Basic ${hf_b64}" \
    clone --depth 1 --filter=blob:none "https://huggingface.co/kapitoshkina-ai/${hub}" "$hf_dir" >/dev/null 2>&1

  # Fail-closed check: 0 forbidden .part* split shards in tree
  if find "$hf_dir" -maxdepth 3 -name '*.part*' | grep -q .; then
    echo "[PUB-FAIL] kapitoshkina-ai/${hub} contains forbidden .part* split shards" >&2
    exit 1
  fi

  cp -f "$src_card" "$hf_dir/README.md"
  cp -f "$PACK_DIR/STAGE_F_CITATION.cff" "$hf_dir/CITATION.cff"
  cp -f "$PACK_DIR/STAGE_F_NOTICE" "$hf_dir/NOTICE"
  cp -f "$PACK_DIR/GEMINI.md" "$hf_dir/GEMINI.md"
  cp -f "$PACK_DIR/stage_f_split_sram_telemetry.png" "$hf_dir/stage_f_split_sram_telemetry.png"
  cp -f "$PACK_DIR/stage_f_sb942_provenance_plate.svg" "$hf_dir/stage_f_sb942_provenance_plate.svg"
  cp -f "$PACK_DIR/STAGE_F_SHA256SUMS.txt" "$hf_dir/SHA256SUMS.txt"
  cp -f "$PACK_DIR/STAGE_F_SHA512SUMS.txt" "$hf_dir/SHA512SUMS.txt"
  cp -f "$PACK_DIR/STAGE_F_SHA512SUMS.txt.slhdsa" "$hf_dir/SHA512SUMS.txt.slhdsa"

  if [ -n "$DHF_ZIP" ] && [ -f "$DHF_ZIP" ]; then
    mkdir -p "$hf_dir/iso-audit-pack/dhf"
    cp -f "$DHF_ZIP" "$hf_dir/iso-audit-pack/dhf/$(basename "$DHF_ZIP")"
  fi
  if [ -n "$overlay_file" ] && [ -f "$overlay_file" ]; then
    cp -f "$overlay_file" "$hf_dir/$(basename "$overlay_file")"
  fi

  (
    cd "$hf_dir"
    git config user.name "bespoke ontology (the kitchen)"
    git config user.email "noreply@users.noreply.github.com"
    if command -v git-lfs >/dev/null 2>&1; then
      git lfs track "*.safetensors" "*.slhdsa" "*.png" "*.zip" >/dev/null 2>&1 || true
    fi
    git add README.md CITATION.cff NOTICE GEMINI.md \
      stage_f_split_sram_telemetry.png stage_f_sb942_provenance_plate.svg \
      SHA256SUMS.txt SHA512SUMS.txt SHA512SUMS.txt.slhdsa
    [ -f .gitattributes ] && git add .gitattributes
    [ -d iso-audit-pack/dhf ] && git add iso-audit-pack/dhf
    if [ -n "$overlay_file" ] && [ -f "$(basename "$overlay_file")" ]; then
      git add "$(basename "$overlay_file")"
    fi
    if ! git diff --cached --quiet; then
      git commit -q -m "${RELEASE_TAG}: Stage F --no-dual-tag (${card_mode}), 3-chunk telemetry PNG, SB 942 SVG & 29,792 B FIPS 205 seal"
      GIT_LFS_SKIP_SMUDGE=1 git -c "http.https://huggingface.co/.extraHeader=Authorization: Basic ${hf_b64}" \
        push -q origin main
    fi
  )
  echo "[PUB-HF] Synced kapitoshkina-ai/${hub}."
}

echo "[PUB-STEP 3/5] Publishing Hugging Face --no-dual-tag single-tree hubs..."
publish_hf_hub "DeepSeek-V4.1-Flash-1214-WHT128-HLUT4"           "quantized" "$OVERLAY_DSV"
publish_hf_hub "DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4" "finetune"  "$OVERLAY_DSV"
publish_hf_hub "DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4"          "finetune"  "$OVERLAY_DSV"

if [ "$INCLUDE_BIOMED" -eq 1 ]; then
  publish_hf_hub "EmbeddingGemma-Biomed-WHT128-HLUT4"            "quantized" "$OVERLAY_BIOMED"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[PUB-STEP 4/5] Dry-run complete; skipping live remote HTTP/2 200 verification."
  exit 0
fi

# ==============================================================================
# 6. Live Post-Publish Multi-Endpoint HTTP/2 200, Topics, Release & Xet CAS Audit
# ==============================================================================
echo "[PUB-STEP 5/5] Executing live Step 6 post-publish fleet audit..."
EXTRA_VERIFY_ARGS=(--tag "$RELEASE_TAG")
if [ "$INCLUDE_BIOMED" -eq 1 ]; then
  EXTRA_VERIFY_ARGS+=(--include-biomed)
fi
FIPS205_VERIFIER_BIN="$WORK_TMP/fips205_o3" \
  GITHUB_TOKEN="$GITHUB_TOKEN" \
  bash "$PACK_DIR/verify_stage_f_step6_post_publish.sh" "${EXTRA_VERIFY_ARGS[@]}"

echo "=== WAVE 11 STAGE F (${RELEASE_TAG}) MULTI-ENDPOINT PUBLICATION & AUDIT 100% COMPLETE ==="
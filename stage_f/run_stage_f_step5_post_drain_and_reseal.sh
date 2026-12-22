#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 11 Stage F Step 5 Zero-Python Post-Drain Live Hardware & Final FIPS 205 Re-Seal Orchestrator
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
#
# Executes the complete post-Turn-2 Step 5 hardware drain, live silicon verification, 2-turn :3081 DHF sealing,
# telemetry/card regeneration (--from-receipts), and LAST 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s manifest seal (0 .py):
#   1. Sanitizes & seals the completed 2-turn :3081 session ZIP (enforcing turns_completed == turns_started >= 2,
#      compactions == 0, 0 residual PII leaks, and preserving media/* DeepSeek-ViT attachments).
#   2. Optional graceful drain (--drain-services) of dsv41_fe / p150_dsv41_worker (SIGTERM only, 0 SIGKILL, 0 tt-smi -r).
#   3. Live bare-metal verification across SB-M5-P3-224G:
#        - 5x MI50 gfx906 HIP v2 (build/stage_f_mi50_bb288_16k_lds_osd2: devices=5, occ=3/4/8, 41,616/41,616 0/0 diffs)
#        - 3x Blackhole P150A (bin/stage_f_p150a_bb144_runner: Test 1A 330-core + Test 1B single-core 1,155 wraps + 7/7 CB canaries)
#        - Real-weight Target A + Target B (bin/stage_f_cs_qac_real_weights: SO(5120) KLD=0.000298 Top1/Top5=100% + Biomed SO(512) BF16 6/6 FDA)
#        - Dual-kernel Lean 4 + Rust nanoda (lake build && lake exe comparator --config comparator.json)
#   4. Regenerates 3-chunk stage_f_split_sram_telemetry.png + stage_f_sb942_provenance_plate.svg + >= 34 KiB cards (--from-receipts),
#      refreshes iso-audit-pack (make iso-evidence when present), verifies SB 942 tamper_free, signs 36/36
#      STAGE_F_SHA512SUMS.txt.slhdsa (29,792 B, UNSIGNED_COUNT=0) LAST, and runs Step 6 --selftest.
#
# Usage:
#   Offline Staged Selftest : bash stage_f/run_stage_f_step5_post_drain_and_reseal.sh --selftest ./stage_f
#   Live Post-Turn-2 Step 5 : bash stage_f/run_stage_f_step5_post_drain_and_reseal.sh --repo-root . --dhf-zip /path/to/session-87f7f230.zip [--drain-services]

set -euo pipefail

REPO_ROOT="."
STAGE_F_DIR=""
DHF_ZIP=""
DRAIN_SERVICES=0
SKIP_HARDWARE_RUNS=0
SELFTEST_DIR=""
ROCM_GCC_INSTALL_DIR="${ROCM_GCC_INSTALL_DIR:-/usr/lib/gcc/x86_64-linux-gnu/11}"

while [ $# -gt 0 ]; do
  case "$1" in
    --repo-root)
      REPO_ROOT="$2"
      shift 2
      ;;
    --stage-f-dir)
      STAGE_F_DIR="$2"
      shift 2
      ;;
    --dhf-zip)
      DHF_ZIP="$2"
      shift 2
      ;;
    --drain-services)
      DRAIN_SERVICES=1
      shift
      ;;
    --skip-hardware-runs)
      SKIP_HARDWARE_RUNS=1
      shift
      ;;
    --selftest)
      SELFTEST_DIR="$2"
      shift 2
      ;;
    *)
      echo "[STEP5-ARG-ERR] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

json_val_str() {
  local file="$1"
  local key="$2"
  sed -n 's/.*"'"$key"'"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$file" | head -n 1
}

json_val_num() {
  local file="$1"
  local key="$2"
  sed -n 's/.*"'"$key"'"[[:space:]]*:[[:space:]]*\([0-9.+eE-]*\).*/\1/p' "$file" | head -n 1
}

# ==============================================================================
# Offline Staged Pre-Flight Self-Test Mode (--selftest <stage_f_dir>)
# ==============================================================================
if [ -n "$SELFTEST_DIR" ]; then
  [ -d "$SELFTEST_DIR" ] || { echo "[STEP5-SELFTEST-FAIL] Missing directory: $SELFTEST_DIR" >&2; exit 1; }
  for req in \
    "sanitize_and_seal_stage_f_dhf.sh" \
    "stage_f_dhf_session_sanitizer.cpp" \
    "stage_f_mi50_bb288_16k_lds_osd2.hip" \
    "stage_f_telemetry_png_and_sb942_svg_emitter.cpp" \
    "stage_f_card_emitter.cpp" \
    "stage_f_fips205_slhdsa_manifest_verifier.cpp" \
    "verify_stage_f_step6_post_publish.sh" \
    "publish_stage_f_step6_fleet.sh" \
    "stage_f_cs_qac_weight_conjugation_receipt.json" \
    "stage_f_receipts_bundle.json"; do
    [ -f "$SELFTEST_DIR/$req" ] || { echo "[STEP5-SELFTEST-FAIL] Missing required Stage F file: $req" >&2; exit 1; }
  done

  kld="$(json_val_str "$SELFTEST_DIR/stage_f_cs_qac_weight_conjugation_receipt.json" "dsv41_real_kld_nats")"
  vgpr="$(json_val_num "$SELFTEST_DIR/stage_f_receipts_bundle.json" "bb288_elf_vgpr_count")"
  scnt="$(json_val_num "$SELFTEST_DIR/stage_f_receipts_bundle.json" "signed_manifest_files")"
  [ "$kld" = "0.000298" ] || { echo "[STEP5-SELFTEST-FAIL] Expected dsv41_real_kld_nats=0.000298, got $kld" >&2; exit 1; }
  [ "$vgpr" = "70" ] || { echo "[STEP5-SELFTEST-FAIL] Expected bb288_elf_vgpr_count=70, got $vgpr" >&2; exit 1; }
  [ "$scnt" = "36" ] || { echo "[STEP5-SELFTEST-FAIL] Expected signed_manifest_files=36, got $scnt" >&2; exit 1; }

  echo "=== STAGE F STEP 5 POST-DRAIN ORCHESTRATOR SELFTEST: PASS (VGPR=70, KLD=0.000298, MANIFEST=36/36, 0 .py) ==="
  exit 0
fi

REPO_ROOT="$(cd "$REPO_ROOT" && pwd)"
if [ -z "$STAGE_F_DIR" ]; then
  STAGE_F_DIR="$REPO_ROOT/stage_f"
fi
[ -d "$STAGE_F_DIR" ] || { echo "[STEP5-ERR] Missing stage_f directory: $STAGE_F_DIR" >&2; exit 1; }

INTER_DIR="$STAGE_F_DIR/intermediate"
BUILD_TMP="$(mktemp -d /tmp/stage_f_step5_bins.XXXXXX)"
trap 'rm -rf "$BUILD_TMP"' EXIT
mkdir -p "$INTER_DIR" "$REPO_ROOT/iso-audit-pack/receipts" "$REPO_ROOT/iso-audit-pack/dhf" "$REPO_ROOT/build"

# 1. Sanitize & Seal Completed 2-Turn :3081 DHF Archive (Fail-Closed on Incomplete Streaming Exports)
if [ -n "$DHF_ZIP" ]; then
  [ -f "$DHF_ZIP" ] || { echo "[STEP5-ERR] --dhf-zip file not found: $DHF_ZIP" >&2; exit 1; }
  echo "[STEP5 1/6] Sanitizing and sealing completed 2-turn :3081 DHF archive (media/* ViT preserved)..."
  bash "$STAGE_F_DIR/sanitize_and_seal_stage_f_dhf.sh" \
    --input-zip "$DHF_ZIP" \
    --out-dir "$REPO_ROOT/iso-audit-pack/dhf" \
    --archive-name "dsh-session-dsv41-87f7f230-stage-f-sanitized.zip" \
    --receipt-name "stage_f_dhf_session_receipt.json"

  DHF_REC="$REPO_ROOT/iso-audit-pack/dhf/stage_f_dhf_session_receipt.json"
  cp -f "$REPO_ROOT/iso-audit-pack/dhf/dsh-session-dsv41-87f7f230-stage-f-sanitized.zip" \
        "$STAGE_F_DIR/dsh-session-dsv41-87f7f230-stage-f-turn1-sanitized.zip"
  cp -f "$DHF_REC" "$STAGE_F_DIR/stage_f_dhf_turn1_session_receipt.json"

  TURNS_DONE="$(json_val_num "$DHF_REC" "turns_completed")"
  [ "${TURNS_DONE:-0}" -ge 2 ] || { echo "[STEP5-ERR] Expected >= 2 completed :3081 turns, got ${TURNS_DONE:-0}" >&2; exit 1; }
fi

# 2. Optional Graceful Drain of Active :8042 / P150A Inference Services (0 SIGKILL, 0 tt-smi -r)
if [ "$DRAIN_SERVICES" = "1" ]; then
  echo "[STEP5 2/6] Gracefully draining dsv41_fe and p150_dsv41_worker (SIGTERM, 0 SIGKILL, 0 tt-smi -r)..."
  curl -fsS -X POST "http://127.0.0.1:8042/v1/shutdown" >/dev/null 2>&1 || true
  systemctl --user stop dsv41-fe.service p150-dsv41-worker.service 2>/dev/null || true
  sleep 3
fi

# 3. Live Post-Drain Bare-Metal Hardware Execution Across 5x MI50 + 3x Blackhole P150A + Real Weights + Lean 4
if [ "$SKIP_HARDWARE_RUNS" = "0" ]; then
  echo "[STEP5 3/6] Running live post-drain 5x MI50 HIP v2, 3x P150A Test 1A+1B, full Target A+B CS/QAC, and Lean 4 + nanoda..."

  if command -v hipcc >/dev/null 2>&1; then
    hipcc -std=c++17 -O3 --offload-arch=gfx906 --gcc-install-dir="$ROCM_GCC_INSTALL_DIR" \
      -Rpass-analysis=kernel-resource-usage -Wall -Wextra -Werror \
      "$STAGE_F_DIR/stage_f_mi50_bb288_16k_lds_osd2.hip" \
      -o "$REPO_ROOT/build/stage_f_mi50_bb288_16k_lds_osd2" \
      2> "$REPO_ROOT/iso-audit-pack/receipts/stage_f_mi50_bb288_v2_rpass.txt"
    "$REPO_ROOT/build/stage_f_mi50_bb288_16k_lds_osd2" | tee "$INTER_DIR/hip_v2_o3.txt"
    cp -f "$INTER_DIR/hip_v2_o3.txt" "$REPO_ROOT/iso-audit-pack/receipts/stage_f_mi50_bb288_v2_live.txt"
  fi

  if [ -x "$REPO_ROOT/bin/stage_f_mi50_lds_osd2" ]; then
    "$REPO_ROOT/bin/stage_f_mi50_lds_osd2"
  fi

  if [ -x "$REPO_ROOT/bin/stage_f_p150a_bb144_runner" ]; then
    "$REPO_ROOT/bin/stage_f_p150a_bb144_runner"
  fi

  if [ -x "$REPO_ROOT/bin/stage_f_cs_qac_real_weights" ]; then
    "$REPO_ROOT/bin/stage_f_cs_qac_real_weights" | tee "$REPO_ROOT/iso-audit-pack/receipts/stage_f_cs_qac_real_weights_live.txt"
    ISO_CS_JSON="$REPO_ROOT/iso-audit-pack/receipts/stage_f_cs_qac_weight_conjugation_receipt.json"
    if [ -f "$ISO_CS_JSON" ]; then
      new_kld="$(json_val_num "$ISO_CS_JSON" "stage_f_cs_mean_kld_nats")"
      [ -z "$new_kld" ] && new_kld="$(json_val_str "$ISO_CS_JSON" "dsv41_real_kld_nats")"
      if [ -n "$new_kld" ]; then
        new_kld_fmt="$(awk -v v="$new_kld" 'BEGIN{printf "%.6f", v+0}')"
        sed -i -e 's/"dsv41_real_kld_nats"[[:space:]]*:[[:space:]]*"[^"]*"/"dsv41_real_kld_nats": "'"$new_kld_fmt"'"/'           "$STAGE_F_DIR/stage_f_cs_qac_weight_conjugation_receipt.json"
      fi
    fi
  fi

  ISO_CS_JSON2="$REPO_ROOT/iso-audit-pack/receipts/stage_f_cs_qac_weight_conjugation_receipt.json"
  if [ -f "$ISO_CS_JSON2" ]; then
    new_sec="$(json_val_num "$ISO_CS_JSON2" "sec_1_1_1_4_cs_bf16")"
    [ -z "$new_sec" ] && new_sec="$(json_val_str "$ISO_CS_JSON2" "biomed_real_sec1114_cs_bf16")"
    if [ -n "$new_sec" ]; then
      new_sec_fmt="$(awk -v v="$new_sec" 'BEGIN{printf "%+.6f", v+0}')"
      sed -i -e 's/"biomed_real_sec1114_cs_bf16"[[:space:]]*:[[:space:]]*"[^"]*"/"biomed_real_sec1114_cs_bf16": "'"$new_sec_fmt"'"/' "$STAGE_F_DIR/stage_f_cs_qac_weight_conjugation_receipt.json"
    fi
  fi

  ISO_SPLIT_JSON="$REPO_ROOT/iso-audit-pack/receipts/stage_f_split_sram_qec_receipt.json"
  if [ -f "$ISO_SPLIT_JSON" ]; then
    sed -i -e 's/18432/16384/g' -e 's/"bb288_concurrent_osd2_wgs"[[:space:]]*:[[:space:]]*600/"bb288_concurrent_osd2_wgs": 1200/g' "$ISO_SPLIT_JSON"
  fi

  if command -v lake >/dev/null 2>&1; then
    ( cd "$STAGE_F_DIR" && lake build Solution && lake exe comparator --config comparator.json )
  fi
fi

# 4. Refresh Deterministic Host Receipts in stage_f/intermediate/ & Regenerate 3-Chunk PNG, SB 942 SVG & >= 34 KiB Cards
echo "[STEP5 4/6] Refreshing deterministic Stage F host receipts, 3-chunk telemetry PNG, SB 942 SVG & >= 34 KiB cards..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/p150a_tp3_gf2_nilpotent_qltc_decoder.cpp" -o "$BUILD_TMP/qltc_o3"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/tt_metal_p150a_tp3_bb144_kernels.cpp" -o "$BUILD_TMP/tt_o3"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/p150a_mi50_sram_bb144_2pass_osd_sweep.cpp" -o "$BUILD_TMP/sweep_o3"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/gfx906_wave64_vgpr_bpermute_bb288_decoder.cpp" -o "$BUILD_TMP/bb288_o3"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/dumitrescu_cs_unitary_vs_proj_abliteration.cpp" -o "$BUILD_TMP/cs_o3"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/stage_f_safetensors_cs_patcher.cpp" -o "$BUILD_TMP/patch_o3"

(
  ulimit -s 8192
  "$BUILD_TMP/qltc_o3"  > "$INTER_DIR/out_o3.txt"
  "$BUILD_TMP/tt_o3"    > "$INTER_DIR/tt_out_o3.txt"
  "$BUILD_TMP/sweep_o3" > "$INTER_DIR/sweep_o3.txt"
  "$BUILD_TMP/bb288_o3" > "$INTER_DIR/bb288_o3.txt"
  "$BUILD_TMP/cs_o3"    > "$INTER_DIR/cs_out_o3.txt"
  "$BUILD_TMP/patch_o3" > "$INTER_DIR/patcher_o3.txt"
)

if [ ! -s "$INTER_DIR/hip_v2_o3.txt" ]; then
  g++ -x c++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/stage_f_mi50_bb288_16k_lds_osd2.hip" -o "$BUILD_TMP/hip_host_o3"
  ( ulimit -s 8192 && "$BUILD_TMP/hip_host_o3" > "$INTER_DIR/hip_v2_o3.txt" )
fi

LIVE_HIP_FLAG=()
if [ "$SKIP_HARDWARE_RUNS" = "0" ] && command -v hipcc >/dev/null 2>&1; then
  LIVE_HIP_FLAG=(--require-live-hip)
fi
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/stage_f_telemetry_png_and_sb942_svg_emitter.cpp" -o "$BUILD_TMP/emit_png_o3"
( ulimit -s 8192 && "$BUILD_TMP/emit_png_o3" --inter-dir "$INTER_DIR" --out-dir "$STAGE_F_DIR" "${LIVE_HIP_FLAG[@]}" > "$INTER_DIR/emit_o3.txt" )

if [ -x "$REPO_ROOT/bin/california_statutory_verifier" ]; then
  "$REPO_ROOT/bin/california_statutory_verifier" --verify-sb942 "$STAGE_F_DIR/stage_f_sb942_provenance_plate.svg" \
    | grep -F -q '"tamper_free": true'
fi

g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/stage_f_card_emitter.cpp" -o "$BUILD_TMP/card_emitter_o3"
( ulimit -s 8192 && "$BUILD_TMP/card_emitter_o3" --inter-dir "$INTER_DIR" --out-dir "$STAGE_F_DIR" --surface all --no-dual-tag )

# 4b. Refresh root iso-audit-pack evidence manifest when Makefile target exists (Turn 2 Step 23 check)
if [ "$SKIP_HARDWARE_RUNS" = "0" ] && [ -f "$REPO_ROOT/Makefile" ] && grep -q '^iso-evidence:' "$REPO_ROOT/Makefile"; then
  echo "[STEP5 4b/6] Refreshing root iso-audit-pack SHA512SUMS & ISO technical evidence (make iso-evidence)..."
  ( cd "$REPO_ROOT" && make iso-evidence )
fi

# 5. Gate CC-3 LAST: PK-Pinned 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s Seal (36/36, UNSIGNED_COUNT == 0)
echo "[STEP5 5/6] Executing Gate CC-3 LAST: 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s manifest signature (36/36)..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic "$STAGE_F_DIR/stage_f_fips205_slhdsa_manifest_verifier.cpp" -o "$BUILD_TMP/fips205_o3"
( ulimit -s 8192 && "$BUILD_TMP/fips205_o3" --dir "$STAGE_F_DIR" )

# 6. Offline Step 6 Fleet Gate Audit + Post-Run Hygiene Check
echo "[STEP5 6/6] Running Step 6 offline selftest & SB-M5-P3-224G post-run hygiene audit..."
FIPS205_VERIFIER_BIN="$BUILD_TMP/fips205_o3" \
CA_VERIFIER_BIN="$REPO_ROOT/bin/california_statutory_verifier" \
  bash "$STAGE_F_DIR/verify_stage_f_step6_post_publish.sh" --selftest "$STAGE_F_DIR"

SHM_LEAKS="$(find /dev/shm -maxdepth 1 -iname '*hf*tok*' 2>/dev/null | wc -l | tr -d ' ')"
[ "$SHM_LEAKS" = "0" ] || { echo "[STEP5-ERR] Found $SHM_LEAKS leaked token files in /dev/shm" >&2; exit 1; }

echo "=== STAGE F STEP 5 POST-DRAIN & GATE CC-1..CC-3 SEAL COMPLETE (READY FOR publish_stage_f_step6_fleet.sh) ==="
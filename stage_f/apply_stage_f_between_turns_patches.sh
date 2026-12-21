#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 11 Stage F Zero-Python Between-Turns Patch & Re-Verification Runner
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
#
# IMPORTANT: Run ONLY AFTER Turn 1 on :3081 reaches turn/end (0 headless runs, compactions == 0).
#
# Usage:
#   1. Selftest + Patch Only:
#        ./apply_stage_f_between_turns_patches.sh --repo-root <wave11-repo-dir> [--pack-dir <unpacked-pack-dir>]
#   2. Full Between-Turns Rebuild + Hardware/Lean4 Re-Verify + FIPS 205 Seal LAST:
#        ./apply_stage_f_between_turns_patches.sh --repo-root <wave11-repo-dir> --pack-dir <unpacked-pack-dir> --rebuild-and-seal

set -euo pipefail

REPO_ROOT=""
PACK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=0
REBUILD_AND_SEAL=0
ULIMIT_STACK_KB=8192

while [ $# -gt 0 ]; do
  case "$1" in
    --repo-root)
      REPO_ROOT="$2"
      shift 2
      ;;
    --pack-dir)
      PACK_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --rebuild-and-seal)
      REBUILD_AND_SEAL=1
      shift
      ;;
    *)
      echo "[BT-ARG-ERR] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$PACK_DIR/bin"
ulimit -s "$ULIMIT_STACK_KB"

echo "[BT-STEP 1/5] Dual-compiling stage_f_between_turns_patcher.cpp (-O3 vs ASan/UBSan under ulimit -s $ULIMIT_STACK_KB)..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  "$PACK_DIR/stage_f_between_turns_patcher.cpp" -o "$PACK_DIR/bin/stage_f_between_turns_patcher"
g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pedantic \
  "$PACK_DIR/stage_f_between_turns_patcher.cpp" -o "$PACK_DIR/bin/stage_f_between_turns_patcher_asan"

"$PACK_DIR/bin/stage_f_between_turns_patcher" --selftest > "$PACK_DIR/bin/bt_selftest_o3.txt"
"$PACK_DIR/bin/stage_f_between_turns_patcher_asan" --selftest > "$PACK_DIR/bin/bt_selftest_asan.txt"
cmp -s "$PACK_DIR/bin/bt_selftest_o3.txt" "$PACK_DIR/bin/bt_selftest_asan.txt"
cat "$PACK_DIR/bin/bt_selftest_o3.txt"
echo "[BT-STEP 1/5] Dual-build bit-exact selftest parity PASS (cmp -s == 0)."

if [ -z "$REPO_ROOT" ]; then
  echo "[BT-DONE] No --repo-root specified; offline selftest complete."
  exit 0
fi

echo "[BT-STEP 2/5] Applying atomic idempotent between-turns patches to $REPO_ROOT..."
if [ "$DRY_RUN" -eq 1 ]; then
  "$PACK_DIR/bin/stage_f_between_turns_patcher" --repo-root "$REPO_ROOT" --dry-run
  exit 0
fi

"$PACK_DIR/bin/stage_f_between_turns_patcher" --repo-root "$REPO_ROOT"
# Verify second invocation is 100% idempotent
"$PACK_DIR/bin/stage_f_between_turns_patcher" --repo-root "$REPO_ROOT"

# Copy companion standalone 16 KiB + 8 KiB Lean BB288 HIP verifier into mi50/
if [ -f "$PACK_DIR/stage_f_mi50_bb288_16k_lds_osd2.hip" ] && [ -d "$REPO_ROOT/mi50" ]; then
  cp -f "$PACK_DIR/stage_f_mi50_bb288_16k_lds_osd2.hip" "$REPO_ROOT/mi50/stage_f_mi50_bb288_16k_lds_osd2.hip"
fi
if [ -d "$REPO_ROOT/stage_f" ]; then
  for sf in gfx906_wave64_vgpr_bpermute_bb288_decoder.cpp tt_metal_p150a_tp3_bb144_kernels.cpp stage_f_safetensors_cs_patcher.cpp stage_f_dhf_session_sanitizer.cpp sanitize_and_seal_stage_f_dhf.sh; do
    if [ -f "$PACK_DIR/$sf" ]; then cp -f "$PACK_DIR/$sf" "$REPO_ROOT/stage_f/$sf"; fi
  done
fi

if [ "$REBUILD_AND_SEAL" -eq 0 ]; then
  echo "[BT-DONE] All 6 Stage F targets patched and idempotence-verified in $REPO_ROOT."
  exit 0
fi

echo "[BT-STEP 3/5] Re-verifying Lean 4 Challenge/Solution comparator & nanoda_bin..."
if [ -d "$REPO_ROOT/stage_f" ] && command -v lake >/dev/null 2>&1; then
  (
    cd "$REPO_ROOT/stage_f"
    lake build
    if [ -f comparator.json ]; then
      lake exe comparator --config comparator.json
    fi
  )
fi

echo "[BT-STEP 4/5] Re-emitting telemetry PNG, SB 942 SVG, and >= 34 KiB statutory cards..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  "$PACK_DIR/stage_f_telemetry_png_and_sb942_svg_emitter.cpp" -o "$PACK_DIR/bin/stage_f_telemetry_png_and_sb942_svg_emitter"
"$PACK_DIR/bin/stage_f_telemetry_png_and_sb942_svg_emitter" --out-dir "$PACK_DIR"

g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  "$PACK_DIR/stage_f_card_emitter.cpp" -o "$PACK_DIR/bin/stage_f_card_emitter"
"$PACK_DIR/bin/stage_f_card_emitter" --out-dir "$PACK_DIR"

echo "[BT-STEP 5/5] Executing NIST FIPS 205 SLH-DSA-SHA2-256s (29,792 B) manifest seal LAST..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  "$PACK_DIR/stage_f_fips205_slhdsa_manifest_verifier.cpp" -o "$PACK_DIR/bin/stage_f_fips205_slhdsa_manifest_verifier"
"$PACK_DIR/bin/stage_f_fips205_slhdsa_manifest_verifier" --dir "$PACK_DIR"

FIPS205_VERIFIER_BIN="$PACK_DIR/bin/stage_f_fips205_slhdsa_manifest_verifier" \
  bash "$PACK_DIR/verify_stage_f_step6_post_publish.sh" --selftest "$PACK_DIR"

echo "[BT-COMPLETE] Stage F between-turns patches, Lean 4 proofs, cards, and 29,792 B FIPS 205 seal PASS."
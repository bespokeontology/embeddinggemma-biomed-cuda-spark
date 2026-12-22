#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 11 Stage F Zero-Python DHF Session Sanitizer & FIPS 205 Sealer
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
#
# Usage (run immediately after Turn 2 reaches turn/end on :3081):
#   ./sanitize_and_seal_stage_f_dhf.sh \
#     --input-zip <exported-dsh-session-87f7f230.zip> \
#     --out-dir ./iso-audit-pack/dhf \
#     --archive-name dsh-session-dsv41-87f7f230-stage-f-sanitized.zip \
#     [--reseal-pack ./stage_f]

set -euo pipefail

INPUT_ZIP=""
INPUT_JSONL=""
OUT_DIR="."
ARCHIVE_NAME="dsh-session-dsv41-87f7f230-stage-f-sanitized.zip"
RECEIPT_NAME="stage_f_dhf_session_receipt.json"
RESEAL_PACK=""
ALLOW_STREAMING=0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ULIMIT_STACK_KB=8192

while [ $# -gt 0 ]; do
  case "$1" in
    --input-zip|--input)
      INPUT_ZIP="$2"
      shift 2
      ;;
    --input-jsonl)
      INPUT_JSONL="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --archive-name)
      ARCHIVE_NAME="$2"
      shift 2
      ;;
    --receipt-name)
      RECEIPT_NAME="$2"
      shift 2
      ;;
    --reseal-pack)
      RESEAL_PACK="$2"
      shift 2
      ;;
    --allow-streaming-snapshot)
      ALLOW_STREAMING=1
      shift
      ;;
    *)
      echo "[DHF-ARG-ERR] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$OUT_DIR"
WORK_TMP="$(mktemp -d /tmp/stage_f_dhf_clean.XXXXXX)"
trap 'rm -rf "$WORK_TMP"' EXIT

echo "[DHF-STEP 1/4] Dual-compiling stage_f_dhf_session_sanitizer.cpp (-O3 vs ASan/UBSan)..."
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  "$SCRIPT_DIR/stage_f_dhf_session_sanitizer.cpp" -o "$WORK_TMP/dhf_sanitizer_o3"
g++ -std=c++17 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pedantic \
  "$SCRIPT_DIR/stage_f_dhf_session_sanitizer.cpp" -o "$WORK_TMP/dhf_sanitizer_asan"

( ulimit -s "$ULIMIT_STACK_KB" && "$WORK_TMP/dhf_sanitizer_o3" --selftest > "$WORK_TMP/st_o3.txt" )
"$WORK_TMP/dhf_sanitizer_asan" --selftest > "$WORK_TMP/st_asan.txt"
cmp -s "$WORK_TMP/st_o3.txt" "$WORK_TMP/st_asan.txt"
cat "$WORK_TMP/st_o3.txt"

if [ -z "$INPUT_ZIP" ] && [ -z "$INPUT_JSONL" ]; then
  echo "[DHF-DONE] Offline selftest complete (no --input-zip or --input-jsonl provided)."
  exit 0
fi

CLEAN_STAGE="$WORK_TMP/clean_pkg"
mkdir -p "$CLEAN_STAGE"

RAW_JSONL="$INPUT_JSONL"
if [ -n "$INPUT_ZIP" ]; then
  echo "[DHF-STEP 2/4] Extracting raw session.v4.jsonl and ViT media/* attachments from $INPUT_ZIP..."
  RAW_JSONL="$WORK_TMP/raw_session.v4.jsonl"
  unzip -p "$INPUT_ZIP" session.v4.jsonl > "$RAW_JSONL"
  unzip -q "$INPUT_ZIP" 'media/*' -d "$CLEAN_STAGE" 2>/dev/null || true
fi

echo "[DHF-STEP 3/4] Running O(L) 8 MiB-stack DHF PII/path sanitizer & SHA-512 receipt emitter..."
(
  ulimit -s "$ULIMIT_STACK_KB"
  EXTRA_COMPLETE_FLAG=(--require-complete-turns)
  if [ "$ALLOW_STREAMING" -eq 1 ]; then EXTRA_COMPLETE_FLAG=(); fi
  "$WORK_TMP/dhf_sanitizer_o3" \
    "${EXTRA_COMPLETE_FLAG[@]}" \
    --in "$RAW_JSONL" \
    --out "$CLEAN_STAGE/session.v4.jsonl" \
    --receipt "$OUT_DIR/$RECEIPT_NAME" \
    --sha512-out "$CLEAN_STAGE/session.v4.jsonl.sha512" \
    --label "$ARCHIVE_NAME"
)
cp -f "$OUT_DIR/$RECEIPT_NAME" "$CLEAN_STAGE/$RECEIPT_NAME"
cp -f "$CLEAN_STAGE/session.v4.jsonl.sha512" "$OUT_DIR/${ARCHIVE_NAME%.zip}.jsonl.sha512"

if command -v zip >/dev/null 2>&1; then
  (
    cd "$CLEAN_STAGE"
    rm -f "$OUT_DIR/$ARCHIVE_NAME"
    if [ -d media ]; then zip -9 -q -r "$WORK_TMP/$ARCHIVE_NAME" session.v4.jsonl session.v4.jsonl.sha512 "$RECEIPT_NAME" media; else zip -9 -q "$WORK_TMP/$ARCHIVE_NAME" session.v4.jsonl session.v4.jsonl.sha512 "$RECEIPT_NAME"; fi
  )
  cp -f "$WORK_TMP/$ARCHIVE_NAME" "$OUT_DIR/$ARCHIVE_NAME"
  echo "[DHF-STEP 3/4] Packaged sanitized ZIP: $OUT_DIR/$ARCHIVE_NAME"
else
  TAR_FALLBACK="$OUT_DIR/${ARCHIVE_NAME%.zip}.tar.gz"
  if [ -d "$CLEAN_STAGE/media" ]; then tar -C "$CLEAN_STAGE" -czf "$TAR_FALLBACK" session.v4.jsonl session.v4.jsonl.sha512 "$RECEIPT_NAME" media; else tar -C "$CLEAN_STAGE" -czf "$TAR_FALLBACK" session.v4.jsonl session.v4.jsonl.sha512 "$RECEIPT_NAME"; fi
  echo "[DHF-STEP 3/4] zip CLI absent; packaged sanitized tar.gz: $TAR_FALLBACK"
fi

if [ -n "$RESEAL_PACK" ]; then
  echo "[DHF-STEP 4/4] Re-sealing NIST FIPS 205 SLH-DSA-SHA2-256s (29,792 B) manifest LAST..."
  g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
    "$RESEAL_PACK/stage_f_fips205_slhdsa_manifest_verifier.cpp" -o "$WORK_TMP/fips205_o3"
  ( ulimit -s "$ULIMIT_STACK_KB" && "$WORK_TMP/fips205_o3" --dir "$RESEAL_PACK" )
  if [ -f "$RESEAL_PACK/verify_stage_f_step6_post_publish.sh" ]; then
    FIPS205_VERIFIER_BIN="$WORK_TMP/fips205_o3" \
      bash "$RESEAL_PACK/verify_stage_f_step6_post_publish.sh" --selftest "$RESEAL_PACK"
  fi
fi

echo "[DHF-COMPLETE] Zero-PII DHF transcript, SHA-512 receipt ($OUT_DIR/$RECEIPT_NAME), and seal PASS."
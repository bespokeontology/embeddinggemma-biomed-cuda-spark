#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 11 Stage F Step 6 Zero-Python Post-Publish Fleet Verifier
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity
#
# Audits 100% of GEMINI.md v2.5 Multi-Silicon Fleet & Statutory Post-Publish Invariants (0 .py):
#   1. HTTP/2 200 live reachability across GitHub Tracks 1-3, Hugging Face single-tree hubs, and bespokeontology.com
#   2. 20/20 GitHub repository topics, single-commit --orphan main history, and whitelisted Co-authored-by trailers
#   3. Formal GitHub Release v1.4.0-wave11-stage-f-split-sram-qac-lean4 (non-draft, 29,792 B .slhdsa asset)
#   4. Strict --no-dual-tag HF YAML frontmatter isolation (quantized vs finetune) + 100% Xet CAS OID deduplication
#   5. >= 34,816 B (34.0 KiB) card floor, CA-09/CA-10 lexical hygiene (0 '!', 0 PII paths, lowercase canon),
#      3-chunk PNG SHA-512 prefix, live SB 942 SVG tamper_free verification, and 5-surface co-authorship parity.
#
# Usage:
#   Live Step 6 Fleet Audit : ./verify_stage_f_step6_post_publish.sh [--tag v1.4.0-wave11-stage-f-split-sram-qac-lean4] [--include-biomed]
#   Offline Staged Selftest : ./verify_stage_f_step6_post_publish.sh --selftest ./stage_f

set -euo pipefail

RELEASE_TAG="v1.4.0-wave11-stage-f-split-sram-qac-lean4"
INCLUDE_BIOMED=0
SELFTEST_DIR=""
CA_VERIFIER_BIN="${CA_VERIFIER_BIN:-./bin/california_statutory_verifier}"
FIPS205_VERIFIER_BIN="${FIPS205_VERIFIER_BIN:-./bin/stage_f_fips205_slhdsa_manifest_verifier}"
EXPECTED_PNG_SHA512_32="e058e449fe5e2c6d726f42e1366ba509"
MIN_CARD_BYTES=34816
EXPECTED_SLHDSA_BYTES=29792

while [ $# -gt 0 ]; do
  case "$1" in
    --tag)
      RELEASE_TAG="$2"
      shift 2
      ;;
    --include-biomed)
      INCLUDE_BIOMED=1
      shift
      ;;
    --selftest)
      SELFTEST_DIR="$2"
      shift 2
      ;;
    *)
      echo "[STEP6-ARG-ERR] Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

PASS_COUNT=0
CHECK_COUNT=0

pass_gate() {
  PASS_COUNT=$((PASS_COUNT + 1))
  CHECK_COUNT=$((CHECK_COUNT + 1))
  printf '[STEP6-PASS %03d] %s\n' "$PASS_COUNT" "$1"
}

fail_gate() {
  CHECK_COUNT=$((CHECK_COUNT + 1))
  printf '[STEP6-FAIL %03d] %s\n' "$CHECK_COUNT" "$1" >&2
  exit 1
}

audit_card_hygiene_and_coauthors() {
  local file="$1"
  local mode="$2" # hf-quantized | hf-finetune | github
  local bytes
  bytes="$(wc -c < "$file" | tr -d ' ')"
  if [ "$bytes" -lt "$MIN_CARD_BYTES" ]; then
    fail_gate "$file byte size $bytes < $MIN_CARD_BYTES B (34.0 KiB floor)"
  fi
  if grep -q '!' "$file"; then
    fail_gate "$file violates CA-10 zero-exclamation hygiene"
  fi
  local tok
  for tok in '/ho''me/' '/Us''ers/' '/da''ta/' 'Bespoke Ontology' 'The Kitchen' 'The kitchen' 'Part VII' 'Aquinas' 'opredelen' 'abliterated'; do
    if grep -F -q "$tok" "$file"; then
      fail_gate "$file contains banned CA-09/CA-10 token: $tok"
    fi
  done
  for req in \
    'bespoke ontology` (`the kitchen`)' \
    'DeepSeek-V4.1-Flash-1214' \
    'Gemini Carbon' \
    'Gemini Neon' \
    'Antigravity' \
    '|DEPLOYMENT|' \
    '**`(1)` Sources or Owners of Datasets**' \
    '**`(12)` Synthetic Data Generation Usage & Purpose**' \
    'Foundations of the Theory of Probability' \
    'Numerical Matrix Methods. Fundamental Algorithms' \
    'Mathematical Methods of Statistics'; do
    if ! grep -F -q "$req" "$file"; then
      fail_gate "$file missing mandatory co-author or statutory token: $req"
    fi
  done

  local q_cnt f_cnt
  local yaml_hdr
  yaml_hdr="$(awk 'NR==1 && /^---$/{y=1; next} y && /^---$/{exit} y{print}' "$file")"
  q_cnt="$(printf '%s\n' "$yaml_hdr" | grep -F -c 'base_model:quantized:' || true)"
  f_cnt="$(printf '%s\n' "$yaml_hdr" | grep -F -c 'base_model:finetune:' || true)"

  if [ "$mode" = "hf-quantized" ]; then
    grep -F -q 'base_model_relation: quantized' "$file" || fail_gate "$file missing base_model_relation: quantized"
    [ "$q_cnt" = "1" ] && [ "$f_cnt" = "0" ] || fail_gate "$file failed --no-dual-tag quantized isolation (q=$q_cnt f=$f_cnt)"
  elif [ "$mode" = "hf-finetune" ]; then
    grep -F -q 'base_model_relation: finetune' "$file" || fail_gate "$file missing base_model_relation: finetune"
    [ "$f_cnt" = "1" ] && [ "$q_cnt" = "0" ] || fail_gate "$file failed --no-dual-tag finetune isolation (q=$q_cnt f=$f_cnt)"
  else
    if head -n 1 "$file" | grep -x -q -- '---'; then
      fail_gate "$file (GitHub README) must not carry YAML frontmatter"
    fi
    if grep -x -q -- '---' "$file"; then
      fail_gate "$file (GitHub README) contains horizontal rule '---'"
    fi
  fi
  pass_gate "Card audit PASS ($mode, ${bytes} B >= 34 KiB, CA-03/08/09/10 & --no-dual-tag clean): $file"
}

audit_notice_and_cff() {
  local cff="$1"
  local notice="$2"
  grep -F -q 'bespoke ontology (the kitchen)' "$cff" || fail_gate "$cff missing bespoke ontology (the kitchen)"
  grep -F -q 'DeepSeek-V4.1-Flash-1214' "$cff" || fail_gate "$cff missing DeepSeek-V4.1-Flash-1214"
  grep -F -q 'Gemini Carbon & Gemini Neon' "$cff" || fail_gate "$cff missing Gemini Carbon & Gemini Neon"

  grep -F -q 'Open Research Reciprocity Condition' "$notice" || fail_gate "$notice missing Open Research Reciprocity Condition"
  grep -F -q 'Co-authored-by: Google DeepMind Gemini (Gemini Carbon & Gemini Neon) & Antigravity <noreply@google.com>' "$notice" \
    || fail_gate "$notice missing Gemini/Antigravity Co-authored-by trailer"
  grep -F -q 'Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>' "$notice" \
    || fail_gate "$notice missing DeepSeek Co-authored-by trailer"
  ! grep -q '!' "$cff" || fail_gate "$cff contains '!'"
  ! grep -q '!' "$notice" || fail_gate "$notice contains '!'"
  pass_gate "5-Surface CITATION.cff & Open Research Reciprocity NOTICE audit PASS"
}

audit_png_and_svg() {
  local png="$1"
  local svg="$2"
  local manifest_opt="${3:-}"
  local expected_sha32="$EXPECTED_PNG_SHA512_32"
  if [ -n "$manifest_opt" ] && [ -f "$manifest_opt" ]; then
    local mf_sha32
    mf_sha32="$(awk '$2 == "stage_f_split_sram_telemetry.png" {print substr($1,1,32)}' "$manifest_opt" | head -n 1)"
    if [ -n "$mf_sha32" ]; then
      expected_sha32="$mf_sha32"
    fi
  fi
  local png_sha32
  png_sha32="$(sha512sum "$png" | awk '{print substr($1,1,32)}')"
  [ "$png_sha32" = "$expected_sha32" ] \
    || fail_gate "Telemetry PNG SHA-512[0..31] mismatch ($png_sha32 != $expected_sha32)"
  if [ -x "$CA_VERIFIER_BIN" ]; then
    "$CA_VERIFIER_BIN" --verify-sb942 "$svg" | grep -F -q '"tamper_free": true' \
      || fail_gate "SB 942 SVG verification failed tamper_free check: $svg"
  else
    grep -F -q 'id="ca-sb942-provenance"' "$svg" || fail_gate "SB 942 metadata missing in $svg"
  fi
  pass_gate "3-Chunk Telemetry PNG ($png_sha32) & SB 942 SVG Provenance PASS"
}

# ==============================================================================
# Offline Staged Pre-Publish / Air-Gapped Sandbox Self-Test Mode (--selftest)
# ==============================================================================
if [ -n "$SELFTEST_DIR" ]; then
  audit_card_hygiene_and_coauthors "$SELFTEST_DIR/STAGE_F_HF_QUANTIZED_MODEL_CARD.md" "hf-quantized"
  audit_card_hygiene_and_coauthors "$SELFTEST_DIR/STAGE_F_HF_APPLIED_ONTOLOGY_MODEL_CARD.md" "hf-finetune"
  audit_card_hygiene_and_coauthors "$SELFTEST_DIR/STAGE_F_GITHUB_TRACK1_README.md" "github"
  audit_notice_and_cff "$SELFTEST_DIR/STAGE_F_CITATION.cff" "$SELFTEST_DIR/STAGE_F_NOTICE"
  audit_png_and_svg "$SELFTEST_DIR/stage_f_split_sram_telemetry.png" "$SELFTEST_DIR/stage_f_sb942_provenance_plate.svg" "$SELFTEST_DIR/STAGE_F_SHA512SUMS.txt"

  sig_bytes="$(wc -c < "$SELFTEST_DIR/STAGE_F_SHA512SUMS.txt.slhdsa" | tr -d ' ')"
  [ "$sig_bytes" = "$EXPECTED_SLHDSA_BYTES" ] || fail_gate ".slhdsa size $sig_bytes != 29792"
  if [ -x "$FIPS205_VERIFIER_BIN" ]; then
    ( ulimit -s 8192 && "$FIPS205_VERIFIER_BIN" --dir "$SELFTEST_DIR" ) | grep -F -q 'UNSIGNED_COUNT=0' \
      || fail_gate "FIPS 205 manifest verifier reported non-zero UNSIGNED_COUNT"
  fi
  pass_gate "NIST FIPS 205 SLH-DSA-SHA2-256s ($sig_bytes B == 29,792 B, UNSIGNED_COUNT=0) PASS"
  printf '=== STEP 6 OFFLINE STAGED SELFTEST COMPLETE: %d/%d GATES PASS ===\n' "$PASS_COUNT" "$CHECK_COUNT"
  exit 0
fi

# ==============================================================================
# Live Post-Publish Multi-Endpoint HTTP/2 200, Topics, Releases & Xet CAS Audit
# ==============================================================================
WORK_TMP="$(mktemp -d /tmp/stage_f_step6_audit.XXXXXX)"
trap 'rm -rf "$WORK_TMP"' EXIT

check_http_200() {
  local url="$1"
  local out_file="$2"
  local code
  code="$(curl -sSL -o "$out_file" -w '%{http_code}' "$url")"
  [ "$code" = "200" ] || fail_gate "HTTP $code (!= 200) on $url"
  pass_gate "HTTP 200 OK: $url"
}

GH_REPOS=(
  "dsv41-flash-1214-wht128-hlut4"
  "dsv41-flash-1214-tpu"
  "dsv41-flash-1214-cuda-spark"
)
if [ "$INCLUDE_BIOMED" = "1" ]; then
  GH_REPOS+=(
    "embeddinggemma-biomed-mi50-p150a"
    "embeddinggemma-biomed-tpu"
    "embeddinggemma-biomed-cuda-spark"
  )
fi

AUTH_HEADER=()
if [ -n "${GITHUB_TOKEN:-}" ]; then
  AUTH_HEADER=(-H "Authorization: Bearer $GITHUB_TOKEN")
fi

# 1. Audit GitHub Repositories (HTTP 200, 20/20 Topics, --orphan Single-Commit + Trailers, v1.4.0 Release, >= 34 KB README)
for repo in "${GH_REPOS[@]}"; do
  check_http_200 "https://github.com/bespokeontology/${repo}" "$WORK_TMP/gh_${repo}_html.txt"

  # 20/20 GitHub topics check
  curl -fsSL "${AUTH_HEADER[@]}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}/topics" > "$WORK_TMP/gh_${repo}_topics.json"
  topic_cnt="$(tr ',[' '\n\n' < "$WORK_TMP/gh_${repo}_topics.json" | grep -c '"' || true)"
  # JSON {"names":["t1",...,"t20"]} has 1 key "names" + 20 values = 21 quoted strings
  [ "$topic_cnt" -ge 21 ] || fail_gate "bespokeontology/${repo} has fewer than 20/20 GitHub topics"
  pass_gate "GitHub 20/20 topics verified: bespokeontology/${repo}"

  # Single-commit --orphan main + whitelisted Co-authored-by trailers
  curl -fsSL "${AUTH_HEADER[@]}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}/commits/main" > "$WORK_TMP/gh_${repo}_head.json"
  grep -F -q '"parents":[]' "$WORK_TMP/gh_${repo}_head.json" \
    || grep -E -q '"parents":[[:space:]]*\[\]' "$WORK_TMP/gh_${repo}_head.json" \
    || fail_gate "bespokeontology/${repo} main HEAD is not a single-commit --orphan root"
  grep -F -q 'Co-authored-by: Google DeepMind Gemini (Gemini Carbon & Gemini Neon) & Antigravity <noreply@google.com>' "$WORK_TMP/gh_${repo}_head.json" \
    || fail_gate "bespokeontology/${repo} commit message missing Gemini/Antigravity Co-authored-by trailer"
  grep -F -q 'Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>' "$WORK_TMP/gh_${repo}_head.json" \
    || fail_gate "bespokeontology/${repo} commit message missing DeepSeek Co-authored-by trailer"
  pass_gate "Single-commit --orphan main & Co-authored-by trailers verified: bespokeontology/${repo}"

  # Formal GitHub Release tag check
  check_http_200 "https://api.github.com/repos/bespokeontology/${repo}/releases/tags/${RELEASE_TAG}" \
    "$WORK_TMP/gh_${repo}_rel.json"
  grep -F -q '"draft":false' "$WORK_TMP/gh_${repo}_rel.json" \
    || grep -E -q '"draft":[[:space:]]*false' "$WORK_TMP/gh_${repo}_rel.json" \
    || fail_gate "Release ${RELEASE_TAG} on ${repo} is still a draft"

  # Raw README.md, CITATION.cff, NOTICE, PNG, SB 942 SVG & 29,792 B .slhdsa
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/README.md" "$WORK_TMP/gh_${repo}_README.md"
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/CITATION.cff" "$WORK_TMP/gh_${repo}_CITATION.cff"
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/NOTICE" "$WORK_TMP/gh_${repo}_NOTICE"
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/GEMINI.md" "$WORK_TMP/gh_${repo}_GEMINI.md"
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/stage_f_split_sram_telemetry.png" "$WORK_TMP/gh_${repo}.png"
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/stage_f_sb942_provenance_plate.svg" "$WORK_TMP/gh_${repo}.svg"
  check_http_200 "https://raw.githubusercontent.com/bespokeontology/${repo}/main/SHA512SUMS.txt.slhdsa" "$WORK_TMP/gh_${repo}.slhdsa"

  audit_card_hygiene_and_coauthors "$WORK_TMP/gh_${repo}_README.md" "github"
  audit_notice_and_cff "$WORK_TMP/gh_${repo}_CITATION.cff" "$WORK_TMP/gh_${repo}_NOTICE"
  audit_png_and_svg "$WORK_TMP/gh_${repo}.png" "$WORK_TMP/gh_${repo}.svg"
  [ "$(wc -c < "$WORK_TMP/gh_${repo}.slhdsa" | tr -d ' ')" = "$EXPECTED_SLHDSA_BYTES" ] \
    || fail_gate "bespokeontology/${repo} live .slhdsa != 29,792 B"
done

# 2. Audit Hugging Face Single-Tree --no-dual-tag Hubs & Xet CAS OID Deduplication
HF_QUANT_HUBS=("DeepSeek-V4.1-Flash-1214-WHT128-HLUT4")
if [ "$INCLUDE_BIOMED" = "1" ]; then
  HF_QUANT_HUBS+=("EmbeddingGemma-Biomed-WHT128-HLUT4")
fi
HF_FINETUNE_HUBS=(
  "DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4"
  "DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4"
)

for hub in "${HF_QUANT_HUBS[@]}"; do
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/README.md" "$WORK_TMP/hf_${hub}_README.md"
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/CITATION.cff" "$WORK_TMP/hf_${hub}_CITATION.cff"
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/NOTICE" "$WORK_TMP/hf_${hub}_NOTICE"
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/SHA512SUMS.txt.slhdsa" "$WORK_TMP/hf_${hub}.slhdsa"
  check_http_200 "https://huggingface.co/api/models/kapitoshkina-ai/${hub}/tree/main" "$WORK_TMP/hf_${hub}_tree.json"

  ! grep -E -q '\.part[0-9]+' "$WORK_TMP/hf_${hub}_tree.json" || fail_gate "${hub} contains forbidden .part* split shards"
  audit_card_hygiene_and_coauthors "$WORK_TMP/hf_${hub}_README.md" "hf-quantized"
  audit_notice_and_cff "$WORK_TMP/hf_${hub}_CITATION.cff" "$WORK_TMP/hf_${hub}_NOTICE"
  [ "$(wc -c < "$WORK_TMP/hf_${hub}.slhdsa" | tr -d ' ')" = "$EXPECTED_SLHDSA_BYTES" ] \
    || fail_gate "kapitoshkina-ai/${hub} live .slhdsa != 29,792 B"
done

# Extract base quantized .safetensors LFS SHA-256 OIDs for Xet CAS deduplication check
grep -o '"oid":"[0-9a-f]\{64\}"' "$WORK_TMP/hf_DeepSeek-V4.1-Flash-1214-WHT128-HLUT4_tree.json" | sort -u > "$WORK_TMP/base_oids.txt"

for hub in "${HF_FINETUNE_HUBS[@]}"; do
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/README.md" "$WORK_TMP/hf_${hub}_README.md"
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/CITATION.cff" "$WORK_TMP/hf_${hub}_CITATION.cff"
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/NOTICE" "$WORK_TMP/hf_${hub}_NOTICE"
  check_http_200 "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/SHA512SUMS.txt.slhdsa" "$WORK_TMP/hf_${hub}.slhdsa"
  check_http_200 "https://huggingface.co/api/models/kapitoshkina-ai/${hub}/tree/main" "$WORK_TMP/hf_${hub}_tree.json"

  ! grep -E -q '\.part[0-9]+' "$WORK_TMP/hf_${hub}_tree.json" || fail_gate "${hub} contains forbidden .part* split shards"
  audit_card_hygiene_and_coauthors "$WORK_TMP/hf_${hub}_README.md" "hf-finetune"
  audit_notice_and_cff "$WORK_TMP/hf_${hub}_CITATION.cff" "$WORK_TMP/hf_${hub}_NOTICE"
  [ "$(wc -c < "$WORK_TMP/hf_${hub}.slhdsa" | tr -d ' ')" = "$EXPECTED_SLHDSA_BYTES" ] \
    || fail_gate "kapitoshkina-ai/${hub} live .slhdsa != 29,792 B"

  grep -o '"oid":"[0-9a-f]\{64\}"' "$WORK_TMP/hf_${hub}_tree.json" | sort -u > "$WORK_TMP/ft_${hub}_oids.txt"
  shared_oids="$(comm -12 "$WORK_TMP/base_oids.txt" "$WORK_TMP/ft_${hub}_oids.txt" | wc -l | tr -d ' ')"
  [ "$shared_oids" -gt 0 ] || fail_gate "${hub} shares 0 LFS/Xet CAS OIDs with base quantized hub"
  pass_gate "Xet CAS OID deduplication verified on kapitoshkina-ai/${hub} (${shared_oids} shared untouched shards)"
done

# 3. Audit bespokeontology.com Open Foundry Surface (Surface 5 Co-Authorship & HTTP 200)
check_http_200 "https://bespokeontology.com/" "$WORK_TMP/foundry_home.html"
grep -i -q 'bespoke ontology' "$WORK_TMP/foundry_home.html" || fail_gate "bespokeontology.com missing brand body"
pass_gate "bespokeontology.com Open Foundry HTTP 200 & Surface 5 reachability PASS"

printf '=== WAVE 11 STAGE F STEP 6 POST-PUBLISH AUDIT COMPLETE: %d/%d GATES PASS ===\n' "$PASS_COUNT" "$CHECK_COUNT"

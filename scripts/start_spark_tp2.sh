#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Track 3 launcher for the embeddinggemma-biomed loopback embedding daemon on
# 2x DGX Spark GB10 (aarch64, sm_121a) or 2x RTX PRO 6000 Blackwell (x86_64, sm_120).
#
# Scope note: this release is a single-process loopback daemon per node. RANK/TP are recorded for
# fleet launch parity; cross-node tensor-parallel collectives are not part of the Track 3
# kernel-substrate release. The script never runs an accelerator during local verification;
# EG_DRY_RUN=1 (or --dry-run) prints the exact launch line and exits without starting anything.
#
# Spot teardown: the daemon arms its own 180-minute watchdog, and this script adds a shell-side
# watchdog. Both send SIGTERM and allow a 15-second graceful drain. SIGKILL is never used.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${REPO_ROOT}/bin/eg_cuda_spark_fe"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8058}"
WEIGHT_ROOT="${WEIGHT_ROOT:-${REPO_ROOT}/checkpoints/active}"
SAFETENSORS="${SAFETENSORS:-}"
CANONICAL_GENES="${CANONICAL_GENES:-${REPO_ROOT}/fixtures/canonical_genes.tsv}"
DEVICE="${DEVICE:-0}"
BACKEND="${BACKEND:-cuda_auto}"
WATCHDOG_MIN="${WATCHDOG_MIN:-180}"
PIDFILE="${PIDFILE:-${REPO_ROOT}/run/eg_cuda_spark_fe.pid}"
RANK="${RANK:-0}"
TP="${TP:-2}"
DRY_RUN="${EG_DRY_RUN:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --weight-root) WEIGHT_ROOT="$2"; shift 2 ;;
    --safetensors) SAFETENSORS="$2"; shift 2 ;;
    --canonical-genes) CANONICAL_GENES="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --watchdog-min) WATCHDOG_MIN="$2"; shift 2 ;;
    --pidfile) PIDFILE="$2"; shift 2 ;;
    --rank) RANK="$2"; shift 2 ;;
    --tp) TP="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$HOST" in
  127.0.0.1) ;;
  *) echo "[SPARK-TP2] REFUSED: HOST must be 127.0.0.1 loopback" >&2; exit 2 ;;
esac

if [[ ! "$WATCHDOG_MIN" =~ ^[0-9]+$ ]] || [[ "$WATCHDOG_MIN" -lt 1 ]] || [[ "$WATCHDOG_MIN" -gt 180 ]]; then
  echo "[SPARK-TP2] REFUSED: --watchdog-min must be an integer in 1..180" >&2
  exit 2
fi

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || [[ "$PORT" -lt 1 ]] || [[ "$PORT" -gt 65535 ]]; then
  echo "[SPARK-TP2] REFUSED: --port must be an integer in 1..65535" >&2
  exit 2
fi

ARGS=(--host "$HOST" --port "$PORT" --backend "$BACKEND" --device "$DEVICE"
      --weight-root "$WEIGHT_ROOT" --canonical-genes "$CANONICAL_GENES"
      --spot-watchdog-min "$WATCHDOG_MIN")
if [[ -n "$SAFETENSORS" ]]; then
  ARGS+=(--safetensors "$SAFETENSORS")
fi

echo "[SPARK-TP2] rank=${RANK}/${TP} host_arch=$(uname -m) backend=${BACKEND} device=${DEVICE} host=${HOST}:${PORT} watchdog=${WATCHDOG_MIN}min (SIGTERM drain only, never SIGKILL)"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[SPARK-TP2] DRY-RUN: ${BIN} ${ARGS[*]}"
  exit 0
fi

if [[ ! -x "$BIN" ]]; then
  echo "[SPARK-TP2] missing ${BIN}; build with 'make cuda' on a CUDA 13.0 host" >&2
  exit 2
fi

mkdir -p "$(dirname "$PIDFILE")"
"$BIN" "${ARGS[@]}" &
FE_PID=$!
echo "$FE_PID" > "$PIDFILE"

# Shell-side Spot watchdog, defense in depth beside the in-daemon watchdog.
(
  sleep $((WATCHDOG_MIN * 60))
  if kill -0 "$FE_PID" 2>/dev/null; then
    echo "[SPARK-WATCHDOG] ${WATCHDOG_MIN}-minute limit reached; sending SIGTERM to ${FE_PID}" >&2
    kill -TERM "$FE_PID" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$FE_PID" 2>/dev/null || exit 0
      sleep 1
    done
    echo "[SPARK-WATCHDOG] drain window elapsed; process still alive; refusing SIGKILL" >&2
  fi
) &
WD_PID=$!

cleanup() {
  trap - EXIT INT TERM
  kill -TERM "$WD_PID" 2>/dev/null || true
  if kill -0 "$FE_PID" 2>/dev/null; then
    echo "[SPARK-TP2] shutdown requested; SIGTERM -> ${FE_PID}" >&2
    kill -TERM "$FE_PID" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$FE_PID" 2>/dev/null || break
      sleep 1
    done
  fi
  wait "$FE_PID" 2>/dev/null || true
  rm -f "$PIDFILE"
}
trap cleanup EXIT INT TERM
wait "$FE_PID"

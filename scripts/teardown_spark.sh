#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Graceful teardown for the Track 3 embeddinggemma-biomed loopback daemon.
# Order of operations:
#   1. optional POST /v1/shutdown on 127.0.0.1 (curl, if installed)
#   2. SIGTERM to the daemon PID (from --pid, --pidfile, or a unique process match)
#   3. wait up to 15 seconds for the active-connection drain and exit
#   4. if the process is still alive after the drain window, report and return non-zero
# SIGKILL is never sent. No accelerator command is executed by this script.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${REPO_ROOT}/bin/eg_cuda_spark_fe"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8058}"
PIDFILE="${PIDFILE:-${REPO_ROOT}/run/eg_cuda_spark_fe.pid}"
TARGET_PID="${TARGET_PID:-}"
WAIT_SEC="${WAIT_SEC:-15}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --pid) TARGET_PID="$2"; shift 2 ;;
    --pidfile) PIDFILE="$2"; shift 2 ;;
    --wait) WAIT_SEC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$HOST" in
  127.0.0.1) ;;
  *) echo "[TEARDOWN] REFUSED: HOST must be 127.0.0.1 loopback" >&2; exit 2 ;;
esac

if [[ -z "$TARGET_PID" && -f "$PIDFILE" ]]; then
  TARGET_PID="$(tr -d '[:space:]' < "$PIDFILE")"
fi
if [[ -z "$TARGET_PID" ]]; then
  TARGET_PID="$(pgrep -f "${BIN}" | head -n 1 || true)"
fi
if [[ -z "$TARGET_PID" ]]; then
  echo "[TEARDOWN] no daemon PID found (checked --pid, ${PIDFILE}, and process match)" >&2
  exit 0
fi
if [[ ! "$TARGET_PID" =~ ^[0-9]+$ ]]; then
  echo "[TEARDOWN] REFUSED: PID is not numeric: ${TARGET_PID}" >&2
  exit 2
fi

if ! kill -0 "$TARGET_PID" 2>/dev/null; then
  echo "[TEARDOWN] process ${TARGET_PID} is not running; removing stale pidfile"
  rm -f "$PIDFILE"
  exit 0
fi

if command -v curl >/dev/null 2>&1; then
  echo "[TEARDOWN] POST http://${HOST}:${PORT}/v1/shutdown -> pid ${TARGET_PID}"
  curl -fsS --max-time 5 -X POST "http://${HOST}:${PORT}/v1/shutdown" >/dev/null 2>&1 || true
fi

if kill -0 "$TARGET_PID" 2>/dev/null; then
  echo "[TEARDOWN] sending SIGTERM to ${TARGET_PID}; drain window ${WAIT_SEC}s; SIGKILL=0"
  kill -TERM "$TARGET_PID" 2>/dev/null || true
fi

for _ in $(seq 1 "$WAIT_SEC"); do
  if ! kill -0 "$TARGET_PID" 2>/dev/null; then
    echo "[TEARDOWN] process ${TARGET_PID} exited cleanly"
    rm -f "$PIDFILE"
    exit 0
  fi
  sleep 1
done

echo "[TEARDOWN] process ${TARGET_PID} still alive after ${WAIT_SEC}s; refusing SIGKILL" >&2
exit 1

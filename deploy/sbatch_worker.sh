#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export BENCH_RUNTIME="${BENCH_RUNTIME:-$SCRIPT_DIR/runtime.yaml}"
export BENCH_NO_GIT=1

remaining_budget() {
  local end="$1" now
  if [ -n "${SLURM_JOB_END_TIME:-}" ]; then
    end="$SLURM_JOB_END_TIME"
  fi
  now="$(date +%s)"
  printf '%s' "$((end - now - 300))"
}

read_key() {
  local file="$1" key="$2" value=""
  value="$(grep -E "^${key}:" "$file" | head -1 | sed -E 's/^[^:]+:[[:space:]]*"?([^"]*)"?/\1/' || true)"
  if [ -z "$value" ]; then
    echo "error: missing key '$key' in $file" >&2
    return 1
  fi
  printf '%s' "$value"
}

CHILD_PID=""
SERVER_PID=""

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    kill -TERM "-$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}

on_term() {
  if [ -n "$CHILD_PID" ]; then
    kill -TERM "-$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  stop_server
  exit 143
}

start_server() {
  local py="$1" profile_path="$2" work="$3"
  mkdir -p "$work/logs"
  setsid nohup "$py" -c '
import signal
import sys
import time
from pathlib import Path

from bench_harness.common import watchdog


def _stop(signum, frame):
    raise SystemExit(0)


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
profile = watchdog.load_profile(Path(sys.argv[1]))
watchdog.ensure_server_for_profile(profile)
while True:
    time.sleep(3600)
' "$profile_path" >> "$work/logs/server.log" 2>&1 &
  SERVER_PID=$!
  printf '%s' "$SERVER_PID" > "$work/logs/server.pid"
  echo "sbatch worker: server holder pid $SERVER_PID (profile $profile_path)"
}

main() {
  local fallback_seconds=3600 profile="" server_profile=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --profile=*) profile="${1#--profile=}"; shift ;;
      --profile) profile="$2"; shift 2 ;;
      --server-profile=*) server_profile="${1#--server-profile=}"; shift ;;
      --server-profile) server_profile="$2"; shift 2 ;;
      *) fallback_seconds="$1"; shift ;;
    esac
  done
  local runtime_file="$BENCH_RUNTIME"
  if [ ! -f "$runtime_file" ]; then
    echo "error: runtime config not found: $runtime_file" >&2
    echo "copy deploy/runtime.yaml.example to deploy/runtime.yaml or set BENCH_RUNTIME" >&2
    exit 2
  fi
  local work bench_root py bench_py
  work="$(read_key "$runtime_file" work)"
  bench_root="$(read_key "$runtime_file" bench_root)"
  py="$(read_key "$runtime_file" python)"
  bench_py="$(read_key "$runtime_file" bench_python)"
  profile="${profile:-${BENCH_PROFILE:-$REPO_ROOT/bench_harness/graphrag/profiles/qwen34b.yaml}}"

  local lockdir="$work/.sbatch-worker.lock"
  if ! mkdir "$lockdir" 2>/dev/null; then
    echo "error: sbatch worker already running (lockdir $lockdir)" >&2
    exit 2
  fi
  trap 'stop_server; rmdir "$lockdir" 2>/dev/null || true' EXIT
  trap on_term TERM INT

  if [ -n "$server_profile" ]; then
    local server_path="$server_profile"
    case "$server_path" in
      */*) ;;
      *) server_path="$REPO_ROOT/bench_harness/graphrag/profiles/$(basename "$server_profile" .yaml).yaml" ;;
    esac
    start_server "$py" "$server_path" "$work"
  fi

  local fallback_end=$(( $(date +%s) + fallback_seconds ))
  while true; do
    local remaining
    remaining="$(remaining_budget "$fallback_end")"
    if [ "$remaining" -le 0 ]; then
      echo "sbatch worker: walltime budget exhausted"
      break
    fi
    setsid "$py" -m bench_harness.graphrag.orchestrate \
      --work "$work" --bench-root "$bench_root" --python "$py" \
      --bench-python "$bench_py" --profile "$profile" \
      --api-key "${GRAPHRAG_API_KEY:-localdummy}" \
      worker --once --time-budget-s "$remaining" &
    CHILD_PID=$!
    local rc=0
    wait "$CHILD_PID" || rc=$?
    CHILD_PID=""
    case "$rc" in
      0|1) ;;
      3) echo "sbatch worker: no ready job or insufficient budget"; break ;;
      *) echo "sbatch worker: worker exited $rc" ;;
    esac
  done
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  main "$@"
fi

#!/usr/bin/env bash
set -euo pipefail

# One-shot setup for the GraphRAG-Bench harness on desktop, VM, or Spartan.
# Creates the work tree, prepares corpus inputs from Datasets, and optionally
# installs the systemd watchdog units. Model binaries and Python venvs are
# prerequisites (see deploy/README.md); this script checks for them.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
RUNTIME_FILE="${BENCH_RUNTIME:-$SCRIPT_DIR/runtime.yaml}"
INSTALL_UNITS=0
DRY_RUN=0

for arg in "$@"; do
  case "$arg" in
    --install-units) INSTALL_UNITS=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --runtime=*) RUNTIME_FILE="${arg#--runtime=}" ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

run() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "dry-run: $*"
  else
    echo "+ $*"
    "$@"
  fi
}

read_key() {
  local key="$1" fallback="$2" value=""
  if [ -f "$RUNTIME_FILE" ]; then
    value="$(grep -E "^${key}:" "$RUNTIME_FILE" | head -1 | sed -E 's/^[^:]+:[[:space:]]*"?([^"]*)"?/\1/' || true)"
  fi
  printf '%s' "${value:-$fallback}"
}

BIND_HOST="$(read_key bind_host "100.111.32.94")"
BENCH_WORK="$(read_key bench_work "/home/lru/bench-work")"
WORK="$(read_key work "/home/lru/bench-work/work")"
BENCH_ROOT="$(read_key bench_root "$REPO_ROOT")"
PYTHON_BIN="$(read_key python "python3")"

echo "runtime file: $RUNTIME_FILE"
echo "bind_host=$BIND_HOST bench_work=$BENCH_WORK work=$WORK bench_root=$BENCH_ROOT python=$PYTHON_BIN"
[ -n "${SLURM_JOB_ID:-}" ] && echo "platform: Spartan (SLURM_JOB_ID=$SLURM_JOB_ID)" || echo "platform: local (systemd/tmux expected)"
command -v tmux >/dev/null || echo "warning: tmux not found (needed for in-session servers)"
command -v systemctl >/dev/null || echo "warning: systemctl not found (watchdog units unavailable here)"
command -v nvidia-smi >/dev/null || echo "warning: nvidia-smi not found (no GPU visible)"

if [ ! -f "$RUNTIME_FILE" ] && [ "$RUNTIME_FILE" = "$SCRIPT_DIR/runtime.yaml" ]; then
  run cp "$SCRIPT_DIR/runtime.yaml.example" "$RUNTIME_FILE"
  echo "created $RUNTIME_FILE from example; edit paths, then export BENCH_RUNTIME=$RUNTIME_FILE"
fi

for dir in \
  "$WORK/queue/pending" "$WORK/queue/running" "$WORK/queue/done" \
  "$WORK/queue/failed" "$WORK/queue/cancelled" \
  "$WORK/inputs" "$WORK/manifests" "$WORK/indexes" \
  "$WORK/results/local" "$WORK/results/global" "$WORK/scores" \
  "$WORK/logs" "$BENCH_WORK/logs"; do
  run mkdir -p "$dir"
done

if [ -f "$BENCH_ROOT/Datasets/Corpus/novel.json" ]; then
  if [ "$DRY_RUN" = "1" ]; then
    echo "dry-run: PYTHONPATH=$BENCH_ROOT $PYTHON_BIN -m bench_harness.common.prepare_data --bench-root $BENCH_ROOT --work-dir $WORK"
  else
    PYTHONPATH="$BENCH_ROOT" "$PYTHON_BIN" -m bench_harness.common.prepare_data \
      --bench-root "$BENCH_ROOT" --work-dir "$WORK"
  fi
else
  echo "warning: $BENCH_ROOT/Datasets/Corpus/novel.json not found; skipping data preparation"
fi

if [ "$INSTALL_UNITS" = "1" ]; then
  if ! command -v systemctl >/dev/null; then
    echo "error: --install-units needs systemctl" >&2
    exit 1
  fi
  for unit in bench-watchdog.service bench-watchdog.timer; do
    rendered="$(mktemp)"
    sed -e "s|@USER@|$(id -un)|g" -e "s|@BENCH_ROOT@|$BENCH_ROOT|g" -e "s|@PYTHON@|$PYTHON_BIN|g" \
      "$SCRIPT_DIR/systemd/$unit" > "$rendered"
    run sudo install -m 644 "$rendered" "/etc/systemd/system/$unit"
    rm -f "$rendered"
  done
  run sudo systemctl daemon-reload
  run sudo systemctl enable --now bench-watchdog.timer
fi

echo "setup complete (dry-run=$DRY_RUN install_units=$INSTALL_UNITS)"

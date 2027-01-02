#!/usr/bin/env bash
set -euo pipefail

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
  local key="$1" value=""
  value="$(grep -E "^${key}:" "$RUNTIME_FILE" | head -1 | sed -E 's/^[^:]+:[[:space:]]*"?([^"]*)"?/\1/' || true)"
  if [ -z "$value" ]; then
    echo "error: missing key '$key' in $RUNTIME_FILE" >&2
    exit 2
  fi
  printf '%s' "$value"
}

if [ ! -f "$RUNTIME_FILE" ]; then
  echo "error: runtime config not found: $RUNTIME_FILE" >&2
  echo "copy deploy/runtime.yaml.example to deploy/runtime.yaml or set BENCH_RUNTIME" >&2
  exit 2
fi

BIND_HOST="$(read_key bind_host)"
BENCH_WORK="$(read_key bench_work)"
WORK="$(read_key work)"
BENCH_ROOT="$(read_key bench_root)"
PYTHON_BIN="$(read_key python)"
BENCH_PYTHON="$(read_key bench_python)"

echo "runtime file: $RUNTIME_FILE"
echo "bind_host=$BIND_HOST bench_work=$BENCH_WORK work=$WORK bench_root=$BENCH_ROOT python=$PYTHON_BIN bench_python=$BENCH_PYTHON"
[ -n "${SLURM_JOB_ID:-}" ] && echo "platform: Spartan (SLURM_JOB_ID=$SLURM_JOB_ID)" || echo "platform: local (systemd/tmux expected)"
command -v tmux >/dev/null || echo "warning: tmux not found (needed for in-session servers)"
command -v systemctl >/dev/null || echo "warning: systemctl not found (watchdog units unavailable here)"
command -v nvidia-smi >/dev/null || echo "warning: nvidia-smi not found (no GPU visible)"

for dir in \
  "$WORK/queue/pending" "$WORK/queue/running" "$WORK/queue/done" \
  "$WORK/queue/failed" "$WORK/queue/cancelled" \
  "$WORK/inputs" "$WORK/manifests" "$WORK/indexes" "$WORK/records" \
  "$WORK/results" "$WORK/scores" \
  "$WORK/logs" "$BENCH_WORK/logs"; do
  run mkdir -p "$dir"
done

if [ ! -d "$WORK/.git" ]; then
  run git -C "$WORK" init
fi
if [ ! -f "$WORK/.gitignore" ]; then
  if [ "$DRY_RUN" = "1" ]; then
    echo "dry-run: write $WORK/.gitignore"
  else
    cat > "$WORK/.gitignore" <<'GITIGNORE'
/indexes/
/logs/
/inputs/
/queue/
/ledger.jsonl
*
!*/
!records/
!records/**
!manifests/
!manifests/**
!results/
!results/**
!scores/
!scores/**
!settings_archive/
!settings_archive/**
!.gitignore
GITIGNORE
  fi
fi

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$HOME/.local/bin/uv"
fi
if [ -z "$UV_BIN" ]; then
  echo "error: uv not found (install uv or place it at ~/.local/bin/uv)" >&2
  exit 1
fi
BENCH_VENV="$(dirname "$(dirname "$BENCH_PYTHON")")"
GRAPHRAG_ROOT="$(dirname "$(dirname "$(dirname "$PYTHON_BIN")")")"
if [ "$DRY_RUN" = "1" ]; then
  echo "dry-run: (cd $REPO_ROOT && UV_PROJECT_ENVIRONMENT=$BENCH_VENV $UV_BIN sync)"
  echo "dry-run: (cd $GRAPHRAG_ROOT && $UV_BIN sync --all-packages)"
else
  (cd "$REPO_ROOT" && UV_PROJECT_ENVIRONMENT="$BENCH_VENV" "$UV_BIN" sync)
  (cd "$GRAPHRAG_ROOT" && "$UV_BIN" sync --all-packages)
fi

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
  for unit in bench-watchdog.service bench-watchdog.timer bench-worker.service; do
    rendered="$(mktemp)"
    sed -e "s|@USER@|$(id -un)|g" -e "s|@BENCH_ROOT@|$BENCH_ROOT|g" -e "s|@PYTHON@|$PYTHON_BIN|g" -e "s|@WORK@|$WORK|g" \
      "$SCRIPT_DIR/systemd/$unit" > "$rendered"
    run sudo install -m 644 "$rendered" "/etc/systemd/system/$unit"
    rm -f "$rendered"
  done
  run sudo systemctl daemon-reload
  run sudo systemctl enable --now bench-watchdog.timer
  run sudo systemctl enable --now bench-worker.service
fi

echo "setup complete (dry-run=$DRY_RUN install_units=$INSTALL_UNITS)"

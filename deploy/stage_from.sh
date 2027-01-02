#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
RUNTIME_FILE="${BENCH_RUNTIME:-$SCRIPT_DIR/runtime.yaml}"
FROM_HOST=""
FROM_WORK=""
DRY_RUN=0
CORPORA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --from)
      [ $# -ge 2 ] || { echo "stage-from: --from needs a value" >&2; exit 2; }
      FROM_HOST="$2"; shift 2 ;;
    --from=*) FROM_HOST="${1#--from=}"; shift ;;
    --from-work)
      [ $# -ge 2 ] || { echo "stage-from: --from-work needs a value" >&2; exit 2; }
      FROM_WORK="$2"; shift 2 ;;
    --from-work=*) FROM_WORK="${1#--from-work=}"; shift ;;
    --corpus)
      [ $# -ge 2 ] || { echo "stage-from: --corpus needs a value" >&2; exit 2; }
      CORPORA+=("$2"); shift 2 ;;
    --corpus=*) CORPORA+=("${1#--corpus=}"); shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --runtime=*) RUNTIME_FILE="${1#--runtime=}"; shift ;;
    --runtime)
      [ $# -ge 2 ] || { echo "stage-from: --runtime needs a value" >&2; exit 2; }
      RUNTIME_FILE="$2"; shift 2 ;;
    *) echo "stage-from: unknown argument $1" >&2; exit 2 ;;
  esac
done

if [ -z "$FROM_HOST" ]; then
  echo "stage-from: --from USER@HOST is required" >&2
  exit 2
fi
if [ -z "$FROM_WORK" ]; then
  echo "stage-from: --from-work PATH is required" >&2
  exit 2
fi
if [ "${#CORPORA[@]}" -lt 1 ]; then
  echo "stage-from: at least one --corpus NAME is required" >&2
  exit 2
fi
if [ ! -f "$RUNTIME_FILE" ]; then
  echo "error: runtime config not found: $RUNTIME_FILE" >&2
  echo "copy deploy/runtime.yaml.example to deploy/runtime.yaml or set BENCH_RUNTIME" >&2
  exit 2
fi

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

WORK="$(read_key work)"
BENCH_PYTHON="$(read_key bench_python)"

rsync_retry() {
  local src="$1" dst="$2"
  shift 2
  local attempt=1
  while [ "$attempt" -le 3 ]; do
    if run rsync -a --timeout=30 "$@" -e 'ssh -o ConnectTimeout=15' "$FROM_HOST:$FROM_WORK/$src" "$dst/"; then
      return 0
    fi
    if [ "$attempt" = "3" ]; then
      break
    fi
    echo "stage-from: attempt $attempt failed for $src; retrying in 15s" >&2
    sleep 15
    attempt=$((attempt + 1))
  done
  echo "STAGE_FAIL: $src" >&2
  exit 1
}

for corpus in "${CORPORA[@]}"; do
  run mkdir -p "$WORK/indexes/$corpus"
  rsync_retry "indexes/$corpus/" "$WORK/indexes/$corpus"
  for arm in leiden vdstar random; do
    for mode in local global; do
      run mkdir -p "$WORK/results/$arm"
      rsync_retry "results/$arm/" "$WORK/results/$arm" \
        --include='*/' --include="*/$mode/$corpus.json" --exclude='*'
    done
  done
done
run mkdir -p "$WORK/manifests"
rsync_retry "manifests/" "$WORK/manifests"
run mkdir -p "$WORK/records"
rsync_retry "records/" "$WORK/records"

(cd "$REPO_ROOT" && run "$BENCH_PYTHON" -m bench_harness.common.preflight --queue-only --runtime "$RUNTIME_FILE")

echo "stage-from complete (dry-run=$DRY_RUN from=$FROM_HOST:$FROM_WORK)"

#!/usr/bin/env bash
set -euo pipefail

HOST_NAME=""
DRY_RUN=0
TIER2_DIR="${BENCH_DATA_TIER2:-$HOME/bench-data-tier2}"
CORPORA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --host)
      [ $# -ge 2 ] || { echo "hub-push: --host needs a value" >&2; exit 2; }
      HOST_NAME="$2"; shift 2 ;;
    --host=*) HOST_NAME="${1#--host=}"; shift ;;
    --corpus)
      [ $# -ge 2 ] || { echo "hub-push: --corpus needs a value" >&2; exit 2; }
      CORPORA+=("$2"); shift 2 ;;
    --corpus=*) CORPORA+=("${1#--corpus=}"); shift ;;
    --tier2-dir)
      [ $# -ge 2 ] || { echo "hub-push: --tier2-dir needs a value" >&2; exit 2; }
      TIER2_DIR="$2"; shift 2 ;;
    --tier2-dir=*) TIER2_DIR="${1#--tier2-dir=}"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "hub-push: unknown argument $1" >&2; exit 2 ;;
  esac
done

case "$HOST_NAME" in
  desktop)
    DEST_HOST="lru@100.111.32.94"
    DEST_WORK="/home/lru/bench-work/work"
    DEST_BENCH_ROOT="/home/lru/bench-work/third_party/GraphRAG-Benchmark"
    TIER2_SUBDIR="desktop" ;;
  vm)
    DEST_HOST="lrrus@172.26.145.9"
    DEST_WORK="/home/student.unimelb.edu.au/lrrus/masters/bench-work/work"
    DEST_BENCH_ROOT="/home/student.unimelb.edu.au/lrrus/masters/GraphRAG-Benchmark"
    TIER2_SUBDIR="vm" ;;
  *)
    echo "hub-push: unknown host ${HOST_NAME:-} (expected desktop or vm)" >&2
    exit 2 ;;
esac

if [ "${#CORPORA[@]}" -lt 1 ]; then
  echo "hub-push: at least one --corpus NAME is required" >&2
  exit 2
fi

TIER2_DIR="${TIER2_DIR%/}"
SRC_ROOT="$TIER2_DIR/$TIER2_SUBDIR"

run() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "dry-run: $*"
  else
    echo "+ $*"
    "$@"
  fi
}

rsync_retry() {
  local src="$1" dst="$2"
  shift 2
  local attempt=1
  while [ "$attempt" -le 3 ]; do
    if run rsync -a --timeout=30 "$@" -e 'ssh -o ConnectTimeout=15' "$src" "$DEST_HOST:$dst/"; then
      return 0
    fi
    if [ "$attempt" = "3" ]; then
      break
    fi
    echo "hub-push: attempt $attempt failed for $src; retrying in 15s" >&2
    sleep 15
    attempt=$((attempt + 1))
  done
  echo "PUSH_FAIL: $src" >&2
  exit 1
}

for corpus in "${CORPORA[@]}"; do
  run ssh -o ConnectTimeout=15 "$DEST_HOST" mkdir -p \
    "$DEST_WORK/indexes/$corpus" \
    "$DEST_WORK/results/leiden" "$DEST_WORK/results/vdstar" "$DEST_WORK/results/random"
  rsync_retry "$SRC_ROOT/indexes/$corpus/" "$DEST_WORK/indexes/$corpus"
  for arm in leiden vdstar random; do
    for mode in local global; do
      rsync_retry "$SRC_ROOT/results/$arm/" "$DEST_WORK/results/$arm" \
        --include='*/' --include="*/$mode/$corpus.json" --exclude='*'
    done
  done
done
run ssh -o ConnectTimeout=15 "$DEST_HOST" mkdir -p "$DEST_WORK/manifests" "$DEST_WORK/records"
rsync_retry "$SRC_ROOT/manifests/" "$DEST_WORK/manifests"
rsync_retry "$SRC_ROOT/records/" "$DEST_WORK/records"

run ssh -o ConnectTimeout=15 "$DEST_HOST" "cd '$DEST_BENCH_ROOT' && bench_python=\$(grep -E '^bench_python:' deploy/runtime.yaml | head -1 | sed -E 's/^[^:]+:[[:space:]]*\"?([^\"]*)\"?/\1/') && test -n \"\$bench_python\" && \"\$bench_python\" -m bench_harness.common.preflight --queue-only --runtime deploy/runtime.yaml"

echo "hub-push complete (dry-run=$DRY_RUN host=$HOST_NAME dest=$DEST_HOST:$DEST_WORK tier2=$SRC_ROOT)"

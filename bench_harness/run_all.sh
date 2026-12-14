#!/usr/bin/env bash
# Run every Bench corpus through the GraphRAG adapter for one search mode.
# Resumable: questions already present in a sidecar are skipped by the runner.
set -u

BENCH_ROOT="${BENCH_ROOT:-/home/lru/bench-work/third_party/GraphRAG-Benchmark}"
WORK="${WORK:-/home/lru/bench-work/work}"
PY="${PY:-/home/lru/graphrag/.venv/bin/python}"
MODE="${MODE:-local}"
CONCURRENCY="${CONCURRENCY:-16}"
INDEX_DIR_NAME="${INDEX_DIR_NAME:-vllm-full}"
export GRAPHRAG_API_KEY="${GRAPHRAG_API_KEY:-localdummy}"

RESULTS_DIR="$WORK/results/$MODE"
mkdir -p "$RESULTS_DIR" "$WORK/logs"
for manifest in "$WORK"/manifests/build-*.json; do
  corpus="$(basename "$manifest" .json)"
  corpus="${corpus#build-}"
  index_dir="$WORK/indexes/$corpus/$INDEX_DIR_NAME"
  if [ ! -f "$index_dir/output/community_reports.parquet" ]; then
    echo "skip $corpus (no index at $index_dir)" >> "$WORK/logs/run-all-$MODE.log"
    continue
  fi
  qfile="$BENCH_ROOT/Datasets/Questions/novel_questions.json"
  case "$corpus" in Medical) qfile="$BENCH_ROOT/Datasets/Questions/medical_questions.json" ;; esac
  echo "=== $MODE $corpus $(date -Is) ===" >> "$WORK/logs/run-all-$MODE.log"
  (cd "$BENCH_ROOT" && "$PY" Examples/run_graphrag.py \
    --root "$index_dir" --corpus "$corpus" --questions-file "$qfile" --mode "$MODE" \
    --concurrency "$CONCURRENCY" \
    --results "$RESULTS_DIR/$corpus.json" --sidecar "$RESULTS_DIR/$corpus.sidecar.jsonl" \
    >> "/home/lru/bench-work/logs/run-$corpus-$MODE.log" 2>&1)
  echo "run $MODE $corpus exit=$?" >> "$WORK/logs/run-all-$MODE.log"
done
echo "RUN_ALL_DONE mode=$MODE $(date -Is)" >> "$WORK/logs/run-all-$MODE.log"

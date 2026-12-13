#!/usr/bin/env bash
# Bench indexing watchdog: relaunches the vLLM server and index-all tmux
# sessions if they die, and restarts indexing if its log goes stale.
set -u

WORK=/home/lru/bench-work
LOG="$WORK/work/logs/watchdog.log"
mkdir -p "$(dirname "$LOG")"

log() { echo "$(date -Is) $*" >> "$LOG"; }

if ! curl -s --max-time 10 http://100.111.32.94:8000/v1/models | grep -q Qwen; then
  log "vllm unhealthy, relaunching tmux session"
  tmux kill-session -t vllm 2>/dev/null || true
  tmux new-session -d -s vllm -c "$WORK" "$WORK/vllm-venv/bin/vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --host 100.111.32.94 --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.92 --max-num-seqs 16 --enable-prefix-caching --enforce-eager >> $WORK/logs/vllm.log 2>&1"
fi

INDEX_LOG="$WORK/work/logs/index-all.log"
if grep -q ALL_DONE "$INDEX_LOG" 2>/dev/null; then
  log "indexing complete, nothing to do"
  exit 0
fi

start_index() {
  tmux new-session -d -s bench-index -c "$WORK" "bash $WORK/third_party/GraphRAG-Benchmark/bench_harness/index_all.sh >> $WORK/work/logs/index-all.log 2>&1"
}

if ! tmux has-session -t bench-index 2>/dev/null; then
  log "bench-index missing, relaunching"
  start_index
  exit 0
fi

latest="$(ls -t "$WORK"/logs/index-*.log 2>/dev/null | grep -v index-all | head -1)"
age_min="unknown"
if [ -n "$latest" ]; then
  age_min=$(( ($(date +%s) - $(stat -c %Y "$latest")) / 60 ))
  if [ "$age_min" -gt 120 ]; then
    log "stale log $latest age ${age_min}m, restarting bench-index"
    tmux kill-session -t bench-index 2>/dev/null || true
    sleep 5
    start_index
    exit 0
  fi
fi
log "ok latest=$latest age_min=$age_min"

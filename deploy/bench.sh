#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export BENCH_RUNTIME="${BENCH_RUNTIME:-$SCRIPT_DIR/runtime.yaml}"
RUNTIME_FILE="$BENCH_RUNTIME"

if [ ! -f "$RUNTIME_FILE" ]; then
  echo "error: runtime config not found: $RUNTIME_FILE" >&2
  echo "copy deploy/runtime.yaml.example to deploy/runtime.yaml or set BENCH_RUNTIME" >&2
  exit 2
fi

read_key() {
  local key="$1" value=""
  value="$(grep -E "^${key}:" "$RUNTIME_FILE" | head -1 | sed -E 's/^[^:]+:[[:space:]]*"?([^"]*)"?/\1/' || true)"
  if [ -z "$value" ]; then
    echo "error: missing key '$key' in $RUNTIME_FILE" >&2
    exit 2
  fi
  printf '%s' "$value"
}

BIND_HOST="$(read_key bind_host)"
BENCH_WORK="$(read_key bench_work)"
WORK="$(read_key work)"
BENCH_ROOT="$(read_key bench_root)"
PY="$(read_key python)"
BENCH_PY="$(read_key bench_python)"
PROFILE="${BENCH_PROFILE:-$REPO_ROOT/bench_harness/graphrag/profiles/qwen34b.yaml}"
EXTRACT_PROFILE="${BENCH_EXTRACT_PROFILE:-$REPO_ROOT/bench_harness/graphrag/profiles/qwen35llama.yaml}"

usage() {
  cat <<'EOF'
Usage: bench.sh <command> [args]

  setup [--install-units] [--dry-run] [--runtime=FILE]
      Create work dirs, sync bench and graphrag venvs from lockfiles, and prepare corpus inputs (see deploy/setup.sh).
  stage-from --from USER@HOST --from-work PATH --corpus NAME [--corpus NAME]... [--dry-run] [--runtime=FILE]
      Rsync records, manifests and selected corpus indexes from another host, then verify pending predecessors (see deploy/stage_from.sh).
  preflight [--profile NAME]... [--require-server]
      Verify runtime, venvs, models, datasets, GPU, disk, settings. Exit 1 on FAIL.
  enqueue [--profile=PATH] [--extract-profile=PATH] [--arm=leiden] [--only=CORPUS] [--judge-label=L] [--dry-run]
      Queue extract_graph/build_communities/query/score DAG (priorities 100/50/40/40/30/30,
      judge taken from the profile's reader role; extract_graph uses --extract-profile
      (default bench_harness/graphrag/profiles/qwen35llama.yaml), other kinds use --profile).
  queue list|update|delete|clone [JOB_ID] [--kind K] [--contains S] [--state S] [--all] [--dry-run]
      Queue operations (legacy: queue cancel|retry <job-id>).
      clone <JOB_ID> [--judge-label L] [--judge-model M] [--judge-mode API] [--base-url U]
      [--priority N] [--profile P] [--corpus C] [--dry-run]
      Clone a job in any state with cleared dependencies and reset run state; score clones
      rebuild their id from corpus, arm, mode, judge label, and variant.
  ledger list|merge [PATH]
      List the work ledger or merge another host ledger file into it.
  status
      Queue states, watchdog tail, GPU summary.
  smoke [--corpus=Novel-4128] [--timeout-minutes=N]
      One-corpus end-to-end smoke (extract_graph/build_communities/query/score). Needs a running
      worker and an empty queue.
  watchdog
      Run one watchdog pass (ensure server + worker).
  install-units
      Install systemd watchdog timer (setup.sh --install-units).

Runtime selection: $BENCH_RUNTIME or deploy/runtime.yaml (required).
See deploy/runtime.yaml.example and deploy/RUNBOOK.md.
EOF
}

orch() {
  "$PY" -m bench_harness.graphrag.orchestrate \
    --work "$WORK" --bench-root "$BENCH_ROOT" --python "$PY" \
    --bench-python "$BENCH_PY" --api-key "${GRAPHRAG_API_KEY:-localdummy}" "$@"
}

cmd_enqueue() {
  local arm="leiden" only="" dry=0 judge_label=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --dry-run) dry=1; shift ;;
      --profile=*) PROFILE="${1#--profile=}" ; shift ;;
      --extract-profile=*) EXTRACT_PROFILE="${1#--extract-profile=}" ; shift ;;
      --arm=*) arm="${1#--arm=}" ; shift ;;
      --only=*) only="${1#--only=}" ; shift ;;
      --judge-label=*) judge_label="${1#--judge-label=}" ; shift ;;
      --profile | --extract-profile | --arm | --only | --judge-label)
        [ $# -ge 2 ] || { echo "enqueue: $1 needs a value" >&2; return 2; }
        case "$1" in
          --profile) PROFILE="$2" ;;
          --extract-profile) EXTRACT_PROFILE="$2" ;;
          --arm) arm="$2" ;;
          --only) only="$2" ;;
          --judge-label) judge_label="$2" ;;
        esac
        shift 2
        ;;
      *) echo "enqueue: unknown argument $1" >&2; return 2 ;;
    esac
  done
  local judge_model judge_url
  eval "$("$PY" -c "
from pathlib import Path
from bench_harness.graphrag.support import load_profile
reader = load_profile(Path('$PROFILE'))['roles']['reader']
print(f\"judge_model={reader['model']!r}\")
print(f\"judge_url={reader['base_url']!r}\")
")"
  judge_label="${judge_label:-vllm-$(basename "$PROFILE" .yaml)}"
  local corpora
  if [ -n "$only" ]; then
    corpora="$only"
  else
    corpora="$("$PY" -c "
import json
from pathlib import Path
print(' '.join(c['corpus_name'] for c in json.loads(Path('$WORK/manifests/corpus.json').read_text())))
")"
  fi
  run_cmd() {
    if [ "$dry" = "1" ]; then echo "+ $*"; else echo "+ $*"; "$@"; fi
  }
  local c
  for c in $corpora; do
    run_cmd orch --profile "$EXTRACT_PROFILE" enqueue extract_graph --only "$c" --priority 100
    run_cmd orch --profile "$PROFILE" enqueue build_communities --arm "$arm" --only "$c" --priority 50
    run_cmd orch --profile "$PROFILE" enqueue query --mode local --arm "$arm" --only "$c" --priority 40
    run_cmd orch --profile "$PROFILE" enqueue query --mode global --arm "$arm" --only "$c" --priority 40
    run_cmd orch --profile "$PROFILE" enqueue score --mode local --arm "$arm" --only "$c" --priority 30 \
      --judge-label "$judge_label" --judge-mode API --judge-model "$judge_model" \
      --base-url "$judge_url" --timeout 300 --max-concurrent 16
    run_cmd orch --profile "$PROFILE" enqueue score --mode global --arm "$arm" --only "$c" --priority 30 \
      --judge-label "$judge_label" --judge-mode API --judge-model "$judge_model" \
      --base-url "$judge_url" --timeout 300 --max-concurrent 16
  done
}

CMD="${1:-}"
[ $# -gt 0 ] && shift
case "$CMD" in
  setup) exec "$SCRIPT_DIR/setup.sh" "$@" ;;
  stage-from) exec "$SCRIPT_DIR/stage_from.sh" "$@" ;;
  install-units) exec "$SCRIPT_DIR/setup.sh" --install-units "$@" ;;
  preflight)
    if [ $# -eq 0 ]; then
      rc=0
      for p in qwen35llama qwen34b; do
        "$PY" -m bench_harness.common.preflight \
          --profile "$REPO_ROOT/bench_harness/graphrag/profiles/$p.yaml" || rc=1
      done
      exit $rc
    fi
    exec "$PY" -m bench_harness.common.preflight "$@"
    ;;
  watchdog) exec "$PY" -m bench_harness.common.watchdog ;;
  enqueue) cmd_enqueue "$@" ;;
  queue) orch --profile "$PROFILE" queue "$@" ;;
  ledger) orch --profile "$PROFILE" ledger "$@" ;;
  status)
    orch --profile "$PROFILE" queue list
    echo "--- watchdog (last 3) ---"
    tail -3 "$WORK/logs/watchdog.log" 2>/dev/null || echo "no watchdog log yet"
    echo "--- gpu ---"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "nvidia-smi unavailable"
    ;;
  smoke)
    exec "$PY" -m bench_harness.graphrag.smoke \
      --work "$WORK" --bench-root "$BENCH_ROOT" --python "$PY" \
      --bench-python "$BENCH_PY" --api-key "${GRAPHRAG_API_KEY:-localdummy}" \
      --profile "$PROFILE" "$@"
    ;;
  "" | -h | --help | help) usage ;;
  *) echo "unknown command: $CMD" >&2; usage >&2; exit 2 ;;
esac

#!/usr/bin/env bash
"""Index every Bench corpus with microsoft/graphrag under the vLLM profile.

Resumable: corpora with a complete snapshot and build manifest are skipped.
Logs per corpus land in bench-work/logs/, manifests in work/manifests/.
"""
set -u

BENCH_ROOT="${BENCH_ROOT:-/home/lru/bench-work/third_party/GraphRAG-Benchmark}"
WORK="${WORK:-/home/lru/bench-work/work}"
PY="${PY:-/home/lru/graphrag/.venv/bin/python}"
PROFILE="${PROFILE:-$BENCH_ROOT/bench_harness/profiles/vllm.yaml}"
export GRAPHRAG_API_KEY="${GRAPHRAG_API_KEY:-localdummy}"

mkdir -p "$WORK/logs" "$WORK/manifests"
for txt in "$WORK"/inputs/*.txt; do
  corpus="$(basename "$txt" .txt)"
  dir="$WORK/indexes/$corpus/vllm-full"
  if [ -f "$dir/output/community_reports.parquet" ] && [ -f "$WORK/manifests/build-$corpus.json" ]; then
    echo "skip $corpus (already built)" >> "$WORK/logs/index-all.log"
    continue
  fi
  mkdir -p "$dir/input"
  cp "$txt" "$dir/input/"
  "$PY" "$BENCH_ROOT/bench_harness/render_settings.py" --profile "$PROFILE" --output "$dir/settings.yaml"
  echo "=== indexing $corpus $(date -Is) ===" >> "$WORK/logs/index-all.log"
  start=$(date +%s)
  (cd "$dir" && "$PY" -m graphrag index --root . --method standard > "/home/lru/bench-work/logs/index-$corpus.log" 2>&1)
  status=$?
  elapsed=$(( $(date +%s) - start ))
  echo "index $corpus exit=$status elapsed=${elapsed}s" >> "$WORK/logs/index-all.log"
  "$PY" - "$corpus" "$dir" "$status" "$elapsed" "$WORK" <<'PYEOF'
import json
import sys
from pathlib import Path

corpus, index_dir, status, elapsed, work = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
manifest = {"corpus": corpus, "exit": status, "elapsed_s": elapsed}
stats_path = index_dir / "output" / "stats.json"
if stats_path.exists():
    stats = json.loads(stats_path.read_text())
    manifest["total_runtime_s"] = stats.get("total_runtime")
    manifest["workflows_s"] = {k: round(v["overall"], 1) for k, v in stats.get("workflows", {}).items()}
try:
    import pandas as pd

    for name in ("entities", "relationships", "communities", "community_reports", "text_units"):
        path = index_dir / "output" / f"{name}.parquet"
        manifest[name] = len(pd.read_parquet(path)) if path.exists() else None
except Exception as exc:
    manifest["count_error"] = str(exc)
(work / "manifests" / f"build-{corpus}.json").write_text(json.dumps(manifest, indent=2))
print(f"manifest {corpus}: {manifest}")
PYEOF
done
echo "ALL_DONE $(date -Is)" >> "$WORK/logs/index-all.log"

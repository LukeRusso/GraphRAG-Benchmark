"""Orchestrate Bench indexing, querying, scoring, and status for microsoft/graphrag.

Storage layout under the work directory:

    inputs/<corpus>.txt
    manifests/{corpus,questions}.json, build_index-<corpus>-<variant>.json, usage-<corpus>-<arm>-<variant>-<mode>.json, query-complete-<arm>-<variant>-<mode>.json, extract-complete-<variant>.json
    records/<sha256>.json (append-only; ledger.jsonl is its materialised view)
    indexes/<corpus>/<variant>/{settings.yaml,provenance.json,input/,output/,cache/,metrics/,logs/}
    results/<arm>/<variant>/<mode>/<corpus>.json + <corpus>.sidecar.jsonl
    scores/<judge>/<arm>/<variant>/<mode>/<corpus>/{generation,retrieval,summary,provenance,truncations}.json
    logs/{build_index,query,score}-<corpus>*.log (score logs are score-<corpus>-<arm>-<variant>-<mode>.log)
"""

from bench_harness.common.ledger import cmd_ledger
from bench_harness.graphrag.build_stages import (
    run_build_communities,
    run_build_index,
    run_extract_graph,
)
from bench_harness.graphrag.enqueue import cmd_enqueue
from bench_harness.graphrag.queue_cli import cmd_queue
from bench_harness.graphrag.stages import (
    cmd_status,
    run_queries,
    run_score,
)
from bench_harness.graphrag.worker import cmd_worker


def build_parser():
    """Build the orchestrate CLI parser."""
    import argparse
    from pathlib import Path

    from bench_harness.common.runtime import load_runtime

    runtime = load_runtime()
    parser = argparse.ArgumentParser(prog="orchestrate")
    parser.set_defaults(runtime=runtime)
    parser.add_argument("--work", type=Path, default=Path(runtime.work))
    parser.add_argument("--bench-root", type=Path, default=Path(runtime.bench_root))
    parser.add_argument("--python", default=runtime.python)
    parser.add_argument("--bench-python", default=runtime.bench_python)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--api-key", default="localdummy")
    parser.add_argument("--sync-to", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--input-entry-id", default=None)
    parser.add_argument("--index-entry-id", default=None)
    parser.add_argument("--extract-entry-id", default=None)
    parser.add_argument("--query-entry-id", default=None)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--attempt", type=int, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build_index").add_argument("--only", default=None)
    sub.add_parser("extract_graph").add_argument("--only", default=None)
    arm_p = sub.add_parser("build_communities")
    arm_p.add_argument("--only", default=None)
    arm_p.add_argument("--arm", default="leiden")
    run_p = sub.add_parser("query")
    run_p.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    run_p.add_argument("--concurrency", type=int, default=16)
    run_p.add_argument("--only", default=None)
    run_p.add_argument("--arm", default=None)
    run_p.add_argument("--variant", default=None)
    score_p = sub.add_parser("score")
    score_p.add_argument(
        "--mode", choices=["local", "global", "basic"], default="local"
    )
    score_p.add_argument("--arm", default=None)
    score_p.add_argument("--variant", default=None)
    score_p.add_argument("--judge-label", default="vllm-awq7b")
    score_p.add_argument("--judge-mode", default="API")
    score_p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    score_p.add_argument("--base-url", default=f"http://{runtime.bind_host}:8000/v1")
    score_p.add_argument("--timeout", type=int, default=300)
    score_p.add_argument("--max-concurrent", type=int, default=16)
    score_p.add_argument("--force", action="store_true")
    score_p.add_argument("--only", default=None)
    enqueue_p = sub.add_parser("enqueue")
    enqueue_p.add_argument(
        "enqueue_kind",
        choices=[
            "pipeline",
            "build_index",
            "extract_graph",
            "build_communities",
            "query",
            "score",
        ],
    )
    enqueue_p.add_argument("--only", default=None)
    enqueue_p.add_argument("--arm", default=None)
    enqueue_p.add_argument(
        "--mode", choices=["local", "global", "basic"], default="local"
    )
    enqueue_p.add_argument("--priority", type=int, default=None)
    enqueue_p.add_argument("--concurrency", type=int, default=16)
    enqueue_p.add_argument("--judge-label", default="vllm-awq7b")
    enqueue_p.add_argument("--judge-mode", default="API")
    enqueue_p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    enqueue_p.add_argument("--base-url", default=f"http://{runtime.bind_host}:8000/v1")
    enqueue_p.add_argument("--timeout", type=int, default=300)
    enqueue_p.add_argument("--max-concurrent", type=int, default=16)
    queue_p = sub.add_parser("queue")
    queue_p.add_argument(
        "queue_action",
        nargs="?",
        default="list",
        choices=["list", "update", "delete", "retry", "cancel", "clone"],
    )
    queue_p.add_argument("job_id", nargs="?", default=None)
    queue_p.add_argument("--kind", default=None)
    queue_p.add_argument("--contains", default=None)
    queue_p.add_argument(
        "--state",
        choices=["pending", "running", "done", "failed", "cancelled"],
        default=None,
    )
    queue_p.add_argument("--all", action="store_true")
    queue_p.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS)
    queue_p.add_argument("--ids", action="store_true")
    queue_p.add_argument("--blocked", action="store_true")
    queue_actions = queue_p.add_mutually_exclusive_group()
    queue_actions.add_argument("--retry", action="store_true")
    queue_actions.add_argument("--cancel", action="store_true")
    queue_p.add_argument("--keep-attempts", action="store_true")
    queue_p.add_argument("--priority", type=int, default=None)
    queue_p.add_argument("--param", action="append", default=None)
    queue_p.add_argument("--drop-dep-prefix", action="append", default=None)
    queue_p.add_argument("--judge-label", default=None)
    queue_p.add_argument("--judge-model", default=None)
    queue_p.add_argument("--judge-mode", default=None)
    queue_p.add_argument("--base-url", default=None)
    queue_p.add_argument("--profile", dest="clone_profile", default=None)
    queue_p.add_argument("--corpus", default=None)
    worker_p = sub.add_parser("worker")
    worker_p.add_argument("--poll-seconds", type=int, default=15)
    worker_p.add_argument("--once", action="store_true")
    worker_p.add_argument("--time-budget-s", type=int, default=None)
    ledger_p = sub.add_parser("ledger")
    ledger_p.add_argument(
        "ledger_action", nargs="?", default="list", choices=["list", "merge"]
    )
    ledger_p.add_argument("ledger_path", nargs="?", default=None)
    status_p = sub.add_parser("status")
    status_p.add_argument("--judge-label", default="vllm-awq7b")
    status_p.add_argument("--arm", default=None)
    return parser


def main(argv=None):
    """Dispatch an orchestrate subcommand."""
    args = build_parser().parse_args(argv)
    handler = {
        "build_index": run_build_index,
        "extract_graph": run_extract_graph,
        "build_communities": run_build_communities,
        "query": run_queries,
        "score": run_score,
        "status": cmd_status,
        "enqueue": cmd_enqueue,
        "queue": cmd_queue,
        "worker": cmd_worker,
        "ledger": cmd_ledger,
    }[args.command]
    result = handler(args)
    if isinstance(result, int) and not isinstance(result, bool):
        raise SystemExit(result)


if __name__ == "__main__":
    main()

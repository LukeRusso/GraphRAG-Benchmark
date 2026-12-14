"""Orchestrate Bench indexing, querying, scoring, and status for microsoft/graphrag.

Storage layout under the work directory:

    inputs/<corpus>.txt
    manifests/{corpus,questions}.json, build-<corpus>-<variant>.json, usage-*.json, index/run-complete markers
    indexes/<corpus>/<variant>/{settings.yaml,input/,output/,cache/,metrics/,logs/}
    results/<mode>/<corpus>.json + <corpus>.sidecar.jsonl
    scores/<judge>/<mode>/<corpus>/{generation,retrieval,summary,provenance,truncations}.json
    logs/{index,run,score}-<corpus>*.log
"""


def load_profile(path):
    """Load a profile YAML file."""
    import yaml

    return yaml.safe_load(path.read_text())


def settings_for(profile, metrics_dir):
    """Return (yaml_text, variant) for a profile and metrics directory."""
    import hashlib

    import yaml

    from bench_harness.graphrag.render_settings import render

    canonical = yaml.safe_dump(render(profile, "metrics"), sort_keys=False)
    variant = f"{profile['profile']}-{hashlib.sha256(canonical.encode()).hexdigest()[:8]}"
    return yaml.safe_dump(render(profile, str(metrics_dir)), sort_keys=False), variant


def corpus_names(work):
    """Return corpus names in manifest order."""
    import json

    return [c["corpus_name"] for c in json.loads((work / "manifests/corpus.json").read_text())]


def questions_file(bench_root, corpus):
    """Return the Bench questions file for a corpus."""
    subset = "medical" if corpus == "Medical" else "novel"
    return bench_root / f"Datasets/Questions/{subset}_questions.json"


def write_json(path, payload):
    """Write a JSON payload, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(__import__("json").dumps(payload, indent=2, default=str))


def parquet_counts(index_dir):
    """Return row counts for the standard index parquet tables."""
    import pandas as pd

    counts = {}
    for name in ("entities", "relationships", "communities", "community_reports", "text_units"):
        path = index_dir / "output" / f"{name}.parquet"
        counts[name] = len(pd.read_parquet(path)) if path.exists() else None
    return counts


def is_indexed(index_dir):
    """Return True when the index snapshot is complete."""
    return (index_dir / "output/community_reports.parquet").exists()


def snapshot(profile):
    """Return a Prometheus counter snapshot for the profile, or None."""
    from bench_harness.common.prometheus import fetch_counters, metrics_url_for

    url = metrics_url_for(profile)
    if not url:
        return None
    try:
        return fetch_counters(url)
    except Exception as exc:
        print(f"prometheus snapshot failed: {exc}")
        return None


def sync_paths(paths, target):
    """Rsync the given paths to a laptop-side mirror directory."""
    import subprocess

    existing = [str(p) for p in paths if p.exists()]
    if not existing or not target:
        return
    subprocess.run(["rsync", "-a", *existing, target], check=False)


def cmd_index(args):
    """Index every corpus not already built for the profile variant."""
    import os
    import shutil
    import subprocess
    import time

    from bench_harness.common.prometheus import diff

    profile = load_profile(args.profile)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    for corpus in corpus_names(args.work):
        _, variant = settings_for(profile, "metrics")
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = args.work / "manifests" / f"build-{corpus}-{variant}.json"
        if manifest_path.exists() and is_indexed(index_dir):
            print(f"skip indexed {corpus} ({variant})")
            continue
        settings_text, _ = settings_for(profile, index_dir / "metrics")
        print(f"index {corpus} variant={variant} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        before = snapshot(profile)
        if metrics_url_for_ok(profile) and before is None:
            raise SystemExit("vLLM metrics endpoint unreachable; refusing to index unmeasured")
        (index_dir / "input").mkdir(parents=True, exist_ok=True)
        shutil.copy(args.work / "inputs" / f"{corpus}.txt", index_dir / "input" / f"{corpus}.txt")
        (index_dir / "settings.yaml").write_text(settings_text)
        log_path = args.work / "logs" / f"index-{corpus}.log"
        started = time.time()
        with log_path.open("w") as log:
            try:
                result = subprocess.run(
                    [args.python, "-m", "graphrag", "index", "--root", ".", "--method", "standard"],
                    cwd=index_dir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200,
                )
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = -9
        elapsed = round(time.time() - started)
        manifest = {
            "corpus": corpus, "variant": variant, "profile": profile["profile"],
            "exit": returncode, "elapsed_s": elapsed,
            "prometheus": diff(before, snapshot(profile)),
        }
        stats_path = index_dir / "output/stats.json"
        if stats_path.exists():
            import json

            stats = json.loads(stats_path.read_text())
            manifest["total_runtime_s"] = stats.get("total_runtime")
            manifest["workflows_s"] = {k: round(v["overall"], 1) for k, v in stats.get("workflows", {}).items()}
        manifest["counts"] = parquet_counts(index_dir)
        write_json(manifest_path, manifest)
        print(f"built {corpus} exit={returncode} elapsed={elapsed}s")
        if args.sync_to:
            sync_paths([index_dir / "cache", index_dir / "metrics", index_dir / "output/stats.json", manifest_path], args.sync_to)
    if not args.dry_run:
        write_json(args.work / "manifests/index-complete.json", {"variant": variant})


def metrics_url_for_ok(profile):
    """Return True when the profile expects a reachable vLLM server."""
    from bench_harness.common.prometheus import metrics_url_for

    return metrics_url_for(profile) is not None


def cmd_run(args):
    """Run one search mode over every indexed corpus."""
    import os
    import subprocess
    import time

    from bench_harness.common.prometheus import diff

    profile = load_profile(args.profile)
    _, variant = settings_for(profile, "metrics")
    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
    results_dir.mkdir(parents=True, exist_ok=True)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    for corpus in corpus_names(args.work):
        index_dir = args.work / "indexes" / corpus / variant
        if not is_indexed(index_dir):
            print(f"skip unindexed {corpus} ({variant})")
            continue
        results = results_dir / f"{corpus}.json"
        sidecar = results_dir / f"{corpus}.sidecar.jsonl"
        print(f"run {args.mode} {corpus} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        before = snapshot(profile)
        started = time.time()
        log_path = args.work / "logs" / f"run-{corpus}-{args.mode}.log"
        with log_path.open("w") as log:
            try:
                result = subprocess.run(
                    [args.python, str(args.bench_root / "Examples/run_graphrag.py"),
                     "--root", str(index_dir), "--corpus", corpus,
                     "--questions-file", str(questions_file(args.bench_root, corpus)),
                     "--mode", args.mode, "--concurrency", str(args.concurrency),
                     "--results", str(results), "--sidecar", str(sidecar)],
                    cwd=args.bench_root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=14400,
                )
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = -9
        usage = {
            "corpus": corpus, "mode": args.mode, "variant": variant,
            "exit": returncode, "elapsed_s": round(time.time() - started),
            "prometheus": diff(before, snapshot(profile)),
            "sidecar_lines": len(sidecar.read_text().splitlines()) if sidecar.exists() else 0,
        }
        write_json(args.work / "manifests" / f"usage-{corpus}-{args.mode}.json", usage)
        print(f"ran {corpus} exit={returncode} elapsed={usage['elapsed_s']}s")
        if args.sync_to:
            sync_paths([results, sidecar, args.work / "manifests" / f"usage-{corpus}-{args.mode}.json"], args.sync_to)
    if not args.dry_run:
        write_json(args.work / "manifests" / f"run-complete-{args.mode}.json", {"mode": args.mode, "variant": variant})


def cmd_score(args):
    """Score every results file for one mode with the accounted wrapper."""
    import os
    import subprocess

    profile = load_profile(args.profile)
    _, variant = settings_for(profile, "metrics")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LLM_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
    for results in sorted(results_dir.glob("*.json")):
        corpus = results.stem
        out_dir = args.work / "scores" / args.judge_label / args.mode / corpus
        if (out_dir / "summary.json").exists() and not args.force:
            print(f"skip scored {corpus}")
            continue
        print(f"score {corpus} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        cmd = [
            args.bench_python, "-m", "bench_harness.common.score_wrapper",
            "--bench-root", str(args.bench_root), "--bench-python", args.bench_python,
            "--results", str(results), "--out-dir", str(out_dir),
            "--judge-mode", args.judge_mode, "--judge-model", args.judge_model,
            "--base-url", args.base_url, "--timeout", str(args.timeout),
            "--max-concurrent", str(args.max_concurrent), "--raw-log", str(out_dir / "raw_log.jsonl"),
        ]
        log_path = args.work / "logs" / f"score-{corpus}-{args.mode}.log"
        with log_path.open("w") as log:
            result = subprocess.run(cmd, cwd=args.bench_root, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"scored {corpus} exit={result.returncode}")
        if args.sync_to:
            sync_paths([out_dir], args.sync_to)


def cmd_status(args):
    """Print the corpus x stage completion matrix."""
    import json

    profile = load_profile(args.profile)
    _, variant = settings_for(profile, "metrics")
    print(f"variant={variant} profile={args.profile}")
    for corpus in corpus_names(args.work):
        index_dir = args.work / "indexes" / corpus / variant
        indexed = "indexed" if is_indexed(index_dir) else "missing"
        counts = {}
        for mode in ("local", "global"):
            sidecar = args.work / "results" / mode / f"{corpus}.sidecar.jsonl"
            counts[mode] = len(sidecar.read_text().splitlines()) if sidecar.exists() else 0
        scored = (args.work / "scores" / args.judge_label / "local" / corpus / "summary.json").exists()
        print(f"{corpus:14s} index={indexed:8s} local={counts['local']:5d} global={counts['global']:5d} scored_local={scored}")


def build_parser():
    """Build the orchestrate CLI parser."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="orchestrate")
    parser.add_argument("--work", type=Path, default=Path("/home/lru/bench-work/work"))
    parser.add_argument("--bench-root", type=Path, default=Path("/home/lru/bench-work/third_party/GraphRAG-Benchmark"))
    parser.add_argument("--python", default="/home/lru/graphrag/.venv/bin/python")
    parser.add_argument("--bench-python", default="/home/lru/bench-work/bench-venv/bin/python")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--api-key", default="localdummy")
    parser.add_argument("--sync-to", default=None)
    parser.add_argument("--dry-run", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index")
    run_p = sub.add_parser("run")
    run_p.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    run_p.add_argument("--concurrency", type=int, default=16)
    score_p = sub.add_parser("score")
    score_p.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    score_p.add_argument("--judge-label", default="vllm-awq7b")
    score_p.add_argument("--judge-mode", default="API")
    score_p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    score_p.add_argument("--base-url", default="http://100.111.32.94:8000/v1")
    score_p.add_argument("--timeout", type=int, default=300)
    score_p.add_argument("--max-concurrent", type=int, default=16)
    score_p.add_argument("--force", action="store_true")
    status_p = sub.add_parser("status")
    status_p.add_argument("--judge-label", default="vllm-awq7b")
    return parser


def main(argv=None):
    """Dispatch an orchestrate subcommand."""
    args = build_parser().parse_args(argv)
    handler = {"index": cmd_index, "run": cmd_run, "score": cmd_score, "status": cmd_status}[args.command]
    handler(args)


if __name__ == "__main__":
    main()

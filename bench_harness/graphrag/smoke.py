"""End-to-end smoke: extract_graph, build_communities, query, and score one corpus via the queue."""


def manifest_exit(path):
    """Return the integer exit field of a JSON manifest, or None."""
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("exit")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def stage_state(work, job_id):
    """Return the queue state for a job id, or None when absent."""
    from bench_harness.common.queue import find_job

    state, _ = find_job(work, job_id)
    return state


def _index_root(work, corpus, variant, index_dir):
    """Return an explicit or conventional index directory, or None."""
    from pathlib import Path

    if index_dir is None and (corpus is None or variant is None):
        return None
    return Path(index_dir) if index_dir else Path(work) / "indexes" / corpus / variant


def verify_extract(work, corpus=None, variant=None, index_dir=None):
    """Return True when the frozen extract graph tables are present."""
    from bench_harness.graphrag.support import is_extracted

    root = _index_root(work, corpus, variant, index_dir)
    return root is not None and is_extracted(root)


def verify_arm(work, corpus=None, variant=None, index_dir=None):
    """Return True when the armed index is complete."""
    from bench_harness.graphrag.support import is_indexed

    root = _index_root(work, corpus, variant, index_dir)
    return root is not None and is_indexed(root)


def verify_arm_resolved(work, corpus, profile, arm="leiden", runtime=None):
    """Return True when a ledger-resolved arm index is complete."""
    from pathlib import Path

    from bench_harness.common import ledger

    profile_name = profile.get("profile") if isinstance(profile, dict) else profile
    record = ledger.entry_for(
        work,
        corpus=corpus,
        kind="build_communities",
        arm=arm,
        profile=profile_name,
    )
    if record is None or not record.get("path"):
        return False
    index_dir = Path(work) / record["path"]
    return verify_arm(work, corpus, index_dir=index_dir)


def verify_run(
    work,
    corpus=None,
    bench_root=None,
    results_path=None,
    expected=None,
    arm=None,
    variant=None,
):
    """Return True when local results cover every expected question."""
    import json
    from pathlib import Path

    if results_path:
        path = Path(results_path)
    elif arm and variant:
        from bench_harness.common.paths import results_dir_for

        path = results_dir_for(work, arm, variant, "local") / f"{corpus}.json"
    else:
        from bench_harness.common.paths import legacy_results_dir_for

        path = legacy_results_dir_for(work, "local") / f"{corpus}.json"
    if not path.exists():
        return False
    try:
        rows = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    if expected is None:
        if bench_root is None or corpus is None:
            return False
        from bench_harness.graphrag.stages import expected_questions

        expected = expected_questions(Path(bench_root), corpus)
    return isinstance(rows, list) and len(rows) == expected


def verify_score(
    work, corpus=None, summary_path=None, arm=None, variant=None, judge_label=None
):
    """Return True when the local score summary exists."""
    from pathlib import Path

    if summary_path is None and corpus is None:
        return False
    if summary_path:
        path = Path(summary_path)
    elif arm and variant:
        from bench_harness.common.paths import score_out_dir_for

        path = (
            score_out_dir_for(
                work, judge_label or "vllm-qwen34b", arm, variant, "local", corpus
            )
            / "summary.json"
        )
    else:
        from bench_harness.common.paths import legacy_score_out_dir_for

        path = (
            legacy_score_out_dir_for(
                work, judge_label or "vllm-qwen34b", "local", corpus
            )
            / "summary.json"
        )
    return path.exists()


def build_jobs(work, corpus, reader_profile, extract_profile, runtime=None):
    """Build the extract, arm, run, and score jobs for the smoke pipeline."""
    from pathlib import Path

    from bench_harness.common import ledger
    from bench_harness.graphrag.enqueue import make_job, stamp_job_params
    from bench_harness.graphrag.profile_settings import extract_graph_settings
    from bench_harness.graphrag.variants import (
        canonical_hash_full,
        downstream_variant,
        extract_identity_for_settings,
        extract_settings_for,
    )

    _, extract_variant = extract_settings_for(
        extract_profile, "metrics", runtime=runtime
    )
    extract_settings = extract_graph_settings(extract_profile, "metrics")
    extract_token = extract_identity_for_settings(extract_settings)
    known_extract = ledger.entry_for(
        work,
        corpus=corpus,
        kind="extract_graph",
        settings_sha256=canonical_hash_full(extract_settings),
        extract_identity=extract_token,
        profile=extract_profile["profile"],
    )
    if known_extract is not None:
        extract_token = known_extract.get("extract_identity") or extract_token
        extract_variant = Path(known_extract["path"]).name
    extract_job = make_job(
        "extract_graph",
        corpus,
        extract_profile["profile"],
        extract_variant,
        priority=100,
    )
    arm_variant = downstream_variant(reader_profile, "leiden", extract_token)
    arm_job = make_job(
        "build_communities",
        corpus,
        reader_profile["profile"],
        arm_variant,
        depends_on=[extract_job["id"]],
        priority=50,
        params={"arm": "leiden"},
    )
    run_job = make_job(
        "query",
        corpus,
        reader_profile["profile"],
        arm_variant,
        depends_on=[arm_job["id"]],
        priority=40,
        params={"mode": "local", "arm": "leiden", "concurrency": 16},
    )
    reader = reader_profile.get("roles", {}).get("reader", {})
    score_job = make_job(
        "score",
        corpus,
        reader_profile["profile"],
        arm_variant,
        depends_on=[run_job["id"]],
        priority=30,
        params={
            "mode": "local",
            "arm": "leiden",
            "judge_label": "vllm-qwen34b",
            "judge_mode": "API",
            "judge_model": reader.get("model", ""),
            "base_url": reader.get("base_url", ""),
            "timeout": 300,
            "max_concurrent": 16,
        },
    )
    jobs = [extract_job, arm_job, run_job, score_job]
    return stamp_job_params(work, jobs), extract_variant, arm_variant


def enqueue_missing(work, job):
    """Enqueue a job only when its id is absent from every queue state."""
    from bench_harness.common.queue import enqueue

    return stage_state(work, job["id"]) is None and enqueue(work, job)


def wait_stage(work, job, verify, timeout_seconds):
    """Poll one job to completion, returning 0 only when verification passes."""
    import time
    from pathlib import Path

    log_path = Path(work) / "logs" / f"job-{job['id']}.log"
    deadline = time.monotonic() + timeout_seconds
    while True:
        state = stage_state(work, job["id"])
        if state == "done":
            if verify():
                print(f"{job['kind']} done {job['id']} verified", flush=True)
                return 0
            print(
                f"failed {job['kind']} {job['id']} verification log={log_path} hint=tail -n 100 {log_path}",
                flush=True,
            )
            return 1
        if state == "failed":
            print(
                f"failed {job['kind']} {job['id']} state=failed log={log_path} hint=tail -n 100 {log_path}",
                flush=True,
            )
            return 1
        if time.monotonic() >= deadline:
            print(
                f"failed {job['kind']} {job['id']} timeout state={state} log={log_path} hint=tail -n 100 {log_path}",
                flush=True,
            )
            return 1
        time.sleep(20)


def build_parser():
    """Build the smoke CLI parser."""
    import argparse
    from pathlib import Path

    from bench_harness.common.runtime import load_runtime

    runtime = load_runtime()
    parser = argparse.ArgumentParser(prog="smoke")
    parser.set_defaults(runtime=runtime)
    parser.add_argument("--work", type=Path, default=Path(runtime.work))
    parser.add_argument("--bench-root", type=Path, default=Path(runtime.bench_root))
    parser.add_argument("--python", default=runtime.python)
    parser.add_argument("--bench-python", default=runtime.bench_python)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--api-key", default="localdummy")
    parser.add_argument("--corpus", default="Novel-4128")
    parser.add_argument("--extract-profile", type=Path, default=None)
    parser.add_argument("--timeout-minutes", type=int, default=120)
    return parser


def main(argv=None):
    """Enqueue and poll the four smoke stages, returning a process exit code."""
    from bench_harness.graphrag.support import load_profile

    args = build_parser().parse_args(argv)
    if args.extract_profile is None:
        args.extract_profile = args.profile.parent / "qwen35llama.yaml"
    runtime = getattr(args, "runtime", None)
    reader_profile = load_profile(args.profile, runtime)
    extract_profile = load_profile(args.extract_profile, runtime)
    jobs, extract_variant, arm_variant = build_jobs(
        args.work, args.corpus, reader_profile, extract_profile, runtime=runtime
    )
    for job in jobs:
        enqueue_missing(args.work, job)
    checks = [
        lambda: verify_extract(args.work, args.corpus, extract_variant),
        lambda: verify_arm_resolved(
            args.work, args.corpus, reader_profile, runtime=runtime
        ),
        lambda: verify_run(
            args.work,
            args.corpus,
            bench_root=args.bench_root,
            arm="leiden",
            variant=arm_variant,
        ),
        lambda: verify_score(args.work, args.corpus, arm="leiden", variant=arm_variant),
    ]
    for job, check in zip(jobs, checks, strict=True):
        if wait_stage(args.work, job, check, args.timeout_minutes * 60) != 0:
            return 1
    print(f"smoke ok corpus={args.corpus}", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())

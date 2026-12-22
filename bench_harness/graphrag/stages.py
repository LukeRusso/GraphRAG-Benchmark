"""Query, scoring, and status commands for the Bench harness."""

from pathlib import Path

from bench_harness.common import ledger
from bench_harness.graphrag.support import (
    corpus_names,
    gpu_snapshot,
    is_extracted,
    is_indexed,
    load_profile,
    questions_file,
    sha256_file,
    sync_paths,
    write_json,
)
from bench_harness.graphrag.variants import entry_id_for, localise_settings


def _args_runtime(args):
    """Return the runtime carried by args, loading the configured default."""
    runtime = getattr(args, "runtime", None)
    if runtime is not None:
        return runtime
    from bench_harness.common.runtime import load_runtime

    return load_runtime()


def _ensure_server(profile):
    """Ensure the profile's model server is healthy before running."""
    from bench_harness.common.watchdog import ensure_server_for_profile

    if not ensure_server_for_profile(profile):
        print(
            f"warning: server for profile {profile.get('profile')} unhealthy after ensure",
            flush=True,
        )


def _profile_name(profile):
    """Return the profile name from a loaded profile mapping or name."""
    return profile.get("profile") if isinstance(profile, dict) else profile


def _work_relative(work, path):
    """Return path relative to work when it lies inside it."""
    path = Path(path)
    try:
        return str(path.relative_to(Path(work)))
    except ValueError:
        return str(path)


def _job_fields(args):
    """Return (job_id, attempt) carried by args or the environment."""
    import os

    job_id = getattr(args, "job_id", None) or os.environ.get("BENCH_JOB_ID")
    attempt = getattr(args, "attempt", None)
    if attempt is None:
        attempt = getattr(args, "job_attempt", None)
    if attempt is None and os.environ.get("BENCH_JOB_ATTEMPT"):
        try:
            attempt = int(os.environ["BENCH_JOB_ATTEMPT"])
        except ValueError:
            attempt = None
    return job_id, attempt


def emit_stage_completed(work, event, skip_hit=False):
    """Append one stage_completed record, warning instead of failing the stage."""
    event = dict(event)
    event["action"] = "stage_completed"
    entry_id = event.get("entry_id")
    if skip_hit and entry_id:
        existing = ledger.lookup_entry(work, entry_id)
        if existing is not None:
            for field in ("ts", "elapsed_s", "job_id", "attempt"):
                if existing.get(field) is not None:
                    event[field] = existing[field]
    try:
        return ledger.append_entry(work, event)
    except (OSError, TypeError, ValueError) as exc:
        print(f"warning: ledger append failed: {exc}", flush=True)
        return None


def stage_event(
    work,
    args,
    kind,
    corpus,
    arm,
    profile,
    variant,
    path,
    entry_id,
    settings_sha256,
    extract_identity,
    manifest_path,
    mode=None,
    exit_code=0,
    elapsed_s=None,
    detail=None,
):
    """Build a full stage_completed record event for one stage outcome."""
    job_id, attempt = _job_fields(args) if args is not None else (None, None)
    return {
        "job_id": job_id,
        "kind": kind,
        "corpus": corpus,
        "arm": arm,
        "profile": _profile_name(profile),
        "mode": mode,
        "variant": variant,
        "path": _work_relative(work, path) if path else None,
        "entry_id": entry_id,
        "extract_identity": extract_identity,
        "settings_sha256": settings_sha256,
        "attempt": attempt,
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "manifest_path": _work_relative(work, manifest_path) if manifest_path else None,
        "manifest_sha256": sha256_file(manifest_path) if manifest_path else None,
        "detail": detail,
    }


def resolve_entry(work, entry_id, what="index"):
    """Resolve one ledger entry to its record and directory, failing loudly."""
    if not entry_id:
        raise SystemExit(f"missing entry id for {what}")
    record = ledger.lookup_entry(work, entry_id)
    if record is None or not record.get("path"):
        raise SystemExit(f"missing ledger entry {entry_id} for {what}")
    index_dir = Path(work) / record["path"]
    if not index_dir.is_dir():
        raise SystemExit(
            f"ledger entry {entry_id} for {what} points at missing dir {index_dir}"
        )
    return record, index_dir


def index_record_for(args, corpus, profile, arm):
    """Return (record, index_dir) for a query/score predecessor, or (None, None)."""
    entry_id = getattr(args, "index_entry_id", None) or getattr(
        args, "input_entry_id", None
    )
    if entry_id:
        return resolve_entry(args.work, entry_id, what=f"{corpus} index")
    kind = "build_communities" if arm else "build_index"
    record = ledger.entry_for(
        args.work,
        corpus=corpus,
        kind=kind,
        arm=arm,
        profile=_profile_name(profile),
    )
    if record is None or not record.get("path"):
        return None, None
    index_dir = Path(args.work) / record["path"]
    if not index_dir.is_dir():
        return None, None
    return record, index_dir


def expected_questions(bench_root, corpus):
    """Return the Bench question count for one corpus."""
    import json

    rows = json.loads(questions_file(bench_root, corpus).read_text())
    return sum(1 for row in rows if row["source"] == corpus)


def run_queries(args):
    """Run one search mode over every indexed corpus."""
    import json
    import os
    import subprocess
    import time

    from bench_harness.common.served_metrics import backend_for, diff

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    arm = getattr(args, "arm", None)
    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
    results_dir.mkdir(parents=True, exist_ok=True)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    only = getattr(args, "only", None)
    failed = False
    for corpus in corpora:
        record, index_dir = index_record_for(args, corpus, profile, arm)
        if record is None:
            print(f"skip unindexed {corpus}")
            if only and corpus == only:
                failed = True
            continue
        variant = record.get("variant") or index_dir.name
        if not is_indexed(index_dir):
            print(f"skip unindexed {corpus} ({variant})")
            if only and corpus == only:
                failed = True
            continue
        results = results_dir / f"{corpus}.json"
        sidecar = results_dir / f"{corpus}.sidecar.jsonl"
        print(f"run {args.mode} {corpus} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        localise_settings(index_dir, runtime)
        if sidecar.exists():
            recorded = set()
            for line in sidecar.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    recorded.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue
            present = set()
            if results.exists():
                present = {row["id"] for row in json.loads(results.read_text())}
            if recorded != present:
                print(f"clearing inconsistent sidecar/results for {corpus}", flush=True)
                sidecar.unlink(missing_ok=True)
                results.unlink(missing_ok=True)
        _ensure_server(profile)
        backend = backend_for(profile)
        before = backend.snapshot()
        gpu_before = gpu_snapshot()
        started = time.time()
        log_path = args.work / "logs" / f"query-{corpus}-{args.mode}.log"
        with log_path.open("w") as log:
            try:
                result = subprocess.run(
                    [
                        args.python,
                        str(args.bench_root / "Examples/run_graphrag.py"),
                        "--root",
                        str(index_dir),
                        "--corpus",
                        corpus,
                        "--questions-file",
                        str(questions_file(args.bench_root, corpus)),
                        "--mode",
                        args.mode,
                        "--concurrency",
                        str(args.concurrency),
                        "--results",
                        str(results),
                        "--sidecar",
                        str(sidecar),
                    ],
                    cwd=args.bench_root,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=43200,
                    check=False,
                )
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = -9
        if returncode == 0:
            expected = expected_questions(args.bench_root, corpus)
            answered = len(json.loads(results.read_text())) if results.exists() else 0
            if answered != expected:
                print(
                    f"incomplete results for {corpus}: {answered}/{expected} answers, clearing for retry",
                    flush=True,
                )
                results.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                returncode = 1
        usage = {
            "corpus": corpus,
            "mode": args.mode,
            "variant": variant,
            "exit": returncode,
            "elapsed_s": round(time.time() - started),
            "prometheus": diff(before, backend.snapshot()),
            "sidecar_lines": len(sidecar.read_text().splitlines())
            if sidecar.exists()
            else 0,
        }
        gpu_after = gpu_snapshot()
        if gpu_before is not None:
            usage["gpu_before"] = gpu_before
        if gpu_after is not None:
            usage["gpu_after"] = gpu_after
        manifest_path = args.work / "manifests" / f"usage-{corpus}-{args.mode}.json"
        write_json(manifest_path, usage)
        query_entry_id = entry_id_for(
            "query",
            corpus,
            arm,
            _profile_name(profile),
            record.get("settings_sha256"),
            record.get("extract_identity"),
            f"{variant}-{args.mode}",
        )
        emit_stage_completed(
            args.work,
            stage_event(
                args.work,
                args,
                "query",
                corpus,
                arm,
                profile,
                variant,
                results,
                query_entry_id,
                record.get("settings_sha256"),
                record.get("extract_identity"),
                manifest_path,
                mode=args.mode,
                exit_code=returncode,
                elapsed_s=usage["elapsed_s"],
                detail={"index_entry_id": record.get("entry_id")},
            ),
        )
        print(f"ran {corpus} exit={returncode} elapsed={usage['elapsed_s']}s")
        if returncode != 0:
            failed = True
        if args.sync_to:
            sync_paths(
                [results, sidecar, manifest_path],
                args.sync_to,
            )
    if failed:
        raise SystemExit(1)


def run_score(args):
    """Score every results file for one mode with the accounted wrapper."""
    import os
    import subprocess
    import time

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    arm = getattr(args, "arm", None)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LLM_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
    scored = False
    failures = []
    for results in sorted(results_dir.glob("*.json")):
        corpus = results.stem
        if getattr(args, "only", None) and corpus != args.only:
            continue
        record, index_dir = index_record_for(args, corpus, profile, arm)
        if record is None:
            print(f"skip unindexed {corpus}")
            continue
        variant = record.get("variant") or index_dir.name
        if not is_indexed(index_dir):
            print(f"skip unindexed {corpus} ({variant})")
            continue
        out_dir = args.work / "scores" / args.judge_label / args.mode / corpus
        score_entry_id = entry_id_for(
            "score",
            corpus,
            arm,
            _profile_name(profile),
            record.get("settings_sha256"),
            record.get("extract_identity"),
            f"{variant}-{args.mode}-score",
        )
        detail = {
            "index_entry_id": record.get("entry_id"),
            "query_entry_id": getattr(args, "query_entry_id", None),
        }
        if (out_dir / "summary.json").exists() and not args.force:
            print(f"skip scored {corpus}")
            emit_stage_completed(
                args.work,
                stage_event(
                    args.work,
                    args,
                    "score",
                    corpus,
                    arm,
                    profile,
                    variant,
                    out_dir / "summary.json",
                    score_entry_id,
                    record.get("settings_sha256"),
                    record.get("extract_identity"),
                    out_dir / "summary.json",
                    mode=args.mode,
                    exit_code=0,
                    elapsed_s=0,
                    detail=detail,
                ),
                skip_hit=True,
            )
            scored = True
            continue
        print(f"score {corpus} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        _ensure_server(profile)
        cmd = [
            args.bench_python,
            "-m",
            "bench_harness.common.score_wrapper",
            "--bench-root",
            str(args.bench_root),
            "--bench-python",
            args.bench_python,
            "--results",
            str(results),
            "--out-dir",
            str(out_dir),
            "--judge-mode",
            args.judge_mode,
            "--judge-model",
            args.judge_model,
            "--base-url",
            args.base_url,
            "--timeout",
            str(args.timeout),
            "--max-concurrent",
            str(args.max_concurrent),
            "--raw-log",
            str(out_dir / "raw_log.jsonl"),
        ]
        log_path = args.work / "logs" / f"score-{corpus}-{args.mode}.log"
        started = time.time()
        with log_path.open("w") as log:
            result = subprocess.run(
                cmd,
                cwd=args.bench_root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        elapsed_s = round(time.time() - started)
        print(f"scored {corpus} exit={result.returncode}")
        manifest_path = (
            out_dir / "summary.json"
            if (out_dir / "summary.json").exists()
            else out_dir / "raw_log.jsonl"
        )
        emit_stage_completed(
            args.work,
            stage_event(
                args.work,
                args,
                "score",
                corpus,
                arm,
                profile,
                variant,
                out_dir,
                score_entry_id,
                record.get("settings_sha256"),
                record.get("extract_identity"),
                manifest_path,
                mode=args.mode,
                exit_code=result.returncode,
                elapsed_s=elapsed_s,
                detail=detail,
            ),
        )
        scored = True
        if result.returncode != 0:
            failures.append(corpus)
        if args.sync_to:
            sync_paths([out_dir], args.sync_to)

    if failures or (getattr(args, "only", None) and not args.dry_run and not scored):
        print(f"score failures={failures} scored={scored}", flush=True)
        raise SystemExit(1)


def cmd_status(args):
    """Print the corpus x stage completion matrix from the ledger."""
    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    profile_name = _profile_name(profile)
    arm = getattr(args, "arm", None)
    corpora = corpus_names(args.work)
    header_record = None
    if corpora:
        header_record = ledger.entry_for(
            args.work,
            corpus=corpora[0],
            kind="build_communities" if arm else "build_index",
            arm=arm,
            profile=profile_name,
        )
    if header_record is None:
        entries = [
            entry
            for entry in ledger.read_entries(args.work)
            if entry.get("profile") == profile_name
            and (not arm or entry.get("arm") == arm)
        ]
        header_record = entries[0] if entries else None
    header_variant = header_record.get("variant") if header_record else "-"
    print(f"variant={header_variant} profile={args.profile} arm={arm or '-'}")
    for corpus in corpora:
        if arm:
            extract_record = ledger.entry_for(
                args.work, corpus=corpus, kind="extract_graph"
            )
            arm_record = ledger.entry_for(
                args.work,
                corpus=corpus,
                kind="build_communities",
                arm=arm,
                profile=profile_name,
            )
            extracted = (
                "extracted"
                if extract_record is not None
                and is_extracted(Path(args.work) / extract_record["path"])
                else "missing"
            )
            armed = (
                "armed"
                if arm_record is not None
                and is_indexed(Path(args.work) / arm_record["path"])
                else "missing"
            )
            print(f"{corpus:14s} extract={extracted:10s} arm={armed:8s}")
            continue
        index_record = ledger.entry_for(
            args.work,
            corpus=corpus,
            kind="build_index",
            profile=profile_name,
        )
        indexed = (
            "indexed"
            if index_record is not None
            and is_indexed(Path(args.work) / index_record["path"])
            else "missing"
        )
        counts = {}
        for mode in ("local", "global"):
            sidecar = args.work / "results" / mode / f"{corpus}.sidecar.jsonl"
            counts[mode] = (
                len(sidecar.read_text().splitlines()) if sidecar.exists() else 0
            )
        scored = (
            args.work / "scores" / args.judge_label / "local" / corpus / "summary.json"
        ).exists()
        print(
            f"{corpus:14s} index={indexed:8s} local={counts['local']:5d} global={counts['global']:5d} scored_local={scored}"
        )

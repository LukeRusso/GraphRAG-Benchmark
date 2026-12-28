"""Query, scoring, and status commands for the Bench harness."""

from pathlib import Path

from bench_harness.common import ledger
from bench_harness.common.paths import (
    legacy_results_dir_for,
    legacy_score_out_dir_for,
    query_complete_name,
    results_dir_for,
    score_log_name,
    score_out_dir_for,
    usage_manifest_name,
)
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
    if not entry_id:
        return None, None
    return resolve_entry(args.work, entry_id, what=f"{corpus} index")


def expected_questions(bench_root, corpus):
    """Return the Bench question count for one corpus."""
    import json

    rows = json.loads(questions_file(bench_root, corpus).read_text())
    return sum(1 for row in rows if row["source"] == corpus)


def _sidecar_rows(sidecar):
    """Return parsed sidecar rows, skipping blank and broken lines."""
    import json

    rows = []
    for line in sidecar.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _job_for_args(args):
    """Return the queue job named by args, or None."""
    from bench_harness.common import queue as job_queue

    job_id, _attempt = _job_fields(args)
    if not job_id:
        return None
    _state, path = job_queue.find_job(args.work, job_id)
    if path is None:
        return None
    try:
        return job_queue.load_job(path)
    except (OSError, ValueError):
        return None


def _job_variant(job, corpus=None):
    """Return the downstream variant carried by a job for one corpus, or None."""
    if not job:
        return None
    if corpus is not None and job.get("corpus") and job.get("corpus") != corpus:
        return None
    params = job.get("params") if isinstance(job.get("params"), dict) else {}
    return job.get("variant") or params.get("variant") or None


def _downstream_query_variant(args, job, corpus):
    """Return the downstream query variant from args or the query job, or None."""
    return getattr(args, "variant", None) or _job_variant(job, corpus)


def _query_record_downstream_variant(work, query_entry_id, corpus):
    """Return the downstream variant stamped on a query record, or None."""
    if not query_entry_id:
        return None
    record = ledger.lookup_entry(work, query_entry_id)
    if record is None or record.get("corpus") not in (None, corpus):
        return None
    detail = record.get("detail") if isinstance(record.get("detail"), dict) else {}
    return detail.get("query_variant") or None


def _existing_score_summary(out_dir, legacy_out_dir, force, results_path=None):
    """Return the existing summary path that skips scoring, or None."""
    if force:
        return None
    summary = out_dir / "summary.json"
    if summary.exists():
        return summary
    legacy_summary = legacy_out_dir / "summary.json"
    if not legacy_summary.exists() or results_path is None:
        return None
    import json

    try:
        provenance = json.loads((legacy_out_dir / "provenance.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(provenance, dict):
        return None
    recorded_results_sha256 = provenance.get(
        "results_sha256", provenance.get("results_sha")
    )
    if not recorded_results_sha256 or recorded_results_sha256 != sha256_file(
        results_path
    ):
        return None
    return legacy_summary


def _job_created_ts(job):
    """Return a job created timestamp as epoch seconds, or None."""
    import datetime

    if not job:
        return None
    try:
        return datetime.datetime.fromisoformat(job.get("created")).timestamp()
    except (AttributeError, TypeError, ValueError):
        return None


def _current_index_entry_id(args, job):
    """Return the index entry id the current job targets."""
    params = job.get("params") if job and isinstance(job.get("params"), dict) else {}
    return (
        params.get("index_entry_id")
        or params.get("input_entry_id")
        or getattr(args, "index_entry_id", None)
        or getattr(args, "input_entry_id", None)
    )


def _sidecar_resumable(args, job, sidecar, rows):
    """Return True when sidecar rows provably belong to the current job."""
    stamped = {
        row.get("index_entry_id")
        for row in rows
        if isinstance(row, dict) and row.get("index_entry_id") is not None
    }
    if stamped:
        return stamped == {_current_index_entry_id(args, job)}
    created = _job_created_ts(job)
    return created is not None and sidecar.stat().st_mtime > created


def _result_ids(results):
    """Return the ids recorded in a results json file."""
    import json

    return {row["id"] for row in json.loads(results.read_text())}


def _expected_question_count(args, corpus):
    """Return the dataset question count for a corpus, or None."""
    import json

    try:
        questions = json.loads(questions_file(args.bench_root, corpus).read_text())
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(questions, list):
        return len(questions)
    return None


def _sweep_query_outputs(args, corpus, results, sidecar, expected_count=None):
    """Reconcile sidecar and results before a query run."""
    if results.exists() and sidecar.exists():
        rows = _sidecar_rows(sidecar)
        recorded = {row["id"] for row in rows if isinstance(row, dict) and "id" in row}
        if (
            expected_count is not None
            and len(recorded) == len(_result_ids(results)) == expected_count
        ):
            print(
                f"clearing complete sidecar/results for {corpus} for fresh rerun",
                flush=True,
            )
            sidecar.unlink(missing_ok=True)
            results.unlink(missing_ok=True)
        else:
            print(
                f"preserving sidecar and clearing inconsistent results for {corpus}",
                flush=True,
            )
            results.unlink(missing_ok=True)
        return
    if sidecar.exists():
        rows = _sidecar_rows(sidecar)
        if _sidecar_resumable(args, _job_for_args(args), sidecar, rows):
            print(f"preserving sidecar for {corpus} for resume", flush=True)
        else:
            print(
                f"clearing sidecar for {corpus}: rows do not match current job",
                flush=True,
            )
            sidecar.unlink(missing_ok=True)
        return
    if results.exists():
        print(f"clearing results without sidecar for {corpus}", flush=True)
        results.unlink(missing_ok=True)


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
    query_job = _job_for_args(args)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    only = getattr(args, "only", None)
    failed = False
    marker_variant = None
    for corpus in corpora:
        record, index_dir = index_record_for(args, corpus, profile, arm)
        if record is None:
            print(f"skip unindexed {corpus}")
            if only and corpus == only:
                failed = True
            continue
        index_variant = record.get("variant") or (
            index_dir.name if index_dir is not None else ""
        )
        if not is_indexed(index_dir):
            print(f"skip unindexed {corpus} ({index_variant})")
            if only and corpus == only:
                failed = True
            continue
        query_variant = _downstream_query_variant(args, query_job, corpus)
        if not query_variant:
            raise SystemExit(
                f"missing downstream query variant for {corpus}: "
                "pass --variant or run via its query job; "
                "refusing unscoped results path"
            )
        results_dir = results_dir_for(args.work, arm, query_variant, args.mode)
        marker_variant = query_variant
        results_dir.mkdir(parents=True, exist_ok=True)
        results = results_dir / f"{corpus}.json"
        sidecar = results_dir / f"{corpus}.sidecar.jsonl"
        print(f"run {args.mode} {corpus} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        localise_settings(index_dir, runtime)
        _sweep_query_outputs(
            args, corpus, results, sidecar, _expected_question_count(args, corpus)
        )
        _ensure_server(profile)
        backend = backend_for(profile)
        before = backend.snapshot()
        gpu_before = gpu_snapshot()
        started = time.time()
        log_path = args.work / "logs" / f"query-{corpus}-{args.mode}.log"
        cmd = [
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
        ]
        if record.get("entry_id"):
            cmd += ["--index-entry-id", record["entry_id"]]
        with log_path.open("a") as log:
            try:
                result = subprocess.run(
                    cmd,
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
        incomplete = False
        if returncode == 0:
            expected = expected_questions(args.bench_root, corpus)
            answered = len(json.loads(results.read_text())) if results.exists() else 0
            if answered != expected:
                print(
                    f"incomplete results for {corpus}: {answered}/{expected} answers, preserving sidecar/results for resume",
                    flush=True,
                )
                incomplete = True
                returncode = 1
        if returncode != 0 and not incomplete:
            print(
                f"preserving sidecar/results for {corpus} for resume after runner exit {returncode}",
                flush=True,
            )
        usage = {
            "corpus": corpus,
            "mode": args.mode,
            "variant": index_variant,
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
        manifest_path = (
            args.work
            / "manifests"
            / usage_manifest_name(corpus, arm, query_variant, args.mode)
        )
        write_json(manifest_path, usage)
        query_entry_id = entry_id_for(
            "query",
            corpus,
            arm,
            _profile_name(profile),
            record.get("settings_sha256"),
            record.get("extract_identity"),
            f"{index_variant}-{args.mode}",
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
                index_variant,
                results,
                query_entry_id,
                record.get("settings_sha256"),
                record.get("extract_identity"),
                manifest_path,
                mode=args.mode,
                exit_code=returncode,
                elapsed_s=usage["elapsed_s"],
                detail={
                    "index_entry_id": record.get("entry_id"),
                    "query_variant": query_variant,
                },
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
    if not args.dry_run and marker_variant:
        write_json(
            args.work
            / "manifests"
            / query_complete_name(arm, marker_variant, args.mode),
            {"mode": args.mode, "variant": marker_variant},
        )


def run_score(args):
    """Score every results file for one mode with the accounted wrapper."""
    import os
    import subprocess
    import time

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    arm = getattr(args, "arm", None)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LLM_API_KEY": args.api_key}
    scored = False
    failures = []
    score_job = _job_for_args(args)
    warned_index_fallback = False
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    for corpus in corpora:
        record, index_dir = index_record_for(args, corpus, profile, arm)
        if record is None:
            print(f"skip unindexed {corpus}")
            continue
        index_variant = record.get("variant") or (
            index_dir.name if index_dir is not None else ""
        )
        if not is_indexed(index_dir):
            print(f"skip unindexed {corpus} ({index_variant})")
            continue
        query_variant = (
            getattr(args, "variant", None)
            or _job_variant(score_job, corpus)
            or _query_record_downstream_variant(
                args.work, getattr(args, "query_entry_id", None), corpus
            )
        )
        if not query_variant:
            query_variant = index_variant
            if not warned_index_fallback:
                print(
                    f"warning: no downstream query variant for score of {corpus}; "
                    f"falling back to index variant {index_variant}",
                    flush=True,
                )
                warned_index_fallback = True
        results = results_dir_for(args.work, arm, query_variant, args.mode) / (
            f"{corpus}.json"
        )
        if not results.exists():
            print(f"skip missing results {corpus} ({results})")
            continue
        out_dir = score_out_dir_for(
            args.work, args.judge_label, arm, query_variant, args.mode, corpus
        )
        legacy_out_dir = legacy_score_out_dir_for(
            args.work, args.judge_label, args.mode, corpus
        )
        score_entry_id = entry_id_for(
            "score",
            corpus,
            arm,
            _profile_name(profile),
            record.get("settings_sha256"),
            record.get("extract_identity"),
            f"{index_variant}-{args.mode}-score",
        )
        detail = {
            "index_entry_id": record.get("entry_id"),
            "query_entry_id": getattr(args, "query_entry_id", None),
            "query_variant": query_variant,
        }
        existing_summary = _existing_score_summary(
            out_dir, legacy_out_dir, args.force, results
        )
        if existing_summary is not None:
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
                    index_variant,
                    existing_summary,
                    score_entry_id,
                    record.get("settings_sha256"),
                    record.get("extract_identity"),
                    existing_summary,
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
        log_path = (
            args.work / "logs" / score_log_name(corpus, arm, query_variant, args.mode)
        )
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
                index_variant,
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
            sidecar = legacy_results_dir_for(args.work, mode) / (
                f"{corpus}.sidecar.jsonl"
            )
            counts[mode] = (
                len(sidecar.read_text().splitlines()) if sidecar.exists() else 0
            )
        scored = (
            legacy_score_out_dir_for(args.work, args.judge_label, "local", corpus)
            / "summary.json"
        ).exists()
        print(
            f"{corpus:14s} index={indexed:8s} local={counts['local']:5d} global={counts['global']:5d} scored_local={scored}"
        )

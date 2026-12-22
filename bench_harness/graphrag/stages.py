"""Query, scoring, and status commands for the Bench harness."""

from bench_harness.graphrag.support import (
    corpus_names,
    gpu_snapshot,
    is_extracted,
    is_indexed,
    load_profile,
    questions_file,
    sync_paths,
    write_json,
)
from bench_harness.graphrag.variants import (
    downstream_variant_for,
    frozen_extract_variant,
    localise_settings,
    resolve_extract_identity,
    settings_for,
    settings_sha_for,
    variant_for,
)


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


def _append_ledger(work, entry):
    """Append one ledger entry, warning instead of failing the stage."""
    try:
        from bench_harness.common.ledger import append_entry

        append_entry(work, entry)
    except (OSError, TypeError, ValueError) as exc:
        print(f"warning: ledger append failed: {exc}", flush=True)


def _record_ledger(
    work, kind, corpus, arm, profile, variant, index_dir, exit_code, elapsed_s, runtime
):
    """Append a stage ledger entry with recomputed settings identity."""
    try:
        identity = ""
        if arm:
            hint = frozen_extract_variant(work, profile, runtime=runtime)
            identity = resolve_extract_identity(work, corpus, hint)
        try:
            sha = settings_sha_for(index_dir, work=work, corpus=corpus)
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            sha = None
        _append_ledger(
            work,
            {
                "kind": kind,
                "corpus": corpus,
                "arm": arm,
                "profile": profile.get("profile")
                if isinstance(profile, dict)
                else None,
                "variant": variant,
                "settings_sha256": sha
                or (variant.rsplit("-", 1)[-1] if variant else None),
                "extract_identity": identity or None,
                "exit_code": exit_code,
                "elapsed_s": elapsed_s,
            },
        )
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"warning: ledger append failed: {exc}", flush=True)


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
    variant = None
    resolved_variant = None
    for corpus in corpora:
        variant = variant_for(profile, arm, corpus, args.work, runtime)
        if variant is None:
            print(f"skip unindexed {corpus} ({variant})")
            if only and corpus == only:
                failed = True
            continue
        resolved_variant = variant
        index_dir = args.work / "indexes" / corpus / variant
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
        write_json(args.work / "manifests" / f"usage-{corpus}-{args.mode}.json", usage)
        _record_ledger(
            args.work,
            "query",
            corpus,
            arm,
            profile,
            variant,
            index_dir,
            returncode,
            usage["elapsed_s"],
            runtime,
        )
        print(f"ran {corpus} exit={returncode} elapsed={usage['elapsed_s']}s")
        if returncode != 0:
            failed = True
        if args.sync_to:
            sync_paths(
                [
                    results,
                    sidecar,
                    args.work / "manifests" / f"usage-{corpus}-{args.mode}.json",
                ],
                args.sync_to,
            )
    if failed:
        raise SystemExit(1)
    if not args.dry_run:
        write_json(
            args.work / "manifests" / f"query-complete-{args.mode}.json",
            {"mode": args.mode, "variant": resolved_variant},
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
    results_dir = args.work / "results" / args.mode
    scored = False
    failures = []
    for results in sorted(results_dir.glob("*.json")):
        corpus = results.stem
        if getattr(args, "only", None) and corpus != args.only:
            continue
        variant = variant_for(profile, arm, corpus, args.work, runtime)
        if variant is None:
            print(f"skip unindexed {corpus} ({variant})")
            continue
        if not is_indexed(args.work / "indexes" / corpus / variant):
            print(f"skip unindexed {corpus} ({variant})")
            continue
        out_dir = args.work / "scores" / args.judge_label / args.mode / corpus
        if (out_dir / "summary.json").exists() and not args.force:
            print(f"skip scored {corpus}")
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
        _record_ledger(
            args.work,
            "score",
            corpus,
            arm,
            profile,
            variant,
            args.work / "indexes" / corpus / variant,
            result.returncode,
            elapsed_s,
            runtime,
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
    """Print the corpus x stage completion matrix."""

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    arm = getattr(args, "arm", None)
    if arm:
        extract_variant = frozen_extract_variant(args.work, profile, runtime=runtime)
        corpora = corpus_names(args.work)
        identity = (
            resolve_extract_identity(args.work, corpora[0], extract_variant)
            if corpora
            else None
        )
        header_variant = downstream_variant_for(
            profile, arm, extract_variant, runtime=runtime, extract_identity=identity
        )
    else:
        header_variant = settings_for(profile, "metrics", runtime=runtime)[1]
    print(f"variant={header_variant} profile={args.profile} arm={arm or '-'}")
    for corpus in corpus_names(args.work):
        variant = variant_for(profile, arm, corpus, args.work, runtime)
        if arm:
            extract_variant = frozen_extract_variant(
                args.work, profile, runtime=runtime
            )
            extracted = (
                "extracted"
                if is_extracted(args.work / "indexes" / corpus / extract_variant)
                else "missing"
            )
            armed = (
                "armed"
                if variant is not None
                and is_indexed(args.work / "indexes" / corpus / variant)
                else "missing"
            )
            print(f"{corpus:14s} extract={extracted:10s} arm={armed:8s}")
            continue
        indexed = (
            "indexed"
            if variant is not None
            and is_indexed(args.work / "indexes" / corpus / variant)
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

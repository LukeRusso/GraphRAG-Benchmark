"""Stage commands for the Bench harness: index, extract, arm, run, score, status."""

from bench_harness.graphrag.support import (
    corpus_names,
    is_extracted,
    is_indexed,
    load_profile,
    parquet_counts,
    questions_file,
    sync_paths,
    write_json,
)
from bench_harness.graphrag.variants import (
    downstream_settings_for,
    downstream_variant_for,
    extract_settings_for,
    frozen_extract_variant,
    settings_for,
    variant_for,
    write_provenance,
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


def run_build_index(args):
    """Index every corpus not already built for the profile variant."""
    import os
    import shutil
    import subprocess
    import time

    from bench_harness.common.cache_audit import finish_reason_counts
    from bench_harness.common.served_metrics import backend_for, diff

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    failed = False
    for corpus in corpora:
        _, variant = settings_for(profile, "metrics", runtime=runtime)
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = args.work / "manifests" / f"build_index-{corpus}-{variant}.json"
        if manifest_path.exists() and is_indexed(index_dir):
            print(f"skip indexed {corpus} ({variant})")
            continue
        settings_text, _ = settings_for(profile, index_dir / "metrics", runtime=runtime)
        print(f"index {corpus} variant={variant} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        _ensure_server(profile)
        backend = backend_for(profile)
        before = backend.snapshot()
        if backend.name != "none" and before is None:
            raise SystemExit(
                f"{backend.name} metrics endpoint unreachable; refusing to index unmeasured"
            )
        (index_dir / "input").mkdir(parents=True, exist_ok=True)
        shutil.copy(
            args.work / "inputs" / f"{corpus}.txt",
            index_dir / "input" / f"{corpus}.txt",
        )
        (index_dir / "settings.yaml").write_text(settings_text)
        write_provenance(
            index_dir,
            profile,
            None,
            variant,
            variant.rsplit("-", 1)[-1],
            extract_variant=None,
        )
        log_path = args.work / "logs" / f"build_index-{corpus}.log"
        started = time.time()
        with log_path.open("w") as log:
            try:
                result = subprocess.run(
                    [
                        args.python,
                        "-m",
                        "graphrag",
                        "index",
                        "--root",
                        ".",
                        "--method",
                        "standard",
                    ],
                    cwd=index_dir,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=7200,
                    check=False,
                )
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = -9
        elapsed = round(time.time() - started)
        manifest = {
            "corpus": corpus,
            "variant": variant,
            "profile": profile["profile"],
            "exit": returncode,
            "elapsed_s": elapsed,
            "prometheus": diff(before, backend.snapshot()),
            "cache_audit": finish_reason_counts(index_dir / "cache"),
        }
        stats_path = index_dir / "output/stats.json"
        if stats_path.exists():
            import json

            stats = json.loads(stats_path.read_text())
            manifest["total_runtime_s"] = stats.get("total_runtime")
            manifest["workflows_s"] = {
                k: round(v["overall"], 1) for k, v in stats.get("workflows", {}).items()
            }
        manifest["counts"] = parquet_counts(index_dir)
        write_json(manifest_path, manifest)
        print(f"built {corpus} exit={returncode} elapsed={elapsed}s")
        if returncode != 0:
            failed = True
        if args.sync_to:
            sync_paths(
                [
                    index_dir / "cache",
                    index_dir / "metrics",
                    index_dir / "output/stats.json",
                    manifest_path,
                ],
                args.sync_to,
            )
    if failed:
        raise SystemExit(1)
    if not args.dry_run:
        write_json(
            args.work / "manifests/build_index-complete.json", {"variant": variant}
        )


def execute_stage(
    args,
    profile,
    corpus,
    variant,
    index_dir,
    manifest_path,
    stage,
    method,
    log_name,
    extra=None,
):
    """Run one indexing stage subprocess and write its per-stage manifest."""
    import os
    import subprocess
    import time

    from bench_harness.common.cache_audit import finish_reason_counts
    from bench_harness.common.served_metrics import backend_for, diff

    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    _ensure_server(profile)
    backend = backend_for(profile)
    before = backend.snapshot()
    if backend.name != "none" and before is None:
        raise SystemExit(
            f"{backend.name} metrics endpoint unreachable; refusing to index unmeasured"
        )
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    log_path = args.work / "logs" / log_name
    started = time.time()
    with log_path.open("w") as log:
        try:
            result = subprocess.run(
                [
                    args.python,
                    "-m",
                    "graphrag",
                    "index",
                    "--root",
                    ".",
                    "--method",
                    method,
                ],
                cwd=index_dir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=7200,
                check=False,
            )
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            returncode = -9
    elapsed = round(time.time() - started)
    manifest = {
        "corpus": corpus,
        "stage": stage,
        "variant": variant,
        "profile": profile["profile"],
        "exit": returncode,
        "elapsed_s": elapsed,
        "prometheus": diff(before, backend.snapshot()),
        "cache_audit": finish_reason_counts(index_dir / "cache"),
    }
    manifest.update(extra or {})
    stats_path = index_dir / "output/stats.json"
    if stats_path.exists():
        import json

        stats = json.loads(stats_path.read_text())
        manifest["total_runtime_s"] = stats.get("total_runtime")
        manifest["workflows_s"] = {
            k: round(v["overall"], 1) for k, v in stats.get("workflows", {}).items()
        }
    manifest["counts"] = parquet_counts(index_dir)
    write_json(manifest_path, manifest)
    print(f"{stage} {corpus} exit={returncode} elapsed={elapsed}s")
    if args.sync_to:
        sync_paths(
            [
                index_dir / "cache",
                index_dir / "metrics",
                index_dir / "output/stats.json",
                manifest_path,
            ],
            args.sync_to,
        )
    return returncode


def run_extract_graph(args):
    """Build the frozen Stage-A graph for every corpus not already extracted."""
    import shutil

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    variant = None
    failed = False
    for corpus in corpora:
        _, variant = extract_settings_for(profile, "metrics", runtime=runtime)
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = (
            args.work / "manifests" / f"extract_graph-{corpus}-{variant}.json"
        )
        if manifest_path.exists() and is_extracted(index_dir):
            print(f"skip extracted {corpus} ({variant})")
            continue
        settings_text, _ = extract_settings_for(
            profile, index_dir / "metrics", runtime=runtime
        )
        print(f"extract {corpus} variant={variant} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        (index_dir / "input").mkdir(parents=True, exist_ok=True)
        shutil.copy(
            args.work / "inputs" / f"{corpus}.txt",
            index_dir / "input" / f"{corpus}.txt",
        )
        (index_dir / "settings.yaml").write_text(settings_text)
        write_provenance(
            index_dir,
            profile,
            None,
            variant,
            variant.rsplit("-", 1)[-1],
            extract_variant=None,
        )
        if (
            execute_stage(
                args,
                profile,
                corpus,
                variant,
                index_dir,
                manifest_path,
                "extract_graph",
                "standard",
                f"extract_graph-{corpus}.log",
            )
            != 0
        ):
            failed = True
    if failed:
        raise SystemExit(1)
    if not args.dry_run and variant:
        write_json(args.work / "manifests/extract-complete.json", {"variant": variant})


def run_build_communities(args):
    """Build one downstream arm from the frozen Stage-A graph per corpus."""
    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    variant = None
    failed = False
    for corpus in corpora:
        extract_variant = frozen_extract_variant(args.work, profile, runtime=runtime)
        extract_dir = args.work / "indexes" / corpus / extract_variant / "output"
        variant = downstream_variant_for(
            profile, args.arm, extract_variant, runtime=runtime
        )
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = (
            args.work / "manifests" / f"build_communities-{corpus}-{variant}.json"
        )
        if manifest_path.exists() and is_indexed(index_dir):
            print(f"skip arm {args.arm} {corpus} ({variant})")
            continue
        settings_text, _ = downstream_settings_for(
            profile,
            args.arm,
            extract_dir,
            extract_variant,
            index_dir / "metrics",
            runtime=runtime,
        )
        print(f"arm {args.arm} {corpus} variant={variant} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "settings.yaml").write_text(settings_text)
        write_provenance(
            index_dir,
            profile,
            args.arm,
            variant,
            variant.rsplit("-", 1)[-1],
            extract_variant=extract_variant,
        )
        if (
            execute_stage(
                args,
                profile,
                corpus,
                variant,
                index_dir,
                manifest_path,
                "build_communities",
                "graph",
                f"build_communities-{corpus}-{args.arm}.log",
                extra={
                    "arm": args.arm,
                    "extract_variant": extract_variant,
                    "extract_dir": str(extract_dir),
                },
            )
            != 0
        ):
            failed = True
    if failed:
        raise SystemExit(1)
    if not args.dry_run and variant:
        write_json(
            args.work / "manifests/build_communities-complete.json",
            {"variant": variant, "arm": args.arm},
        )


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
    failed = False
    variant = None
    resolved_variant = None
    for corpus in corpora:
        variant = variant_for(profile, arm, corpus, args.work, runtime)
        if variant is None:
            print(f"skip unindexed {corpus} ({variant})")
            continue
        resolved_variant = variant
        index_dir = args.work / "indexes" / corpus / variant
        if not is_indexed(index_dir):
            print(f"skip unindexed {corpus} ({variant})")
            continue
        results = results_dir / f"{corpus}.json"
        sidecar = results_dir / f"{corpus}.sidecar.jsonl"
        print(f"run {args.mode} {corpus} dry_run={args.dry_run}")
        if args.dry_run:
            continue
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
        write_json(args.work / "manifests" / f"usage-{corpus}-{args.mode}.json", usage)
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

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    arm = getattr(args, "arm", None)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LLM_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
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
        with log_path.open("w") as log:
            result = subprocess.run(
                cmd,
                cwd=args.bench_root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        print(f"scored {corpus} exit={result.returncode}")
        if args.sync_to:
            sync_paths([out_dir], args.sync_to)


def cmd_status(args):
    """Print the corpus x stage completion matrix."""

    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    arm = getattr(args, "arm", None)
    if arm:
        extract_variant = frozen_extract_variant(args.work, profile, runtime=runtime)
        header_variant = downstream_variant_for(
            profile, arm, extract_variant, runtime=runtime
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

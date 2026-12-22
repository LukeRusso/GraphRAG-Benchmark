"""Build-stage commands: index, extract_graph, build_communities."""

from bench_harness.graphrag.stages import _args_runtime, _ensure_server
from bench_harness.graphrag.support import (
    corpus_names,
    gpu_snapshot,
    is_extracted,
    is_indexed,
    load_profile,
    parquet_counts,
    sync_paths,
    write_json,
)
from bench_harness.graphrag.variants import (
    downstream_settings_for,
    downstream_variant_for,
    extract_settings_for,
    frozen_extract_variant,
    localise_settings,
    resolve_extract_identity,
    settings_for,
    settings_sha_for,
    write_provenance,
)


def _append_ledger(work, entry):
    """Append one ledger entry, warning instead of failing the stage."""
    try:
        from bench_harness.common.ledger import append_entry

        append_entry(work, entry)
    except (OSError, TypeError, ValueError) as exc:
        print(f"warning: ledger append failed: {exc}", flush=True)


def _record_ledger(
    work,
    kind,
    corpus,
    arm,
    profile,
    variant,
    index_dir,
    exit_code,
    elapsed_s,
    extract_hint=None,
):
    """Append a stage ledger entry with recomputed settings identity."""
    try:
        try:
            identity = (
                resolve_extract_identity(work, corpus, extract_hint)
                if extract_hint
                else ""
            )
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            identity = ""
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
                else profile,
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
        _record_ledger(
            args.work,
            "build_index",
            corpus,
            None,
            profile,
            variant,
            index_dir,
            returncode,
            elapsed,
        )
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
    gpu_before = gpu_snapshot()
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
    gpu_after = gpu_snapshot()
    if gpu_before is not None:
        manifest["gpu_before"] = gpu_before
    if gpu_after is not None:
        manifest["gpu_after"] = gpu_after
    write_json(manifest_path, manifest)
    hint = (extra or {}).get("extract_variant") or (
        variant if stage == "extract_graph" else None
    )
    _record_ledger(
        args.work,
        stage,
        corpus,
        (extra or {}).get("arm") or getattr(args, "arm", None),
        profile,
        variant,
        index_dir,
        returncode,
        elapsed,
        extract_hint=hint,
    )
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
        extract_identity = resolve_extract_identity(args.work, corpus, extract_variant)
        extract_dir = args.work / "indexes" / corpus / extract_variant / "output"
        variant = downstream_variant_for(
            profile,
            args.arm,
            extract_variant,
            runtime=runtime,
            extract_identity=extract_identity,
        )
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = (
            args.work / "manifests" / f"build_communities-{corpus}-{variant}.json"
        )
        localise_settings(index_dir, runtime)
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
            extract_identity=extract_identity,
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

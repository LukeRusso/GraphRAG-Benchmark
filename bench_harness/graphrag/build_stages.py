"""Build-stage commands: index, extract_graph, build_communities."""

import json
from pathlib import Path

from bench_harness.common.paths import extract_complete_name
from bench_harness.graphrag.profile_settings import (
    extract_graph_settings,
    index_settings,
    post_extract_settings,
)
from bench_harness.graphrag.stages import (
    _args_runtime,
    _ensure_server,
    emit_stage_completed,
    stage_event,
)
from bench_harness.graphrag.support import (
    corpus_names,
    gpu_snapshot,
    is_extracted,
    is_indexed,
    load_profile,
    parquet_counts,
    resolve_entry,
    sha256_file,
    sync_paths,
    write_json,
)
from bench_harness.graphrag.variants import (
    arm_config_for,
    creation_stamp,
    downstream_settings_for,
    downstream_variant,
    extract_identity_for_settings,
    extract_settings_for,
    localise_settings,
    settings_for,
    stamp_with_outputs,
    write_provenance,
)


def _provenance_stamp(index_dir):
    """Return the creation stamp recorded in an index dir, or an empty dict."""
    path = Path(index_dir) / "provenance.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _rewrite_provenance(index_dir, profile, stamp, variant, extract_variant=None):
    """Rewrite provenance.json for a finalised stamp."""
    write_provenance(
        index_dir,
        profile,
        stamp.get("arm"),
        variant,
        stamp.get("settings_sha256"),
        extract_identity=stamp.get("extract_identity"),
        entry_id=stamp.get("entry_id"),
        extract_variant=extract_variant,
        output_sha256=stamp.get("output_sha256"),
        predecessor_entry_ids=stamp.get("predecessor_entry_ids"),
    )


def _emit_build_stage(
    args,
    profile,
    corpus,
    variant,
    index_dir,
    manifest_path,
    stage,
    stamp,
    exit_code,
    elapsed_s,
    skip_hit=False,
    detail=None,
):
    """Emit one full stage_completed record for a build stage."""
    emit_stage_completed(
        args.work,
        stage_event(
            args.work,
            args,
            stage,
            corpus,
            stamp.get("arm"),
            profile,
            variant,
            index_dir,
            stamp.get("entry_id"),
            stamp.get("settings_sha256"),
            stamp.get("extract_identity"),
            manifest_path,
            mode=None,
            exit_code=exit_code,
            elapsed_s=elapsed_s,
            detail=detail,
            output_sha256=stamp.get("output_sha256"),
            predecessor_entry_ids=stamp.get("predecessor_entry_ids"),
        ),
        skip_hit=skip_hit,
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
        settings_text, variant = settings_for(profile, "metrics", runtime=runtime)
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = args.work / "manifests" / f"build_index-{corpus}-{variant}.json"
        stamp = creation_stamp(
            "build_index",
            corpus,
            None,
            profile,
            index_settings(profile, str(index_dir / "metrics")),
            None,
            variant,
            predecessor_entry_ids=(
                [args.input_entry_id] if getattr(args, "input_entry_id", None) else []
            ),
        )
        if manifest_path.exists() and is_indexed(index_dir):
            print(f"skip indexed {corpus} ({variant})")
            stamp = stamp_with_outputs(stamp, "build_index", corpus, index_dir)
            _rewrite_provenance(index_dir, profile, stamp, variant)
            _emit_build_stage(
                args,
                profile,
                corpus,
                variant,
                index_dir,
                manifest_path,
                "build_index",
                stamp,
                0,
                0,
                skip_hit=True,
            )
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
            stamp["settings_sha256"],
            extract_identity=None,
            entry_id=stamp["entry_id"],
            extract_variant=None,
            predecessor_entry_ids=stamp["predecessor_entry_ids"],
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
            stats = json.loads(stats_path.read_text())
            manifest["total_runtime_s"] = stats.get("total_runtime")
            manifest["workflows_s"] = {
                k: round(v["overall"], 1) for k, v in stats.get("workflows", {}).items()
            }
        manifest["counts"] = parquet_counts(index_dir)
        write_json(manifest_path, manifest)
        if returncode == 0:
            stamp = stamp_with_outputs(stamp, "build_index", corpus, index_dir)
            _rewrite_provenance(index_dir, profile, stamp, variant)
        _emit_build_stage(
            args,
            profile,
            corpus,
            variant,
            index_dir,
            manifest_path,
            "build_index",
            stamp,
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
    stamp = _provenance_stamp(index_dir)
    for field in (
        "entry_id",
        "settings_sha256",
        "extract_identity",
        "arm",
        "predecessor_entry_ids",
    ):
        if (extra or {}).get(field) is not None:
            stamp[field] = extra[field]
    if stamp.get("arm") is None:
        stamp["arm"] = (extra or {}).get("arm") or getattr(args, "arm", None)
    if returncode == 0 and stamp.get("predecessor_entry_ids") is not None:
        predecessors = stamp["predecessor_entry_ids"]
        if stage == "extract_graph":
            fresh_input_sha256 = sha256_file(index_dir / "input" / f"{corpus}.txt")
            if fresh_input_sha256 is not None:
                predecessors = [fresh_input_sha256]
        stamp = stamp_with_outputs(
            stamp, stage, corpus, index_dir, predecessor_entry_ids=predecessors
        )
        _rewrite_provenance(
            index_dir,
            profile,
            stamp,
            variant,
            extract_variant=(extra or {}).get("extract_variant"),
        )
    _emit_build_stage(
        args,
        profile,
        corpus,
        variant,
        index_dir,
        manifest_path,
        stage,
        stamp,
        returncode,
        elapsed,
        detail={"extract_entry_id": getattr(args, "input_entry_id", None)},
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
    failed = False
    completed_variant = None
    for corpus in corpora:
        _, variant = extract_settings_for(profile, "metrics", runtime=runtime)
        completed_variant = variant
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = (
            args.work / "manifests" / f"extract_graph-{corpus}-{variant}.json"
        )
        extract_settings = extract_graph_settings(profile, str(index_dir / "metrics"))
        extract_identity = extract_identity_for_settings(extract_settings)
        input_sha256 = sha256_file(args.work / "inputs" / f"{corpus}.txt")
        stamp = creation_stamp(
            "extract_graph",
            corpus,
            None,
            profile,
            extract_settings,
            extract_identity,
            variant,
            predecessor_entry_ids=[input_sha256] if input_sha256 else [],
        )
        if manifest_path.exists() and is_extracted(index_dir):
            print(f"skip extracted {corpus} ({variant})")
            stamp = stamp_with_outputs(stamp, "extract_graph", corpus, index_dir)
            _rewrite_provenance(index_dir, profile, stamp, variant)
            _emit_build_stage(
                args,
                profile,
                corpus,
                variant,
                index_dir,
                manifest_path,
                "extract_graph",
                stamp,
                0,
                0,
                skip_hit=True,
            )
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
            stamp["settings_sha256"],
            extract_identity=extract_identity,
            entry_id=stamp["entry_id"],
            extract_variant=None,
            predecessor_entry_ids=stamp["predecessor_entry_ids"],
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
                extra={
                    "entry_id": stamp["entry_id"],
                    "settings_sha256": stamp["settings_sha256"],
                    "extract_identity": extract_identity,
                    "predecessor_entry_ids": stamp["predecessor_entry_ids"],
                },
            )
            != 0
        ):
            failed = True
    if failed:
        raise SystemExit(1)
    if not args.dry_run and completed_variant:
        write_json(
            args.work / "manifests" / extract_complete_name(completed_variant),
            {"variant": completed_variant},
        )


def _extract_predecessor(args, corpus):
    """Return (record, extract_dir) for the extract predecessor of an arm."""
    entry_id = getattr(args, "input_entry_id", None) or getattr(
        args, "extract_entry_id", None
    )
    if not entry_id:
        return None, None
    record, extract_root = resolve_entry(args.work, entry_id, what=f"{corpus} extract")
    return record, extract_root / "output"


def run_build_communities(args):
    """Build one downstream arm from the frozen Stage-A graph per corpus."""
    runtime = _args_runtime(args)
    profile = load_profile(args.profile, runtime)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    failed = False
    for corpus in corpora:
        record, extract_dir = _extract_predecessor(args, corpus)
        if record is None:
            if args.dry_run:
                extract_identity = extract_identity_for_settings(
                    extract_graph_settings(profile, "metrics")
                )
                extract_dir = Path("extract-placeholder/output")
                extract_name = "extract-placeholder"
            else:
                raise SystemExit(
                    f"missing extract ledger entry for {corpus}: "
                    "no extract_graph stage_completed record resolves"
                )
        else:
            extract_identity = record.get("extract_identity")
            extract_name = Path(record["path"]).name
            if not extract_identity:
                raise SystemExit(
                    f"extract ledger entry {record.get('entry_id')} for {corpus} "
                    "has no extract_identity stamp"
                )
        variant = downstream_variant(profile, args.arm, extract_identity)
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = (
            args.work / "manifests" / f"build_communities-{corpus}-{variant}.json"
        )
        arm_settings = post_extract_settings(
            profile,
            arm_config_for(profile, args.arm),
            str(extract_dir),
            str(index_dir / "metrics"),
        )
        stamp = creation_stamp(
            "build_communities",
            corpus,
            args.arm,
            profile,
            arm_settings,
            extract_identity,
            variant,
            predecessor_entry_ids=(
                [record["entry_id"]] if record and record.get("entry_id") else []
            ),
        )
        localise_settings(index_dir, runtime)
        if manifest_path.exists() and is_indexed(index_dir):
            print(f"skip arm {args.arm} {corpus} ({variant})")
            stamp = stamp_with_outputs(stamp, "build_communities", corpus, index_dir)
            _rewrite_provenance(
                index_dir, profile, stamp, variant, extract_variant=extract_name
            )
            _emit_build_stage(
                args,
                profile,
                corpus,
                variant,
                index_dir,
                manifest_path,
                "build_communities",
                stamp,
                0,
                0,
                skip_hit=True,
                detail={"extract_entry_id": record.get("entry_id") if record else None},
            )
            continue
        settings_text, _ = downstream_settings_for(
            profile,
            args.arm,
            extract_dir,
            extract_identity,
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
            stamp["settings_sha256"],
            extract_identity=extract_identity,
            entry_id=stamp["entry_id"],
            extract_variant=extract_name,
            predecessor_entry_ids=stamp["predecessor_entry_ids"],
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
                    "extract_variant": extract_name,
                    "extract_dir": str(extract_dir),
                    "entry_id": stamp["entry_id"],
                    "settings_sha256": stamp["settings_sha256"],
                    "extract_identity": extract_identity,
                    "predecessor_entry_ids": stamp["predecessor_entry_ids"],
                },
            )
            != 0
        ):
            failed = True
    if failed:
        raise SystemExit(1)

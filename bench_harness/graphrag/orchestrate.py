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


def extract_settings_for(profile, metrics_dir):
    """Return (yaml_text, variant) for a Stage-A extraction render."""
    import hashlib

    import yaml

    from bench_harness.graphrag.render_settings import render_extract

    canonical = yaml.safe_dump(render_extract(profile, "metrics"), sort_keys=False)
    variant = f"extract-{profile['profile']}-{hashlib.sha256(canonical.encode()).hexdigest()[:8]}"
    return yaml.safe_dump(render_extract(profile, str(metrics_dir)), sort_keys=False), variant


def arm_config_for(profile, arm):
    """Return downstream settings overrides for an arm name."""
    algorithms = {"leiden": "Leiden", "vdstar": "VDStar"}
    return {"cluster_graph": {"algorithm": algorithms.get(arm, arm)}}


def downstream_variant_for(profile, arm, extract_variant):
    """Return the Stage-B variant hash with the extract variant embedded."""
    import hashlib

    import yaml

    from bench_harness.graphrag.render_settings import render_downstream

    canonical = yaml.safe_dump(
        render_downstream(profile, arm_config_for(profile, arm), extract_variant, "metrics"),
        sort_keys=False,
    )
    return f"{arm}-{hashlib.sha256(canonical.encode()).hexdigest()[:8]}"


def downstream_settings_for(profile, arm, extract_dir, extract_variant, metrics_dir):
    """Return (yaml_text, variant) for a Stage-B arm render.

    The canonical hash input carries the extract variant in place of the
    absolute extract path, so downstream dirs invalidate with the extraction.
    """
    import yaml

    from bench_harness.graphrag.render_settings import render_downstream

    variant = downstream_variant_for(profile, arm, extract_variant)
    settings = render_downstream(profile, arm_config_for(profile, arm), str(extract_dir), str(metrics_dir))
    return yaml.safe_dump(settings, sort_keys=False), variant


def frozen_extract_variant(work, profile):
    """Return the frozen Stage-A variant, falling back to this profile's."""
    import json

    path = work / "manifests/extract-complete.json"
    if path.exists():
        return json.loads(path.read_text())["variant"]
    return extract_settings_for(profile, "metrics")[1]


def variant_for(profile, arm, work):
    """Return the index variant for a full run or a downstream arm."""
    if not arm:
        return settings_for(profile, "metrics")[1]
    extract_variant = frozen_extract_variant(work, profile)
    return downstream_variant_for(profile, arm, extract_variant)


def is_extracted(index_dir):
    """Return True when the Stage-A frozen graph tables are present."""
    return all(
        (index_dir / "output" / f"{name}.parquet").exists()
        for name in ("entities", "relationships", "text_units")
    )


def corpus_names(work):
    """Return corpus names in manifest order."""
    import json

    return [c["corpus_name"] for c in json.loads((work / "manifests/corpus.json").read_text())]


def questions_file(bench_root, corpus):
    """Return the Bench questions file for a corpus."""
    subset = "medical" if corpus == "Medical" else "novel"
    return bench_root / f"Datasets/Questions/{subset}_questions.json"


def expected_questions(bench_root, corpus):
    """Return the Bench question count for one corpus."""
    import json

    rows = json.loads(questions_file(bench_root, corpus).read_text())
    return sum(1 for row in rows if row["source"] == corpus)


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


def sync_paths(paths, target):
    """Rsync the given paths to a laptop-side mirror directory."""
    import subprocess

    existing = [str(p) for p in paths if p.exists()]
    if not existing or not target:
        return
    subprocess.run(["rsync", "-a", *existing, target], check=False)


def _ensure_server(profile):
    """Ensure the profile's model server is healthy before running."""
    from bench_harness.common.watchdog import ensure_server_for_profile

    if not ensure_server_for_profile(profile):
        print(
            f"warning: server for profile {profile.get('profile')} unhealthy after ensure",
            flush=True,
        )


def cmd_index(args):
    """Index every corpus not already built for the profile variant."""
    import os
    import shutil
    import subprocess
    import time

    from bench_harness.common.cache_audit import finish_reason_counts
    from bench_harness.common.served_metrics import backend_for, diff

    profile = load_profile(args.profile)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    failed = False
    for corpus in corpora:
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
        _ensure_server(profile)
        backend = backend_for(profile)
        before = backend.snapshot()
        if backend.name != "none" and before is None:
            raise SystemExit(f"{backend.name} metrics endpoint unreachable; refusing to index unmeasured")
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
            "prometheus": diff(before, backend.snapshot()),
            "cache_audit": finish_reason_counts(index_dir / "cache"),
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
        if returncode != 0:
            failed = True
        if args.sync_to:
            sync_paths([index_dir / "cache", index_dir / "metrics", index_dir / "output/stats.json", manifest_path], args.sync_to)
    if failed:
        raise SystemExit(1)
    if not args.dry_run:
        write_json(args.work / "manifests/index-complete.json", {"variant": variant})


def execute_stage(args, profile, corpus, variant, index_dir, manifest_path, stage, method, log_name, extra=None):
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
        raise SystemExit(f"{backend.name} metrics endpoint unreachable; refusing to index unmeasured")
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    log_path = args.work / "logs" / log_name
    started = time.time()
    with log_path.open("w") as log:
        try:
            result = subprocess.run(
                [args.python, "-m", "graphrag", "index", "--root", ".", "--method", method],
                cwd=index_dir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200,
            )
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            returncode = -9
    elapsed = round(time.time() - started)
    manifest = {
        "corpus": corpus, "stage": stage, "variant": variant, "profile": profile["profile"],
        "exit": returncode, "elapsed_s": elapsed,
        "prometheus": diff(before, backend.snapshot()),
        "cache_audit": finish_reason_counts(index_dir / "cache"),
    }
    manifest.update(extra or {})
    stats_path = index_dir / "output/stats.json"
    if stats_path.exists():
        import json

        stats = json.loads(stats_path.read_text())
        manifest["total_runtime_s"] = stats.get("total_runtime")
        manifest["workflows_s"] = {k: round(v["overall"], 1) for k, v in stats.get("workflows", {}).items()}
    manifest["counts"] = parquet_counts(index_dir)
    write_json(manifest_path, manifest)
    print(f"{stage} {corpus} exit={returncode} elapsed={elapsed}s")
    if args.sync_to:
        sync_paths([index_dir / "cache", index_dir / "metrics", index_dir / "output/stats.json", manifest_path], args.sync_to)
    return returncode


def cmd_extract(args):
    """Build the frozen Stage-A graph for every corpus not already extracted."""
    import shutil

    profile = load_profile(args.profile)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    variant = None
    failed = False
    for corpus in corpora:
        _, variant = extract_settings_for(profile, "metrics")
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = args.work / "manifests" / f"extract-{corpus}-{variant}.json"
        if manifest_path.exists() and is_extracted(index_dir):
            print(f"skip extracted {corpus} ({variant})")
            continue
        settings_text, _ = extract_settings_for(profile, index_dir / "metrics")
        print(f"extract {corpus} variant={variant} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        (index_dir / "input").mkdir(parents=True, exist_ok=True)
        shutil.copy(args.work / "inputs" / f"{corpus}.txt", index_dir / "input" / f"{corpus}.txt")
        (index_dir / "settings.yaml").write_text(settings_text)
        if execute_stage(args, profile, corpus, variant, index_dir, manifest_path,
                         "extract", "standard", f"extract-{corpus}.log") != 0:
            failed = True
    if failed:
        raise SystemExit(1)
    if not args.dry_run and variant:
        write_json(args.work / "manifests/extract-complete.json", {"variant": variant})


def cmd_arm(args):
    """Build one downstream arm from the frozen Stage-A graph per corpus."""
    profile = load_profile(args.profile)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    variant = None
    failed = False
    for corpus in corpora:
        extract_variant = frozen_extract_variant(args.work, profile)
        extract_dir = args.work / "indexes" / corpus / extract_variant / "output"
        variant = downstream_variant_for(profile, args.arm, extract_variant)
        index_dir = args.work / "indexes" / corpus / variant
        manifest_path = args.work / "manifests" / f"arm-{corpus}-{variant}.json"
        if manifest_path.exists() and is_indexed(index_dir):
            print(f"skip arm {args.arm} {corpus} ({variant})")
            continue
        settings_text, _ = downstream_settings_for(profile, args.arm, extract_dir, extract_variant, index_dir / "metrics")
        print(f"arm {args.arm} {corpus} variant={variant} dry_run={args.dry_run}")
        if args.dry_run:
            continue
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "settings.yaml").write_text(settings_text)
        if execute_stage(args, profile, corpus, variant, index_dir, manifest_path,
                         "arm", "graph", f"arm-{corpus}-{args.arm}.log",
                         extra={"arm": args.arm, "extract_variant": extract_variant, "extract_dir": str(extract_dir)}) != 0:
            failed = True
    if failed:
        raise SystemExit(1)
    if not args.dry_run and variant:
        write_json(args.work / "manifests/arm-complete.json", {"variant": variant, "arm": args.arm})




def cmd_run(args):
    """Run one search mode over every indexed corpus."""
    import json
    import os
    import subprocess
    import time

    from bench_harness.common.served_metrics import backend_for, diff

    profile = load_profile(args.profile)
    variant = variant_for(profile, getattr(args, "arm", None), args.work)
    env = {**os.environ, "GRAPHRAG_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
    results_dir.mkdir(parents=True, exist_ok=True)
    (args.work / "logs").mkdir(parents=True, exist_ok=True)
    corpora = [args.only] if getattr(args, "only", None) else corpus_names(args.work)
    failed = False
    for corpus in corpora:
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
        log_path = args.work / "logs" / f"run-{corpus}-{args.mode}.log"
        with log_path.open("w") as log:
            try:
                result = subprocess.run(
                    [args.python, str(args.bench_root / "Examples/run_graphrag.py"),
                     "--root", str(index_dir), "--corpus", corpus,
                     "--questions-file", str(questions_file(args.bench_root, corpus)),
                     "--mode", args.mode, "--concurrency", str(args.concurrency),
                     "--results", str(results), "--sidecar", str(sidecar)],
                    cwd=args.bench_root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=43200,
                )
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = -9
        if returncode == 0:
            expected = expected_questions(args.bench_root, corpus)
            answered = len(json.loads(results.read_text())) if results.exists() else 0
            if answered != expected:
                print(f"incomplete results for {corpus}: {answered}/{expected} answers, clearing for retry", flush=True)
                results.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                returncode = 1
        usage = {
            "corpus": corpus, "mode": args.mode, "variant": variant,
            "exit": returncode, "elapsed_s": round(time.time() - started),
            "prometheus": diff(before, backend.snapshot()),
            "sidecar_lines": len(sidecar.read_text().splitlines()) if sidecar.exists() else 0,
        }
        write_json(args.work / "manifests" / f"usage-{corpus}-{args.mode}.json", usage)
        print(f"ran {corpus} exit={returncode} elapsed={usage['elapsed_s']}s")
        if returncode != 0:
            failed = True
        if args.sync_to:
            sync_paths([results, sidecar, args.work / "manifests" / f"usage-{corpus}-{args.mode}.json"], args.sync_to)
    if failed:
        raise SystemExit(1)
    if not args.dry_run:
        write_json(args.work / "manifests" / f"run-complete-{args.mode}.json", {"mode": args.mode, "variant": variant})


def cmd_score(args):
    """Score every results file for one mode with the accounted wrapper."""
    import os
    import subprocess

    profile = load_profile(args.profile)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LLM_API_KEY": args.api_key}
    results_dir = args.work / "results" / args.mode
    for results in sorted(results_dir.glob("*.json")):
        corpus = results.stem
        if getattr(args, "only", None) and corpus != args.only:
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
    arm = getattr(args, "arm", None)
    variant = variant_for(profile, arm, args.work)
    print(f"variant={variant} profile={args.profile} arm={arm or '-'}")
    for corpus in corpus_names(args.work):
        if arm:
            extract_variant = frozen_extract_variant(args.work, profile)
            extracted = "extracted" if is_extracted(args.work / "indexes" / corpus / extract_variant) else "missing"
            armed = "armed" if is_indexed(args.work / "indexes" / corpus / variant) else "missing"
            print(f"{corpus:14s} extract={extracted:10s} arm={armed:8s}")
            continue
        index_dir = args.work / "indexes" / corpus / variant
        indexed = "indexed" if is_indexed(index_dir) else "missing"
        counts = {}
        for mode in ("local", "global"):
            sidecar = args.work / "results" / mode / f"{corpus}.sidecar.jsonl"
            counts[mode] = len(sidecar.read_text().splitlines()) if sidecar.exists() else 0
        scored = (args.work / "scores" / args.judge_label / "local" / corpus / "summary.json").exists()
        print(f"{corpus:14s} index={indexed:8s} local={counts['local']:5d} global={counts['global']:5d} scored_local={scored}")


def make_job(kind, corpus, profile_name, variant, depends_on=None, priority=100, params=None):
    """Build one queue job dict with a deterministic id."""
    import datetime

    mode = (params or {}).get("mode", "")
    arm = (params or {}).get("arm", "")
    suffix = f"-{mode}" if kind in ("run", "score") and mode else ""
    if kind in ("run", "score") and arm:
        suffix = f"-{arm}{suffix}"
    if kind == "score":
        suffix += f"-{(params or {}).get('judge_label', 'vllm-awq7b')}"
    return {
        "id": f"{kind}-{corpus}{suffix}-{variant}",
        "kind": kind,
        "corpus": corpus,
        "profile": profile_name,
        "variant": variant,
        "depends_on": depends_on or [],
        "priority": priority,
        "attempts": 0,
        "max_attempts": 3,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "params": params or {},
    }


def pipeline_jobs(args, corpora):
    """Build the full index/run/score DAG for the given corpora."""
    from bench_harness.common import queue as job_queue

    profile = load_profile(args.profile)
    _, variant = settings_for(profile, "metrics")
    grouped = job_queue.list_jobs(args.work)
    existing = {job["id"]: state for state, jobs in grouped.items() for job in jobs}
    jobs = []
    for corpus in corpora:
        if getattr(args, "arm", None):
            extract_variant = frozen_extract_variant(args.work, profile)
            extract_job = make_job("extract", corpus, profile["profile"], extract_variant, priority=100)
            jobs.append(extract_job)
            arm_variant = downstream_variant_for(profile, args.arm, extract_variant)
            arm_job = make_job(
                "arm", corpus, profile["profile"], arm_variant,
                depends_on=[extract_job["id"]], priority=150,
                params={"arm": args.arm, "extract_variant": extract_variant},
            )
            jobs.append(arm_job)
            for mode, run_priority, score_priority in (("local", 200, 300), ("global", 210, 310)):
                run_job = make_job(
                    "run", corpus, profile["profile"], arm_variant,
                    depends_on=[arm_job["id"]], priority=run_priority,
                    params={"mode": mode, "arm": args.arm, "concurrency": args.concurrency},
                )
                jobs.append(run_job)
                jobs.append(make_job(
                    "score", corpus, profile["profile"], arm_variant,
                    depends_on=[run_job["id"]], priority=score_priority,
                    params={
                        "mode": mode, "arm": args.arm, "judge_label": args.judge_label, "judge_mode": args.judge_mode,
                        "judge_model": args.judge_model, "base_url": args.base_url,
                        "timeout": args.timeout, "max_concurrent": args.max_concurrent,
                    },
                ))
            continue
        index_job = make_job("index", corpus, profile["profile"], variant, priority=100)
        jobs.append(index_job)
        for mode, run_priority, score_priority in (("local", 200, 300), ("global", 210, 310)):
            run_job = make_job(
                "run", corpus, profile["profile"], variant,
                depends_on=[index_job["id"]], priority=run_priority,
                params={"mode": mode, "concurrency": args.concurrency},
            )
            jobs.append(run_job)
            jobs.append(make_job(
                "score", corpus, profile["profile"], variant,
                depends_on=[run_job["id"]], priority=score_priority,
                params={
                    "mode": mode, "judge_label": args.judge_label, "judge_mode": args.judge_mode,
                    "judge_model": args.judge_model, "base_url": args.base_url,
                    "timeout": args.timeout, "max_concurrent": args.max_concurrent,
                },
            ))
    return jobs


def cmd_enqueue(args):
    """Add pipeline or single jobs to the queue."""
    from bench_harness.common import queue as job_queue

    if args.enqueue_kind == "pipeline":
        corpora = [args.only] if args.only else corpus_names(args.work)
        jobs = pipeline_jobs(args, corpora)
    else:
        if not args.only:
            raise SystemExit("--only corpus is required for single-job enqueue")
        profile = load_profile(args.profile)
        arm = getattr(args, "arm", None)
        _, variant = settings_for(profile, "metrics")
        grouped = job_queue.list_jobs(args.work)
        existing = {job["id"] for jobs in grouped.values() for job in jobs}
        index_id = make_job("index", args.only, profile["profile"], variant)["id"]
        extract_variant = frozen_extract_variant(args.work, profile)
        extract_id = make_job("extract", args.only, profile["profile"], extract_variant)["id"]
        arm_variant = downstream_variant_for(profile, arm, extract_variant) if arm else None
        arm_id = make_job("arm", args.only, profile["profile"], arm_variant or variant, params={"arm": arm or ""})["id"]
        run_params = {"mode": args.mode}
        if arm:
            run_params["arm"] = arm
        run_id = make_job("run", args.only, profile["profile"], arm_variant or variant, params=run_params)["id"]
        if args.enqueue_kind == "index":
            jobs = [make_job("index", args.only, profile["profile"], variant, priority=args.priority or 100)]
        elif args.enqueue_kind == "extract":
            jobs = [make_job("extract", args.only, profile["profile"], extract_variant, priority=args.priority or 100)]
        elif args.enqueue_kind == "arm":
            if not arm:
                raise SystemExit("--arm is required for arm jobs")
            deps = [extract_id] if extract_id in existing else []
            jobs = [make_job("arm", args.only, profile["profile"], arm_variant,
                              depends_on=deps, priority=args.priority or 150,
                              params={"arm": arm, "extract_variant": extract_variant})]
        elif args.enqueue_kind == "run":
            dep_id = arm_id if arm else index_id
            deps = [dep_id] if dep_id in existing else []
            jobs = [make_job("run", args.only, profile["profile"], arm_variant or variant, depends_on=deps,
                              priority=args.priority or 200,
                              params={**run_params, "concurrency": args.concurrency})]
        else:
            deps = [run_id] if run_id in existing else []
            jobs = [make_job("score", args.only, profile["profile"], arm_variant or variant, depends_on=deps,
                              priority=args.priority or 300,
                              params={**run_params, "judge_label": args.judge_label,
                                      "judge_mode": args.judge_mode, "judge_model": args.judge_model,
                                      "base_url": args.base_url, "timeout": args.timeout,
                                      "max_concurrent": args.max_concurrent})]
    created = sum(1 for job in jobs if job_queue.enqueue(args.work, job))
    print(f"enqueued {created} new jobs ({len(jobs) - created} already present)")


def cmd_queue(args):
    """List queue states or cancel a pending job."""
    from bench_harness.common import queue as job_queue

    if args.queue_action == "cancel":
        print("cancelled" if job_queue.cancel(args.work, args.job_id) else "not pending (no change)")
        return
    grouped = job_queue.list_jobs(args.work)
    for state in ("running", "pending", "done", "failed"):
        print(f"[{state}] {len(grouped[state])}")
        for job in grouped[state]:
            deps = ",".join(job.get("depends_on", [])) or "-"
            print(f"  {job['id']} pri={job.get('priority')} deps={deps} attempts={job.get('attempts', 0)}")


def _run_timed(cmd, cwd, log, env, timeout_s):
    """Run a command, killing its whole process group on timeout."""
    import os
    import signal
    import subprocess

    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return -9


def execute_job(args, job):
    """Execute one claimed job as a subprocess of this module."""

    params = job.get("params", {})
    profile_path = args.bench_root / "bench_harness/graphrag/profiles" / f"{job['profile']}.yaml"
    base = [
        args.python, "-m", "bench_harness.graphrag.orchestrate",
        "--work", str(args.work), "--bench-root", str(args.bench_root),
        "--python", args.python, "--bench-python", args.bench_python,
        "--profile", str(profile_path), "--api-key", args.api_key,
    ]
    if args.sync_to:
        base += ["--sync-to", args.sync_to]
    if job["kind"] == "index":
        cmd = [*base, "index", "--only", job["corpus"]]
        timeout_s = 7200
    elif job["kind"] == "extract":
        cmd = [*base, "extract", "--only", job["corpus"]]
        timeout_s = 7200
    elif job["kind"] == "arm":
        cmd = [*base, "arm", "--only", job["corpus"], "--arm", params.get("arm", "leiden")]
        timeout_s = 7200
    elif job["kind"] == "run":
        cmd = [*base, "run", "--mode", params.get("mode", "local"), "--only", job["corpus"],
               "--concurrency", str(params.get("concurrency", 16))]
        if params.get("arm"):
            cmd += ["--arm", params["arm"]]
        timeout_s = 43200
    else:
        cmd = [*base, "score", "--mode", params.get("mode", "local"), "--only", job["corpus"],
               "--judge-label", params.get("judge_label", "vllm-awq7b"),
               "--judge-mode", params.get("judge_mode", "API"),
               "--judge-model", params.get("judge_model", "Qwen/Qwen2.5-7B-Instruct-AWQ"),
               "--base-url", params.get("base_url", "http://100.111.32.94:8000/v1"),
               "--timeout", str(params.get("timeout", 300)),
               "--max-concurrent", str(params.get("max_concurrent", 16))]
        if params.get("arm"):
            cmd += ["--arm", params["arm"]]
        timeout_s = 7200
    log_path = args.work / "logs" / f"job-{job['id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        return _run_timed(cmd, args.bench_root, log, None, timeout_s)


def cmd_worker(args):
    """Run the queue worker loop until killed."""
    import time

    from bench_harness.common import queue as job_queue

    recovered = job_queue.recover(args.work)
    if recovered:
        print(f"recovered interrupted jobs: {recovered}", flush=True)
    idle_ticks = 0
    while True:
        ready = job_queue.ready_jobs(args.work)
        if not ready:
            idle_ticks += 1
            if idle_ticks % 120 == 0:
                print("worker idle, no ready jobs", flush=True)
            time.sleep(args.poll_seconds)
            continue
        idle_ticks = 0
        job = job_queue.claim(args.work, ready[0])
        print(f"claimed {job['id']}", flush=True)
        returncode = execute_job(args, job)
        if returncode == 0:
            job_queue.finish(args.work, job, "done", {"exit": 0})
            print(f"done {job['id']}", flush=True)
        else:
            job = job_queue.fail(args.work, job, {"exit": returncode})
            print(f"failed {job['id']} exit={returncode} attempts={job['attempts']}", flush=True)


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
    sub.add_parser("index").add_argument("--only", default=None)
    sub.add_parser("extract").add_argument("--only", default=None)
    arm_p = sub.add_parser("arm")
    arm_p.add_argument("--only", default=None)
    arm_p.add_argument("--arm", default="leiden")
    run_p = sub.add_parser("run")
    run_p.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    run_p.add_argument("--concurrency", type=int, default=16)
    run_p.add_argument("--only", default=None)
    run_p.add_argument("--arm", default=None)
    score_p = sub.add_parser("score")
    score_p.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    score_p.add_argument("--arm", default=None)
    score_p.add_argument("--judge-label", default="vllm-awq7b")
    score_p.add_argument("--judge-mode", default="API")
    score_p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    score_p.add_argument("--base-url", default="http://100.111.32.94:8000/v1")
    score_p.add_argument("--timeout", type=int, default=300)
    score_p.add_argument("--max-concurrent", type=int, default=16)
    score_p.add_argument("--force", action="store_true")
    score_p.add_argument("--only", default=None)
    enqueue_p = sub.add_parser("enqueue")
    enqueue_p.add_argument("enqueue_kind", choices=["pipeline", "index", "extract", "arm", "run", "score"])
    enqueue_p.add_argument("--only", default=None)
    enqueue_p.add_argument("--arm", default=None)
    enqueue_p.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    enqueue_p.add_argument("--priority", type=int, default=None)
    enqueue_p.add_argument("--concurrency", type=int, default=16)
    enqueue_p.add_argument("--judge-label", default="vllm-awq7b")
    enqueue_p.add_argument("--judge-mode", default="API")
    enqueue_p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    enqueue_p.add_argument("--base-url", default="http://100.111.32.94:8000/v1")
    enqueue_p.add_argument("--timeout", type=int, default=300)
    enqueue_p.add_argument("--max-concurrent", type=int, default=16)
    queue_p = sub.add_parser("queue")
    queue_p.add_argument("queue_action", choices=["list", "cancel"])
    queue_p.add_argument("job_id", nargs="?", default=None)
    worker_p = sub.add_parser("worker")
    worker_p.add_argument("--poll-seconds", type=int, default=15)
    status_p = sub.add_parser("status")
    status_p.add_argument("--judge-label", default="vllm-awq7b")
    status_p.add_argument("--arm", default=None)
    return parser


def main(argv=None):
    """Dispatch an orchestrate subcommand."""
    args = build_parser().parse_args(argv)
    handler = {
        "index": cmd_index, "extract": cmd_extract, "arm": cmd_arm,
        "run": cmd_run, "score": cmd_score, "status": cmd_status,
        "enqueue": cmd_enqueue, "queue": cmd_queue, "worker": cmd_worker,
    }[args.command]
    handler(args)


if __name__ == "__main__":
    main()

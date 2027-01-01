"""Job enqueueing for the Bench harness."""

from pathlib import Path

from bench_harness.common import ledger, records
from bench_harness.common.paths import results_dir_for
from bench_harness.graphrag.profile_settings import extract_graph_settings
from bench_harness.graphrag.support import corpus_names, load_profile
from bench_harness.graphrag.variants import (
    canonical_hash_full,
    downstream_variant,
    extract_identity_for_settings,
    extract_settings_for,
    query_variant_for,
    questions_sha256_for,
    settings_for,
)


def _known_entry(work, **wanted):
    """Return the entry id recorded for wanted stamps, or None."""
    record = records.latest_completion(
        work,
        kind=wanted.get("kind"),
        corpus=wanted.get("corpus"),
        arm=wanted.get("arm"),
        variant=wanted.get("variant"),
    )
    return record.get("entry_id") if record else None


def _known_query(work, corpus, mode, arm):
    """Return (query_entry_id, index_entry_id) from query records, or (None, None)."""
    latest = records.latest_completion(
        work, kind="query", corpus=corpus, arm=arm, mode=mode
    )
    if not latest:
        return None, None, None, None
    detail = latest.get("detail") if isinstance(latest.get("detail"), dict) else {}
    return (
        latest["entry_id"],
        detail.get("index_entry_id"),
        latest.get("variant"),
        detail.get("query_variant"),
    )


def _bench_root_for(args, runtime):
    """Return the bench root carried by args or runtime."""
    bench_root = getattr(args, "bench_root", None)
    if bench_root:
        return Path(bench_root)
    bench_root = getattr(runtime, "bench_root", None)
    if bench_root:
        return Path(bench_root)
    return Path(__file__).resolve().parents[2]


def _questions_sha256_for_enqueue(args, runtime, corpus):
    """Return the questions sha256 for one corpus at enqueue time."""
    return questions_sha256_for(
        _bench_root_for(args, runtime),
        corpus,
        getattr(args, "questions_file", None),
    )


def _resolve_query_index_record(work, corpus, arm, preset_entry_id=None):
    """Return the one completed build record a query for corpus and arm must target."""
    if preset_entry_id:
        record = ledger.lookup_entry(work, preset_entry_id)
        if record is None:
            raise SystemExit(
                f"preset index entry {preset_entry_id} not found in ledger "
                f"for {corpus} ({arm}); refusing to guess the index"
            )
        return record
    index_kind = "build_communities" if arm else "build_index"
    found = [
        record
        for record in records.read_records(work)
        if record.get("action") == "stage_completed"
        and record.get("kind") == index_kind
        and record.get("corpus") == corpus
        and record.get("arm") == arm
        and record.get("exit_code") == 0
        and record.get("entry_id")
        and record.get("variant")
    ]
    distinct = {}
    for record in found:
        distinct.setdefault(record["entry_id"], record)
    if not distinct:
        raise SystemExit(
            f"no completed build index for {corpus} ({arm}); "
            "build first or use pipeline enqueue"
        )
    if len(distinct) > 1:
        listing = ", ".join(
            f"{entry_id} ({record.get('variant')})"
            for entry_id, record in distinct.items()
        )
        raise SystemExit(
            f"multiple completed build indexes for {corpus} ({arm}): {listing}; "
            "pin one with --index-entry-id"
        )
    return next(iter(distinct.values()))


def _top_level_variant_with_scoped_results(work, corpus, mode, arm, record_variant):
    """Return the record top-level variant when its scoped results file exists."""
    if arm and record_variant:
        scoped_results = results_dir_for(work, record_variant, mode) / f"{corpus}.json"
        if scoped_results.exists():
            return record_variant
    return None


def _score_variant_for_query(
    work,
    corpus,
    mode,
    arm,
    runtime,
    extract_token,
    fallback_variant,
    query_entry_id=None,
):
    """Return the score variant resolved from the latest completed query.

    A preset query_entry_id pins one query record above the latest record:
    its detail query_variant wins, else its top-level variant counts only
    when its scoped results file exists, and otherwise enqueue fails loud
    rather than falling back to the latest record. Unpinned, the latest
    query record detail query_variant wins. Failing that, the record
    top-level variant counts only when its scoped results file exists, then
    a sole scoped results variant on disk, then the qwen34b32 downstream
    variant when only the legacy results path exists, and finally the
    supplied fallback variant.
    """
    if query_entry_id:
        pinned_record = ledger.lookup_entry(work, query_entry_id)
        if pinned_record is None:
            raise SystemExit(
                f"preset query entry {query_entry_id} not found in ledger "
                f"for {corpus} ({arm} {mode}); refusing to fall back "
                "to the latest query record"
            )
        if pinned_record.get("kind") != "query":
            raise SystemExit(
                f"preset query entry {query_entry_id} is a "
                f"{pinned_record.get('kind')} record, not a query record, "
                f"for {corpus} ({arm} {mode}); refusing to fall back "
                "to the latest query record"
            )
        pinned_detail = (
            pinned_record.get("detail")
            if isinstance(pinned_record.get("detail"), dict)
            else {}
        )
        if pinned_detail.get("query_variant"):
            return pinned_detail["query_variant"]
        validated_variant = _top_level_variant_with_scoped_results(
            work, corpus, mode, arm, pinned_record.get("variant")
        )
        if validated_variant:
            return validated_variant
        raise SystemExit(
            f"pinned query entry {query_entry_id} for {corpus} ({arm} {mode}) "
            "has no usable query variant (no detail query_variant and no "
            f"scoped results for top-level variant "
            f"{pinned_record.get('variant')}); refusing to fall back "
            "to the latest query record"
        )
    _, index_entry_id, record_variant, detail_query_variant = _known_query(
        work, corpus, mode, arm
    )
    if detail_query_variant:
        return detail_query_variant
    validated_variant = _top_level_variant_with_scoped_results(
        work, corpus, mode, arm, record_variant
    )
    if validated_variant:
        return validated_variant
    if arm:
        discovered_results = sorted(
            Path(work).glob(f"results/{arm}/*/{mode}/{corpus}.json")
        )
        if len(discovered_results) > 1:
            candidates = ", ".join(str(path) for path in discovered_results)
            raise SystemExit(
                f"multiple query results candidates for {corpus} "
                f"({arm} {mode}): {candidates}; delete the duplicates"
            )
        if discovered_results:
            return discovered_results[0].parent.parent.name
    if arm and (Path(work) / "results" / mode / f"{corpus}.json").exists():
        bench_root = Path(
            getattr(runtime, "bench_root", None) or Path(__file__).resolve().parents[2]
        )
        downstream_profile = load_profile(
            bench_root / "bench_harness/graphrag/profiles/qwen34b32.yaml", runtime
        )
        index_variant = record_variant
        if index_entry_id:
            index_record = ledger.lookup_entry(work, index_entry_id)
            if index_record is not None and index_record.get("variant"):
                index_variant = index_record["variant"]
        if not index_variant:
            index_variant = extract_token
        return query_variant_for(
            downstream_profile,
            arm,
            index_variant,
            questions_sha256_for(bench_root, corpus),
        )
    return fallback_variant


def stamp_job_params(work, jobs):
    """Stamp already-known predecessor entry ids onto job params, else null."""
    batch_ids = {job.get("id") for job in jobs}
    for job in jobs:
        params = job.setdefault("params", {})
        kind = job.get("kind")
        corpus = job.get("corpus")
        arm = params.get("arm") or job.get("arm")
        if kind in ("extract_graph", "build_index"):
            params["entry_id"] = params.get("entry_id") or _known_entry(
                work, corpus=corpus, kind=kind
            )
        elif kind == "build_communities":
            extract_entry_id = params.get("extract_entry_id") or _known_entry(
                work, corpus=corpus, kind="extract_graph"
            )
            if not extract_entry_id and not any(
                dep in batch_ids for dep in job.get("depends_on") or []
            ):
                raise SystemExit(
                    f"missing extract completion record for {corpus} ({arm}); "
                    f"refusing to enqueue {job.get('id')}"
                )
            params["extract_entry_id"] = extract_entry_id
            params["input_entry_id"] = extract_entry_id
            params["entry_id"] = params.get("entry_id") or _known_entry(
                work,
                corpus=corpus,
                kind=kind,
                arm=arm,
            )
        elif kind == "query":
            index_kind = "build_communities" if arm else "build_index"
            index_entry_id = params.get("index_entry_id") or _known_entry(
                work,
                corpus=corpus,
                kind=index_kind,
                arm=arm,
            )
            params["index_entry_id"] = index_entry_id
            params["input_entry_id"] = index_entry_id
        elif kind == "score":
            (
                query_entry_id,
                index_entry_id,
                _known_query_variant,
                _detail_query_variant,
            ) = _known_query(work, corpus, params.get("mode"), arm)
            if params.get("query_entry_id"):
                pinned_query_record = ledger.lookup_entry(
                    work, params["query_entry_id"]
                )
                if pinned_query_record is not None:
                    pinned_detail = (
                        pinned_query_record.get("detail")
                        if isinstance(pinned_query_record.get("detail"), dict)
                        else {}
                    )
                    index_entry_id = (
                        pinned_detail.get("index_entry_id")
                        or pinned_query_record.get("index_entry_id")
                        or index_entry_id
                    )
            if not index_entry_id:
                index_kind = "build_communities" if arm else "build_index"
                index_entry_id = _known_entry(
                    work,
                    corpus=corpus,
                    kind=index_kind,
                    arm=arm,
                )
            params["query_entry_id"] = params.get("query_entry_id") or query_entry_id
            params["index_entry_id"] = params.get("index_entry_id") or index_entry_id
            params["input_entry_id"] = params["index_entry_id"]
    return jobs


def make_job(
    kind, corpus, profile_name, variant, depends_on=None, priority=100, params=None
):
    """Build one queue job dict with a deterministic id."""
    import datetime

    mode = (params or {}).get("mode", "")
    arm = (params or {}).get("arm", "")
    suffix = f"-{mode}" if kind in ("query", "score") and mode else ""
    if kind in ("query", "score") and arm:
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
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
        "params": params or {},
    }


def pipeline_jobs(args, corpora):
    """Build the full index/run/score DAG for the given corpora."""
    from bench_harness.common.runtime import load_runtime

    runtime = getattr(args, "runtime", None) or load_runtime()
    profile = load_profile(args.profile, runtime)
    _, variant = settings_for(profile, "metrics", runtime=runtime)
    jobs = []
    for corpus in corpora:
        if getattr(args, "arm", None):
            extract_settings = extract_graph_settings(profile, "metrics")
            extract_token = extract_identity_for_settings(extract_settings)
            extract_variant = extract_settings_for(profile, "metrics", runtime=runtime)[
                1
            ]
            known_extract = ledger.entry_for(
                args.work,
                corpus=corpus,
                kind="extract_graph",
                settings_sha256=canonical_hash_full(extract_settings),
                extract_identity=extract_token,
                profile=profile["profile"],
            )
            if known_extract is not None:
                extract_token = known_extract.get("extract_identity") or extract_token
                extract_variant = Path(known_extract["path"]).name
            extract_job = make_job(
                "extract_graph",
                corpus,
                profile["profile"],
                extract_variant,
                priority=100,
            )
            jobs.append(extract_job)
            arm_variant = downstream_variant(profile, args.arm, extract_token)
            arm_job = make_job(
                "build_communities",
                corpus,
                profile["profile"],
                arm_variant,
                depends_on=[extract_job["id"]],
                priority=150,
                params={"arm": args.arm, "extract_variant": extract_variant},
            )
            jobs.append(arm_job)
            query_token = query_variant_for(
                profile,
                args.arm,
                arm_variant,
                _questions_sha256_for_enqueue(args, runtime, corpus),
            )
            for mode, run_priority, score_priority in (
                ("local", 200, 300),
                ("global", 210, 310),
            ):
                run_job = make_job(
                    "query",
                    corpus,
                    profile["profile"],
                    query_token,
                    depends_on=[arm_job["id"]],
                    priority=run_priority,
                    params={
                        "mode": mode,
                        "arm": args.arm,
                        "concurrency": args.concurrency,
                    },
                )
                jobs.append(run_job)
                jobs.append(
                    make_job(
                        "score",
                        corpus,
                        profile["profile"],
                        query_token,
                        depends_on=[run_job["id"]],
                        priority=score_priority,
                        params={
                            "mode": mode,
                            "arm": args.arm,
                            "judge_label": args.judge_label,
                            "judge_mode": args.judge_mode,
                            "judge_model": args.judge_model,
                            "base_url": args.base_url,
                            "timeout": args.timeout,
                            "max_concurrent": args.max_concurrent,
                        },
                    )
                )
            continue
        index_job = make_job(
            "build_index", corpus, profile["profile"], variant, priority=100
        )
        jobs.append(index_job)
        for mode, run_priority, score_priority in (
            ("local", 200, 300),
            ("global", 210, 310),
        ):
            run_job = make_job(
                "query",
                corpus,
                profile["profile"],
                variant,
                depends_on=[index_job["id"]],
                priority=run_priority,
                params={"mode": mode, "concurrency": args.concurrency},
            )
            jobs.append(run_job)
            jobs.append(
                make_job(
                    "score",
                    corpus,
                    profile["profile"],
                    variant,
                    depends_on=[run_job["id"]],
                    priority=score_priority,
                    params={
                        "mode": mode,
                        "judge_label": args.judge_label,
                        "judge_mode": args.judge_mode,
                        "judge_model": args.judge_model,
                        "base_url": args.base_url,
                        "timeout": args.timeout,
                        "max_concurrent": args.max_concurrent,
                    },
                )
            )
    return stamp_job_params(args.work, jobs)


def cmd_enqueue(args):
    """Add pipeline or single jobs to the queue."""
    from bench_harness.common import queue as job_queue

    if args.enqueue_kind == "pipeline":
        corpora = [args.only] if args.only else corpus_names(args.work)
        jobs = pipeline_jobs(args, corpora)
    else:
        if not args.only:
            raise SystemExit("--only corpus is required for single-job enqueue")
        from bench_harness.common.runtime import load_runtime

        runtime = getattr(args, "runtime", None) or load_runtime()
        profile = load_profile(args.profile, runtime)
        arm = getattr(args, "arm", None)
        _, variant = settings_for(profile, "metrics", runtime=runtime)
        grouped = job_queue.list_jobs(args.work)
        existing = {job["id"] for jobs in grouped.values() for job in jobs}
        extract_settings = extract_graph_settings(profile, "metrics")
        extract_token = extract_identity_for_settings(extract_settings)
        extract_variant = extract_settings_for(profile, "metrics", runtime=runtime)[1]
        known_extract = ledger.entry_for(
            args.work,
            corpus=args.only,
            kind="extract_graph",
            settings_sha256=canonical_hash_full(extract_settings),
            extract_identity=extract_token,
            profile=profile["profile"],
        )
        if known_extract is None:
            known_extract = ledger.entry_for(
                args.work, corpus=args.only, kind="extract_graph"
            )
        if known_extract is not None:
            extract_token = known_extract.get("extract_identity") or extract_token
            extract_variant = Path(known_extract["path"]).name
        extract_id = make_job(
            "extract_graph", args.only, profile["profile"], extract_variant
        )["id"]
        arm_variant = downstream_variant(profile, arm, extract_token) if arm else None
        preset_query_entry_id = (
            getattr(args, "query_entry_id", None)
            if args.enqueue_kind == "score"
            else None
        )
        query_variant = _score_variant_for_query(
            args.work,
            args.only,
            args.mode,
            arm,
            runtime,
            extract_token,
            arm_variant or variant,
            query_entry_id=preset_query_entry_id,
        )
        run_params = {"mode": args.mode}
        if arm:
            run_params["arm"] = arm
        if preset_query_entry_id:
            run_params["query_entry_id"] = preset_query_entry_id
        run_id = make_job(
            "query",
            args.only,
            profile["profile"],
            query_variant,
            params=run_params,
        )["id"]
        if args.enqueue_kind == "build_index":
            jobs = [
                make_job(
                    "build_index",
                    args.only,
                    profile["profile"],
                    variant,
                    priority=args.priority or 100,
                )
            ]
        elif args.enqueue_kind == "extract_graph":
            jobs = [
                make_job(
                    "extract_graph",
                    args.only,
                    profile["profile"],
                    extract_variant,
                    priority=args.priority or 100,
                )
            ]
        elif args.enqueue_kind == "build_communities":
            if not arm:
                raise SystemExit("--arm is required for arm jobs")
            deps = [extract_id] if extract_id in existing else []
            jobs = [
                make_job(
                    "build_communities",
                    args.only,
                    profile["profile"],
                    arm_variant,
                    depends_on=deps,
                    priority=args.priority or 150,
                    params={"arm": arm, "extract_variant": extract_variant},
                )
            ]
        elif args.enqueue_kind == "query":
            query_job_variant = arm_variant or variant
            dep_variant = query_job_variant
            if arm:
                index_record = _resolve_query_index_record(
                    args.work,
                    args.only,
                    arm,
                    getattr(args, "index_entry_id", None),
                )
                dep_variant = index_record.get("variant") or dep_variant
                query_job_variant = query_variant_for(
                    profile,
                    arm,
                    dep_variant,
                    _questions_sha256_for_enqueue(args, runtime, args.only),
                )
                run_params["index_entry_id"] = index_record.get("entry_id")
            dep_id = make_job(
                "build_communities" if arm else "build_index",
                args.only,
                profile["profile"],
                dep_variant,
                params={"arm": arm or ""},
            )["id"]
            deps = [dep_id] if dep_id in existing else []
            jobs = [
                make_job(
                    "query",
                    args.only,
                    profile["profile"],
                    query_job_variant,
                    depends_on=deps,
                    priority=args.priority or 200,
                    params={**run_params, "concurrency": args.concurrency},
                )
            ]
        else:
            deps = [run_id] if run_id in existing else []
            jobs = [
                make_job(
                    "score",
                    args.only,
                    profile["profile"],
                    query_variant,
                    depends_on=deps,
                    priority=args.priority or 300,
                    params={
                        **run_params,
                        "judge_label": args.judge_label,
                        "judge_mode": args.judge_mode,
                        "judge_model": args.judge_model,
                        "base_url": args.base_url,
                        "timeout": args.timeout,
                        "max_concurrent": args.max_concurrent,
                    },
                )
            ]
    stamp_job_params(args.work, jobs)
    statuses = [job_queue.enqueue(args.work, job) for job in jobs]
    print(
        f"enqueued {statuses.count('created')} new jobs "
        f"({statuses.count('skipped')} already present, "
        f"{statuses.count('replaced-cancelled')} replaced-cancelled)"
    )

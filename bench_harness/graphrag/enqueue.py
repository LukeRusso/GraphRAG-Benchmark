"""Job enqueueing and queue operations for the Bench harness."""

from bench_harness.graphrag.support import corpus_names, load_profile
from bench_harness.graphrag.variants import (
    downstream_variant_for,
    frozen_extract_variant,
    settings_for,
)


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
            extract_variant = frozen_extract_variant(
                args.work, profile, runtime=runtime
            )
            extract_job = make_job(
                "extract_graph",
                corpus,
                profile["profile"],
                extract_variant,
                priority=100,
            )
            jobs.append(extract_job)
            arm_variant = downstream_variant_for(
                profile, args.arm, extract_variant, runtime=runtime
            )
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
            for mode, run_priority, score_priority in (
                ("local", 200, 300),
                ("global", 210, 310),
            ):
                run_job = make_job(
                    "query",
                    corpus,
                    profile["profile"],
                    arm_variant,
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
                        arm_variant,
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
        from bench_harness.common.runtime import load_runtime

        runtime = getattr(args, "runtime", None) or load_runtime()
        profile = load_profile(args.profile, runtime)
        arm = getattr(args, "arm", None)
        _, variant = settings_for(profile, "metrics", runtime=runtime)
        grouped = job_queue.list_jobs(args.work)
        existing = {job["id"] for jobs in grouped.values() for job in jobs}
        index_id = make_job("build_index", args.only, profile["profile"], variant)["id"]
        extract_variant = frozen_extract_variant(args.work, profile, runtime=runtime)
        extract_id = make_job(
            "extract_graph", args.only, profile["profile"], extract_variant
        )["id"]
        arm_variant = (
            downstream_variant_for(profile, arm, extract_variant, runtime=runtime)
            if arm
            else None
        )
        arm_id = make_job(
            "build_communities",
            args.only,
            profile["profile"],
            arm_variant or variant,
            params={"arm": arm or ""},
        )["id"]
        run_params = {"mode": args.mode}
        if arm:
            run_params["arm"] = arm
        run_id = make_job(
            "query",
            args.only,
            profile["profile"],
            arm_variant or variant,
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
            dep_id = arm_id if arm else index_id
            deps = [dep_id] if dep_id in existing else []
            jobs = [
                make_job(
                    "query",
                    args.only,
                    profile["profile"],
                    arm_variant or variant,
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
                    arm_variant or variant,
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
    created = sum(1 for job in jobs if job_queue.enqueue(args.work, job))
    print(f"enqueued {created} new jobs ({len(jobs) - created} already present)")


def cmd_queue(args):
    """List queue states, cancel a pending job, or retry a finished job."""
    from bench_harness.common import queue as job_queue

    if args.queue_action == "cancel":
        print(
            "cancelled"
            if job_queue.cancel(args.work, args.job_id)
            else "not pending (no change)"
        )
        return
    if args.queue_action == "retry":
        print(
            "retried"
            if job_queue.retry(args.work, args.job_id)
            else "not done/failed (no change)"
        )
        return
    grouped = job_queue.list_jobs(args.work)
    for state in ("running", "pending", "done", "failed"):
        print(f"[{state}] {len(grouped[state])}")
        for job in grouped[state]:
            deps = ",".join(job.get("depends_on", [])) or "-"
            print(
                f"  {job['id']} pri={job.get('priority')} deps={deps} attempts={job.get('attempts', 0)}"
            )

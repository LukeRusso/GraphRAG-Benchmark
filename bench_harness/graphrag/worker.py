"""Queue worker and job enqueueing for the Bench harness."""

from bench_harness.common.runtime import load_runtime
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
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
        "params": params or {},
    }


def pipeline_jobs(args, corpora):
    """Build the full index/run/score DAG for the given corpora."""
    profile = load_profile(args.profile)
    _, variant = settings_for(profile, "metrics")
    jobs = []
    for corpus in corpora:
        if getattr(args, "arm", None):
            extract_variant = frozen_extract_variant(args.work, profile)
            extract_job = make_job(
                "extract", corpus, profile["profile"], extract_variant, priority=100
            )
            jobs.append(extract_job)
            arm_variant = downstream_variant_for(profile, args.arm, extract_variant)
            arm_job = make_job(
                "arm",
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
                    "run",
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
        index_job = make_job("index", corpus, profile["profile"], variant, priority=100)
        jobs.append(index_job)
        for mode, run_priority, score_priority in (
            ("local", 200, 300),
            ("global", 210, 310),
        ):
            run_job = make_job(
                "run",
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
        profile = load_profile(args.profile)
        arm = getattr(args, "arm", None)
        _, variant = settings_for(profile, "metrics")
        grouped = job_queue.list_jobs(args.work)
        existing = {job["id"] for jobs in grouped.values() for job in jobs}
        index_id = make_job("index", args.only, profile["profile"], variant)["id"]
        extract_variant = frozen_extract_variant(args.work, profile)
        extract_id = make_job(
            "extract", args.only, profile["profile"], extract_variant
        )["id"]
        arm_variant = (
            downstream_variant_for(profile, arm, extract_variant) if arm else None
        )
        arm_id = make_job(
            "arm",
            args.only,
            profile["profile"],
            arm_variant or variant,
            params={"arm": arm or ""},
        )["id"]
        run_params = {"mode": args.mode}
        if arm:
            run_params["arm"] = arm
        run_id = make_job(
            "run",
            args.only,
            profile["profile"],
            arm_variant or variant,
            params=run_params,
        )["id"]
        if args.enqueue_kind == "index":
            jobs = [
                make_job(
                    "index",
                    args.only,
                    profile["profile"],
                    variant,
                    priority=args.priority or 100,
                )
            ]
        elif args.enqueue_kind == "extract":
            jobs = [
                make_job(
                    "extract",
                    args.only,
                    profile["profile"],
                    extract_variant,
                    priority=args.priority or 100,
                )
            ]
        elif args.enqueue_kind == "arm":
            if not arm:
                raise SystemExit("--arm is required for arm jobs")
            deps = [extract_id] if extract_id in existing else []
            jobs = [
                make_job(
                    "arm",
                    args.only,
                    profile["profile"],
                    arm_variant,
                    depends_on=deps,
                    priority=args.priority or 150,
                    params={"arm": arm, "extract_variant": extract_variant},
                )
            ]
        elif args.enqueue_kind == "run":
            dep_id = arm_id if arm else index_id
            deps = [dep_id] if dep_id in existing else []
            jobs = [
                make_job(
                    "run",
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


def _run_timed(cmd, cwd, log, env, timeout_s):
    """Run a command, killing its whole process group on timeout."""
    import os
    import signal
    import subprocess

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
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
    profile_path = (
        args.bench_root / "bench_harness/graphrag/profiles" / f"{job['profile']}.yaml"
    )
    base = [
        args.python,
        "-m",
        "bench_harness.graphrag.orchestrate",
        "--work",
        str(args.work),
        "--bench-root",
        str(args.bench_root),
        "--python",
        args.python,
        "--bench-python",
        args.bench_python,
        "--profile",
        str(profile_path),
        "--api-key",
        args.api_key,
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
        cmd = [
            *base,
            "arm",
            "--only",
            job["corpus"],
            "--arm",
            params.get("arm", "leiden"),
        ]
        timeout_s = 7200
    elif job["kind"] == "run":
        cmd = [
            *base,
            "run",
            "--mode",
            params.get("mode", "local"),
            "--only",
            job["corpus"],
            "--concurrency",
            str(params.get("concurrency", 16)),
        ]
        if params.get("arm"):
            cmd += ["--arm", params["arm"]]
        timeout_s = 43200
    else:
        cmd = [
            *base,
            "score",
            "--mode",
            params.get("mode", "local"),
            "--only",
            job["corpus"],
            "--judge-label",
            params.get("judge_label", "vllm-awq7b"),
            "--judge-mode",
            params.get("judge_mode", "API"),
            "--judge-model",
            params.get("judge_model", "Qwen/Qwen2.5-7B-Instruct-AWQ"),
            "--base-url",
            params.get("base_url", f"http://{load_runtime().bind_host}:8000/v1"),
            "--timeout",
            str(params.get("timeout", 300)),
            "--max-concurrent",
            str(params.get("max_concurrent", 16)),
        ]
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
            print(
                f"failed {job['id']} exit={returncode} attempts={job['attempts']}",
                flush=True,
            )

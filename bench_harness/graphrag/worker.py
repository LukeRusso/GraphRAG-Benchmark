"""Queue worker for the Bench harness."""

import os

from bench_harness.common import ledger, records
from bench_harness.common.gpu_sampler import start_sampler, stop_sampler
from bench_harness.common.runtime import load_runtime

KIND_TIMEOUTS = {
    "build_index": 7200,
    "extract_graph": 7200,
    "build_communities": 7200,
    "query": 43200,
    "score": 43200,
}


def actor_identity():
    """Return this worker's actor identity: hostname plus Slurm id or pid."""
    return records.actor_identity()


def _kind_timeout(kind):
    """Return the execution timeout for a job kind."""
    return KIND_TIMEOUTS.get(kind, 43200)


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


def _localise_base_url(url, runtime):
    """Rebuild a local judge base URL on the runtime bind host."""
    from urllib.parse import urlparse, urlunparse

    from bench_harness.graphrag.variants import is_local_host

    if not url or not isinstance(url, str):
        return url
    parsed = urlparse(url)
    if not parsed.hostname or not is_local_host(parsed.hostname):
        return url
    netloc = str(runtime.bind_host)
    if parsed.username:
        auth = parsed.username
        if parsed.password:
            auth = f"{auth}:{parsed.password}"
        netloc = f"{auth}@{netloc}"
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    return urlunparse(parsed._replace(netloc=netloc))


def _latest_completion_record(work, dep_id):
    """Return the latest successful completion record for a dependency job."""
    found = records.records_for_job(work, dep_id)
    stage = [
        record
        for record in found
        if record.get("action") == "stage_completed"
        and record.get("exit_code") == 0
        and record.get("entry_id")
    ]
    if stage:
        return stage[-1]
    finished = [
        record
        for record in found
        if record.get("action") == "job_finished"
        and record.get("exit_code") == 0
        and record.get("entry_id")
    ]
    return finished[-1] if finished else None


def _fallback_record(work, corpus, kind, arm, profile):
    """Return the latest successful ledger record matching predecessor stamps."""
    record = ledger.entry_for(
        work,
        corpus=corpus,
        kind=kind,
        arm=arm,
        profile=profile,
        settings_sha256=None,
        extract_identity=None,
    )
    if record is None or not record.get("entry_id"):
        return None
    candidates = [
        item
        for item in ledger._stage_completed(work)
        if item.get("entry_id")
        and item.get("kind") == kind
        and (corpus is None or item.get("corpus") == corpus)
        and (arm is None or item.get("arm") == arm)
        and (profile is None or item.get("profile") == profile)
    ]
    if not candidates:
        return record
    return max(
        candidates,
        key=lambda item: (
            str(item.get("ts") or ""),
            str(item.get("entry_id") or ""),
        ),
    )


def _log_fallback(job, dep, kind, entry_id):
    """Print one line naming ledger fallback resolution for a predecessor."""
    print(
        f"fallback: job {job.get('id')} predecessor {kind} for dep {dep} "
        f"resolved via ledger.entry_for entry_id={entry_id}",
        flush=True,
    )


def resolve_predecessor_params(work, job):
    """Resolve predecessor entry ids from completion records, else ledger fallback."""
    params = job.get("params") if isinstance(job.get("params"), dict) else {}
    deps = job.get("depends_on") or []
    kind = job.get("kind")
    corpus = job.get("corpus")
    profile = job.get("profile") or params.get("profile")
    arm = params.get("arm") or job.get("arm")
    resolved = {}
    if kind == "build_communities":
        entry_id = params.get("extract_entry_id") or params.get("input_entry_id")
        found = False
        for dep in deps:
            record = _latest_completion_record(work, dep)
            if record is not None:
                entry_id = record["entry_id"]
                found = True
                break
        if not found and not entry_id and deps:
            record = _fallback_record(work, corpus, "extract_graph", None, profile)
            if record is not None:
                entry_id = record["entry_id"]
                _log_fallback(job, deps[0], "extract_graph", entry_id)
        if entry_id:
            resolved["extract_entry_id"] = entry_id
            resolved["input_entry_id"] = entry_id
        elif deps:
            raise SystemExit(
                f"missing extract completion record for job {job.get('id')} "
                f"dependencies {deps}"
            )
    elif kind == "query":
        entry_id = params.get("index_entry_id") or params.get("input_entry_id")
        found = False
        for dep in deps:
            record = _latest_completion_record(work, dep)
            if record is not None:
                entry_id = record["entry_id"]
                found = True
                break
        pred_kind = "build_communities" if arm else "build_index"
        if not found and not entry_id and deps:
            record = _fallback_record(work, corpus, pred_kind, arm, profile)
            if record is not None:
                entry_id = record["entry_id"]
                _log_fallback(job, deps[0], pred_kind, entry_id)
        if entry_id:
            resolved["index_entry_id"] = entry_id
            resolved["input_entry_id"] = entry_id
        elif deps:
            raise SystemExit(
                f"missing index completion record for job {job.get('id')} "
                f"dependencies {deps}"
            )
    elif kind == "score":
        query_entry_id = params.get("query_entry_id")
        index_entry_id = params.get("index_entry_id") or params.get("input_entry_id")
        found = False
        for dep in deps:
            record = _latest_completion_record(work, dep)
            if record is not None:
                query_entry_id = record["entry_id"]
                detail = (
                    record.get("detail")
                    if isinstance(record.get("detail"), dict)
                    else {}
                )
                index_entry_id = detail.get("index_entry_id") or record["entry_id"]
                found = True
                break
        if not found and deps:
            record = _fallback_record(work, corpus, "query", arm, profile)
            if record is not None:
                query_entry_id = record["entry_id"]
                detail = (
                    record.get("detail")
                    if isinstance(record.get("detail"), dict)
                    else {}
                )
                if detail.get("index_entry_id"):
                    index_entry_id = detail["index_entry_id"]
                _log_fallback(job, deps[0], "query", query_entry_id)
            if not index_entry_id:
                pred_kind = "build_communities" if arm else "build_index"
                record = _fallback_record(work, corpus, pred_kind, arm, profile)
                if record is not None:
                    index_entry_id = record["entry_id"]
                    _log_fallback(job, deps[0], pred_kind, index_entry_id)
        if index_entry_id:
            resolved["index_entry_id"] = index_entry_id
            resolved["input_entry_id"] = index_entry_id
        if query_entry_id:
            resolved["query_entry_id"] = query_entry_id
        if deps and not index_entry_id:
            raise SystemExit(
                f"missing query completion record for job {job.get('id')} "
                f"dependencies {deps}"
            )
    return resolved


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
    if job.get("id"):
        base += [
            "--job-id",
            job["id"],
            "--attempt",
            str(job.get("attempts", 0)),
        ]
    input_entry_id = (
        params.get("input_entry_id")
        or params.get("extract_entry_id")
        or params.get("index_entry_id")
    )
    if input_entry_id:
        base += ["--input-entry-id", input_entry_id]
    if params.get("extract_entry_id"):
        base += ["--extract-entry-id", params["extract_entry_id"]]
    if params.get("index_entry_id"):
        base += ["--index-entry-id", params["index_entry_id"]]
    if params.get("query_entry_id"):
        base += ["--query-entry-id", params["query_entry_id"]]
    if job["kind"] == "build_index":
        cmd = [*base, "build_index", "--only", job["corpus"]]
        timeout_s = _kind_timeout(job["kind"])
    elif job["kind"] == "extract_graph":
        cmd = [*base, "extract_graph", "--only", job["corpus"]]
        timeout_s = _kind_timeout(job["kind"])
    elif job["kind"] == "build_communities":
        cmd = [
            *base,
            "build_communities",
            "--only",
            job["corpus"],
            "--arm",
            params.get("arm", "leiden"),
        ]
        timeout_s = _kind_timeout(job["kind"])
    elif job["kind"] == "query":
        cmd = [
            *base,
            "query",
            "--mode",
            params.get("mode", "local"),
            "--only",
            job["corpus"],
            "--concurrency",
            str(params.get("concurrency", 16)),
        ]
        if params.get("arm"):
            cmd += ["--arm", params["arm"]]
        timeout_s = _kind_timeout(job["kind"])
    else:
        runtime = getattr(args, "runtime", None) or load_runtime()
        base_url = _localise_base_url(
            params.get("base_url", f"http://{runtime.bind_host}:8000/v1"),
            runtime,
        )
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
            base_url,
            "--timeout",
            str(params.get("timeout", 300)),
            "--max-concurrent",
            str(params.get("max_concurrent", 16)),
        ]
        if params.get("arm"):
            cmd += ["--arm", params["arm"]]
        timeout_s = _kind_timeout(job["kind"])
    log_path = args.work / "logs" / f"job-{job['id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    gpu_path = args.work / "logs" / f"gpu-{job['id']}.csv"
    with log_path.open("a") as log:
        sampler = start_sampler(gpu_path)
        try:
            return _run_timed(cmd, args.bench_root, log, None, timeout_s)
        finally:
            stop_sampler(sampler)


def cmd_worker(args):
    """Run the queue worker loop until killed, or one job with --once."""
    import time

    from bench_harness.common import queue as job_queue

    actor = getattr(args, "actor", None) or actor_identity()
    once = bool(getattr(args, "once", False))
    budget = getattr(args, "time_budget_s", None)
    recovered = job_queue.recover(args.work, actor=actor)
    if recovered:
        print(f"recovered interrupted jobs: {recovered}", flush=True)
    idle_ticks = 0
    while True:
        ready = job_queue.ready_jobs(args.work)
        if not ready:
            if once:
                return 3
            idle_ticks += 1
            if idle_ticks % 120 == 0:
                print("worker idle, no ready jobs", flush=True)
            time.sleep(getattr(args, "poll_seconds", 15))
            continue
        idle_ticks = 0
        if budget is not None and budget < _kind_timeout(ready[0].get("kind")):
            return 3
        job = job_queue.claim(
            args.work,
            ready[0],
            actor=actor,
            resolved_params=resolve_predecessor_params(args.work, ready[0]) or None,
        )
        print(f"claimed {job['id']}", flush=True)
        started = time.monotonic()
        returncode = execute_job(args, job)
        elapsed_s = round(time.monotonic() - started, 3)
        detail = {"exit": returncode, "elapsed_s": elapsed_s}
        if returncode == 0:
            job_queue.finish(args.work, job, "done", detail)
            print(f"done {job['id']}", flush=True)
        else:
            job = job_queue.fail(args.work, job, detail)
            print(
                f"failed {job['id']} exit={returncode} attempts={job['attempts']}",
                flush=True,
            )
        if "BENCH_NO_GIT" not in os.environ:
            records.commit_work(args.work, f"worker: {job['id']}")
        if once:
            return 0 if returncode == 0 else 1

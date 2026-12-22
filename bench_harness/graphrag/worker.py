"""Queue worker for the Bench harness."""

from bench_harness.common.gpu_sampler import start_sampler, stop_sampler
from bench_harness.common.runtime import load_runtime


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
    if job["kind"] == "build_index":
        cmd = [*base, "build_index", "--only", job["corpus"]]
        timeout_s = 7200
    elif job["kind"] == "extract_graph":
        cmd = [*base, "extract_graph", "--only", job["corpus"]]
        timeout_s = 7200
    elif job["kind"] == "build_communities":
        cmd = [
            *base,
            "build_communities",
            "--only",
            job["corpus"],
            "--arm",
            params.get("arm", "leiden"),
        ]
        timeout_s = 7200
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
        timeout_s = 43200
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
        timeout_s = 43200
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

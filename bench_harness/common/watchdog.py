"""Watchdog for Bench tmux sessions on the desktop.

Ensures the model server required by the active queue job's profile is
healthy (starting it via tmux when needed) and relaunches the queue
worker when it dies. Server specs come from a profile's optional serve
block, falling back to the legacy vLLM session for hosted_vllm roles.
"""

import atexit
import os
import shutil
import subprocess

from bench_harness.common.runtime import load_runtime, substitute
from bench_harness.common.served_metrics import VllmBackend, backend_for

SERVER_SESSIONS = (
    "vllm",
    "vllm34",
    "vllm34-32k",
    "vllm25",
    "vllm-gemma4",
    "llamasrv35",
    "llamasrv-gemma",
    "llamasrv",
)
BOOT_GRACE_POLLS = 24
SIDECAR_STALE_S = 3600
SIDECAR_EARLY_STALE_S = 600
SIDECAR_ABSOLUTE_STALE_S = 10800
RECENT_ACTIVITY_S = 600
RECENT_ACTIVITY_MARKERS = ("timed out", "retrying")
_DIRECT_PROCS = {}


def _runtime():
    """Return the configured runtime, or None when no config is available."""
    try:
        return load_runtime()
    except FileNotFoundError:
        return None


def _require_runtime():
    """Return the configured runtime, raising when no config is available."""
    runtime = _runtime()
    if runtime is None:
        raise FileNotFoundError(
            "runtime config not found; set BENCH_RUNTIME or copy "
            "deploy/runtime.yaml.example to deploy/runtime.yaml"
        )
    return runtime


def _legacy_vllm(runtime):
    """Return (command, health_url) for the legacy vLLM session."""
    command = (
        f"{runtime.bench_work}/vllm-venv/bin/vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ "
        f"--host {runtime.bind_host} --port 8000 --max-model-len 16384 "
        f"--gpu-memory-utilization 0.92 --max-num-seqs 16 --enable-prefix-caching "
        f">> {runtime.bench_work}/logs/vllm.log 2>&1"
    )
    return command, f"http://{runtime.bind_host}:8000/v1/models"


def log(message):
    """Append a timestamped line to the watchdog log."""
    import datetime

    runtime = _require_runtime()
    path = f"{runtime.bench_work}/work/logs/watchdog.log"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as handle:
        handle.write(f"{datetime.datetime.now().astimezone().isoformat()} {message}\n")


def tmux_has(session):
    """Return True when a tmux session exists for the current user."""
    import subprocess

    return (
        subprocess.run(
            ["tmux", "has-session", "-t", session], capture_output=True, check=False
        ).returncode
        == 0
    )


def tmux_start(session, command):
    """Start a detached tmux session running a shell command."""
    import subprocess

    runtime = _require_runtime()
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", session, "-c", runtime.bench_work, command],
        check=True,
    )


def subprocess_run(cmd):
    """Run a command, ignoring failures."""
    import subprocess

    subprocess.run(cmd, capture_output=True, check=False)


def healthy(url):
    """Return True when a server health URL answers HTTP 200."""
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def served_models(url):
    """Return model ids served at a vLLM models URL, or an empty list."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            payload = json.loads(response.read())
    except (OSError, ValueError):
        return []
    return [
        entry.get("id") for entry in payload.get("data", []) if isinstance(entry, dict)
    ]


def _expected_model(command):
    """Return the model id a serve command will serve, or None."""
    tokens = command.split()
    if "--served-model-name" in tokens:
        index = tokens.index("--served-model-name")
        if index + 1 < len(tokens):
            return tokens[index + 1].split(",")[0]
    if "serve" in tokens:
        index = tokens.index("serve")
        if index + 1 < len(tokens):
            return tokens[index + 1]
    if "--model" in tokens:
        index = tokens.index("--model")
        if index + 1 < len(tokens):
            return tokens[index + 1]
    return None


def _server_ready(health_url, command):
    """Return True when the server is healthy and serving the desired model."""
    from pathlib import Path

    if not healthy(health_url):
        return False
    if not health_url.rstrip("/").endswith("/v1/models"):
        return True
    expected = _expected_model(command)
    if expected is None:
        return True
    return any(
        model_id == expected or Path(model_id).name == Path(expected).name
        for model_id in served_models(health_url)
        if model_id
    )


def desired_server(profile):
    """Return (session, command, health_url) for a profile, or None."""
    serve = profile.get("serve")
    if serve:
        return serve["session"], serve["command"], serve["health_url"]
    roles = (profile.get("roles") or {}).values()
    if any(role.get("provider") == "hosted_vllm" for role in roles):
        runtime = _runtime()
        if runtime is None:
            return None
        command, health_url = _legacy_vllm(runtime)
        return "vllm", command, health_url
    return None


def _terminate_spawned(proc):
    """Terminate one directly spawned server process if it still runs."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except TypeError:
        proc.wait()
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _kill_direct_procs():
    """Terminate every directly spawned server process in the registry."""
    for session, proc in list(_DIRECT_PROCS.items()):
        _terminate_spawned(proc)
        del _DIRECT_PROCS[session]


atexit.register(_kill_direct_procs)


def _direct_spawn(session, command):
    """Spawn a serve command directly and register its process."""
    existing = _DIRECT_PROCS.pop(session, None)
    if existing is not None:
        _terminate_spawned(existing)
    proc = subprocess.Popen(
        command,
        shell=True,
        executable="/bin/bash",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    _DIRECT_PROCS[session] = proc
    return proc


def _parse_orphan_orch_groups(ps_output, job_ids=None):
    """Return (job_id, pgid) pairs for orphaned orch processes in ps output."""
    allowed_job_ids = None if job_ids is None else set(job_ids)
    groups = []
    seen_pgids = set()
    for line in ps_output.splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4:
            continue
        if not (parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit()):
            continue
        ppid = int(parts[1])
        pgid = int(parts[2])
        cmd = parts[3]
        if ppid != 1 or "bench_harness.graphrag.orchestrate" not in cmd:
            continue
        tokens = cmd.split()
        if "--job-id" not in tokens:
            continue
        job_id_index = tokens.index("--job-id")
        if job_id_index + 1 >= len(tokens):
            continue
        job_id = tokens[job_id_index + 1]
        if allowed_job_ids is not None and job_id not in allowed_job_ids:
            continue
        if pgid in seen_pgids:
            continue
        seen_pgids.add(pgid)
        groups.append((job_id, pgid))
    return groups


def orphan_orch_groups(job_ids=None):
    """Return (job_id, pgid) pairs for orphaned orch processes in live ps output."""
    out = subprocess.run(
        ["ps", "-eo", "pid,ppid,pgid,cmd"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return _parse_orphan_orch_groups(out, job_ids=job_ids)


def kill_orphan_orch_groups(job_ids=None):
    """Terminate orphaned orch process groups, escalating survivors to SIGKILL."""
    import signal
    import time

    groups = [
        (job_id, pgid)
        for job_id, pgid in orphan_orch_groups(job_ids=job_ids)
        if pgid > 1 and pgid != os.getpgrp()
    ]
    killed = []
    for job_id, pgid in groups:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue
        log(f"killed orphan orch group {pgid} for job {job_id}")
        killed.append((job_id, pgid))
    if not killed:
        return killed
    time.sleep(5)
    for job_id, pgid in killed:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            continue
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            continue
        log(f"SIGKILL orphan orch group {pgid} for job {job_id} after TERM")
    return killed


def kill_server_sessions():
    """Kill every known model-server tmux session."""
    _kill_direct_procs()
    for session in SERVER_SESSIONS:
        subprocess_run(["tmux", "kill-session", "-t", session])


def kill_server_processes():
    """Terminate leftover GPU server processes, sparing Ollama's runner."""
    import signal
    import subprocess

    out = subprocess.run(
        ["ps", "-eo", "pid,cmd"], capture_output=True, text=True, check=False
    ).stdout
    for line in out.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, cmd = int(parts[0]), parts[1]
        if pid == os.getpid() or "/usr/local/lib/ollama/" in cmd:
            continue
        if "vllm serve" in cmd or "llama-server --model" in cmd:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def ensure_server_for_profile(profile, wait_s=600):
    """Ensure the profile's model server is healthy and serving its model."""
    import time

    spec = desired_server(profile)
    if spec is None:
        return True
    session, command, health_url = spec
    if _server_ready(health_url, command):
        return True
    for _ in range(BOOT_GRACE_POLLS):
        time.sleep(5)
        if _server_ready(health_url, command):
            return True
    log(f"server for session {session} unhealthy or wrong model, relaunching")
    if shutil.which("tmux") is None:
        _kill_direct_procs()
        kill_server_processes()
        _direct_spawn(session, command)
    else:
        kill_server_sessions()
        kill_server_processes()
        if not tmux_has(session):
            tmux_start(session, command)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if _server_ready(health_url, command):
            log(f"server session {session} healthy")
            return True
        time.sleep(5)
    log(f"server session {session} still unhealthy after {wait_s}s")
    return False


def active_profile_path(work):
    """Return the profile path for the running or next ready job."""
    from pathlib import Path

    from bench_harness.common import queue as job_queue

    runtime = _runtime()
    bench_root = (
        runtime.bench_root
        if runtime is not None
        else str(Path(__file__).resolve().parents[2])
    )
    grouped = job_queue.list_jobs(work)
    job = None
    if grouped["running"]:
        job = grouped["running"][0]
    else:
        ready = job_queue.ready_jobs(work)
        job = ready[0] if ready else None
    name = job["profile"] if job else "qwen34b"
    return Path(bench_root) / "bench_harness/graphrag/profiles" / f"{name}.yaml"


def load_profile(path):
    """Load a profile YAML file."""
    import yaml

    with open(path) as handle:
        return substitute(yaml.safe_load(handle), _require_runtime())


def _bench_worker_unit_scope():
    """Return systemctl scope args for the installed bench-worker unit, or None."""
    for scope_args in ([], ["--user"]):
        result = subprocess.run(
            ["systemctl", *scope_args, "cat", "bench-worker"],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return scope_args
    return None


def _bench_worker_unit_active(scope_args):
    """Return True when the bench-worker unit reports active in the given scope."""
    result = subprocess.run(
        ["systemctl", *scope_args, "is-active", "bench-worker"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() == "active"


def ensure_worker(profile_path):
    """Start the bench-worker unit when installed, else relaunch the tmux worker."""
    scope_args = _bench_worker_unit_scope()
    if scope_args is not None:
        if not _bench_worker_unit_active(scope_args):
            log("bench-worker unit inactive, starting")
            subprocess.run(
                ["systemctl", *scope_args, "start", "bench-worker"],
                capture_output=True,
                check=False,
            )
        return
    if tmux_has("bench-worker"):
        return
    runtime = _require_runtime()
    log("bench-worker missing, relaunching")
    tmux_start(
        "bench-worker",
        f"cd {runtime.bench_root} && GRAPHRAG_API_KEY=localdummy {runtime.python} "
        f"-m bench_harness.graphrag.orchestrate "
        f"--profile {profile_path} worker "
        f">> {runtime.bench_work}/work/logs/worker.log 2>&1",
    )


def _started_ts(value):
    """Parse an ISO started_at timestamp to epoch seconds, or None."""
    import datetime

    try:
        return datetime.datetime.fromisoformat(value).timestamp()
    except (AttributeError, TypeError, ValueError):
        return None


def _sidecar_path(work, job):
    """Return the sidecar path for one query job."""
    params = job.get("params", {}) if isinstance(job.get("params"), dict) else {}
    mode = params.get("mode", "local")
    arm = params.get("arm")
    variant = params.get("variant") or job.get("variant")
    if arm and variant:
        from bench_harness.common.paths import results_dir_for

        return results_dir_for(work, variant, mode) / (f"{job['corpus']}.sidecar.jsonl")
    from bench_harness.common.paths import legacy_results_dir_for

    return legacy_results_dir_for(work, mode) / f"{job['corpus']}.sidecar.jsonl"


def _stale_age(work, job, now):
    """Return seconds since the job sidecar last advanced, or None."""
    sidecar = _sidecar_path(work, job)
    if sidecar.exists():
        return now - sidecar.stat().st_mtime
    started = _started_ts(job.get("started_at"))
    return now - started if started is not None else None


def _parse_num_requests_running(text):
    """Return the summed vLLM num_requests_running gauge, or None if absent."""
    import re

    values = [
        float(value)
        for value in re.findall(
            r"^vllm:num_requests_running(?:\{[^}]*\})? ([0-9.eE+-]+)$",
            text,
            re.MULTILINE,
        )
    ]
    return sum(values) if values else None


def _vllm_num_requests_running(url):
    """Return vLLM running-request count at a metrics URL, or None if unknown."""
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            text = response.read().decode()
    except (OSError, ValueError):
        return None
    return _parse_num_requests_running(text)


def _profile_for_job(job):
    """Return the loaded profile mapping for a job, or None when unavailable."""
    from pathlib import Path

    runtime = _runtime()
    bench_root = (
        runtime.bench_root
        if runtime is not None
        else str(Path(__file__).resolve().parents[2])
    )
    path = (
        Path(bench_root)
        / "bench_harness/graphrag/profiles"
        / f"{job.get('profile')}.yaml"
    )
    if not path.exists():
        return None
    import yaml

    try:
        return load_profile(path)
    except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError):
        return None


def _server_idle(job):
    """Return True when the job vLLM server runs nothing, False when busy, None when unknown."""
    profile = _profile_for_job(job)
    if profile is None:
        return None
    try:
        backend = backend_for(profile)
    except ValueError:
        return None
    if not isinstance(backend, VllmBackend):
        return None
    running = _vllm_num_requests_running(backend.url)
    return None if running is None else running == 0


def _recent_retry_activity(work, job, now):
    """Return True when the job log was touched within RECENT_ACTIVITY_S and its tail shows a timeout/retry."""
    from pathlib import Path

    log_path = Path(work) / "logs" / f"job-{job.get('id')}.log"
    if not log_path.exists() or now - log_path.stat().st_mtime > RECENT_ACTIVITY_S:
        return False
    tail = log_path.read_text(errors="ignore").splitlines()[-200:]
    return any(
        marker in line.lower() for line in tail for marker in RECENT_ACTIVITY_MARKERS
    )


def _should_kill_stale(stale_s, idle, recent):
    """Return True when a stale runner should be killed under the activity matrix."""
    if stale_s is None or stale_s <= SIDECAR_EARLY_STALE_S:
        return False
    if stale_s > SIDECAR_ABSOLUTE_STALE_S:
        return True
    if idle is None:
        return stale_s > SIDECAR_STALE_S
    if not idle:
        return False
    if stale_s <= SIDECAR_STALE_S:
        return not recent
    return True


def stale_sidecars(work, now_ts=None):
    """Return sidecar paths for running jobs whose progress has stalled."""
    import time
    from pathlib import Path

    from bench_harness.common import queue as job_queue

    now = time.time() if now_ts is None else now_ts
    stale = []
    for job in job_queue.list_jobs(Path(work))["running"]:
        if job.get("kind") != "query":
            continue
        age = _stale_age(work, job, now)
        if age is not None and age > SIDECAR_STALE_S:
            stale.append(_sidecar_path(work, job))
    return stale


def kill_stale_runners(work):
    """Kill process groups of run jobs whose sidecar progress has stalled."""
    import signal
    import subprocess
    import time
    from pathlib import Path

    from bench_harness.common import queue as job_queue

    now = time.time()
    targets = []
    idle_by_profile = {}
    for job in job_queue.list_jobs(Path(work))["running"]:
        if job.get("kind") != "query":
            continue
        age = _stale_age(work, job, now)
        if age is None or age <= SIDECAR_EARLY_STALE_S:
            continue
        profile = job.get("profile")
        if profile not in idle_by_profile:
            idle_by_profile[profile] = _server_idle(job)
        idle = idle_by_profile[profile]
        recent = _recent_retry_activity(work, job, now)
        if _should_kill_stale(age, idle, recent):
            targets.append((_sidecar_path(work, job), age, idle))
    if not targets:
        return
    out = subprocess.run(
        ["ps", "-eo", "pid,pgid,cmd"], capture_output=True, text=True, check=False
    ).stdout
    for sidecar, age, idle in targets:
        corpus = sidecar.name.removesuffix(".sidecar.jsonl")
        for line in out.splitlines():
            parts = line.split(None, 2)
            if len(parts) != 3 or "run_graphrag.py" not in parts[2]:
                continue
            if f"--corpus {corpus}" not in parts[2]:
                continue
            try:
                os.killpg(int(parts[1]), signal.SIGKILL)
                log(
                    f"killed stalled runner group {parts[1]} for {corpus} "
                    f"stale={round(age)}s idle={idle}"
                )
            except (ProcessLookupError, PermissionError, ValueError):
                continue


def main():
    """Run one watchdog pass."""
    runtime = _require_runtime()
    os.makedirs(f"{runtime.bench_work}/work/logs", exist_ok=True)
    kill_stale_runners(f"{runtime.bench_work}/work")
    kill_orphan_orch_groups()
    profile_path = active_profile_path(f"{runtime.bench_work}/work")
    ensure_server_for_profile(load_profile(profile_path))
    ensure_worker(profile_path)
    log("ok")


if __name__ == "__main__":
    main()

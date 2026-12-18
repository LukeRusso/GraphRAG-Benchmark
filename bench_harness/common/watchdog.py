"""Watchdog for Bench tmux sessions on the desktop.

Ensures the model server required by the active queue job's profile is
healthy (starting it via tmux when needed) and relaunches the queue
worker when it dies. Server specs come from a profile's optional serve
block, falling back to the legacy vLLM session for hosted_vllm roles.
"""

import os

from bench_harness.common.runtime import load_runtime, substitute

_RUNTIME = load_runtime()
WORK = _RUNTIME.bench_work
BENCH_ROOT = _RUNTIME.bench_root
PY = _RUNTIME.python
SERVER_SESSIONS = (
    "vllm",
    "vllm34",
    "vllm25",
    "llamasrv35",
    "llamasrv-gemma",
    "llamasrv",
)
LEGACY_VLLM_COMMAND = (
    f"{WORK}/vllm-venv/bin/vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ "
    f"--host {_RUNTIME.bind_host} --port 8000 --max-model-len 16384 "
    f"--gpu-memory-utilization 0.92 --max-num-seqs 16 --enable-prefix-caching "
    f">> {WORK}/logs/vllm.log 2>&1"
)
LEGACY_VLLM_HEALTH = f"http://{_RUNTIME.bind_host}:8000/v1/models"
BOOT_GRACE_POLLS = 24


def log(message):
    """Append a timestamped line to the watchdog log."""
    import datetime

    path = f"{WORK}/work/logs/watchdog.log"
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

    subprocess.run(
        ["tmux", "new-session", "-d", "-s", session, "-c", WORK, command], check=True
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


def desired_server(profile):
    """Return (session, command, health_url) for a profile, or None."""
    serve = profile.get("serve")
    if serve:
        return serve["session"], serve["command"], serve["health_url"]
    roles = (profile.get("roles") or {}).values()
    if any(role.get("provider") == "hosted_vllm" for role in roles):
        return "vllm", LEGACY_VLLM_COMMAND, LEGACY_VLLM_HEALTH
    return None


def kill_server_sessions():
    """Kill every known model-server tmux session."""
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
    """Ensure the profile's model server is healthy, starting it if needed."""
    import time

    spec = desired_server(profile)
    if spec is None:
        return True
    session, command, health_url = spec
    if healthy(health_url):
        return True
    for _ in range(BOOT_GRACE_POLLS):
        time.sleep(5)
        if healthy(health_url):
            return True
    log(f"server for session {session} unhealthy, relaunching")
    kill_server_sessions()
    kill_server_processes()
    if not tmux_has(session):
        tmux_start(session, command)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if healthy(health_url):
            log(f"server session {session} healthy")
            return True
        time.sleep(5)
    log(f"server session {session} still unhealthy after {wait_s}s")
    return False


def active_profile_path(work):
    """Return the profile path for the running or next ready job."""
    from pathlib import Path

    from bench_harness.common import queue as job_queue

    grouped = job_queue.list_jobs(work)
    job = None
    if grouped["running"]:
        job = grouped["running"][0]
    else:
        ready = job_queue.ready_jobs(work)
        job = ready[0] if ready else None
    name = job["profile"] if job else "vllm"
    return Path(BENCH_ROOT) / "bench_harness/graphrag/profiles" / f"{name}.yaml"


def load_profile(path):
    """Load a profile YAML file."""
    import yaml

    with open(path) as handle:
        return substitute(yaml.safe_load(handle), _RUNTIME)


def ensure_worker(profile_path):
    """Relaunch the queue worker tmux session when it is missing."""
    if tmux_has("bench-worker"):
        return
    log("bench-worker missing, relaunching")
    tmux_start(
        "bench-worker",
        f"cd {BENCH_ROOT} && GRAPHRAG_API_KEY=localdummy {PY} "
        f"-m bench_harness.graphrag.orchestrate "
        f"--profile {profile_path} worker "
        f">> {WORK}/work/logs/worker.log 2>&1",
    )


def main():
    """Run one watchdog pass."""
    os.makedirs(f"{WORK}/work/logs", exist_ok=True)
    profile_path = active_profile_path(f"{WORK}/work")
    ensure_server_for_profile(load_profile(profile_path))
    ensure_worker(profile_path)
    log("ok")


if __name__ == "__main__":
    main()

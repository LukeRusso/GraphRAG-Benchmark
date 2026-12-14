"""Watchdog for Bench indexing/querying tmux sessions on the desktop.

Relaunches the vLLM server and orchestrator sessions when they die, and
restarts a session whose newest per-corpus log has gone stale.
"""

WORK = "/home/lru/bench-work"
BENCH_ROOT = "/home/lru/bench-work/third_party/GraphRAG-Benchmark"
PY = "/home/lru/graphrag/.venv/bin/python"


def log(message):
    """Append a timestamped line to the watchdog log."""
    import datetime

    path = f"{WORK}/work/logs/watchdog.log"
    with open(path, "a") as handle:
        handle.write(f"{datetime.datetime.now().astimezone().isoformat()} {message}\n")


def tmux_has(session):
    """Return True when a tmux session exists for the current user."""
    import subprocess

    return subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0


def tmux_start(session, command):
    """Start a detached tmux session running a shell command."""
    import subprocess

    subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", WORK, command], check=True)


def vllm_healthy():
    """Return True when the vLLM server answers /v1/models."""
    import urllib.request

    try:
        with urllib.request.urlopen("http://100.111.32.94:8000/v1/models", timeout=10) as response:
            return response.status == 200
    except Exception:
        return False


def ensure_vllm():
    """Relaunch the vLLM tmux session when the server is unhealthy."""
    if vllm_healthy():
        return
    log("vllm unhealthy, relaunching tmux session")
    subprocess_run(["tmux", "kill-session", "-t", "vllm"])
    tmux_start(
        "vllm",
        f"{WORK}/vllm-venv/bin/vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ "
        f"--host 100.111.32.94 --port 8000 --max-model-len 16384 "
        f"--gpu-memory-utilization 0.92 --max-num-seqs 16 --enable-prefix-caching "
        f">> {WORK}/logs/vllm.log 2>&1",
    )


def subprocess_run(cmd):
    """Run a command, ignoring failures."""
    import subprocess

    subprocess.run(cmd, capture_output=True)


def ensure_orchestrated(session, command, done_marker):
    """Relaunch an orchestrator tmux session if missing or stale."""
    import os
    import time

    if os.path.exists(done_marker):
        return
    if not tmux_has(session):
        log(f"{session} missing, relaunching")
        tmux_start(session, command)
        return
    logs = sorted(
        (os.path.join(WORK, "logs", name) for name in os.listdir(f"{WORK}/logs") if name.startswith(("index-", "run-", "score-"))),
        key=os.path.getmtime,
    )
    if not logs:
        return
    age_min = (time.time() - os.path.getmtime(logs[-1])) // 60
    if age_min > 120:
        log(f"{session} stale log age {age_min}m, restarting")
        subprocess_run(["tmux", "kill-session", "-t", session])
        time.sleep(5)
        tmux_start(session, command)


def main():
    """Run one watchdog pass."""
    import os

    os.makedirs(f"{WORK}/work/logs", exist_ok=True)
    ensure_vllm()
    ensure_orchestrated(
        "bench-index",
        f"cd {BENCH_ROOT} && GRAPHRAG_API_KEY=localdummy {PY} -m bench_harness.graphrag.orchestrate "
        f"--profile {BENCH_ROOT}/bench_harness/graphrag/profiles/vllm.yaml index",
        f"{WORK}/work/manifests/index-complete.json",
    )
    bench = (
        f"cd {BENCH_ROOT} && GRAPHRAG_API_KEY=localdummy {PY} "
        f"-m bench_harness.graphrag.orchestrate "
        f"--profile {BENCH_ROOT}/bench_harness/graphrag/profiles/vllm.yaml"
    )
    manifests = f"{WORK}/work/manifests"
    if os.path.exists(f"{manifests}/run-complete-global.json"):
        ensure_orchestrated(
            "bench-score",
            f"{bench} score --mode local && {bench} score --mode global "
            f"&& touch {manifests}/scores-complete.json",
            f"{manifests}/scores-complete.json",
        )
    elif os.path.exists(f"{manifests}/run-complete-local.json"):
        ensure_orchestrated(
            "bench-global",
            f"{bench} run --mode global",
            f"{manifests}/run-complete-global.json",
        )
    elif os.path.exists(f"{manifests}/index-complete.json"):
        ensure_orchestrated(
            "bench-run",
            f"{bench} run --mode local",
            f"{manifests}/run-complete-local.json",
        )
    log("ok")


if __name__ == "__main__":
    main()

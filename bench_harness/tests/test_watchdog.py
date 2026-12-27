import datetime
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench_harness.common import watchdog
from bench_harness.common.served_metrics import (
    LlamaCppBackend,
    VllmBackend,
    backend_for,
)
from bench_harness.common.watchdog import (
    active_profile_path,
    desired_server,
    ensure_server_for_profile,
)


def test_stale_sidecars_old_mtime(tmp_path):
    """A running job whose sidecar stopped advancing is reported stale."""
    write_job(
        tmp_path,
        "running",
        "query-Novel-X-global",
        "qwen34b",
        kind="query",
        params={"mode": "global"},
    )
    sidecar = tmp_path / "results/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}\n")
    now = 1_700_000_000.0
    os.utime(sidecar, (now - 7200, now - 7200))
    assert watchdog.stale_sidecars(tmp_path, now_ts=now) == [sidecar]
    os.utime(sidecar, (now, now))
    assert watchdog.stale_sidecars(tmp_path, now_ts=now) == []


def test_stale_sidecars_missing_sidecar_old_start(tmp_path):
    """A running job with no sidecar and an old start time is stale."""
    started = datetime.datetime.fromtimestamp(
        1_700_000_000 - 7200, datetime.UTC
    ).isoformat()
    write_job(
        tmp_path,
        "running",
        "query-Novel-X-local",
        "qwen34b",
        kind="query",
        params={"mode": "local"},
        started_at=started,
    )
    stale = watchdog.stale_sidecars(tmp_path, now_ts=1_700_000_000.0)
    assert [p.name for p in stale] == ["Novel-X.sidecar.jsonl"]


def test_desired_server_from_serve_block():
    """A serve block yields its session, command, and health URL."""
    profile = {
        "serve": {
            "session": "llamasrv35",
            "command": "llama-server --model m.gguf",
            "health_url": "http://h:8080/v1/models",
        }
    }
    assert desired_server(profile) == (
        "llamasrv35",
        "llama-server --model m.gguf",
        "http://h:8080/v1/models",
    )


def fake_runtime():
    """Return a complete runtime with deterministic fake values."""
    from bench_harness.common.runtime import RuntimeConfig

    return RuntimeConfig(
        bind_host="192.0.2.10",
        bench_work="/bench-work",
        work="/bench-work/work",
        bench_root="/bench-root",
        python="/bench-work/python",
        bench_python="/bench-work/bench-python",
    )


def test_desired_server_legacy_vllm_fallback(monkeypatch):
    """A hosted_vllm role without a serve block falls back to the legacy vLLM."""
    monkeypatch.setattr(watchdog, "_runtime", fake_runtime)
    profile = {
        "roles": {
            "extraction": {"provider": "hosted_vllm", "base_url": "http://h:8000/v1"}
        }
    }
    session, command, health_url = desired_server(profile)
    assert session == "vllm"
    assert "vllm serve" in command
    assert health_url == "http://192.0.2.10:8000/v1/models"


def test_desired_server_none_without_serve_or_vllm():
    """A profile with neither serve block nor hosted_vllm role needs no server."""
    profile = {
        "roles": {"embedding": {"provider": "ollama", "base_url": "http://h:11434"}}
    }
    assert desired_server(profile) is None


def write_job(work, state, job_id, profile_name, **extra):
    """Write a minimal queue job file into a state directory."""
    directory = work / "queue" / state
    directory.mkdir(parents=True, exist_ok=True)
    job = {
        "id": job_id,
        "profile": profile_name,
        "kind": "extract_graph",
        "corpus": "Novel-X",
    }
    job.update(extra)
    (directory / f"{job_id}.json").write_text(json.dumps(job))


def test_active_profile_prefers_running(tmp_path, monkeypatch):
    """The running job's profile wins over a pending job's profile."""
    monkeypatch.setattr(watchdog, "_runtime", fake_runtime)
    write_job(
        tmp_path,
        "pending",
        "extract_graph-A",
        "qwen35llama",
        priority=100,
        created="2026-01-01",
    )
    write_job(
        tmp_path,
        "running",
        "build_communities-B",
        "qwen34b",
        priority=50,
        created="2026-01-01",
        started_at="2026-01-02",
    )
    path = active_profile_path(tmp_path)
    assert str(path).endswith("profiles/qwen34b.yaml")


def test_active_profile_falls_back_to_ready(tmp_path, monkeypatch):
    """With nothing running, the next ready job's profile wins."""
    monkeypatch.setattr(watchdog, "_runtime", fake_runtime)
    write_job(
        tmp_path,
        "pending",
        "extract_graph-A",
        "qwen35llama",
        priority=100,
        created="2026-01-01",
        depends_on=[],
    )
    path = active_profile_path(tmp_path)
    assert str(path).endswith("profiles/qwen35llama.yaml")


def test_active_profile_falls_back_to_qwen34b(tmp_path, monkeypatch):
    """With no jobs at all, the fallback profile is the existing qwen34b."""
    monkeypatch.setattr(watchdog, "_runtime", fake_runtime)
    path = active_profile_path(tmp_path)
    assert str(path).endswith("profiles/qwen34b.yaml")
    real = Path(watchdog.__file__).resolve().parents[2]
    assert (real / "bench_harness/graphrag/profiles/qwen34b.yaml").exists()
    assert not (real / "bench_harness/graphrag/profiles/vllm.yaml").exists()


def test_backend_for_serve_metrics_fallback():
    """serve.metrics selects the backend when served_metrics is absent."""
    profile = {
        "serve": {"metrics": "llamacpp"},
        "roles": {"extraction": {"provider": "openai", "base_url": "http://h:8080/v1"}},
    }
    backend = backend_for(profile)
    assert isinstance(backend, LlamaCppBackend)
    assert backend.url == "http://h:8080/metrics"


def test_backend_for_serve_metrics_vllm():
    """serve.metrics vllm selects the vLLM backend with a derived URL."""
    profile = {
        "serve": {"metrics": "vllm"},
        "roles": {
            "reader": {"provider": "hosted_vllm", "base_url": "http://h:8000/v1"}
        },
    }
    backend = backend_for(profile)
    assert isinstance(backend, VllmBackend)
    assert backend.url == "http://h:8000/metrics"


def test_ensure_waits_for_booting_server(monkeypatch):
    """A server that comes up during the grace poll is left running."""
    calls = {"kills": 0, "starts": 0}
    answers = iter([False, False, True])
    monkeypatch.setattr(watchdog, "healthy", lambda url: next(answers))
    monkeypatch.setattr(watchdog, "served_models", lambda url: ["m"])
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        watchdog,
        "kill_server_sessions",
        lambda: calls.__setitem__("kills", calls["kills"] + 1),
    )
    monkeypatch.setattr(
        watchdog,
        "kill_server_processes",
        lambda: calls.__setitem__("kills", calls["kills"] + 1),
    )
    monkeypatch.setattr(watchdog, "tmux_has", lambda session: True)
    monkeypatch.setattr(
        watchdog,
        "tmux_start",
        lambda s, c: calls.__setitem__("starts", calls["starts"] + 1),
    )
    profile = {
        "serve": {
            "session": "vllm34",
            "command": "vllm serve m",
            "health_url": "http://h/v1/models",
        }
    }
    assert ensure_server_for_profile(profile) is True
    assert calls == {"kills": 0, "starts": 0}


def test_ensure_restarts_dead_server(monkeypatch):
    """A server that never answers is killed and restarted."""
    calls = {"kills": 0, "starts": 0}
    clock = [0.0]
    monkeypatch.setattr(watchdog, "healthy", lambda url: clock[0] >= 15)
    monkeypatch.setattr(watchdog, "served_models", lambda url: ["m"])
    monkeypatch.setattr(watchdog, "log", lambda message: None)
    monkeypatch.setattr("time.time", lambda: clock[0])
    monkeypatch.setattr(
        "time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(
        watchdog,
        "kill_server_sessions",
        lambda: calls.__setitem__("kills", calls["kills"] + 1),
    )
    monkeypatch.setattr(
        watchdog,
        "kill_server_processes",
        lambda: calls.__setitem__("kills", calls["kills"] + 1),
    )
    monkeypatch.setattr(watchdog, "tmux_has", lambda session: False)
    monkeypatch.setattr(watchdog.shutil, "which", lambda name: "/usr/bin/tmux")

    def record_start(session, command):
        calls["starts"] += 1
        clock[0] = 130.0

    monkeypatch.setattr(watchdog, "tmux_start", record_start)
    monkeypatch.setattr(watchdog, "BOOT_GRACE_POLLS", 2)
    profile = {
        "serve": {
            "session": "vllm34",
            "command": "vllm serve m",
            "health_url": "http://h/v1/models",
        }
    }
    assert ensure_server_for_profile(profile, wait_s=600) is True
    assert calls == {"kills": 2, "starts": 1}


def test_ensure_direct_spawn_when_tmux_absent(monkeypatch):
    """Without tmux, ensure spawns directly and replaces the prior process."""
    clock = [0.0]
    instances = []

    class FakePopen:
        """Stand-in for subprocess.Popen recording spawn and termination."""

        def __init__(self, command, **kwargs):
            """Record one spawn and mark the server healthy."""
            self.command = command
            self.kwargs = kwargs
            self.terminated = False
            instances.append(self)
            clock[0] = 130.0

        def poll(self):
            """Report running until terminated."""
            return 0 if self.terminated else None

        def terminate(self):
            """Mark this fake process terminated."""
            self.terminated = True

        def wait(self, timeout=None):
            """Report a clean exit."""
            return 0

    monkeypatch.setattr(watchdog.shutil, "which", lambda name: None)
    monkeypatch.setattr(watchdog.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(watchdog, "healthy", lambda url: clock[0] >= 15)
    monkeypatch.setattr(watchdog, "served_models", lambda url: ["m"])
    monkeypatch.setattr(watchdog, "log", lambda message: None)
    monkeypatch.setattr(watchdog, "kill_server_processes", lambda: None)
    monkeypatch.setattr(watchdog, "BOOT_GRACE_POLLS", 2)
    monkeypatch.setattr("time.time", lambda: clock[0])
    monkeypatch.setattr(
        "time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    profile = {
        "serve": {
            "session": "vllm34",
            "command": "vllm serve m >> /tmp/server.log 2>&1",
            "health_url": "http://h/v1/models",
        }
    }
    assert ensure_server_for_profile(profile, wait_s=600) is True
    assert watchdog._DIRECT_PROCS["vllm34"] is instances[0]
    assert instances[0].kwargs["shell"] is True
    assert instances[0].kwargs["executable"] == "/bin/bash"
    clock[0] = 0.0
    assert ensure_server_for_profile(profile, wait_s=600) is True
    assert len(instances) == 2
    assert instances[0].terminated is True
    assert watchdog._DIRECT_PROCS["vllm34"] is instances[1]
    watchdog._kill_direct_procs()
    assert watchdog._DIRECT_PROCS == {}
    assert instances[1].terminated is True


def test_ensure_relaunches_wrong_model_server(monkeypatch):
    """A healthy server serving another model is killed and relaunched."""
    calls = {"kills": 0, "starts": 0}
    served = [["other-model"]]
    monkeypatch.setattr(watchdog, "healthy", lambda url: True)
    monkeypatch.setattr(watchdog, "served_models", lambda url: served[0])
    monkeypatch.setattr(watchdog, "log", lambda message: None)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr(
        watchdog,
        "kill_server_sessions",
        lambda: calls.__setitem__("kills", calls["kills"] + 1),
    )
    monkeypatch.setattr(
        watchdog,
        "kill_server_processes",
        lambda: calls.__setitem__("kills", calls["kills"] + 1),
    )
    monkeypatch.setattr(watchdog, "tmux_has", lambda session: False)
    monkeypatch.setattr(watchdog.shutil, "which", lambda name: "/usr/bin/tmux")

    def record_start(session, command):
        calls["starts"] += 1
        served[0] = ["m"]

    monkeypatch.setattr(watchdog, "tmux_start", record_start)
    monkeypatch.setattr(watchdog, "BOOT_GRACE_POLLS", 2)
    profile = {
        "serve": {
            "session": "vllm34",
            "command": "vllm serve m",
            "health_url": "http://h/v1/models",
        }
    }
    assert ensure_server_for_profile(profile, wait_s=600) is True
    assert calls == {"kills": 2, "starts": 1}


def test_ensure_skips_relaunch_when_model_matches(monkeypatch):
    """A healthy server already serving the desired model is left alone."""
    calls = {"starts": 0}
    monkeypatch.setattr(watchdog, "healthy", lambda url: True)
    monkeypatch.setattr(watchdog, "served_models", lambda url: ["m"])
    monkeypatch.setattr(
        watchdog,
        "tmux_start",
        lambda s, c: calls.__setitem__("starts", calls["starts"] + 1),
    )
    profile = {
        "serve": {
            "session": "vllm34",
            "command": "vllm serve m",
            "health_url": "http://h/v1/models",
        }
    }
    assert ensure_server_for_profile(profile) is True
    assert calls["starts"] == 0


def test_expected_model_from_serve_commands():
    """The served model id is read from vllm and llama-server commands."""
    assert watchdog._expected_model("vllm serve Qwen/X --port 8000") == "Qwen/X"
    assert (
        watchdog._expected_model("llama-server --model /m/x.gguf -c 8192")
        == "/m/x.gguf"
    )
    assert (
        watchdog._expected_model("vllm serve /path/m --served-model-name alias,other")
        == "alias"
    )
    assert watchdog._expected_model("some-binary --flag") is None


def kill_setup(tmp_path, monkeypatch, stale_s, idle, recent=False):
    """Seed one stale running query job and capture killpg targets."""
    write_job(
        tmp_path,
        "running",
        "query-Novel-X-global",
        "qwen34b",
        kind="query",
        params={"mode": "global"},
    )
    sidecar = tmp_path / "results/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}\n")
    stale_mtime = time.time() - stale_s
    os.utime(sidecar, (stale_mtime, stale_mtime))
    kills = []
    monkeypatch.setattr(watchdog, "_server_idle", lambda job: idle)
    monkeypatch.setattr(
        watchdog, "_recent_retry_activity", lambda work, job, now: recent
    )
    monkeypatch.setattr(watchdog, "log", lambda message: None)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: kills.append(pgid))
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: SimpleNamespace(
            stdout="4242 4343 python Examples/run_graphrag.py --corpus Novel-X\n"
        ),
    )
    return kills


def test_kill_stale_runners_heavy_busy_not_killed(tmp_path, monkeypatch):
    """A 1800s-stale runner with a busy server is left alone."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=1800, idle=False)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == []


def test_kill_stale_runners_hung_idle_killed(tmp_path, monkeypatch):
    """A 1800s-stale runner with an idle server and no retry is killed."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=1800, idle=True)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == [4343]


def test_kill_stale_runners_recent_retry_not_killed(tmp_path, monkeypatch):
    """A 1800s-stale idle runner with recent retry activity is left alone."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=1800, idle=True, recent=True)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == []


def test_kill_stale_runners_fresh_stale_not_killed(tmp_path, monkeypatch):
    """A runner stale for 300s is never killed even when idle."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=300, idle=True)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == []


def test_kill_stale_runners_long_stale_busy_not_killed(tmp_path, monkeypatch):
    """A 3700s-stale runner with a busy server is left alone."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=3700, idle=False)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == []


def test_kill_stale_runners_long_stale_idle_killed(tmp_path, monkeypatch):
    """A 3700s-stale runner with an idle server is killed."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=3700, idle=True)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == [4343]


def test_kill_stale_runners_absolute_backstop_killed(tmp_path, monkeypatch):
    """A 10900s-stale runner is killed even with a busy server."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=10900, idle=False)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == [4343]


def test_kill_stale_runners_unknown_server_fallback(tmp_path, monkeypatch):
    """Unknown server activity falls back to the 3600s rule."""
    kills = kill_setup(tmp_path, monkeypatch, stale_s=1800, idle=None)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == []
    kills = kill_setup(tmp_path, monkeypatch, stale_s=3700, idle=None)
    watchdog.kill_stale_runners(tmp_path)
    assert kills == [4343]


def write_job_log(work, content, mtime):
    """Write one worker job log with a fixed mtime and return its path."""
    log_path = work / "logs/job-query-Novel-X-global.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(content)
    os.utime(log_path, (mtime, mtime))
    return log_path


def test_recent_retry_activity_fresh_timeout_line(tmp_path):
    """A fresh job log naming a timeout counts as recent retry activity."""
    now = time.time()
    write_job_log(tmp_path, "question q1 timed out after 7200s; retrying\n", now)
    job = {"id": "query-Novel-X-global"}
    assert watchdog._recent_retry_activity(tmp_path, job, now) is True


def test_recent_retry_activity_stale_log_not_recent(tmp_path):
    """An old job log does not count even when it names a timeout."""
    now = time.time()
    write_job_log(tmp_path, "question q1 timed out after 7200s; retrying\n", now - 3600)
    job = {"id": "query-Novel-X-global"}
    assert watchdog._recent_retry_activity(tmp_path, job, now) is False


def test_recent_retry_activity_fresh_log_without_marker(tmp_path):
    """A fresh job log without timeout/retry lines is not recent activity."""
    now = time.time()
    write_job_log(tmp_path, "answered q1 (global)\n", now)
    job = {"id": "query-Novel-X-global"}
    assert watchdog._recent_retry_activity(tmp_path, job, now) is False
    assert watchdog._recent_retry_activity(tmp_path, {"id": "missing"}, now) is False


def test_parse_num_requests_running_gauge():
    """The running gauge parses summed, labelled, and absent series."""
    assert (
        watchdog._parse_num_requests_running("vllm:num_requests_running 0.0\n") == 0.0
    )
    text = 'vllm:num_requests_running{engine="0"} 2.0\nvllm:num_requests_running 1.0\n'
    assert watchdog._parse_num_requests_running(text) == 3.0
    assert watchdog._parse_num_requests_running("vllm:other 1.0\n") is None


def test_vllm_num_requests_running_fetch_failure_unknown(monkeypatch):
    """A failed metrics fetch reports unknown activity."""

    def fail(url, timeout=None):
        """Raise like a refused metrics connection."""
        raise OSError("refused")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    assert watchdog._vllm_num_requests_running("http://h/metrics") is None


def test_server_idle_unknown_for_non_vllm_backend(monkeypatch):
    """A non-vLLM profile backend leaves server activity unknown."""
    profile = {"roles": {"embedding": {"provider": "ollama"}}}
    monkeypatch.setattr(watchdog, "_profile_for_job", lambda job: profile)
    assert watchdog._server_idle({}) is None


def test_server_idle_from_vllm_running_count(monkeypatch):
    """Zero running requests means idle and a positive count means busy."""
    profile = {
        "roles": {"reader": {"provider": "hosted_vllm", "base_url": "http://h:8000/v1"}}
    }
    monkeypatch.setattr(watchdog, "_profile_for_job", lambda job: profile)
    monkeypatch.setattr(watchdog, "_vllm_num_requests_running", lambda url: 0.0)
    assert watchdog._server_idle({}) is True
    monkeypatch.setattr(watchdog, "_vllm_num_requests_running", lambda url: 2.0)
    assert watchdog._server_idle({}) is False
    monkeypatch.setattr(watchdog, "_vllm_num_requests_running", lambda url: None)
    assert watchdog._server_idle({}) is None


FAKE_PS_OUTPUT = (
    "    PID    PPID    PGID CMD\n"
    "   1111       1    1111 /python -m bench_harness.graphrag.orchestrate "
    "--job-id job-orphan query --only Novel-X\n"
    "   2222    9999    2222 /python -m bench_harness.graphrag.orchestrate "
    "--job-id job-live query --only Novel-X\n"
    "   3333       1    3333 /python -m bench_harness.graphrag.orchestrate worker\n"
    "   4444       1    4444 python3 -c pass\n"
    "   5555       1    5555 /python -m bench_harness.graphrag.orchestrate "
    "--job-id job-other score --only Novel-X\n"
)


def fake_ps_output(monkeypatch, ps_output):
    """Point subprocess.run at fixed ps output regardless of command."""
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: SimpleNamespace(stdout=ps_output),
    )


def test_orphan_orch_groups_only_ppid1_orch_with_job_id(monkeypatch):
    """Only orch processes reparented to init with a job id count as orphans."""
    fake_ps_output(monkeypatch, FAKE_PS_OUTPUT)
    assert watchdog.orphan_orch_groups() == [
        ("job-orphan", 1111),
        ("job-other", 5555),
    ]


def test_orphan_orch_groups_filters_to_given_job_ids(monkeypatch):
    """A job-id filter keeps only orphan groups for the requested jobs."""
    fake_ps_output(monkeypatch, FAKE_PS_OUTPUT)
    assert watchdog.orphan_orch_groups(job_ids=["job-other"]) == [("job-other", 5555)]
    assert watchdog.orphan_orch_groups(job_ids=[]) == []


def orphan_ps_output(pgid):
    """Return ps output holding one orphan orch process in the given group."""
    return (
        "    PID    PPID    PGID CMD\n"
        f"   {pgid}       1    {pgid} /python -m bench_harness.graphrag.orchestrate "
        "--job-id job-orphan query --only Novel-X\n"
    )


def setup_orphan_kill(monkeypatch, pgid, stubborn):
    """Seed one orphan group and record killpg signals, sleeps, and logs."""
    import signal

    calls = []
    sleeps = []
    messages = []
    term_sent = []

    def fake_killpg(target_pgid, sig):
        """Record signals; a TERM-sufficed group vanishes before signal 0."""
        calls.append((target_pgid, sig))
        if sig == signal.SIGTERM:
            term_sent.append(target_pgid)
        if sig == 0 and not stubborn and target_pgid in term_sent:
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", fake_killpg)
    monkeypatch.setattr("time.sleep", sleeps.append)
    monkeypatch.setattr(watchdog, "log", messages.append)
    fake_ps_output(monkeypatch, orphan_ps_output(pgid))
    return calls, sleeps, messages


def test_kill_orphan_orch_groups_term_suffices_without_sigkill(monkeypatch):
    """A group dying on SIGTERM gets no SIGKILL and is logged once."""
    import signal

    calls, sleeps, messages = setup_orphan_kill(monkeypatch, 5555, stubborn=False)
    assert watchdog.kill_orphan_orch_groups() == [("job-orphan", 5555)]
    assert calls == [(5555, signal.SIGTERM), (5555, 0)]
    assert sleeps == [5]
    assert messages == ["killed orphan orch group 5555 for job job-orphan"]


def test_kill_orphan_orch_groups_stubborn_group_escalates_to_sigkill(monkeypatch):
    """A group surviving SIGTERM is rechecked then SIGKILLed."""
    import signal

    calls, sleeps, messages = setup_orphan_kill(monkeypatch, 5555, stubborn=True)
    assert watchdog.kill_orphan_orch_groups() == [("job-orphan", 5555)]
    assert calls == [(5555, signal.SIGTERM), (5555, 0), (5555, signal.SIGKILL)]
    assert sleeps == [5]
    assert (
        messages[-1] == "SIGKILL orphan orch group 5555 for job job-orphan after TERM"
    )


def test_kill_orphan_orch_groups_refuses_own_process_group(monkeypatch):
    """The caller's own process group is never signalled."""
    own_pgid = os.getpgrp()
    calls, sleeps, messages = setup_orphan_kill(monkeypatch, own_pgid, stubborn=True)
    assert watchdog.kill_orphan_orch_groups() == []
    assert calls == []
    assert sleeps == []
    assert messages == []


def test_kill_orphan_orch_groups_tolerates_already_dead_group(monkeypatch):
    """A group gone before SIGTERM is skipped without sleeping or logging."""
    calls = []

    def dead_killpg(pgid, sig):
        """Record the signal then report the group already gone."""
        calls.append((pgid, sig))
        raise ProcessLookupError

    sleeps = []
    messages = []
    monkeypatch.setattr(os, "killpg", dead_killpg)
    monkeypatch.setattr("time.sleep", sleeps.append)
    monkeypatch.setattr(watchdog, "log", messages.append)
    fake_ps_output(monkeypatch, orphan_ps_output(5555))
    assert watchdog.kill_orphan_orch_groups() == []
    import signal

    assert [sig for _, sig in calls] == [signal.SIGTERM]
    assert sleeps == []
    assert messages == []


def install_fake_systemctl(
    monkeypatch, system_exists, system_active, user_exists, user_active
):
    """Replace subprocess.run with a systemctl fake and record tmux relaunches."""
    calls = []
    tmux_starts = []

    def fake_run(cmd, **kwargs):
        """Answer systemctl cat/is-active/start and tmux probes from the fake state."""
        calls.append(list(cmd))
        if cmd[0] == "tmux":
            return SimpleNamespace(returncode=1, stdout="")
        if cmd[0] != "systemctl":
            raise AssertionError(f"unexpected command {cmd}")
        in_user_scope = "--user" in cmd
        exists = user_exists if in_user_scope else system_exists
        active = user_active if in_user_scope else system_active
        if "cat" in cmd:
            return SimpleNamespace(returncode=0 if exists else 1, stdout="[Unit]\n")
        if "is-active" in cmd:
            return SimpleNamespace(
                returncode=0 if active else 3,
                stdout="active\n" if active else "inactive\n",
            )
        if "start" in cmd:
            return SimpleNamespace(returncode=0, stdout="")
        raise AssertionError(f"unexpected systemctl command {cmd}")

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(watchdog, "log", lambda message: None)
    monkeypatch.setattr(watchdog, "tmux_start", lambda s, c: tmux_starts.append((s, c)))
    return calls, tmux_starts


@pytest.mark.parametrize(
    "system_exists,system_active,user_exists,user_active,expected_starts,expected_tmux",
    [
        (True, True, False, False, [], 0),
        (True, False, False, False, [["systemctl", "start", "bench-worker"]], 0),
        (False, False, True, True, [], 0),
        (
            False,
            False,
            True,
            False,
            [["systemctl", "--user", "start", "bench-worker"]],
            0,
        ),
        (False, False, False, False, [], 1),
    ],
    ids=[
        "system-active-no-start-no-tmux",
        "system-inactive-system-start",
        "system-missing-user-active-nothing",
        "system-missing-user-inactive-user-start",
        "both-missing-tmux-fallback-relaunch",
    ],
)
def test_ensure_worker_systemd_matrix(
    monkeypatch,
    system_exists,
    system_active,
    user_exists,
    user_active,
    expected_starts,
    expected_tmux,
):
    """ensure_worker starts the found scope's unit, else falls back to tmux."""
    calls, tmux_starts = install_fake_systemctl(
        monkeypatch, system_exists, system_active, user_exists, user_active
    )
    watchdog.ensure_worker("/profiles/qwen34b.yaml")
    starts = [cmd for cmd in calls if "start" in cmd]
    assert starts == expected_starts
    assert len(tmux_starts) == expected_tmux
    if expected_tmux:
        session, command = tmux_starts[0]
        assert session == "bench-worker"
        assert "-m bench_harness.graphrag.orchestrate" in command
        assert calls[0] == ["systemctl", "cat", "bench-worker"]
        assert calls[1] == ["systemctl", "--user", "cat", "bench-worker"]
    if system_exists:
        assert not any("--user" in cmd for cmd in calls)

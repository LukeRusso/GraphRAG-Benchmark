"""Tests for the worker server-health claim gate."""

import json
import os
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import queue as job_queue
from bench_harness.common import records, watchdog
from bench_harness.graphrag import worker


class StopLoop(Exception):
    """Sentinel raised by fake execution to break the worker loop."""


def job_dict(job_id, profile="serveprof", **extra):
    """Build a minimal queue job dict."""
    job = {
        "id": job_id,
        "kind": "query",
        "corpus": "Novel-X",
        "profile": profile,
        "variant": "v1",
        "depends_on": [],
        "priority": 100,
        "attempts": 0,
        "max_attempts": 3,
        "created": "2026-01-01T00:00:00+00:00",
        "params": {
            "index_entry_id": "entry-index-1",
            "input_entry_id": "entry-index-1",
        },
    }
    job.update(extra)
    return job


def write_profile(bench_root, name, body):
    """Write a profile YAML under a fake bench root and return its path."""
    path = bench_root / "bench_harness/graphrag/profiles" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body))
    return path


def serve_body():
    """Return a profile body whose serve block points at the fake runtime."""
    return {
        "serve": {
            "session": "vllm34",
            "command": "vllm serve m",
            "health_url": "http://{bind_host}:8000/v1/models",
        }
    }


def worker_args(work, bench_root, **overrides):
    """Return worker args rooted at work with fast polling."""
    args = SimpleNamespace(
        work=work,
        bench_root=bench_root,
        poll_seconds=0,
        once=True,
        time_budget_s=None,
        actor="host-me:1",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def pending_job(work):
    """Return the pending job-1 dict, or None when it is not pending."""
    path = job_queue.queue_dirs(work)["pending"] / "job-1.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def job_actions(work):
    """Return the recorded action names for job-1."""
    return [r["action"] for r in records.records_for_job(work, "job-1")]


def fail_execute(args, job):
    """Fail the test if execution happens."""
    raise AssertionError("execute_job must not run")


def test_profile_server_healthy_without_serve_never_probes(tmp_path, monkeypatch):
    """A profile with no serve block is healthy without any HTTP probe."""
    write_profile(
        tmp_path, "apiprof", {"roles": {"extraction": {"provider": "openai"}}}
    )

    def fail_healthy(url):
        """Fail the test if a probe happens."""
        raise AssertionError("healthy must not be called")

    monkeypatch.setattr(watchdog, "healthy", fail_healthy)
    assert worker.profile_server_healthy(tmp_path, "apiprof", {}) is True
    write_profile(tmp_path, "noserveurl", {"serve": {"session": "s", "command": "c"}})
    assert worker.profile_server_healthy(tmp_path, "noserveurl", {}) is True


def test_profile_server_healthy_uses_watchdog_with_substituted_url(
    tmp_path, monkeypatch
):
    """A serve profile probes the runtime-substituted health URL."""
    write_profile(tmp_path, "serveprof", serve_body())
    seen = []
    answers = iter([False, True])

    def fake_healthy(url):
        """Record the probed URL and answer in sequence."""
        seen.append(url)
        return next(answers)

    monkeypatch.setattr(watchdog, "healthy", fake_healthy)
    cache = {}
    assert worker.profile_server_healthy(tmp_path, "serveprof", cache) is False
    assert worker.profile_server_healthy(tmp_path, "serveprof", cache) is True
    assert seen == ["http://192.0.2.10:8000/v1/models"] * 2


def test_profile_health_url_cached_by_mtime(tmp_path, monkeypatch):
    """A second call at the same mtime does not re-read the profile file."""
    path = write_profile(tmp_path, "serveprof", serve_body())
    monkeypatch.setattr(watchdog, "healthy", lambda url: True)
    parses = []
    real_load = yaml.safe_load

    def counting_load(stream):
        """Count parses while delegating to the real loader."""
        parses.append(1)
        return real_load(stream)

    monkeypatch.setattr(yaml, "safe_load", counting_load)
    cache = {}
    assert worker.profile_server_healthy(tmp_path, "serveprof", cache) is True
    parses.clear()
    assert worker.profile_server_healthy(tmp_path, "serveprof", cache) is True
    assert parses == []
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert worker.profile_server_healthy(tmp_path, "serveprof", cache) is True
    assert len(parses) >= 1


def test_worker_idles_while_unhealthy_then_claims_after_recovery(tmp_path, monkeypatch):
    """An unhealthy server blocks claiming until health flips back."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    job_queue.enqueue(tmp_path, job_dict("job-1"))
    calls = {"health": 0}
    snapshot = {}

    def fake_healthy(bench_root, profile_name, cache):
        """Answer False three times, then True, snapshotting the queue."""
        calls["health"] += 1
        if calls["health"] == 1:
            job = pending_job(tmp_path)
            snapshot["attempts"] = job["attempts"] if job else None
            snapshot["actions"] = job_actions(tmp_path)
        return calls["health"] > 3

    monkeypatch.setattr(worker, "profile_server_healthy", fake_healthy)

    def stop_execute(args, job):
        """Stop the loop after the post-recovery claim."""
        raise StopLoop

    monkeypatch.setattr(worker, "execute_job", stop_execute)
    args = worker_args(tmp_path, tmp_path, once=False)
    with pytest.raises(StopLoop):
        worker.cmd_worker(args)
    assert calls["health"] == 4
    assert snapshot == {"attempts": 0, "actions": ["job_enqueued"]}
    assert pending_job(tmp_path) is None
    assert job_actions(tmp_path).count("job_claimed") == 1


def test_worker_unhealthy_log_throttled_per_profile(tmp_path, monkeypatch, capsys):
    """Repeated unhealthy polls log once per profile change, then every 120."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    job_queue.enqueue(tmp_path, job_dict("job-1"))
    calls = {"health": 0}

    def fake_healthy(bench_root, profile_name, cache):
        """Stay unhealthy for 250 polls, then recover."""
        calls["health"] += 1
        return calls["health"] > 250

    monkeypatch.setattr(worker, "profile_server_healthy", fake_healthy)

    def stop_execute(args, job):
        """Stop the loop after the post-recovery claim."""
        raise StopLoop

    monkeypatch.setattr(worker, "execute_job", stop_execute)
    args = worker_args(tmp_path, tmp_path, once=False)
    with pytest.raises(StopLoop):
        worker.cmd_worker(args)
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "server unhealthy" in line
    ]
    assert lines == ["server unhealthy for profile serveprof; idling"] * 3


def test_worker_once_unhealthy_exits_three_without_claiming(tmp_path, monkeypatch):
    """--once with a dead profile server exits 3 and leaves the job pending."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    write_profile(tmp_path, "serveprof", serve_body())
    monkeypatch.setattr(watchdog, "healthy", lambda url: False)
    monkeypatch.setattr(worker, "execute_job", fail_execute)
    job_queue.enqueue(tmp_path, job_dict("job-1"))
    assert worker.cmd_worker(worker_args(tmp_path, tmp_path)) == 3
    job = pending_job(tmp_path)
    assert job is not None
    assert job["attempts"] == 0
    assert job_actions(tmp_path) == ["job_enqueued"]


def test_worker_once_without_serve_profile_claims(tmp_path, monkeypatch):
    """--once claims a ready job whose profile needs no server."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    write_profile(
        tmp_path, "apiprof", {"roles": {"extraction": {"provider": "openai"}}}
    )

    def fail_healthy(url):
        """Fail the test if a probe happens."""
        raise AssertionError("healthy must not be called")

    monkeypatch.setattr(watchdog, "healthy", fail_healthy)
    monkeypatch.setattr(worker, "execute_job", lambda args, job: 0)
    job_queue.enqueue(tmp_path, job_dict("job-1", profile="apiprof"))
    assert worker.cmd_worker(worker_args(tmp_path, tmp_path)) == 0
    assert (job_queue.queue_dirs(tmp_path)["done"] / "job-1.json").exists()


@pytest.mark.parametrize(
    "kind,expected_s",
    [
        ("build_index", 9125),
        ("extract_graph", 7200),
        ("build_communities", 7200),
        ("query", 259200),
        ("score", 172800),
    ],
)
def test_kind_timeout_matches_measured_sizing(kind, expected_s):
    """Kind timeouts equal ceil(1.5x measured max) floored at prior values, query 72h and score 48h."""
    assert worker.KIND_TIMEOUTS[kind] == expected_s
    assert worker._kind_timeout(kind) == expected_s


def test_worker_startup_kills_orphan_orchs_for_recovered_jobs_before_claiming(
    tmp_path, monkeypatch
):
    """Startup kills orphan orch trees for recovered jobs before the claim loop."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    write_profile(
        tmp_path, "apiprof", {"roles": {"extraction": {"provider": "openai"}}}
    )
    events = []

    def fake_recover(work, actor=None):
        """Report one recovered job without touching the queue tree."""
        events.append(("recover", work))
        return ["job-old"]

    def fake_kill_orphans(job_ids=None):
        """Record the orphan cleanup call and its job filter."""
        events.append(("kill_orphans", list(job_ids or [])))

    def fake_execute(args, job):
        """Record execution after startup cleanup and succeed."""
        events.append(("execute", job["id"]))
        return 0

    monkeypatch.setattr(job_queue, "recover", fake_recover)
    monkeypatch.setattr(watchdog, "kill_orphan_orch_groups", fake_kill_orphans)
    monkeypatch.setattr(worker, "execute_job", fake_execute)
    job_queue.enqueue(tmp_path, job_dict("job-1", profile="apiprof"))
    assert worker.cmd_worker(worker_args(tmp_path, tmp_path)) == 0
    assert events == [
        ("recover", tmp_path),
        ("kill_orphans", ["job-old"]),
        ("execute", "job-1"),
    ]


def finish_dep_job(tmp_path):
    """Enqueue, claim, and finish the dep-extract job as done."""
    job_queue.enqueue(tmp_path, job_dict("dep-extract"))
    claimed = job_queue.claim(tmp_path, "dep-extract", actor="host-me:1")
    return job_queue.finish(tmp_path, claimed, "done", {"exit": 0, "elapsed_s": 1})


def test_worker_unresolvable_predecessor_fails_job_once(tmp_path, monkeypatch):
    """A job with no resolvable predecessor fails and --once returns 1."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    finish_dep_job(tmp_path)
    monkeypatch.setattr(worker, "execute_job", fail_execute)
    job_queue.enqueue(
        tmp_path,
        job_dict(
            "job-1",
            kind="build_communities",
            profile="apiprof",
            depends_on=["dep-extract"],
            params={
                "arm": "leiden",
                "extract_entry_id": None,
                "input_entry_id": None,
            },
        ),
    )
    assert worker.cmd_worker(worker_args(tmp_path, tmp_path)) == 1
    job = pending_job(tmp_path)
    assert job is not None
    assert job["attempts"] == 1
    assert "missing extract completion record" in job["last_error"]["error"]
    assert job_actions(tmp_path) == ["job_enqueued", "job_claimed", "job_finished"]


def test_worker_resolvable_predecessor_claims_with_stamped_params(
    tmp_path, monkeypatch
):
    """A resolvable predecessor claims the job with stamped params."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    finish_dep_job(tmp_path)
    records.append_record(
        tmp_path,
        {
            "action": "stage_completed",
            "job_id": "dep-extract",
            "kind": "extract_graph",
            "corpus": "Novel-X",
            "entry_id": "entry-extract-1",
            "exit_code": 0,
        },
    )
    seen = {}

    def fake_execute(args, job):
        """Record the claimed job params and succeed."""
        seen["params"] = dict(job["params"])
        return 0

    monkeypatch.setattr(worker, "execute_job", fake_execute)
    job_queue.enqueue(
        tmp_path,
        job_dict(
            "job-1",
            kind="build_communities",
            profile="apiprof",
            depends_on=["dep-extract"],
            params={
                "arm": "leiden",
                "extract_entry_id": None,
                "input_entry_id": None,
            },
        ),
    )
    assert worker.cmd_worker(worker_args(tmp_path, tmp_path)) == 0
    assert seen["params"]["extract_entry_id"] == "entry-extract-1"
    assert seen["params"]["input_entry_id"] == "entry-extract-1"
    assert (job_queue.queue_dirs(tmp_path)["done"] / "job-1.json").exists()

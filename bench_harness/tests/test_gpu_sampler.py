"""Tests for the per-job GPU sampler."""

import subprocess
import types

from bench_harness.common import gpu_sampler
from bench_harness.common.gpu_sampler import start_sampler, stop_sampler
from bench_harness.graphrag import worker


class FakeProc:
    """Fake sampler process recording terminate, kill, and wait calls."""

    def __init__(self, already_exited=False, hang=False):
        self.returncode = 0 if already_exited else None
        self.hang = hang
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_timeouts = []

    def poll(self):
        """Return the fake exit code, or None while running."""
        return self.returncode

    def terminate(self):
        """Record SIGTERM, exiting unless the fake is hung."""
        self.terminate_calls += 1
        if self.returncode is not None:
            raise ProcessLookupError("no such process")
        if not self.hang:
            self.returncode = -15

    def kill(self):
        """Record SIGKILL and exit."""
        self.kill_calls += 1
        self.hang = False
        self.returncode = -9

    def wait(self, timeout=None):
        """Return the exit code, timing out first when hung."""
        self.wait_timeouts.append(timeout)
        if timeout is not None and self.hang:
            raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def install_fake_popen(monkeypatch, proc):
    """Patch gpu_sampler to find nvidia-smi and launch the fake process."""
    calls = []

    def fake_popen(argv, stdout=None, stderr=None):
        calls.append({"argv": argv, "stdout": stdout, "stderr": stderr})
        return proc

    monkeypatch.setattr(gpu_sampler.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu_sampler.subprocess, "Popen", fake_popen)
    return calls


def test_start_sampler_absent_binary_returns_none(monkeypatch, tmp_path):
    """No nvidia-smi on PATH means no sampler and no process."""
    calls = []
    monkeypatch.setattr(gpu_sampler.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        gpu_sampler.subprocess, "Popen", lambda *a, **kw: calls.append((a, kw))
    )
    csv_path = tmp_path / "gpu-1.csv"
    assert start_sampler(csv_path) is None
    assert calls == []
    assert not csv_path.exists()


def test_start_sampler_present_binary_argv_and_redirect(monkeypatch, tmp_path):
    """A present nvidia-smi gets the query argv with stdout to the CSV."""
    proc = FakeProc()
    calls = install_fake_popen(monkeypatch, proc)
    csv_path = tmp_path / "nested" / "deep" / "gpu-1.csv"
    handle = start_sampler(csv_path)
    try:
        assert handle is not None
        started_proc, file_handle = handle
        assert started_proc is proc
        assert calls[0]["argv"] == [
            "nvidia-smi",
            "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
            "--format=csv,noheader",
            "--loop-ms=1000",
        ]
        assert calls[0]["stdout"] is file_handle
        assert file_handle.name == str(csv_path)
        assert calls[0]["stderr"] == subprocess.DEVNULL
        assert csv_path.parent.is_dir()
        assert csv_path.exists()
    finally:
        stop_sampler(handle)


def test_start_sampler_custom_interval(monkeypatch, tmp_path):
    """The interval argument becomes the nvidia-smi loop period."""
    proc = FakeProc()
    calls = install_fake_popen(monkeypatch, proc)
    handle = start_sampler(tmp_path / "gpu-2.csv", interval_ms=250)
    try:
        assert calls[0]["argv"][-1] == "--loop-ms=250"
    finally:
        stop_sampler(handle)


def test_stop_sampler_terminates_live_proc_and_closes(monkeypatch, tmp_path):
    """Stopping a live sampler terminates it and closes the CSV handle."""
    proc = FakeProc()
    install_fake_popen(monkeypatch, proc)
    handle = start_sampler(tmp_path / "gpu-3.csv")
    file_handle = handle[1]
    stop_sampler(handle)
    assert proc.terminate_calls == 1
    assert proc.kill_calls == 0
    assert proc.wait_timeouts == [5]
    assert file_handle.closed


def test_stop_sampler_handles_already_exited_proc(monkeypatch, tmp_path):
    """Stopping an already-exited sampler closes the handle without error."""
    proc = FakeProc(already_exited=True)
    install_fake_popen(monkeypatch, proc)
    handle = start_sampler(tmp_path / "gpu-4.csv")
    file_handle = handle[1]
    stop_sampler(handle)
    assert file_handle.closed


def test_stop_sampler_kills_hung_proc(monkeypatch, tmp_path):
    """A sampler that ignores SIGTERM is killed after the wait timeout."""
    proc = FakeProc(hang=True)
    install_fake_popen(monkeypatch, proc)
    handle = start_sampler(tmp_path / "gpu-5.csv")
    file_handle = handle[1]
    stop_sampler(handle)
    assert proc.terminate_calls == 1
    assert proc.kill_calls == 1
    assert proc.returncode == -9
    assert file_handle.closed


def test_stop_sampler_none_is_noop():
    """Stopping no sampler does nothing."""
    assert stop_sampler(None) is None


def make_worker_args(tmp_path):
    """Return worker args rooted in a temporary directory."""
    return types.SimpleNamespace(
        bench_root=tmp_path / "bench",
        work=tmp_path / "work",
        python="/venv/python",
        bench_python="/bench-venv/python",
        api_key="test-key",
        sync_to=None,
    )


def make_job():
    """Return a minimal build_index job."""
    return {
        "id": "job-42",
        "profile": "someprofile",
        "kind": "build_index",
        "corpus": "Novel-X",
        "params": {},
    }


def test_execute_job_starts_and_stops_sampler_on_failure(monkeypatch, tmp_path):
    """The sampler wraps the timed run and its code passes through."""
    args = make_worker_args(tmp_path)
    events = []
    sentinel = object()

    def fake_start(path):
        events.append(("start", path))
        return sentinel

    def fake_stop(handle):
        events.append(("stop", handle))

    def fake_run(cmd, cwd, log, env, timeout_s):
        events.append(("run", cmd))
        return 7

    monkeypatch.setattr(worker, "start_sampler", fake_start)
    monkeypatch.setattr(worker, "stop_sampler", fake_stop)
    monkeypatch.setattr(worker, "_run_timed", fake_run)
    result = worker.execute_job(args, make_job())
    assert result == 7
    assert [name for name, _ in events] == ["start", "run", "stop"]
    assert events[0][1] == args.work / "logs" / "gpu-job-42.csv"
    assert events[2][1] is sentinel


def test_execute_job_without_sampler_still_returns_code(monkeypatch, tmp_path):
    """An unavailable sampler never changes the job return code."""
    args = make_worker_args(tmp_path)
    stopped = []
    monkeypatch.setattr(worker, "start_sampler", lambda path: None)
    monkeypatch.setattr(worker, "stop_sampler", lambda handle: stopped.append(handle))
    monkeypatch.setattr(worker, "_run_timed", lambda *a: 3)
    assert worker.execute_job(args, make_job()) == 3
    assert stopped == [None]

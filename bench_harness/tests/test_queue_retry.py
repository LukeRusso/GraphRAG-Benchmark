"""Tests for queue.retry."""

import json

from bench_harness.common.queue import queue_dirs, retry


def write_job(work, state, job):
    """Write a job JSON file directly under a queue state directory."""
    directory = queue_dirs(work)[state]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{job['id']}.json"
    path.write_text(json.dumps(job, indent=2, sort_keys=True))
    return path


def read_job(path):
    """Load a job JSON file."""
    return json.loads(path.read_text())


def test_retry_failed_job_resets_to_pending(tmp_path):
    """A failed job retries to pending with attempts and timestamps cleared."""
    path = write_job(
        tmp_path,
        "failed",
        {
            "id": "job-1",
            "attempts": 3,
            "started_at": "2026-01-01T00:00:00+00:00",
            "finished_at": "2026-01-01T00:01:00+00:00",
            "last_error": {"exit": 1},
        },
    )
    assert retry(tmp_path, "job-1") is True
    assert not path.exists()
    job = read_job(queue_dirs(tmp_path)["pending"] / "job-1.json")
    assert job["attempts"] == 0
    assert "started_at" not in job
    assert "finished_at" not in job
    assert "last_error" not in job


def test_retry_done_job_resets_to_pending(tmp_path):
    """A done job retries to pending with attempts and timestamps cleared."""
    path = write_job(
        tmp_path,
        "done",
        {
            "id": "job-2",
            "attempts": 1,
            "started_at": "2026-01-01T00:00:00+00:00",
            "finished_at": "2026-01-01T00:01:00+00:00",
            "last_error": {"exit": 1},
        },
    )
    assert retry(tmp_path, "job-2") is True
    assert not path.exists()
    job = read_job(queue_dirs(tmp_path)["pending"] / "job-2.json")
    assert job["attempts"] == 0
    assert "started_at" not in job
    assert "finished_at" not in job
    assert "last_error" not in job


def test_retry_pending_job_is_unchanged(tmp_path):
    """A pending job is not retried and its file is unchanged."""
    path = write_job(tmp_path, "pending", {"id": "job-3", "attempts": 2})
    before = path.read_text()
    assert retry(tmp_path, "job-3") is False
    assert path.read_text() == before


def test_retry_missing_job_returns_false(tmp_path):
    """A missing job id retries to False."""
    assert retry(tmp_path, "missing") is False

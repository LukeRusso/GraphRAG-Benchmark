"""File-based job queue for Bench harness stages.

Jobs are JSON files moved between state directories under work/queue/.
Claiming a job is an atomic rename, so a single worker needs no lock server.
"""


def queue_dirs(work):
    """Return the queue state directory paths for a work directory."""
    from pathlib import Path

    base = Path(work) / "queue"
    return {state: base / state for state in ("pending", "running", "done", "failed")}


def ensure_dirs(work):
    """Create the queue state directories."""
    for path in queue_dirs(work).values():
        path.mkdir(parents=True, exist_ok=True)


def find_job(work, job_id):
    """Return (state, path) for a job id, or (None, None)."""
    for state, directory in queue_dirs(work).items():
        path = directory / f"{job_id}.json"
        if path.exists():
            return state, path
    return None, None


def load_job(path):
    """Load a job JSON file."""
    import json

    return json.loads(path.read_text())


def save_job(path, job):
    """Write a job JSON file."""
    import json

    path.write_text(json.dumps(job, indent=2, sort_keys=True))


def enqueue(work, job):
    """Add a job to pending unless its id already exists in any state."""
    ensure_dirs(work)
    state, _ = find_job(work, job["id"])
    if state is not None:
        return False
    save_job(queue_dirs(work)["pending"] / f"{job['id']}.json", job)
    return True


def list_jobs(work):
    """Return jobs grouped by queue state."""
    ensure_dirs(work)
    grouped = {}
    for state, directory in queue_dirs(work).items():
        grouped[state] = [load_job(p) for p in sorted(directory.glob("*.json"))]
    return grouped


def ready_jobs(work):
    """Return pending jobs whose dependencies are all done, best first."""
    grouped = list_jobs(work)
    done_ids = {job["id"] for job in grouped["done"]}
    ready = [
        job for job in grouped["pending"] if set(job.get("depends_on", [])) <= done_ids
    ]
    return sorted(
        ready, key=lambda job: (-job.get("priority", 0), job.get("created", ""))
    )


def claim(work, job):
    """Atomically move a pending job to running and stamp it."""
    import datetime

    pending = queue_dirs(work)["pending"] / f"{job['id']}.json"
    running = queue_dirs(work)["running"] / f"{job['id']}.json"
    pending.rename(running)
    job = load_job(running)
    job["started_at"] = datetime.datetime.now(datetime.UTC).isoformat()
    save_job(running, job)
    return job


def finish(work, job, state, detail):
    """Move a running job to its terminal state with a detail payload."""
    import datetime

    job["finished_at"] = datetime.datetime.now(datetime.UTC).isoformat()
    job["result"] = detail
    save_job(queue_dirs(work)["running"] / f"{job['id']}.json", job)
    (queue_dirs(work)["running"] / f"{job['id']}.json").rename(
        queue_dirs(work)[state] / f"{job['id']}.json"
    )
    return job


def fail(work, job, detail):
    """Record a failed attempt; requeue or terminally fail the job."""
    job["attempts"] = job.get("attempts", 0) + 1
    if job["attempts"] >= job.get("max_attempts", 3):
        return finish(work, job, "failed", detail)
    job["last_error"] = detail
    save_job(queue_dirs(work)["running"] / f"{job['id']}.json", job)
    (queue_dirs(work)["running"] / f"{job['id']}.json").rename(
        queue_dirs(work)["pending"] / f"{job['id']}.json"
    )
    return job


def cancel(work, job_id):
    """Delete a pending job. Return True when a job was removed."""
    state, path = find_job(work, job_id)
    if state != "pending":
        return False
    path.unlink()
    return True


def retry(work, job_id):
    """Reset a done or failed job back to pending. Return True when retried."""
    state, path = find_job(work, job_id)
    if state not in ("done", "failed"):
        return False
    ensure_dirs(work)
    job = load_job(path)
    job["attempts"] = 0
    for key in ("started_at", "finished_at", "last_error"):
        job.pop(key, None)
    save_job(queue_dirs(work)["pending"] / f"{job_id}.json", job)
    path.unlink()
    return True


def recover(work):
    """Return jobs left in running by a dead worker back to pending."""
    ensure_dirs(work)
    recovered = []
    for path in list(queue_dirs(work)["running"].glob("*.json")):
        job = load_job(path)
        path.rename(queue_dirs(work)["pending"] / path.name)
        recovered.append(job["id"])
    return recovered

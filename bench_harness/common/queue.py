"""File-based job queue for Bench harness stages.

Jobs are JSON files moved between state directories under work/queue/.
Claiming a job is an atomic rename, so a single worker needs no lock server.
"""

STATES = ("pending", "running", "done", "failed", "cancelled")


def queue_dirs(work):
    """Return the queue state directory paths for a work directory."""
    from pathlib import Path

    base = Path(work) / "queue"
    return {state: base / state for state in STATES}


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
    """Add a job to pending; skip live ids, replace cancelled ones, and report the outcome."""
    ensure_dirs(work)
    state, path = find_job(work, job["id"])
    if state is not None and state != "cancelled":
        return "skipped"
    if state == "cancelled":
        path.unlink()
        save_job(queue_dirs(work)["pending"] / f"{job['id']}.json", job)
        return "replaced-cancelled"
    save_job(queue_dirs(work)["pending"] / f"{job['id']}.json", job)
    return "created"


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


def jobs_matching(work, states=None, kind=None, contains=None, job_id=None):
    """Return (state, job) pairs matching every given selector."""
    if states is None:
        states = STATES
    elif isinstance(states, str):
        states = (states,)
    grouped = list_jobs(work)
    matched = []
    for state in states:
        for job in grouped.get(state, []):
            if job_id is not None and job["id"] != job_id:
                continue
            if kind is not None and job.get("kind") != kind:
                continue
            if contains is not None and contains not in job["id"]:
                continue
            matched.append((state, job))
    return matched


def blocked_jobs(work):
    """Return (job, dep_id, dep_state) for pending jobs with an unsatisfied first dep."""
    grouped = list_jobs(work)
    done_ids = {job["id"] for job in grouped["done"]}
    state_by_id = {job["id"]: state for state, jobs in grouped.items() for job in jobs}
    blocked = []
    for job in grouped["pending"]:
        for dep in job.get("depends_on", []):
            if dep not in done_ids:
                blocked.append((job, dep, state_by_id.get(dep, "missing")))
                break
    return blocked


def count_dependents_blocked_by(work, cancelled_ids):
    """Count pending jobs whose first unsatisfied dep is among the given ids."""
    cancelled = set(cancelled_ids)
    return sum(1 for _, dep, _ in blocked_jobs(work) if dep in cancelled)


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
    """Move a job in any state except cancelled to cancelled, stamped with cancelled_at."""
    import datetime

    state, path = find_job(work, job_id)
    if state is None or state == "cancelled":
        return False
    ensure_dirs(work)
    job = load_job(path)
    job["cancelled_at"] = datetime.datetime.now(datetime.UTC).isoformat()
    save_job(queue_dirs(work)["cancelled"] / f"{job_id}.json", job)
    path.unlink()
    return True


def retry(work, job_id, keep_attempts=False):
    """Reset a done, failed, cancelled, or running job back to pending."""
    state, path = find_job(work, job_id)
    if state not in ("done", "failed", "cancelled", "running"):
        return False
    ensure_dirs(work)
    job = load_job(path)
    if not keep_attempts:
        job["attempts"] = 0
    for key in ("started_at", "finished_at", "last_error", "cancelled_at"):
        job.pop(key, None)
    save_job(queue_dirs(work)["pending"] / f"{job_id}.json", job)
    path.unlink()
    return True


def purge(work, job_id):
    """Permanently delete a job file from any state."""
    state, path = find_job(work, job_id)
    if state is None:
        return False
    path.unlink()
    return True


def set_priority(work, job_id, priority):
    """Set a job's priority in place."""
    state, path = find_job(work, job_id)
    if state is None:
        return False
    job = load_job(path)
    job["priority"] = priority
    save_job(path, job)
    return True


def set_param(work, job_id, name, value):
    """Set one params entry on a job in place."""
    state, path = find_job(work, job_id)
    if state is None:
        return False
    job = load_job(path)
    job.setdefault("params", {})[name] = value
    save_job(path, job)
    return True


def drop_dep_prefix(work, job_id, prefix):
    """Remove dependencies starting with prefix; True only when one was dropped."""
    state, path = find_job(work, job_id)
    if state is None:
        return False
    job = load_job(path)
    deps = [dep for dep in job.get("depends_on", []) if not dep.startswith(prefix)]
    if len(deps) == len(job.get("depends_on", [])):
        return False
    job["depends_on"] = deps
    save_job(path, job)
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

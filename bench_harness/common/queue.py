"""File-based job queue for Bench harness stages.

Jobs are JSON files moved between state directories under work/queue/.
Claiming a job is an atomic rename, so a single worker needs no lock server.
Every mutation is saved atomically first; a record is appended after, except
purge, whose tombstone precedes the unlink.
"""

import copy
import datetime
import json
import os
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

from bench_harness.common import records

STATES = ("pending", "running", "done", "failed", "cancelled")


def _now_ts():
    """Return the current UTC timestamp in ISO form."""
    return datetime.datetime.now(datetime.UTC).isoformat()


def _fsync_dir(directory):
    """Fsync a directory so a rename inside it survives a crash."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_text(path, text):
    """Write text to path atomically via a same-directory temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def _event_from_job(
    job, action, actor=None, detail=None, exit_code=None, elapsed_s=None
):
    """Build a record event from a job dict and transition outcome fields."""
    if job is None:
        job = {}
    params = job.get("params") if isinstance(job.get("params"), dict) else {}

    def pick(*values):
        """Return the first non-None value."""
        for value in values:
            if value is not None:
                return value
        return None

    if isinstance(detail, dict):
        if exit_code is None:
            exit_code = detail.get("exit_code", detail.get("exit"))
        if elapsed_s is None:
            elapsed_s = detail.get("elapsed_s")
    return {
        "actor": pick(actor, job.get("actor")),
        "action": action,
        "job_id": job.get("id"),
        "kind": job.get("kind"),
        "corpus": job.get("corpus"),
        "arm": pick(job.get("arm"), params.get("arm")),
        "profile": job.get("profile"),
        "mode": pick(job.get("mode"), params.get("mode")),
        "variant": job.get("variant"),
        "path": job.get("path"),
        "entry_id": pick(job.get("entry_id"), params.get("entry_id")),
        "extract_identity": pick(
            job.get("extract_identity"), params.get("extract_identity")
        ),
        "settings_sha256": pick(
            job.get("settings_sha256"), params.get("settings_sha256")
        ),
        "attempt": pick(job.get("attempt"), job.get("attempts", 0)),
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "manifest_path": pick(job.get("manifest_path"), params.get("manifest_path")),
        "manifest_sha256": pick(
            job.get("manifest_sha256"), params.get("manifest_sha256")
        ),
        "detail": detail,
    }


def _record(work, job, action, actor=None, detail=None, exit_code=None, elapsed_s=None):
    """Append a queue transition record built from a job."""
    if action in ("job_enqueued", "job_claimed", "job_updated"):
        params = copy.deepcopy(job.get("params") or {}) if isinstance(job, dict) else {}
        if isinstance(detail, dict):
            detail = {**detail, "params": params}
        elif detail is None:
            detail = {"params": params}
        else:
            detail = {"result": detail, "params": params}
    return records.append_record(
        work,
        _event_from_job(
            job,
            action,
            actor=actor,
            detail=detail,
            exit_code=exit_code,
            elapsed_s=elapsed_s,
        ),
    )


def queue_dirs(work):
    """Return the queue state directory paths for a work directory."""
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
    return json.loads(Path(path).read_text())


def save_job(path, job):
    """Write a job JSON file atomically."""
    text = json.dumps(job, indent=2, sort_keys=True)
    _atomic_write_text(path, text)


def enqueue(work, job):
    """Add a job to pending; skip live ids, replace cancelled ones, and report the outcome."""
    ensure_dirs(work)
    state, path = find_job(work, job["id"])
    if state is not None and state != "cancelled":
        return "skipped"
    if state == "cancelled":
        path.unlink()
        save_job(queue_dirs(work)["pending"] / f"{job['id']}.json", job)
        outcome = "replaced-cancelled"
    else:
        save_job(queue_dirs(work)["pending"] / f"{job['id']}.json", job)
        outcome = "created"
    _record(work, job, "job_enqueued", detail={"outcome": outcome})
    return outcome


def clone_job(
    work,
    source,
    overrides=None,
    *,
    judge_label=None,
    judge_model=None,
    judge_mode=None,
    base_url=None,
    priority=None,
    profile=None,
    corpus=None,
    arm=None,
    mode=None,
):
    """Deep-copy a job with overrides applied, reset its run state, and enqueue it."""
    cloned = copy.deepcopy(source)
    if not isinstance(cloned.get("params"), dict):
        cloned["params"] = {}
    for key, value in (overrides or {}).items():
        if key == "params" and isinstance(value, dict):
            cloned["params"].update(copy.deepcopy(value))
        else:
            cloned[key] = copy.deepcopy(value)
    params = cloned["params"]
    if judge_label is not None:
        params["judge_label"] = judge_label
    if judge_model is not None:
        params["judge_model"] = judge_model
    if judge_mode is not None:
        params["judge_mode"] = judge_mode
    if base_url is not None:
        params["base_url"] = base_url
    if priority is not None:
        cloned["priority"] = priority
    if profile is not None:
        cloned["profile"] = profile
    if corpus is not None:
        cloned["corpus"] = corpus
        if "corpus" in params:
            params["corpus"] = corpus
    if arm is not None:
        params["arm"] = arm
        if "arm" in cloned:
            cloned["arm"] = arm
    if mode is not None:
        params["mode"] = mode
        if "mode" in cloned:
            cloned["mode"] = mode
    cloned["depends_on"] = []
    cloned["attempts"] = 0
    cloned["started_at"] = None
    cloned["finished_at"] = None
    cloned["last_error"] = None
    cloned["result"] = None
    cloned.pop("cancelled_at", None)
    cloned["created"] = _now_ts()
    return enqueue(work, cloned)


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


def jobs_matching(work, states, kind=None, contains=None, job_id=None):
    """Return (state, job) pairs matching every given selector."""
    if isinstance(states, str):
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


def claim(work, job, actor=None, resolved_params=None):
    """Atomically move a pending job to running, stamp it, and record the claim."""
    ensure_dirs(work)
    job_id = job["id"] if isinstance(job, dict) else str(job)
    pending = queue_dirs(work)["pending"] / f"{job_id}.json"
    running = queue_dirs(work)["running"] / f"{job_id}.json"
    snapshot = copy.deepcopy(load_job(pending))
    pending.rename(running)
    claimed = load_job(running)
    claimed["started_at"] = _now_ts()
    if actor is not None:
        claimed["actor"] = actor
    if resolved_params:
        claimed.setdefault("params", {}).update(resolved_params)
    save_job(running, claimed)
    detail = {"resolved_params": resolved_params} if resolved_params else None
    try:
        _record(work, claimed, "job_claimed", actor=actor, detail=detail)
    except Exception:
        with suppress(OSError, TypeError, ValueError):
            save_job(pending, snapshot)
            if running.exists():
                running.unlink()
        raise
    return claimed


def finish(work, job, state, detail):
    """Move a running job to its terminal state with a detail payload."""
    ensure_dirs(work)
    job["finished_at"] = _now_ts()
    job["result"] = detail
    running = queue_dirs(work)["running"] / f"{job['id']}.json"
    save_job(running, job)
    os.replace(running, queue_dirs(work)[state] / f"{job['id']}.json")
    _record(work, job, "job_finished", detail=detail)
    return job


def fail(work, job, detail):
    """Record a failed attempt; requeue or terminally fail the job."""
    ensure_dirs(work)
    job["attempts"] = job.get("attempts", 0) + 1
    if job["attempts"] >= job.get("max_attempts", 3):
        return finish(work, job, "failed", detail)
    job["last_error"] = detail
    running = queue_dirs(work)["running"] / f"{job['id']}.json"
    save_job(running, job)
    os.replace(running, queue_dirs(work)["pending"] / f"{job['id']}.json")
    if isinstance(detail, dict):
        record_detail = {**detail, "requeued": True}
    else:
        record_detail = {"result": detail, "requeued": True}
    _record(work, job, "job_finished", detail=record_detail)
    return job


def cancel(work, job_id):
    """Move a job in any state except cancelled to cancelled, stamped with cancelled_at."""
    state, path = find_job(work, job_id)
    if state is None or state == "cancelled":
        return False
    ensure_dirs(work)
    job = load_job(path)
    job["cancelled_at"] = _now_ts()
    save_job(queue_dirs(work)["cancelled"] / f"{job_id}.json", job)
    path.unlink()
    _record(work, job, "job_cancelled", detail={"from_state": state})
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
    for key in ("started_at", "finished_at", "last_error", "cancelled_at", "actor"):
        job.pop(key, None)
    save_job(queue_dirs(work)["pending"] / f"{job_id}.json", job)
    path.unlink()
    _record(
        work,
        job,
        "job_retried",
        detail={"from_state": state, "keep_attempts": bool(keep_attempts)},
    )
    return True


def purge(work, job_id):
    """Permanently delete a job file from any state, tombstoned first."""
    state, path = find_job(work, job_id)
    if state is None:
        return False
    job = load_job(path)
    _record(work, job, "job_purged", detail={"from_state": state})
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
    _record(work, job, "job_updated", detail={"priority": priority})
    return True


def set_param(work, job_id, name, value):
    """Set one params entry on a job in place."""
    state, path = find_job(work, job_id)
    if state is None:
        return False
    job = load_job(path)
    job.setdefault("params", {})[name] = value
    save_job(path, job)
    _record(work, job, "job_updated", detail={"param": name, "value": value})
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
    dropped = [dep for dep in job.get("depends_on", []) if dep.startswith(prefix)]
    job["depends_on"] = deps
    save_job(path, job)
    _record(
        work,
        job,
        "job_updated",
        detail={"drop_dep_prefix": prefix, "dropped": dropped},
    )
    return True


def _last_claim_actor(work, job_id):
    """Return the actor of the latest job_claimed record for a job, or None."""
    claims = [
        record
        for record in records.records_for_job(work, job_id)
        if record.get("action") == "job_claimed"
    ]
    return claims[-1].get("actor") if claims else None


def recover(work, actor=None):
    """Return jobs left in running by a dead worker back to pending."""
    ensure_dirs(work)
    recovered = []
    left = []
    for path in sorted(queue_dirs(work)["running"].glob("*.json")):
        job = load_job(path)
        previous_actor = _last_claim_actor(work, job["id"])
        if actor is not None and previous_actor is not None and previous_actor != actor:
            left.append((job["id"], previous_actor))
            continue
        os.replace(path, queue_dirs(work)["pending"] / path.name)
        recovered.append(job["id"])
        _record(
            work,
            job,
            "job_recovered",
            actor=actor,
            detail={"previous_actor": previous_actor},
        )
    for job_id, previous_actor in left:
        print(
            f"warning: leaving running job {job_id} claimed by {previous_actor}",
            file=sys.stderr,
            flush=True,
        )
    return recovered

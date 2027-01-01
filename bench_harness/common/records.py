"""Append-only content-addressed event records under work/records/."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1
INDEX_KINDS = ("extract_graph", "build_communities")
_FIELDS = (
    "schema_version",
    "ts",
    "host",
    "actor",
    "action",
    "job_id",
    "kind",
    "corpus",
    "arm",
    "profile",
    "mode",
    "variant",
    "path",
    "entry_id",
    "extract_identity",
    "settings_sha256",
    "attempt",
    "exit_code",
    "elapsed_s",
    "manifest_path",
    "manifest_sha256",
    "detail",
    "output_sha256",
    "predecessor_entry_ids",
)


def actor_identity():
    """Return the record actor for this process: host plus Slurm id or worker."""
    suffix = os.environ.get("SLURM_JOB_ID") or "worker"
    return f"{socket.gethostname()}:{suffix}"


def _now_ts():
    """Return the current UTC timestamp in ISO form."""
    import datetime

    return datetime.datetime.now(datetime.UTC).isoformat()


def _normalise(event):
    """Return a schema_version 1 record with every field present."""
    event = event or {}
    payload = {"schema_version": SCHEMA_VERSION}
    for field in _FIELDS[1:]:
        payload[field] = event.get(field)
    if not payload["ts"]:
        payload["ts"] = _now_ts()
    if not payload["host"]:
        payload["host"] = socket.gethostname()
    if not payload["actor"]:
        payload["actor"] = actor_identity()
    for field in ("path", "manifest_path"):
        if isinstance(payload[field], Path):
            payload[field] = str(payload[field])
    detail = payload["detail"]
    if detail is not None and not isinstance(detail, dict):
        payload["detail"] = {"value": detail}
    return payload


def _canonical(payload):
    """Return the canonical JSON encoding of a record."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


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


def records_dir(work):
    """Return the records directory for a work directory."""
    return Path(work) / "records"


def append_record(work, event):
    """Append one immutable record and return its sha256 filename stem."""
    payload = _normalise(event)
    canonical = _canonical(payload)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    directory = records_dir(work)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{digest}.json"
    if dest.exists():
        return digest
    _atomic_write_text(dest, canonical + "\n")
    return digest


def read_records(work, job_id=None):
    """Return every record under work, sorted by (ts, filename)."""
    directory = records_dir(work)
    if not directory.exists():
        return []
    items = []
    for path in directory.glob("*.json"):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            items.append((str(payload.get("ts") or ""), path.name, _normalise(payload)))
    items.sort(key=lambda item: (item[0], item[1]))
    found = [item[2] for item in items]
    if job_id is not None:
        found = [record for record in found if record.get("job_id") == job_id]
    return found


def records_for_job(work, job_id):
    """Return every record for one job id, sorted by (ts, filename)."""
    return [r for r in read_records(work) if r.get("job_id") == job_id]


def latest_completion(
    work, *, job_id=None, kind=None, corpus=None, arm=None, variant=None, mode=None
):
    """Return the latest successful completion record matching the given stamps."""
    wanted = {
        "job_id": job_id,
        "kind": kind,
        "corpus": corpus,
        "arm": arm,
        "variant": variant,
        "mode": mode,
    }
    found = [
        record
        for record in read_records(work)
        if record.get("exit_code") == 0
        and record.get("entry_id")
        and all(
            value is None or record.get(field) == value
            for field, value in wanted.items()
        )
    ]
    for action in ("stage_completed", "job_finished"):
        matches = [record for record in found if record.get("action") == action]
        if matches:
            return matches[-1]
    return None


def _ledger_entries(records_list):
    """Return the materialised ledger view entries for a record list."""
    best = {}
    for record in records_list:
        if record.get("action") != "stage_completed":
            continue
        if record.get("kind") not in INDEX_KINDS:
            continue
        if record.get("exit_code") != 0:
            continue
        entry_id = record.get("entry_id")
        if not entry_id:
            continue
        if entry_id not in best:
            best[entry_id] = record
    return sorted(
        best.values(), key=lambda r: (str(r.get("ts") or ""), str(r.get("entry_id")))
    )


def materialise_ledger(work):
    """Regenerate work/ledger.jsonl from records and return its entries."""
    entries = _ledger_entries(read_records(work))
    text = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries)
    _atomic_write_text(Path(work) / "ledger.jsonl", text)
    return entries


def commit_work(work, message):
    """Commit records/ and manifests/ under work; warn-only, never raises."""
    work = Path(work)
    if not work.exists() or shutil.which("git") is None:
        print("warning: commit_work skipped: no work dir or no git", flush=True)
        return False
    paths = [name for name in ("records", "manifests") if (work / name).exists()]
    if not paths:
        return False
    try:
        added = subprocess.run(
            ["git", "add", *paths],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )
        if added.returncode != 0:
            detail = added.stderr.strip() or "git add failed"
            print(f"warning: commit_work failed: {detail}", flush=True)
            return False
        staged = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=work,
            capture_output=True,
            check=False,
        )
        if staged.returncode == 0:
            return False
        committed = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )
        if committed.returncode != 0:
            detail = committed.stderr.strip() or "git commit failed"
            print(f"warning: commit_work failed: {detail}", flush=True)
            return False
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"warning: commit_work failed: {exc}", flush=True)
        return False
    return True

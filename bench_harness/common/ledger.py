"""Ledger view and resolver lookups over records; records are the truth."""

import json
import os
import socket
from pathlib import Path

from bench_harness.common import records

_FIELDS = (
    "ts",
    "host",
    "job_id",
    "kind",
    "corpus",
    "arm",
    "profile",
    "variant",
    "settings_sha256",
    "extract_identity",
    "exit_code",
    "elapsed_s",
    "entry_id",
)


def ledger_path(work):
    """Return the ledger file path for a work directory."""
    return Path(work) / "ledger.jsonl"


def _now_ts():
    """Return the current UTC timestamp in ISO form."""
    import datetime

    return datetime.datetime.now(datetime.UTC).isoformat()


def _normalise(entry):
    """Return a ledger entry with the legacy fields present."""
    payload = {field: (entry or {}).get(field) for field in _FIELDS}
    if not payload["ts"]:
        payload["ts"] = _now_ts()
    if not payload["host"]:
        payload["host"] = socket.gethostname()
    if not payload["job_id"]:
        payload["job_id"] = os.environ.get("BENCH_JOB_ID")
    return payload


def _read_path(path):
    """Return every raw JSON-lines object stored in one ledger file."""
    path = Path(path)
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict):
            entries.append(payload)
    return entries


def _stored_record(work, digest):
    """Load one appended record by its sha256 filename stem."""
    return json.loads((records.records_dir(work) / f"{digest}.json").read_text())


def append_entry(work, entry):
    """Append a stage_completed record for entry and return the stored record."""
    event = dict(entry or {})
    filled = _normalise(event)
    for field in ("ts", "host", "job_id"):
        if not event.get(field):
            event[field] = filled[field]
    event["action"] = "stage_completed"
    digest = records.append_record(work, event)
    payload = _stored_record(work, digest)
    records.materialise_ledger(work)
    return payload


def read_entries(work):
    """Return the materialised ledger view entries for a work directory."""
    if not records.records_dir(work).exists():
        return []
    return records.materialise_ledger(work)


def _stage_completed(work):
    """Return every successful stage_completed record under work."""
    return [
        record
        for record in records.read_records(work)
        if record.get("action") == "stage_completed" and record.get("exit_code") == 0
    ]


def lookup_entry(work, entry_id):
    """Return the earliest successful stage_completed record for entry_id."""
    for record in _stage_completed(work):
        if record.get("entry_id") == entry_id:
            return record
    return None


def entry_for(
    work,
    corpus=None,
    kind=None,
    arm=None,
    settings_sha256=None,
    extract_identity=None,
    profile=None,
    settings_hash=None,
):
    """Return the earliest successful stage_completed record matching the stamps."""
    if settings_sha256 is None:
        settings_sha256 = settings_hash
    wanted = {
        "corpus": corpus,
        "kind": kind,
        "arm": arm,
        "settings_sha256": settings_sha256,
        "extract_identity": extract_identity,
        "profile": profile,
    }
    for record in _stage_completed(work):
        if all(
            value is None or record.get(field) == value
            for field, value in wanted.items()
        ):
            return record
    return None


def _ingest_ledger_file(work, path):
    """Ingest ledger lines as synthesised stage_completed records."""
    for line in _read_path(path):
        event = dict(line)
        event["action"] = "stage_completed"
        records.append_record(work, event)


def _ingest_records_dir(work, directory):
    """Copy every record file from a records directory by content."""
    for path in sorted(Path(directory).glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            records.append_record(work, payload)


def merge_entries(work, source):
    """Merge a records directory or ledger file into work, then rematerialise."""
    source = Path(source)
    own = ledger_path(work)
    if own.exists():
        _ingest_ledger_file(work, own)
    if source.is_dir():
        nested = source / "records"
        _ingest_records_dir(work, nested if nested.is_dir() else source)
    elif source.exists():
        _ingest_ledger_file(work, source)
    return records.materialise_ledger(work)


def cmd_ledger(args):
    """Dispatch the ledger list and merge subcommands."""
    action = getattr(args, "ledger_action", "list")
    if action == "merge":
        other = getattr(args, "ledger_path", None)
        if not other:
            raise SystemExit("ledger merge requires a path")
        merged = merge_entries(args.work, other)
        print(f"merged ledger entries: {len(merged)}")
        return
    for entry in read_entries(args.work):
        print(json.dumps(entry, sort_keys=True))

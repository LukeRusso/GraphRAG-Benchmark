"""Append-only cross-host ledger of completed Bench stages."""

import json
import os
import socket
from pathlib import Path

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
)
_KEY_FIELDS = (
    "kind",
    "corpus",
    "variant",
    "settings_sha256",
    "extract_identity",
    "profile",
)


def ledger_path(work):
    """Return the ledger file path for a work directory."""
    return Path(work) / "ledger.jsonl"


def _now_ts():
    """Return the current UTC timestamp in ISO form."""
    import datetime

    return datetime.datetime.now(datetime.UTC).isoformat()


def _normalise(entry):
    """Return a ledger entry with every field present."""
    payload = {field: (entry or {}).get(field) for field in _FIELDS}
    if not payload["ts"]:
        payload["ts"] = _now_ts()
    if not payload["host"]:
        payload["host"] = socket.gethostname()
    if not payload["job_id"]:
        payload["job_id"] = os.environ.get("BENCH_JOB_ID")
    return payload


def _key(entry):
    """Return the deduplication key for one ledger entry."""
    return tuple(str(entry.get(field) or "") for field in _KEY_FIELDS)


def _dedupe(entries):
    """Return entries deduplicated by key, keeping the earliest timestamp."""
    best = {}
    for entry in entries:
        payload = _normalise(entry)
        key = _key(payload)
        current = best.get(key)
        if current is None or str(payload["ts"]) < str(current["ts"]):
            best[key] = payload
    return sorted(best.values(), key=lambda item: (str(item["ts"]), _key(item)))


def append_entry(work, entry):
    """Append one normalised entry to the work ledger and return it."""
    payload = _normalise(entry)
    path = ledger_path(work)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    return payload


def read_entries(work):
    """Return every ledger entry stored under a work directory."""
    return _read_path(ledger_path(work))


def _read_path(path):
    """Return every JSON-lines entry stored in one ledger file."""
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
            entries.append(_normalise(payload))
    return entries


def merge_entries(work, other_path):
    """Merge another ledger file into the work ledger, deduplicated."""
    merged = _dedupe([*read_entries(work), *_read_path(other_path)])
    path = ledger_path(work)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in merged)
    )
    return merged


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

"""Shared helpers for Bench harness stages and jobs."""

import json
import os
import tempfile
from pathlib import Path


def load_profile(path, runtime=None):
    """Load a profile YAML file."""
    import yaml

    from bench_harness.common.runtime import load_runtime, substitute

    return substitute(yaml.safe_load(path.read_text()), runtime or load_runtime())


def is_extracted(index_dir):
    """Return True when the Stage-A frozen graph tables are present."""
    return all(
        (index_dir / "output" / f"{name}.parquet").exists()
        for name in ("entities", "relationships", "text_units")
    )


def corpus_names(work):
    """Return corpus names in manifest order."""
    import json

    return [
        c["corpus_name"]
        for c in json.loads((work / "manifests/corpus.json").read_text())
    ]


def questions_file(bench_root, corpus):
    """Return the Bench questions file for a corpus."""
    subset = "medical" if corpus == "Medical" else "novel"
    return bench_root / f"Datasets/Questions/{subset}_questions.json"


def write_json(path, payload):
    """Write a JSON payload atomically, creating parent directories."""
    path = Path(path)
    text = json.dumps(payload, indent=2, default=str)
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
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def sha256_file(path):
    """Return the sha256 hex digest of a file, or None when absent."""
    import hashlib

    path = Path(path)
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _profile_name(profile):
    """Return the profile name from a loaded profile mapping or name."""
    return profile.get("profile") if isinstance(profile, dict) else profile


def _work_relative(work, path):
    """Return path relative to work when it lies inside it."""
    path = Path(path)
    try:
        return str(path.relative_to(Path(work)))
    except ValueError:
        return str(path)


def _job_fields(args):
    """Return (job_id, attempt) carried by args or the environment."""
    import os

    job_id = getattr(args, "job_id", None) or os.environ.get("BENCH_JOB_ID")
    attempt = getattr(args, "attempt", None)
    if attempt is None:
        attempt = getattr(args, "job_attempt", None)
    if attempt is None and os.environ.get("BENCH_JOB_ATTEMPT"):
        try:
            attempt = int(os.environ["BENCH_JOB_ATTEMPT"])
        except ValueError:
            attempt = None
    return job_id, attempt


def emit_stage_completed(work, event, skip_hit=False):
    """Append one stage_completed record, warning instead of failing the stage."""
    from bench_harness.common import ledger

    event = dict(event)
    event["action"] = "stage_completed"
    entry_id = event.get("entry_id")
    if skip_hit and entry_id:
        existing = ledger.lookup_entry(work, entry_id)
        if existing is not None:
            for field in ("ts", "elapsed_s", "job_id", "attempt"):
                if existing.get(field) is not None:
                    event[field] = existing[field]
    try:
        return ledger.append_entry(work, event)
    except (OSError, TypeError, ValueError) as exc:
        print(f"warning: ledger append failed: {exc}", flush=True)
        return None


def stage_event(
    work,
    args,
    kind,
    corpus,
    arm,
    profile,
    variant,
    path,
    entry_id,
    settings_sha256,
    extract_identity,
    manifest_path,
    mode=None,
    exit_code=0,
    elapsed_s=None,
    detail=None,
    output_sha256=None,
    predecessor_entry_ids=None,
):
    """Build a full stage_completed record event for one stage outcome."""
    job_id, attempt = _job_fields(args) if args is not None else (None, None)
    return {
        "job_id": job_id,
        "kind": kind,
        "corpus": corpus,
        "arm": arm,
        "profile": _profile_name(profile),
        "mode": mode,
        "variant": variant,
        "path": _work_relative(work, path) if path else None,
        "entry_id": entry_id,
        "extract_identity": extract_identity,
        "settings_sha256": settings_sha256,
        "attempt": attempt,
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "manifest_path": _work_relative(work, manifest_path) if manifest_path else None,
        "manifest_sha256": sha256_file(manifest_path) if manifest_path else None,
        "detail": detail,
        "output_sha256": output_sha256,
        "predecessor_entry_ids": predecessor_entry_ids,
    }


def resolve_entry(work, entry_id, what="index"):
    """Resolve one ledger entry to its record and directory, failing loudly."""
    from bench_harness.common import ledger
    from bench_harness.graphrag.variants import verify_identity_output

    if not entry_id:
        raise SystemExit(f"missing entry id for {what}")
    record = ledger.lookup_entry(work, entry_id)
    if record is None or not record.get("path"):
        raise SystemExit(f"missing ledger entry {entry_id} for {what}")
    index_dir = Path(work) / record["path"]
    if not index_dir.is_dir():
        raise SystemExit(
            f"ledger entry {entry_id} for {what} points at missing dir {index_dir}"
        )
    verify_identity_output(record, index_dir)
    return record, index_dir


def index_record_for(args, corpus, profile, arm):
    """Return (record, index_dir) for a query/score predecessor, or (None, None)."""
    entry_id = getattr(args, "index_entry_id", None) or getattr(
        args, "input_entry_id", None
    )
    if not entry_id:
        return None, None
    return resolve_entry(args.work, entry_id, what=f"{corpus} index")


def parquet_counts(index_dir):
    """Return row counts for the standard index parquet tables."""
    import pandas as pd

    counts = {}
    for name in (
        "entities",
        "relationships",
        "communities",
        "community_reports",
        "text_units",
    ):
        path = index_dir / "output" / f"{name}.parquet"
        counts[name] = len(pd.read_parquet(path)) if path.exists() else None
    return counts


def is_indexed(index_dir):
    """Return True when the index snapshot is complete."""
    return (index_dir / "output/community_reports.parquet").exists()


def sync_paths(paths, target):
    """Rsync the given paths to a laptop-side mirror directory."""
    import subprocess

    existing = [str(p) for p in paths if p.exists()]
    if not existing or not target:
        return
    subprocess.run(["rsync", "-a", *existing, target], check=False)


def gpu_snapshot():
    """Return the first GPU's utilisation snapshot, or None when unavailable."""
    import subprocess

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            return None
        util_pct, mem_used_mib, temp_c, power_w = [
            float(part) for part in result.stdout.splitlines()[0].split(",")
        ][:4]
    except (
        AttributeError,
        IndexError,
        OSError,
        TypeError,
        ValueError,
        subprocess.TimeoutExpired,
    ):
        return None
    return {
        "util_pct": util_pct,
        "mem_used_mib": mem_used_mib,
        "temp_c": temp_c,
        "power_w": power_w,
    }

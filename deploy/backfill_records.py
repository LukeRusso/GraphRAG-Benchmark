"""Backfill stage_completed records for legacy index dirs without records.

Derivation of identity from saved settings, manifests, provenance, and
legacy ledger lines lives only in this script; creation-side stamps in
variants.py are the other minting site.
"""

import argparse
import datetime
import json
from pathlib import Path

import yaml

from bench_harness.common import ledger, records
from bench_harness.graphrag.support import is_extracted, is_indexed, sha256_file
from bench_harness.graphrag.variants import (
    canonical_hash,
    canonical_hash_full,
    entry_id_for,
    write_provenance,
)

MANIFEST_PREFIXES = {
    "extract_graph": ("extract_graph-", "extract-"),
    "build_communities": ("build_communities-", "arm-"),
    "build_index": ("build_index-", "build-"),
}

LEGACY_KIND_MAP = {
    "extract": "extract_graph",
    "arm": "build_communities",
    "index": "build_index",
    "run": "query",
}


def _load_json(path):
    """Return a JSON dict from path, or None when absent or invalid."""
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _load_settings(path):
    """Return a settings dict from path, or None when absent or invalid."""
    try:
        payload = yaml.safe_load(Path(path).read_text())
    except (OSError, ValueError, yaml.YAMLError):
        return None
    return payload if isinstance(payload, dict) else None


def find_manifest(manifests_dir, corpus, variant, kind=None):
    """Return the first matching stage manifest for a corpus and variant."""
    prefixes = MANIFEST_PREFIXES.get(kind, ())
    if not prefixes:
        for group in MANIFEST_PREFIXES.values():
            prefixes = prefixes + group
    for prefix in prefixes:
        matches = sorted((manifests_dir).glob(f"{prefix}{corpus}-{variant}.json"))
        if matches:
            return matches[0]
    return None


def _hint_name(hint):
    """Return the directory-name segment of an extract hint."""
    parts = [
        part for part in str(hint or "").strip().split("/") if part and part != "."
    ]
    if parts and parts[-1] == "output":
        parts.pop()
    return parts[-1] if parts else ""


def _derive_extract_token(work, corpus, hint):
    """Return the full pattern hash of the sibling extract dir named by hint."""
    name = _hint_name(hint)
    if not name:
        return None
    candidate = Path(work) / "indexes" / corpus / name
    settings = _load_settings(candidate / "settings.yaml")
    if settings is None:
        return None
    return canonical_hash_full(settings)


def _kind_and_arm(variant_dir, saved, provenance, manifest):
    """Return (kind, arm) for a legacy dir from provenance, manifest, then shape."""
    prov_arm = provenance.get("arm") if provenance else None
    man_arm = manifest.get("arm") if manifest else None
    stage = manifest.get("stage") if manifest else None
    if prov_arm or man_arm or stage in ("build_communities", "arm"):
        return "build_communities", prov_arm or man_arm
    if stage == "extract_graph" or variant_dir.name.startswith("extract-"):
        return "extract_graph", None
    if stage == "build_index":
        return "build_index", None
    if isinstance(saved, dict) and "graph_input_storage" in saved:
        arm = variant_dir.name.rsplit("-", 1)[0] if "-" in variant_dir.name else None
        return "build_communities", arm
    return "build_index", None


def _profile_name(variant_dir, kind, provenance, manifest):
    """Return the profile name from provenance or manifest, else None."""
    if provenance and provenance.get("profile"):
        return provenance["profile"]
    if manifest and manifest.get("profile"):
        return manifest["profile"]
    if kind == "extract_graph" and variant_dir.name.startswith("extract-"):
        rest = variant_dir.name[len("extract-") :]
        return rest.rsplit("-", 1)[0] if "-" in rest else rest
    if kind == "build_index" and "-" in variant_dir.name:
        return variant_dir.name.rsplit("-", 1)[0]
    return None


def _mtime_ts(path):
    """Return the UTC ISO timestamp of a file's modification time."""
    return datetime.datetime.fromtimestamp(
        Path(path).stat().st_mtime, datetime.UTC
    ).isoformat()


def _normalise_kind(kind):
    """Return the current kind name for a legacy job kind."""
    return LEGACY_KIND_MAP.get(kind, kind)


def _recompute_settings(work, corpus, kind, saved, provenance, manifest):
    """Return (extract_identity, full settings sha256) as dir synthesis computes."""
    saved = saved if isinstance(saved, dict) else {}
    provenance = provenance if isinstance(provenance, dict) else {}
    manifest = manifest if isinstance(manifest, dict) else {}
    extract_token = None
    if kind == "build_communities":
        hint = (
            provenance.get("extract_variant")
            or manifest.get("extract_variant")
            or _hint_name(
                str((saved.get("graph_input_storage") or {}).get("base_dir", ""))
            )
        )
        extract_hint_text = str(
            (saved.get("graph_input_storage") or {}).get("base_dir", "")
        )
        extract_token = _derive_extract_token(work, corpus, hint) or (
            _derive_extract_token(work, corpus, extract_hint_text)
        )
        if extract_token is None:
            extract_token = _hint_name(hint) or None
    elif kind == "extract_graph":
        extract_token = canonical_hash_full(saved)
    return extract_token, canonical_hash_full(saved, extract_identity=extract_token)


def _job_arm(job, stem, kind, corpus):
    """Return the arm for a job from params, job fields, variant, or job id."""
    params = job.get("params") if isinstance(job.get("params"), dict) else {}
    arm = params.get("arm") or job.get("arm")
    if arm:
        return arm
    if kind != "build_communities":
        return None
    variant = str(job.get("variant") or "")
    if not variant:
        remainder = str(stem or "").removeprefix(f"{kind}-")
        if corpus:
            remainder = remainder.removeprefix(f"{corpus}-")
        variant = remainder
    if "-" in variant:
        return variant.rsplit("-", 1)[0]
    return variant or None


def _job_exit_code(job, state):
    """Return the exit code from job result fields, else a state default."""
    for source in (job.get("result"), job.get("last_error")):
        if isinstance(source, dict):
            for field in ("exit_code", "exit", "code", "returncode"):
                value = source.get(field)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
        elif isinstance(source, int) and not isinstance(source, bool):
            return source
    for field in ("exit_code", "exit"):
        value = job.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0 if state == "done" else 1


def _job_elapsed(job, fallback=None):
    """Return elapsed seconds from a job result dict, else the fallback."""
    result = job.get("result")
    if isinstance(result, dict) and result.get("elapsed_s") is not None:
        return result["elapsed_s"]
    return fallback


def _job_ts(job, path):
    """Return a deterministic finished timestamp for a job file."""
    if isinstance(job.get("finished_at"), str) and job["finished_at"]:
        return job["finished_at"]
    result = job.get("result")
    if isinstance(result, dict):
        for field in ("finished_at", "ts"):
            if isinstance(result.get(field), str) and result[field]:
                return result[field]
    return _mtime_ts(path)


def _candidate_settings_full(work, record):
    """Return the recomputed full settings sha256 for one dir record."""
    corpus = record.get("corpus")
    variant = record.get("variant")
    path_value = record.get("path")
    if not path_value and corpus and variant:
        path_value = f"indexes/{corpus}/{variant}"
    if not path_value:
        return None
    variant_dir = Path(work) / str(path_value)
    saved = _load_settings(variant_dir / "settings.yaml")
    if saved is None:
        return None
    provenance = _load_json(variant_dir / "provenance.json") or {}
    manifest = None
    if record.get("manifest_path"):
        manifest = _load_json(Path(work) / str(record["manifest_path"]))
    if manifest is None and corpus and variant:
        manifest_path = find_manifest(
            Path(work) / "manifests", corpus, variant, record.get("kind")
        )
        manifest = _load_json(manifest_path) if manifest_path else None
    _, settings_full = _recompute_settings(
        work, corpus, record.get("kind"), saved, provenance, manifest or {}
    )
    return settings_full


def _matching_dir_records(work, dir_records, corpus, kind, arm):
    """Return deduped dir records matching stamps and recomputed settings hash."""
    matches = {}
    for record in dir_records:
        entry_id = record.get("entry_id")
        if not entry_id or entry_id in matches:
            continue
        if record.get("corpus") != corpus or record.get("kind") != kind:
            continue
        if arm and (record.get("arm") or None) != arm:
            continue
        settings_sha256 = record.get("settings_sha256")
        if not settings_sha256:
            continue
        if _candidate_settings_full(work, record) != settings_sha256:
            continue
        matches[entry_id] = record
    return list(matches.values())


def _manifest_dirname_candidates(filename, corpus, arm):
    """Return dirname candidates encoded in a stage manifest filename."""
    stem = Path(filename).stem
    candidates = set()
    for prefix in (f"arm-{corpus}-", f"build_communities-{corpus}-"):
        if not stem.startswith(prefix):
            continue
        rest = stem[len(prefix) :]
        if rest:
            candidates.add(rest)
        if arm and rest.startswith(f"{arm}-"):
            candidates.add(rest[len(arm) + 1 :])
    return candidates


def _manifest_candidates(manifest_path, corpus, arm):
    """Return dirname candidates for one manifest, preferring its variant field."""
    payload = _load_json(manifest_path)
    if payload and payload.get("variant"):
        return {str(payload["variant"])}
    return _manifest_dirname_candidates(Path(manifest_path).name, corpus, arm)


def _manifest_linked_dir_records(work, dir_records, corpus, kind, arm, job):
    """Return dir records linked by an arm manifest filename or variant field."""
    if kind != "build_communities" or not corpus:
        return []
    candidates = set()
    params = job.get("params") if isinstance(job.get("params"), dict) else {}
    specific = job.get("manifest_path") or params.get("manifest_path")
    manifest_paths = []
    if specific:
        specific_path = Path(str(specific))
        resolved = (
            specific_path if specific_path.is_absolute() else Path(work) / specific_path
        )
        manifest_paths = [
            resolved
            if resolved.exists()
            else Path(work) / "manifests" / specific_path.name
        ]
    else:
        manifests_dir = Path(work) / "manifests"
        if manifests_dir.is_dir():
            manifest_paths = sorted(manifests_dir.glob(f"arm-{corpus}-*.json"))
    for manifest_path in manifest_paths:
        candidates.update(_manifest_candidates(manifest_path, corpus, arm))
    if not specific:
        for record in dir_records:
            if not record.get("manifest_path"):
                continue
            name = Path(str(record["manifest_path"])).name
            if name.startswith(f"arm-{corpus}-"):
                candidates.update(
                    _manifest_candidates(
                        Path(work) / str(record["manifest_path"]), corpus, arm
                    )
                )
    matches = {}
    for record in dir_records:
        entry_id = record.get("entry_id")
        if not entry_id or entry_id in matches:
            continue
        if record.get("corpus") != corpus or record.get("kind") != kind:
            continue
        if arm and (record.get("arm") or None) != arm:
            continue
        if record.get("variant") not in candidates:
            continue
        matches[entry_id] = record
    return list(matches.values())


def _synthesise_job_finished(work, dir_records, counts, dry_run):
    """Synthesise job_finished records for legacy done or failed jobs."""
    work = Path(work)
    existing_finished = [
        record
        for record in records.read_records(work)
        if record.get("action") == "job_finished" and record.get("entry_id")
    ]
    existing_keys = {
        (record.get("job_id"), record.get("entry_id")) for record in existing_finished
    }
    by_entry = {}
    for record in dir_records:
        if record.get("entry_id"):
            by_entry.setdefault(record["entry_id"], record)
    job_dir = {}
    for record in existing_finished:
        dir_record = by_entry.get(record.get("entry_id"))
        if dir_record is not None and record.get("job_id"):
            job_dir[record["job_id"]] = dir_record
    for state in ("done", "failed"):
        directory = work / "queue" / state
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            stem = path.stem
            job = _load_json(path)
            if job is None:
                message = f"conflict: unreadable job file {path}"
                print(message, flush=True)
                counts["conflicts"].append(message)
                counts["job_finished_skipped"] += 1
                continue
            kind = _normalise_kind(job.get("kind"))
            if kind not in ("extract_graph", "build_communities"):
                continue
            corpus = job.get("corpus")
            if not corpus:
                message = f"conflict: job {stem} has no corpus"
                print(message, flush=True)
                counts["conflicts"].append(message)
                counts["job_finished_skipped"] += 1
                continue
            arm = _job_arm(job, stem, kind, corpus)
            linked = _manifest_linked_dir_records(
                work, dir_records, corpus, kind, arm, job
            )
            matches = (
                linked
                if len(linked) == 1
                else _matching_dir_records(work, dir_records, corpus, kind, arm)
            )
            if len(matches) != 1:
                message = (
                    f"conflict: job {stem} kind {kind} corpus {corpus} arm {arm} "
                    f"matched {len(matches)} dir records by settings hash, skipping"
                )
                print(message, flush=True)
                counts["conflicts"].append(message)
                counts["job_finished_skipped"] += 1
                continue
            dir_record = matches[0]
            job_dir[stem] = dir_record
            entry_id = dir_record["entry_id"]
            if (stem, entry_id) in existing_keys:
                counts["job_finished_existing"] += 1
                continue
            event = {
                "ts": _job_ts(job, path),
                "action": "job_finished",
                "job_id": stem,
                "kind": kind,
                "corpus": corpus,
                "arm": dir_record.get("arm") or arm,
                "profile": dir_record.get("profile") or job.get("profile"),
                "variant": dir_record.get("variant") or job.get("variant"),
                "path": dir_record.get("path"),
                "entry_id": entry_id,
                "extract_identity": dir_record.get("extract_identity"),
                "settings_sha256": dir_record.get("settings_sha256"),
                "attempt": job.get("attempt", job.get("attempts", 0)),
                "exit_code": _job_exit_code(job, state),
                "elapsed_s": _job_elapsed(job, dir_record.get("elapsed_s")),
                "manifest_path": dir_record.get("manifest_path"),
                "manifest_sha256": dir_record.get("manifest_sha256"),
                "detail": {"backfilled": True},
            }
            counts["job_finished_written"] += 1
            if dry_run:
                continue
            records.append_record(work, event)
            existing_keys.add((stem, entry_id))
    directory = work / "queue" / "done"
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        stem = path.stem
        qjob = _load_json(path)
        if qjob is None:
            continue
        if _normalise_kind(qjob.get("kind")) != "query":
            continue
        raw_params = qjob.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}
        mode = params.get("mode") or qjob.get("mode")
        corpus = qjob.get("corpus")
        if not mode or not corpus:
            print(
                f"skipping query backfill for {stem}: ambiguous mode or corpus",
                flush=True,
            )
            counts["job_finished_skipped"] += 1
            continue
        deps = qjob.get("depends_on") or []
        linked = {}
        for dep in deps:
            dir_record = job_dir.get(dep)
            if dir_record is not None and dir_record.get("entry_id"):
                linked[dir_record["entry_id"]] = dir_record
        if len(linked) != 1:
            stamped = params.get("index_entry_id") or params.get("input_entry_id")
            if stamped and stamped in by_entry:
                linked = {stamped: by_entry[stamped]}
        if len(linked) != 1:
            print(
                f"skipping query backfill for {stem}: ambiguous index linkage",
                flush=True,
            )
            counts["job_finished_skipped"] += 1
            continue
        index_record = next(iter(linked.values()))
        index_variant = index_record.get("variant") or qjob.get("variant")
        if not index_variant or not index_record.get("settings_sha256"):
            print(
                f"skipping query backfill for {stem}: ambiguous index record",
                flush=True,
            )
            counts["job_finished_skipped"] += 1
            continue
        arm = params.get("arm") or qjob.get("arm") or index_record.get("arm")
        profile = qjob.get("profile") or index_record.get("profile")
        entry_id = entry_id_for(
            "query",
            corpus,
            arm,
            profile,
            index_record.get("settings_sha256"),
            index_record.get("extract_identity"),
            f"{index_variant}-{mode}",
        )
        if (stem, entry_id) in existing_keys:
            counts["job_finished_existing"] += 1
            continue
        event = {
            "ts": _job_ts(qjob, path),
            "action": "job_finished",
            "job_id": stem,
            "kind": "query",
            "corpus": corpus,
            "arm": arm,
            "profile": profile,
            "mode": mode,
            "variant": index_variant,
            "path": qjob.get("path"),
            "entry_id": entry_id,
            "extract_identity": index_record.get("extract_identity"),
            "settings_sha256": index_record.get("settings_sha256"),
            "attempt": qjob.get("attempt", qjob.get("attempts", 0)),
            "exit_code": _job_exit_code(qjob, "done"),
            "elapsed_s": _job_elapsed(qjob),
            "manifest_path": qjob.get("manifest_path") or params.get("manifest_path"),
            "manifest_sha256": qjob.get("manifest_sha256")
            or params.get("manifest_sha256"),
            "detail": {
                "backfilled": True,
                "index_entry_id": index_record.get("entry_id"),
            },
        }
        counts["job_finished_written"] += 1
        if dry_run:
            continue
        records.append_record(work, event)
        existing_keys.add((stem, entry_id))


def _ingest_existing_ledger(work, conflicts):
    """Ingest existing ledger lines as synthesised stage_completed records."""
    path = ledger.ledger_path(work)
    count = 0
    for line in ledger._read_path(path):
        event = dict(line)
        event["action"] = "stage_completed"
        records.append_record(work, event)
        count += 1
    if count:
        print(f"ingested {count} existing ledger lines as records", flush=True)
    return count


def backfill(work, dry_run=False):
    """Synthesise stage_completed records for every indexes/*/*/settings.yaml.

    Returns a counts dict; conflicts are printed loudly and listed under
    the "conflicts" key.
    """
    work = Path(work)
    counts = {
        "written": 0,
        "existing": 0,
        "orphan": 0,
        "conflicts": [],
        "skipped": 0,
        "ingested_ledger": 0,
        "job_finished_written": 0,
        "job_finished_existing": 0,
        "job_finished_skipped": 0,
    }
    indexes_dir = work / "indexes"
    if not indexes_dir.is_dir():
        return counts
    if not dry_run:
        counts["ingested_ledger"] = _ingest_existing_ledger(work, counts["conflicts"])
    recorded_paths = {
        record.get("path")
        for record in records.read_records(work)
        if record.get("action") == "stage_completed"
    }
    recorded_entries = {
        record.get("entry_id")
        for record in records.read_records(work)
        if record.get("action") == "stage_completed" and record.get("entry_id")
    }
    dir_records = [
        record
        for record in records.read_records(work)
        if record.get("action") == "stage_completed" and record.get("entry_id")
    ]
    for settings_path in sorted(indexes_dir.glob("*/*/settings.yaml")):
        variant_dir = settings_path.parent
        corpus = variant_dir.parent.name
        variant = variant_dir.name
        rel_path = str(variant_dir.relative_to(work))
        saved = _load_settings(settings_path)
        if saved is None:
            counts["skipped"] += 1
            print(f"conflict: unreadable settings {settings_path}", flush=True)
            counts["conflicts"].append(f"unreadable settings {settings_path}")
            continue
        provenance = _load_json(variant_dir / "provenance.json") or {}
        kind, arm = _kind_and_arm(variant_dir, saved, provenance, None)
        manifest_path = find_manifest(work / "manifests", corpus, variant, kind)
        manifest = _load_json(manifest_path) if manifest_path else None
        if manifest:
            kind, arm = _kind_and_arm(variant_dir, saved, provenance, manifest)
            if kind == "build_communities" and not arm and isinstance(saved, dict):
                arm = variant_dir.name.rsplit("-", 1)[0]
        profile = _profile_name(variant_dir, kind, provenance, manifest or {})
        extract_token, settings_full = _recompute_settings(
            work, corpus, kind, saved, provenance, manifest or {}
        )
        settings_8 = canonical_hash(saved, extract_identity=extract_token)
        for source_name, source in (
            ("manifest", manifest or {}),
            ("provenance", provenance),
        ):
            source_sha = source.get("settings_sha256") or source.get("settings_hash")
            if source_sha and source_sha not in (settings_full, settings_8):
                message = (
                    f"conflict: {source_name} settings_sha256 {source_sha} "
                    f"disagrees with recomputed {settings_full} for {rel_path}"
                )
                print(message, flush=True)
                counts["conflicts"].append(message)
        entry_id = entry_id_for(
            kind, corpus, arm, profile, settings_full, extract_token, variant
        )
        if provenance.get("entry_id") and provenance["entry_id"] != entry_id:
            message = (
                f"conflict: provenance entry_id {provenance['entry_id']} "
                f"disagrees with derived {entry_id} for {rel_path}"
            )
            print(message, flush=True)
            counts["conflicts"].append(message)
        if rel_path not in recorded_paths:
            counts["orphan"] += 1
            print(f"orphan dir without records: {rel_path}", flush=True)
        if entry_id in recorded_entries:
            counts["existing"] += 1
            continue
        complete = (
            is_extracted(variant_dir)
            if kind == "extract_graph"
            else is_indexed(variant_dir)
        )
        manifest_rel = str(manifest_path.relative_to(work)) if manifest_path else None
        event = {
            "ts": _mtime_ts(manifest_path or settings_path),
            "action": "stage_completed",
            "kind": kind,
            "corpus": corpus,
            "arm": arm,
            "profile": profile,
            "variant": variant,
            "path": rel_path,
            "entry_id": entry_id,
            "extract_identity": extract_token,
            "settings_sha256": settings_full,
            "exit_code": 0 if complete else 1,
            "elapsed_s": (manifest or {}).get("elapsed_s"),
            "manifest_path": manifest_rel,
            "manifest_sha256": sha256_file(manifest_path) if manifest_path else None,
            "detail": {"backfilled": True},
        }
        counts["written"] += 1
        dir_records.append(event)
        if dry_run:
            continue
        ledger.append_entry(work, event)
        recorded_paths.add(rel_path)
        write_provenance(
            variant_dir,
            profile,
            arm,
            variant,
            settings_full,
            extract_identity=extract_token,
            entry_id=entry_id,
            extract_variant=provenance.get("extract_variant")
            or (manifest or {}).get("extract_variant"),
        )
    _synthesise_job_finished(work, dir_records, counts, dry_run)
    if not dry_run:
        records.materialise_ledger(work)
    return counts


def main(argv=None):
    """Backfill records for legacy dirs and print counts."""
    parser = argparse.ArgumentParser(prog="backfill_records")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    counts = backfill(args.work, dry_run=args.dry_run)
    print(f"written: {counts['written']}")
    print(f"existing: {counts['existing']}")
    print(f"orphan: {counts['orphan']}")
    print(f"skipped: {counts['skipped']}")
    print(f"ingested-ledger: {counts['ingested_ledger']}")
    print(f"job-finished-written: {counts['job_finished_written']}")
    print(f"job-finished-existing: {counts['job_finished_existing']}")
    print(f"job-finished-skipped: {counts['job_finished_skipped']}")
    print(f"conflicts: {len(counts['conflicts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

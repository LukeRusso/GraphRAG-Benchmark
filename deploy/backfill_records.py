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
        extract_token = None
        if kind == "build_communities":
            hint = (
                provenance.get("extract_variant")
                or (manifest or {}).get("extract_variant")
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
        settings_full = canonical_hash_full(saved, extract_identity=extract_token)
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
    print(f"conflicts: {len(counts['conflicts'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

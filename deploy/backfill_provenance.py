#!/usr/bin/env python3
"""Backfill provenance.json for variant directories predating provenance."""

import argparse
import json
from pathlib import Path

import yaml

from bench_harness.common.runtime import load_runtime
from bench_harness.graphrag.variants import (
    canonical_hash,
    resolve_extract_identity,
    write_provenance,
)

PREFIXES = (
    "extract_graph-",
    "extract-",
    "build_communities-",
    "arm-",
    "build_index-",
    "build-",
)


def find_manifest(manifests_dir, corpus, variant):
    """Return the first matching stage manifest for a corpus and variant."""
    for prefix in PREFIXES:
        matches = sorted(manifests_dir.glob(f"{prefix}{corpus}-{variant}.json"))
        if matches:
            return matches[0]
    return None


def backfill(work, dry_run=False, runtime=None):
    """Write missing provenance files and return (written, skipped_no_manifest)."""
    work = Path(work)
    runtime = load_runtime() if runtime is None else runtime
    manifests_dir = work / "manifests"
    indexes_dir = work / "indexes"
    written = 0
    skipped = 0
    if not indexes_dir.is_dir():
        return written, skipped
    for settings_path in sorted(indexes_dir.glob("*/*/settings.yaml")):
        variant_dir = settings_path.parent
        if (variant_dir / "provenance.json").exists():
            continue
        corpus = variant_dir.parent.name
        variant = variant_dir.name
        manifest_path = find_manifest(manifests_dir, corpus, variant)
        if manifest_path is None:
            skipped += 1
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError):
            skipped += 1
            continue
        if not isinstance(manifest, dict):
            skipped += 1
            continue
        saved = yaml.safe_load(settings_path.read_text())
        if not isinstance(saved, dict):
            skipped += 1
            continue
        written += 1
        if dry_run:
            continue
        write_provenance(
            variant_dir,
            manifest.get("profile"),
            manifest.get("arm"),
            variant,
            canonical_hash(
                saved,
                extract_identity=resolve_extract_identity(
                    work, corpus, manifest.get("extract_variant")
                )
                or None,
            ),
            extract_variant=manifest.get("extract_variant"),
        )
    return written, skipped


def main(argv=None):
    """Backfill missing provenance files and print written/skipped counts."""
    parser = argparse.ArgumentParser(prog="backfill_provenance")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    written, skipped = backfill(args.work, dry_run=args.dry_run)
    print(f"written: {written}")
    print(f"skipped-no-manifest: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

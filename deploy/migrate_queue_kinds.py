#!/usr/bin/env python3
"""Migrate queue job kind strings and ids to the renamed kinds."""

import argparse
from pathlib import Path

from bench_harness.common import queue

RENAME = {
    "extract": "extract_graph",
    "arm": "build_communities",
    "index": "build_index",
    "run": "query",
}
STATES = ("pending", "running", "done", "failed", "cancelled")


def rename_first_segment(value):
    """Return value with its first hyphen-separated segment renamed when mapped."""
    if not isinstance(value, str) or "-" not in value:
        return value
    first, rest = value.split("-", 1)
    return f"{RENAME.get(first, first)}-{rest}"


def migrate(work, dry_run=False):
    """Rename legacy kinds in every queue state and return per-mapping counts."""
    work = Path(work)
    counts = {old: 0 for old in RENAME}
    for state in STATES:
        directory = work / "queue" / state
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            job = queue.load_job(path)
            changed = False
            kind = job.get("kind")
            if kind in RENAME:
                counts[kind] += 1
                job = {**job, "kind": RENAME[kind]}
                changed = True
            job_id = job.get("id")
            new_id = rename_first_segment(job_id)
            if isinstance(job_id, str) and new_id != job_id:
                counts[job_id.split("-", 1)[0]] += 1
                job = {**job, "id": new_id}
                changed = True
            depends_on = job.get("depends_on") or []
            new_depends_on = []
            for dep in depends_on:
                renamed = rename_first_segment(dep)
                if renamed != dep:
                    counts[dep.split("-", 1)[0]] += 1
                    changed = True
                new_depends_on.append(renamed)
            if new_depends_on != depends_on:
                job = {**job, "depends_on": new_depends_on}
            if not changed:
                continue
            if dry_run:
                continue
            new_path = directory / f"{job['id']}.json"
            queue.save_job(new_path, job)
            if new_path != path:
                path.unlink()
    return counts


def main(argv=None):
    """Run the queue kind migration and print per-mapping counts."""
    parser = argparse.ArgumentParser(prog="migrate_queue_kinds")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    counts = migrate(args.work, dry_run=args.dry_run)
    for old, new in RENAME.items():
        print(f"{old} -> {new}: {counts[old]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

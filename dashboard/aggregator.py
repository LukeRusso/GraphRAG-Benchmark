"""Build the dashboard SQLite store and JSON exports from per-host Tier-1 trees.

Reads local clones only (no ssh, no network); every table is a derived,
regenerable view over the host trees. Missing or corrupt files are skipped
and counted in the run summary, never fatal to the build.
"""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

try:
    from aggregator_db import COLUMNS, write_exports, write_store
except ImportError:
    from dashboard.aggregator_db import COLUMNS, write_exports, write_store

QUEUE_STATES = ("pending", "running", "done", "failed", "cancelled")
WORK_DIRS = (
    "queue",
    "records",
    "manifests",
    "results",
    "scores",
    "indexes",
    "settings_archive",
)
ARTIFACT_DIRS = ("records", "manifests", "results", "scores", "settings_archive")
SKIP_KEYS = ("records", "jobs", "manifests", "scores", "results", "artifacts")


def _now_ts():
    """Return the current UTC timestamp in ISO form."""
    return datetime.now(UTC).isoformat()


def _pick(mapping, *keys):
    """Return the first present, non-empty value among keys, else None."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def _first_not_none(*values):
    """Return the first value that is not None, else None."""
    for value in values:
        if value is not None:
            return value
    return None


def _text_or_none(value):
    """Return value as text, or None for missing/non-scalar values."""
    if isinstance(value, str):
        return value or None
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _int_or_none(value):
    """Return value as int when convertible, else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                number = float(value)
            except ValueError:
                return None
            return int(number) if math.isfinite(number) else None
    return None


def _num_or_none(value):
    """Return value as a finite number when convertible, else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() else number
    return None


def _dump_json(value):
    """Return value as sorted JSON text, or None when value is None."""
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, default=str)


def _read_json(path):
    """Return (payload, True) for a JSON file, or (None, False) on failure."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), True
    except (OSError, ValueError):
        return None, False


def _host_kind(name):
    """Return the host kind for a host name."""
    lowered = name.lower()
    if "vm" in lowered or "vdstar" in lowered or "vd-star" in lowered:
        return "vm"
    if "desktop" in lowered:
        return "desktop"
    return name


def _arm_hint(name):
    """Return the arm hint implied by the host partition, or None."""
    kind = _host_kind(name)
    if kind == "vm":
        return "vdstar"
    if kind == "desktop":
        return "leiden"
    return None


def _work_root(host_root):
    """Return the work directory under a host tree, tolerating layouts."""
    host_root = Path(host_root)
    candidates = (host_root / "work", host_root / "bench-work" / "work", host_root)
    if any(
        candidate.is_dir() and any((candidate / name).exists() for name in WORK_DIRS)
        for candidate in candidates
    ):
        for candidate in candidates:
            if candidate.is_dir() and any(
                (candidate / name).exists() for name in WORK_DIRS
            ):
                return candidate
    return host_root / "work"


def parse_host_spec(spec, data_root):
    """Return (name, path) for a host spec: a name or a name=path pair."""
    spec = str(spec).strip()
    if "=" in spec:
        name, raw = spec.split("=", 1)
        return name.strip(), Path(raw.strip()).expanduser()
    return spec, Path(data_root).expanduser() / spec


def _new_stats():
    """Return a zeroed skipped-file counter dict."""
    return {key: 0 for key in SKIP_KEYS}


def parse_records(host, work, stats):
    """Return record rows from work/records, sorted by (ts, sha)."""
    directory = Path(work) / "records"
    rows = []
    if not directory.is_dir():
        return rows
    for path in sorted(directory.glob("*.json")):
        payload, ok = _read_json(path)
        if not ok or not isinstance(payload, dict):
            stats["records"] += 1
            continue
        rows.append(
            {
                "host": host,
                "sha": path.stem,
                "ts": _text_or_none(payload.get("ts")),
                "action": _text_or_none(payload.get("action")),
                "job_id": _text_or_none(_pick(payload, "job_id", "id")),
                "corpus": _text_or_none(payload.get("corpus")),
                "kind": _text_or_none(payload.get("kind")),
                "arm": _text_or_none(payload.get("arm")),
                "mode": _text_or_none(payload.get("mode")),
                "attempt": _int_or_none(payload.get("attempt")),
                "exit_code": _int_or_none(_pick(payload, "exit_code", "exit")),
                "elapsed_s": _num_or_none(payload.get("elapsed_s")),
                "entry_id": _text_or_none(payload.get("entry_id")),
                "manifest_path": _text_or_none(payload.get("manifest_path")),
            }
        )
    rows.sort(key=lambda row: (row["ts"] or "", row["sha"]))
    return rows


def _records_by_job(records):
    """Return record rows grouped by job_id, each group sorted by ts."""
    grouped = {}
    for record in records:
        if record["job_id"]:
            grouped.setdefault(record["job_id"], []).append(record)
    return grouped


def _record_ts(records, actions, earliest):
    """Return the first or last record ts among actions, else None."""
    values = [
        record["ts"]
        for record in records
        if record["ts"] and record["action"] in actions
    ]
    if not values:
        return None
    return values[0] if earliest else values[-1]


def _record_value(records, key, actions=None):
    """Return the latest non-None record field, optionally within actions."""
    for record in reversed(records):
        if actions is not None and record["action"] not in actions:
            continue
        if record[key] is not None:
            return record[key]
    return None


def _job_exit_code(payload, result, last_error, records):
    """Return a job exit code from its file, result, or records."""
    return _first_not_none(
        _int_or_none(_pick(payload, "exit_code", "exit")),
        _int_or_none(_pick(result, "exit_code", "exit")),
        _int_or_none(_pick(last_error, "exit_code", "exit")),
        _record_value(records, "exit_code", ("job_finished", "stage_completed")),
        _record_value(records, "exit_code"),
    )


def _job_elapsed(payload, result, last_error, records):
    """Return a job elapsed time from its file, result, or records."""
    return _first_not_none(
        _num_or_none(_pick(payload, "elapsed_s", "elapsed")),
        _num_or_none(_pick(result, "elapsed_s", "elapsed")),
        _num_or_none(_pick(last_error, "elapsed_s", "elapsed")),
        _record_value(records, "elapsed_s", ("job_finished", "stage_completed")),
        _record_value(records, "elapsed_s"),
    )


def _job_row(host, state, job_id, payload, records):
    """Return one job row, filling timestamps and outcomes from records."""
    params = payload.get("params")
    result = payload.get("result")
    last_error = payload.get("last_error")
    attempts = _first_not_none(
        _int_or_none(_pick(payload, "attempts", "attempt")),
        max((r["attempt"] for r in records if r["attempt"] is not None), default=None),
    )
    return {
        "host": host,
        "job_id": job_id,
        "kind": _text_or_none(payload.get("kind")) or "",
        "corpus": _text_or_none(payload.get("corpus")),
        "arm": _text_or_none(
            _first_not_none(_pick(payload, "arm"), _pick(params, "arm"))
        ),
        "mode": _text_or_none(
            _first_not_none(_pick(payload, "mode"), _pick(params, "mode"))
        ),
        "state": state,
        "priority": _int_or_none(payload.get("priority")),
        "attempts": attempts,
        "created_at": _text_or_none(
            _first_not_none(
                _pick(payload, "created_at", "created"),
                _record_ts(records, ("job_enqueued",), earliest=True),
            )
        ),
        "started_at": _text_or_none(
            _first_not_none(
                _pick(payload, "started_at", "started"),
                _record_ts(records, ("job_claimed",), earliest=False),
            )
        ),
        "finished_at": _text_or_none(
            _first_not_none(
                _pick(payload, "finished_at", "finished", "cancelled_at"),
                _record_ts(records, ("job_finished", "job_cancelled"), earliest=False),
            )
        ),
        "exit_code": _job_exit_code(payload, result, last_error, records),
        "elapsed_s": _job_elapsed(payload, result, last_error, records),
        "profile": _text_or_none(payload.get("profile")),
        "params_json": _dump_json(params) if isinstance(params, dict) else None,
    }


def parse_jobs(host, work, records_by_job, stats):
    """Return job rows from work/queue state dirs, sorted by job_id."""
    base = Path(work) / "queue"
    by_id = {}
    for state in QUEUE_STATES:
        directory = base / state
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            payload, ok = _read_json(path)
            if not ok or not isinstance(payload, dict):
                stats["jobs"] += 1
                continue
            job_id = _text_or_none(_pick(payload, "id", "job_id")) or path.stem
            records = records_by_job.get(job_id, [])
            by_id[job_id] = _job_row(host, state, job_id, payload, records)
    from aggregator_jobs import _job_row_from_records

    for job_id in sorted(records_by_job):
        if job_id not in by_id:
            by_id[job_id] = _job_row_from_records(host, job_id, records_by_job[job_id])
    return [by_id[key] for key in sorted(by_id)]


def _manifest_job_map(records):
    """Return manifest path keys mapped to the job_id that referenced them."""
    mapping = {}
    for record in records:
        manifest_path = record["manifest_path"]
        job_id = record["job_id"]
        if not manifest_path or not job_id:
            continue
        path = Path(manifest_path)
        mapping[path.name] = job_id
        mapping[path.as_posix()] = job_id
        parts = path.parts
        if "manifests" in parts:
            start = parts.index("manifests")
            mapping[Path(*parts[start:]).as_posix()] = job_id
    return mapping


def parse_manifests(host, work, records, stats):
    """Return manifest rows from work/manifests, sorted by path."""
    directory = Path(work) / "manifests"
    rows = []
    if not directory.is_dir():
        return rows
    job_map = _manifest_job_map(records)
    paths = sorted(directory.rglob("*.json"), key=lambda p: p.as_posix())
    for path in paths:
        payload, ok = _read_json(path)
        if not ok or not isinstance(payload, dict):
            stats["manifests"] += 1
            continue
        rel = path.relative_to(Path(work)).as_posix()
        job_id = _first_not_none(
            _text_or_none(_pick(payload, "job_id", "jobId")),
            job_map.get(rel),
            job_map.get(path.name),
        )
        rows.append(
            {
                "host": host,
                "job_id": job_id,
                "path": rel,
                "elapsed_s": _num_or_none(_pick(payload, "elapsed_s", "elapsed")),
                "exit": _int_or_none(_pick(payload, "exit", "exit_code")),
                "variant": _text_or_none(payload.get("variant")),
                "extract_variant": _text_or_none(payload.get("extract_variant")),
                "counts_json": _dump_json(payload.get("counts")),
                "served_json": _dump_json(
                    _first_not_none(payload.get("served"), payload.get("prometheus"))
                ),
                "workflows_json": _dump_json(
                    _first_not_none(
                        payload.get("workflows_s"), payload.get("workflows")
                    )
                ),
            }
        )
    rows.sort(key=lambda row: row["path"])
    return rows


def _count_lines(path, stats):
    """Return the count of non-empty lines in a file, or None on error."""
    try:
        count = 0
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    count += 1
        return count
    except OSError:
        stats["results"] += 1
        return None


def parse_results(host, work, stats):
    """Return result rows from work/results mode dirs, sorted deterministically."""
    base = Path(work) / "results"
    rows = []
    if not base.is_dir():
        return rows
    mode_dirs = sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name)
    for mode_dir in mode_dirs:
        counts = {}
        has_json = {}
        for sidecar in sorted(mode_dir.glob("*.sidecar.jsonl")):
            corpus = sidecar.name.removesuffix(".sidecar.jsonl")
            counts[corpus] = _count_lines(sidecar, stats)
            has_json[corpus] = (mode_dir / f"{corpus}.json").exists()
        for path in sorted(mode_dir.glob("*.json")):
            corpus = path.stem
            if corpus in counts:
                continue
            payload, ok = _read_json(path)
            if not ok:
                stats["results"] += 1
                counts[corpus] = None
            elif isinstance(payload, list):
                counts[corpus] = len(payload)
            else:
                counts[corpus] = None
            has_json[corpus] = True
        for corpus in sorted(counts):
            rows.append(
                {
                    "host": host,
                    "corpus": corpus,
                    "mode": mode_dir.name,
                    "arm_hint": _arm_hint(host),
                    "n_answers": counts[corpus],
                    "has_results_json": 1 if has_json.get(corpus) else 0,
                }
            )
    rows.sort(key=lambda row: (row["host"], row["corpus"], row["mode"]))
    return rows


def _score_values(section):
    """Yield (question_type, metric, value) triples from a score section."""
    if not isinstance(section, dict):
        return
    for question_type in sorted(section):
        values = section[question_type]
        if isinstance(values, dict) and isinstance(values.get("average_scores"), dict):
            values = values["average_scores"]
        if not isinstance(values, dict):
            continue
        for metric in sorted(values):
            yield question_type, metric, values[metric]


def _provenance(summary, summary_path):
    """Return the provenance dict from a summary or its sibling file."""
    provenance = summary.get("provenance") if isinstance(summary, dict) else None
    if isinstance(provenance, dict):
        return provenance
    payload, ok = _read_json(Path(summary_path).parent / "provenance.json")
    return payload if ok and isinstance(payload, dict) else {}


def parse_scores(host, work, stats):
    """Return (score rows, provenance rows) from scores summaries."""
    base = Path(work) / "scores"
    scores = {}
    provenance_rows = {}
    if not base.is_dir():
        return [], []
    paths = sorted(base.rglob("summary.json"), key=lambda p: p.as_posix())
    for path in paths:
        rel_parts = path.relative_to(base).parts
        if len(rel_parts) != 4:
            stats["scores"] += 1
            continue
        judge, mode, corpus = rel_parts[0], rel_parts[1], rel_parts[2]
        payload, ok = _read_json(path)
        if not ok or not isinstance(payload, dict):
            stats["scores"] += 1
            continue
        provenance = _provenance(payload, path)
        prov_key = (host, corpus, mode, judge)
        provenance_rows[prov_key] = {
            "host": host,
            "corpus": corpus,
            "mode": mode,
            "judge": judge,
            "fork_sha": _text_or_none(_pick(provenance, "bench_fork_sha", "fork_sha")),
            "judge_model": _text_or_none(provenance.get("judge_model")),
            "judge_mode": _text_or_none(provenance.get("judge_mode")),
            "results_sha256": _text_or_none(
                _pick(provenance, "results_sha256", "results_sha")
            ),
        }
        for section_name in ("generation", "retrieval"):
            for question_type, metric, value in _score_values(
                payload.get(section_name)
            ):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if isinstance(value, float) and not math.isfinite(value):
                    continue
                key = (host, corpus, mode, judge, question_type, metric)
                scores[key] = {
                    "host": host,
                    "corpus": corpus,
                    "mode": mode,
                    "judge": judge,
                    "question_type": question_type,
                    "metric": metric,
                    "value": float(value),
                }
    score_rows = [scores[key] for key in sorted(scores)]
    prov_rows = [provenance_rows[key] for key in sorted(provenance_rows)]
    return score_rows, prov_rows


def _file_size(path, stats):
    """Return a file size in bytes, or None on error."""
    try:
        return Path(path).stat().st_size
    except OSError:
        stats["artifacts"] += 1
        return None


def parse_artifacts(host, work, stats):
    """Return artifact rows: per-file rows plus per-index aggregates."""
    work = Path(work)
    rows = []
    for category in ARTIFACT_DIRS:
        directory = work / category
        if not directory.is_dir():
            continue
        files = sorted(
            (p for p in directory.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(work).as_posix(),
        )
        for path in files:
            size = _file_size(path, stats)
            if size is None:
                continue
            rows.append(
                {
                    "host": host,
                    "path": path.relative_to(work).as_posix(),
                    "kind": category,
                    "size_bytes": size,
                    "detail_json": None,
                }
            )
    rows.extend(_index_artifacts(host, work, stats))
    rows.sort(key=lambda row: (row["host"], row["path"]))
    return rows


def _index_artifacts(host, work, stats):
    """Return one aggregate artifact row per indexes/<corpus>/<variant> dir."""
    base = Path(work) / "indexes"
    rows = []
    if not base.is_dir():
        return rows
    corpus_dirs = sorted(
        (p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name
    )
    for corpus_dir in corpus_dirs:
        variant_dirs = sorted(
            (p for p in corpus_dir.iterdir() if p.is_dir()), key=lambda p: p.name
        )
        for index_dir in variant_dirs:
            total = 0
            cache_bytes = 0
            cache_files = 0
            parquet_bytes = 0
            files = sorted(
                (p for p in index_dir.rglob("*") if p.is_file()),
                key=lambda p: p.as_posix(),
            )
            for path in files:
                size = _file_size(path, stats)
                if size is None:
                    continue
                total += size
                rel_parts = path.relative_to(index_dir).parts
                if rel_parts and rel_parts[0] == "cache":
                    cache_bytes += size
                    cache_files += 1
                if path.suffix == ".parquet":
                    parquet_bytes += size
            detail = {
                "cache_bytes": cache_bytes,
                "cache_files": cache_files,
                "parquet_bytes": parquet_bytes,
            }
            rows.append(
                {
                    "host": host,
                    "path": index_dir.relative_to(work).as_posix(),
                    "kind": "index",
                    "size_bytes": total,
                    "detail_json": _dump_json(detail),
                }
            )
    return rows


def parse_host(host, host_root, stats):
    """Return all table rows for one host tree, grouped by table name."""
    work = _work_root(host_root)
    records = parse_records(host, work, stats)
    records_by_job = _records_by_job(records)
    scores, provenance = parse_scores(host, work, stats)
    return {
        "jobs": parse_jobs(host, work, records_by_job, stats),
        "records": records,
        "manifests": parse_manifests(host, work, records, stats),
        "results": parse_results(host, work, stats),
        "scores": scores,
        "scores_provenance": provenance,
        "artifacts": parse_artifacts(host, work, stats),
    }


def build_host_rows(host_specs, grouped):
    """Return host rows with queue snapshots derived from parsed jobs."""
    rows = []
    for name, _root in host_specs:
        counts = {state: 0 for state in QUEUE_STATES}
        running = []
        for job in grouped["jobs"]:
            if job["host"] != name:
                continue
            if job["state"] in counts:
                counts[job["state"]] += 1
            if job["state"] == "running":
                running.append(job["job_id"])
        snapshot = {
            "counts": counts,
            "running": sorted(running),
            "source": "derived",
        }
        rows.append(
            {
                "name": name,
                "kind": _host_kind(name),
                "queue_snapshot_json": _dump_json(snapshot),
                "queue_fetched_at": None,
            }
        )
    rows.sort(key=lambda row: row["name"] or "")
    return rows


def build(*, host_specs, store_path, export_dir):
    """Build the store and exports for host_specs and return a run summary."""
    generated_at = _now_ts()
    stats = _new_stats()
    grouped = {table: [] for table in COLUMNS if table != "hosts"}
    for name, root in host_specs:
        if not Path(root).exists():
            stats["hosts_missing"] = stats.get("hosts_missing", 0) + 1
        per_host = parse_host(name, root, stats)
        for table, rows in per_host.items():
            grouped[table].extend(rows)
    data = {"hosts": build_host_rows(host_specs, grouped), **grouped}
    write_store(store_path, data)
    write_exports(export_dir, data, generated_at)
    summary = {
        "generated_at": generated_at,
        "store": str(Path(store_path)),
        "exports": str(Path(export_dir)),
        "hosts": [name for name, _root in host_specs],
        "rows": {table: len(data[table]) for table in COLUMNS},
        "skipped": {key: stats.get(key, 0) for key in SKIP_KEYS},
        "hosts_missing": stats.get("hosts_missing", 0),
    }
    return summary


def print_summary(summary):
    """Print a run summary: outputs, row counts, and skipped-file counts."""
    counts = " ".join(f"{table}={count}" for table, count in summary["rows"].items())
    skipped = " ".join(f"{key}={count}" for key, count in summary["skipped"].items())
    print(f"generated_at: {summary['generated_at']}")
    print(f"store: {summary['store']}")
    print(f"exports: {summary['exports']}")
    print(f"hosts: {', '.join(summary['hosts']) or '(none)'}")
    print(f"rows: {counts}")
    print(f"skipped: {skipped} hosts_missing={summary['hosts_missing']}")


def _parse_host_specs(values, data_root):
    """Return (name, path) host specs from --hosts values."""
    flat = []
    for value in values or ["desktop,vm"]:
        flat.extend(part.strip() for part in str(value).split(",") if part.strip())
    return [parse_host_spec(spec, data_root) for spec in flat]


def main(argv=None):
    """Parse arguments, build the store and exports, and print a summary."""
    parser = argparse.ArgumentParser(
        description="Build dashboard store and JSON exports from Tier-1 host trees."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path.home() / "bench-data",
        help="Root holding per-host trees (default: ~/bench-data).",
    )
    parser.add_argument(
        "--hosts",
        action="append",
        default=None,
        help="Comma-separated host names or name=path pairs; repeatable. "
        "Default: desktop,vm under --data-root.",
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=None,
        help="SQLite store path (default: <data-root>/store.db).",
    )
    parser.add_argument(
        "--exports-dir",
        "--export-dir",
        dest="exports_dir",
        type=Path,
        default=None,
        help="JSON export directory (default: dashboard/public).",
    )
    args = parser.parse_args(argv)
    data_root = args.data_root.expanduser()
    store_path = args.store.expanduser() if args.store else data_root / "store.db"
    export_dir = (
        args.exports_dir.expanduser()
        if args.exports_dir
        else Path(__file__).resolve().parent / "frontend" / "public" / "data"
    )
    host_specs = _parse_host_specs(args.hosts, data_root)
    summary = build(host_specs=host_specs, store_path=store_path, export_dir=export_dir)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

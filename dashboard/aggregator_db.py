"""SQLite schema and store/export writers for the dashboard aggregator."""

import json
import sqlite3
from pathlib import Path

COLUMNS = {
    "hosts": ("name", "kind", "queue_snapshot_json", "queue_fetched_at"),
    "jobs": (
        "host",
        "job_id",
        "kind",
        "corpus",
        "arm",
        "mode",
        "state",
        "priority",
        "attempts",
        "created_at",
        "started_at",
        "finished_at",
        "exit_code",
        "elapsed_s",
        "profile",
        "params_json",
    ),
    "records": (
        "host",
        "sha",
        "ts",
        "action",
        "job_id",
        "corpus",
        "kind",
        "arm",
        "mode",
        "attempt",
        "exit_code",
        "elapsed_s",
        "entry_id",
        "manifest_path",
    ),
    "manifests": (
        "host",
        "job_id",
        "path",
        "elapsed_s",
        "exit",
        "variant",
        "extract_variant",
        "counts_json",
        "served_json",
        "workflows_json",
    ),
    "results": (
        "host",
        "corpus",
        "mode",
        "arm_hint",
        "n_answers",
        "has_results_json",
    ),
    "scores": (
        "host",
        "corpus",
        "mode",
        "judge",
        "question_type",
        "metric",
        "value",
    ),
    "scores_provenance": (
        "host",
        "corpus",
        "mode",
        "judge",
        "fork_sha",
        "judge_model",
        "judge_mode",
        "results_sha256",
    ),
    "artifacts": ("host", "path", "kind", "size_bytes", "detail_json"),
}

SCHEMA = {
    "hosts": (
        "CREATE TABLE hosts (name TEXT PRIMARY KEY, kind TEXT, "
        "queue_snapshot_json TEXT, queue_fetched_at TEXT)"
    ),
    "jobs": (
        "CREATE TABLE jobs (host TEXT, job_id TEXT, kind TEXT, corpus TEXT, "
        "arm TEXT, mode TEXT, state TEXT, priority INTEGER, attempts INTEGER, "
        "created_at TEXT, started_at TEXT, finished_at TEXT, "
        "exit_code INTEGER, elapsed_s REAL, profile TEXT, params_json TEXT, "
        "PRIMARY KEY (host, job_id))"
    ),
    "records": (
        "CREATE TABLE records (host TEXT, sha TEXT, ts TEXT, action TEXT, "
        "job_id TEXT, corpus TEXT, kind TEXT, arm TEXT, mode TEXT, "
        "attempt INTEGER, exit_code INTEGER, elapsed_s REAL, entry_id TEXT, "
        "manifest_path TEXT, PRIMARY KEY (host, sha))"
    ),
    "manifests": (
        "CREATE TABLE manifests (host TEXT, job_id TEXT, path TEXT, "
        "elapsed_s REAL, exit INTEGER, variant TEXT, extract_variant TEXT, "
        "counts_json TEXT, served_json TEXT, workflows_json TEXT, "
        "PRIMARY KEY (host, path))"
    ),
    "results": (
        "CREATE TABLE results (host TEXT, corpus TEXT, mode TEXT, "
        "arm_hint TEXT, n_answers INTEGER, has_results_json INTEGER, "
        "PRIMARY KEY (host, corpus, mode))"
    ),
    "scores": (
        "CREATE TABLE scores (host TEXT, corpus TEXT, mode TEXT, judge TEXT, "
        "question_type TEXT, metric TEXT, value REAL, PRIMARY KEY "
        "(host, corpus, mode, judge, question_type, metric))"
    ),
    "scores_provenance": (
        "CREATE TABLE scores_provenance (host TEXT, corpus TEXT, mode TEXT, "
        "judge TEXT, fork_sha TEXT, judge_model TEXT, judge_mode TEXT, "
        "results_sha256 TEXT, PRIMARY KEY (host, corpus, mode, judge))"
    ),
    "artifacts": (
        "CREATE TABLE artifacts (host TEXT, path TEXT, kind TEXT, "
        "size_bytes INTEGER, detail_json TEXT, PRIMARY KEY (host, path))"
    ),
}

EXPORT_TABLES = ("hosts", "jobs", "scores", "results", "artifacts")


def write_store(db_path, data):
    """Rebuild the SQLite store at db_path from grouped table rows."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    try:
        for table in COLUMNS:
            connection.execute(f"DROP TABLE IF EXISTS {table}")
            connection.execute(SCHEMA[table])
        for table, columns in COLUMNS.items():
            placeholders = ", ".join("?" for _ in columns)
            sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
            connection.executemany(
                sql, [[row[column] for column in columns] for row in data[table]]
            )
        connection.commit()
    finally:
        connection.close()


def _export_rows(table, data, generated_at):
    """Return JSON export rows for one table."""
    if table == "hosts":
        return [{**row, "generated_at": generated_at} for row in data["hosts"]]
    if table == "results":
        return [
            {**row, "has_results_json": bool(row["has_results_json"])}
            for row in data["results"]
        ]
    return list(data[table])


def write_exports(export_dir, data, generated_at):
    """Write the five JSON bundle exports into export_dir."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    for table in EXPORT_TABLES:
        rows = _export_rows(table, data, generated_at)
        text = json.dumps(rows, indent=2, default=str) + "\n"
        (export_dir / f"{table}.json").write_text(text, encoding="utf-8")

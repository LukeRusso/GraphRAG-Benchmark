"""Tests for the dashboard aggregator store and JSON exports."""

import importlib.util
import json
import shutil
import sqlite3
import sys
from pathlib import Path

TABLES = (
    "hosts",
    "jobs",
    "records",
    "manifests",
    "results",
    "scores",
    "scores_provenance",
    "artifacts",
)


def _load_aggregator():
    """Load dashboard/aggregator.py as a module with its sibling importable."""
    root = Path(__file__).resolve().parents[2]
    dashboard = root / "dashboard"
    for entry in (str(dashboard), str(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    spec = importlib.util.spec_from_file_location(
        "bench_dashboard_aggregator", dashboard / "aggregator.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path, payload):
    """Write payload as JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_text(path, text):
    """Write text, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _populate_host(
    work, host, corpus, arm, fork_sha, sidecar_lines, with_json, corrupt
):
    """Build one mini work tree with records, jobs, manifests, results, scores."""
    done_job = f"query-{corpus}-local"
    pending_job = f"score-{corpus}-local"
    ts0 = "2026-01-01T00:00:00+00:00"
    records = [
        (
            "1" * 64,
            {
                "ts": ts0,
                "host": host,
                "action": "job_enqueued",
                "job_id": done_job,
                "kind": "query",
                "corpus": corpus,
                "arm": arm,
                "mode": "local",
                "attempt": 0,
            },
        ),
        (
            "2" * 64,
            {
                "ts": "2026-01-01T01:00:00+00:00",
                "host": host,
                "action": "job_claimed",
                "job_id": done_job,
                "kind": "query",
                "corpus": corpus,
                "arm": arm,
                "mode": "local",
                "attempt": 1,
            },
        ),
        (
            "3" * 64,
            {
                "ts": "2026-01-01T02:00:00+00:00",
                "host": host,
                "action": "job_finished",
                "job_id": done_job,
                "kind": "query",
                "corpus": corpus,
                "arm": arm,
                "mode": "local",
                "attempt": 1,
                "exit_code": 0,
                "elapsed_s": 42,
                "manifest_path": f"manifests/usage-{corpus}-local.json",
            },
        ),
        (
            "4" * 64,
            {
                "ts": "2026-01-01T00:30:00+00:00",
                "host": host,
                "action": "job_enqueued",
                "job_id": pending_job,
                "kind": "score",
                "corpus": corpus,
                "arm": arm,
                "mode": "local",
                "attempt": 0,
            },
        ),
    ]
    for sha, payload in records:
        _write_json(work / "records" / f"{sha}.json", payload)
    if corrupt:
        _write_text(work / "records" / "corrupt.json", "{not json")
        _write_text(work / "manifests" / "bad.json", "{also not json")

    _write_json(
        work / "queue" / "done" / f"{done_job}.json",
        {
            "id": done_job,
            "kind": "query",
            "corpus": corpus,
            "profile": "qwen34b",
            "priority": 200,
            "attempts": 1,
            "created": ts0,
            "started_at": "2026-01-01T01:00:00+00:00",
            "params": {"mode": "local", "arm": arm, "variant": f"{arm}-abc"},
        },
    )
    _write_json(
        work / "queue" / "pending" / f"{pending_job}.json",
        {
            "id": pending_job,
            "kind": "score",
            "corpus": corpus,
            "profile": "qwen34b",
            "priority": 300,
            "attempts": 0,
            "params": {"mode": "local", "arm": arm},
        },
    )
    _write_json(
        work / "manifests" / f"usage-{corpus}-local.json",
        {
            "corpus": corpus,
            "mode": "local",
            "variant": f"{arm}-abc",
            "extract_variant": "extract-xyz",
            "exit": 0,
            "elapsed_s": 42,
            "counts": {"entities": 10, "relationships": 9},
            "prometheus": {"prompt_tokens": 100, "generation_tokens": 50},
            "workflows_s": {"load_graph": 1.5},
        },
    )
    sidecar = work / "results" / "local" / f"{corpus}.sidecar.jsonl"
    _write_text(sidecar, "".join(f'{{"id": "q{i}"}}\n' for i in range(sidecar_lines)))
    if with_json:
        _write_json(
            work / "results" / "local" / f"{corpus}.json",
            [{"id": f"q{i}"} for i in range(sidecar_lines)],
        )
    _write_json(
        work / "scores" / "vllm-qwen34b" / "local" / corpus / "summary.json",
        {
            "generation": {
                "Creative Generation": {
                    "faithfulness": 0.5,
                    "faithfulness_full": 0.75,
                    "faithfulness_corrob": 0.25,
                    "answer_correctness": 0.8,
                },
                "Fact Retrieval": {"rouge_score": 0.6},
            },
            "retrieval": {
                "Fact Retrieval": {
                    "average_scores": {
                        "context_relevancy": 0.4,
                        "context_relevancy_top3": 0.6,
                        "context_relevancy_max": 0.9,
                        "evidence_recall_full": 0.7,
                        "evidence_recall_corrob": 0.3,
                    }
                },
                "Creative Generation": {"evidence_recall": 0.55},
            },
            "provenance": {
                "bench_fork_sha": fork_sha,
                "judge_model": "judge-model-1",
                "judge_mode": "API",
                "results_sha256": "deadbeef",
            },
        },
    )
    _write_text(work / "settings_archive" / f"{corpus}-{host}.yaml", "profile: x\n")
    variant = work / "indexes" / corpus / f"{arm}-abc"
    _write_text(variant / "output" / "entities.parquet", "x" * 100)
    _write_text(variant / "cache" / "op" / "entry", "y" * 30)
    _write_text(variant / "settings.yaml", "z" * 10)


def _build(data_root):
    """Populate desktop (nested work/) and vm (bare work) trees under data_root."""
    _populate_host(
        data_root / "desktop" / "work",
        "desktop",
        "Novel-1",
        "leiden",
        "desktopsha",
        sidecar_lines=3,
        with_json=True,
        corrupt=True,
    )
    vm_work = data_root / "vm"
    _populate_host(
        vm_work,
        "vm",
        "Novel-2",
        "vdstar",
        "vmsha12",
        sidecar_lines=2,
        with_json=False,
        corrupt=False,
    )
    _write_json(
        vm_work / "results" / "global" / "Novel-2.json",
        [{"id": f"g{i}"} for i in range(4)],
    )


def _run_aggregator(aggregator, data_root, store, exports, hosts="desktop,vm"):
    """Run aggregator main against the fixture trees."""
    return aggregator.main(
        [
            "--data-root",
            str(data_root),
            "--hosts",
            hosts,
            "--store",
            str(store),
            "--exports-dir",
            str(exports),
        ]
    )


def _counts(db_path):
    """Return per-table row counts from the store."""
    connection = sqlite3.connect(db_path)
    try:
        return {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in TABLES
        }
    finally:
        connection.close()


def _query(db_path, sql, params=()):
    """Return all rows for a query from the store."""
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in connection.execute(sql, params)]
    finally:
        connection.close()


def test_aggregator_builds_store_and_exports(tmp_path, capsys):
    """Aggregator builds exact rows, tolerates corrupt files, exports bundles."""
    aggregator = _load_aggregator()
    data_root = tmp_path / "bench-data"
    _build(data_root)
    store = tmp_path / "store.db"
    exports = tmp_path / "public"

    assert _run_aggregator(aggregator, data_root, store, exports) == 0
    out = capsys.readouterr().out
    assert "skipped: records=1 jobs=0 manifests=1" in out
    assert "hosts_missing=0" in out

    assert _counts(store) == {
        "hosts": 2,
        "jobs": 4,
        "records": 8,
        "manifests": 2,
        "results": 3,
        "scores": 22,
        "scores_provenance": 2,
        "artifacts": 22,
    }

    connection = sqlite3.connect(store)
    try:
        columns = {
            table: [row[1] for row in connection.execute(f"PRAGMA table_info({table})")]
            for table in TABLES
        }
    finally:
        connection.close()
    assert columns["jobs"] == [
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
    ]
    assert columns["scores_provenance"] == [
        "host",
        "corpus",
        "mode",
        "judge",
        "fork_sha",
        "judge_model",
        "judge_mode",
        "results_sha256",
    ]

    hosts = _query(store, "SELECT * FROM hosts ORDER BY name")
    assert [(h["name"], h["kind"], h["queue_fetched_at"]) for h in hosts] == [
        ("desktop", "desktop", None),
        ("vm", "vm", None),
    ]
    snapshot = json.loads(hosts[0]["queue_snapshot_json"])
    assert snapshot["counts"]["done"] == 1
    assert snapshot["counts"]["pending"] == 1
    assert snapshot["source"] == "derived"

    done_job = _query(store, "SELECT * FROM jobs WHERE job_id = 'query-Novel-1-local'")[
        0
    ]
    assert done_job["finished_at"] == "2026-01-01T02:00:00+00:00"
    assert done_job["exit_code"] == 0
    assert done_job["elapsed_s"] == 42
    assert done_job["arm"] == "leiden"
    assert json.loads(done_job["params_json"])["variant"] == "leiden-abc"
    pending_job = _query(
        store, "SELECT * FROM jobs WHERE job_id = 'score-Novel-1-local'"
    )[0]
    assert pending_job["created_at"] == "2026-01-01T00:30:00+00:00"
    assert pending_job["state"] == "pending"

    manifest = _query(store, "SELECT * FROM manifests WHERE host = 'desktop'")[0]
    assert manifest["job_id"] == "query-Novel-1-local"
    assert manifest["extract_variant"] == "extract-xyz"
    assert json.loads(manifest["counts_json"]) == {
        "entities": 10,
        "relationships": 9,
    }
    assert json.loads(manifest["served_json"])["prompt_tokens"] == 100
    assert json.loads(manifest["workflows_json"]) == {"load_graph": 1.5}

    results = _query(store, "SELECT * FROM results ORDER BY host, corpus, mode")
    assert [
        (r["host"], r["mode"], r["arm_hint"], r["n_answers"], r["has_results_json"])
        for r in results
    ] == [
        ("desktop", "local", "leiden", 3, 1),
        ("vm", "global", "vdstar", 4, 1),
        ("vm", "local", "vdstar", 2, 0),
    ]

    metrics = {
        row["metric"]
        for row in _query(
            store, "SELECT DISTINCT metric FROM scores WHERE host = 'desktop'"
        )
    }
    assert {
        "faithfulness",
        "faithfulness_full",
        "faithfulness_corrob",
        "evidence_recall_full",
        "evidence_recall_corrob",
        "context_relevancy_top3",
        "context_relevancy_max",
    } <= metrics
    headline = _query(
        store,
        "SELECT value FROM scores WHERE host = 'desktop' "
        "AND metric = 'faithfulness_full'",
    )[0]
    assert headline["value"] == 0.75

    provenance = _query(store, "SELECT * FROM scores_provenance WHERE host = 'vm'")[0]
    assert provenance["fork_sha"] == "vmsha12"
    assert provenance["judge_model"] == "judge-model-1"
    assert provenance["judge_mode"] == "API"
    assert provenance["results_sha256"] == "deadbeef"

    index_row = _query(
        store, "SELECT * FROM artifacts WHERE kind = 'index' AND host = 'desktop'"
    )[0]
    assert index_row["path"] == "indexes/Novel-1/leiden-abc"
    assert index_row["size_bytes"] == 140
    assert json.loads(index_row["detail_json"]) == {
        "cache_bytes": 30,
        "cache_files": 1,
        "parquet_bytes": 100,
    }

    bundles = {}
    for name in ("hosts", "jobs", "scores", "results", "artifacts"):
        parsed = json.loads((exports / f"{name}.json").read_text(encoding="utf-8"))
        assert isinstance(parsed, list), name
        bundles[name] = parsed
    assert set(bundles["hosts"][0]) == {
        "name",
        "kind",
        "queue_snapshot_json",
        "queue_fetched_at",
        "generated_at",
    }
    assert bundles["hosts"][0]["generated_at"]
    assert bundles["results"][0]["has_results_json"] is True
    assert isinstance(bundles["jobs"][0]["params_json"], str)
    assert len(bundles["scores"]) == 22
    assert len(bundles["artifacts"]) == 22


def test_aggregator_rebuild_is_idempotent(tmp_path):
    """A second run over the same trees yields identical row counts."""
    aggregator = _load_aggregator()
    data_root = tmp_path / "bench-data"
    _build(data_root)
    store = tmp_path / "store.db"
    exports = tmp_path / "public"

    assert _run_aggregator(aggregator, data_root, store, exports) == 0
    first = _counts(store)
    assert _run_aggregator(aggregator, data_root, store, exports) == 0
    assert _counts(store) == first


def test_aggregator_tolerates_missing_host(tmp_path, capsys):
    """A missing host tree still yields a host row and does not crash."""
    aggregator = _load_aggregator()
    data_root = tmp_path / "bench-data"
    _build(data_root)
    store = tmp_path / "store.db"
    exports = tmp_path / "public"

    assert _run_aggregator(aggregator, data_root, store, exports, hosts="ghost") == 0
    assert "hosts_missing=1" in capsys.readouterr().out
    counts = _counts(store)
    assert counts["hosts"] == 1
    assert counts["jobs"] == 0
    host = _query(store, "SELECT * FROM hosts")[0]
    assert host["name"] == "ghost"
    assert json.loads(host["queue_snapshot_json"])["counts"]["pending"] == 0


def test_jobs_derived_from_records_without_queue_dirs(tmp_path):
    """Without queue dirs (Tier-1 clones), jobs are synthesized from records."""
    aggregator = _load_aggregator()
    data_root = tmp_path / "bench-data"
    _build(data_root)
    for queue in (
        data_root / "desktop" / "work" / "queue",
        data_root / "vm" / "queue",
    ):
        if queue.is_dir():
            shutil.rmtree(queue)
    store = tmp_path / "store.db"
    exports = tmp_path / "public"

    assert _run_aggregator(aggregator, data_root, store, exports) == 0
    assert _counts(store)["jobs"] == 4
    done_job = _query(
        store,
        "SELECT * FROM jobs WHERE host = 'desktop' AND job_id = 'query-Novel-1-local'",
    )[0]
    assert done_job["state"] == "done"
    assert done_job["exit_code"] == 0
    assert done_job["elapsed_s"] == 42
    assert done_job["kind"] == "query"
    assert done_job["arm"] == "leiden"
    assert done_job["created_at"] == "2026-01-01T00:00:00+00:00"
    pending_job = _query(
        store,
        "SELECT * FROM jobs WHERE host = 'desktop' AND job_id = 'score-Novel-1-local'",
    )[0]
    assert pending_job["state"] == "pending"
    assert pending_job["kind"] == "score"

"""Tests for legacy predecessor resolution in worker and backfill."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from bench_harness.common import ledger, records
from bench_harness.common import queue as job_queue
from bench_harness.graphrag import enqueue, variants, worker
from bench_harness.graphrag.profile_settings import post_extract_settings


def good_profile(name="testprof"):
    """Return a minimal valid profile mapping."""
    return {
        "profile": name,
        "roles": {
            "extraction": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "m1",
                "temperature": 0.0,
            },
            "reader": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "m1",
                "temperature": 0.7,
            },
            "embedding": {
                "provider": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "emb",
            },
        },
        "indexing": {
            "chunk_size": 1000,
            "chunk_overlap": 100,
            "max_cluster_size": 10,
            "community_report_max_length": 2000,
            "community_report_max_input_length": 8000,
            "summarize_descriptions_max_length": 500,
            "cluster_algorithm": "Leiden",
        },
    }


def seed_dir_record(work, **overrides):
    """Append one stage_completed dir record with job_id null by default."""
    event = {
        "ts": "2026-01-01T00:00:00+00:00",
        "action": "stage_completed",
        "kind": "extract_graph",
        "corpus": "Novel-X",
        "arm": None,
        "profile": "testprof",
        "variant": "extract-x",
        "path": "indexes/Novel-X/extract-x",
        "entry_id": "entry-extract-old",
        "settings_sha256": "c" * 64,
        "extract_identity": "t" * 64,
        "exit_code": 0,
        "job_id": None,
    }
    event.update(overrides)
    return ledger.append_entry(work, event)


def finish_job(work, job):
    """Enqueue, claim, and finish one job as done."""
    job_queue.enqueue(work, job)
    claimed = job_queue.claim(work, job["id"], actor="host-a:1")
    return job_queue.finish(work, claimed, "done", {"exit": 0, "elapsed_s": 1})


def test_worker_fallback_resolves_latest_and_claim_stamps(tmp_path, capsys):
    """Legacy dir record with null job_id resolves via ledger fallback at claim."""
    seed_dir_record(tmp_path)
    seed_dir_record(
        tmp_path,
        ts="2026-01-02T00:00:00+00:00",
        entry_id="entry-extract-new",
        variant="extract-y",
        path="indexes/Novel-X/extract-y",
    )
    finish_job(
        tmp_path,
        {
            "id": "dep-extract",
            "kind": "extract_graph",
            "corpus": "Novel-X",
            "profile": "testprof",
            "depends_on": [],
            "attempts": 0,
            "max_attempts": 3,
            "params": {},
        },
    )
    arm_job = {
        "id": "arm-1",
        "kind": "build_communities",
        "corpus": "Novel-X",
        "profile": "testprof",
        "depends_on": ["dep-extract"],
        "params": {"arm": "leiden", "extract_entry_id": None},
    }
    job_queue.enqueue(tmp_path, arm_job)
    resolved = worker.resolve_predecessor_params(tmp_path, arm_job)
    assert resolved == {
        "extract_entry_id": "entry-extract-new",
        "input_entry_id": "entry-extract-new",
    }
    out = capsys.readouterr().out
    assert "fallback:" in out
    assert "ledger.entry_for" in out
    assert "entry-extract-new" in out
    claimed = job_queue.claim(
        tmp_path, "arm-1", actor="host-a:1", resolved_params=resolved
    )
    assert claimed["params"]["extract_entry_id"] == "entry-extract-new"
    assert claimed["params"]["input_entry_id"] == "entry-extract-new"


def test_worker_fallback_missing_everywhere_aborts_loudly(tmp_path):
    """With no dep record and no ledger entry, resolution aborts as before."""
    arm_job = {
        "id": "arm-1",
        "kind": "build_communities",
        "corpus": "Novel-X",
        "profile": "testprof",
        "depends_on": ["dep-extract"],
        "params": {"arm": "leiden"},
    }
    with pytest.raises(SystemExit, match="missing extract completion record"):
        worker.resolve_predecessor_params(tmp_path, arm_job)
    query_job = {
        "id": "query-1",
        "kind": "query",
        "corpus": "Novel-X",
        "profile": "testprof",
        "depends_on": ["dep-index"],
        "params": {"mode": "global"},
    }
    with pytest.raises(SystemExit, match="missing index completion record"):
        worker.resolve_predecessor_params(tmp_path, query_job)


def test_worker_fallback_resolves_profile_name_mismatch_and_claim_stamps(
    tmp_path, capsys
):
    """Entry stamped qwen34b resolves for a qwen34b32 query job at claim."""
    seed_dir_record(
        tmp_path,
        kind="build_communities",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-index-1",
        variant="leiden-x",
        path="indexes/Novel-X/leiden-x",
    )
    query_job = {
        "id": "query-1",
        "kind": "query",
        "corpus": "Novel-X",
        "profile": "qwen34b32",
        "depends_on": ["dep-arm"],
        "params": {"arm": "leiden", "mode": "local", "index_entry_id": None},
    }
    job_queue.enqueue(tmp_path, query_job)
    resolved = worker.resolve_predecessor_params(tmp_path, query_job)
    assert resolved == {
        "index_entry_id": "entry-index-1",
        "input_entry_id": "entry-index-1",
    }
    out = capsys.readouterr().out
    assert "fallback:" in out
    assert "entry-index-1" in out
    claimed = job_queue.claim(
        tmp_path, "query-1", actor="host-a:1", resolved_params=resolved
    )
    assert claimed["params"]["index_entry_id"] == "entry-index-1"
    assert claimed["params"]["input_entry_id"] == "entry-index-1"


def test_worker_fallback_resolves_deps_empty_query_and_claim_stamps(tmp_path, capsys):
    """Deps-empty cross-host query with null ids resolves via ledger at claim."""
    seed_dir_record(
        tmp_path,
        kind="build_communities",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-index-1",
        variant="leiden-x",
        path="indexes/Novel-X/leiden-x",
    )
    query_job = {
        "id": "query-1",
        "kind": "query",
        "corpus": "Novel-X",
        "profile": "qwen34b32",
        "depends_on": [],
        "params": {
            "arm": "leiden",
            "mode": "local",
            "index_entry_id": None,
            "input_entry_id": None,
        },
    }
    job_queue.enqueue(tmp_path, query_job)
    resolved = worker.resolve_predecessor_params(tmp_path, query_job)
    assert resolved == {
        "index_entry_id": "entry-index-1",
        "input_entry_id": "entry-index-1",
    }
    out = capsys.readouterr().out
    assert "fallback:" in out
    assert "ledger.entry_for" in out
    assert "entry-index-1" in out
    claimed = job_queue.claim(
        tmp_path, "query-1", actor="host-a:1", resolved_params=resolved
    )
    assert claimed["params"]["index_entry_id"] == "entry-index-1"
    assert claimed["params"]["input_entry_id"] == "entry-index-1"


def test_worker_fallback_resolves_deps_empty_build_communities_and_score(tmp_path):
    """Deps-empty arm and score jobs with null ids resolve via ledger fallback."""
    seed_dir_record(
        tmp_path,
        profile="qwen34b",
        entry_id="entry-extract-1",
    )
    arm_job = {
        "id": "arm-1",
        "kind": "build_communities",
        "corpus": "Novel-X",
        "profile": "qwen34b32",
        "depends_on": [],
        "params": {"arm": "leiden", "extract_entry_id": None, "input_entry_id": None},
    }
    assert worker.resolve_predecessor_params(tmp_path, arm_job) == {
        "extract_entry_id": "entry-extract-1",
        "input_entry_id": "entry-extract-1",
    }
    seed_dir_record(
        tmp_path,
        kind="query",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-query-1",
        variant="leiden-x-local",
        path="results/local/Novel-X.json",
        mode="local",
        detail={"index_entry_id": "entry-index-1"},
    )
    score_job = {
        "id": "score-1",
        "kind": "score",
        "corpus": "Novel-X",
        "profile": "qwen34b32",
        "depends_on": [],
        "params": {
            "arm": "leiden",
            "mode": "local",
            "query_entry_id": None,
            "index_entry_id": None,
            "input_entry_id": None,
        },
    }
    assert worker.resolve_predecessor_params(tmp_path, score_job) == {
        "index_entry_id": "entry-index-1",
        "input_entry_id": "entry-index-1",
        "query_entry_id": "entry-query-1",
    }


def test_worker_fallback_deps_empty_missing_everywhere_returns_empty(tmp_path):
    """Deps-empty jobs with no ledger entry return empty without aborting."""
    jobs = [
        {
            "id": "arm-1",
            "kind": "build_communities",
            "corpus": "Novel-X",
            "profile": "qwen34b32",
            "depends_on": [],
            "params": {"arm": "leiden", "extract_entry_id": None},
        },
        {
            "id": "query-1",
            "kind": "query",
            "corpus": "Novel-X",
            "profile": "qwen34b32",
            "depends_on": [],
            "params": {
                "arm": "leiden",
                "index_entry_id": None,
                "input_entry_id": None,
            },
        },
        {
            "id": "score-1",
            "kind": "score",
            "corpus": "Novel-X",
            "profile": "qwen34b32",
            "depends_on": [],
            "params": {"arm": "leiden", "query_entry_id": None, "index_entry_id": None},
        },
    ]
    for job in jobs:
        assert worker.resolve_predecessor_params(tmp_path, job) == {}
    with pytest.raises(SystemExit, match="missing query completion record"):
        worker.resolve_predecessor_params(
            tmp_path,
            {**jobs[2], "id": "score-2", "depends_on": ["dep-query"]},
        )


def test_worker_fallback_latest_successful_wins_deterministically(tmp_path):
    """Among profile-free matches, max ts then max entry_id wins."""
    seed_dir_record(
        tmp_path,
        ts="2026-01-01T00:00:00+00:00",
        kind="build_communities",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-index-zzz",
        variant="leiden-z",
        path="indexes/Novel-X/leiden-z",
    )
    seed_dir_record(
        tmp_path,
        ts="2026-01-02T00:00:00+00:00",
        kind="build_communities",
        arm="leiden",
        profile="othername",
        entry_id="entry-index-aaa",
        variant="leiden-a",
        path="indexes/Novel-X/leiden-a",
    )
    seed_dir_record(
        tmp_path,
        ts="2026-01-02T00:00:00+00:00",
        kind="build_communities",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-index-bbb",
        variant="leiden-b",
        path="indexes/Novel-X/leiden-b",
    )
    seed_dir_record(
        tmp_path,
        ts="2026-01-03T00:00:00+00:00",
        kind="build_communities",
        arm="louvain",
        profile="qwen34b",
        entry_id="entry-index-wrong-arm",
        variant="louvain-x",
        path="indexes/Novel-X/louvain-x",
    )
    seed_dir_record(
        tmp_path,
        ts="2026-01-04T00:00:00+00:00",
        kind="build_communities",
        corpus="Novel-Y",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-index-wrong-corpus",
        variant="leiden-x",
        path="indexes/Novel-Y/leiden-x",
    )
    query_job = {
        "id": "query-1",
        "kind": "query",
        "corpus": "Novel-X",
        "profile": "qwen34b32",
        "depends_on": ["dep-arm"],
        "params": {"arm": "leiden", "mode": "local"},
    }
    expected = {
        "index_entry_id": "entry-index-bbb",
        "input_entry_id": "entry-index-bbb",
    }
    assert worker.resolve_predecessor_params(tmp_path, query_job) == expected
    assert worker.resolve_predecessor_params(tmp_path, query_job) == expected


def test_enqueue_stamp_job_params_ignores_profile_name(tmp_path):
    """Enqueue stamps qwen34b-stamped predecessors onto qwen34b32 jobs."""
    seed_dir_record(
        tmp_path,
        kind="build_communities",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-index-1",
        variant="leiden-x",
        path="indexes/Novel-X/leiden-x",
    )
    seed_dir_record(
        tmp_path,
        kind="query",
        arm="leiden",
        profile="qwen34b",
        entry_id="entry-query-1",
        variant="leiden-x-local",
        path="results/local/Novel-X.json",
        mode="local",
        detail={"index_entry_id": "entry-index-1"},
    )
    jobs = [
        {
            "id": "query-1",
            "kind": "query",
            "corpus": "Novel-X",
            "profile": "qwen34b32",
            "params": {"arm": "leiden", "mode": "local"},
        },
        {
            "id": "score-1",
            "kind": "score",
            "corpus": "Novel-X",
            "profile": "qwen34b32",
            "params": {"arm": "leiden", "mode": "local"},
        },
    ]
    enqueue.stamp_job_params(tmp_path, jobs)
    assert jobs[0]["params"]["index_entry_id"] == "entry-index-1"
    assert jobs[0]["params"]["input_entry_id"] == "entry-index-1"
    assert jobs[1]["params"]["query_entry_id"] == "entry-query-1"
    assert jobs[1]["params"]["index_entry_id"] == "entry-index-1"
    assert jobs[1]["params"]["input_entry_id"] == "entry-index-1"


def load_backfill_module():
    """Load deploy/backfill_records.py as a module."""
    path = Path(__file__).resolve().parents[2] / "deploy" / "backfill_records.py"
    spec = importlib.util.spec_from_file_location("backfill_records", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_arm_fixture(tmp_path, with_query=False):
    """Build one legacy arm dir, manifest, and done arm job under tmp_path."""
    corpus = "Novel-X"
    variant = "leiden-deadbeef"
    profile = good_profile()
    arm_dir = tmp_path / "indexes" / corpus / variant
    arm_dir.mkdir(parents=True)
    arm_settings = post_extract_settings(
        profile,
        variants.arm_config_for(profile, "leiden"),
        f"/elsewhere/indexes/{corpus}/extract-x/output",
        f"/elsewhere/indexes/{corpus}/{variant}/metrics",
    )
    (arm_dir / "settings.yaml").write_text(
        yaml.safe_dump(arm_settings, sort_keys=False)
    )
    (arm_dir / "output").mkdir()
    (arm_dir / "output" / "community_reports.parquet").write_bytes(b"")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / f"build_communities-{corpus}-{variant}.json").write_text(
        json.dumps(
            {
                "stage": "build_communities",
                "profile": "testprof",
                "arm": "leiden",
                "extract_variant": "extract-x",
                "exit": 0,
            }
        )
    )
    arm_stem = f"build_communities-{corpus}-{variant}"
    finish_job(
        tmp_path,
        {
            "id": arm_stem,
            "kind": "build_communities",
            "corpus": corpus,
            "profile": "testprof",
            "variant": variant,
            "depends_on": [],
            "attempts": 0,
            "max_attempts": 3,
            "params": {"arm": "leiden"},
        },
    )
    if with_query:
        finish_job(
            tmp_path,
            {
                "id": f"query-{corpus}-leiden-local-{variant}",
                "kind": "query",
                "corpus": corpus,
                "profile": "testprof",
                "variant": variant,
                "depends_on": [arm_stem],
                "attempts": 0,
                "max_attempts": 3,
                "params": {"arm": "leiden", "mode": "local"},
            },
        )
    return corpus, variant, arm_stem, arm_settings


def dir_record_for(tmp_path, corpus, variant):
    """Return the synthesised stage_completed record for one variant dir."""
    found = [
        record
        for record in records.read_records(tmp_path)
        if record.get("action") == "stage_completed"
        and record.get("path") == f"indexes/{corpus}/{variant}"
    ]
    assert len(found) == 1
    return found[0]


def test_backfill_synthesises_done_arm_job_finished_idempotently(tmp_path):
    """Done arm job gains a job_finished record keyed by file stem and entry."""
    module = load_backfill_module()
    corpus, variant, arm_stem, _settings = make_arm_fixture(tmp_path)
    counts = module.backfill(tmp_path)
    assert counts["job_finished_written"] == 1
    dir_record = dir_record_for(tmp_path, corpus, variant)
    finished = [
        record
        for record in records.records_for_job(tmp_path, arm_stem)
        if record.get("action") == "job_finished" and record.get("entry_id")
    ]
    assert len(finished) == 1
    assert finished[0]["entry_id"] == dir_record["entry_id"]
    assert finished[0]["exit_code"] == 0
    assert finished[0]["detail"] == {"backfilled": True}
    assert finished[0]["manifest_path"] == dir_record["manifest_path"]
    assert finished[0]["manifest_sha256"] == dir_record["manifest_sha256"]
    before = sorted(path.name for path in records.records_dir(tmp_path).glob("*.json"))
    again = module.backfill(tmp_path)
    assert again["job_finished_written"] == 0
    assert again["job_finished_existing"] >= 1
    after = sorted(path.name for path in records.records_dir(tmp_path).glob("*.json"))
    assert after == before


def test_backfill_synthesises_done_query_job_from_arm_linkage(tmp_path):
    """Done query job gains a minted entry with index linkage in detail."""
    module = load_backfill_module()
    corpus, variant, _arm_stem, arm_settings = make_arm_fixture(
        tmp_path, with_query=True
    )
    query_stem = f"query-{corpus}-leiden-local-{variant}"
    counts = module.backfill(tmp_path)
    assert counts["job_finished_written"] == 2
    dir_record = dir_record_for(tmp_path, corpus, variant)
    settings_full = variants.canonical_hash_full(
        arm_settings, extract_identity="extract-x"
    )
    assert dir_record["settings_sha256"] == settings_full
    expected_query_entry = variants.entry_id_for(
        "query",
        corpus,
        "leiden",
        "testprof",
        settings_full,
        "extract-x",
        f"{variant}-local",
    )
    finished = [
        record
        for record in records.records_for_job(tmp_path, query_stem)
        if record.get("action") == "job_finished" and record.get("entry_id")
    ]
    assert len(finished) == 1
    assert finished[0]["entry_id"] == expected_query_entry
    assert finished[0]["detail"]["backfilled"] is True
    assert finished[0]["detail"]["index_entry_id"] == dir_record["entry_id"]
    before = sorted(path.name for path in records.records_dir(tmp_path).glob("*.json"))
    again = module.backfill(tmp_path)
    assert again["job_finished_written"] == 0
    after = sorted(path.name for path in records.records_dir(tmp_path).glob("*.json"))
    assert after == before

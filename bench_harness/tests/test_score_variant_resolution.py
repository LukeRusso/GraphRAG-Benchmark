"""Tests for score variant resolution from query records and results paths."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import ledger
from bench_harness.common import queue as job_queue
from bench_harness.common.runtime import RuntimeConfig
from bench_harness.graphrag import enqueue, variants
from bench_harness.graphrag.profile_settings import extract_graph_settings
from bench_harness.graphrag.support import load_profile

BENCH_ROOT = Path(__file__).resolve().parents[2]
INDEX_VARIANT = "vdstar-13ebe048"
DOWNSTREAM_VARIANT = "vdstar-8c61f323"
PINNED_DETAIL_VARIANT = "vdstar-11111111"
PINNED_TOP_LEVEL_VARIANT = "vdstar-22222222"


def good_profile(name="judgeprof"):
    """Return a minimal valid judge profile mapping."""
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


def seed_record(work, **overrides):
    """Append one stage_completed record with overridable fields."""
    event = {
        "kind": "query",
        "corpus": "Novel-X",
        "arm": "vdstar",
        "mode": "local",
        "profile": "qwen34b32",
        "variant": INDEX_VARIANT,
        "settings_sha256": "c" * 64,
        "extract_identity": "t" * 64,
        "entry_id": "entry-query-1",
        "path": "results/local/Novel-X.json",
        "exit_code": 0,
        "detail": {"index_entry_id": "entry-index-1"},
    }
    event.update(overrides)
    return ledger.append_entry(work, event)


def write_results_file(work, relative_path):
    """Write one results file under the work dir and return its path."""
    path = work / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[]")
    return path


def score_enqueue_args(tmp_path):
    """Return single-score enqueue arguments backed by a judge profile file."""
    profile_path = tmp_path / "judge-profile.yaml"
    profile_path.write_text(yaml.safe_dump(good_profile(), sort_keys=False))
    runtime = RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work="/home/luke/bench-work",
        work="/home/luke/bench-work/work",
        bench_root=str(BENCH_ROOT),
        python="/bench-work/python",
        bench_python="/bench-work/bench-python",
    )
    return SimpleNamespace(
        work=tmp_path,
        enqueue_kind="score",
        only="Novel-X",
        profile=profile_path,
        runtime=runtime,
        arm="vdstar",
        mode="local",
        priority=None,
        concurrency=2,
        judge_label="vllm-awq7b",
        judge_mode="API",
        judge_model="judge-model",
        base_url="http://127.0.0.1:8000/v1",
        timeout=300,
        max_concurrent=2,
    )


def pending_score_job(work):
    """Return the single pending score job enqueued under work."""
    jobs = [
        job for job in job_queue.list_jobs(work)["pending"] if job["kind"] == "score"
    ]
    assert len(jobs) == 1
    return jobs[0]


def pending_score_job_or_none(work):
    """Return the single pending score job under work, or None when absent."""
    enqueued = [
        job for job in job_queue.list_jobs(work)["pending"] if job["kind"] == "score"
    ]
    return enqueued[0] if enqueued else None


def recomputed_judge_variant():
    """Return the downstream variant recomputed from the judge profile."""
    profile = good_profile()
    extract_token = variants.extract_identity_for_settings(
        extract_graph_settings(profile, "metrics")
    )
    return variants.downstream_variant(profile, "vdstar", extract_token)


def test_detail_query_variant_wins_over_record_top_level(tmp_path):
    """A detail query_variant beats the record top-level variant and its file."""
    seed_record(
        tmp_path,
        detail={
            "index_entry_id": "entry-index-1",
            "query_variant": DOWNSTREAM_VARIANT,
        },
    )
    write_results_file(tmp_path, f"results/vdstar/{INDEX_VARIANT}/local/Novel-X.json")
    query_job = enqueue.make_job(
        "query",
        "Novel-X",
        "judgeprof",
        DOWNSTREAM_VARIANT,
        params={"mode": "local", "arm": "vdstar"},
    )
    assert job_queue.enqueue(tmp_path, query_job) == "created"
    enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == DOWNSTREAM_VARIANT
    assert score_job["variant"] != INDEX_VARIANT
    assert score_job["depends_on"] == [query_job["id"]]


def test_legacy_top_level_rejected_and_single_results_dir_discovered(tmp_path):
    """A legacy top-level variant without its results dir falls to discovery."""
    seed_record(tmp_path)
    write_results_file(
        tmp_path, f"results/vdstar/{DOWNSTREAM_VARIANT}/local/Novel-X.json"
    )
    enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == DOWNSTREAM_VARIANT
    assert score_job["variant"] != INDEX_VARIANT


def test_multiple_discovered_results_dirs_raise_system_exit(tmp_path):
    """Multiple scoped results candidates fail loudly listing every path."""
    seed_record(tmp_path)
    first = write_results_file(
        tmp_path, "results/vdstar/vdstar-aaaaaaaa/local/Novel-X.json"
    )
    second = write_results_file(
        tmp_path, "results/vdstar/vdstar-bbbbbbbb/local/Novel-X.json"
    )
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    message = str(raised.value.code)
    assert str(first) in message
    assert str(second) in message


def test_legacy_results_path_resolves_via_downstream_profile(tmp_path):
    """A legacy-only results path mints from qwen34b32 and the index token."""
    seed_record(
        tmp_path,
        kind="build_communities",
        mode=None,
        variant=INDEX_VARIANT,
        entry_id="entry-index-1",
        path="indexes/Novel-X/vdstar-13ebe048",
        extract_identity="legacy-extract-token",
        detail={},
    )
    seed_record(tmp_path)
    write_results_file(tmp_path, "results/local/Novel-X.json")
    args = score_enqueue_args(tmp_path)
    downstream_profile = load_profile(
        BENCH_ROOT / "bench_harness/graphrag/profiles/qwen34b32.yaml",
        args.runtime,
    )
    expected_variant = variants.query_variant_for(
        downstream_profile,
        "vdstar",
        INDEX_VARIANT,
        variants.questions_sha256_for(BENCH_ROOT, "Novel-X"),
    )
    enqueue.cmd_enqueue(args)
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == expected_variant
    assert score_job["variant"] != variants.downstream_variant(
        downstream_profile, "vdstar", "legacy-extract-token"
    )
    assert score_job["variant"] != recomputed_judge_variant()


def test_no_record_and_no_results_falls_back_to_recompute(tmp_path):
    """Without a query record or results files the judge variant is recomputed."""
    enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == recomputed_judge_variant()
    assert score_job["variant"] != INDEX_VARIANT
    assert score_job["depends_on"] == []


def test_preset_detail_query_variant_wins_over_later_latest_record(tmp_path):
    """A pinned query entry detail token beats a later latest query record."""
    seed_record(
        tmp_path,
        entry_id="entry-query-pinned",
        detail={
            "index_entry_id": "entry-index-pinned",
            "query_variant": PINNED_DETAIL_VARIANT,
        },
    )
    seed_record(
        tmp_path,
        entry_id="entry-query-latest",
        variant=INDEX_VARIANT,
        detail={
            "index_entry_id": "entry-index-latest",
            "query_variant": DOWNSTREAM_VARIANT,
        },
    )
    query_job = enqueue.make_job(
        "query",
        "Novel-X",
        "judgeprof",
        PINNED_DETAIL_VARIANT,
        params={"mode": "local", "arm": "vdstar"},
    )
    assert job_queue.enqueue(tmp_path, query_job) == "created"
    args = score_enqueue_args(tmp_path)
    args.query_entry_id = "entry-query-pinned"
    enqueue.cmd_enqueue(args)
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == PINNED_DETAIL_VARIANT
    assert score_job["variant"] != DOWNSTREAM_VARIANT
    assert score_job["params"]["query_entry_id"] == "entry-query-pinned"
    assert score_job["params"]["index_entry_id"] == "entry-index-pinned"
    assert score_job["depends_on"] == [query_job["id"]]


def test_preset_missing_query_entry_raises_system_exit(tmp_path):
    """A preset query entry with no ledger record fails loud naming the id."""
    args = score_enqueue_args(tmp_path)
    args.query_entry_id = "entry-query-missing"
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(args)
    assert "entry-query-missing" in str(raised.value.code)


def test_preset_non_query_kind_raises_system_exit(tmp_path):
    """A preset entry for a non-query record fails loud naming id and kind."""
    seed_record(
        tmp_path,
        kind="build_communities",
        mode=None,
        variant=INDEX_VARIANT,
        entry_id="entry-build-pinned",
        path="indexes/Novel-X/vdstar-13ebe048",
        detail={},
    )
    args = score_enqueue_args(tmp_path)
    args.query_entry_id = "entry-build-pinned"
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(args)
    message = str(raised.value.code)
    assert "entry-build-pinned" in message
    assert "build_communities" in message


def test_preset_top_level_variant_used_when_scoped_results_exist(tmp_path):
    """Without a detail token the pinned top-level variant needs its results dir."""
    seed_record(
        tmp_path,
        entry_id="entry-query-pinned",
        variant=PINNED_TOP_LEVEL_VARIANT,
        detail={"index_entry_id": "entry-index-pinned"},
    )
    seed_record(
        tmp_path,
        entry_id="entry-query-latest",
        variant=INDEX_VARIANT,
        detail={
            "index_entry_id": "entry-index-latest",
            "query_variant": DOWNSTREAM_VARIANT,
        },
    )
    write_results_file(
        tmp_path, f"results/vdstar/{PINNED_TOP_LEVEL_VARIANT}/local/Novel-X.json"
    )
    args = score_enqueue_args(tmp_path)
    args.query_entry_id = "entry-query-pinned"
    enqueue.cmd_enqueue(args)
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == PINNED_TOP_LEVEL_VARIANT
    assert score_job["variant"] != DOWNSTREAM_VARIANT
    assert score_job["params"]["query_entry_id"] == "entry-query-pinned"
    assert score_job["params"]["index_entry_id"] == "entry-index-pinned"


def test_preset_without_usable_variant_raises_system_exit(tmp_path):
    """A pinned record with no usable token never falls back to the latest record."""
    seed_record(
        tmp_path,
        entry_id="entry-query-pinned",
        variant=PINNED_TOP_LEVEL_VARIANT,
        detail={"index_entry_id": "entry-index-pinned"},
    )
    seed_record(
        tmp_path,
        entry_id="entry-query-latest",
        variant=INDEX_VARIANT,
        detail={
            "index_entry_id": "entry-index-latest",
            "query_variant": DOWNSTREAM_VARIANT,
        },
    )
    args = score_enqueue_args(tmp_path)
    args.query_entry_id = "entry-query-pinned"
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(args)
    message = str(raised.value.code)
    assert "entry-query-pinned" in message
    assert pending_score_job_or_none(tmp_path) is None

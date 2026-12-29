"""Tests for query variants derived from the index token and questions sha."""

import copy
import hashlib
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import ledger
from bench_harness.common import queue as job_queue
from bench_harness.common.runtime import RuntimeConfig
from bench_harness.graphrag import enqueue, variants
from bench_harness.graphrag.profile_settings import extract_graph_settings
from bench_harness.graphrag.support import load_profile

INDEX_VARIANT = "vdstar-13ebe048"
QUESTIONS_SHA256 = "a" * 64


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


def write_questions_file(bench_root, subset, content):
    """Write one questions file under a bench root and return its path."""
    path = bench_root / f"Datasets/Questions/{subset}_questions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def enqueue_environment(tmp_path):
    """Return (profile_path, runtime, bench_root, novel_questions_path)."""
    bench_root = tmp_path / "bench-root"
    novel_questions = write_questions_file(
        bench_root, "novel", b'[{"id": 1, "source": "Novel-X"}]'
    )
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(yaml.safe_dump(good_profile(), sort_keys=False))
    runtime = RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work="/home/luke/bench-work",
        work="/home/luke/bench-work/work",
        bench_root=str(bench_root),
        python="/bench-work/python",
        bench_python="/bench-work/bench-python",
    )
    return profile_path, runtime, bench_root, novel_questions


def single_query_args(tmp_path, profile_path, runtime, bench_root, index_entry_id=None):
    """Return single-query enqueue arguments for Novel-X vdstar local."""
    return SimpleNamespace(
        work=tmp_path,
        bench_root=bench_root,
        index_entry_id=index_entry_id,
        enqueue_kind="query",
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


def seed_build_record(work, entry_id="entry-index-1", variant=INDEX_VARIANT):
    """Append one completed build_communities record for Novel-X vdstar."""
    return ledger.append_entry(
        work,
        {
            "kind": "build_communities",
            "corpus": "Novel-X",
            "arm": "vdstar",
            "profile": "testprof",
            "variant": variant,
            "settings_sha256": "c" * 64,
            "extract_identity": "t" * 64,
            "entry_id": entry_id,
            "path": f"indexes/Novel-X/{variant}",
            "exit_code": 0,
            "detail": {},
        },
    )


def pending_query_job(work):
    """Return the single pending query job enqueued under work."""
    jobs = [
        job for job in job_queue.list_jobs(work)["pending"] if job["kind"] == "query"
    ]
    assert len(jobs) == 1
    return jobs[0]


def test_query_variant_for_golden_vector():
    """The composed identity token mints the same token as downstream_variant."""
    profile = good_profile()
    expected = variants.downstream_variant(
        profile, "vdstar", f"{INDEX_VARIANT}|{QUESTIONS_SHA256}"
    )
    assert (
        variants.query_variant_for(profile, "vdstar", INDEX_VARIANT, QUESTIONS_SHA256)
        == expected
    )


def test_query_variant_for_distinctness_matrix():
    """Index token, reader temperature, and questions sha each change the token."""
    profile = good_profile()
    base = variants.query_variant_for(
        profile, "vdstar", INDEX_VARIANT, QUESTIONS_SHA256
    )
    assert (
        variants.query_variant_for(profile, "vdstar", INDEX_VARIANT, QUESTIONS_SHA256)
        == base
    )
    assert (
        variants.query_variant_for(
            profile, "vdstar", "vdstar-99999999", QUESTIONS_SHA256
        )
        != base
    )
    assert (
        variants.query_variant_for(profile, "vdstar", INDEX_VARIANT, "b" * 64) != base
    )
    changed = copy.deepcopy(profile)
    changed["roles"]["reader"]["temperature"] = 0.9
    assert (
        variants.query_variant_for(changed, "vdstar", INDEX_VARIANT, QUESTIONS_SHA256)
        != base
    )


def test_questions_sha256_for_resolves_stage_file_per_corpus(tmp_path):
    """The default resolution mirrors the query stage questions file per corpus."""
    novel = write_questions_file(tmp_path, "novel", b"novel-bytes")
    medical = write_questions_file(tmp_path, "medical", b"medical-bytes")
    assert (
        variants.questions_sha256_for(tmp_path, "Novel-X")
        == hashlib.sha256(novel.read_bytes()).hexdigest()
    )
    assert (
        variants.questions_sha256_for(tmp_path, "Medical")
        == hashlib.sha256(medical.read_bytes()).hexdigest()
    )


def test_questions_sha256_for_override_path(tmp_path):
    """An explicit questions path hashes that file instead of the stage default."""
    write_questions_file(tmp_path, "novel", b"novel-bytes")
    override = tmp_path / "subset.json"
    override.write_bytes(b"subset-bytes")
    assert (
        variants.questions_sha256_for(tmp_path, "Novel-X", override)
        == hashlib.sha256(b"subset-bytes").hexdigest()
    )


def test_questions_sha256_for_missing_file_fails_loud(tmp_path):
    """A missing questions file refuses to mint a query variant."""
    with pytest.raises(SystemExit):
        variants.questions_sha256_for(tmp_path, "Novel-X")


def test_pipeline_jobs_query_and_score_carry_u2_token(tmp_path):
    """Pipeline batch build keeps the index token; query and score carry the U2 token."""
    profile_path, runtime, bench_root, novel_questions = enqueue_environment(tmp_path)
    args = SimpleNamespace(
        work=tmp_path,
        bench_root=bench_root,
        profile=profile_path,
        runtime=runtime,
        arm="vdstar",
        concurrency=2,
        judge_label="vllm-awq7b",
        judge_mode="API",
        judge_model="judge-model",
        base_url="http://127.0.0.1:8000/v1",
        timeout=300,
        max_concurrent=2,
    )
    jobs = enqueue.pipeline_jobs(args, ["Novel-X"])
    loaded = load_profile(profile_path, runtime)
    extract_token = variants.extract_identity_for_settings(
        extract_graph_settings(loaded, "metrics")
    )
    arm_variant = variants.downstream_variant(loaded, "vdstar", extract_token)
    questions_sha256 = hashlib.sha256(novel_questions.read_bytes()).hexdigest()
    expected_query_token = variants.downstream_variant(
        loaded, "vdstar", f"{arm_variant}|{questions_sha256}"
    )
    assert expected_query_token == variants.query_variant_for(
        loaded, "vdstar", arm_variant, questions_sha256
    )
    by_kind = {}
    for job in jobs:
        by_kind.setdefault(job["kind"], []).append(job)
    assert by_kind["build_communities"][0]["variant"] == arm_variant
    assert all(job["variant"] == expected_query_token for job in by_kind["query"])
    assert all(job["variant"] == expected_query_token for job in by_kind["score"])
    assert expected_query_token != arm_variant


def test_single_query_enqueue_derives_token_from_index_record(tmp_path):
    """Single query enqueue mints the U2 token from the recorded index variant."""
    profile_path, runtime, bench_root, novel_questions = enqueue_environment(tmp_path)
    seed_build_record(tmp_path)
    args = single_query_args(tmp_path, profile_path, runtime, bench_root)
    enqueue.cmd_enqueue(args)
    loaded = load_profile(profile_path, runtime)
    questions_sha256 = hashlib.sha256(novel_questions.read_bytes()).hexdigest()
    expected = variants.query_variant_for(
        loaded, "vdstar", INDEX_VARIANT, questions_sha256
    )
    assert pending_query_job(tmp_path)["variant"] == expected


def test_single_query_enqueue_without_index_record_fails_loud(tmp_path):
    """Without a completed build record an arm query enqueue refuses to guess."""
    profile_path, runtime, bench_root, _novel = enqueue_environment(tmp_path)
    args = single_query_args(tmp_path, profile_path, runtime, bench_root)
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(args)
    message = str(raised.value.code)
    assert "Novel-X" in message
    assert "build first or use pipeline enqueue" in message
    assert pending_query_job_count(tmp_path) == 0


def pending_query_job_count(work):
    """Return the number of pending query jobs enqueued under work."""
    return len(
        [job for job in job_queue.list_jobs(work)["pending"] if job["kind"] == "query"]
    )


def test_single_query_enqueue_preset_index_entry_wins(tmp_path):
    """A preset index entry id is copied to params and mints its U2 token."""
    profile_path, runtime, bench_root, novel_questions = enqueue_environment(tmp_path)
    seed_build_record(tmp_path)
    seed_build_record(tmp_path, entry_id="entry-index-2", variant="vdstar-99999999")
    args = single_query_args(
        tmp_path,
        profile_path,
        runtime,
        bench_root,
        index_entry_id="entry-index-2",
    )
    enqueue.cmd_enqueue(args)
    loaded = load_profile(profile_path, runtime)
    questions_sha256 = hashlib.sha256(novel_questions.read_bytes()).hexdigest()
    expected = variants.query_variant_for(
        loaded, "vdstar", "vdstar-99999999", questions_sha256
    )
    job = pending_query_job(tmp_path)
    assert job["variant"] == expected
    assert job["params"]["index_entry_id"] == "entry-index-2"
    assert job["params"]["input_entry_id"] == "entry-index-2"


def test_single_query_enqueue_preset_missing_entry_fails_loud(tmp_path):
    """A preset index entry id absent from the ledger refuses the enqueue."""
    profile_path, runtime, bench_root, _novel = enqueue_environment(tmp_path)
    seed_build_record(tmp_path)
    args = single_query_args(
        tmp_path,
        profile_path,
        runtime,
        bench_root,
        index_entry_id="entry-missing",
    )
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(args)
    assert "entry-missing" in str(raised.value.code)


def test_single_query_enqueue_ambiguous_index_records_fail_loud(tmp_path):
    """Two distinct completed builds without a pin refuse the enqueue."""
    profile_path, runtime, bench_root, _novel = enqueue_environment(tmp_path)
    seed_build_record(tmp_path)
    seed_build_record(tmp_path, entry_id="entry-index-2", variant="vdstar-99999999")
    args = single_query_args(tmp_path, profile_path, runtime, bench_root)
    with pytest.raises(SystemExit) as raised:
        enqueue.cmd_enqueue(args)
    message = str(raised.value.code)
    assert "entry-index-1" in message
    assert "entry-index-2" in message


def test_single_query_enqueue_depends_on_pinned_build_job(tmp_path):
    """The query job depends on the build job carrying the pinned variant."""
    profile_path, runtime, bench_root, _novel = enqueue_environment(tmp_path)
    seed_build_record(tmp_path)
    build_job = enqueue.make_job(
        "build_communities",
        "Novel-X",
        "testprof",
        INDEX_VARIANT,
        params={"arm": "vdstar"},
    )
    assert job_queue.enqueue(tmp_path, build_job) == "created"
    args = single_query_args(
        tmp_path,
        profile_path,
        runtime,
        bench_root,
        index_entry_id="entry-index-1",
    )
    enqueue.cmd_enqueue(args)
    assert pending_query_job(tmp_path)["depends_on"] == [build_job["id"]]

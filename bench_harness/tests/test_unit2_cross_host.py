"""Tests for Unit 2 cross-host identity, claim resolution, and deploy scripts."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import ledger, records
from bench_harness.common import queue as job_queue
from bench_harness.common.runtime import RuntimeConfig
from bench_harness.graphrag import build_stages, enqueue, stages, variants, worker
from bench_harness.graphrag.profile_settings import (
    extract_graph_settings,
    index_settings,
    post_extract_settings,
)
from bench_harness.graphrag.support import sha256_file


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


def seed_record(work, **overrides):
    """Append one stage_completed record with overridable fields."""
    event = {
        "kind": "extract_graph",
        "corpus": "Novel-X",
        "profile": "testprof",
        "variant": "extract-x",
        "settings_sha256": "c" * 64,
        "extract_identity": "t" * 64,
        "entry_id": "entry-extract-1",
        "path": "indexes/Novel-X/extract-x",
        "exit_code": 0,
    }
    event.update(overrides)
    return ledger.append_entry(work, event)


def test_queue_records_carry_full_params_snapshot(tmp_path):
    """Enqueued, claimed, and updated records rebuild the job from records alone."""
    job = {
        "id": "job-1",
        "kind": "build_communities",
        "corpus": "Novel-X",
        "profile": "testprof",
        "variant": "leiden-x",
        "depends_on": [],
        "priority": 50,
        "attempts": 0,
        "max_attempts": 3,
        "created": "2026-01-01T00:00:00+00:00",
        "params": {"arm": "leiden", "extract_entry_id": None, "nested": {"x": 1}},
    }
    job_queue.enqueue(tmp_path, job)
    enqueued = [
        record
        for record in records.records_for_job(tmp_path, "job-1")
        if record["action"] == "job_enqueued"
    ]
    assert enqueued[0]["detail"]["params"] == job["params"]
    reconstructed = {
        "kind": enqueued[0]["kind"],
        "corpus": enqueued[0]["corpus"],
        "profile": enqueued[0]["profile"],
        "variant": enqueued[0]["variant"],
        "params": enqueued[0]["detail"]["params"],
    }
    assert reconstructed["params"]["arm"] == "leiden"
    claimed = job_queue.claim(
        tmp_path,
        "job-1",
        actor="host-a:1",
        resolved_params={"extract_entry_id": "entry-extract-1"},
    )
    assert claimed["params"]["extract_entry_id"] == "entry-extract-1"
    claim_records = [
        record
        for record in records.records_for_job(tmp_path, "job-1")
        if record["action"] == "job_claimed"
    ]
    assert claim_records[0]["detail"]["params"] == claimed["params"]
    assert claim_records[0]["detail"]["resolved_params"] == {
        "extract_entry_id": "entry-extract-1"
    }
    assert job_queue.set_param(tmp_path, "job-1", "mode", "local")
    updated = [
        record
        for record in records.records_for_job(tmp_path, "job-1")
        if record["action"] == "job_updated"
    ]
    assert updated[-1]["detail"]["params"]["mode"] == "local"
    assert updated[-1]["detail"]["params"]["extract_entry_id"] == "entry-extract-1"


def test_claim_time_predecessor_resolution(tmp_path):
    """Arm jobs gain extract_entry_id; score gains index transitively via query."""
    seed_record(tmp_path, job_id="dep-extract")
    arm_job = {
        "id": "arm-1",
        "kind": "build_communities",
        "corpus": "Novel-X",
        "profile": "testprof",
        "depends_on": ["dep-extract"],
        "params": {"arm": "leiden", "extract_entry_id": None},
    }
    resolved = worker.resolve_predecessor_params(tmp_path, arm_job)
    assert resolved == {
        "extract_entry_id": "entry-extract-1",
        "input_entry_id": "entry-extract-1",
    }
    seed_record(
        tmp_path,
        job_id="dep-query",
        kind="query",
        mode="local",
        variant="leiden-x",
        entry_id="entry-query-1",
        path="results/local/Novel-X.json",
        detail={"index_entry_id": "entry-index-9"},
    )
    score_job = {
        "id": "score-1",
        "kind": "score",
        "corpus": "Novel-X",
        "profile": "testprof",
        "depends_on": ["dep-query"],
        "params": {"mode": "local", "query_entry_id": None, "index_entry_id": None},
    }
    resolved = worker.resolve_predecessor_params(tmp_path, score_job)
    assert resolved["query_entry_id"] == "entry-query-1"
    assert resolved["index_entry_id"] == "entry-index-9"
    assert resolved["input_entry_id"] == "entry-index-9"
    with pytest.raises(SystemExit):
        worker.resolve_predecessor_params(
            tmp_path,
            {
                **score_job,
                "corpus": "Novel-Z",
                "depends_on": ["dep-missing"],
                "params": {},
            },
        )


def test_enqueue_stamps_known_entries_else_null(tmp_path):
    """Enqueue stamps already-known entry ids and leaves unknown ones null."""
    seed_record(tmp_path)
    seed_record(
        tmp_path,
        job_id="dep-query",
        kind="query",
        mode="local",
        arm="leiden",
        entry_id="entry-query-1",
        path="results/local/Novel-X.json",
        detail={"index_entry_id": "entry-index-9"},
    )
    jobs = [
        {
            "id": "arm-1",
            "kind": "build_communities",
            "corpus": "Novel-X",
            "profile": "testprof",
            "params": {"arm": "leiden"},
        },
        {
            "id": "score-1",
            "kind": "score",
            "corpus": "Novel-X",
            "profile": "testprof",
            "params": {"arm": "leiden", "mode": "local"},
        },
        {
            "id": "query-1",
            "kind": "query",
            "corpus": "Novel-Y",
            "profile": "testprof",
            "params": {"arm": "leiden", "mode": "global"},
        },
    ]
    enqueue.stamp_job_params(tmp_path, jobs)
    assert jobs[0]["params"]["extract_entry_id"] == "entry-extract-1"
    assert jobs[1]["params"]["query_entry_id"] == "entry-query-1"
    assert jobs[1]["params"]["index_entry_id"] == "entry-index-9"
    assert jobs[2]["params"]["index_entry_id"] is None
    assert jobs[2]["params"]["input_entry_id"] is None


def score_enqueue_args(tmp_path):
    """Return single-score enqueue arguments backed by a judge profile file."""
    profile_path = tmp_path / "judge-profile.yaml"
    profile_path.write_text(yaml.safe_dump(good_profile("judgeprof"), sort_keys=False))
    runtime = RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work="/home/luke/bench-work",
        work="/home/luke/bench-work/work",
        bench_root="/home/luke/bench-work/third_party/GraphRAG-Benchmark",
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


def seed_query_record(work):
    """Seed the latest completed vdstar query record for Novel-X local."""
    seed_record(
        work,
        kind="query",
        mode="local",
        arm="vdstar",
        variant="vdstar-testvariant",
        entry_id="entry-query-1",
        path="results/vdstar/vdstar-testvariant/local/Novel-X.json",
        detail={"index_entry_id": "entry-index-1"},
    )


def pending_score_job(work):
    """Return the single pending score job enqueued under work."""
    jobs = [
        job for job in job_queue.list_jobs(work)["pending"] if job["kind"] == "score"
    ]
    assert len(jobs) == 1
    return jobs[0]


def test_cmd_enqueue_score_stamps_known_query_variant(tmp_path, capsys):
    """Single score enqueue stamps the known query variant and matching dep."""
    seed_query_record(tmp_path)
    scoped_results = tmp_path / "results/vdstar/vdstar-testvariant/local/Novel-X.json"
    scoped_results.parent.mkdir(parents=True)
    scoped_results.write_text("[]")
    query_job = enqueue.make_job(
        "query",
        "Novel-X",
        "judgeprof",
        "vdstar-testvariant",
        params={"mode": "local", "arm": "vdstar"},
    )
    assert job_queue.enqueue(tmp_path, query_job) == "created"
    enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    assert "enqueued 1 new jobs" in capsys.readouterr().out
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == "vdstar-testvariant"
    assert score_job["depends_on"] == [query_job["id"]]


def test_cmd_enqueue_score_known_variant_without_queue_job_has_no_dep(tmp_path):
    """Single score enqueue stamps the known variant with no dep when absent."""
    seed_query_record(tmp_path)
    scoped_results = tmp_path / "results/vdstar/vdstar-testvariant/local/Novel-X.json"
    scoped_results.parent.mkdir(parents=True)
    scoped_results.write_text("[]")
    enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == "vdstar-testvariant"
    assert score_job["depends_on"] == []


def test_cmd_enqueue_score_without_query_record_recomputes_variant(tmp_path):
    """Single score enqueue falls back to the recomputed variant without a record."""
    profile = good_profile("judgeprof")
    extract_token = variants.extract_identity_for_settings(
        extract_graph_settings(profile, "metrics")
    )
    expected_variant = variants.downstream_variant(profile, "vdstar", extract_token)
    enqueue.cmd_enqueue(score_enqueue_args(tmp_path))
    score_job = pending_score_job(tmp_path)
    assert score_job["variant"] == expected_variant
    assert score_job["variant"] != "vdstar-testvariant"
    assert score_job["depends_on"] == []


def stub_execute_stage(monkeypatch, tmp_path):
    """Stub execute_stage externals and return (args, index_dir, manifest_path)."""

    class FakeBackend:
        """Fake served-metrics backend with no metrics endpoint."""

        name = "none"

        def snapshot(self):
            """Return an empty snapshot."""
            return {}

    monkeypatch.setattr(build_stages, "_ensure_server", lambda profile: None)
    monkeypatch.setattr(build_stages, "gpu_snapshot", lambda: None)
    monkeypatch.setattr(build_stages, "parquet_counts", lambda index_dir: {})
    monkeypatch.setattr(
        "bench_harness.common.served_metrics.backend_for",
        lambda profile: FakeBackend(),
    )
    monkeypatch.setattr(
        "bench_harness.common.served_metrics.diff", lambda before, after: {}
    )
    monkeypatch.setattr(
        "bench_harness.common.cache_audit.finish_reason_counts", lambda path: {}
    )
    monkeypatch.setattr(
        "subprocess.run", lambda cmd, **kwargs: SimpleNamespace(returncode=0)
    )
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    index_dir.mkdir(parents=True)
    args = SimpleNamespace(
        work=tmp_path,
        api_key="test",
        python="python3",
        sync_to=None,
        job_id="job-1",
        attempt=2,
        input_entry_id="entry-extract-1",
    )
    return args, index_dir, tmp_path / "manifests/stage.json"


def test_execute_stage_record_carries_full_creation_fields(tmp_path, monkeypatch):
    """stage_completed records carry entry, path, manifest hash, mode, and attempt."""
    args, index_dir, manifest_path = stub_execute_stage(monkeypatch, tmp_path)
    profile = good_profile()
    token = "t" * 64
    stamp = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        profile,
        post_extract_settings(
            profile,
            variants.arm_config_for(profile, "leiden"),
            "/x/indexes/Novel-X/extract-x/output",
            str(index_dir / "metrics"),
        ),
        token,
        "leiden-x",
    )
    variants.write_provenance(
        index_dir,
        profile,
        "leiden",
        "leiden-x",
        stamp["settings_sha256"],
        extract_identity=token,
        entry_id=stamp["entry_id"],
    )
    result = build_stages.execute_stage(
        args,
        profile,
        "Novel-X",
        "leiden-x",
        index_dir,
        manifest_path,
        "build_communities",
        "graph",
        "stage.log",
        extra={
            "arm": "leiden",
            "entry_id": stamp["entry_id"],
            "settings_sha256": stamp["settings_sha256"],
            "extract_identity": token,
        },
    )
    assert result == 0
    record = ledger.lookup_entry(tmp_path, stamp["entry_id"])
    assert record["path"] == "indexes/Novel-X/leiden-x"
    assert record["settings_sha256"] == stamp["settings_sha256"]
    assert record["extract_identity"] == token
    assert record["mode"] is None
    assert record["attempt"] == 2
    assert record["job_id"] == "job-1"
    assert record["manifest_path"] == "manifests/stage.json"
    assert record["manifest_sha256"] == sha256_file(manifest_path)
    provenance = json.loads((index_dir / "provenance.json").read_text())
    for field in (
        "entry_id",
        "settings_sha256",
        "extract_identity",
        "arm",
        "profile",
        "variant",
    ):
        assert provenance[field] is not None


def test_extract_skip_hit_emits_stage_completed_idempotently(tmp_path, monkeypatch):
    """A skip-hit extract dir emits one full stage_completed record, once."""
    profile = good_profile()
    monkeypatch.setattr(
        build_stages, "load_profile", lambda path, runtime=None: profile
    )
    _, variant = variants.extract_settings_for(profile, "metrics")
    index_dir = tmp_path / "indexes/Novel-X" / variant
    index_dir.mkdir(parents=True)
    settings_text, _ = variants.extract_settings_for(profile, index_dir / "metrics")
    (index_dir / "settings.yaml").write_text(settings_text)
    output = index_dir / "output"
    output.mkdir()
    for name in ("entities", "relationships", "text_units"):
        (output / f"{name}.parquet").write_bytes(b"")
    manifest_path = tmp_path / "manifests" / f"extract_graph-Novel-X-{variant}.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps({"exit": 0, "elapsed_s": 3}))
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir()
    (inputs_dir / "Novel-X.txt").write_text("corpus text")
    args = SimpleNamespace(
        work=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        dry_run=False,
        sync_to=None,
        api_key="test",
        python="python3",
        job_id="job-extract",
        attempt=1,
    )
    build_stages.run_extract_graph(args)
    extract_settings = extract_graph_settings(profile, str(index_dir / "metrics"))
    token = variants.extract_identity_for_settings(extract_settings)
    stamp = variants.creation_stamp(
        "extract_graph",
        "Novel-X",
        None,
        profile,
        extract_settings,
        token,
        variant,
        predecessor_entry_ids=[sha256_file(tmp_path / "inputs/Novel-X.txt")],
        output_base_dir=index_dir,
    )
    record = ledger.lookup_entry(tmp_path, stamp["entry_id"])
    assert record is not None
    assert record["kind"] == "extract_graph"
    assert record["path"] == f"indexes/Novel-X/{variant}"
    assert record["settings_sha256"] == stamp["settings_sha256"]
    assert record["output_sha256"] == stamp["output_sha256"]
    assert record["predecessor_entry_ids"] == stamp["predecessor_entry_ids"]
    assert record["extract_identity"] == token
    assert record["manifest_sha256"] == sha256_file(manifest_path)
    assert record["attempt"] == 1
    build_stages.run_extract_graph(args)
    matching = [
        item
        for item in records.read_records(tmp_path)
        if item.get("entry_id") == stamp["entry_id"]
    ]
    assert len(matching) == 1
    assert not (tmp_path / "manifests/extract-complete.json").exists()
    scoped_marker = json.loads(
        (tmp_path / "manifests" / f"extract-complete-{variant}.json").read_text()
    )
    assert scoped_marker == {"variant": variant}


def query_stub(monkeypatch, tmp_path):
    """Stub query externals rooted at a custom-named index dir; return seen roots."""
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"source": "Novel-X"}] * 2))
    index_dir = tmp_path / "indexes/Novel-X/custom-dir"
    (index_dir / "output").mkdir(parents=True)
    (index_dir / "output/community_reports.parquet").write_bytes(b"")
    seed_record(
        tmp_path,
        kind="build_communities",
        arm="leiden",
        profile="x",
        variant="custom-dir",
        settings_sha256="a" * 64,
        extract_identity="b" * 64,
        entry_id="entry-index-9",
        path="indexes/Novel-X/custom-dir",
    )
    monkeypatch.setattr(
        stages, "load_profile", lambda path, runtime=None: {"profile": "x", "roles": {}}
    )
    monkeypatch.setattr(stages, "_ensure_server", lambda profile: None)
    monkeypatch.setattr(stages, "questions_file", lambda bench_root, corpus: questions)
    seen = []

    def fake_run(cmd, **kwargs):
        """Write two answers and capture the resolved root."""
        seen.append(cmd[cmd.index("--root") + 1])
        Path(cmd[cmd.index("--results") + 1]).write_text(
            json.dumps([{"id": "0"}, {"id": "1"}])
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    return seen


def query_args(tmp_path, entry_id):
    """Return run_queries args carrying one index entry id."""
    return SimpleNamespace(
        work=tmp_path,
        bench_root=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        mode="local",
        concurrency=2,
        dry_run=False,
        sync_to=None,
        arm="leiden",
        variant="leiden-downstream-x",
        api_key="test",
        python="python3",
        index_entry_id=entry_id,
    )


def test_query_resolves_index_dir_solely_via_ledger_entry(tmp_path, monkeypatch):
    """Query uses the record path (custom name) and stamps transitive index id."""
    seen = query_stub(monkeypatch, tmp_path)
    stages.run_queries(query_args(tmp_path, "entry-index-9"))
    assert seen == [str(tmp_path / "indexes/Novel-X/custom-dir")]
    query_records = [
        record
        for record in records.read_records(tmp_path)
        if record.get("kind") == "query"
    ]
    assert query_records[0]["detail"]["index_entry_id"] == "entry-index-9"
    assert query_records[0]["entry_id"] == variants.entry_id_for(
        "query",
        "Novel-X",
        "leiden",
        "x",
        "a" * 64,
        "b" * 64,
        "custom-dir-local",
        predecessor_entry_ids=["entry-index-9"],
        output_sha256=variants.identity_output_sha256_for(
            "query",
            tmp_path / "results/leiden/leiden-downstream-x/local/Novel-X.json",
        ),
    )
    assert query_records[0]["predecessor_entry_ids"] == ["entry-index-9"]
    assert query_records[0]["output_sha256"] == variants.identity_output_sha256_for(
        "query",
        tmp_path / "results/leiden/leiden-downstream-x/local/Novel-X.json",
    )
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(query_args(tmp_path, "missing-entry"))
    assert "missing-entry" in str(raised.value.code)


def test_index_record_for_without_entry_id_returns_none(tmp_path):
    """Without a stamped entry id, a matching qwen34b entry is not used."""
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    index_dir.mkdir(parents=True)
    seed_record(
        tmp_path,
        kind="build_communities",
        arm="leiden",
        profile="qwen34b",
        variant="leiden-x",
        entry_id="entry-index-1",
        path="indexes/Novel-X/leiden-x",
    )
    args = SimpleNamespace(work=tmp_path)
    record, found_dir = stages.index_record_for(
        args, "Novel-X", {"profile": "qwen34b32"}, "leiden"
    )
    assert record is None
    assert found_dir is None
    stamped = SimpleNamespace(work=tmp_path, index_entry_id="entry-index-1")
    record, found_dir = stages.index_record_for(
        stamped, "Novel-X", {"profile": "qwen34b32"}, "leiden"
    )
    assert record is not None
    assert record["entry_id"] == "entry-index-1"
    assert found_dir == index_dir


def load_backfill_module():
    """Load deploy/backfill_records.py as a module."""
    import importlib.util

    path = Path("deploy") / "backfill_records.py"
    spec = importlib.util.spec_from_file_location("backfill_records", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_backfill_records_precedence_idempotence_and_orphans(tmp_path):
    """Backfill recomputes settings hashes, imports orphans, and is idempotent."""
    module = load_backfill_module()
    foreign = good_profile()
    corpus = "Novel-X"
    _extract_settings_text, extract_variant = variants.extract_settings_for(
        foreign, "metrics"
    )
    extract_dir = tmp_path / "indexes" / corpus / extract_variant
    extract_dir.mkdir(parents=True)
    saved_extract_text, _ = variants.extract_settings_for(
        foreign, extract_dir / "metrics"
    )
    (extract_dir / "settings.yaml").write_text(saved_extract_text)
    (extract_dir / "output").mkdir()
    for name in ("entities", "relationships", "text_units"):
        (extract_dir / "output" / f"{name}.parquet").write_bytes(b"")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / f"extract_graph-{corpus}-{extract_variant}.json").write_text(
        json.dumps({"stage": "extract_graph", "profile": "testprof", "exit": 0})
    )
    arm_name = "leiden-custom"
    arm_dir = tmp_path / "indexes" / corpus / arm_name
    arm_dir.mkdir(parents=True)
    arm_settings = post_extract_settings(
        foreign,
        variants.arm_config_for(foreign, "leiden"),
        f"/elsewhere/indexes/{corpus}/{extract_variant}/output",
        f"/elsewhere/indexes/{corpus}/{arm_name}/metrics",
    )
    (arm_dir / "settings.yaml").write_text(
        yaml.safe_dump(arm_settings, sort_keys=False)
    )
    (arm_dir / "output").mkdir()
    (arm_dir / "output/community_reports.parquet").write_bytes(b"")
    (arm_dir / "provenance.json").write_text(
        json.dumps(
            {
                "profile": "testprof",
                "arm": "leiden",
                "variant": arm_name,
                "settings_sha256": "bogussha",
                "extract_variant": extract_variant,
            }
        )
    )
    (manifests / f"build_communities-{corpus}-{arm_name}.json").write_text(
        json.dumps(
            {
                "stage": "build_communities",
                "profile": "testprof",
                "arm": "leiden",
                "exit": 0,
            }
        )
    )
    orphan_dir = tmp_path / "indexes/Novel-Y/orphan-variant"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "settings.yaml").write_text(
        yaml.safe_dump(index_settings(foreign, "metrics"), sort_keys=False)
    )
    dry = module.backfill(tmp_path, dry_run=True)
    assert dry["written"] == 3
    assert not (tmp_path / "records").exists()
    counts = module.backfill(tmp_path)
    assert counts["written"] == 3
    assert counts["orphan"] == 3
    assert counts["conflicts"]
    saved_extract = yaml.safe_load(saved_extract_text)
    token = variants.canonical_hash_full(saved_extract)
    saved_arm = yaml.safe_load((arm_dir / "settings.yaml").read_text())
    settings_full = variants.canonical_hash_full(saved_arm, extract_identity=token)
    entry_id = variants.entry_id_for(
        "build_communities",
        corpus,
        "leiden",
        "testprof",
        settings_full,
        token,
        arm_name,
    )
    record = ledger.lookup_entry(tmp_path, entry_id)
    assert record["path"] == f"indexes/{corpus}/{arm_name}"
    assert record["settings_sha256"] == settings_full
    provenance = json.loads((arm_dir / "provenance.json").read_text())
    assert provenance["settings_sha256"] == settings_full
    assert provenance["entry_id"] == entry_id
    before = len(records.read_records(tmp_path))
    again = module.backfill(tmp_path)
    assert again["written"] == 0
    assert len(records.read_records(tmp_path)) == before


def test_cmd_status_header_from_ledger(tmp_path, monkeypatch, capsys):
    """cmd_status header and rows come from ledger records, not derivation."""
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "corpus.json").write_text(json.dumps([{"corpus_name": "Novel-X"}]))
    for name in ("entities", "relationships", "text_units"):
        path = tmp_path / "indexes/Novel-X/extract-x/output" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    arm_output = tmp_path / "indexes/Novel-X/leiden-x/output"
    arm_output.mkdir(parents=True)
    (arm_output / "community_reports.parquet").write_bytes(b"")
    seed_record(tmp_path)
    seed_record(
        tmp_path,
        kind="build_communities",
        arm="leiden",
        profile="x",
        variant="leiden-x",
        entry_id="entry-index-1",
        path="indexes/Novel-X/leiden-x",
    )
    monkeypatch.setattr(
        stages, "load_profile", lambda path, runtime=None: {"profile": "x", "roles": {}}
    )
    runtime = RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work=str(tmp_path),
        work=str(tmp_path),
        bench_root=str(tmp_path),
        python="python3",
        bench_python="python3",
    )
    args = SimpleNamespace(
        work=tmp_path,
        profile="x.yaml",
        arm="leiden",
        judge_label="vllm",
        runtime=runtime,
    )
    stages.cmd_status(args)
    out = capsys.readouterr().out
    assert "variant=leiden-x" in out
    assert "extracted" in out
    assert "armed" in out


def test_sbatch_worker_syntax_structure_and_budget():
    """sbatch wrapper parses, carries the required structure, and budgets right."""
    for name in ("bench.sh", "setup.sh", "sbatch_worker.sh"):
        subprocess.run(["bash", "-n", f"deploy/{name}"], check=True)
    text = Path("deploy/sbatch_worker.sh").read_text()
    for needle in (
        "BENCH_NO_GIT=1",
        "--once",
        "--time-budget-s",
        "SLURM_JOB_END_TIME",
        "kill -TERM",
        "--server-profile",
        "server.pid",
        "ensure_server_for_profile",
        "PYTHONPATH",
    ):
        assert needle in text
    script = (
        "source deploy/sbatch_worker.sh; "
        "date() { printf '1000'; }; "
        "SLURM_JOB_END_TIME=2000; remaining_budget 9999"
    )
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "700"
    script_fallback = (
        "source deploy/sbatch_worker.sh; "
        "date() { printf '1000'; }; "
        "unset SLURM_JOB_END_TIME; remaining_budget 5000"
    )
    out = subprocess.run(
        ["bash", "-c", script_fallback], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "3700"

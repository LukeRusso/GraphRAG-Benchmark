import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench_harness.graphrag import build_stages, stages, support, variants, worker


def test_creation_stamp_ignores_legacy_extract_complete_manifest(tmp_path):
    """A stale extract-complete manifest no longer influences downstream identity."""
    from bench_harness.graphrag.profile_settings import post_extract_settings

    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "extract-complete.json").write_text(
        json.dumps({"variant": "extract-frozen-12345678"})
    )
    profile = good_profile()
    expected = "leiden-" + variants.canonical_hash(
        post_extract_settings(
            profile,
            variants.arm_config_for(profile, "leiden"),
            "extract-placeholder/output",
            "metrics",
        ),
        extract_identity="token",
    )
    assert variants.downstream_variant(profile, "leiden", "token") == expected


def arm_args(tmp_path):
    """Return minimal run_build_communities arguments rooted at a temporary work dir."""
    return SimpleNamespace(
        work=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        arm="leiden",
        dry_run=False,
        sync_to=None,
        extract_entry_id="entry-extract-1",
        input_entry_id="entry-extract-1",
    )


def good_profile():
    """Return a minimal valid profile mapping."""
    return {
        "profile": "qwen34b",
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


def seed_extract_record(work):
    """Seed one extract ledger record for arm predecessor resolution."""
    from bench_harness.common import ledger

    extract_dir = work / "indexes/Novel-X/extract-x/output"
    extract_dir.mkdir(parents=True, exist_ok=True)
    ledger.append_entry(
        work,
        {
            "kind": "extract_graph",
            "corpus": "Novel-X",
            "profile": "extractprof",
            "variant": "extract-x",
            "settings_sha256": "c" * 64,
            "extract_identity": "t" * 64,
            "entry_id": "entry-extract-1",
            "path": "indexes/Novel-X/extract-x",
            "exit_code": 0,
        },
    )


def stub_arm(monkeypatch, stage_exit, tmp_path=None):
    """Stub run_build_communities dependencies so execute_stage returns stage_exit."""
    monkeypatch.setattr(
        build_stages, "load_profile", lambda path, runtime=None: good_profile()
    )
    monkeypatch.setattr(
        build_stages,
        "downstream_variant",
        lambda profile, arm, token, **kwargs: "leiden-deadbeef",
    )
    monkeypatch.setattr(
        build_stages,
        "downstream_settings_for",
        lambda profile, arm, extract_dir, extract_identity, metrics_dir, **kwargs: (
            "settings: {}\n",
            "leiden-deadbeef",
        ),
    )
    monkeypatch.setattr(build_stages, "execute_stage", lambda *a, **k: stage_exit)
    if tmp_path is not None:
        seed_extract_record(tmp_path)


def test_run_build_communities_exits_nonzero_on_stage_failure(tmp_path, monkeypatch):
    """A failed stage makes run_build_communities exit 1 without writing build_communities-complete."""
    stub_arm(monkeypatch, 1, tmp_path)
    with pytest.raises(SystemExit) as raised:
        build_stages.run_build_communities(arm_args(tmp_path))
    assert raised.value.code == 1
    assert not (tmp_path / "manifests/build_communities-complete.json").exists()


def run_args(tmp_path):
    """Return minimal run_queries arguments rooted at a temporary work dir."""
    return SimpleNamespace(
        work=tmp_path,
        bench_root=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        mode="global",
        concurrency=2,
        dry_run=False,
        sync_to=None,
        arm="leiden",
        variant="leiden-downstream-x",
        api_key="test",
        python="python3",
        index_entry_id="entry-index-1",
    )


def stub_run(monkeypatch, tmp_path, answers):
    """Stub run_queries dependencies so the fake runner writes `answers` records."""
    from bench_harness.common import ledger

    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"source": "Novel-X"}] * 3))
    index_dir = tmp_path / "indexes/Novel-X/leiden-x/output"
    index_dir.mkdir(parents=True)
    (index_dir / "community_reports.parquet").write_bytes(b"")
    ledger.append_entry(
        tmp_path,
        {
            "kind": "build_communities",
            "corpus": "Novel-X",
            "arm": "leiden",
            "profile": "x",
            "variant": "leiden-x",
            "settings_sha256": "a" * 64,
            "extract_identity": "b" * 64,
            "entry_id": "entry-index-1",
            "path": "indexes/Novel-X/leiden-x",
            "exit_code": 0,
        },
    )
    monkeypatch.setattr(
        stages, "load_profile", lambda path, runtime=None: {"profile": "x", "roles": {}}
    )
    monkeypatch.setattr(stages, "questions_file", lambda bench_root, corpus: questions)

    def fake_run(cmd, **kwargs):
        results = cmd[cmd.index("--results") + 1]
        sidecar_seen = cmd[cmd.index("--sidecar") + 1]
        Path(results).with_suffix(".results_seen").write_text(
            str(Path(results).exists())
        )
        Path(sidecar_seen).with_suffix(".seen").write_text(
            str(Path(sidecar_seen).exists())
        )
        Path(sidecar_seen).with_suffix(".cmd").write_text(json.dumps(cmd))
        Path(results).write_text(json.dumps([{"id": str(i)} for i in range(answers)]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)


def test_run_queries_incomplete_results_retry(tmp_path, monkeypatch):
    """A short results file is preserved and run_queries exits 1 for a retry."""
    stub_run(monkeypatch, tmp_path, answers=1)
    sidecar = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.jsonl"
    )
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}\n")
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(run_args(tmp_path))
    assert raised.value.code == 1
    results = json.loads(
        (
            tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
        ).read_text()
    )
    assert results == [{"id": "0"}]
    assert not (tmp_path / "manifests/query-complete-global.json").exists()


def test_run_queries_complete_results_pass(tmp_path, monkeypatch):
    """A full results file passes and records a query stage_completed entry."""
    from bench_harness.common import records

    stub_run(monkeypatch, tmp_path, answers=3)
    stages.run_queries(run_args(tmp_path))
    results = json.loads(
        (
            tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
        ).read_text()
    )
    assert len(results) == 3
    assert not (tmp_path / "manifests/query-complete-global.json").exists()
    query_records = [
        record
        for record in records.read_records(tmp_path)
        if record.get("kind") == "query" and record.get("action") == "stage_completed"
    ]
    assert len(query_records) == 1
    assert query_records[0]["detail"]["index_entry_id"] == "entry-index-1"
    assert query_records[0]["entry_id"]


def test_run_queries_sweeps_inconsistent_sidecar(tmp_path, monkeypatch):
    """A sidecar ahead of results is cleared before the runner starts."""
    stub_run(monkeypatch, tmp_path, answers=3)
    sidecar = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.jsonl"
    )
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({"id": "0"}) + "\n" + json.dumps({"id": "1"}) + "\n")
    stages.run_queries(run_args(tmp_path))
    seen = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.seen"
    ).read_text()
    assert seen == "False"


def test_run_queries_clears_complete_sidecar_and_results(tmp_path, monkeypatch):
    """Matching sidecar and results counts are cleared for a fresh rerun."""
    stub_run(monkeypatch, tmp_path, answers=3)
    results_dir = tmp_path / "results/leiden/leiden-downstream-x/global"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "Novel-X.json").write_text(
        json.dumps([{"id": str(i)} for i in range(3)])
    )
    (results_dir / "Novel-X.sidecar.jsonl").write_text(
        "".join(json.dumps({"id": str(i)}) + "\n" for i in range(3))
    )
    stages.run_queries(run_args(tmp_path))
    seen = (results_dir / "Novel-X.sidecar.seen").read_text()
    assert seen == "False"
    assert (results_dir / "Novel-X.results_seen").read_text() == "False"


def seed_sidecar_rows(work, rows, mtime=None):
    """Write sidecar rows for Novel-X global and return the sidecar path."""
    sidecar = work / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if mtime is not None:
        os.utime(sidecar, (mtime, mtime))
    return sidecar


def seed_results_rows(work, ids):
    """Write results rows for Novel-X global."""
    results = work / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps([{"id": row_id} for row_id in ids]))
    return results


def seed_query_job(work, created=None, params=None):
    """Write a running query job file and return its id."""
    job_id = "query-Novel-X-global"
    directory = work / "queue/running"
    directory.mkdir(parents=True, exist_ok=True)
    job = {
        "id": job_id,
        "profile": "x",
        "kind": "query",
        "corpus": "Novel-X",
        "params": params or {},
    }
    if created is not None:
        job["created"] = created
    (directory / f"{job_id}.json").write_text(json.dumps(job))
    return job_id


def sidecar_seen(work):
    """Return whether the fake runner saw a sidecar at run start."""
    return (
        work / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.seen"
    ).read_text()


def test_run_queries_preserves_stamped_matching_sidecar(tmp_path, monkeypatch):
    """Stamped rows matching the current entry id survive without results."""
    stub_run(monkeypatch, tmp_path, answers=3)
    seed_sidecar_rows(tmp_path, [{"id": "0", "index_entry_id": "entry-index-1"}])
    stages.run_queries(run_args(tmp_path))
    assert sidecar_seen(tmp_path) == "True"


def test_run_queries_preserves_sidecar_matching_job_params(tmp_path, monkeypatch):
    """Stamped rows matching job params survive even when args differ."""
    stub_run(monkeypatch, tmp_path, answers=3)
    seed_sidecar_rows(tmp_path, [{"id": "0", "index_entry_id": "entry-old"}])
    args = run_args(tmp_path)
    args.job_id = seed_query_job(tmp_path, params={"index_entry_id": "entry-old"})
    stages.run_queries(args)
    assert sidecar_seen(tmp_path) == "True"


def test_run_queries_clears_stamped_mismatching_sidecar(tmp_path, monkeypatch):
    """Stamped rows for another entry id are cleared without results."""
    stub_run(monkeypatch, tmp_path, answers=3)
    seed_sidecar_rows(tmp_path, [{"id": "0", "index_entry_id": "entry-old"}])
    stages.run_queries(run_args(tmp_path))
    assert sidecar_seen(tmp_path) == "False"


def test_run_queries_preserves_legacy_sidecar_after_created(tmp_path, monkeypatch):
    """Unstamped rows newer than job creation survive without results."""
    stub_run(monkeypatch, tmp_path, answers=3)
    created = datetime.datetime.fromtimestamp(
        time.time() - 3600, datetime.UTC
    ).isoformat()
    seed_sidecar_rows(tmp_path, [{"id": "0"}], mtime=time.time())
    args = run_args(tmp_path)
    args.job_id = seed_query_job(tmp_path, created=created)
    stages.run_queries(args)
    assert sidecar_seen(tmp_path) == "True"


def test_run_queries_clears_legacy_sidecar_before_created(tmp_path, monkeypatch):
    """Unstamped rows older than job creation are cleared without results."""
    stub_run(monkeypatch, tmp_path, answers=3)
    created = datetime.datetime.fromtimestamp(time.time(), datetime.UTC).isoformat()
    seed_sidecar_rows(tmp_path, [{"id": "0"}], mtime=time.time() - 3600)
    args = run_args(tmp_path)
    args.job_id = seed_query_job(tmp_path, created=created)
    stages.run_queries(args)
    assert sidecar_seen(tmp_path) == "False"


def test_run_queries_differing_counts_preserve_sidecar_only(tmp_path, monkeypatch):
    """Differing counts preserve the sidecar and its result payloads."""
    stub_run(monkeypatch, tmp_path, answers=3)
    seed_sidecar_rows(tmp_path, [{"id": "0"}, {"id": "1"}])
    seed_results_rows(tmp_path, ["0", "1", "2"])
    stages.run_queries(run_args(tmp_path))
    assert sidecar_seen(tmp_path) == "True"
    seen = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.results_seen"
    ).read_text()
    assert seen == "True"


def test_run_queries_preserves_equal_partial_sidecar(tmp_path, monkeypatch):
    """Equal partial counts below the dataset total preserve the sidecar."""
    stub_run(monkeypatch, tmp_path, answers=3)
    seed_sidecar_rows(tmp_path, [{"id": "0"}, {"id": "1"}])
    seed_results_rows(tmp_path, ["0", "1"])
    stages.run_queries(run_args(tmp_path))
    assert sidecar_seen(tmp_path) == "True"
    seen = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.results_seen"
    ).read_text()
    assert seen == "True"


def test_run_queries_clears_results_without_sidecar(tmp_path, monkeypatch):
    """Results without a sidecar are preserved for the runner."""
    stub_run(monkeypatch, tmp_path, answers=3)
    seed_results_rows(tmp_path, ["0"])
    stages.run_queries(run_args(tmp_path))
    seen = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.results_seen"
    ).read_text()
    assert seen == "True"


def test_sweep_prunes_sidecar_to_payload_ids(tmp_path):
    """An inconsistent sweep prunes telemetry-only rows and preserves payloads."""
    results = seed_results_rows(tmp_path, ["0", "1"])
    sidecar = seed_sidecar_rows(tmp_path, [{"id": "0"}, {"id": "1"}, {"id": "2"}])
    payloads = stages._sweep_query_outputs(
        run_args(tmp_path), "Novel-X", results, sidecar, 3
    )
    assert payloads == [{"id": "0"}, {"id": "1"}]
    assert [row["id"] for row in stages._sidecar_rows(sidecar)] == ["0", "1"]
    assert json.loads(results.read_text()) == payloads


def test_merge_result_payloads_unions_by_id(tmp_path):
    """Post-run merge unions preserved and runner rows, runner winning overlaps."""
    results = seed_results_rows(tmp_path, ["1", "2"])
    results.write_text(
        json.dumps([{"id": "1", "answer": "new"}, {"id": "2", "answer": "new"}])
    )
    preserved = [{"id": "0", "answer": "old"}, {"id": "1", "answer": "old"}]
    merged = stages._merge_result_payloads(results, preserved)
    by_id = {row["id"]: row for row in merged}
    assert by_id["0"]["answer"] == "old"
    assert by_id["1"]["answer"] == "new"
    assert by_id["2"]["answer"] == "new"
    assert json.loads(results.read_text()) == merged


def test_run_queries_passes_index_entry_id_to_runner(tmp_path, monkeypatch):
    """The runner command carries the resolved index entry id."""
    stub_run(monkeypatch, tmp_path, answers=3)
    stages.run_queries(run_args(tmp_path))
    cmd = json.loads(
        (
            tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.cmd"
        ).read_text()
    )
    assert cmd[cmd.index("--index-entry-id") + 1] == "entry-index-1"


def test_run_queries_runner_failure_preserves_outputs(tmp_path, monkeypatch):
    """A nonzero runner exit keeps sidecar and results for resume."""
    stub_run(monkeypatch, tmp_path, answers=3)
    sidecar = seed_sidecar_rows(
        tmp_path, [{"id": "0", "index_entry_id": "entry-index-1"}]
    )

    def failing_run(cmd, **kwargs):
        """Write partial outputs and fail like a killed runner."""
        Path(cmd[cmd.index("--results") + 1]).write_text(json.dumps([{"id": "0"}]))
        with open(cmd[cmd.index("--sidecar") + 1], "a") as handle:
            handle.write(json.dumps({"id": "1"}) + "\n")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr("subprocess.run", failing_run)
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(run_args(tmp_path))
    assert raised.value.code == 1
    assert sidecar.exists()
    assert (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    ).exists()


def test_run_queries_appends_query_log(tmp_path, monkeypatch):
    """The query log keeps earlier attempt output."""
    stub_run(monkeypatch, tmp_path, answers=3)
    log_path = tmp_path / "logs/query-Novel-X-global.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("previous attempt\n")
    stages.run_queries(run_args(tmp_path))
    assert log_path.read_text() == "previous attempt\n"


def test_run_build_communities_success_writes_provenance(tmp_path, monkeypatch):
    """A successful arm stage stamps provenance and writes no milestone file."""
    stub_arm(monkeypatch, 0, tmp_path)
    build_stages.run_build_communities(arm_args(tmp_path))
    assert not (tmp_path / "manifests/build_communities-complete.json").exists()
    provenance = json.loads(
        (tmp_path / "indexes/Novel-X/leiden-deadbeef/provenance.json").read_text()
    )
    assert provenance["variant"] == "leiden-deadbeef"
    assert provenance["arm"] == "leiden"
    assert provenance["extract_identity"] == "t" * 64
    assert len(provenance["settings_sha256"]) == 64
    assert provenance["entry_id"] == variants.entry_id_for(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        provenance["settings_sha256"],
        provenance["extract_identity"],
        "leiden-deadbeef",
        predecessor_entry_ids=["entry-extract-1"],
    )
    assert provenance["predecessor_entry_ids"] == ["entry-extract-1"]
    assert provenance["output_sha256"] is None


def test_run_timed_returns_exit_code(tmp_path):
    """_run_timed returns the child exit code."""
    log_path = tmp_path / "child.log"
    with log_path.open("w") as log:
        rc = worker._run_timed(
            [sys.executable, "-c", "raise SystemExit(3)"], tmp_path, log, None, 30
        )
    assert rc == 3


def test_run_timed_kills_group_on_timeout(tmp_path):
    """_run_timed kills grandchildren too when the timeout expires."""
    pid_path = tmp_path / "grandchild.pid"
    script = (
        "import subprocess, sys, time;"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        f"open({str(pid_path)!r}, 'w').write(str(child.pid));"
        "time.sleep(60)"
    )
    started = time.monotonic()
    with (tmp_path / "child.log").open("w") as log:
        rc = worker._run_timed([sys.executable, "-c", script], tmp_path, log, None, 2)
    assert rc == -9
    assert time.monotonic() - started < 20
    grandchild = int(pid_path.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError(f"grandchild {grandchild} still alive after group kill")


from bench_harness.graphrag import smoke


def test_smoke_manifest_exit_reads_exit_field(tmp_path):
    """manifest_exit returns the exit value or None when unavailable."""
    manifest = tmp_path / "manifests/example.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"exit": 3}))
    assert smoke.manifest_exit(manifest) == 3
    manifest.write_text(json.dumps({"exit": 0}))
    assert smoke.manifest_exit(manifest) == 0
    manifest.write_text(json.dumps({"other": 1}))
    assert smoke.manifest_exit(manifest) is None
    assert smoke.manifest_exit(tmp_path / "manifests/missing.json") is None


def test_smoke_verify_run_count_mismatch(tmp_path):
    """verify_run rejects short results and missing files."""
    results = tmp_path / "results/leiden/leiden-downstream-x/local/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    assert (
        smoke.verify_run(
            tmp_path, "Novel-X", expected=3, arm="leiden", variant="leiden-downstream-x"
        )
        is False
    )
    assert (
        smoke.verify_run(
            tmp_path, "Novel-X", expected=1, arm="leiden", variant="leiden-downstream-x"
        )
        is True
    )
    assert (
        smoke.verify_run(
            tmp_path, "Novel-X", results_path=tmp_path / "missing.json", expected=1
        )
        is False
    )


def test_smoke_stage_state_finds_fake_queue_jobs(tmp_path):
    """stage_state reports the directory holding a fake queue job."""
    for state in ("pending", "running", "done", "failed"):
        directory = tmp_path / "queue" / state
        directory.mkdir(parents=True)
        (directory / f"{state}-job.json").write_text(json.dumps({"id": f"{state}-job"}))
    for state in ("pending", "running", "done", "failed"):
        assert smoke.stage_state(tmp_path, f"{state}-job") == state
    assert smoke.stage_state(tmp_path, "absent-job") is None


def test_smoke_verify_extract_arm_and_score_paths(tmp_path):
    """Verify helpers see only the files they are meant to check."""
    extract_dir = tmp_path / "extract-index"
    (extract_dir / "output").mkdir(parents=True)
    assert smoke.verify_extract(tmp_path, index_dir=extract_dir) is False
    for name in ("entities", "relationships", "text_units"):
        (extract_dir / "output" / f"{name}.parquet").write_bytes(b"")
    assert smoke.verify_extract(tmp_path, index_dir=extract_dir) is True
    assert smoke.verify_arm(tmp_path, index_dir=extract_dir) is False
    (extract_dir / "output" / "community_reports.parquet").write_bytes(b"")
    assert smoke.verify_arm(tmp_path, index_dir=extract_dir) is True
    summary = (
        tmp_path
        / "scores/vllm-qwen34b/leiden/leiden-downstream-x/local/Novel-X/summary.json"
    )
    assert (
        smoke.verify_score(
            tmp_path, "Novel-X", arm="leiden", variant="leiden-downstream-x"
        )
        is False
    )
    summary.parent.mkdir(parents=True)
    summary.write_text("{}")
    assert (
        smoke.verify_score(
            tmp_path, "Novel-X", arm="leiden", variant="leiden-downstream-x"
        )
        is True
    )


def stub_gpu_run(monkeypatch, result=None, error=None):
    """Stub subprocess.run for gpu_snapshot with a canned result or error."""

    def fake_run(cmd, **kwargs):
        """Return the canned result or raise the canned error."""
        if error is not None:
            raise error
        return result

    monkeypatch.setattr("subprocess.run", fake_run)


def test_gpu_snapshot_parses_first_line(monkeypatch):
    """gpu_snapshot parses the first nvidia-smi CSV line into floats."""
    seen = []

    def fake_run(cmd, **kwargs):
        """Record the command and return a canned two-GPU listing."""
        seen.append((cmd, kwargs))
        return SimpleNamespace(
            returncode=0, stdout="42, 2048, 55, 100.5\n99, 1, 1, 1\n"
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    assert support.gpu_snapshot() == {
        "util_pct": 42.0,
        "mem_used_mib": 2048.0,
        "temp_c": 55.0,
        "power_w": 100.5,
    }
    assert seen[0][0][0] == "nvidia-smi"
    assert seen[0][1]["timeout"] == 10
    assert seen[0][1]["check"] is False


def test_gpu_snapshot_none_on_nonzero_exit(monkeypatch):
    """gpu_snapshot returns None when nvidia-smi exits nonzero."""
    stub_gpu_run(
        monkeypatch,
        result=SimpleNamespace(returncode=1, stdout="42, 2048, 55, 100.5\n"),
    )
    assert support.gpu_snapshot() is None


def test_gpu_snapshot_none_on_parse_error(monkeypatch):
    """gpu_snapshot returns None on unparsable or empty nvidia-smi output."""
    stub_gpu_run(
        monkeypatch,
        result=SimpleNamespace(returncode=0, stdout="not,numbers,here,x\n"),
    )
    assert support.gpu_snapshot() is None
    stub_gpu_run(monkeypatch, result=SimpleNamespace(returncode=0, stdout=""))
    assert support.gpu_snapshot() is None


def test_gpu_snapshot_none_when_binary_missing(monkeypatch):
    """gpu_snapshot returns None when nvidia-smi is not installed."""
    stub_gpu_run(monkeypatch, error=FileNotFoundError("nvidia-smi"))
    assert support.gpu_snapshot() is None


def test_gpu_snapshot_none_on_timeout(monkeypatch):
    """gpu_snapshot returns None when nvidia-smi times out."""
    stub_gpu_run(
        monkeypatch, error=subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10)
    )
    assert support.gpu_snapshot() is None


def test_run_queries_usage_manifest_records_gpu_snapshots(tmp_path, monkeypatch):
    """The usage manifest carries gpu_before and gpu_after when available."""
    stub_run(monkeypatch, tmp_path, answers=3)
    before = {"util_pct": 10.0, "mem_used_mib": 100.0, "temp_c": 40.0, "power_w": 50.0}
    after = {"util_pct": 90.0, "mem_used_mib": 900.0, "temp_c": 70.0, "power_w": 200.0}
    snapshots = iter([before, after])
    monkeypatch.setattr(stages, "gpu_snapshot", lambda: next(snapshots))
    stages.run_queries(run_args(tmp_path))
    usage = json.loads(
        (
            tmp_path / "manifests/usage-Novel-X-leiden-leiden-downstream-x-global.json"
        ).read_text()
    )
    assert usage["gpu_before"] == before
    assert usage["gpu_after"] == after


def test_run_queries_usage_manifest_omits_missing_gpu_snapshots(tmp_path, monkeypatch):
    """The usage manifest omits GPU keys when no snapshot is available."""
    stub_run(monkeypatch, tmp_path, answers=3)
    monkeypatch.setattr(stages, "gpu_snapshot", lambda: None)
    stages.run_queries(run_args(tmp_path))
    usage = json.loads(
        (
            tmp_path / "manifests/usage-Novel-X-leiden-leiden-downstream-x-global.json"
        ).read_text()
    )
    assert "gpu_before" not in usage
    assert "gpu_after" not in usage


def stub_execute_stage(monkeypatch, tmp_path, snapshots):
    """Stub execute_stage dependencies and return its arguments."""
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    values = iter(snapshots)

    class FakeBackend:
        """Fake served-metrics backend with no metrics endpoint."""

        name = "none"

        def snapshot(self):
            """Return an empty snapshot."""
            return {}

    monkeypatch.setattr(build_stages, "_ensure_server", lambda profile: None)
    monkeypatch.setattr(build_stages, "gpu_snapshot", lambda: next(values))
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
    args = SimpleNamespace(
        work=tmp_path, api_key="test", python="python3", sync_to=None
    )
    return args, index_dir, tmp_path / "manifests/stage.json"


def run_execute_stage(args, index_dir, manifest_path):
    """Run execute_stage against the stubbed arguments."""
    return build_stages.execute_stage(
        args,
        {"profile": "x"},
        "Novel-X",
        "variant-x",
        index_dir,
        manifest_path,
        "extract_graph",
        "standard",
        "stage.log",
    )


def test_execute_stage_manifest_records_gpu_snapshots(tmp_path, monkeypatch):
    """The stage manifest carries gpu_before and gpu_after when available."""
    before = {"util_pct": 10.0, "mem_used_mib": 100.0, "temp_c": 40.0, "power_w": 50.0}
    after = {"util_pct": 90.0, "mem_used_mib": 900.0, "temp_c": 70.0, "power_w": 200.0}
    args, index_dir, manifest_path = stub_execute_stage(
        monkeypatch, tmp_path, [before, after]
    )
    assert run_execute_stage(args, index_dir, manifest_path) == 0
    manifest = json.loads(manifest_path.read_text())
    assert manifest["gpu_before"] == before
    assert manifest["gpu_after"] == after


def test_execute_stage_manifest_omits_missing_gpu_snapshots(tmp_path, monkeypatch):
    """The stage manifest omits GPU keys when no snapshot is available."""
    args, index_dir, manifest_path = stub_execute_stage(
        monkeypatch, tmp_path, [None, None]
    )
    assert run_execute_stage(args, index_dir, manifest_path) == 0
    manifest = json.loads(manifest_path.read_text())
    assert "gpu_before" not in manifest
    assert "gpu_after" not in manifest

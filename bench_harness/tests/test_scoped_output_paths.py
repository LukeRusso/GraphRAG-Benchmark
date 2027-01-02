import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_orchestrate_stages import run_args, stub_run

from bench_harness.graphrag import stages
from bench_harness.graphrag.support import sha256_file


def test_paths_helpers_scoped_and_fail_loud(tmp_path):
    """Path helpers build arm+variant paths and refuse missing scope."""
    from bench_harness.common.paths import (
        legacy_score_out_dir_for,
        results_dir_for,
        score_out_dir_for,
    )

    assert results_dir_for(tmp_path, "leiden-downstream-x", "global") == (
        tmp_path / "results/leiden/leiden-downstream-x/global"
    )
    assert score_out_dir_for(
        tmp_path, "vllm-awq7b", "vdstar-y", "local", "Novel-X"
    ) == (tmp_path / "scores/vllm-awq7b/vdstar/vdstar-y/local/Novel-X")
    assert results_dir_for(tmp_path, "random-seed42", "global") == (
        tmp_path / "results/random/random-seed42/global"
    )
    assert legacy_score_out_dir_for(tmp_path, "vllm-awq7b", "local", "Novel-X") == (
        tmp_path / "scores/vllm-awq7b/local/Novel-X"
    )
    with pytest.raises(SystemExit, match="missing variant"):
        results_dir_for(tmp_path, None, "global")
    with pytest.raises(SystemExit, match="missing variant"):
        results_dir_for(tmp_path, "", "global")
    with pytest.raises(SystemExit, match="missing variant"):
        score_out_dir_for(tmp_path, "vllm-awq7b", None, "local", "Novel-X")
    with pytest.raises(SystemExit, match="unknown arm prefix"):
        results_dir_for(tmp_path, "extract-qwen35llama-abc123", "global")
    with pytest.raises(SystemExit, match="unknown arm prefix"):
        score_out_dir_for(tmp_path, "vllm-awq7b", "unknown-x", "local", "Novel-X")


def test_run_queries_missing_downstream_variant_fails_loud(tmp_path, monkeypatch):
    """No args or job variant fails instead of writing unscoped results."""
    stub_run(monkeypatch, tmp_path, answers=3)
    args = run_args(tmp_path)
    args.variant = None
    with pytest.raises(SystemExit, match="missing downstream query variant"):
        stages.run_queries(args)


def test_run_queries_sweep_leaves_other_variant_and_arm_pairs(tmp_path, monkeypatch):
    """Sweeping one scoped pair leaves other variant and arm pairs intact."""
    stub_run(monkeypatch, tmp_path, answers=3)
    target_dir = tmp_path / "results/leiden/leiden-downstream-x/global"
    target_dir.mkdir(parents=True)
    (target_dir / "Novel-X.json").write_text(
        json.dumps([{"id": str(i)} for i in range(3)])
    )
    (target_dir / "Novel-X.sidecar.jsonl").write_text(
        "".join(json.dumps({"id": str(i)}) + "\n" for i in range(3))
    )
    other_variant_dir = tmp_path / "results/leiden/leiden-other/global"
    other_variant_dir.mkdir(parents=True)
    other_variant_dir.joinpath("Novel-X.json").write_text('[{"id": "keep-v"}]')
    other_variant_dir.joinpath("Novel-X.sidecar.jsonl").write_text('{"id": "keep-v"}\n')
    other_arm_dir = tmp_path / "results/vdstar/leiden-downstream-x/global"
    other_arm_dir.mkdir(parents=True)
    other_arm_dir.joinpath("Novel-X.json").write_text('[{"id": "keep-a"}]')
    other_arm_dir.joinpath("Novel-X.sidecar.jsonl").write_text('{"id": "keep-a"}\n')
    stages.run_queries(run_args(tmp_path))
    assert (target_dir / "Novel-X.sidecar.seen").read_text() == "False"
    assert (
        other_variant_dir.joinpath("Novel-X.json").read_text() == '[{"id": "keep-v"}]'
    )
    assert (
        other_variant_dir.joinpath("Novel-X.sidecar.jsonl").read_text()
        == '{"id": "keep-v"}\n'
    )
    assert other_arm_dir.joinpath("Novel-X.json").read_text() == '[{"id": "keep-a"}]'
    assert (
        other_arm_dir.joinpath("Novel-X.sidecar.jsonl").read_text()
        == '{"id": "keep-a"}\n'
    )


def legacy_score_fixture(tmp_path, provenance):
    """Return score dirs, results path, and legacy summary for skip tests."""
    new_dir = tmp_path / "scores/judge/leiden/leiden-downstream-x/global/Novel-X"
    legacy_dir = tmp_path / "scores/judge/global/Novel-X"
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps([{"id": "0"}]))
    legacy_summary = legacy_dir / "summary.json"
    legacy_summary.parent.mkdir(parents=True)
    legacy_summary.write_text("{}")
    if provenance is not None:
        provenance_text = (
            provenance if isinstance(provenance, str) else json.dumps(provenance)
        )
        (legacy_dir / "provenance.json").write_text(provenance_text)
    return new_dir, legacy_dir, results_path, legacy_summary


def test_existing_score_summary_honours_legacy(tmp_path):
    """The skip decision prefers a new summary, then honours a legacy one."""
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps([{"id": "0"}]))
    new_dir = tmp_path / "scores/judge/leiden/leiden-downstream-x/global/Novel-X"
    legacy_dir = tmp_path / "scores/judge/global/Novel-X"
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path) is None
    )
    legacy_summary = legacy_dir / "summary.json"
    legacy_summary.parent.mkdir(parents=True)
    legacy_summary.write_text("{}")
    (legacy_dir / "provenance.json").write_text(
        json.dumps({"results_sha256": sha256_file(results_path)})
    )
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path)
        == legacy_summary
    )
    new_summary = new_dir / "summary.json"
    new_summary.parent.mkdir(parents=True)
    new_summary.write_text("{}")
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path)
        == new_summary
    )
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, True, results_path) is None
    )


def test_existing_score_summary_legacy_without_provenance_returns_none(tmp_path):
    """A legacy summary without provenance does not skip scoring."""
    new_dir, legacy_dir, results_path, _legacy_summary = legacy_score_fixture(
        tmp_path, None
    )
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path) is None
    )


def test_existing_score_summary_legacy_mismatched_results_sha_returns_none(tmp_path):
    """A legacy summary for other results does not skip the new arm."""
    new_dir, legacy_dir, results_path, _legacy_summary = legacy_score_fixture(
        tmp_path, {"results_sha256": "0" * 64}
    )
    assert sha256_file(results_path) != "0" * 64
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path) is None
    )


def test_existing_score_summary_legacy_corrupt_provenance_returns_none(tmp_path):
    """A legacy summary with corrupt provenance does not skip scoring."""
    new_dir, legacy_dir, results_path, _legacy_summary = legacy_score_fixture(
        tmp_path, "not json"
    )
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path) is None
    )


def test_existing_score_summary_legacy_accepts_results_sha_fallback(tmp_path):
    """A legacy summary with the fallback provenance key can skip scoring."""
    new_dir, legacy_dir, results_path, legacy_summary = legacy_score_fixture(
        tmp_path, None
    )
    (legacy_dir / "provenance.json").write_text(
        json.dumps({"results_sha": sha256_file(results_path)})
    )
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path)
        == legacy_summary
    )


def test_existing_score_summary_new_summary_skips_regardless_of_legacy(tmp_path):
    """A new summary skips scoring regardless of legacy provenance."""
    new_dir, legacy_dir, results_path, _legacy_summary = legacy_score_fixture(
        tmp_path, {"results_sha256": "0" * 64}
    )
    new_summary = new_dir / "summary.json"
    new_summary.parent.mkdir(parents=True)
    new_summary.write_text("{}")
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path)
        == new_summary
    )
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, True, results_path) is None
    )


def test_existing_score_summary_skip_decision_leaves_files_byte_identical(tmp_path):
    """The skip decision only reads legacy and results fixture files."""
    new_dir, legacy_dir, results_path, legacy_summary = legacy_score_fixture(
        tmp_path, None
    )
    (legacy_dir / "provenance.json").write_text(
        json.dumps({"results_sha256": sha256_file(results_path)})
    )
    watched_paths = [legacy_summary, legacy_dir / "provenance.json", results_path]
    hashes_before = {path: sha256_file(path) for path in watched_paths}
    contents_before = {path: path.read_bytes() for path in watched_paths}
    assert (
        stages._existing_score_summary(new_dir, legacy_dir, False, results_path)
        == legacy_summary
    )
    assert {path: sha256_file(path) for path in watched_paths} == hashes_before
    assert {path: path.read_bytes() for path in watched_paths} == contents_before
    assert not (new_dir / "summary.json").exists()


def score_args(tmp_path):
    """Return minimal run_score arguments rooted at a temporary work dir."""
    return SimpleNamespace(
        work=tmp_path,
        bench_root=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        mode="global",
        arm="leiden",
        variant="leiden-downstream-x",
        api_key="test",
        bench_python="python3",
        judge_label="vllm-awq7b",
        judge_mode="API",
        judge_model="judge-model",
        base_url="http://127.0.0.1:8000/v1",
        timeout=300,
        max_concurrent=2,
        force=False,
        dry_run=False,
        sync_to=None,
        index_entry_id="entry-index-1",
        query_entry_id="entry-query-1",
    )


def test_run_score_skip_honours_legacy_summary(tmp_path, monkeypatch):
    """A legacy summary skips scoring with provenance at the legacy path."""
    from bench_harness.common import records

    stub_run(monkeypatch, tmp_path, answers=3)

    def fail_run(cmd, **kwargs):
        """Fail when the score wrapper is invoked despite a legacy skip."""
        raise AssertionError(f"score wrapper invoked: {cmd}")

    monkeypatch.setattr("subprocess.run", fail_run)
    results = tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    legacy_summary = tmp_path / "scores/vllm-awq7b/global/Novel-X/summary.json"
    legacy_summary.parent.mkdir(parents=True)
    legacy_summary.write_text("{}")
    legacy_provenance = legacy_summary.parent / "provenance.json"
    legacy_provenance.write_text(json.dumps({"results_sha256": sha256_file(results)}))
    watched_paths = [results, legacy_summary, legacy_provenance]
    hashes_before = {path: sha256_file(path) for path in watched_paths}
    stages.run_score(score_args(tmp_path))
    assert {path: sha256_file(path) for path in watched_paths} == hashes_before
    new_summary = (
        tmp_path
        / "scores/vllm-awq7b/leiden/leiden-downstream-x/global/Novel-X/summary.json"
    )
    assert not new_summary.exists()
    score_records = [
        record
        for record in records.read_records(tmp_path)
        if record.get("kind") == "score" and record.get("action") == "stage_completed"
    ]
    assert len(score_records) == 1
    assert score_records[0]["manifest_path"] == (
        "scores/vllm-awq7b/global/Novel-X/summary.json"
    )
    assert score_records[0]["path"] == "scores/vllm-awq7b/global/Novel-X/summary.json"
    assert score_records[0]["exit_code"] == 0
    assert score_records[0]["elapsed_s"] == 0
    assert score_records[0]["detail"]["query_variant"] == "leiden-downstream-x"


def test_run_score_legacy_mismatched_results_sha_scores_new_dir(tmp_path, monkeypatch):
    """A legacy summary for other results scores into the new scoped dir."""
    from bench_harness.common import records

    stub_run(monkeypatch, tmp_path, answers=3)
    results = tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    legacy_summary = tmp_path / "scores/vllm-awq7b/global/Novel-X/summary.json"
    legacy_summary.parent.mkdir(parents=True)
    legacy_summary.write_text("{}")
    legacy_provenance = legacy_summary.parent / "provenance.json"
    legacy_provenance.write_text(json.dumps({"results_sha256": "0" * 64}))
    watched_paths = [results, legacy_summary, legacy_provenance]
    hashes_before = {path: sha256_file(path) for path in watched_paths}
    (tmp_path / "logs").mkdir(parents=True)
    invoked_cmds = []

    def fake_run(cmd, **kwargs):
        """Record the wrapper call and write a new scoped summary."""
        invoked_cmds.append(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stages, "_ensure_server", lambda profile: None)
    monkeypatch.setattr("subprocess.run", fake_run)
    stages.run_score(score_args(tmp_path))
    assert len(invoked_cmds) == 1
    assert {path: sha256_file(path) for path in watched_paths} == hashes_before
    new_summary = (
        tmp_path
        / "scores/vllm-awq7b/leiden/leiden-downstream-x/global/Novel-X/summary.json"
    )
    assert new_summary.exists()
    score_records = [
        record
        for record in records.read_records(tmp_path)
        if record.get("kind") == "score" and record.get("action") == "stage_completed"
    ]
    assert len(score_records) == 1
    assert score_records[0]["manifest_path"] == (
        "scores/vllm-awq7b/leiden/leiden-downstream-x/global/Novel-X/summary.json"
    )
    assert score_records[0]["path"] == (
        "scores/vllm-awq7b/leiden/leiden-downstream-x/global/Novel-X"
    )


def _append_query_record(tmp_path, output_sha256):
    """Append the pinned query record for score_args to the tmp ledger."""
    from bench_harness.common import ledger

    ledger.append_entry(
        tmp_path,
        {
            "kind": "query",
            "corpus": "Novel-X",
            "arm": "leiden",
            "profile": "x",
            "variant": "leiden-downstream-x",
            "settings_sha256": "a" * 64,
            "extract_identity": "b" * 64,
            "entry_id": "entry-query-1",
            "path": "results/leiden/leiden-downstream-x/global/Novel-X.json",
            "exit_code": 0,
            "output_sha256": output_sha256,
        },
    )


def test_run_score_refuses_mismatched_query_output(tmp_path, monkeypatch):
    """A pinned query record whose output hash differs fails before scoring."""
    stub_run(monkeypatch, tmp_path, answers=3)
    results = tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    _append_query_record(tmp_path, "0" * 64)

    def fail_run(cmd, **kwargs):
        """Fail when scoring starts despite the output mismatch."""
        raise AssertionError(f"score wrapper invoked: {cmd}")

    monkeypatch.setattr("subprocess.run", fail_run)
    with pytest.raises(SystemExit, match="identity output mismatch"):
        stages.run_score(score_args(tmp_path))


def test_run_score_accepts_matching_query_output(tmp_path, monkeypatch):
    """A pinned query record whose output hash matches scores normally."""
    from bench_harness.graphrag.variants import identity_output_sha256_for

    stub_run(monkeypatch, tmp_path, answers=3)
    results = tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    _append_query_record(tmp_path, identity_output_sha256_for("query", results))
    (tmp_path / "logs").mkdir(parents=True)
    invoked_cmds = []

    def fake_run(cmd, **kwargs):
        """Record the wrapper call and write a scoped summary."""
        invoked_cmds.append(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stages, "_ensure_server", lambda profile: None)
    monkeypatch.setattr("subprocess.run", fake_run)
    stages.run_score(score_args(tmp_path))
    assert len(invoked_cmds) == 1


def test_stale_sidecars_scoped_arm_variant_path(tmp_path):
    """A scoped query job's sidecar is looked up under arm and variant."""
    from bench_harness.common import watchdog

    directory = tmp_path / "queue/running"
    directory.mkdir(parents=True)
    job = {
        "id": "query-Novel-X-global-leiden-leiden-downstream-x",
        "profile": "qwen34b",
        "kind": "query",
        "corpus": "Novel-X",
        "variant": "leiden-downstream-x",
        "params": {"mode": "global", "arm": "leiden"},
    }
    Path(directory / f"{job['id']}.json").write_text(json.dumps(job))
    sidecar = (
        tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.sidecar.jsonl"
    )
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}\n")
    now = 1_700_000_000.0
    os.utime(sidecar, (now - 7200, now - 7200))
    assert watchdog.stale_sidecars(tmp_path, now_ts=now) == [sidecar]


def test_artifact_name_helpers_scoped_and_fail_loud():
    """Artifact name helpers build arm+variant names and refuse missing scope."""
    from bench_harness.common.paths import (
        extract_complete_name,
        query_complete_name,
        score_log_name,
        usage_manifest_name,
    )

    assert usage_manifest_name("Novel-X", "leiden-downstream-x", "global") == (
        "usage-Novel-X-leiden-leiden-downstream-x-global.json"
    )
    assert query_complete_name("leiden-downstream-x", "global") == (
        "query-complete-leiden-leiden-downstream-x-global.json"
    )
    assert extract_complete_name("extract-qwen35llama-abc123") == (
        "extract-complete-extract-qwen35llama-abc123.json"
    )
    assert score_log_name("Novel-X", "vdstar-y", "local") == (
        "score-Novel-X-vdstar-vdstar-y-local.log"
    )
    assert query_complete_name("random-seed42", "local") == (
        "query-complete-random-random-seed42-local.json"
    )
    assert score_log_name("Novel-X", "random-seed42", "local") == (
        "score-Novel-X-random-random-seed42-local.log"
    )
    with pytest.raises(SystemExit, match="missing corpus"):
        usage_manifest_name(None, "leiden-downstream-x", "global")
    with pytest.raises(SystemExit, match="missing variant"):
        usage_manifest_name("Novel-X", None, "global")
    with pytest.raises(SystemExit, match="missing variant"):
        usage_manifest_name("Novel-X", "", "global")
    with pytest.raises(SystemExit, match="missing mode"):
        usage_manifest_name("Novel-X", "leiden-downstream-x", None)
    with pytest.raises(SystemExit, match="missing variant"):
        query_complete_name(None, "global")
    with pytest.raises(SystemExit, match="missing mode"):
        query_complete_name("leiden-downstream-x", "")
    with pytest.raises(SystemExit, match="missing variant"):
        extract_complete_name(None)
    with pytest.raises(SystemExit, match="missing variant"):
        score_log_name("Novel-X", "", "local")
    with pytest.raises(SystemExit, match="missing variant"):
        score_log_name("Novel-X", None, "local")
    with pytest.raises(SystemExit, match="unknown arm prefix"):
        usage_manifest_name("Novel-X", "unknown-x", "global")
    with pytest.raises(SystemExit, match="unknown arm prefix"):
        query_complete_name("extract-qwen35llama-abc123", "global")


def test_run_queries_writes_scoped_usage_and_query_complete(tmp_path, monkeypatch):
    """Query writes usage and query-complete under scoped names only."""
    stub_run(monkeypatch, tmp_path, answers=3)
    stages.run_queries(run_args(tmp_path))
    usage_path = (
        tmp_path / "manifests/usage-Novel-X-leiden-leiden-downstream-x-global.json"
    )
    assert usage_path.exists()
    assert not (tmp_path / "manifests/usage-Novel-X-global.json").exists()
    marker_path = (
        tmp_path / "manifests/query-complete-leiden-leiden-downstream-x-global.json"
    )
    assert json.loads(marker_path.read_text()) == {
        "mode": "global",
        "variant": "leiden-downstream-x",
    }
    assert not (tmp_path / "manifests/query-complete-global.json").exists()


def test_run_score_writes_scoped_score_log(tmp_path, monkeypatch):
    """Score writes its log under the corpus, arm, variant, and mode name."""
    stub_run(monkeypatch, tmp_path, answers=3)
    results = tmp_path / "results/leiden/leiden-downstream-x/global/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    (tmp_path / "logs").mkdir(parents=True)

    def fake_run(cmd, **kwargs):
        """Return a successful score wrapper exit without scoring."""
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stages, "_ensure_server", lambda profile: None)
    monkeypatch.setattr("subprocess.run", fake_run)
    stages.run_score(score_args(tmp_path))
    log_path = tmp_path / "logs/score-Novel-X-leiden-leiden-downstream-x-global.log"
    assert log_path.exists()
    assert not (tmp_path / "logs/score-Novel-X-global.log").exists()

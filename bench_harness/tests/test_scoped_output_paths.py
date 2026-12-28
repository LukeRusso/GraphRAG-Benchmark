import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_orchestrate_stages import run_args, stub_run

from bench_harness.graphrag import stages


def test_paths_helpers_scoped_and_fail_loud(tmp_path):
    """Path helpers build arm+variant paths and refuse missing scope."""
    from bench_harness.common.paths import (
        legacy_score_out_dir_for,
        results_dir_for,
        score_out_dir_for,
    )

    assert results_dir_for(tmp_path, "leiden", "leiden-downstream-x", "global") == (
        tmp_path / "results/leiden/leiden-downstream-x/global"
    )
    assert score_out_dir_for(
        tmp_path, "vllm-awq7b", "vdstar", "vdstar-y", "local", "Novel-X"
    ) == (tmp_path / "scores/vllm-awq7b/vdstar/vdstar-y/local/Novel-X")
    assert legacy_score_out_dir_for(tmp_path, "vllm-awq7b", "local", "Novel-X") == (
        tmp_path / "scores/vllm-awq7b/local/Novel-X"
    )
    with pytest.raises(SystemExit, match="missing arm"):
        results_dir_for(tmp_path, None, "leiden-downstream-x", "global")
    with pytest.raises(SystemExit, match="missing variant"):
        results_dir_for(tmp_path, "leiden", "", "global")
    with pytest.raises(SystemExit, match="missing arm"):
        score_out_dir_for(tmp_path, "vllm-awq7b", None, "vdstar-y", "local", "Novel-X")
    with pytest.raises(SystemExit, match="missing variant"):
        score_out_dir_for(tmp_path, "vllm-awq7b", "vdstar", None, "local", "Novel-X")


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


def test_existing_score_summary_honours_legacy(tmp_path):
    """The skip decision prefers a new summary, then honours a legacy one."""
    new_dir = tmp_path / "scores/judge/leiden/leiden-downstream-x/global/Novel-X"
    legacy_dir = tmp_path / "scores/judge/global/Novel-X"
    assert stages._existing_score_summary(new_dir, legacy_dir, False) is None
    legacy_summary = legacy_dir / "summary.json"
    legacy_summary.parent.mkdir(parents=True)
    legacy_summary.write_text("{}")
    assert stages._existing_score_summary(new_dir, legacy_dir, False) == legacy_summary
    new_summary = new_dir / "summary.json"
    new_summary.parent.mkdir(parents=True)
    new_summary.write_text("{}")
    assert stages._existing_score_summary(new_dir, legacy_dir, False) == new_summary
    assert stages._existing_score_summary(new_dir, legacy_dir, True) is None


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
    stages.run_score(score_args(tmp_path))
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

    assert usage_manifest_name(
        "Novel-X", "leiden", "leiden-downstream-x", "global"
    ) == ("usage-Novel-X-leiden-leiden-downstream-x-global.json")
    assert query_complete_name("leiden", "leiden-downstream-x", "global") == (
        "query-complete-leiden-leiden-downstream-x-global.json"
    )
    assert extract_complete_name("extract-qwen35llama-abc123") == (
        "extract-complete-extract-qwen35llama-abc123.json"
    )
    assert score_log_name("Novel-X", "vdstar", "vdstar-y", "local") == (
        "score-Novel-X-vdstar-vdstar-y-local.log"
    )
    with pytest.raises(SystemExit, match="missing corpus"):
        usage_manifest_name(None, "leiden", "leiden-downstream-x", "global")
    with pytest.raises(SystemExit, match="missing arm"):
        usage_manifest_name("Novel-X", None, "leiden-downstream-x", "global")
    with pytest.raises(SystemExit, match="missing variant"):
        usage_manifest_name("Novel-X", "leiden", "", "global")
    with pytest.raises(SystemExit, match="missing mode"):
        usage_manifest_name("Novel-X", "leiden", "leiden-downstream-x", None)
    with pytest.raises(SystemExit, match="missing arm"):
        query_complete_name(None, "leiden-downstream-x", "global")
    with pytest.raises(SystemExit, match="missing variant"):
        query_complete_name("leiden", None, "global")
    with pytest.raises(SystemExit, match="missing mode"):
        query_complete_name("leiden", "leiden-downstream-x", "")
    with pytest.raises(SystemExit, match="missing variant"):
        extract_complete_name(None)
    with pytest.raises(SystemExit, match="missing arm"):
        score_log_name("Novel-X", "", "vdstar-y", "local")
    with pytest.raises(SystemExit, match="missing variant"):
        score_log_name("Novel-X", "vdstar", None, "local")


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

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench_harness.graphrag import build_stages, stages, variants, worker


def test_frozen_extract_variant_prefers_manifest(tmp_path):
    """The extract-complete manifest wins over the profile derivation."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "extract-complete.json").write_text(
        json.dumps({"variant": "extract-frozen-12345678"})
    )
    assert variants.frozen_extract_variant(tmp_path, {}) == "extract-frozen-12345678"


def test_frozen_extract_variant_falls_back_without_manifest(tmp_path, monkeypatch):
    """Without a manifest, the profile's own extract variant is used."""
    monkeypatch.setattr(
        variants,
        "extract_settings_for",
        lambda profile, metrics_dir, **kwargs: (None, "extract-profile-99999999"),
    )
    assert variants.frozen_extract_variant(tmp_path, {}) == "extract-profile-99999999"


def arm_args(tmp_path):
    """Return minimal run_build_communities arguments rooted at a temporary work dir."""
    return SimpleNamespace(
        work=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        arm="leiden",
        dry_run=False,
        sync_to=None,
    )


def stub_arm(monkeypatch, stage_exit):
    """Stub run_build_communities dependencies so execute_stage returns stage_exit."""
    monkeypatch.setattr(
        build_stages, "load_profile", lambda path, runtime=None: {"profile": "qwen34b"}
    )
    monkeypatch.setattr(
        variants,
        "extract_settings_for",
        lambda profile, metrics_dir, **kwargs: (None, "extract-frozen-12345678"),
    )
    monkeypatch.setattr(
        build_stages,
        "downstream_variant_for",
        lambda profile, arm, variant, **kwargs: "leiden-deadbeef",
    )
    monkeypatch.setattr(
        build_stages,
        "downstream_settings_for",
        lambda profile, arm, extract_dir, extract_variant, metrics_dir, **kwargs: (
            "settings: {}",
            "leiden-deadbeef",
        ),
    )
    monkeypatch.setattr(build_stages, "execute_stage", lambda *a, **k: stage_exit)


def test_run_build_communities_exits_nonzero_on_stage_failure(tmp_path, monkeypatch):
    """A failed stage makes run_build_communities exit 1 without writing build_communities-complete."""
    stub_arm(monkeypatch, 1)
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
        api_key="test",
        python="python3",
    )


def stub_run(monkeypatch, tmp_path, answers):
    """Stub run_queries dependencies so the fake runner writes `answers` records."""
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"source": "Novel-X"}] * 3))
    index_dir = tmp_path / "indexes/Novel-X/leiden-x/output"
    index_dir.mkdir(parents=True)
    (index_dir / "community_reports.parquet").write_bytes(b"")
    monkeypatch.setattr(
        stages, "load_profile", lambda path, runtime=None: {"profile": "x", "roles": {}}
    )
    monkeypatch.setattr(
        stages,
        "variant_for",
        lambda profile, arm, corpus, work, runtime=None: "leiden-x",
    )
    monkeypatch.setattr(stages, "questions_file", lambda bench_root, corpus: questions)

    def fake_run(cmd, **kwargs):
        results = cmd[cmd.index("--results") + 1]
        Path(results).write_text(json.dumps([{"id": str(i)} for i in range(answers)]))
        sidecar_seen = cmd[cmd.index("--sidecar") + 1]
        Path(sidecar_seen).with_suffix(".seen").write_text(
            str(Path(sidecar_seen).exists())
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)


def test_run_queries_incomplete_results_retry(tmp_path, monkeypatch):
    """A short results file is cleared and run_queries exits 1 for a retry."""
    stub_run(monkeypatch, tmp_path, answers=1)
    sidecar = tmp_path / "results/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}\n")
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(run_args(tmp_path))
    assert raised.value.code == 1
    assert not (tmp_path / "results/global/Novel-X.json").exists()
    assert not sidecar.exists()
    assert not (tmp_path / "manifests/query-complete-global.json").exists()


def test_run_queries_complete_results_pass(tmp_path, monkeypatch):
    """A full results file lets run_queries finish and write run-complete."""
    stub_run(monkeypatch, tmp_path, answers=3)
    stages.run_queries(run_args(tmp_path))
    results = json.loads((tmp_path / "results/global/Novel-X.json").read_text())
    assert len(results) == 3
    assert (tmp_path / "manifests/query-complete-global.json").exists()


def test_run_queries_sweeps_inconsistent_sidecar(tmp_path, monkeypatch):
    """A sidecar ahead of results is cleared before the runner starts."""
    stub_run(monkeypatch, tmp_path, answers=3)
    sidecar = tmp_path / "results/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({"id": "0"}) + "\n" + json.dumps({"id": "1"}) + "\n")
    stages.run_queries(run_args(tmp_path))
    seen = (tmp_path / "results/global/Novel-X.sidecar.seen").read_text()
    assert seen == "False"


def test_run_queries_keeps_consistent_sidecar(tmp_path, monkeypatch):
    """Matching sidecar and results survive the pre-run sweep."""
    stub_run(monkeypatch, tmp_path, answers=3)
    results_dir = tmp_path / "results/global"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "Novel-X.json").write_text(
        json.dumps([{"id": str(i)} for i in range(3)])
    )
    (results_dir / "Novel-X.sidecar.jsonl").write_text(
        "".join(json.dumps({"id": str(i)}) + "\n" for i in range(3))
    )
    stages.run_queries(run_args(tmp_path))
    seen = (results_dir / "Novel-X.sidecar.seen").read_text()
    assert seen == "True"


def test_run_build_communities_success_writes_complete(tmp_path, monkeypatch):
    """A successful stage lets run_build_communities finish and write build_communities-complete."""
    stub_arm(monkeypatch, 0)
    build_stages.run_build_communities(arm_args(tmp_path))
    complete = json.loads(
        (tmp_path / "manifests/build_communities-complete.json").read_text()
    )
    assert complete == {"variant": "leiden-deadbeef", "arm": "leiden"}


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
    results = tmp_path / "results/local/Novel-X.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps([{"id": "0"}]))
    assert smoke.verify_run(tmp_path, "Novel-X", expected=3) is False
    assert smoke.verify_run(tmp_path, "Novel-X", expected=1) is True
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
    summary = tmp_path / "scores/vllm-qwen34b/local/Novel-X/summary.json"
    assert smoke.verify_score(tmp_path, "Novel-X") is False
    summary.parent.mkdir(parents=True)
    summary.write_text("{}")
    assert smoke.verify_score(tmp_path, "Novel-X") is True

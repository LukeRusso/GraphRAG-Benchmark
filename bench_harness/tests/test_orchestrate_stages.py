import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench_harness.graphrag import orchestrate


def test_frozen_extract_variant_prefers_manifest(tmp_path):
    """The extract-complete manifest wins over the profile derivation."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "extract-complete.json").write_text(
        json.dumps({"variant": "extract-frozen-12345678"})
    )
    assert orchestrate.frozen_extract_variant(tmp_path, {}) == "extract-frozen-12345678"


def test_frozen_extract_variant_falls_back_without_manifest(tmp_path, monkeypatch):
    """Without a manifest, the profile's own extract variant is used."""
    monkeypatch.setattr(
        orchestrate,
        "extract_settings_for",
        lambda profile, metrics_dir: (None, "extract-profile-99999999"),
    )
    assert (
        orchestrate.frozen_extract_variant(tmp_path, {}) == "extract-profile-99999999"
    )


def arm_args(tmp_path):
    """Return minimal cmd_arm arguments rooted at a temporary work dir."""
    return SimpleNamespace(
        work=tmp_path,
        profile=tmp_path / "profile.yaml",
        only="Novel-X",
        arm="leiden",
        dry_run=False,
        sync_to=None,
    )


def stub_arm(monkeypatch, stage_exit):
    """Stub cmd_arm dependencies so execute_stage returns stage_exit."""
    monkeypatch.setattr(
        orchestrate, "load_profile", lambda path: {"profile": "qwen34b"}
    )
    monkeypatch.setattr(
        orchestrate,
        "extract_settings_for",
        lambda profile, metrics_dir: (None, "extract-frozen-12345678"),
    )
    monkeypatch.setattr(
        orchestrate,
        "downstream_variant_for",
        lambda profile, arm, variant: "leiden-deadbeef",
    )
    monkeypatch.setattr(
        orchestrate,
        "downstream_settings_for",
        lambda profile, arm, extract_dir, extract_variant, metrics_dir: (
            "settings: {}",
            "leiden-deadbeef",
        ),
    )
    monkeypatch.setattr(orchestrate, "execute_stage", lambda *a, **k: stage_exit)


def test_cmd_arm_exits_nonzero_on_stage_failure(tmp_path, monkeypatch):
    """A failed stage makes cmd_arm exit 1 without writing arm-complete."""
    stub_arm(monkeypatch, 1)
    with pytest.raises(SystemExit) as raised:
        orchestrate.cmd_arm(arm_args(tmp_path))
    assert raised.value.code == 1
    assert not (tmp_path / "manifests/arm-complete.json").exists()


def run_args(tmp_path):
    """Return minimal cmd_run arguments rooted at a temporary work dir."""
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
    """Stub cmd_run dependencies so the fake runner writes `answers` records."""
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"source": "Novel-X"}] * 3))
    index_dir = tmp_path / "indexes/Novel-X/leiden-x/output"
    index_dir.mkdir(parents=True)
    (index_dir / "community_reports.parquet").write_bytes(b"")
    monkeypatch.setattr(
        orchestrate, "load_profile", lambda path: {"profile": "x", "roles": {}}
    )
    monkeypatch.setattr(
        orchestrate, "variant_for", lambda profile, arm, work: "leiden-x"
    )
    monkeypatch.setattr(
        orchestrate, "questions_file", lambda bench_root, corpus: questions
    )

    def fake_run(cmd, **kwargs):
        results = cmd[cmd.index("--results") + 1]
        Path(results).write_text(json.dumps([{"id": str(i)} for i in range(answers)]))
        sidecar_seen = cmd[cmd.index("--sidecar") + 1]
        Path(sidecar_seen).with_suffix(".seen").write_text(
            str(Path(sidecar_seen).exists())
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)


def test_cmd_run_incomplete_results_retry(tmp_path, monkeypatch):
    """A short results file is cleared and cmd_run exits 1 for a retry."""
    stub_run(monkeypatch, tmp_path, answers=1)
    sidecar = tmp_path / "results/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text("{}\n")
    with pytest.raises(SystemExit) as raised:
        orchestrate.cmd_run(run_args(tmp_path))
    assert raised.value.code == 1
    assert not (tmp_path / "results/global/Novel-X.json").exists()
    assert not sidecar.exists()
    assert not (tmp_path / "manifests/run-complete-global.json").exists()


def test_cmd_run_complete_results_pass(tmp_path, monkeypatch):
    """A full results file lets cmd_run finish and write run-complete."""
    stub_run(monkeypatch, tmp_path, answers=3)
    orchestrate.cmd_run(run_args(tmp_path))
    results = json.loads((tmp_path / "results/global/Novel-X.json").read_text())
    assert len(results) == 3
    assert (tmp_path / "manifests/run-complete-global.json").exists()


def test_cmd_run_sweeps_inconsistent_sidecar(tmp_path, monkeypatch):
    """A sidecar ahead of results is cleared before the runner starts."""
    stub_run(monkeypatch, tmp_path, answers=3)
    sidecar = tmp_path / "results/global/Novel-X.sidecar.jsonl"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps({"id": "0"}) + "\n" + json.dumps({"id": "1"}) + "\n")
    orchestrate.cmd_run(run_args(tmp_path))
    seen = (tmp_path / "results/global/Novel-X.sidecar.seen").read_text()
    assert seen == "False"


def test_cmd_run_keeps_consistent_sidecar(tmp_path, monkeypatch):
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
    orchestrate.cmd_run(run_args(tmp_path))
    seen = (results_dir / "Novel-X.sidecar.seen").read_text()
    assert seen == "True"


def test_cmd_arm_success_writes_complete(tmp_path, monkeypatch):
    """A successful stage lets cmd_arm finish and write arm-complete."""
    stub_arm(monkeypatch, 0)
    orchestrate.cmd_arm(arm_args(tmp_path))
    complete = json.loads((tmp_path / "manifests/arm-complete.json").read_text())
    assert complete == {"variant": "leiden-deadbeef", "arm": "leiden"}


def test_run_timed_returns_exit_code(tmp_path):
    """_run_timed returns the child exit code."""
    log_path = tmp_path / "child.log"
    with log_path.open("w") as log:
        rc = orchestrate._run_timed(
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
        rc = orchestrate._run_timed(
            [sys.executable, "-c", script], tmp_path, log, None, 2
        )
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

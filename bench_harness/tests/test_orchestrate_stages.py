import json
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


def test_cmd_arm_success_writes_complete(tmp_path, monkeypatch):
    """A successful stage lets cmd_arm finish and write arm-complete."""
    stub_arm(monkeypatch, 0)
    orchestrate.cmd_arm(arm_args(tmp_path))
    complete = json.loads((tmp_path / "manifests/arm-complete.json").read_text())
    assert complete == {"variant": "leiden-deadbeef", "arm": "leiden"}

from pathlib import Path

import pytest
import yaml

from bench_harness.common import watchdog
from bench_harness.common.runtime import RuntimeConfig, load_runtime, substitute
from bench_harness.graphrag.profile_settings import extract_graph_settings
from bench_harness.graphrag.support import load_profile
from bench_harness.graphrag.variants import (
    downstream_variant,
    extract_identity_for_settings,
)

PROFILES = Path("bench_harness/graphrag/profiles")


def make_runtime(**overrides):
    """Return a complete runtime with deterministic fake values."""
    values = {
        "bind_host": "192.0.2.10",
        "bench_work": "/bench-work",
        "work": "/bench-work/work",
        "bench_root": "/bench-root",
        "python": "/bench-work/python",
        "bench_python": "/bench-work/bench-python",
    }
    values.update(overrides)
    return RuntimeConfig(**values)


def full_runtime_dict(**overrides):
    """Return a complete runtime mapping with deterministic fake values."""
    values = {
        "bind_host": "192.0.2.10",
        "bench_work": "/bench-work",
        "work": "/bench-work/work",
        "bench_root": "/bench-root",
        "python": "/bench-work/python",
        "bench_python": "/bench-work/bench-python",
    }
    values.update(overrides)
    return values


def test_runtime_config_requires_all_fields():
    """RuntimeConfig carries exactly the values it is constructed with."""
    runtime = make_runtime()
    assert runtime.bind_host == "192.0.2.10"
    assert runtime.work == "/bench-work/work"
    assert runtime.bench_root == "/bench-root"
    assert runtime.python == "/bench-work/python"
    with pytest.raises(TypeError):
        RuntimeConfig()


def test_load_runtime_explicit_path(tmp_path):
    """An explicit runtime path loads every field and ignores unknown keys."""
    source = tmp_path / "runtime.yaml"
    source.write_text(yaml.safe_dump(full_runtime_dict(unknown_key="value")))
    runtime = load_runtime(source)
    assert runtime == make_runtime()


def test_load_runtime_missing_key_names_key(tmp_path):
    """A runtime file missing a required key raises ValueError naming it."""
    source = tmp_path / "runtime.yaml"
    values = full_runtime_dict()
    del values["bind_host"]
    source.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="bind_host"):
        load_runtime(source)


def test_load_runtime_env_missing_file_raises(monkeypatch, tmp_path):
    """A BENCH_RUNTIME pointing at a missing file raises FileNotFoundError."""
    monkeypatch.setenv("BENCH_RUNTIME", str(tmp_path / "absent.yaml"))
    with pytest.raises(FileNotFoundError, match="BENCH_RUNTIME"):
        load_runtime()


def test_load_runtime_explicit_missing_file_raises(tmp_path):
    """An explicit missing runtime path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="runtime.yaml.example"):
        load_runtime(tmp_path / "absent.yaml")


def test_substitute_recurses_and_keeps_unknown_tokens():
    """Substitution walks dicts/lists and leaves unknown braces alone."""
    value = {"a": ["{bind_host}:8000", "{unknown}"], "b": "{work}/logs"}
    out = substitute(value, make_runtime())
    assert out == {
        "a": ["192.0.2.10:8000", "{unknown}"],
        "b": "/bench-work/work/logs",
    }


def test_tokenized_qwen34b_hash_unchanged():
    """Token substitution must not change translated variant hashes."""
    profile = load_profile(PROFILES / "qwen34b.yaml", runtime=make_runtime())
    extract_profile = load_profile(
        PROFILES / "qwen35llama.yaml", runtime=make_runtime()
    )
    token = extract_identity_for_settings(
        extract_graph_settings(extract_profile, "metrics")
    )
    variant = downstream_variant(profile, "leiden", token)
    assert variant == "leiden-6f160f06"


def test_watchdog_desired_server_substitutes_tokens(monkeypatch):
    """The watchdog resolves profile serve tokens to runtime literals."""
    monkeypatch.setattr(watchdog, "_runtime", lambda: make_runtime())
    profile = watchdog.load_profile(PROFILES / "qwen34b.yaml")
    session, command, health_url = watchdog.desired_server(profile)
    assert session == "vllm34"
    assert "{bind_host}" not in command and "{bench_work}" not in command
    assert "--host 192.0.2.10" in command
    assert "/bench-work/work/logs/vllm34.log" in command
    assert health_url == "http://192.0.2.10:8000/v1/models"


def test_watchdog_legacy_fallback_uses_runtime(monkeypatch):
    """The legacy vLLM fallback is built from runtime values."""
    monkeypatch.setattr(watchdog, "_runtime", lambda: make_runtime())
    profile = {
        "roles": {
            "extraction": {"provider": "hosted_vllm", "base_url": "http://x:8000/v1"}
        }
    }
    session, command, health_url = watchdog.desired_server(profile)
    assert session == "vllm"
    assert "/bench-work/vllm-venv/bin/vllm serve" in command
    assert "--host 192.0.2.10" in command
    assert health_url == "http://192.0.2.10:8000/v1/models"


def test_watchdog_legacy_fallback_none_without_runtime(monkeypatch):
    """The legacy vLLM fallback is absent when no runtime is configured."""
    monkeypatch.setattr(watchdog, "_runtime", lambda: None)
    profile = {
        "roles": {
            "extraction": {"provider": "hosted_vllm", "base_url": "http://x:8000/v1"}
        }
    }
    assert watchdog.desired_server(profile) is None


def test_profile_serve_sessions_unique_per_command():
    """Each serve command has one session and each session one command."""
    by_command = {}
    by_session = {}
    for path in sorted(PROFILES.glob("*.yaml")):
        profile = yaml.safe_load(path.read_text()) or {}
        serve = profile.get("serve") if isinstance(profile, dict) else None
        if not isinstance(serve, dict):
            continue
        by_command.setdefault(serve["command"], set()).add(serve["session"])
        by_session.setdefault(serve["session"], set()).add(serve["command"])
    assert by_command
    assert by_session
    assert all(len(sessions) == 1 for sessions in by_command.values())
    assert all(len(commands) == 1 for commands in by_session.values())
    qwen34b32 = yaml.safe_load((PROFILES / "qwen34b32.yaml").read_text())
    assert qwen34b32["serve"]["session"] == "vllm34-32k"


def test_qwen25_expected_model_matches_reader_role():
    """The qwen25 serve command expects the judge reader role model."""
    profile = yaml.safe_load((PROFILES / "qwen25-7b-awq-vllm.yaml").read_text())
    assert (
        watchdog._expected_model(profile["serve"]["command"])
        == profile["roles"]["reader"]["model"]
    )

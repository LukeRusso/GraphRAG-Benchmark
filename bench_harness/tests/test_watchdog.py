import json

from bench_harness.common.served_metrics import (
    LlamaCppBackend,
    VllmBackend,
    backend_for,
)
from bench_harness.common.watchdog import active_profile_path, desired_server


def test_desired_server_from_serve_block():
    """A serve block yields its session, command, and health URL."""
    profile = {
        "serve": {
            "session": "llamasrv35",
            "command": "llama-server --model m.gguf",
            "health_url": "http://h:8080/v1/models",
        }
    }
    assert desired_server(profile) == (
        "llamasrv35",
        "llama-server --model m.gguf",
        "http://h:8080/v1/models",
    )


def test_desired_server_legacy_vllm_fallback():
    """A hosted_vllm role without a serve block falls back to the legacy vLLM."""
    profile = {
        "roles": {
            "extraction": {"provider": "hosted_vllm", "base_url": "http://h:8000/v1"}
        }
    }
    session, command, health_url = desired_server(profile)
    assert session == "vllm"
    assert "vllm serve" in command
    assert health_url == "http://100.111.32.94:8000/v1/models"


def test_desired_server_none_without_serve_or_vllm():
    """A profile with neither serve block nor hosted_vllm role needs no server."""
    profile = {
        "roles": {"embedding": {"provider": "ollama", "base_url": "http://h:11434"}}
    }
    assert desired_server(profile) is None


def write_job(work, state, job_id, profile_name, **extra):
    """Write a minimal queue job file into a state directory."""
    directory = work / "queue" / state
    directory.mkdir(parents=True, exist_ok=True)
    job = {
        "id": job_id,
        "profile": profile_name,
        "kind": "extract",
        "corpus": "Novel-X",
    }
    job.update(extra)
    (directory / f"{job_id}.json").write_text(json.dumps(job))


def test_active_profile_prefers_running(tmp_path):
    """The running job's profile wins over a pending job's profile."""
    write_job(
        tmp_path,
        "pending",
        "extract-A",
        "qwen35llama",
        priority=100,
        created="2026-01-01",
    )
    write_job(
        tmp_path,
        "running",
        "arm-B",
        "qwen34b",
        priority=50,
        created="2026-01-01",
        started_at="2026-01-02",
    )
    path = active_profile_path(tmp_path)
    assert str(path).endswith("profiles/qwen34b.yaml")


def test_active_profile_falls_back_to_ready(tmp_path):
    """With nothing running, the next ready job's profile wins."""
    write_job(
        tmp_path,
        "pending",
        "extract-A",
        "qwen35llama",
        priority=100,
        created="2026-01-01",
        depends_on=[],
    )
    path = active_profile_path(tmp_path)
    assert str(path).endswith("profiles/qwen35llama.yaml")


def test_backend_for_serve_metrics_fallback():
    """serve.metrics selects the backend when served_metrics is absent."""
    profile = {
        "serve": {"metrics": "llamacpp"},
        "roles": {"extraction": {"provider": "openai", "base_url": "http://h:8080/v1"}},
    }
    backend = backend_for(profile)
    assert isinstance(backend, LlamaCppBackend)
    assert backend.url == "http://h:8080/metrics"


def test_backend_for_serve_metrics_vllm():
    """serve.metrics vllm selects the vLLM backend with a derived URL."""
    profile = {
        "serve": {"metrics": "vllm"},
        "roles": {
            "reader": {"provider": "hosted_vllm", "base_url": "http://h:8000/v1"}
        },
    }
    backend = backend_for(profile)
    assert isinstance(backend, VllmBackend)
    assert backend.url == "http://h:8000/metrics"

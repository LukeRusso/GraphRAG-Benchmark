import json

import pytest

from bench_harness.common.cache_audit import finish_reason_counts
from bench_harness.common.served_metrics import (
    CounterSet,
    LlamaCppBackend,
    NullBackend,
    VllmBackend,
    backend_for,
    diff,
    parse_llamacpp_metrics,
    parse_vllm_metrics,
)

VLLM_SAMPLE = """# HELP vllm:prompt_tokens_total Total prompt tokens
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 1000.0
vllm:generation_tokens_total{model_name="Qwen/Qwen2.5-7B-Instruct-AWQ"} 250.5
vllm:request_success_total{finished_reason="stop",model_name="m"} 40.0
vllm:request_success_total{finished_reason="length",model_name="m"} 3.0
vllm:request_success_total{finished_reason="abort",model_name="m"} 1.0
"""

LLAMACPP_SAMPLE = """# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 900
llamacpp:prompt_tokens_cached_total 128
llamacpp:prompt_seconds_total 2.5
llamacpp:tokens_predicted_total 431
llamacpp:tokens_predicted_seconds_total 9.75
"""


def test_parse_vllm_metrics():
    """Parse a labelled vLLM metrics sample into a CounterSet."""
    parsed = parse_vllm_metrics(VLLM_SAMPLE)
    assert parsed.source == "vllm"
    assert parsed.prompt_tokens == 1000.0
    assert parsed.generation_tokens == 250.5
    assert parsed.requests_by_reason == {"stop": 40.0, "length": 3.0, "abort": 1.0}
    assert parsed.cached_prompt_tokens is None


def test_parse_vllm_metrics_incomplete():
    """A sample missing generation tokens parses to None."""
    assert parse_vllm_metrics('vllm:prompt_tokens_total{model_name="m"} 10.0\n') is None


def test_parse_vllm_metrics_without_reasons():
    """A sample without request counters yields no reason breakdown."""
    text = (
        'vllm:prompt_tokens_total{model_name="m"} 10.0\n'
        'vllm:generation_tokens_total{model_name="m"} 4.0\n'
    )
    parsed = parse_vllm_metrics(text)
    assert parsed.requests_by_reason is None


def test_parse_llamacpp_metrics():
    """Parse a llama.cpp metrics sample into a CounterSet."""
    parsed = parse_llamacpp_metrics(LLAMACPP_SAMPLE)
    assert parsed.source == "llamacpp"
    assert parsed.prompt_tokens == 900.0
    assert parsed.generation_tokens == 431.0
    assert parsed.cached_prompt_tokens == 128.0
    assert parsed.prompt_seconds == 2.5
    assert parsed.generation_seconds == 9.75
    assert parsed.requests_by_reason is None


def test_parse_llamacpp_metrics_incomplete():
    """A sample missing predicted tokens parses to None."""
    assert parse_llamacpp_metrics("llamacpp:prompt_tokens_total 10\n") is None


def test_backend_for_vllm_default():
    """A hosted_vllm role defaults to the vLLM backend with a derived URL."""
    profile = {
        "roles": {
            "extraction": {"provider": "hosted_vllm", "base_url": "http://h:8000/v1"}
        }
    }
    backend = backend_for(profile)
    assert isinstance(backend, VllmBackend)
    assert backend.url == "http://h:8000/metrics"


def test_backend_for_llamacpp_explicit():
    """An explicit llamacpp backend derives its URL from the openai role."""
    profile = {
        "served_metrics": {"backend": "llamacpp"},
        "roles": {"extraction": {"provider": "openai", "base_url": "http://h:8080/v1"}},
    }
    backend = backend_for(profile)
    assert isinstance(backend, LlamaCppBackend)
    assert backend.url == "http://h:8080/metrics"


def test_backend_for_url_override():
    """An explicit served_metrics url wins over derivation."""
    profile = {
        "served_metrics": {"backend": "llamacpp", "url": "http://h:9999/m"},
        "roles": {"extraction": {"provider": "openai", "base_url": "http://h:8080/v1"}},
    }
    assert backend_for(profile).url == "http://h:9999/m"


def test_backend_for_ollama_is_null():
    """An ollama-only profile resolves to the null backend."""
    profile = {
        "roles": {"embedding": {"provider": "ollama", "base_url": "http://h:11434"}}
    }
    backend = backend_for(profile)
    assert isinstance(backend, NullBackend)
    assert backend.snapshot() is None


def test_backend_for_unknown_raises():
    """An unrecognised explicit backend raises ValueError."""
    with pytest.raises(ValueError):
        backend_for({"served_metrics": {"backend": "bogus"}, "roles": {}})


def test_diff_vllm():
    """Diff two vLLM snapshots including flattened request reasons."""
    before = CounterSet(
        "vllm", 100.0, 10.0, requests_by_reason={"stop": 5.0, "length": 1.0}
    )
    after = CounterSet(
        "vllm", 400.0, 70.0, requests_by_reason={"stop": 9.0, "length": 3.0}
    )
    assert diff(before, after) == {
        "source": "vllm",
        "prompt_tokens": 300.0,
        "generation_tokens": 60.0,
        "requests_stop": 4.0,
        "requests_length": 2.0,
    }


def test_diff_llamacpp():
    """Diff two llama.cpp snapshots including timing and cache fields."""
    before = CounterSet("llamacpp", 100.0, 10.0, 5.0, 1.0, 2.0)
    after = CounterSet("llamacpp", 250.0, 60.0, 45.0, 3.5, 8.0)
    assert diff(before, after) == {
        "source": "llamacpp",
        "prompt_tokens": 150.0,
        "generation_tokens": 50.0,
        "cached_prompt_tokens": 40.0,
        "prompt_seconds": 2.5,
        "generation_seconds": 6.0,
    }


def test_diff_missing_snapshot():
    """A missing snapshot yields only the source field."""
    after = CounterSet("vllm", 1.0, 2.0)
    assert diff(None, after) == {"source": "vllm"}
    assert diff(after, None) == {"source": "vllm"}
    assert diff(None, None) == {"source": "none"}


def test_finish_reason_counts(tmp_path):
    """Count finish reasons across cached completions, skipping other files."""
    cache = tmp_path / "cache"
    (cache / "extract_graph").mkdir(parents=True)
    (cache / "text_embedding").mkdir()
    for name, reason in (("a", "stop"), ("b", "length"), ("c", "stop")):
        doc = {"result": {"response": {"choices": [{"finish_reason": reason}]}}}
        (cache / "extract_graph" / name).write_text(json.dumps(doc))
    embedding = {"result": {"response": {"embedding": [0.1, 0.2]}}}
    (cache / "text_embedding" / "d").write_text(json.dumps(embedding))
    (cache / "extract_graph" / "corrupt").write_text("not json")
    assert finish_reason_counts(cache) == {
        "calls": 3,
        "finish_reason": {"stop": 2, "length": 1},
    }

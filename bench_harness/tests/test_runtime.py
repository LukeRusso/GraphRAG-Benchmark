from pathlib import Path

from bench_harness.common import watchdog
from bench_harness.common.runtime import RuntimeConfig, load_runtime, substitute
from bench_harness.graphrag.support import load_profile
from bench_harness.graphrag.variants import downstream_variant_for

PROFILES = Path("bench_harness/graphrag/profiles")


def test_runtime_defaults_are_desktop():
    """Defaults reproduce the original desktop deployment."""
    runtime = RuntimeConfig()
    assert runtime.bind_host == "100.111.32.94"
    assert runtime.work == "/home/lru/bench-work/work"
    assert runtime.bench_root == "/home/lru/bench-work/third_party/GraphRAG-Benchmark"
    assert runtime.python == "/home/lru/graphrag/.venv/bin/python"


def test_load_runtime_overrides_known_keys(tmp_path):
    """A runtime YAML overrides known keys and ignores unknown ones."""
    source = tmp_path / "runtime.yaml"
    source.write_text("bind_host: 127.0.0.1\nunknown_key: value\n")
    runtime = load_runtime(source)
    assert runtime.bind_host == "127.0.0.1"
    assert runtime.work == RuntimeConfig().work


def test_substitute_recurses_and_keeps_unknown_tokens():
    """Substitution walks dicts/lists and leaves unknown braces alone."""
    value = {"a": ["{bind_host}:8000", "{unknown}"], "b": "{work}/logs"}
    out = substitute(value, RuntimeConfig())
    assert out == {
        "a": ["100.111.32.94:8000", "{unknown}"],
        "b": "/home/lru/bench-work/work/logs",
    }


def test_tokenized_qwen34b_hash_unchanged():
    """Token substitution must not change translated variant hashes."""
    profile = load_profile(PROFILES / "qwen34b.yaml")
    variant = downstream_variant_for(profile, "leiden", "extract-qwen35llama-7b598878")
    assert variant == "leiden-20cf77d9"


def test_watchdog_desired_server_substitutes_tokens():
    """The watchdog resolves profile serve tokens to desktop literals."""
    profile = watchdog.load_profile(PROFILES / "qwen34b.yaml")
    session, command, health_url = watchdog.desired_server(profile)
    assert session == "vllm34"
    assert "{bind_host}" not in command and "{bench_work}" not in command
    assert "--host 100.111.32.94" in command
    assert "/home/lru/bench-work/work/logs/vllm34.log" in command
    assert health_url == "http://100.111.32.94:8000/v1/models"


def test_watchdog_legacy_fallback_uses_runtime():
    """The legacy vLLM fallback is built from runtime values."""
    profile = {
        "roles": {
            "extraction": {"provider": "hosted_vllm", "base_url": "http://x:8000/v1"}
        }
    }
    session, command, health_url = watchdog.desired_server(profile)
    assert session == "vllm"
    assert "/home/lru/bench-work/vllm-venv/bin/vllm serve" in command
    assert "--host 100.111.32.94" in command
    assert health_url == watchdog.LEGACY_VLLM_HEALTH

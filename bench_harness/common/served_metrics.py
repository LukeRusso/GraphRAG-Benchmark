"""Served-token accounting over Prometheus-format /metrics endpoints.

Each backend adapts one server's wire format onto a common CounterSet.
Servers without a metrics endpoint use NullBackend.
"""

import re
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class CounterSet:
    """One snapshot of served-work counters from a metrics endpoint."""

    source: str
    prompt_tokens: float
    generation_tokens: float
    cached_prompt_tokens: float | None = None
    prompt_seconds: float | None = None
    generation_seconds: float | None = None
    requests_by_reason: dict[str, float] | None = None


def _series_value(text, name, label=None):
    """Return one Prometheus series value, or None when absent."""
    if label is None:
        pattern = rf"^{re.escape(name)}(\{{[^}}]*\}})? (?P<value>[0-9.eE+-]+)$"
    else:
        pattern = rf"^{re.escape(name)}\{{[^}}]*{re.escape(label)}[^}}]*\}} (?P<value>[0-9.eE+-]+)$"
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group("value")) if match else None


def parse_vllm_metrics(text):
    """Parse vLLM /metrics text into a CounterSet, or None if incomplete."""
    prompt = _series_value(text, "vllm:prompt_tokens_total")
    generation = _series_value(text, "vllm:generation_tokens_total")
    if prompt is None or generation is None:
        return None
    reasons = {}
    for reason in ("stop", "length", "abort", "error", "repetition"):
        value = _series_value(
            text, "vllm:request_success_total", f'finished_reason="{reason}"'
        )
        if value is not None:
            reasons[reason] = value
    return CounterSet(
        source="vllm",
        prompt_tokens=prompt,
        generation_tokens=generation,
        requests_by_reason=reasons or None,
    )


def parse_llamacpp_metrics(text):
    """Parse llama.cpp /metrics text into a CounterSet, or None if incomplete."""
    prompt = _series_value(text, "llamacpp:prompt_tokens_total")
    generation = _series_value(text, "llamacpp:tokens_predicted_total")
    if prompt is None or generation is None:
        return None
    return CounterSet(
        source="llamacpp",
        prompt_tokens=prompt,
        generation_tokens=generation,
        cached_prompt_tokens=_series_value(text, "llamacpp:prompt_tokens_cached_total"),
        prompt_seconds=_series_value(text, "llamacpp:prompt_seconds_total"),
        generation_seconds=_series_value(
            text, "llamacpp:tokens_predicted_seconds_total"
        ),
    )


def _fetch(url, parser):
    """Fetch metrics text from a URL and parse it, or return None."""
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return parser(response.read().decode())
    except (OSError, ValueError):
        return None


class VllmBackend:
    """Served-metrics adapter for a vLLM server."""

    name = "vllm"

    def __init__(self, url):
        self.url = url

    def snapshot(self):
        """Return current vLLM counters, or None when unreachable."""
        return _fetch(self.url, parse_vllm_metrics)


class LlamaCppBackend:
    """Served-metrics adapter for a llama.cpp server."""

    name = "llamacpp"

    def __init__(self, url):
        self.url = url

    def snapshot(self):
        """Return current llama.cpp counters, or None when unreachable."""
        return _fetch(self.url, parse_llamacpp_metrics)


class NullBackend:
    """No-op backend for servers without a metrics endpoint (Ollama)."""

    name = "none"

    def snapshot(self):
        """Always return None: no served counters are available."""
        return


def _derive_url(role):
    """Derive a /metrics URL from a role base_url, or return None."""
    if not role:
        return None
    base = role.get("base_url") or ""
    if not base:
        return None
    return base.removesuffix("/v1").rstrip("/") + "/metrics"


def backend_for(profile):
    """Select the served-metrics backend for a profile."""
    cfg = profile.get("served_metrics") or {}
    serve = profile.get("serve") or {}
    roles = list((profile.get("roles") or {}).values())
    kind = cfg.get("backend") or serve.get("metrics")
    if kind is None:
        kind = (
            "vllm" if any(r.get("provider") == "hosted_vllm" for r in roles) else "none"
        )
    if kind == "none":
        return NullBackend()
    if kind not in ("vllm", "llamacpp"):
        raise ValueError(f"unknown served_metrics backend: {kind}")
    url = cfg.get("url")
    if not url:
        wanted = "hosted_vllm" if kind == "vllm" else "openai"
        role = next((r for r in roles if r.get("provider") == wanted), None)
        url = _derive_url(role)
    if not url:
        return NullBackend()
    return {"vllm": VllmBackend, "llamacpp": LlamaCppBackend}[kind](url)


def diff(before, after):
    """Diff two snapshots into a manifest-ready dict."""
    source = after.source if after else before.source if before else "none"
    out = {"source": source}
    if before is None or after is None:
        return out
    out["prompt_tokens"] = after.prompt_tokens - before.prompt_tokens
    out["generation_tokens"] = after.generation_tokens - before.generation_tokens
    for key in ("cached_prompt_tokens", "prompt_seconds", "generation_seconds"):
        left = getattr(before, key)
        right = getattr(after, key)
        if left is not None and right is not None:
            out[key] = right - left
    if before.requests_by_reason and after.requests_by_reason:
        for reason, value in after.requests_by_reason.items():
            if reason in before.requests_by_reason:
                out[f"requests_{reason}"] = value - before.requests_by_reason[reason]
    return out

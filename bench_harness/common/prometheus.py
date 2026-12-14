"""Prometheus counter snapshots for a vLLM server.

Snapshots are taken at phase boundaries and diffed, attributing token and
request counts to exactly the work performed between the two snapshots.
"""


def fetch_counters(metrics_url):
    """Return the flat counter dict scraped from a vLLM /metrics endpoint."""
    import re
    import urllib.request

    text = urllib.request.urlopen(metrics_url, timeout=10).read().decode()
    counters = {}
    wanted = {
        "vllm:prompt_tokens_total": "prompt_tokens",
        "vllm:generation_tokens_total": "generation_tokens",
    }
    for name, key in wanted.items():
        match = re.search(rf"^{re.escape(name)}\{{[^\}}]*\}} ([0-9.e+]+)$", text, re.M)
        counters[key] = float(match.group(1)) if match else 0.0
    for reason in ("stop", "length", "abort", "error", "repetition"):
        match = re.search(
            rf'^vllm:request_success_total\{{[^}}]*finished_reason="{reason}"[^}}]*\}} ([0-9.e+]+)$',
            text, re.M,
        )
        counters[f"requests_{reason}"] = float(match.group(1)) if match else 0.0
    return counters


def metrics_url_for(profile):
    """Return the /metrics URL for the profile's vLLM role, or None."""
    for role in profile.get("roles", {}).values():
        if role.get("provider") == "hosted_vllm" and role.get("base_url"):
            return role["base_url"].removesuffix("/v1") + "/metrics"
    return None


def diff(before, after):
    """Return per-counter differences between two snapshots."""
    if not before or not after:
        return None
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in after}

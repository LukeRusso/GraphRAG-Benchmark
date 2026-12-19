"""Variant hashing and settings translation for Bench harness stages."""


def _resolve_runtime(runtime):
    """Return the given runtime, loading the configured default when omitted."""
    if runtime is not None:
        return runtime
    from bench_harness.common.runtime import load_runtime

    return load_runtime()


def _canonicalise(value, replacements):
    """Replace runtime literals in every string value, recursing into containers."""
    if isinstance(value, str):
        out = value
        for old, new in replacements:
            if old:
                out = out.replace(old, new)
        return out
    if isinstance(value, dict):
        return {k: _canonicalise(v, replacements) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalise(v, replacements) for v in value]
    return value


def canonical_hash(settings, runtime):
    """Return the machine-independent 8-hex hash of a settings dictionary."""
    import hashlib

    import yaml

    pairs = [
        (runtime.bench_root, "bench-root"),
        (runtime.bench_work, "bench-work"),
        (runtime.work, "work-dir"),
        (runtime.bind_host, "bind-host"),
    ]
    replacements = sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)
    canonical = yaml.safe_dump(_canonicalise(settings, replacements), sort_keys=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]


def settings_for(profile, metrics_dir, runtime=None):
    """Return (yaml_text, variant) for a profile and metrics directory."""
    import yaml

    from bench_harness.graphrag.profile_settings import index_settings

    runtime = _resolve_runtime(runtime)
    variant = (
        f"{profile['profile']}-"
        f"{canonical_hash(index_settings(profile, 'metrics'), runtime)}"
    )
    return (
        yaml.safe_dump(index_settings(profile, str(metrics_dir)), sort_keys=False),
        variant,
    )


def extract_settings_for(profile, metrics_dir, runtime=None):
    """Return (yaml_text, variant) for a Stage-A extraction settings translation."""
    import yaml

    from bench_harness.graphrag.profile_settings import extract_graph_settings

    runtime = _resolve_runtime(runtime)
    variant = (
        f"extract-{profile['profile']}-"
        f"{canonical_hash(extract_graph_settings(profile, 'metrics'), runtime)}"
    )
    return (
        yaml.safe_dump(
            extract_graph_settings(profile, str(metrics_dir)), sort_keys=False
        ),
        variant,
    )


def arm_config_for(profile, arm):
    """Return downstream settings overrides for an arm name."""
    algorithms = {"leiden": "Leiden", "vdstar": "VDStar"}
    return {"cluster_graph": {"algorithm": algorithms.get(arm, arm)}}


def downstream_variant_for(profile, arm, extract_variant, runtime=None):
    """Return the Stage-B variant hash with the extract variant embedded."""
    from bench_harness.graphrag.profile_settings import post_extract_settings

    runtime = _resolve_runtime(runtime)
    canonical = post_extract_settings(
        profile, arm_config_for(profile, arm), extract_variant, "metrics"
    )
    return f"{arm}-{canonical_hash(canonical, runtime)}"


def downstream_settings_for(
    profile, arm, extract_dir, extract_variant, metrics_dir, runtime=None
):
    """Return (yaml_text, variant) for a Stage-B arm settings translation.

    The canonical hash input carries the extract variant in place of the
    absolute extract path, so downstream dirs invalidate with the extraction.
    """
    import yaml

    from bench_harness.graphrag.profile_settings import post_extract_settings

    variant = downstream_variant_for(profile, arm, extract_variant, runtime=runtime)
    settings = post_extract_settings(
        profile, arm_config_for(profile, arm), str(extract_dir), str(metrics_dir)
    )
    return yaml.safe_dump(settings, sort_keys=False), variant


def frozen_extract_variant(work, profile, runtime=None):
    """Return the frozen Stage-A variant, falling back to this profile's."""
    import json
    from pathlib import Path

    path = Path(work) / "manifests/extract-complete.json"
    if path.exists():
        return json.loads(path.read_text())["variant"]
    return extract_settings_for(profile, "metrics", runtime=runtime)[1]


def write_provenance(
    index_dir, profile, arm, variant, settings_sha256, extract_variant=None
):
    """Write provenance.json into a variant directory and return its payload."""
    import json
    from pathlib import Path

    name = profile["profile"] if isinstance(profile, dict) else profile
    payload = {
        "profile": name,
        "arm": arm,
        "variant": variant,
        "settings_sha256": settings_sha256,
        "extract_variant": extract_variant,
    }
    path = Path(index_dir) / "provenance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def _desired_settings(profile, arm, work, corpus, runtime, candidate_dir=None):
    """Build the desired settings dict, optionally for one candidate directory."""
    from bench_harness.graphrag.profile_settings import (
        index_settings,
        post_extract_settings,
    )

    metrics_dir = str(candidate_dir / "metrics") if candidate_dir else "metrics"
    if not arm:
        return index_settings(profile, metrics_dir)
    extract_variant = frozen_extract_variant(work, profile, runtime=runtime)
    if candidate_dir:
        extract_dir = str(candidate_dir.parent / extract_variant / "output")
    else:
        extract_dir = extract_variant
    return post_extract_settings(
        profile, arm_config_for(profile, arm), extract_dir, metrics_dir
    )


def _candidate_sha(candidate_dir, runtime):
    """Return a candidate directory's settings hash from provenance or saved settings."""
    import json

    provenance = candidate_dir / "provenance.json"
    if provenance.exists():
        try:
            payload = json.loads(provenance.read_text())
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict):
            sha = payload.get("settings_sha256")
            if isinstance(sha, str) and sha:
                return sha
    settings_path = candidate_dir / "settings.yaml"
    if settings_path.exists():
        import yaml

        try:
            saved = yaml.safe_load(settings_path.read_text())
        except (OSError, ValueError):
            return None
        if isinstance(saved, dict):
            return canonical_hash(saved, runtime)
    return None


def variant_for(profile, arm, corpus, work, runtime=None):
    """Return the existing variant directory name matching the desired settings, or None."""
    from pathlib import Path

    runtime = _resolve_runtime(runtime)
    work = Path(work)
    base = work / "indexes" / corpus
    if not base.is_dir():
        return None
    desired_sha = canonical_hash(
        _desired_settings(profile, arm, work, corpus, runtime), runtime
    )
    for candidate in sorted(base.iterdir()):
        if not candidate.is_dir():
            continue
        sha = _candidate_sha(candidate, runtime)
        if sha is None:
            continue
        if sha == desired_sha:
            return candidate.name
        alternate = canonical_hash(
            _desired_settings(profile, arm, work, corpus, runtime, candidate), runtime
        )
        if sha == alternate:
            return candidate.name
    return None

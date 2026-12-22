"""Variant hashing and settings translation for Bench harness stages."""

import re

_URL_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://)(?:[^/@\s]+@)?([^/:\s]+)(:\d+)?")
_EXTRACT_PATH_RE = re.compile(
    r"(?:^|/)indexes/[^/\s]+/[^/\s]+/output(?:/|$)"
    r"|(?:^|/)extract-[^/\s]+/output(?:/|$)"
    r"|^extract-[^/\s]+/?$"
)
_METRICS_PATH_RE = re.compile(r"(?:^|/)indexes/[^/\s]+/[^/\s]+/metrics/?$")
_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")
_EXTRACT_SEGMENT_RE = re.compile(r"(extract-[^/\s]+)")


def _resolve_runtime(runtime):
    """Return the given runtime, loading the configured default when omitted."""
    if runtime is not None:
        return runtime
    from bench_harness.common.runtime import load_runtime

    return load_runtime()


def is_local_host(host):
    """Return True for loopback, private, link-local, and tailnet hosts."""
    import ipaddress

    if not host:
        return False
    value = str(host).strip().lower()
    if value in ("localhost",) or value.endswith(".local"):
        return True
    if value.endswith(".ts.net"):
        return True
    if value.startswith(("127.", "10.", "192.168.", "100.")):
        return True
    if value.startswith("172."):
        parts = value.split(".")
        if len(parts) > 1 and parts[1].isdigit() and 16 <= int(parts[1]) <= 31:
            return True
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def _path_token(value):
    """Replace bench-work and GraphRAG-Benchmark prefixes with bare tokens."""
    if "/GraphRAG-Benchmark/" in value:
        suffix = value.split("/GraphRAG-Benchmark/", 1)[1]
        return f"bench-root/{suffix}"
    if value.rstrip("/").endswith("/GraphRAG-Benchmark"):
        return "bench-root"
    if "/bench-work/" in value:
        suffix = value.split("/bench-work/", 1)[1]
        return f"bench-work/{suffix}"
    if value.rstrip("/").endswith("/bench-work"):
        return "bench-work"
    return value


def _canonicalise_string(value, extract_identity):
    """Normalise one string by shape for pattern canonicalisation."""
    if "${" in value:
        return value
    if _EXTRACT_PATH_RE.search(value):
        if extract_identity:
            return f"extract-output/{extract_identity}"
        return "extract-output"
    if _METRICS_PATH_RE.search(value):
        return "metrics"
    out = _URL_RE.sub(
        lambda match: f"{match.group(1)}bind-host{match.group(3) or ''}", value
    )
    if "://" not in out:
        out = _path_token(out)
    return out


def _canonicalise(value, extract_identity):
    """Replace machine literals in every string value, recursing into containers."""
    if isinstance(value, str):
        return _canonicalise_string(value, extract_identity)
    if isinstance(value, dict):
        return {k: _canonicalise(v, extract_identity) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalise(v, extract_identity) for v in value]
    return value


def canonical_hash(settings, extract_identity=None):
    """Return the machine-independent 8-hex pattern hash of a settings dictionary."""
    import hashlib

    import yaml

    if extract_identity is not None and not isinstance(extract_identity, str):
        extract_identity = None
    canonical = yaml.safe_dump(
        _canonicalise(settings, extract_identity), sort_keys=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]


def settings_for(profile, metrics_dir, runtime=None):
    """Return (yaml_text, variant) for a profile and metrics directory."""
    import yaml

    from bench_harness.graphrag.profile_settings import index_settings

    variant = (
        f"{profile['profile']}-{canonical_hash(index_settings(profile, 'metrics'))}"
    )
    return (
        yaml.safe_dump(index_settings(profile, str(metrics_dir)), sort_keys=False),
        variant,
    )


def extract_settings_for(profile, metrics_dir, runtime=None):
    """Return (yaml_text, variant) for a Stage-A extraction settings translation."""
    import yaml

    from bench_harness.graphrag.profile_settings import extract_graph_settings

    variant = (
        f"extract-{profile['profile']}-"
        f"{canonical_hash(extract_graph_settings(profile, 'metrics'))}"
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


def _hint_name(hint):
    """Return the variant-name segment of an extract hint."""
    parts = [p for p in str(hint or "").strip().split("/") if p and p != "."]
    if parts and parts[-1] == "output":
        parts.pop()
    return parts[-1] if parts else ""


def _placeholder_identity(hint):
    """Return the extract placeholder with any trailing dash-hash stripped."""
    return _SUFFIX_RE.sub("", _hint_name(hint))


def _saved_settings_hash(settings_path):
    """Return the pattern hash of a saved settings file, or None."""
    import yaml

    try:
        saved = yaml.safe_load(settings_path.read_text())
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if not isinstance(saved, dict):
        return None
    return canonical_hash(saved)


def resolve_extract_identity(work, corpus, extract_hint=None):
    """Resolve extract identity from a saved sibling extract dir or a placeholder."""
    from pathlib import Path

    name = _hint_name(extract_hint)
    base = Path(work) / "indexes" / corpus if corpus else Path(work) / "indexes"
    candidates = []
    if name:
        if corpus:
            candidates.append(base / name)
        else:
            candidates.extend(sorted(base.glob(f"*/{name}")))
    hint_text = str(extract_hint or "")
    if "/" in hint_text:
        hint_path = Path(hint_text)
        if hint_path.name == "output":
            hint_path = hint_path.parent
        candidates.append(hint_path)
    for candidate in candidates:
        settings_path = candidate / "settings.yaml"
        if settings_path.exists():
            resolved = _saved_settings_hash(settings_path)
            if resolved:
                return resolved
    placeholder = _placeholder_identity(extract_hint)
    if placeholder and base.is_dir():
        pool = sorted(base.glob("*/*")) if not corpus else sorted(base.iterdir())
        for sibling in pool:
            if not sibling.is_dir():
                continue
            if _placeholder_identity(sibling.name) != placeholder:
                continue
            settings_path = sibling / "settings.yaml"
            if settings_path.exists():
                resolved = _saved_settings_hash(settings_path)
                if resolved:
                    return resolved
    return placeholder


extract_identity_for = resolve_extract_identity


def downstream_variant_for(
    profile, arm, extract_variant, runtime=None, extract_identity=None
):
    """Return the Stage-B variant hash with the extract variant embedded."""
    from bench_harness.graphrag.profile_settings import post_extract_settings

    identity = (
        extract_identity
        if extract_identity is not None
        else _placeholder_identity(extract_variant)
    )
    canonical = post_extract_settings(
        profile, arm_config_for(profile, arm), extract_variant, "metrics"
    )
    if extract_variant and "graph_input_storage" in canonical:
        canonical["graph_input_storage"]["base_dir"] = (
            f"extract-output/{identity}" if identity else "extract-output"
        )
    return f"{arm}-{canonical_hash(canonical, extract_identity=identity)}"


def downstream_settings_for(
    profile,
    arm,
    extract_dir,
    extract_variant,
    metrics_dir,
    runtime=None,
    extract_identity=None,
):
    """Return (yaml_text, variant) for a Stage-B arm settings translation.

    The canonical hash input carries the extract variant in place of the
    absolute extract path, so downstream dirs invalidate with the extraction.
    """
    import yaml

    from bench_harness.graphrag.profile_settings import post_extract_settings

    variant = downstream_variant_for(
        profile,
        arm,
        extract_variant,
        runtime=runtime,
        extract_identity=extract_identity,
    )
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


def _localise_url_match(match, runtime):
    """Replace a local URL host with the runtime bind host."""
    if is_local_host(match.group(2)):
        return f"{match.group(1)}{runtime.bind_host}{match.group(3) or ''}"
    return match.group(0)


def _localise_path(value, runtime):
    """Replace foreign bench-work and bench-root prefixes with local ones."""
    bench_root = str(runtime.bench_root).rstrip("/")
    bench_work = str(runtime.bench_work).rstrip("/")
    if "/GraphRAG-Benchmark/" in value:
        suffix = value.split("/GraphRAG-Benchmark/", 1)[1]
        return f"{bench_root}/{suffix}"
    if value.rstrip("/").endswith("/GraphRAG-Benchmark"):
        return bench_root
    if "/bench-work/" in value:
        suffix = value.split("/bench-work/", 1)[1]
        return f"{bench_work}/{suffix}"
    if value.rstrip("/").endswith("/bench-work"):
        return bench_work
    return value


def _localise_string(value, runtime):
    """Rewrite machine literals in one string to local runtime values."""
    if "${" in value:
        return value
    out = _URL_RE.sub(lambda match: _localise_url_match(match, runtime), value)
    if "://" not in out:
        out = _localise_path(out, runtime)
    return out


def _localise_value(value, runtime):
    """Rewrite machine literals in every string value, recursing into containers."""
    if isinstance(value, str):
        return _localise_string(value, runtime)
    if isinstance(value, dict):
        return {k: _localise_value(v, runtime) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_localise_value(v, runtime) for v in value]
    return value


def localise_settings(index_dir, runtime=None):
    """Rewrite saved settings machine literals to the local runtime."""
    from pathlib import Path

    import yaml

    runtime = _resolve_runtime(runtime)
    path = Path(index_dir) / "settings.yaml"
    if not path.exists():
        return False
    try:
        saved = yaml.safe_load(path.read_text())
    except (OSError, ValueError, yaml.YAMLError):
        return False
    if not isinstance(saved, dict):
        return False
    localised = _localise_value(saved, runtime)
    if localised == saved:
        return False
    path.write_text(yaml.safe_dump(localised, sort_keys=False))
    print(f"localised settings {path}", flush=True)
    return True


def _desired_settings(
    profile, arm, work, corpus, runtime, candidate_dir=None, extract_variant=None
):
    """Build the desired settings dict, optionally for one candidate directory."""
    from bench_harness.graphrag.profile_settings import (
        index_settings,
        post_extract_settings,
    )

    metrics_dir = str(candidate_dir / "metrics") if candidate_dir else "metrics"
    if not arm:
        return index_settings(profile, metrics_dir)
    if extract_variant is None:
        extract_variant = frozen_extract_variant(work, profile, runtime=runtime)
    if candidate_dir:
        extract_dir = str(candidate_dir.parent / extract_variant / "output")
    else:
        extract_dir = extract_variant
    return post_extract_settings(
        profile, arm_config_for(profile, arm), extract_dir, metrics_dir
    )


def _hint_from_saved(saved):
    """Return the extract hint named by a saved settings graph input path."""
    graph_input = saved.get("graph_input_storage") if isinstance(saved, dict) else None
    if not isinstance(graph_input, dict):
        return None
    base_dir = str(graph_input.get("base_dir") or "")
    match = _EXTRACT_SEGMENT_RE.search(base_dir)
    if match:
        return match.group(1)
    return _hint_name(base_dir) or None


def _candidate_sha(candidate_dir, work=None, corpus=None, runtime=None):
    """Return a candidate directory's recomputed pattern settings hash."""
    import json
    from pathlib import Path

    candidate_dir = Path(candidate_dir)
    settings_path = candidate_dir / "settings.yaml"
    if not settings_path.exists():
        return None
    import yaml

    try:
        saved = yaml.safe_load(settings_path.read_text())
    except (OSError, ValueError, yaml.YAMLError):
        return None
    if not isinstance(saved, dict):
        return None
    hint = None
    provenance = candidate_dir / "provenance.json"
    if provenance.exists():
        try:
            payload = json.loads(provenance.read_text())
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict):
            hint = payload.get("extract_variant")
    if not hint:
        hint = _hint_from_saved(saved)
    if work is None:
        parents = candidate_dir.parents
        work = parents[2] if len(parents) > 2 else candidate_dir.parent.parent
    if corpus is None:
        corpus = candidate_dir.parent.name
    identity = resolve_extract_identity(work, corpus, hint) if hint else ""
    return canonical_hash(saved, extract_identity=identity or None)


def settings_sha_for(index_dir, work=None, corpus=None):
    """Return the recomputed pattern hash for a variant directory."""
    return _candidate_sha(index_dir, work=work, corpus=corpus)


def variant_for(profile, arm, corpus, work, runtime=None):
    """Return the existing variant directory name matching the desired settings, or None."""
    from pathlib import Path

    work = Path(work)
    base = work / "indexes" / corpus
    if not base.is_dir():
        return None
    extract_variant = None
    identity = None
    if arm:
        extract_variant = frozen_extract_variant(work, profile, runtime=runtime)
        identity = resolve_extract_identity(work, corpus, extract_variant)
    desired_sha = canonical_hash(
        _desired_settings(
            profile, arm, work, corpus, runtime, extract_variant=extract_variant
        ),
        extract_identity=identity,
    )
    for candidate in sorted(base.iterdir()):
        if not candidate.is_dir():
            continue
        if _candidate_sha(candidate, work=work, corpus=corpus) == desired_sha:
            return candidate.name
    return None

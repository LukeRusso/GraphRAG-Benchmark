"""Creation stamps and settings localisation for Bench harness stages."""

import copy
import hashlib
import re
from pathlib import Path

_URL_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*://)(?:[^/@\s]+@)?([^/:\s]+)(:\d+)?")
_EXTRACT_PATH_RE = re.compile(
    r"(?:^|/)indexes/[^/\s]+/[^/\s]+/output(?:/|$)"
    r"|(?:^|/)extract-[^/\s]+/output(?:/|$)"
    r"|^extract-[^/\s]+/?$"
)
_METRICS_PATH_RE = re.compile(r"(?:^|/)indexes/[^/\s]+/[^/\s]+/metrics/?$")

IDENTITY_OUTPUTS = {
    "extract_graph": (
        "output/entities.parquet",
        "output/relationships.parquet",
        "output/text_units.parquet",
    ),
    "build_communities": ("output/communities.parquet",),
    "build_index": (
        "output/communities.parquet",
        "output/community_reports.parquet",
    ),
    "score": ("summary.json",),
}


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


def _canonical_yaml(settings, extract_identity):
    """Return the pattern-canonical YAML text for a settings dict."""
    import yaml

    if extract_identity is not None and not isinstance(extract_identity, str):
        extract_identity = None
    return yaml.safe_dump(_canonicalise(settings, extract_identity), sort_keys=False)


def canonical_hash(settings, extract_identity=None):
    """Return the machine-independent 8-hex pattern hash of a settings dict."""
    return hashlib.sha256(
        _canonical_yaml(settings, extract_identity).encode()
    ).hexdigest()[:8]


def canonical_hash_full(settings, extract_identity=None):
    """Return the full machine-independent pattern sha256 of a settings dict."""
    return hashlib.sha256(
        _canonical_yaml(settings, extract_identity).encode()
    ).hexdigest()


def extract_identity_for_settings(settings):
    """Return the full pattern sha256 identifying an extract settings dict."""
    return canonical_hash_full(settings)


def entry_id_for(
    kind,
    corpus,
    arm,
    profile,
    settings_canonical_full_sha256,
    extract_identity,
    variant,
    predecessor_entry_ids=None,
    output_sha256=None,
):
    """Return the full sha256 entry id minted at artifact creation."""
    fields = [
        kind,
        corpus,
        arm,
        profile,
        settings_canonical_full_sha256,
        extract_identity,
        variant,
    ]
    if predecessor_entry_ids is not None or output_sha256 is not None:
        fields.append(
            ",".join(str(entry or "") for entry in predecessor_entry_ids or [])
        )
        fields.append(str(output_sha256 or ""))
    joined = "|".join(str(field or "") for field in fields)
    return hashlib.sha256(joined.encode()).hexdigest()


def _identity_file_sha256(path):
    """Return the sha256 hex digest of one identity file, failing loudly when absent."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"missing identity output {path} for entry hashing; "
            "refusing unbound entry id"
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_sha256_for(base_dir, relpaths):
    """Return sha256 over sorted identity file lines for base_dir, failing loudly on missing files."""
    base_dir = Path(base_dir)
    lines = [
        f"{relpath} {_identity_file_sha256(base_dir / relpath)}"
        for relpath in sorted(relpaths)
    ]
    listing = "".join(f"{line}\n" for line in lines)
    return hashlib.sha256(listing.encode()).hexdigest()


def identity_output_sha256_for(kind, path):
    """Return the identity output sha256 for one completed artifact path of the given kind."""
    path = Path(path)
    if kind == "query":
        return output_sha256_for(path.parent, (path.name,))
    if kind == "score":
        base_dir = path.parent if path.is_file() else path
        return output_sha256_for(base_dir, ("summary.json",))
    relpaths = IDENTITY_OUTPUTS.get(kind)
    if relpaths is None:
        raise SystemExit(
            f"no identity outputs defined for kind {kind!r}; "
            "refusing unverifiable entry"
        )
    return output_sha256_for(path, relpaths)


def verify_identity_output(record, path):
    """Fail loudly when a v2 record's identity outputs no longer match the stamped hash."""
    expected = record.get("output_sha256") if isinstance(record, dict) else None
    if not expected:
        return
    actual = identity_output_sha256_for(record.get("kind"), path)
    if actual != expected:
        raise SystemExit(
            f"identity output mismatch for entry {record.get('entry_id')} at {path}: "
            f"expected {expected}, computed {actual}; refusing tampered artifact"
        )


def creation_stamp(
    kind,
    corpus,
    arm,
    profile,
    settings,
    extract_identity,
    variant,
    predecessor_entry_ids=None,
    output_base_dir=None,
    output_relpaths=None,
    output_sha256=None,
):
    """Return the identity stamp for one newly created artifact."""
    profile_name = profile["profile"] if isinstance(profile, dict) else profile
    settings_sha256 = canonical_hash_full(
        _canonicalise_downstream_strings(settings), extract_identity=extract_identity
    )
    predecessors = (
        list(predecessor_entry_ids) if predecessor_entry_ids is not None else []
    )
    resolved_output_sha256 = output_sha256
    if resolved_output_sha256 is None and output_base_dir is not None:
        if output_relpaths is not None:
            resolved_output_sha256 = output_sha256_for(output_base_dir, output_relpaths)
        else:
            resolved_output_sha256 = identity_output_sha256_for(kind, output_base_dir)
    chained = predecessor_entry_ids is not None or resolved_output_sha256 is not None
    return {
        "entry_id": entry_id_for(
            kind,
            corpus,
            arm,
            profile_name,
            settings_sha256,
            extract_identity,
            variant,
            predecessor_entry_ids=predecessors if chained else None,
            output_sha256=resolved_output_sha256 if chained else None,
        ),
        "settings_sha256": settings_sha256,
        "extract_identity": extract_identity,
        "arm": arm,
        "profile": profile_name,
        "variant": variant,
        "predecessor_entry_ids": predecessors,
        "output_sha256": resolved_output_sha256,
    }


def stamp_with_outputs(stamp, kind, corpus, base_dir, predecessor_entry_ids=None):
    """Return stamp with v2 entry id bound to the completed identity outputs under base_dir."""
    predecessors = (
        list(predecessor_entry_ids)
        if predecessor_entry_ids is not None
        else list(stamp.get("predecessor_entry_ids") or [])
    )
    output_sha256 = identity_output_sha256_for(kind, base_dir)
    finalised = dict(stamp)
    finalised["predecessor_entry_ids"] = predecessors
    finalised["output_sha256"] = output_sha256
    finalised["entry_id"] = entry_id_for(
        kind,
        corpus,
        stamp.get("arm"),
        stamp.get("profile"),
        stamp.get("settings_sha256"),
        stamp.get("extract_identity"),
        stamp.get("variant"),
        predecessor_entry_ids=predecessors,
        output_sha256=output_sha256,
    )
    return finalised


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
    algorithms = {"leiden": "Leiden", "vdstar": "VDStar", "random": "Random"}
    overrides = {}
    if isinstance(profile, dict):
        passthrough = profile.get("settings_passthrough")
        if isinstance(passthrough, dict):
            overrides = copy.deepcopy(passthrough)
    cluster_graph = overrides.get("cluster_graph")
    if not isinstance(cluster_graph, dict):
        cluster_graph = {}
    cluster_graph["algorithm"] = algorithms.get(arm, arm)
    overrides["cluster_graph"] = cluster_graph
    return overrides


_BENCH_WORK_SEGMENT_RE = re.compile(r"\S*?/bench-work(?=/|\s|$)")


def _canonicalise_downstream_string(value):
    """Replace bench-work path prefixes and URL hosts with plain placeholder tokens.

    A path prefix up to the bench-work segment becomes bench-work and a URL
    host becomes bind-host, so the downstream variant token does not depend on
    which machine rendered a profile. Environment placeholders are left alone.
    """
    if "${" in value:
        return value
    out = value.replace("{bench_work}", "bench-work").replace(
        "{bind_host}", "bind-host"
    )
    out = _URL_RE.sub(
        lambda match: f"{match.group(1)}bind-host{match.group(3) or ''}", out
    )
    return _BENCH_WORK_SEGMENT_RE.sub("bench-work", out)


def _canonicalise_downstream_strings(value):
    """Return value with every string given downstream canonicalisation."""
    if isinstance(value, str):
        return _canonicalise_downstream_string(value)
    if isinstance(value, dict):
        return {k: _canonicalise_downstream_strings(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalise_downstream_strings(v) for v in value]
    return value


def downstream_variant(profile, arm, extract_identity):
    """Return the Stage-B variant name for an arm and extract identity token."""
    from bench_harness.graphrag.profile_settings import post_extract_settings

    canonical = _canonicalise_downstream_strings(
        post_extract_settings(
            profile,
            arm_config_for(profile, arm),
            "extract-placeholder/output",
            "metrics",
        )
    )
    return f"{arm}-{canonical_hash(canonical, extract_identity=extract_identity)}"


def query_variant_for(profile, arm, index_variant, questions_sha256):
    """Return the query variant derived from an index token and a questions sha256."""
    return downstream_variant(profile, arm, f"{index_variant}|{questions_sha256}")


def questions_sha256_for(bench_root, corpus, questions_path=None):
    """Return the sha256 of the questions file the query stage consumes for one corpus."""
    if questions_path:
        path = Path(questions_path)
    else:
        from bench_harness.graphrag.support import questions_file

        path = questions_file(Path(bench_root), corpus)
    if not path.is_file():
        raise SystemExit(
            f"missing questions file {path} for {corpus}; "
            "refusing to mint query variant"
        )
    return _identity_file_sha256(path)


def downstream_settings_for(
    profile,
    arm,
    extract_dir,
    extract_identity,
    metrics_dir,
    runtime=None,
):
    """Return (yaml_text, variant) for a Stage-B arm settings translation."""
    import yaml

    from bench_harness.graphrag.profile_settings import post_extract_settings

    variant = downstream_variant(profile, arm, extract_identity)
    settings = post_extract_settings(
        profile, arm_config_for(profile, arm), str(extract_dir), str(metrics_dir)
    )
    return yaml.safe_dump(settings, sort_keys=False), variant


def write_provenance(
    index_dir,
    profile,
    arm,
    variant,
    settings_sha256,
    extract_identity=None,
    entry_id=None,
    extract_variant=None,
    output_sha256=None,
    predecessor_entry_ids=None,
):
    """Write provenance.json into a variant directory and return its payload."""
    from bench_harness.graphrag.support import write_json

    name = profile["profile"] if isinstance(profile, dict) else profile
    payload = {
        "profile": name,
        "arm": arm,
        "variant": variant,
        "settings_sha256": settings_sha256,
        "extract_identity": extract_identity,
        "entry_id": entry_id,
        "extract_variant": extract_variant,
        "output_sha256": output_sha256,
        "predecessor_entry_ids": predecessor_entry_ids,
    }
    write_json(index_dir / "provenance.json", payload)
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

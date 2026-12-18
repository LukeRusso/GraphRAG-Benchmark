"""Variant hashing and settings rendering for Bench harness stages."""


def settings_for(profile, metrics_dir):
    """Return (yaml_text, variant) for a profile and metrics directory."""
    import hashlib

    import yaml

    from bench_harness.graphrag.render_settings import render

    canonical = yaml.safe_dump(render(profile, "metrics"), sort_keys=False)
    variant = f"{profile['profile']}-{hashlib.sha256(canonical.encode()).hexdigest()[:8]}"
    return yaml.safe_dump(render(profile, str(metrics_dir)), sort_keys=False), variant



def extract_settings_for(profile, metrics_dir):
    """Return (yaml_text, variant) for a Stage-A extraction render."""
    import hashlib

    import yaml

    from bench_harness.graphrag.render_settings import render_extract

    canonical = yaml.safe_dump(render_extract(profile, "metrics"), sort_keys=False)
    variant = f"extract-{profile['profile']}-{hashlib.sha256(canonical.encode()).hexdigest()[:8]}"
    return yaml.safe_dump(render_extract(profile, str(metrics_dir)), sort_keys=False), variant



def arm_config_for(profile, arm):
    """Return downstream settings overrides for an arm name."""
    algorithms = {"leiden": "Leiden", "vdstar": "VDStar"}
    return {"cluster_graph": {"algorithm": algorithms.get(arm, arm)}}



def downstream_variant_for(profile, arm, extract_variant):
    """Return the Stage-B variant hash with the extract variant embedded."""
    import hashlib

    import yaml

    from bench_harness.graphrag.render_settings import render_downstream

    canonical = yaml.safe_dump(
        render_downstream(profile, arm_config_for(profile, arm), extract_variant, "metrics"),
        sort_keys=False,
    )
    return f"{arm}-{hashlib.sha256(canonical.encode()).hexdigest()[:8]}"



def downstream_settings_for(profile, arm, extract_dir, extract_variant, metrics_dir):
    """Return (yaml_text, variant) for a Stage-B arm render.

    The canonical hash input carries the extract variant in place of the
    absolute extract path, so downstream dirs invalidate with the extraction.
    """
    import yaml

    from bench_harness.graphrag.render_settings import render_downstream

    variant = downstream_variant_for(profile, arm, extract_variant)
    settings = render_downstream(profile, arm_config_for(profile, arm), str(extract_dir), str(metrics_dir))
    return yaml.safe_dump(settings, sort_keys=False), variant



def frozen_extract_variant(work, profile):
    """Return the frozen Stage-A variant, falling back to this profile's."""
    import json

    path = work / "manifests/extract-complete.json"
    if path.exists():
        return json.loads(path.read_text())["variant"]
    return extract_settings_for(profile, "metrics")[1]



def variant_for(profile, arm, work):
    """Return the index variant for a full run or a downstream arm."""
    if not arm:
        return settings_for(profile, "metrics")[1]
    extract_variant = frozen_extract_variant(work, profile)
    return downstream_variant_for(profile, arm, extract_variant)


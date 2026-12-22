"""Tests for canonical variants, provenance, and queue/provenance migrations."""

import importlib.util
import json
from pathlib import Path

import yaml

from bench_harness.common.runtime import RuntimeConfig
from bench_harness.graphrag import variants
from bench_harness.graphrag.profile_settings import index_settings


def fake_runtime(**overrides):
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


def load_deploy_script(name):
    """Load a deploy script module by name."""
    path = Path("deploy") / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def good_profile():
    """Return a minimal valid profile mapping."""
    return {
        "profile": "testprof",
        "roles": {
            "extraction": {
                "provider": "openai",
                "base_url": "http://192.0.2.10:8000/v1",
                "model": "m1",
                "temperature": 0.0,
            },
            "reader": {
                "provider": "openai",
                "base_url": "http://192.0.2.10:8000/v1",
                "model": "m1",
                "temperature": 0.7,
            },
            "embedding": {
                "provider": "ollama",
                "base_url": "http://192.0.2.10:11434",
                "model": "emb",
            },
        },
        "indexing": {
            "chunk_size": 1000,
            "chunk_overlap": 100,
            "max_cluster_size": 10,
            "community_report_max_length": 2000,
            "community_report_max_input_length": 8000,
            "summarize_descriptions_max_length": 500,
            "cluster_algorithm": "Leiden",
        },
    }


def base_settings(runtime):
    """Return index settings built from runtime-substituted profile values."""
    profile = good_profile()
    profile["roles"]["extraction"]["base_url"] = f"http://{runtime.bind_host}:8000/v1"
    profile["roles"]["reader"]["base_url"] = f"http://{runtime.bind_host}:8000/v1"
    profile["roles"]["embedding"]["base_url"] = f"http://{runtime.bind_host}:11434"
    profile["roles"]["reader"]["model"] = f"{runtime.bench_work}/models/m1"
    return index_settings(profile, "metrics")


def test_canonical_hash_machine_independent():
    """Two runtimes differing in host and paths hash the same settings alike."""
    first = fake_runtime()
    second = fake_runtime(
        bind_host="198.51.100.7",
        bench_work="/other/bench-work",
        work="/other/bench-work/work",
        bench_root="/other/bench-root",
    )
    settings_first = yaml.safe_load(yaml.safe_dump(base_settings(first)))
    settings_second = yaml.safe_load(yaml.safe_dump(base_settings(second)))
    assert variants.canonical_hash(settings_first) == variants.canonical_hash(
        settings_second
    )


def test_canonical_hash_differs_with_temperature():
    """A temperature change changes the canonical hash."""
    runtime = fake_runtime()
    settings = base_settings(runtime)
    changed = json.loads(json.dumps(settings))
    changed["completion_models"]["reader_model"]["call_args"]["temperature"] = 0.9
    assert variants.canonical_hash(settings) != variants.canonical_hash(changed)


def test_provenance_write_and_variant_for_match(tmp_path):
    """Provenance resolves a matching variant and rejects a mismatched one."""
    runtime = fake_runtime()
    profile = good_profile()
    _, variant = variants.settings_for(profile, "metrics", runtime=runtime)
    index_dir = tmp_path / "indexes/Novel-X" / variant
    index_dir.mkdir(parents=True)
    settings_text, _ = variants.settings_for(
        profile, index_dir / "metrics", runtime=runtime
    )
    (index_dir / "settings.yaml").write_text(settings_text)
    variants.write_provenance(
        index_dir,
        profile,
        None,
        variant,
        variant.rsplit("-", 1)[-1],
        extract_variant=None,
    )
    payload = json.loads((index_dir / "provenance.json").read_text())
    assert payload == {
        "profile": "testprof",
        "arm": None,
        "variant": variant,
        "settings_sha256": variant.rsplit("-", 1)[-1],
        "extract_variant": None,
    }
    assert variants.variant_for(profile, None, "Novel-X", tmp_path, runtime) == variant
    changed_profile = good_profile()
    changed_profile["roles"]["reader"]["temperature"] = 0.9
    assert (
        variants.variant_for(changed_profile, None, "Novel-X", tmp_path, runtime)
        is None
    )


def test_variant_for_legacy_dir_without_provenance(tmp_path):
    """A legacy directory resolves via its saved settings hash."""
    runtime = fake_runtime()
    profile = good_profile()
    settings_text, variant = variants.settings_for(profile, "metrics", runtime=runtime)
    index_dir = tmp_path / "indexes/Novel-X" / variant
    index_dir.mkdir(parents=True)
    (index_dir / "settings.yaml").write_text(settings_text)
    assert not (index_dir / "provenance.json").exists()
    assert variants.variant_for(profile, None, "Novel-X", tmp_path, runtime) == variant


def test_variant_for_legacy_dir_with_absolute_metrics(tmp_path):
    """A legacy directory resolves when saved with an absolute metrics path."""
    runtime = fake_runtime(work=str(tmp_path / "mywork"))
    profile = good_profile()
    _, variant = variants.settings_for(profile, "metrics", runtime=runtime)
    index_dir = tmp_path / "mywork/indexes/Novel-X" / variant
    index_dir.mkdir(parents=True)
    settings_text, _ = variants.settings_for(
        profile, index_dir / "metrics", runtime=runtime
    )
    (index_dir / "settings.yaml").write_text(settings_text)
    resolved = variants.variant_for(
        profile, None, "Novel-X", tmp_path / "mywork", runtime
    )
    assert resolved == variant


def write_queue_job(work, state, job):
    """Write a queue job JSON file into a state directory."""
    directory = work / "queue" / state
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{job['id']}.json").write_text(json.dumps(job, indent=2))


def test_migrate_queue_kinds(tmp_path):
    """Legacy kinds, ids, and dependencies migrate exactly once."""
    module = load_deploy_script("migrate_queue_kinds")
    write_queue_job(
        tmp_path,
        "pending",
        {
            "id": "extract-Novel-X-aaaaaaaa",
            "kind": "extract",
            "depends_on": [],
            "priority": 100,
        },
    )
    write_queue_job(
        tmp_path,
        "pending",
        {
            "id": "arm-Novel-X-leiden-bbbbbbbb",
            "kind": "arm",
            "depends_on": ["extract-Novel-X-aaaaaaaa"],
            "priority": 50,
        },
    )
    write_queue_job(
        tmp_path,
        "done",
        {
            "id": "run-Novel-X-local-cccccccc",
            "kind": "run",
            "depends_on": ["arm-Novel-X-leiden-bbbbbbbb"],
            "priority": 40,
        },
    )
    write_queue_job(
        tmp_path,
        "failed",
        {
            "id": "index-Novel-X-dddddddd",
            "kind": "index",
            "depends_on": [],
            "priority": 100,
        },
    )
    dry_counts = module.migrate(tmp_path, dry_run=True)
    assert dry_counts == {"extract": 3, "arm": 3, "index": 2, "run": 2}
    assert (tmp_path / "queue/pending/extract-Novel-X-aaaaaaaa.json").exists()
    counts = module.migrate(tmp_path)
    assert counts == {"extract": 3, "arm": 3, "index": 2, "run": 2}
    assert not (tmp_path / "queue/pending/extract-Novel-X-aaaaaaaa.json").exists()
    migrated = json.loads(
        (
            tmp_path / "queue/pending/build_communities-Novel-X-leiden-bbbbbbbb.json"
        ).read_text()
    )
    assert migrated["kind"] == "build_communities"
    assert migrated["depends_on"] == ["extract_graph-Novel-X-aaaaaaaa"]
    done = json.loads(
        (tmp_path / "queue/done/query-Novel-X-local-cccccccc.json").read_text()
    )
    assert done["kind"] == "query"
    assert done["depends_on"] == ["build_communities-Novel-X-leiden-bbbbbbbb"]
    failed = json.loads(
        (tmp_path / "queue/failed/build_index-Novel-X-dddddddd.json").read_text()
    )
    assert failed["kind"] == "build_index"
    second = module.migrate(tmp_path)
    assert second == {"extract": 0, "arm": 0, "index": 0, "run": 0}
    assert (
        json.loads(
            (
                tmp_path
                / "queue/pending/build_communities-Novel-X-leiden-bbbbbbbb.json"
            ).read_text()
        )
        == migrated
    )


def test_backfill_provenance_legacy_arm_manifest(tmp_path):
    """Legacy arm manifests backfill provenance with arm and extract variant."""
    module = load_deploy_script("backfill_provenance")
    runtime = fake_runtime(work=str(tmp_path))
    variant = "leiden-deadbeef"
    variant_dir = tmp_path / "indexes/Novel-X" / variant
    variant_dir.mkdir(parents=True)
    saved = base_settings(runtime)
    (variant_dir / "settings.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    (manifests / f"arm-Novel-X-{variant}.json").write_text(
        json.dumps(
            {
                "corpus": "Novel-X",
                "stage": "arm",
                "variant": variant,
                "profile": "testprof",
                "arm": "leiden",
                "extract_variant": "extract-frozen-12345678",
            }
        )
    )
    orphan_dir = tmp_path / "indexes/Novel-Y/orphan-variant"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "settings.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))
    written, skipped = module.backfill(tmp_path, runtime=runtime)
    assert (written, skipped) == (1, 1)
    payload = json.loads((variant_dir / "provenance.json").read_text())
    assert payload["profile"] == "testprof"
    assert payload["arm"] == "leiden"
    assert payload["variant"] == variant
    assert payload["extract_variant"] == "extract-frozen-12345678"
    assert payload["settings_sha256"] == variants.canonical_hash(saved)
    assert not (orphan_dir / "provenance.json").exists()
    written_again, skipped_again = module.backfill(tmp_path, runtime=runtime)
    assert (written_again, skipped_again) == (0, 1)

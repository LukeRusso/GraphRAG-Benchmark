"""Tests for pattern-canonical variant identity, ledger, and localisation."""

import copy
import inspect
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import ledger
from bench_harness.common.runtime import RuntimeConfig, substitute
from bench_harness.graphrag import smoke, stages, variants, worker
from bench_harness.graphrag.profile_settings import (
    index_settings,
    post_extract_settings,
)


def fake_runtime(**overrides):
    """Return a complete runtime with deterministic fake values."""
    values = {
        "bind_host": "127.0.0.1",
        "bench_work": "/home/luke/bench-work",
        "work": "/home/luke/bench-work/work",
        "bench_root": "/home/luke/bench-work/third_party/GraphRAG-Benchmark",
        "python": "/bench-work/python",
        "bench_python": "/bench-work/bench-python",
    }
    values.update(overrides)
    return RuntimeConfig(**values)


def good_profile():
    """Return a minimal valid profile mapping."""
    return {
        "profile": "testprof",
        "roles": {
            "extraction": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "m1",
                "temperature": 0.0,
            },
            "reader": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "m1",
                "temperature": 0.7,
            },
            "embedding": {
                "provider": "ollama",
                "base_url": "http://127.0.0.1:11434",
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


def make_profile(bind_host, bench_work):
    """Return a profile rendered with one machine's literals."""
    profile = good_profile()
    profile["roles"]["extraction"]["base_url"] = f"http://{bind_host}:8000/v1"
    profile["roles"]["reader"]["base_url"] = f"http://{bind_host}:8000/v1"
    profile["roles"]["embedding"]["base_url"] = f"http://{bind_host}:11434"
    profile["roles"]["reader"]["model"] = f"{bench_work}/models/m1"
    return profile


def test_canonical_hash_signature_has_no_runtime():
    """The v2 hash takes settings and an optional extract identity only."""
    parameters = list(inspect.signature(variants.canonical_hash).parameters)
    assert parameters == ["settings", "extract_identity"]


def test_foreign_saved_settings_canonicalise_equal_to_render():
    """Desktop literals and realised paths hash like the local render form."""
    local_profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    local = index_settings(local_profile, "metrics")
    local["extra_root"] = "/opt/GraphRAG-Benchmark/Datasets/questions.json"
    local["extra_env"] = "${GRAPHRAG_API_KEY}"
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    foreign = index_settings(
        foreign_profile,
        "/data/other/bench-work/work/indexes/Novel-X/foreign-variant/metrics",
    )
    foreign["extra_root"] = (
        "/home/desktop/bench-work/third_party/GraphRAG-Benchmark"
        "/Datasets/questions.json"
    )
    foreign["extra_env"] = "${GRAPHRAG_API_KEY}"
    assert variants.canonical_hash(local) == variants.canonical_hash(foreign)


def test_env_placeholders_are_untouched_by_canonicalisation():
    """Distinct environment placeholders keep distinct hashes."""
    assert variants.canonical_hash({"k": "${FIRST_URL}"}) != variants.canonical_hash(
        {"k": "${SECOND_URL}"}
    )
    assert variants.canonical_hash({"k": "${FIRST_URL}"}) == variants.canonical_hash(
        {"k": "${FIRST_URL}"}
    )


def test_extract_identity_change_invalidates_downstream():
    """A different extract identity token changes the downstream variant."""
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    first = variants.downstream_variant(profile, "leiden", "aaaa1111")
    second = variants.downstream_variant(profile, "leiden", "bbbb2222")
    assert first != second
    local_path = {
        "graph_input_storage": {
            "base_dir": (
                "/home/luke/bench-work/work/indexes/Novel-X"
                "/extract-qwen35llama-aaaaaaaa/output"
            )
        }
    }
    foreign_path = {
        "graph_input_storage": {
            "base_dir": (
                "/home/desktop/bench-work/work/indexes/Novel-X"
                "/extract-qwen35llama-bbbbbbbb/output"
            )
        }
    }
    assert variants.canonical_hash(
        local_path, extract_identity="same-id"
    ) == variants.canonical_hash(foreign_path, extract_identity="same-id")
    assert variants.canonical_hash(
        local_path, extract_identity="one"
    ) != variants.canonical_hash(local_path, extract_identity="two")


def test_downstream_variant_uses_extract_identity_token():
    """The same token mints the same downstream variant; a new token remints it."""
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    first = variants.downstream_variant(profile, "leiden", "token-one")
    second = variants.downstream_variant(profile, "leiden", "token-one")
    assert first == second
    assert first.startswith("leiden-")


def raw_qwen34b_profile():
    """Return the raw qwen34b profile dict with placeholder tokens intact."""
    profile_path = (
        Path(__file__).resolve().parent.parent / "graphrag/profiles/qwen34b.yaml"
    )
    return yaml.safe_load(profile_path.read_text())


def test_downstream_variant_raw_profile_token_is_stable():
    """The raw qwen34b profile keeps its established downstream token."""
    raw = raw_qwen34b_profile()
    token = variants.downstream_variant(raw, "vdstar", "extract-qwen35llama-7b598878")
    assert token == "vdstar-4602c366"


def test_downstream_variant_substituted_profiles_mint_identical_tokens():
    """Runtime-substituted profiles from two hosts mint one downstream token."""
    raw = raw_qwen34b_profile()
    laptop_work = "/home/luke/git/masters/GraphRAG-Benchmark/bench-work"
    desktop_work = "/home/desktop/bench-work"
    laptop = substitute(
        copy.deepcopy(raw),
        fake_runtime(
            bind_host="127.0.0.1",
            bench_work=laptop_work,
            work=f"{laptop_work}/work",
            bench_root=f"{laptop_work}/third_party/GraphRAG-Benchmark",
        ),
    )
    desktop = substitute(
        copy.deepcopy(raw),
        fake_runtime(
            bind_host="192.168.44.2",
            bench_work=desktop_work,
            work=f"{desktop_work}/work",
            bench_root=f"{desktop_work}/third_party/GraphRAG-Benchmark",
        ),
    )
    token = "extract-qwen35llama-7b598878"
    raw_token = variants.downstream_variant(raw, "vdstar", token)
    laptop_token = variants.downstream_variant(laptop, "vdstar", token)
    desktop_token = variants.downstream_variant(desktop, "vdstar", token)
    assert raw_token == laptop_token == desktop_token == "vdstar-4602c366"


def test_downstream_variant_changed_setting_changes_token():
    """A genuinely changed reader temperature remints the downstream token."""
    raw = raw_qwen34b_profile()
    runtime = fake_runtime(bind_host="127.0.0.1", bench_work="/home/luke/bench-work")
    profile = substitute(copy.deepcopy(raw), runtime)
    changed_raw = copy.deepcopy(raw)
    changed_raw["roles"]["reader"]["temperature"] = 0.9
    changed = substitute(changed_raw, runtime)
    token = "extract-qwen35llama-7b598878"
    assert variants.downstream_variant(
        profile, "vdstar", token
    ) != variants.downstream_variant(changed, "vdstar", token)


def passthrough_profile():
    """Return a good profile carrying vdstar cluster passthrough settings."""
    profile = good_profile()
    profile["settings_passthrough"] = {
        "cluster_graph": {
            "epsilon_levels": [0.25, 0.45, 0.65],
            "mu": 3,
            "rho": 0.02,
            "seed": 42,
        }
    }
    return profile


def test_downstream_settings_include_passthrough_cluster_keys():
    """Downstream YAML keeps indexing cluster keys and adds passthrough keys."""
    profile = passthrough_profile()
    text, variant = variants.downstream_settings_for(
        profile, "vdstar", "extract-x/output", "token", "metrics"
    )
    rendered = yaml.safe_load(text)
    assert rendered["cluster_graph"]["algorithm"] == "VDStar"
    assert rendered["cluster_graph"]["max_cluster_size"] == 10
    assert rendered["cluster_graph"]["epsilon_levels"] == [0.25, 0.45, 0.65]
    assert rendered["cluster_graph"]["mu"] == 3
    assert rendered["cluster_graph"]["rho"] == 0.02
    assert rendered["cluster_graph"]["seed"] == 42
    _default_text, default_variant = variants.downstream_settings_for(
        good_profile(), "vdstar", "extract-x/output", "token", "metrics"
    )
    assert variant != default_variant


def test_arm_config_passthrough_algorithm_stays_with_arm():
    """A passthrough algorithm never overrides the arm algorithm."""
    profile = passthrough_profile()
    profile["settings_passthrough"]["cluster_graph"]["algorithm"] = "Leiden"
    overrides = variants.arm_config_for(profile, "vdstar")
    assert overrides["cluster_graph"]["algorithm"] == "VDStar"
    assert overrides["cluster_graph"]["epsilon_levels"] == [0.25, 0.45, 0.65]
    assert profile["settings_passthrough"]["cluster_graph"]["algorithm"] == "Leiden"


def raw_random_profile():
    """Return the raw random profile dict with placeholder tokens intact."""
    profile_path = (
        Path(__file__).resolve().parent.parent / "graphrag/profiles/random.yaml"
    )
    return yaml.safe_load(profile_path.read_text())


def test_random_downstream_token_distinct_and_host_independent():
    """Random tokens differ from leiden/vdstar and ignore host literals."""
    raw = raw_random_profile()
    token = "extract-qwen35llama-7b598878"
    random_token = variants.downstream_variant(raw, "random", token)
    assert random_token.startswith("random-")
    assert random_token != variants.downstream_variant(raw, "leiden", token)
    assert random_token != variants.downstream_variant(raw, "vdstar", token)
    substituted = substitute(
        copy.deepcopy(raw),
        fake_runtime(
            bind_host="192.168.44.2",
            bench_work="/data/other/bench-work",
            work="/data/other/bench-work/work",
            bench_root="/data/other/bench-work/third_party/GraphRAG-Benchmark",
        ),
    )
    assert variants.downstream_variant(substituted, "random", token) == random_token


def test_random_downstream_settings_render_random_cluster_keys():
    """Downstream YAML carries the Random algorithm and random fields."""
    profile = raw_random_profile()
    text, variant = variants.downstream_settings_for(
        profile, "random", "extract-x/output", "token", "metrics"
    )
    rendered = yaml.safe_load(text)
    assert rendered["cluster_graph"]["algorithm"] == "Random"
    assert rendered["cluster_graph"]["seed"] == 42
    assert rendered["cluster_graph"]["top_level_group_count"] == 18
    assert rendered["cluster_graph"]["split_factor"] == 5
    assert rendered["cluster_graph"]["minimum_group_size"] == 4
    assert variant.startswith("random-")


def test_downstream_settings_without_passthrough_render_unchanged():
    """Profiles without passthrough render the established downstream YAML."""
    profile = good_profile()
    text, _variant = variants.downstream_settings_for(
        profile, "vdstar", "extract-x/output", "token", "metrics"
    )
    expected = yaml.safe_dump(
        post_extract_settings(
            profile,
            {"cluster_graph": {"algorithm": "VDStar"}},
            "extract-x/output",
            "metrics",
        ),
        sort_keys=False,
    )
    assert text == expected
    assert yaml.safe_load(text)["cluster_graph"] == {
        "algorithm": "VDStar",
        "max_cluster_size": 10,
    }


def test_downstream_settings_parse_through_graphrag_config():
    """Rendered passthrough settings parse through the GraphRAG config model."""
    config_module = pytest.importorskip("graphrag.config.models.graph_rag_config")
    profile = passthrough_profile()
    text, _variant = variants.downstream_settings_for(
        profile, "vdstar", "extract-x/output", "token", "metrics"
    )
    config = config_module.GraphRagConfig.model_validate(yaml.safe_load(text))
    assert config.cluster_graph.algorithm.value == "VDStar"
    assert config.cluster_graph.epsilon_levels == [0.25, 0.45, 0.65]
    assert config.cluster_graph.mu == 3
    assert config.cluster_graph.rho == 0.02
    assert config.cluster_graph.seed == 42


def test_extract_identity_for_settings_is_full_pattern_hash(tmp_path):
    """Extract identity is the full canonical hash of the extract settings."""
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    settings = index_settings(foreign_profile, "metrics")
    resolved = variants.extract_identity_for_settings(settings)
    assert resolved == variants.canonical_hash_full(settings)
    assert len(resolved) == 64
    saved_settings = index_settings(
        foreign_profile, "/data/other/bench-work/work/indexes/Novel-X/v/metrics"
    )
    assert variants.extract_identity_for_settings(saved_settings) == resolved


def write_downstream_candidate(work, corpus, foreign_profile, hint, name):
    """Write a foreign downstream candidate and return its directory."""
    candidate = work / "indexes" / corpus / name
    candidate.mkdir(parents=True)
    saved = post_extract_settings(
        foreign_profile,
        variants.arm_config_for(foreign_profile, "leiden"),
        (f"/home/desktop/bench-work/work/indexes/{corpus}/{hint}/output"),
        (f"/home/desktop/bench-work/work/indexes/{corpus}/{name}/metrics"),
    )
    (candidate / "settings.yaml").write_text(yaml.safe_dump(saved, sort_keys=False))
    variants.write_provenance(
        candidate,
        foreign_profile,
        "leiden",
        name,
        "deadbeef",
        extract_identity="token",
        entry_id="entry-candidate",
        extract_variant=hint,
    )
    return candidate


def seed_candidate_record(work, corpus, candidate, profile_name):
    """Seed a ledger record pointing at one candidate dir."""
    ledger.append_entry(
        work,
        {
            "kind": "build_communities",
            "corpus": corpus,
            "arm": "leiden",
            "profile": profile_name,
            "variant": candidate.name,
            "settings_sha256": "deadbeef",
            "extract_identity": "token",
            "entry_id": "entry-candidate",
            "path": f"indexes/{corpus}/{candidate.name}",
            "exit_code": 0,
        },
    )


def test_candidate_resolves_only_via_ledger_record(tmp_path):
    """A foreign-named dir resolves only once a ledger record points at it."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    candidate = write_downstream_candidate(
        work, corpus, foreign_profile, "extract-qwen35llama-7b598878", "leiden-foreign"
    )
    local_profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    assert (
        ledger.entry_for(
            work,
            corpus=corpus,
            kind="build_communities",
            arm="leiden",
            profile=local_profile["profile"],
        )
        is None
    )
    seed_candidate_record(work, corpus, candidate, local_profile["profile"])
    resolved = ledger.entry_for(
        work,
        corpus=corpus,
        kind="build_communities",
        arm="leiden",
        profile=local_profile["profile"],
    )
    assert resolved["path"] == f"indexes/{corpus}/{candidate.name}"
    assert ledger.lookup_entry(work, "entry-candidate")["variant"] == candidate.name


def test_smoke_verify_arm_resolved_finds_foreign_dir(tmp_path):
    """Smoke arm verification resolves the dir its ledger record points at."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    candidate = write_downstream_candidate(
        work, corpus, foreign_profile, "extract-qwen35llama-7b598878", "leiden-foreign"
    )
    output = candidate / "output"
    output.mkdir()
    (output / "community_reports.parquet").write_bytes(b"")
    local_profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    assert not smoke.verify_arm_resolved(
        work, corpus, local_profile, runtime=fake_runtime()
    )
    seed_candidate_record(work, corpus, candidate, local_profile["profile"])
    assert smoke.verify_arm_resolved(
        work, corpus, local_profile, runtime=fake_runtime()
    )


def test_existing_dir_resolves_without_rename(tmp_path):
    """An arbitrarily named directory resolves through its ledger record path."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    candidate = work / "indexes" / corpus / "personality-legacy"
    candidate.mkdir(parents=True)
    settings_text, _ = variants.settings_for(profile, candidate / "metrics")
    (candidate / "settings.yaml").write_text(settings_text)
    ledger.append_entry(
        work,
        {
            "kind": "build_index",
            "corpus": corpus,
            "profile": profile["profile"],
            "variant": candidate.name,
            "settings_sha256": variants.canonical_hash_full(
                yaml.safe_load(settings_text)
            ),
            "entry_id": "entry-legacy",
            "path": f"indexes/{corpus}/{candidate.name}",
            "exit_code": 0,
        },
    )
    resolved = ledger.entry_for(work, corpus=corpus, kind="build_index")
    assert resolved["path"] == f"indexes/{corpus}/{candidate.name}"


def test_provenance_sha_is_not_trusted_for_matching(tmp_path):
    """Ledger lookup matches on stamps, not on a provenance file's claim."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    _, desired_variant = variants.settings_for(profile, "metrics")
    desired_sha = variants.canonical_hash_full(index_settings(profile, "metrics"))
    changed = make_profile("127.0.0.1", "/home/luke/bench-work")
    changed["roles"]["reader"]["temperature"] = 0.9
    changed_sha = variants.canonical_hash_full(index_settings(changed, "metrics"))
    candidate = work / "indexes" / corpus / "leiden-whatever"
    candidate.mkdir(parents=True)
    settings_text, _ = variants.settings_for(changed, candidate / "metrics")
    (candidate / "settings.yaml").write_text(settings_text)
    ledger.append_entry(
        work,
        {
            "kind": "build_index",
            "corpus": corpus,
            "profile": profile["profile"],
            "variant": "leiden-whatever",
            "settings_sha256": desired_sha,
            "entry_id": "entry-whatever",
            "path": f"indexes/{corpus}/leiden-whatever",
            "exit_code": 0,
        },
    )
    assert ledger.entry_for(work, corpus=corpus, settings_sha256=changed_sha) is None
    assert desired_variant.startswith(profile["profile"])


def test_localise_rewrites_bind_and_paths_idempotently(tmp_path, capsys):
    """Localisation rewrites local literals once and leaves external URLs."""
    runtime = fake_runtime(
        bind_host="10.11.12.13",
        bench_work=str(tmp_path / "bw"),
        work=str(tmp_path / "bw" / "work"),
        bench_root=str(tmp_path / "root" / "GraphRAG-Benchmark"),
    )
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    settings_path = index_dir / "settings.yaml"
    settings_path.write_text(
        yaml.safe_dump(
            {
                "api": "http://192.168.1.20:8000/v1",
                "ollama": "http://100.64.0.5:11434",
                "loopback": "http://127.0.0.1:8080/v1",
                "external": "https://api.example.com:443/v1",
                "public_ip": "http://8.8.8.8:9000/v1",
                "model": "/home/desktop/bench-work/models/m1",
                "root": (
                    "/home/desktop/bench-work/third_party"
                    "/GraphRAG-Benchmark/Datasets/q.json"
                ),
                "metrics": (
                    "/home/desktop/bench-work/work/indexes/Novel-X/variant/metrics"
                ),
                "env": "${SOME_URL}",
            },
            sort_keys=False,
        )
    )
    assert variants.localise_settings(index_dir, runtime) is True
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert "localised" in out
    saved = yaml.safe_load(settings_path.read_text())
    assert saved["api"] == "http://10.11.12.13:8000/v1"
    assert saved["ollama"] == "http://10.11.12.13:11434"
    assert saved["loopback"] == "http://10.11.12.13:8080/v1"
    assert saved["external"] == "https://api.example.com:443/v1"
    assert saved["public_ip"] == "http://8.8.8.8:9000/v1"
    assert saved["model"] == f"{runtime.bench_work}/models/m1"
    assert saved["root"] == f"{runtime.bench_root}/Datasets/q.json"
    assert saved["metrics"] == (
        f"{runtime.bench_work}/work/indexes/Novel-X/variant/metrics"
    )
    assert saved["env"] == "${SOME_URL}"
    before = settings_path.read_text()
    assert variants.localise_settings(index_dir, runtime) is False
    assert capsys.readouterr().out == ""
    assert settings_path.read_text() == before
    assert variants.localise_settings(tmp_path / "absent", runtime) is False


def ledger_entry(**overrides):
    """Return a complete ledger entry with overridable fields."""
    entry = {
        "ts": "2026-01-01T00:00:00+00:00",
        "job_id": "job-1",
        "kind": "extract_graph",
        "corpus": "Novel-X",
        "arm": "leiden",
        "profile": "qwen34b",
        "variant": "leiden-aaaaaaaa",
        "settings_sha256": "aaaaaaaa",
        "extract_identity": "extract-qwen35llama",
        "entry_id": "entry-1",
        "exit_code": 0,
        "elapsed_s": 12,
    }
    entry.update(overrides)
    return entry


def test_ledger_append_and_read_fills_host_and_ts(tmp_path):
    """Appended entries carry host and timestamp defaults and round-trip."""
    payload = ledger.append_entry(tmp_path, ledger_entry(ts=None, host=None))
    assert payload["host"] == socket.gethostname()
    assert payload["ts"]
    entries = ledger.read_entries(tmp_path)
    assert len(entries) == 1
    assert entries[0]["kind"] == "extract_graph"
    assert entries[0]["settings_sha256"] == "aaaaaaaa"
    assert ledger.read_entries(tmp_path / "absent-work") == []


def test_ledger_merge_dedupes_keeping_earliest(tmp_path):
    """Merge keeps one entry per key, with the earliest timestamp winning."""
    ledger.append_entry(
        tmp_path,
        ledger_entry(ts="2026-01-02T00:00:00+00:00", job_id="later-job"),
    )
    other = tmp_path / "other.jsonl"
    rows = [
        ledger_entry(ts="2026-01-01T00:00:00+00:00", job_id="earlier-job"),
        ledger_entry(ts="2026-01-03T00:00:00+00:00", job_id="latest-job"),
        ledger_entry(
            ts="2026-01-04T00:00:00+00:00",
            kind="extract_graph",
            variant="leiden-bbbbbbbb",
            settings_sha256="bbbbbbbb",
            entry_id="entry-2",
        ),
    ]
    other.write_text("".join(json.dumps(r) + "\n" for r in rows))
    merged = ledger.merge_entries(tmp_path, other)
    assert len(merged) == 2
    kept = next(e for e in merged if e["entry_id"] == "entry-1")
    assert kept["ts"] == "2026-01-01T00:00:00+00:00"
    assert kept["job_id"] == "earlier-job"
    assert ledger.read_entries(tmp_path) == merged


def test_ledger_cmd_list_and_merge(tmp_path, capsys):
    """The ledger CLI lists entries and merges a foreign ledger file."""
    ledger.append_entry(tmp_path, ledger_entry())
    ledger.cmd_ledger(
        SimpleNamespace(work=tmp_path, ledger_action="list", ledger_path=None)
    )
    out = capsys.readouterr().out
    assert "leiden-aaaaaaaa" in out
    other = tmp_path / "other.jsonl"
    other.write_text(
        json.dumps(ledger_entry(entry_id="entry-2", variant="leiden-bbbbbbbb")) + "\n"
    )
    ledger.cmd_ledger(
        SimpleNamespace(work=tmp_path, ledger_action="merge", ledger_path=other)
    )
    assert "merged ledger entries: 2" in capsys.readouterr().out
    assert len(ledger.read_entries(tmp_path)) == 2


def test_orchestrate_parser_ledger_subcommands(tmp_path):
    """The orchestrate parser accepts ledger list and merge commands."""
    from bench_harness.graphrag.orchestrate import build_parser

    parser = build_parser()
    listed = parser.parse_args(
        ["--profile", str(tmp_path / "p.yaml"), "ledger", "list"]
    )
    assert listed.command == "ledger"
    assert listed.ledger_action == "list"
    merged = parser.parse_args(
        [
            "--profile",
            str(tmp_path / "p.yaml"),
            "ledger",
            "merge",
            str(tmp_path / "other.jsonl"),
        ]
    )
    assert merged.ledger_action == "merge"
    assert merged.ledger_path == str(tmp_path / "other.jsonl")


def test_worker_localise_base_url_cases():
    """Local judge URLs move to the bind host; external URLs stay put."""
    runtime = SimpleNamespace(bind_host="10.11.12.13")
    cases = {
        "http://127.0.0.1:8000/v1": "http://10.11.12.13:8000/v1",
        "http://192.168.0.44:9000/v1/custom": "http://10.11.12.13:9000/v1/custom",
        "http://100.64.1.2:11434": "http://10.11.12.13:11434",
        "http://172.20.0.3:8000/v1": "http://10.11.12.13:8000/v1",
        "http://172.32.0.3:8000/v1": "http://172.32.0.3:8000/v1",
        "https://api.example.com:443/v1": "https://api.example.com:443/v1",
        "http://8.8.8.8:8000/v1": "http://8.8.8.8:8000/v1",
        "http://10.0.0.8:8000/v1?x=1": "http://10.11.12.13:8000/v1?x=1",
    }
    for url, expected in cases.items():
        assert worker._localise_base_url(url, runtime) == expected


def test_worker_execute_score_localises_base_url(tmp_path, monkeypatch):
    """A score job's foreign private base URL is rebuilt on the bind host."""
    captured = []

    def fake_run(cmd, cwd, log, env, timeout_s):
        """Capture the subprocess command and report success."""
        captured.append(list(cmd))
        return 0

    monkeypatch.setattr(worker, "start_sampler", lambda path: None)
    monkeypatch.setattr(worker, "stop_sampler", lambda handle: None)
    monkeypatch.setattr(worker, "_run_timed", fake_run)
    runtime = SimpleNamespace(bind_host="100.99.0.2")
    args = SimpleNamespace(
        bench_root=tmp_path / "bench",
        work=tmp_path / "work",
        python="/venv/python",
        bench_python="/bench-venv/python",
        api_key="test-key",
        sync_to=None,
        runtime=runtime,
    )
    job = {
        "id": "score-1",
        "profile": "qwen34b",
        "kind": "score",
        "corpus": "Novel-X",
        "params": {"base_url": "http://192.168.7.7:9000/v1/custom"},
    }
    assert worker.execute_job(args, job) == 0
    cmd = captured[0]
    assert cmd[cmd.index("--base-url") + 1] == "http://100.99.0.2:9000/v1/custom"
    job["params"] = {"base_url": "https://judge.example.com/v1"}
    assert worker.execute_job(args, job) == 0
    cmd = captured[1]
    assert cmd[cmd.index("--base-url") + 1] == "https://judge.example.com/v1"


def query_args(tmp_path, only="Novel-X"):
    """Return minimal run_queries arguments rooted at a temporary work dir."""
    return SimpleNamespace(
        work=tmp_path,
        bench_root=tmp_path,
        profile=tmp_path / "profile.yaml",
        only=only,
        mode="local",
        concurrency=2,
        dry_run=False,
        sync_to=None,
        arm="leiden",
        api_key="test",
        python="python3",
    )


def stub_query_profile(monkeypatch):
    """Stub profile loading for run_queries tests."""
    monkeypatch.setattr(
        stages, "load_profile", lambda path, runtime=None: {"profile": "x", "roles": {}}
    )


def seed_index_record(work, indexed=True):
    """Seed one arm ledger record and (when indexed) its output dir."""
    index_dir = work / "indexes/Novel-X/leiden-x"
    index_dir.mkdir(parents=True, exist_ok=True)
    if indexed:
        output = index_dir / "output"
        output.mkdir(exist_ok=True)
        (output / "community_reports.parquet").write_bytes(b"")
    ledger.append_entry(
        work,
        {
            "kind": "build_communities",
            "corpus": "Novel-X",
            "arm": "leiden",
            "profile": "x",
            "variant": "leiden-x",
            "settings_sha256": "a" * 64,
            "extract_identity": "b" * 64,
            "entry_id": "entry-index-1",
            "path": "indexes/Novel-X/leiden-x",
            "exit_code": 0,
        },
    )
    return index_dir


def test_run_queries_only_unresolved_fails_loudly(tmp_path, monkeypatch):
    """An --only query with no ledger index entry exits nonzero."""
    stub_query_profile(monkeypatch)
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(query_args(tmp_path, only="Novel-X"))
    assert raised.value.code == 1
    assert not (tmp_path / "manifests/query-complete-local.json").exists()


def test_run_queries_only_unindexed_fails_loudly(tmp_path, monkeypatch):
    """An --only query whose ledger index dir is unindexed exits nonzero."""
    stub_query_profile(monkeypatch)
    seed_index_record(tmp_path, indexed=False)
    args = query_args(tmp_path, only="Novel-X")
    args.index_entry_id = "entry-index-1"
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(args)
    assert raised.value.code == 1
    assert not (tmp_path / "manifests/query-complete-local.json").exists()


def test_run_queries_multi_corpus_without_only_still_skips(tmp_path, monkeypatch):
    """Without --only, unresolved corpora are skipped without failing."""
    stub_query_profile(monkeypatch)
    monkeypatch.setattr(stages, "corpus_names", lambda work: ["Novel-X", "Novel-Y"])
    stages.run_queries(query_args(tmp_path, only=None))
    assert not (tmp_path / "manifests/query-complete-local.json").exists()

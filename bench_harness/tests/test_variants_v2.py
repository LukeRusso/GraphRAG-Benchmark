"""Tests for pattern-canonical variant identity, ledger, and localisation."""

import inspect
import json
import socket
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import ledger
from bench_harness.common.runtime import RuntimeConfig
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
    """A different resolved extract identity changes the downstream hash."""
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    first = variants.downstream_variant_for(
        profile,
        "leiden",
        "extract-qwen35llama-7b598878",
        extract_identity="aaaa1111",
    )
    second = variants.downstream_variant_for(
        profile,
        "leiden",
        "extract-qwen35llama-7b598878",
        extract_identity="bbbb2222",
    )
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


def test_downstream_placeholder_ignores_extract_hash_suffix():
    """Names differing only in the trailing hash share a downstream variant."""
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    first = variants.downstream_variant_for(
        profile, "leiden", "extract-qwen35llama-11111111"
    )
    second = variants.downstream_variant_for(
        profile, "leiden", "extract-qwen35llama-22222222"
    )
    assert first == second
    dummy = variants.downstream_variant_for(profile, "leiden", "x")
    assert dummy.startswith("leiden-")


def test_resolve_extract_identity_present_and_absent(tmp_path):
    """A saved sibling extract dir yields its pattern hash, else a placeholder."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    hint = "extract-qwen35llama-7b598878"
    assert (
        variants.resolve_extract_identity(work, corpus, hint) == "extract-qwen35llama"
    )
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    _settings_text, variant = variants.extract_settings_for(foreign_profile, "metrics")
    extract_dir = work / "indexes" / corpus / hint
    extract_dir.mkdir(parents=True)
    saved_text, _ = variants.extract_settings_for(
        foreign_profile, extract_dir / "metrics"
    )
    (extract_dir / "settings.yaml").write_text(saved_text)
    resolved = variants.resolve_extract_identity(work, corpus, hint)
    assert resolved == variant.rsplit("-", 1)[-1]
    assert resolved != "extract-qwen35llama"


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
        extract_variant=hint,
    )
    return candidate


def test_absent_extract_placeholder_matches_candidate_via_hint(tmp_path):
    """Without a sibling extract dir, placeholder identities match by hint."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    candidate = write_downstream_candidate(
        work, corpus, foreign_profile, "extract-qwen35llama-7b598878", "leiden-foreign"
    )
    manifests = work / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "extract-complete.json").write_text(
        json.dumps({"variant": "extract-qwen35llama-99999999"})
    )
    local_profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    resolved = variants.variant_for(
        local_profile, "leiden", corpus, work, fake_runtime()
    )
    assert resolved == candidate.name


def test_present_extract_sibling_resolves_foreign_candidate(tmp_path):
    """With a sibling extract dir, its pattern identity matches both sides."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    hint = "extract-qwen35llama-7b598878"
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    candidate = write_downstream_candidate(
        work, corpus, foreign_profile, hint, "leiden-foreign"
    )
    extract_dir = work / "indexes" / corpus / hint
    extract_dir.mkdir(parents=True)
    saved_text, _ = variants.extract_settings_for(
        foreign_profile, extract_dir / "metrics"
    )
    (extract_dir / "settings.yaml").write_text(saved_text)
    manifests = work / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "extract-complete.json").write_text(json.dumps({"variant": hint}))
    local_profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    assert (
        variants.variant_for(local_profile, "leiden", corpus, work, fake_runtime())
        == candidate.name
    )


def test_smoke_verify_arm_resolved_finds_foreign_dir(tmp_path):
    """Smoke arm verification resolves the built dir instead of a static name."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    foreign_profile = make_profile("192.168.44.2", "/data/other/bench-work")
    candidate = write_downstream_candidate(
        work, corpus, foreign_profile, "extract-qwen35llama-7b598878", "leiden-foreign"
    )
    output = candidate / "output"
    output.mkdir()
    (output / "community_reports.parquet").write_bytes(b"")
    manifests = work / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "extract-complete.json").write_text(
        json.dumps({"variant": "extract-qwen35llama-99999999"})
    )
    local_profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    assert smoke.verify_arm_resolved(
        work, corpus, local_profile, runtime=fake_runtime()
    )


def test_existing_dir_resolves_without_rename(tmp_path):
    """An arbitrarily named legacy directory resolves by recomputed hash."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    candidate = work / "indexes" / corpus / "personality-legacy"
    candidate.mkdir(parents=True)
    settings_text, _ = variants.settings_for(profile, candidate / "metrics")
    (candidate / "settings.yaml").write_text(settings_text)
    assert (
        variants.variant_for(profile, None, corpus, work, fake_runtime())
        == candidate.name
    )


def test_provenance_sha_is_not_trusted_for_matching(tmp_path):
    """A bogus provenance hash cannot make mismatched settings resolve."""
    work = tmp_path / "work"
    corpus = "Novel-X"
    profile = make_profile("127.0.0.1", "/home/luke/bench-work")
    _, desired_variant = variants.settings_for(profile, "metrics")
    changed = make_profile("127.0.0.1", "/home/luke/bench-work")
    changed["roles"]["reader"]["temperature"] = 0.9
    candidate = work / "indexes" / corpus / "leiden-whatever"
    candidate.mkdir(parents=True)
    settings_text, _ = variants.settings_for(changed, candidate / "metrics")
    (candidate / "settings.yaml").write_text(settings_text)
    variants.write_provenance(
        candidate,
        changed,
        None,
        "leiden-whatever",
        desired_variant.rsplit("-", 1)[-1],
        extract_variant=None,
    )
    assert variants.variant_for(profile, None, corpus, work, fake_runtime()) is None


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
        "kind": "query",
        "corpus": "Novel-X",
        "arm": "leiden",
        "profile": "qwen34b",
        "variant": "leiden-aaaaaaaa",
        "settings_sha256": "aaaaaaaa",
        "extract_identity": "extract-qwen35llama",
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
    assert entries[0]["kind"] == "query"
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
            kind="score",
            variant="leiden-bbbbbbbb",
            settings_sha256="bbbbbbbb",
        ),
    ]
    other.write_text("".join(json.dumps(r) + "\n" for r in rows))
    merged = ledger.merge_entries(tmp_path, other)
    assert len(merged) == 2
    kept = next(e for e in merged if e["kind"] == "query")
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
    other.write_text(json.dumps(ledger_entry(kind="score")) + "\n")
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


def test_run_queries_only_unresolved_fails_loudly(tmp_path, monkeypatch):
    """An --only query with no resolvable index exits nonzero."""
    stub_query_profile(monkeypatch)
    monkeypatch.setattr(stages, "variant_for", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(query_args(tmp_path, only="Novel-X"))
    assert raised.value.code == 1
    assert not (tmp_path / "manifests/query-complete-local.json").exists()


def test_run_queries_only_unindexed_fails_loudly(tmp_path, monkeypatch):
    """An --only query whose variant is unindexed exits nonzero."""
    stub_query_profile(monkeypatch)
    monkeypatch.setattr(stages, "variant_for", lambda *args, **kwargs: "leiden-x")
    with pytest.raises(SystemExit) as raised:
        stages.run_queries(query_args(tmp_path, only="Novel-X"))
    assert raised.value.code == 1
    assert not (tmp_path / "manifests/query-complete-local.json").exists()


def test_run_queries_multi_corpus_without_only_still_skips(tmp_path, monkeypatch):
    """Without --only, unresolved corpora are skipped without failing."""
    stub_query_profile(monkeypatch)
    monkeypatch.setattr(stages, "variant_for", lambda *args, **kwargs: None)
    monkeypatch.setattr(stages, "corpus_names", lambda work: ["Novel-X", "Novel-Y"])
    stages.run_queries(query_args(tmp_path, only=None))
    assert (tmp_path / "manifests/query-complete-local.json").exists()

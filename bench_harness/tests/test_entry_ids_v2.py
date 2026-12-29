"""Chained content-addressed entry ids: golden vectors, sensitivity, verify."""

import hashlib

import pytest

from bench_harness.common import ledger
from bench_harness.graphrag import support, variants


def write_communities(index_dir, payload=b"communities-bytes"):
    """Write one communities identity output under an index dir."""
    output = index_dir / "output"
    output.mkdir(parents=True, exist_ok=True)
    (output / "communities.parquet").write_bytes(payload)


def test_parquet_write_is_byte_deterministic(tmp_path):
    """Writing the same pyarrow table twice yields identical bytes."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table(
        {
            "id": pa.array(["a", "b", "c"], type=pa.string()),
            "title": pa.array(["one", "two", "three"], type=pa.string()),
            "score": pa.array([1.5, 2.5, 3.5], type=pa.float64()),
        }
    )
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    pq.write_table(table, first)
    pq.write_table(table, second)
    assert first.read_bytes() == second.read_bytes()


def test_golden_entry_vector_v2(tmp_path):
    """A v2 entry id matches the spec formula recomputed from raw fields."""
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    write_communities(index_dir)
    settings = {"cluster_graph": {"algorithm": "Leiden"}}
    extract_identity = "e" * 64
    stamp = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        settings,
        extract_identity,
        "leiden-x",
        predecessor_entry_ids=["entry-extract-1"],
        output_base_dir=index_dir,
    )
    communities = index_dir / "output/communities.parquet"
    file_sha = hashlib.sha256(communities.read_bytes()).hexdigest()
    expected_output = hashlib.sha256(
        f"output/communities.parquet {file_sha}\n".encode()
    ).hexdigest()
    assert stamp["output_sha256"] == expected_output
    settings_sha = variants.canonical_hash_full(
        settings, extract_identity=extract_identity
    )
    assert stamp["settings_sha256"] == settings_sha
    joined = f"build_communities|Novel-X|leiden|qwen34b|{settings_sha}|{extract_identity}|leiden-x|entry-extract-1|{expected_output}"
    assert stamp["entry_id"] == hashlib.sha256(joined.encode()).hexdigest()


def test_v1_entry_formula_preserved_for_legacy_minting():
    """The seven-field entry formula stays identical for legacy backfill."""
    fields = ["build_index", "Novel-X", None, "testprof", "s" * 64, None, "testprof-x"]
    expected = hashlib.sha256(
        "|".join(str(field or "") for field in fields).encode()
    ).hexdigest()
    assert (
        variants.entry_id_for(
            "build_index", "Novel-X", None, "testprof", "s" * 64, None, "testprof-x"
        )
        == expected
    )


def test_predecessor_change_changes_entry(tmp_path):
    """Changing the extract predecessor changes the build entry id."""
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    write_communities(index_dir)
    settings = {"cluster_graph": {"algorithm": "Leiden"}}
    first = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        settings,
        "e" * 64,
        "leiden-x",
        predecessor_entry_ids=["entry-a"],
        output_base_dir=index_dir,
    )
    second = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        settings,
        "e" * 64,
        "leiden-x",
        predecessor_entry_ids=["entry-b"],
        output_base_dir=index_dir,
    )
    assert first["entry_id"] != second["entry_id"]
    assert first["output_sha256"] == second["output_sha256"]


def test_output_change_changes_entry(tmp_path):
    """Changing communities bytes changes the entry id for identical inputs."""
    settings = {"cluster_graph": {"algorithm": "Leiden"}}
    first_dir = tmp_path / "first/leiden-x"
    second_dir = tmp_path / "second/leiden-x"
    write_communities(first_dir, b"first-bytes")
    write_communities(second_dir, b"second-bytes")
    first = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        settings,
        "e" * 64,
        "leiden-x",
        predecessor_entry_ids=["entry-extract-1"],
        output_base_dir=first_dir,
    )
    second = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        settings,
        "e" * 64,
        "leiden-x",
        predecessor_entry_ids=["entry-extract-1"],
        output_base_dir=second_dir,
    )
    assert first["output_sha256"] != second["output_sha256"]
    assert first["entry_id"] != second["entry_id"]


def test_identical_inputs_and_outputs_mint_identical_entry(tmp_path):
    """Identical settings, predecessors, and outputs mint one entry id."""
    settings = {"cluster_graph": {"algorithm": "Leiden"}}
    stamps = []
    for name in ("first", "second"):
        index_dir = tmp_path / name / "leiden-x"
        write_communities(index_dir)
        stamps.append(
            variants.creation_stamp(
                "build_communities",
                "Novel-X",
                "leiden",
                "qwen34b",
                settings,
                "e" * 64,
                "leiden-x",
                predecessor_entry_ids=["entry-extract-1"],
                output_base_dir=index_dir,
            )
        )
    assert stamps[0]["entry_id"] == stamps[1]["entry_id"]
    assert stamps[0]["settings_sha256"] == stamps[1]["settings_sha256"]


def test_creation_stamp_settings_hash_host_independent(tmp_path):
    """Bench-work and bind-host spellings mint one settings hash and entry."""
    index_dir = tmp_path / "leiden-x"
    write_communities(index_dir)
    first_settings = {
        "data_dir": "{bench_work}/data",
        "api_base": "http://{bind_host}:8000/v1",
    }
    second_settings = {
        "data_dir": "/home/other/bench-work/data",
        "api_base": "http://192.168.1.9:8000/v1",
    }
    assert variants.canonical_hash_full(first_settings) != (
        variants.canonical_hash_full(second_settings)
    )
    stamps = [
        variants.creation_stamp(
            "build_communities",
            "Novel-X",
            "leiden",
            "qwen34b",
            settings,
            "e" * 64,
            "leiden-x",
            predecessor_entry_ids=["entry-extract-1"],
            output_base_dir=index_dir,
        )
        for settings in (first_settings, second_settings)
    ]
    assert stamps[0]["settings_sha256"] == stamps[1]["settings_sha256"]
    assert stamps[0]["entry_id"] == stamps[1]["entry_id"]


def test_query_identity_hash_binds_results_file(tmp_path):
    """The query identity hash follows the assembled results file bytes."""
    results = tmp_path / "Novel-X.json"
    results.write_text("[]")
    first = variants.identity_output_sha256_for("query", results)
    results.write_text('[{"id": "0"}]')
    assert variants.identity_output_sha256_for("query", results) != first


def test_missing_identity_output_fails_loud(tmp_path):
    """Hashing absent identity outputs refuses unbound identity."""
    with pytest.raises(SystemExit, match="missing identity output"):
        variants.output_sha256_for(tmp_path, ("output/communities.parquet",))
    with pytest.raises(SystemExit, match="missing identity output"):
        variants.creation_stamp(
            "build_communities",
            "Novel-X",
            "leiden",
            "qwen34b",
            {"cluster_graph": {"algorithm": "Leiden"}},
            "e" * 64,
            "leiden-x",
            predecessor_entry_ids=["entry-extract-1"],
            output_base_dir=tmp_path,
        )


def test_verify_on_resolve_tampered_output_fails_loud(tmp_path):
    """A tampered v2 identity output fails resolve naming the entry."""
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    write_communities(index_dir)
    ledger.append_entry(
        tmp_path,
        {
            "kind": "build_communities",
            "corpus": "Novel-X",
            "arm": "leiden",
            "profile": "qwen34b",
            "variant": "leiden-x",
            "settings_sha256": "a" * 64,
            "extract_identity": "b" * 64,
            "entry_id": "entry-v2-1",
            "path": "indexes/Novel-X/leiden-x",
            "exit_code": 0,
            "output_sha256": variants.identity_output_sha256_for(
                "build_communities", index_dir
            ),
            "predecessor_entry_ids": ["entry-extract-1"],
        },
    )
    record, resolved = support.resolve_entry(tmp_path, "entry-v2-1")
    assert resolved == index_dir
    assert record["output_sha256"] is not None
    (index_dir / "output/communities.parquet").write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="entry-v2-1"):
        support.resolve_entry(tmp_path, "entry-v2-1")


def test_v1_record_without_output_hash_resolves(tmp_path):
    """A v1 record with no output hash resolves without verification."""
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    index_dir.mkdir(parents=True)
    ledger.append_entry(
        tmp_path,
        {
            "kind": "build_communities",
            "corpus": "Novel-X",
            "arm": "leiden",
            "profile": "qwen34b",
            "variant": "leiden-x",
            "settings_sha256": "a" * 64,
            "extract_identity": "b" * 64,
            "entry_id": "entry-v1-1",
            "path": "indexes/Novel-X/leiden-x",
            "exit_code": 0,
        },
    )
    record, resolved = support.resolve_entry(tmp_path, "entry-v1-1")
    assert record["entry_id"] == "entry-v1-1"
    assert resolved == index_dir


def test_stamp_fields_flow_into_provenance_and_record(tmp_path):
    """Stamp output and predecessor fields land in provenance and records."""
    index_dir = tmp_path / "indexes/Novel-X/leiden-x"
    write_communities(index_dir)
    stamp = variants.creation_stamp(
        "build_communities",
        "Novel-X",
        "leiden",
        "qwen34b",
        {"cluster_graph": {"algorithm": "Leiden"}},
        "e" * 64,
        "leiden-x",
        predecessor_entry_ids=["entry-extract-1"],
        output_base_dir=index_dir,
    )
    payload = variants.write_provenance(
        index_dir,
        "qwen34b",
        "leiden",
        "leiden-x",
        stamp["settings_sha256"],
        extract_identity=stamp["extract_identity"],
        entry_id=stamp["entry_id"],
        output_sha256=stamp["output_sha256"],
        predecessor_entry_ids=stamp["predecessor_entry_ids"],
    )
    assert payload["output_sha256"] == stamp["output_sha256"]
    assert payload["predecessor_entry_ids"] == ["entry-extract-1"]
    stored = ledger.append_entry(
        tmp_path,
        support.stage_event(
            tmp_path,
            None,
            "build_communities",
            "Novel-X",
            "leiden",
            "qwen34b",
            "leiden-x",
            index_dir,
            stamp["entry_id"],
            stamp["settings_sha256"],
            stamp["extract_identity"],
            None,
            output_sha256=stamp["output_sha256"],
            predecessor_entry_ids=stamp["predecessor_entry_ids"],
        ),
    )
    assert stored["output_sha256"] == stamp["output_sha256"]
    assert stored["predecessor_entry_ids"] == ["entry-extract-1"]

"""Two-stage mock-model smoke over the min-csv fixture.

Builds full, Stage-A extract, and Stage-B downstream settings with the
bench profile translation, swaps every model to a mock after loading, runs all
three pipelines in-process, and checks the frozen-graph partition against the
standard run plus zero summarisation calls downstream. Models are mocked
after load because the profile translation emits litellm blocks; the fixture
input is csv where the profile translation emits text.
"""


def entity_response():
    """Return a mock extraction response with two disconnected triangles."""
    lines = [
        f'("entity"<|>{title}<|>PERSON<|>{desc})'
        for title, desc in (
            ("ALPHA", "Alpha is a person"),
            ("BRAVO", "Bravo is a person"),
            ("CHARLIE", "Charlie is a person"),
            ("DELTA", "Delta is a person"),
            ("ECHO", "Echo is a person"),
            ("FOXTROT", "Foxtrot is a person"),
        )
    ]
    lines += [
        f'("relationship"<|>{source}<|>{target}<|>{desc}<|>2)'
        for source, target, desc in (
            ("ALPHA", "BRAVO", "Alpha and Bravo know each other"),
            ("ALPHA", "CHARLIE", "Alpha and Charlie know each other"),
            ("BRAVO", "CHARLIE", "Bravo and Charlie know each other"),
            ("DELTA", "ECHO", "Delta and Echo know each other"),
            ("DELTA", "FOXTROT", "Delta and Foxtrot know each other"),
            ("ECHO", "FOXTROT", "Echo and Foxtrot know each other"),
        )
    ]
    return "\n##\n".join(lines)


REPORT = (
    '{"title": "Community report", "summary": "A summary.", "rating": 5.0,'
    ' "rating_explanation": "Because.",'
    ' "findings": [{"summary": "A finding.", "explanation": "Why."}]}'
)

SENTINEL = "SENTINEL_SUMMARIZED_DESCRIPTION"
SUMMARY = "Summarized description."


def write_project(root, settings, fixture_input):
    """Write one smoke project root with settings and fixture inputs."""
    import shutil

    (root / "input").mkdir(parents=True, exist_ok=True)
    for source in sorted(fixture_input.iterdir()):
        if source.is_file():
            shutil.copy(source, root / "input" / source.name)
    settings = dict(settings)
    settings["input"] = {"type": "csv"}
    import yaml

    (root / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))


def mock_models(config, root, summarize_response):
    """Swap a loaded config's models to mocks rooted under the project."""
    import copy

    config.concurrent_requests = 1
    config.input.encoding = "utf-8-sig"
    config.input_storage.base_dir = str(root / "input")
    config.output_storage.base_dir = str(root / "output")
    config.reporting.base_dir = str(root / "logs")
    config.cache.storage.base_dir = str(root / "cache")
    config.vector_store.db_uri = str(root / "output" / "lancedb")
    extraction = config.completion_models["extraction_model"]
    extraction.type = "mock"
    extraction.mock_responses = [entity_response()]
    reader = config.completion_models["reader_model"]
    reader.type = "mock"
    reader.mock_responses = [REPORT]
    summarize = copy.deepcopy(extraction)
    summarize.mock_responses = [summarize_response]
    config.completion_models["summarize_model"] = summarize
    config.summarize_descriptions.completion_model_id = "summarize_model"
    config.community_reports.completion_model_id = "reader_model"
    embedding = config.embedding_models["default_embedding_model"]
    embedding.type = "mock"
    embedding.mock_responses = [0.0] * 3072
    for model in list(config.completion_models.values()) + list(
        config.embedding_models.values()
    ):
        if model.metrics:
            model.metrics.base_dir = str(root / "metrics")
    config.cluster_graph.seed = 42
    config.cluster_graph.use_lcc = False
    return config


def run_project(root, method_name, summarize_response):
    """Load a smoke project, mock its models, and run one indexing method."""
    import asyncio
    import os

    os.environ.setdefault("GRAPHRAG_API_KEY", "mock")

    from graphrag.api.index import build_index
    from graphrag.config.enums import IndexingMethod
    from graphrag.config.load_config import load_config

    config = mock_models(load_config(root), root, summarize_response)
    outputs = asyncio.run(
        build_index(config, method=getattr(IndexingMethod, method_name))
    )
    names = [output.workflow for output in outputs]
    errors = [
        f"{output.workflow}: {output.error}"
        for output in outputs
        if output.error is not None
    ]
    print(f"{root.name} method={method_name} workflows={names}")
    if errors:
        raise SystemExit(f"errors in {root.name}: {errors}")
    return names


def level0_partition(output_dir):
    """Return level-0 community member-title sets from an output directory."""
    import pandas as pd

    entities = pd.read_parquet(output_dir / "entities.parquet")
    communities = pd.read_parquet(output_dir / "communities.parquet")
    title_of = dict(zip(entities["id"], entities["title"], strict=True))
    if "level" in communities.columns:
        communities = communities[communities["level"] == 0]
    return {
        frozenset(title_of[entity_id] for entity_id in row)
        for row in communities["entity_ids"]
    }


def cache_file_count(root, stage):
    """Return the cache file count recorded for one workflow stage."""
    directory = root / "cache" / stage
    return (
        len([path for path in directory.rglob("*") if path.is_file()])
        if directory.exists()
        else 0
    )


def main():
    """Run the full, extract, and downstream smoke pipelines and check gates G1/G2."""
    import argparse
    import shutil
    from pathlib import Path

    import pandas as pd
    import yaml

    from bench_harness.graphrag.profile_settings import (
        extract_graph_settings,
        index_settings,
        post_extract_settings,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("/tmp/two-stage-smoke"))
    parser.add_argument(
        "--fixture-input",
        type=Path,
        default=Path("/home/luke/git/masters/graphrag/tests/fixtures/min-csv/input"),
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "graphrag/profiles/qwen25-7b-awq-vllm.yaml",
    )
    args = parser.parse_args()

    if args.work.exists():
        shutil.rmtree(args.work)
    profile = yaml.safe_load(args.profile.read_text())
    full_root = args.work / "full"
    extract_root = args.work / "extract"
    arm_root = args.work / "arm"
    write_project(
        full_root,
        index_settings(profile, str(full_root / "metrics")),
        args.fixture_input,
    )
    write_project(
        extract_root,
        extract_graph_settings(profile, str(extract_root / "metrics")),
        args.fixture_input,
    )
    downstream = post_extract_settings(
        profile,
        arm_config={"cluster_graph": {"algorithm": "Leiden"}},
        extract_dir=str(extract_root / "output"),
        metrics_dir=str(arm_root / "metrics"),
    )
    write_project(arm_root, downstream, args.fixture_input)

    run_project(full_root, "Standard", SUMMARY)
    extract_workflows = run_project(extract_root, "Standard", SUMMARY)
    arm_workflows = run_project(arm_root, "Graph", SENTINEL)

    expected_extract = [
        "load_input_documents",
        "create_base_text_units",
        "create_final_documents",
        "extract_graph",
        "finalize_graph",
    ]
    assert extract_workflows == expected_extract, extract_workflows
    assert "load_graph" in arm_workflows and "extract_graph" not in arm_workflows, (
        arm_workflows
    )

    full_partition = level0_partition(full_root / "output")
    arm_partition = level0_partition(arm_root / "output")
    print(f"full level-0 partition: {sorted(sorted(s) for s in full_partition)}")
    print(f"arm  level-0 partition: {sorted(sorted(s) for s in arm_partition)}")
    assert full_partition == arm_partition, "G1 failed: level-0 partitions differ"

    frozen = pd.read_parquet(extract_root / "output/entities.parquet")
    full_entities = pd.read_parquet(full_root / "output/entities.parquet")
    assert set(frozen["title"]) == set(full_entities["title"]), (
        "frozen graph titles differ from full run"
    )
    frozen_counts = {
        name: len(pd.read_parquet(extract_root / "output" / f"{name}.parquet"))
        for name in ("entities", "relationships", "text_units")
    }
    print(f"frozen graph counts: {frozen_counts}")

    arm_entities = pd.read_parquet(arm_root / "output/entities.parquet")
    assert (
        not arm_entities["description"]
        .astype(str)
        .str.contains(SENTINEL, regex=False)
        .any()
    ), "G2 failed: downstream summarisation sentinel present"
    summarize_cache = cache_file_count(arm_root, "summarize_descriptions")
    report_cache = cache_file_count(arm_root, "community_reporting")
    reports = pd.read_parquet(arm_root / "output/community_reports.parquet")
    print(f"arm summarize_descriptions cache files: {summarize_cache}")
    print(
        f"arm community_reporting cache files: {report_cache}, reports rows: {len(reports)}"
    )
    assert summarize_cache == 0, (
        "G2 failed: downstream summarisation cache entries present"
    )
    assert len(reports) > 0, "downstream community reports missing"
    print("SMOKE PASS")


if __name__ == "__main__":
    main()

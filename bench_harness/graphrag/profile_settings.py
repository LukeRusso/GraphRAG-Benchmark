"""Translate a bench profile schema to GraphRAG settings.

The translated settings follow this fork's microsoft/graphrag settings schema,
with Bench Appendix H.2 indexing values. Secrets are referenced by environment
variable name, never written into the file.
"""


def model_settings(role, metrics_dir=None, is_embedding=False):
    """Return one completion/embedding model settings block for a profile role."""
    call_args = {"temperature": role.get("temperature", 0.0)}
    if role.get("max_tokens"):
        call_args["max_tokens"] = role["max_tokens"]
    if role.get("call_args"):
        call_args.update(role["call_args"])
    block = {
        "type": "litellm",
        "model_provider": role["provider"],
        "model": role["model"],
        "call_args": call_args,
        "metrics": {
            "writer": "file",
            "base_dir": str(metrics_dir) if metrics_dir else "metrics",
        },
        "request_timeout": role.get("request_timeout", 600.0),
        "retry": {"type": "exponential_backoff", "max_retries": 3},
    }
    if role["provider"] == "ollama":
        block["api_base"] = role["base_url"]
        block["auth_method"] = "api_key"
        block["api_key"] = "ollama"
    else:
        if role.get("base_url"):
            block["api_base"] = role["base_url"]
        elif role.get("base_url_env"):
            block["api_base"] = "${" + role["base_url_env"] + "}"
        block["auth_method"] = "api_key"
        block["api_key"] = "${GRAPHRAG_API_KEY}"
    return block


def index_settings(profile, metrics_dir=None):
    """Return the settings dictionary for a loaded profile."""
    idx = profile["indexing"]
    roles = profile["roles"]
    return {
        "concurrent_requests": profile.get("llm_concurrent_requests", 1),
        "completion_models": {
            "extraction_model": model_settings(roles["extraction"], metrics_dir),
            "reader_model": model_settings(roles["reader"], metrics_dir),
        },
        "embedding_models": {
            "default_embedding_model": model_settings(
                roles["embedding"], metrics_dir, is_embedding=True
            ),
        },
        "input": {"type": "text"},
        "chunking": {
            "type": "tokens",
            "size": idx["chunk_size"],
            "overlap": idx["chunk_overlap"],
            "encoding_model": "o200k_base",
        },
        "input_storage": {"type": "file", "base_dir": "input"},
        "output_storage": {"type": "file", "base_dir": "output"},
        "reporting": {"type": "file", "base_dir": "logs"},
        "cache": {
            "type": "json",
            "storage": {"type": "file", "base_dir": "cache"},
        },
        "vector_store": {"type": "lancedb", "db_uri": "output/lancedb"},
        "embed_text": {"embedding_model_id": "default_embedding_model"},
        "extract_graph": {
            "completion_model_id": "extraction_model",
            "max_gleanings": 1,
        },
        "summarize_descriptions": {
            "completion_model_id": "extraction_model",
            "max_length": idx["summarize_descriptions_max_length"],
        },
        "cluster_graph": {
            "algorithm": idx["cluster_algorithm"],
            "max_cluster_size": idx["max_cluster_size"],
        },
        "extract_claims": {"enabled": False, "completion_model_id": "extraction_model"},
        "community_reports": {
            "completion_model_id": "extraction_model",
            "max_length": idx["community_report_max_length"],
            "max_input_length": idx["community_report_max_input_length"],
        },
        "snapshots": {"graphml": False, "embeddings": False},
        "local_search": {
            "completion_model_id": "reader_model",
            "embedding_model_id": "default_embedding_model",
        },
        "global_search": {"completion_model_id": "reader_model"},
        "basic_search": {
            "completion_model_id": "reader_model",
            "embedding_model_id": "default_embedding_model",
        },
    }


EXTRACT_WORKFLOWS = [
    "load_input_documents",
    "create_base_text_units",
    "create_final_documents",
    "extract_graph",
    "finalize_graph",
]


def extract_graph_settings(profile, metrics_dir=None):
    """Return Stage-A settings truncated at finalize_graph."""
    settings = index_settings(profile, metrics_dir)
    settings["workflows"] = list(EXTRACT_WORKFLOWS)
    return settings


def post_extract_settings(profile, arm_config=None, extract_dir=None, metrics_dir=None):
    """Return Stage-B graph-method settings reading a frozen Stage-A graph.

    arm_config overrides are merged over the profile settings, with
    cluster_graph merged key-wise; extract_dir points graph_input_storage
    at the Stage-A output directory holding the supplied parquet tables.
    """
    settings = index_settings(profile, metrics_dir)
    if extract_dir is not None:
        settings["graph_input_storage"] = {"type": "file", "base_dir": str(extract_dir)}
    for key, value in (arm_config or {}).items():
        if key == "cluster_graph":
            settings["cluster_graph"] = {**settings["cluster_graph"], **value}
        else:
            settings[key] = value
    return settings


def main(argv=None):
    """Write GraphRAG settings for one corpus project root from a profile."""
    import argparse
    from pathlib import Path

    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cluster-algorithm", default=None)
    parser.add_argument("--metrics-dir", default=None)
    parser.add_argument(
        "--stage", choices=["full", "extract", "downstream"], default="full"
    )
    parser.add_argument("--extract-dir", default=None)
    args = parser.parse_args(argv)

    profile = yaml.safe_load(args.profile.read_text())
    if args.cluster_algorithm:
        profile["indexing"]["cluster_algorithm"] = args.cluster_algorithm
    if args.stage == "extract":
        settings = extract_graph_settings(profile, args.metrics_dir)
    elif args.stage == "downstream":
        settings = post_extract_settings(
            profile, extract_dir=args.extract_dir, metrics_dir=args.metrics_dir
        )
    else:
        settings = index_settings(profile, args.metrics_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(settings, sort_keys=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

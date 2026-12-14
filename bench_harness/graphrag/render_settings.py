"""Render a GraphRAG settings.yaml from a bench-harness profile.

The rendered file follows this fork's microsoft/graphrag settings schema, with
Bench Appendix H.2 indexing values. Secrets are referenced by environment
variable name, never written into the file.
"""


def model_block(role, metrics_dir=None, is_embedding=False):
    """Return one completion/embedding model settings block for a profile role."""
    call_args = {"temperature": role.get("temperature", 0.0)}
    if role.get("max_tokens"):
        call_args["max_tokens"] = role["max_tokens"]
    block = {
        "type": "litellm",
        "model_provider": role["provider"],
        "model": role["model"],
        "call_args": call_args,
        "metrics": {"writer": "file", "base_dir": str(metrics_dir) if metrics_dir else "metrics"},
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


def render(profile, metrics_dir=None):
    """Return the settings dictionary for a loaded profile."""
    idx = profile["indexing"]
    roles = profile["roles"]
    return {
        "concurrent_requests": profile.get("llm_concurrent_requests", 1),
        "completion_models": {
            "extraction_model": model_block(roles["extraction"], metrics_dir),
            "reader_model": model_block(roles["reader"], metrics_dir),
        },
        "embedding_models": {
            "default_embedding_model": model_block(roles["embedding"], metrics_dir, is_embedding=True),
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


def main(argv=None):
    """Render settings.yaml for one corpus project root from a profile."""
    import argparse
    from pathlib import Path

    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cluster-algorithm", default=None)
    parser.add_argument("--metrics-dir", default=None)
    args = parser.parse_args(argv)

    profile = yaml.safe_load(args.profile.read_text())
    if args.cluster_algorithm:
        profile["indexing"]["cluster_algorithm"] = args.cluster_algorithm
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(render(profile, args.metrics_dir), sort_keys=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

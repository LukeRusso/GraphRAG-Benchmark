"""Run microsoft/graphrag against GraphRAG-Bench questions for one corpus.

Loads a built index snapshot through GraphRAG's query API and writes Bench-schema
results plus an id/timing sidecar, resuming from any existing sidecar.
"""


def load_snapshot(output_dir):
    """Load the index parquet tables from a GraphRAG output directory."""
    import pandas as pd

    tables = {}
    for name in (
        "entities",
        "relationships",
        "communities",
        "community_reports",
        "text_units",
    ):
        tables[name] = pd.read_parquet(output_dir / f"{name}.parquet")
    covariates_path = output_dir / "covariates.parquet"
    tables["covariates"] = (
        pd.read_parquet(covariates_path) if covariates_path.exists() else None
    )
    return tables


def render_context(context_data):
    """Render context_data into (pieces, ids) with retrieval order preserved."""
    pieces = []
    ids = {}
    if context_data is None:
        return pieces, ids
    if isinstance(context_data, str):
        return [context_data], ids
    items = (
        context_data.items()
        if isinstance(context_data, dict)
        else enumerate(context_data)
    )
    for name, frame in items:
        if frame is None:
            continue
        if hasattr(frame, "columns"):
            if "id" in frame.columns:
                ids[str(name)] = [str(v) for v in frame["id"].tolist()]
            for row in frame.to_dict("records"):
                parts = [
                    f"{k}: {v}"
                    for k, v in row.items()
                    if isinstance(v, str) and v.strip()
                ]
                if parts:
                    pieces.append(f"[{name}] " + " | ".join(parts))
        elif isinstance(frame, str) and frame.strip():
            pieces.append(frame)
    return pieces, ids


def response_text(response):
    """Return a response value as plain text."""
    if isinstance(response, str):
        return response
    import json

    return json.dumps(response, default=str)


async def run_question(mode, config, tables, question, community_level, response_type):
    """Answer one question, returning response/context/mode/contributing/metrics."""
    from graphrag.api.query import basic_search, global_search, local_search

    if mode == "local":
        response, context_data = await local_search(
            config=config,
            entities=tables["entities"],
            communities=tables["communities"],
            community_reports=tables["community_reports"],
            text_units=tables["text_units"],
            relationships=tables["relationships"],
            covariates=tables["covariates"],
            community_level=community_level,
            response_type=response_type,
            query=question,
        )
        return response, context_data, None, None, None
    if mode == "global":
        (
            response,
            context_data,
            contributing_context_data,
            attribution_mode,
            metrics,
        ) = await global_search(
            config=config,
            entities=tables["entities"],
            communities=tables["communities"],
            community_reports=tables["community_reports"],
            community_level=community_level,
            dynamic_community_selection=False,
            response_type=response_type,
            query=question,
            return_contributing=True,
            return_metrics=True,
        )
        return (
            response,
            context_data,
            attribution_mode,
            contributing_context_data,
            metrics,
        )
    response, context_data = await basic_search(
        config=config,
        text_units=tables["text_units"],
        response_type=response_type,
        query=question,
    )
    return response, context_data, None, None, None


async def main_async(args):
    """Run all pending questions for one corpus and mode."""
    import asyncio
    import json
    import time

    from graphrag.config.load_config import load_config

    if not args.root.exists():
        raise SystemExit(f"project root not found: {args.root}")
    config = load_config(args.root)
    tables = load_snapshot(args.root / "output")
    questions = [
        q
        for q in json.loads(args.questions_file.read_text())
        if q["source"] == args.corpus
    ]
    if args.max_questions:
        questions = questions[: args.max_questions]

    done = {}
    if args.sidecar.exists():
        for line in args.sidecar.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["id"]] = record

    sidecar = args.sidecar.open("a")
    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()

    async def answer(question):
        """Answer one question under the concurrency semaphore and record it."""
        async with semaphore:
            started = time.time()
            for attempt in range(3):
                print(
                    f"dispatch {question['id']} ({args.mode}) attempt {attempt + 1}",
                    flush=True,
                )
                try:
                    (
                        response,
                        context_data,
                        attribution_mode,
                        contributing_context_data,
                        metrics,
                    ) = await asyncio.wait_for(
                        run_question(
                            args.mode,
                            config,
                            tables,
                            question["question"],
                            args.community_level,
                            args.response_type,
                        ),
                        timeout=args.question_timeout,
                    )
                    break
                except TimeoutError:
                    if attempt < 2:
                        print(
                            f"question {question['id']} timed out after {args.question_timeout}s; retrying",
                            flush=True,
                        )
                        continue
                    raise
            pieces, ids = render_context(
                contributing_context_data
                if contributing_context_data is not None
                else context_data
            )
            effective_attribution_mode = (
                attribution_mode
                if contributing_context_data is not None and attribution_mode
                else "all"
            )
            sidecar_record = {
                "id": question["id"],
                "mode": args.mode,
                "elapsed_s": round(time.time() - started, 3),
                "context_pieces": len(pieces),
                "context_chars": sum(len(p) for p in pieces),
                "context_ids": ids,
                "attribution_mode": effective_attribution_mode,
            }
            index_entry_id = getattr(args, "index_entry_id", None)
            if index_entry_id is not None:
                sidecar_record["index_entry_id"] = index_entry_id
            if metrics is not None:
                sidecar_record["prompt_tokens"] = metrics["prompt_tokens"]
                sidecar_record["output_tokens"] = metrics["output_tokens"]
                sidecar_record["llm_calls"] = metrics["llm_calls"]
                sidecar_record["phase_elapsed_s"] = metrics["phase_elapsed_s"]
            async with write_lock:
                sidecar.write(json.dumps(sidecar_record) + "\n")
                sidecar.flush()
            print(f"answered {question['id']} ({args.mode})", flush=True)
            return {
                "id": question["id"],
                "question": question["question"],
                "source": question["source"],
                "context": pieces,
                "evidence": question.get("evidence"),
                "question_type": question.get("question_type"),
                "generated_answer": response_text(response),
                "ground_truth": question.get("answer"),
                "attribution_mode": effective_attribution_mode,
            }

    pending = [q for q in questions if q["id"] not in done]
    gathered = await asyncio.gather(
        *(answer(q) for q in pending), return_exceptions=True
    )
    sidecar.close()

    results = []
    failures = 0
    for failed_question, result in zip(pending, gathered, strict=True):
        if isinstance(result, BaseException):
            failures += 1
            print(
                f"question {failed_question['id']} failed: {type(result).__name__}: {result}",
                flush=True,
            )
        else:
            results.append(result)

    all_records = {}
    for line in args.sidecar.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            all_records[record["id"]] = record
    final = []
    by_id = {r["id"]: r for r in results}
    for question in questions:
        if question["id"] in by_id:
            final.append(by_id[question["id"]])
        elif question["id"] in all_records and args.results.exists():
            existing = {r["id"]: r for r in json.loads(args.results.read_text())}
            if question["id"] in existing:
                final.append(existing[question["id"]])
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(final, indent=2, ensure_ascii=False))
    print(f"wrote {len(final)} results to {args.results}")
    if failures:
        raise SystemExit(1)


def main(argv=None):
    """Parse arguments and run the runner."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--questions-file", required=True, type=Path)
    parser.add_argument("--mode", choices=["local", "global", "basic"], default="local")
    parser.add_argument("--community-level", type=int, default=2)
    parser.add_argument("--response-type", default="multiple paragraphs")
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--question-timeout", type=float, default=7200)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--index-entry-id", default=None)
    args = parser.parse_args(argv)

    import asyncio

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

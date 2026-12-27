"""Score Bench results with the patched drivers and record accounted summaries.

Runs the fork's generation/retrieval evaluators as subprocesses, then adds
truncation accounting and provenance that the stock summary output omits.
"""


def truncation_stats(results):
    """Return per-question truncation flags against the Bench metrics' caps."""
    stats = []
    for record in results:
        context = record.get("context") or []
        pieces = context if isinstance(context, list) else [str(context)]
        joined = "\n".join(pieces)
        answer = record.get("generated_answer") or ""
        stats.append(
            {
                "id": record.get("id"),
                "context_chars": len(joined),
                "answer_chars": len(answer),
                "over_retrieval_cap_20000": len(joined) > 20000,
                "over_coverage_cap_3000": len(answer) > 3000,
                "over_faithfulness_context_cap_10000": len(joined) > 10000,
            }
        )
    return stats


def run_driver(bench_root, python, module, args, results_file, output_file, extra):
    """Run one Bench evaluator CLI and return its parsed summary output."""
    import json
    import subprocess

    cmd = [
        str(python),
        "-m",
        module,
        "--mode",
        args.judge_mode,
        "--model",
        args.judge_model,
        "--data_file",
        str(results_file),
        "--output_file",
        str(output_file),
        *extra,
    ]
    cmd += ["--timeout", str(args.timeout)]
    if module == "Evaluation.generation_eval" and args.raw_log:
        cmd += ["--raw_log", str(args.raw_log)]
    cmd += ["--base_url", args.base_url, "--max_concurrent", str(args.max_concurrent)]
    subprocess.run(cmd, cwd=bench_root, check=True)
    return json.loads(output_file.read_text())


def bench_fork_sha(bench_root):
    """Return the bench fork commit at bench_root."""
    import subprocess

    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=bench_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _load_json_if_parses(path):
    """Return the JSON parsed from path, or None when missing or corrupt."""
    import json

    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _resumable_phase_output(out_dir, phase, fingerprint, output_name, counts_name=None):
    """Return parsed phase output when its marker fingerprint still matches."""
    marker = _load_json_if_parses(out_dir / f"{phase}.provenance.json")
    if not isinstance(marker, dict) or marker.get("phase") != phase:
        return None
    if any(marker.get(key) != value for key, value in fingerprint.items()):
        return None
    output = _load_json_if_parses(out_dir / output_name)
    if output is None:
        return None
    if counts_name is not None and _load_json_if_parses(out_dir / counts_name) is None:
        return None
    return output


def _write_phase_marker(out_dir, phase, fingerprint):
    """Best-effort write of one phase fingerprint marker."""
    import json
    import sys

    marker_path = out_dir / f"{phase}.provenance.json"
    try:
        marker_path.write_text(json.dumps({"phase": phase, **fingerprint}, indent=2))
    except OSError as error:
        print(f"warning: could not write {marker_path}: {error}", file=sys.stderr)


def main(argv=None):
    """Score one results file and write summary, truncations, and provenance."""
    import argparse
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", required=True, type=Path)
    parser.add_argument("--bench-python", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--judge-mode", choices=["API", "ollama"], default="API")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-concurrent", type=int, default=16)
    parser.add_argument("--raw-log", type=Path, default=None)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.results.read_text())
    extra = ["--num_samples", str(args.num_samples)] if args.num_samples else []

    fork_sha = bench_fork_sha(args.bench_root)
    fingerprint = {
        "results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
        "judge_mode": args.judge_mode,
        "judge_model": args.judge_model,
        "bench_fork_sha": fork_sha,
    }

    generation = _resumable_phase_output(
        args.out_dir,
        "generation",
        fingerprint,
        "generation.json",
        "generation_counts.json",
    )
    if generation is None:
        generation = run_driver(
            args.bench_root,
            args.bench_python,
            "Evaluation.generation_eval",
            args,
            args.results,
            args.out_dir / "generation.json",
            extra,
        )
        _write_phase_marker(args.out_dir, "generation", fingerprint)
    retrieval = _resumable_phase_output(
        args.out_dir, "retrieval", fingerprint, "retrieval.json"
    )
    if retrieval is None:
        retrieval = run_driver(
            args.bench_root,
            args.bench_python,
            "Evaluation.retrieval_eval",
            args,
            args.results,
            args.out_dir / "retrieval.json",
            extra,
        )
        _write_phase_marker(args.out_dir, "retrieval", fingerprint)

    truncations = truncation_stats(results)
    (args.out_dir / "truncations.json").write_text(json.dumps(truncations, indent=2))

    counts = {}
    for counts_path in sorted(args.out_dir.glob("*_counts.json")):
        counts[counts_path.name] = json.loads(counts_path.read_text())

    provenance = {
        "bench_fork_sha": fork_sha,
        "results_sha256": fingerprint["results_sha256"],
        "judge_mode": args.judge_mode,
        "judge_model": args.judge_model,
        "judge_temperature": 0.0,
        "judge_seed": 42,
        "judge_timeout_s": args.timeout,
        "embedding_model": "BAAI/bge-large-en-v1.5",
        "timeout_s": args.timeout,
        "n_questions": len(results),
        "n_truncated_retrieval": sum(
            s["over_retrieval_cap_20000"] for s in truncations
        ),
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    summary = {
        "generation": generation,
        "retrieval": retrieval,
        "counts": counts,
        "provenance": provenance,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()

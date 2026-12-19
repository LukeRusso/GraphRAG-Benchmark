"""Prepare Bench corpora and questions for GraphRAG indexing.

Reads the pinned fork's Datasets/ files and writes one text input per corpus plus
count/hash manifests under the work directory. Deterministic for a fixed Bench SHA.
"""


def corpus_records(bench_root):
    """Yield (corpus_name, text) for every corpus record in the Bench datasets."""
    import json

    novel = json.loads((bench_root / "Datasets/Corpus/novel.json").read_text())
    for record in novel:
        yield record["corpus_name"], record["context"]
    medical = json.loads((bench_root / "Datasets/Corpus/medical.json").read_text())
    yield medical["corpus_name"], medical["context"]


def token_count(text):
    """Return (count, method) using cl100k_base when available, else a chars/4 estimate."""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text)), "cl100k_base"
    except (ImportError, KeyError, ValueError):
        return len(text) // 4, "chars_div_4_estimate"


def sha256_text(text):
    """Return the SHA-256 hex digest of a string."""
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def main(argv=None):
    """Write corpus inputs and manifests for every Bench corpus."""
    import argparse
    import json
    from collections import Counter
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    inputs = args.work_dir / "inputs"
    manifests = args.work_dir / "manifests"
    inputs.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)

    corpus_manifest = []
    for name, text in corpus_records(args.bench_root):
        (inputs / f"{name}.txt").write_text(text)
        tokens, method = token_count(text)
        corpus_manifest.append(
            {
                "corpus_name": name,
                "chars": len(text),
                "tokens": tokens,
                "token_method": method,
                "sha256": sha256_text(text),
            }
        )
    (manifests / "corpus.json").write_text(json.dumps(corpus_manifest, indent=2))

    questions_manifest = {"total": 0, "by_source_type": {}, "files": {}}
    for subset in ("novel", "medical"):
        path = args.bench_root / f"Datasets/Questions/{subset}_questions.json"
        raw = path.read_bytes()
        questions = json.loads(raw)
        questions_manifest["total"] += len(questions)
        questions_manifest["files"][subset] = sha256_text(raw.decode())
        counts = Counter((q["source"], q["question_type"]) for q in questions)
        for (source, qtype), n in sorted(counts.items()):
            questions_manifest["by_source_type"][f"{source}|{qtype}"] = n
    (manifests / "questions.json").write_text(
        json.dumps(questions_manifest, indent=2, sort_keys=True)
    )

    total_tokens = sum(c["tokens"] for c in corpus_manifest)
    print(
        f"corpora={len(corpus_manifest)} tokens={total_tokens} questions={questions_manifest['total']}"
    )


if __name__ == "__main__":
    main()

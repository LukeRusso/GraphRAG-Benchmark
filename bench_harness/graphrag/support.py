"""Shared helpers for Bench harness stages and jobs."""

import json
import os
import tempfile
from pathlib import Path


def load_profile(path, runtime=None):
    """Load a profile YAML file."""
    import yaml

    from bench_harness.common.runtime import load_runtime, substitute

    return substitute(yaml.safe_load(path.read_text()), runtime or load_runtime())


def is_extracted(index_dir):
    """Return True when the Stage-A frozen graph tables are present."""
    return all(
        (index_dir / "output" / f"{name}.parquet").exists()
        for name in ("entities", "relationships", "text_units")
    )


def corpus_names(work):
    """Return corpus names in manifest order."""
    import json

    return [
        c["corpus_name"]
        for c in json.loads((work / "manifests/corpus.json").read_text())
    ]


def questions_file(bench_root, corpus):
    """Return the Bench questions file for a corpus."""
    subset = "medical" if corpus == "Medical" else "novel"
    return bench_root / f"Datasets/Questions/{subset}_questions.json"


def write_json(path, payload):
    """Write a JSON payload atomically, creating parent directories."""
    path = Path(path)
    text = json.dumps(payload, indent=2, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def sha256_file(path):
    """Return the sha256 hex digest of a file, or None when absent."""
    import hashlib

    path = Path(path)
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet_counts(index_dir):
    """Return row counts for the standard index parquet tables."""
    import pandas as pd

    counts = {}
    for name in (
        "entities",
        "relationships",
        "communities",
        "community_reports",
        "text_units",
    ):
        path = index_dir / "output" / f"{name}.parquet"
        counts[name] = len(pd.read_parquet(path)) if path.exists() else None
    return counts


def is_indexed(index_dir):
    """Return True when the index snapshot is complete."""
    return (index_dir / "output/community_reports.parquet").exists()


def sync_paths(paths, target):
    """Rsync the given paths to a laptop-side mirror directory."""
    import subprocess

    existing = [str(p) for p in paths if p.exists()]
    if not existing or not target:
        return
    subprocess.run(["rsync", "-a", *existing, target], check=False)


def gpu_snapshot():
    """Return the first GPU's utilisation snapshot, or None when unavailable."""
    import subprocess

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0:
            return None
        util_pct, mem_used_mib, temp_c, power_w = [
            float(part) for part in result.stdout.splitlines()[0].split(",")
        ][:4]
    except (
        AttributeError,
        IndexError,
        OSError,
        TypeError,
        ValueError,
        subprocess.TimeoutExpired,
    ):
        return None
    return {
        "util_pct": util_pct,
        "mem_used_mib": mem_used_mib,
        "temp_c": temp_c,
        "power_w": power_w,
    }

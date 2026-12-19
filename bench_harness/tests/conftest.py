"""Shared test fixtures."""

import sys

import pytest
import yaml


@pytest.fixture(autouse=True)
def _test_runtime(monkeypatch, tmp_path_factory):
    """Point BENCH_RUNTIME at a complete fake runtime for every test."""
    base = tmp_path_factory.mktemp("bench-runtime")
    for name in ("bench_work", "work", "bench_root"):
        (base / name).mkdir(parents=True, exist_ok=True)
    path = base / "runtime.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "bind_host": "192.0.2.10",
                "bench_work": str(base / "bench_work"),
                "work": str(base / "work"),
                "bench_root": str(base / "bench_root"),
                "python": sys.executable,
                "bench_python": sys.executable,
            }
        )
    )
    monkeypatch.setenv("BENCH_RUNTIME", str(path))
    return path

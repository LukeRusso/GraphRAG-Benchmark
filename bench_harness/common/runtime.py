"""Runtime configuration for the Bench harness across desktop, VM, and Spartan."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class RuntimeConfig:
    """Deployment paths and bind address for one machine."""

    bind_host: str = "100.111.32.94"
    bench_work: str = "/home/lru/bench-work"
    work: str = "/home/lru/bench-work/work"
    bench_root: str = "/home/lru/bench-work/third_party/GraphRAG-Benchmark"
    python: str = "/home/lru/graphrag/.venv/bin/python"
    bench_python: str = "/home/lru/bench-work/bench-venv/bin/python"


def load_runtime(path=None):
    """Load runtime config from YAML, falling back to desktop defaults."""
    import os
    from pathlib import Path

    import yaml

    source = path or os.environ.get("BENCH_RUNTIME")
    if not source:
        return RuntimeConfig()
    values = yaml.safe_load(Path(source).read_text()) or {}
    known = {f.name for f in fields(RuntimeConfig)}
    return RuntimeConfig(**{k: v for k, v in values.items() if k in known})


def substitute(value, runtime):
    """Replace runtime tokens in strings, recursing into dicts and lists."""
    tokens = {
        "bind_host": runtime.bind_host,
        "bench_work": runtime.bench_work,
        "work": runtime.work,
        "bench_root": runtime.bench_root,
        "python": runtime.python,
        "bench_python": runtime.bench_python,
    }
    if isinstance(value, str):
        out = value
        for key, replacement in tokens.items():
            out = out.replace("{" + key + "}", replacement)
        return out
    if isinstance(value, dict):
        return {k: substitute(v, runtime) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, runtime) for v in value]
    return value

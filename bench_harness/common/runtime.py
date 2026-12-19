"""Runtime configuration for the Bench harness across desktop, VM, and Spartan."""

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class RuntimeConfig:
    """Deployment paths and bind address for one machine."""

    bind_host: str
    bench_work: str
    work: str
    bench_root: str
    python: str
    bench_python: str


def load_runtime(path=None):
    """Load runtime config from an explicit path, BENCH_RUNTIME, or deploy/runtime.yaml."""
    import os
    from pathlib import Path

    import yaml

    if path:
        source = Path(path)
    elif os.environ.get("BENCH_RUNTIME"):
        source = Path(os.environ["BENCH_RUNTIME"])
    else:
        source = Path(__file__).resolve().parents[2] / "deploy" / "runtime.yaml"
    if not source.is_file():
        raise FileNotFoundError(
            f"runtime config not found: {source}; set BENCH_RUNTIME or copy "
            "deploy/runtime.yaml.example to deploy/runtime.yaml"
        )
    values = yaml.safe_load(source.read_text()) or {}
    if not isinstance(values, dict):
        raise TypeError(f"runtime config {source} must be a mapping")
    missing = [f.name for f in fields(RuntimeConfig) if values.get(f.name) is None]
    if missing:
        raise ValueError(
            f"runtime config {source} missing required key(s): {', '.join(missing)}"
        )
    return RuntimeConfig(**{f.name: values[f.name] for f in fields(RuntimeConfig)})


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

"""Preflight checks run before a Bench harness launch."""

import re
from dataclasses import dataclass, field

_TOKEN = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ROLES = ("extraction", "reader", "embedding")
_KEYS = [
    "chunk_size",
    "chunk_overlap",
    "max_cluster_size",
    "cluster_algorithm",
    "community_report_max_length",
    "summarize_descriptions_max_length",
    "community_report_max_input_length",
]


@dataclass(frozen=True)
class CheckResult:
    """One named preflight check outcome."""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class PreflightReport:
    """Collected preflight check results."""

    checks: list = field(default_factory=list)

    @property
    def ok(self):
        """Return True when every check passed."""
        return all(check.ok for check in self.checks)

    @property
    def failures(self):
        """Return the failing check results."""
        return [check for check in self.checks if not check.ok]


def _check(name, ok, detail=""):
    """Build a check result, coercing the outcome to bool."""
    return CheckResult(name, bool(ok), detail)


def _attempt(name, fn):
    """Build a check result from a callable returning a detail string."""
    try:
        return _check(name, True, fn())
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        return _check(name, False, f"{type(exc).__name__}: {exc}")


def leftover_tokens(value):
    """Return sorted placeholder tokens still present in a loaded value."""
    if isinstance(value, str):
        return sorted(set(_TOKEN.findall(value)))
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, list):
        items = value
    else:
        return []
    found = set()
    for item in items:
        found.update(leftover_tokens(item))
    return sorted(found)


def check_runtime(runtime):
    """Check that the runtime directories and interpreters exist."""
    import os
    import subprocess
    from pathlib import Path

    checks = []
    for n in ("bench_work", "work", "bench_root"):
        v = getattr(runtime, n, "")
        checks.append(_check(f"runtime:{n}", v and Path(v).is_dir(), v or "not set"))
    for n in ("python", "bench_python"):
        v = getattr(runtime, n, "")
        p = Path(v) if v else None
        ok = p is not None and p.is_file() and os.access(p, os.X_OK)
        checks.append(_check(f"runtime:{n}", ok, v or "not set"))
    bench_python = getattr(runtime, "bench_python", "") or ""
    try:
        probe = subprocess.run(
            [
                bench_python,
                "-c",
                "import langchain_core, langchain_openai, pydantic, "
                "Evaluation.generation_eval, Evaluation.retrieval_eval",
            ],
            capture_output=True,
            text=True,
            cwd=str(getattr(runtime, "bench_root", "") or None),
            timeout=120,
            check=False,
        )
        imports_ok = probe.returncode == 0
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired):
        imports_ok = False
    checks.append(
        _check(
            "runtime:bench_python:imports",
            imports_ok,
            bench_python or "not set",
        )
    )
    return checks


def check_queue_predecessors(runtime):
    """Check every pending job resolves its predecessor params."""
    from bench_harness.common import queue
    from bench_harness.graphrag import worker

    pending = queue.list_jobs(runtime.work)["pending"]
    if not pending:
        return [_check("queue:predecessors", True, "0 pending jobs")]
    failures = []
    for job in pending:
        try:
            worker.resolve_predecessor_params(runtime.work, job)
        except (
            AttributeError,
            KeyError,
            OSError,
            SystemExit,
            TypeError,
            ValueError,
        ) as exc:
            failures.append(f"{job.get('id')}: {exc}")
    detail = "; ".join(failures[:5]) if failures else f"{len(pending)} pending jobs"
    return [_check("queue:predecessors", not failures, detail)]


def check_tokens(profile):
    """Check that no runtime placeholder tokens remain in a profile."""
    tokens = leftover_tokens(profile)
    return [_check("profile:tokens", not tokens, ",".join(tokens))]


def check_profile_structure(profile):
    """Check a loaded profile carries the fields the settings translation needs."""
    if not isinstance(profile, dict):
        return [_check("profile:structure", False, "not a mapping")]
    name = profile.get("profile")
    checks = [_check("profile:name", name, str(name or "missing"))]
    roles = profile.get("roles")
    if not isinstance(roles, dict):
        checks.append(_check("profile:roles", False, "missing roles"))
    else:
        for rn in _ROLES:
            role = roles.get(rn)
            if not isinstance(role, dict):
                checks.append(_check(f"profile:role:{rn}", False, "missing role"))
                continue
            missing = [k for k in ("provider", "model") if not role.get(k)]
            if role.get("provider") == "ollama":
                missing += [] if role.get("base_url") else ["base_url"]
            elif not role.get("base_url") and not role.get("base_url_env"):
                missing.append("base_url or base_url_env")
            detail = ",".join(missing) or "ok"
            checks.append(_check(f"profile:role:{rn}", not missing, detail))
    indexing = profile.get("indexing")
    if not isinstance(indexing, dict):
        checks.append(_check("profile:indexing", False, "missing indexing"))
    else:
        missing = [k for k in _KEYS if k not in indexing]
        detail = ",".join(missing) or "ok"
        checks.append(_check("profile:indexing", not missing, detail))
    return checks


def check_env(profile, env=None):
    """Check the environment variables named by profile roles are set."""
    import os

    env = os.environ if env is None else env
    names = set()
    for r in (profile.get("roles") or {}).values():
        if isinstance(r, dict) and r.get("base_url_env"):
            names.add(r["base_url_env"])
    if not names:
        return [_check("env:base_url", True, "no base_url_env roles")]
    return [_check(f"env:{n}", env.get(n), n) for n in sorted(names)]


def check_settings(profile, runtime=None):
    """Check creation stamps render for index, extract, and downstream settings."""
    from bench_harness.common.runtime import load_runtime
    from bench_harness.graphrag.profile_settings import (
        extract_graph_settings,
        post_extract_settings,
    )
    from bench_harness.graphrag.variants import (
        arm_config_for,
        creation_stamp,
        downstream_variant,
        extract_identity_for_settings,
        settings_for,
    )

    runtime = load_runtime() if runtime is None else runtime

    def _downstream_stamp():
        """Mint the downstream creation stamp from the extract identity token."""
        token = extract_identity_for_settings(
            extract_graph_settings(profile, "metrics")
        )
        settings = post_extract_settings(
            profile,
            arm_config_for(profile, "leiden"),
            "extract-placeholder/output",
            "metrics",
        )
        stamp = creation_stamp(
            "build_communities",
            "x",
            "leiden",
            profile,
            settings,
            token,
            downstream_variant(profile, "leiden", token),
        )
        return stamp["variant"] + ":" + stamp["entry_id"][:12]

    index_settings_check = _attempt(
        "settings:index_settings",
        lambda: settings_for(profile, "metrics", runtime=runtime)[1],
    )
    variant = _attempt("settings:downstream_variant", _downstream_stamp)
    return [index_settings_check, variant]


def check_server(profile, require_server=False, healthy_fn=None):
    """Check the model server desired by a profile, when any, is healthy."""
    from bench_harness.common.watchdog import desired_server
    from bench_harness.common.watchdog import healthy as watchdog_healthy

    spec = desired_server(profile)
    if spec is None:
        return [_check("server:desired", True, "no server required")]
    session, _cmd, url = spec
    up = bool((healthy_fn or watchdog_healthy)(url))
    detail = f"{session}:{'ok' if up else 'down'} {url}"
    return [_check("server:health", up or not require_server, detail)]


def check_machine(runtime, profile):
    """Check local model files, server binary, GPU visibility, and disk space."""
    import shutil
    import subprocess
    from pathlib import Path

    checks = []
    command = (profile.get("serve") or {}).get("command") or ""
    if command:
        binary = command.split()[0]
        if binary.startswith("/"):
            checks.append(_check("binary:serve", Path(binary).exists(), binary))
    models = set()
    for role in (profile.get("roles") or {}).values():
        model = role.get("model") if isinstance(role, dict) else None
        if isinstance(model, str) and model.startswith("/"):
            models.add(model)
    for model in sorted(models):
        checks.append(_check(f"model:{Path(model).name}", Path(model).exists(), model))
    gpu = shutil.which("nvidia-smi")
    if gpu:
        out = subprocess.run(
            [gpu, "-L"], capture_output=True, text=True, timeout=15, check=False
        ).stdout.strip()
        checks.append(
            _check(
                "gpu:nvidia-smi",
                out.startswith("GPU "),
                out.splitlines()[0] if out else "no devices listed",
            )
        )
    else:
        checks.append(
            _check("gpu:nvidia-smi", True, "not found (expected on login nodes)")
        )
    try:
        free_gb = shutil.disk_usage(runtime.work).free / 1e9
        checks.append(_check("disk:work", free_gb > 10, f"{free_gb:.1f} GB free"))
    except OSError as exc:
        checks.append(_check("disk:work", False, f"{type(exc).__name__}: {exc}"))
    return checks


def _resolve_profile_path(profile_path, runtime):
    """Resolve a bare profile stem to profiles/{stem}.yaml under the bench root."""
    from pathlib import Path

    path = Path(profile_path)
    if path.exists() or "/" in str(profile_path) or "\\" in str(profile_path):
        return path
    bench_root = (
        getattr(runtime, "bench_root", "") or Path(__file__).resolve().parents[2]
    )
    profiles = Path(bench_root) / "bench_harness" / "graphrag" / "profiles"
    if path.suffix in (".yaml", ".yml"):
        return profiles / path.name
    return profiles / f"{path.name}.yaml"


def run_preflight(
    profile_path=None,
    runtime=None,
    *,
    env=None,
    require_server=False,
    healthy_fn=None,
    queue_only=False,
):
    """Run runtime checks and, when a profile path is given, profile checks."""
    from pathlib import Path

    import yaml

    from bench_harness.common.runtime import load_runtime, substitute

    runtime = load_runtime() if runtime is None else runtime
    checks = list(check_runtime(runtime))
    checks.extend(check_queue_predecessors(runtime))
    if queue_only:
        return PreflightReport(checks)
    if profile_path is None:
        return PreflightReport(checks)
    resolved = Path(profile_path)
    try:
        resolved = _resolve_profile_path(profile_path, runtime)
        profile = substitute(yaml.safe_load(resolved.read_text()), runtime)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        checks.append(_check("profile:load", False, f"{type(exc).__name__}: {exc}"))
        return PreflightReport(checks)
    checks.append(_check("profile:load", True, str(resolved)))
    checks.extend(check_tokens(profile))
    checks.extend(check_profile_structure(profile))
    if isinstance(profile, dict):
        checks.extend(check_env(profile, env))
        checks.extend(check_settings(profile, runtime))
        checks.extend(check_server(profile, require_server, healthy_fn))
        checks.extend(check_machine(runtime, profile))
    return PreflightReport(checks)


def main(argv=None):
    """Run preflight from the command line, returning 0 on success."""
    import argparse
    from pathlib import Path

    from bench_harness.common.runtime import load_runtime

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--runtime", default=None)
    parser.add_argument("--require-server", action="store_true")
    parser.add_argument("--queue-only", action="store_true")
    args = parser.parse_args(argv)
    report = run_preflight(
        args.profile,
        load_runtime(args.runtime),
        require_server=args.require_server,
        queue_only=args.queue_only,
    )
    for c in report.checks:
        print(f"{'PASS' if c.ok else 'FAIL'} {c.name}: {c.detail}".rstrip())
    state = "ok" if report.ok else "failed"
    total, failed = len(report.checks), len(report.failures)
    print(f"preflight {state}: {total} checks, {failed} failures")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

import sys
from types import SimpleNamespace

import pytest
import yaml

from bench_harness.common import preflight, queue
from bench_harness.common.preflight import (
    CheckResult,
    check_env,
    check_profile_structure,
    check_queue_predecessors,
    check_runtime,
    check_server,
    check_tokens,
    leftover_tokens,
    main,
    run_preflight,
)
from bench_harness.common.runtime import RuntimeConfig


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch):
    """Hide nvidia-smi: test machines may lack a working driver."""
    monkeypatch.setattr("shutil.which", lambda name: None)


def good_runtime(tmp_path):
    """Return a runtime rooted at tmp_path with real interpreters."""
    for name in ("bench_work", "work", "bench_root"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    return RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work=str(tmp_path / "bench_work"),
        work=str(tmp_path / "work"),
        bench_root=str(tmp_path / "bench_root"),
        python=sys.executable,
        bench_python=sys.executable,
    )


def stub_bench_imports(monkeypatch, returncode=0):
    """Stub subprocess.run so the bench_python import probe reports returncode."""
    monkeypatch.setattr(
        "subprocess.run", lambda *a, **k: SimpleNamespace(returncode=returncode)
    )


def good_profile():
    """Return a minimal valid token-free profile mapping."""
    return {
        "profile": "testprof",
        "serve": {
            "session": "testsrv",
            "command": "serve --model m",
            "health_url": "http://127.0.0.1:9/v1/models",
        },
        "roles": {
            "extraction": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "m1",
            },
            "reader": {
                "provider": "openai",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "m1",
            },
            "embedding": {
                "provider": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "emb",
            },
        },
        "indexing": {
            "chunk_size": 1000,
            "chunk_overlap": 100,
            "max_cluster_size": 10,
            "community_report_max_length": 2000,
            "community_report_max_input_length": 8000,
            "summarize_descriptions_max_length": 500,
            "cluster_algorithm": "Leiden",
        },
    }


def write_profile(tmp_path, profile):
    """Write a profile mapping as YAML and return its path."""
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(profile))
    return path


def test_check_machine_model_existence(tmp_path):
    """check_machine passes existing model files and fails missing ones."""
    runtime = good_runtime(tmp_path)
    profile = good_profile()
    model = tmp_path / "m1"
    model.write_text("weights")
    profile["roles"]["reader"]["model"] = str(model)
    profile["roles"]["extraction"]["model"] = str(model)
    checks = {c.name: c for c in preflight.check_machine(runtime, profile)}
    assert checks["model:m1"].ok is True
    missing = tmp_path / "missing-model"
    profile["roles"]["reader"]["model"] = str(missing)
    checks = {c.name: c for c in preflight.check_machine(runtime, profile)}
    assert checks["model:missing-model"].ok is False


def by_name(report):
    """Index a report's checks by name."""
    return {check.name: check for check in report.checks}


def test_leftover_tokens_nested_sorted_unique():
    """Leftover tokens are found recursively, deduped and sorted."""
    value = {"a": ["{work}/x", "{bind_host}", "{work}/y"], "b": {"c": "none"}}
    assert leftover_tokens(value) == ["bind_host", "work"]


def test_leftover_tokens_ignores_env_expansions():
    """Dollar-brace environment expansions are not runtime tokens."""
    assert leftover_tokens({"k": "${GRAPHRAG_API_KEY}"}) == []


def test_check_tokens_pass_and_fail():
    """Token check passes clean profiles and names leftovers."""
    assert check_tokens({"a": "plain"})[0].ok is True
    result = check_tokens({"a": "{nope}"})[0]
    assert result.ok is False
    assert "nope" in result.detail


def test_check_runtime_real_paths_pass(tmp_path, monkeypatch):
    """Existing directories and executable interpreters pass."""
    stub_bench_imports(monkeypatch)
    checks = check_runtime(good_runtime(tmp_path))
    assert all(check.ok for check in checks)
    assert {check.name for check in checks} == {
        "runtime:bench_work",
        "runtime:work",
        "runtime:bench_root",
        "runtime:python",
        "runtime:bench_python",
        "runtime:bench_python:imports",
    }


def test_check_runtime_bench_imports_pass(tmp_path, monkeypatch):
    """The bench_python import probe passes on exit 0 with the driver deps."""
    seen = []

    def fake_run(cmd, **kwargs):
        """Record the probe command and report success."""
        seen.append((cmd, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    runtime = good_runtime(tmp_path)
    checks = {c.name: c for c in check_runtime(runtime)}
    assert checks["runtime:bench_python:imports"].ok is True
    assert seen[0][0] == [
        runtime.bench_python,
        "-c",
        "import langchain_core, langchain_openai, pydantic, "
        "Evaluation.generation_eval, Evaluation.retrieval_eval",
    ]
    assert seen[0][1]["timeout"] == 120


def test_check_runtime_bench_imports_fail_names_bench_python(tmp_path, monkeypatch):
    """The bench_python import probe fails naming bench_python on nonzero exit."""
    stub_bench_imports(monkeypatch, returncode=1)
    runtime = good_runtime(tmp_path)
    checks = {c.name: c for c in check_runtime(runtime)}
    result = checks["runtime:bench_python:imports"]
    assert result.ok is False
    assert runtime.bench_python in result.detail


def test_check_runtime_bench_imports_missing_binary_fails(tmp_path, monkeypatch):
    """The bench_python import probe fails when the interpreter cannot start."""

    def fake_run(cmd, **kwargs):
        """Report a missing interpreter binary."""
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr("subprocess.run", fake_run)
    runtime = good_runtime(tmp_path)
    checks = {c.name: c for c in check_runtime(runtime)}
    result = checks["runtime:bench_python:imports"]
    assert result.ok is False
    assert runtime.bench_python in result.detail


def test_check_runtime_missing_paths_fail(tmp_path):
    """Missing directories and interpreters fail with their values."""
    runtime = RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work=str(tmp_path / "gone"),
        work="",
        bench_root=str(tmp_path / "also-gone"),
        python=str(tmp_path / "no-python"),
        bench_python=sys.executable,
    )
    checks = by_name(type("R", (), {"checks": check_runtime(runtime)})())
    assert checks["runtime:bench_work"].ok is False
    assert "gone" in checks["runtime:bench_work"].detail
    assert checks["runtime:work"].ok is False
    assert checks["runtime:work"].detail == "not set"
    assert checks["runtime:python"].ok is False
    assert checks["runtime:bench_python"].ok is True


def test_check_runtime_non_executable_python_fails(tmp_path):
    """An interpreter file without the executable bit fails."""
    fake = tmp_path / "python"
    fake.write_text("")
    runtime = RuntimeConfig(
        bind_host="127.0.0.1",
        bench_work=str(tmp_path / "bench_work"),
        work=str(tmp_path / "work"),
        bench_root=str(tmp_path / "bench_root"),
        python=str(fake),
        bench_python=str(fake),
    )
    checks = {c.name: c for c in check_runtime(runtime)}
    assert checks["runtime:python"].ok is False


def test_structure_good_profile_passes():
    """A complete profile passes every structure check."""
    checks = check_profile_structure(good_profile())
    assert all(check.ok for check in checks)


def test_structure_missing_pieces_fail():
    """Missing name, roles, and indexing keys are reported."""
    profile = good_profile()
    del profile["profile"]
    del profile["roles"]["reader"]
    profile["roles"]["embedding"] = {"provider": "ollama", "model": "e"}
    del profile["indexing"]["chunk_size"]
    checks = {c.name: c for c in check_profile_structure(profile)}
    assert checks["profile:name"].ok is False
    assert checks["profile:role:reader"].ok is False
    assert "base_url" in checks["profile:role:embedding"].detail
    assert checks["profile:indexing"].ok is False
    assert "chunk_size" in checks["profile:indexing"].detail


def test_structure_non_mapping_fails():
    """A non-mapping profile fails structure without raising."""
    checks = check_profile_structure(["not", "a", "mapping"])
    assert len(checks) == 1
    assert checks[0].ok is False


def test_check_env_missing_and_present():
    """base_url_env variables must be present and non-empty."""
    profile = good_profile()
    profile["roles"]["extraction"] = {
        "provider": "openai",
        "base_url_env": "MY_LLM_URL",
        "model": "m",
    }
    profile["roles"]["reader"] = {
        "provider": "openai",
        "base_url_env": "MY_LLM_URL",
        "model": "m",
    }
    missing = check_env(profile, env={})
    assert [c.name for c in missing] == ["env:MY_LLM_URL"]
    assert missing[0].ok is False
    present = check_env(profile, env={"MY_LLM_URL": "http://x"})
    assert present[0].ok is True


def test_check_env_no_env_roles_passes():
    """Profiles without base_url_env roles pass the env check."""
    assert check_env(good_profile(), env={})[0].ok is True


def test_check_server_unhealthy_required_vs_optional():
    """An unhealthy desired server fails only when required."""
    profile = good_profile()

    def down(url):
        """Report every server unhealthy."""
        return False

    optional = check_server(profile, healthy_fn=down)[0]
    required = check_server(profile, require_server=True, healthy_fn=down)[0]
    assert optional.ok is True
    assert required.ok is False
    assert "testsrv" in required.detail


def test_check_server_no_server_needed_passes():
    """A profile desiring no server passes without a health probe."""
    profile = good_profile()
    del profile["serve"]
    profile["roles"] = {
        "extraction": {"provider": "ollama", "base_url": "http://x", "model": "m"},
        "reader": {"provider": "ollama", "base_url": "http://x", "model": "m"},
        "embedding": {"provider": "ollama", "base_url": "http://x", "model": "m"},
    }
    result = check_server(profile, healthy_fn=lambda url: False)[0]
    assert result.name == "server:desired"
    assert result.ok is True


def test_run_preflight_happy_path(tmp_path, monkeypatch):
    """A valid profile on a valid runtime passes end to end."""
    stub_bench_imports(monkeypatch)
    runtime = good_runtime(tmp_path)
    path = write_profile(tmp_path, good_profile())
    report = run_preflight(path, runtime, env={}, healthy_fn=lambda url: True)
    assert report.ok is True
    assert report.failures == []
    names = set(by_name(report))
    assert {
        "profile:load",
        "profile:tokens",
        "settings:index_settings",
        "settings:downstream_variant",
        "server:health",
        "env:base_url",
    } <= names
    assert by_name(report)["settings:index_settings"].detail.startswith("testprof-")


def test_run_preflight_substitutes_runtime_tokens(tmp_path, monkeypatch):
    """Tokenised profile values are substituted before checking."""
    stub_bench_imports(monkeypatch)
    runtime = good_runtime(tmp_path)
    profile = good_profile()
    profile["roles"]["extraction"]["base_url"] = "http://{bind_host}:9/v1"
    profile["serve"]["health_url"] = "http://{bind_host}:9/v1/models"
    path = write_profile(tmp_path, profile)
    seen = []
    report = run_preflight(
        path, runtime, env={}, healthy_fn=lambda url: seen.append(url) or True
    )
    assert report.ok is True
    assert seen == ["http://127.0.0.1:9/v1/models"]


def test_run_preflight_leftover_token_fails(tmp_path):
    """An unknown placeholder survives substitution and fails tokens."""
    runtime = good_runtime(tmp_path)
    profile = good_profile()
    profile["roles"]["reader"]["model"] = "{mystery_model}"
    path = write_profile(tmp_path, profile)
    report = run_preflight(path, runtime, env={}, healthy_fn=lambda url: True)
    assert report.ok is False
    assert by_name(report)["profile:tokens"].ok is False


def test_run_preflight_broken_profile_reports_settings_failure(tmp_path):
    """An untranslatable profile fails settings checks without raising."""
    runtime = good_runtime(tmp_path)
    profile = good_profile()
    del profile["indexing"]
    path = write_profile(tmp_path, profile)
    report = run_preflight(path, runtime, env={}, healthy_fn=lambda url: True)
    assert report.ok is False
    assert by_name(report)["settings:index_settings"].ok is False
    assert by_name(report)["profile:indexing"].ok is False


def test_run_preflight_bare_profile_stem_resolves(tmp_path, monkeypatch):
    """A bare profile stem resolves to profiles/{stem}.yaml under the bench root."""
    from dataclasses import replace
    from pathlib import Path

    stub_bench_imports(monkeypatch)
    bench_root = Path(__file__).resolve().parents[2]
    runtime = replace(good_runtime(tmp_path), bench_root=str(bench_root))
    report = run_preflight("qwen34b", runtime, env={}, healthy_fn=lambda url: True)
    assert by_name(report)["profile:load"].ok is True
    assert by_name(report)["profile:load"].detail.endswith(
        "bench_harness/graphrag/profiles/qwen34b.yaml"
    )


def test_run_preflight_missing_file_fails_load(tmp_path):
    """A missing profile path fails the load check without raising."""
    report = run_preflight(tmp_path / "absent.yaml", good_runtime(tmp_path), env={})
    assert report.ok is False
    assert by_name(report)["profile:load"].ok is False
    assert "settings:index_settings" not in by_name(report)


def test_run_preflight_without_profile_checks_runtime_only(tmp_path, monkeypatch):
    """Omitting the profile path runs only runtime and queue checks."""
    stub_bench_imports(monkeypatch)
    report = run_preflight(runtime=good_runtime(tmp_path))
    assert report.ok is True
    assert all(
        c.name.startswith("runtime:") or c.name == "queue:predecessors"
        for c in report.checks
    )
    assert by_name(report)["queue:predecessors"].detail == "0 pending jobs"


def test_check_queue_predecessors_pending_build_without_record_fails(tmp_path):
    """A pending build job without an extract record fails naming the job."""
    runtime = good_runtime(tmp_path)
    queue.enqueue(
        runtime.work,
        {
            "id": "arm-1",
            "kind": "build_communities",
            "corpus": "Novel-X",
            "profile": "testprof",
            "depends_on": ["dep-extract"],
            "params": {"arm": "leiden"},
        },
    )
    result = check_queue_predecessors(runtime)[0]
    assert result.name == "queue:predecessors"
    assert result.ok is False
    assert "arm-1" in result.detail
    assert "missing extract completion record" in result.detail


def test_check_queue_predecessors_stamped_extract_entry_passes(tmp_path):
    """A pending job with a stamped extract_entry_id passes."""
    runtime = good_runtime(tmp_path)
    queue.enqueue(
        runtime.work,
        {
            "id": "arm-1",
            "kind": "build_communities",
            "corpus": "Novel-X",
            "profile": "testprof",
            "depends_on": ["dep-extract"],
            "params": {"arm": "leiden", "extract_entry_id": "entry-extract-stamped"},
        },
    )
    result = check_queue_predecessors(runtime)[0]
    assert result.name == "queue:predecessors"
    assert result.ok is True
    assert result.detail == "1 pending jobs"


def test_run_preflight_queue_only_returns_runtime_and_queue(tmp_path, monkeypatch):
    """Queue-only preflight returns runtime plus queue checks even with a profile."""
    stub_bench_imports(monkeypatch)
    runtime = good_runtime(tmp_path)
    path = write_profile(tmp_path, good_profile())
    report = run_preflight(path, runtime, env={}, queue_only=True)
    assert report.ok is True
    assert all(
        c.name.startswith("runtime:") or c.name == "queue:predecessors"
        for c in report.checks
    )


def test_report_failures():
    """The report lists only the failing checks."""
    report = preflight.PreflightReport(
        [CheckResult("a", True, "fine"), CheckResult("b", False, "bad")]
    )
    assert report.ok is False
    assert [c.name for c in report.failures] == ["b"]


def test_main_returns_zero_and_prints_passes(tmp_path, capsys, monkeypatch):
    """The CLI exits 0 and prints PASS lines for a valid setup."""
    stub_bench_imports(monkeypatch)
    runtime = good_runtime(tmp_path)
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(
        yaml.safe_dump(
            {
                "bind_host": runtime.bind_host,
                "bench_work": runtime.bench_work,
                "work": runtime.work,
                "bench_root": runtime.bench_root,
                "python": runtime.python,
                "bench_python": runtime.bench_python,
            }
        )
    )
    profile = good_profile()
    del profile["serve"]
    for role in profile["roles"].values():
        role["provider"] = "ollama"
        role.setdefault("base_url", "http://127.0.0.1:11434")
    path = write_profile(tmp_path, profile)
    exit_code = main(["--profile", str(path), "--runtime", str(runtime_path)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "PASS profile:load" in out
    assert "preflight ok" in out


def test_main_returns_one_on_failure(tmp_path, capsys):
    """The CLI exits 1 and prints FAIL lines when a check fails."""
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(
        yaml.safe_dump(
            {
                "bind_host": "127.0.0.1",
                "bench_work": "/nonexistent-bench-work",
                "work": str(tmp_path / "work"),
                "bench_root": str(tmp_path / "bench_root"),
                "python": sys.executable,
                "bench_python": sys.executable,
            }
        )
    )
    exit_code = main(
        ["--profile", str(tmp_path / "absent.yaml"), "--runtime", str(runtime_path)]
    )
    out = capsys.readouterr().out
    assert exit_code == 1
    assert "FAIL runtime:bench_work" in out
    assert "FAIL profile:load" in out


def test_module_has_no_comments():
    """The preflight module carries no comment lines."""
    from pathlib import Path

    text = Path(preflight.__file__).read_text()
    for line in text.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("#"), line

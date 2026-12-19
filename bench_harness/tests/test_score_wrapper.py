"""Tests for the score wrapper provenance record."""

import json
import sys
from types import SimpleNamespace

from bench_harness.common import score_wrapper


def test_provenance_records_judge_and_embedding_settings(tmp_path, monkeypatch):
    """Provenance records judge temperature, seed, timeout, and embedding model."""
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps([{"id": "1", "context": ["ctx"], "generated_answer": "answer"}])
    )
    monkeypatch.setattr(score_wrapper, "run_driver", lambda *a, **k: {})

    def fake_run(cmd, **kwargs):
        """Report a fixed fork commit for the git probe."""
        return SimpleNamespace(stdout="abc123\n")

    monkeypatch.setattr("subprocess.run", fake_run)
    score_wrapper.main(
        [
            "--bench-root",
            str(tmp_path),
            "--bench-python",
            sys.executable,
            "--results",
            str(results),
            "--out-dir",
            str(tmp_path / "out"),
            "--timeout",
            "45",
        ]
    )
    provenance = json.loads((tmp_path / "out/provenance.json").read_text())
    assert provenance["judge_temperature"] == 0.0
    assert provenance["judge_seed"] == 42
    assert provenance["judge_timeout_s"] == 45
    assert provenance["embedding_model"] == "BAAI/bge-large-en-v1.5"
    assert provenance["timeout_s"] == 45
    assert provenance["bench_fork_sha"] == "abc123"
    assert provenance["judge_model"] == "gpt-4o-mini"
    assert provenance["n_questions"] == 1

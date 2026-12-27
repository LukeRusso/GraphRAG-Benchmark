"""Tests for the score wrapper provenance record."""

import hashlib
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


def write_results(tmp_path, answer="answer"):
    """Write one results record and return its path."""
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps([{"id": "1", "context": ["ctx"], "generated_answer": answer}])
    )
    return results


def fingerprint_for(results):
    """Return the phase fingerprint a correct marker must carry for results."""
    return {
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(),
        "judge_mode": "API",
        "judge_model": "gpt-4o-mini",
        "bench_fork_sha": "abc123",
    }


def write_phase_marker(out_dir, phase, fingerprint):
    """Write one phase marker carrying phase plus fingerprint fields."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{phase}.provenance.json").write_text(
        json.dumps({"phase": phase, **fingerprint}, indent=2)
    )


def write_phase_output(out_dir, phase, payload, counts=None):
    """Write one phase output JSON and its counts file when given."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{phase}.json").write_text(json.dumps(payload))
    if counts is not None:
        (out_dir / f"{phase}_counts.json").write_text(json.dumps(counts))


def install_fake_drivers(monkeypatch):
    """Replace the driver subprocess with a recording fake writing outputs."""
    invocations = []

    def fake_run_driver(
        bench_root, python, module, args, results_file, output_file, extra
    ):
        """Record the invocation and write a minimal driver output file."""
        invocations.append(module)
        payload = {"module": module}
        output_file.write_text(json.dumps(payload))
        if module == "Evaluation.generation_eval":
            counts_path = output_file.with_name("generation_counts.json")
            counts_path.write_text(
                json.dumps({"correctness": {"scored": 1, "missing": 0}})
            )
        return payload

    monkeypatch.setattr(score_wrapper, "run_driver", fake_run_driver)
    monkeypatch.setattr(
        "subprocess.run", lambda cmd, **kwargs: SimpleNamespace(stdout="abc123\n")
    )
    return invocations


def run_score(tmp_path, results):
    """Run the score wrapper main over results into tmp_path/out."""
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
        ]
    )


def read_summary(tmp_path):
    """Return the parsed summary.json under tmp_path/out."""
    return json.loads((tmp_path / "out/summary.json").read_text())


def test_generation_marker_match_skips_generation_only(tmp_path, monkeypatch):
    """A matching generation marker skips generation while retrieval still runs."""
    results = write_results(tmp_path)
    invocations = install_fake_drivers(monkeypatch)
    out_dir = tmp_path / "out"
    write_phase_output(
        out_dir, "generation", {"existing": "generation"}, counts={"c": 1}
    )
    write_phase_marker(out_dir, "generation", fingerprint_for(results))
    run_score(tmp_path, results)
    assert invocations == ["Evaluation.retrieval_eval"]
    assert read_summary(tmp_path)["generation"] == {"existing": "generation"}
    retrieval_marker = json.loads((out_dir / "retrieval.provenance.json").read_text())
    assert retrieval_marker == {"phase": "retrieval", **fingerprint_for(results)}


def test_changed_results_reruns_both_phases(tmp_path, monkeypatch):
    """A results sha mismatch reruns both phases and rewrites both markers."""
    results = write_results(tmp_path)
    invocations = install_fake_drivers(monkeypatch)
    run_score(tmp_path, results)
    assert invocations == ["Evaluation.generation_eval", "Evaluation.retrieval_eval"]
    invocations.clear()
    write_results(tmp_path, answer="changed answer")
    run_score(tmp_path, results)
    assert invocations == ["Evaluation.generation_eval", "Evaluation.retrieval_eval"]
    marker = json.loads((tmp_path / "out/generation.provenance.json").read_text())
    assert marker["results_sha256"] == fingerprint_for(results)["results_sha256"]


def test_corrupt_generation_marker_reruns_generation(tmp_path, monkeypatch):
    """A corrupt generation marker reruns generation; a valid retrieval marker skips."""
    results = write_results(tmp_path)
    invocations = install_fake_drivers(monkeypatch)
    out_dir = tmp_path / "out"
    write_phase_output(
        out_dir, "generation", {"existing": "generation"}, counts={"c": 1}
    )
    (out_dir / "generation.provenance.json").write_text("{not json")
    write_phase_output(out_dir, "retrieval", {"existing": "retrieval"})
    write_phase_marker(out_dir, "retrieval", fingerprint_for(results))
    run_score(tmp_path, results)
    assert invocations == ["Evaluation.generation_eval"]
    assert read_summary(tmp_path)["retrieval"] == {"existing": "retrieval"}


def test_both_markers_match_regenerates_summary_without_drivers(tmp_path, monkeypatch):
    """With both markers matching, a deleted summary regenerates with zero drivers."""
    results = write_results(tmp_path)
    invocations = install_fake_drivers(monkeypatch)
    run_score(tmp_path, results)
    assert invocations == ["Evaluation.generation_eval", "Evaluation.retrieval_eval"]
    (tmp_path / "out/summary.json").unlink()
    invocations.clear()
    run_score(tmp_path, results)
    assert invocations == []
    summary = read_summary(tmp_path)
    assert summary["generation"] == {"module": "Evaluation.generation_eval"}
    assert summary["retrieval"] == {"module": "Evaluation.retrieval_eval"}
    assert summary["counts"] == {
        "generation_counts.json": {"correctness": {"scored": 1, "missing": 0}}
    }
    assert summary["provenance"]["bench_fork_sha"] == "abc123"

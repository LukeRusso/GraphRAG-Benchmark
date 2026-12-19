"""Tests for contributing-evidence attribution in the Bench runner."""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


def load_runner():
    """Load Examples/run_graphrag.py as a fresh module."""
    path = Path("Examples") / "run_graphrag.py"
    spec = importlib.util.spec_from_file_location("run_graphrag", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def full_context():
    """Return a two-report context frame mapping."""
    return {
        "reports": pd.DataFrame(
            {
                "id": [1, 2],
                "title": ["Alpha", "Beta"],
                "text": ["alpha text", "beta text"],
            }
        )
    }


def contributing_context():
    """Return a one-report contributing frame mapping."""
    return {
        "reports": pd.DataFrame(
            {
                "id": [2],
                "title": ["Beta"],
                "text": ["beta text"],
            }
        )
    }


def dummy_tables():
    """Return table placeholders the fake searches ignore."""
    return {
        "entities": None,
        "communities": None,
        "community_reports": None,
        "text_units": None,
        "relationships": None,
        "covariates": None,
    }


def fake_global_search(calls, contributing, attribution_mode):
    """Return a fake global_search producing the contract 4-tuple."""

    async def search(**kwargs):
        """Record the call and return the fake 4-tuple."""
        calls.append(kwargs)
        return "fake answer", full_context(), contributing, attribution_mode

    return search


def run_main_async(tmp_path, monkeypatch, module, mode, search_name, fake):
    """Drive main_async with fakes and return (results, sidecar records)."""
    root = tmp_path / "root"
    root.mkdir()
    questions_file = tmp_path / "questions.json"
    questions_file.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "Who?",
                    "source": "CorpusX",
                    "answer": "Beta",
                    "evidence": ["beta text"],
                    "question_type": "factoid",
                }
            ]
        )
    )
    args = SimpleNamespace(
        root=root,
        corpus="CorpusX",
        questions_file=questions_file,
        mode=mode,
        community_level=2,
        response_type="multiple paragraphs",
        max_questions=None,
        concurrency=1,
        question_timeout=30,
        results=tmp_path / "results.json",
        sidecar=tmp_path / "sidecar.jsonl",
    )
    monkeypatch.setattr(module, "load_snapshot", lambda output_dir: dummy_tables())
    monkeypatch.setattr(
        "graphrag.config.load_config.load_config", lambda root: object()
    )
    monkeypatch.setattr(f"graphrag.api.query.{search_name}", fake)
    asyncio.run(module.main_async(args))
    results = json.loads(args.results.read_text())
    sidecar_records = [
        json.loads(line) for line in args.sidecar.read_text().splitlines()
    ]
    return results, sidecar_records


def test_run_question_global_returns_contributing_attribution(monkeypatch):
    """Global mode unpacks the 4-tuple and propagates mode and contributing frames."""
    module = load_runner()
    calls = []
    contributing = contributing_context()
    monkeypatch.setattr(
        "graphrag.api.query.global_search",
        fake_global_search(calls, contributing, "cited"),
    )
    response, context_data, attribution_mode, contributing_data = asyncio.run(
        module.run_question(
            "global", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert calls[0]["return_contributing"] is True
    assert response == "fake answer"
    assert attribution_mode == "cited"
    assert contributing_data is contributing
    pieces, ids = module.render_context(contributing_data)
    assert pieces == ["[reports] title: Beta | text: beta text"]
    assert ids == {"reports": ["2"]}
    full_pieces, full_ids = module.render_context(context_data)
    assert len(full_pieces) == 2
    assert full_ids == {"reports": ["1", "2"]}


def test_run_question_global_fallback_when_contributing_is_none(monkeypatch):
    """Global mode propagates a None contributing value with its mode."""
    module = load_runner()
    calls = []
    monkeypatch.setattr(
        "graphrag.api.query.global_search",
        fake_global_search(calls, None, "all"),
    )
    response, context_data, attribution_mode, contributing_data = asyncio.run(
        module.run_question(
            "global", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert calls[0]["return_contributing"] is True
    assert response == "fake answer"
    assert attribution_mode == "all"
    assert contributing_data is None
    pieces, ids = module.render_context(context_data)
    assert len(pieces) == 2
    assert ids == {"reports": ["1", "2"]}


def test_run_question_local_and_basic_return_no_attribution(monkeypatch):
    """Local and basic modes return None attribution and contributing data."""

    async def fake_local_search(**kwargs):
        """Return a fake local_search 2-tuple."""
        return "local answer", full_context()

    async def fake_basic_search(**kwargs):
        """Return a fake basic_search 2-tuple."""
        return "basic answer", full_context()

    module = load_runner()
    monkeypatch.setattr("graphrag.api.query.local_search", fake_local_search)
    monkeypatch.setattr("graphrag.api.query.basic_search", fake_basic_search)
    local_result = asyncio.run(
        module.run_question(
            "local", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert local_result[0] == "local answer"
    assert local_result[2:] == (None, None)
    basic_result = asyncio.run(
        module.run_question(
            "basic", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert basic_result[0] == "basic answer"
    assert basic_result[2:] == (None, None)


def test_main_async_global_records_come_from_contributing_frames(tmp_path, monkeypatch):
    """Sidecar and results records use contributing pieces, ids, and mode."""
    module = load_runner()
    calls = []
    results, sidecar_records = run_main_async(
        tmp_path,
        monkeypatch,
        module,
        "global",
        "global_search",
        fake_global_search(calls, contributing_context(), "cited"),
    )
    assert calls[0]["return_contributing"] is True
    assert results[0]["context"] == ["[reports] title: Beta | text: beta text"]
    assert results[0]["attribution_mode"] == "cited"
    assert results[0]["generated_answer"] == "fake answer"
    sidecar = sidecar_records[0]
    assert sidecar["context_ids"] == {"reports": ["2"]}
    assert sidecar["context_pieces"] == 1
    assert sidecar["attribution_mode"] == "cited"
    assert sidecar["id"] == "q1"
    assert sidecar["mode"] == "global"
    assert "elapsed_s" in sidecar
    assert "context_chars" in sidecar


def test_main_async_global_fallback_records_use_full_context(tmp_path, monkeypatch):
    """Records fall back to the full context when contributing is None."""
    module = load_runner()
    calls = []
    results, sidecar_records = run_main_async(
        tmp_path,
        monkeypatch,
        module,
        "global",
        "global_search",
        fake_global_search(calls, None, "all"),
    )
    assert len(results[0]["context"]) == 2
    assert results[0]["attribution_mode"] == "all"
    sidecar = sidecar_records[0]
    assert sidecar["context_ids"] == {"reports": ["1", "2"]}
    assert sidecar["context_pieces"] == 2
    assert sidecar["attribution_mode"] == "all"


def test_main_async_local_records_attribution_all(tmp_path, monkeypatch):
    """Local records carry attribution_mode all with the full context."""

    async def fake_local_search(**kwargs):
        """Return a fake local_search 2-tuple."""
        return "local answer", full_context()

    module = load_runner()
    results, sidecar_records = run_main_async(
        tmp_path, monkeypatch, module, "local", "local_search", fake_local_search
    )
    assert len(results[0]["context"]) == 2
    assert results[0]["attribution_mode"] == "all"
    assert sidecar_records[0]["context_ids"] == {"reports": ["1", "2"]}
    assert sidecar_records[0]["attribution_mode"] == "all"

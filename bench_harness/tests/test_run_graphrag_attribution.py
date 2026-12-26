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


def sample_metrics():
    """Return fixed per-phase metrics for the fake global search."""
    return {
        "prompt_tokens": {"build_context": 10, "map": 20, "reduce": 30},
        "output_tokens": {"build_context": 1, "map": 2, "reduce": 3},
        "llm_calls": {"build_context": 1, "map": 2, "reduce": 1},
        "phase_elapsed_s": {"build_context": 0.1, "map": 0.2, "reduce": 0.3},
    }


def fake_global_search(calls, contributing, attribution_mode, metrics=None):
    """Return a fake global_search producing the contract 5-tuple."""

    async def search(**kwargs):
        """Record the call and return the fake 5-tuple."""
        calls.append(kwargs)
        return (
            "fake answer",
            full_context(),
            contributing,
            attribution_mode,
            sample_metrics() if metrics is None else metrics,
        )

    return search


def run_main_async(
    tmp_path, monkeypatch, module, mode, search_name, fake, index_entry_id=None
):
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
        index_entry_id=index_entry_id,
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


def run_main_async_multi(
    tmp_path,
    monkeypatch,
    module,
    questions,
    mode,
    search_name,
    fake,
    timeout,
    index_entry_id=None,
):
    """Drive main_async for many questions, returning exit code and records."""
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    questions_file = tmp_path / "questions.json"
    questions_file.write_text(json.dumps(questions))
    args = SimpleNamespace(
        root=root,
        corpus="CorpusX",
        questions_file=questions_file,
        mode=mode,
        community_level=2,
        response_type="multiple paragraphs",
        max_questions=None,
        concurrency=1,
        question_timeout=timeout,
        results=tmp_path / "results.json",
        sidecar=tmp_path / "sidecar.jsonl",
        index_entry_id=index_entry_id,
    )
    monkeypatch.setattr(module, "load_snapshot", lambda output_dir: dummy_tables())
    monkeypatch.setattr(
        "graphrag.config.load_config.load_config", lambda root: object()
    )
    monkeypatch.setattr(f"graphrag.api.query.{search_name}", fake)
    exit_code = None
    try:
        asyncio.run(module.main_async(args))
    except SystemExit as exc:
        exit_code = exc.code
    results = json.loads(args.results.read_text()) if args.results.exists() else []
    sidecar_records = (
        [
            json.loads(line)
            for line in args.sidecar.read_text().splitlines()
            if line.strip()
        ]
        if args.sidecar.exists()
        else []
    )
    return exit_code, results, sidecar_records


def make_question(question_id, text):
    """Return one Bench question record."""
    return {
        "id": question_id,
        "question": text,
        "source": "CorpusX",
        "answer": "Beta",
        "evidence": ["beta text"],
        "question_type": "factoid",
    }


def test_run_question_global_returns_contributing_attribution(monkeypatch):
    """Global mode unpacks the 5-tuple and propagates mode, contributing, metrics."""
    module = load_runner()
    calls = []
    contributing = contributing_context()
    monkeypatch.setattr(
        "graphrag.api.query.global_search",
        fake_global_search(calls, contributing, "cited"),
    )
    response, context_data, attribution_mode, contributing_data, metrics = asyncio.run(
        module.run_question(
            "global", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert calls[0]["return_contributing"] is True
    assert calls[0]["return_metrics"] is True
    assert metrics == sample_metrics()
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
    response, context_data, attribution_mode, contributing_data, metrics = asyncio.run(
        module.run_question(
            "global", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert calls[0]["return_contributing"] is True
    assert calls[0]["return_metrics"] is True
    assert metrics == sample_metrics()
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
    assert local_result[2:] == (None, None, None)
    basic_result = asyncio.run(
        module.run_question(
            "basic", object(), dummy_tables(), "Who?", 2, "multiple paragraphs"
        )
    )
    assert basic_result[0] == "basic answer"
    assert basic_result[2:] == (None, None, None)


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
    assert calls[0]["return_metrics"] is True
    assert results[0]["context"] == ["[reports] title: Beta | text: beta text"]
    assert results[0]["attribution_mode"] == "cited"
    assert results[0]["generated_answer"] == "fake answer"
    assert "prompt_tokens" not in results[0]
    assert "output_tokens" not in results[0]
    assert "llm_calls" not in results[0]
    assert "phase_elapsed_s" not in results[0]
    sidecar = sidecar_records[0]
    assert sidecar["prompt_tokens"] == sample_metrics()["prompt_tokens"]
    assert sidecar["output_tokens"] == sample_metrics()["output_tokens"]
    assert sidecar["llm_calls"] == sample_metrics()["llm_calls"]
    assert sidecar["phase_elapsed_s"] == sample_metrics()["phase_elapsed_s"]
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
    assert set(sidecar_records[0]) == {
        "id",
        "mode",
        "elapsed_s",
        "context_pieces",
        "context_chars",
        "context_ids",
        "attribution_mode",
    }


def test_main_async_timeout_then_success_retries_once(tmp_path, monkeypatch):
    """A first timeout is retried in place and then succeeds."""
    calls = []

    async def flaky_search(**kwargs):
        """Sleep past the timeout on the first call, then succeed."""
        calls.append(kwargs)
        if len(calls) == 1:
            await asyncio.sleep(5)
        return (
            "fake answer",
            full_context(),
            contributing_context(),
            "cited",
            sample_metrics(),
        )

    module = load_runner()
    exit_code, results, sidecar_records = run_main_async_multi(
        tmp_path,
        monkeypatch,
        module,
        [make_question("q1", "Who?")],
        "global",
        "global_search",
        flaky_search,
        timeout=0.05,
    )
    assert exit_code is None
    assert len(calls) == 2
    assert [r["id"] for r in results] == ["q1"]
    assert [r["id"] for r in sidecar_records] == ["q1"]
    assert sidecar_records[0]["prompt_tokens"] == sample_metrics()["prompt_tokens"]
    assert sidecar_records[0]["phase_elapsed_s"] == sample_metrics()["phase_elapsed_s"]


def test_main_async_permanent_timeout_writes_partial_and_exits_nonzero(
    tmp_path, monkeypatch
):
    """Third timeout records failure, writes successes, exits 1."""
    calls = []

    async def search(**kwargs):
        """Hang for the bad question and succeed otherwise."""
        calls.append(kwargs["query"])
        if kwargs["query"] == "Bad?":
            await asyncio.sleep(5)
        return (
            "fake answer",
            full_context(),
            contributing_context(),
            "cited",
            sample_metrics(),
        )

    module = load_runner()
    questions = [make_question("q1", "Who?"), make_question("q2", "Bad?")]
    exit_code, results, sidecar_records = run_main_async_multi(
        tmp_path,
        monkeypatch,
        module,
        questions,
        "global",
        "global_search",
        search,
        timeout=0.05,
    )
    assert exit_code == 1
    assert calls.count("Bad?") == 3
    assert [r["id"] for r in results] == ["q1"]
    assert [r["id"] for r in sidecar_records] == ["q1"]
    assert [r["id"] for r in sidecar_records] == [r["id"] for r in results]
    assert sidecar_records[0]["llm_calls"] == sample_metrics()["llm_calls"]


def test_main_async_other_exception_writes_partial_without_retry(tmp_path, monkeypatch):
    """A non-timeout exception is not retried and still writes partial results."""
    calls = []

    async def search(**kwargs):
        """Raise for the bad question and succeed otherwise."""
        calls.append(kwargs["query"])
        if kwargs["query"] == "Bad?":
            raise RuntimeError("boom")
        return (
            "fake answer",
            full_context(),
            contributing_context(),
            "cited",
            sample_metrics(),
        )

    module = load_runner()
    questions = [make_question("q1", "Who?"), make_question("q2", "Bad?")]
    exit_code, results, sidecar_records = run_main_async_multi(
        tmp_path,
        monkeypatch,
        module,
        questions,
        "global",
        "global_search",
        search,
        timeout=30,
    )
    assert exit_code == 1
    assert calls.count("Bad?") == 1
    assert [r["id"] for r in results] == ["q1"]
    assert [r["id"] for r in sidecar_records] == [r["id"] for r in results]


def test_main_async_two_timeouts_then_success(tmp_path, monkeypatch):
    """Two timeouts are retried in place and the third attempt succeeds."""
    calls = []

    async def flaky_search(**kwargs):
        """Sleep past the timeout on the first two calls, then succeed."""
        calls.append(kwargs)
        if len(calls) <= 2:
            await asyncio.sleep(5)
        return (
            "fake answer",
            full_context(),
            contributing_context(),
            "cited",
            sample_metrics(),
        )

    module = load_runner()
    exit_code, results, sidecar_records = run_main_async_multi(
        tmp_path,
        monkeypatch,
        module,
        [make_question("q1", "Who?")],
        "global",
        "global_search",
        flaky_search,
        timeout=0.05,
    )
    assert exit_code is None
    assert len(calls) == 3
    assert [r["id"] for r in results] == ["q1"]
    assert [r["id"] for r in sidecar_records] == ["q1"]


def test_main_async_dispatch_logged_before_answer(tmp_path, monkeypatch, capsys):
    """A dispatch line precedes the answered line for each question."""
    calls = []
    module = load_runner()
    run_main_async_multi(
        tmp_path,
        monkeypatch,
        module,
        [make_question("q1", "Who?")],
        "global",
        "global_search",
        fake_global_search(calls, contributing_context(), "cited"),
        timeout=30,
    )
    out = capsys.readouterr().out
    assert "dispatch q1 (global) attempt 1" in out
    assert "answered q1 (global)" in out
    assert out.index("dispatch q1") < out.index("answered q1")


def test_main_async_stamps_index_entry_id(tmp_path, monkeypatch):
    """Sidecar rows carry the index entry id when the runner is given one."""
    calls = []
    module = load_runner()
    exit_code, _results, sidecar_records = run_main_async_multi(
        tmp_path,
        monkeypatch,
        module,
        [make_question("q1", "Who?")],
        "global",
        "global_search",
        fake_global_search(calls, contributing_context(), "cited"),
        timeout=30,
        index_entry_id="entry-index-1",
    )
    assert exit_code is None
    assert sidecar_records[0]["index_entry_id"] == "entry-index-1"

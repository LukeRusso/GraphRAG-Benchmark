"""Chunk-score persistence and aggregation for context relevance v2."""

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest


def _load_v2():
    for name in (
        "langchain_core",
        "langchain_core.language_models",
        "langchain_core.callbacks",
        "Evaluation",
        "Evaluation.metrics",
        "Evaluation.metrics.utils",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["Evaluation"].__path__ = []
    sys.modules["Evaluation.metrics"].__path__ = []
    sys.modules["langchain_core.language_models"].BaseLanguageModel = object
    sys.modules["langchain_core.callbacks"].Callbacks = object

    class _JsonHandler:
        pass

    sys.modules["Evaluation.metrics.utils"].JSONHandler = _JsonHandler
    path = (
        Path(__file__).resolve().parents[2]
        / "Evaluation"
        / "metrics"
        / "context_relevance_v2.py"
    )
    spec = importlib.util.spec_from_file_location(
        "context_relevance_v2_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = _load_v2()


async def fake_evaluate(question, evidence, chunk, llm, callbacks, max_retries):
    """Score by first character: A=2, B=1, anything else=0."""
    return {"relevance_score": {"A": 2, "B": 1}.get(chunk[:1], 0)}


@pytest.fixture(autouse=True)
def _fake_judge(monkeypatch):
    monkeypatch.setattr(v2, "_evaluate_single_context", fake_evaluate)


def test_detailed_matches_headline_and_records_chunks():
    contexts = ["A short piece", "B" * 3000 + "A" * 3000 + "C" * 3000]
    score, pieces = asyncio.run(
        v2.compute_context_relevance_detailed("Q?", contexts, ["ev"], None)
    )
    assert pieces == [[1.0], [0.5, 1.0, 0.0]]
    assert score == pytest.approx(0.75)
    headline = asyncio.run(v2.compute_context_relevance("Q?", contexts, ["ev"], None))
    assert headline == pytest.approx(score)
    assert v2.aggregate_topk(pieces) == pytest.approx((1.0 + 1.0 + 0.5) / 3)
    assert v2.aggregate_max(pieces) == 1.0


def test_exact_question_match_piece_scores_zero():
    score, pieces = asyncio.run(
        v2.compute_context_relevance_detailed("Q?", ["Q?"], ["ev"], None)
    )
    assert score == 0.0
    assert pieces == [[0.0]]


def test_empty_contexts_score_zero_with_no_pieces():
    score, pieces = asyncio.run(
        v2.compute_context_relevance_detailed("Q?", [], ["ev"], None)
    )
    assert score == 0.0
    assert pieces == []
    assert v2.aggregate_topk(pieces) == 0.0
    assert v2.aggregate_max(pieces) == 0.0


def test_blank_pieces_are_skipped():
    score, pieces = asyncio.run(
        v2.compute_context_relevance_detailed("Q?", ["", "A piece"], ["ev"], None)
    )
    assert score == pytest.approx(1.0)
    assert pieces == [[1.0]]

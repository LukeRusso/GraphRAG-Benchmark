"""Chunked verdict matrix and aggregation for evidence recall v2."""

import asyncio
import importlib.util
import math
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
        / "evidence_recall_v2.py"
    )
    spec = importlib.util.spec_from_file_location("evidence_recall_v2_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = _load_v2()

EVIDENCES = ["ev-alpha", "ev-beta", "ev-gamma"]


async def fake_judge(question, chunk, evidences, llm, callbacks, max_retries):
    """Attribute by chunk prefix; omitted evidences stay missing verdicts."""
    if chunk.startswith("x"):
        mapping = {"ev-alpha": 1, "ev-beta": 0, "ev-gamma": 0}
    elif chunk.startswith("y"):
        mapping = {"ev-alpha": 1, "ev-beta": 0}
    elif chunk.startswith("z"):
        mapping = {"ev-alpha": 0, "ev-beta": 1}
    elif chunk.startswith("n"):
        mapping = {"ev-alpha": 1, "ev-beta": 0}
    else:
        mapping = {"ev-alpha": 1, "ev-beta": 0, "ev-gamma": 1}
    return [
        {"statement": evidence, "reason": "fake", "attributed": mapping[evidence]}
        for evidence in evidences
        if evidence in mapping
    ]


@pytest.fixture(autouse=True)
def _fake_judge(monkeypatch):
    monkeypatch.setattr(v2, "_judge_chunk", fake_judge)


def test_single_chunk_headline_matches_v1_fraction():
    score, matrix = asyncio.run(
        v2.compute_evidence_recall_detailed("Q?", ["hello context"], EVIDENCES, None)
    )
    assert matrix == [[1], [0], [1]]
    assert score == pytest.approx(2 / 3)
    headline = asyncio.run(
        v2.compute_evidence_recall("Q?", ["hello context"], EVIDENCES, None)
    )
    assert headline == pytest.approx(score)
    assert v2.aggregate_first(matrix) == pytest.approx(2 / 3)


def test_multi_chunk_first_any_and_corrob():
    contexts = ["x" * 20000 + "y" * 20000 + "z" * 100]
    score, matrix = asyncio.run(
        v2.compute_evidence_recall_detailed("Q?", contexts, EVIDENCES, None)
    )
    assert matrix == [[1, 1, 0], [0, 0, 1], [0, None, None]]
    assert score == pytest.approx(1 / 3)
    assert v2.aggregate_first(matrix) == pytest.approx(1 / 3)
    assert v2.aggregate_any(matrix) == pytest.approx(2 / 3)
    assert v2.aggregate_corrob(matrix) == pytest.approx(1 / 3)


def test_missing_verdict_never_counts_attributed():
    score, matrix = asyncio.run(
        v2.compute_evidence_recall_detailed("Q?", ["n context"], EVIDENCES, None)
    )
    assert matrix == [[1], [0], [None]]
    assert score == pytest.approx(1 / 2)
    assert v2.aggregate_first(matrix) == pytest.approx(1 / 2)
    assert v2.aggregate_any(matrix) == pytest.approx(1 / 2)
    assert v2.aggregate_corrob(matrix) == 0.0


def test_aggregates_on_hand_matrix():
    matrix = [[1, None], [0, 1], [None, None], [1, 1]]
    assert v2.aggregate_first(matrix) == pytest.approx(2 / 3)
    assert v2.aggregate_any(matrix) == 1.0
    assert v2.aggregate_corrob(matrix) == pytest.approx(1 / 3)
    assert math.isnan(v2.aggregate_first([]))
    assert math.isnan(v2.aggregate_any([[None]]))
    assert math.isnan(v2.aggregate_corrob([]))


def test_empty_contexts_match_v1_zero():
    score, matrix = asyncio.run(
        v2.compute_evidence_recall_detailed("Q?", [], EVIDENCES, None)
    )
    assert score == 0.0
    assert matrix == [[], [], []]
    headline = asyncio.run(v2.compute_evidence_recall("Q?", ["", " "], EVIDENCES, None))
    assert headline == 0.0


def test_empty_evidences_match_v1_nan():
    score, matrix = asyncio.run(
        v2.compute_evidence_recall_detailed("Q?", ["hello context"], [], None)
    )
    assert math.isnan(score)
    assert matrix == []


def test_empty_question_is_not_special_cased():
    score, matrix = asyncio.run(
        v2.compute_evidence_recall_detailed("", ["hello context"], EVIDENCES, None)
    )
    assert matrix == [[1], [0], [1]]
    assert score == pytest.approx(2 / 3)


def test_bad_contexts_type_raises_like_v1():
    with pytest.raises(ValueError):
        asyncio.run(v2.compute_evidence_recall_detailed("Q?", 123, EVIDENCES, None))

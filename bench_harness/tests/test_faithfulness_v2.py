"""Chunked verdict matrix and aggregates for faithfulness v2."""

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

    def _strict_json_loads(text):
        raise ValueError("stub")

    sys.modules["Evaluation.metrics.utils"].JSONHandler = _JsonHandler
    sys.modules["Evaluation.metrics.utils"].strict_json_loads = _strict_json_loads

    root = Path(__file__).resolve().parents[2]
    faithfulness_path = root / "Evaluation" / "metrics" / "faithfulness.py"
    faithfulness_spec = importlib.util.spec_from_file_location(
        "Evaluation.metrics.faithfulness", faithfulness_path
    )
    faithfulness_module = importlib.util.module_from_spec(faithfulness_spec)
    sys.modules["Evaluation.metrics.faithfulness"] = faithfulness_module
    faithfulness_spec.loader.exec_module(faithfulness_module)

    path = root / "Evaluation" / "metrics" / "faithfulness_v2.py"
    spec = importlib.util.spec_from_file_location("faithfulness_v2_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = _load_v2()

_statements = {"items": []}
_verdicts = {}


async def fake_generate(question, answer, llm, callbacks, max_retries):
    """Return the statements configured by the current test."""
    return list(_statements["items"])


async def fake_evaluate(statements, context, llm, callbacks, max_retries):
    """Return verdicts configured per chunk marker, or none when unconfigured."""
    configured = _verdicts.get(context[:1])
    if configured is None:
        return []
    return [
        {"statement": statement, "reason": "", "verdict": configured[statement]}
        for statement in statements
    ]


@pytest.fixture(autouse=True)
def _fake_judges(monkeypatch):
    _statements["items"] = []
    _verdicts.clear()
    monkeypatch.setattr(v2, "_generate_statements", fake_generate)
    monkeypatch.setattr(v2, "_evaluate_statements", fake_evaluate)


def test_single_chunk_headline_matches_v1_fraction():
    _statements["items"] = ["s1", "s2", "s3"]
    _verdicts["A"] = {"s1": 1, "s2": 0, "s3": 1}
    headline, matrix, statements = asyncio.run(
        v2.compute_faithfulness_detailed("An answer.", ["A short context"], None)
    )
    assert statements == ["s1", "s2", "s3"]
    assert matrix == [[1], [0], [1]]
    assert headline == pytest.approx(2 / 3)
    assert v2.aggregate_first(matrix) == pytest.approx(2 / 3)
    assert v2.aggregate_any(matrix) == pytest.approx(2 / 3)
    assert v2.aggregate_corrob(matrix) == 0.0
    wrapper = asyncio.run(
        v2.compute_faithfulness("An answer.", ["A short context"], None)
    )
    assert wrapper == pytest.approx(headline)


def test_multi_chunk_any_and_corrob_aggregates():
    _statements["items"] = ["s1", "s2"]
    _verdicts["A"] = {"s1": 0, "s2": 0}
    _verdicts["B"] = {"s1": 0, "s2": 1}
    _verdicts["C"] = {"s1": 1, "s2": 1}
    context = "A" * 10000 + "B" * 10000 + "C" * 5000
    headline, matrix, statements = asyncio.run(
        v2.compute_faithfulness_detailed("An answer.", [context], None)
    )
    assert statements == ["s1", "s2"]
    assert matrix == [[0, 0, 1], [0, 1, 1]]
    assert headline == 0.0
    assert v2.aggregate_first(matrix) == 0.0
    assert v2.aggregate_any(matrix) == 1.0
    assert v2.aggregate_corrob(matrix) == pytest.approx(0.5)


def test_empty_answer_scores_one_for_all_aggregates():
    _statements["items"] = []
    headline, matrix, statements = asyncio.run(
        v2.compute_faithfulness_detailed("", ["A short context"], None)
    )
    assert headline == 1.0
    assert matrix == []
    assert statements == []
    assert v2.aggregate_first(matrix) == 1.0
    assert v2.aggregate_any(matrix) == 1.0
    assert v2.aggregate_corrob(matrix) == 1.0


def test_all_verdicts_invalid_scores_nan():
    _statements["items"] = ["s1", "s2"]
    headline, matrix, statements = asyncio.run(
        v2.compute_faithfulness_detailed("An answer.", ["X short context"], None)
    )
    assert statements == ["s1", "s2"]
    assert matrix == [[None], [None]]
    assert math.isnan(headline)
    assert math.isnan(v2.aggregate_any(matrix))
    assert math.isnan(v2.aggregate_corrob(matrix))

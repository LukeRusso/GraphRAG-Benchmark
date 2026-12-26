from langchain_core.callbacks import Callbacks
from langchain_core.language_models import BaseLanguageModel

from Evaluation.metrics.utils import JSONHandler

EVIDENCE_RECALL_PROMPT = """
### Task
You are given a list of evidences and a Context. For each evidence, determine whether it can be attributed to the Context.

Respond ONLY with a JSON object containing a "classifications" list. Each item should include:
- "statement": the exact evidence string
- "reason": a brief explanation (1 sentence)
- "attributed": 1 if the evidence can be attributed to the Context, otherwise 0

### Example
Input:
Context: "Einstein won the Nobel Prize in 1921 for physics."
Evidence: ["Einstein received the Nobel Prize", "He was born in Germany"]

Output:
{{
  "classifications": [
    {{
      "statement": "Einstein received the Nobel Prize",
      "reason": "Matches context about Nobel Prize",
      "attributed": 1
    }},
    {{
      "statement": "He was born in Germany",
      "reason": "Birth information not in context",
      "attributed": 0
    }}
  ]
}}

### Actual Input
Context: "{context}"

Evidence: {evidence}

Question: "{question}" (for reference only)

### Your Response:
"""

CHUNK_SIZE = 20000


async def compute_evidence_recall_detailed(
    question: str,
    contexts: list[str] | str,
    evidences: list[str],
    llm: BaseLanguageModel,
    callbacks: Callbacks = None,
    max_retries: int = 2,
) -> tuple[float, list[list[int | None]]]:
    """Return the chunk-0 headline score and the per-item per-chunk verdict matrix.

    Chunk 0 is the first 20000 characters of the joined context, exactly the
    capped string the v1 metric judges, so the headline reproduces v1. The
    denominator is the number of items with a valid chunk-0 verdict, mirroring
    v1, which divides by its validated classifications; it is nan when there
    are no valid chunk-0 verdicts, and 0.0 for blank context as in v1.
    """
    if isinstance(contexts, list):
        context_str = "\n".join(contexts)
    elif isinstance(contexts, str):
        context_str = contexts
    else:
        raise ValueError("contexts must be a list of strings or a single string.")

    evidence_items = [evidences] if isinstance(evidences, str) else list(evidences)

    if not context_str.strip():
        return 0.0, [[] for _ in evidence_items]

    chunks = [
        context_str[index : index + CHUNK_SIZE]
        for index in range(0, len(context_str), CHUNK_SIZE)
    ]
    chunk_rows = []
    for chunk in chunks:
        classifications = await _judge_chunk(
            question, chunk, evidences, llm, callbacks, max_retries
        )
        chunk_rows.append(_verdict_row(classifications, evidence_items))

    matrix = [
        [chunk_rows[chunk_index][item_index] for chunk_index in range(len(chunks))]
        for item_index in range(len(evidence_items))
    ]
    return aggregate_first(matrix), matrix


async def compute_evidence_recall(
    question: str,
    contexts: list[str] | str,
    evidences: list[str],
    llm: BaseLanguageModel,
    callbacks: Callbacks = None,
    max_retries: int = 2,
) -> float:
    """Return the v1-compatible headline score from chunk-0 verdicts only."""
    headline, _matrix = await compute_evidence_recall_detailed(
        question, contexts, evidences, llm, callbacks, max_retries
    )
    return headline


def aggregate_first(matrix: list[list[int | None]]) -> float:
    """Fraction of valid chunk-0 verdicts attributed, over valid chunk-0 verdicts.

    Items with no valid chunk-0 verdict are excluded from the denominator and
    never count as attributed; returns nan when no chunk-0 verdict is valid.
    """
    valid = [row[0] for row in matrix if row and row[0] is not None]
    if not valid:
        return float("nan")
    return sum(1 for verdict in valid if verdict == 1) / len(valid)


def aggregate_any(matrix: list[list[int | None]]) -> float:
    """Fraction of items attributed in any chunk, over items with a valid verdict.

    The denominator is the number of items with at least one valid verdict in
    any chunk, the same valid-only rule as the headline; None never counts as
    attributed. Returns nan when no verdict is valid.
    """
    valid_rows = [row for row in matrix if any(verdict is not None for verdict in row)]
    if not valid_rows:
        return float("nan")
    attributed = sum(1 for row in valid_rows if any(verdict == 1 for verdict in row))
    return attributed / len(valid_rows)


def aggregate_corrob(matrix: list[list[int | None]]) -> float:
    """Fraction of items attributed in at least two chunks, over valid items.

    The denominator is the number of items with at least one valid verdict in
    any chunk, the same valid-only rule as the headline; None never counts as
    attributed. Returns nan when no verdict is valid.
    """
    valid_rows = [row for row in matrix if any(verdict is not None for verdict in row)]
    if not valid_rows:
        return float("nan")
    attributed = sum(
        1 for row in valid_rows if sum(1 for verdict in row if verdict == 1) >= 2
    )
    return attributed / len(valid_rows)


async def _judge_chunk(
    question: str,
    chunk: str,
    evidences: list[str],
    llm: BaseLanguageModel,
    callbacks: Callbacks,
    max_retries: int,
) -> list[dict]:
    """Judge one chunk against all evidences using the v1 prompt verbatim."""
    prompt = EVIDENCE_RECALL_PROMPT.format(
        question=question,
        context=chunk,
        evidence=evidences,
    )
    return await _get_classifications(prompt, llm, callbacks, max_retries)


async def _get_classifications(
    prompt: str,
    llm: BaseLanguageModel,
    callbacks: Callbacks,
    max_retries: int,
    self_healing: bool = False,
) -> list[dict]:
    """Get valid classifications from the LLM with retries, as in v1."""
    parser = JSONHandler(max_retries=max_retries, self_healing=self_healing)

    for _ in range(max_retries):
        try:
            response = await llm.ainvoke(prompt, config={"callbacks": callbacks})
            classifications = await parser.parse_with_fallbacks(
                response.content,
                key="classifications",
                llm=llm if self_healing else None,
                callbacks=callbacks,
            )
            return _validate_classifications(classifications)
        except Exception:
            continue
    return []


def _validate_classifications(classifications: list) -> list[dict]:
    """Keep only classifications with the required fields and verdicts, as in v1."""
    valid = []
    for item in classifications:
        try:
            if (
                isinstance(item, dict)
                and "statement" in item
                and "reason" in item
                and "attributed" in item
                and item["attributed"] in {0, 1}
            ):
                valid.append(
                    {
                        "statement": str(item["statement"]),
                        "reason": str(item["reason"]),
                        "attributed": int(item["attributed"]),
                    }
                )
        except (TypeError, ValueError):
            continue
    return valid


def _verdict_row(
    classifications: list[dict], evidence_items: list[str]
) -> list[int | None]:
    """Map one chunk's classifications onto evidence items, by statement then position.

    An exact statement match takes the first unassigned matching item; any
    other classification takes the first unassigned item, so chunk 0 counts
    the same validated classifications v1 counts. Items with no classification
    stay None and extra classifications beyond the evidence list are dropped.
    """
    row: list[int | None] = [None] * len(evidence_items)
    for classification in classifications:
        target = None
        for index, evidence in enumerate(evidence_items):
            if row[index] is None and evidence == classification["statement"]:
                target = index
                break
        if target is None:
            for index in range(len(row)):
                if row[index] is None:
                    target = index
                    break
        if target is not None:
            row[target] = classification["attributed"]
    return row

from langchain_core.callbacks import Callbacks
from langchain_core.language_models import BaseLanguageModel

from Evaluation.metrics.faithfulness import _evaluate_statements, _generate_statements

CHUNK_SIZE = 10000


async def compute_faithfulness_detailed(
    answer: str,
    contexts: list[str],
    llm: BaseLanguageModel,
    callbacks: Callbacks = None,
    max_retries: int = 2,
    *,
    question: str = "",
) -> tuple[float, list[list[int | None]], list[str]]:
    """Return the v1 headline score, the per-statement per-chunk verdict matrix, and the statements.

    Chunk 0 is the first 10000 characters of the newline-joined contexts,
    exactly the capped context the v1 metric judges, with the same statement
    extraction and verdict prompts, so the headline reproduces the v1
    fraction of supported statements over its valid verdicts. Statements
    with no valid verdict for a scope are excluded from that scope's
    denominator, and None verdicts never count as supported. With no
    statements the headline is 1.0 for a blank answer and nan otherwise, as
    in v1; with statements but blank context it is 0.0 as in v1.
    """
    statements = await _generate_statements(
        question, answer, llm, callbacks, max_retries
    )
    if not statements:
        return (1.0 if not answer.strip() else float("nan")), [], []

    context_str = "\n".join(contexts)
    if not context_str.strip():
        return 0.0, [[] for _ in statements], statements

    chunks = [
        context_str[index : index + CHUNK_SIZE]
        for index in range(0, len(context_str), CHUNK_SIZE)
    ]
    chunk_rows = []
    for chunk in chunks:
        verdicts = await _evaluate_statements(
            statements, chunk, llm, callbacks, max_retries
        )
        chunk_rows.append(_verdict_row(verdicts, statements))

    matrix = [
        [chunk_rows[chunk_index][statement_index] for chunk_index in range(len(chunks))]
        for statement_index in range(len(statements))
    ]
    return aggregate_first(matrix), matrix, statements


async def compute_faithfulness(
    answer: str,
    contexts: list[str],
    llm: BaseLanguageModel,
    callbacks: Callbacks = None,
    max_retries: int = 2,
    *,
    question: str = "",
) -> float:
    """Return the v1-compatible headline faithfulness score from chunk-0 verdicts only."""
    headline, _matrix, _statements = await compute_faithfulness_detailed(
        answer, contexts, llm, callbacks, max_retries, question=question
    )
    return headline


def aggregate_first(matrix: list[list[int | None]]) -> float:
    """Fraction of valid chunk-0 verdicts supported, over valid chunk-0 verdicts.

    Statements with no valid chunk-0 verdict are excluded from the
    denominator. Returns 1.0 when there are no statements, and nan when
    statements exist but no chunk-0 verdict is valid.
    """
    if not matrix:
        return 1.0
    valid = [row[0] for row in matrix if row and row[0] is not None]
    if not valid:
        return float("nan")
    return sum(1 for verdict in valid if verdict == 1) / len(valid)


def aggregate_any(matrix: list[list[int | None]]) -> float:
    """Fraction of statements supported in any chunk, over statements with a valid verdict.

    Statements with at least one valid verdict in any chunk form the
    denominator, and None verdicts never count as supported. Returns 1.0
    when there are no statements, and nan when statements exist but no
    verdict is valid.
    """
    if not matrix:
        return 1.0
    valid_rows = [row for row in matrix if any(verdict is not None for verdict in row)]
    if not valid_rows:
        return float("nan")
    supported = sum(1 for row in valid_rows if any(verdict == 1 for verdict in row))
    return supported / len(valid_rows)


def aggregate_corrob(matrix: list[list[int | None]]) -> float:
    """Fraction of statements supported in at least two chunks, over statements with a valid verdict.

    Statements with at least one valid verdict in any chunk form the
    denominator, and None verdicts never count as supported. Returns 1.0
    when there are no statements, and nan when statements exist but no
    verdict is valid.
    """
    if not matrix:
        return 1.0
    valid_rows = [row for row in matrix if any(verdict is not None for verdict in row)]
    if not valid_rows:
        return float("nan")
    supported = sum(
        1 for row in valid_rows if sum(1 for verdict in row if verdict == 1) >= 2
    )
    return supported / len(valid_rows)


def _verdict_row(verdicts: list[dict], statements: list[str]) -> list[int | None]:
    """Map one chunk's validated verdicts onto statements, by text then position.

    An exact statement match takes the first unassigned matching statement;
    any other verdict takes the first unassigned statement, so chunk 0
    counts the same validated verdicts v1 counts. Statements with no
    verdict stay None and verdicts beyond the statements are dropped.
    """
    row: list[int | None] = [None] * len(statements)
    for verdict in verdicts:
        if verdict.get("verdict") not in {0, 1}:
            continue
        target = None
        for index, statement in enumerate(statements):
            if row[index] is None and statement == verdict.get("statement"):
                target = index
                break
        if target is None:
            for index in range(len(row)):
                if row[index] is None:
                    target = index
                    break
        if target is not None:
            row[target] = int(verdict["verdict"])
    return row

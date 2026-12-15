"""Finish-reason accounting over a GraphRAG response cache directory."""

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def finish_reason_counts(cache_dir):
    """Count completion finish reasons across every cached LLM response."""
    counts: dict[str, int] = {}
    calls = 0
    for path in sorted(Path(cache_dir).rglob("*")):
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text())
            reason = doc["result"]["response"]["choices"][0]["finish_reason"]
        except (KeyError, IndexError, OSError, TypeError, ValueError) as exc:
            log.debug("skipping cache file %s: %s", path, exc)
            continue
        calls += 1
        counts[reason] = counts.get(reason, 0) + 1
    return {"calls": calls, "finish_reason": counts}

"""Job row synthesis from records for the dashboard aggregator."""

from aggregator import _job_elapsed, _job_exit_code, _record_ts, _text_or_none


def _record_field(records, key):
    """Return the first non-null field value across records in time order."""
    for record in records:
        value = record.get(key)
        if value is not None:
            return value
    return None


def _synthesized_state(records):
    """Return the job state implied by the latest lifecycle record."""
    state = "pending"
    for record in records:
        action = record.get("action")
        if action == "job_finished":
            state = "done" if record.get("exit_code") == 0 else "failed"
        elif action == "job_cancelled":
            state = "cancelled"
        elif action == "job_claimed":
            state = "running"
        elif action in ("job_enqueued", "job_retried"):
            state = "pending"
    return state


def _job_row_from_records(host, job_id, records):
    """Return a job row synthesized from records when no queue file exists."""
    ordered = sorted(records, key=lambda r: r.get("ts") or "")
    failures = sum(
        1
        for r in ordered
        if r.get("action") == "job_finished" and r.get("exit_code") not in (0, None)
    )
    return {
        "host": host,
        "job_id": job_id,
        "kind": _text_or_none(_record_field(ordered, "kind")) or "",
        "corpus": _text_or_none(_record_field(ordered, "corpus")),
        "arm": _text_or_none(_record_field(ordered, "arm")),
        "mode": _text_or_none(_record_field(ordered, "mode")),
        "state": _synthesized_state(ordered),
        "priority": None,
        "attempts": failures,
        "created_at": _text_or_none(
            _record_ts(records, ("job_enqueued",), earliest=True)
        ),
        "started_at": _text_or_none(
            _record_ts(records, ("job_claimed",), earliest=False)
        ),
        "finished_at": _text_or_none(
            _record_ts(records, ("job_finished", "job_cancelled"), earliest=False)
        ),
        "exit_code": _job_exit_code({}, {}, {}, records),
        "elapsed_s": _job_elapsed({}, {}, {}, records),
        "profile": None,
        "params_json": None,
    }

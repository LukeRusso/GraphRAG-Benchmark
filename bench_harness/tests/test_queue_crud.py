"""Tests for the queue list/update/delete CLI and queue.py CRUD helpers."""

import json
from types import SimpleNamespace

import pytest

from bench_harness.common.queue import (
    blocked_jobs,
    enqueue,
    list_jobs,
    queue_dirs,
    ready_jobs,
)
from bench_harness.graphrag import enqueue as enqueue_module
from bench_harness.graphrag.orchestrate import build_parser
from bench_harness.graphrag.queue_cli import cmd_queue


def write_job(work, state, job):
    """Write a job JSON file directly under a queue state directory."""
    directory = queue_dirs(work)[state]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{job['id']}.json"
    path.write_text(json.dumps(job, indent=2, sort_keys=True))
    return path


def read_job(work, state, job_id):
    """Load a job JSON file from a queue state directory."""
    return json.loads((queue_dirs(work)[state] / f"{job_id}.json").read_text())


def job_dict(job_id, kind="query", depends_on=None, **extra):
    """Build a minimal valid job dict."""
    job = {
        "id": job_id,
        "kind": kind,
        "corpus": "Corpus-1",
        "profile": "test",
        "variant": "v1",
        "depends_on": depends_on or [],
        "priority": 100,
        "attempts": 0,
        "max_attempts": 3,
        "created": "2026-01-01T00:00:00+00:00",
        "params": {},
    }
    job.update(extra)
    return job


def run_queue(work, *argv):
    """Run the queue CLI through the real parser."""
    args = build_parser().parse_args(
        ["--work", str(work), "--profile", "dummy.yaml", "queue", *argv]
    )
    cmd_queue(args)


def test_selector_filters_list(tmp_path, capsys):
    """Kind, contains, and state filters each restrict the listing."""
    write_job(tmp_path, "pending", job_dict("query-Corpus-1-local"))
    write_job(tmp_path, "pending", job_dict("score-Corpus-1-local", kind="score"))
    write_job(tmp_path, "done", job_dict("build_index-Corpus-1", kind="build_index"))
    run_queue(tmp_path, "list", "--kind", "query")
    out = capsys.readouterr().out
    assert "query-Corpus-1-local" in out
    assert "score-Corpus-1-local" not in out
    run_queue(tmp_path, "list", "--contains", "score")
    out = capsys.readouterr().out
    assert "score-Corpus-1-local" in out
    assert "query-Corpus-1-local" not in out
    run_queue(tmp_path, "list", "--state", "done")
    out = capsys.readouterr().out
    assert "build_index-Corpus-1" in out
    assert "query-Corpus-1-local" not in out
    run_queue(tmp_path, "list", "--kind", "query", "--state", "pending")
    out = capsys.readouterr().out
    assert "query-Corpus-1-local" in out
    assert "[done] 0" in out


def test_list_ids_mode(tmp_path, capsys):
    """--ids prints bare job ids, one per line."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    write_job(tmp_path, "pending", job_dict("query-b"))
    run_queue(tmp_path, "list", "--ids")
    out = capsys.readouterr().out
    assert out.splitlines() == ["query-a", "query-b"]


def test_mutating_without_selector_errors(tmp_path):
    """Update and delete require a selector or --all."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "update", "--cancel")
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "delete")
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "update", "--all")


def test_cancel_bulk_pending_dry_run_changes_nothing(tmp_path, capsys):
    """A dry-run cancel reports matched ids and leaves every file untouched."""
    first = write_job(tmp_path, "pending", job_dict("query-a"))
    second = write_job(tmp_path, "pending", job_dict("query-b"))
    before = (first.read_text(), second.read_text())
    run_queue(tmp_path, "update", "--cancel", "--kind", "query", "--dry-run")
    out = capsys.readouterr().out
    assert "query-a: would-cancel" in out
    assert "query-b: would-cancel" in out
    assert (first.read_text(), second.read_text()) == before


def test_cancel_bulk_pending_moves_and_stamps(tmp_path, capsys):
    """Cancel moves pending files to cancelled/ with a cancelled_at stamp."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    write_job(tmp_path, "pending", job_dict("query-b"))
    run_queue(tmp_path, "update", "--cancel", "--kind", "query")
    out = capsys.readouterr().out
    assert "query-a: cancelled" in out
    assert "matched 2 job(s)" in out
    assert list_jobs(tmp_path)["pending"] == []
    for job_id in ("query-a", "query-b"):
        job = read_job(tmp_path, "cancelled", job_id)
        assert job["cancelled_at"]


def test_cancel_warns_about_newly_blocked_dependents(tmp_path, capsys):
    """Cancelling an arm job warns that its pending dependent is now blocked."""
    write_job(tmp_path, "pending", job_dict("arm-a", kind="build_communities"))
    write_job(tmp_path, "pending", job_dict("query-a", depends_on=["arm-a"]))
    run_queue(tmp_path, "update", "--cancel", "arm-a")
    out = capsys.readouterr().out
    assert "warning: 1 pending dependent(s) now blocked" in out


def test_cancel_running_job_moves_file_and_keeps_attempts(tmp_path, capsys):
    """Cancelling a running job moves its file, stamps it, and warns."""
    write_job(tmp_path, "running", job_dict("query-a", attempts=2))
    run_queue(tmp_path, "update", "--cancel", "query-a")
    out = capsys.readouterr().out
    assert "query-a: cancelled" in out
    assert "subprocess unaffected" in out
    job = read_job(tmp_path, "cancelled", "query-a")
    assert job["attempts"] == 2
    assert job["cancelled_at"]


def test_cancel_already_cancelled_is_skipped(tmp_path, capsys):
    """Cancelling a cancelled job is a reported no-op."""
    write_job(tmp_path, "cancelled", job_dict("query-a", cancelled_at="t"))
    run_queue(tmp_path, "update", "--cancel", "query-a")
    out = capsys.readouterr().out
    assert "query-a: skipped(cancelled)" in out
    assert read_job(tmp_path, "cancelled", "query-a")["cancelled_at"] == "t"


@pytest.mark.parametrize("state", ["done", "failed", "cancelled", "running"])
def test_retry_from_any_terminal_or_running_state(tmp_path, capsys, state):
    """Retry returns the job to pending with attempts and timestamps cleared."""
    job = job_dict(
        "query-a",
        attempts=3,
        started_at="t0",
        finished_at="t1",
        last_error={"exit": 1},
        cancelled_at="t2",
    )
    write_job(tmp_path, state, job)
    run_queue(tmp_path, "update", "--retry", "query-a")
    out = capsys.readouterr().out
    assert "query-a: retried" in out
    retried = read_job(tmp_path, "pending", "query-a")
    assert retried["attempts"] == 0
    for key in ("started_at", "finished_at", "last_error", "cancelled_at"):
        assert key not in retried


def test_retry_keep_attempts(tmp_path):
    """--keep-attempts preserves the attempt count on retry."""
    write_job(tmp_path, "failed", job_dict("query-a", attempts=2))
    run_queue(tmp_path, "update", "--retry", "--keep-attempts", "query-a")
    assert read_job(tmp_path, "pending", "query-a")["attempts"] == 2


def test_retry_pending_is_skipped(tmp_path, capsys):
    """Retrying a pending job changes nothing."""
    path = write_job(tmp_path, "pending", job_dict("query-a", attempts=1))
    before = path.read_text()
    run_queue(tmp_path, "update", "--retry", "query-a")
    out = capsys.readouterr().out
    assert "query-a: skipped(pending)" in out
    assert path.read_text() == before


def test_cancel_by_kind_default_scope_skips_done_and_failed(tmp_path, capsys):
    """Cancel by kind without --state only touches pending and running jobs."""
    write_job(tmp_path, "pending", job_dict("query-pending"))
    write_job(tmp_path, "running", job_dict("query-running", attempts=2))
    write_job(tmp_path, "done", job_dict("query-done"))
    write_job(tmp_path, "failed", job_dict("query-failed"))
    run_queue(tmp_path, "update", "--cancel", "--kind", "query")
    out = capsys.readouterr().out
    assert "matched 2 job(s)" in out
    assert "query-pending: cancelled" in out
    assert "query-running: cancelled" in out
    assert "query-done" not in out
    assert "query-failed" not in out
    assert read_job(tmp_path, "cancelled", "query-pending")["cancelled_at"]
    assert read_job(tmp_path, "cancelled", "query-running")["attempts"] == 2
    assert (queue_dirs(tmp_path)["done"] / "query-done.json").exists()
    assert (queue_dirs(tmp_path)["failed"] / "query-failed.json").exists()


def test_retry_by_kind_default_scope_reaches_terminal_and_running(tmp_path, capsys):
    """Retry by kind without --state reaches done/failed/cancelled/running, not pending."""
    for state in ("done", "failed", "cancelled", "running"):
        write_job(tmp_path, state, job_dict(f"query-{state}", attempts=3))
    pending = write_job(tmp_path, "pending", job_dict("query-pending", attempts=1))
    before = pending.read_text()
    run_queue(tmp_path, "update", "--retry", "--kind", "query")
    out = capsys.readouterr().out
    assert "matched 4 job(s)" in out
    assert "query-pending" not in out
    for state in ("done", "failed", "cancelled", "running"):
        assert f"query-{state}: retried" in out
        assert read_job(tmp_path, "pending", f"query-{state}")["attempts"] == 0
    assert pending.read_text() == before


def test_delete_by_kind_default_scope_keeps_pending(tmp_path, capsys):
    """Delete by kind without --state keeps pending; --state pending purges it."""
    write_job(tmp_path, "pending", job_dict("query-pending"))
    write_job(tmp_path, "running", job_dict("query-running"))
    write_job(tmp_path, "done", job_dict("query-done"))
    write_job(tmp_path, "failed", job_dict("query-failed"))
    write_job(tmp_path, "cancelled", job_dict("query-cancelled"))
    run_queue(tmp_path, "delete", "--kind", "query")
    out = capsys.readouterr().out
    assert "matched 3 job(s)" in out
    assert (queue_dirs(tmp_path)["pending"] / "query-pending.json").exists()
    assert (queue_dirs(tmp_path)["running"] / "query-running.json").exists()
    for state in ("done", "failed", "cancelled"):
        assert not (queue_dirs(tmp_path)[state] / f"query-{state}.json").exists()
    run_queue(tmp_path, "delete", "--kind", "query", "--state", "pending")
    out = capsys.readouterr().out
    assert "matched 1 job(s)" in out
    assert "query-pending: deleted" in out
    assert not (queue_dirs(tmp_path)["pending"] / "query-pending.json").exists()
    assert (queue_dirs(tmp_path)["running"] / "query-running.json").exists()


def test_explicit_state_overrides_cancel_default(tmp_path, capsys):
    """Cancel with --state done cancels done jobs and spares pending ones."""
    write_job(tmp_path, "done", job_dict("query-done"))
    write_job(tmp_path, "pending", job_dict("query-pending"))
    run_queue(tmp_path, "update", "--cancel", "--kind", "query", "--state", "done")
    out = capsys.readouterr().out
    assert "matched 1 job(s)" in out
    assert "query-done: cancelled" in out
    assert (queue_dirs(tmp_path)["pending"] / "query-pending.json").exists()


def test_explicit_state_overrides_retry_default(tmp_path, capsys):
    """Retry with --state pending matches only pending jobs and spares done ones."""
    pending = write_job(tmp_path, "pending", job_dict("query-pending", attempts=1))
    before = pending.read_text()
    write_job(tmp_path, "done", job_dict("query-done", attempts=3))
    run_queue(tmp_path, "update", "--retry", "--kind", "query", "--state", "pending")
    out = capsys.readouterr().out
    assert "matched 1 job(s)" in out
    assert "query-pending: skipped(pending)" in out
    assert pending.read_text() == before
    assert (queue_dirs(tmp_path)["done"] / "query-done.json").exists()


def test_setter_default_scope_and_explicit_state_override(tmp_path, capsys):
    """Setters default to pending/running; --state done retargets them."""
    write_job(tmp_path, "pending", job_dict("query-pending", priority=10))
    write_job(tmp_path, "running", job_dict("query-running", priority=10))
    write_job(tmp_path, "done", job_dict("query-done", priority=10))
    run_queue(tmp_path, "update", "--priority", "99", "--kind", "query")
    out = capsys.readouterr().out
    assert "matched 2 job(s)" in out
    assert read_job(tmp_path, "pending", "query-pending")["priority"] == 99
    assert read_job(tmp_path, "running", "query-running")["priority"] == 99
    assert read_job(tmp_path, "done", "query-done")["priority"] == 10
    run_queue(
        tmp_path,
        "update",
        "--priority",
        "7",
        "--kind",
        "query",
        "--state",
        "done",
    )
    out = capsys.readouterr().out
    assert "matched 1 job(s)" in out
    assert read_job(tmp_path, "done", "query-done")["priority"] == 7
    assert read_job(tmp_path, "pending", "query-pending")["priority"] == 99


def test_setters_priority_and_params(tmp_path, capsys):
    """--priority and --param setters apply with JSON-parsed values."""
    write_job(tmp_path, "pending", job_dict("arm-a", kind="build_communities"))
    run_queue(
        tmp_path,
        "update",
        "--priority",
        "39",
        "--param",
        "params.timeout=600",
        "--param",
        "params.enabled=true",
        "--param",
        "params.judge_label=local-x",
        "arm-a",
    )
    out = capsys.readouterr().out
    assert "arm-a: updated" in out
    job = read_job(tmp_path, "pending", "arm-a")
    assert job["priority"] == 39
    assert job["params"] == {
        "timeout": 600,
        "enabled": True,
        "judge_label": "local-x",
    }


def test_param_priority_assignment(tmp_path):
    """--param priority=N sets the top-level priority."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    run_queue(tmp_path, "update", "--param", "priority=41", "query-a")
    assert read_job(tmp_path, "pending", "query-a")["priority"] == 41


def test_param_rejects_other_keys(tmp_path):
    """--param rejects non-allowlisted keys and non-integer priority."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "update", "--param", "id=hacked", "query-a")
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "update", "--param", "priority=high", "query-a")
    assert read_job(tmp_path, "pending", "query-a")["id"] == "query-a"


def test_drop_dep_prefix_unblocks(tmp_path):
    """--drop-dep-prefix removes matching deps and makes the job ready."""
    write_job(tmp_path, "cancelled", job_dict("build_communities-a"))
    write_job(
        tmp_path,
        "pending",
        job_dict("query-a", depends_on=["build_communities-a"]),
    )
    run_queue(
        tmp_path,
        "update",
        "--drop-dep-prefix",
        "build_communities-a",
        "query-a",
    )
    job = read_job(tmp_path, "pending", "query-a")
    assert job["depends_on"] == []
    assert [job["id"] for job in ready_jobs(tmp_path)] == ["query-a"]


def test_action_group_exclusivity(tmp_path):
    """Actions cannot be combined with each other or with setters."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "update", "--retry", "--priority", "5", "query-a")
    with pytest.raises(SystemExit):
        run_queue(tmp_path, "update", "--retry", "--cancel", "query-a")


def test_delete_purge_bulk_and_dry_run(tmp_path, capsys):
    """Delete dry-run changes nothing; a real purge unlinks matched jobs."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    write_job(tmp_path, "done", job_dict("query-b"))
    write_job(tmp_path, "pending", job_dict("score-a", kind="score"))
    run_queue(tmp_path, "delete", "--kind", "query", "--dry-run", "--all")
    out = capsys.readouterr().out
    assert "query-a: would-delete" in out
    assert (queue_dirs(tmp_path)["pending"] / "query-a.json").exists()
    run_queue(tmp_path, "delete", "--kind", "query", "--all")
    out = capsys.readouterr().out
    assert "matched 2 job(s)" in out
    assert not (queue_dirs(tmp_path)["pending"] / "query-a.json").exists()
    assert not (queue_dirs(tmp_path)["done"] / "query-b.json").exists()
    assert (queue_dirs(tmp_path)["pending"] / "score-a.json").exists()


def test_blocked_listing_and_missing_dep(tmp_path, capsys):
    """Blocked jobs show their first unsatisfiable dep and its state."""
    write_job(tmp_path, "cancelled", job_dict("arm-a"))
    write_job(tmp_path, "pending", job_dict("query-a", depends_on=["arm-a"]))
    write_job(tmp_path, "pending", job_dict("query-b", depends_on=["ghost"]))
    assert blocked_jobs(tmp_path)[0][1:] == ("arm-a", "cancelled")
    run_queue(tmp_path, "list", "--blocked")
    out = capsys.readouterr().out
    assert "query-a" in out and "BLOCKED(arm-a:cancelled)" in out
    assert "BLOCKED(ghost:missing)" in out
    run_queue(tmp_path, "list", "query-a")
    out = capsys.readouterr().out
    assert "BLOCKED(arm-a:cancelled)" in out


def test_enqueue_dedupe_statuses(tmp_path):
    """Enqueue skips live ids, creates fresh ids, and replaces cancelled jobs."""
    assert enqueue(tmp_path, job_dict("query-a")) == "created"
    assert enqueue(tmp_path, job_dict("query-a")) == "skipped"
    write_job(tmp_path, "done", job_dict("query-b"))
    assert enqueue(tmp_path, job_dict("query-b")) == "skipped"
    write_job(tmp_path, "cancelled", job_dict("query-c"))
    assert enqueue(tmp_path, job_dict("query-c")) == "replaced-cancelled"
    assert read_job(tmp_path, "pending", "query-c")["id"] == "query-c"
    assert not (queue_dirs(tmp_path)["cancelled"] / "query-c.json").exists()


def test_cmd_enqueue_prints_dedupe_counts(tmp_path, capsys, monkeypatch):
    """cmd_enqueue prints created, skipped, and replaced-cancelled counts."""
    jobs = [job_dict("query-a"), job_dict("query-b"), job_dict("query-c")]
    monkeypatch.setattr(enqueue_module, "pipeline_jobs", lambda args, corpora: jobs)
    write_job(tmp_path, "pending", job_dict("query-a"))
    write_job(tmp_path, "cancelled", job_dict("query-b"))
    args = SimpleNamespace(enqueue_kind="pipeline", only="Corpus-1", work=tmp_path)
    enqueue_module.cmd_enqueue(args)
    out = capsys.readouterr().out
    assert "enqueued 1 new jobs (1 already present, 1 replaced-cancelled)" in out


def test_legacy_cancel_and_retry_aliases(tmp_path, capsys):
    """Bare queue cancel/retry <id> keep working as update actions."""
    write_job(tmp_path, "pending", job_dict("query-a"))
    run_queue(tmp_path, "cancel", "query-a")
    out = capsys.readouterr().out
    assert "query-a: cancelled" in out
    assert read_job(tmp_path, "cancelled", "query-a")["cancelled_at"]
    run_queue(tmp_path, "retry", "query-a")
    out = capsys.readouterr().out
    assert "query-a: retried" in out
    assert read_job(tmp_path, "pending", "query-a")["attempts"] == 0


def test_cancel_arms_surgery_replay(tmp_path, capsys):
    """Replay the redo surgery: cancel the arm, see blocked queries, fix deps."""
    write_job(tmp_path, "done", job_dict("extract_graph-a", kind="extract_graph"))
    write_job(
        tmp_path,
        "pending",
        job_dict("build_communities-a", kind="build_communities", priority=50),
    )
    write_job(
        tmp_path,
        "pending",
        job_dict("query-a-local", depends_on=["build_communities-a"]),
    )
    write_job(
        tmp_path,
        "pending",
        job_dict("score-a-local", kind="score", depends_on=["query-a-local"]),
    )
    run_queue(tmp_path, "update", "--cancel", "build_communities-a")
    out = capsys.readouterr().out
    assert "warning: 1 pending dependent(s) now blocked" in out
    run_queue(tmp_path, "list", "--blocked")
    out = capsys.readouterr().out
    assert "query-a-local" in out
    assert "BLOCKED(build_communities-a:cancelled)" in out
    run_queue(
        tmp_path,
        "update",
        "--drop-dep-prefix",
        "build_communities-a",
        "--contains",
        "query-a-local",
    )
    assert [job["id"] for job in ready_jobs(tmp_path)] == ["query-a-local"]
    run_queue(tmp_path, "list", "query-a-local")
    out = capsys.readouterr().out
    assert "BLOCKED" not in out

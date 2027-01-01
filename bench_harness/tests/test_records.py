"""Tests for records, ledger-as-view, queue recording, and worker --once."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from bench_harness.common import ledger, records
from bench_harness.common import queue as job_queue
from bench_harness.graphrag import support, worker
from bench_harness.graphrag.orchestrate import build_parser, main

SCHEMA_KEYS = {
    "schema_version",
    "ts",
    "host",
    "actor",
    "action",
    "job_id",
    "kind",
    "corpus",
    "arm",
    "profile",
    "mode",
    "variant",
    "path",
    "entry_id",
    "extract_identity",
    "settings_sha256",
    "attempt",
    "exit_code",
    "elapsed_s",
    "manifest_path",
    "manifest_sha256",
    "detail",
    "output_sha256",
    "predecessor_entry_ids",
}


def stage_event(**overrides):
    """Return a successful stage_completed event with overridable fields."""
    event = {
        "ts": "2026-01-01T00:00:00+00:00",
        "host": "host-a",
        "actor": "host-a:1",
        "action": "stage_completed",
        "job_id": "job-1",
        "kind": "extract_graph",
        "corpus": "Novel-X",
        "arm": None,
        "profile": "qwen34b",
        "mode": None,
        "variant": "extract-qwen34b",
        "path": "indexes/Novel-X/extract-qwen34b",
        "entry_id": "entry-1",
        "extract_identity": "extract-qwen34b",
        "settings_sha256": "aaaaaaaa",
        "attempt": 0,
        "exit_code": 0,
        "elapsed_s": 12,
        "manifest_path": "manifests/build-1.json",
        "manifest_sha256": "bbbbbbbb",
        "detail": None,
    }
    event.update(overrides)
    return event


def job_dict(job_id, kind="query", **extra):
    """Build a minimal queue job dict."""
    job = {
        "id": job_id,
        "kind": kind,
        "corpus": "Novel-X",
        "profile": "test",
        "variant": "v1",
        "depends_on": [],
        "priority": 100,
        "attempts": 0,
        "max_attempts": 3,
        "created": "2026-01-01T00:00:00+00:00",
        "params": {},
    }
    job.update(extra)
    return job


def read_ledger_lines(work):
    """Return the parsed lines of work/ledger.jsonl."""
    text = (work / "ledger.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_append_record_idempotent_same_content_one_file(tmp_path):
    """Appending the same event twice yields one file and one digest."""
    first = records.append_record(tmp_path, stage_event())
    second = records.append_record(tmp_path, stage_event())
    assert first == second
    files = list((tmp_path / "records").glob("*.json"))
    assert [path.name for path in files] == [f"{first}.json"]
    stored = records.read_records(tmp_path)
    assert len(stored) == 1
    assert set(stored[0]) == SCHEMA_KEYS
    assert stored[0]["schema_version"] == 1


def test_append_record_parallel_distinct_content_coexists(tmp_path):
    """Concurrent appends of distinct events each land in their own file."""

    def append_one(index):
        """Append one distinct event and return its digest."""
        return records.append_record(
            tmp_path, stage_event(job_id=f"job-{index}", detail={"n": index})
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        digests = list(pool.map(append_one, range(8)))
    assert len(set(digests)) == 8
    assert len(list((tmp_path / "records").glob("*.json"))) == 8
    assert len(records.read_records(tmp_path)) == 8


def test_materialise_rebuilds_after_ledger_deletion(tmp_path):
    """Deleting ledger.jsonl and rematerialising restores the same view."""
    records.append_record(tmp_path, stage_event())
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-02T00:00:00+00:00",
            job_id="job-2",
            entry_id="entry-2",
            kind="build_communities",
            arm="leiden",
        ),
    )
    records.materialise_ledger(tmp_path)
    before = read_ledger_lines(tmp_path)
    (tmp_path / "ledger.jsonl").unlink()
    assert not (tmp_path / "ledger.jsonl").exists()
    entries = records.materialise_ledger(tmp_path)
    assert [entry["entry_id"] for entry in entries] == ["entry-1", "entry-2"]
    assert read_ledger_lines(tmp_path) == before


def test_materialise_dedupe_sort_and_success_index_filter(tmp_path):
    """Only successful index stages appear, deduped by entry and sorted."""
    records.append_record(
        tmp_path,
        stage_event(ts="2026-01-03T00:00:00+00:00", job_id="later", entry_id="entry-2"),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-02T00:00:00+00:00", job_id="earliest-e1", entry_id="entry-1"
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-04T00:00:00+00:00", job_id="dup-e1", entry_id="entry-1"
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-02T00:00:00+00:00",
            job_id="job-5",
            entry_id="entry-5",
            kind="build_communities",
            arm="leiden",
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-01T00:00:00+00:00",
            job_id="failed",
            entry_id="entry-3",
            exit_code=1,
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-01T00:00:00+00:00",
            job_id="query",
            entry_id="entry-4",
            kind="query",
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(ts="2026-01-01T00:00:00+00:00", job_id="no-entry", entry_id=None),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-01T00:00:00+00:00",
            job_id="other-action",
            entry_id="entry-9",
            action="job_finished",
        ),
    )
    entries = records.materialise_ledger(tmp_path)
    assert [entry["entry_id"] for entry in entries] == ["entry-1", "entry-5", "entry-2"]
    assert entries[0]["job_id"] == "earliest-e1"
    assert [entry["entry_id"] for entry in read_ledger_lines(tmp_path)] == [
        "entry-1",
        "entry-5",
        "entry-2",
    ]


def test_lookup_entry_and_entry_for_over_records(tmp_path):
    """Resolver lookups scan records directly and honour every stamp."""
    records.append_record(tmp_path, stage_event())
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-02T00:00:00+00:00",
            job_id="job-2",
            entry_id="entry-2",
            kind="build_communities",
            arm="leiden",
            settings_sha256="cccccccc",
        ),
    )
    assert ledger.lookup_entry(tmp_path, "entry-2")["job_id"] == "job-2"
    assert ledger.lookup_entry(tmp_path, "missing") is None
    found = ledger.entry_for(
        tmp_path,
        corpus="Novel-X",
        kind="build_communities",
        arm="leiden",
        settings_sha256="cccccccc",
        extract_identity="extract-qwen34b",
        profile="qwen34b",
    )
    assert found["entry_id"] == "entry-2"
    assert (
        ledger.entry_for(
            tmp_path, corpus="Novel-X", kind="extract_graph", profile="other"
        )
        is None
    )


def test_merge_accepts_records_dir_and_ledger_file(tmp_path):
    """Merge ingests a records dir by union and a ledger file as records."""
    other_work = tmp_path / "other-work"
    records.append_record(
        other_work, stage_event(entry_id="entry-other", job_id="job-other")
    )
    merged = ledger.merge_entries(tmp_path, other_work / "records")
    assert [entry["entry_id"] for entry in merged] == ["entry-other"]
    other_ledger = tmp_path / "foreign.jsonl"
    row = stage_event(entry_id="entry-ledger", job_id="job-ledger")
    row.pop("action")
    other_ledger.write_text(json.dumps(row) + "\n")
    merged = ledger.merge_entries(tmp_path, other_ledger)
    assert {entry["entry_id"] for entry in merged} == {"entry-other", "entry-ledger"}
    assert ledger.lookup_entry(tmp_path, "entry-ledger")["job_id"] == "job-ledger"


def test_claim_append_failure_rolls_back_to_pending(tmp_path, monkeypatch):
    """A failed claim record aborts the claim and restores the pending file."""
    job_queue.enqueue(tmp_path, job_dict("job-1"))

    def boom(work, event):
        """Raise like a failed record append."""
        raise RuntimeError("append boom")

    monkeypatch.setattr(records, "append_record", boom)
    with pytest.raises(RuntimeError, match="append boom"):
        job_queue.claim(tmp_path, job_dict("job-1"), actor="host-a:1")
    dirs = job_queue.queue_dirs(tmp_path)
    assert (dirs["pending"] / "job-1.json").exists()
    assert not (dirs["running"] / "job-1.json").exists()
    pending = json.loads((dirs["pending"] / "job-1.json").read_text())
    assert "started_at" not in pending
    assert "actor" not in pending
    assert [r["action"] for r in records.records_for_job(tmp_path, "job-1")] == [
        "job_enqueued"
    ]


def test_claim_stamps_actor_and_resolved_params(tmp_path):
    """Claim writes actor and resolved params into the running job file."""
    job_queue.enqueue(tmp_path, job_dict("job-1"))
    claimed = job_queue.claim(
        tmp_path, "job-1", actor="host-a:9", resolved_params={"entry_id": "entry-1"}
    )
    assert claimed["actor"] == "host-a:9"
    assert claimed["params"]["entry_id"] == "entry-1"
    claim_records = [
        r
        for r in records.records_for_job(tmp_path, "job-1")
        if r["action"] == "job_claimed"
    ]
    assert claim_records[0]["actor"] == "host-a:9"
    assert claim_records[0]["entry_id"] == "entry-1"


def test_recover_scoped_by_actor(tmp_path, capsys):
    """Recover requeues own and unrecorded running jobs, leaving others."""
    job_queue.enqueue(tmp_path, job_dict("job-a"))
    job_queue.enqueue(tmp_path, job_dict("job-b"))
    job_queue.claim(tmp_path, "job-a", actor="host-other:1")
    job_queue.claim(tmp_path, "job-b", actor="host-me:1")
    running_c = job_queue.queue_dirs(tmp_path)["running"] / "job-c.json"
    running_c.write_text(json.dumps(job_dict("job-c"), indent=2, sort_keys=True))
    recovered = job_queue.recover(tmp_path, actor="host-me:1")
    assert set(recovered) == {"job-b", "job-c"}
    dirs = job_queue.queue_dirs(tmp_path)
    assert (dirs["running"] / "job-a.json").exists()
    assert (dirs["pending"] / "job-b.json").exists()
    assert (dirs["pending"] / "job-c.json").exists()
    assert "job-a" in capsys.readouterr().err
    recovered_records = [
        r
        for r in records.records_for_job(tmp_path, "job-b")
        if r["action"] == "job_recovered"
    ]
    assert len(recovered_records) == 1
    assert recovered_records[0]["detail"]["previous_actor"] == "host-me:1"


def test_actor_identity_stable_across_restarts(tmp_path, monkeypatch):
    """Worker actor is host:worker sans Slurm, host:jobid with it, and recovers own jobs."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    host = records.socket.gethostname()
    first = worker.actor_identity()
    second = worker.actor_identity()
    assert first == second == f"{host}:worker"
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    assert worker.actor_identity() == f"{host}:4242"
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    job_queue.enqueue(tmp_path, job_dict("job-a"))
    job_queue.enqueue(tmp_path, job_dict("job-b"))
    job_queue.claim(tmp_path, "job-a", actor=f"{host}:worker")
    job_queue.claim(tmp_path, "job-b", actor="other-host:worker")
    recovered = job_queue.recover(tmp_path, actor=worker.actor_identity())
    assert recovered == ["job-a"]
    dirs = job_queue.queue_dirs(tmp_path)
    assert (dirs["pending"] / "job-a.json").exists()
    assert (dirs["running"] / "job-b.json").exists()


def test_setters_emit_job_updated_detail(tmp_path):
    """Priority, param, and drop-dep setters each emit a detailed update."""
    job_queue.enqueue(tmp_path, job_dict("job-1", depends_on=["dep-x"]))
    assert job_queue.set_priority(tmp_path, "job-1", 7) is True
    assert job_queue.set_param(tmp_path, "job-1", "timeout", 600) is True
    assert job_queue.drop_dep_prefix(tmp_path, "job-1", "dep-") is True
    updates = [
        r
        for r in records.records_for_job(tmp_path, "job-1")
        if r["action"] == "job_updated"
    ]
    assert [r["detail"] for r in updates] == [
        {"priority": 7, "params": {}},
        {"param": "timeout", "value": 600, "params": {"timeout": 600}},
        {
            "drop_dep_prefix": "dep-",
            "dropped": ["dep-x"],
            "params": {"timeout": 600},
        },
    ]


def test_fail_requeue_emits_one_finished_with_exit_and_attempt(tmp_path):
    """A requeueing fail emits exactly one job_finished for that attempt."""
    job_queue.enqueue(tmp_path, job_dict("job-1"))
    claimed = job_queue.claim(tmp_path, "job-1", actor="host-a:1")
    failed = job_queue.fail(tmp_path, claimed, {"exit": 7, "elapsed_s": 3})
    assert failed["attempts"] == 1
    assert (job_queue.queue_dirs(tmp_path)["pending"] / "job-1.json").exists()
    finished = [
        r
        for r in records.records_for_job(tmp_path, "job-1")
        if r["action"] == "job_finished"
    ]
    assert len(finished) == 1
    assert finished[0]["exit_code"] == 7
    assert finished[0]["elapsed_s"] == 3
    assert finished[0]["attempt"] == 1


def test_fail_terminal_emits_exactly_one_finished(tmp_path):
    """Terminal fail routes through finish with a single job_finished record."""
    job_queue.enqueue(tmp_path, job_dict("job-1", max_attempts=1))
    claimed = job_queue.claim(tmp_path, "job-1", actor="host-a:1")
    job_queue.fail(tmp_path, claimed, {"exit": 2})
    assert (job_queue.queue_dirs(tmp_path)["failed"] / "job-1.json").exists()
    finished = [
        r
        for r in records.records_for_job(tmp_path, "job-1")
        if r["action"] == "job_finished"
    ]
    assert len(finished) == 1
    assert finished[0]["exit_code"] == 2


def test_cancel_retry_purge_records(tmp_path):
    """Cancel and retry record after mutation; purge tombstones before unlink."""
    job_queue.enqueue(tmp_path, job_dict("job-1"))
    assert job_queue.cancel(tmp_path, "job-1") is True
    assert job_queue.retry(tmp_path, "job-1") is True
    assert job_queue.purge(tmp_path, "job-1") is True
    assert not (job_queue.queue_dirs(tmp_path)["pending"] / "job-1.json").exists()
    actions = [r["action"] for r in records.records_for_job(tmp_path, "job-1")]
    assert actions == ["job_enqueued", "job_cancelled", "job_retried", "job_purged"]


def worker_args(work, **overrides):
    """Return worker args rooted at work with --once semantics."""
    args = SimpleNamespace(
        work=work,
        poll_seconds=0,
        once=True,
        time_budget_s=None,
        actor="host-me:1",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_worker_once_processed_returns_zero(tmp_path, monkeypatch):
    """--once exits 0 after processing one ready job."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    job_queue.enqueue(
        tmp_path,
        job_dict(
            "job-1",
            params={
                "index_entry_id": "entry-index-1",
                "input_entry_id": "entry-index-1",
            },
        ),
    )
    calls = []

    def fake_execute(args, job):
        """Record the claimed job and succeed."""
        calls.append(job["id"])
        return 0

    monkeypatch.setattr(worker, "execute_job", fake_execute)
    assert worker.cmd_worker(worker_args(tmp_path)) == 0
    assert calls == ["job-1"]
    assert (job_queue.queue_dirs(tmp_path)["done"] / "job-1.json").exists()
    claimed = [
        r
        for r in records.records_for_job(tmp_path, "job-1")
        if r["action"] == "job_claimed"
    ]
    assert claimed[0]["actor"] == "host-me:1"


def test_worker_once_failed_returns_one(tmp_path, monkeypatch):
    """--once exits 1 when the processed job fails."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    job_queue.enqueue(
        tmp_path,
        job_dict(
            "job-1",
            params={
                "index_entry_id": "entry-index-1",
                "input_entry_id": "entry-index-1",
            },
        ),
    )
    monkeypatch.setattr(worker, "execute_job", lambda args, job: 7)
    assert worker.cmd_worker(worker_args(tmp_path)) == 1
    job = json.loads(
        (job_queue.queue_dirs(tmp_path)["pending"] / "job-1.json").read_text()
    )
    assert job["attempts"] == 1


def test_worker_once_no_ready_returns_three(tmp_path, monkeypatch):
    """--once exits 3 without executing anything when nothing is ready."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")

    def fail_execute(args, job):
        """Fail the test if execution happens."""
        raise AssertionError("execute_job must not run")

    monkeypatch.setattr(worker, "execute_job", fail_execute)
    assert worker.cmd_worker(worker_args(tmp_path)) == 3


def test_worker_time_budget_guard_blocks_claim(tmp_path, monkeypatch):
    """A budget below the kind timeout exits 3 before claiming."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    job_queue.enqueue(tmp_path, job_dict("job-1", kind="query"))

    def fail_execute(args, job):
        """Fail the test if execution happens."""
        raise AssertionError("execute_job must not run")

    monkeypatch.setattr(worker, "execute_job", fail_execute)
    args = worker_args(tmp_path, time_budget_s=100)
    assert worker.cmd_worker(args) == 3
    assert (job_queue.queue_dirs(tmp_path)["pending"] / "job-1.json").exists()
    actions = [r["action"] for r in records.records_for_job(tmp_path, "job-1")]
    assert actions == ["job_enqueued"]


def test_worker_time_budget_equal_to_timeout_claims(tmp_path, monkeypatch):
    """A budget equal to the kind timeout still claims the job."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    job_queue.enqueue(
        tmp_path,
        job_dict(
            "job-1",
            kind="query",
            params={
                "index_entry_id": "entry-index-1",
                "input_entry_id": "entry-index-1",
            },
        ),
    )
    monkeypatch.setattr(worker, "execute_job", lambda args, job: 0)
    args = worker_args(tmp_path, time_budget_s=259200)
    assert worker.cmd_worker(args) == 0
    assert (job_queue.queue_dirs(tmp_path)["done"] / "job-1.json").exists()


def test_worker_parser_once_and_budget(tmp_path):
    """The orchestrate parser accepts worker --once and --time-budget-s."""
    args = build_parser().parse_args(
        [
            "--work",
            str(tmp_path),
            "--profile",
            "dummy.yaml",
            "worker",
            "--once",
            "--time-budget-s",
            "3600",
        ]
    )
    assert args.command == "worker"
    assert args.once is True
    assert args.time_budget_s == 3600


def test_orchestrate_main_once_no_ready_exits_three(tmp_path, monkeypatch):
    """orchestrate main converts a worker return code into SystemExit."""
    monkeypatch.setenv("BENCH_NO_GIT", "1")
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--work",
                str(tmp_path),
                "--profile",
                "dummy.yaml",
                "worker",
                "--once",
            ]
        )
    assert excinfo.value.code == 3


def test_support_write_json_atomic_on_error(tmp_path, monkeypatch):
    """A failed write_json leaves the previous file and no temporaries."""
    path = tmp_path / "out.json"
    support.write_json(path, {"good": 1})
    before = path.read_text()

    def boom(payload, **kwargs):
        """Raise like a serialisation failure."""
        raise RuntimeError("dumps boom")

    monkeypatch.setattr(support.json, "dumps", boom)
    with pytest.raises(RuntimeError, match="dumps boom"):
        support.write_json(path, {"bad": 2})
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_commit_work_warn_only_without_git_repo(tmp_path):
    """commit_work returns False instead of raising outside a git repo."""
    records.append_record(tmp_path, stage_event())
    assert records.commit_work(tmp_path, "test commit") is False


def test_latest_completion_by_job_id_picks_latest(tmp_path):
    """The latest completion for a job id wins over earlier ones."""
    records.append_record(
        tmp_path, stage_event(ts="2026-01-01T00:00:00+00:00", entry_id="entry-1")
    )
    records.append_record(
        tmp_path, stage_event(ts="2026-01-02T00:00:00+00:00", entry_id="entry-2")
    )
    found = records.latest_completion(tmp_path, job_id="job-1")
    assert found is not None
    assert found["entry_id"] == "entry-2"
    assert records.latest_completion(tmp_path, job_id="job-absent") is None


def test_latest_completion_by_kind_corpus_arm_variant(tmp_path):
    """Stamps filter completions by kind, corpus, arm, and variant."""
    records.append_record(
        tmp_path,
        stage_event(ts="2026-01-01T00:00:00+00:00", entry_id="entry-other"),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-02T00:00:00+00:00",
            kind="build_communities",
            arm="leiden",
            variant="leiden-x",
            entry_id="entry-1",
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-03T00:00:00+00:00",
            kind="build_communities",
            arm="leiden",
            variant="leiden-x",
            entry_id="entry-2",
        ),
    )
    records.append_record(
        tmp_path,
        stage_event(ts="2026-01-04T00:00:00+00:00", entry_id="entry-later"),
    )
    found = records.latest_completion(
        tmp_path,
        kind="build_communities",
        corpus="Novel-X",
        arm="leiden",
        variant="leiden-x",
    )
    assert found is not None
    assert found["entry_id"] == "entry-2"


def test_latest_completion_ignores_nonzero_and_entryless(tmp_path):
    """Non-zero finishes and entry-less records never count as completions."""
    records.append_record(
        tmp_path, stage_event(ts="2026-01-01T00:00:00+00:00", entry_id="entry-1")
    )
    records.append_record(
        tmp_path,
        stage_event(ts="2026-01-02T00:00:00+00:00", entry_id="entry-2", exit_code=1),
    )
    records.append_record(
        tmp_path, stage_event(ts="2026-01-03T00:00:00+00:00", entry_id=None)
    )
    records.append_record(
        tmp_path,
        stage_event(
            ts="2026-01-04T00:00:00+00:00",
            action="job_finished",
            entry_id="entry-3",
            exit_code=1,
        ),
    )
    found = records.latest_completion(tmp_path, job_id="job-1")
    assert found is not None
    assert found["entry_id"] == "entry-1"

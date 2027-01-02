"""Tests for queue.clone_job and the queue clone CLI verb."""

import json

from bench_harness.common.queue import clone_job, list_jobs, queue_dirs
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


def score_job(job_id="score-Novel-1-leiden-local-oldlabel-v1", **extra):
    """Build a score job dict with judge params."""
    job = {
        "id": job_id,
        "kind": "score",
        "corpus": "Novel-1",
        "profile": "oldprof",
        "variant": "v1",
        "depends_on": ["query-Novel-1-leiden-local-v1"],
        "priority": 30,
        "attempts": 2,
        "max_attempts": 3,
        "created": "2026-01-01T00:00:00+00:00",
        "started_at": "2026-01-01T01:00:00+00:00",
        "finished_at": "2026-01-01T02:00:00+00:00",
        "last_error": {"exit": 1},
        "result": {"done": True},
        "params": {
            "arm": "leiden",
            "mode": "local",
            "judge_label": "oldlabel",
            "judge_model": "old-model",
            "judge_mode": "API",
            "base_url": "http://old:8000/v1",
            "timeout": 300,
        },
    }
    job.update(extra)
    return job


def run_queue(work, *argv):
    """Run the queue CLI through the real parser."""
    args = build_parser().parse_args(
        ["--work", str(work), "--profile", "dummy.yaml", "queue", *argv]
    )
    cmd_queue(args)


def test_clone_judge_override_applies_params_id_profile_priority(tmp_path):
    """Judge kwargs land in params; profile and priority land at top level."""
    source = score_job()
    outcome = clone_job(
        tmp_path,
        source,
        overrides={"id": "score-clone-1"},
        judge_label="newjudge",
        judge_model="new-model",
        judge_mode="BATCH",
        base_url="http://new:9000/v1",
        priority=99,
        profile="newprof",
    )
    assert outcome == "created"
    cloned = read_job(tmp_path, "pending", "score-clone-1")
    assert cloned["id"] == "score-clone-1"
    assert cloned["profile"] == "newprof"
    assert cloned["priority"] == 99
    assert cloned["params"]["judge_label"] == "newjudge"
    assert cloned["params"]["judge_model"] == "new-model"
    assert cloned["params"]["judge_mode"] == "BATCH"
    assert cloned["params"]["base_url"] == "http://new:9000/v1"
    assert cloned["params"]["timeout"] == 300
    assert source["id"] == "score-Novel-1-leiden-local-oldlabel-v1"
    assert source["params"]["judge_label"] == "oldlabel"
    assert source["profile"] == "oldprof"


def test_clone_overrides_merge_params_and_kwargs_win(tmp_path):
    """Overrides merge params sub-keys, then explicit kwargs win over them."""
    outcome = clone_job(
        tmp_path,
        score_job(),
        overrides={
            "id": "score-clone-2",
            "params": {"judge_label": "from-overrides", "judge_model": "merged-model"},
        },
        judge_label="from-kwarg",
    )
    assert outcome == "created"
    cloned = read_job(tmp_path, "pending", "score-clone-2")
    assert cloned["params"]["judge_label"] == "from-kwarg"
    assert cloned["params"]["judge_model"] == "merged-model"


def test_clone_explicit_corpus_override(tmp_path):
    """The corpus, arm, and mode kwargs override the copied fields."""
    outcome = clone_job(
        tmp_path,
        score_job(),
        overrides={"id": "score-clone-3"},
        corpus="Novel-2",
        arm="vdstar",
        mode="global",
    )
    assert outcome == "created"
    cloned = read_job(tmp_path, "pending", "score-clone-3")
    assert cloned["corpus"] == "Novel-2"
    assert cloned["params"]["arm"] == "vdstar"
    assert cloned["params"]["mode"] == "global"


def test_clone_clears_depends_on_and_resets_run_state(tmp_path):
    """Clones drop dependencies and reset attempts and run-state fields."""
    outcome = clone_job(tmp_path, score_job(), overrides={"id": "score-clone-4"})
    assert outcome == "created"
    cloned = read_job(tmp_path, "pending", "score-clone-4")
    assert cloned["depends_on"] == []
    assert cloned["attempts"] == 0
    assert cloned["started_at"] is None
    assert cloned["finished_at"] is None
    assert cloned["last_error"] is None
    assert cloned["result"] is None
    assert cloned["created"] != "2026-01-01T00:00:00+00:00"


def test_clone_live_duplicate_skipped(tmp_path):
    """Cloning onto a live id is skipped and leaves the pending job untouched."""
    source = score_job()
    assert clone_job(tmp_path, source, overrides={"id": "score-clone-5"}) == "created"
    before = (queue_dirs(tmp_path)["pending"] / "score-clone-5.json").read_text()
    assert clone_job(tmp_path, source, overrides={"id": "score-clone-5"}) == "skipped"
    after = (queue_dirs(tmp_path)["pending"] / "score-clone-5.json").read_text()
    assert after == before


def test_cli_clone_score_rebuilds_id_and_dry_run_writes_nothing(tmp_path, capsys):
    """Score clones rebuild the id from corpus, arm, mode, judge label, and variant."""
    write_job(tmp_path, "done", score_job())
    run_queue(
        tmp_path,
        "clone",
        "score-Novel-1-leiden-local-oldlabel-v1",
        "--judge-label",
        "newlabel",
        "--dry-run",
    )
    out = capsys.readouterr().out
    assert "score-Novel-1-leiden-local-newlabel-v1: would-clone" in out
    assert "params.judge_label=newlabel" in out
    assert list_jobs(tmp_path)["pending"] == []


def test_cli_clone_score_real_run_and_corpus_override(tmp_path, capsys):
    """A real score clone is enqueued under the rebuilt id with the corpus override."""
    write_job(tmp_path, "done", score_job())
    run_queue(
        tmp_path,
        "clone",
        "score-Novel-1-leiden-local-oldlabel-v1",
        "--corpus",
        "Novel-9",
        "--judge-label",
        "newlabel",
        "--priority",
        "77",
    )
    out = capsys.readouterr().out
    assert "score-Novel-9-leiden-local-newlabel-v1: created" in out
    cloned = read_job(tmp_path, "pending", "score-Novel-9-leiden-local-newlabel-v1")
    assert cloned["corpus"] == "Novel-9"
    assert cloned["priority"] == 77
    assert cloned["depends_on"] == []
    assert cloned["attempts"] == 0


def test_cli_clone_other_kind_appends_clone_suffix(tmp_path, capsys):
    """Non-score clones get a -clone suffix on the source id."""
    job = score_job(
        "query-Novel-1-local-v1",
        kind="query",
        depends_on=["build-a"],
        params={"arm": "leiden", "mode": "local"},
    )
    write_job(tmp_path, "done", job)
    run_queue(tmp_path, "clone", "query-Novel-1-local-v1")
    out = capsys.readouterr().out
    assert "query-Novel-1-local-v1-clone: created" in out
    cloned = read_job(tmp_path, "pending", "query-Novel-1-local-v1-clone")
    assert cloned["depends_on"] == []
    assert cloned["attempts"] == 0

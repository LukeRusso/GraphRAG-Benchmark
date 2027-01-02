"""Queue CLI: list, update, and delete jobs selected from the shared queue."""


def selector_kwargs(args, states):
    """Collect the shared selector filters from parsed arguments."""
    return {
        "states": states,
        "kind": getattr(args, "kind", None),
        "contains": getattr(args, "contains", None),
        "job_id": getattr(args, "job_id", None),
    }


def resolve_states(args, verb, retry):
    """Resolve the state scope for a queue invocation."""
    from bench_harness.common import queue as job_queue

    if getattr(args, "job_id", None):
        return job_queue.STATES
    if getattr(args, "state", None):
        return (args.state,)
    if getattr(args, "all", False) or verb == "list":
        return job_queue.STATES
    if verb == "delete":
        return ("cancelled", "failed", "done")
    if retry:
        return ("done", "failed", "cancelled", "running")
    return ("pending", "running")


def has_selector(args):
    """Report whether any selector (or --all) was given."""
    return bool(
        getattr(args, "job_id", None)
        or getattr(args, "kind", None)
        or getattr(args, "contains", None)
        or getattr(args, "state", None)
        or getattr(args, "all", False)
    )


def require_selector(args, verb):
    """Reject a mutating operation that has no selector."""
    if not has_selector(args):
        raise SystemExit(
            f"queue {verb} requires a selector (JOB_ID, --kind, "
            "--contains, --state) or --all"
        )


def parse_param_assignment(text):
    """Parse one KEY=VALUE --param argument into a setter plan entry."""
    import json

    if "=" not in text:
        raise SystemExit(f"--param expects KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    try:
        value = json.loads(raw)
    except ValueError:
        value = raw
    if key == "priority":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SystemExit(f"--param priority expects an integer, got {raw!r}")
        return ("priority", value)
    if key.startswith("params.") and key != "params.":
        return ("param", key[len("params.") :], value)
    raise SystemExit(f"--param key must be 'priority' or 'params.<name>', got {key!r}")


def parse_param_plan(args):
    """Parse every --param argument into a setter plan."""
    return [parse_param_assignment(text) for text in getattr(args, "param", None) or []]


def has_setters(args, param_plan):
    """Report whether any update setter was given."""
    return bool(
        getattr(args, "priority", None) is not None
        or param_plan
        or getattr(args, "drop_dep_prefix", None)
    )


def validate_update(args, retry, cancel, param_plan):
    """Reject update invocations with no action or with setters mixed into an action."""
    if (retry or cancel) and has_setters(args, param_plan):
        raise SystemExit(
            "queue update: --retry/--cancel cannot be combined with "
            "--priority, --param, or --drop-dep-prefix"
        )
    if not (retry or cancel or has_setters(args, param_plan)):
        raise SystemExit(
            "queue update requires --retry, --cancel, or a setter "
            "(--priority, --param, --drop-dep-prefix)"
        )


def blocked_by_id(work):
    """Map blocked pending job ids to their first unsatisfiable dependency."""
    from bench_harness.common import queue as job_queue

    return {
        job["id"]: (dep, dep_state)
        for job, dep, dep_state in job_queue.blocked_jobs(work)
    }


def print_job_line(state, job, blocked):
    """Print one job in the established list format, with a BLOCKED suffix when blocked."""
    deps = ",".join(job.get("depends_on", [])) or "-"
    line = (
        f"  {job['id']} pri={job.get('priority')} deps={deps} "
        f"attempts={job.get('attempts', 0)}"
    )
    if state == "pending" and job["id"] in blocked:
        dep, dep_state = blocked[job["id"]]
        line += f" BLOCKED({dep}:{dep_state})"
    print(line)


def run_list(args, matched):
    """Print matched jobs grouped by state, or ids only when --ids is given."""
    blocked = blocked_by_id(args.work)
    if getattr(args, "blocked", False):
        matched = [(state, job) for state, job in matched if job["id"] in blocked]
    if getattr(args, "ids", False):
        for _, job in matched:
            print(job["id"])
        return
    grouped = {}
    for state, job in matched:
        grouped.setdefault(state, []).append(job)
    for state in ("running", "pending", "done", "failed"):
        jobs = grouped.get(state, [])
        print(f"[{state}] {len(jobs)}")
        for job in jobs:
            print_job_line(state, job, blocked)
    if grouped.get("cancelled"):
        print(f"[cancelled] {len(grouped['cancelled'])}")
        for job in grouped["cancelled"]:
            print_job_line("cancelled", job, blocked)


def run_delete(args, matched):
    """Delete matched jobs, or only report them under --dry-run."""
    from bench_harness.common import queue as job_queue

    print(f"matched {len(matched)} job(s)")
    for _, job in matched:
        if getattr(args, "dry_run", False):
            print(f"{job['id']}: would-delete")
        elif job_queue.purge(args.work, job["id"]):
            print(f"{job['id']}: deleted")
        else:
            print(f"{job['id']}: skipped(missing)")


def warn_if_was_running(state, job_id):
    """Warn that moving a running job's file does not stop its subprocess."""
    if state == "running":
        print(f"warning: {job_id} was running; subprocess unaffected, stop the worker")


def cancel_one(args, state, job):
    """Cancel one matched job, print its outcome, and report whether it cancelled."""
    from bench_harness.common import queue as job_queue

    if getattr(args, "dry_run", False):
        print(f"{job['id']}: would-cancel")
        return False
    if job_queue.cancel(args.work, job["id"]):
        print(f"{job['id']}: cancelled")
        warn_if_was_running(state, job["id"])
        return True
    print(f"{job['id']}: skipped({state})")
    return False


def retry_one(args, state, job):
    """Retry one matched job and print its outcome."""
    from bench_harness.common import queue as job_queue

    if getattr(args, "dry_run", False):
        print(f"{job['id']}: would-retry")
        return
    kept = job_queue.retry(
        args.work, job["id"], keep_attempts=getattr(args, "keep_attempts", False)
    )
    if kept:
        print(f"{job['id']}: retried")
        warn_if_was_running(state, job["id"])
    else:
        print(f"{job['id']}: skipped({state})")


def apply_setters(args, job_id, param_plan):
    """Apply every setter to one job; True when at least one setter took effect."""
    from bench_harness.common import queue as job_queue

    applied = False
    if getattr(args, "priority", None) is not None:
        applied = job_queue.set_priority(args.work, job_id, args.priority) or applied
    for entry in param_plan:
        if entry[0] == "priority":
            applied = job_queue.set_priority(args.work, job_id, entry[1]) or applied
        else:
            applied = (
                job_queue.set_param(args.work, job_id, entry[1], entry[2]) or applied
            )
    for prefix in getattr(args, "drop_dep_prefix", None) or []:
        applied = job_queue.drop_dep_prefix(args.work, job_id, prefix) or applied
    return applied


def update_one(args, state, job, param_plan):
    """Print the planned or applied outcome for one setter-targeted job."""
    if getattr(args, "dry_run", False):
        print(f"{job['id']}: would-update")
    elif apply_setters(args, job["id"], param_plan):
        print(f"{job['id']}: updated")
    else:
        print(f"{job['id']}: skipped(no-effect)")


def run_update(args, matched, retry, cancel, param_plan):
    """Apply the --retry/--cancel action or the setters to every matched job."""
    print(f"matched {len(matched)} job(s)")
    if retry:
        for state, job in matched:
            retry_one(args, state, job)
        return
    if cancel:
        from bench_harness.common import queue as job_queue

        cancelled_ids = [
            job["id"] for state, job in matched if cancel_one(args, state, job)
        ]
        if cancelled_ids and not getattr(args, "dry_run", False):
            blocked_count = job_queue.count_dependents_blocked_by(
                args.work, cancelled_ids
            )
            if blocked_count:
                print(f"warning: {blocked_count} pending dependent(s) now blocked")
        return
    for state, job in matched:
        update_one(args, state, job, param_plan)


def clone_target_id(source, args):
    """Return the job id a clone of source will be enqueued under."""
    if source.get("kind") != "score":
        return f"{source['id']}-clone"
    params = source.get("params") if isinstance(source.get("params"), dict) else {}
    corpus = (
        getattr(args, "corpus", None) or source.get("corpus") or params.get("corpus")
    )
    arm = params.get("arm") or source.get("arm")
    mode = params.get("mode") or source.get("mode")
    judge_label = (
        getattr(args, "judge_label", None)
        or params.get("judge_label")
        or source.get("judge_label")
    )
    return f"score-{corpus}-{arm}-{mode}-{judge_label}-{source.get('variant')}"


def clone_overridden_fields(args):
    """Return display strings for every clone override given on the command line."""
    fields = []
    for attr, label in (
        ("judge_label", "params.judge_label"),
        ("judge_model", "params.judge_model"),
        ("judge_mode", "params.judge_mode"),
        ("base_url", "params.base_url"),
        ("priority", "priority"),
        ("clone_profile", "profile"),
        ("corpus", "corpus"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            fields.append(f"{label}={value}")
    return fields


def run_clone(args):
    """Clone one job by id, or only report the would-be clone under --dry-run."""
    from bench_harness.common import queue as job_queue

    source_id = getattr(args, "job_id", None)
    if not source_id:
        raise SystemExit("queue clone requires a JOB_ID")
    state, path = job_queue.find_job(args.work, source_id)
    if state is None:
        raise SystemExit(f"queue clone: job not found: {source_id}")
    source = job_queue.load_job(path)
    new_id = clone_target_id(source, args)
    if getattr(args, "dry_run", False):
        print(f"{new_id}: would-clone from {source_id}")
        overridden = clone_overridden_fields(args)
        if overridden:
            print(f"  overrides: {', '.join(overridden)}")
        return
    outcome = job_queue.clone_job(
        args.work,
        source,
        overrides={"id": new_id},
        judge_label=getattr(args, "judge_label", None),
        judge_model=getattr(args, "judge_model", None),
        judge_mode=getattr(args, "judge_mode", None),
        base_url=getattr(args, "base_url", None),
        priority=getattr(args, "priority", None),
        profile=getattr(args, "clone_profile", None),
        corpus=getattr(args, "corpus", None),
    )
    print(f"{new_id}: {outcome}")


def cmd_queue(args):
    """Dispatch queue list/update/delete/clone, with retry/cancel as update aliases."""
    from bench_harness.common import queue as job_queue

    action = getattr(args, "queue_action", None) or "list"
    if action == "clone":
        run_clone(args)
        return
    retry = bool(getattr(args, "retry", False)) or action == "retry"
    cancel = bool(getattr(args, "cancel", False)) or action == "cancel"
    verb = "update" if action in ("update", "retry", "cancel") else action
    if verb in ("update", "delete"):
        require_selector(args, verb)
    param_plan = parse_param_plan(args) if verb == "update" else []
    if verb == "update":
        validate_update(args, retry, cancel, param_plan)
    states = resolve_states(args, verb, retry)
    matched = job_queue.jobs_matching(args.work, **selector_kwargs(args, states))
    if verb == "list":
        run_list(args, matched)
    elif verb == "delete":
        run_delete(args, matched)
    else:
        run_update(args, matched, retry, cancel, param_plan)

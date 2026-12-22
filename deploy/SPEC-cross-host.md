# SPEC: cross-host records, ledger identity, and version-controlled bookkeeping

Status: proposal for review · Bench fork (`bench-harness` branch) · supersedes the
derive-at-resolve-time identity in `variants.py` (canonicalisation v2, commit `6a78a49`).

## Problem

Variant identity is currently *derived at resolution time* through several independent
paths (frozen-file fallback via arm profile, via extract profile, provenance hint,
placeholder degradation, provenance-sha trust). The paths diverge across machines and
contexts, causing silent-skip failures (41 bogus "done" jobs on the research VM,
2026-12-22) and a stream of manual patches (dir renames, settings rewrites, planted
`extract-complete.json`). Bookkeeping (ledger, manifests, job records) is unversioned
loose files; losing or corrupting the work dir loses the experiment's history.

## Tenets (non-negotiable)

1. Works identically on desktop (systemd worker), research VM (cloud flavour, GPU days),
   and Spartan HPC (Slurm batch jobs, no daemons, shared filesystem, no internet on
   compute nodes).
2. Ledger and all small bookkeeping files are version-controlled and constantly saved.
3. Every piece of logic has exactly **one home**. No derived-at-resolve identity.
4. No file over 800 lines; functions short and single-purpose.
5. File names say what they do; structure is clean.
6. Clean responsibility seams: each module owns one concern; cross-module calls go
   through that owner's API only.

## Goals / non-goals

Goals: one-time identity stamping at creation; resolution by ledger lookup only;
crash/kill-safe recording at action time; additive, conflict-free cross-host sync and
job reallocation; full history survives any single host loss.
Non-goals: changing `settings.yaml` format or profiles; a sync daemon; multi-writer
queue semantics beyond atomic claim (existing); tamper-proofing beyond hash chains.

## Architecture

### 1. Identity: stamp at creation, read stamps forever (`variants.py` shrinks to this)

- `variants.py` keeps exactly two jobs: (a) compute creation stamps —
  `settings_hash` (pattern canonicalisation, computed **once at creation/enqueue**)
  and `extract_identity` (extract settings hash, copied as a plain string downstream);
  (b) `localise_settings` (execution-string rewriting, already built).
- Every created artifact's `provenance.json` and every job record carries the stamp:
  `{arm, profile, extract_identity, settings_hash, variant}`.
- **Deleted:** `variant_for` derivation tree, frozen-fallback asymmetry, placeholder
  degradation, `_candidate_sha` recompute, extract-name embedding. Resolution never
  recomputes identity; it looks stamps up.

### 2. Records: append-only event files at choke points (`common/records.py`, new)

Single home for durable bookkeeping. One immutable file per event:
`work/records/<sha256>.json`, written atomically (tmp + rename + fsync dir), never
edited or deleted (purge = tombstone record).

Record schema (fixed fields): `{ts, host, actor, action, job_id, kind, corpus, arm,
profile, variant, settings_hash, extract_identity, entry_id, exit_code, elapsed_s,
manifest_sha256, prev_hash}`. `prev_hash` chains records **per job** (tamper-evident
per-job history; merge-safe because chains are per-job threads).

Choke points (the only writers):
- Queue mutations in `common/queue.py`: enqueue, claim, finish, fail, retry, cancel,
  update, purge, recover.
- Stage completions in `build_stages.py`/`stages.py` manifest sites: `stage_completed`
  with full stamps (feeds the ledger view).

API: `append_record(work, event) -> hash`, `read_records(work, job_id=None)`,
`records_for_job`, `verify_chain(work, job_id)`. No other module touches `records/`.

### 3. Ledger: a materialised view, never a source of truth (`common/ledger.py`, revised)

- `ledger.jsonl` is regenerated from records (`records.materialise_ledger(work)`):
  one line per `stage_completed` event. Resolver reads it; if missing/corrupt, rebuild
  from records (seconds) — the view is disposable, records are not.
- Resolver API (single home): `ledger.lookup_entry(work, entry_id)`,
  `ledger.entry_for(work, corpus, kind, arm, settings_hash, extract_identity)`.
- Jobs carry `entry_id` refs (stamped at enqueue from ledger; arm jobs stamp
  `extract_entry_id` from their dependency's completion record at claim time —
  still a ledger read, never a derivation). Execution resolves entry → work-relative
  path → dir. Missing entry/dir = loud failure at claim.

### 4. Version control: git inside `work/`, commits at the same choke points

- `bench.sh setup` (via `deploy/setup.sh`): `git init` in `work/` +
  `.gitignore` (heavy artifacts ignored: `indexes/`, `results/`, `scores/`, `logs/`,
  caches; tracked: `records/`, `ledger.jsonl`, `manifests/`, `queue/` job JSONs,
  `provenance.json` copies at `indexes/*/provenance.json` via negation rules or a
  `bookkeeping/` mirror — implementer picks the simpler mechanism and documents it).
- Desktop/VM: worker auto-commits after each job; queue CLI commits after each
  mutation batch. Warn-only on failure (records are already durable on disk).
- Spartan: **compute jobs never commit** (git is not concurrency-safe). Login-node
  ritual (RUNBOOK): periodic `git add -A && git commit` from a login shell; compute
  jobs rely on fsync'd record files. History lives in `.git` on shared storage
  throughout — visible from login and compute alike.
- Cross-host sync: rsync the tree (records merge by union — content-addressed
  filenames, conflict-free) and/or `git push/pull` when a remote exists. No merge
  conflicts are possible in `records/`; `ledger.jsonl` conflicts resolve by
  regenerating the view from merged records.

### 5. Host execution models (one queue semantics, three drivers)

- **Desktop / VM:** existing systemd watchdog + tmux worker (unchanged drivers;
  worker gains record hooks via queue choke points automatically).
- **Spartan:** new `deploy/sbatch_worker.sh` — claim-loop wrapper: while walltime
  budget remains (checked against `SLURM_JOB_END_TIME` minus margin), run the worker
  in `--once` mode (new worker flag: process one job, exit). No daemons, no commits,
  no internet needed (env/models pre-staged from login node via `setup.sh`; document
  module/venv staging honestly — what is assumption vs verified is marked in RUNBOOK).
- Job reallocation desktop↔VM↔Spartan: stop source worker → rsync `work/` (or move
  pending job files + records) → `ledger` materialise/merge → start target driver.
  Entry IDs in jobs are host-independent; settings auto-localise on first execute.

### 6. Migration (one-time, derivation quarantined here and deleted after)

- `deploy/backfill_records.py`: from existing manifests + provenance + job JSONs,
  synthesise creation records + stamps for all legacy dirs/jobs on desktop and VM;
  derivation logic lives **only** in this script (and the import scan for orphan dirs,
  same file). After backfill + verification, delete the old derivation code.
- Orphan-dir import afterwards reuses the same script (`--import-dirs`): registers
  dirs lacking records with a computed-once stamp + warning. This is the sole
  remaining derivation site, explicitly quarantined.

## File plan (names, seams, budgets)

| file | owns | budget |
|---|---|---|
| `common/records.py` (new) | record write/read/chain/materialise | ≤400 |
| `common/ledger.py` (revised) | ledger view read/write + resolver lookups | ≤300 |
| `graphrag/variants.py` (shrunk) | creation stamps + localise only | ≤300 |
| `common/queue.py` | queue state transitions + record appends at choke points | ≤500 |
| `graphrag/queue_cli.py` | CLI parse/dispatch/print only (unchanged seam) | ≤300 |
| `graphrag/worker.py` | drives jobs; records via queue calls | ≤200 |
| `graphrag/build_stages.py`, `stages.py` | execute stages; ledger-entry resolution; localise call | ≤600 total growth-free |
| `graphrag/enqueue.py` | pipeline job creation; stamps entry refs from ledger | ≤400 |
| `deploy/sbatch_worker.sh` (new) | Spartan claim loop | ≤80 |
| `deploy/backfill_records.py` (new) | one-time migration + orphan import (quarantined derivation) | ≤400 |
| `deploy/setup.sh` | git-init work repo + gitignore | ≤200 |
| `deploy/RUNBOOK.md` | sync/reallocation/Spartan procedures | prose |

## Failure modes

| failure | behaviour |
|---|---|
| Killed mid-write (any host) | atomic rename: record either fully present (fsync'd) or absent; absent = action didn't happen |
| Slurm walltime kill | claim/start records survive; next worker `recover()`s from records + queue dirs |
| Ledger view corrupt/missing | regenerate from records; jobs unaffected (records are truth) |
| Git commit fails | warn-only; records durable on disk; next commit catches up |
| Dir without record (legacy/import) | backfill/import scan registers it once, loudly |
| Record entry without dir | loud failure at claim (preflight-style check) |
| Forked per-job hash chain after merge | `verify_chain` reports fork; operator resolves by job ownership (single-host-at-a-time rule) |
| Concurrent appends (Spartan) | unique content-hash filenames; no shared-file writes anywhere |

## Tests

- Records: atomic write, chain verify, materialise rebuild after view deletion,
  parallel-append uniqueness (simulated concurrent writers).
- Resolver: entry lookup by id; legacy backfilled dirs resolve (desktop fixtures);
  missing entry fails loudly at claim; no derivation paths remain (grep proof:
  no `variant_for` derivation callers outside backfill).
- Migration: backfill from fixture manifests/provenance produces stamps that resolve
  all fixture dirs; idempotent re-run.
- Sync: two fixture work trees merge (records union + ledger materialise) → all
  entries resolvable; job reallocation fixture (pending job moves, resolves on target).
- Kill-safety: record fsync precedes stage execution (monkeypatched ordering assert).
- Full suite green; ruff clean; `bash -n` on shell files.

## Alternatives considered

- **Simple ledger-primary** (one jsonl, stamp matching): rejected — shared-file appends
  race under Spartan concurrency; no kill-safety for in-flight jobs.
- **Stamp-and-carry only** (v2 canonicalisation kept): rejected — identity still derived
  at enqueue/resolve edges; demonstrated divergence (2026-12-22 incidents).
- **Full settings split** (persist placeholders, overlay at load): rejected — touches
  every engine invocation; identity/execution separation is achieved by stamps +
  localise without format change.
- **Git as the record store** (commit per event into bench repo): rejected — bench repo
  is code, work data doesn't belong there; per-job commits from compute nodes unsafe.

## Acceptance criteria

1. Same artifact resolves identically on desktop, VM, and a Spartan-shaped fixture
   (ledger + records copied to a fresh tree; no derivation code involved).
2. Killing the worker mid-job (desktop + simulated Spartan `--once`) loses nothing:
   recovery from records resumes correctly.
3. `grep` proves derivation exists only in `backfill_records.py` (+ creation stamps).
4. Every file ≤800 lines (target budgets above); no inline `#` comments in new code
   (docstrings only where necessary, non-verbose).
5. RUNBOOK documents sync, reallocation, Spartan staging/submission, and the
   login-node commit ritual, with assumptions marked where unverified on real Spartan.

## Amendments adopted from review (2026-12-22, normative where conflicting with above)

- **B1 Entry lifecycle:** `entry_id = sha256(kind|corpus|arm|profile|settings_hash_full|extract_identity|variant)` (full sha256, no truncation) minted at artifact creation, stamped into `provenance.json`; `stage_completed` records adopt it. Dependent jobs resolve predecessor `entry_id` at claim time from the dependency job's completion record. v2 settings hash formula preserved so stamps match legacy dirs where settings unchanged.
- **B2 Claim-time mechanics:** new queue API `claim(work, job_id, actor, resolved_params=None)` writes resolved predecessor entry ids into the running job file; worker passes `--entry-id`/`--variant-dir` to orchestrate subprocesses; `orchestrate.py` gains those args. Query inherits index entry via its arm dependency's record; score inherits via query's record (transitive `index_entry_id` field on both).
- **B3 Spartan execution:** direct-spawn server fallback in `watchdog.ensure_server_for_profile` when tmux is absent (Popen serve command, registry + atexit/signal cleanup); single-allocation rule (sbatch wrapper lockfile); scoped `recover` (only own-actor or unrecorded claims); worker `--once` with `--time-budget-s` (claim only if remaining budget exceeds kind timeout; exit 0 = processed, 3 = no ready job / insufficient budget). TERM trap in wrapper kills child process groups.
- **B4 Ordering:** queue job file = current-state truth (mutate + fsync first, atomic save_job tmp+rename), records = audit appended after; claim append failure aborts loudly before execution; skip-hit completions emit idempotent `stage_completed` records (content-addressed names dedupe naturally).
- **B5 Dispositions:** `preflight.check_settings` rewritten to creation-stamp API; `smoke.verify_arm_resolved` reads ledger; `cmd_status` header via ledger/stamp; `backfill_provenance.py` **deleted** (replaced by `backfill_records.py`); milestone files (`extract-complete.json` etc.) stop being identity sources (writing may cease; ledger/record supersedes); `arm_config_for` retained (creation-side); `is_local_host` retained in variants.
- **M1:** No hash chain. No `prev_hash`, no `verify_chain`, no fork row. Content-addressed filenames give per-record integrity.
- **M2:** Record schema v1 published at implementation: `schema_version, ts, host, actor, action, job_id, kind, corpus, arm, profile, mode, variant, path (work-relative), entry_id, extract_identity, settings_sha256 (existing name kept), attempt, exit_code, elapsed_s, manifest_path, manifest_sha256, detail{} (nullable per action)`.
- **M3:** Materialised ledger = successful (exit 0, complete dir) index-stage entries only, deduped by `entry_id`, sorted (ts, entry_id). Resolver reads **records** directly; ledger view is an export for humans/CLI.
- **M4:** Git tracked set = `records/` + `manifests/` only. Ledger view, queue dirs, provenance ignored by git (records mirror them). Single `commit_work()` helper in records.py, called at job end (desktop/VM) — never on Spartan compute (login-node ritual). Rsync is the transport; remote out of scope.
- **M5:** Setters emit `job_updated` records with `detail` payload (priority/param/drop-dep changes). `fail()` emits one `job_finished` record (exit_code/attempt in fields) — no double count.
- **M6:** Backfill precedence: recomputed-from-saved-settings > manifest > provenance > existing ledger lines (ingested as synthesised records). Conflicts logged loudly. Orphan = any dir with `settings.yaml` lacking records.
- **M7:** RUNBOOK assumption register: `SLURM_JOB_END_TIME` availability, login-node internet for pip/models, shared-FS rename/fsync semantics, git/rsync availability + identity, local-profile-only on compute (API profiles need internet). Each with a first-run verification probe.
- **M8:** Worker subprocesses in own process groups (existing); sbatch wrapper TERM→killpg; budget guard per B3.
- **Minors:** per-file budgets restated (build_stages ≤600, stages ≤600, variants ≤500); `support.write_json` atomic (tmp+rename+fsync); record `actor` = `hostname:SLURM_JOB_ID-or-pid`; `ledger merge` accepts record dir OR ledger.jsonl (ingested as synthesised stage_completed records).
- **Post-review audit (2026-12-22):** `job_enqueued`, `job_claimed`, and `job_updated` records MUST carry a full params snapshot in `detail.params` (records alone must be able to rebuild any job; queue dirs are untracked operational state). Sbatch wrapper MAY pre-start the profile server once per allocation (direct spawn, pidfile under work/logs, killed by wrapper trap at exit); worker ensure then finds it healthy and reuses it across `--once` invocations — correctness never depends on this optimisation. Budget split documented: wrapper owns the clock (remaining seconds), worker owns policy (kind timeout comparison). Backfill must import the canonicalisation function from `variants.py`, never reimplement it.

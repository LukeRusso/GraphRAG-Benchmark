# Runbook — Bench harness operations

Daily operations for the GraphRAG-Bench harness on desktop, Researcher VM, and
Spartan. All commands go through `deploy/bench.sh` unless noted. Runtime
values (paths, bind host, interpreters) come from the runtime YAML selected
by `$BENCH_RUNTIME` — see `runtime.yaml.example`.

Identity is stamped at creation (`provenance.json` + `stage_completed`
records under `work/records/`); execution resolves predecessors by ledger
entry lookup over those records only. `work/ledger.jsonl` is a disposable
materialised view of the records. Nothing recomputes variant identity at
resolve time; the sole derivation site for legacy dirs is
`deploy/backfill_records.py`.

## First setup on a new machine

1. Clone this repo (branch `bench-harness`) plus the GraphRAG fork; build the
   two venvs (`python`, `bench_python` in runtime config) and place model
   binaries under `bench_work` (see `README.md` prerequisites).
2. Copy `deploy/runtime.yaml.example` to `runtime.yaml`, adjust paths/bind host
   for this machine, `export BENCH_RUNTIME=$PWD/deploy/runtime.yaml`.
3. `deploy/bench.sh setup` — creates the work tree, prepares corpus inputs
   from `{bench_root}/Datasets`, and initialises a git repo in `work/`
   (`.gitignore` tracks `records/`, `manifests/`, `results/`, `scores/`
   and `settings_archive/` for Tier-1 sync; `ledger.jsonl`, `queue/`,
   `indexes/`, `logs/`, `inputs/` are ignored).
4. `deploy/bench.sh preflight` — must exit 0 (warnings allowed). Fix every
   FAIL before continuing.
5. Desktop/VM only: `deploy/bench.sh install-units` (watchdog timer).
6. `deploy/bench.sh smoke` — one corpus end-to-end (extract_graph →
   build_communities → query → score) against an **empty queue** with the
   worker running. Do not bulk enqueue until smoke passes.

## Steady state

- Start/confirm servers via the watchdog pass or let `bench.sh enqueue` +
  worker ensure handle it; the worker ensures its profile's server per job.
- Enqueue a baseline: `bench.sh enqueue --profile qwen34b` (all corpora;
  `--only Novel-4128` for one). Priorities: extract_graph 100,
  build_communities 50, query 40, score 30.
- Monitor: `bench.sh status`, `work/logs/worker.log`, `work/logs/watchdog.log`
  (30-min `ok` cadence), vLLM `/metrics` (`num_requests_running/waiting`).
- Arm variants are minted at arm creation from the extract entry's
  `extract_identity` stamp and recorded in `provenance.json` + records.

## Pause / stop / resume

1. Disable the timer: `sudo systemctl disable --now bench-watchdog.timer`
   (desktop/VM) so the watchdog cannot relaunch the worker.
2. Stop the worker at a job boundary: note the running job, let it finish (or
   accept recover-on-restart), then `tmux kill-session -t bench-worker`
   (**note:** job subprocesses are session leaders — kill by process group if
   strays remain: `ps` for `run_graphrag`, `kill -9 -<pgid>`).
3. Snapshot state: `bench.sh queue list`; `queue/running/` jobs will be
   recovered to pending on next worker start.
4. Resume: start worker (watchdog pass or `bench.sh` worker launch), re-enable
   timer last.

## Failure triage (in order)

1. `work/queue/failed/` — job id, attempts, `last_error`.
2. `work/logs/job-<id>.log` — subprocess stdout (guard/sweep messages here).
3. `work/logs/query-<corpus>-<mode>.log` / `work/logs/build_communities-<corpus>-*.log` — runner output.
4. `work/indexes/<corpus>/<variant>/logs/indexing-engine.log` — GraphRAG internals.
5. `work/logs/watchdog.log` + `work/logs/vllm34.log` / `llama35.log` — server health.
6. Repairs: `bench.sh queue retry <id>` (failed/done → pending, attempts reset);
   incomplete results are deleted by the run guard automatically on retry.
7. Missing-entry loud failures name the entry id and the stage that needed
   it; check `deploy/bench.sh ledger list` and `work/records/` for the
   predecessor job's `stage_completed` record (`records_for_job` in a
   one-off python shell). Do not rename dirs to fix these — re-run or
   backfill (below).

## Researcher VM notes

- Reserve the GPU boost before setup (≤31 days; diarise renewal — expiry
  mid-queue strands running jobs in `running/` until recovered elsewhere).
- Installs need `sudo` (University credentials); third-party software may
  need Cybersecurity approval — the harness stack (Python venvs, vLLM,
  llama.cpp, Ollama) is self-contained under `bench_work`.
- Set `bind_host` to the VM's private IP; servers bind there (never 0.0.0.0
  beyond the VM's own firewall rules).
- Storage must be a persistent volume — the work dir holds indexes + caches.
- Next-window startup checklist: start the Ollama tmux session **before** the
  worker (`tmux new-session -d -s ollama 'ollama serve'`) and verify
  `curl -s http://<bind_host>:11434/api/tags` answers before resuming the
  queue; the worker's health gate idles claim-free until the ready profile's
  server answers, so a missing Ollama stalls nothing but also runs nothing.

## Cross-host sync and job reallocation

Entry ids in jobs and records are host-independent. Tier-1 git sync is the
default transport for records/manifests/results/scores/settings snapshots;
the manual rsync reallocation procedure below is retained for moving jobs
between hosts (it moves queue state deliberately, at a job boundary).
`ledger.jsonl` is regenerated from the merged records. `records/`,
`manifests/`, `results/`, `scores/` and `settings_archive/` are the
git-tracked set inside `work/` (see `setup.sh`); queue dirs and the ledger
view are not tracked — records mirror them.

### Tier-1 git sync (timers)

- Remotes: per-host bare repos on the laptop,
  `~/bench-data-remotes/{desktop,vm}.git` (private GitHub repos
  `bench-work-desktop` / `bench-work-vm` replace them when `gh` auth is
  available — only the work repo's `data` remote URL changes). Each work
  repo has a `data` remote; pushes never touch any other remote.
- Desktop pushes directly over the tailnet to the laptop's user sshd
  (`bench-tier1-sshd.service`, ListenAddress = laptop tailnet IP, port
  2222, key-only; the laptop system sshd stays disabled). The VM cannot
  reach the laptop (University VPN), so its push timer commits locally
  and fail-quiet retries; harvest VM commits from the laptop (below).
- Push (desktop/VM, hourly user timer `bench-sync-push.timer`):
  `deploy/sync_tier1.sh --dry-run` to preview, then without flags.
  It snapshots `indexes/*/*/settings.yaml` + `provenance.json` into
  `settings_archive/<corpus>__<variant>.yaml` /
  `<corpus>__<variant>.provenance.json`, stages **only** `records`,
  `manifests`, `results`, `scores`, `settings_archive`, `.gitignore`,
  commits as `tier1 sync <host> <date>` if changed, and pushes `data`.
  An `index.lock` (racing worker commit) retries once, then skips the
  cycle; commits always land locally even when the push is unreachable.
- Pull (laptop, hourly user timer `bench-sync-pull.timer`):
  `deploy/sync_pull.sh` clones `~/bench-data/{desktop,vm}` on first run
  and fast-forward-only pulls thereafter.
- Exclusions are policy, not accidents: live `queue/` state,
  `runtime.yaml`, per-host executed `indexes/**/settings.yaml`, logs and
  indexes are **never** Tier-1 truth (settings travel only as the
  `settings_archive/` snapshots above). Queue snapshots for display are
  a dashboard concern, labelled with fetched-at.
- Conflict policy: records are content-addressed (union-safe);
  results/scores are immutable once written and arm-partitioned by host
  discipline (per-host repos, so no cross-host same-path writes; a
  divergent same-path file keeps a host-suffixed backup, never a silent
  overwrite); a non-fast-forward push fails loud rather than forcing.
- VM harvest from the laptop (until the VM can push directly):
  `ssh rcp '<vm bench_root>/deploy/sync_tier1.sh --no-push'`, then
  `git -C ~/bench-data/vm fetch ssh://lrrus@rcp/<vm work> master`,
  `git -C ~/bench-data/vm push origin FETCH_HEAD:master`, then
  `deploy/sync_pull.sh`. All read-only on the VM; safe beside a running
  job (the mid-write result sidecar is simply picked up next cycle).
- Timer units render the `@BENCH_ROOT@` / `@WORK@` placeholders
  (user units run as the invoking user; same path convention as
  `setup.sh`):
  `sed -e "s|@USER@|$(id -un)|g" -e "s|@BENCH_ROOT@|$BENCH_ROOT|g" -e "s|@WORK@|$WORK|g" deploy/systemd/bench-sync-push.service > ~/.config/systemd/user/`,
  then `systemctl --user daemon-reload && systemctl --user enable --now bench-sync-push.timer`
  (laptop: `bench-sync-pull.timer` instead). Requires user linger.

### Tier-2 bulk rsync (timer, laptop)

- Pull (laptop only, hourly user timer `bench-sync-tier2.timer`):
  `deploy/sync_tier2.sh` rsyncs each host's `indexes/` and `logs/` into
  `~/bench-data-tier2/{desktop,vm}/` (layout preserved, incremental,
  `--delete` mirrors each synced subdir). Desktop:
  `root@100.111.32.94:/home/lru/bench-work/work/`; VM:
  `rcp:~/masters/bench-work/work/` (ssh alias, home-relative; only
  while the University VPN is up).
- Exclusions are by construction: only `indexes/` and `logs/` ever
  transfer. `queue/`, `records/`, `manifests/`, `results/`, `scores/`
  are Tier-1 git truth and are never synced here; `inputs/` and
  `runtime.yaml` stay per-machine. Pull-only: nothing is written to
  desktop/VM, and no queue, worker, or server on any host is touched.
- Manual run: `deploy/sync_tier2.sh`; preview without transferring:
  `deploy/sync_tier2.sh --dry-run` (rsync `--dry-run
  --itemize-changes` plus stats). `--data-dir DIR` (or
  `$BENCH_DATA_TIER2`) overrides the destination root.
- Fail-quiet semantics: an unreachable host logs and the cycle
  continues with the other host; exit is 1 if any host failed, 0 if
  all succeeded, so the next timer fire retries the missed host. A
  source file vanishing mid-transfer (rsync exit 24, e.g. a rotated
  log) warns but does not fail the host.
- Install like the Tier-1 laptop units above (render `@BENCH_ROOT@`
  into `~/.config/systemd/user/`, `daemon-reload`, enable
  `bench-sync-tier2.timer`). Requires user linger.

Manual job reallocation procedure (unchanged):

Procedure (desktop ↔ VM ↔ Spartan):

1. Stop the source worker first (see Pause / stop / resume). Never copy a
   live queue tree or reallocate jobs while the source worker may claim,
   heartbeat, or rewrite them. Single-host-at-a-time per job.
2. Rsync the whole work tree (or at minimum `records/`, `manifests/`,
   completed `indexes/`, `results/`, `scores/`, and pending queue jobs).
   Inputs and corpus manifests must already exist (or be synced) on the
   target. Pending jobs only: do not copy `running/` (the target worker
   recovers its own tree's running jobs); copy `done/`/`failed/` only when
   reconciling history.
3. On the target, merge and materialise:
   `deploy/bench.sh ledger merge <source records dir or ledger.jsonl>`
   (a records dir and a ledger file are both accepted; ledger lines are
   ingested as synthesised `stage_completed` records), then
   `deploy/bench.sh ledger list` to confirm entries resolve.
4. Legacy dirs with no records: run
   `PYTHONPATH=. python deploy/backfill_records.py --work <work>`
   once on the source before syncing (precedence: recomputed pattern
   hash of saved settings > manifest > provenance > existing ledger
   lines; conflicts print loudly; re-runs are idempotent; dirs lacking
   records are reported as orphans and imported).
5. First execution on the target auto-localises: the first arm/query
   against a synced index rewrites its saved `settings.yaml`
   loopback/private/tailnet URL hosts to the local `bind_host` and
   `bench-work`/`GraphRAG-Benchmark` prefixes to the local runtime paths,
   printing one `localised settings …` line per changed file. External
   URL hosts are untouched. Score jobs likewise rewrite a local judge
   `base_url` host at execution.
6. Verify on the target before signalling readiness:
   `deploy/bench.sh preflight` (exit 0), then
   `deploy/bench.sh queue list --blocked` (reallocated pending jobs whose
   dependencies are not present on the target stay blocked rather than
   running), and a dry status pass for the synced corpus. A job whose
   predecessor entry or directory is missing fails loudly at execution
   start instead of silently passing.

## Spartan

- Prepare everything on a login node: sync code + `Datasets/` + models to
  the GPFS project dir (`/data/gpfs/projects/<id>`), build venvs there,
  write the runtime YAML with GPFS paths and `bind_host: 127.0.0.1`, then
  run `deploy/bench.sh setup` + `preflight` on the login node (GPU checks
  warn there; that is expected off compute nodes). Setup also git-inits
  `work/` — history lives in `.git` on shared storage throughout.
- Pre-stage from login: models, venvs, and any pip installs must happen
  on the login node (compute nodes have no internet). Server/launcher
  binaries for local profiles must already be present under `bench_work`.
- Submit the worker as a batch job running `deploy/sbatch_worker.sh`
  (it exports `BENCH_NO_GIT=1`, takes a single-allocation lockfile,
  computes remaining walltime as `SLURM_JOB_END_TIME − now − 300` with a
  fallback-seconds argument when that variable is absent, loops
  `worker --once --time-budget-s <remaining>` until exit 3, and on TERM
  kills the running child's process group). Budget split: the wrapper
  owns the clock (`remaining`); the worker owns timeout policy (claims
  only if remaining ≥ kind timeout, exit 3 otherwise). Optional
  `--server-profile <name>` starts that profile's server once before the
  loop in a detached holder (pid in `work/logs/server.pid`, killed with
  the allocation); without it each `--once` invocation health-checks and
  respawns as needed — correct, slower. Example submission:

  ```bash
  sbatch --job-name=bench-worker --time=04:00:00 \
    --export=ALL,BENCH_RUNTIME=$PWD/deploy/runtime.yaml \
    deploy/sbatch_worker.sh
  ```

  Worker `--once` exits 0 = processed one job, 1 = job failed (loop
  continues), 3 = no ready job, unhealthy profile server, or remaining
  budget below the kind timeout (wrapper stops). Compute jobs **never commit** (git is not
  concurrency-safe); fsync'd record files in `records/` are the durable
  state an Slurm walltime kill leaves behind, and the next worker
  recovers scoped (own-actor or unrecorded) claims.
- Login-node commit ritual: from a login shell, periodically
  `cd "$WORK" && git add records manifests .gitignore && git commit`
  (single allocation at a time; resolve any `ledger.jsonl` divergence by
  regenerating the view from merged records, never by editing it).
- Enqueueing/scoring from login against the shared work tree is fine;
  only one allocation's worker may claim at a time (wrapper lockfile).
- Health gate: before claiming, the worker checks the ready job profile's
  `serve.health_url` via `watchdog.healthy`; while the server is absent
  (expired reservation, crash) the worker claims nothing and burns no
  attempts, idling until it recovers. Under `--once` an unhealthy server
  exits 3 after one check, so the sbatch wrapper stops cleanly.

## Assumption register (verify on first Spartan run)

Each assumption lists a first-run verification probe; record the outcome
here with the date when checked.

| assumption | probe |
|---|---|
| `SLURM_JOB_END_TIME` is set in the batch environment | `sbatch` a one-line job running `echo $SLURM_JOB_END_TIME` |
| Login nodes have internet for pip/models; compute nodes do not | `curl -I https://pypi.org` on login vs compute (expect fail on compute) |
| Shared-FS rename + fsync semantics make `records/` writes atomic/durable | write a record via `bench_harness.common.records.append_record` on a compute job, then read it back from login |
| `git` and `rsync` are available with a usable identity on login | `git config user.name && rsync --version` on login |
| Only local profiles (loopback/private bind hosts, local model binaries) run on compute; API profiles need internet | preflight with the compute profile on a compute node; confirm no `${..._env}`/external base URLs are required |

Unverified on real Spartan as of 2026-12-22: the probes above, Slurm
signal delivery to the wrapper's process group, and GPFS rename/fsync
behaviour under the lockfile regime.

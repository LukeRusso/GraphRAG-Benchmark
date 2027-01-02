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

1. Clone this repo (branch `bench-harness`) plus the GraphRAG fork; sync the
   two venvs and place model binaries under `bench_work`:

   - `python` (GraphRAG): its own `uv sync` (see `README.md` prerequisites).
   - `bench_python` (bench/Evaluation): from this repo root,
     `UV_PROJECT_ENVIRONMENT={bench_work}/bench-venv uv sync` (pyproject and
     lockfile pin the full Evaluation stack).
2. Copy `deploy/runtime.yaml.example` to `runtime.yaml`, adjust paths/bind host
   for this machine, `export BENCH_RUNTIME=$PWD/deploy/runtime.yaml`.
3. `deploy/bench.sh setup` — creates the work tree, prepares corpus inputs
   from `{bench_root}/Datasets`, and initialises a git repo in `work/`
   (`.gitignore` tracks `records/`, `manifests/`, `results/`, `scores/`
   and `settings_archive/` for Tier-1 sync; `ledger.jsonl`, `queue/`,
   `indexes/`, `logs/`, `inputs/` are ignored).
4. `deploy/bench.sh preflight` — must exit 0 (warnings allowed). Fix every
   FAIL before continuing.
5. Desktop/VM only: `deploy/bench.sh install-units` (watchdog timer and the
   `bench-worker` service; on the VM render the worker unit for user scope as
   described under *Worker service* below).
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

## Arm+variant-scoped outputs

New runs write results to `work/results/<arm>/<variant>/<mode>/<corpus>.json`
(+ `.sidecar.jsonl`) and scores to
`work/scores/<judge>/<arm>/<variant>/<mode>/<corpus>/`, where `<variant>` is
the downstream query variant (from the query/score job), not the index
variant. Query and score fail loudly when arm or variant is missing rather
than writing unscoped outputs.

Every per-run artifact filename is keyed by arm+variant, plus corpus, mode,
and judge/job where applicable: usage manifests
`manifests/usage-<corpus>-<arm>-<variant>-<mode>.json`, query-complete
markers `manifests/query-complete-<arm>-<variant>-<mode>.json`,
extract-complete markers `manifests/extract-complete-<variant>.json` (the
extract variant), and score logs
`logs/score-<corpus>-<arm>-<variant>-<mode>.log`. The exceptions, unchanged
by design, are append-only runtime logs (worker, job, watchdog, server,
query, and build logs), content-addressed records (`records/<sha256>.json`,
queue job files, and stage manifests already keyed by variant), and static
inputs (`inputs/`, `manifests/corpus.json`, `manifests/questions.json`).
Legacy marker files remain readable where readers exist (the dashboard
still globs `manifests/extract-complete*.json` and reads legacy usage and
marker names); no stage writes a legacy name.

**Rollout gate:** do not pull this change onto a host with score jobs in
flight. The desktop Leiden campaign drains first; every host pulls only at
its own deploy gate, with no score job running.

Legacy outputs are untouched: the dashboard aggregator still reads
`results/<mode>/` and `scores/<judge>/<mode>/<corpus>/`, and a legacy
`summary.json` counts as already scored — the score stage skips it (with
provenance pointing at the legacy summary) instead of rescoring into the
new scoped dir. `--force` bypasses the skip. The query stage has no legacy
sidecar resume; new variant dirs start fresh.

VM migration step on return:

1. Pull bench-harness at the deploy gate (no score jobs in flight).
2. Per corpus, take its variant from its query records/job ids and move
   the existing vdstar results and sidecars (sidecars move with their json,
   preserving resume semantics):

   ```bash
   mkdir -p work/results/vdstar/<variant>/<mode>
   mv work/results/<mode>/<corpus>.json \
      work/results/<mode>/<corpus>.sidecar.jsonl \
      work/results/vdstar/<variant>/<mode>/
   ```

3. Queue vdstar scores; legacy summaries skip as already scored.

Desktop crossed-vdstar option after Leiden drains: build the vdstar arm
from the existing desktop `qwen35llama` extracts, then query and score
into the arm+variant dirs alongside the legacy Leiden outputs.

## Pause / stop / resume

1. Disable the timer: `sudo systemctl disable --now bench-watchdog.timer`
   (desktop/VM) so the watchdog cannot relaunch the worker.
2. Stop the worker at a job boundary: note the running job, let it finish (or
   accept recover-on-restart), then stop the service — desktop (system
   scope): `sudo systemctl stop bench-worker`; VM (user scope):
   `systemctl --user stop bench-worker` (**note:** job subprocesses are
   session leaders — kill by process group if strays remain: `ps` for
   `run_graphrag`, `kill -9 -<pgid>`).
3. Snapshot state: `bench.sh queue list`; `queue/running/` jobs will be
   recovered to pending on next worker start.
4. Resume: start the worker service (`sudo systemctl start bench-worker` on
   desktop, `systemctl --user start bench-worker` on the VM, or a watchdog
   pass), re-enable timer last.

## Worker service

The worker runs as the `bench-worker` systemd service (template
`deploy/systemd/bench-worker.service`, rendered and installed alongside the
watchdog units by `deploy/setup.sh --install-units`). On desktop it is a
system unit; on the VM use the same template minus the `User=` line,
installed into the user unit dir
(`~/.config/systemd/user/bench-worker.service`), followed by
`systemctl --user daemon-reload` and `systemctl --user enable --now bench-worker`.

- Desktop (system scope): `sudo systemctl status bench-worker`,
  `sudo systemctl restart bench-worker`, journal via
  `sudo journalctl -u bench-worker -f`.
- VM (user scope): `systemctl --user status bench-worker`,
  `systemctl --user restart bench-worker`, journal via
  `journalctl --user -u bench-worker -f`.
- The service appends stdout/stderr to `work/logs/worker.log`, so the log
  tail used elsewhere in this runbook still applies.
- Migration from tmux: stop the legacy tmux session before installing or
  enabling the service (`tmux kill-session -t bench-worker`) so two workers
  cannot claim the same queue. The watchdog's `ensure_worker` probes for the
  unit first (system scope, then `--user`) and only falls back to relaunching
  the tmux `bench-worker` session verbatim on hosts where no unit is
  installed, so pre-migration hosts keep working until migrated.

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

Stage indexes, scoped results, manifests and records from another host,
then verify pending predecessors before enqueueing anything:

```bash
deploy/bench.sh stage-from --from USER@HOST --from-work /path/to/source-work --corpus Novel-4128 --corpus Medical
deploy/bench.sh preflight --queue-only
```

Per corpus it syncs `indexes/{corpus}/`, then scoped results only —
`results/{arm}/{variant}/{mode}/{corpus}.json` for arms
leiden/vdstar/random × modes local/global, preserving token
(variant) dirs. Flat legacy `results/{local,global}/` is never synced:
those paths collide across hosts with different content, and the
score stage reads scoped paths only. Order is indexes → scoped
results → manifests → records **last**, because records gate stage
readiness on the destination — indexes and results must already be
in place before records arrive.

### Hub push from the laptop

The laptop is the only initiator that reaches both hosts (VM is
UniVPN-only, desktop is Tailscale), so `stage-from` cannot source
from the laptop Tier-2 hub to the VM. Push from the laptop instead:

```bash
deploy/hub_push.sh --host vm --corpus Novel-25646 [--corpus NAME]... [--dry-run] [--tier2-dir DIR]
deploy/hub_push.sh --host desktop --corpus Novel-25646
```

Hosts are fixed: `desktop` is `lru@100.111.32.94` (work
`/home/lru/bench-work/work`), `vm` is `lrrus@172.26.145.9` (work
`/home/student.unimelb.edu.au/lrrus/masters/bench-work/work`). The
source is the Tier-2 mirror under `$BENCH_DATA_TIER2` or
`~/bench-data-tier2` (subdir `desktop`/`vm` per host; `--tier2-dir`
overrides). Per corpus: `indexes/{corpus}/` whole, then scoped
results only (same arms/modes and include filters as `stage-from`),
then `manifests/` whole, then `records/` **last** — records gate
stage readiness on the destination. It then runs destination
preflight (`--queue-only`) over SSH, reading `bench_python` and the
runtime from the destination `deploy/runtime.yaml`. It never syncs
`queue/`, `logs/`, flat `results/{local,global}/`, `scores/`,
`inputs/`, or any `runtime.yaml`.

See experimentDesign/bench-harness/11-operations-sop.md in the docs repo.

Tier-1/Tier-2 sync tooling, the aggregator store, and the dashboard
now live in the separate `masters-graphrag-dashboard` repo
(`git@github.com:LukeRusso/masters-graphrag-dashboard.git`; Tier-1 data
itself is in `git@github.com:LukeRusso/masters-graphrag-work-data.git`).
See that repo's `SYNC.md` for the sync procedures,
unit install, and exclusion/conflict policy; they are not repeated here.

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

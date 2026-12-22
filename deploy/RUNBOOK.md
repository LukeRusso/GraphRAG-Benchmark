# Runbook — Bench harness operations

Daily operations for the GraphRAG-Bench harness on desktop, Researcher VM, and
(simulated in part) Spartan. All commands go through `deploy/bench.sh` unless
noted. Runtime values (paths, bind host, interpreters) come from the runtime
YAML selected by `$BENCH_RUNTIME` — see `runtime.yaml.example`.

## First setup on a new machine

1. Clone this repo (branch `bench-harness`) plus the GraphRAG fork; build the
   two venvs (`python`, `bench_python` in runtime config) and place model
   binaries under `bench_work` (see `README.md` prerequisites).
2. Copy `deploy/runtime.yaml.example` to `runtime.yaml`, adjust paths/bind host
   for this machine, `export BENCH_RUNTIME=$PWD/deploy/runtime.yaml`.
3. `deploy/bench.sh setup` — creates the work tree and prepares corpus inputs
   from `{bench_root}/Datasets`.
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
- Arm (Leiden) variants: `leiden-20cf77d9` on frozen
  `extract-qwen35llama-7b598878` graphs. VD-STAR arms are a separate
  `--arm vdstar` enqueue once its profile/smoke exist.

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

## Researcher VM notes

- Reserve the GPU boost before setup (≤31 days; diarise renewal — expiry
  mid-queue strands running jobs in `running/` until recovered elsewhere).
- Installs need `sudo` (University credentials); third-party software may
  need Cybersecurity approval — the harness stack (Python venvs, vLLM,
  llama.cpp, Ollama) is self-contained under `bench_work`.
- Set `bind_host` to the VM's private IP; servers bind there (never 0.0.0.0
  beyond the VM's own firewall rules).
- Storage must be a persistent volume — the work dir holds indexes + caches.

## Spartan notes

- Prepare everything on a login node: sync code + `Datasets/` + models to the
  GPFS project dir (`/data/gpfs/projects/<id>`), build venvs there, write the
  runtime YAML with GPFS paths and `bind_host: 127.0.0.1`.
- Run `bench.sh setup` + `preflight` on the login node (GPU checks will warn;
  that is expected off compute nodes).
- Execution on compute nodes is **phase 2**: server-launcher abstraction,
  multi-worker-safe queue, batch mode + `sbatch` templates. Until then,
  Spartan is a data-preparation and transfer target, not an executor.
- Transferring desktop indices: rsync `work/` to GPFS (whole tree is ~3 GB),
  then re-generate each index `settings.yaml` under the Spartan runtime (absolute
  model/metrics paths are baked in). Stop the desktop worker before copying
  the queue, or copy results only and score on Spartan.

## Cross-host sync and job reallocation

Indexes built on one host (desktop, VM, or Spartan) resolve on another
without renaming variant directories: variant matching recomputes a
pattern hash from each saved `settings.yaml`, normalising URL hosts,
`bench-work`/`GraphRAG-Benchmark` path prefixes, realised metrics paths,
and extract output paths (via a resolved extract identity) by shape.

1. Stop the source worker first (see Pause / stop / resume). Never copy a
   live queue tree or reallocate jobs while the source worker may claim,
   heartbeat, or rewrite them.
2. Rsync the completed artifacts: `work/indexes/`, `work/results/`,
   `work/scores/`, `work/manifests/`, and `work/ledger.jsonl`. Inputs and
   corpus manifests must already exist (or be synced) on the target.
3. Move pending queue jobs only, and only with the source worker stopped:
   copy `work/queue/pending/` (not `running/`, which the target worker
   recovers on startup only from its own tree) to the target work tree.
   Do not copy `done/`, `failed/`, or `cancelled/` job files unless
   reconciling history; the ledger is the cross-host completion record.
4. Merge ledgers on the target: `deploy/bench.sh ledger merge <path>` with
   the source `ledger.jsonl`. Entries dedupe on
   `(kind, corpus, variant, settings_sha256, extract_identity, profile)`,
   keeping the earliest timestamp. `deploy/bench.sh ledger list` prints
   the merged ledger.
5. First resolve auto-localises: the first query (and build_communities
   arm entry) against a synced index rewrites its saved `settings.yaml`
   loopback/private/tailnet URL hosts to the local `bind_host` and
   `bench-work`/`GraphRAG-Benchmark` prefixes to the local runtime paths,
   printing one `localised settings …` line per changed file. External
   URL hosts are left untouched. Worker score jobs likewise rewrite a
   local judge `base_url` host to the local bind host at execution.
6. Verify on the target before signalling readiness:
   `deploy/bench.sh preflight` (exit 0), then
   `deploy/bench.sh queue list --blocked` (reallocated pending jobs whose
   dependencies are not present on the target stay blocked rather than
   running), and a dry status/query pass for the synced corpus. A query
   job enqueued with `--only <corpus>` now fails loudly instead of
   silently passing when that corpus has no resolvable index.

# Dashboard aggregator

Builds the derived view behind the dashboard: one SQLite store plus static
JSON bundles, read from per-host Tier-1 trees on the laptop. It never
modifies the host trees, never uses the network or ssh, and can be re-run
at any time — every build drops and recreates the tables (idempotent).

## Inputs

Per-host trees under the data root (default `~/bench-data/<host>/`). A host
tree may be the work directory itself, contain a `work/` directory, or
contain `bench-work/work/`. Recognised layout (paths relative to work):

| input | used for |
|---|---|
| `records/*.json` | `records` table; job timestamps/outcomes fallback |
| `queue/{pending,running,done,failed,cancelled}/*.json` | `jobs` table |
| `manifests/*.json` | `manifests` table |
| `results/<mode>/<corpus>.sidecar.jsonl` (+ sibling `<corpus>.json`) | `results` table |
| `scores/<judge>/<mode>/<corpus>/summary.json` | `scores`, `scores_provenance` |
| `records/ manifests/ results/ scores/ settings_archive/` | `artifacts` (per file) |
| `indexes/<corpus>/<variant>/` | `artifacts` (one aggregate row per index dir) |

`arm_hint` is derived from the host partition: `desktop` → `leiden`,
`vm` → `vdstar`, anything else → null. Scores are read from the
`generation` and `retrieval` sections of `summary.json` (including
`*_full`, `*_corrob`, `top3`/`max` aggregates); non-finite values are
skipped. Manifest fields are read tolerantly (`served` or `prometheus`,
`workflows_s` or `workflows`, etc.); missing fields become null.
`manifests.job_id` links via records' `manifest_path` when the manifest
itself carries no job id.

Missing or corrupt files are skipped and counted in the run summary
(`skipped: ...` line); a missing host tree still yields a host row with a
zeroed queue snapshot.

## Outputs

- SQLite store at `<data-root>/store.db` with tables `hosts`, `jobs`,
  `records`, `manifests`, `results`, `scores`, `scores_provenance`,
  `artifacts` (see `aggregator_db.py` for the exact schema).
- JSON bundles in the exports dir (default `dashboard/frontend/public/data/`):
  `hosts.json`, `jobs.json`, `scores.json`, `results.json`,
  `artifacts.json` — each an array of row objects mirroring its table.
  Differences from a raw table dump: every hosts row carries
  `generated_at`, and `results.has_results_json` is a JSON boolean
  (stored as 0/1 in SQLite). `*_json` columns remain JSON strings in both
  the store and the bundles. `records`, `manifests`, and
  `scores_provenance` are store-only (no bundle).
- `hosts.queue_snapshot_json` is derived at build time from the parsed
  jobs (counts per state plus running job ids, `"source": "derived"`).
  `queue_fetched_at` is null in v1 — there is no live queue fetch — so
  consumers should treat it as "not fetched live".

The frontend (`dashboard/frontend/`) fetches `./data/<bundle>.json` from
its public dir, which is the aggregator's default exports dir.

## Run

From the fork root:

```sh
python3 dashboard/aggregator.py
python3 dashboard/aggregator.py --data-root ~/bench-data --hosts desktop,vm
python3 dashboard/aggregator.py --hosts desktop=/path/to/tree --store /tmp/store.db --exports-dir /tmp/public
```

Standard library only. `--hosts` accepts comma-separated names (resolved
under `--data-root`) or `name=path` pairs, and may be repeated. Defaults:
`--data-root ~/bench-data`, store `<data-root>/store.db`, exports
`dashboard/frontend/public/data/`.

Each run prints the store/export paths, per-table row counts, and
per-category skipped-file counts.

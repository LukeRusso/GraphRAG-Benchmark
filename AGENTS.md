# AGENTS.md — bench harness conventions

Fork conventions for this repo (`bench-harness` branch). The upstream README
describes the benchmark itself; this file only covers how to work in the fork.

- **Queue operations go through the CLI** (`deploy/bench.sh queue …` /
  `orchestrate queue …`: list/update/delete with `--kind`/`--contains`/`--state`
  selectors and `--dry-run`). Never hand-edit, move, or delete job JSONs under
  `work/queue/` — file surgery bypasses dependency/dedupe invariants and
  silently blocks jobs. Artifact trees (`indexes/`, `results/`, `scores/`,
  manifests) are moved only as whole-archive steps, never edited in place.
- **Verify before claiming done:** `pytest bench_harness/tests/ -q` (graphrag
  fork venv python, `PYTHONPATH=.` from repo root), `ruff check`, `ruff format`.
- **Comments:** docstrings at the top of classes/functions only if necessary,
  never verbose. No inline `#` comments in new code.
- **Lengths:** files ≤800 lines, functions short and single-purpose.
  `queue.py` owns queue state logic; `queue_cli.py` is CLI parsing/dispatch only.
- **Commits:** `bench-harness` branch only; the assistant commits it directly
  after verification. Never push to `main` or upstream branches.

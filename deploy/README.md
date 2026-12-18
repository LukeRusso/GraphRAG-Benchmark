# Deployment

One harness, three runtimes. `bench_harness/` is platform-neutral; everything
machine-specific lives in a runtime YAML (paths, bind address, interpreter
paths) plus the platform packaging in this directory.

| | Desktop (current) | Researcher VM | Spartan |
|---|---|---|---|
| supervision | systemd timer + tmux | systemd timer + tmux | Slurm allocations (batch mode: phase 2) |
| parallelism | 1 worker | 1 worker | many workers (needs multi-worker-safe queue: phase 2) |
| GPU | local card | reserved GPU boost (≤31 days, renew) | `gpu-l40s` / `gpu-a100`, 1+ per job |
| storage | local disk | attached volume | GPFS project (500 GB default) |
| bind | tailnet IP | VM private IP | `127.0.0.1` inside the allocation |

## Setup (all platforms)

```bash
cp deploy/runtime.yaml.example deploy/runtime.yaml   # edit paths for this machine
export BENCH_RUNTIME=$PWD/deploy/runtime.yaml
deploy/setup.sh                                       # dirs + corpus preparation
deploy/setup.sh --install-units                       # desktop/VM only: watchdog timer
```

`setup.sh` is idempotent and supports `--dry-run`. It deliberately does not
build venvs or download models — prerequisites per machine:

- GraphRAG checkout + venv (`python` in runtime config), Bench venv (`bench_python`)
- Model binaries: vLLM serving the reader/judge profile, llama.cpp server for
  extraction, Ollama (desktop/VM) or `llama-server --embedding` for embeddings
- `tmux` + `systemd` on desktop/VM; Slurm environment on Spartan

## Data loading on demand

Corpus inputs are generated from the Bench `Datasets/` tree by
`bench_harness/common/prepare_data.py` (`--bench-root`, `--work-dir`); the
setup script runs it. On Spartan, sync `Datasets/` to GPFS first and point
`bench_root` there. Questions are read per job from
`{bench_root}/Datasets/Questions/` — no other data movement is needed because
all models run locally.

## Phase 2 (not yet implemented)

- Server-launcher abstraction (tmux / direct-process / external) behind
  `ensure_server`, so Spartan allocations can host their own servers
- Multi-worker-safe queue (`worker_id` + heartbeat, scoped `recover()`) and a
  batch worker mode for Slurm arrays
- `sbatch` templates under `deploy/sbatch/`

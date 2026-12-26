#!/usr/bin/env bash
# Tier-1 git sync, pull side (laptop hub).
#
# Clones (first run) or fast-forward-only pulls the per-host Tier-1 data
# clones under $BENCH_DATA_DIR (default ~/bench-data/{desktop,vm}) from
# the bare remotes under ~/bench-data-remotes/. Never merges, never
# touches queue state (clones hold no queue/), never fabricates: an
# unreachable remote logs one line and exits non-zero; the next timer
# fire retries.
#
# Usage: sync_pull.sh [--dry-run] [--data-dir DIR]
set -uo pipefail

DRY_RUN=0
DATA_DIR="${BENCH_DATA_DIR:-$HOME/bench-data}"
REMOTES_DIR="${BENCH_DATA_REMOTES:-$HOME/bench-data-remotes}"

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --data-dir=*) DATA_DIR="${arg#--data-dir=}" ;;
    *) echo "bench-sync-pull: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { echo "bench-sync-pull: $*"; }

ensure_head() {
  local dest="$1" branch
  git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1 && return 0
  git -C "$dest" fetch -q origin || return 1
  branch="$(git -C "$dest" symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's|^origin/||')"
  [ -n "$branch" ] || return 1
  git -C "$dest" checkout -q -B "$branch" "origin/$branch"
}

pull_one() {
  local name="$1" remote="$REMOTES_DIR/$1.git" dest="$DATA_DIR/$1"
  export GIT_SSH_COMMAND="ssh -o ConnectTimeout=15 -o BatchMode=yes"
  if [ ! -d "$dest/.git" ]; then
    if [ "$DRY_RUN" = "1" ]; then
      log "dry-run: git clone $remote $dest"
      return 0
    fi
    mkdir -p "$DATA_DIR"
    git clone -q "$remote" "$dest" || { log "clone failed: $name ($remote)"; return 1; }
    log "cloned: $name"
    return 0
  fi
  if [ "$DRY_RUN" = "1" ]; then
    log "dry-run: git -C $dest pull --ff-only"
    return 0
  fi
  ensure_head "$dest" || { log "pull failed: $name"; return 1; }
  git -C "$dest" pull --ff-only -q || { log "pull failed: $name"; return 1; }
  log "pulled: $name"
  return 0
}

main() {
  local rc=0
  pull_one desktop || rc=1
  pull_one vm || rc=1
  exit "$rc"
}

main

#!/usr/bin/env bash
# Tier-2 bulk rsync, pull side (laptop hub).
#
# Pulls each host's work indexes/ and logs/ into
# $BENCH_DATA_TIER2 (default ~/bench-data-tier2/{desktop,vm}), preserving
# layout: <dest>/indexes/ and <dest>/logs/ per host. Pull-only by
# construction: rsync reads from the hosts and writes only on the
# laptop; nothing is ever written to desktop or VM, and no queue state,
# workers, or servers are touched on any host.
#
# Hosts:
#   desktop  root@100.111.32.94:/home/lru/bench-work/work/{indexes,logs}
#   vm       rcp:~/masters/bench-work/work/{indexes,logs}
#            (ssh alias `rcp`, home-relative; reachable only while the
#            University VPN is up)
#
# Exclusions are policy: queue/, records/, manifests/, results/, scores/
# are Tier-1 git truth and are never synced here; inputs/ and
# runtime.yaml stay per-machine. Only indexes/ and logs/ transfer, so
# the exclusions hold by construction rather than by rsync filter.
#
# Per-host fail-quiet: an unreachable host logs one line and the cycle
# continues with the other host (VM pulls fail quiet outside the VPN
# window); exit is 1 if any host failed, 0 if all succeeded. A source
# file vanishing mid-transfer (rsync exit 24, e.g. a log rotated by a
# running job) warns but does not fail the host: the next cycle
# reconciles. Incremental by default (rsync delta transfer); --delete
# keeps the laptop copy a faithful mirror of each synced subdir.
#
# Usage: sync_tier2.sh [--dry-run] [--data-dir DIR]
set -uo pipefail

DRY_RUN=0
DATA_DIR="${BENCH_DATA_TIER2:-$HOME/bench-data-tier2}"
SSH_OPTS="ssh -o ConnectTimeout=15 -o BatchMode=yes"

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --data-dir=*) DATA_DIR="${arg#--data-dir=}" ;;
    *) echo "bench-sync-tier2: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { echo "bench-sync-tier2: $*"; }

sync_dir() {
  local host="$1" sub="$2" src="$3" dest="$DATA_DIR/$1/$2"
  local -a opts=(-a --delete --stats -e "$SSH_OPTS")
  [ "$DRY_RUN" = "1" ] && opts+=(--dry-run --itemize-changes)
  [ "$DRY_RUN" = "1" ] || mkdir -p "$dest"
  rsync "${opts[@]}" "$src" "$dest/"
}

sync_one() {
  local host="$1" base="$2" sub rc failed=0
  for sub in indexes logs; do
    sync_dir "$host" "$sub" "$base/$sub/"
    rc=$?
    if [ "$rc" = "0" ]; then
      log "synced: $host/$sub"
    elif [ "$rc" = "24" ]; then
      log "warning: $host/$sub partial transfer (source files vanished); next cycle retries"
    else
      log "sync failed: $host/$sub (rsync exit $rc)"
      failed=1
    fi
  done
  return "$failed"
}

main() {
  local rc=0
  sync_one desktop "root@100.111.32.94:/home/lru/bench-work/work" || rc=1
  sync_one vm "rcp:~/masters/bench-work/work" || rc=1
  if [ "$rc" = "0" ]; then
    log "done: all hosts synced"
  else
    log "done with failures (see above); next timer fire retries"
  fi
  exit "$rc"
}

main

#!/usr/bin/env bash
# Tier-1 git sync, push side (per host).
#
# Snapshots per-variant settings/provenance from indexes/ into
# settings_archive/, stages ONLY the Tier-1 allowlist (records, manifests,
# results, scores, settings_archive, .gitignore), commits if changed, and
# pushes to the `data` remote. Never touches queue/, workers, or servers.
# A git index lock (a worker commit raced us) retries once after a pause,
# then skips the cycle non-zero; the next timer fire retries.
#
# Usage: sync_tier1.sh [--work DIR] [--dry-run] [--no-push] [--remote NAME]
# Work dir resolution: --work, then $BENCH_WORK, then `work:` in
# deploy/runtime.yaml beside this script.
set -uo pipefail

DRY_RUN=0
NO_PUSH=0
REMOTE="data"
WORK="${BENCH_WORK:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --no-push) NO_PUSH=1 ;;
    --work=*) WORK="${arg#--work=}" ;;
    --remote=*) REMOTE="${arg#--remote=}" ;;
    *) echo "bench-sync-push: unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { echo "bench-sync-push: $*"; }
fail() { echo "bench-sync-push: $*" >&2; exit 1; }

resolve_work() {
  if [ -n "$WORK" ]; then return 0; fi
  local runtime="$SCRIPT_DIR/runtime.yaml"
  if [ -f "$runtime" ]; then
    WORK="$(sed -nE 's/^work:[[:space:]]*"?([^"]*)"?/\1/p' "$runtime" | head -1)"
  fi
  [ -n "$WORK" ] || fail "no work dir (--work, BENCH_WORK, or runtime.yaml work:)"
}

host_tag() {
  if command -v hostname >/dev/null 2>&1; then hostname | cut -d. -f1
  elif [ -f /etc/hostname ]; then cut -d. -f1 /etc/hostname
  else echo unknown-host; fi
}

snapshot_one() {
  local src="$1" dst="$2"
  if [ "$DRY_RUN" = "1" ]; then
    log "dry-run: snapshot $src -> $dst"
    return 0
  fi
  cp "$src" "$dst"
}

snapshot_settings() {
  [ "$DRY_RUN" = "1" ] || mkdir -p "$WORK/settings_archive"
  local settings corpus variant stem
  shopt -s nullglob
  for settings in "$WORK"/indexes/*/*/settings.yaml; do
    corpus="$(basename "$(dirname "$(dirname "$settings")")")"
    variant="$(basename "$(dirname "$settings")")"
    stem="${corpus}__${variant}"
    snapshot_one "$settings" "$WORK/settings_archive/${stem}.yaml"
    if [ -f "$(dirname "$settings")/provenance.json" ]; then
      snapshot_one "$(dirname "$settings")/provenance.json" \
        "$WORK/settings_archive/${stem}.provenance.json"
      snapshot_one "$(dirname "$settings")/provenance.json" \
        "$WORK/settings_archive/${stem}.json.json"
    fi
  done
  shopt -u nullglob
}

allowlist() {
  local p
  ALLOWLIST=()
  for p in records manifests results scores settings_archive .gitignore; do
    [ -e "$WORK/$p" ] && ALLOWLIST+=("$p")
  done
}

stage_and_commit() {
  git -C "$WORK" add -- "${ALLOWLIST[@]}" || return 1
  if git -C "$WORK" diff --cached --quiet; then return 2; fi
  git -C "$WORK" commit -q -m "$MSG" || return 1
  return 0
}

commit_with_retry() {
  local rc=0
  stage_and_commit || rc=$?
  if [ "$rc" = "2" ]; then log "no Tier-1 changes"; return 0; fi
  if [ "$rc" = "0" ]; then return 0; fi
  if [ -f "$WORK/.git/index.lock" ]; then
    log "index locked; retrying once after pause"
    sleep 10
    rc=0
    stage_and_commit || rc=$?
    if [ "$rc" = "2" ]; then log "no Tier-1 changes"; return 0; fi
    [ "$rc" = "0" ] && return 0
  fi
  fail "stage/commit failed; skipping cycle (next timer retries)"
}

push_data() {
  if [ "$NO_PUSH" = "1" ]; then log "push skipped (--no-push)"; return 0; fi
  export GIT_SSH_COMMAND="ssh -o ConnectTimeout=15 -o BatchMode=yes"
  git -C "$WORK" push "$REMOTE" HEAD || fail "push to $REMOTE failed; commits retained locally"
  log "pushed to $REMOTE"
}

main() {
  resolve_work
  [ -d "$WORK/.git" ] || fail "work repo not found: $WORK/.git"
  MSG="tier1 sync $(host_tag) $(date +%Y%m%dT%H%M%S)"
  snapshot_settings
  allowlist
  if [ "$DRY_RUN" = "1" ]; then
    log "dry-run: git -C $WORK add -- ${ALLOWLIST[*]}"
    log "dry-run: git -C $WORK commit -m '$MSG' (if changes)"
    if [ "$NO_PUSH" = "1" ]; then
      log "dry-run: push skipped (--no-push)"
    else
      log "dry-run: git -C $WORK push $REMOTE HEAD"
    fi
    return 0
  fi
  commit_with_retry
  push_data
}

main

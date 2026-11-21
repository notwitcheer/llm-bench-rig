#!/bin/bash
# bake.sh (tb2-ladder, CPU only, run it in a tmux whose command carries "nogpu").
# builds one derived image per task: the task's own pinned image + the agent's system deps + Hermes Agent v0.22.7,
# installed exactly as the take-time install does it (install.sh --skip-setup --branch v0.22.7, HERMES_HOME=/tmp/hermes),
# so a ladder take starts with the agent already in place instead of paying ~6 min of install with the card loaded and idle.
# the installer is fetched from the v0.22.7 tag (not main), so the image does not drift between builds.
# usage: bake.sh <task>... | bake.sh --qualifying     idempotent: a task whose tag exists is skipped.
# never starts a build while tmux "idleq" is live or within 15 min of a runner fire (cron 01:10 + 14:10 daily, every 3 h at :10 on Sat/Sun),
# so a counted take keeps the CPU and the network to itself. BAKE_P builds run side by side (default 2).
# stops under 120 GB free (the runner skips a block under 100; was 140 until 2026-11-20).
set -uo pipefail
L=$HOME/flagship/tb2-ladder; F=$HOME/flagship/tb2; B=$L/bake; LOG=$B/bake.log; ST=$B/bake_status.json
VER=v0.22.7; TAG=hermes-$VER; FLOOR=120  # was 140; 120 = the capsule-rig-ops download floor (runner skips under 100). steward 2026-11-20: 16 bakes x ~5.3 GB need the room
INST=https://raw.githubusercontent.com/NousResearch/hermes-agent/$VER/scripts/install.sh
mkdir -p "$B/ctx"
near_fire() {  # 0 = a runner fire is less than 15 min away
  local now f d; now=$(date +%s)
  for d in today tomorrow; do
    for f in 01:10 14:10; do [ $(( $(TZ=Europe/Paris date -d "$d $f" +%s) - now )) -ge 0 ] && [ $(( $(TZ=Europe/Paris date -d "$d $f" +%s) - now )) -lt 900 ] && return 0; done
    case $(TZ=Europe/Paris date -d "$d" +%u) in 6|7) for f in 00:10 03:10 06:10 09:10 12:10 15:10 18:10 21:10; do [ $(( $(TZ=Europe/Paris date -d "$d $f" +%s) - now )) -ge 0 ] && [ $(( $(TZ=Europe/Paris date -d "$d $f" +%s) - now )) -lt 900 ] && return 0; done;; esac
  done
  return 1
}
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
free_gb() { df --output=avail -BG / | tail -1 | tr -dc 0-9; }
if [ "${1:-}" = --qualifying ]; then set -- $(python3 -c "import json;print(' '.join(json.load(open('$F/runs/9b0-status.json'))['qualifying']))"); fi
[ "$#" -gt 0 ] || { say "no tasks"; exit 2; }
record() {  # task status image bytes secs
  ( flock 7; python3 "$B/bake_record.py" "$ST" "$@" ) 7>"$ST.lock"
}
prune_cache() {  # build cache only (images kept); a build in progress holds its own cache records, so a prune between bakes is safe (operator yes 2026-11-20)
  ( flock 8; docker builder prune -f >/dev/null 2>&1; say "cache pruned, free $(free_gb)G" ) 8>"$B/prune.lock"
}
say "bake start: $# tasks, free $(free_gb)G"
one() {
  local t=$1 img base t0 v sz bsz
  img="tb2l/$t:$TAG"
  docker image inspect "$img" >/dev/null 2>&1 && { say "skip $t (exists)"; return 0; }
  while tmux has-session -t idleq 2>/dev/null || near_fire; do sleep 60; done
  [ "$(free_gb)" -ge $FLOOR ] || { say "STOP before $t: $(free_gb)G free < $FLOOR"; return 3; }
  base=$(python3 -c "import json,sys;print({r['task']:r['docker_image'] for r in json.load(open('$F/task_table.json'))}['$t'])") || { say "no base for $t"; record "$t" NOBASE "" 0 0; return 0; }
  mkdir -p "$B/ctx/$t"
  sed -e "s#@BASE@#$base#" -e "s#@INST@#$INST#" -e "s#@VER@#$VER#" "$B/Dockerfile.tmpl" > "$B/ctx/$t/Dockerfile"
  t0=$(date +%s)
  if nice -n 15 docker build -q -t "$img" --label "tb2l.base=$base" --label "tb2l.hermes=$VER" "$B/ctx/$t" > "$B/ctx/$t/build.out" 2>&1; then
    v=$(docker run --rm --entrypoint "" "$img" cat /opt/hermes-bake-version.txt 2>/dev/null | head -1)
    sz=$(docker image inspect "$img" --format '{{.Size}}'); bsz=$(docker image inspect "$base" --format '{{.Size}}' 2>/dev/null || echo 0)
    say "BAKED $t in $(( $(date +%s) - t0 ))s, +$(( (sz - bsz) / 1000000 )) MB, version: $v"
    record "$t" BAKED "$img" "$sz" "$(( $(date +%s) - t0 ))"
    prune_cache
  else
    say "BAKE-FAIL $t: $(tail -3 "$B/ctx/$t/build.out" | tr '\n' ' ' | cut -c1-300)"
    record "$t" FAIL "$img" 0 "$(( $(date +%s) - t0 ))"
    prune_cache
  fi
}
export -f one near_fire say record free_gb prune_cache; export L F B LOG ST VER TAG FLOOR INST
printf "%s\n" "$@" | xargs -P "${BAKE_P:-2}" -I{} bash -c 'one "$1"' _ {}
say "bake end: free $(free_gb)G"
miss=0; for t in "$@"; do docker image inspect "tb2l/$t:$TAG" >/dev/null 2>&1 || miss=$((miss+1)); done
[ "$miss" -eq 0 ] || { say "bake incomplete: $miss of $# tasks not baked"; exit 4; }

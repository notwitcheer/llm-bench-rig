#!/bin/bash
# ladder-wait-disk.sh (nogpu, mercury steward 2026-11-20): relaunch the ladder prep chain once / has room for the
# remaining bakes (~5.3 GB each, bake.sh floor 140 GB). idempotent: chain.sh skips baked tasks. gives up 2026-11-24.
H=/home/witcheer; L=$H/flagship/tb2-ladder; NEED=${NEED:-200}; LOG=$H/ladder-wait.log
say(){ echo "[lwait] $(date '+%F %T %Z') $*" >> "$LOG"; }
say "start, waiting for ${NEED}G free"
while :; do
  f=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "$f" -ge "$NEED" ] && break
  [ "$(date +%s)" -gt "$(date -d 2026-11-24 +%s)" ] && { say "gave up at ${f}G"; exit 1; }
  sleep 600
done
tmux has-session -t =ladderprep-nogpu 2>/dev/null && { say "chain already live"; exit 0; }
say "free ${f}G, relaunching chain"
tmux new-session -d -s ladderprep-nogpu "bash $L/chain.sh > $L/chain.log 2>&1; echo nogpu"

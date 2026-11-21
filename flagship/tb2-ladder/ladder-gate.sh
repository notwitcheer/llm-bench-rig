#!/bin/bash
# ladder-gate.sh (nogpu, mercury 2026-11-19, operator yes "do all according to your leads"): the unattended chain from the end of screening to the ladder.
#   1. wait for CHAIN-DONE (bake + task set + CPU proof) and for screening to end (9b0 in idle-queue/done/, tb2_next --count = 0)
#   2. wait for the drain to end, bake any task that qualified late (bake.sh --qualifying, idempotent), rebuild the task set
#   3. make_plan.py (final subset minus decision-A exclusions), fill PREREG.md (@Q@, @TAKES@, @WRITTEN@), write FROZEN.sha256
#   4. stage the item, in-place DRYRUN from staging, atomic rename into ~/idle-queue/, DRYRUN again in place (moved back if not green)
# it never starts the runner itself (the next heures-creuses fire does), never kills anything, never touches ~/flagship/tb2.
set -uo pipefail
H=/home/witcheer; L=$H/flagship/tb2-ladder; F=$H/flagship/tb2; LOG=$H/ladder-gate.log; ITEM=9b1-tb2-ladder
say(){ echo "[lgate] $(date '+%F %T %Z') $*" | tee -a "$LOG"; }
fail(){ say "FAILED: $*"; echo "$*" > "$L/GATE-FAILED"; exit 1; }
rm -f "$L/GATE-FAILED"
say "start. step 1: waiting for CHAIN-DONE and the end of screening"
while :; do
  [ -f "$L/CHAIN-FAILED" ] && fail "chain failed: $(cat "$L/CHAIN-FAILED")"
  if [ -f "$L/CHAIN-DONE" ] && [ -f "$H/idle-queue/done/9b0-tb2-anchor-pass.sh" ] && [ ! -f "$H/idle-queue/9b0-tb2-anchor-pass.sh" ]; then
    [ "$(python3 "$F/tb2_next.py" "$F" 100000 --count 2>/dev/null)" = 0 ] && break
  fi
  sleep 300
done
say "screening ended and the chain is done. step 2: wait for the drain, bake late qualifiers"
while tmux has-session -t =idleq 2>/dev/null; do sleep 60; done
BAKE_P=2 bash "$L/bake/bake.sh" --qualifying >> "$LOG" 2>&1 || fail "late bake rc=$?"
python3 "$L/make_plan.py" "$L" "$F" | tee -a "$LOG" || fail "make_plan"
Q=$(python3 -c "import json;print(' '.join(json.load(open('$L/plan.json'))['tasks']))")
python3 "$L/harness/make_tasks.py" "$F" "$L" $Q > "$L/make_tasks.final.log" 2>&1 || fail "make_tasks"; cat "$L/make_tasks.final.log" >> "$LOG"
grep -q "^SKIP" "$L/make_tasks.final.log" 2>/dev/null && fail "a planned task is not baked"
say "step 3: fill and freeze PREREG"
N=$(python3 -c "import json;print(len(json.load(open('$L/plan.json'))['tasks']))")
TK=$(python3 -c "import json;p=json.load(open('$L/plan.json'));print(len(p['tasks'])*p['passes']*len(p['rungs']))")
W=$(python3 -c "import json;print(json.load(open('$L/plan.json'))['screening_status_written'])")
sed -e "s/@Q@/$N/g" -e "s/@TAKES@/$TK/g" -e "s/@WRITTEN@/$W/g" -e "s/@FROZEN_AT@/$(date '+%F %H:%M %Z')/g" "$L/PREREG.tmpl.md" > "$L/PREREG.md"
grep -q "@[A-Z_]*@" "$L/PREREG.md" && fail "unfilled placeholder in PREREG.md"
( cd "$L" && sha256sum PREREG.md plan.json task_table.json ladder_next.py ladder_take.py ladder_analyse.py harness/tb2l_hermes_agent.py tasks/MANIFEST.json bake/bake_status.json > FROZEN.sha256 )
say "frozen: $(md5sum "$L/FROZEN.sha256" | cut -c1-12), $N tasks, $TK takes"
say "step 4: enqueue"
cp "$L/$ITEM.sh" "$H/voxel-stage/$ITEM.sh"
( DRYRUN=1 bash "$H/voxel-stage/$ITEM.sh" ) > "$L/dryrun-staging.log" 2>&1; grep -q "preflight green" "$L/dryrun-staging.log" || fail "staging DRYRUN not green: $(grep FAIL "$L/dryrun-staging.log" | head -3 | tr '\n' ' ')"
cp "$H/voxel-stage/$ITEM.sh" "$H/idle-queue/.$ITEM.sh.tmp" && mv "$H/idle-queue/.$ITEM.sh.tmp" "$H/idle-queue/$ITEM.sh"
( DRYRUN=1 bash "$H/idle-queue/$ITEM.sh" ) > "$L/dryrun-queued.log" 2>&1
if grep -q "preflight green" "$L/dryrun-queued.log"; then say "ENQUEUED $ITEM (md5 $(md5sum "$H/idle-queue/$ITEM.sh" | cut -c1-12)); the next runner fire starts it"; date -Is > "$L/GATE-DONE"
else mv "$H/idle-queue/$ITEM.sh" "$H/voxel-stage/$ITEM.sh.not-green"; fail "in-place DRYRUN not green, moved back"; fi

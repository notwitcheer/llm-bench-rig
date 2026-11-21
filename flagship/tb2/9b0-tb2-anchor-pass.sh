#!/bin/bash
# 9b0-tb2-anchor-pass.sh: idle-queue item, pilot of the flagship "quant tax on agent work" (screening pass).
# PROTECTS: flagship quant-tax-agents (pilot, screening pass)
# SERVES: flagship quant-tax-agents
# REVIEWED by mercury 2026-11-14 (item, tb2_next.py, PREREG amended before any counted take; see the status note).
# WHAT: one full pass of Terminal-Bench 2.0 (built tasks only) with Harbor 0.25.0 + Hermes (tb2_hermes_agent: stock prompt, version-probe fix), anchor UD-Q6_K under the 92b regime. Pass 1 = every built task once, agent timeout ascending; passes 2 and 3 are extension legs. Resumable per task-take. exit 3 at the hard stop or while takes remain.
# PRE-REGISTRATION: PREREG.md + FROZEN.sha256 in ~/flagship/tb2 (the PLAN phase refuses on a mismatch). Verdict words: VIABLE / NOT VIABLE / HARNESS (harness-null > 10 % of takes).
# SMOKE GATE: refuses unless ~/flagship/tb2/smoke-result.json says pass true (DRYRUN reports it, does not fail on it).
# EV: private (projected post angle and reach bracket live in the ops vault status note)
# MOJO: none (the flagship's instrument, not a post; no clip in this item)
set -uo pipefail
NL_TAG=9b0
F=$HOME/flagship/tb2; H=$HOME/esoteric/websitebench/venv/bin/harbor
SRV=$HOME/llama.cpp-moecache/build/bin/llama-server
MODEL=$HOME/models/qwen38-27b-ud/Qwen3.8-27B-UD-Q6_K.gguf; MODEL_BYTES=21980441504
GW=172.17.0.1; LPORT=8305; PPORT=8306
RB_MSG="Thinking budget reached. Stop planning and write the files now with your tools; refine in later turns."
MANIFEST=$F/runs/9b0-manifest.json; export MANIFEST
. /home/witcheer/night-lib.sh
RUNS=$F/runs/pass; mkdir -p "$RUNS"
SUMMARY=$F/runs/9b0-status.json
[ "${DRYRUN:-0}" = 1 ] || [ "${NL_HARD_STOP_EPOCH:-0}" -gt "$(date +%s)" ] || { echo "NL_HARD_STOP_EPOCH missing or past: refuse"; exit 2; }
HARD=${NL_HARD_STOP_EPOCH:-$(( $(date +%s) + 3600 ))}

# ---- PLAN phase ----
nl_check_path "$SRV" "$MODEL" "$H" "$F/PREREG.md" "$F/FROZEN.sha256" "$F/image_status.json" "$F/harness/tb2_hermes_agent.py" "$F/harness/wb_proxy.py" "$F/tb2_take.py" "$F/tb2_summary.py"
[ "$(stat -c %s "$MODEL" 2>/dev/null)" = "$MODEL_BYTES" ] && nl_ok "anchor size $MODEL_BYTES" || nl_fail "anchor size != $MODEL_BYTES"
( cd "$F" && sha256sum -c --quiet FROZEN.sha256 ) && nl_ok "PREREG/FROZEN hashes match" || nl_fail "FROZEN mismatch: the pre-registration changed: refuse"
# smoke gate: an unsmoked item never runs counted takes
SMOKE_OK=$(/usr/bin/python3 -c "import json;print(json.load(open('$F/smoke-result.json')).get('pass'))" 2>/dev/null || echo missing)
if [ "$SMOKE_OK" = True ]; then nl_ok "smoke gate: smoke-result.json pass=true"; else nl_fail "smoke gate: smoke-result.json pass=$SMOKE_OK (smoke owed or failed): refuse"; fi
nl_check_disk 105
IFREE=$(df -i /tmp 2>/dev/null | tail -1 | awk '{print $4}' | tr -dc 0-9); [ "${IFREE:-0}" -ge 200000 ] && nl_ok "/tmp inodes free ${IFREE}" || nl_fail "/tmp inodes free ${IFREE:-?} under 200000"
HELPL=$($SRV --help 2>&1 || true)
for f in --jinja --parallel --ctx-size --alias --n-gpu-layers --flash-attn --cache-type-k --cache-type-v --metrics --reasoning-budget --reasoning-budget-message; do case "$HELPL" in *"$f"*) ;; *) nl_fail "llama-server flag $f absent";; esac; done
docker info >/dev/null 2>&1 && nl_ok "docker answers" || nl_fail "docker does not answer"
N1=$(/usr/bin/python3 -c "import json;print(sum(1 for r in json.load(open('$F/image_status.json')) if r['status']=='BUILT'))" 2>/dev/null || echo 0); export NTASKS_BUILT=$N1
nl_say "  built tasks now: $N1 (re-read before each take; newly built tasks join); pending takes: $(/usr/bin/python3 "$F/tb2_next.py" "$F" 100000 --count 2>/dev/null || echo unreadable)"
nl_say "  regime: anchor UD-Q6_K, llama.cpp cf34d3113, ctx 131072, KV q8_0, parallel 1, flash-attn, jinja, metrics, no speculative drafting, temp 1.0 top-p 0.95 top-k 20 min-p 0.0, reasoning-budget 16384 + series message, ngl 99; Harbor 0.25.0 hermes v0.22.7 (tb2_hermes_agent)"
nl_say "  hard stop $(date -d @$HARD '+%a %H:%M CET') (NL_HARD_STOP_EPOCH), each take needs agent+verifier+5 min"
[ "$NL_FAIL" = 0 ] && nl_say "preflight green" || nl_say "  PLAN: preflight issues above (a DRYRUN still exits 0)"
if [ "${DRYRUN:-0}" = 1 ]; then
  nl_say "DRYRUN: exiting before any GPU work"; exit 0
fi
[ "$NL_FAIL" = 0 ] || { nl_say "ABORT: preflight failed, nothing runs"; exit 2; }

# ---- take loop: one llama-server for the whole leg, Donald drained once and restored by the EXIT trap ----
DRAINED=0; SP=""; PP=""
finish() {
  [ -n "$PP" ] && kill "$PP" 2>/dev/null
  [ -n "$SP" ] && { kill -TERM "$SP" 2>/dev/null; sleep 3; kill -KILL "$SP" 2>/dev/null; }
  docker ps -q --filter name=__ 2>/dev/null | xargs -r docker rm -f >/dev/null 2>&1
  if [ "$DRAINED" = 1 ]; then sudo -n systemctl start llama-server.service; for i in $(seq 1 60); do DH=$(curl -s -m 5 localhost:8090/health || true); [[ ${DH,,} == *ok* ]] && { nl_say "Donald healthy again"; break; }; sleep 5; done; fi
}
trap finish EXIT
exec 9>/home/witcheer/.gpu-smoke.lock
flock -n 9 || { nl_say "gpu lock held: exit 3, resumable"; exit 3; }
dtree() { local p=$1 c; echo "$p"; for c in $(pgrep -P "$p" 2>/dev/null); do dtree "$c"; done; }
DP=$(dtree "$(systemctl show -p MainPID --value llama-server.service)" | tr '\n' ' ')
for gp in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do case " $DP " in *" $gp "*) ;; *) nl_say "foreign GPU pid $gp: exit 3, resumable"; exit 3;; esac; done
# other GPU sessions block; idleq is NOT in this list: the drain runs this item inside the idleq session
for s in $(tmux ls -F '#{session_name}' 2>/dev/null); do case "$s" in tb2-smoke|vx-*|night*|flint*|prz*|hm*) nl_say "tmux $s live: exit 3, resumable"; exit 3;; esac; done

left_min() { echo $(( (HARD - $(date +%s)) / 60 )); }
srv_ok() { local h; h=$(curl -s -m 5 http://127.0.0.1:$LPORT/health || true); [[ ${h,,} == *ok* ]]; }
start_server() {
  [ -n "$SP" ] && { kill -TERM "$SP" 2>/dev/null; sleep 3; kill -KILL "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; SP=""; }
  for i in $(seq 1 60); do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '); [ "${v:-9999}" -lt 1024 ] && break; sleep 2; done
  "$SRV" --model "$MODEL" --host 127.0.0.1 --port $LPORT --n-gpu-layers 99 --ctx-size 131072 --parallel 1 --flash-attn on --jinja --metrics \
    --cache-type-k q8_0 --cache-type-v q8_0 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --alias qwen38-27b \
    --reasoning-budget 16384 --reasoning-budget-message "$RB_MSG" >> "$F/runs/pass/server-leg.log" 2>&1 &
  SP=$!
  for i in $(seq 1 240); do srv_ok && return 0; kill -0 "$SP" 2>/dev/null || return 1; sleep 2; done
  return 1
}
next_take() {  # prints the next take or nothing; exit 4 from tb2_next = unreadable state, retried
  local out rc n
  for n in 1 2 3 4 5 6; do
    out=$(/usr/bin/python3 "$F/tb2_next.py" "$F" "$1"); rc=$?
    [ "$rc" = 0 ] && { echo "$out"; return 0; }
    sleep 10
  done
  return 4
}
NTAKE=0; HSTREAK=0; SRV_RESTARTS=0
while :; do
  NXT=$(next_take "$(left_min)"); NRC=$?
  [ "$NRC" = 0 ] || { nl_say "state files unreadable after 6 tries: exit 3, resumable (harness note)"; exit 3; }
  [ -n "$NXT" ] || { nl_say "no take fits in $(left_min) min, or none remain"; break; }
  read -r PASS TASK AT VT <<< "$NXT"
  TD=$F/runs/pass$PASS/$TASK
  if [ "$DRAINED" = 0 ]; then
    nl_donald_stop; DRAINED=1; nl_mark drain done stopped
    start_server || { nl_say "server never healthy: exit 1"; exit 1; }
    nl_say "server healthy: leg starts"
  elif ! srv_ok; then
    SRV_RESTARTS=$((SRV_RESTARTS+1))
    [ "$SRV_RESTARTS" -le 3 ] || { nl_say "llama-server died 4 times in this leg: exit 3 (harness note, nothing marked)"; exit 3; }
    nl_say "llama-server not healthy before take $PASS/$TASK: restart $SRV_RESTARTS"
    start_server || { nl_say "server did not come back: exit 3 (harness note, nothing marked)"; exit 3; }
  fi
  # discard an interrupted take (no take.json): re-run it
  [ -d "$TD" ] && [ ! -f "$TD/take.json" ] && { nl_say "  discard interrupted take $PASS/$TASK"; rm -rf "$TD"; }
  mkdir -p "$TD/hud"
  nl_say "take pass$PASS $TASK agent=${AT}s verifier=${VT}s (left $(left_min) min)"
  WB_BIND=$GW WB_HOLD_S=240 WB_STATIC_PROPS=131072 WB_ALIAS=qwen38-27b /usr/bin/python3 "$F/harness/wb_proxy.py" http://127.0.0.1:$LPORT $PPORT "$TD/hud" --agents a > "$TD/hud/proxy.log" 2>&1 &
  PP=$!; sleep 2
  ENVH="--allow-environment-host raw.githubusercontent.com --allow-environment-host github.com --allow-environment-host *.githubusercontent.com --allow-environment-host hermes-assets.nousresearch.com --allow-environment-host nodejs.org --allow-environment-host registry.npmjs.org --allow-environment-host pypi.org --allow-environment-host files.pythonhosted.org --allow-environment-host snapshot.debian.org --allow-environment-host deb.debian.org --allow-environment-host astral.sh --allow-environment-host *.astral.sh"
  VERH="--allow-verifier-host github.com --allow-verifier-host astral.sh --allow-verifier-host *.astral.sh --allow-verifier-host *.githubusercontent.com --allow-verifier-host raw.githubusercontent.com --allow-verifier-host pypi.org --allow-verifier-host files.pythonhosted.org --allow-verifier-host deb.debian.org --allow-verifier-host snapshot.debian.org"
  ( cd "$F" && PATH=$HOME/esoteric/websitebench/venv/bin:$PATH PYTHONPATH=$F/harness WB_KEY=local-key timeout $(( AT + VT + 1500 )) "$H" run -p "$F/tasks/$TASK" \
      --agent-import-path tb2_hermes_agent:Tb2Hermes -m openai/qwen38-27b --base-url http://$GW:$PPORT/v1 --api-format openai_chat_completions --api-key-name WB_KEY \
      --ak version=v0.22.7 --ak max_turns=1000 --ak disable_web_search=true --agent-timeout-multiplier 1.0 --verifier-timeout-multiplier 1.0 \
      --jobs-dir "$TD/jobs" --job-name run -n 1 -k 1 --yes --allow-agent-host $GW $ENVH $VERH > "$TD/harbor.log" 2>&1 )
  HRC=$?
  kill "$PP" 2>/dev/null; wait "$PP" 2>/dev/null; PP=""
  CLS=$(/usr/bin/python3 "$F/tb2_take.py" "$TD" "$TASK" "$AT" "$VT" 2>/dev/null) || CLS='{"class":"HARNESS","note":"classifier error"}'
  [ -f "$TD/take.json" ] || echo "{\"task\":\"$TASK\",\"class\":\"HARNESS\",\"note\":\"no take.json after harbor rc=$HRC\"}" > "$TD/take.json"
  nl_say "  $PASS/$TASK: $(echo "$CLS" | cut -c1-300)"
  # a HARNESS take is archived (still counted by the summary) so tb2_next.py retries the task once in this pass
  if [[ "$(tr -d ' \n' < "$TD/take.json")" == *'"class":"HARNESS"'* ]]; then
    mv "$TD" "$TD.harness-$(date +%s)"; HSTREAK=$((HSTREAK+1))
  else HSTREAK=0; fi
  nl_mark "pass$PASS" running "$TASK ${NTAKE}"
  /usr/bin/python3 "$F/tb2_summary.py" "$F/runs" >/dev/null 2>&1
  NTAKE=$((NTAKE+1))
  [ "$HSTREAK" -lt 3 ] || { nl_say "3 harness-null takes in a row: stopping the leg, exit 3 (fix the harness before more takes)"; exit 3; }
  [ "$(left_min)" -gt 0 ] || { nl_say "hard stop reached: exit 3, resumable"; exit 3; }
done
nl_say "leg ended: $NTAKE take(s) this leg"
/usr/bin/python3 "$F/tb2_summary.py" "$F/runs" | tee -a "$F/runs/9b0-leg.log"
REM=$(/usr/bin/python3 "$F/tb2_next.py" "$F" 100000 --count 2>/dev/null || echo 1)
[ "${REM:-1}" = 0 ] || { nl_say "takes remain ($REM): exit 3 (resumable)"; exit 3; }
exit 0

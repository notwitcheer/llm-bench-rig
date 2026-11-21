#!/bin/bash
# tb2-smoke.sh (9b0): unattended smoke, never counted, slug tb2-smoke-*. ONE built task through Tb2Hermes (version-probe fix),
# the anchor UD-Q6_K under the 92b regime, counting proxy in front. Hard wall 40 min. Writes ~/flagship/tb2/smoke-result.json.
# DRY=1: checks every path and binary and the result writer on fake inputs; touches neither the card nor Donald.
set -uo pipefail
NL_TAG=tb2smoke
export MANIFEST=$HOME/flagship/tb2/runs/tb2-smoke-manifest.json
F=$HOME/flagship/tb2; H=$HOME/esoteric/websitebench/venv/bin/harbor
SRV=$HOME/llama.cpp-moecache/build/bin/llama-server
MODEL=$HOME/models/qwen38-27b-ud/Qwen3.8-27B-UD-Q6_K.gguf; MODEL_BYTES=21980441504
GW=172.17.0.1; LPORT=8305; PPORT=8306
TASK=${SMOKE_TASK:-modernize-scientific-stack}
RUN=$F/runs/tb2-smoke-$TASK; OUT=$F/smoke-result.json
DRY=${DRY:-0}; [ "$DRY" = 1 ] && { RUN=$F/runs/tb2-smoke-dry; OUT=$F/smoke-result.dry.json; }
WALL_S=2400
RB_MSG="Thinking budget reached. Stop planning and write the files now with your tools; refine in later turns."
. /home/witcheer/night-lib.sh

# ---- preflight (both modes) ----
nl_check_path "$SRV" "$MODEL" "$H" "$F/smoke-tasks/$TASK/task.toml" "$F/harness/wb_hermes_agent.py" "$F/harness/wb_proxy.py" "$F/tb2_smoke_result.py"
[ "$(stat -c %s "$MODEL" 2>/dev/null)" = "$MODEL_BYTES" ] && nl_ok "anchor size $MODEL_BYTES" || nl_fail "anchor size != $MODEL_BYTES (download not finished?)"
HELPL=$($SRV --help 2>&1 || true)
for f in --jinja --parallel --ctx-size --alias --n-gpu-layers --flash-attn --cache-type-k --cache-type-v --metrics --reasoning-budget --reasoning-budget-message --temp --top-k --min-p; do
  case "$HELPL" in *"$f"*) ;; *) nl_fail "llama-server flag $f absent from this build";; esac; done
HV=$($H --version 2>&1 | tail -1 || true); case "$HV" in 0.25.0*) nl_ok "harbor $HV";; *) nl_fail "harbor version '$HV' != 0.25.0";; esac
docker info >/dev/null 2>&1 && nl_ok "docker answers" || nl_fail "docker does not answer"
D0=$(ip addr show docker0 2>/dev/null || true); [[ $D0 == *"inet $GW/"* ]] && nl_ok "docker bridge $GW" || nl_fail "docker0 has no $GW"
for p in $LPORT $PPORT; do PS=$(ss -ltnH "sport = :$p" 2>/dev/null || true); [ -z "$PS" ] || nl_fail "port $p in use"; done
DF=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ "${DF:-0}" -ge 105 ] && nl_ok "disk ${DF}G free" || nl_fail "disk ${DF}G under 105 G"

if [ "$DRY" = 1 ]; then
  # result writer on fake inputs: one request, one tool row, one verifier reward
  FK=$F/runs/tb2-smoke-dry-fake; rm -rf "$FK"; mkdir -p "$FK/hud" "$FK/jobs/smoke/t1/artifacts/tmp/hermes"
  echo '{"path":"/v1/chat/completions","status":200,"predicted_n":120,"prompt_n":900}' > "$FK/hud/requests.jsonl"
  echo '{"verifier_result":{"rewards":{"reward":0.0}},"agent_execution":{"started_at":"2026-11-14T08:00:00Z","finished_at":"2026-11-14T08:07:30Z"}}' > "$FK/jobs/smoke/t1/result.json"
  /usr/bin/python3 -c "import sqlite3,sys;c=sqlite3.connect(sys.argv[1]);c.execute('create table messages(role text)');c.execute(\"insert into messages values('tool')\");c.commit()" "$FK/jobs/smoke/t1/artifacts/tmp/hermes/state.db"
  /usr/bin/python3 "$F/tb2_smoke_result.py" "$FK" 0 1 7.5 "$OUT.fake" >/dev/null; FR=$?
  [ "$FR" = 0 ] && nl_ok "writer: fake pass case gives pass=true (exit 0)" || nl_fail "writer: fake pass case exit $FR"
  nl_say "DRY: planned run dir $RUN, result $OUT; NO card, NO drain, NO harbor"
  [ "$NL_FAIL" = 0 ] && { nl_say "DRY green"; exit 0; } || { nl_say "DRY: preflight failed"; exit 2; }
fi
[ "$NL_FAIL" = 0 ] || { nl_say "ABORT: preflight failed, nothing runs"; exit 2; }

# ---- refuse if another workload owns the card (rule 3) ----
for s in $(tmux ls -F '#{session_name}' 2>/dev/null); do case "$s" in idleq|vx-*|night*|flint*|prz*|hm*) nl_say "tmux $s live: refuse (exit 2)"; exit 2;; esac; done
dtree() { local p=$1 c; echo "$p"; for c in $(pgrep -P "$p" 2>/dev/null); do dtree "$c"; done; }
DP=$(dtree "$(systemctl show -p MainPID --value llama-server.service)" | tr '\n' ' ')
for gp in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do case " $DP " in *" $gp "*) ;; *) nl_say "foreign GPU pid $gp: refuse (exit 2)"; exit 2;; esac; done

# a previous smoke leaves its Harbor job dir behind, and Harbor refuses to resume it with a new config (14:29 smoke, rc=1): move it aside, never delete
[ -e "$RUN" ] && mv "$RUN" "$RUN.prev-$(date +%s)"
mkdir -p "$RUN/hud"; rm -f "$OUT"
exec 9>/home/witcheer/.gpu-smoke.lock
flock -n 9 || { nl_say "gpu lock held: refuse (exit 2)"; exit 2; }
DRAINED=0; SP=""; PP=""; T0=$(date +%s)
finish() {
  [ -n "$PP" ] && kill "$PP" 2>/dev/null
  [ -n "$SP" ] && { kill -TERM "$SP" 2>/dev/null; sleep 3; kill -KILL "$SP" 2>/dev/null; }
  docker ps -q --filter name=modernize 2>/dev/null | xargs -r docker rm -f >/dev/null 2>&1
  if [ "$DRAINED" = 1 ]; then sudo -n systemctl start llama-server.service; for i in $(seq 1 60); do curl -s -m 5 localhost:8090/health | grep -qi ok && { nl_say "Donald healthy again"; break; }; sleep 5; done; fi
}
trap finish EXIT
nl_donald_stop; DRAINED=1; nl_mark drain done stopped
for i in $(seq 1 60); do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '); [ "${v:-9999}" -lt 1024 ] && break; sleep 2; done

"$SRV" --model "$MODEL" --host 127.0.0.1 --port $LPORT --n-gpu-layers 99 --ctx-size 131072 --parallel 1 --flash-attn on --jinja --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --alias qwen38-27b \
  --reasoning-budget 16384 --reasoning-budget-message "$RB_MSG" > "$RUN/server.log" 2>&1 &
SP=$!
# WAIT for health before harbor starts (the first smoke lost this race)
SRV_OK=0
for i in $(seq 1 240); do H8=$(curl -s -m 3 http://127.0.0.1:$LPORT/health || true); [[ ${H8,,} == *ok* ]] && { SRV_OK=1; break; }; kill -0 "$SP" 2>/dev/null || break; sleep 2; done
if [ "$SRV_OK" != 1 ]; then nl_say "server never healthy"; /usr/bin/python3 "$F/tb2_smoke_result.py" "$RUN" none 0 0 "$OUT" "server never healthy" >/dev/null; exit 1; fi
nl_say "server healthy after $(( $(date +%s)-T0 )) s"

WB_BIND=$GW WB_HOLD_S=240 WB_STATIC_PROPS=131072 WB_ALIAS=qwen38-27b /usr/bin/python3 "$F/harness/wb_proxy.py" http://127.0.0.1:$LPORT $PPORT "$RUN/hud" --agents a > "$RUN/hud/proxy.log" 2>&1 &
PP=$!; sleep 2
ENVH="--allow-environment-host raw.githubusercontent.com --allow-environment-host github.com --allow-environment-host *.githubusercontent.com --allow-environment-host hermes-assets.nousresearch.com --allow-environment-host nodejs.org --allow-environment-host registry.npmjs.org --allow-environment-host pypi.org --allow-environment-host files.pythonhosted.org --allow-environment-host snapshot.debian.org --allow-environment-host deb.debian.org --allow-environment-host astral.sh --allow-environment-host *.astral.sh"
VERH="--allow-verifier-host github.com --allow-verifier-host astral.sh --allow-verifier-host *.astral.sh --allow-verifier-host *.githubusercontent.com --allow-verifier-host raw.githubusercontent.com --allow-verifier-host pypi.org --allow-verifier-host files.pythonhosted.org --allow-verifier-host deb.debian.org --allow-verifier-host snapshot.debian.org"
HT0=$(date +%s)
( cd "$F" && PATH=$HOME/esoteric/websitebench/venv/bin:$PATH PYTHONPATH=$F/harness WB_KEY=local-key WB_WALL_MIN=40 WB_STUB_MIN=20 timeout $WALL_S "$H" run -p "$F/smoke-tasks/$TASK" \
  --agent-import-path tb2_hermes_agent:Tb2Hermes -m openai/qwen38-27b --base-url http://$GW:$PPORT/v1 --api-format openai_chat_completions --api-key-name WB_KEY \
  --ak version=v0.22.7 --ak max_turns=1000 --ak disable_web_search=true --agent-timeout-multiplier 1.0 \
  --jobs-dir "$RUN/jobs" --job-name smoke -n 1 -k 1 --yes --allow-agent-host $GW $ENVH $VERH > "$RUN/harbor.log" 2>&1 )
HRC=$?; MIN=$(( ($(date +%s)-HT0)/60 ))
kill "$PP" 2>/dev/null; PP=""
kill -TERM "$SP" 2>/dev/null; sleep 3; kill -KILL "$SP" 2>/dev/null; SP=""
/usr/bin/python3 "$F/tb2_smoke_result.py" "$RUN" "$HRC" "$SRV_OK" "$MIN" "$OUT" "harbor rc=$HRC"; RC=$?
nl_mark harbor "$([ $RC = 0 ] && echo pass || echo fail)" "rc=$HRC minutes=$MIN"
exit $RC

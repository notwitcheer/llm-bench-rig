#!/bin/bash
# 9b1-tb2-ladder.sh: idle-queue item, the flagship ladder "quant tax on agent work" (counted takes).
# WHAT: six unsloth UD rungs of Qwen3.8-27B (22.0 -> 6.7 GB) x the anchor-solvable Terminal-Bench 2.0 subset x 3 passes, Harbor 0.25.0 + Hermes Agent
#   v0.22.7 pre-installed in each task image (tb2l_hermes_agent), the pilot's regime on every rung. order = ladder_next.py (chunks of 7 tasks, rung order
#   rotated per chunk). resumable per take: exit 3 at the hard stop or while takes remain, exit 0 when every planned take is settled.
# PRE-REGISTRATION: PREREG.md + FROZEN.sha256 in ~/flagship/tb2-ladder (the PLAN phase refuses on a mismatch). Verdicts per rung: HOLDS / FALLS BEHIND /
#   INCONCLUSIVE / HARNESS (ladder_analyse.py).
# SMOKE: when smoke-result.json is missing, the first leg runs ONE uncounted take (smallest rung UD-IQ1_M, fix-git) through this exact code path into
#   smoke-runs/ and continues with counted takes only if it passes (model reached, a tool call, a verifier reward, agent setup under 1 min, no BAKE-MISS).
set -uo pipefail
NL_TAG=9b1
L=${LADDER_DIR:-$HOME/flagship/tb2-ladder}; F=$HOME/flagship/tb2; H=$HOME/esoteric/websitebench/venv/bin/harbor
SRV=$HOME/llama.cpp-moecache/build/bin/llama-server
GW=172.17.0.1; LPORT=8305; PPORT=8306
RB_MSG="Thinking budget reached. Stop planning and write the files now with your tools; refine in later turns."
MANIFEST=$L/runs/9b1-manifest.json; export MANIFEST
. /home/witcheer/night-lib.sh
mkdir -p "$L/runs"
[ "${DRYRUN:-0}" = 1 ] || [ "${NL_HARD_STOP_EPOCH:-0}" -gt "$(date +%s)" ] || { echo "NL_HARD_STOP_EPOCH missing or past: refuse"; exit 2; }
HARD=${NL_HARD_STOP_EPOCH:-$(( $(date +%s) + 3600 ))}

# ---- PLAN phase ----
nl_check_path "$SRV" "$H" "$L/PREREG.md" "$L/FROZEN.sha256" "$L/plan.json" "$L/task_table.json" "$L/ladder_next.py" "$L/ladder_take.py" "$L/ladder_analyse.py" \
  "$L/harness/tb2l_hermes_agent.py" "$F/harness/tb2_hermes_agent.py" "$F/harness/wb_proxy.py" "$L/bake/bake_status.json" "$L/tasks/MANIFEST.json"
( cd "$L" && sha256sum -c --quiet FROZEN.sha256 ) && nl_ok "PREREG/FROZEN hashes match" || nl_fail "FROZEN mismatch: the pre-registration changed: refuse"
RCHK=$(/usr/bin/python3 - "$L" <<'PY'
import json, os, sys, subprocess
L = sys.argv[1]; p = json.load(open(os.path.join(L, "plan.json"))); bad = []
for r in p["rungs"]:
    s = os.path.getsize(r["gguf"]) if os.path.exists(r["gguf"]) else -1
    if s != r["bytes"]: bad.append("rung %s size %d != %d" % (r["name"], s, r["bytes"]))
baked = {b["task"]: b for b in json.load(open(os.path.join(L, "bake", "bake_status.json"))) if b["status"] == "BAKED"}
for t in p["tasks"]:
    if t not in baked: bad.append("task %s not baked" % t); continue
    if subprocess.run(["docker", "image", "inspect", baked[t]["image"]], capture_output=True).returncode: bad.append("image missing " + baked[t]["image"])
    if not os.path.exists(os.path.join(L, "tasks", t, "task.toml")): bad.append("task dir missing " + t)
print("OK %d rungs, %d tasks" % (len(p["rungs"]), len(p["tasks"])) if not bad else "BAD " + "; ".join(bad[:6]))
PY
)
case "$RCHK" in OK*) nl_ok "$RCHK (rung bytes, baked images, task dirs)";; *) nl_fail "$RCHK";; esac
nl_check_disk 105
IFREE=$(df -i /tmp 2>/dev/null | tail -1 | awk '{print $4}' | tr -dc 0-9); [ "${IFREE:-0}" -ge 200000 ] && nl_ok "/tmp inodes free ${IFREE}" || nl_fail "/tmp inodes free ${IFREE:-?} under 200000"
HELPL=$($SRV --help 2>&1 || true)
for f in --jinja --parallel --ctx-size --alias --n-gpu-layers --flash-attn --cache-type-k --cache-type-v --metrics --reasoning-budget --reasoning-budget-message; do case "$HELPL" in *"$f"*) ;; *) nl_fail "llama-server flag $f absent";; esac; done
docker info >/dev/null 2>&1 && nl_ok "docker answers" || nl_fail "docker does not answer"
PROOF=$(/usr/bin/python3 -c "import json;print(json.load(open('$L/proof/proof-result.json')).get('pass'))" 2>/dev/null || echo missing)
[ "$PROOF" = True ] && nl_ok "CPU proof of the baked agent: pass" || nl_fail "CPU proof of the baked agent: $PROOF"
SMOKE_OK=$(/usr/bin/python3 -c "import json;print(json.load(open('$L/smoke-result.json')).get('pass'))" 2>/dev/null || echo missing)
case "$SMOKE_OK" in True) nl_ok "smoke: pass";; missing) nl_say "  smoke owed: the first take of this leg is the uncounted smoke";; *) nl_fail "smoke-result.json pass=$SMOKE_OK: refuse (diagnose, then remove smoke-result.json to re-smoke)";; esac
nl_say "  pending takes: $(/usr/bin/python3 "$L/ladder_next.py" "$L" 100000 --count 2>/dev/null || echo unreadable)"
nl_say "  regime: llama.cpp cf34d3113, ctx 131072, KV q8_0, parallel 1, flash-attn, jinja, metrics, no speculative drafting, temp 1.0 top-p 0.95 top-k 20 min-p 0.0, reasoning-budget 16384 + series message, ngl 99; Harbor 0.25.0, Hermes Agent v0.22.7 pre-installed (tb2l_hermes_agent)"
nl_say "  hard stop $(date -d @$HARD '+%a %H:%M CET') (NL_HARD_STOP_EPOCH), each take needs agent+verifier+5 min (+3 on a rung switch)"
[ "$NL_FAIL" = 0 ] && nl_say "preflight green" || nl_say "  PLAN: preflight issues above (a DRYRUN still exits 0)"
if [ "${DRYRUN:-0}" = 1 ]; then nl_say "DRYRUN: exiting before any GPU work"; exit 0; fi
[ "$NL_FAIL" = 0 ] || { nl_say "ABORT: preflight failed, nothing runs"; exit 2; }

# ---- take loop: Donald drained once, one llama-server at a time (restarted on a rung switch), restored by the EXIT trap ----
DRAINED=0; SP=""; PP=""; CUR=""
finish() {
  [ -n "$PP" ] && kill "$PP" 2>/dev/null
  [ -n "$SP" ] && { kill -TERM "$SP" 2>/dev/null; sleep 3; kill -KILL "$SP" 2>/dev/null; }
  rm -f "$L/runs/server-rung"
  docker ps -q --filter name=__ 2>/dev/null | xargs -r docker rm -f >/dev/null 2>&1
  if [ "$DRAINED" = 1 ]; then sudo -n systemctl start llama-server.service; for i in $(seq 1 60); do DH=$(curl -s -m 5 localhost:8090/health || true); [[ ${DH,,} == *ok* ]] && { nl_say "Donald healthy again"; break; }; sleep 5; done; fi
}
trap finish EXIT
exec 9>/home/witcheer/.gpu-smoke.lock
flock -n 9 || { nl_say "gpu lock held: exit 3, resumable"; exit 3; }
dtree() { local p=$1 c; echo "$p"; for c in $(pgrep -P "$p" 2>/dev/null); do dtree "$c"; done; }
DP=$(dtree "$(systemctl show -p MainPID --value llama-server.service)" | tr '\n' ' ')
for gp in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do case " $DP " in *" $gp "*) ;; *) nl_say "foreign GPU pid $gp: exit 3, resumable"; exit 3;; esac; done
for s in $(tmux ls -F '#{session_name}' 2>/dev/null); do case "$s" in tb2-smoke|vx-*|night*|flint*|prz*|hm*) nl_say "tmux $s live: exit 3, resumable"; exit 3;; esac; done
rm -f "$L/runs/server-rung"

left_min() { echo $(( (HARD - $(date +%s)) / 60 )); }
srv_ok() { local h; h=$(curl -s -m 5 http://127.0.0.1:$LPORT/health || true); [[ ${h,,} == *ok* ]]; }
start_server() {  # <gguf>
  [ -n "$SP" ] && { kill -TERM "$SP" 2>/dev/null; sleep 3; kill -KILL "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; SP=""; }
  rm -f "$L/runs/server-rung"
  for i in $(seq 1 60); do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '); [ "${v:-9999}" -lt 1024 ] && break; sleep 2; done
  "$SRV" --model "$1" --host 127.0.0.1 --port $LPORT --n-gpu-layers 99 --ctx-size 131072 --parallel 1 --flash-attn on --jinja --metrics \
    --cache-type-k q8_0 --cache-type-v q8_0 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --alias qwen38-27b \
    --reasoning-budget 16384 --reasoning-budget-message "$RB_MSG" >> "$L/runs/server-leg.log" 2>&1 &
  SP=$!
  for i in $(seq 1 240); do srv_ok && return 0; kill -0 "$SP" 2>/dev/null || return 1; sleep 2; done
  return 1
}
next_take() {
  local out rc n
  for n in 1 2 3 4 5 6; do out=$(/usr/bin/python3 "$L/ladder_next.py" "$L" "$1"); rc=$?; [ "$rc" = 0 ] && { echo "$out"; return 0; }; sleep 10; done
  return 4
}
ENVH="--allow-environment-host raw.githubusercontent.com --allow-environment-host github.com --allow-environment-host *.githubusercontent.com --allow-environment-host hermes-assets.nousresearch.com --allow-environment-host nodejs.org --allow-environment-host registry.npmjs.org --allow-environment-host pypi.org --allow-environment-host files.pythonhosted.org --allow-environment-host snapshot.debian.org --allow-environment-host deb.debian.org --allow-environment-host astral.sh --allow-environment-host *.astral.sh"
VERH="--allow-verifier-host github.com --allow-verifier-host astral.sh --allow-verifier-host *.astral.sh --allow-verifier-host *.githubusercontent.com --allow-verifier-host raw.githubusercontent.com --allow-verifier-host pypi.org --allow-verifier-host files.pythonhosted.org --allow-verifier-host deb.debian.org --allow-verifier-host snapshot.debian.org"
one_take() {  # <rung> <pass> <task> <agent_s> <verifier_s> <gguf> <take_dir>  -> prints the classifier line
  local RUNG=$1 PASS=$2 TASK=$3 AT=$4 VT=$5 GGUF=$6 TD=$7 HRC
  if [ "$DRAINED" = 0 ]; then nl_donald_stop; DRAINED=1; nl_mark drain done stopped; fi
  if [ "$CUR" != "$RUNG" ] || ! srv_ok; then
    [ "$CUR" = "$RUNG" ] && { SRV_RESTARTS=$((SRV_RESTARTS+1)); [ "$SRV_RESTARTS" -le 3 ] || { nl_say "llama-server died 4 times in this leg: exit 3"; exit 3; }; }
    nl_say "load rung $RUNG ($(basename "$GGUF"))"
    start_server "$GGUF" || { nl_say "server not healthy on $RUNG: exit 3 (harness note, nothing marked)"; exit 3; }
    CUR=$RUNG; echo "$RUNG" > "$L/runs/server-rung"
  fi
  [ -d "$TD" ] && [ ! -f "$TD/take.json" ] && { nl_say "  discard interrupted take $RUNG/$PASS/$TASK"; rm -rf "$TD"; }
  mkdir -p "$TD/hud"
  nl_say "take $RUNG pass$PASS $TASK agent=${AT}s verifier=${VT}s (left $(left_min) min)"
  WB_BIND=$GW WB_HOLD_S=240 WB_STATIC_PROPS=131072 WB_ALIAS=qwen38-27b /usr/bin/python3 "$F/harness/wb_proxy.py" http://127.0.0.1:$LPORT $PPORT "$TD/hud" --agents a > "$TD/hud/proxy.log" 2>&1 &
  PP=$!; sleep 2
  ( cd "$L" && PATH=$HOME/esoteric/websitebench/venv/bin:$PATH PYTHONPATH=$L/harness:$F/harness WB_KEY=local-key timeout $(( AT + VT + 1500 )) "$H" run -p "$L/tasks/$TASK" \
      --agent-import-path tb2l_hermes_agent:Tb2lHermes -m openai/qwen38-27b --base-url http://$GW:$PPORT/v1 --api-format openai_chat_completions --api-key-name WB_KEY \
      --ak version=v0.22.7 --ak max_turns=1000 --ak disable_web_search=true --agent-timeout-multiplier 1.0 --verifier-timeout-multiplier 1.0 \
      --jobs-dir "$TD/jobs" --job-name run -n 1 -k 1 --yes --allow-agent-host $GW $ENVH $VERH > "$TD/harbor.log" 2>&1 )
  HRC=$?
  kill "$PP" 2>/dev/null; wait "$PP" 2>/dev/null; PP=""
  /usr/bin/python3 "$L/ladder_take.py" "$TD" "$RUNG" "$TASK" "$PASS" "$AT" "$VT" 2>/dev/null || true
  [ -f "$TD/take.json" ] || echo "{\"rung\":\"$RUNG\",\"task\":\"$TASK\",\"pass\":$PASS,\"class\":\"HARNESS\",\"scored\":false,\"notes\":[\"no take.json after harbor rc=$HRC\"]}" > "$TD/take.json"
}
NTAKE=0; HSTREAK=0; SRV_RESTARTS=0

# ---- the uncounted smoke (first leg only) ----
if [ "$SMOKE_OK" = missing ]; then
  SG=$(/usr/bin/python3 -c "import json;r=[x for x in json.load(open('$L/plan.json'))['rungs'] if x['name']=='UD-IQ1_M'][0];print(r['gguf'])")
  [ "$(left_min)" -ge 40 ] || { nl_say "smoke owed but under 40 min left: exit 3"; exit 3; }
  STD=$L/smoke-runs/UD-IQ1_M/fix-git; [ -d "$STD" ] && mv "$STD" "$STD.prev-$(date +%s)"
  one_take UD-IQ1_M 0 fix-git 900 900 "$SG" "$STD"
  /usr/bin/python3 - "$STD" "$L/smoke-result.json" <<'PY'
import json, sys
t = json.load(open(sys.argv[1] + "/take.json"))
ok = bool((t.get("requests") or 0) >= 1 and (t.get("tool_calls") or 0) >= 1 and t.get("reward") in (0, 1, 0.0, 1.0)
          and t.get("setup_min") is not None and t["setup_min"] < 1.0 and not any("BAKE-MISS" in n for n in t.get("notes", [])))
json.dump({"pass": ok, "take": t}, open(sys.argv[2], "w"), indent=1)
PY
  SMOKE_OK=$(/usr/bin/python3 -c "import json;print(json.load(open('$L/smoke-result.json')).get('pass'))")
  nl_say "smoke (uncounted, UD-IQ1_M fix-git): pass=$SMOKE_OK $(cut -c1-300 "$STD/take.json" | tr -d '\n')"
  [ "$SMOKE_OK" = True ] || { nl_say "smoke failed: exit 2 (stays queued; diagnose $STD, then remove smoke-result.json)"; exit 2; }
fi

while :; do
  NXT=$(next_take "$(left_min)"); NRC=$?
  [ "$NRC" = 0 ] || { nl_say "state files unreadable after 6 tries: exit 3, resumable"; exit 3; }
  [ -n "$NXT" ] || { nl_say "no take fits in $(left_min) min, or none remain"; break; }
  read -r RUNG PASS TASK AT VT GGUF <<< "$NXT"
  TD=$L/runs/$RUNG/pass$PASS/$TASK
  one_take "$RUNG" "$PASS" "$TASK" "$AT" "$VT" "$GGUF" "$TD"
  nl_say "  $RUNG/$PASS/$TASK: $(cut -c1-300 "$TD/take.json" | tr -d '\n ')"
  if [[ "$(tr -d ' \n' < "$TD/take.json")" == *'"class":"HARNESS"'* ]]; then mv "$TD" "$TD.harness-$(date +%s)"; HSTREAK=$((HSTREAK+1)); else HSTREAK=0; fi
  nl_mark ladder running "$RUNG $PASS $TASK ${NTAKE}"
  /usr/bin/python3 "$L/ladder_analyse.py" "$L" >/dev/null 2>&1
  NTAKE=$((NTAKE+1))
  [ "$HSTREAK" -lt 3 ] || { nl_say "3 harness-null takes in a row: stopping the leg, exit 3 (fix the harness before more takes)"; exit 3; }
  [ "$(left_min)" -gt 0 ] || { nl_say "hard stop reached: exit 3, resumable"; exit 3; }
done
nl_say "leg ended: $NTAKE take(s) this leg"
/usr/bin/python3 "$L/ladder_analyse.py" "$L" | tr -d '\n ' | cut -c1-600 | tee -a "$L/runs/9b1-leg.log"; echo
REM=$(/usr/bin/python3 "$L/ladder_next.py" "$L" 100000 --count 2>/dev/null || echo 1)
[ "${REM:-1}" = 0 ] || { nl_say "takes remain ($REM): exit 3 (resumable)"; exit 3; }
exit 0

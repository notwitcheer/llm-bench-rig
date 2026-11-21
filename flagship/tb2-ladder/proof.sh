#!/bin/bash
# proof.sh (flagship ladder, CPU only, no model): one Harbor take of fix-git on its baked image with the ladder agent against a
# scripted mock server (no GPU, no llama-server). passes when the agent setup phase is under 1 min, the agent ran, Hermes
# reported v0.22.7 from the bake and there is no BAKE-MISS. waits like bake.sh: never while tmux idleq is live or near a runner fire.
set -uo pipefail
L=$HOME/flagship/tb2-ladder; F=$HOME/flagship/tb2; H=$HOME/esoteric/websitebench/venv/bin/harbor; GW=172.17.0.1; MP=8399
OUT=$L/proof; rm -rf "$OUT.prev"; [ -d "$OUT" ] && mv "$OUT" "$OUT.prev"; mkdir -p "$OUT"
near_fire() { local now f d; now=$(date +%s); for d in today tomorrow; do for f in 01:10 14:10; do x=$(( $(TZ=Europe/Paris date -d "$d $f" +%s) - now )); [ $x -ge 0 ] && [ $x -lt 900 ] && return 0; done; case $(TZ=Europe/Paris date -d "$d" +%u) in 6|7) for f in 00:10 03:10 06:10 09:10 12:10 15:10 18:10 21:10; do x=$(( $(TZ=Europe/Paris date -d "$d $f" +%s) - now )); [ $x -ge 0 ] && [ $x -lt 900 ] && return 0; done;; esac; done; return 1; }
while tmux has-session -t idleq 2>/dev/null || near_fire; do sleep 60; done
python3 "$L/harness/mock_gw.py" $MP $GW > "$OUT/mock.log" 2>&1 & MOCK=$!
trap 'kill $MOCK 2>/dev/null; docker ps -q --filter name=fix-git__ | xargs -r docker rm -f >/dev/null 2>&1' EXIT
sleep 2; curl -s -m 5 http://$GW:$MP/health | grep -q ok || { echo '{"pass": false, "why": "mock not up"}' > "$OUT/proof-result.json"; exit 1; }
( cd "$L" && PATH=$HOME/esoteric/websitebench/venv/bin:$PATH PYTHONPATH=$L/harness:$F/harness WB_KEY=local-key timeout 2400 "$H" run -p "$L/tasks/fix-git" \
    --agent-import-path tb2l_hermes_agent:Tb2lHermes -m openai/mock --base-url http://$GW:$MP/v1 --api-format openai_chat_completions --api-key-name WB_KEY \
    --ak version=v0.22.7 --ak max_turns=20 --ak disable_web_search=true --agent-timeout-multiplier 1.0 --verifier-timeout-multiplier 1.0 \
    --jobs-dir "$OUT/jobs" --job-name run -n 1 -k 1 --yes --allow-agent-host $GW \
    --allow-verifier-host astral.sh --allow-verifier-host '*.astral.sh' --allow-verifier-host github.com --allow-verifier-host '*.githubusercontent.com' --allow-verifier-host pypi.org --allow-verifier-host files.pythonhosted.org --allow-verifier-host deb.debian.org > "$OUT/harbor.log" 2>&1 )
echo "harbor rc=$?" >> "$OUT/harbor.log"
python3 - "$OUT" <<'PY'
import glob, json, os, sys
from datetime import datetime
o = sys.argv[1]; r = glob.glob(o + "/jobs/*/*/result.json")
def m(v):
    v = v or {}; a, b = v.get("started_at"), v.get("finished_at")
    f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    return round((f(b) - f(a)) / 60, 2) if a and b else None
res = {"pass": False}
if r:
    d = json.load(open(r[0])); ag = os.path.join(os.path.dirname(r[0]), "agent")
    res.update({"agent_setup_min": m(d.get("agent_setup")), "agent_exec_min": m(d.get("agent_execution")), "verifier_min": m(d.get("verifier")),
                "exception": (d.get("exception_info") or {}).get("exception_type"), "reward": ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
                "bake_miss": os.path.exists(os.path.join(ag, "BAKE-MISS")),
                "baked_version": open(os.path.join(ag, "baked-version.txt")).read().strip() if os.path.exists(os.path.join(ag, "baked-version.txt")) else None,
                "mock_requests": sum(1 for l in open(o + "/mock.log")) if os.path.exists(o + "/mock.log") else None})
    res["pass"] = bool(res["agent_setup_min"] is not None and res["agent_setup_min"] < 1.0 and not res["bake_miss"]
                       and res["baked_version"] and "v0.22.7" in res["baked_version"] and res["exception"] in (None, "AgentTimeoutError"))
json.dump(res, open(o + "/proof-result.json", "w"), indent=1); print(json.dumps(res))
PY

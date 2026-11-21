#!/usr/bin/env python3
"""tb2_take.py: classify one finished Harbor take of the TB2 anchor pass (pre-registered outcome classes).
usage: tb2_take.py <take_dir> <task> <agent_timeout_s> <verifier_timeout_s>  -> prints one JSON line, writes take_dir/take.json
classes: PASS (reward 1), FAIL (reward 0 from a verifier that ran), TIMEOUT (agent hit its own timeout: a FAIL, labelled),
HARNESS (any other exception, install/agent exit error, verifier missing or no reward: never a fail, a note).
tool_calls = tool-role rows in the agent's hermes state.db; tokens/wall from the counting proxy requests log (take_dir/hud/requests.jsonl)."""
import glob, json, os, sqlite3, sys
from datetime import datetime

def ep(s):
    if not s: return None
    try: return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception: return None

def main():
    td, task, at, vt = sys.argv[1], sys.argv[2], int(float(sys.argv[3])), int(float(sys.argv[4]))
    out = {"task": task, "agent_timeout_s": at, "verifier_timeout_s": vt, "class": None, "reward": None,
           "exception": None, "tool_calls": 0, "requests": 0, "tokens_out_proxy": None, "wall_min": None, "note": ""}
    trials = [p for p in glob.glob(os.path.join(td, "jobs", "*", "*", "result.json"))]
    if not trials:
        out.update({"class": "HARNESS", "note": "no trial result.json (harbor died before the trial)"})
    else:
        r = json.load(open(trials[0]))
        exc = (r.get("exception_info") or {}).get("exception_type")
        out["exception"] = exc
        rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        out["reward"] = rew
        ae = r.get("agent_execution") or {}
        a0, a1 = ep(ae.get("started_at")), ep(ae.get("finished_at"))
        if a0 and a1: out["wall_min"] = round((a1 - a0) / 60, 2)
        db = glob.glob(os.path.join(os.path.dirname(trials[0]), "artifacts", "tmp", "hermes", "state.db"))
        if db:
            c = sqlite3.connect(db[0]); out["tool_calls"] = c.execute("select count(*) from messages where role='tool'").fetchone()[0]
        hud = os.path.join(td, "hud", "requests.jsonl")
        if os.path.exists(hud):
            rows = [json.loads(l) for l in open(hud) if l.strip()]
            rows = [x for x in rows if "chat/completions" in (x.get("path") or "")]
            out["requests"] = len(rows)
            out["tokens_out_proxy"] = sum(int(x.get("chunks") or 0) for x in rows)
            out["note"] = "tokens = proxy SSE deltas (one delta ~ one token on llama.cpp); exact timings not yet cross-checked"
        if exc == "AgentTimeoutError": out["class"] = "TIMEOUT"
        elif exc: out["class"] = "HARNESS"; out["note"] += " exception %s" % exc
        elif rew == 1 or rew == 1.0: out["class"] = "PASS"
        elif rew == 0 or rew == 0.0: out["class"] = "FAIL"
        else: out["class"] = "HARNESS"; out["note"] += " verifier produced no reward"
        if out["tool_calls"] == 0 and out["class"] != "HARNESS":
            out["note"] += " ZERO tool calls: a harness note first"
    json.dump(out, open(os.path.join(td, "take.json"), "w"), indent=1)
    print(json.dumps(out))

if __name__ == "__main__":
    main()

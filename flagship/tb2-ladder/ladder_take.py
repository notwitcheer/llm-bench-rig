#!/usr/bin/env python3
"""ladder_take.py <take_dir> <rung> <task> <pass> <agent_s> <verifier_s>: classify one finished ladder take (PREREG section 6), print one JSON line, write take_dir/take.json.
classes: PASS (verifier reward 1, no exception), FAIL (verifier reward 0, no exception), TIMEOUT-PASS / TIMEOUT-FAIL (AgentTimeoutError, scored by the verifier
reward, decision C), HARNESS (any other exception, no reward after a timeout, a missing trial, or a BAKE-MISS marker: excluded and counted, never a fail).
tool calls are counted from Harbor's agent/trajectory.json (decision: the state.db counter reads a file TB2 tasks do not collect); zero tool calls on a non-HARNESS take is a note."""
import glob, json, os, sys
from datetime import datetime

def ep(s):
    try: return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None
    except Exception: return None

def mins(v):
    v = v or {}; a, b = ep(v.get("started_at")), ep(v.get("finished_at"))
    return round((b - a) / 60, 2) if a and b else None

def classify(td, rung, task, pas, at, vt):
    out = {"rung": rung, "task": task, "pass": pas, "agent_timeout_s": at, "verifier_timeout_s": vt, "class": None, "scored": None,
           "reward": None, "exception": None, "tool_calls": None, "requests": None, "tokens_out_proxy": None,
           "setup_min": None, "agent_min": None, "verifier_min": None, "notes": []}
    trials = glob.glob(os.path.join(td, "jobs", "*", "*", "result.json"))
    if not trials:
        out.update({"class": "HARNESS", "scored": False}); out["notes"].append("no trial result.json"); return out
    r = json.load(open(trials[0])); tdir = os.path.dirname(trials[0])
    exc = (r.get("exception_info") or {}).get("exception_type")
    rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    out.update({"exception": exc, "reward": rew, "setup_min": mins(r.get("agent_setup")), "agent_min": mins(r.get("agent_execution")), "verifier_min": mins(r.get("verifier"))})
    tj = os.path.join(tdir, "agent", "trajectory.json")
    if os.path.exists(tj):
        try:
            steps = json.load(open(tj)).get("steps") or []
            out["tool_calls"] = sum(len(s.get("tool_calls") or []) for s in steps if isinstance(s, dict))
        except Exception:
            out["notes"].append("trajectory unreadable")
    hud = os.path.join(td, "hud", "requests.jsonl")
    if os.path.exists(hud):
        rows = [json.loads(l) for l in open(hud) if l.strip()]
        rows = [x for x in rows if "chat/completions" in (x.get("path") or "")]
        out["requests"] = len(rows); out["tokens_out_proxy"] = sum(int(x.get("chunks") or 0) for x in rows)
    rv = rew in (0, 1, 0.0, 1.0)
    if os.path.exists(os.path.join(tdir, "agent", "BAKE-MISS")):
        out["class"] = "HARNESS"; out["notes"].append("BAKE-MISS: the agent was installed at take time")
    elif exc == "AgentTimeoutError":
        out["class"] = ("TIMEOUT-PASS" if rew in (1, 1.0) else "TIMEOUT-FAIL") if rv else "HARNESS"
        if not rv: out["notes"].append("agent timeout and no verifier reward")
    elif exc:
        out["class"] = "HARNESS"; out["notes"].append("exception " + exc)
    elif rv:
        out["class"] = "PASS" if rew in (1, 1.0) else "FAIL"
    else:
        out["class"] = "HARNESS"; out["notes"].append("verifier produced no reward")
    out["scored"] = out["class"] != "HARNESS"
    out["outcome"] = (1 if out["class"] in ("PASS", "TIMEOUT-PASS") else 0) if out["scored"] else None
    if out["scored"] and not out["tool_calls"]:
        out["notes"].append("ZERO tool calls after the trajectory recount: a harness note first")
    return out

if __name__ == "__main__":
    td, rung, task, pas, at, vt = sys.argv[1:7]
    o = classify(td, rung, task, int(pas), int(float(at)), int(float(vt)))
    json.dump(o, open(os.path.join(td, "take.json"), "w"), indent=1); print(json.dumps(o))

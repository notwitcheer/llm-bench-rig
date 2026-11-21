#!/usr/bin/env python3
"""tb2_smoke_result.py <run_dir> <harbor_rc> <server_ok 0|1> <wall_min> <out.json> [reason-prefix]
Writes the smoke verdict JSON. pass=true ONLY if proxy_requests>=1 AND tool_calls>=1 AND verifier_result_present.
The task itself may fail (verifier_passed false) and still count as a smoke pass."""
import glob, json, os, sqlite3, sys, time

def main():
    run, rc, srv_ok, wall, out = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4], sys.argv[5]
    reason = sys.argv[6] if len(sys.argv) > 6 else ""
    r = {"written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "slug": "tb2-smoke (never counted)",
         "harbor_rc": rc, "server_up": srv_ok, "proxy_requests": 0, "tool_calls": 0, "verifier_result_present": False,
         "verifier_passed": None, "minutes": None, "tokens_in": None, "tokens_out": None, "pass": False, "reason": reason}
    try:
        r["minutes"] = round(float(wall), 2)
    except ValueError:
        pass
    hud = os.path.join(run, "hud", "requests.jsonl")
    if os.path.exists(hud):
        rows = [json.loads(l) for l in open(hud) if l.strip()]
        rows = [x for x in rows if "chat/completions" in (x.get("path") or "")]
        r["proxy_requests"] = len(rows)
        r["tokens_out"] = sum(int(x.get("predicted_n") or 0) for x in rows) or None
        r["tokens_in"] = sum(int(x.get("prompt_n") or 0) for x in rows) or None
    for res in glob.glob(os.path.join(run, "jobs", "*", "*", "result.json")):
        d = json.load(open(res))
        rew = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        r["verifier_result_present"] = rew is not None
        r["verifier_passed"] = (rew == 1) if rew is not None else None
        db = glob.glob(os.path.join(os.path.dirname(res), "artifacts", "tmp", "hermes", "state.db"))
        if db:
            c = sqlite3.connect(db[0])
            r["tool_calls"] = c.execute("select count(*) from messages where role='tool'").fetchone()[0]
        if not r["tool_calls"]:
            # TB2 tasks do not collect /tmp/hermes, so no state.db: count from Harbor's own trajectory instead
            tj = os.path.join(os.path.dirname(res), "agent", "trajectory.json")
            if os.path.exists(tj):
                steps = json.load(open(tj)).get("steps") or []
                r["tool_calls"] = sum(len(x.get("tool_calls") or []) for x in steps if isinstance(x, dict))
                r["tool_calls_source"] = "agent/trajectory.json"
        break
    r["pass"] = bool(r["proxy_requests"] >= 1 and r["tool_calls"] >= 1 and r["verifier_result_present"])
    if not r["pass"] and not r["reason"]:
        r["reason"] = "no proxy request" if r["proxy_requests"] < 1 else "no tool call" if r["tool_calls"] < 1 else "no verifier result"
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r))
    sys.exit(0 if r["pass"] else 1)

if __name__ == "__main__":
    main()

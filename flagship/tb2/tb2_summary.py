#!/usr/bin/env python3
"""tb2_summary.py <runs_root>: reads every <runs_root>/pass<N>/<task>[.harness-<ts>]/take.json, writes <runs_root>/9b0-status.json
and prints one JSON line. reporting only (not in the frozen set); the outcome classes come from tb2_take.py and the rules from PREREG.md."""
import glob, json, os, statistics, sys, time
root = os.path.abspath(sys.argv[1])
takes = []
for f in sorted(glob.glob(os.path.join(root, "pass[0-9]*", "*", "take.json"))):
    try:
        t = json.load(open(f))
    except Exception:
        continue
    d = os.path.dirname(f)
    t["pass"] = int(os.path.basename(os.path.dirname(d))[4:])
    t["archived"] = ".harness-" in os.path.basename(d)
    t.setdefault("task", os.path.basename(d).split(".harness-")[0])
    if not t.get("tool_calls"):
        # tb2_take.py (frozen) reads the hermes state.db, which TB2 tasks do not collect: recount from Harbor's trajectory
        tjs = glob.glob(os.path.join(d, "jobs", "*", "*", "agent", "trajectory.json"))
        if tjs:
            try:
                steps = json.load(open(tjs[0])).get("steps") or []
                t["tool_calls"] = sum(len(x.get("tool_calls") or []) for x in steps if isinstance(x, dict))
                t["tool_calls_source"] = "trajectory"
            except Exception:
                pass
    takes.append(t)
valid = [t for t in takes if t.get("class") in ("PASS", "FAIL", "TIMEOUT")]
harn = [t for t in takes if t.get("class") == "HARNESS"]
mins = [t["wall_min"] for t in valid if t.get("wall_min")]
by_task = {}
for t in valid:
    by_task.setdefault(t["task"], []).append(t["class"])
qualifying = sorted(k for k, v in by_task.items() if "PASS" in v)
exhausted = sorted(k for k, v in by_task.items() if "PASS" not in v and len(v) >= 3)
p1_final = {t["task"] for t in takes if t["pass"] == 1 and not t["archived"]}
planned = int(os.environ.get("NTASKS_BUILT", "0")) or None
out = {"takes": len(takes), "valid": len(valid),
       "pass": sum(t["class"] == "PASS" for t in valid), "fail": sum(t["class"] == "FAIL" for t in valid),
       "timeout": sum(t["class"] == "TIMEOUT" for t in valid), "harness_null": len(harn),
       "harness_share": round(len(harn) / len(takes), 3) if takes else None,
       "pass_rate_valid": round(sum(t["class"] == "PASS" for t in valid) / len(valid), 3) if valid else None,
       "median_wall_min": round(statistics.median(mins), 2) if mins else None,
       "zero_tool_call_takes": sum(1 for t in takes if t.get("tool_calls") == 0),
       "by_pass": {str(p): {"valid": sum(1 for t in valid if t["pass"] == p), "pass": sum(1 for t in valid if t["pass"] == p and t["class"] == "PASS"),
                            "harness": sum(1 for t in harn if t["pass"] == p)} for p in (1, 2, 3)},
       "tasks_with_a_valid_take": len(by_task), "qualifying_tasks": len(qualifying), "exhausted_tasks": len(exhausted),
       "pass1_final": len(p1_final), "built_tasks": planned}
if planned and mins:
    out["pass1_projected_h_left"] = round(max(planned - len(p1_final), 0) * statistics.median(mins) / 60, 2)
out["verdict"] = ("HARNESS (harness-null over 10 % of takes: fix before reading anything)" if out["harness_share"] and out["harness_share"] > 0.10
                  else "pilot readout only (no verdict until screening ends)")
json.dump({"written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "summary": out, "qualifying": qualifying, "exhausted": exhausted,
           "takes": [{"pass": t["pass"], "task": t["task"], "class": t.get("class"), "reward": t.get("reward"), "wall_min": t.get("wall_min"),
                      "tool_calls": t.get("tool_calls"), "requests": t.get("requests"), "archived": t["archived"]} for t in takes]},
          open(os.path.join(root, "9b0-status.json"), "w"), indent=1)
print(json.dumps(out))

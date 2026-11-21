#!/usr/bin/env python3
"""tb2_next.py <F> <minutes_left> : prints "<pass> <task> <agent_s> <verifier_s>" for the next take, or nothing when no take fits or none remain.
exit 4 = the state files could not be read (the item must retry, never read it as "nothing remains").
Re-reads image_status.json every call (newly built tasks join). Frozen with the PREREG (amended at review 2026-11-14, before any counted take).
- a take is FINAL when runs/pass<N>/<task>/take.json exists. a HARNESS take is archived by the item to runs/pass<N>/<task>.harness-<ts>/
  and retried once; after MAX_HARNESS harness attempts the task has no take for that pass.
- screening is adaptive: a task that PASSED in an earlier pass is not retaken. pass N+1 of a task waits for its pass N.
- a take fits when minutes_left >= (agent + verifier)/60 + 5. the lowest pass with a fitting take goes first.
- order is scheduling only: ascending agent timeout (then name) while 600 min or more remain, otherwise the longest take that fits,
  so long tasks are not starved in short weekday blocks."""
import glob, json, os, sys, time
MAX_HARNESS = 2
F, left = sys.argv[1], float(sys.argv[2])

def load(p):
    for _ in range(5):
        try:
            return json.load(open(p))
        except Exception:
            time.sleep(1)
    sys.exit(4)

rows = {r["task"]: r for r in load(os.path.join(F, "task_table.json"))}
built = {r["task"] for r in load(os.path.join(F, "image_status.json")) if r["status"] == "BUILT"}

def tdir(p, t):
    return os.path.join(F, "runs", "pass%d" % p, t)

def cls(p, t):
    f = os.path.join(tdir(p, t), "take.json")
    if not os.path.exists(f):
        return None
    try:
        return json.load(open(f)).get("class")
    except Exception:
        return "HARNESS"

def harness_n(p, t):
    return len(glob.glob(tdir(p, t) + ".harness-*"))

def settled(p, t):  # this pass needs nothing more for the task
    return cls(p, t) is not None or harness_n(p, t) >= MAX_HARNESS

pending = []
for p in (1, 2, 3):
    for t in sorted(built & set(rows)):
        if settled(p, t):
            continue
        if any(cls(q, t) == "PASS" for q in range(1, p)):
            continue
        if any(not settled(q, t) for q in range(1, p)):
            continue
        r = rows[t]
        pending.append((p, r["agent"], t, (r["agent"] + r["verifier"]) / 60 + 5, r))
if len(sys.argv) > 3 and sys.argv[3] == "--count":
    print(len(pending)); sys.exit(0)
fits = [x for x in pending if left >= x[3]]
if not fits:
    sys.exit(0)
pmin = min(x[0] for x in fits)
cand = [x for x in fits if x[0] == pmin]
pick = min(cand, key=lambda x: (x[1], x[2])) if left >= 600 else max(cand, key=lambda x: (x[3], x[2]))
print("%d %s %d %d" % (pick[0], pick[2], pick[4]["agent"], pick[4]["verifier"]))

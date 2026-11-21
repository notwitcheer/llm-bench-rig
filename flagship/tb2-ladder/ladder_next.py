#!/usr/bin/env python3
"""ladder_next.py <L> <minutes_left> [--count | --plan]: the ladder scheduler (PREREG section 5, decision B).
plan (fixed by plan.json, written once at freeze: rungs, tasks, seed, chunk, passes): for each pass, the tasks in one seeded random order
(seed + pass), cut into chunks of `chunk`; inside chunk k (k counts across passes) every rung runs the chunk's tasks, the rung order rotated by k
(rung i runs at position (i + k) mod R), so a study cut short is balanced to within one chunk and the model loads R times per chunk.
a take is settled when runs/<rung>/pass<P>/<task>/take.json exists and is not HARNESS, or after MAX_HARNESS archived harness attempts
(<task>.harness-<ts>). the next take is the first unsettled take of the earliest unfinished (chunk, rung) group; inside that group any take that
fits may go first (minutes_left >= (agent + verifier)/60 + 5, + LOAD_MIN when the rung differs from the server's), so groups never interleave.
prints "<rung> <pass> <task> <agent_s> <verifier_s> <gguf>" or nothing (nothing fits, or none remain). exit 4 = state unreadable."""
import glob, json, os, random, sys, time
MAX_HARNESS = 2; LOAD_MIN = 3

def load(p):
    for _ in range(5):
        try: return json.load(open(p))
        except Exception: time.sleep(1)
    sys.exit(4)

def build_plan(plan, rows):
    rungs = [r["name"] for r in plan["rungs"]]; R = len(rungs); seq = []; k = 0
    for p in range(1, plan["passes"] + 1):
        ts = sorted(plan["tasks"]); random.Random(plan["seed"] * 1000 + p).shuffle(ts)
        for c in range(0, len(ts), plan["chunk"]):
            chunk = ts[c:c + plan["chunk"]]
            order = [None] * R
            for i, rn in enumerate(rungs): order[(i + k) % R] = rn
            for rn in order:
                seq.append({"k": k, "rung": rn, "pass": p, "tasks": chunk})
            k += 1
    return seq

def take_dir(L, rung, p, t): return os.path.join(L, "runs", rung, "pass%d" % p, t)

def settled(L, rung, p, t):
    f = os.path.join(take_dir(L, rung, p, t), "take.json")
    if os.path.exists(f):
        try:
            if json.load(open(f)).get("class") != "HARNESS": return True
        except Exception: pass
    return len(glob.glob(take_dir(L, rung, p, t) + ".harness-*")) >= MAX_HARNESS

def main():
    L, left = sys.argv[1], float(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else ""
    plan = load(os.path.join(L, "plan.json")); rows = {r["task"]: r for r in load(os.path.join(L, "task_table.json"))}
    gguf = {r["name"]: r["gguf"] for r in plan["rungs"]}
    seq = build_plan(plan, rows)
    if mode == "--plan":
        for g in seq: print(g["k"], g["pass"], g["rung"], ",".join(g["tasks"]))
        return
    pend = [(g, t) for g in seq for t in g["tasks"] if not settled(L, g["rung"], g["pass"], t)]
    if mode == "--count": print(len(pend)); return
    if not pend: return
    g0 = pend[0][0]
    cur = open(os.path.join(L, "runs", "server-rung")).read().strip() if os.path.exists(os.path.join(L, "runs", "server-rung")) else ""
    load_m = 0 if cur == g0["rung"] else LOAD_MIN
    group = [t for g, t in pend if g is g0]
    fits = [t for t in group if left >= (rows[t]["agent"] + rows[t]["verifier"]) / 60 + 5 + load_m]
    if not fits: return
    t = min(fits, key=lambda x: (rows[x]["agent"], x)) if left >= 600 else max(fits, key=lambda x: (rows[x]["agent"] + rows[x]["verifier"], x))
    print("%s %d %s %d %d %s" % (g0["rung"], g0["pass"], t, rows[t]["agent"], rows[t]["verifier"], gguf[g0["rung"]]))

if __name__ == "__main__":
    main()

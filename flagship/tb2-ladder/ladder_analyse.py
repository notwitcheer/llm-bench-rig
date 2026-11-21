#!/usr/bin/env python3
"""ladder_analyse.py <L>: the pre-registered read (PREREG section 7). pairs = (task, pass) with a scored take on both the anchor and the rung.
per rung against the anchor: exact two-sided McNemar on the discordant pairs, Holm-corrected across the non-anchor rungs; drop = anchor rate - rung rate
on the pairs; one-sided 95% upper bound of the drop by Newcombe's hybrid score method for paired proportions (method 10, Wilson z = 1.645).
verdicts (decision D): HOLDS = upper bound < 10 points; FALLS BEHIND = Holm p < 0.05 and drop >= 10 points; INCONCLUSIVE otherwise.
harness stop line: harness-null share over 10 % of takes overall, for the anchor, or for one rung reads HARNESS for that rung (all rungs when overall or anchor). writes <L>/ladder-read.json."""
import glob, json, math, os, sys
Z1 = 1.6448536269514722

def wilson(x, n, z=Z1):
    if n == 0: return (0.0, 1.0)
    p = x / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)

def newcombe_upper(a, b, c, d):
    """upper bound of (p_anchor - p_rung); a both pass, b anchor only, c rung only, d both fail."""
    n = a + b + c + d
    if n == 0: return 1.0
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n); l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0: phi = 0.0
    else:
        num = a * d - b * c
        num = max(num - n / 2, 0) if num > 0 else num
        phi = num / math.sqrt(den)
    return (p1 - p2) + math.sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0))

def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); s = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * s)

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i])); adj[i] = run
    return adj

def read(L):
    plan = json.load(open(os.path.join(L, "plan.json"))); rungs = [r["name"] for r in plan["rungs"]]; anchor = rungs[0]
    takes = {}; harness = {r: 0 for r in rungs}; total = {r: 0 for r in rungs}
    for f in glob.glob(os.path.join(L, "runs", "*", "pass*", "*", "take.json")):
        t = json.load(open(f)); r = t["rung"]; total[r] = total.get(r, 0) + 1
        if t["class"] == "HARNESS": harness[r] = harness.get(r, 0) + 1
        elif not os.path.basename(os.path.dirname(f)).count(".harness-"):
            takes[(r, t["task"], t["pass"])] = t["outcome"]
    out = {"anchor": anchor, "rungs": {}, "harness_share": round(sum(harness.values()) / max(1, sum(total.values())), 4)}
    rows = []
    for r in rungs[1:]:
        keys = [(t, p) for (rr, t, p) in takes if rr == anchor and (r, t, p) in takes]
        a = sum(1 for t, p in keys if takes[(anchor, t, p)] == 1 and takes[(r, t, p)] == 1)
        b = sum(1 for t, p in keys if takes[(anchor, t, p)] == 1 and takes[(r, t, p)] == 0)
        c = sum(1 for t, p in keys if takes[(anchor, t, p)] == 0 and takes[(r, t, p)] == 1)
        d = len(keys) - a - b - c
        rows.append((r, a, b, c, d))
    adj = holm([mcnemar_exact(b, c) for _, a, b, c, d in rows])
    for (r, a, b, c, d), pa in zip(rows, adj):
        n = a + b + c + d; drop = (b - c) / n if n else None; ub = newcombe_upper(a, b, c, d)
        hs = harness.get(r, 0) / max(1, total.get(r, 0))
        ah = harness.get(anchor, 0) / max(1, total.get(anchor, 0))
        if hs > 0.10 or ah > 0.10 or out["harness_share"] > 0.10: v = "HARNESS"
        elif ub < 0.10: v = "HOLDS"
        elif pa < 0.05 and drop is not None and drop >= 0.10: v = "FALLS BEHIND"
        else: v = "INCONCLUSIVE"
        out["rungs"][r] = {"pairs": n, "a_both": a, "b_anchor_only": b, "c_rung_only": c, "d_neither": d,
                          "anchor_rate": round((a + b) / n, 4) if n else None, "rung_rate": round((a + c) / n, 4) if n else None,
                          "drop": round(drop, 4) if drop is not None else None, "drop_upper95": round(ub, 4), "p_holm": round(pa, 5),
                          "harness_share": round(hs, 4), "verdict": v}
    return out

if __name__ == "__main__":
    o = read(sys.argv[1]); json.dump(o, open(os.path.join(sys.argv[1], "ladder-read.json"), "w"), indent=1); print(json.dumps(o, indent=1))

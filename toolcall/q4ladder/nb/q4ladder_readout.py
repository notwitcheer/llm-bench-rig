#!/usr/bin/env python3
"""q4ladder_readout.py: paired readout for item 9d5 (Qwen4-35B-A3B quant ladder, rungs R1..R4).

Applies PREREG.md section 6 (verdict rules) and section 7 (gates) exactly, against the counted
9d2z baseline (UD-Q4_K_M, not re-run). Stdlib only. CPU only. Read-only on the results tree.
Writes ONLY readout.md and readout.json into --out. Never touches ~/llama-swap/config.yaml.

Statistics (same conventions as the rig):
  * exact two-sided McNemar on discordant pairs: p = min(1, 2 * sum_{i<=k} C(n,i) / 2^n), k = min(n10, n01)
    (identical to benchmark-rig lib/agentic/native/paired.py and the 9d1 readout).
  * paired 95% CI on the difference (rung minus baseline), Wald form on the discordant counts, identical
    to the 9d1 inkling readout (mcnemar.json diff_ci95_wald):
        d   = (n10 - n01) / n
        var = ((n10 + n01) - (n10 - n01)^2 / n) / n^2
        CI  = d +/- Z95 * sqrt(var),  Z95 = 1.959963984540054 (benchmark-rig lib/ci.py)
    n10 = rung correct & baseline wrong ("rung only"), n01 = baseline correct & rung wrong ("baseline only").
  * Holm step-down across the 4 rungs, alpha 0.05, separately for st and S5:
        sort raw p ascending, adj_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j)), m = 4.
    Holm adjusted p is never below the raw p, so a raw p >= 0.05 is final "not significant" even
    before the other rungs are present.

Exit codes: 0 readout written (complete, or partial with --allow-partial)
            2 usage / output-guard refusal
            3 incomplete in full mode (resumable; the report is still written, verdicts say INCONCLUSIVE + resume)
            4 refused: duplicate ids, or ids that differ from the baseline id set (no verdict for that leg)
            5 baseline self-check failed on a verdict input (st / S5 / board5 do not reproduce the counted 9d2z)

usage: q4ladder_readout.py [--results DIR] [--agent-root DIR] [--out DIR] [--allow-partial] [--self-check]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from fractions import Fraction

Z95 = 1.959963984540054          # benchmark-rig lib/ci.py Z95
ALPHA = 0.05
ST_N = 899
S5_N = 100
ST_MARGIN = Fraction(-5)         # pp, PREREG s6 st
S5_CI_FLOOR = -10.0              # pp, PREREG s6 S5 (lower bound)
S5_FALL_PT = Fraction(-10)       # pp, PREREG s6 S5 (point difference)
BOARD_HOLD = Fraction(-3)        # PREREG s6 board5 q_avg delta
BOARD_FALL = Fraction(-5)
BOARD_LOWER_NEEDED = 2
CAPPED_FLOOR = Fraction(2, 100)  # PREREG s7 st capped > 2 percent
SPEED_WIN = 1.10                 # PREREG s6 speed flag (no-draft d64k ratio)
TOKENIZE_PROMPTS = 1998
SPECIAL_N = 20
TOOL_TC_DIR = "toolcall-v1"

DEFAULT_RESULTS = "~/benchmark-rig/results"
DEFAULT_AGENT = "~/agenttest-v2/results"
BASE_SLUG = "qwen4-35b-a3b-ud-q4-k-m"            # 9d2z counted baseline (UD-Q4_K_M)
CMP_SLUG = "qwen3-8-27b-q6-k"                      # comparator, CONTEXT ONLY, never in a verdict
RUNGS = (
    ("r1", "q4ladder-r1-ista-iq3xxs"),
    ("r2", "q4ladder-r2-ud-iq3xxs"),
    ("r3", "q4ladder-r3-ud-q3kxl"),
    ("r4", "q4ladder-r4-ud-iq2xxs"),
)
RUNG_KEYS = tuple(k for k, _ in RUNGS)
RUNG_SLUG = dict(RUNGS)
BOARD_TASKS = ("mmlu", "arc_challenge", "hellaswag", "humaneval", "gsm8k")
BASE_BOARD = {"mmlu": 83.1, "arc_challenge": 95.56, "hellaswag": 93.59, "humaneval": 89.02, "gsm8k": 93.48}
BASE_QAVG = 90.95
PREREG = {
    "st_correct": 783, "s5_correct": 65, "d0": 186.94, "d64": 182.01, "served64": 287.07,
    "served64_acc": "1.000 over 170 drafts",
}
TEMPLATE_SERVED_SHA = "529011739d28ea415eb66acad3f93e30e7b62c1b6706b90958ed8519efeb53c3"
TEMPLATE_GGUF_SHA = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"

HOLDS, FALLS, INC, PEND = "HOLDS", "FALLS BEHIND", "INCONCLUSIVE", "PENDING"
_OUT_GUARD_PATHS = ("~/voxel-stage/q4ladder/nb", "~/idle-queue", "~/llama-swap")
_OUT_GUARD_FILES = ("~/voxel-stage/q4ladder/PREREG.md", "~/voxel-stage/q4ladder/FROZEN.sha256")


class Refused(Exception):
    """Duplicate ids, or ids that differ from the baseline id set. No verdict for that leg."""


# ----------------------------------------------------------------------------- statistics (pure)

def mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar (binomial on discordant pairs, p = 0.5)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def paired_stats(rung: dict, base: dict) -> dict:
    """rung, base: id -> bool (correct). Caller guarantees identical id sets (see check_ids)."""
    keys = sorted(base, key=str)
    n = len(keys)
    n10 = sum(1 for k in keys if rung[k] and not base[k])
    n01 = sum(1 for k in keys if base[k] and not rung[k])
    diff = Fraction(100 * (n10 - n01), n) if n else Fraction(0)     # pp, rung minus baseline
    d = (n10 - n01) / n if n else 0.0
    var = (((n10 + n01) - (n10 - n01) ** 2 / n) / n ** 2) if n else 0.0
    half = Z95 * math.sqrt(max(var, 0.0))
    return {
        "n": n,
        "rung_correct": sum(1 for k in keys if rung[k]),
        "base_correct": sum(1 for k in keys if base[k]),
        "rung_only": n10,
        "base_only": n01,
        "p_raw": round(mcnemar_p(n10, n01), 6),
        "diff_frac": diff,
        "diff_pp": round(float(diff), 4),
        "ci_lo_pp": round(100.0 * (d - half), 4),
        "ci_hi_pp": round(100.0 * (d + half), 4),
    }


def holm(p_by_key: dict, keys=RUNG_KEYS):
    """Holm step-down adjusted p over `keys`. None unless every key has a raw p (family complete)."""
    if any(p_by_key.get(k) is None for k in keys):
        return None
    m = len(keys)
    order = sorted(keys, key=lambda k: (p_by_key[k], k))
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_by_key[k]))
        out[k] = running
    return out


def _sig(p_raw: float, p_holm):
    """True / False / None(pending). Holm adjusted p >= raw p, so raw >= alpha is final False."""
    if p_holm is not None:
        return p_holm < ALPHA
    if p_raw >= ALPHA:
        return False
    return None


def st_verdict(diff: Fraction, p_raw: float, p_holm):
    """PREREG s6 st (899 ids): HOLDS if diff >= -5.0; FALLS BEHIND if diff <= -5.0 AND Holm p < 0.05; else INCONCLUSIVE.
    Significant loss inside the margin prints 'significant, within margin' and counts as HOLDS.
    Tie at exactly -5.0 (unreachable with 899 ids): FALLS BEHIND if significant, otherwise HOLDS (the >= clause)."""
    sig = _sig(p_raw, p_holm)
    if diff < ST_MARGIN:
        if sig is True:
            return FALLS, ""
        return (PEND if sig is None else INC), ""
    if diff == ST_MARGIN:
        if sig is True:
            return FALLS, ""
        return (PEND if sig is None else HOLDS), ""
    note = "significant, within margin" if (sig is True and diff < 0) else ""
    return HOLDS, note


def s5_verdict(diff: Fraction, ci_lo_pp: float, p_raw: float, p_holm):
    """PREREG s6 S5 (100 entries): HOLDS if 95% paired CI lower bound >= -10; FALLS BEHIND if worse AND Holm p < 0.05
    AND point difference <= -10; else INCONCLUSIVE. (Both HOLDS and FALLS cannot hold at once: lower < point.)"""
    if ci_lo_pp >= S5_CI_FLOOR:
        return HOLDS, ""
    sig = _sig(p_raw, p_holm)
    if diff <= S5_FALL_PT and diff < 0:
        if sig is True:
            return FALLS, ""
        if sig is None:
            return PEND, ""
    return INC, ""


def board_verdict(q_rung: float, lower_tasks: int):
    """PREREG s6 board5: HOLDS if q_avg - 90.95 >= -3.0; FALLS BEHIND if <= -5.0 AND >= 2 of 5 tasks lower; else INCONCLUSIVE."""
    delta = Fraction(str(round(q_rung - BASE_QAVG, 2)))
    if delta >= BOARD_HOLD:
        return HOLDS
    if delta <= BOARD_FALL and lower_tasks >= BOARD_LOWER_NEEDED:
        return FALLS
    return INC


def rung_verdict(st_v: str, s5_v: str, board_v: str, gate_trips: list, incomplete: list):
    """PREREG s6 per rung, under the s7 header: any gate trip or incomplete leg makes the rung INCONCLUSIVE."""
    if gate_trips or incomplete:
        return INC
    if FALLS in (st_v, s5_v):
        return FALLS
    if st_v == HOLDS and s5_v == HOLDS and board_v == HOLDS:
        return HOLDS
    if PEND in (st_v, s5_v):
        return PEND
    return INC


def apply_flip(m: dict, capped: set, as_correct: bool) -> dict:
    """Capped rows scored as correct (as_correct=True) or as recorded (False)."""
    out = dict(m)
    if as_correct:
        for k in capped:
            out[k] = True
    return out


# ----------------------------------------------------------------------------- loading

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Inputs:
    """Registry of every file read, with sha256, so the readout can be audited and frozen."""

    def __init__(self):
        self.files = {}

    def reg(self, path: str):
        if path not in self.files and os.path.exists(path):
            self.files[path] = sha256_file(path)


def load_json(path: str, inp: Inputs):
    if not os.path.exists(path):
        return None
    inp.reg(path)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_jsonl(path: str, inp: Inputs):
    """Returns (rows, torn_tail). A torn final line (live write) is reported, not parsed; other bad lines raise."""
    inp.reg(path)
    with open(path, encoding="utf-8") as fh:
        lines = [ln for ln in fh if ln.strip()]
    rows, torn = [], False
    for i, ln in enumerate(lines):
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                torn = True
                break
            raise
    return rows, torn


def load_arm(results: str, slug: str, kind: str, inp: Inputs) -> dict:
    """kind 'st' (items.jsonl, st-on) or 's5' (multi_turn.jsonl, s5-on): the toolcall-v1 arm of one slug."""
    suffix = "st-on" if kind == "st" else "s5-on"
    d = os.path.join(os.path.expanduser(results), TOOL_TC_DIR, f"{slug}-{suffix}")
    arm = {"kind": kind, "dir": d, "expected": ST_N if kind == "st" else S5_N, "present": os.path.isdir(d),
           "rows": [], "torn": False, "summary": None, "special": None, "tokpar": None, "harness_stop": []}
    if not arm["present"]:
        return arm
    rowf = "items.jsonl" if kind == "st" else "multi_turn.jsonl"
    rp = os.path.join(d, rowf)
    if os.path.exists(rp):
        arm["rows"], arm["torn"] = read_jsonl(rp, inp)
    arm["summary"] = load_json(os.path.join(d, "summary.json"), inp)
    arm["special"] = load_json(os.path.join(d, "special-parity.json"), inp)
    arm["tokpar"] = load_json(os.path.join(d, "tokenize_parity.json"), inp)
    stops = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith("HARNESS-STOP")]
    rslug = os.path.join(os.path.expanduser(results), slug)
    if os.path.isdir(rslug):
        stops += [os.path.join(rslug, f) for f in sorted(os.listdir(rslug)) if f.startswith("HARNESS-STOP")]
    arm["harness_stop"] = stops
    return arm


def load_board(results: str, slug: str, inp: Inputs) -> dict:
    p = os.path.join(os.path.expanduser(results), slug, "quality.json")
    q = load_json(p, inp) or {}
    scores = {t: (q.get(t) or {}).get("score") for t in BOARD_TASKS}
    return {"present": os.path.exists(p), "scores": scores,
            "complete": all(isinstance(v, (int, float)) for v in scores.values())}


def load_speed(results: str, slug: str, inp: Inputs) -> dict:
    p = os.path.join(os.path.expanduser(results), slug, "speed.json")
    s = load_json(p, inp) or {}
    return {"present": os.path.exists(p), "complete": s.get("complete") is True, "records": s.get("records") or []}


def load_fit(results: str, slug: str, inp: Inputs) -> dict:
    base = os.path.join(os.path.expanduser(results), slug, "fit")
    f16 = load_json(os.path.join(base, "fit-f16.json"), inp)
    q8 = load_json(os.path.join(base, "fit-q8_0.json"), inp)
    return {"complete": bool(f16 and f16.get("complete") is True and q8 and q8.get("complete") is True),
            "ceiling": {"f16": (f16 or {}).get("ceiling_ctx"), "q8_0": (q8 or {}).get("ceiling_ctx")}}


def load_agent(agent_root: str, slug: str, inp: Inputs) -> dict:
    """Same path formula as the body: AT_RES=~/agenttest-v2/results/q4ladder-<RUNG_SLUG>, row = <RUNG_SLUG>-f16 | -q8kv."""
    base = os.path.join(os.path.expanduser(agent_root), f"q4ladder-{slug}")
    f16 = load_json(os.path.join(base, f"{slug}-f16", "summary.json"), inp)
    f16_nofit = load_json(os.path.join(base, f"{slug}-f16", "load-failed.json"), inp)
    q8 = load_json(os.path.join(base, f"{slug}-q8kv", "summary.json"), inp)
    q8_nofit = load_json(os.path.join(base, f"{slug}-q8kv", "load-failed.json"), inp)
    ok = (f16 is not None and "passed" in f16) or (f16_nofit is not None and ((q8 is not None and "passed" in q8) or q8_nofit is not None))
    return {"complete": ok, "f16_passed": (f16 or {}).get("passed")}


def load_slug(results: str, agent_root: str, slug: str, inp: Inputs) -> dict:
    return {
        "slug": slug,
        "st": load_arm(results, slug, "st", inp),
        "s5": load_arm(results, slug, "s5", inp),
        "board": load_board(results, slug, inp),
        "speed": load_speed(results, slug, inp),
        "fit": load_fit(results, slug, inp),
        "agent": load_agent(agent_root, slug, inp),
    }


def speed_tps(records, cfg, depth):
    for r in records:
        if r.get("config") == cfg and r.get("depth") == depth and r.get("decode_tps"):
            return float(r["decode_tps"])
    return None


def speed_acc(records, cfg, depth):
    for r in records:
        if r.get("config") == cfg and r.get("depth") == depth:
            return r.get("acceptance"), r.get("draft_n")
    return None, None


# ----------------------------------------------------------------------------- arm facts and gates

def arm_facts(arm: dict):
    """Returns (ids list, correct map, capped set, complete?, reasons-incomplete)."""
    rows = arm["rows"]
    ids = [r.get("id") for r in rows]
    correct = {r.get("id"): r.get("outcome") == "correct" for r in rows}
    capped = {r.get("id") for r in rows if r.get("outcome") == "capped" or r.get("bucket") == "capped"}
    reasons = []
    if not arm["present"]:
        reasons.append("arm directory missing")
    if arm["torn"]:
        reasons.append("torn last line (live write)")
    if len(rows) != arm["expected"]:
        reasons.append(f"{len(rows)} of {arm['expected']} rows")
    s = arm["summary"]
    if s is None:
        reasons.append("summary.json missing")
    else:
        prog = s.get("progress") or {}
        if prog.get("done") != arm["expected"] or prog.get("expected") != arm["expected"]:
            reasons.append(f"progress {prog.get('done')}/{prog.get('expected')}")
    if arm["kind"] == "st" and arm["special"] is None:
        reasons.append("special-parity.json missing")
    return ids, correct, capped, not reasons, reasons


def check_ids(ids: list, base_ids: set, expected: int):
    """Refuse duplicate ids and any id set that differs from the baseline id set (PREREG s6: same ids)."""
    if len(ids) != len(set(ids)):
        dup = sorted({str(i) for i in ids if ids.count(i) > 1})[:5]
        raise Refused(f"duplicate ids (e.g. {dup})")
    extra = set(ids) - base_ids
    if extra:
        raise Refused(f"ids not in the 9d2z baseline: {len(extra)} (e.g. {sorted(map(str, extra))[:3]})")
    if len(ids) == expected and set(ids) != base_ids:
        raise Refused("complete leg with an id set different from the baseline")


def arm_gates(arm: dict, base_template: str, base_facts_ok: bool = True) -> list:
    """PREREG s7 gates for one toolcall arm. Returns human-readable trips (empty = clean)."""
    trips = []
    s = arm["summary"] or {}
    if arm["summary"] is not None:
        tp = s.get("tokenize_parity") or {}
        if tp.get("prompts") != TOKENIZE_PROMPTS or tp.get("mismatches_vs_hf") != 0:
            trips.append(f"tokenize parity {tp.get('prompts')} prompts / {tp.get('mismatches_vs_hf')} mismatches (want {TOKENIZE_PROMPTS} / 0)")
        if s.get("embedded_template_sha256") != base_template:
            trips.append("chat template differs from the baseline (NOT RUN, PREREG s2 / s7)")
    if arm["tokpar"] is not None:
        ent = arm["tokpar"]
        bad = sum(1 for e in ent if not e.get("identical"))
        if len(ent) != TOKENIZE_PROMPTS or bad:
            trips.append(f"tokenize_parity.json: {len(ent)} entries, {bad} not identical")
    if arm["special"] is not None:
        sp = arm["special"]
        if not (sp.get("n_items") == SPECIAL_N and sp.get("byte_equal") == SPECIAL_N and sp.get("mismatches") == 0):
            trips.append(f"special parity {sp.get('byte_equal')}/{sp.get('n_items')} byte-equal, {sp.get('mismatches')} mismatches (want {SPECIAL_N}/{SPECIAL_N}, 0)")
    if arm["harness_stop"]:
        trips.append("HARNESS-STOP present: " + ", ".join(os.path.basename(p) for p in arm["harness_stop"]))
    if arm["rows"]:
        recs = arm["rows"][:50]
        tids = {str(t.get("id")) for t in (s.get("transport_errors_this_session") or []) if t.get("id") is not None}
        bad = sum(1 for r in recs if r.get("outcome") == "checker_error" or str(r.get("id")) in tids)
        if bad > 5:
            trips.append(f"first-50 gate: {bad} harness failures in the first {len(recs)} records (limit 5)")
    if arm["kind"] == "s5":
        ba = sum(1 for r in arm["rows"] if r.get("budget_abort") is True)
        fq = sum(1 for r in arm["rows"] if r.get("force_quit") is True)
        if ba or fq:
            trips.append(f"S5 budget aborts {ba}, force quits {fq} (S5 INCONCLUSIVE, PREREG s7)")
    return trips


# ----------------------------------------------------------------------------- family evaluation

def paired_family(base_map: dict, rung_maps: dict, verdict_fn):
    """verdict_fn(stats, p_holm) -> (verdict, note). rung_maps: key -> map or None (leg not computable)."""
    stats = {k: paired_stats(m, base_map) for k, m in rung_maps.items() if m is not None}
    holm_adj = holm({k: s["p_raw"] for k, s in stats.items()})
    out = {}
    for k in RUNG_KEYS:
        s = stats.get(k)
        if s is None:
            out[k] = None
            continue
        ph = holm_adj[k] if holm_adj else None
        v, note = verdict_fn(s, ph)
        out[k] = dict(s, p_holm=ph, verdict=v, note=note)
    return out


def st_fn(s, ph):
    return st_verdict(s["diff_frac"], s["p_raw"], ph)


def s5_fn(s, ph):
    return s5_verdict(s["diff_frac"], s["ci_lo_pp"], s["p_raw"], ph)


def st_family_with_floor(base_st: dict, base_capped: set, rung_st: dict, rung_capped: dict):
    """PREREG s7 st capped rule. A floor (capped > 2 percent of 899) on the baseline or on a rung is resolved by
    scoring its capped rows both as recorded and as correct (all combinations). If any rung's verdict moves
    across combinations, that rung is INCONCLUSIVE. Otherwise the recorded verdict stands, marked floor."""
    floor_base = len(base_capped) / ST_N > float(CAPPED_FLOOR)
    floor_rungs = [k for k in RUNG_KEYS if rung_st.get(k) is not None and len(rung_capped.get(k, ())) / ST_N > float(CAPPED_FLOOR)]
    flippable = ([("base", None)] if floor_base else []) + [("rung", k) for k in floor_rungs]
    recorded = paired_family(base_st, rung_st, st_fn)
    floor = {k: (k in floor_rungs) or (floor_base and recorded[k] is not None) for k in RUNG_KEYS}
    if not flippable:
        return recorded, {k: False for k in RUNG_KEYS}, []
    combos = []
    for bits in itertools.product((False, True), repeat=len(flippable)):
        b = dict(base_st)
        rm = {k: (dict(v) if v is not None else None) for k, v in rung_st.items()}
        for (kind, k), bit in zip(flippable, bits):
            if kind == "base":
                b = apply_flip(base_st, base_capped, bit)
            elif rm.get(k) is not None:
                rm[k] = apply_flip(rung_st[k], rung_capped[k], bit)
        combos.append(paired_family(b, rm, st_fn))
    final = {}
    moved = []
    for k in RUNG_KEYS:
        if recorded[k] is None:
            final[k] = None
            continue
        vs = {c[k]["verdict"] for c in combos if c[k] is not None}
        if len(vs) > 1:
            moved.append(k)
            final[k] = dict(recorded[k], verdict=INC, note=f"capped rows could change verdict {sorted(vs)}")
        else:
            final[k] = recorded[k]
    return final, floor, moved


# ----------------------------------------------------------------------------- evaluation

def evaluate(base: dict, rungs: dict, base_template: str, mode_full: bool, self_check: bool = False):
    """base, rungs: output of load_slug (+ 'refused', 'incomplete', 'gates' filled here).
    Returns the full result dict (json-ready after stripping Fractions)."""
    base_ids, base_correct, base_capped, base_ok, base_reasons = arm_facts(base["st"])
    _, base_s5_correct, _, base_s5_ok, base_s5_reasons = arm_facts(base["s5"])
    base_set = set(base_ids)
    res = {"baseline": {}, "rungs": {}, "mode": "full" if mode_full else "partial"}

    # ---- rung arms (refusal, incomplete, gates)
    st_maps, s5_maps, capped, legs = {}, {}, {}, {}
    for k in RUNG_KEYS:
        r = rungs[k]
        r["incomplete"], r["gates"], r["refused"] = [], [], None
        r["st_map"] = r["s5_map"] = None
        for kind in ("st", "s5"):
            arm = r[kind]
            if not arm["present"] and not arm["rows"]:
                r["incomplete"].append(f"{kind}: not started")
                continue
            ids, correct, cap, ok, reasons = arm_facts(arm)
            try:
                if ids:
                    check_ids(ids, base_set if kind == "st" else set(base["s5_ids"]), arm["expected"])
            except Refused as e:
                r["refused"] = f"{kind}: {e}"
                r["incomplete"].append(f"{kind}: refused")
                continue
            r["gates"] += [f"{kind}: {g}" for g in arm_gates(arm, base_template)]   # gates run on every present arm
            if not ok:
                r["incomplete"].append(f"{kind}: " + "; ".join(reasons))
                continue
            r[f"{kind}_map"] = correct
            if kind == "st":
                capped[k] = cap
        if not r["board"]["complete"]:
            r["incomplete"].append("board5: " + ("missing" if not r["board"]["present"] else "tasks missing"))
        if not r["speed"]["complete"]:
            r["incomplete"].append("speed: not complete")
        if not self_check:   # self-check feeds the baseline in as a rung: fit/agent rows exist only for the rungs
            if not r["fit"]["complete"]:
                r["incomplete"].append("fit: not complete (fit-f16 / fit-q8_0)")
            if not r["agent"]["complete"]:
                r["incomplete"].append("agent: not complete")
        st_maps[k] = r["st_map"]
        s5_maps[k] = r["s5_map"]

    # ---- baseline maps for S5 ids
    base_s5_map = base_s5_correct
    base_s5_id_set = set(base["s5_ids"])

    # ---- st with floor / sensitivity
    st_final, st_floor, st_moved = st_family_with_floor(base_correct, base_capped, st_maps, capped)
    # ---- S5 family (no capped concept)
    s5_final = paired_family(base_s5_map, s5_maps, s5_fn)

    # ---- board5
    base_scores = base["board"]["scores"]
    base_q = round(sum(base_scores.values()) / 5, 2)
    for k in RUNG_KEYS:
        r = rungs[k]
        if r["board"]["complete"]:
            sc = r["board"]["scores"]
            qa = round(sum(sc.values()) / 5, 2)
            lower = sum(1 for t in BOARD_TASKS if sc[t] < base_scores[t])
            r["board_out"] = {"scores": sc, "q_avg": qa, "delta": round(qa - BASE_QAVG, 2), "lower_tasks": lower,
                              "verdict": board_verdict(qa, lower)}
        else:
            r["board_out"] = {"scores": r["board"]["scores"], "q_avg": None, "delta": None, "lower_tasks": None, "verdict": INC}

    # ---- per-rung verdicts
    family_complete = all(st_final[k] is not None for k in RUNG_KEYS)
    s5_family_complete = all(s5_final[k] is not None for k in RUNG_KEYS)
    for k in RUNG_KEYS:
        r = rungs[k]
        st_v = st_final[k]
        s5_v = s5_final[k]
        st_verdict_s = st_v["verdict"] if st_v else INC
        s5_verdict_s = s5_v["verdict"] if s5_v else INC
        s5_leg_gates = [g for g in r["gates"] if g.startswith("s5:") and "budget" in g]
        if s5_leg_gates:
            s5_verdict_s = INC
        if r["refused"]:
            st_verdict_s = s5_verdict_s = INC
        if k in st_moved:
            st_verdict_s = INC
        board_v = r["board_out"]["verdict"]
        trips = [g for g in r["gates"]]
        rv = rung_verdict(st_verdict_s, s5_verdict_s, board_v, trips, r["incomplete"] + ([r["refused"]] if r["refused"] else []))
        pend_note = ""
        if rv == PEND:
            pend_note = f"Holm family {sum(1 for kk in RUNG_KEYS if st_final[kk] is not None)} of 4 (st) / {sum(1 for kk in RUNG_KEYS if s5_final[kk] is not None)} of 4 (S5) rungs present"
        res["rungs"][k] = {
            "slug": r["slug"],
            "st": ({kk: v for kk, v in st_v.items()} if st_v else None),
            "st_verdict": st_verdict_s,
            "st_floor": bool(st_floor.get(k)),
            "st_moved": k in st_moved,
            "s5": (dict(s5_v) if s5_v else None),
            "s5_verdict": s5_verdict_s,
            "board": r["board_out"],
            "speed": speed_block(r, base),
            "gates": r["gates"],
            "incomplete": r["incomplete"],
            "refused": r["refused"],
            "verdict": rv,
            "pending_note": pend_note,
            "resume": (("resume: rerun the rung body for %s; completed legs are skipped" % r["slug"]) if r["incomplete"] and not r["refused"] else ""),
            "comparator_context": None,
        }
    res["family"] = {"st_complete": family_complete, "s5_complete": s5_family_complete}
    res["baseline"] = {
        "st_ids": len(base_ids), "st_correct": sum(base_correct.values()), "st_capped": len(base_capped),
        "s5_entries": len(base["s5_ids"]), "s5_correct": sum(base_s5_map.values()),
        "board": base_scores, "q_avg": base_q,
        "speed": speed_block(None, base),
    }
    return res


def speed_block(r, base):
    """Speed is reported only (PREREG s6). Ratios vs 9d2z measured values."""
    b = base["speed"]["records"]
    bd0, bd64, bs64 = speed_tps(b, "f16_kv", 0), speed_tps(b, "f16_kv", 65536), speed_tps(b, "served_q4_mtp2_f16", 65536)
    if r is None:
        return {"base_d0": bd0, "base_d64k_nodraft": bd64, "base_d64k_served": bs64}
    rec = r["speed"]["records"]
    d0, d64, s64 = speed_tps(rec, "f16_kv", 0), speed_tps(rec, "f16_kv", 65536), speed_tps(rec, "served_q4_mtp2_f16", 65536)
    ratio = lambda a, b_: round(a / b_, 3) if (a and b_) else None
    r64 = ratio(d64, bd64)
    acc, n = speed_acc(rec, "served_q4_mtp2_f16", 65536)
    return {"d0": d0, "d64k": d64, "served64": s64, "ratio_d0": ratio(d0, bd0), "ratio_d64k_nodraft": r64,
            "ratio_served64": ratio(s64, bs64), "speed_win_nodraft_d64k": bool(r64 and r64 >= SPEED_WIN),
            "served64_acceptance": acc, "served64_drafts": n}


def baseline_check(base: dict, base_template: str):
    """Self-check against the PREREG numbers. Gating = verdict inputs (st, S5, board5, gates). Non-gating = speed text."""
    rows = []

    def add(name, prereg, measured, gating, ok=None):
        if ok is None:
            ok = (abs(float(measured) - float(prereg)) < 1e-9) if isinstance(prereg, (int, float)) and isinstance(measured, (int, float)) else (measured == prereg)
        rows.append({"check": name, "prereg": prereg, "measured": measured, "gating": gating, "ok": bool(ok)})

    ids, correct, capped, _, _ = arm_facts(base["st"])
    add("st-on unique ids (of 899)", ST_N, len(set(ids)), True, ok=(len(set(ids)) == ST_N == len(ids)))
    add("st-on correct, unique ids", PREREG["st_correct"], sum(correct.values()), True)
    _, s5c, _, _, _ = arm_facts(base["s5"])
    add("S5 correct (of 100)", PREREG["s5_correct"], sum(s5c.values()), True, ok=(len(s5c) == S5_N and sum(s5c.values()) == PREREG["s5_correct"]))
    for t, v in BASE_BOARD.items():
        add(f"board5 {t}", v, base["board"]["scores"].get(t), True)
    qa = round(sum(base["board"]["scores"].values()) / 5, 2) if base["board"]["complete"] else None
    add("board5 q_avg", BASE_QAVG, qa, True)
    add("speed no-draft d0 tok/s (f16_kv depth 0)", PREREG["d0"], speed_tps(base["speed"]["records"], "f16_kv", 0), False)
    add("speed no-draft d64k tok/s (f16_kv depth 65536)", PREREG["d64"], speed_tps(base["speed"]["records"], "f16_kv", 65536), False)
    add("speed as-served d64k tok/s (served_q4_mtp2_f16)", PREREG["served64"], speed_tps(base["speed"]["records"], "served_q4_mtp2_f16", 65536), False)
    acc, n = speed_acc(base["speed"]["records"], "served_q4_mtp2_f16", 65536)
    add("as-served d64k draft acceptance (PREREG caveat)", PREREG["served64_acc"], f"{acc} over {n} drafts", False,
        ok=(acc == 1.0 and n == 170))
    tsum = (base["st"]["summary"] or {}).get("embedded_template_sha256")
    add("served chat template sha (summary; PREREG frozen value is the GGUF-embedded 50383841..., checked by the body)", TEMPLATE_SERVED_SHA, tsum, False)
    gate_trips = arm_gates(base["st"], base_template) + arm_gates(base["s5"], base_template)
    add("9d2z own s7 gates clean (tokenize parity, special parity, template, S5 budget/force)", "0 trips", f"{len(gate_trips)} trips", True,
        ok=not gate_trips)
    gating_ok = all(r["ok"] for r in rows if r["gating"])
    return {"rows": rows, "gating_ok": gating_ok, "non_gating_mismatch": [r["check"] for r in rows if not r["gating"] and not r["ok"]]}


def cmp_context(results: str, inp: Inputs, base: dict):
    """Qwen3.8-27B Q6_K numbers beside each rung. CONTEXT ONLY, never enters a verdict."""
    st = load_arm(results, CMP_SLUG, "st", inp)
    s5 = load_arm(results, CMP_SLUG, "s5", inp)
    _, st_c, _, _, _ = arm_facts(st)
    _, s5_c, _, _, _ = arm_facts(s5)
    q = load_board(results, CMP_SLUG, inp)
    qa = round(sum(q["scores"].values()) / 5, 2) if q["complete"] else None
    sp = base["speed"]["records"]
    return {
        "label": "Qwen3.8-27B Q6_K (CONTEXT ONLY, never enters a verdict)",
        "st": f"{sum(st_c.values())}/{len(st_c)}" if st_c else "n/a",
        "s5": f"{sum(s5_c.values())}/{len(s5_c)}" if s5_c else "n/a",
        "q_avg": qa,
        "speed_d0_nodraft": speed_tps(sp, "cmp_q6k_f16", 0),
        "speed_d64k_nodraft": speed_tps(sp, "cmp_q6k_f16", 65536),
        "speed_d64k_served": speed_tps(sp, "served_q6_mtp2_f16", 65536),
    }


# ----------------------------------------------------------------------------- output

def fmt_pct(x):
    return "n/a" if x is None else f"{x:+.2f}"


def render_md(res: dict, bcheck: dict, cmp: dict, status: str) -> str:
    L = []
    L += ["# q4ladder readout: item 9d5 (Qwen4-35B-A3B quant ladder R1..R4 vs 9d2z UD-Q4_K_M)", "",
          f"status: {status}. Generated by q4ladder_readout.py, every number read from a result file; CPU only, read-only.",
          "Rules: PREREG.md s6 (verdicts) and s7 (gates), applied unchanged. Q3.8-27B Q6_K is CONTEXT ONLY.", ""]
    L += ["## baseline self-check (9d2z counted)", "", "| check | PREREG | measured | gating | ok |", "|---|---|---|---|---|"]
    for r in bcheck["rows"]:
        L.append(f"| {r['check']} | {r['prereg']} | {r['measured']} | {'yes' if r['gating'] else 'no (speed/caveat)'} | {'OK' if r['ok'] else 'MISMATCH'} |")
    L += ["", f"verdict inputs reproduced: {'YES' if bcheck['gating_ok'] else 'NO'}; non-gating mismatches: {', '.join(bcheck['non_gating_mismatch']) or 'none'}", ""]

    L += ["## st: paired on 899 ids (rung minus 9d2z); Holm across 4 rungs, alpha 0.05", "",
          "| rung | n | rung correct | 9d2z correct | rung only | 9d2z only | diff pp | p exact | p Holm | verdict | note | Q6_K (context) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in RUNG_KEYS:
        s = res["rungs"][k]["st"]
        rr = res["rungs"][k]
        if s:
            L.append(f"| {k} {rr['slug']} | {s['n']} | {s['rung_correct']} | {s['base_correct']} | {s['rung_only']} | {s['base_only']} | {s['diff_pp']:+.2f} | {s['p_raw']} | {s['p_holm'] if s['p_holm'] is not None else 'pending'} | {rr['st_verdict']} | {s['note'] or ('floor' if rr['st_floor'] else '')}{' capped-flip moved' if rr['st_moved'] else ''} | {cmp['st']} |")
        else:
            L.append(f"| {k} {rr['slug']} | not computed | | | | | | | | {rr['st_verdict']} | {'; '.join(rr['incomplete']) or ''} | {cmp['st']} |")
    L += ["", "## S5: paired on 100 entries; 95% paired CI (Wald on discordant pairs, rig 9d1 form)", "",
          "| rung | rung correct | 9d2z correct | rung only | 9d2z only | diff pp | CI95 lo | CI95 hi | p exact | p Holm | verdict | Q6_K (context) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in RUNG_KEYS:
        s = res["rungs"][k]["s5"]
        rr = res["rungs"][k]
        if s:
            L.append(f"| {k} | {s['rung_correct']} | {s['base_correct']} | {s['rung_only']} | {s['base_only']} | {s['diff_pp']:+.2f} | {s['ci_lo_pp']:+.2f} | {s['ci_hi_pp']:+.2f} | {s['p_raw']} | {s['p_holm'] if s['p_holm'] is not None else 'pending'} | {rr['s5_verdict']} | {cmp['s5']} |")
        else:
            L.append(f"| {k} | not computed | | | | | | | | | {rr['s5_verdict']} | {cmp['s5']} |")
    L += ["", "## board5 (think-off, greedy): q_avg vs 9d2z 90.95", "",
          "| rung | mmlu | arc | hellaswag | humaneval | gsm8k | q_avg | delta | lower tasks | verdict | Q6_K q_avg (context) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L.append(f"| 9d2z | " + " | ".join(str(res['baseline']['board'][t]) for t in BOARD_TASKS) + f" | {res['baseline']['q_avg']} | - | - | - | {cmp['q_avg']} |")
    for k in RUNG_KEYS:
        b = res["rungs"][k]["board"]
        sc = " | ".join(str(b["scores"][t]) for t in BOARD_TASKS)
        L.append(f"| {k} | {sc} | {b['q_avg']} | {fmt_pct(b['delta'])} | {b['lower_tasks']} | {b['verdict']} | {cmp['q_avg']} |")
    L += ["", "## speed (reported only, never in a verdict; ratio to 9d2z measured values)", "",
          "| rung | d0 no-draft | ratio | d64k no-draft | ratio | as-served d64k | ratio | served64 acceptance (drafts) | flag |",
          "|---|---|---|---|---|---|---|---|---|"]
    bs = res["baseline"]["speed"]
    L.append(f"| 9d2z UD-Q4_K_M | {bs['base_d0']} | 1.000 | {bs['base_d64k_nodraft']} | 1.000 | {bs['base_d64k_served']} | 1.000 | see caveat | |")
    for k in RUNG_KEYS:
        sp = res["rungs"][k]["speed"]
        if not sp:
            continue
        flag = "SPEED WIN (no-draft d64k >= 1.10)" if sp.get("speed_win_nodraft_d64k") else ""
        L.append(f"| {k} | {sp.get('d0')} | {sp.get('ratio_d0')} | {sp.get('d64k')} | {sp.get('ratio_d64k_nodraft')} | {sp.get('served64')} | {sp.get('ratio_served64')} | {sp.get('served64_acceptance')} ({sp.get('served64_drafts')}) | {flag} |")
    L += ["", f"context (never in a verdict): Q6_K no-draft d0 {cmp['speed_d0_nodraft']}, d64k {cmp['speed_d64k_nodraft']}; as-served d64k {cmp['speed_d64k_served']} tok/s.",
          "9d2z as-served 64k caveat: the counted speed.json reads acceptance 0.8511 over 188 drafts (PREREG says 1.000 over 170); a repetitive-text caveat applies, the number is reported as measured.", ""]
    L += ["## gates and legs (PREREG s7)", "", "| rung | incomplete legs | gate trips | refused |", "|---|---|---|---|"]
    for k in RUNG_KEYS:
        rr = res["rungs"][k]
        L.append(f"| {k} | {'; '.join(rr['incomplete']) or 'none'} | {'; '.join(rr['gates']) or 'none'} | {rr['refused'] or 'none'} |")
    L += ["", "## per-rung verdict (PREREG s6)", "", "| rung | st | S5 | board5 | rung verdict | notes |", "|---|---|---|---|---|---|"]
    for k in RUNG_KEYS:
        rr = res["rungs"][k]
        notes = []
        if rr["pending_note"]:
            notes.append(rr["pending_note"])
        if rr["resume"]:
            notes.append(rr["resume"])
        if rr["gates"] or rr["incomplete"]:
            notes.append("INCONCLUSIVE by gate or incomplete leg")
        L.append(f"| {k} {rr['slug']} | {rr['st_verdict']} | {rr['s5_verdict']} | {rr['board']['verdict']} | **{rr['verdict']}** | {'; '.join(notes)} |")
    L += ["", "Rung rule: FALLS BEHIND if st or S5 is FALLS BEHIND; HOLDS if st, S5 and board5 all HOLDS; else INCONCLUSIVE. Any gate trip or incomplete leg makes the rung INCONCLUSIVE (PREREG s7 header).", ""]
    return "\n".join(L) + "\n"


def write_outputs(out_dir: str, res: dict, md: str, inp: Inputs, extra: dict):
    os.makedirs(out_dir, exist_ok=True)
    payload = json.loads(json.dumps(res, default=lambda o: float(o) if isinstance(o, Fraction) else str(o)))
    payload["inputs"] = {p: h for p, h in sorted(inp.files.items())}
    payload.update(extra)
    with open(os.path.join(out_dir, "readout.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, sort_keys=False)
    with open(os.path.join(out_dir, "readout.md"), "w", encoding="utf-8") as fh:
        fh.write(md)


def guard_out(out: str, results: str):
    real = os.path.realpath(os.path.expanduser(out))
    banned = [os.path.realpath(os.path.expanduser(results))] + [os.path.realpath(os.path.expanduser(p)) for p in _OUT_GUARD_PATHS]
    for b in banned:
        if real == b or real.startswith(b + os.sep):
            raise SystemExit(f"refused --out {out}: inside a protected tree ({b})")
    for f in _OUT_GUARD_FILES:
        if real == os.path.realpath(os.path.expanduser(f)):
            raise SystemExit(f"refused --out {out}: is a frozen file")


# ----------------------------------------------------------------------------- main

def run(results: str, agent_root: str, allow_partial: bool, self_check: bool, out: str | None, log=print) -> int:
    inp = Inputs()
    base = load_slug(results, agent_root, BASE_SLUG, inp)
    base["s5_ids"] = [r.get("id") for r in base["s5"]["rows"]]
    base_template = (base["st"]["summary"] or {}).get("embedded_template_sha256")
    bcheck = baseline_check(base, base_template)
    log("baseline self-check: " + ("verdict inputs reproduce 9d2z" if bcheck["gating_ok"] else "VERDICT INPUTS DO NOT REPRODUCE 9d2z"))
    for r in bcheck["rows"]:
        if not r["ok"]:
            log(f"  MISMATCH {r['check']}: PREREG {r['prereg']} vs measured {r['measured']} ({'gating' if r['gating'] else 'non-gating'})")
    if not bcheck["gating_ok"]:
        return 5

    if self_check:
        rungs = {k: load_slug(results, agent_root, BASE_SLUG, inp) for k in RUNG_KEYS}
    else:
        rungs = {k: load_slug(results, agent_root, RUNG_SLUG[k], inp) for k in RUNG_KEYS}
    present = {k: (rungs[k]["st"]["present"] or rungs[k]["s5"]["present"] or rungs[k]["board"]["present"]) for k in RUNG_KEYS}
    n_present = sum(1 for v in present.values() if v)
    all_present = n_present == 4
    res = evaluate(base, rungs, base_template, mode_full=all_present, self_check=self_check)
    cmp = cmp_context(results, inp, base)
    for k in RUNG_KEYS:
        rr = res["rungs"][k]
        rr["comparator_context"] = cmp
        if not present[k]:
            rr["incomplete"].append("rung not started")
            rr["verdict"] = INC
        if rr["incomplete"] and not rr["refused"] and not rr["resume"]:
            rr["resume"] = f"resume: rerun the rung body for {rr['slug']}; completed legs are skipped"
    refused = [k for k in RUNG_KEYS if res["rungs"][k]["refused"]]
    # a Holm family with a missing rung is a resume, not a verdict, in full mode
    for k in RUNG_KEYS:
        rr = res["rungs"][k]
        if rr["verdict"] == PEND and all_present is False and not allow_partial:
            rr["verdict"] = INC
            rr["pending_note"] = (rr["pending_note"] or "") + " (full mode: Holm family incomplete, resume)"
    complete = all_present and not any(res["rungs"][k]["incomplete"] or res["rungs"][k]["refused"] for k in RUNG_KEYS)
    if complete:
        status = "COMPLETE"
    elif allow_partial:
        status = "PARTIAL (not a final readout; Holm-dependent verdicts withheld)"
    else:
        status = "INCOMPLETE (resume; verdicts INCONCLUSIVE where a leg is missing)"
    md = render_md(res, bcheck, cmp, status)
    for k in RUNG_KEYS:
        log(f"{k} {RUNG_SLUG[k]}: {res['rungs'][k]['verdict']}")
    log(f"status: {status}")
    extra = {"baseline_check": bcheck, "status": status, "rungs_present": n_present, "allow_partial": allow_partial,
             "self_check": self_check, "complete": complete}
    if out:
        write_outputs(out, res, md, inp, extra)
        log(f"wrote {os.path.join(out, 'readout.md')} and readout.json")
    else:
        log(md)
    if refused:
        return 4
    if complete or allow_partial or self_check:
        return 0
    return 3



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="q4ladder paired readout (PREREG s6, s7). Read-only on results; writes only --out.")
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    ap.add_argument("--agent-root", default=DEFAULT_AGENT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--self-check", action="store_true", help="9d2z baseline fed in as every rung: must read HOLDS everywhere")
    a = ap.parse_args(argv)
    results = os.path.expanduser(a.results)
    if a.out:
        guard_out(a.out, results)
    return run(results, os.path.expanduser(a.agent_root), a.allow_partial, a.self_check, a.out)


if __name__ == "__main__":
    sys.exit(main())

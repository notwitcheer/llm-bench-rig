#!/usr/bin/env python3
"""rev 2 estimates (PREREG A2): per-leg card minutes derived from files, written to nb/est-rev2.env (read by the item) and est-rev2.json (basis per leg).
decode tok/s and prefill tok/s come from the smoke speed and server-timings files (argv), token volumes from the comparator result files.
usage: est_rev2.py <qwen4_smoke_speed.json> <qwen4_agent_server_timings.json> <out_dir>"""
import json, math, sys
from pathlib import Path

SPEED, TIMINGS, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
BR = Path.home() / "benchmark-rig/results"
AT = Path.home() / "agenttest-v2/results/c1/qwen38-27b-q6k/summary.json"
sp = json.load(open(SPEED))
dec = next(r["decode_tps"] for r in sp["records"] if r.get("config") == "f16_kv" and r.get("depth") == 0 and r.get("decode_tps"))
tm = json.load(open(TIMINGS))
pre = (tm.get("prefill_tps_requests_ge256tok") or {}).get("p50") or 9000.0
LOAD = 2.0  # min per server start (smoke: 3.0 s warm; cold 23 GB file not measured, UNVERIFIED)


def jsum(path, keys):
    tot, n = 0, 0
    for line in open(path):
        r = json.loads(line); n += 1
        for k in keys:
            if r.get(k) is not None:
                tot += r[k]; break
    return tot, n


legs, basis = {}, {}
c, n = jsum(BR / "toolcall-v1/qwen3-8-27b-q6-k-st-on/items.jsonl", ["completion_tokens"])
p, _ = jsum(BR / "toolcall-v1/qwen3-8-27b-q6-k-st-on/items.jsonl", ["prompt_tokens"])
legs["q4_tc_st"] = math.ceil(c / dec / 60 + p / pre / 60 + LOAD)
basis["q4_tc_st"] = f"comparator Q6_K st-on {n} items, {c} completion tokens / {dec:.1f} decode tok/s + {p} prompt tokens / {pre:.0f} prefill tok/s + {LOAD} min load"
c, n = jsum(BR / "toolcall-v1/qwen3-8-27b-q6-k-s5-on/multi_turn.jsonl", ["completion_tokens"])
legs["q4_tc_s5"] = math.ceil(c / dec / 60 + LOAD)
basis["q4_tc_s5"] = f"comparator Q6_K s5-on {n} entries, {c} completion tokens / {dec:.1f} decode tok/s + {LOAD} min load (prefill ignored: cache_prompt on)"
at = json.load(open(AT))
legs["q4_agent"] = math.ceil(at["wall_s_total"] / 60 + 3)
basis["q4_agent"] = f"c1 comparator wall_s_total {at['wall_s_total']} s (30 tasks, Hermes 9bda188) + 3 min load; UNVERIFIED for Qwen4 decode"
legs["cmp_agent"] = math.ceil(at["wall_s_total"] / 60 + 3)
basis["cmp_agent"] = "same as q4_agent: the c1 row itself (same bolt build cd0a5b6a1), 30 tasks, wall_s_total " + str(at["wall_s_total"]) + " s + 3 min"
secs = 0
for f in ("gpqa_tokens.jsonl",):
    pass
g, gn = jsum(BR / "qwen3-8-27b-q6-k-thinkon-rerun/gpqa_tokens.jsonl", ["completion_tokens", "tokens", "n_tokens"])
legs["q4_gpqa"] = math.ceil(g / dec / 60 + LOAD) if g else 120
basis["q4_gpqa"] = f"comparator think-on gpqa {gn} items, {g} completion tokens / {dec:.1f} decode tok/s + {LOAD} min" if g else "no token sidecar read: fallback 120 min UNVERIFIED"
a, an = jsum(BR / "qwen3-8-27b-q6-k-matharena-32k/ma_aime_2026_tokens.jsonl", ["completion_tokens", "tokens", "n_tokens"])
legs["q4_aime"] = math.ceil(a / dec / 60 + LOAD) if a else 90
basis["q4_aime"] = f"comparator aime 2026 {an} problems, {a} completion tokens / {dec:.1f} decode tok/s + {LOAD} min" if a else "no token sidecar read: fallback 90 min UNVERIFIED"
board = sum(json.load(open(BR / "qwen3-8-27b-q6-k" / f))["elapsed_s"] for f in ("hellaswag_detail.json", "arc_challenge_detail.json", "humaneval_detail.json", "gsm8k_detail.json"))
legs["q4_board5"] = math.ceil(board / 60)
basis["q4_board5"] = f"comparator elapsed_s of hellaswag+arc+humaneval+gsm8k = {board:.0f} s (mmlu elapsed not recorded: UNVERIFIED, adds to this). Q6_K board ran on another engine build"
legs["q4_speed"] = 20
basis["q4_speed"] = "PROVISIONAL: about 15 server starts (2 cold 23 GB loads not measured) + 256-token decodes + depth prefills at the smoke prefill rate"
legs["q4_fit"] = 20
basis["q4_fit"] = "PROVISIONAL: smoke fit ran 2 points at 3.0 s load; the full ladder is not run in smoke"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "est-rev2.env").write_text("".join(f"{k} {v}\n" for k, v in legs.items()))
(OUT / "est-rev2.json").write_text(json.dumps({"decode_tps": dec, "prefill_tps": pre, "load_min": LOAD,
                                                "legs": {k: {"est_min": v, "basis": basis[k]} for k, v in legs.items()}}, indent=1))
order = ["q4_fit", "q4_speed", "q4_tc_s5", "q4_tc_st", "q4_agent", "cmp_agent", "q4_board5", "q4_gpqa", "q4_aime"]
cum = 0
for k in order:
    cum += legs[k]
    print(f"{k:10s} {legs[k]:4d} min  cumulative {cum:4d}  basis: {basis[k]}")
print("decode", round(dec, 2), "prefill", round(pre), "block 179 min (14:10) and 299 min (01:10)")

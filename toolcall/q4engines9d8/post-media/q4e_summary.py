#!/usr/bin/env python3
"""q4e_summary.py: frozen readout & paired statistical analysis for 9d8-qwen4-engines.
Includes --selftest verifying paired McNemar, paired CI, speed/race aggregation, and verdict rules.
"""
import argparse, glob, json, math, os, statistics, tempfile


def exact_mcnemar_p(b, c):
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    half_n = n * math.log(0.5)
    tail = 0.0
    for i in range(k + 1):
        lp = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + half_n
        tail += math.exp(lp)
    return min(1.0, 2.0 * tail)


def paired_diff_ci(a_ok, b_ok, z=1.959963984540054):
    """Paired proportion difference (b - a) with paired Wald CI and exact McNemar p-value."""
    assert len(a_ok) == len(b_ok)
    n = len(a_ok)
    if n == 0:
        return {
            "n": 0, "a_rate": None, "b_rate": None, "diff_pp": None,
            "ci_lo_pp": None, "ci_hi_pp": None, "b_only": 0, "a_only": 0, "mcnemar_p": 1.0,
        }
    n11 = sum(1 for x, y in zip(a_ok, b_ok) if x and y)
    n10 = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    n01 = sum(1 for x, y in zip(a_ok, b_ok) if not x and y)
    n00 = n - n11 - n10 - n01
    pa = (n11 + n10) / n
    pb = (n11 + n01) / n
    diff = pb - pa
    var = max(0.0, ((n10 + n01) - ((n01 - n10) ** 2) / n)) / (n * n)
    half = ((z * z) / (n + z * z)) if var == 0.0 else (z * math.sqrt(var))
    return {
        "n": n,
        "a_pass": n11 + n10,
        "b_pass": n11 + n01,
        "a_rate": round(pa, 4),
        "b_rate": round(pb, 4),
        "diff_pp": round(diff * 100.0, 2),
        "ci_lo_pp": round((diff - half) * 100.0, 2),
        "ci_hi_pp": round((diff + half) * 100.0, 2),
        "both_pass": n11,
        "a_only": n10,
        "b_only": n01,
        "both_fail": n00,
        "mcnemar_p": round(exact_mcnemar_p(n10, n01), 6),
    }


def quality_verdict(paired, margin_pp=-2.0):
    """Pre-registered quality verdict vs llamacpp-mtp baseline (PREREG.md):
    HOLDS if paired 95% CI lower bound >= margin_pp (-2.0 pp);
    REGRESSES if paired 95% CI upper bound < 0 and mcnemar_p < 0.05;
    INCONCLUSIVE otherwise.
    """
    if paired["n"] == 0:
        return "MISSING"
    if paired["ci_lo_pp"] is not None and paired["ci_lo_pp"] >= margin_pp:
        return "HOLDS"
    if paired["ci_hi_pp"] is not None and paired["ci_hi_pp"] < 0.0 and paired["mcnemar_p"] < 0.05:
        return "REGRESSES"
    return "INCONCLUSIVE"


def load_tc_jsonl(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            rows[r["id"]] = r
    return rows


def summarize_tc_arm(rows):
    if not rows:
        return None
    n = len(rows)
    ok = sum(1 for r in rows.values() if r.get("valid"))
    outcomes = {}
    by_cat = {}
    http_errs = 0
    tot_pred_n = 0
    tot_pred_ms = 0.0
    tot_draft_n = 0
    tot_draft_acc = 0
    for r in rows.values():
        o = r.get("outcome", "unknown")
        outcomes[o] = outcomes.get(o, 0) + 1
        if o == "http_error":
            http_errs += 1
        c = r.get("category", "unknown")
        by_cat.setdefault(c, [0, 0])
        by_cat[c][1] += 1
        if r.get("valid"):
            by_cat[c][0] += 1
        if r.get("predicted_n"):
            tot_pred_n += int(r["predicted_n"])
        if r.get("predicted_ms"):
            tot_pred_ms += float(r["predicted_ms"])
        if r.get("draft_n"):
            tot_draft_n += int(r["draft_n"])
        if r.get("draft_n_accepted"):
            tot_draft_acc += int(r["draft_n_accepted"])
    return {
        "n": n,
        "pass": ok,
        "rate_pct": round(100.0 * ok / n, 2),
        "http_errors": http_errs,
        "outcomes": outcomes,
        "by_category": {
            k: {"pass": v[0], "n": v[1], "pct": round(100.0 * v[0] / v[1], 1)}
            for k, v in sorted(by_cat.items())
        },
        "weighted_srv_tok_s": round(tot_pred_n / (tot_pred_ms / 1000.0), 2) if tot_pred_ms > 0 else None,
        "draft_accept_rate": round(tot_draft_acc / tot_draft_n, 4) if tot_draft_n > 0 else None,
    }


def summarize_race_arm(race_dir, arm):
    takes = []
    for td in sorted(glob.glob(os.path.join(race_dir, f"{arm}-take*"))):
        gate_p = os.path.join(td, "gate", "gate.json")
        rec_p = os.path.join(td, "recount.json")
        done_p = os.path.join(td, "rec", "done.json")
        result_p = os.path.join(td, "rec", "result.json")
        go_p = os.path.join(td, "rec", "go-epoch.txt")
        gate = json.load(open(gate_p)) if os.path.exists(gate_p) else {}
        rec = json.load(open(rec_p)) if os.path.exists(rec_p) else {}
        done = json.load(open(done_p)) if os.path.exists(done_p) else {}
        # POST-MEDIA ONLY: the run wrote result.json + go-epoch.txt, not
        # done.json. Recover go-to-done wall time without touching frozen files.
        if not done and os.path.exists(result_p) and os.path.exists(go_p):
            result = json.load(open(result_p))
            go = float(open(go_p).read().split()[0])
            if result.get("end") == "done" and result.get("t"):
                done = {"elapsed_s": round(result["t"] - go, 2)}
        takes.append({
            "take": os.path.basename(td),
            "gate_ok": bool(gate.get("pass")),
            "wall_s": done.get("elapsed_s") or done.get("wall_s"),
            "srv_tokens": rec.get("new_series_final"),
            "usage_tokens": rec.get("exact_sum_predicted_n"),
            "recount_ok": rec.get("pass"),
            "hud_ok": rec.get("hud_ok"),
        })
    if not takes:
        return None
    pass_n = sum(1 for t in takes if t["gate_ok"])
    walls = [t["wall_s"] for t in takes if t["gate_ok"] and t["wall_s"]]
    return {
        "takes": takes,
        "pass": pass_n,
        "total": len(takes),
        "median_pass_wall_s": round(statistics.median(walls), 2) if walls else None,
    }


def build_readout(run_dir):
    speed = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "speed", "*.json"))):
        d = json.load(open(p))
        speed[d["arm"]] = {
            "load_s": d.get("load_s"),
            "weighted_srv_tok_s": d["decode"].get("weighted_srv_tok_s"),
            "weighted_wall_tok_s": d["decode"].get("weighted_wall_tok_s"),
            "median_srv_tok_s": d["decode"].get("median_srv_tok_s"),
            "draft_accept_rate": d["decode"].get("draft_accept_rate"),
            "peak_vram_mib": d.get("peak_vram_mib"),
            "pp16384_tok_s": (d.get("prefill") or {}).get("pp16384", {}).get("pp_tok_s"),
            "pp32768_tok_s": (d.get("prefill") or {}).get("pp32768", {}).get("pp_tok_s"),
        }

    tc_arms = {}
    tc_raw = {}
    for arm in ["llamacpp-mtp", "strata-mtp", "basalt-dflash2"]:
        p = os.path.join(run_dir, "toolcall", f"{arm}.jsonl")
        rows = load_tc_jsonl(p)
        if rows:
            tc_raw[arm] = rows
            tc_arms[arm] = summarize_tc_arm(rows)

    paired = {}
    base = tc_raw.get("llamacpp-mtp", {})
    for cmp_arm in ["strata-mtp", "basalt-dflash2"]:
        if base and cmp_arm in tc_raw:
            common = sorted(set(base.keys()) & set(tc_raw[cmp_arm].keys()))
            res = paired_diff_ci(
                [bool(base[i]["valid"]) for i in common],
                [bool(tc_raw[cmp_arm][i]["valid"]) for i in common],
            )
            res["verdict"] = quality_verdict(res) if len(common) >= 899 else f"PARTIAL({len(common)}/899)"
            paired[f"{cmp_arm}_vs_llamacpp-mtp"] = res
    if "strata-mtp" in tc_raw and "basalt-dflash2" in tc_raw:
        common = sorted(set(tc_raw["strata-mtp"].keys()) & set(tc_raw["basalt-dflash2"].keys()))
        res = paired_diff_ci(
            [bool(tc_raw["strata-mtp"][i]["valid"]) for i in common],
            [bool(tc_raw["basalt-dflash2"][i]["valid"]) for i in common],
        )
        paired["basalt-dflash2_vs_strata-mtp"] = res

    race = {}
    for arm in ["llamacpp-mtp", "strata-mtp", "basalt-dflash2"]:
        r = summarize_race_arm(os.path.join(run_dir, "race"), arm)
        if r:
            race[arm] = r

    return {"speed": speed, "toolcall": tc_arms, "paired_toolcall": paired, "race": race}


def render_md(ro):
    lines = [
        "# 9d8-qwen4-engines readout",
        "",
        "## Speed sweep (64K ctx, PLE in RAM, temp=0, thinking off)",
        "",
        "| arm | load s | srv tok/s | wall tok/s | draft acc | pp16k tok/s | pp32k tok/s | peak VRAM MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, v in ro["speed"].items():
        acc = f"{v['draft_accept_rate'] * 100:.1f}%" if v["draft_accept_rate"] is not None else "-"
        lines.append(
            f"| {arm} | {v['load_s']} | {v['weighted_srv_tok_s']} | {v['weighted_wall_tok_s']}"
            f" | {acc} | {v['pp16384_tok_s']} | {v['pp32768_tok_s']} | {v['peak_vram_mib']} |"
        )
    lines += [
        "",
        "## Paired BFCL v4 single-turn tool calling (899 frozen items, OpenAI /v1/chat/completions)",
        "",
    ]
    for arm, v in ro["toolcall"].items():
        lines.append(
            f"- **{arm}**: {v['pass']}/{v['n']} ({v['rate_pct']}%) | http_err={v['http_errors']}"
            f" | srv_tok/s={v['weighted_srv_tok_s']} | outcomes={v['outcomes']}"
        )
    for k, v in ro["paired_toolcall"].items():
        lines.append(
            f"- **{k}**: diff={v['diff_pp']:+.2f} pp (95% CI [{v['ci_lo_pp']:+.2f}, {v['ci_hi_pp']:+.2f}] pp,"
            f" a_only={v['a_only']}, b_only={v['b_only']}, McNemar p={v['mcnemar_p']}) -> **{v.get('verdict', '-')}**"
        )
    lines += ["", "## Real Hermes Agent fix-shopcart race", ""]
    for arm, v in ro["race"].items():
        lines.append(f"- **{arm}**: {v['pass']}/{v['total']} gate PASS | median pass wall={v['median_pass_wall_s']} s")
    return "\n".join(lines) + "\n"


def selftest():
    a = [True] * 780 + [False] * 119
    b_hold = [True] * 778 + [False] * 121
    p_hold = paired_diff_ci(a, b_hold)
    assert quality_verdict(p_hold) == "HOLDS", f"expected HOLDS got {p_hold}"

    b_reg = [True] * 740 + [False] * 159
    p_reg = paired_diff_ci(a, b_reg)
    assert quality_verdict(p_reg) == "REGRESSES", f"expected REGRESSES got {p_reg}"

    with tempfile.TemporaryDirectory() as td:
        os.makedirs(f"{td}/speed")
        os.makedirs(f"{td}/toolcall")
        os.makedirs(f"{td}/race")
        json.dump(
            {
                "arm": "basalt-dflash2",
                "load_s": 16.0,
                "decode": {
                    "weighted_srv_tok_s": 900.0,
                    "weighted_wall_tok_s": 880.0,
                    "median_srv_tok_s": 910.0,
                    "draft_accept_rate": 0.75,
                },
                "prefill": {"pp16384": {"pp_tok_s": 4000.0}, "pp32768": {"pp_tok_s": 3500.0}},
                "peak_vram_mib": 21284,
            },
            open(f"{td}/speed/basalt-dflash2.json", "w"),
        )
        with open(f"{td}/toolcall/llamacpp-mtp.jsonl", "w") as f1, open(f"{td}/toolcall/basalt-dflash2.jsonl", "w") as f2:
            for i in range(899):
                f1.write(json.dumps({"id": f"simple_python_{i}", "category": "simple_python", "valid": i < 780, "outcome": "correct" if i < 780 else "wrong_call", "predicted_n": 100, "predicted_ms": 300.0}) + "\n")
                f2.write(json.dumps({"id": f"simple_python_{i}", "category": "simple_python", "valid": i < 778, "outcome": "correct" if i < 778 else "wrong_call", "predicted_n": 100, "predicted_ms": 120.0}) + "\n")
        ro = build_readout(td)
        assert ro["paired_toolcall"]["basalt-dflash2_vs_llamacpp-mtp"]["verdict"] == "HOLDS"
        md = render_md(ro)
        assert "basalt-dflash2" in md and "HOLDS" in md
    print("SELFTEST_OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    ro = build_readout(args.run_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(ro, open(os.path.join(args.out_dir, "readout.json"), "w"), indent=2)
    open(os.path.join(args.out_dir, "readout.md"), "w").write(render_md(ro))
    print(f"WROTE_READOUT {args.out_dir}")


if __name__ == "__main__":
    main()

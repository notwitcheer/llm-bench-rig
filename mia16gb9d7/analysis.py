#!/usr/bin/env python3
"""9d7 readout: turns out/legs/*.json (written by runner.py) into the pre-registered verdict.

Outputs (in --out): readout.json, summary.json, readout.md, line1.txt

Verdict rule (pre-registered in the 9d7 PREREG.md; same verdict rule as 9d4/9d6):
  REPRODUCED          startup + short_text + tool_call pass, and every ctx leg passed, AND the
                      measured peak VRAM is at or below CAP_MIB (under 16 GiB).
  REPRODUCED ON 32 GB, NOT UNDER 16 GB
                      the same full pass, but the measured peak exceeds CAP_MIB. Never plain REPRODUCED.
  REPRODUCED, CAP NOT MEASURED
                      the same full pass with no VRAM samples: the 16 GiB outcome is unknown.
  PARTIAL             startup + short_text + tool_call pass, but a ctx leg is missing or failed.
                      Over the cap it reads PARTIAL ON 32 GB, NOT UNDER 16 GB.
  NOT REPRODUCED HERE startup, short_text or tool_call failed with failure_class model/oom.
  HARNESS             a failure with failure_class harness (missing arch, unsupported flag,
                      wrong template, our harness fault). Reported with NOT REPRODUCED HERE.
  INCOMPLETE          the run stopped before the short/tool legs (or no startup record) so
                      nothing can be decided yet.

Cap rule: --gpu_split 16 is a requested load budget (cap_requested_by_budget). Enforcement is the
measured outcome only: the 16 GiB claim holds only when the measured peak VRAM (nvidia-smi, sampled
1 Hz, whole-card used memory) stays at or below CAP_MIB. Over the cap the verdict carries the explicit
"NOT UNDER 16 GB" suffix, so a full pass can never read as a plain REPRODUCED.

Synthetic fixtures (test_analysis.py) carry "synthetic": true and every output says SYNTHETIC.
"""
import argparse
import glob
import json
import os
import sys

CAP_MIB = 16 * 1024
CTX_LEGS = ["ctx_8192", "ctx_32768", "ctx_65536", "ctx_131072", "ctx_262144"]


def load_legs(out_dir):
    legs = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "legs", "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        legs[rec["leg"]] = rec
    return legs


def verdict_of(legs):
    startup = legs.get("startup")
    if startup is None:
        return "INCOMPLETE", "no startup record"
    if startup["status"] != "pass":
        cls = startup.get("failure_class")
        if cls == "harness":
            return "HARNESS", f"startup failed at phase {startup.get('phase')} (harness)"
        return "NOT REPRODUCED HERE", f"startup failed at phase {startup.get('phase')} ({cls})"
    st, tl = legs.get("short_text"), legs.get("tool_call")
    for leg_rec in (st, tl):
        if leg_rec is not None and leg_rec["status"] != "pass":
            if leg_rec.get("failure_class") == "harness":
                return "HARNESS", f"{leg_rec['leg']} failed at phase {leg_rec.get('phase')} (harness)"
            return "NOT REPRODUCED HERE", f"{leg_rec['leg']} failed at phase {leg_rec.get('phase')} ({leg_rec.get('failure_class')})"
    if st is None or tl is None:
        return "INCOMPLETE", "short_text or tool_call not run yet"
    ctx_missing = [c for c in CTX_LEGS if c not in legs]
    ctx_failed = [c for c in CTX_LEGS if c in legs and legs[c]["status"] != "pass"]
    harness_ctx = [c for c in ctx_failed if legs[c].get("failure_class") == "harness"]
    if harness_ctx:
        return "HARNESS", f"ctx leg(s) failed for harness reasons: {','.join(harness_ctx)}"
    if ctx_missing or ctx_failed:
        why = []
        if ctx_missing:
            why.append("not run: " + ",".join(ctx_missing))
        if ctx_failed:
            why.append("failed: " + ",".join(ctx_failed))
        return "PARTIAL", "; ".join(why)
    return "REPRODUCED", "startup, short_text, tool_call and all ctx legs passed"


def summarise(legs):
    counts = {"pass": 0, "fail": 0}
    by_class = {}
    for rec in legs.values():
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        if rec["status"] != "pass":
            by_class[rec.get("failure_class", "unknown")] = by_class.get(rec.get("failure_class", "unknown"), 0) + 1
    peaks = [rec.get("peak_vram_mib_nvidia_smi") or 0 for rec in legs.values()]
    peak = max(peaks) if peaks else 0
    ctx = {}
    for c in CTX_LEGS:
        if c in legs:
            rec = legs[c]
            res = rec.get("result") or {}
            ctx[c] = {"status": rec["status"], "requested": rec.get("requested_context_tokens"),
                      "completed_prompt_tokens": rec.get("completed_prompt_tokens"),
                      "ttft_s": res.get("ttft_s"), "new_tokens": res.get("new_tokens"),
                      "total_s": res.get("total_s")}
    return {
        "legs_recorded": len(legs), "pass": counts["pass"], "fail": counts["fail"],
        "failure_classes": by_class, "peak_vram_mib": peak,
        "ctx": ctx,
        "wall_s_total": round(sum((rec.get("wall_s") or 0) for rec in legs.values()), 2),
    }


def cap_outcome(peak_mib, measured):
    """Measured outcome of the requested 16 GiB budget: under | over | unmeasured."""
    if not measured:
        return "unmeasured"
    return "under" if peak_mib <= CAP_MIB else "over"


def cap_label(peak_mib, measured):
    out = cap_outcome(peak_mib, measured)
    if out == "unmeasured":
        return "cap not measured (no VRAM samples)"
    if out == "under":
        return f"under the 16 GiB cap (measured peak {peak_mib} MiB <= {CAP_MIB} MiB)"
    return f"NOT a 16 GB reproduction: measured peak {peak_mib} MiB exceeds {CAP_MIB} MiB, reported as a 32 GB run"


def apply_cap_to_verdict(verdict, peak_mib, measured):
    """Explicit cap verdicts. Under-cap verdicts are unchanged."""
    out = cap_outcome(peak_mib, measured)
    if out == "over" and verdict == "REPRODUCED":
        return "REPRODUCED ON 32 GB, NOT UNDER 16 GB"
    if out == "over" and verdict == "PARTIAL":
        return "PARTIAL ON 32 GB, NOT UNDER 16 GB"
    if out == "unmeasured" and verdict == "REPRODUCED":
        return "REPRODUCED, CAP NOT MEASURED"
    return verdict


def build(out_dir):
    legs = load_legs(out_dir)
    synthetic = any(rec.get("synthetic") for rec in legs.values()) or any(
        os.path.basename(p) == "SYNTHETIC" for p in glob.glob(os.path.join(out_dir, "*")))
    verdict, reason = verdict_of(legs)
    summary = summarise(legs)
    measured = summary["peak_vram_mib"] > 0
    cap = cap_label(summary["peak_vram_mib"], measured)
    verdict = apply_cap_to_verdict(verdict, summary["peak_vram_mib"], measured)
    readout = {
        "synthetic": synthetic,
        "verdict": verdict,
        "reason": reason,
        "cap": cap,
        "cap_requested_by_budget": True,
        "cap_outcome": cap_outcome(summary["peak_vram_mib"], measured),
        "cap_measured_peak_mib": summary["peak_vram_mib"],
        "legs": {k: {"status": v["status"], "phase": v.get("phase"), "failure_class": v.get("failure_class")}
                 for k, v in sorted(legs.items())},
        "summary": summary,
    }
    tag = "SYNTHETIC FIXTURE, NOT A MEASUREMENT: " if synthetic else ""
    line1 = (f"{tag}{verdict}: {summary['pass']} legs pass, {summary['fail']} failed; {cap}; {reason}")
    md = [f"# 9d7 readout ({'SYNTHETIC FIXTURE' if synthetic else 'measured'})", "",
          f"**verdict:** {verdict}", "", f"- reason: {reason}", f"- cap: {cap}", "",
          "| leg | status | phase | failure_class |", "|---|---|---|---|"]
    for k, v in readout["legs"].items():
        md.append(f"| {k} | {v['status']} | {v['phase']} | {v['failure_class']} |")
    md += ["", f"legs recorded: {summary['legs_recorded']} (pass {summary['pass']}, fail {summary['fail']})", ""]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "readout.json"), "w") as f:
        json.dump(readout, f, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    with open(os.path.join(out_dir, "readout.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, "line1.txt"), "w") as f:
        f.write(line1 + "\n")
    return readout


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    r = build(args.out)
    print(json.dumps({"verdict": r["verdict"], "reason": r["reason"], "cap": r["cap"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Offline paired readout for the 6-batch rotated concurrency calibration follow-up.

CPU-only analysis and integrity verification for the six 240-job batches prepared by
`prepare.py` (reps 2, 4, 5, 7, 8, 9 rotating all six permutations of 1/2/4 workers),
plus an explicitly separated exploratory-pilot comparison mode for the 24-job rep-1
pilot files.

Method notes (aligned with ../agent-capacity/PREREG.md):
- Percentiles: nearest-rank p50 and p95 (`s[max(1, ceil(q * len(s))) - 1]`).
- Time to first verified result: `min(t1 - t_arm0)` over sessions with `verified == True`.
- Queue wait: `t0 - t_arm0` per session (wait until worker pickup).
- Active time: `t1 - t0` per session (service/session wall after pickup).
- Session completion: `t1 - t_arm0` per session; batch completion: `t_arm1 - t_arm0`.
- Throughput: verified jobs per hour (`verified / (batch_wall_s / 3600)`), keeping
  failed jobs in the denominator.
- Foreground probes: chat-only baseline and loaded probes are evaluated separately,
  with strict in-window filtering (`t0 <= t_send <= t1` and `t_send + ttft_s <= t1`
  for valid TTFT samples; in-window errors still counted conservatively).
- Probe TTFT p95 is withheld (`None`) whenever an arm/batch or chat-only baseline has
  fewer than 20 valid in-window probes OR any in-window probe error.
- Anti-mixing: mock (`telemetry.kind == "mock"`) and real (`telemetry.kind == "nvidia"`)
  inputs are never combined. No winner or significance claim is emitted.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


import prepare as prep_mod  # noqa: E402
from run_arm import job_list  # noqa: E402

MIN_VALID_PROBES_FOR_P95 = 20
WORKERS_SET = (1, 2, 4)
PAIR_SPECS = ((1, 2), (2, 4), (1, 4))
OOM_RE = re.compile(
    r"CUDA error: out of memory|cudaErrorMemoryAllocation|ErrorOutOfDeviceMemory|cudaMalloc.*out of memory",
    re.I,
)


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(1, math.ceil(q * len(s)))
    return s[k - 1]


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _r(val: float | None, digits: int = 4) -> float | None:
    if val is None or not _is_num(val):
        return None
    return round(float(val), digits)


def _dist_summary(values: list[float], digits: int = 3) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "mean": None, "p95": None, "max": None}
    return {
        "min": _r(min(values), digits),
        "p50": _r(pct(values, 0.5), digits),
        "mean": _r(sum(values) / len(values), digits),
        "p95": _r(pct(values, 0.95), digits),
        "max": _r(max(values), digits),
    }


def _batch_spread(values: list[float], digits: int = 3) -> dict[str, Any]:
    clean = [float(v) for v in values if _is_num(v)]
    if not clean:
        return {"n": 0, "min": None, "p50": None, "mean": None, "max": None, "sd": None}
    sd = statistics.stdev(clean) if len(clean) >= 2 else None
    return {
        "n": len(clean),
        "min": _r(min(clean), digits),
        "p50": _r(pct(clean, 0.5), digits),
        "mean": _r(sum(clean) / len(clean), digits),
        "max": _r(max(clean), digits),
        "sd": _r(sd, digits),
    }


def load_jsonl(paths: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for p in paths:
        if not os.path.exists(p):
            errors.append(f"missing_file:{p}")
            continue
        with open(p, encoding="utf-8") as fh:
            for idx, line in enumerate(fh, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if not isinstance(obj, dict):
                        errors.append(f"non_object_jsonl:{p}:{idx}")
                    else:
                        records.append(obj)
                except json.JSONDecodeError as exc:
                    errors.append(f"bad_jsonl:{p}:{idx}:{exc.msg}")
    return records, errors


def summarise_probes(
    probes: list[dict[str, Any]],
    t0: float | None,
    t1: float | None,
    expected_mode: str,
    expected_rep: int | None = None,
    expected_arm: str | None = None,
    supplied: bool = True,
) -> dict[str, Any]:
    """Strictly filter probes to [t0, t1] and enforce p95 withholding (<20 valid or any error)."""
    if not supplied:
        return {
            "supplied": False,
            "mode": expected_mode,
            "in_window_n": 0,
            "valid_n": 0,
            "error_n": 0,
            "excluded_out_of_window": 0,
            "excluded_tail_after_window": 0,
            "excluded_wrong_mode": 0,
            "excluded_wrong_tag": 0,
            "malformed_n": 0,
            "mode_bleed_in_window": 0,
            "tag_mismatch_in_window": 0,
            "ttft_p50_s": None,
            "ttft_p95_s": None,
            "ttft_min_s": None,
            "ttft_max_s": None,
            "ttft_mean_s": None,
            "wall_p50_s": None,
            "p95_withheld_reason": "no_probe_files_in_input",
        }

    if not (_is_num(t0) and _is_num(t1) and float(t1) > float(t0)):
        return {
            "supplied": True,
            "mode": expected_mode,
            "in_window_n": 0,
            "valid_n": 0,
            "error_n": 0,
            "excluded_out_of_window": len(probes),
            "excluded_tail_after_window": 0,
            "excluded_wrong_mode": 0,
            "excluded_wrong_tag": 0,
            "malformed_n": 0,
            "mode_bleed_in_window": 0,
            "tag_mismatch_in_window": 0,
            "ttft_p50_s": None,
            "ttft_p95_s": None,
            "ttft_min_s": None,
            "ttft_max_s": None,
            "ttft_mean_s": None,
            "wall_p50_s": None,
            "p95_withheld_reason": "invalid_window",
        }

    w0, w1 = float(t0), float(t1)
    valid_ttft: list[float] = []
    valid_wall: list[float] = []
    error_n = 0
    excl_oow = 0
    excl_tail = 0
    excl_mode = 0
    excl_tag = 0
    malformed = 0
    mode_bleed = 0
    tag_mismatch = 0

    for p in probes:
        t_send = p.get("t_send")
        if not _is_num(t_send):
            malformed += 1
            continue
        ts = float(t_send)
        in_win = (w0 <= ts <= w1)

        p_mode = p.get("mode", p.get("phase"))
        if p_mode is not None and p_mode != expected_mode:
            excl_mode += 1
            if in_win:
                mode_bleed += 1
            continue

        p_rep = p.get("rep")
        p_arm = p.get("arm")
        if (expected_rep is not None and p_rep is not None and p_rep != expected_rep) or (
            expected_arm is not None and p_arm is not None and p_arm != expected_arm
        ):
            excl_tag += 1
            if in_win:
                tag_mismatch += 1
            continue

        if not in_win:
            excl_oow += 1
            continue

        err = p.get("error")
        http = p.get("http")
        chars = p.get("chars", 0)
        ttft = p.get("ttft_s")
        has_ok_fields = (
            not err
            and http == 200
            and _is_num(ttft)
            and float(ttft) >= 0.0
            and isinstance(chars, (int, float))
            and chars > 0
        )
        if not has_ok_fields:
            error_n += 1
            continue

        ttft_f = float(ttft)
        if ts + ttft_f > w1:
            excl_tail += 1
            continue

        valid_ttft.append(ttft_f)
        if _is_num(p.get("wall_s")) and float(p["wall_s"]) >= 0.0:
            valid_wall.append(float(p["wall_s"]))

    valid_n = len(valid_ttft)
    in_window_n = valid_n + error_n
    p50 = _r(pct(valid_ttft, 0.5), 4) if valid_n >= 1 else None
    if valid_n < MIN_VALID_PROBES_FOR_P95 and error_n > 0:
        p95 = None
        reason = "n_valid<20_and_probe_errors"
    elif valid_n < MIN_VALID_PROBES_FOR_P95:
        p95 = None
        reason = "n_valid<20"
    elif error_n > 0:
        p95 = None
        reason = "probe_errors"
    else:
        p95 = _r(pct(valid_ttft, 0.95), 4)
        reason = None

    return {
        "supplied": True,
        "mode": expected_mode,
        "in_window_n": in_window_n,
        "valid_n": valid_n,
        "error_n": error_n,
        "excluded_out_of_window": excl_oow,
        "excluded_tail_after_window": excl_tail,
        "excluded_wrong_mode": excl_mode,
        "excluded_wrong_tag": excl_tag,
        "malformed_n": malformed,
        "mode_bleed_in_window": mode_bleed,
        "tag_mismatch_in_window": tag_mismatch,
        "ttft_p50_s": p50,
        "ttft_p95_s": p95,
        "ttft_min_s": _r(min(valid_ttft), 4) if valid_ttft else None,
        "ttft_max_s": _r(max(valid_ttft), 4) if valid_ttft else None,
        "ttft_mean_s": _r(sum(valid_ttft) / valid_n, 4) if valid_ttft else None,
        "wall_p50_s": _r(pct(valid_wall, 0.5), 4) if valid_wall else None,
        "p95_withheld_reason": reason,
    }


def _substantiated_not_fit(arm: dict[str, Any]) -> bool:
    if arm.get("status") != "not_fit" or arm.get("sessions"):
        return False
    pf = arm.get("preflight") or {}
    evidence = arm.get("reason") == "oom_during_load" and any(
        OOM_RE.search(str(line)) for line in arm.get("evidence", [])
    )
    free = pf.get("free_mib", -1)
    floor = (
        _is_num(free)
        and 0 <= float(free) < 1200
        and pf.get("health") == "ok"
        and pf.get("slots") == (arm.get("slots") or 0) + 1
        and pf.get("problems") == [arm.get("reason")]
        and str(arm.get("reason", "")).startswith("free ")
    )
    return bool(evidence or floor)


def evaluate_arm(
    arm: dict[str, Any],
    expected_jobs: list[dict[str, Any]],
    loaded_probes: list[dict[str, Any]],
    probes_supplied: bool,
    require_probe: bool = True,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Evaluate one arm JSON against its expected paired job roster."""
    sessions = arm.get("sessions")
    if not isinstance(sessions, list):
        sessions = []
    n_att = len(sessions)
    slots = arm.get("slots")
    rep = arm.get("rep")
    arm_name = arm.get("arm")
    status = arm.get("status")
    not_run = arm.get("not_run") or []
    t_arm0 = arm.get("t_arm0")
    t_arm1 = arm.get("t_arm1")
    win = (float(t_arm1) - float(t_arm0)) if (_is_num(t_arm0) and _is_num(t_arm1) and float(t_arm1) > float(t_arm0)) else None

    tele = arm.get("telemetry") or {}
    joules = tele.get("joules")
    sampler_errors = tele.get("sampler_errors")

    invalid_reasons: list[str] = []
    incomplete_reasons: list[str] = []

    if _substantiated_not_fit(arm):
        rec = {
            "arm": arm_name,
            "slots": slots,
            "rep": rep,
            "status": status,
            "verdict": "NOT_FIT",
            "invalid_reasons": [],
            "incomplete_reasons": [],
            "not_fit_reason": arm.get("reason"),
            "attempted": 0,
            "expected_jobs": len(expected_jobs),
            "verified": 0,
            "failed": 0,
            "not_run": len(not_run),
            "verified_rate": None,
            "fail_classes": {},
            "t_arm0": t_arm0,
            "t_arm1": t_arm1,
            "batch_wall_s": None,
            "first_verified_s": None,
            "first_verified_job_id": None,
            "queue_wait_s": _dist_summary([]),
            "active_s": _dist_summary([]),
            "completion_s": _dist_summary([]),
            "jobs_per_hour_verified": None,
            "jobs_per_hour_attempted": None,
            "requests": 0,
            "requests_errored": 0,
            "requests_without_timings": 0,
            "agent_ttft_p50_s": None,
            "agent_ttft_p95_s": None,
            "tool_calls": 0,
            "tool_calls_failed": 0,
            "time_share_inference": None,
            "time_share_tool": None,
            "time_share_harness": None,
            "energy_kj": None,
            "j_per_verified_job": None,
            "mean_board_w": tele.get("mean_w"),
            "peak_mem_mib": tele.get("peak_mem_mib"),
            "mem_total_mib": tele.get("mem_total_mib"),
            "telemetry_kind": tele.get("kind"),
            "sampler_errors": sampler_errors,
            "probe_loaded": summarise_probes(
                loaded_probes, t_arm0, t_arm1, "loaded", rep, arm_name, supplied=probes_supplied
            ),
        }
        return rec, {}

    if status == "not_fit":
        invalid_reasons.append("unsubstantiated_not_fit")

    if arm_name != f"S{slots}":
        invalid_reasons.append("arm_slot_name_mismatch")

    expected_roster = {(j["job_id"], j["family"], j["seed"]) for j in expected_jobs}
    seen_ids: set[str] = set()
    seen_fam_seed: set[tuple[Any, Any]] = set()
    dup_ids: list[str] = []
    dup_fam_seed: list[tuple[Any, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for s in sessions:
        jid = s.get("job_id")
        fs = (s.get("family"), s.get("seed"))
        if jid in seen_ids:
            dup_ids.append(str(jid))
        else:
            seen_ids.add(str(jid))
            by_id[str(jid)] = s
        if fs in seen_fam_seed:
            dup_fam_seed.append(fs)
        else:
            seen_fam_seed.add(fs)

    if dup_ids:
        invalid_reasons.append(f"duplicate_job_id:{len(dup_ids)}")
    if dup_fam_seed:
        invalid_reasons.append(f"duplicate_family_seed:{len(dup_fam_seed)}")

    actual_roster = {(s.get("job_id"), s.get("family"), s.get("seed")) for s in sessions}
    unexpected = actual_roster - expected_roster
    missing = expected_roster - actual_roster
    if unexpected:
        invalid_reasons.append(f"pairing_unexpected_jobs:{len(unexpected)}")
    if missing:
        if status == "partial_deadline" or not_run:
            incomplete_reasons.append(f"partial_batch_missing:{len(missing)}")
        else:
            invalid_reasons.append(f"pairing_missing_jobs:{len(missing)}")

    if status == "partial_deadline" or not_run:
        incomplete_reasons.append(f"partial_status:{status}:not_run={len(not_run)}")
    elif status != "complete":
        invalid_reasons.append(f"unexpected_status:{status}")

    if n_att != len(expected_jobs) and not incomplete_reasons:
        invalid_reasons.append(f"attempted_count_mismatch:{n_att}!={len(expected_jobs)}")

    # Session timings and errors
    ver_sessions: list[dict[str, Any]] = []
    fail_classes: dict[str, int] = {}
    queue_waits: list[float] = []
    actives: list[float] = []
    completions: list[float] = []
    reqs_total = 0
    reqs_errored = 0
    reqs_no_timing = 0
    agent_ttft: list[float] = []
    tool_calls = 0
    tool_calls_failed = 0
    inf_s = 0.0
    tool_s = 0.0
    harn_s = 0.0
    bad_session_timing = 0
    out_of_window_sessions = 0
    missing_requests = 0

    for s in sessions:
        if s.get("verified") is True:
            ver_sessions.append(s)
        else:
            fc = s.get("fail_class") or "unknown"
            fail_classes[fc] = fail_classes.get(fc, 0) + 1

        st0, st1 = s.get("t0"), s.get("t1")
        if _is_num(st0) and _is_num(st1) and float(st1) >= float(st0) and win is not None:
            qw = float(st0) - float(t_arm0)
            ac = float(st1) - float(st0)
            cp = float(st1) - float(t_arm0)
            if float(st0) < float(t_arm0) - 1e-3 or float(st1) > float(t_arm1) + 1e-3:
                out_of_window_sessions += 1
            queue_waits.append(qw)
            actives.append(ac)
            completions.append(cp)
        else:
            bad_session_timing += 1

        s_reqs = s.get("requests")
        if not isinstance(s_reqs, list) or not s_reqs:
            missing_requests += 1
        else:
            for r in s_reqs:
                reqs_total += 1
                if _is_num(r.get("t_send")):
                    if _is_num(r.get("t_first")):
                        agent_ttft.append(float(r["t_first"]) - float(r["t_send"]))
                    elif _is_num(r.get("t_end")):
                        agent_ttft.append(float(r["t_end"]) - float(r["t_send"]))
                if r.get("error") or r.get("http") != 200:
                    reqs_errored += 1
                elif r.get("predicted_n") is None:
                    reqs_no_timing += 1

        for t in s.get("tools") or []:
            tool_calls += 1
            if not t.get("ok"):
                tool_calls_failed += 1

        inf_s += float(s.get("inference_s", 0.0) or 0.0)
        tool_s += float(s.get("tool_s", 0.0) or 0.0)
        harn_s += float(s.get("harness_s", 0.0) or 0.0)

    first_ver_s: float | None = None
    first_ver_id: str | None = None
    if ver_sessions and win is not None:
        valid_ver = [
            (float(s["t1"]) - float(t_arm0), str(s.get("job_id")))
            for s in ver_sessions
            if _is_num(s.get("t1"))
        ]
        if valid_ver:
            valid_ver.sort(key=lambda pair: (pair[0], pair[1]))
            first_ver_s = _r(valid_ver[0][0], 4)
            first_ver_id = valid_ver[0][1]

    if win is None or win <= 0:
        invalid_reasons.append("missing_or_invalid_arm_window")
    if bad_session_timing:
        invalid_reasons.append(f"bad_session_timings:{bad_session_timing}")
    if out_of_window_sessions:
        invalid_reasons.append(f"session_outside_arm_window:{out_of_window_sessions}")
    if missing_requests and status == "complete":
        invalid_reasons.append(f"sessions_missing_requests:{missing_requests}")
    if status == "complete":
        if not ver_sessions:
            invalid_reasons.append("zero_verified_jobs")
        if reqs_total == 0 or reqs_no_timing > 0 or reqs_errored == reqs_total:
            invalid_reasons.append("missing_or_unusable_request_evidence")
        pf = arm.get("preflight") or {}
        if pf.get("health") != "ok" or pf.get("slots") != (slots or 0) + 1 or pf.get("problems"):
            invalid_reasons.append("preflight_mismatch")
        if arm.get("per_session_ctx") != 32768:
            invalid_reasons.append("per_session_ctx_mismatch")
        if (
            tele.get("kind") not in ("mock", "nvidia")
            or not _is_num(joules)
            or float(joules) <= 0
            or (tele.get("n") or 0) < 1
            or not _is_num(tele.get("peak_mem_mib"))
            or float(tele.get("peak_mem_mib") or 0) <= 0
        ):
            invalid_reasons.append("telemetry_incomplete")
        if sampler_errors:
            invalid_reasons.append(f"telemetry_sampler_errors:{sampler_errors}")

    probe_summary = summarise_probes(
        loaded_probes, t_arm0, t_arm1, "loaded", rep, arm_name, supplied=probes_supplied
    )
    if probes_supplied:
        if probe_summary["mode_bleed_in_window"] > 0:
            invalid_reasons.append("probe_mode_bleed_in_window")
        if probe_summary["tag_mismatch_in_window"] > 0:
            invalid_reasons.append("probe_tag_mismatch_in_window")
        if probe_summary["malformed_n"] > 0:
            invalid_reasons.append(f"malformed_loaded_probes:{probe_summary['malformed_n']}")
    if require_probe and status == "complete" and probe_summary["valid_n"] == 0:
        invalid_reasons.append("no_valid_loaded_probe")

    tot_time = inf_s + tool_s + harn_s
    valid_energy = bool(_is_num(joules) and float(joules) > 0 and ver_sessions and not sampler_errors)

    if invalid_reasons:
        verdict = "INVALID"
    elif incomplete_reasons:
        verdict = "INCOMPLETE"
    else:
        verdict = "OK"

    rec = {
        "arm": arm_name,
        "slots": slots,
        "rep": rep,
        "status": status,
        "verdict": verdict,
        "invalid_reasons": invalid_reasons,
        "incomplete_reasons": incomplete_reasons,
        "attempted": n_att,
        "expected_jobs": len(expected_jobs),
        "verified": len(ver_sessions),
        "failed": n_att - len(ver_sessions),
        "not_run": len(not_run),
        "verified_rate": _r(len(ver_sessions) / n_att, 4) if n_att else None,
        "fail_classes": fail_classes,
        "t_arm0": t_arm0,
        "t_arm1": t_arm1,
        "batch_wall_s": _r(win, 3),
        "first_verified_s": first_ver_s,
        "first_verified_job_id": first_ver_id,
        "queue_wait_s": _dist_summary(queue_waits, 3),
        "active_s": _dist_summary(actives, 3),
        "completion_s": _dist_summary(completions, 3),
        "jobs_per_hour_verified": _r(len(ver_sessions) / (win / 3600.0), 2) if win else None,
        "jobs_per_hour_attempted": _r(n_att / (win / 3600.0), 2) if win else None,
        "requests": reqs_total,
        "requests_errored": reqs_errored,
        "requests_without_timings": reqs_no_timing,
        "agent_ttft_p50_s": _r(pct(agent_ttft, 0.5), 4) if agent_ttft else None,
        "agent_ttft_p95_s": _r(pct(agent_ttft, 0.95), 4) if agent_ttft else None,
        "tool_calls": tool_calls,
        "tool_calls_failed": tool_calls_failed,
        "time_share_inference": _r(inf_s / tot_time, 3) if tot_time > 0 else None,
        "time_share_tool": _r(tool_s / tot_time, 3) if tot_time > 0 else None,
        "time_share_harness": _r(harn_s / tot_time, 3) if tot_time > 0 else None,
        "energy_kj": _r(float(joules) / 1000.0, 2) if valid_energy else None,
        "j_per_verified_job": _r(float(joules) / len(ver_sessions), 1) if valid_energy else None,
        "mean_board_w": tele.get("mean_w"),
        "peak_mem_mib": tele.get("peak_mem_mib") if ver_sessions else None,
        "mem_total_mib": tele.get("mem_total_mib"),
        "telemetry_kind": tele.get("kind"),
        "sampler_errors": sampler_errors,
        "probe_loaded": probe_summary,
    }
    return rec, by_id


def paired_compare_arms(
    arm_a: dict[str, Any],
    sess_a: dict[str, dict[str, Any]],
    arm_b: dict[str, Any],
    sess_b: dict[str, dict[str, Any]],
    expected_jobs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute strict 1-to-1 job-paired comparison (B minus A) within one batch."""
    pair_label = f"{arm_b['arm']}_vs_{arm_a['arm']}"
    t0_a, t0_b = float(arm_a["t_arm0"]), float(arm_b["t_arm0"])

    wait_deltas: list[float] = []
    active_deltas: list[float] = []
    comp_deltas: list[float] = []

    shorter_wait = longer_wait = eq_wait = 0
    shorter_active = longer_active = eq_active = 0
    earlier_finish = later_finish = eq_finish = 0
    both_ver = only_a_ver = only_b_ver = neither_ver = 0

    for j in expected_jobs:
        jid = j["job_id"]
        sa = sess_a[jid]
        sb = sess_b[jid]
        assert sa["family"] == sb["family"] == j["family"] and sa["seed"] == sb["seed"] == j["seed"]

        wa = float(sa["t0"]) - t0_a
        wb = float(sb["t0"]) - t0_b
        dw = wb - wa
        wait_deltas.append(dw)
        if dw < 0:
            shorter_wait += 1
        elif dw > 0:
            longer_wait += 1
        else:
            eq_wait += 1

        aa = float(sa["t1"]) - float(sa["t0"])
        ab = float(sb["t1"]) - float(sb["t0"])
        da = ab - aa
        active_deltas.append(da)
        if da < 0:
            shorter_active += 1
        elif da > 0:
            longer_active += 1
        else:
            eq_active += 1

        ca = float(sa["t1"]) - t0_a
        cb = float(sb["t1"]) - t0_b
        dc = cb - ca
        comp_deltas.append(dc)
        if dc < 0:
            earlier_finish += 1
        elif dc > 0:
            later_finish += 1
        else:
            eq_finish += 1

        va, vb = bool(sa.get("verified")), bool(sb.get("verified"))
        if va and vb:
            both_ver += 1
        elif va:
            only_a_ver += 1
        elif vb:
            only_b_ver += 1
        else:
            neither_ver += 1

    def _pct_delta(vb: float | None, va: float | None) -> float | None:
        if vb is None or va is None or va == 0:
            return None
        return _r(((vb - va) / va) * 100.0, 2)

    fv_a, fv_b = arm_a["first_verified_s"], arm_b["first_verified_s"]
    bw_a, bw_b = arm_a["batch_wall_s"], arm_b["batch_wall_s"]
    tp_a, tp_b = arm_a["jobs_per_hour_verified"], arm_b["jobs_per_hour_verified"]
    vr_a, vr_b = arm_a["verified_rate"], arm_b["verified_rate"]
    jpv_a, jpv_b = arm_a["j_per_verified_job"], arm_b["j_per_verified_job"]
    p50_a, p50_b = arm_a["probe_loaded"]["ttft_p50_s"], arm_b["probe_loaded"]["ttft_p50_s"]
    p95_a, p95_b = arm_a["probe_loaded"]["ttft_p95_s"], arm_b["probe_loaded"]["ttft_p95_s"]

    return {
        "pair": pair_label,
        "rep": arm_a["rep"],
        "n_paired_jobs": len(expected_jobs),
        "first_verified_delta_s": _r(fv_b - fv_a, 4) if (fv_a is not None and fv_b is not None) else None,
        "batch_wall_delta_s": _r(bw_b - bw_a, 3) if (bw_a is not None and bw_b is not None) else None,
        "batch_wall_pct": _pct_delta(bw_b, bw_a),
        "jobs_per_hour_verified_delta": _r(tp_b - tp_a, 2) if (tp_a is not None and tp_b is not None) else None,
        "jobs_per_hour_verified_pct": _pct_delta(tp_b, tp_a),
        "verified_count_delta": arm_b["verified"] - arm_a["verified"],
        "verified_rate_delta_pp": _r((vr_b - vr_a) * 100.0, 2) if (vr_a is not None and vr_b is not None) else None,
        "j_per_verified_delta": _r(jpv_b - jpv_a, 1) if (jpv_a is not None and jpv_b is not None) else None,
        "j_per_verified_pct": _pct_delta(jpv_b, jpv_a),
        "probe_loaded_ttft_p50_delta_s": _r(p50_b - p50_a, 4) if (p50_a is not None and p50_b is not None) else None,
        "probe_loaded_ttft_p95_delta_s": _r(p95_b - p95_a, 4) if (p95_a is not None and p95_b is not None) else None,
        "queue_wait_delta_s": _dist_summary(wait_deltas, 3),
        "active_delta_s": _dist_summary(active_deltas, 3),
        "completion_delta_s": _dist_summary(comp_deltas, 3),
        "counts": {
            "shorter_wait": shorter_wait,
            "longer_wait": longer_wait,
            "equal_wait": eq_wait,
            "shorter_active": shorter_active,
            "longer_active": longer_active,
            "equal_active": eq_active,
            "earlier_finish": earlier_finish,
            "later_finish": later_finish,
            "equal_finish": eq_finish,
            "both_verified": both_ver,
            "only_a_verified": only_a_ver,
            "only_b_verified": only_b_ver,
            "neither_verified": neither_ver,
        },
    }


def compare_loaded_vs_chat_only(
    loaded: dict[str, Any], chat_only: dict[str, Any] | None
) -> dict[str, Any]:
    if chat_only is None:
        return {
            "available": False,
            "ttft_p50_delta_s": None,
            "ttft_p50_ratio": None,
            "ttft_p95_delta_s": None,
            "ttft_p95_ratio": None,
            "p95_withheld_reason": "missing_chat_only_baseline",
        }
    c50, l50 = chat_only["ttft_p50_s"], loaded["ttft_p50_s"]
    c95, l95 = chat_only["ttft_p95_s"], loaded["ttft_p95_s"]
    p95_delta = _r(l95 - c95, 4) if (c95 is not None and l95 is not None) else None
    p95_ratio = _r(l95 / c95, 3) if (c95 is not None and l95 is not None and c95 > 0) else None
    p95_reason = None
    if p95_delta is None:
        parts = []
        if chat_only["p95_withheld_reason"]:
            parts.append("chat_only:" + str(chat_only["p95_withheld_reason"]))
        if loaded["p95_withheld_reason"]:
            parts.append("loaded:" + str(loaded["p95_withheld_reason"]))
        p95_reason = ";".join(parts) or "p95_unavailable"
    return {
        "available": bool(c50 is not None and l50 is not None),
        "ttft_p50_delta_s": _r(l50 - c50, 4) if (c50 is not None and l50 is not None) else None,
        "ttft_p50_ratio": _r(l50 / c50, 3) if (c50 is not None and l50 is not None and c50 > 0) else None,
        "ttft_p95_delta_s": p95_delta,
        "ttft_p95_ratio": p95_ratio,
        "p95_withheld_reason": p95_reason,
    }


def _check_window_overlaps(windows: list[tuple[str, float, float]]) -> list[str]:
    ordered = sorted(windows, key=lambda x: (x[1], x[2], x[0]))
    overlaps: list[str] = []
    for i in range(len(ordered) - 1):
        name_a, _, end_a = ordered[i]
        name_b, start_b, _ = ordered[i + 1]
        if start_b < end_a:
            overlaps.append(f"{name_a}_overlaps_{name_b}")
    return overlaps


def _load_chat_only_windows(out_dir: str, explicit_path: str | None) -> tuple[dict[int, dict[str, Any]], list[str]]:
    windows: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    paths: list[str] = []
    if explicit_path:
        if not os.path.exists(explicit_path):
            return {}, [f"missing_chat_only_windows:{explicit_path}"]
        paths = [explicit_path]
    else:
        paths = sorted(glob.glob(os.path.join(out_dir, "chat-only-rep*.json")))
        single = os.path.join(out_dir, "chat-only.json")
        if os.path.isfile(single):
            paths.append(single)

    for p in paths:
        try:
            raw = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"bad_chat_only_json:{p}:{exc}")
            continue
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("rep"), int):
                errors.append(f"bad_chat_only_entry:{p}")
                continue
            rep = item["rep"]
            if rep in windows:
                errors.append(f"duplicate_chat_only_rep:{rep}")
                continue
            windows[rep] = item
    return windows, errors


def validate_plan(plan: list[dict[str, Any]]) -> list[str]:
    errs: list[str] = []
    if len(plan) != 6:
        errs.append(f"expected_6_batches_got_{len(plan)}")
        return errs
    orders = [tuple(b["order"]) for b in plan]
    if len(set(orders)) != 6 or set(orders) != {
        (1, 2, 4), (1, 4, 2), (2, 1, 4), (2, 4, 1), (4, 1, 2), (4, 2, 1)
    }:
        errs.append("plan_orders_not_all_6_permutations")
    seen_ids: set[str] = set()
    seen_digests: set[str] = set()
    pilot_digests = {prep_mod.key(r["family"], r["seed"]) for r in job_list(24, 1)}
    for b in plan:
        jobs = b.get("jobs", [])
        if len(jobs) != 240:
            errs.append(f"batch_rep{b.get('rep')}_jobs_{len(jobs)}!=240")
        for j in jobs:
            jid = j["job_id"]
            dig = j["input_sha256"]
            if jid in seen_ids:
                errs.append(f"plan_duplicate_job_id:{jid}")
            seen_ids.add(jid)
            if dig in seen_digests:
                errs.append(f"plan_duplicate_input_sha256:{jid}")
            seen_digests.add(dig)
            if dig in pilot_digests:
                errs.append(f"plan_overlaps_pilot:{jid}")
    return errs


def run_readout(
    out_dir: str,
    mode: str = "followup",
    loaded_probe_paths: list[str] | None = None,
    chat_only_probe_paths: list[str] | None = None,
    chat_only_windows_path: str | None = None,
    plan: list[dict[str, Any]] | None = None,
) -> tuple[int, dict[str, Any]]:
    loaded_probe_paths = list(loaded_probe_paths or [])
    chat_only_probe_paths = list(chat_only_probe_paths or [])
    global_invalid: list[str] = []
    global_incomplete: list[str] = []

    if mode == "followup":
        active_plan = plan if plan is not None else prep_mod.prepare()
        plan_errs = validate_plan(active_plan)
        if plan_errs:
            global_invalid.extend(plan_errs)
    elif mode == "exploratory-pilot":
        active_plan = [{"rep": 1, "order": [1, 2, 4], "jobs": job_list(24, 1)}]
    else:
        raise ValueError(f"unsupported mode: {mode}")

    plan_by_rep = {int(b["rep"]): b for b in active_plan}
    expected_keys = {(int(b["rep"]), n) for b in active_plan for n in WORKERS_SET}

    loaded_probes, lp_errs = load_jsonl(loaded_probe_paths)
    chat_only_probes, cp_errs = load_jsonl(chat_only_probe_paths)
    global_invalid.extend(lp_errs)
    global_invalid.extend(cp_errs)

    loaded_probes_supplied = bool(loaded_probe_paths)
    chat_only_probes_supplied = bool(chat_only_probe_paths)

    # Discover arm files
    arm_paths = sorted(glob.glob(os.path.join(out_dir, "arm-S*-rep*.json")))
    raw_arms: list[dict[str, Any]] = []
    for p in arm_paths:
        try:
            raw_arms.append(json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception as exc:
            global_invalid.append(f"bad_arm_json:{os.path.basename(p)}:{exc}")

    # Load chat-only baseline windows
    chat_only_windows, cw_errs = _load_chat_only_windows(out_dir, chat_only_windows_path)
    global_invalid.extend(cw_errs)

    seen_arm_keys: set[tuple[Any, Any]] = set()
    evaluated_arms: dict[tuple[int, int], dict[str, Any]] = {}
    sessions_by_key: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    telemetry_kinds: set[str] = set()
    all_windows: list[tuple[str, float, float]] = []

    for arm in raw_arms:
        key = (arm.get("rep"), arm.get("slots"))
        if key in seen_arm_keys:
            global_invalid.append(f"duplicate_arm_key:{key}")
            continue
        seen_arm_keys.add(key)
        if key not in expected_keys:
            global_invalid.append(f"unexpected_arm_key:{key}")
            continue
        rep, slots = int(key[0]), int(key[1])
        expected_jobs = plan_by_rep[rep]["jobs"]
        require_probe = (mode == "followup") or loaded_probes_supplied
        rec, by_id = evaluate_arm(
            arm, expected_jobs, loaded_probes, probes_supplied=loaded_probes_supplied, require_probe=require_probe
        )
        evaluated_arms[(rep, slots)] = rec
        sessions_by_key[(rep, slots)] = by_id
        tk = rec.get("telemetry_kind")
        if tk:
            telemetry_kinds.add(str(tk))
        if _is_num(rec.get("t_arm0")) and _is_num(rec.get("t_arm1")) and float(rec["t_arm1"]) > float(rec["t_arm0"]):
            all_windows.append((f"rep{rep}-S{slots}", float(rec["t_arm0"]), float(rec["t_arm1"])))

    # Evaluate chat-only windows per rep
    chat_only_by_rep: dict[int, dict[str, Any]] = {}
    for rep, cw in sorted(chat_only_windows.items()):
        if rep not in plan_by_rep:
            global_invalid.append(f"unexpected_chat_only_rep:{rep}")
            continue
        t0 = cw.get("t_win0", cw.get("t_arm0"))
        t1 = cw.get("t_win1", cw.get("t_arm1"))
        tk = cw.get("telemetry_kind", (cw.get("telemetry") or {}).get("kind"))
        if tk:
            telemetry_kinds.add(str(tk))
        if not (_is_num(t0) and _is_num(t1) and float(t1) > float(t0)):
            global_invalid.append(f"invalid_chat_only_window:rep{rep}")
        else:
            all_windows.append((f"rep{rep}-chat_only", float(t0), float(t1)))
        csum = summarise_probes(
            chat_only_probes,
            t0,
            t1,
            "chat_only",
            expected_rep=rep,
            expected_arm="chat_only",
            supplied=chat_only_probes_supplied,
        )
        cw_status = cw.get("status", "complete")
        if cw_status == "partial_deadline":
            global_incomplete.append(f"chat_only_partial_deadline:rep{rep}")
        elif cw_status != "complete":
            global_invalid.append(f"chat_only_unexpected_status:rep{rep}:{cw_status}")
        if chat_only_probes_supplied:
            if csum["mode_bleed_in_window"] > 0:
                global_invalid.append(f"chat_only_mode_bleed:rep{rep}")
            if csum["tag_mismatch_in_window"] > 0:
                global_invalid.append(f"chat_only_tag_mismatch:rep{rep}")
            if csum["malformed_n"] > 0:
                global_invalid.append(f"malformed_chat_only_probes:rep{rep}")
            if cw_status == "complete" and csum["valid_n"] == 0:
                global_invalid.append(f"no_valid_chat_only_probe:rep{rep}")
        chat_only_by_rep[rep] = {
            "rep": rep,
            "status": cw.get("status", "complete"),
            "t_win0": t0,
            "t_win1": t1,
            "window_s": _r(float(t1) - float(t0), 3) if (_is_num(t0) and _is_num(t1) and float(t1) > float(t0)) else None,
            "telemetry_kind": tk,
            "probe_chat_only": csum,
        }

    # Anti-mixing: telemetry kind + run-mode.json + probe origin tags
    probe_origins = {
        str(p.get("data_origin") or p.get("backend"))
        for p in (loaded_probes + chat_only_probes)
        if p.get("data_origin") or p.get("backend")
    }
    if len(telemetry_kinds) > 1:
        global_invalid.append(f"mixed_mock_and_real_telemetry:{sorted(telemetry_kinds)}")
    if len(probe_origins) > 1:
        global_invalid.append(f"mixed_probe_origins:{sorted(probe_origins)}")
    if probe_origins and telemetry_kinds:
        tk_only = next(iter(telemetry_kinds)) if len(telemetry_kinds) == 1 else None
        po_only = next(iter(probe_origins)) if len(probe_origins) == 1 else None
        if tk_only == "nvidia" and po_only in ("mock", "test", "mock_fixture"):
            global_invalid.append("mixed_real_arm_with_mock_probe")
        if tk_only == "mock" and po_only in ("real", "nvidia", "real_hardware"):
            global_invalid.append("mixed_mock_arm_with_real_probe")

    marker = os.path.join(out_dir, "run-mode.json")
    run_mode_obj: dict[str, Any] | None = None
    if os.path.isfile(marker):
        try:
            run_mode_obj = json.loads(Path(marker).read_text(encoding="utf-8"))
        except Exception as exc:
            global_invalid.append(f"bad_run_mode_json:{exc}")
        if isinstance(run_mode_obj, dict):
            target = {"test": "mock", "mock": "mock", "real": "nvidia"}.get(run_mode_obj.get("backend"))
            if not target:
                global_invalid.append(f"unknown_run_mode_backend:{run_mode_obj.get('backend')}")
            elif telemetry_kinds - {target}:
                global_invalid.append(f"run_mode_telemetry_mismatch:{run_mode_obj.get('backend')}_vs_{sorted(telemetry_kinds)}")
    elif mode == "followup" and "nvidia" in telemetry_kinds:
        global_invalid.append("nvidia_telemetry_missing_run_mode_marker")

    # Non-overlapping windows check
    overlaps = _check_window_overlaps(all_windows)
    if overlaps:
        global_invalid.extend([f"window_overlap:{ov}" for ov in overlaps])

    # Per-batch assembly, order rotation check, paired comparisons, foreground comparisons
    batches_out: list[dict[str, Any]] = []
    all_pairs_by_label: dict[str, list[dict[str, Any]]] = {f"S{b}_vs_S{a}": [] for a, b in PAIR_SPECS}
    p95_withheld_arms: list[str] = []

    for b in active_plan:
        rep = int(b["rep"])
        planned_order = tuple(b["order"])
        b_arms = {n: evaluated_arms.get((rep, n)) for n in WORKERS_SET}
        missing_arms = [f"S{n}" for n in WORKERS_SET if b_arms[n] is None]
        if missing_arms:
            global_incomplete.append(f"rep{rep}_missing_arms:{','.join(missing_arms)}")

        # Order rotation verification on present arms with valid timestamps
        timed_arms = [
            (float(b_arms[n]["t_arm0"]), n)
            for n in WORKERS_SET
            if b_arms[n] is not None and _is_num(b_arms[n].get("t_arm0"))
        ]
        observed_order = tuple(n for _, n in sorted(timed_arms))
        order_ok: bool | None = None
        if len(observed_order) == 3:
            order_ok = (observed_order == planned_order)
            if not order_ok:
                global_invalid.append(f"order_rotation_mismatch:rep{rep}:obs={list(observed_order)}!=plan={list(planned_order)}")

        chat_only_rec = chat_only_by_rep.get(rep)
        chat_only_probe_sum = chat_only_rec["probe_chat_only"] if chat_only_rec else None
        if mode == "followup":
            if chat_only_rec is None:
                global_incomplete.append(f"rep{rep}_missing_chat_only_baseline")
            elif not chat_only_probes_supplied:
                global_incomplete.append(f"rep{rep}_missing_chat_only_probes")
            elif chat_only_probe_sum and chat_only_probe_sum["ttft_p95_s"] is None:
                p95_withheld_arms.append(f"rep{rep}-chat_only:{chat_only_probe_sum['p95_withheld_reason']}")

        foreground_vs_baseline: dict[str, Any] = {}
        for n in WORKERS_SET:
            arm_rec = b_arms[n]
            if arm_rec is not None:
                if arm_rec["verdict"] == "OK" and arm_rec["probe_loaded"]["ttft_p95_s"] is None:
                    p95_withheld_arms.append(f"rep{rep}-S{n}:{arm_rec['probe_loaded']['p95_withheld_reason']}")
                foreground_vs_baseline[f"S{n}"] = compare_loaded_vs_chat_only(
                    arm_rec["probe_loaded"], chat_only_probe_sum
                )

        pairs_out: dict[str, Any] = {}
        for a, b_w in PAIR_SPECS:
            ra, rb = b_arms[a], b_arms[b_w]
            if (
                ra is not None
                and rb is not None
                and ra["verdict"] == "OK"
                and rb["verdict"] == "OK"
                and len(sessions_by_key[(rep, a)]) == len(b["jobs"])
                and len(sessions_by_key[(rep, b_w)]) == len(b["jobs"])
            ):
                cmp_rec = paired_compare_arms(ra, sessions_by_key[(rep, a)], rb, sessions_by_key[(rep, b_w)], b["jobs"])
                pairs_out[cmp_rec["pair"]] = cmp_rec
                all_pairs_by_label[cmp_rec["pair"]].append(cmp_rec)

        batches_out.append({
            "rep": rep,
            "planned_order": list(planned_order),
            "observed_order": list(observed_order),
            "order_matches_plan": order_ok,
            "jobs_expected": len(b["jobs"]),
            "missing_arms": missing_arms,
            "chat_only": chat_only_rec,
            "arms": {f"S{n}": b_arms[n] for n in WORKERS_SET},
            "foreground_loaded_vs_chat_only": foreground_vs_baseline,
            "paired_comparisons": pairs_out,
        })

    # Across-batch summaries
    per_worker_summary: dict[str, Any] = {}
    for n in WORKERS_SET:
        ok_arms = [
            evaluated_arms[(int(b["rep"]), n)]
            for b in active_plan
            if (int(b["rep"]), n) in evaluated_arms and evaluated_arms[(int(b["rep"]), n)]["verdict"] == "OK"
        ]
        p95_vals = [a["probe_loaded"]["ttft_p95_s"] for a in ok_arms if a["probe_loaded"]["ttft_p95_s"] is not None]
        per_worker_summary[f"S{n}"] = {
            "n_ok_batches": len(ok_arms),
            "first_verified_s": _batch_spread([a["first_verified_s"] for a in ok_arms], 4),
            "queue_wait_p50_s": _batch_spread([a["queue_wait_s"]["p50"] for a in ok_arms], 3),
            "queue_wait_p95_s": _batch_spread([a["queue_wait_s"]["p95"] for a in ok_arms], 3),
            "active_p50_s": _batch_spread([a["active_s"]["p50"] for a in ok_arms], 3),
            "active_p95_s": _batch_spread([a["active_s"]["p95"] for a in ok_arms], 3),
            "batch_wall_s": _batch_spread([a["batch_wall_s"] for a in ok_arms], 3),
            "verified_rate": _batch_spread([a["verified_rate"] for a in ok_arms], 4),
            "jobs_per_hour_verified": _batch_spread([a["jobs_per_hour_verified"] for a in ok_arms], 2),
            "probe_loaded_ttft_p50_s": _batch_spread([a["probe_loaded"]["ttft_p50_s"] for a in ok_arms], 4),
            "probe_loaded_ttft_p95_s": _batch_spread(p95_vals, 4),
            "probe_loaded_p95_available_batches": len(p95_vals),
            "total_failed_sessions": sum(a["failed"] for a in ok_arms),
            "total_probe_errors": sum(a["probe_loaded"]["error_n"] for a in ok_arms),
        }

    chat_only_ok = [c["probe_chat_only"] for c in chat_only_by_rep.values() if c["probe_chat_only"]["valid_n"] > 0]
    chat_only_p95_vals = [c["ttft_p95_s"] for c in chat_only_ok if c["ttft_p95_s"] is not None]
    chat_only_summary = {
        "n_batches": len(chat_only_ok),
        "ttft_p50_s": _batch_spread([c["ttft_p50_s"] for c in chat_only_ok], 4),
        "ttft_p95_s": _batch_spread(chat_only_p95_vals, 4),
        "p95_available_batches": len(chat_only_p95_vals),
        "total_probe_errors": sum(c["error_n"] for c in chat_only_ok),
    }

    paired_across_batches: dict[str, Any] = {}
    for label, rows in all_pairs_by_label.items():
        paired_across_batches[label] = {
            "n_batches": len(rows),
            "first_verified_delta_s": _batch_spread([r["first_verified_delta_s"] for r in rows], 4),
            "batch_wall_delta_s": _batch_spread([r["batch_wall_delta_s"] for r in rows], 3),
            "batch_wall_pct": _batch_spread([r["batch_wall_pct"] for r in rows], 2),
            "jobs_per_hour_verified_pct": _batch_spread([r["jobs_per_hour_verified_pct"] for r in rows], 2),
            "probe_loaded_ttft_p50_delta_s": _batch_spread([r["probe_loaded_ttft_p50_delta_s"] for r in rows], 4),
            "probe_loaded_ttft_p95_delta_s": _batch_spread([r["probe_loaded_ttft_p95_delta_s"] for r in rows], 4),
            "batches_earlier_first_verified": sum(
                1 for r in rows if r["first_verified_delta_s"] is not None and r["first_verified_delta_s"] < 0
            ),
            "batches_faster_batch_wall": sum(
                1 for r in rows if r["batch_wall_delta_s"] is not None and r["batch_wall_delta_s"] < 0
            ),
            "batches_higher_throughput": sum(
                1 for r in rows if r["jobs_per_hour_verified_delta"] is not None and r["jobs_per_hour_verified_delta"] > 0
            ),
        }

    # Determine overall verdict and exit code
    any_arm_invalid = any(a["verdict"] == "INVALID" for a in evaluated_arms.values())
    any_arm_incomplete = any(a["verdict"] == "INCOMPLETE" for a in evaluated_arms.values())
    any_arm_not_fit = any(a["verdict"] == "NOT_FIT" for a in evaluated_arms.values())
    any_arm_ok = any(a["verdict"] == "OK" for a in evaluated_arms.values())

    if global_invalid or any_arm_invalid:
        overall, rc = "INVALID", 2
    elif global_incomplete or any_arm_incomplete or set(evaluated_arms.keys()) != expected_keys:
        overall, rc = "INCOMPLETE", 3
    elif not any_arm_ok:
        overall, rc = "NO_FITTING_ARM", 2
    elif mode == "exploratory-pilot":
        overall, rc = "EXPLORATORY_PILOT_ONLY", 0
    elif any_arm_not_fit:
        overall, rc = "FIT_LIMITED", 0
    elif p95_withheld_arms:
        overall, rc = "READOUT_OK_PROBE_P95_WITHHELD", 0
    else:
        overall, rc = "READOUT_OK", 0

    if telemetry_kinds == {"mock"}:
        data_origin = "mock_fixture"
    elif telemetry_kinds == {"nvidia"}:
        data_origin = "real_pilot_full_rep1" if mode == "exploratory-pilot" else "real_hardware"
    elif len(telemetry_kinds) > 1:
        data_origin = "MIXED_INVALID"
    else:
        data_origin = "unknown"

    warning = (
        "EXPLORATORY PILOT COMPARISON ONLY (rep 1, 24 jobs, single ordering 1/2/4). "
        "Not a confirmatory follow-up result; never combine with mock fixtures."
        if mode == "exploratory-pilot"
        else "Descriptive/calibration readout only. No winner or significance claim. "
             "Mock results have zero hardware performance meaning and are never combined with real data."
    )

    summary = {
        "overall": overall,
        "mode": mode,
        "data_origin": data_origin,
        "no_winner_declared": True,
        "percentile_method": "nearest_rank",
        "min_valid_probes_for_p95": MIN_VALID_PROBES_FOR_P95,
        "warning": warning,
        "telemetry_kinds": sorted(telemetry_kinds),
        "run_mode": run_mode_obj,
        "global_invalid_reasons": global_invalid,
        "global_incomplete_reasons": global_incomplete,
        "p95_withheld_arms": p95_withheld_arms,
        "per_worker_summary": per_worker_summary,
        "chat_only_summary": chat_only_summary,
        "paired_across_batches": paired_across_batches,
        "batches": batches_out,
    }
    return rc, summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# capacity follow-up readout: {summary['overall']}",
        "",
        f"- mode: `{summary['mode']}`",
        f"- data_origin: `{summary['data_origin']}`",
        f"- warning: {summary['warning']}",
        "",
    ]
    if summary["global_invalid_reasons"]:
        lines.append("## invalid reasons")
        for r in summary["global_invalid_reasons"]:
            lines.append(f"- {r}")
        lines.append("")
    if summary["global_incomplete_reasons"]:
        lines.append("## incomplete reasons")
        for r in summary["global_incomplete_reasons"]:
            lines.append(f"- {r}")
        lines.append("")
    lines.extend([
        "## per-batch arms",
        "",
        "| rep | order | arm | verdict | ver/att | 1st ver s | wait p50/p95 s | active p50/p95 s | batch s | jobs/h | loaded probe p50/p95 s (n/err) | chat-only p50/p95 s (n/err) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for b in summary["batches"]:
        co = b["chat_only"]["probe_chat_only"] if b["chat_only"] else None
        if co is None:
            co_str = "missing"
        elif not co["supplied"]:
            co_str = "unsupplied"
        else:
            co_p95 = co["ttft_p95_s"] if co["ttft_p95_s"] is not None else f"withheld({co['p95_withheld_reason']})"
            co_str = f"{co['ttft_p50_s']}/{co_p95} ({co['valid_n']}/{co['error_n']})"
        ord_str = ",".join(str(x) for x in b["planned_order"])
        for n in WORKERS_SET:
            a = b["arms"][f"S{n}"]
            if a is None:
                lines.append(f"| {b['rep']} | {ord_str} | S{n} | MISSING | - | - | - | - | - | - | - | {co_str} |")
                continue
            pl = a["probe_loaded"]
            if not pl["supplied"]:
                pl_str = "unsupplied"
            else:
                pl_p95 = pl["ttft_p95_s"] if pl["ttft_p95_s"] is not None else f"withheld({pl['p95_withheld_reason']})"
                pl_str = f"{pl['ttft_p50_s']}/{pl_p95} ({pl['valid_n']}/{pl['error_n']})"
            lines.append(
                f"| {b['rep']} | {ord_str} | {a['arm']} | {a['verdict']} | {a['verified']}/{a['attempted']} | "
                f"{a['first_verified_s']} | {a['queue_wait_s']['p50']}/{a['queue_wait_s']['p95']} | "
                f"{a['active_s']['p50']}/{a['active_s']['p95']} | {a['batch_wall_s']} | "
                f"{a['jobs_per_hour_verified']} | {pl_str} | {co_str} |"
            )

    paired_rows = [
        (b["rep"], p)
        for b in summary["batches"]
        for p in b["paired_comparisons"].values()
    ]
    if paired_rows:
        lines.extend([
            "",
            "## paired comparisons (B minus A)",
            "",
            "| rep | pair | n | 1st ver delta s | batch wall delta s (%) | jobs/h delta (%) | longer active | earlier finish | wait delta p50 s | active delta p50 s | loaded probe p50/p95 delta s |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ])
        for rep, p in paired_rows:
            c = p["counts"]
            lines.append(
                f"| {rep} | {p['pair']} | {p['n_paired_jobs']} | {p['first_verified_delta_s']} | "
                f"{p['batch_wall_delta_s']} ({p['batch_wall_pct']}%) | "
                f"{p['jobs_per_hour_verified_delta']} ({p['jobs_per_hour_verified_pct']}%) | "
                f"{c['longer_active']}/{p['n_paired_jobs']} | {c['earlier_finish']}/{p['n_paired_jobs']} | "
                f"{p['queue_wait_delta_s']['p50']} | {p['active_delta_s']['p50']} | "
                f"{p['probe_loaded_ttft_p50_delta_s']}/{p['probe_loaded_ttft_p95_delta_s']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline paired readout for capacity follow-up batches.")
    p.add_argument("--out-dir", required=True, help="Directory holding arm-S*-rep*.json files")
    p.add_argument("--mode", choices=["followup", "exploratory-pilot"], default="followup")
    p.add_argument("--loaded-probes", nargs="*", default=[], help="Loaded foreground probe JSONL files")
    p.add_argument("--chat-only-probes", nargs="*", default=[], help="Chat-only baseline probe JSONL files")
    p.add_argument("--chat-only-windows", default=None, help="Optional JSON file with chat-only baseline windows")
    p.add_argument("--write-json", default=None, help="Optional path to write summary JSON")
    p.add_argument("--write-md", default=None, help="Optional path to write summary Markdown")
    a = p.parse_args(argv)

    rc, summary = run_readout(
        out_dir=a.out_dir,
        mode=a.mode,
        loaded_probe_paths=a.loaded_probes,
        chat_only_probe_paths=a.chat_only_probes,
        chat_only_windows_path=a.chat_only_windows,
    )
    if a.write_json:
        Path(a.write_json).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = render_markdown(summary)
    if a.write_md:
        Path(a.write_md).write_text(md, encoding="utf-8")
    print(md)
    return rc


if __name__ == "__main__":
    sys.exit(main())

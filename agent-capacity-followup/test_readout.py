"""CPU-only verification suite for prepare.py and readout.py.

Covers:
- prepare.py determinism, 6x240 batch structure, 6 worker-order permutations, and
  1,440-input uniqueness disjoint from the 24-job pilot.
- Full 6-batch x 3-arm (18 arms, 4,320 sessions) + 6 chat-only baseline mock fixture
  with exact metric assertions (first verified result, queue wait, active time,
  batch completion, errors, throughput, separate chat-only vs loaded probe TTFT).
- Negative cases: bad pairing, duplicate job_id/family-seed/arm, wrong rotation order,
  overlapping windows, partial batches, truncated-as-complete, insufficient probes (<20),
  failed probes, zero valid probes, probe mode bleed, mixed mock/real inputs, zero
  verified arm, and unsubstantiated vs substantiated not_fit.
- Separate exploratory pilot comparison on the optional pilot inputs (when
  available), explicitly labelled and never combined with mock data.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


import prepare as prep_mod  # noqa: E402
import readout  # noqa: E402
from run_arm import job_list  # noqa: E402

PILOT_SCRATCH_DIR = Path(__import__("os").getenv("CAPACITY_PILOT_INPUTS", str(HERE / "optional-pilot")))


def build_mock_fixture(
    root: Path,
    plan: list[dict[str, Any]],
    *,
    loaded_probes_per_arm: int = 24,
    chat_only_probes_per_batch: int = 24,
    include_oow_and_tail_probes: bool = True,
) -> dict[str, Path]:
    """Create a synthetic 6-batch x 3-arm + 6 chat-only baseline mock directory."""
    (root / "run-mode.json").write_text(
        json.dumps({"backend": "test", "kind": "followup_mock", "reps": [b["rep"] for b in plan]}),
        encoding="utf-8",
    )
    loaded_probe_path = root / "loaded-probes.jsonl"
    chat_only_probe_path = root / "chat-only-probes.jsonl"
    loaded_lines: list[str] = []
    chat_lines: list[str] = []

    # Active service time & probe TTFT models (synthetic mock units, never hardware results)
    active_by_workers = {1: 1.0, 2: 1.4, 4: 2.2}
    probe_ttft_by_workers = {1: 0.060, 2: 0.085, 4: 0.130}
    chat_only_ttft_base = 0.040
    watts_by_workers = {1: 280.0, 2: 270.0, 4: 250.0}

    cursor = 1_800_000_000.0
    for b_idx, batch in enumerate(plan):
        rep = int(batch["rep"])
        order = list(batch["order"])
        jobs = batch["jobs"]

        # 1) Chat-only baseline window (strictly disjoint from all loaded arm windows)
        c0 = cursor
        c1 = c0 + 80.0
        cursor = c1 + 20.0
        (root / f"chat-only-rep{rep}.json").write_text(
            json.dumps({
                "rep": rep,
                "mode": "chat_only",
                "status": "complete",
                "t_win0": c0,
                "t_win1": c1,
                "telemetry_kind": "mock",
            }),
            encoding="utf-8",
        )
        if include_oow_and_tail_probes:
            chat_lines.append(json.dumps({
                "probe": -1, "mode": "chat_only", "rep": rep, "arm": "chat_only",
                "t_send": c0 - 0.05, "ttft_s": 0.999, "wall_s": 1.1, "http": 200,
                "error": None, "chars": 20, "data_origin": "mock",
            }))
            chat_lines.append(json.dumps({
                "probe": 999, "mode": "chat_only", "rep": rep, "arm": "chat_only",
                "t_send": c1 + 0.05, "ttft_s": 0.999, "wall_s": 1.1, "http": 200,
                "error": None, "chars": 20, "data_origin": "mock",
            }))
        for p_idx in range(chat_only_probes_per_batch):
            ts = c0 + 1.0 + p_idx * 2.5
            ttft = round(chat_only_ttft_base + 0.001 * (p_idx % 10) + 0.0005 * b_idx, 4)
            chat_lines.append(json.dumps({
                "probe": p_idx, "mode": "chat_only", "rep": rep, "arm": "chat_only",
                "t_send": ts, "ttft_s": ttft, "wall_s": round(ttft + 0.25, 4),
                "http": 200, "error": None, "chars": 24, "data_origin": "mock",
            }))

        # 2) Three arms executed strictly in planned rotated order
        for slots in order:
            t_arm0 = cursor
            worker_free = [0.0] * slots
            base_active = active_by_workers[slots]
            sessions: list[dict[str, Any]] = []
            max_end = 0.0

            for j_idx, j in enumerate(jobs):
                # Deterministic round-robin to earliest-free worker
                w_idx = min(range(slots), key=lambda k: (worker_free[k], k))
                start_rel = worker_free[w_idx]
                dur = round(base_active + 0.01 * (j_idx % 5) + 0.002 * b_idx, 4)
                # Inject deterministic failures on j_idx == 0 for S1 rep 2 (to test first_verified_s skips failed!)
                # and on j_idx == 100 for S1 across batches so error accounting is exercised.
                is_failed = (slots == 1 and rep == 2 and j_idx == 0) or (slots == 1 and j_idx == 100)
                if slots == 1 and rep == 2 and j_idx == 0:
                    dur = 0.40  # finishes BEFORE j_idx == 1, but verified=False!
                end_rel = round(start_rel + dur, 4)
                worker_free[w_idx] = end_rel
                if end_rel > max_end:
                    max_end = end_rel

                st0 = t_arm0 + start_rel
                st1 = t_arm0 + end_rel
                req_err = None
                req_http = 200
                fail_class = None
                verified = True
                tools = [
                    {"name": "read_file", "ok": True, "dur_s": 0.001},
                    {"name": "write_file", "ok": True, "dur_s": 0.001},
                    {"name": "finish", "ok": True, "dur_s": 0.0},
                ]
                if is_failed:
                    verified = False
                    if j_idx == 0:
                        fail_class = "wrong_output"
                        tools[1]["ok"] = False
                    else:
                        fail_class = "http_500"
                        req_err = "http_500"
                        req_http = 500

                req = {
                    "t_send": st0 + 0.001,
                    "t_first": None if req_err else st0 + 0.05 * slots,
                    "t_end": st1 - 0.001,
                    "http": req_http,
                    "finish": "error" if req_err else "tool_calls",
                    "error": req_err,
                    "prompt_ms": 20.0,
                    "predicted_ms": 80.0,
                    "prompt_n": 100,
                    "predicted_n": None if req_err else 32,
                }
                sessions.append({
                    "job_id": j["job_id"],
                    "family": j["family"],
                    "seed": j["seed"],
                    "requests": [req],
                    "tools": tools,
                    "t0": st0,
                    "t1": st1,
                    "wall_s": round(dur, 3),
                    "inference_s": round(dur * 0.95, 4),
                    "tool_s": round(dur * 0.03, 4),
                    "harness_s": round(dur * 0.02, 4),
                    "verified": verified,
                    "fail_class": fail_class,
                    "turns": 1,
                    "verify_s": 0.0001,
                })

            t_arm1 = t_arm0 + max_end + 0.01
            cursor = t_arm1 + 20.0
            win_s = t_arm1 - t_arm0
            watts = watts_by_workers[slots]
            arm_obj = {
                "arm": f"S{slots}",
                "slots": slots,
                "rep": rep,
                "base_url": "http://127.0.0.1:8294",
                "alias": "mock-model",
                "jobs_expected": len(jobs),
                "per_session_ctx": 32768,
                "preflight": {
                    "health": "ok",
                    "slots": slots + 1,
                    "free_mib": 7000.0 - 500.0 * slots,
                    "problems": [],
                },
                "sessions": sessions,
                "not_run": [],
                "status": "complete",
                "t_arm0": t_arm0,
                "t_arm1": t_arm1,
                "telemetry": {
                    "kind": "mock",
                    "n": int(win_s),
                    "mean_w": watts,
                    "joules": round(watts * win_s, 3),
                    "peak_mem_mib": 24000.0 + 600.0 * slots,
                    "mem_total_mib": 32607.0,
                    "sampler_errors": 0,
                },
            }
            (root / f"arm-S{slots}-rep{rep}.json").write_text(json.dumps(arm_obj), encoding="utf-8")

            if include_oow_and_tail_probes:
                # Probe before t_arm0 (must be strictly excluded)
                loaded_lines.append(json.dumps({
                    "probe": -1, "mode": "loaded", "rep": rep, "arm": f"S{slots}",
                    "t_send": t_arm0 - 0.05, "ttft_s": 9.999, "wall_s": 10.0,
                    "http": 200, "error": None, "chars": 20, "data_origin": "mock",
                }))
                # Probe after t_arm1 (must be strictly excluded)
                loaded_lines.append(json.dumps({
                    "probe": 998, "mode": "loaded", "rep": rep, "arm": f"S{slots}",
                    "t_send": t_arm1 + 0.05, "ttft_s": 9.999, "wall_s": 10.0,
                    "http": 200, "error": None, "chars": 20, "data_origin": "mock",
                }))
                # Probe sent just before t_arm1 whose t_first lands after t_arm1 (straddling tail -> excluded)
                loaded_lines.append(json.dumps({
                    "probe": 999, "mode": "loaded", "rep": rep, "arm": f"S{slots}",
                    "t_send": t_arm1 - 0.02, "ttft_s": 0.500, "wall_s": 0.800,
                    "http": 200, "error": None, "chars": 20, "data_origin": "mock",
                }))

            step = (win_s - 4.0) / max(1, loaded_probes_per_arm)
            for p_idx in range(loaded_probes_per_arm):
                ts = t_arm0 + 1.0 + p_idx * step
                ttft = round(probe_ttft_by_workers[slots] + 0.002 * p_idx + 0.001 * b_idx, 4)
                loaded_lines.append(json.dumps({
                    "probe": p_idx, "mode": "loaded", "rep": rep, "arm": f"S{slots}",
                    "t_send": ts, "ttft_s": ttft, "wall_s": round(ttft + 0.30, 4),
                    "http": 200, "error": None, "chars": 24, "data_origin": "mock",
                }))

    loaded_probe_path.write_text("\n".join(loaded_lines) + "\n", encoding="utf-8")
    chat_only_probe_path.write_text("\n".join(chat_lines) + "\n", encoding="utf-8")
    return {"loaded_probes": loaded_probe_path, "chat_only_probes": chat_only_probe_path}


class FollowupReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = prep_mod.prepare()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)
        self.paths = build_mock_fixture(self.d, self.plan)

    def _run(self, **kwargs: Any) -> tuple[int, dict[str, Any]]:
        return readout.run_readout(
            str(self.d),
            mode=kwargs.pop("mode", "followup"),
            loaded_probe_paths=kwargs.pop("loaded_probe_paths", [str(self.paths["loaded_probes"])]),
            chat_only_probe_paths=kwargs.pop("chat_only_probe_paths", [str(self.paths["chat_only_probes"])]),
            plan=kwargs.pop("plan", self.plan),
            **kwargs,
        )

    def test_prepare_uniqueness_and_determinism(self) -> None:
        plan_a = prep_mod.prepare()
        plan_b = prep_mod.prepare()
        raw_a = json.dumps(plan_a, sort_keys=True, indent=2).encode()
        raw_b = json.dumps(plan_b, sort_keys=True, indent=2).encode()
        self.assertEqual(raw_a, raw_b)
        self.assertEqual(
            hashlib.sha256(raw_a + b"\n").hexdigest(),
            "596dff90b4f8f8cff2f16417f6faa4d3eaa16029b7b72d8f1b78517f431235e8",
        )
        self.assertEqual([b["rep"] for b in plan_a], [2, 4, 5, 7, 8, 9])
        orders = [tuple(b["order"]) for b in plan_a]
        self.assertEqual(len(set(orders)), 6)
        digests = [j["input_sha256"] for b in plan_a for j in b["jobs"]]
        self.assertEqual(len(digests), 1440)
        self.assertEqual(len(set(digests)), 1440)
        pilot_digests = {prep_mod.key(r["family"], r["seed"]) for r in job_list(24, 1)}
        self.assertTrue(pilot_digests.isdisjoint(set(digests)))
        self.assertEqual(readout.validate_plan(plan_a), [])

    def test_full_six_batch_mock_fixture_ok(self) -> None:
        rc, s = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(s["overall"], "READOUT_OK")
        self.assertEqual(s["data_origin"], "mock_fixture")
        self.assertTrue(s["no_winner_declared"])
        self.assertEqual(s["p95_withheld_arms"], [])
        self.assertEqual(len(s["batches"]), 6)

        # Verify all 6 rotated orders matched planned permutations
        for b in s["batches"]:
            self.assertTrue(b["order_matches_plan"])
            self.assertEqual(b["observed_order"], b["planned_order"])
            self.assertEqual(b["missing_arms"], [])

        # Verify first_verified_s on rep 2 S1 skips failed j_idx=0 (0.40s) and picks j_idx=1 (0.40 + 1.01 = 1.41s)
        rep2 = s["batches"][0]
        s1 = rep2["arms"]["S1"]
        self.assertEqual(s1["verified"], 238)
        self.assertEqual(s1["failed"], 2)
        self.assertEqual(s1["fail_classes"], {"wrong_output": 1, "http_500": 1})
        self.assertEqual(s1["requests_errored"], 1)
        self.assertEqual(s1["tool_calls_failed"], 1)
        self.assertEqual(s1["first_verified_job_id"], "r2-j01")
        self.assertAlmostEqual(s1["first_verified_s"], 1.41, places=3)

        # Verify queue wait & active time ordering across S1/S2/S4
        s2 = rep2["arms"]["S2"]
        s4 = rep2["arms"]["S4"]
        self.assertGreater(s1["queue_wait_s"]["p50"], s2["queue_wait_s"]["p50"])
        self.assertGreater(s2["queue_wait_s"]["p50"], s4["queue_wait_s"]["p50"])
        self.assertLess(s1["active_s"]["p50"], s2["active_s"]["p50"])
        self.assertLess(s2["active_s"]["p50"], s4["active_s"]["p50"])
        self.assertGreater(s4["jobs_per_hour_verified"], s2["jobs_per_hour_verified"])
        self.assertGreater(s2["jobs_per_hour_verified"], s1["jobs_per_hour_verified"])

        # Verify strict in-window filtering on probes (24 valid, 2 OOW + 1 tail excluded)
        for n in ("S1", "S2", "S4"):
            pl = rep2["arms"][n]["probe_loaded"]
            self.assertEqual(pl["valid_n"], 24)
            self.assertEqual(pl["error_n"], 0)
            self.assertGreaterEqual(pl["excluded_out_of_window"], 2)
            self.assertEqual(pl["excluded_tail_after_window"], 1)
            self.assertIsNotNone(pl["ttft_p50_s"])
            self.assertIsNotNone(pl["ttft_p95_s"])
            self.assertIsNone(pl["p95_withheld_reason"])

        # Separate chat-only vs loaded foreground comparison
        co = rep2["chat_only"]["probe_chat_only"]
        self.assertEqual(co["valid_n"], 24)
        self.assertIsNotNone(co["ttft_p50_s"])
        self.assertIsNotNone(co["ttft_p95_s"])
        fg4 = rep2["foreground_loaded_vs_chat_only"]["S4"]
        self.assertTrue(fg4["available"])
        self.assertGreater(fg4["ttft_p50_delta_s"], 0)
        self.assertGreater(fg4["ttft_p95_delta_s"], 0)

        # Across-batch spread has n=6 everywhere
        self.assertEqual(s["per_worker_summary"]["S4"]["n_ok_batches"], 6)
        self.assertEqual(s["per_worker_summary"]["S4"]["probe_loaded_p95_available_batches"], 6)
        self.assertEqual(s["chat_only_summary"]["n_batches"], 6)
        self.assertEqual(s["paired_across_batches"]["S4_vs_S2"]["n_batches"], 6)
        self.assertEqual(s["paired_across_batches"]["S4_vs_S2"]["batches_faster_batch_wall"], 6)

    def test_negative_duplicate_job_id(self) -> None:
        p = self.d / "arm-S2-rep4.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["sessions"][1] = dict(obj["sessions"][0])
        p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        arm = next(b["arms"]["S2"] for b in s["batches"] if b["rep"] == 4)
        self.assertTrue(any("duplicate_job_id" in r for r in arm["invalid_reasons"]))

    def test_negative_bad_pairing_wrong_seed(self) -> None:
        p = self.d / "arm-S4-rep5.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["sessions"][5]["seed"] += 99999
        p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        arm = next(b["arms"]["S4"] for b in s["batches"] if b["rep"] == 5)
        self.assertTrue(any("pairing_unexpected_jobs" in r for r in arm["invalid_reasons"]))
        self.assertTrue(any("pairing_missing_jobs" in r for r in arm["invalid_reasons"]))

    def test_negative_duplicate_arm_file(self) -> None:
        src = (self.d / "arm-S1-rep2.json").read_text(encoding="utf-8")
        (self.d / "arm-S1-rep2-dup.json").write_text(src, encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        self.assertTrue(any("duplicate_arm_key" in r for r in s["global_invalid_reasons"]))

    def test_negative_order_rotation_mismatch(self) -> None:
        # Rep 2 planned order is (1, 2, 4); swap timestamps of S2 and S4 so observed is (1, 4, 2)
        p2 = self.d / "arm-S2-rep2.json"
        p4 = self.d / "arm-S4-rep2.json"
        a2 = json.loads(p2.read_text(encoding="utf-8"))
        a4 = json.loads(p4.read_text(encoding="utf-8"))
        shift = a4["t_arm0"] - a2["t_arm0"]

        def _shift_arm(arm: dict[str, Any], dt: float) -> None:
            arm["t_arm0"] += dt
            arm["t_arm1"] += dt
            for sess in arm["sessions"]:
                sess["t0"] += dt
                sess["t1"] += dt
                for r in sess["requests"]:
                    r["t_send"] += dt
                    if r["t_first"] is not None:
                        r["t_first"] += dt
                    r["t_end"] += dt

        # Make S4 start earlier than S2 without overlapping S1 or each other
        orig_s2_0, orig_s4_0 = a2["t_arm0"], a4["t_arm0"]
        _shift_arm(a4, -(orig_s4_0 - orig_s2_0))
        _shift_arm(a2, +(a4["t_arm1"] - orig_s2_0 + 20.0))
        p2.write_text(json.dumps(a2), encoding="utf-8")
        p4.write_text(json.dumps(a4), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        self.assertTrue(any("order_rotation_mismatch:rep2" in r for r in s["global_invalid_reasons"]))

    def test_negative_overlapping_chat_only_and_loaded_window(self) -> None:
        c_path = self.d / "chat-only-rep2.json"
        a1 = json.loads((self.d / "arm-S1-rep2.json").read_text(encoding="utf-8"))
        cw = json.loads(c_path.read_text(encoding="utf-8"))
        cw["t_win1"] = a1["t_arm0"] + 5.0
        c_path.write_text(json.dumps(cw), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        self.assertTrue(any("window_overlap" in r for r in s["global_invalid_reasons"]))

    def test_negative_partial_missing_arm(self) -> None:
        (self.d / "arm-S4-rep9.json").unlink()
        rc, s = self._run()
        self.assertEqual(rc, 3)
        self.assertEqual(s["overall"], "INCOMPLETE")
        self.assertTrue(any("rep9_missing_arms:S4" in r for r in s["global_incomplete_reasons"]))

    def test_negative_partial_deadline_with_not_run(self) -> None:
        p = self.d / "arm-S4-rep8.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        kept = obj["sessions"][:120]
        dropped = [s["job_id"] for s in obj["sessions"][120:]]
        obj["sessions"] = kept
        obj["not_run"] = dropped
        obj["status"] = "partial_deadline"
        p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 3)
        self.assertEqual(s["overall"], "INCOMPLETE")
        arm = next(b["arms"]["S4"] for b in s["batches"] if b["rep"] == 8)
        self.assertEqual(arm["verdict"], "INCOMPLETE")
        self.assertEqual(arm["not_run"], 120)

    def test_negative_truncated_batch_claiming_complete_is_invalid(self) -> None:
        p = self.d / "arm-S4-rep8.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["sessions"] = obj["sessions"][:120]
        obj["not_run"] = []
        obj["status"] = "complete"
        p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")

    def test_negative_missing_chat_only_baseline(self) -> None:
        (self.d / "chat-only-rep2.json").unlink()
        rc, s = self._run()
        self.assertEqual(rc, 3)
        self.assertEqual(s["overall"], "INCOMPLETE")
        self.assertTrue(any("rep2_missing_chat_only_baseline" in r for r in s["global_incomplete_reasons"]))

    def test_negative_insufficient_loaded_probes_withholds_p95(self) -> None:
        # Leave exactly 19 valid in-window probes on rep 2 S4, plus extra OOW probes
        lines = [json.loads(x) for x in self.paths["loaded_probes"].read_text(encoding="utf-8").splitlines() if x.strip()]
        kept = []
        count = 0
        for rec in lines:
            if rec.get("rep") == 2 and rec.get("arm") == "S4" and 0 <= rec.get("probe", -1) < 24:
                count += 1
                if count > 19:
                    continue
            kept.append(rec)
        # Add 5 more out-of-window probes right before t_arm0 to confirm OOW never pads n to 20
        a4 = json.loads((self.d / "arm-S4-rep2.json").read_text(encoding="utf-8"))
        for i in range(5):
            kept.append({
                "probe": 500 + i, "mode": "loaded", "rep": 2, "arm": "S4",
                "t_send": a4["t_arm0"] - 1.0 - i, "ttft_s": 0.05, "wall_s": 0.3,
                "http": 200, "error": None, "chars": 20, "data_origin": "mock",
            })
        self.paths["loaded_probes"].write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")

        rc, s = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(s["overall"], "READOUT_OK_PROBE_P95_WITHHELD")
        rep2 = s["batches"][0]
        pl = rep2["arms"]["S4"]["probe_loaded"]
        self.assertEqual(pl["valid_n"], 19)
        self.assertEqual(pl["error_n"], 0)
        self.assertIsNotNone(pl["ttft_p50_s"])
        self.assertIsNone(pl["ttft_p95_s"])
        self.assertEqual(pl["p95_withheld_reason"], "n_valid<20")
        self.assertIsNone(rep2["paired_comparisons"]["S4_vs_S2"]["probe_loaded_ttft_p95_delta_s"])
        self.assertIsNone(rep2["foreground_loaded_vs_chat_only"]["S4"]["ttft_p95_delta_s"])
        self.assertEqual(s["per_worker_summary"]["S4"]["probe_loaded_p95_available_batches"], 5)

    def test_negative_insufficient_chat_only_probes_withholds_p95(self) -> None:
        lines = [json.loads(x) for x in self.paths["chat_only_probes"].read_text(encoding="utf-8").splitlines() if x.strip()]
        kept = []
        count = 0
        for rec in lines:
            if rec.get("rep") == 2 and 0 <= rec.get("probe", -1) < 24:
                count += 1
                if count > 19:
                    continue
            kept.append(rec)
        self.paths["chat_only_probes"].write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")

        rc, s = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(s["overall"], "READOUT_OK_PROBE_P95_WITHHELD")
        rep2 = s["batches"][0]
        co = rep2["chat_only"]["probe_chat_only"]
        self.assertEqual(co["valid_n"], 19)
        self.assertIsNotNone(co["ttft_p50_s"])
        self.assertIsNone(co["ttft_p95_s"])
        self.assertEqual(co["p95_withheld_reason"], "n_valid<20")
        for n in ("S1", "S2", "S4"):
            fg = rep2["foreground_loaded_vs_chat_only"][n]
            self.assertIsNotNone(fg["ttft_p50_delta_s"])
            self.assertIsNone(fg["ttft_p95_delta_s"])

    def test_negative_failed_probe_withholds_p95_even_above_20(self) -> None:
        a2 = json.loads((self.d / "arm-S2-rep5.json").read_text(encoding="utf-8"))
        with self.paths["loaded_probes"].open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "probe": 777, "mode": "loaded", "rep": 5, "arm": "S2",
                "t_send": a2["t_arm0"] + 5.0, "ttft_s": None, "wall_s": 8.0,
                "http": None, "error": "timeout", "chars": 0, "data_origin": "mock",
            }) + "\n")
        rc, s = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(s["overall"], "READOUT_OK_PROBE_P95_WITHHELD")
        rep5 = next(b for b in s["batches"] if b["rep"] == 5)
        pl = rep5["arms"]["S2"]["probe_loaded"]
        self.assertEqual(pl["valid_n"], 24)
        self.assertEqual(pl["error_n"], 1)
        self.assertIsNotNone(pl["ttft_p50_s"])
        self.assertIsNone(pl["ttft_p95_s"])
        self.assertEqual(pl["p95_withheld_reason"], "probe_errors")

    def test_negative_zero_valid_loaded_probes_invalid(self) -> None:
        lines = [json.loads(x) for x in self.paths["loaded_probes"].read_text(encoding="utf-8").splitlines() if x.strip()]
        for rec in lines:
            if rec.get("rep") == 7 and rec.get("arm") == "S1":
                rec["error"] = "timeout"
                rec["http"] = None
                rec["ttft_s"] = None
        self.paths["loaded_probes"].write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        arm = next(b["arms"]["S1"] for b in s["batches"] if b["rep"] == 7)
        self.assertIn("no_valid_loaded_probe", arm["invalid_reasons"])

    def test_negative_zero_valid_chat_only_probes_invalid(self) -> None:
        lines = [json.loads(x) for x in self.paths["chat_only_probes"].read_text(encoding="utf-8").splitlines() if x.strip()]
        for rec in lines:
            if rec.get("rep") == 7:
                rec["http"] = 500
                rec["error"] = "http_500"
        self.paths["chat_only_probes"].write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        self.assertIn("no_valid_chat_only_probe:rep7", s["global_invalid_reasons"])

    def test_negative_missing_loaded_probes_arg_invalid(self) -> None:
        rc, s = self._run(loaded_probe_paths=[])
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")

    def test_negative_probe_mode_bleed_invalid(self) -> None:
        a1 = json.loads((self.d / "arm-S1-rep2.json").read_text(encoding="utf-8"))
        with self.paths["loaded_probes"].open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "probe": 888, "mode": "chat_only", "rep": 2, "arm": "S1",
                "t_send": a1["t_arm0"] + 3.0, "ttft_s": 0.04, "wall_s": 0.2,
                "http": 200, "error": None, "chars": 20, "data_origin": "mock",
            }) + "\n")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        arm = s["batches"][0]["arms"]["S1"]
        self.assertIn("probe_mode_bleed_in_window", arm["invalid_reasons"])

    def test_negative_mixed_mock_and_real_arms_invalid(self) -> None:
        p = self.d / "arm-S1-rep2.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["telemetry"]["kind"] = "nvidia"
        p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        self.assertEqual(s["data_origin"], "MIXED_INVALID")
        self.assertTrue(any("mixed_mock_and_real_telemetry" in r for r in s["global_invalid_reasons"]))

    def test_negative_mixed_real_arms_with_mock_probes_invalid(self) -> None:
        # Mark all arms and chat-only as nvidia + run-mode real, keep probes tagged mock
        (self.d / "run-mode.json").write_text(json.dumps({"backend": "real", "kind": "full"}), encoding="utf-8")
        for p in self.d.glob("arm-S*-rep*.json"):
            obj = json.loads(p.read_text(encoding="utf-8"))
            obj["telemetry"]["kind"] = "nvidia"
            p.write_text(json.dumps(obj), encoding="utf-8")
        for p in self.d.glob("chat-only-rep*.json"):
            obj = json.loads(p.read_text(encoding="utf-8"))
            obj["telemetry_kind"] = "nvidia"
            p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        self.assertIn("mixed_real_arm_with_mock_probe", s["global_invalid_reasons"])

    def test_negative_zero_verified_arm_diagnostic_invalid(self) -> None:
        p = self.d / "arm-S1-rep2.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        for sess in obj["sessions"]:
            sess["verified"] = False
            sess["fail_class"] = "wrong_output"
        p.write_text(json.dumps(obj), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")
        arm = s["batches"][0]["arms"]["S1"]
        self.assertIn("zero_verified_jobs", arm["invalid_reasons"])
        self.assertIsNone(arm["first_verified_s"])
        self.assertIsNone(arm["energy_kj"])
        self.assertIsNone(arm["j_per_verified_job"])
        self.assertEqual(arm["jobs_per_hour_verified"], 0.0)

    def test_negative_unsubstantiated_not_fit_invalid(self) -> None:
        p = self.d / "arm-S4-rep9.json"
        p.write_text(json.dumps({
            "arm": "S4", "slots": 4, "rep": 9, "status": "not_fit",
            "reason": "generic error", "sessions": [], "telemetry": {"kind": "mock"},
        }), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 2)
        self.assertEqual(s["overall"], "INVALID")

    def test_substantiated_not_fit_fit_limited(self) -> None:
        p = self.d / "arm-S4-rep9.json"
        p.write_text(json.dumps({
            "arm": "S4", "slots": 4, "rep": 9, "status": "not_fit",
            "reason": "oom_during_load",
            "evidence": ["CUDA error: out of memory while allocating KV cache"],
            "sessions": [], "telemetry": {"kind": "mock"},
        }), encoding="utf-8")
        rc, s = self._run()
        self.assertEqual(rc, 0)
        self.assertEqual(s["overall"], "FIT_LIMITED")

    def test_exploratory_pilot_real_scratch_if_available(self) -> None:
        if not (PILOT_SCRATCH_DIR / "arm-S1-rep1.json").is_file():
            self.skipTest("pilot scratch dir not present")
        rc, s = readout.run_readout(str(PILOT_SCRATCH_DIR), mode="exploratory-pilot")
        self.assertEqual(rc, 0)
        self.assertEqual(s["overall"], "EXPLORATORY_PILOT_ONLY")
        self.assertEqual(s["data_origin"], "real_pilot_full_rep1")
        self.assertIn("EXPLORATORY PILOT COMPARISON ONLY", s["warning"])
        b = s["batches"][0]
        self.assertEqual(b["rep"], 1)
        self.assertEqual(b["arms"]["S1"]["verified"], 21)
        self.assertEqual(b["arms"]["S2"]["verified"], 24)
        self.assertEqual(b["arms"]["S4"]["verified"], 24)
        self.assertAlmostEqual(b["arms"]["S1"]["first_verified_s"], 1.217, places=2)
        self.assertAlmostEqual(b["arms"]["S2"]["first_verified_s"], 1.564, places=2)
        self.assertAlmostEqual(b["arms"]["S4"]["first_verified_s"], 2.325, places=2)
        # No probe files exist in scratch dir -> explicitly unsupplied & p95 None
        for n in ("S1", "S2", "S4"):
            self.assertFalse(b["arms"][n]["probe_loaded"]["supplied"])
            self.assertIsNone(b["arms"][n]["probe_loaded"]["ttft_p95_s"])
        p42 = b["paired_comparisons"]["S4_vs_S2"]
        self.assertEqual(p42["n_paired_jobs"], 24)
        self.assertEqual(p42["counts"]["longer_active"], 24)
        self.assertEqual(p42["counts"]["earlier_finish"], 19)

    def test_exploratory_pilot_rejects_mixed_mock_and_real(self) -> None:
        if not (PILOT_SCRATCH_DIR / "arm-S1-rep1.json").is_file():
            self.skipTest("pilot scratch dir not present")
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            for n in (1, 2, 4):
                obj = json.loads((PILOT_SCRATCH_DIR / f"arm-S{n}-rep1.json").read_text(encoding="utf-8"))
                if n == 4:
                    obj["telemetry"]["kind"] = "mock"
                (tpath / f"arm-S{n}-rep1.json").write_text(json.dumps(obj), encoding="utf-8")
            rc, s = readout.run_readout(str(tpath), mode="exploratory-pilot")
            self.assertEqual(rc, 2)
            self.assertEqual(s["overall"], "INVALID")
            self.assertTrue(any("mixed_mock_and_real_telemetry" in r for r in s["global_invalid_reasons"]))


    def test_cli_end_to_end_json_and_md_write(self) -> None:
        import contextlib, io
        out_json = self.d / "readout.json"
        out_md = self.d / "readout.md"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = readout.main([
                "--out-dir", str(self.d),
                "--mode", "followup",
                "--loaded-probes", str(self.paths["loaded_probes"]),
                "--chat-only-probes", str(self.paths["chat_only_probes"]),
                "--write-json", str(out_json),
                "--write-md", str(out_md),
            ])
        self.assertEqual(rc, 0)
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(parsed["overall"], "READOUT_OK")
        self.assertEqual(parsed["data_origin"], "mock_fixture")
        md_text = out_md.read_text(encoding="utf-8")
        self.assertIn("paired comparisons (B minus A)", md_text)
        self.assertIn("S4_vs_S2", md_text)

    def test_validate_plan_rejects_duplicate_digest_and_pilot_overlap(self) -> None:
        import copy
        bad_dup = copy.deepcopy(self.plan)
        bad_dup[1]["jobs"][0]["input_sha256"] = bad_dup[0]["jobs"][0]["input_sha256"]
        errs = readout.validate_plan(bad_dup)
        self.assertTrue(any("plan_duplicate_input_sha256" in e for e in errs))

        bad_pilot = copy.deepcopy(self.plan)
        p0 = job_list(24, 1)[0]
        bad_pilot[0]["jobs"][0]["input_sha256"] = prep_mod.key(p0["family"], p0["seed"])
        errs2 = readout.validate_plan(bad_pilot)
        self.assertTrue(any("plan_overlaps_pilot" in e for e in errs2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
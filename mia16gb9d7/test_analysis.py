#!/usr/bin/env python3
"""Synthetic tests for analysis.py. Every fixture is SYNTHETIC (flag set on each leg); no measured numbers.

Run: python3 test_analysis.py  (or python3 -m pytest -q test_analysis.py)
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis  # noqa: E402


def leg(name, status="pass", phase="generate", cls="none", peak=10000, **extra):
    rec = {"leg": name, "status": status, "phase": phase, "failure_class": cls,
           "peak_vram_mib_nvidia_smi": peak, "wall_s": 1.5, "synthetic": True}
    rec.update(extra)
    return rec


def full_pass(peak=14000):
    legs = [leg("startup", phase="load", peak=peak),
            leg("short_text", peak=peak, result={"ttft_s": 0.4, "new_tokens": 6, "total_s": 0.9}),
            leg("tool_call", peak=peak, result={"ttft_s": 0.5, "new_tokens": 30, "total_s": 2.0})]
    for n, tgt in zip(analysis.CTX_LEGS, [8192, 32768, 65536, 131072, 262144]):
        legs.append(leg(n, peak=peak, requested_context_tokens=tgt, completed_prompt_tokens=tgt + 7,
                        result={"ttft_s": 1.0, "new_tokens": 3, "total_s": 1.2}))
    return legs


class Fixture:
    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="9d7-synthetic-", dir=os.environ.get("TMPDIR"))

    def write(self, legs):
        d = os.path.join(self.root, "out")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, "legs"))
        for rec in legs:
            with open(os.path.join(d, "legs", f"{rec['leg']}.json"), "w") as f:
                json.dump(rec, f)
        return d

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()

    def tearDown(self):
        self.fx.close()

    def run_case(self, legs):
        d = self.fx.write(legs)
        r = analysis.build(d)
        for name in ("readout.json", "summary.json", "readout.md", "line1.txt"):
            self.assertTrue(os.path.exists(os.path.join(d, name)), name)
        return r, d

    def test_all_pass_is_reproduced_under_cap(self):
        r, d = self.run_case(full_pass(peak=14000))
        self.assertEqual(r["verdict"], "REPRODUCED")
        self.assertTrue(r["synthetic"])
        self.assertIn("under the 16 GiB cap", r["cap"])
        self.assertEqual(r["summary"]["pass"], 8)
        self.assertEqual(r["summary"]["fail"], 0)
        self.assertEqual(r["summary"]["ctx"]["ctx_262144"]["completed_prompt_tokens"], 262151)
        line1 = open(os.path.join(d, "line1.txt")).read()
        self.assertTrue(line1.startswith("SYNTHETIC FIXTURE, NOT A MEASUREMENT: REPRODUCED"))

    def test_peak_over_16gib_is_never_a_16gb_reproduction(self):
        r, d = self.run_case(full_pass(peak=17000))
        self.assertEqual(r["verdict"], "REPRODUCED ON 32 GB, NOT UNDER 16 GB")
        self.assertNotEqual(r["verdict"], "REPRODUCED")
        self.assertEqual(r["cap_outcome"], "over")
        self.assertEqual(r["cap_measured_peak_mib"], 17000)
        self.assertIn("NOT a 16 GB reproduction", r["cap"])
        self.assertIn("32 GB run", r["cap"])
        line1 = open(os.path.join(d, "line1.txt")).read()
        self.assertIn("REPRODUCED ON 32 GB, NOT UNDER 16 GB", line1)

    def test_peak_exactly_at_cap_is_under_cap(self):
        r, _ = self.run_case(full_pass(peak=analysis.CAP_MIB))
        self.assertEqual(r["verdict"], "REPRODUCED")
        self.assertEqual(r["cap_outcome"], "under")

    def test_full_pass_without_vram_samples_is_cap_not_measured(self):
        r, _ = self.run_case(full_pass(peak=0))
        self.assertEqual(r["verdict"], "REPRODUCED, CAP NOT MEASURED")
        self.assertEqual(r["cap_outcome"], "unmeasured")

    def test_partial_over_cap_carries_not_under_16gb(self):
        legs = [x for x in full_pass(peak=17000) if x["leg"] != "ctx_262144"]
        r, _ = self.run_case(legs)
        self.assertEqual(r["verdict"], "PARTIAL ON 32 GB, NOT UNDER 16 GB")

    def test_cap_json_says_requested_not_enforced(self):
        r, d = self.run_case(full_pass(peak=14000))
        self.assertTrue(r["cap_requested_by_budget"])
        self.assertEqual(r["cap_outcome"], "under")
        self.assertNotIn("cap_enforced_by_budget", json.dumps(r))
        self.assertNotIn("cap_enforced_by_budget", open(os.path.join(d, "readout.json")).read())

    def test_missing_ctx_leg_is_partial(self):
        legs = [x for x in full_pass() if x["leg"] != "ctx_262144"]
        r, _ = self.run_case(legs)
        self.assertEqual(r["verdict"], "PARTIAL")
        self.assertIn("not run: ctx_262144", r["reason"])

    def test_failed_ctx_leg_is_partial_with_model_class(self):
        legs = full_pass()
        for x in legs:
            if x["leg"] == "ctx_131072":
                x.update(status="fail", failure_class="model")
        r, _ = self.run_case(legs)
        self.assertEqual(r["verdict"], "PARTIAL")
        self.assertIn("failed: ctx_131072", r["reason"])
        self.assertEqual(r["summary"]["failure_classes"], {"model": 1})

    def test_startup_oom_is_not_reproduced_here(self):
        r, _ = self.run_case([leg("startup", status="fail", phase="load", cls="oom", peak=16000)])
        self.assertEqual(r["verdict"], "NOT REPRODUCED HERE")
        self.assertIn("phase load", r["reason"])

    def test_harness_failure_is_labelled_harness(self):
        legs = [leg("startup", phase="load"), leg("short_text", status="fail", cls="harness", phase="generate")]
        r, _ = self.run_case(legs)
        self.assertEqual(r["verdict"], "HARNESS")

    def test_only_startup_is_incomplete(self):
        r, _ = self.run_case([leg("startup", phase="load")])
        self.assertEqual(r["verdict"], "INCOMPLETE")

    def test_no_startup_record_is_incomplete(self):
        r, _ = self.run_case([leg("short_text")])
        self.assertEqual(r["verdict"], "INCOMPLETE")

    def test_counts_match_fixture_files(self):
        legs = full_pass()
        legs[4]["status"] = "fail"
        legs[4]["failure_class"] = "model"
        r, d = self.run_case(legs)
        n_files = len([f for f in os.listdir(os.path.join(d, "legs")) if f.endswith(".json")])
        self.assertEqual(n_files, len(legs))
        self.assertEqual(r["summary"]["legs_recorded"], n_files)
        self.assertEqual(r["summary"]["pass"] + r["summary"]["fail"], n_files)
        self.assertEqual(r["summary"]["fail"], 1)
        summary = json.load(open(os.path.join(d, "summary.json")))
        self.assertEqual(summary["pass"], n_files - 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

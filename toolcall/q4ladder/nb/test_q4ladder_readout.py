"""Unit and integration tests for q4ladder_readout.py (item 9d5). CPU only, stdlib unittest.

Run:  cd ~/voxel-stage/q4ladder/readout-draft && CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_q4ladder_readout

Fixtures are written under a temp dir inside this readout-draft directory (never under the live 9d5 tree,
never under benchmark-rig/results). The one real-data test reads the counted 9d2z artifacts read-only and
asserts that their mtimes and sizes do not change.
"""
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import q4ladder_readout as Q  # noqa: E402

TPL = Q.TEMPLATE_SERVED_SHA
ST_IDS = [f"id_{i:03d}" for i in range(899)]
S5_IDS = [f"multi_turn_base_{i}" for i in range(100)]
BASE_ST_CORRECT = set(ST_IDS[:783])
BASE_S5_CORRECT = set(S5_IDS[:65])
BASE_SCORES = dict(Q.BASE_BOARD)


def M(correct_set, ids=None):
    """id set -> id->bool map over the 899 st ids (production code takes maps, not sets)."""
    ids = ST_IDS if ids is None else ids
    return {i: (i in correct_set) for i in ids}
BASE_SPEED = [
    {"config": "f16_kv", "depth": 0, "decode_tps": 195.85},
    {"config": "f16_kv", "depth": 65536, "decode_tps": 182.01},
    {"config": "served_q4_mtp2_f16", "depth": 0, "decode_tps": 268.17, "acceptance": 0.607, "draft_n": 229},
    {"config": "served_q4_mtp2_f16", "depth": 65536, "decode_tps": 287.07, "acceptance": 0.8511, "draft_n": 188},
    {"config": "cmp_q6k_f16", "depth": 0, "decode_tps": 64.26},
    {"config": "cmp_q6k_f16", "depth": 65536, "decode_tps": 55.34},
    {"config": "served_q6_mtp2_f16", "depth": 65536, "decode_tps": 134.31},
]


def _jl(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def _wl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def write_arm(results, slug, kind, ids, correct, capped=(), checker=(), budget=(), force=(), transport=(),
              template=TPL, tp_mismatch=0, special=(20, 20, 0), tokpar_bad=0, progress=None, skip_summary=False,
              skip_special=False):
    suffix = "st-on" if kind == "st" else "s5-on"
    d = os.path.join(results, "toolcall-v1", f"{slug}-{suffix}")
    rows = []
    for i in ids:
        if kind == "st":
            oc = "correct" if i in correct else ("capped" if i in capped else ("checker_error" if i in checker else "wrong_call"))
            rows.append({"id": i, "outcome": oc, "bucket": "capped" if oc == "capped" else "ok"})
        else:
            rows.append({"id": i, "outcome": "correct" if i in correct else "wrong", "budget_abort": i in budget,
                         "force_quit": i in force})
    _wl(os.path.join(d, "items.jsonl" if kind == "st" else "multi_turn.jsonl"), rows)
    expected = Q.ST_N if kind == "st" else Q.S5_N
    if not skip_summary:
        _w(os.path.join(d, "summary.json"), {
            "tokenize_parity": {"prompts": 1998, "mismatches_vs_hf": tp_mismatch},
            "embedded_template_sha256": template,
            "progress": progress or {"done": len(ids), "expected": expected, "aborted_this_session": 0},
            "transport_errors_this_session": [{"id": t} for t in transport],
        })
    if not skip_special:
        _w(os.path.join(d, "special-parity.json"), {"n_items": special[0], "byte_equal": special[1], "mismatches": special[2]})
    _w(os.path.join(d, "tokenize_parity.json"), [{"id": f"x{i}", "identical": i >= tokpar_bad} for i in range(1998)])
    return d


def write_rung_side(results, agent_root, slug, board=None, speed=None, fit=True, agent=True):
    board = BASE_SCORES if board is None else board
    _w(os.path.join(results, slug, "quality.json"), {t: {"score": v} for t, v in board.items()})
    _w(os.path.join(results, slug, "speed.json"), {"complete": True, "records": BASE_SPEED if speed is None else speed})
    if fit:
        _w(os.path.join(results, slug, "fit", "fit-f16.json"), {"complete": True, "ceiling_ctx": 65536})
        _w(os.path.join(results, slug, "fit", "fit-q8_0.json"), {"complete": True, "ceiling_ctx": 131072})
    if agent:
        _w(os.path.join(agent_root, f"q4ladder-{slug}", f"{slug}-f16", "summary.json"), {"passed": 30})


def write_base(results, agent_root):
    write_arm(results, Q.BASE_SLUG, "st", ST_IDS, BASE_ST_CORRECT)
    write_arm(results, Q.BASE_SLUG, "s5", S5_IDS, BASE_S5_CORRECT)
    write_rung_side(results, agent_root, Q.BASE_SLUG, fit=True, agent=False)


def write_rung(results, agent_root, key, st_correct, s5_correct, st_kw=None, s5_kw=None, board=None, speed=None, fit=True,
               agent=True):
    slug = Q.RUNG_SLUG[key]
    write_arm(results, slug, "st", ST_IDS, st_correct, **(st_kw or {}))
    write_arm(results, slug, "s5", S5_IDS, s5_correct, **(s5_kw or {}))
    write_rung_side(results, agent_root, slug, board=board, speed=speed, fit=fit, agent=agent)


def full_fixture(tmp, rung_overrides=None):
    """All four rungs present. rung_overrides: key -> dict(st=set, s5=set, st_kw=, s5_kw=, board=, speed=)."""
    results = os.path.join(tmp, "results")
    agent = os.path.join(tmp, "agent")
    write_base(results, agent)
    rung_overrides = rung_overrides or {}
    for k in Q.RUNG_KEYS:
        o = rung_overrides.get(k, {})
        write_rung(results, agent, k, o.get("st", BASE_ST_CORRECT), o.get("s5", BASE_S5_CORRECT),
                   st_kw=o.get("st_kw"), s5_kw=o.get("s5_kw"), board=o.get("board"), speed=o.get("speed"),
                   fit=o.get("fit", True), agent=o.get("agent", True))
    return results, agent


class TempDirTest(unittest.TestCase):
    def setUp(self):
        os.makedirs(os.path.join(HERE, ".test-tmp"), exist_ok=True)
        self.tmp = tempfile.mkdtemp(dir=os.path.join(HERE, ".test-tmp"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# ============================================================================ statistics

class TestMcNemar(unittest.TestCase):
    def test_zero_discordant_is_p_one(self):
        self.assertEqual(Q.mcnemar_p(0, 0), 1.0)

    def test_known_values(self):
        self.assertAlmostEqual(Q.mcnemar_p(0, 6), 0.03125)          # 2 * (1/64)
        self.assertAlmostEqual(Q.mcnemar_p(2, 8), 0.109375)         # 2 * (1+10+45) / 1024
        self.assertAlmostEqual(Q.mcnemar_p(5, 5), 1.0)
        self.assertAlmostEqual(Q.mcnemar_p(0, 1), 1.0)

    def test_symmetric_and_capped_at_one(self):
        self.assertEqual(Q.mcnemar_p(3, 9), Q.mcnemar_p(9, 3))
        for n10 in range(0, 12):
            for n01 in range(0, 12):
                self.assertLessEqual(Q.mcnemar_p(n10, n01), 1.0)

    def test_paired_stats_counts(self):
        rung = {i: (i < 10) for i in range(20)}        # rung correct 0..9
        base = {i: (5 <= i < 15) for i in range(20)}   # base correct 5..14
        s = Q.paired_stats(rung, base)
        self.assertEqual((s["rung_only"], s["base_only"]), (5, 5))   # rung-only 0..4, base-only 10..14
        self.assertEqual(s["n"], 20)


class TestPairedCI(unittest.TestCase):
    """The rig convention is the 9d1 inkling readout (mcnemar.json diff_ci95_wald). Check against its published numbers."""

    def _maps(self, rung_only, base_only, n=899):
        base = {f"i{i}": False for i in range(n)}
        rung = {f"i{i}": False for i in range(n)}
        for i in range(rung_only):
            rung[f"i{i}"] = True
        for i in range(rung_only, rung_only + base_only):
            base[f"i{i}"] = True
        return rung, base

    def test_matches_9d1_iq3xxs_pair(self):
        # 9d1: ref_only_correct_b=30, file_only_correct_c=26, n=899, diff -0.0044, CI95 [-0.0208, 0.0119]
        rung, base = self._maps(rung_only=26, base_only=30)
        s = Q.paired_stats(rung, base)
        self.assertAlmostEqual(s["diff_pp"], -0.4449, places=3)
        self.assertAlmostEqual(s["ci_lo_pp"] / 100, -0.0208, places=4)
        self.assertAlmostEqual(s["ci_hi_pp"] / 100, 0.0119, places=4)

    def test_matches_9d1_iq2xxs_pair(self):
        # 9d1: ref_only_correct_b=39, file_only_correct_c=32, diff -0.0078, CI95 [-0.0262, 0.0106]
        rung, base = self._maps(rung_only=32, base_only=39)
        s = Q.paired_stats(rung, base)
        self.assertAlmostEqual(s["ci_lo_pp"] / 100, -0.0262, places=4)
        self.assertAlmostEqual(s["ci_hi_pp"] / 100, 0.0106, places=4)

    def test_zero_discordant_ci_is_zero(self):
        rung, base = self._maps(0, 0, n=100)
        s = Q.paired_stats(rung, base)
        self.assertEqual((s["ci_lo_pp"], s["ci_hi_pp"], s["diff_pp"]), (0.0, 0.0, 0.0))

    def test_uses_rig_z95(self):
        self.assertAlmostEqual(Q.Z95, 1.959963984540054)


class TestHolm(unittest.TestCase):
    def test_step_down_ordering(self):
        p = {"r1": 0.01, "r2": 0.04, "r3": 0.03, "r4": 0.2}
        adj = Q.holm(p)
        # sorted: r1 .01 -> 4*.01=.04 ; r3 .03 -> 3*.03=.09 ; r2 .04 -> 2*.04=.08 -> running max .09 ; r4 .2 -> .2
        self.assertAlmostEqual(adj["r1"], 0.04)
        self.assertAlmostEqual(adj["r3"], 0.09)
        self.assertAlmostEqual(adj["r2"], 0.09)   # cumulative max, not 0.08
        self.assertAlmostEqual(adj["r4"], 0.2)

    def test_capped_at_one(self):
        adj = Q.holm({"r1": 0.5, "r2": 0.6, "r3": 0.7, "r4": 0.9})
        self.assertTrue(all(v <= 1.0 for v in adj.values()))

    def test_incomplete_family_is_none(self):
        self.assertIsNone(Q.holm({"r1": 0.01, "r2": 0.2}))

    def test_adjusted_never_below_raw(self):
        rnd = random.Random(9)
        for _ in range(500):
            p = {k: rnd.random() for k in Q.RUNG_KEYS}
            adj = Q.holm(p)
            for k in Q.RUNG_KEYS:
                self.assertGreaterEqual(adj[k] + 1e-9, p[k])


# ============================================================================ verdict branches

class TestStVerdict(unittest.TestCase):
    F = Fraction

    def test_holds_above_margin(self):
        self.assertEqual(Q.st_verdict(self.F(2), 0.5, None), (Q.HOLDS, ""))

    def test_holds_within_margin_significant_note(self):
        v, note = Q.st_verdict(self.F(-4), 0.001, 0.004)
        self.assertEqual((v, note), (Q.HOLDS, "significant, within margin"))

    def test_holds_within_margin_not_significant(self):
        self.assertEqual(Q.st_verdict(self.F(-4), 0.4, 1.0), (Q.HOLDS, ""))

    def test_tie_at_margin_significant_falls(self):
        self.assertEqual(Q.st_verdict(self.F(-5), 0.001, 0.004)[0], Q.FALLS)

    def test_tie_at_margin_not_significant_holds(self):
        self.assertEqual(Q.st_verdict(self.F(-5), 0.4, 1.0)[0], Q.HOLDS)

    def test_below_margin_significant_falls(self):
        self.assertEqual(Q.st_verdict(self.F(-6), 0.001, 0.004)[0], Q.FALLS)

    def test_below_margin_not_significant_inconclusive(self):
        self.assertEqual(Q.st_verdict(self.F(-6), 0.2, 0.9)[0], Q.INC)

    def test_below_margin_raw_not_significant_is_final_inconclusive(self):
        self.assertEqual(Q.st_verdict(self.F(-6), 0.3, None)[0], Q.INC)

    def test_below_margin_pending_when_family_incomplete(self):
        self.assertEqual(Q.st_verdict(self.F(-6), 0.01, None)[0], Q.PEND)

    def test_within_margin_pending_still_holds(self):
        self.assertEqual(Q.st_verdict(self.F(-2), 0.01, None), (Q.HOLDS, ""))


class TestS5Verdict(unittest.TestCase):
    F = Fraction

    def test_holds_on_ci_floor(self):
        self.assertEqual(Q.s5_verdict(self.F(-3), -8.0, 0.2, None)[0], Q.HOLDS)

    def test_falls_when_worse_significant_and_point_le_minus10(self):
        self.assertEqual(Q.s5_verdict(self.F(-11), -20.0, 0.001, 0.004)[0], Q.FALLS)

    def test_falls_tie_at_minus10(self):
        self.assertEqual(Q.s5_verdict(self.F(-10), -18.0, 0.001, 0.004)[0], Q.FALLS)

    def test_point_above_minus10_inconclusive(self):
        self.assertEqual(Q.s5_verdict(self.F(-8), -15.0, 0.001, 0.004)[0], Q.INC)

    def test_not_significant_inconclusive(self):
        self.assertEqual(Q.s5_verdict(self.F(-11), -20.0, 0.5, 1.0)[0], Q.INC)

    def test_pending_when_family_incomplete(self):
        self.assertEqual(Q.s5_verdict(self.F(-11), -20.0, 0.001, None)[0], Q.PEND)

    def test_holds_and_falls_cannot_both_apply(self):
        # CI lower bound is strictly below the point estimate when variance > 0
        rung = {i: (i < 0) for i in range(100)}
        base = {i: (i < 15) for i in range(100)}
        s = Q.paired_stats(rung, base)
        self.assertLess(s["ci_lo_pp"], float(s["diff_frac"]))


class TestBoardVerdict(unittest.TestCase):
    def test_holds_above_minus3(self):
        self.assertEqual(Q.board_verdict(90.95 - 2.9, 1), Q.HOLDS)

    def test_holds_at_exactly_minus3(self):
        self.assertEqual(Q.board_verdict(90.95 - 3.0, 4), Q.HOLDS)

    def test_inconclusive_between(self):
        self.assertEqual(Q.board_verdict(90.95 - 3.01, 5), Q.INC)
        self.assertEqual(Q.board_verdict(90.95 - 4.0, 5), Q.INC)

    def test_falls_when_le_minus5_and_two_lower(self):
        self.assertEqual(Q.board_verdict(90.95 - 5.0, 2), Q.FALLS)

    def test_inconclusive_when_le_minus5_but_one_lower(self):
        self.assertEqual(Q.board_verdict(90.95 - 6.0, 1), Q.INC)

    def test_inconclusive_when_le_minus5_none_lower(self):
        self.assertEqual(Q.board_verdict(90.95 - 6.0, 0), Q.INC)


class TestRungVerdict(unittest.TestCase):
    def rv(self, st, s5, b, gates=(), inc=()):
        return Q.rung_verdict(st, s5, b, list(gates), list(inc))

    def test_falls_from_st(self):
        self.assertEqual(self.rv(Q.FALLS, Q.HOLDS, Q.HOLDS), Q.FALLS)

    def test_falls_from_s5(self):
        self.assertEqual(self.rv(Q.HOLDS, Q.FALLS, Q.HOLDS), Q.FALLS)

    def test_falls_beats_board_inconclusive(self):
        self.assertEqual(self.rv(Q.FALLS, Q.HOLDS, Q.INC), Q.FALLS)

    def test_holds_only_when_all_three_hold(self):
        self.assertEqual(self.rv(Q.HOLDS, Q.HOLDS, Q.HOLDS), Q.HOLDS)

    def test_inconclusive_when_board_inconclusive(self):
        self.assertEqual(self.rv(Q.HOLDS, Q.HOLDS, Q.INC), Q.INC)

    def test_pending_passes_through(self):
        self.assertEqual(self.rv(Q.PEND, Q.HOLDS, Q.HOLDS), Q.PEND)

    def test_gate_trip_overrides_falls(self):
        self.assertEqual(self.rv(Q.FALLS, Q.HOLDS, Q.HOLDS, gates=["st: first-50 gate"]), Q.INC)

    def test_incomplete_leg_overrides_holds(self):
        self.assertEqual(self.rv(Q.HOLDS, Q.HOLDS, Q.HOLDS, inc=["speed: not complete"]), Q.INC)


# ============================================================================ ids, capped flips, gates

class TestIdChecks(unittest.TestCase):
    def test_duplicate_ids_refused(self):
        with self.assertRaises(Q.Refused):
            Q.check_ids(["a", "a", "b"], {"a", "b"}, 3)

    def test_extra_id_refused(self):
        with self.assertRaises(Q.Refused):
            Q.check_ids(["a", "z"], {"a", "b"}, 2)

    def test_complete_leg_with_different_set_refused(self):
        with self.assertRaises(Q.Refused):
            Q.check_ids(["a", "b"], {"a", "b", "c"}, 2)

    def test_partial_subset_allowed(self):
        Q.check_ids(["a"], {"a", "b"}, 2)

    def test_equal_set_allowed(self):
        Q.check_ids(["b", "a"], {"a", "b"}, 2)


class TestCappedFlip(unittest.TestCase):
    """PREREG s7: capped rows above 2 percent make the leg a floor; INCONCLUSIVE only if flipping them could change the verdict."""

    def _rung_maps(self, r1_correct, r1_capped):
        rungs = {k: M(BASE_ST_CORRECT) for k in Q.RUNG_KEYS}
        rungs["r1"] = M(r1_correct)
        return rungs, {"r1": set(r1_capped)}

    def test_flip_changes_verdict_gives_inconclusive(self):
        # base-correct ids 0..782; rung wrong on 50 of them (n01=50 -> -5.56 pp, significant -> FALLS as recorded).
        # 20 capped rows on base-wrong ids (>2 percent of 899). Scoring them as correct gives -3.34 pp -> HOLDS.
        capped = ST_IDS[783:803]
        r1 = set(BASE_ST_CORRECT) - set(ST_IDS[0:50])
        rungs, capped_map = self._rung_maps(r1, capped)
        final, floor, moved = Q.st_family_with_floor(M(BASE_ST_CORRECT), set(), rungs, capped_map)
        self.assertTrue(floor["r1"])
        self.assertIn("r1", moved)
        self.assertEqual(final["r1"]["verdict"], Q.INC)

    def test_flip_no_change_keeps_verdict(self):
        # 50 base-only losses, 20 capped on base-wrong ids: flipping keeps it below -5 and significant
        r1 = set(BASE_ST_CORRECT) - set(ST_IDS[0:180])        # n01=180 -> -20 pp: FALLS either way
        capped = ST_IDS[783:803]
        rungs, capped_map = self._rung_maps(r1, capped)
        final, floor, moved = Q.st_family_with_floor(M(BASE_ST_CORRECT), set(), rungs, capped_map)
        self.assertTrue(floor["r1"])
        self.assertNotIn("r1", moved)
        self.assertEqual(final["r1"]["verdict"], Q.FALLS)

    def test_below_two_percent_is_not_a_floor(self):
        capped = ST_IDS[783:793]                              # 10 rows = 1.1 percent
        r1 = set(BASE_ST_CORRECT) - set(ST_IDS[0:50])
        rungs, capped_map = self._rung_maps(r1, capped)
        final, floor, moved = Q.st_family_with_floor(M(BASE_ST_CORRECT), set(), rungs, capped_map)
        self.assertFalse(floor["r1"])
        self.assertEqual(final["r1"]["verdict"], Q.FALLS)

    def test_exactly_two_percent_is_not_above(self):
        # 2 percent of 899 = 17.98: 18 rows is above, 17 is not
        self.assertGreater(18 / 899, float(Q.CAPPED_FLOOR))
        self.assertLessEqual(17 / 899, float(Q.CAPPED_FLOOR))

    def test_base_floor_also_triggers_sensitivity(self):
        base_cap = set(ST_IDS[783:803])                      # baseline with 20 capped (not in the counted run)
        base = M(BASE_ST_CORRECT)
        rungs = {k: M(BASE_ST_CORRECT) for k in Q.RUNG_KEYS}
        final, floor, moved = Q.st_family_with_floor(base, base_cap, rungs, {})
        self.assertIsNotNone(final["r1"])


class TestGates(unittest.TestCase):
    def arm(self, **kw):
        base = {"kind": "st", "dir": "d", "expected": 899, "present": True, "rows": [], "torn": False,
                "summary": {"tokenize_parity": {"prompts": 1998, "mismatches_vs_hf": 0}, "embedded_template_sha256": TPL,
                            "progress": {"done": 899, "expected": 899}, "transport_errors_this_session": []},
                "special": {"n_items": 20, "byte_equal": 20, "mismatches": 0},
                "tokpar": [{"id": f"x{i}", "identical": True} for i in range(1998)], "harness_stop": []}
        base.update(kw)
        return base

    def test_clean_arm_has_no_trips(self):
        self.assertEqual(Q.arm_gates(self.arm(), TPL), [])

    def test_template_mismatch_trips(self):
        a = self.arm()
        a["summary"]["embedded_template_sha256"] = "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f"
        self.assertTrue(any("chat template" in g for g in Q.arm_gates(a, TPL)))

    def test_tokenize_summary_mismatch_trips(self):
        a = self.arm()
        a["summary"]["tokenize_parity"]["mismatches_vs_hf"] = 1
        self.assertTrue(any("tokenize parity" in g for g in Q.arm_gates(a, TPL)))

    def test_tokenize_entries_not_identical_trips(self):
        a = self.arm(tokpar=[{"id": f"x{i}", "identical": i != 7} for i in range(1998)])
        self.assertTrue(any("not identical" in g for g in Q.arm_gates(a, TPL)))

    def test_special_parity_trips(self):
        a = self.arm(special={"n_items": 20, "byte_equal": 19, "mismatches": 1})
        self.assertTrue(any("special parity" in g for g in Q.arm_gates(a, TPL)))

    def test_harness_stop_file_trips(self):
        a = self.arm(harness_stop=["/x/HARNESS-STOP-tc_st.txt"])
        self.assertTrue(any("HARNESS-STOP" in g for g in Q.arm_gates(a, TPL)))

    def test_first_50_six_checker_errors_trips(self):
        rows = [{"id": f"i{i}", "outcome": "checker_error" if i < 6 else "correct"} for i in range(899)]
        self.assertTrue(any("first-50" in g for g in Q.arm_gates(self.arm(rows=rows), TPL)))

    def test_first_50_five_checker_errors_passes(self):
        rows = [{"id": f"i{i}", "outcome": "checker_error" if i < 5 else "correct"} for i in range(899)]
        self.assertFalse(any("first-50" in g for g in Q.arm_gates(self.arm(rows=rows), TPL)))

    def test_checker_errors_after_50_do_not_count(self):
        rows = [{"id": f"i{i}", "outcome": "checker_error" if i >= 50 else "correct"} for i in range(899)]
        self.assertFalse(any("first-50" in g for g in Q.arm_gates(self.arm(rows=rows), TPL)))

    def test_transport_error_in_first_50_counts(self):
        rows = [{"id": f"i{i}", "outcome": "correct"} for i in range(899)]
        s = self.arm()["summary"]
        s["transport_errors_this_session"] = [{"id": f"i{i}"} for i in range(6)]
        self.assertTrue(any("first-50" in g for g in Q.arm_gates(self.arm(rows=rows, summary=s), TPL)))

    def test_s5_budget_abort_trips(self):
        a = self.arm(kind="s5", expected=100, rows=[{"id": "m0", "outcome": "correct", "budget_abort": True, "force_quit": False}])
        self.assertTrue(any("budget aborts" in g for g in Q.arm_gates(a, TPL)))

    def test_s5_force_quit_trips(self):
        a = self.arm(kind="s5", expected=100, rows=[{"id": "m0", "outcome": "correct", "budget_abort": False, "force_quit": True}])
        self.assertTrue(any("force quits" in g for g in Q.arm_gates(a, TPL)))


# ============================================================================ integration (files on disk)

class TestBaselineSelfCheckFixture(TempDirTest):
    def test_fixture_baseline_against_itself_all_holds(self):
        results, agent = full_fixture(self.tmp)
        out = os.path.join(self.tmp, "out")
        logs = []
        rc = Q.run(results, agent, allow_partial=False, self_check=True, out=out, log=logs.append)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(out, "readout.json")))
        for k in Q.RUNG_KEYS:
            r = j["rungs"][k]
            self.assertEqual(r["verdict"], Q.HOLDS, k)
            self.assertEqual(r["st"]["rung_only"], 0)
            self.assertEqual(r["st"]["base_only"], 0)
            self.assertEqual(r["s5"]["rung_only"], 0)
            self.assertEqual(r["s5"]["base_only"], 0)
        self.assertEqual(j["status"], "COMPLETE")


class TestRungFixtures(TempDirTest):
    def test_all_holds_on_identical_rungs(self):
        results, agent = full_fixture(self.tmp)
        rc = Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual([j["rungs"][k]["verdict"] for k in Q.RUNG_KEYS], [Q.HOLDS] * 4)

    def test_falls_behind_on_st_and_s5(self):
        st_bad = set(BASE_ST_CORRECT) - set(ST_IDS[0:50])          # -5.56 pp, p tiny -> st FALLS
        s5_bad = set(BASE_S5_CORRECT) - set(S5_IDS[0:15])          # -15 pp, p tiny, CI upper < -10 -> S5 FALLS
        results, agent = full_fixture(self.tmp, {"r2": {"st": st_bad, "s5": s5_bad}})
        rc = Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual(j["rungs"]["r2"]["st_verdict"], Q.FALLS)
        self.assertEqual(j["rungs"]["r2"]["s5_verdict"], Q.FALLS)
        self.assertEqual(j["rungs"]["r2"]["verdict"], Q.FALLS)
        self.assertEqual(j["rungs"]["r1"]["verdict"], Q.HOLDS)

    def test_board_falls_alone_is_inconclusive(self):
        board = {t: v - 5.5 for t, v in BASE_SCORES.items()}        # delta -5.5, five tasks lower -> FALLS on board
        results, agent = full_fixture(self.tmp, {"r3": {"board": board}})
        Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual(j["rungs"]["r3"]["board"]["verdict"], Q.FALLS)
        # PREREG s6 rung rule: FALLS BEHIND only from st or S5. A board FALLS alone leaves the rung INCONCLUSIVE.
        self.assertEqual(j["rungs"]["r3"]["verdict"], Q.INC)

    def test_s5_budget_abort_forces_inconclusive_rung(self):
        s5_bad = set(BASE_S5_CORRECT)
        results, agent = full_fixture(self.tmp, {"r4": {"s5": s5_bad, "s5_kw": {"budget": ["multi_turn_base_3"]}}})
        Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual(j["rungs"]["r4"]["s5_verdict"], Q.INC)
        self.assertEqual(j["rungs"]["r4"]["verdict"], Q.INC)
        self.assertTrue(any("budget" in g for g in j["rungs"]["r4"]["gates"]))

    def test_template_mismatch_is_not_run(self):
        results, agent = full_fixture(self.tmp)
        write_arm(results, Q.RUNG_SLUG["r1"], "st", ST_IDS, BASE_ST_CORRECT,
                  template="fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f")
        Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual(j["rungs"]["r1"]["verdict"], Q.INC)
        self.assertTrue(any("chat template" in g for g in j["rungs"]["r1"]["gates"]))

    def test_id_mismatch_refused_exit_4(self):
        bad_ids = ST_IDS[:-1] + ["id_XXX"]
        results, agent = full_fixture(self.tmp)
        write_arm(results, Q.RUNG_SLUG["r2"], "st", bad_ids, set(bad_ids[:700]))
        rc = Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 4)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertIn("not in the 9d2z baseline", j["rungs"]["r2"]["refused"])
        self.assertEqual(j["rungs"]["r2"]["verdict"], Q.INC)

    def test_duplicate_ids_refused_exit_4(self):
        dup = ST_IDS[:-1] + [ST_IDS[0]]
        results, agent = full_fixture(self.tmp)
        write_arm(results, Q.RUNG_SLUG["r3"], "st", dup, set(dup[:700]))
        rc = Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 4)

    def test_capped_flip_end_to_end(self):
        capped = ST_IDS[783:803]
        r1 = set(BASE_ST_CORRECT) - set(ST_IDS[0:50])
        results, agent = full_fixture(self.tmp, {"r1": {"st": r1, "st_kw": {"capped": tuple(capped)}}})
        Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual(j["rungs"]["r1"]["st_verdict"], Q.INC)
        self.assertTrue(j["rungs"]["r1"]["st_floor"])
        self.assertEqual(j["rungs"]["r1"]["verdict"], Q.INC)


class TestPartialAndFullModes(TempDirTest):
    def test_partial_one_rung_withholds_holm_dependent_verdicts(self):
        # only r1 exists, with a significant st loss that needs Holm -> PENDING, not a verdict
        results = os.path.join(self.tmp, "results")
        agent = os.path.join(self.tmp, "agent")
        write_base(results, agent)
        st_bad = set(BASE_ST_CORRECT) - set(ST_IDS[0:50])
        write_rung(results, agent, "r1", st_bad, BASE_S5_CORRECT)
        rc = Q.run(results, agent, True, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertIn("PARTIAL", j["status"])
        self.assertEqual(j["rungs"]["r1"]["st_verdict"], Q.PEND)
        self.assertEqual(j["rungs"]["r1"]["verdict"], Q.PEND)

    def test_partial_holds_st_is_final_without_holm(self):
        results = os.path.join(self.tmp, "results")
        agent = os.path.join(self.tmp, "agent")
        write_base(results, agent)
        write_rung(results, agent, "r1", BASE_ST_CORRECT, BASE_S5_CORRECT)
        rc = Q.run(results, agent, True, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertEqual(j["rungs"]["r1"]["verdict"], Q.HOLDS)

    def test_full_mode_with_missing_rungs_is_exit_3_and_inconclusive(self):
        results = os.path.join(self.tmp, "results")
        agent = os.path.join(self.tmp, "agent")
        write_base(results, agent)
        write_rung(results, agent, "r1", BASE_ST_CORRECT, BASE_S5_CORRECT)
        rc = Q.run(results, agent, False, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 3)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertIn("INCOMPLETE", j["status"])
        self.assertEqual(j["rungs"]["r2"]["verdict"], Q.INC)
        self.assertIn("rung not started", j["rungs"]["r2"]["incomplete"])
        self.assertIn("resume", j["rungs"]["r2"]["resume"])

    def test_torn_live_line_is_incomplete_not_a_crash(self):
        results = os.path.join(self.tmp, "results")
        agent = os.path.join(self.tmp, "agent")
        write_base(results, agent)
        write_rung(results, agent, "r1", BASE_ST_CORRECT, BASE_S5_CORRECT)
        p = os.path.join(results, "toolcall-v1", f"{Q.RUNG_SLUG['r1']}-st-on", "items.jsonl")
        with open(p, "a", encoding="utf-8") as fh:
            fh.write('{"id": "id_9')                               # torn last line
        rc = Q.run(results, agent, True, False, os.path.join(self.tmp, "o"), log=lambda *a: None)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(self.tmp, "o", "readout.json")))
        self.assertTrue(any("torn" in x for x in j["rungs"]["r1"]["incomplete"]))
        self.assertEqual(j["rungs"]["r1"]["verdict"], Q.INC)

    def test_baseline_mismatch_exits_5(self):
        results = os.path.join(self.tmp, "results")
        agent = os.path.join(self.tmp, "agent")
        write_arm(results, Q.BASE_SLUG, "st", ST_IDS, set(ST_IDS[:782]))   # 782, not 783
        write_arm(results, Q.BASE_SLUG, "s5", S5_IDS, BASE_S5_CORRECT)
        write_rung_side(results, agent, Q.BASE_SLUG, agent=False)
        rc = Q.run(results, agent, False, True, None, log=lambda *a: None)
        self.assertEqual(rc, 5)


class TestOutputGuard(TempDirTest):
    def test_refuses_out_inside_results_tree(self):
        results = os.path.join(self.tmp, "results")
        with self.assertRaises(SystemExit):
            Q.guard_out(os.path.join(results, "x"), results)

    def test_refuses_frozen_nb_tree(self):
        with self.assertRaises(SystemExit):
            Q.guard_out(os.path.expanduser("~/voxel-stage/q4ladder/nb/anything"), os.path.join(self.tmp, "r"))

    def test_refuses_llama_swap(self):
        with self.assertRaises(SystemExit):
            Q.guard_out(os.path.expanduser("~/llama-swap/x"), os.path.join(self.tmp, "r"))

    def test_allows_readout_draft(self):
        Q.guard_out(os.path.expanduser("~/voxel-stage/q4ladder/readout"), os.path.join(self.tmp, "r"))


class TestNoStrayWrites(TempDirTest):
    def test_run_writes_only_to_out(self):
        results, agent = full_fixture(self.tmp)
        before = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(results) for f in fs)
        out = os.path.join(self.tmp, "o")
        Q.run(results, agent, False, False, out, log=lambda *a: None)
        after = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(results) for f in fs)
        self.assertEqual(before, after)
        self.assertEqual(sorted(os.listdir(out)), ["readout.json", "readout.md"])


# ============================================================================ real 9d2z baseline (read-only)

REAL_RESULTS = os.path.expanduser("~/benchmark-rig/results")
REAL_AGENT = os.path.expanduser("~/agenttest-v2/results")


@unittest.skipUnless(os.path.isdir(os.path.join(REAL_RESULTS, "toolcall-v1", f"{Q.BASE_SLUG}-st-on")),
                     "9d2z counted artifacts not present on this host")
class TestRealBaseline(TempDirTest):
    def _tree_sig(self):
        paths = []
        for sub in (os.path.join(REAL_RESULTS, "toolcall-v1", f"{Q.BASE_SLUG}-st-on"),
                    os.path.join(REAL_RESULTS, "toolcall-v1", f"{Q.BASE_SLUG}-s5-on"),
                    os.path.join(REAL_RESULTS, Q.BASE_SLUG)):
            for dp, _, fs in os.walk(sub):
                for f in fs:
                    st = os.stat(os.path.join(dp, f))
                    paths.append((os.path.join(dp, f), st.st_size, st.st_mtime_ns))
        return sorted(paths)

    def test_real_baseline_reproduces_prereg_numbers(self):
        inp = Q.Inputs()
        base = Q.load_slug(REAL_RESULTS, REAL_AGENT, Q.BASE_SLUG, inp)
        base["s5_ids"] = [r.get("id") for r in base["s5"]["rows"]]
        tpl = base["st"]["summary"]["embedded_template_sha256"]
        chk = Q.baseline_check(base, tpl)
        self.assertTrue(chk["gating_ok"], chk)
        ids, correct, capped, ok, _ = Q.arm_facts(base["st"])
        self.assertTrue(ok)
        self.assertEqual((len(ids), len(set(ids)), sum(correct.values()), len(capped)), (899, 899, 783, 0))
        _, s5c, _, s5ok, _ = Q.arm_facts(base["s5"])
        self.assertTrue(s5ok)
        self.assertEqual((len(s5c), sum(s5c.values())), (100, 65))
        self.assertEqual(round(sum(base["board"]["scores"].values()) / 5, 2), 90.95)
        self.assertEqual(Q.speed_tps(base["speed"]["records"], "f16_kv", 65536), 182.01)
        self.assertEqual(Q.speed_tps(base["speed"]["records"], "served_q4_mtp2_f16", 65536), 287.07)
        self.assertEqual(Q.speed_tps(base["speed"]["records"], "f16_kv", 0), 195.85)   # PREREG text says 186.94: flagged
        non_gating = set(chk["non_gating_mismatch"])
        self.assertIn("speed no-draft d0 tok/s (f16_kv depth 0)", non_gating)

    def test_real_baseline_self_check_is_all_holds_and_zero_discordant(self):
        before = self._tree_sig()
        out = os.path.join(self.tmp, "selfcheck")
        logs = []
        rc = Q.run(REAL_RESULTS, REAL_AGENT, False, True, out, log=logs.append)
        self.assertEqual(rc, 0)
        j = _jl((os.path.join(out, "readout.json")))
        for k in Q.RUNG_KEYS:
            r = j["rungs"][k]
            self.assertEqual(r["verdict"], Q.HOLDS, k)
            self.assertEqual((r["st"]["rung_only"], r["st"]["base_only"], r["st"]["p_raw"]), (0, 0, 1.0))
            self.assertEqual((r["s5"]["rung_only"], r["s5"]["base_only"]), (0, 0))
            self.assertEqual(r["s5"]["ci_lo_pp"], 0.0)
            self.assertEqual(r["board"]["verdict"], Q.HOLDS)
        self.assertEqual(j["status"], "COMPLETE")
        self.assertEqual(before, self._tree_sig(), "9d2z artifacts were modified by the readout")

    def test_real_baseline_inputs_hashed(self):
        out = os.path.join(self.tmp, "selfcheck")
        Q.run(REAL_RESULTS, REAL_AGENT, False, True, out, log=lambda *a: None)
        j = _jl((os.path.join(out, "readout.json")))
        self.assertTrue(any(p.endswith("items.jsonl") for p in j["inputs"]))
        for p, h in j["inputs"].items():
            self.assertEqual(len(h), 64)


class TestSpeedFlag(unittest.TestCase):
    """Speed is reported only; the flag is a no-draft d64k ratio >= 1.10 against the 9d2z f16 record."""

    def _base(self):
        return {"speed": {"records": BASE_SPEED}}

    def test_win_flag_at_or_above_1_10(self):
        rung = {"speed": {"records": [{"config": "f16_kv", "depth": 65536, "decode_tps": 182.01 * 1.10},
                                      {"config": "f16_kv", "depth": 0, "decode_tps": 200.0}]}}
        sb = Q.speed_block(rung, self._base())
        self.assertTrue(sb["speed_win_nodraft_d64k"])
        self.assertEqual(sb["ratio_d64k_nodraft"], 1.1)

    def test_no_flag_below_1_10(self):
        rung = {"speed": {"records": [{"config": "f16_kv", "depth": 65536, "decode_tps": 182.01 * 1.09}]}}
        self.assertFalse(Q.speed_block(rung, self._base())["speed_win_nodraft_d64k"])

    def test_missing_record_gives_none_not_zero(self):
        sb = Q.speed_block({"speed": {"records": []}}, self._base())
        self.assertIsNone(sb["ratio_d64k_nodraft"])
        self.assertFalse(sb["speed_win_nodraft_d64k"])


class TestCpuOnly(unittest.TestCase):
    def test_cuda_hidden_and_no_gpu_libs(self):
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")
        for mod in ("torch", "cupy", "pynvml"):
            self.assertNotIn(mod, sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Unit and committed-results verification tests for `scripts/audit_itt_strict.py` (A1)."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_itt_strict as itt  # noqa: E402
from analyze_rq2_confirmatory import analyze_confirmatory_rq2  # noqa: E402
from analyze_rq2_p2a import analyze_p2a_confirmatory  # noqa: E402
from benchmarks.score_p2b_adoption import verify_report  # noqa: E402
from export_p2b_public_records import assert_sanitized  # noqa: E402


def _make_row(
    cid: str,
    *,
    passed: bool,
    termination: str = "final",
    tokens: int = 1000,
    turns: int = 5,
    seconds: float = 42.0,
    diagnosis_state: str | None = None,
    stratum: str = "h1",
    artifact_slot: str = "art_0",
    gate2_passed: bool = True,
    usable_tool: bool = True,
) -> dict:
    return {
        "case": cid,
        "pass": passed,
        "termination": termination,
        "completion_tokens": tokens,
        "llm_turns": turns,
        "seconds": seconds,
        "diagnosis_state": diagnosis_state if diagnosis_state is not None else ("pass" if passed else "trap"),
        "stratum": stratum,
        "invoked_active_tool": True,
        "active_tool_rc0": True,
        "used_tool_output": True,
        "read_raw_after_tool": False,
        "used_tool_output_strict": True,
        "inspected_tool_source": False,
        "artifact_slot": artifact_slot,
        "gate2_passed": gate2_passed,
        "usable_tool": usable_tool,
    }


class TestStrictITTRowTransform(unittest.TestCase):
    def test_four_canonical_row_cases(self) -> None:
        # 1. answer_ok=True + wall_timeout -> in_budget_ok=False, diagnosis_state="budget_exhausted"
        r_wt_in = _make_row("c_wt", passed=True, termination="wall_timeout", tokens=1234)
        snap = copy.deepcopy(r_wt_in)
        r_wt, aff_wt = itt.apply_strict_itt_row(
            r_wt_in, family="R", profile="qwen4", arm="a5_passive_ksys", case_id="c_wt"
        )
        self.assertEqual(r_wt_in, snap, "Input row must never be mutated in place")
        self.assertTrue(r_wt["answer_ok"])
        self.assertFalse(r_wt["in_budget_ok"])
        self.assertFalse(r_wt["pass"])
        self.assertFalse(r_wt["transport_missing"])
        self.assertEqual(r_wt["termination"], "wall_timeout")
        self.assertEqual(r_wt["completion_tokens"], 1234)
        self.assertEqual(r_wt["diagnosis_state"], "budget_exhausted")
        self.assertEqual(r_wt["diagnosis_state_archived"], "pass")
        self.assertIsNotNone(aff_wt)
        self.assertEqual(aff_wt["termination"], "wall_timeout")

        # 2. answer_ok=True + max_steps -> in_budget_ok=False, diagnosis_state="budget_exhausted"
        r_ms_in = _make_row("c_ms", passed=True, termination="max_steps", tokens=2345)
        r_ms, aff_ms = itt.apply_strict_itt_row(
            r_ms_in, family="R", profile="qwen4", arm="a5_passive_ksys", case_id="c_ms"
        )
        self.assertTrue(r_ms["answer_ok"])
        self.assertFalse(r_ms["in_budget_ok"])
        self.assertFalse(r_ms["pass"])
        self.assertFalse(r_ms["transport_missing"])
        self.assertEqual(r_ms["termination"], "max_steps")
        self.assertEqual(r_ms["completion_tokens"], 2345)
        self.assertEqual(r_ms["diagnosis_state"], "budget_exhausted")
        self.assertEqual(r_ms["diagnosis_state_archived"], "pass")
        self.assertIsNotNone(aff_ms)

        # 3. answer_ok=True + final -> in_budget_ok=True, untouched pass & diagnosis_state
        r_fin_in = _make_row("c_fin", passed=True, termination="final", tokens=500)
        r_fin, aff_fin = itt.apply_strict_itt_row(
            r_fin_in, family="R", profile="qwen4", arm="a7_active", case_id="c_fin"
        )
        self.assertTrue(r_fin["answer_ok"])
        self.assertTrue(r_fin["in_budget_ok"])
        self.assertTrue(r_fin["pass"])
        self.assertFalse(r_fin["transport_missing"])
        self.assertEqual(r_fin["diagnosis_state"], "pass")
        self.assertIsNone(aff_fin)

        # 4. termination="transport_error" (even with malformed pass=True) -> transport_missing=True,
        #    keeps termination="transport_error", excluded in primary, coded 0.0 in ITT transport sensitivity.
        r_tr_in = _make_row("c_tr", passed=True, termination="transport_error", tokens=0)
        r_tr, aff_tr = itt.apply_strict_itt_row(
            r_tr_in, family="R", profile="qwen4", arm="a7_active", case_id="c_tr"
        )
        self.assertTrue(r_tr["transport_missing"])
        self.assertFalse(r_tr["in_budget_ok"])
        self.assertFalse(r_tr["pass"])
        self.assertEqual(r_tr["termination"], "transport_error")
        self.assertIsNotNone(aff_tr)

    def test_wall_timeout_and_transport_error_missingness_invariants(self) -> None:
        # Build synthetic 4-case P2a cell with all 4 termination cases on a5/a7/a7_tf
        cases = ["c1", "c2", "c3", "c4"]
        cells_r_raw = {
            "qwen4": {
                "a5_passive_ksys": {
                    "c1": _make_row("c1", passed=True, termination="wall_timeout", tokens=1000),
                    "c2": _make_row("c2", passed=True, termination="max_steps", tokens=1000),
                    "c3": _make_row("c3", passed=True, termination="final", tokens=1000),
                    "c4": _make_row("c4", passed=True, termination="final", tokens=1000),
                },
                "a7_active": {
                    "c1": _make_row("c1", passed=False, termination="final", tokens=800),
                    "c2": _make_row("c2", passed=False, termination="final", tokens=800),
                    "c3": _make_row("c3", passed=False, termination="final", tokens=800),
                    "c4": _make_row("c4", passed=True, termination="transport_error", tokens=0),
                },
                "a7_tf": {
                    "c1": _make_row("c1", passed=True, termination="final", tokens=900),
                    "c2": _make_row("c2", passed=True, termination="final", tokens=900),
                    "c3": _make_row("c3", passed=True, termination="final", tokens=900),
                    "c4": _make_row("c4", passed=True, termination="final", tokens=900),
                },
            }
        }
        cells_strict: dict = {"qwen4": {}}
        for arm, cmap in cells_r_raw["qwen4"].items():
            cells_strict["qwen4"][arm] = {
                cid: itt.apply_strict_itt_row(r, family="R", profile="qwen4", arm=arm, case_id=cid)[0]
                for cid, r in cmap.items()
            }

        rep = analyze_p2a_confirmatory(
            cells_strict, cells_oos=None, expected_n_per_model=4
        )
        # Primary excludes transport_error pair c4 on H5 (a7_tf - a7_active): 1 dropped, 3 kept -> theta = +1.0
        self.assertEqual(rep["primary"]["H5_a7tf_gt_a7"]["dropped_pairs_by_model"]["qwen4"], 1)
        self.assertEqual(rep["primary"]["H5_a7tf_gt_a7"]["n_instances_by_family"]["R"], 3)
        self.assertAlmostEqual(rep["primary"]["H5_a7tf_gt_a7"]["theta"], 1.0, places=6)

        # ITT transport-missing-as-fail retains c4 with a7_active=0.0, a7_tf=1.0 -> 0 dropped, 4 kept -> theta = +1.0
        sens_itt = rep["sensitivities"]["itt_transport_missing_as_fail"]
        self.assertEqual(sens_itt["H5_a7tf_gt_a7"]["dropped_pairs_by_model"]["qwen4"], 0)
        self.assertEqual(sens_itt["H5_a7tf_gt_a7"]["n_instances_by_family"]["R"], 4)
        self.assertAlmostEqual(sens_itt["H5_a7tf_gt_a7"]["theta"], 1.0, places=6)

        # Primary H5b (a7_tf - a5): c1 (wall_timeout->0), c2 (max_steps->0), c3 (1), c4 (1) -> diffs = [1, 1, 0, 0] -> mean = 0.5
        self.assertEqual(rep["primary"]["H5b_a7tf_ni_a5"]["dropped_pairs_by_model"]["qwen4"], 0)
        self.assertAlmostEqual(rep["primary"]["H5b_a7tf_ni_a5"]["theta"], 0.5, places=6)

        # wall_timeout_as_missing drops c1 on H5b -> remaining c2 (diff=1), c3 (diff=0), c4 (diff=0) -> mean = 1/3
        sens_wt = rep["sensitivities"]["wall_timeout_as_missing"]
        self.assertEqual(sens_wt["H5b_a7tf_ni_a5"]["dropped_pairs_by_model"]["qwen4"], 1)
        self.assertAlmostEqual(sens_wt["H5b_a7tf_ni_a5"]["theta"], 1.0 / 3.0, places=5)

        # Stage-6 analyzer also respects transport_error exclusion vs ITT fail and wall_timeout_as_missing
        s6_cells = {
            ("R", "qwen4"): {
                "a4_passive": {cid: copy.deepcopy(cells_strict["qwen4"]["a7_active"][cid]) for cid in cases},
                "a5_passive_ksys": copy.deepcopy(cells_strict["qwen4"]["a5_passive_ksys"]),
                "a6_passive_kstdout": copy.deepcopy(cells_strict["qwen4"]["a5_passive_ksys"]),
                "a7_active": copy.deepcopy(cells_strict["qwen4"]["a7_tf"]),
            }
        }
        # Make a4_passive all final with 0 passes except c4 transport_error
        for cid in ("c1", "c2", "c3"):
            s6_cells[("R", "qwen4")]["a4_passive"][cid]["termination"] = "final"
            s6_cells[("R", "qwen4")]["a4_passive"][cid]["pass"] = False
            s6_cells[("R", "qwen4")]["a4_passive"][cid]["completion_tokens"] = 500
        s6_rep = analyze_confirmatory_rq2(s6_cells, expected_n_per_cell=4)
        self.assertEqual(s6_rep["missingness"]["excluded_pairs_by_cell_primary"]["R:qwen4"], 1)
        self.assertEqual(
            s6_rep["sensitivity"]["wall_timeout_as_missing"]["excluded_pairs_by_cell"]["R:qwen4"], 2
        )


class TestP3DualConventionWrapper(unittest.TestCase):
    def test_p3_dual_convention_retains_broken_tools_orthogonally(self) -> None:
        # 1 family (R), 1 model (qwen4), 6 arms, 6 cases (2 per artifact_slot art_0..art_2)
        # art_2 is a broken/0-byte tool (gate2_passed=False, usable_tool=False) retained in ITT!
        # One a5_H row has answer_ok=True + max_steps (affected by strict-ITT).
        arms = ("a5_H", "a7_H", "tool_SelfCompile", "text_SelfRefine", "text_F", "tool_F")
        cases = [
            ("c0", "art_0", True, True),
            ("c1", "art_0", True, True),
            ("c2", "art_1", True, True),
            ("c3", "art_1", True, True),
            ("c4", "art_2", False, False),
            ("c5", "art_2", False, False),
        ]
        arm_map: dict[str, dict[str, dict]] = {}
        for arm in arms:
            arm_map[arm] = {}
            for cid, slot, g2, usable in cases:
                if arm == "tool_SelfCompile" and slot == "art_2":
                    # Broken/empty tool: passes 0/2, retained under Q3-9 ITT
                    arm_map[arm][cid] = _make_row(
                        cid,
                        passed=False,
                        termination="final",
                        artifact_slot=slot,
                        gate2_passed=False,
                        usable_tool=False,
                    )
                elif arm == "a5_H" and cid == "c0":
                    arm_map[arm][cid] = _make_row(
                        cid,
                        passed=True,
                        termination="max_steps",
                        artifact_slot=slot,
                        gate2_passed=g2,
                        usable_tool=usable,
                    )
                else:
                    arm_map[arm][cid] = _make_row(
                        cid,
                        passed=(arm in {"a7_H", "tool_F", "tool_SelfCompile"}),
                        termination="final",
                        artifact_slot=slot,
                        gate2_passed=g2,
                        usable_tool=usable,
                    )

        cells = {"R": {"qwen4": arm_map}}
        rep = itt.audit_p3_cells(cells)
        self.assertTrue(verify_report(rep))
        assert_sanitized(rep, context="p3_synthetic")
        self.assertEqual(rep["n_rows_checked"], 36)
        self.assertEqual(rep["n_affected_rows"], 1)
        self.assertEqual(rep["affected_rows"][0]["arm"], "a5_H")
        self.assertEqual(rep["affected_rows"][0]["case"], "c0")
        self.assertEqual(rep["affected_rows"][0]["termination"], "max_steps")

        # Under archived, a5_H passes 1/6; under strict_itt, a5_H passes 0/6
        self.assertEqual(rep["archived_answer_only"]["pooled_per_arm"]["a5_H"]["passed"], 1)
        self.assertEqual(rep["strict_itt_in_budget"]["pooled_per_arm"]["a5_H"]["passed"], 0)

        # Q3-9 broken-tool ITT denominator preserved (all 6 rows retained; 4 usable, 2 failed)
        sc_itt = rep["strict_itt_in_budget"]["usable_tool_yield"]["itt_vs_conditional"][
            "tool_SelfCompile"
        ]
        self.assertEqual(sc_itt["itt_all"]["n"], 6)
        self.assertEqual(sc_itt["conditional_usable_tool_passed"]["n"], 4)
        self.assertEqual(sc_itt["conditional_usable_tool_failed"]["n"], 2)

        # Also test CLI --mode p3 round-trip via tempdir
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "p3_eval"
            rec_file = out_root / "qwen4/R/rq2_records.json"
            rec_file.parent.mkdir(parents=True)
            rec_file.write_text(json.dumps(arm_map), encoding="utf-8")
            out_json = Path(td) / "p3_strict.json"
            # Run audit_p3_from_dir with single profile/family
            rep_dir = itt.audit_p3_from_dir(out_root, profiles=["qwen4"], families=["R"])
            self.assertEqual(rep_dir["n_affected_rows"], 1)
            itt._write_json_checked(out_json, rep_dir, overwrite=True)
            itt._verify_on_disk(out_json, rep_dir)


class TestCommittedStrictITTResults(unittest.TestCase):
    def test_verify_cli_all_modes(self) -> None:
        rc = itt.main(["--mode", "all", "--verify"])
        self.assertEqual(rc, 0)

    def test_exact_numbers_match_audit_md_a1_and_spec_94(self) -> None:
        s6 = json.loads(
            (REPO_ROOT / "results/rq2_confirmatory/confirmatory_report_strict_itt.json").read_text(
                encoding="utf-8"
            )
        )
        p2a = json.loads(
            (REPO_ROOT / "results/rq2_p2a/p2a_confirmatory_report_strict_itt.json").read_text(
                encoding="utf-8"
            )
        )
        pil = json.loads(
            (REPO_ROOT / "results/p2b_pilot/p2b_pilot_report_strict_itt.json").read_text(
                encoding="utf-8"
            )
        )
        conf = json.loads(
            (
                REPO_ROOT / "results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json"
            ).read_text(encoding="utf-8")
        )

        for name, rep in [("stage6", s6), ("p2a", p2a), ("p2b_pilot", pil), ("p2b_conf", conf)]:
            self.assertTrue(verify_report(rep), f"{name} failed verify_report")
            assert_sanitized(rep, context=name)
            self.assertEqual(rep["audit_version"], "a1-strict-itt-v1")
            self.assertEqual(rep["convention"], "strict_in_budget_itt")
            self.assertTrue(rep["reproduction_verified"])
            self.assertTrue(
                rep["decision_comparison"]["all_confirmatory_decisions_unchanged"],
                f"{name} confirmatory decision changed!",
            )

        # --- Stage 6 assertions ---
        self.assertEqual(s6["n_rows_checked"], 3600)
        self.assertEqual(s6["n_affected_rows"], 12)
        self.assertEqual(s6["affected_scope_breakdown"]["core_4arm"], 7)
        self.assertEqual(s6["affected_scope_breakdown"]["anchor_5arm"], 5)
        self.assertEqual(
            s6["affected_scope_breakdown"]["by_termination"],
            {"max_steps": 10, "wall_timeout": 2},
        )
        s6_ep = s6["strict_itt_report"]["endpoints"]
        self.assertAlmostEqual(s6_ep["H1_a7_vs_a5_ni_7p5pp"]["theta"], 0.18, places=6)
        self.assertEqual(s6_ep["H1_a7_vs_a5_ni_7p5pp"]["ci95"], [0.1321, 0.2279])
        self.assertAlmostEqual(
            s6_ep["H2_a7_vs_a5_log_completion_tokens"]["geom_mean_ratio"], 0.4782, places=4
        )
        self.assertAlmostEqual(s6_ep["H3_a5_vs_a4_knowledge"]["theta"], 0.41, places=6)
        self.assertEqual(s6_ep["H3_a5_vs_a4_knowledge"]["ci95"], [0.36493, 0.45507])
        self.assertAlmostEqual(s6_ep["H4_a7_vs_a6_channel"]["theta"], 0.241667, places=6)
        self.assertEqual(s6_ep["H4_a7_vs_a6_channel"]["ci95"], [0.19588, 0.28745])
        # Verify 4-arm, 9-arm, and mechanism blocks present and strict-ITT never counts budget_exhausted as pass
        self.assertEqual(
            s6["strict_itt_report"]["per_arm_summary_4arm"]["strict_itt_in_budget"]["a5_passive_ksys"][
                "pooled"
            ]["n"],
            600,
        )
        self.assertEqual(
            s6["strict_itt_report"]["anchors_9arm_summary"]["n_pooled_per_arm"], 240
        )
        self.assertEqual(
            len(s6["strict_itt_report"]["anchors_9arm_summary"]["strict_itt_in_budget"]), 9
        )
        a5_states = s6["strict_itt_report"]["per_arm_summary_4arm"]["strict_itt_in_budget"][
            "a5_passive_ksys"
        ]["pooled"]["five_state_counts"]
        self.assertGreater(a5_states.get("budget_exhausted", 0), 0)
        self.assertEqual(
            a5_states.get("pass", 0),
            s6["strict_itt_report"]["per_arm_summary_4arm"]["strict_itt_in_budget"][
                "a5_passive_ksys"
            ]["pooled"]["passed"],
        )

        # --- P2a assertions ---
        self.assertEqual(p2a["n_rows_checked"], 520)
        self.assertEqual(p2a["n_affected_rows"], 2)
        self.assertEqual(p2a["affected_by_termination"], {"max_steps": 1, "wall_timeout": 1})
        p2a_prim = p2a["strict_itt_report"]["primary"]
        self.assertAlmostEqual(p2a_prim["H5_a7tf_gt_a7"]["theta"], 0.2375, places=6)
        self.assertEqual(p2a_prim["H5_a7tf_gt_a7"]["ci95"], [0.13294, 0.34206])
        self.assertAlmostEqual(p2a_prim["H5_a7tf_gt_a7"]["p_onesided"], 4.26e-6, places=8)
        self.assertAlmostEqual(p2a_prim["H5b_a7tf_ni_a5"]["theta"], -0.03125, places=6)
        self.assertEqual(p2a_prim["H5b_a7tf_ni_a5"]["ci95"], [-0.13039, 0.06789])
        self.assertAlmostEqual(p2a_prim["H5b_a7tf_ni_a5"]["p_onesided"], 0.19355203, places=8)
        self.assertEqual(
            p2a["strict_itt_report"]["telemetry"]["interpretation_matrix"]["row"],
            "ROW_2_H5_ONLY_INV_RISES",
        )
        # Verify strict-ITT states never count masked rows under "pass"
        for arm in ("a5_passive_ksys", "a7_active", "a7_tf"):
            arm_blk = p2a["strict_itt_report"]["pooled_R"]["per_arm"][arm]
            self.assertEqual(arm_blk["states"].get("pass", 0), arm_blk["passed"])

        # --- P2b Pilot assertions ---
        self.assertEqual(pil["n_rows_checked"], 360)
        self.assertEqual(pil["n_affected_rows"], 1)
        self.assertEqual(pil["affected_by_termination"], {"max_steps": 1})
        self.assertEqual(pil["affected_rows"][0]["family"], "H")
        self.assertEqual(pil["affected_rows"][0]["profile"], "qwen4")
        self.assertEqual(pil["affected_rows"][0]["arm"], "a5_passive_ksys")
        self.assertEqual(pil["affected_rows"][0]["case"], "p2b_hydro_003_ber")
        self.assertEqual(pil["strict_itt_report"]["qualified_families"], ["P", "F", "H"])
        self.assertEqual(pil["decision_comparison"]["per_family"]["H"]["a5_passed_archived"], 10)
        self.assertEqual(pil["decision_comparison"]["per_family"]["H"]["a5_passed_strict_itt"], 9)
        self.assertTrue(pil["decision_comparison"]["confirmatory_plan_unchanged"])

        # --- P2b Confirmatory assertions ---
        self.assertEqual(conf["n_rows_checked"], 1300)
        self.assertEqual(conf["n_affected_rows"], 5)
        self.assertEqual(conf["affected_by_termination"], {"max_steps": 5})
        conf_h7 = conf["strict_itt_report"]["primary"]["H7"]
        self.assertAlmostEqual(conf_h7["wald"]["theta"], -0.03, places=6)
        self.assertEqual(conf_h7["wald"]["ci95"], [-0.10622, 0.04622])
        self.assertAlmostEqual(conf_h7["p_H7"], 0.77978114, places=8)
        self.assertFalse(conf_h7["rejected"])

        pf = conf["strict_itt_report"]["per_family"]
        self.assertAlmostEqual(pf["P"]["contrasts"]["theta75"]["pooled"]["theta"], 0.13, places=6)
        self.assertAlmostEqual(pf["F"]["contrasts"]["theta75"]["pooled"]["theta"], 0.23, places=6)
        self.assertAlmostEqual(pf["H"]["contrasts"]["theta75"]["pooled"]["theta"], 0.13, places=6)
        self.assertEqual(pf["H"]["contrasts"]["theta75"]["pooled"]["ci95"], [0.00227, 0.25773])


if __name__ == "__main__":
    unittest.main()

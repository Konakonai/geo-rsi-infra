#!/usr/bin/env python3
"""Unit tests and clean-checkout verification for scripts/audit_review3_remediation.py."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_review3_remediation as mod  # noqa: E402


class TestSyntheticComputations(unittest.TestCase):
    def test_stage6_subset_respects_strict_itt_and_exclusion(self) -> None:
        # 2 tasks per family (1 excluded in N and S); include 1 max_steps answer-only pass.
        core: dict[tuple[str, str], dict[str, dict[str, dict[str, object]]]] = {}
        for m in ("qwen4", "gemma4"):
            for f in ("R", "N", "S"):
                tool_rows: dict[str, dict[str, object]] = {}
                text_rows: dict[str, dict[str, object]] = {}
                strata = ("h1", "h2") if f == "N" else (("h1", "h3") if f == "S" else ("h1", "h2"))
                for idx, st in enumerate(strata):
                    cid = f"{f}_{idx}_{st}"
                    # Make excluded strata favor tool; kept strata tie (with one max_steps flip).
                    if (f, st) in {("N", "h2"), ("S", "h3")}:
                        tool_rows[cid] = {"stratum": st, "pass": True, "termination": "final", "completion_tokens": 100}
                        text_rows[cid] = {"stratum": st, "pass": False, "termination": "final", "completion_tokens": 200}
                    else:
                        t_term = "max_steps" if (f == "R" and idx == 0 and m == "qwen4") else "final"
                        tool_rows[cid] = {"stratum": st, "pass": True, "termination": "final", "completion_tokens": 100}
                        text_rows[cid] = {"stratum": st, "pass": True, "termination": t_term, "completion_tokens": 200}
                # Add a second kept task per family so sample variance is defined.
                cid2 = f"{f}_extra_h1"
                tool_rows[cid2] = {"stratum": "h1", "pass": True, "termination": "final", "completion_tokens": 100}
                text_rows[cid2] = {"stratum": "h1", "pass": True, "termination": "final", "completion_tokens": 200}
                core[(m, f)] = {"a7_active": tool_rows, "a5_passive_ksys": text_rows}

        full = mod.compute_stage6_subset(core, excluded_strata=set())
        excl = mod.compute_stage6_subset(core, excluded_strata={("N", "h2"), ("S", "h3")})
        # In kept set: R has 3 tasks (1 qwen4 text max_steps -> diff = +0.5/3), N and S have 2 tasks (diff 0).
        expected_excl = 100.0 * ((0.5 / 3.0) + 0.0 + 0.0) / 3.0
        self.assertAlmostEqual(excl["family_equal_delta_pp"], round(expected_excl, 2), places=2)
        self.assertGreater(full["family_equal_delta_pp"], excl["family_equal_delta_pp"])
        self.assertAlmostEqual(full["completion_token_gmr"], 0.5, places=4)
        self.assertAlmostEqual(
            excl["both_pass_efficiency_check"]["completion_token_gmr_6cell_equal"], 0.5, places=4
        )
        # 1 max_steps run in R is excluded from both-pass count: 14 total kept pairs - 1 = 13.
        self.assertEqual(excl["both_pass_efficiency_check"]["n_both_pass_pairs"], 13)


class TestCommittedReport(unittest.TestCase):
    def test_verify_committed_report_and_key_figures(self) -> None:
        report_path = REPO_ROOT / mod.DEFAULT_OUT_REL
        rep = mod.verify_existing(REPO_ROOT, report_path)

        s1 = rep["section_1_task_type_sensitivity"]
        b = s1["stage6_stratum_breakdown"]
        self.assertEqual((b["N_h2"]["n_tasks"], b["N_h2"]["net_passed_diff"]), (60, 83))
        self.assertEqual((b["S_h3"]["n_tasks"], b["S_h3"]["net_passed_diff"]), (40, 46))
        self.assertEqual((b["remaining"]["n_tasks"], b["remaining"]["net_passed_diff"]), (200, -21))
        self.assertEqual((b["all"]["n_tasks"], b["all"]["net_passed_diff"]), (300, 108))

        full = s1["stage6_subsets"]["full_300"]
        excl = s1["stage6_subsets"]["exclude_N_h2_and_S_h3_200"]
        self.assertEqual(full["family_equal_delta_pp"], 18.0)
        self.assertEqual(excl["family_equal_delta_pp"], 0.25)
        self.assertEqual(excl["family_equal_ci95_wald_pp"], [-4.37, 4.87])
        self.assertEqual(full["completion_token_gmr"], 0.4782)
        self.assertEqual(excl["completion_token_gmr"], 0.4708)
        self.assertEqual(full["both_pass_efficiency_check"]["n_both_pass_pairs"], 270)
        self.assertEqual(full["both_pass_efficiency_check"]["completion_token_gmr_6cell_equal"], 0.4948)
        self.assertEqual(s1["stage6_subsets"]["exclude_N_h2_only_240"]["family_equal_delta_pp"], 5.92)
        self.assertEqual(s1["stage6_subsets"]["exclude_S_h3_only_260"]["family_equal_delta_pp"], 12.33)

        cs = s1["cross_study_excluding_N_h2_and_S_h3"]
        self.assertEqual(cs["p3_reference_author"]["excluded"]["theta_pp"], 3.82)
        self.assertEqual(cs["p3_reference_author"]["excluded"]["ci95_satterthwaite_t_pp"], [-9.5, 17.14])
        self.assertEqual(cs["p3_reference_author"]["excluded"]["completion_token_gmr"], 0.5389)
        self.assertEqual(cs["p3_frontier_author"]["excluded"]["theta_pp"], -2.92)
        self.assertEqual(cs["p3_frontier_author"]["excluded"]["ci95_satterthwaite_t_pp"], [-17.09, 11.26])
        self.assertEqual(cs["p3_frontier_author"]["excluded"]["completion_token_gmr"], 0.7121)
        self.assertEqual(cs["v3_scale_deepseek_1017_anchor"]["excluded"]["family_equal_delta_pp"], 0.0)
        self.assertEqual(cs["v3_scale_deepseek_1017_anchor"]["excluded"]["tool_passed"], 80)
        self.assertEqual(cs["v3_scale_deepseek_1017_anchor"]["excluded"]["text_passed"], 80)
        self.assertEqual(cs["v3_scale_deepseek_1017_anchor"]["excluded"]["completion_token_gmr"], 0.645)

        f6 = s1["six_family_equal_weight_excluding_N_h2_and_S_h3"]
        self.assertEqual(f6["mean_pp"], 8.29)
        self.assertEqual(f6["ci95_t_pp"], [-8.53, 25.12])

        s2 = rep["section_2_p3_author_did_and_same_model"]
        self.assertEqual(s2["post_hoc_author_did_ref_minus_frontier"]["theta_pp"], 13.33)
        self.assertEqual(s2["post_hoc_author_did_ref_minus_frontier"]["ci95_satterthwaite_t_pp"], [-0.53, 27.2])
        self.assertEqual(s2["same_model_same_feedback_self_compile_vs_self_refine"]["theta_pp"], -16.25)
        self.assertEqual(
            s2["same_model_same_feedback_self_compile_vs_self_refine"]["ci95_satterthwaite_t_pp"],
            [-33.84, 1.34],
        )

        s3 = rep["section_3_bare36_strict_itt"]
        q_a5 = s3["open_weight_models_on_same_36_cases"]["qwen4"]["a5_passive_ksys"]
        self.assertEqual((q_a5["archived_passed"], q_a5["strict_itt_passed"], q_a5["strict_itt_pct"]), (31, 30, 83.3))

        s4 = rep["section_4_main_study_mechanism_bounds"]
        self.assertEqual(s4["a6_passive_kstdout_rule_prefix_detection"]["detected_runs"], 510)
        self.assertEqual(s4["a7_opaque_minus_a7_active_anchor_120_strict_itt"]["delta_pp"], 4.17)
        self.assertEqual(s4["a7_opaque_minus_a7_active_anchor_120_strict_itt"]["ci95_wald_pp"], [-2.1, 10.44])

        s5 = rep["section_5_v3_depth_paired_failures"]
        self.assertEqual(s5["transit_active_shallow_failures"], 57)
        self.assertEqual(s5["matched_either_clock_or_midnight"], 47)
        self.assertEqual(s5["deep_passed_on_same_model_pair_among_matched"], 43)
        self.assertEqual(
            s5["matched_midnight_anchor_answer_by_code_category"], {"naive_midnight": 2, "pep495_local_sub12": 8}
        )
        self.assertEqual(s5["equivalent_origin_searched_transit_runs"], 320)
        self.assertEqual(s5["equivalent_origin_code_evidence_runs"], 0)


if __name__ == "__main__":
    unittest.main()

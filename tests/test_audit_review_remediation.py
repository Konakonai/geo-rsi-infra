#!/usr/bin/env python3
"""Unit and clean-checkout tests for `scripts/audit_review_remediation.py` (Workstream A).

Pure stdlib imports only — runs cleanly under bare host `python3 -B` with ZERO `runs/`
or `.work/` dependencies.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_review_remediation import (
    DEFAULT_OUT_REL,
    SCHEMA_VERSION,
    _six_family_random_effects,
    build_section_4_minor3_bootstrap,
    check_sanitized,
    load_tracked_inputs,
    main as audit_main,
    verify_existing_report,
    verify_report_sha256,
)

TRACKED_RESULTS_REL_FILES: tuple[str, ...] = (
    "results/review_remediation_report.json",
    "results/rq2_p3/p3_public_records.json",
    "results/rq2_p3/p3_descriptive_report.json",
    "results/rq2_p3/p3_report_strict_itt.json",
    "results/rq2_p3/p3_invocation_v2_summary.json",
    "results/rq2_p3/p3_self_authoring_matrix_final.json",
    "results/rq2_p3/p3_public_manifest.json",
    "results/rq2_confirmatory/qwen4/R/rq2_records.json",
    "results/rq2_confirmatory/qwen4/N/rq2_records.json",
    "results/rq2_confirmatory/qwen4/S/rq2_records.json",
    "results/rq2_confirmatory/gemma4/R/rq2_records.json",
    "results/rq2_confirmatory/gemma4/N/rq2_records.json",
    "results/rq2_confirmatory/gemma4/S/rq2_records.json",
    "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json",
    "results/rq2_p2a/p2a_q2_1_perturbation_replay.json",
)


def _copy_results_only_checkout(dst_root: Path) -> None:
    """Populate a temporary directory with ONLY tracked `results/` JSONs (zero `runs/`)."""
    for rel in TRACKED_RESULTS_REL_FILES:
        src = REPO_ROOT / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


class TestReviewRemediationMath(unittest.TestCase):
    def test_six_family_random_effects_exact_hand_calculation(self) -> None:
        # Equal effects -> tau^2 = 0, I^2 = 0, SD = 0, CI = PI = [0.2, 0.2]
        homog = _six_family_random_effects([0.2] * 6, [0.01] * 6, is_log_gmr=False)
        self.assertEqual(homog["unweighted_t5"]["mean"], 0.2)
        self.assertEqual(homog["unweighted_t5"]["sd_ddof1"], 0.0)
        self.assertEqual(homog["unweighted_t5"]["ci95"], [0.2, 0.2])
        self.assertEqual(homog["unweighted_t5"]["prediction_interval_95"], [0.2, 0.2])
        self.assertEqual(homog["dersimonian_laird"]["tau2"], 0.0)
        self.assertEqual(homog["dersimonian_laird"]["I2_pct"], 0.0)

        # Heterogeneous effects: [-0.2, 0.0, 0.1, 0.2, 0.3, 0.4], equal v_i = 0.0025
        ys = [-0.2, 0.0, 0.1, 0.2, 0.3, 0.4]
        vs = [0.0025] * 6
        het = _six_family_random_effects(ys, vs, is_log_gmr=False)
        mean_exp = sum(ys) / 6.0
        sd_exp = math.sqrt(sum((y - mean_exp) ** 2 for y in ys) / 5.0)
        t5 = 2.5705818366147395
        self.assertAlmostEqual(het["unweighted_t5"]["mean"], mean_exp, places=5)
        self.assertAlmostEqual(het["unweighted_t5"]["sd_ddof1"], sd_exp, places=5)
        self.assertAlmostEqual(
            het["unweighted_t5"]["prediction_interval_95"][0],
            mean_exp - t5 * sd_exp * math.sqrt(1.0 + 1.0 / 6.0),
            places=5,
        )
        self.assertGreater(het["dersimonian_laird"]["tau2"], 0.0)
        self.assertGreater(het["dersimonian_laird"]["I2_pct"], 80.0)

    def test_bootstrap_determinism_small_b(self) -> None:
        inp = load_tracked_inputs(REPO_ROOT)
        b1 = build_section_4_minor3_bootstrap(
            p3_records=inp["p3_records"],
            p3_authoring_matrix=inp["p3_authoring_matrix"],
            p3_desc_report=inp["p3_desc_report"],
            p3_public_manifest=inp["p3_public_manifest"],
            B=200,
            seed=20261223,
        )
        b2 = build_section_4_minor3_bootstrap(
            p3_records=inp["p3_records"],
            p3_authoring_matrix=inp["p3_authoring_matrix"],
            p3_desc_report=inp["p3_desc_report"],
            p3_public_manifest=inp["p3_public_manifest"],
            B=200,
            seed=20261223,
        )
        self.assertEqual(b1, b2)

    def test_check_sanitized_catches_host_paths(self) -> None:
        self.assertEqual(check_sanitized({"ok": "results/review_remediation_report.json"}), [])
        self.assertTrue(len(check_sanitized({"bad": "/home/user/repo/file.json"})) >= 1)
        self.assertTrue(len(check_sanitized({"bad": "/tmp/scratch.json"})) >= 1)


class TestCommittedReviewRemediationReport(unittest.TestCase):
    def test_clean_checkout_results_only_verify_only(self) -> None:
        """Verify `--verify-only` runs cleanly in a temp dir containing ONLY tracked `results/`."""
        report_path = REPO_ROOT / DEFAULT_OUT_REL
        self.assertTrue(report_path.is_file(), f"Missing committed report: {report_path}")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            _copy_results_only_checkout(td_path)
            self.assertFalse((td_path / "runs").exists())
            self.assertFalse((td_path / ".work").exists())

            errs = verify_existing_report(td_path)
            self.assertEqual(errs, [], f"Clean-checkout verification failed: {errs}")

            rc = audit_main(["--repo-root", str(td_path), "--verify-only"])
            self.assertEqual(rc, 0)

            # Tamper check: mutating a number must fail SHA & recomputation checks
            tampered_path = td_path / DEFAULT_OUT_REL
            doc = json.loads(tampered_path.read_text(encoding="utf-8"))
            doc["section_2_m2_self_compile_paired_control"]["bucket_counts"]["empty_0byte"] = 99
            tampered_path.write_text(json.dumps(doc), encoding="utf-8")
            tamper_errs = verify_existing_report(td_path)
            self.assertTrue(any("report_sha256" in e for e in tamper_errs))
            self.assertTrue(any("Section 2" in e for e in tamper_errs))

    def test_committed_key_invariants(self) -> None:
        report_path = REPO_ROOT / DEFAULT_OUT_REL
        rep = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(rep["schema_version"], SCHEMA_VERSION)
        self.assertTrue(verify_report_sha256(rep))
        self.assertEqual(check_sanitized(rep), [])

        # Section 1 (M1)
        s1 = rep["section_1_m1_p3_n_h2_sensitivity"]
        self.assertTrue(s1["all_120_reproduction_check"]["exact_4dp_match"])
        self.assertEqual(s1["all_120_reproduction_check"]["max_abs_diff_contrasts"], 0.0)
        self.assertEqual(s1["all_120_reproduction_check"]["max_abs_diff_token_gmrs"], 0.0)
        self.assertEqual(s1["n_h1_vs_n_h2_pass_rates"]["archived_answer_only"]["h1"]["n_tasks"], 16)
        self.assertEqual(s1["n_h1_vs_n_h2_pass_rates"]["archived_answer_only"]["h2"]["n_tasks"], 24)
        self.assertAlmostEqual(
            s1["s_family_text_F_minus_a5_H"]["archived_answer_only"]["family_S"]["theta"],
            0.1875,
            places=4,
        )

        # Section 2 (M2)
        s2 = rep["section_2_m2_self_compile_paired_control"]
        self.assertEqual(s2["n_total"], 240)
        self.assertTrue(s2["bucket_sum_equals_240"])
        self.assertTrue(s2["matches_p3_invocation_v2_summary"])
        self.assertEqual(
            s2["bucket_counts"],
            {
                "not_invoked": 35,
                "empty_0byte": 13,
                "invoked_ok_not_consumed": 51,
                "invoked_crashed": 22,
                "invoked_ok_consumed": 119,
            },
        )
        self.assertEqual(len(s2["per_case_bucket_table"]), 240)
        self.assertEqual(s2["paired_bucket_table_non_n_h2_192"]["n_total"], 192)

        # Section 3 (M5)
        s3 = rep["section_3_m5_six_family_random_effects"]
        self.assertEqual(s3["families_order"], ["R", "N", "S", "P", "F", "H"])
        self.assertTrue(s3["completion_token_gmr_a7_over_a5"]["available_in_all_6_families"])
        self.assertTrue(s3["prompt_token_gmr_a7_over_a5"]["available_in_all_6_families"])
        self.assertEqual(s3["stage6_n_h1_vs_n_h2_breakdown"]["strict_itt_in_budget"]["h1"]["n_runs_per_arm"], 80)
        self.assertEqual(s3["stage6_n_h1_vs_n_h2_breakdown"]["strict_itt_in_budget"]["h2"]["n_runs_per_arm"], 120)

        # Section 4 (Minor-3)
        s4 = rep["section_4_minor3_breakeven_k_bootstrap"]
        self.assertTrue(s4["all_120_point_match_vs_manifest_verified"])
        all120_scopes = s4["datasets"]["all_120"]["scopes"]
        self.assertEqual(all120_scopes["pooled"]["strict_itt_in_budget"]["completion_tokens_cost_only_k"]["point_k"], 155)
        self.assertEqual(all120_scopes["N"]["strict_itt_in_budget"]["completion_tokens_cost_only_k"]["point_k"], 43)
        self.assertEqual(all120_scopes["S"]["strict_itt_in_budget"]["completion_tokens_cost_only_k"]["point_k"], 35)
        self.assertEqual(all120_scopes["R"]["strict_itt_in_budget"]["completion_tokens_cost_only_k"]["point_k"], 140)

        # Section 5 (Minor-2)
        s5 = rep["section_5_minor2_p2a_perturbation_clarification"]
        self.assertEqual(s5["overall_replayable_214"]["raw_input_only"], 22)
        self.assertEqual(s5["overall_replayable_214"]["n_replayable"], 214)
        self.assertEqual(s5["overall_replayable_214"]["by_model"]["qwen4"]["raw_input_only"], 21)
        self.assertEqual(s5["overall_replayable_214"]["by_model"]["gemma4"]["raw_input_only"], 1)
        h3_57 = s5["a7_tf_h3_clarification"]["v1_active_tool_rc0_denominator_57"]
        self.assertEqual(h3_57["n_denominator"], 57)
        self.assertEqual(h3_57["perturbation_verified_raw_input_only"], 6)
        self.assertEqual(h3_57["v1_heuristic_read_raw_after_tool"], 10)
        self.assertEqual(
            h3_57["v1_heuristic_decomposition_counts"],
            {"raw_input_only": 6, "tool_output_only": 3, "unreplayable_no_valid_answer": 1},
        )
        h3_58 = s5["a7_tf_h3_clarification"]["v1_union_v2_denominator_58"]
        self.assertEqual(h3_58["n_denominator"], 58)
        self.assertEqual(h3_58["perturbation_verified_raw_input_only"], 6)
        self.assertEqual(h3_58["v1_heuristic_read_raw_after_tool"], 10)


if __name__ == "__main__":
    unittest.main()

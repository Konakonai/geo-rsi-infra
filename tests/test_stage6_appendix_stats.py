#!/usr/bin/env python3
"""Pure-stdlib unit & verification tests for Stage 6 §4.4(5) appendix robustness stats (A6).

Runs cleanly on plain host `python3 -B` with ZERO `numpy`/`scipy` and ZERO `runs/`.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import compute_stage6_appendix_stats as mod  # noqa: E402

SCRIPT_PATH = REPO_ROOT / "scripts/compute_stage6_appendix_stats.py"
REPORT_PATH = REPO_ROOT / "results/rq2_confirmatory/appendix_robustness_report.json"


class TestPureStdlibImportGuard(unittest.TestCase):
    """Verify zero top-level numpy/scipy/GIS imports in compute_stage6_appendix_stats.py."""

    def test_no_top_level_heavy_imports(self) -> None:
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        forbidden = {"numpy", "scipy", "pandas", "geopandas", "rasterio", "netCDF4", "statsmodels"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, forbidden, f"Forbidden top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertNotIn(root, forbidden, f"Forbidden top-level from-import: {node.module}")


class TestNewcombeMethod10AndMcNemar(unittest.TestCase):
    """Unit tests for Newcombe (1998) Method 10 paired Wilson CI and exact McNemar test."""

    def test_newcombe_standard_paired_table_and_symmetry(self) -> None:
        # 100 pairs: p_a = 0.70, p_b = 0.50, delta = +0.20
        res = mod.newcombe_method10_paired_ci(45, 25, 5, 25)
        self.assertEqual(res["n"], 100)
        self.assertAlmostEqual(res["p_a"], 0.70, places=6)
        self.assertAlmostEqual(res["p_b"], 0.50, places=6)
        self.assertAlmostEqual(res["delta"], 0.20, places=6)
        self.assertFalse(res["zero_marginal_boundary"])
        lo, hi = res["ci95"]
        self.assertLess(lo, 0.20)
        self.assertGreater(hi, 0.20)
        self.assertGreater(lo, 0.0)

        # Swapping A and B negates delta and reverses CI endpoints
        rev = mod.newcombe_method10_paired_ci(45, 5, 25, 25)
        self.assertAlmostEqual(rev["delta"], -res["delta"], places=6)
        self.assertAlmostEqual(rev["ci95"][0], -res["ci95"][1], places=6)
        self.assertAlmostEqual(rev["ci95"][1], -res["ci95"][0], places=6)

    def test_newcombe_zero_marginal_boundary_cell_0_of_100(self) -> None:
        # Exact S:gemma4 H3 boundary case: a5=30/100, a4=0/100 -> n11=0, n10=30, n01=0, n00=70
        res = mod.newcombe_method10_paired_ci(0, 30, 0, 70)
        self.assertTrue(res["zero_marginal_boundary"])
        self.assertEqual(res["phi"], 0.0)
        self.assertAlmostEqual(res["delta"], 0.30, places=6)
        lo, hi = res["ci95"]
        self.assertGreater(lo, 0.15)
        self.assertLess(lo, 0.30)
        self.assertGreater(hi, 0.30)
        self.assertLess(hi, 0.45)

    def test_newcombe_zero_discordant_pairs(self) -> None:
        res = mod.newcombe_method10_paired_ci(50, 0, 0, 50)
        self.assertAlmostEqual(res["delta"], 0.0, places=6)
        self.assertAlmostEqual(res["phi"], 1.0, places=6)
        self.assertAlmostEqual(res["ci95"][0], -res["ci95"][1], places=6)

    def test_exact_mcnemar_known_binomial_tails(self) -> None:
        # n10=6, n01=0 -> P(X >= 6 | Bin(6, 0.5)) = 1/64, two-sided = 2/64 = 1/32
        r = mod.exact_mcnemar_test(6, 0)
        self.assertAlmostEqual(r["p_onesided_greater"], 1.0 / 64.0, places=12)
        self.assertAlmostEqual(r["p_twosided"], 2.0 / 64.0, places=12)
        self.assertAlmostEqual(r["p_onesided_less"], 1.0, places=12)

        # Balanced discordant counts -> two-sided p = 1.0
        r_eq = mod.exact_mcnemar_test(5, 5)
        self.assertAlmostEqual(r_eq["p_twosided"], 1.0, places=12)

        # Zero discordant pairs -> all p = 1.0
        r_zero = mod.exact_mcnemar_test(0, 0)
        self.assertEqual(r_zero["p_twosided"], 1.0)
        self.assertEqual(r_zero["p_onesided_greater"], 1.0)

        # Symmetry
        r1 = mod.exact_mcnemar_test(14, 3)
        r2 = mod.exact_mcnemar_test(3, 14)
        self.assertAlmostEqual(r1["p_twosided"], r2["p_twosided"], places=12)
        self.assertAlmostEqual(r1["p_onesided_greater"], r2["p_onesided_less"], places=12)


class TestBCaFormula(unittest.TestCase):
    """Unit tests for BCa z0, jackknife acceleration a, and quantile transformation."""

    def test_bca_symmetric_zero_bias_zero_accel(self) -> None:
        # Symmetric bootstrap around theta=0.0 and symmetric jackknife -> z0=0, a=0
        boot = [(-1000 + i) / 1000.0 for i in range(2001)]
        jack = [-0.2, -0.1, 0.0, 0.1, 0.2]
        res = mod.bca_ci_from_samples(0.0, boot, jack, alpha=0.05)
        self.assertAlmostEqual(res["z0"], 0.0, places=5)
        self.assertAlmostEqual(res["accel"], 0.0, places=6)
        self.assertAlmostEqual(res["bca_ci95"][0], res["percentile_ci95"][0], places=5)
        self.assertAlmostEqual(res["bca_ci95"][1], res["percentile_ci95"][1], places=5)

    def test_bca_skewed_nonzero_z0_and_accel(self) -> None:
        # Skewed sample: exact hand-checked jackknife acceleration formula
        xs = [0.0, 0.0, 0.0, 0.0, 10.0]
        n = len(xs)
        mean_x = sum(xs) / n  # 2.0
        jack = [(sum(xs) - x) / (n - 1) for x in xs]
        tdot = sum(jack) / n
        ds = [tdot - t for t in jack]
        expected_a = sum(d**3 for d in ds) / (6.0 * (sum(d**2 for d in ds) ** 1.5))

        # Biased bootstrap draws shifted below mean_x (70% below)
        boot = [mean_x - 1.0 + (i / 1000.0) * 1.4 for i in range(1001)]
        res = mod.bca_ci_from_samples(mean_x, boot, jack, alpha=0.05)
        self.assertAlmostEqual(res["accel"], expected_a, places=5)
        self.assertGreater(res["z0"], 0.0)
        # Positive z0 shifts BCa quantiles upward relative to percentile quantiles
        self.assertGreater(res["bca_quantiles"][0], 0.025)
        self.assertGreater(res["bca_quantiles"][1], 0.975)


class TestNonparametricRankAndHodgesLehmann(unittest.TestCase):
    """Unit tests for Walsh Hodges-Lehmann, stratified Wilcoxon signed-rank, and van Elteren."""

    def test_walsh_hodges_lehmann_exact_small(self) -> None:
        # diffs = [-4, -2, -1, 0] -> 10 Walsh averages:
        # [-4, -3, -2.5, -2, -2, -1.5, -1, -1, -0.5, 0] -> median = (-2 + -1.5)/2 = -1.75
        res = mod.walsh_hodges_lehmann([-4.0, -2.0, -1.0, 0.0], exponentiate=True)
        self.assertEqual(res["n_pairs"], 4)
        self.assertEqual(res["n_walsh_averages"], 10)
        self.assertAlmostEqual(res["hl_shift"], -1.75, places=6)
        self.assertAlmostEqual(res["hl_gmr"], math.exp(-1.75), places=6)
        self.assertLessEqual(res["ci95"][0], res["hl_shift"])
        self.assertGreaterEqual(res["ci95"][1], res["hl_shift"])

    def test_wilcoxon_signed_rank_ties_and_zeros(self) -> None:
        # Zero dropped; remaining [-2, -2, -1, +4] -> abs=[1,2,2,4], ranks=[1, 2.5, 2.5, 4]
        # W+ = 4.0, m = 4, mu = 5.0, tie group g=2 -> var = (4*5*9 - 0.5*2*1*3)/24 = (180 - 3)/24 = 7.375
        res = mod.wilcoxon_signed_rank_single([0.0, -2.0, -2.0, -1.0, 4.0])
        self.assertEqual(res["n_nonzero"], 4)
        self.assertEqual(res["n_zeros"], 1)
        self.assertAlmostEqual(res["w_plus"], 4.0, places=6)
        self.assertAlmostEqual(res["mu"], 5.0, places=6)
        self.assertAlmostEqual(res["variance"], 7.375, places=6)

    def test_stratified_wilcoxon_and_van_elteren_direction(self) -> None:
        strata_diffs = {
            "s1": [-1.0, -1.2, -0.8, -1.5, -0.9, -1.1],
            "s2": [-0.5, -0.7, -0.6, -0.9, -0.4, -0.8],
        }
        sr = mod.stratified_wilcoxon_and_hl(strata_diffs, exponentiate=True)
        self.assertLess(sr["stratified_signed_rank"]["z_strat"], -2.5)
        self.assertLess(sr["stratified_signed_rank"]["p_onesided_less"], 0.01)
        self.assertLess(sr["hodges_lehmann"]["hl_gmr_aligned_stratified"], 0.6)

        # Van Elteren: group 1 strictly smaller than group 2 in both strata -> Z << 0
        ve = mod.van_elteren_stratified_ranksum(
            {
                "s1": ([10, 12, 14, 16, 18], [30, 32, 34, 36, 38]),
                "s2": ([20, 22, 24, 26, 28], [40, 42, 44, 46, 48]),
            }
        )
        self.assertLess(ve["z_van_elteren"], -3.0)
        self.assertLess(ve["p_onesided_less"], 0.001)

        # Identical distributions -> Z == 0
        ve_null = mod.van_elteren_stratified_ranksum(
            {"s1": ([10, 20, 30, 40], [10, 20, 30, 40])}
        )
        self.assertAlmostEqual(ve_null["z_van_elteren"], 0.0, places=6)


class TestP3BreakevenReuseHelper(unittest.TestCase):
    """Unit tests for pure-stdlib arithmetic break-even helper `compute_breakeven_reuse_k`."""

    def test_positive_premium_ceiling(self) -> None:
        res = mod.compute_breakeven_reuse_k(
            offline_tool_cost=1000.1,
            offline_text_cost=500.0,
            per_task_text_mean=200.0,
            per_task_tool_mean=100.0,
            min_accuracy_met=True,
        )
        self.assertEqual(res["breakeven_k"], 6)
        self.assertEqual(res["status"], "breaks_even")
        self.assertEqual(res["unit_contract"], "same_unit_arithmetic_means_only_never_gmr")

    def test_exact_integer_division(self) -> None:
        res = mod.compute_breakeven_reuse_k(1000.0, 500.0, 200.0, 100.0, min_accuracy_met=True)
        self.assertEqual(res["breakeven_k"], 5)
        self.assertEqual(res["status"], "breaks_even")

    def test_zero_or_negative_offline_premium(self) -> None:
        res = mod.compute_breakeven_reuse_k(400.0, 500.0, 200.0, 100.0, min_accuracy_met=True)
        self.assertEqual(res["breakeven_k"], 0)
        self.assertEqual(res["status"], "immediate_breakeven")

    def test_accuracy_gate_not_met(self) -> None:
        res = mod.compute_breakeven_reuse_k(1000.0, 500.0, 200.0, 100.0, min_accuracy_met=False)
        self.assertIsNone(res["breakeven_k"])
        self.assertEqual(res["status"], "never_breaks_even")

    def test_no_per_task_saving(self) -> None:
        res = mod.compute_breakeven_reuse_k(1000.0, 500.0, 100.0, 100.0, min_accuracy_met=True)
        self.assertIsNone(res["breakeven_k"])
        self.assertEqual(res["status"], "never_breaks_even")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            mod.compute_breakeven_reuse_k(-1.0, 0.0, 10.0, 5.0, min_accuracy_met=True)
        with self.assertRaises(ValueError):
            mod.compute_breakeven_reuse_k(float("nan"), 0.0, 10.0, 5.0, min_accuracy_met=True)
        with self.assertRaises(TypeError):
            mod.compute_breakeven_reuse_k(10.0, 0.0, 10.0, 5.0, min_accuracy_met=1)  # type: ignore[arg-type]


class TestCommittedAppendixReportVerification(unittest.TestCase):
    """End-to-end pure-stdlib verification of committed appendix_robustness_report.json."""

    def test_verify_existing_function_and_cli(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing committed report: {REPORT_PATH}")
        summary = mod.verify_existing_report(REPORT_PATH, REPO_ROOT)
        self.assertTrue(summary["verified"])
        self.assertEqual(summary["n_mcnemar_tables_per_convention"], 18)

        # CLI `--verify-existing` under plain host `python3 -B`
        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPT_PATH), "--verify-existing"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["verified"])

    def test_headline_invariants_both_conventions(self) -> None:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertTrue(mod.verify_report_sha256(report))
        mod.assert_sanitized_json(report)

        for conv in ("archived_answer_only", "strict_itt_in_budget"):
            cb = report["conventions"][conv]
            # (5a) BCa 20,000 draws
            s5a = cb["section_5a_bca_bootstrap_20000"]
            self.assertEqual(s5a["n_boot"], 20000)
            self.assertEqual(s5a["seed"], 20261222)
            self.assertTrue(s5a["endpoints"]["H1"]["ni_7p5pp_bca_lo_gt_minus_0p075"])
            self.assertTrue(s5a["endpoints"]["H2"]["gmr_bca_hi_lt_1"])
            self.assertTrue(s5a["endpoints"]["H3"]["bca_lo_gt_0"])
            self.assertTrue(s5a["endpoints"]["H4"]["bca_lo_gt_0"])

            # (5b) Nested 2D GH GLMM
            s5b = cb["section_5b_nested_2d_glmm_gcomp"]
            self.assertEqual(s5b["separated_cells"], ["S:gemma4:a4_passive"])
            self.assertLess(s5b["quadrature"]["analytical_vs_fd_grad_max_abs_err"], 1e-6)
            self.assertTrue(s5b["primary_bounded_mle"]["convergence_ok"])
            self.assertTrue(s5b["weakly_penalized_sensitivity"]["convergence_ok"])
            self.assertEqual(
                s5b["weakly_penalized_sensitivity"]["hessian_diagnostics"]["n_free_interior_params"],
                26,
            )
            self.assertEqual(s5b["cluster_bootstrap_se_crosscheck"]["n_boot"], 500)

            # (5c) All 18 McNemar/Newcombe tables
            s5c = cb["section_5c_per_cell_mcnemar_newcombe"]
            self.assertEqual(s5c["n_tables_total"], 18)
            self.assertTrue(
                s5c["contrasts"]["H3"]["S:gemma4"]["newcombe_method10"]["zero_marginal_boundary"]
            )

            # (5d) H2 stratified rank tests reject at p < 1e-16
            s5d = cb["section_5d_h2_stratified_rank_hl"]
            p_wsr = s5d["paired_stratified_wilcoxon_6_strata"]["log_token_scale"][
                "stratified_signed_rank"
            ]["p_onesided_less"]
            p_ve = s5d["two_sample_stratified_van_elteren_6_strata"]["p_onesided_less"]
            self.assertLess(p_wsr, 1e-16)
            self.assertLess(p_ve, 1e-16)
            gmr_ci = s5d["paired_stratified_wilcoxon_6_strata"]["log_token_scale"][
                "hodges_lehmann"
            ]["gmr_ci95_aligned_stratified"]
            self.assertLess(gmr_ci[1], 1.0)

        # Exploratory Fig. 1 efficiency & P3 break-even labels and values
        eff = report["efficiency_and_per_turn_decomposition"]
        self.assertEqual(eff["status"], "exploratory_post_hoc")
        self.assertAlmostEqual(
            eff["stage6_rns_600_pairs"]["record_level_metrics"]["seconds"]["gmr"], 0.5208, places=4
        )
        self.assertAlmostEqual(
            eff["stage6_rns_600_pairs"]["record_level_metrics"]["llm_turns"]["gmr"], 0.9590, places=4
        )
        self.assertAlmostEqual(
            eff["p2b_pfh_300_pairs"]["record_level_metrics"]["seconds"]["gmr"], 0.5300, places=4
        )
        self.assertAlmostEqual(
            eff["p2b_pfh_300_pairs"]["record_level_metrics"]["llm_turns"]["gmr"], 1.0051, places=4
        )
        self.assertEqual(report["p3_breakeven_reuse_specification"]["status"], "exploratory_post_hoc")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Clean-checkout unit & integrity tests for `scripts/audit_p2b_f_boundary_rescore.py`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_p2b_f_boundary_rescore as fbr  # noqa: E402

REPORT_PATH = REPO_ROOT / fbr.DEFAULT_OUT_REL


class TestAuditP2bFBoundaryRescore(unittest.TestCase):
    def test_zero_shared_code_ast_and_runtime_guards(self) -> None:
        ast_res = fbr.audit_source_ast_zero_forbidden_imports(Path(fbr.__file__).resolve())
        self.assertTrue(ast_res["ast_audit_passed"])
        self.assertEqual(ast_res["violations"], [])
        rt_res = fbr.assert_runtime_sys_modules_clean()
        self.assertTrue(rt_res["runtime_sys_modules_clean"])

    def test_report_integrity_sanitization_and_key_findings(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], fbr.SCHEMA_VERSION)
        self.assertTrue(fbr.verify_report_sha256(rep))
        self.assertEqual(fbr.check_sanitized(rep), [])

        # DEM geometry invariants
        geom = rep["dem_boundary_geometry"]["combined_62"]
        self.assertEqual(geom["n_tasks"], 62)
        self.assertEqual(geom["n_y_mid_on_cell_center"], 54)
        self.assertEqual(geom["n_x_bnd_on_cell_center"], 0)
        self.assertEqual(geom["truth_aligned_north_on_center"], 54)
        self.assertEqual(rep["dem_boundary_geometry"]["confirmatory_50"]["contains_max_pixel_overlap"], 1)

        # Pilot qualification strictly unchanged under all rules & conventions
        for conv in ("strict_itt_in_budget", "archived_answer_only"):
            for rule in fbr.RULE_NAMES:
                p_blk = rep["pilot_family_f_rescore"][conv][rule]
                self.assertTrue(p_blk["F_qualified"])
                self.assertEqual(p_blk["qualified_families"], ["P", "F", "H"])
                self.assertTrue(p_blk["confirmatory_plan_unchanged"])

        # Confirmatory H7 remains null and 6-family random-effects CI/PI still span zero under all rules
        for conv in ("strict_itt_in_budget", "archived_answer_only"):
            for rule in fbr.RULE_NAMES:
                c_blk = rep["confirmatory_family_f_rescore"][conv][rule]
                self.assertFalse(c_blk["H7_a7_tf_minus_a7"]["rejected_at_0_025"])
                re_blk = rep["six_family_random_effects_comparison"][conv][rule]
                self.assertTrue(re_blk["t5_ci95_spans_zero"])
                self.assertTrue(re_blk["pi95_spans_zero"])

        # Per-run monotonicity: orig_frozen <= global_3way <= disjoint_5way <= inclusive_8way
        for tbl_name in ("pilot_72", "confirmatory_500"):
            for row in rep["sanitized_per_run_outcomes"][tbl_name]:
                self.assertLessEqual(int(row["orig_frozen"]), int(row["global_3way"]))
                self.assertLessEqual(int(row["global_3way"]), int(row["disjoint_5way"]))
                self.assertLessEqual(int(row["disjoint_5way"]), int(row["inclusive_8way"]))

    def test_verify_only_clean_checkout_zero_runs_zero_benchmarks(self) -> None:
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="test_p2b_f_rescore_") as td:
            tmp_root = Path(td)
            # Copy ONLY the tracked results/ inputs + report (NO runs/, NO benchmarks/)
            needed = list(rep["source_artifacts_sha256"].keys()) + [fbr.DEFAULT_OUT_REL.as_posix()]
            for rel in needed:
                src = REPO_ROOT / rel
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            self.assertFalse((tmp_root / "runs").exists())
            self.assertFalse((tmp_root / "benchmarks").exists())

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "scripts/audit_p2b_f_boundary_rescore.py"),
                    "--repo-root",
                    str(tmp_root),
                    "--verify-only",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("VERIFY OK:", proc.stdout)


if __name__ == "__main__":
    unittest.main()

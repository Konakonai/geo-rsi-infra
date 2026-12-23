#!/usr/bin/env python3
"""Clean-checkout unit & integrity tests for `scripts/audit_review2_remediation.py`."""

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

from scripts import audit_review2_remediation as r2  # noqa: E402

REPORT_PATH = REPO_ROOT / r2.DEFAULT_OUT_REL


class TestAuditReview2Remediation(unittest.TestCase):
    def test_report_integrity_sanitization_and_findings(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(rep["schema_version"], r2.SCHEMA_VERSION)
        self.assertTrue(r2.verify_report_sha256(rep))
        self.assertEqual(r2.check_sanitized(rep), [])

        # Issue 2: opposite-sign family split inside invoked_ok_consumed
        s1 = rep["section_1_issue2_self_compile_descriptive_split"]["invoked_ok_consumed_by_family"]
        self.assertEqual(s1["pooled_R_Nv2_S"]["n"], 119)
        self.assertEqual(s1["N_v2"]["n"], 39)
        self.assertEqual(s1["R_plus_S"]["n"], 80)
        self.assertGreater(s1["N_v2"]["strict_itt"]["delta_pp"], 0.0)
        self.assertLess(s1["R_plus_S"]["strict_itt"]["delta_pp"], 0.0)

        # Issue 3: per-model break-even opposite signs (qwen4 fails parity, gemma4 passes)
        pm = rep["section_2_issue3_per_model_breakeven_and_order"]["per_model_breakeven"]["strict_itt_in_budget"]
        self.assertFalse(pm["qwen4"]["breakeven_reuse_k"]["parity_gate_met"])
        self.assertEqual(pm["qwen4"]["breakeven_reuse_k"]["parity_gated_k_tokens"], "never_breaks_even")
        self.assertTrue(pm["gemma4"]["breakeven_reuse_k"]["parity_gate_met"])
        self.assertIsInstance(pm["gemma4"]["breakeven_reuse_k"]["parity_gated_k_tokens"], int)

        # Issue 4: N-v2 tool_F - a7_H 95% CI strictly below zero & tool output scope matrix complete
        s3 = rep["section_3_issue4_tool_F_vs_a7_H_and_output_scope"]
        nv2_ci = s3["tool_F_minus_a7_H_summary"]["strict_itt_in_budget"]["n_v2_standalone_satterthwaite_pp"]["ci95_satterthwaite_t_pp"]
        self.assertLess(nv2_ci[1], 0.0)
        mat = s3["tool_abstraction_output_scope_matrix"]
        self.assertEqual(len(mat["reference_a7_H_3_tools"]), 3)
        self.assertEqual(len(mat["frontier_tool_F_9_tools"]), 9)
        self.assertEqual(len(mat["self_compile_18_tools"]), 18)
        for row in mat["frontier_tool_F_9_tools"]:
            if row["family"] == "N":
                self.assertFalse(row["pre_expands_turn_graph"])

    def test_verify_only_clean_checkout_zero_runs(self) -> None:
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="test_review2_remed_") as td:
            tmp_root = Path(td)
            needed = list(rep["source_artifacts_sha256"].keys()) + [r2.DEFAULT_OUT_REL.as_posix()]
            for rel in needed:
                src = REPO_ROOT / rel
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            self.assertFalse((tmp_root / "runs").exists())

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "scripts/audit_review2_remediation.py"),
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

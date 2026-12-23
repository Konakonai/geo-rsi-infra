#!/usr/bin/env python3
"""Clean-checkout unit tests for `scripts/export_p3_n_v2_public_records.py` (zero `runs/` dependency)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import export_p3_n_v2_public_records as ep_nv2  # noqa: E402


class TestExportP3NV2PublicRecords(unittest.TestCase):
    def test_verify_only_in_clean_results_only_tempdir(self) -> None:
        """Verify bit-for-bit reconstruction with ZERO `runs/` directory present."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(REPO_ROOT / "results" / "rq2_p3_n_v2", root / "rq2_p3_n_v2")
            shutil.copytree(REPO_ROOT / "results" / "rq2_p3", root / "rq2_p3")
            shutil.copy2(
                REPO_ROOT / "results" / "review_remediation_report.json",
                root / "review_remediation_report.json",
            )
            res = ep_nv2.verify_p3_n_v2_public(
                out_dir=root / "rq2_p3_n_v2",
                v1_dir=root / "rq2_p3",
                review_report_path=root / "review_remediation_report.json",
            )
            self.assertTrue(res["verified"])
            self.assertEqual(res["n_rows"], 480)
            self.assertEqual(res["n_files_verified"], 8)

    def test_no_host_paths_or_misleading_human_audit_claims(self) -> None:
        out_dir = REPO_ROOT / "results" / "rq2_p3_n_v2"
        for fp in sorted(out_dir.glob("*.json")):
            txt = fp.read_text(encoding="utf-8")
            for bad in ("/home/", "/tmp/", "/nix/store/", "sk-geo-"):
                self.assertNotIn(bad, txt, f"Forbidden string {bad!r} in {fp.name}")
        q33 = json.loads((out_dir / "clause_branch_audit_n_v2_9.json").read_text(encoding="utf-8"))
        self.assertEqual(q33["n_pairs"], 9)
        self.assertTrue(q33["all_clean_for_p3"])
        self.assertFalse(q33["auditor_provenance"]["is_human_annotation"])

    def test_composite_uses_clean_n_v2_and_preserves_v1_archive(self) -> None:
        comp = json.loads(
            (REPO_ROOT / "results" / "rq2_p3_n_v2" / "p3_v1_2_composite_report.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(comp["n_runs"], 1440)
        self.assertEqual(comp["n_tasks"], 120)
        self.assertEqual(comp["primary_endpoint_convention"], "strict_itt_in_budget")
        self.assertEqual(comp["tool_self_compile_paired_vs_a5_H"]["total_runs"], 240)
        stand = json.loads(
            (REPO_ROOT / "results" / "rq2_p3_n_v2" / "p3_n_v2_standalone_report.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(stand["invocation_v2_summary"]["prose_false_positives_require_subcmds_true"], 0)
        self.assertEqual(stand["invocation_v2_summary"]["prose_false_positives_require_subcmds_false"], 0)


if __name__ == "__main__":
    unittest.main()

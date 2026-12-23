#!/usr/bin/env python3
"""Unit and clean-checkout integration tests for `scripts/export_p3_public_records.py`."""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import export_p3_public_records as exp3  # noqa: E402
from benchmarks.score_p2b_adoption import verify_report  # noqa: E402


class TestP3SanitizerAndNormalization(unittest.TestCase):
    def test_sanitizer_rejects_host_paths_and_secrets(self) -> None:
        bad_payloads = [
            {"p": "/home/user/repo/runs/rq2_p3_eval/x.json"},
            {"p": "/Users/dev/project/file.json"},
            {"p": "/root/.local/data"},
            {"p": "/tmp/work/out.json"},
            {"p": "/var/tmp/log.txt"},
            {"p": "/nix/store/00000000000000000000000000000000-python3/bin/python"},
            {"k": "sk-proj-1234567890abcdef"},
            {"k": "AIzaSyDummyKey1234567890"},
            {"k": "Bearer eyJhbGciOiJIUzI1NiJ9.payload"},
            {"api_key": "redacted"},
        ]
        for payload in bad_payloads:
            self.assertTrue(exp3.scan_forbidden_strings(payload), f"Expected violation for {payload!r}")
            with self.assertRaises(ValueError):
                exp3.assert_sanitized(payload, context="unit_test")

    def test_normalize_rejects_leaked_row(self) -> None:
        row = {k: 0 for k in exp3.REQUIRED_P3_ROW_FIELDS}
        row.update(
            {
                "case": "rq2_r_001_vie_h1",
                "family": "R",
                "profile": "qwen4",
                "model": "qwen4-35b-a3b",
                "p3_arm": "tool_F",
                "termination": "final",
                "pass": True,
                "leaked": True,
            }
        )
        with self.assertRaises(ValueError):
            exp3.normalize_p3_public_records(
                {"R": {"qwen4": {"tool_F": {"rq2_r_001_vie_h1": row}}}},
                families=("R",),
                profiles=("qwen4",),
                arms=("tool_F",),
                expected_rows=1,
            )

    def test_sanitize_artifacts_manifest_strips_host_paths(self) -> None:
        raw = {
            "schema_version": "p3-artifacts-v1",
            "families": ["R"],
            "artifact_ids": ["art_0"],
            "frontier_order_schedule": {"R": ["text_first"]},
            "frontier": {
                "R": {
                    "art_0": {
                        "model": "gemini-4-neon",
                        "generation_order": "text_first",
                        "selected_round": 1,
                        "rounds_used": 1,
                        "authoring_tokens": {"prompt_tokens": 100, "completion_tokens": 50},
                        "est_cost_usd": 1.0,
                        "wall_seconds": 10.0,
                        "tool_F": {
                            "artifact_path": "/home/secret/runs/rq2_p3_artifacts/frontier/R/art_0/tool_F_artifact.py",
                            "artifact_sha256": "abc",
                            "gate2_passed": True,
                            "usable_tool": True,
                        },
                        "text_F": {
                            "artifact_path": "/home/secret/runs/rq2_p3_artifacts/frontier/R/art_0/text_F_capsule.txt",
                            "artifact_sha256": "def",
                            "word_count": 200,
                            "soft_word_cap": 300,
                            "exceeds_soft_word_cap": False,
                        },
                    }
                }
            },
            "tool_SelfCompile": {},
            "text_SelfRefine": {},
        }
        clean = exp3.sanitize_artifacts_manifest_for_public(raw)
        self.assertEqual(exp3.scan_forbidden_strings(clean), [])
        self.assertNotIn("artifact_path", clean["frontier"]["R"]["art_0"]["tool_F"])
        self.assertNotIn("artifact_path", clean["frontier"]["R"]["art_0"]["text_F"])


class TestP3CleanCheckoutVerification(unittest.TestCase):
    def _build_clean_checkout(self, tmp_root: Path) -> Path:
        """Copy ONLY committed `results/rq2_p3/` (ZERO `runs/`, ZERO `.work/`, ZERO `benchmarks/`)."""
        shutil.copytree(REPO_ROOT / "results/rq2_p3", tmp_root / "results/rq2_p3")
        self.assertFalse((tmp_root / "runs").exists())
        self.assertFalse((tmp_root / ".work").exists())
        self.assertFalse((tmp_root / "benchmarks").exists())
        return tmp_root

    def test_verify_only_in_clean_tempdir_zero_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_root = self._build_clean_checkout(Path(td))
            summary = exp3.verify_p3_public(
                repo_root=clean_root,
                out_dir=clean_root / "results/rq2_p3",
            )
            self.assertTrue(summary["verified"])
            self.assertEqual(summary["n_rows"], 1440)
            self.assertEqual(summary["n_files_verified"], 9)
            self.assertEqual(summary["strict_itt_affected_rows"], 8)
            self.assertEqual(summary["sessions_completed"], 45)
            self.assertEqual(summary["q3_3_pairs"], 27)
            self.assertEqual(summary["v2_active_scanned"], 720)
            self.assertEqual(summary["v2_prose_scanned"], 720)
            self.assertEqual(summary["v2_prose_fps"], 0)

            rc = exp3.main(["--repo-root", str(clean_root), "--verify-only"])
            self.assertEqual(rc, 0)

    def test_verify_fails_closed_on_tampered_public_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_root = self._build_clean_checkout(Path(td))
            rec_path = clean_root / "results/rq2_p3/p3_public_records.json"
            recs = json.loads(rec_path.read_text(encoding="utf-8"))
            cid = sorted(recs["R"]["qwen4"]["tool_F"].keys())[0]
            recs["R"]["qwen4"]["tool_F"][cid]["pass"] = not recs["R"]["qwen4"]["tool_F"][cid]["pass"]
            rec_path.write_text(json.dumps(recs), encoding="utf-8")
            with self.assertRaises(ValueError):
                exp3.verify_p3_public(
                    repo_root=clean_root,
                    out_dir=clean_root / "results/rq2_p3",
                )

    def test_committed_artifacts_invariants_and_breakeven_accuracy_gates(self) -> None:
        out_dir = REPO_ROOT / "results/rq2_p3"
        man = json.loads((out_dir / "p3_public_manifest.json").read_text(encoding="utf-8"))
        strict = json.loads((out_dir / "p3_report_strict_itt.json").read_text(encoding="utf-8"))
        mat = json.loads((out_dir / "p3_self_authoring_matrix_final.json").read_text(encoding="utf-8"))
        inv = json.loads((out_dir / "p3_invocation_v2_summary.json").read_text(encoding="utf-8"))
        q33 = json.loads((out_dir / "clause_branch_audit_completed_27.json").read_text(encoding="utf-8"))

        # All signed reports verify
        for rep in (man, strict, mat, inv, q33):
            self.assertTrue(verify_report(rep))
            self.assertEqual(exp3.scan_forbidden_strings(rep), [])

        # Manifest core metadata
        self.assertEqual(man["schema_version"], "p3-public-export-v1")
        self.assertEqual(man["n_rows"], 1440)
        self.assertEqual(man["retry_summary"]["final_transport_errors"], 0)
        self.assertEqual(man["final_missingness_summary"]["overall"]["total"], 1440)

        # Strict-ITT affected rows exact count & Q3-9 usable_tool_yield preservation
        self.assertEqual(strict["n_rows_checked"], 1440)
        self.assertEqual(strict["n_affected_rows"], 8)
        self.assertEqual(strict["affected_by_termination"], {"max_steps": 5, "wall_timeout": 3})
        self.assertTrue(strict["decision_comparison"]["usable_tool_yield_unchanged"])

        # 45/45 authoring matrix & 27/27 Q3-3 audit
        self.assertEqual(mat["sessions_summary"]["completed_sessions"], 45)
        self.assertEqual(mat["sessions_summary"]["pending_sessions"], 0)
        self.assertEqual(len(mat["tool_artifacts_5signal_matrix"]), 27)
        self.assertEqual(len(mat["historical_12k_truncated_archive"]), 10)
        self.assertAlmostEqual(mat["sessions_summary"]["frontier_total_spend_usd"], 9.740153, places=6)
        self.assertEqual(q33["n_pairs"], 27)

        # v2 invocation 0 prose FPs & exhaustive 240-run tool_SelfCompile 3-bucket partition
        self.assertEqual(inv["prose_false_positive_check"]["n_prose_trajectories_scanned"], 720)
        self.assertEqual(inv["prose_false_positive_check"]["false_positives_require_subcmds_true"], 0)
        self.assertEqual(inv["prose_false_positive_check"]["false_positives_require_subcmds_false"], 0)
        buckets = inv["tool_self_compile_mechanism_buckets"]
        self.assertTrue(buckets["partition_exhaustive_check"])
        b_sum = (
            buckets["bucket_1_generation_empty_failure"]["summary"]["n"]
            + buckets["bucket_2_non_empty_not_invoked_or_crashed"]["summary"]["n"]
            + buckets["bucket_3_non_empty_invoked_ok_output_utilization_vs_silent_wrong_tool_trust"]["summary"]["n"]
        )
        self.assertEqual(b_sum, 240)
        ortho = buckets["orthogonal_authoring_cli_probe_strata"]
        self.assertEqual(
            ortho["empty_0byte_artifact"]["n_artifacts"]
            + ortho["non_empty_authoring_cli_probe_failed"]["n_artifacts"]
            + ortho["non_empty_authoring_cli_probe_passed"]["n_artifacts"],
            18,
        )

        # Break-even accuracy gates: tool_SelfCompile MUST be never_breaks_even pooled vs both text_SelfRefine and a5_H
        be = man["p3_breakeven_reuse_analysis"]
        self.assertAlmostEqual(be["frontier_spend_accounting"]["frontier_ledger_total_usd"], 9.740153, places=6)
        pooled_cmp = be["scopes"]["pooled"]["comparisons"]
        for key in ("tool_SelfCompile_vs_text_SelfRefine", "tool_SelfCompile_vs_a5_H"):
            blk = pooled_cmp[key]
            self.assertFalse(blk["accuracy"]["gates"]["strict_itt_parity_ge_baseline"])
            self.assertFalse(blk["accuracy"]["gates"]["strict_itt_ni_7p5pp"])
            self.assertIsNone(blk["strict_itt_parity_gate"]["completion_tokens"]["breakeven_k"])
            self.assertEqual(blk["strict_itt_parity_gate"]["completion_tokens"]["status"], "never_breaks_even")
            self.assertIsNone(blk["strict_itt_parity_gate"]["wall_seconds"]["breakeven_k"])

        # Pooled tool_F vs text_F meets accuracy parity & breaks even cleanly
        tf_pool = pooled_cmp["tool_F_vs_text_F_conservative_full_frontier_premium"]
        self.assertTrue(tf_pool["accuracy"]["gates"]["strict_itt_parity_ge_baseline"])
        self.assertEqual(tf_pool["strict_itt_parity_gate"]["completion_tokens"]["status"], "breaks_even")
        self.assertEqual(tf_pool["strict_itt_parity_gate"]["completion_tokens"]["breakeven_k"], 155)
        self.assertEqual(tf_pool["strict_itt_parity_gate"]["wall_seconds"]["breakeven_k"], 1573)

        # Family R tool_F vs text_F fails accuracy gate (-15pp) -> never_breaks_even
        tf_r = be["scopes"]["R"]["comparisons"]["tool_F_vs_text_F_conservative_full_frontier_premium"]
        self.assertFalse(tf_r["accuracy"]["gates"]["strict_itt_ni_7p5pp"])
        self.assertEqual(tf_r["strict_itt_ni_7p5pp_gate"]["completion_tokens"]["status"], "never_breaks_even")

        # Family N and S tool_F vs text_F pass accuracy parity & break even
        for fam in ("N", "S"):
            tf_f = be["scopes"][fam]["comparisons"]["tool_F_vs_text_F_conservative_full_frontier_premium"]
            self.assertTrue(tf_f["accuracy"]["gates"]["strict_itt_parity_ge_baseline"])
            self.assertEqual(tf_f["strict_itt_parity_gate"]["completion_tokens"]["status"], "breaks_even")
            self.assertGreater(tf_f["strict_itt_parity_gate"]["completion_tokens"]["breakeven_k"], 0)


if __name__ == "__main__":
    unittest.main()

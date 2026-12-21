#!/usr/bin/env python3
"""Unit and clean-checkout integration tests for `scripts/export_p2b_public_records.py` (A6)."""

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

import export_p2b_public_records as exp  # noqa: E402
from benchmarks.score_p2b_adoption import verify_report  # noqa: E402


class TestSanitizerAndPaths(unittest.TestCase):
    def test_rejects_host_paths_and_secrets(self) -> None:
        bad_payloads = [
            {"path": "/home/alice/repo/runs/foo.json"},
            {"path": "/Users/bob/project/data"},
            {"path": "/root/.cache/file"},
            {"path": "/tmp/scratch/out.json"},
            {"path": "/var/log/server.log"},
            {"path": "/nix/store/abcdef1234567890-python3/bin/python"},
            {"nested": ["ok", {"secret": "sk-proj-1234567890abcdef"}]},
            {"token": "AIzaSyDummyKey1234567890"},
            {"auth": "Bearer eyJhbGciOiJIUzI1NiJ9.payload"},
            {"config": {"api_key": "anything"}},
            {"/home/evil/key": "safe_value"},
        ]
        for payload in bad_payloads:
            hits = exp.scan_forbidden_strings(payload)
            self.assertTrue(hits, f"Expected violation for {payload!r}")
            with self.assertRaises(ValueError):
                exp.assert_sanitized(payload, context="unit_test")

    def test_allows_clean_repo_relative_and_benign_strings(self) -> None:
        clean = {
            "records_path": "results/p2b_pilot/p2b_pilot_public_records.json",
            "case": "p2b_flood_024_hel",
            "note": "task-01 mask-bit disk-io ok /work/tools/gauge_datum.py",
            "counts": [0, 12, 50, 360, 1300],
        }
        self.assertEqual(exp.scan_forbidden_strings(clean), [])
        exp.assert_sanitized(clean, context="unit_test_clean")

    def test_relativize_or_reject_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            sub = root / "results/p2b_pilot/file.json"
            sub.parent.mkdir(parents=True)
            sub.write_text("{}\n", encoding="utf-8")
            self.assertEqual(
                exp.relativize_or_reject_path(sub, root),
                "results/p2b_pilot/file.json",
            )
            outside = Path(td) / "outside.json"
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                exp.relativize_or_reject_path(outside, root)

    def test_normalize_rejects_leaked_row(self) -> None:
        row = {k: 0 for k in exp.REQUIRED_ROW_FIELDS}
        row.update(
            {
                "case": "c1",
                "family": "F",
                "profile": "qwen4",
                "arm": "a7_active",
                "city": "vienna",
                "termination": "final",
                "leaked": True,
                "pass": True,
            }
        )
        with self.assertRaises(ValueError):
            exp.normalize_public_records(
                {"F": {"qwen4": {"a7_active": {"c1": row}}}},
                families=["F"],
                profiles=("qwen4",),
                expected_rows=1,
            )


class TestRetryScannerSynthetic(unittest.TestCase):
    def test_scan_retry_history_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            retry_dir = root / "gemma4/F/a7_active/p2b_flood_033_mel.transport_retry_0"
            final_dir = root / "gemma4/F/a7_active/p2b_flood_033_mel"
            retry_dir.mkdir(parents=True)
            final_dir.mkdir(parents=True)
            (retry_dir / "result.json").write_text(
                json.dumps(
                    {
                        "termination": "transport_error",
                        "llm_turns": 6,
                        "completion_tokens": 1835,
                        "seconds": 53.3,
                    }
                ),
                encoding="utf-8",
            )
            (final_dir / "result.json").write_text(
                json.dumps({"termination": "final", "llm_turns": 4}),
                encoding="utf-8",
            )
            entries = exp.scan_retry_history([root])
            self.assertEqual(len(entries), 1)
            self.assertEqual(
                entries[0],
                {
                    "profile": "gemma4",
                    "family": "F",
                    "arm": "a7_active",
                    "case": "p2b_flood_033_mel",
                    "retry_index": 0,
                    "termination": "transport_error",
                    "llm_turns": 6,
                    "completion_tokens": 1835,
                    "seconds": 53.3,
                    "final_attempt_termination": "final",
                },
            )


class TestCleanCheckoutVerification(unittest.TestCase):
    def _build_clean_checkout(self, tmp_root: Path) -> Path:
        """Copy ONLY committed results/ + tools_rq2/ + benchmarks/gen_p2b_families.py (ZERO runs/, ZERO benchmarks/rq2_p2b_*)."""
        for rel_dir in (
            "results/p2b_adoption",
            "results/p2b_pilot",
            "results/rq2_p2b_confirmatory",
            "tools_rq2",
        ):
            shutil.copytree(REPO_ROOT / rel_dir, tmp_root / rel_dir)
        (tmp_root / "benchmarks").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            REPO_ROOT / "benchmarks/gen_p2b_families.py",
            tmp_root / "benchmarks/gen_p2b_families.py",
        )
        self.assertFalse((tmp_root / "runs").exists())
        self.assertFalse((tmp_root / "benchmarks/rq2_p2b_pilot").exists())
        self.assertFalse((tmp_root / "benchmarks/rq2_p2b_confirmatory").exists())
        return tmp_root

    def test_verify_only_in_clean_tempdir_without_runs_or_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_root = self._build_clean_checkout(Path(td))
            summary = exp.verify_p2b_public(
                repo_root=clean_root,
                pilot_out_dir=clean_root / "results/p2b_pilot",
                conf_out_dir=clean_root / "results/rq2_p2b_confirmatory",
                labels_path=clean_root / "results/p2b_adoption/labels.json",
            )
            self.assertTrue(summary["verified"])
            self.assertEqual(summary["pilot_rows"], 360)
            self.assertEqual(summary["pilot_qualified_families"], ["P", "F", "H"])
            self.assertEqual(summary["pilot_retries"], 0)
            self.assertEqual(summary["confirmatory_rows"], 1300)
            self.assertEqual(summary["confirmatory_run_families"], ["P", "F", "H"])
            self.assertEqual(summary["confirmatory_retries"], 7)
            self.assertEqual(summary["confirmatory_final_transport_errors"], 0)

            # CLI --verify-only also succeeds in the clean tempdir
            rc = exp.main(["--repo-root", str(clean_root), "--verify-only"])
            self.assertEqual(rc, 0)

    def test_verify_fails_closed_on_tampered_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_root = self._build_clean_checkout(Path(td))
            rec_path = clean_root / "results/p2b_pilot/p2b_pilot_public_records.json"
            recs = json.loads(rec_path.read_text(encoding="utf-8"))
            recs["H"]["qwen4"]["a5_passive_ksys"]["p2b_hydro_003_ber"]["pass"] = False
            rec_path.write_text(json.dumps(recs), encoding="utf-8")
            with self.assertRaises(ValueError):
                exp.verify_p2b_public(
                    repo_root=clean_root,
                    pilot_out_dir=clean_root / "results/p2b_pilot",
                    conf_out_dir=clean_root / "results/rq2_p2b_confirmatory",
                    labels_path=clean_root / "results/p2b_adoption/labels.json",
                )

    def test_committed_manifests_retry_ledger_and_no_truth_answers(self) -> None:
        pilot_man = json.loads(
            (REPO_ROOT / "results/p2b_pilot/p2b_pilot_public_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        conf_man = json.loads(
            (
                REPO_ROOT / "results/rq2_p2b_confirmatory/p2b_confirmatory_public_manifest.json"
            ).read_text(encoding="utf-8")
        )
        self.assertTrue(verify_report(pilot_man))
        self.assertTrue(verify_report(conf_man))
        self.assertEqual(pilot_man["schema_version"], "p2b-public-export-v1")
        self.assertEqual(conf_man["schema_version"], "p2b-public-export-v1")

        # Zero pilot retries
        self.assertEqual(pilot_man["retry_history"], [])
        self.assertEqual(pilot_man["retry_summary"]["n_retries"], 0)
        self.assertEqual(pilot_man["retry_summary"]["final_transport_errors"], 0)

        # Exact 7 gemma4/F confirmatory .transport_retry_0 entries + 0 final transport_error
        self.assertEqual(len(conf_man["retry_history"]), 7)
        self.assertEqual(conf_man["retry_summary"]["final_transport_errors"], 0)
        got_keys = [
            (e["profile"], e["family"], e["arm"], e["case"], e["retry_index"])
            for e in conf_man["retry_history"]
        ]
        expected_keys = [
            ("gemma4", "F", "a4_inspect", "p2b_flood_024_hel", 0),
            ("gemma4", "F", "a5_passive_ksys", "p2b_flood_024_hel", 0),
            ("gemma4", "F", "a5_passive_ksys", "p2b_flood_037_mel", 0),
            ("gemma4", "F", "a5_passive_ksys", "p2b_flood_040_hel", 0),
            ("gemma4", "F", "a7_active", "p2b_flood_033_mel", 0),
            ("gemma4", "F", "a7_tf", "p2b_flood_024_hel", 0),
            ("gemma4", "F", "a7_tf", "p2b_flood_033_mel", 0),
        ]
        self.assertEqual(got_keys, expected_keys)
        self.assertTrue(all(e["termination"] == "transport_error" for e in conf_man["retry_history"]))
        self.assertTrue(
            all(e["final_attempt_termination"] == "final" for e in conf_man["retry_history"])
        )

        # Fixture validation contains only counts/booleans/keys, never truth answers
        for fam, entry in pilot_man["fixture_validation_by_family"].items():
            self.assertEqual(
                set(entry.keys()),
                {"valid_key", "fixture_rc0_count", "n_cases", "fixture_rc0_rate"},
            )
            self.assertEqual(entry["fixture_rc0_count"], 12)
            self.assertEqual(entry["n_cases"], 12)
            self.assertEqual(entry["fixture_rc0_rate"], 1.0)

        # Verify bit-for-bit clean-checkout reconstruction against repo
        summary = exp.verify_p2b_public(
            repo_root=REPO_ROOT,
            pilot_out_dir=REPO_ROOT / "results/p2b_pilot",
            conf_out_dir=REPO_ROOT / "results/rq2_p2b_confirmatory",
            labels_path=REPO_ROOT / "results/p2b_adoption/labels.json",
        )
        self.assertTrue(summary["verified"])


if __name__ == "__main__":
    unittest.main()

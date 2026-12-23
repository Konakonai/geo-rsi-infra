#!/usr/bin/env python3
"""Pure-stdlib unit & clean-checkout verification tests for `scripts/verify_reference_solutions_independent.py` (A5)."""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import verify_reference_solutions_independent as vref  # noqa: E402


class TestZeroSharedCodeGuards(unittest.TestCase):
    def test_ast_guard_passes_on_real_verifier_script(self) -> None:
        script_path = REPO_ROOT / "scripts/verify_reference_solutions_independent.py"
        res = vref.audit_source_ast_zero_forbidden_imports(script_path)
        self.assertTrue(res["ast_audit_passed"])
        self.assertEqual(res["violations"], [])

    def test_ast_guard_fails_closed_on_forbidden_imports(self) -> None:
        bad_snippets = [
            "import tools_rq2.radiometry\n",
            "from tools_rq2 import osm_graph\n",
            "from benchmarks.gen_rq2_rns import solve_n\n",
            "def helper():\n    import gtfs_service\n",
            "import rq2_runner\n",
            "from eval_kernel import run\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, code in enumerate(bad_snippets):
                p = Path(td) / f"bad_{idx}.py"
                p.write_text(code, encoding="utf-8")
                with self.assertRaises(AssertionError, msg=f"Failed to reject: {code!r}"):
                    vref.audit_source_ast_zero_forbidden_imports(p)

    def test_runtime_sys_modules_clean(self) -> None:
        res = vref.assert_runtime_sys_modules_clean()
        self.assertTrue(res["runtime_sys_modules_clean"])
        self.assertEqual(res["violations"], [])


class TestPureStdlibCleanRoomHelpers(unittest.TestCase):
    def test_gtfs_service_day_anchor_handles_dst_spring_forward(self) -> None:
        # Europe/Vienna springs forward on 2024-03-31 (02:00 CET -> 03:00 CEST, UTC+2 at noon)
        # Local noon is 2024-03-31 12:00+02:00 = 10:00Z; noon - 12h = 2024-03-30 22:00:00Z
        tz = ZoneInfo("Europe/Vienna")
        anchor = vref._gtfs_service_day_anchor_ts(dt.date(2024, 3, 31), tz)
        expected = dt.datetime(2024, 3, 30, 22, 0, 0, tzinfo=dt.timezone.utc).timestamp()
        self.assertEqual(anchor, expected)

    def test_gtfs_hms_over_24_hours(self) -> None:
        self.assertEqual(vref._parse_gtfs_hms_to_secs("25:30:15"), 25 * 3600 + 30 * 60 + 15)

    def test_compare_against_truth_flat_and_nested_and_nulls(self) -> None:
        truth = {
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "n_clear_acq": {"type": "abs", "value": 0.1},
                    "ndvi_p50": {"type": "abs", "value": 0.015},
                },
            },
            "answer": {
                "Z01": {"n_clear_acq": 5, "ndvi_p50": 0.545},
                "Z02": {"n_clear_acq": 0, "ndvi_p50": None},
            },
        }
        good = {
            "Z01": {"n_clear_acq": 5, "ndvi_p50": 0.546},
            "Z02": {"n_clear_acq": 0, "ndvi_p50": None},
        }
        res_ok = vref.compare_against_truth(truth, good)
        self.assertTrue(res_ok["pass"])
        self.assertAlmostEqual(res_ok["max_abs_diff"], 0.001, places=6)

        bad = {
            "Z01": {"n_clear_acq": 5, "ndvi_p50": 0.580},
            "Z02": {"n_clear_acq": 0, "ndvi_p50": 0.1},
        }
        res_bad = vref.compare_against_truth(truth, bad)
        self.assertFalse(res_bad["pass"])
        self.assertEqual(res_bad["values_over_tol"], 1)
        self.assertEqual(res_bad["null_mismatch"], 1)

    def test_solve_s_input_synthetic_end_to_end_pure_stdlib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input"
            feed = inp / "data/feeds/op_test"
            feed.mkdir(parents=True)
            (inp / "prompt.md").write_text(
                "Count departures in UTC half-open interval `[2024-03-30T23:00:00Z, 2024-03-31T01:30:00Z)`.\n",
                encoding="utf-8",
            )
            (inp / "data/hub_crosswalk.csv").write_text(
                "hub_id,feed_id,stop_id\nHUB_A,op_test,S1\n",
                encoding="utf-8",
            )
            (feed / "agency.txt").write_text(
                "agency_id,agency_name,agency_url,agency_timezone\nA1,Test,https://x.example,Europe/Vienna\n",
                encoding="utf-8",
            )
            # Active on Saturday 2024-03-30 (prev day overnight 24:30:00 = 2024-03-30T23:30:00Z)
            (feed / "calendar.txt").write_text(
                "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "SAT,0,0,0,0,0,1,0,20240101,20241231\n",
                encoding="utf-8",
            )
            (feed / "trips.txt").write_text(
                "route_id,service_id,trip_id\nR1,SAT,T_OVERNIGHT\n",
                encoding="utf-8",
            )
            (feed / "stop_times.txt").write_text(
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                "T_OVERNIGHT,24:30:00,24:30:00,S1,1\n"
                "T_OVERNIGHT,24:45:00,24:45:00,S2,2\n",
                encoding="utf-8",
            )
            ans = vref.solve_s_input(inp)
            self.assertEqual(ans, {"HUB_A": 1})


class TestCommittedVerificationReport(unittest.TestCase):
    def test_verify_existing_committed_report(self) -> None:
        report_path = REPO_ROOT / "results/independent_reference_verification.json"
        rep = vref.verify_existing_report(report_path)

        self.assertTrue(vref.verify_report_sha256(rep))
        # Also confirm canonical digest matches score_p2b_adoption.verify_report spec directly
        import hashlib
        body = {k: v for k, v in rep.items() if k != "report_sha256"}
        canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(canon).hexdigest(), rep["report_sha256"])
        self.assertTrue(rep["zero_shared_code_guard"]["zero_tool_imports_verified"])
        self.assertEqual(rep["summary"]["total_tasks"], 380)
        self.assertEqual(rep["summary"]["total_passed"], 380)
        self.assertEqual(rep["summary"]["total_failed"], 0)
        self.assertEqual(rep["summary"]["by_group"]["Stage6_R"]["n_passed"], 100)
        self.assertEqual(rep["summary"]["by_group"]["Stage6_N"]["n_passed"], 100)
        self.assertEqual(rep["summary"]["by_group"]["Stage6_S"]["n_passed"], 100)
        self.assertEqual(rep["summary"]["by_group"]["P2a_R"]["n_passed"], 80)

        # Confirm zero raw truth answers embedded in per_case entries
        for row in rep["per_case"]:
            self.assertNotIn("answer", row)
            self.assertNotIn("truth", row)
            self.assertTrue(row["pass"])

    def test_cli_verify_existing_exits_zero(self) -> None:
        rc = vref.main(["--verify-existing"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

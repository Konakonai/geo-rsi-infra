#!/usr/bin/env python3
"""Tests for `scripts/audit_transit_equivalent_origins.py`. No task folders are needed."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_transit_equivalent_origins as audit  # noqa: E402

DETOURS = ("window_start_floored", "next_midnight_minus_24h")


class TestRoutes(unittest.TestCase):
    def _origins(self, service_date: str, zone: str) -> dict[str, list[datetime]]:
        """Time origin of the service day and of the day before it, by route."""
        tz, day = ZoneInfo(zone), datetime.strptime(service_date, "%Y%m%d")
        start = audit.to_utc_gtfs(day, 0, tz) + timedelta(minutes=42)
        return {
            name: [rule(d, 0, tz) for d in (day, day - audit.DAY)]
            for name, rule in audit.routes(service_date, start).items()
        }

    def test_detours_reach_the_origin_and_mistakes_do_not(self) -> None:
        for date, zone in (
            ("20290325", "Europe/Vienna"), ("20291028", "Europe/Helsinki"),
            ("20321003", "Australia/Melbourne"),
        ):
            origins = self._origins(date, zone)
            for name in DETOURS:
                self.assertEqual(origins[name], origins["gtfs_rule"], (date, name))
            for name in ("wall_clock", "local_midnight"):
                self.assertNotEqual(origins[name][0], origins["gtfs_rule"][0], (date, name))

    def test_all_routes_agree_without_a_clock_change(self) -> None:
        origins = self._origins("20290318", "Europe/Berlin")
        for name in audit.ROUTES:
            self.assertEqual(origins[name], origins["gtfs_rule"], name)

    def test_floored_window_start_fails_once_the_window_opens_an_hour_late(self) -> None:
        tz, day = ZoneInfo("Europe/Vienna"), datetime(2029, 3, 25)
        start = audit.to_utc_gtfs(day, 0, tz) + timedelta(minutes=61)
        self.assertNotEqual(audit.window_start_floored("20290325", start)(day, 0, tz), audit.to_utc_gtfs(day, 0, tz))


class TestStoredReport(unittest.TestCase):
    def setUp(self) -> None:
        self.stored = json.loads((REPO_ROOT / audit.REPORT_REL).read_text(encoding="utf-8"))

    def test_report_verifies_and_holds_the_quoted_numbers(self) -> None:
        self.assertEqual(audit.verify(REPO_ROOT), [])
        solved = self.stored["tasks_solved"]
        for name in ("gtfs_rule", *DETOURS):
            self.assertEqual((solved["active"][name], solved["twin"][name]), (32, 32), name)
        for name in ("wall_clock", "local_midnight"):
            self.assertEqual((solved["active"][name], solved["twin"][name]), (0, 32), name)
        self.assertEqual(
            self.stored["runs_searched_for_a_detour"],
            {"runs_in_study": 576, "searched": 320, "searched_families": ["S"], "found": 0},
        )

    def test_runs_without_the_field_do_not_count_as_searched(self) -> None:
        records = [{"family": "S", "equivalent_origins": ["window_start_floored"]}, {"family": "N"}]
        got = audit.build_report(copy.deepcopy(self.stored["task_table"]), records)["runs_searched_for_a_detour"]
        self.assertEqual((got["runs_in_study"], got["searched"], got["found"]), (2, 1, 1))


if __name__ == "__main__":
    unittest.main()

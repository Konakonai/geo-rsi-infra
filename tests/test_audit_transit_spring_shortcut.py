#!/usr/bin/env python3
"""Tests for `scripts/audit_transit_spring_shortcut.py`. No generated task folders are needed."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_transit_spring_shortcut as audit  # noqa: E402

VIENNA = ZoneInfo("Europe/Vienna")
SPRING = datetime(2026, 3, 29)  # clocks jump from 02:00 to 03:00
AUTUMN = datetime(2026, 10, 25)
PLAIN = datetime(2026, 6, 10)


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TestClockRules(unittest.TestCase):
    def test_rules_agree_without_a_clock_change(self) -> None:
        for seconds in (0, 9000, 90000):
            self.assertEqual(
                audit.to_utc_gtfs(PLAIN, seconds, VIENNA), audit.to_utc_wall_clock(PLAIN, seconds, VIENNA)
            )

    def test_rules_differ_by_one_hour_only_before_the_jump(self) -> None:
        def gap(day: datetime, seconds: int) -> timedelta:
            return audit.to_utc_wall_clock(day, seconds, VIENNA) - audit.to_utc_gtfs(day, seconds, VIENNA)

        self.assertEqual(gap(SPRING, 3600), timedelta(hours=1))
        self.assertEqual(gap(SPRING, 3 * 3600), timedelta(0))
        self.assertEqual(gap(AUTUMN, 3600), timedelta(hours=-1))
        self.assertEqual(gap(AUTUMN, 4 * 3600), timedelta(0))

    def test_skipped_readings_depend_on_the_offset(self) -> None:
        half_past_two = 9000
        before = audit.to_utc_wall_clock(SPRING, half_past_two, VIENNA, fold=0)
        after = audit.to_utc_wall_clock(SPRING, half_past_two, VIENNA, fold=1)
        self.assertEqual(before - after, timedelta(hours=1))
        self.assertEqual(after, audit.to_utc_gtfs(SPRING, half_past_two, VIENNA))


class TestCounting(unittest.TestCase):
    def test_headways_calendar_exceptions_and_window_edge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data, feed = Path(td), Path(td) / "feeds" / "op"
            _write(data / "hub_crosswalk.csv", [{"hub_id": "H1", "feed_id": "op", "stop_id": "A"}])
            _write(feed / "agency.txt", [{"agency_id": "1", "agency_timezone": "Europe/Vienna"}])
            _write(feed / "calendar_dates.txt", [{"service_id": "ON", "date": "20260329", "exception_type": "1"}])
            _write(
                feed / "trips.txt",
                [{"service_id": "ON", "trip_id": "every_10"}, {"service_id": "OFF", "trip_id": "never"}],
            )
            _write(
                feed / "stop_times.txt",
                [
                    {"trip_id": t, "departure_time": at, "stop_id": stop, "stop_sequence": n}
                    for t in ("every_10", "never")
                    for at, stop, n in (("00:00:00", "A", "1"), ("00:05:00", "B", "2"))
                ],
            )
            _write(
                feed / "frequencies.txt",
                [{"trip_id": "every_10", "start_time": "00:00:00", "end_time": "01:00:00", "headway_secs": "600"}],
            )
            origin = datetime(2026, 3, 28, 22, tzinfo=timezone.utc)  # noon in summer time minus 12 hours
            window = (origin + timedelta(minutes=20), origin + timedelta(minutes=50))
            count = partial(audit.count_departures, data, "20260329", *window)
            self.assertEqual(count(audit.to_utc_gtfs), {"H1": 3})  # 00:20, 00:30, 00:40; 00:50 is outside
            self.assertEqual(count(audit.to_utc_wall_clock), {"H1": 0})


class TestStoredReport(unittest.TestCase):
    def test_matches_the_archived_records(self) -> None:
        self.assertEqual(audit.verify(REPO_ROOT), [])

    def test_headline_numbers(self) -> None:
        report = json.loads((REPO_ROOT / audit.REPORT_REL).read_text(encoding="utf-8"))
        for rows in report["task_table"].values():
            self.assertTrue(all(r["gtfs_rule_matches"] for r in rows))
        main = report["skipped_readings_use_offset_before_jump"]
        self.assertEqual(main["passes_on_clock_change_tasks"]["main_study"]["shortcut_works"]["tasks"], 15)
        self.assertEqual(report["main_study_tool_minus_text_all_tasks"]["transit"]["points"], 32.0)
        self.assertEqual(main["main_study_tool_minus_text_without_shortcut_tasks"]["transit"]["points"], 35.29)


if __name__ == "__main__":
    unittest.main()

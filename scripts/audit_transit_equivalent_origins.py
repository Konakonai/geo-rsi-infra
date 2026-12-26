#!/usr/bin/env python3
"""Do the two known detours around the GTFS rule solve the formal transit tasks of the tool-depth study?

GTFS times count from "noon minus 12 hours" of the service day. The preregistration names two other ways
to the same time origin (docs/PREREG_V3_DEPTH.md, equivalent routes for S) and tested them on burned
seeds only. This script counts all 64 formal transit tasks with them, with the rule itself and with the
two commonest mistakes, and compares each count with the reference answer:

  gtfs_rule                local noon of the service day in UTC, minus 12 hours
  window_start_floored     day D: window start rounded down to the hour in UTC;
                           day before: local midnight of the UTC date of the window start
  next_midnight_minus_24h  local midnight of the next day in UTC, minus 24 hours
  wall_clock               the time read as a clock reading on the local date (mistake)
  local_midnight           elapsed time since local midnight (mistake)

It also states how many runs were searched for the two detours: the search covers transit runs only.

  --tasks DIR     count the tasks in DIR, which holds one folder per task, and write the report. The public
                  task bank has them in `rq2_v3_depth_formal/` of `data/transit_timetables.zip`. Every file
                  is checked against results/rq2_v3_depth/instances_manifest.json first.
  --verify-only   recompute the totals from the stored task table and the archived records; needs no tasks

Standard library only. The count uses the GTFS reader of `audit_transit_spring_shortcut.py`, not the study's
generator or tools. This is a post hoc check and changes no registered score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_review_remediation import check_sanitized, finalize_report, verify_report_sha256  # noqa: E402
from scripts.audit_transit_spring_shortcut import count_departures, to_utc_gtfs, to_utc_wall_clock  # noqa: E402

SCHEMA_VERSION = "transit-equivalent-origins-audit-v1"
REPORT_REL = "results/transit_equivalent_origins_audit.json"
MANIFEST_REL = "results/rq2_v3_depth/instances_manifest.json"
RECORDS_REL = "results/rq2_v3_depth/records.json"
ROLES = ("active", "twin")
DAY = timedelta(days=1)

ToUtc = Callable[[datetime, int, ZoneInfo], datetime]


def _midnight(day: datetime, tz: ZoneInfo) -> datetime:
    return day.replace(tzinfo=tz).astimezone(timezone.utc)


def to_utc_local_midnight(day: datetime, seconds: int, tz: ZoneInfo) -> datetime:
    return _midnight(day, tz) + timedelta(seconds=seconds)


def to_utc_next_midnight(day: datetime, seconds: int, tz: ZoneInfo) -> datetime:
    return _midnight(day + DAY, tz) - DAY + timedelta(seconds=seconds)


def window_start_floored(service_date: str, start: datetime) -> ToUtc:
    """The detour that reads the time origin off the task's own UTC window."""
    service_day = datetime.strptime(service_date, "%Y%m%d")

    def to_utc(day: datetime, seconds: int, tz: ZoneInfo) -> datetime:
        if day == service_day:
            origin = start.replace(minute=0, second=0)
        else:
            origin = _midnight(datetime(start.year, start.month, start.day), tz)
        return origin + timedelta(seconds=seconds)

    return to_utc


def routes(service_date: str, start: datetime) -> dict[str, ToUtc]:
    return {
        "gtfs_rule": to_utc_gtfs,
        "window_start_floored": window_start_floored(service_date, start),
        "next_midnight_minus_24h": to_utc_next_midnight,
        "wall_clock": to_utc_wall_clock,
        "local_midnight": to_utc_local_midnight,
    }


ROUTES = tuple(routes("20290325", datetime(2029, 3, 24, 22, 42, tzinfo=timezone.utc)))


def _read(repo_root: Path, rel: str) -> Any:
    return json.loads((repo_root / rel).read_text(encoding="utf-8"))


def transit_tasks(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in manifest["instances"] if e["rq2_family"] == "S"]


def scan(tasks: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    table = []
    for item in transit_tasks(manifest):
        case = tasks / item["case"]
        for name, digest in item["files"].items():
            if hashlib.sha256((case / name).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"{item['case']}/{name} is not the file used in the study")
        start, end = (datetime.fromisoformat(x.replace("Z", "+00:00")) for x in item["window"][1:3])
        truth = json.loads((case / "hidden/truth.json").read_text(encoding="utf-8"))["answer"]
        table.append({
            "case": item["case"], "role": item["role"], "city": item["city"], "service_date": item["service_date"],
            "matches": {
                name: count_departures(case / "input/data", item["service_date"], start, end, rule) == truth
                for name, rule in routes(item["service_date"], start).items()
            },
        })
    return table


def build_report(table: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    searched = [r for r in records if r.get("equivalent_origins") is not None]
    return finalize_report({
        "schema_version": SCHEMA_VERSION,
        "status": "post hoc; no registered score is changed",
        "tasks_solved": {
            role: {
                "tasks": sum(t["role"] == role for t in table),
                **{name: sum(t["matches"][name] for t in table if t["role"] == role) for name in ROUTES},
            }
            for role in ROLES
        },
        "runs_searched_for_a_detour": {
            "runs_in_study": len(records),
            "searched": len(searched),
            "searched_families": sorted({r["family"] for r in searched}),
            "found": sum(bool(r["equivalent_origins"]) for r in searched),
        },
        "task_table": table,
    })


def verify(repo_root: Path) -> list[str]:
    stored = _read(repo_root, REPORT_REL)
    problems = check_sanitized(stored)
    if not verify_report_sha256(stored):
        problems.append("report_sha256 does not match the content")
    key = ("case", "role", "city", "service_date")
    if [[t[k] for k in key] for t in stored["task_table"]] != [
        [e[k] for k in key] for e in transit_tasks(_read(repo_root, MANIFEST_REL))
    ]:
        problems.append("the task table does not list the formal transit tasks")
    if build_report(stored["task_table"], _read(repo_root, RECORDS_REL)) != stored:
        problems.append("the totals differ from the task table or the archived records")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tasks", type=Path, metavar="DIR", help="count the tasks in DIR and write the report")
    mode.add_argument("--verify-only", action="store_true", help="check the stored report, write nothing")
    args = ap.parse_args(argv)
    if args.verify_only:
        problems = verify(REPO_ROOT)
        print("PASS" if not problems else "\n".join(f"FAIL: {p}" for p in problems))
        return 1 if problems else 0
    report = build_report(scan(args.tasks, _read(REPO_ROOT, MANIFEST_REL)), _read(REPO_ROOT, RECORDS_REL))
    (REPO_ROOT / REPORT_REL).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "task_table"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

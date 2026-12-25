#!/usr/bin/env python3
"""Which transit tasks can be passed with the wrong clock rule, and does that change the results?

GTFS times count from "noon minus 12 hours" of the service day. A common mistake is to read them as
local wall-clock time and convert to UTC at the end. On a clock-change day the two differ, so those
tasks (stratum `h3`) should catch the mistake. This script recounts every transit task of the main
study and the authorship study with both rules and lists the tasks where the wrong one still gives
the reference answer. It then repeats the tool-minus-text comparison without those tasks.

Clock readings inside the skipped spring hour do not exist, and programs differ in the offset they
give them. Python uses the offset before the jump, so that is the main reading here. The report also
covers tasks that the mistake solves under either offset.

This is a post hoc check. It changes no registered score.

  --scan          recount the tasks; needs the generated task folders under `benchmarks/`
  (default)       recompute the statistics from the stored task table and the archived records
  --verify-only   recompute the statistics and compare them with the stored report

Standard library only. The recount uses its own GTFS reader and imports nothing from `tools_rq2/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import clustered_wald_from_cells  # noqa: E402
from scripts.audit_review_remediation import (  # noqa: E402
    _pass_under_convention,
    check_sanitized,
    finalize_report,
    verify_report_sha256,
)

SCHEMA_VERSION = "transit-spring-shortcut-audit-v1"
REPORT_REL = "results/transit_spring_shortcut_audit.json"
MODELS = ("qwen4", "gemma4")
FAMILIES = ("R", "N", "S")
POOLS = {
    "main_study": "benchmarks/rq2_rns_confirmatory",
    "authorship_study": "benchmarks/rq2_p3_eval",
}
ARMS = {
    "main_study": {"text": "a5_passive_ksys", "tool": "a7_active"},
    "authorship_study": {"text": "a5_H", "tool": "a7_H"},
}
GROUPS = ("shortcut_works", "shortcut_fails")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


# --- recount one task -------------------------------------------------------------------------
def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _seconds(text: str) -> int:
    h, m, s = (int(x) for x in text.strip().split(":"))
    return h * 3600 + m * 60 + s


def _active_services(feed: Path, day: datetime) -> set[str]:
    stamp, column = day.strftime("%Y%m%d"), WEEKDAYS[day.weekday()]
    active = {
        r["service_id"]
        for r in _rows(feed / "calendar.txt")
        if r["start_date"] <= stamp <= r["end_date"] and r[column] == "1"
    }
    for r in _rows(feed / "calendar_dates.txt"):
        if r["date"] == stamp:
            (active.add if r["exception_type"] == "1" else active.discard)(r["service_id"])
    return active


def to_utc_gtfs(day: datetime, seconds: int, tz: ZoneInfo) -> datetime:
    """The GTFS rule: elapsed time since local noon minus 12 hours."""
    noon = day.replace(hour=12, tzinfo=tz).astimezone(timezone.utc)
    return noon - timedelta(hours=12) + timedelta(seconds=seconds)


def to_utc_wall_clock(day: datetime, seconds: int, tz: ZoneInfo, fold: int = 0) -> datetime:
    """The mistake: local midnight plus the time as a clock reading, converted at the end.

    Clock readings inside the skipped spring hour do not exist. `fold` picks the offset they get:
    0 is the one before the jump (the Python default), 1 the one after it.
    """
    return (day + timedelta(seconds=seconds)).replace(tzinfo=tz, fold=fold).astimezone(timezone.utc)


def count_departures(data: Path, service_date: str, start: datetime, end: datetime, to_utc) -> dict[str, int]:
    """Departures per hub in [start, end), from the service day and the day before it."""
    crosswalk = {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in _rows(data / "hub_crosswalk.csv")}
    counts = dict.fromkeys(crosswalk.values(), 0)
    service_day = datetime.strptime(service_date, "%Y%m%d")
    for feed in sorted(p for p in (data / "feeds").iterdir() if p.is_dir()):
        tz = ZoneInfo(_rows(feed / "agency.txt")[0]["agency_timezone"].strip())
        stops: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        for r in _rows(feed / "stop_times.txt"):
            stops[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"], _seconds(r["departure_time"])))
        headways: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in _rows(feed / "frequencies.txt"):
            headways[r["trip_id"]].append(r)
        for day in (service_day - timedelta(days=1), service_day):
            active = _active_services(feed, day)
            for trip in _rows(feed / "trips.txt"):
                if trip["service_id"] not in active:
                    continue
                sequence = sorted(stops[trip["trip_id"]])
                first = sequence[0][2]
                starts = [first]
                if trip["trip_id"] in headways:
                    starts = [
                        t
                        for r in headways[trip["trip_id"]]
                        for t in range(_seconds(r["start_time"]), _seconds(r["end_time"]), int(r["headway_secs"]))
                    ]
                for begin in starts:
                    for _, stop_id, at in sequence[:-1]:
                        hub = crosswalk.get((feed.name, stop_id))
                        if hub and start <= to_utc(day, begin + at - first, tz) < end:
                            counts[hub] += 1
    return counts


def scan_pool(pool: Path) -> list[dict[str, Any]]:
    manifest = json.loads((pool / "manifest.json").read_text(encoding="utf-8"))
    table = []
    for item in manifest["instances"]:
        if item["rq2_family"] != "S":
            continue
        case = pool / item["case"]
        start, end = (datetime.fromisoformat(x.replace("Z", "+00:00")) for x in item["window"][1:3])
        truth = json.loads((case / "hidden/truth.json").read_text(encoding="utf-8"))["answer"]
        rules = {
            "gtfs_rule_matches": to_utc_gtfs,
            "wall_clock_offset_before_matches": partial(to_utc_wall_clock, fold=0),
            "wall_clock_offset_after_matches": partial(to_utc_wall_clock, fold=1),
        }
        matches = {
            name: count_departures(case / "input/data", item["service_date"], start, end, rule) == truth
            for name, rule in rules.items()
        }
        table.append(
            {
                "case": item["case"],
                "city": item["city"],
                "stratum": item["stratum"],
                "day": {"spring": "spring", "fallback": "autumn"}.get(item["dst_kind"], "no_clock_change"),
                **matches,
            }
        )
    return table


# --- statistics from the archived records -----------------------------------------------------
def load_records(repo_root: Path) -> dict[str, dict[str, Any]]:
    """records[study][family][model][arm][case]"""

    def read(rel: str) -> Any:
        return json.loads((repo_root / rel).read_text(encoding="utf-8"))

    main = {
        f: {m: read(f"results/rq2_confirmatory/{m}/{f}/rq2_records.json") for m in MODELS} for f in FAMILIES
    }
    return {"main_study": main, "authorship_study": {"S": read("results/rq2_p3/p3_public_records.json")["S"]}}


def shortcut_tasks(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> tuple[set[str], set[str]]:
    """Clock-change tasks that the mistake solves, and those that it does not."""
    clock_change = [r for r in rows if r["stratum"] == "h3"]
    works = {r["case"] for r in clock_change if any(r[c] for c in columns)}
    return works, {r["case"] for r in clock_change} - works


def _passed(record: dict[str, Any]) -> bool:
    return _pass_under_convention(record, strict_itt=True)


def _tally(by_model: dict[str, Any], arm: str, cases: set[str]) -> dict[str, int]:
    runs = [_passed(by_model[m][arm][c]) for m in MODELS for c in sorted(cases)]
    return {"passed": sum(runs), "runs": len(runs)}


def _contrast(records: dict[str, Any], families: tuple[str, ...], tool: str, text: str, drop: set[str]) -> dict[str, Any]:
    cells = {
        (f, m): {
            c: float(_passed(records[f][m][tool][c])) - float(_passed(records[f][m][text][c]))
            for c in records[f][m][tool]
            if c not in drop
        }
        for f in families
        for m in MODELS
    }
    fit = clustered_wald_from_cells(cells)
    return {
        "tasks": sum(fit["n_instances_by_family"].values()),
        "points": round(100 * fit["theta"], 2),
        "ci95": [round(100 * x, 2) for x in fit["ci95"]],
    }


def _summary(task_table: dict[str, list[dict[str, Any]]], records: dict[str, Any], columns: tuple[str, ...]) -> dict[str, Any]:
    groups = {s: dict(zip(GROUPS, shortcut_tasks(rows, columns))) for s, rows in task_table.items()}
    studies = {
        s: {
            g: {"tasks": len(cases), **{a: _tally(records[s]["S"], arm, cases) for a, arm in ARMS[s].items()}}
            for g, cases in groups[s].items()
        }
        for s in task_table
    }
    drop = groups["main_study"]["shortcut_works"]
    main, tool, text = records["main_study"], ARMS["main_study"]["tool"], ARMS["main_study"]["text"]
    return {
        "passes_on_clock_change_tasks": studies,
        "main_study_tool_minus_text_without_shortcut_tasks": {
            "transit": _contrast(main, ("S",), tool, text, drop),
            "three_families": _contrast(main, FAMILIES, tool, text, drop),
        },
    }


def build_report(task_table: dict[str, list[dict[str, Any]]], records: dict[str, Any]) -> dict[str, Any]:
    main, tool, text = records["main_study"], ARMS["main_study"]["tool"], ARMS["main_study"]["text"]
    before, after = "wall_clock_offset_before_matches", "wall_clock_offset_after_matches"
    body = {
        "schema_version": SCHEMA_VERSION,
        "status": "post hoc; no registered score is changed",
        "scoring": "strict_itt_in_budget",
        "main_study_tool_minus_text_all_tasks": {
            "transit": _contrast(main, ("S",), tool, text, set()),
            "three_families": _contrast(main, FAMILIES, tool, text, set()),
        },
        "skipped_readings_use_offset_before_jump": _summary(task_table, records, (before,)),
        "skipped_readings_use_either_offset": _summary(task_table, records, (before, after)),
        "task_table": task_table,
    }
    return finalize_report(body)


def verify(repo_root: Path) -> list[str]:
    path = repo_root / REPORT_REL
    stored = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if not verify_report_sha256(stored):
        problems.append("report_sha256 does not match the content")
    problems += check_sanitized(stored)
    if build_report(stored["task_table"], load_records(repo_root)) != stored:
        problems.append("the statistics differ from the archived records")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--scan", action="store_true", help="recount the tasks from the generated task folders")
    mode.add_argument("--verify-only", action="store_true", help="compare with the stored report, write nothing")
    args = ap.parse_args(argv)
    path = REPO_ROOT / REPORT_REL
    if args.verify_only:
        problems = verify(REPO_ROOT)
        print("PASS" if not problems else "\n".join(f"FAIL: {p}" for p in problems))
        return 1 if problems else 0
    if args.scan:
        table = {study: scan_pool(REPO_ROOT / rel) for study, rel in POOLS.items()}
    else:
        table = json.loads(path.read_text(encoding="utf-8"))["task_table"]
    report = build_report(table, load_records(REPO_ROOT))
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "task_table"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

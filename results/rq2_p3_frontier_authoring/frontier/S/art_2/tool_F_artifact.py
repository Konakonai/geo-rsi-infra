#!/usr/bin/env python3
"""Preprocess GTFS Schedule feeds into UTC vehicle departure rows for a service date."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAY_COLUMNS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
REQUIRED_FILES = ("agency.txt", "trips.txt", "stop_times.txt")
OUTPUT_FIELDS = (
    "feed_id",
    "service_date",
    "trip_id",
    "stop_id",
    "stop_sequence",
    "departure_utc",
)


def parse_service_date(date_str: str) -> date:
    """Validate and parse a YYYYMMDD service date string."""
    if len(date_str) != 8 or not date_str.isdigit():
        raise ValueError(f"Invalid service date {date_str!r}; expected YYYYMMDD.")
    try:
        return datetime.strptime(date_str, "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date {date_str!r}: {exc}") from exc


def parse_gtfs_time(time_str: str) -> int:
    """Parse GTFS HH:MM:SS (supporting HH >= 24) into seconds from service day origin."""
    parts = time_str.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time {time_str!r}; expected HH:MM:SS.")
    try:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError as exc:
        raise ValueError(f"Non-integer GTFS time {time_str!r}.") from exc
    if hours < 0 or not (0 <= minutes < 60) or not (0 <= seconds < 60):
        raise ValueError(f"Out-of-range GTFS time {time_str!r}.")
    return hours * 3600 + minutes * 60 + seconds


def service_day_origin_utc(target_date: date, tz_name: str) -> datetime:
    """Compute GTFS service day origin in UTC: local 12:00:00 converted to UTC minus 12h."""
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone {tz_name!r}.") from exc
    local_noon = datetime(
        target_date.year, target_date.month, target_date.day, 12, 0, 0, tzinfo=tz
    )
    return local_noon.astimezone(timezone.utc) - timedelta(seconds=43200)


def load_agency_timezones(feed_dir: Path) -> tuple[dict[str, str], str]:
    """Load agency_id -> agency_timezone mapping and fallback first agency timezone."""
    agency_tz: dict[str, str] = {}
    default_tz = ""
    with (feed_dir / "agency.txt").open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            tz_name = (row.get("agency_timezone") or "").strip()
            if not tz_name:
                continue
            if not default_tz:
                default_tz = tz_name
            agency_id = (row.get("agency_id") or "").strip()
            if agency_id:
                agency_tz[agency_id] = tz_name
    if not default_tz:
        raise ValueError(f"No valid agency_timezone found in {feed_dir / 'agency.txt'}.")
    return agency_tz, default_tz


def load_route_agencies(feed_dir: Path) -> dict[str, str]:
    """Load optional route_id -> agency_id mapping from routes.txt."""
    routes_path = feed_dir / "routes.txt"
    if not routes_path.is_file():
        return {}
    route_agency: dict[str, str] = {}
    with routes_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            route_id = (row.get("route_id") or "").strip()
            agency_id = (row.get("agency_id") or "").strip()
            if route_id and agency_id:
                route_agency[route_id] = agency_id
    return route_agency


def resolve_active_services(feed_dir: Path, date_str: str, target_date: date) -> set[str]:
    """Resolve active service_ids for target_date using calendar.txt and calendar_dates.txt."""
    active: set[str] = set()
    weekday_col = WEEKDAY_COLUMNS[target_date.weekday()]

    calendar_path = feed_dir / "calendar.txt"
    if calendar_path.is_file():
        with calendar_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                service_id = (row.get("service_id") or "").strip()
                start_date = (row.get("start_date") or "").strip()
                end_date = (row.get("end_date") or "").strip()
                flag = (row.get(weekday_col) or "").strip()
                if service_id and start_date <= date_str <= end_date and flag == "1":
                    active.add(service_id)

    calendar_dates_path = feed_dir / "calendar_dates.txt"
    if calendar_dates_path.is_file():
        with calendar_dates_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("date") or "").strip() != date_str:
                    continue
                service_id = (row.get("service_id") or "").strip()
                exc_type = (row.get("exception_type") or "").strip()
                if not service_id:
                    continue
                if exc_type == "1":
                    active.add(service_id)
                elif exc_type == "2":
                    active.discard(service_id)

    return active


def process_feed(
    feed_dir: Path,
    date_str: str,
    target_date: date,
    writer: csv.writer,
) -> None:
    """Validate and preprocess a single GTFS feed directory for target_date."""
    if not feed_dir.is_dir():
        raise ValueError(f"GTFS feed directory does not exist: {feed_dir}")
    for filename in REQUIRED_FILES:
        if not (feed_dir / filename).is_file():
            raise ValueError(f"Missing required file {filename!r} in {feed_dir}")

    feed_id = feed_dir.resolve().name
    agency_tz, default_tz = load_agency_timezones(feed_dir)
    route_agency = load_route_agencies(feed_dir)
    active_services = resolve_active_services(feed_dir, date_str, target_date)
    if not active_services:
        return

    origin_cache: dict[str, datetime] = {}

    def get_origin(tz_name: str) -> datetime:
        if tz_name not in origin_cache:
            origin_cache[tz_name] = service_day_origin_utc(target_date, tz_name)
        return origin_cache[tz_name]

    # Validate default timezone up front even if all active trips resolve via routes.
    get_origin(default_tz)

    active_trips: dict[str, str] = {}
    with (feed_dir / "trips.txt").open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            service_id = (row.get("service_id") or "").strip()
            if service_id not in active_services:
                continue
            trip_id = (row.get("trip_id") or "").strip()
            if not trip_id:
                continue
            route_id = (row.get("route_id") or "").strip()
            agency_id = route_agency.get(route_id, "")
            tz_name = agency_tz.get(agency_id, default_tz) if agency_id else default_tz
            get_origin(tz_name)
            active_trips[trip_id] = tz_name

    if not active_trips:
        return

    freq_by_trip: dict[str, list[tuple[int, int, int]]] = {}
    frequencies_path = feed_dir / "frequencies.txt"
    if frequencies_path.is_file():
        with frequencies_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                trip_id = (row.get("trip_id") or "").strip()
                if trip_id not in active_trips:
                    continue
                freq_by_trip.setdefault(trip_id, [])
                headway_str = (row.get("headway_secs") or "").strip()
                start_str = (row.get("start_time") or "").strip()
                end_str = (row.get("end_time") or "").strip()
                if not (headway_str and start_str and end_str):
                    continue
                headway_secs = int(headway_str)
                if headway_secs > 0:
                    freq_by_trip[trip_id].append(
                        (
                            parse_gtfs_time(start_str),
                            parse_gtfs_time(end_str),
                            headway_secs,
                        )
                    )

    stops_by_trip: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    with (feed_dir / "stop_times.txt").open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            trip_id = (row.get("trip_id") or "").strip()
            if trip_id not in active_trips:
                continue
            seq_str = (row.get("stop_sequence") or "").strip()
            stop_id = (row.get("stop_id") or "").strip()
            if not seq_str or not stop_id:
                continue
            dep_str = (row.get("departure_time") or "").strip()
            arr_str = (row.get("arrival_time") or "").strip()
            stops_by_trip[trip_id].append((int(seq_str), stop_id, dep_str, arr_str))

    for trip_id, stops in stops_by_trip.items():
        if len(stops) < 2:
            continue
        stops.sort(key=lambda item: item[0])
        max_seq = stops[-1][0]
        origin_utc = origin_cache[active_trips[trip_id]]

        non_final: list[tuple[str, int, int]] = []
        for seq, stop_id, dep_str, arr_str in stops:
            if seq == max_seq:
                continue
            time_str = dep_str or arr_str
            if not time_str:
                continue
            non_final.append((stop_id, seq, parse_gtfs_time(time_str)))

        if not non_final:
            continue

        if trip_id not in freq_by_trip:
            for stop_id, seq, dep_secs in non_final:
                dep_utc = (origin_utc + timedelta(seconds=dep_secs)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                writer.writerow((feed_id, date_str, trip_id, stop_id, seq, dep_utc))
        else:
            first_time_str = stops[0][2] or stops[0][3]
            if not first_time_str:
                continue
            first_secs = parse_gtfs_time(first_time_str)
            offsets = [
                (stop_id, seq, dep_secs - first_secs)
                for stop_id, seq, dep_secs in non_final
            ]
            for start_secs, end_secs, headway_secs in freq_by_trip[trip_id]:
                cur_start = start_secs
                while cur_start < end_secs:
                    for stop_id, seq, offset in offsets:
                        dep_utc = (
                            origin_utc + timedelta(seconds=cur_start + offset)
                        ).strftime("%Y-%m-%dT%H:%M:%SZ")
                        writer.writerow(
                            (feed_id, date_str, trip_id, stop_id, seq, dep_utc)
                        )
                    cur_start += headway_secs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess one or more GTFS Schedule feed directories for a target "
            "service date (YYYYMMDD) into UTC vehicle departure CSV rows."
        )
    )
    parser.add_argument(
        "--feeds",
        "-f",
        nargs="+",
        required=True,
        type=Path,
        help="One or more GTFS feed directories.",
    )
    parser.add_argument(
        "--date",
        "-d",
        required=True,
        help="Target GTFS service date in YYYYMMDD format.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        type=Path,
        help="Output CSV file path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        target_date = parse_service_date(args.date)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as out_fh:
            writer = csv.writer(out_fh)
            writer.writerow(OUTPUT_FIELDS)
            for feed_dir in args.feeds:
                process_feed(feed_dir, args.date, target_date, writer)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

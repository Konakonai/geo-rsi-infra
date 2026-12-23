#!/usr/bin/env python3
"""Non-Oracle GTFS Schedule departure expansion CLI.

Expands scheduled vehicle departures for one or more GTFS feed directories on a
given service date (YYYYMMDD) and writes UTC departure rows to CSV.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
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

OUTPUT_COLUMNS = (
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
        raise ValueError(f"Invalid service date '{date_str}': expected YYYYMMDD")
    try:
        return datetime.strptime(date_str, "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date '{date_str}': {exc}") from exc


def parse_gtfs_time(time_str: str) -> int:
    """Parse GTFS HH:MM:SS (including hours >= 24) into elapsed seconds."""
    parts = time_str.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time '{time_str}'")
    hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
    if hours < 0 or minutes < 0 or seconds < 0:
        raise ValueError(f"Negative component in GTFS time '{time_str}'")
    return hours * 3600 + minutes * 60 + seconds


def service_origin_utc(service_date: date, tz_name: str) -> datetime:
    """Compute DST-safe GTFS service-day origin (local noon minus 12 hours) in UTC."""
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone '{tz_name}'") from exc
    local_noon = datetime(
        service_date.year,
        service_date.month,
        service_date.day,
        12,
        0,
        0,
        tzinfo=tz,
    )
    return local_noon.astimezone(timezone.utc) - timedelta(hours=12)


def load_agencies(feed_dir: Path) -> Tuple[Dict[str, str], str]:
    """Load agency_id -> agency_timezone mapping and default (first) timezone."""
    agency_path = feed_dir / "agency.txt"
    if not agency_path.is_file():
        raise FileNotFoundError(f"Missing required GTFS file: {agency_path}")

    agency_tz: Dict[str, str] = {}
    default_tz: Optional[str] = None

    with agency_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "agency_timezone" not in reader.fieldnames:
            raise ValueError(f"Missing 'agency_timezone' column in {agency_path}")
        for row in reader:
            tz_name = (row.get("agency_timezone") or "").strip()
            if not tz_name:
                continue
            # Validate timezone eagerly
            try:
                ZoneInfo(tz_name)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(
                    f"Invalid agency_timezone '{tz_name}' in {agency_path}"
                ) from exc
            if default_tz is None:
                default_tz = tz_name
            aid = (row.get("agency_id") or "").strip()
            if aid:
                agency_tz[aid] = tz_name

    if default_tz is None:
        raise ValueError(f"No valid agency_timezone found in {agency_path}")
    return agency_tz, default_tz


def load_active_services(
    feed_dir: Path, service_date: date, date_str: str
) -> Set[str]:
    """Resolve active service_id values from calendar.txt and calendar_dates.txt."""
    active: Set[str] = set()
    weekday_col = WEEKDAY_COLUMNS[service_date.weekday()]

    calendar_path = feed_dir / "calendar.txt"
    if calendar_path.is_file():
        with calendar_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                start_date = (row.get("start_date") or "").strip()
                end_date = (row.get("end_date") or "").strip()
                if (
                    start_date <= date_str <= end_date
                    and (row.get(weekday_col) or "").strip() == "1"
                ):
                    sid = (row.get("service_id") or "").strip()
                    if sid:
                        active.add(sid)

    cal_dates_path = feed_dir / "calendar_dates.txt"
    if cal_dates_path.is_file():
        with cal_dates_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("date") or "").strip() != date_str:
                    continue
                sid = (row.get("service_id") or "").strip()
                exc_type = (row.get("exception_type") or "").strip()
                if not sid:
                    continue
                if exc_type == "1":
                    active.add(sid)
                elif exc_type == "2":
                    active.discard(sid)

    return active


def load_route_agencies(feed_dir: Path) -> Dict[str, str]:
    """Load route_id -> agency_id mapping from routes.txt."""
    routes_path = feed_dir / "routes.txt"
    if not routes_path.is_file():
        raise FileNotFoundError(f"Missing required GTFS file: {routes_path}")

    route_agency: Dict[str, str] = {}
    with routes_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = (row.get("route_id") or "").strip()
            aid = (row.get("agency_id") or "").strip()
            if rid and aid:
                route_agency[rid] = aid
    return route_agency


def load_active_trips(
    feed_dir: Path,
    active_services: Set[str],
    route_agency: Dict[str, str],
    agency_tz: Dict[str, str],
    default_tz: str,
) -> Dict[str, str]:
    """Load active trip_id -> IANA timezone mapping from trips.txt."""
    trips_path = feed_dir / "trips.txt"
    if not trips_path.is_file():
        raise FileNotFoundError(f"Missing required GTFS file: {trips_path}")

    trip_tz: Dict[str, str] = {}
    if not active_services:
        return trip_tz

    with trips_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = (row.get("service_id") or "").strip()
            if sid not in active_services:
                continue
            tid = (row.get("trip_id") or "").strip()
            if not tid:
                continue
            rid = (row.get("route_id") or "").strip()
            aid = route_agency.get(rid, "")
            trip_tz[tid] = agency_tz.get(aid, default_tz)

    return trip_tz


def load_frequencies(
    feed_dir: Path, active_trips: Dict[str, str]
) -> Dict[str, List[Tuple[int, int, int]]]:
    """Load frequencies.txt rows for active trips as (start_sec, end_sec, headway_secs)."""
    freq_path = feed_dir / "frequencies.txt"
    frequencies: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    if not freq_path.is_file() or not active_trips:
        return frequencies

    with freq_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = (row.get("trip_id") or "").strip()
            if tid not in active_trips:
                continue
            start_str = (row.get("start_time") or "").strip()
            end_str = (row.get("end_time") or "").strip()
            headway_str = (row.get("headway_secs") or "").strip()
            if not start_str or not end_str or not headway_str:
                continue
            headway_secs = int(headway_str)
            if headway_secs <= 0:
                continue
            start_sec = parse_gtfs_time(start_str)
            end_sec = parse_gtfs_time(end_str)
            frequencies[tid].append((start_sec, end_sec, headway_secs))

    return frequencies


def load_stop_times(
    feed_dir: Path, active_trips: Dict[str, str]
) -> Dict[str, List[Tuple[int, str, Optional[int]]]]:
    """Load stop_times.txt for active trips as (stop_sequence, stop_id, dep_sec)."""
    st_path = feed_dir / "stop_times.txt"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing required GTFS file: {st_path}")

    trip_stops: Dict[str, List[Tuple[int, str, Optional[int]]]] = defaultdict(list)
    if not active_trips:
        return trip_stops

    with st_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return trip_stops
        col_idx = {name.strip(): idx for idx, name in enumerate(header)}
        for required in ("trip_id", "stop_id", "stop_sequence"):
            if required not in col_idx:
                raise ValueError(f"Missing '{required}' column in {st_path}")

        i_tid = col_idx["trip_id"]
        i_sid = col_idx["stop_id"]
        i_seq = col_idx["stop_sequence"]
        i_dep = col_idx.get("departure_time")
        i_arr = col_idx.get("arrival_time")

        for row in reader:
            if len(row) <= i_tid:
                continue
            tid = row[i_tid].strip()
            if tid not in active_trips:
                continue
            stop_id = row[i_sid].strip()
            stop_seq = int(row[i_seq].strip())
            dep_str = row[i_dep].strip() if i_dep is not None and i_dep < len(row) else ""
            arr_str = row[i_arr].strip() if i_arr is not None and i_arr < len(row) else ""
            time_str = dep_str or arr_str
            dep_sec = parse_gtfs_time(time_str) if time_str else None
            trip_stops[tid].append((stop_seq, stop_id, dep_sec))

    return trip_stops


def process_feed(
    feed_dir: Path,
    service_date: date,
    date_str: str,
    writer: csv.writer,
) -> None:
    """Expand all scheduled departures for a single GTFS feed on service_date."""
    if not feed_dir.is_dir():
        raise FileNotFoundError(f"GTFS feed directory does not exist: {feed_dir}")

    feed_id = feed_dir.resolve().name
    agency_tz, default_tz = load_agencies(feed_dir)
    active_services = load_active_services(feed_dir, service_date, date_str)
    route_agency = load_route_agencies(feed_dir)
    active_trips = load_active_trips(
        feed_dir, active_services, route_agency, agency_tz, default_tz
    )
    if not active_trips:
        return

    frequencies = load_frequencies(feed_dir, active_trips)
    trip_stops = load_stop_times(feed_dir, active_trips)

    origin_cache: Dict[str, datetime] = {}
    fmt_cache: Dict[str, Dict[int, str]] = {}

    def format_utc(tz_name: str, elapsed_sec: int) -> str:
        tz_fmt = fmt_cache.get(tz_name)
        if tz_fmt is None:
            origin_cache[tz_name] = service_origin_utc(service_date, tz_name)
            tz_fmt = {}
            fmt_cache[tz_name] = tz_fmt
        iso = tz_fmt.get(elapsed_sec)
        if iso is None:
            dt = origin_cache[tz_name] + timedelta(seconds=elapsed_sec)
            iso = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            tz_fmt[elapsed_sec] = iso
        return iso

    for tid, stops in trip_stops.items():
        if len(stops) < 2:
            continue
        stops.sort(key=lambda item: item[0])
        non_final = stops[:-1]
        tz_name = active_trips[tid]

        freq_rows = frequencies.get(tid)
        if freq_rows:
            first_sec = stops[0][2]
            if first_sec is None:
                continue
            rel_stops = [
                (stop_seq, stop_id, dep_sec - first_sec)
                for stop_seq, stop_id, dep_sec in non_final
                if dep_sec is not None
            ]
            if not rel_stops:
                continue
            for start_sec, end_sec, headway_secs in freq_rows:
                t = start_sec
                while t < end_sec:
                    for stop_seq, stop_id, rel_sec in rel_stops:
                        writer.writerow(
                            (
                                feed_id,
                                date_str,
                                tid,
                                stop_id,
                                stop_seq,
                                format_utc(tz_name, t + rel_sec),
                            )
                        )
                    t += headway_secs
        else:
            for stop_seq, stop_id, dep_sec in non_final:
                if dep_sec is None:
                    continue
                writer.writerow(
                    (
                        feed_id,
                        date_str,
                        tid,
                        stop_id,
                        stop_seq,
                        format_utc(tz_name, dep_sec),
                    )
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Expand GTFS Schedule vehicle departures (excluding terminal stops) "
            "into UTC CSV rows for a target service date (YYYYMMDD)."
        )
    )
    parser.add_argument(
        "feeds",
        nargs="+",
        type=Path,
        help="One or more GTFS feed directories.",
    )
    parser.add_argument(
        "-d",
        "--date",
        required=True,
        dest="service_date",
        help="Target GTFS service date in YYYYMMDD format.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output CSV file path.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        service_date = parse_service_date(args.service_date)
        for feed_dir in args.feeds:
            if not feed_dir.is_dir():
                raise FileNotFoundError(
                    f"GTFS feed directory does not exist: {feed_dir}"
                )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(OUTPUT_COLUMNS)
            for feed_dir in args.feeds:
                process_feed(feed_dir, service_date, args.service_date, writer)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

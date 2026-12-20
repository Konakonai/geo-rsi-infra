#!/usr/bin/env python3
"""Preprocess GTFS Schedule feeds into UTC scheduled vehicle departures for a service date."""

import argparse
import csv
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import os
import sys
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAY_COLS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

REQUIRED_FILES = ("agency.txt", "routes.txt", "trips.txt", "stop_times.txt", "stops.txt")


def parse_service_date(date_str: str) -> date:
    if len(date_str) != 8 or not date_str.isdigit():
        raise ValueError(f"Invalid target date '{date_str}': expected YYYYMMDD")
    try:
        return datetime.strptime(date_str, "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date '{date_str}': {exc}") from exc


def parse_gtfs_time(time_str: str) -> int:
    parts = time_str.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time '{time_str}'")
    hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
    if hours < 0 or not (0 <= minutes < 60) or not (0 <= seconds < 60):
        raise ValueError(f"Out-of-range GTFS time '{time_str}'")
    return hours * 3600 + minutes * 60 + seconds


def format_gtfs_time(total_seconds: int) -> str:
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def service_day_origin_utc(service_date: date, tz: ZoneInfo) -> datetime:
    local_noon = datetime(
        service_date.year, service_date.month, service_date.day, 12, 0, 0, tzinfo=tz
    )
    return local_noon.astimezone(timezone.utc) - timedelta(hours=12)


def validate_feed_dir(feed_dir: str) -> None:
    if not os.path.isdir(feed_dir):
        raise ValueError(f"Feed path is not a directory: '{feed_dir}'")
    for fname in REQUIRED_FILES:
        if not os.path.isfile(os.path.join(feed_dir, fname)):
            raise ValueError(f"Missing required GTFS file '{fname}' in '{feed_dir}'")
    has_cal = os.path.isfile(os.path.join(feed_dir, "calendar.txt"))
    has_cal_dates = os.path.isfile(os.path.join(feed_dir, "calendar_dates.txt"))
    if not (has_cal or has_cal_dates):
        raise ValueError(
            f"Feed '{feed_dir}' must contain calendar.txt and/or calendar_dates.txt"
        )


def load_active_services(feed_dir: str, service_date: date, date_str: str) -> set[str]:
    active: set[str] = set()
    weekday_col = WEEKDAY_COLS[service_date.weekday()]

    cal_path = os.path.join(feed_dir, "calendar.txt")
    if os.path.isfile(cal_path):
        with open(cal_path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                start_d = row["start_date"].strip()
                end_d = row["end_date"].strip()
                if start_d <= date_str <= end_d and row[weekday_col].strip() == "1":
                    active.add(row["service_id"].strip())

    cal_dates_path = os.path.join(feed_dir, "calendar_dates.txt")
    if os.path.isfile(cal_dates_path):
        with open(cal_dates_path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["date"].strip() != date_str:
                    continue
                svc_id = row["service_id"].strip()
                exc_type = row["exception_type"].strip()
                if exc_type == "1":
                    active.add(svc_id)
                elif exc_type == "2":
                    active.discard(svc_id)

    return active


def load_route_timezones(feed_dir: str) -> dict[str, ZoneInfo]:
    agency_tzs: dict[str, ZoneInfo] = {}
    all_tzs: list[ZoneInfo] = []

    with open(os.path.join(feed_dir, "agency.txt"), "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            tz_name = row["agency_timezone"].strip()
            try:
                tz = ZoneInfo(tz_name)
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unknown agency_timezone '{tz_name}' in '{feed_dir}'") from exc
            agency_id = (row.get("agency_id") or "").strip()
            agency_tzs[agency_id] = tz
            all_tzs.append(tz)

    if not all_tzs:
        raise ValueError(f"agency.txt is empty in '{feed_dir}'")
    default_tz = all_tzs[0] if len(all_tzs) == 1 else None

    route_tzs: dict[str, ZoneInfo] = {}
    with open(os.path.join(feed_dir, "routes.txt"), "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            route_id = row["route_id"].strip()
            agency_id = (row.get("agency_id") or "").strip()
            if agency_id in agency_tzs:
                route_tzs[route_id] = agency_tzs[agency_id]
            elif not agency_id and default_tz is not None:
                route_tzs[route_id] = default_tz
            else:
                raise ValueError(
                    f"Cannot resolve agency_timezone for route '{route_id}' in '{feed_dir}'"
                )

    return route_tzs


def process_feed(feed_dir: str, service_date: date, date_str: str) -> list[tuple]:
    validate_feed_dir(feed_dir)
    feed_id = os.path.basename(os.path.normpath(feed_dir))

    active_services = load_active_services(feed_dir, service_date, date_str)
    if not active_services:
        return []

    route_tzs = load_route_timezones(feed_dir)

    active_trips: dict[str, tuple[str, ZoneInfo]] = {}
    with open(os.path.join(feed_dir, "trips.txt"), "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            svc_id = row["service_id"].strip()
            if svc_id not in active_services:
                continue
            trip_id = row["trip_id"].strip()
            route_id = row["route_id"].strip()
            if route_id not in route_tzs:
                raise ValueError(f"Unknown route_id '{route_id}' for trip '{trip_id}' in '{feed_dir}'")
            active_trips[trip_id] = (route_id, route_tzs[route_id])

    if not active_trips:
        return []

    frequencies: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    freq_path = os.path.join(feed_dir, "frequencies.txt")
    if os.path.isfile(freq_path):
        with open(freq_path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                trip_id = row["trip_id"].strip()
                if trip_id not in active_trips:
                    continue
                start_sec = parse_gtfs_time(row["start_time"])
                end_sec = parse_gtfs_time(row["end_time"])
                headway_secs = int(row["headway_secs"].strip())
                if headway_secs <= 0:
                    raise ValueError(
                        f"Non-positive headway_secs '{headway_secs}' for trip '{trip_id}'"
                    )
                frequencies[trip_id].append((start_sec, end_sec, headway_secs))

    trip_stops: dict[str, list[tuple[int, str, int | None]]] = defaultdict(list)
    with open(os.path.join(feed_dir, "stop_times.txt"), "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [col.strip() for col in next(reader)]
        idx_trip = header.index("trip_id")
        idx_seq = header.index("stop_sequence")
        idx_stop = header.index("stop_id")
        idx_dep = header.index("departure_time")
        idx_arr = header.index("arrival_time") if "arrival_time" in header else -1

        for row in reader:
            if not row:
                continue
            trip_id = row[idx_trip].strip()
            if trip_id not in active_trips:
                continue
            dep_str = row[idx_dep].strip()
            if not dep_str and idx_arr >= 0:
                dep_str = row[idx_arr].strip()
            dep_sec = parse_gtfs_time(dep_str) if dep_str else None
            trip_stops[trip_id].append((int(row[idx_seq].strip()), row[idx_stop].strip(), dep_sec))

    origin_cache: dict[ZoneInfo, datetime] = {}
    output_rows: list[tuple] = []

    for trip_id, (route_id, tz) in active_trips.items():
        stops = trip_stops.get(trip_id)
        if not stops or len(stops) < 2:
            continue
        stops.sort(key=lambda item: item[0])
        departure_stops = stops[:-1]

        if tz not in origin_cache:
            origin_cache[tz] = service_day_origin_utc(service_date, tz)
        origin_utc = origin_cache[tz]

        if trip_id in frequencies:
            t0 = stops[0][2]
            if t0 is None:
                continue
            for start_sec, end_sec, headway_secs in frequencies[trip_id]:
                inst_start = start_sec
                while inst_start < end_sec:
                    for seq, stop_id, dep_sec in departure_stops:
                        if dep_sec is None:
                            continue
                        actual_sec = inst_start + (dep_sec - t0)
                        dep_utc = (origin_utc + timedelta(seconds=actual_sec)).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        )
                        output_rows.append(
                            (
                                feed_id,
                                date_str,
                                trip_id,
                                route_id,
                                stop_id,
                                seq,
                                format_gtfs_time(actual_sec),
                                dep_utc,
                            )
                        )
                    inst_start += headway_secs
        else:
            for seq, stop_id, dep_sec in departure_stops:
                if dep_sec is None:
                    continue
                dep_utc = (origin_utc + timedelta(seconds=dep_sec)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                output_rows.append(
                    (
                        feed_id,
                        date_str,
                        trip_id,
                        route_id,
                        stop_id,
                        seq,
                        format_gtfs_time(dep_sec),
                        dep_utc,
                    )
                )

    return output_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Expand GTFS Schedule feeds into UTC scheduled vehicle departures for a service date."
    )
    parser.add_argument(
        "feeds",
        nargs="+",
        help="One or more GTFS feed directories.",
    )
    parser.add_argument(
        "-d",
        "--date",
        required=True,
        help="Target GTFS service date in YYYYMMDD format.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output CSV file path.",
    )
    args = parser.parse_args(argv)

    try:
        service_date = parse_service_date(args.date)
        all_rows: list[tuple] = []
        for feed_dir in args.feeds:
            all_rows.extend(process_feed(feed_dir, service_date, args.date))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    all_rows.sort(key=lambda r: (r[7], r[0], r[2], r[5]))

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "feed_id",
                "service_date",
                "trip_id",
                "route_id",
                "stop_id",
                "stop_sequence",
                "departure_gtfs",
                "departure_utc",
            ]
        )
        writer.writerows(all_rows)

    return 0


if __name__ == "__main__":
    sys.exit(main())

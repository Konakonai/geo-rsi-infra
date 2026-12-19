```python
import csv
import json
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
WEEKDAY_COLS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


def dt_to_epoch_s(dt: datetime) -> int | Fraction:
    delta = dt - EPOCH
    if delta.microseconds == 0:
        return delta.days * 86400 + delta.seconds
    return Fraction(
        delta.days * 86400_000_000 + delta.seconds * 1_000_000 + delta.microseconds,
        1_000_000,
    )


def parse_utc_interval(prompt_path: Path) -> tuple[datetime, datetime]:
    text = prompt_path.read_text(encoding="utf-8")
    ts_pat = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})"
    m = re.search(rf"\[\s*({ts_pat})\s*,\s*({ts_pat})\s*\)", text)
    if not m:
        raise ValueError("Could not parse UTC half-open interval from prompt.md")
    start_dt = datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).astimezone(timezone.utc)
    end_dt = datetime.fromisoformat(m.group(2).replace("Z", "+00:00")).astimezone(timezone.utc)
    return start_dt, end_dt


def parse_yyyymmdd(s: str) -> date:
    s = s.strip()
    return date(int(s[0:4]), int(s[4:6]), int(s[6:8]))


def parse_gtfs_time(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + int(sec)


def parse_fraction(s: str) -> Fraction | None:
    s = s.strip()
    return Fraction(s) if s else None


def read_dict_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return
        fields = [name.strip() for name in reader.fieldnames]
        reader.fieldnames = fields
        for row in reader:
            if not any(v and v.strip() for v in row.values()):
                continue
            yield row


def service_day_origin_s(d: date, tz: ZoneInfo) -> int | Fraction:
    # GTFS: times are measured from "noon minus 12 hours" of the service day in agency_timezone.
    noon_utc = datetime(d.year, d.month, d.day, 12, 0, 0, tzinfo=tz).astimezone(timezone.utc)
    return dt_to_epoch_s(noon_utc - timedelta(hours=12))


def is_service_active(
    service_id: str,
    d: date,
    cal_rules: dict[str, list[tuple[date, date, tuple[bool, ...]]]],
    cal_exceptions: dict[tuple[str, date], int],
) -> bool:
    exc = cal_exceptions.get((service_id, d))
    if exc == 1:
        return True
    if exc == 2:
        return False
    wd = d.weekday()
    for start_d, end_d, weekdays in cal_rules.get(service_id, ()):
        if start_d <= d <= end_d and weekdays[wd]:
            return True
    return False


def resolve_departure_times(
    stops: list[tuple[int, str, int | None, int | None, Fraction | None]]
) -> list[int | Fraction | None]:
    n = len(stops)
    arrs: list[int | Fraction | None] = [s[2] if s[2] is not None else s[3] for s in stops]
    deps: list[int | Fraction | None] = [s[3] if s[3] is not None else s[2] for s in stops]
    dists = [s[4] for s in stops]

    k = 0
    while k < n:
        if deps[k] is not None:
            k += 1
            continue
        a = k
        while k < n and deps[k] is None:
            k += 1
        b = k - 1
        i, j = a - 1, b + 1
        if i < 0 or j >= n or deps[i] is None or arrs[j] is None:
            continue
        t_prev = deps[i]
        t_next = arrs[j]
        use_dist = (
            dists[i] is not None
            and dists[j] is not None
            and dists[j] > dists[i]
            and all(dists[idx] is not None for idx in range(a, b + 1))
        )
        for idx in range(a, b + 1):
            if use_dist:
                frac = (dists[idx] - dists[i]) / (dists[j] - dists[i])
            else:
                frac = Fraction(idx - i, j - i)
            val = t_prev + frac * (t_next - t_prev)
            deps[idx] = int(val) if isinstance(val, Fraction) and val.denominator == 1 else val

    return deps


def process_feed(
    feed_dir: Path,
    hub_stop_pairs: list[tuple[str, str]],
    win_start_dt: datetime,
    win_end_dt: datetime,
    win_start_s: int | Fraction,
    win_end_s: int | Fraction,
    hub_counts: dict[str, int],
) -> None:
    if not feed_dir.is_dir():
        return

    # 1. Agencies -> timezones
    agency_tz: dict[str, ZoneInfo] = {}
    default_tz: ZoneInfo | None = None
    for row in read_dict_rows(feed_dir / "agency.txt"):
        tz = ZoneInfo(row["agency_timezone"].strip())
        if default_tz is None:
            default_tz = tz
        aid = (row.get("agency_id") or "").strip()
        if aid:
            agency_tz[aid] = tz
    if default_tz is None:
        return

    # 2. Routes -> timezones
    route_tz: dict[str, ZoneInfo] = {}
    routes_path = feed_dir / "routes.txt"
    if routes_path.exists():
        for row in read_dict_rows(routes_path):
            rid = row["route_id"].strip()
            aid = (row.get("agency_id") or "").strip()
            route_tz[rid] = agency_tz.get(aid, default_tz)

    # 3. Stops -> parent_station child expansion for hub crosswalk
    children_of: dict[str, list[str]] = defaultdict(list)
    stops_path = feed_dir / "stops.txt"
    if stops_path.exists():
        for row in read_dict_rows(stops_path):
            sid = row["stop_id"].strip()
            parent = (row.get("parent_station") or "").strip()
            if parent:
                children_of[parent].append(sid)

    stop_to_hubs: dict[str, set[str]] = defaultdict(set)
    for hub_id, stop_id in hub_stop_pairs:
        stack = [stop_id]
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stop_to_hubs[cur].add(hub_id)
            for child in children_of.get(cur, ()):
                if child not in visited:
                    stack.append(child)

    # 4. Trips -> (service_id, agency_tz)
    trip_info: dict[str, tuple[str, ZoneInfo]] = {}
    for row in read_dict_rows(feed_dir / "trips.txt"):
        tid = row["trip_id"].strip()
        sid = row["service_id"].strip()
        rid = row["route_id"].strip()
        trip_info[tid] = (sid, route_tz.get(rid, default_tz))

    # 5. Calendar & calendar_dates
    cal_rules: dict[str, list[tuple[date, date, tuple[bool, ...]]]] = defaultdict(list)
    cal_path = feed_dir / "calendar.txt"
    if cal_path.exists():
        for row in read_dict_rows(cal_path):
            sid = row["service_id"].strip()
            sd = parse_yyyymmdd(row["start_date"])
            ed = parse_yyyymmdd(row["end_date"])
            wds = tuple(row[col].strip() == "1" for col in WEEKDAY_COLS)
            cal_rules[sid].append((sd, ed, wds))

    cal_exceptions: dict[tuple[str, date], int] = {}
    cal_dates_path = feed_dir / "calendar_dates.txt"
    if cal_dates_path.exists():
        for row in read_dict_rows(cal_dates_path):
            sid = row["service_id"].strip()
            d = parse_yyyymmdd(row["date"])
            cal_exceptions[(sid, d)] = int(row["exception_type"].strip())

    # 6. Frequencies
    freq_trip_ids: set[str] = set()
    trip_freqs: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    freq_path = feed_dir / "frequencies.txt"
    if freq_path.exists():
        for row in read_dict_rows(freq_path):
            tid = row["trip_id"].strip()
            freq_trip_ids.add(tid)
            st = parse_gtfs_time(row["start_time"])
            et = parse_gtfs_time(row["end_time"])
            hw = int(row["headway_secs"].strip())
            if st is not None and et is not None and hw > 0 and st < et:
                trip_freqs[tid].append((st, et, hw))

    # 7. Stop times
    trip_stops: dict[str, list[tuple[int, str, int | None, int | None, Fraction | None]]] = defaultdict(list)
    trips_hitting_hub: set[str] = set()
    with (feed_dir / "stop_times.txt").open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return
        col = {name.strip(): idx for idx, name in enumerate(header)}
        tid_i = col["trip_id"]
        seq_i = col["stop_sequence"]
        sid_i = col["stop_id"]
        arr_i = col["arrival_time"]
        dep_i = col["departure_time"]
        dist_i = col.get("shape_dist_traveled")
        for row in reader:
            if not row:
                continue
            tid = row[tid_i].strip()
            if tid not in trip_info:
                continue
            sid = row[sid_i].strip()
            seq = int(row[seq_i].strip())
            arr = parse_gtfs_time(row[arr_i]) if arr_i < len(row) else None
            dep = parse_gtfs_time(row[dep_i]) if dep_i < len(row) else None
            dist = parse_fraction(row[dist_i]) if dist_i is not None and dist_i < len(row) else None
            trip_stops[tid].append((seq, sid, arr, dep, dist))
            if sid in stop_to_hubs:
                trips_hitting_hub.add(tid)

    # 8. Extract non-final hub stop events for relevant trips
    regular_trips: list[tuple[str, ZoneInfo, list[tuple[str, int | Fraction]]]] = []
    freq_trips: list[
        tuple[str, ZoneInfo, int | Fraction, list[tuple[str, int | Fraction]], list[tuple[int, int, int]]]
    ] = []
    min_dep_s: int | Fraction = 0
    max_dep_s: int | Fraction = 0

    for tid in trips_hitting_hub:
        stops = trip_stops[tid]
        if len(stops) <= 1:
            continue
        stops.sort(key=lambda x: x[0])
        deps = resolve_departure_times(stops)

        # Exclude the trip's final stop (index len(stops) - 1)
        hub_events: list[tuple[str, int | Fraction]] = []
        for idx in range(len(stops) - 1):
            sid = stops[idx][1]
            dep_s = deps[idx]
            if sid in stop_to_hubs and dep_s is not None:
                hub_events.append((sid, dep_s))
        if not hub_events:
            continue

        service_id, tz = trip_info[tid]
        if tid in freq_trip_ids:
            freqs = trip_freqs.get(tid)
            t0 = deps[0]
            if not freqs or t0 is None:
                continue
            freq_trips.append((service_id, tz, t0, hub_events, freqs))
            for st, et, _ in freqs:
                for _, dep_s in hub_events:
                    off = dep_s - t0
                    if st + off < min_dep_s:
                        min_dep_s = st + off
                    if et + off > max_dep_s:
                        max_dep_s = et + off
        else:
            regular_trips.append((service_id, tz, hub_events))
            for _, dep_s in hub_events:
                if dep_s < min_dep_s:
                    min_dep_s = dep_s
                if dep_s > max_dep_s:
                    max_dep_s = dep_s

    if not regular_trips and not freq_trips:
        return

    # 9. Candidate service dates and cached origins / active dates
    d_start = (win_start_dt - timedelta(seconds=math.ceil(max_dep_s)) - timedelta(days=2)).date()
    d_end = (win_end_dt - timedelta(seconds=math.floor(min_dep_s)) + timedelta(days=2)).date()
    candidate_dates = [d_start + timedelta(days=i) for i in range((d_end - d_start).days + 1)]

    used_services = {t[0] for t in regular_trips} | {t[0] for t in freq_trips}
    active_dates = {
        sid: [d for d in candidate_dates if is_service_active(sid, d, cal_rules, cal_exceptions)]
        for sid in used_services
    }
    used_tzs = {t[1] for t in regular_trips} | {t[1] for t in freq_trips}
    origin_cache = {
        (d, tz): service_day_origin_s(d, tz) for d in candidate_dates for tz in used_tzs
    }

    # 10. Count departures falling in [win_start_s, win_end_s)
    for sid, tz, hub_events in regular_trips:
        for d in active_dates[sid]:
            orig = origin_cache[(d, tz)]
            for stop_id, dep_s in hub_events:
                t_utc = orig + dep_s
                if win_start_s <= t_utc < win_end_s:
                    for hub_id in stop_to_hubs[stop_id]:
                        hub_counts[hub_id] += 1

    all_int_win = isinstance(win_start_s, int) and isinstance(win_end_s, int)
    for sid, tz, t0, hub_events, freqs in freq_trips:
        for d in active_dates[sid]:
            orig = origin_cache[(d, tz)]
            for st, et, hw in freqs:
                k_max = (et - st - 1) // hw
                for stop_id, dep_s in hub_events:
                    base = orig + st + (dep_s - t0)
                    if all_int_win and isinstance(base, int):
                        k_lo = (win_start_s - base + hw - 1) // hw
                        k_hi = (win_end_s - base - 1) // hw
                    else:
                        hw_f = Fraction(hw)
                        k_lo = math.ceil((win_start_s - base) / hw_f)
                        k_hi = math.ceil((win_end_s - base) / hw_f) - 1
                    lo = max(0, k_lo)
                    hi = min(k_max, k_hi)
                    if lo <= hi:
                        n = hi - lo + 1
                        for hub_id in stop_to_hubs[stop_id]:
                            hub_counts[hub_id] += n


def main() -> None:
    win_start_dt, win_end_dt = parse_utc_interval(Path("prompt.md"))
    win_start_s = dt_to_epoch_s(win_start_dt)
    win_end_s = dt_to_epoch_s(win_end_dt)

    hub_counts: dict[str, int] = {}
    feed_crosswalk: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in read_dict_rows(Path("data/hub_crosswalk.csv")):
        hub_id = row["hub_id"].strip()
        feed_id = row["feed_id"].strip()
        stop_id = row["stop_id"].strip()
        hub_counts.setdefault(hub_id, 0)
        feed_crosswalk[feed_id].append((hub_id, stop_id))

    feeds_root = Path("data/feeds")
    for feed_id, pairs in sorted(feed_crosswalk.items()):
        process_feed(
            feeds_root / feed_id,
            pairs,
            win_start_dt,
            win_end_dt,
            win_start_s,
            win_end_s,
            hub_counts,
        )

    Path("answer.json").write_text(
        json.dumps(hub_counts, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
```
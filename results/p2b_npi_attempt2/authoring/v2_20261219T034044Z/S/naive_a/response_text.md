```python
import csv
import json
import os
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def parse_interval(prompt_path="prompt.md"):
    with open(prompt_path, "r", encoding="utf-8") as f:
        text = f.read()
    m = re.search(
        r"\[\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s*,\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s*\)",
        text,
    )
    if not m:
        raise ValueError("Could not find UTC interval in prompt.md")
    start = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
    end = datetime.fromisoformat(m.group(2).replace("Z", "+00:00"))
    return start, end


def read_csv_dicts(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_gtfs_time(t_str):
    if not t_str:
        return None
    t_str = t_str.strip()
    if not t_str:
        return None
    parts = t_str.split(":")
    if len(parts) != 3:
        return None
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def parse_gtfs_date(d_str):
    d_str = d_str.strip()
    return date(int(d_str[0:4]), int(d_str[4:6]), int(d_str[6:8]))


def service_date_to_utc(service_date, seconds_since_midnight, tz):
    # GTFS noon minus 12 hours handles DST transitions cleanly
    noon_local = datetime(service_date.year, service_date.month, service_date.day, 12, 0, 0, tzinfo=tz)
    midnight_utc = noon_local.astimezone(timezone.utc) - timedelta(hours=12)
    return midnight_utc + timedelta(seconds=seconds_since_midnight)


def active_services_for_date(d, calendar_rows, calendar_dates_by_date):
    weekday_cols = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    wcol = weekday_cols[d.weekday()]
    active = set()
    for row in calendar_rows:
        sd = parse_gtfs_date(row["start_date"])
        ed = parse_gtfs_date(row["end_date"])
        if sd <= d <= ed and row.get(wcol, "0").strip() == "1":
            active.add(row["service_id"].strip())
    for sid, exc_type in calendar_dates_by_date.get(d, []):
        if exc_type == "1":
            active.add(sid)
        elif exc_type == "2":
            active.discard(sid)
    return active


def main():
    win_start, win_end = parse_interval("prompt.md")

    crosswalk_rows = read_csv_dicts(os.path.join("data", "hub_crosswalk.csv"))
    hub_counts = {row["hub_id"].strip(): 0 for row in crosswalk_rows}
    feed_stop_to_hubs = defaultdict(lambda: defaultdict(list))
    for row in crosswalk_rows:
        hub_id = row["hub_id"].strip()
        feed_id = row["feed_id"].strip()
        stop_id = row["stop_id"].strip()
        feed_stop_to_hubs[feed_id][stop_id].append(hub_id)

    feeds_dir = os.path.join("data", "feeds")
    if not os.path.isdir(feeds_dir):
        with open("answer.json", "w", encoding="utf-8") as f:
            json.dump(hub_counts, f, indent=2, sort_keys=True)
        return

    for feed_id in sorted(os.listdir(feeds_dir)):
        feed_path = os.path.join(feeds_dir, feed_id)
        if not os.path.isdir(feed_path) or feed_id not in feed_stop_to_hubs:
            continue

        stop_to_hubs = feed_stop_to_hubs[feed_id]

        # Agency timezones
        agencies = read_csv_dicts(os.path.join(feed_path, "agency.txt"))
        agency_tz = {}
        default_tz = timezone.utc
        for a in agencies:
            tz_name = a.get("agency_timezone", "").strip()
            tz = ZoneInfo(tz_name) if tz_name else timezone.utc
            default_tz = tz
            aid = a.get("agency_id", "").strip()
            agency_tz[aid] = tz

        # Routes -> agency_id
        routes = read_csv_dicts(os.path.join(feed_path, "routes.txt"))
        route_tz = {}
        for r in routes:
            rid = r.get("route_id", "").strip()
            aid = r.get("agency_id", "").strip()
            route_tz[rid] = agency_tz.get(aid, default_tz)

        # Calendar & calendar_dates
        calendar_rows = read_csv_dicts(os.path.join(feed_path, "calendar.txt"))
        calendar_dates_by_date = defaultdict(list)
        for row in read_csv_dicts(os.path.join(feed_path, "calendar_dates.txt")):
            d = parse_gtfs_date(row["date"])
            calendar_dates_by_date[d].append((row["service_id"].strip(), row["exception_type"].strip()))

        # Trips -> (service_id, tz)
        trips = {}
        for t in read_csv_dicts(os.path.join(feed_path, "trips.txt")):
            tid = t["trip_id"].strip()
            sid = t["service_id"].strip()
            rid = t.get("route_id", "").strip()
            trips[tid] = (sid, route_tz.get(rid, default_tz))

        # Frequencies (optional)
        freqs_by_trip = defaultdict(list)
        for fr in read_csv_dicts(os.path.join(feed_path, "frequencies.txt")):
            tid = fr["trip_id"].strip()
            st = parse_gtfs_time(fr.get("start_time"))
            et = parse_gtfs_time(fr.get("end_time"))
            hw = int(float(fr["headway_secs"].strip()))
            if st is not None and et is not None and hw > 0:
                freqs_by_trip[tid].append((st, et, hw))

        # Stop times grouped by trip_id
        st_by_trip = defaultdict(list)
        for st in read_csv_dicts(os.path.join(feed_path, "stop_times.txt")):
            tid = st["trip_id"].strip()
            seq = int(st["stop_sequence"].strip())
            stop_id = st["stop_id"].strip()
            dep_str = st.get("departure_time", "").strip()
            arr_str = st.get("arrival_time", "").strip()
            dep_s = parse_gtfs_time(dep_str if dep_str else arr_str)
            st_by_trip[tid].append((seq, stop_id, dep_s))

        # Determine candidate service dates (buffer +/- 2 days for UTC offsets and >24:00:00 trips)
        start_d = win_start.date() - timedelta(days=2)
        end_d = win_end.date() + timedelta(days=2)
        active_by_date = {}
        cur = start_d
        while cur <= end_d:
            active_by_date[cur] = active_services_for_date(cur, calendar_rows, calendar_dates_by_date)
            cur += timedelta(days=1)

        for tid, stops in st_by_trip.items():
            if tid not in trips or len(stops) < 2:
                continue
            sid, tz = trips[tid]
            stops.sort(key=lambda x: x[0])
            # Exclude final stop
            first_dep_s = stops[0][2]
            candidate_stops = [
                (stop_id, dep_s)
                for (seq, stop_id, dep_s) in stops[:-1]
                if stop_id in stop_to_hubs and dep_s is not None
            ]
            if not candidate_stops:
                continue

            trip_freqs = freqs_by_trip.get(tid)
            for sdate, active_sids in active_by_date.items():
                if sid not in active_sids:
                    continue
                if trip_freqs and first_dep_s is not None:
                    for f_start, f_end, hw in trip_freqs:
                        cur_start = f_start
                        while cur_start < f_end:
                            offset = cur_start - first_dep_s
                            for stop_id, dep_s in candidate_stops:
                                dep_utc = service_date_to_utc(sdate, dep_s + offset, tz)
                                if win_start <= dep_utc < win_end:
                                    for hub_id in stop_to_hubs[stop_id]:
                                        hub_counts[hub_id] += 1
                            cur_start += hw
                else:
                    for stop_id, dep_s in candidate_stops:
                        dep_utc = service_date_to_utc(sdate, dep_s, tz)
                        if win_start <= dep_utc < win_end:
                            for hub_id in stop_to_hubs[stop_id]:
                                hub_counts[hub_id] += 1

    with open("answer.json", "w", encoding="utf-8") as f:
        json.dump(hub_counts, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
```
```python
import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
WD_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def dt_to_us(dt: datetime) -> int:
    delta = dt.astimezone(timezone.utc) - EPOCH_UTC
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def parse_iso_utc(s: str) -> tuple[int, datetime]:
    s = s.strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    elif re.search(r"[+-]\d{4}$", s):
        s = s[:-2] + ":" + s[-2:]
    dt = datetime.fromisoformat(s).astimezone(timezone.utc)
    return dt_to_us(dt), dt


def parse_prompt_interval(prompt_text: str):
    iso_re = r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})"
    m = re.search(rf"([\[(])\s*`?({iso_re})`?\s*,\s*`?({iso_re})`?\s*([\])])", prompt_text)
    if m:
        left_inc = m.group(1) == "["
        s1, s2 = m.group(2), m.group(3)
        right_inc = m.group(4) == "]"
    else:
        matches = re.findall(iso_re, prompt_text)
        left_inc, right_inc = True, False
        s1, s2 = matches[0], matches[1]
    start_us, start_dt = parse_iso_utc(s1)
    end_us, end_dt = parse_iso_utc(s2)
    return start_us, end_us, left_inc, right_inc, start_dt.date(), end_dt.date()


def parse_gtfs_time_us(s: str):
    s = s.strip()
    if not s:
        return None
    h_str, m_str, sec_str = s.split(":")
    base = (int(h_str) * 3600 + int(m_str) * 60) * 1_000_000
    if "." in sec_str:
        val = base + Fraction(sec_str) * 1_000_000
        return int(val) if val.denominator == 1 else val
    return base + int(sec_str) * 1_000_000


@contextmanager
def open_gtfs_table(feed_src: Path, filename: str):
    if feed_src.is_dir():
        target = feed_src / filename
        if not target.is_file():
            yield None
            return
        with target.open("r", encoding="utf-8-sig", newline="") as f:
            yield f
    else:
        with zipfile.ZipFile(feed_src, "r") as zf:
            match = next(
                (n for n in zf.namelist() if Path(n).name == filename and not n.endswith("/")),
                None,
            )
            if match is None:
                yield None
                return
            with zf.open(match, "r") as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as f:
                    yield f


def iter_gtfs_dicts(feed_src: Path, filename: str):
    with open_gtfs_table(feed_src, filename) as f:
        if f is None:
            return
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return
        cols = [c.strip() for c in header]
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            yield {cols[i]: (row[i].strip() if i < len(row) else "") for i in range(len(cols))}


def resolve_trip_times(raw_rows):
    events = []
    for seq, _, stop_id, arr_s, dep_s, dist_s in raw_rows:
        arr = parse_gtfs_time_us(arr_s)
        dep = parse_gtfs_time_us(dep_s)
        if arr is None and dep is not None:
            arr = dep
        elif dep is None and arr is not None:
            dep = arr
        dist = None
        if dist_s:
            try:
                dist = Fraction(dist_s)
            except ValueError:
                dist = None
        events.append([seq, stop_id, arr, dep, dist])

    if any(e[3] is None for e in events):
        timed = [i for i, e in enumerate(events) if e[3] is not None]
        if not timed:
            return None
        for i in range(0, timed[0]):
            events[i][2] = events[i][3] = events[timed[0]][2]
        for i in range(timed[-1] + 1, len(events)):
            events[i][2] = events[i][3] = events[timed[-1]][3]
        for a, b in zip(timed, timed[1:]):
            if b <= a + 1:
                continue
            t_a, t_b = events[a][3], events[b][2]
            dists = [events[k][4] for k in range(a, b + 1)]
            use_dist = (
                all(d is not None for d in dists)
                and dists[-1] > dists[0]
                and all(dists[i] <= dists[i + 1] for i in range(len(dists) - 1))
            )
            for k in range(a + 1, b):
                frac = (
                    Fraction(events[k][4] - events[a][4], events[b][4] - events[a][4])
                    if use_dist
                    else Fraction(k - a, b - a)
                )
                val = t_a + frac * (t_b - t_a)
                if isinstance(val, Fraction) and val.denominator == 1:
                    val = int(val)
                events[k][2] = events[k][3] = val
    return events


def discover_inputs(prompt_text: str):
    data_dir = Path("data")
    csv_candidates = [
        Path(p) for p in re.findall(r"data/[\w./-]+\.csv", prompt_text) if Path(p).is_file()
    ]
    if not csv_candidates:
        all_csvs = sorted(data_dir.rglob("*.csv"))
        csv_candidates = [p for p in all_csvs if "crosswalk" in p.name.lower()] or all_csvs
    crosswalk_path = csv_candidates[0]

    feed_sources = {}
    discovered = []
    for st_file in sorted(data_dir.rglob("stop_times.txt")):
        if (st_file.parent / "trips.txt").is_file():
            discovered.append((st_file.parent.name, st_file.parent))
    for z_file in sorted(data_dir.rglob("*.zip")):
        discovered.append((z_file.stem, z_file))

    for name, src in discovered:
        feed_sources[name] = src
    for _, src in discovered:
        for row in iter_gtfs_dicts(src, "feed_info.txt"):
            fid = row.get("feed_id", "")
            if fid:
                feed_sources.setdefault(fid, src)
        agencies = list(iter_gtfs_dicts(src, "agency.txt"))
        if len(agencies) == 1 and agencies[0].get("agency_id"):
            feed_sources.setdefault(agencies[0]["agency_id"], src)

    return crosswalk_path, feed_sources


def main():
    prompt_text = Path("prompt.md").read_text(encoding="utf-8")
    start_us, end_us, left_inc, right_inc, utc_start_date, utc_end_date = parse_prompt_interval(
        prompt_text
    )

    def in_window(t_us) -> bool:
        if left_inc:
            if t_us < start_us:
                return False
        elif t_us <= start_us:
            return False
        return (t_us <= end_us) if right_inc else (t_us < end_us)

    crosswalk_path, feed_sources = discover_inputs(prompt_text)

    counts: dict[str, int] = {}
    feed_hub_stops: dict[str, set[tuple[str, str]]] = defaultdict(set)
    with crosswalk_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [c.strip() for c in next(reader)]
        i_hub = header.index("hub_id")
        i_feed = header.index("feed_id")
        i_stop = header.index("stop_id")
        for row in reader:
            if not row or not any(c.strip() for c in row):
                continue
            hub_id = row[i_hub].strip()
            feed_id = row[i_feed].strip()
            stop_id = row[i_stop].strip()
            counts.setdefault(hub_id, 0)
            feed_hub_stops[feed_id].add((hub_id, stop_id))

    anchor_cache: dict[tuple[str, object], int] = {}
    tz_cache: dict[str, ZoneInfo] = {}

    def get_anchor_us(tz_name: str, svc_date) -> int:
        key = (tz_name, svc_date)
        res = anchor_cache.get(key)
        if res is None:
            zi = tz_cache.get(tz_name)
            if zi is None:
                zi = ZoneInfo(tz_name)
                tz_cache[tz_name] = zi
            noon_local = datetime(svc_date.year, svc_date.month, svc_date.day, 12, 0, 0, tzinfo=zi)
            res = dt_to_us(noon_local) - 12 * 3600 * 1_000_000
            anchor_cache[key] = res
        return res

    for feed_id, hub_stop_pairs in feed_hub_stops.items():
        feed_src = feed_sources.get(feed_id)
        if feed_src is None:
            continue

        loc_type = {}
        children = defaultdict(list)
        for row in iter_gtfs_dicts(feed_src, "stops.txt"):
            sid = row.get("stop_id", "")
            lt = row.get("location_type", "")
            ps = row.get("parent_station", "")
            loc_type[sid] = lt
            if ps and lt in ("", "0"):
                children[ps].append(sid)

        explicit_stops = {sid for _, sid in hub_stop_pairs}
        hub_to_stops = defaultdict(set)
        for hub_id, sid in hub_stop_pairs:
            hub_to_stops[hub_id].add(sid)
            is_station = loc_type.get(sid) == "1" or (
                sid in children and loc_type.get(sid, "") == ""
            )
            if is_station and not any(c in explicit_stops for c in children.get(sid, ())):
                hub_to_stops[hub_id].update(children[sid])

        stop_to_hubs: dict[str, list[str]] = defaultdict(list)
        for hub_id, sids in hub_to_stops.items():
            for sid in sids:
                stop_to_hubs[sid].append(hub_id)
        if not stop_to_hubs:
            continue

        agency_tz = {}
        default_tz = "UTC"
        agencies = list(iter_gtfs_dicts(feed_src, "agency.txt"))
        if agencies:
            default_tz = agencies[0].get("agency_timezone", "") or "UTC"
        for row in agencies:
            aid = row.get("agency_id", "")
            atz = row.get("agency_timezone", "")
            if atz:
                agency_tz[aid] = atz
                if not aid:
                    default_tz = atz

        route_tz = {}
        for row in iter_gtfs_dicts(feed_src, "routes.txt"):
            rid = row.get("route_id", "")
            aid = row.get("agency_id", "")
            route_tz[rid] = agency_tz.get(aid, default_tz)

        trip_info = {}
        for row in iter_gtfs_dicts(feed_src, "trips.txt"):
            tid = row.get("trip_id", "")
            rid = row.get("route_id", "")
            sid = row.get("service_id", "")
            if tid:
                trip_info[tid] = (sid, route_tz.get(rid, default_tz))
        if not trip_info:
            continue

        calendars = {}
        for row in iter_gtfs_dicts(feed_src, "calendar.txt"):
            sid = row.get("service_id", "")
            s_d = row.get("start_date", "").replace("-", "")
            e_d = row.get("end_date", "").replace("-", "")
            wds = tuple(row.get(w, "0") == "1" for w in WD_NAMES)
            calendars[sid] = (s_d, e_d, wds)

        cal_exceptions = defaultdict(list)
        for row in iter_gtfs_dicts(feed_src, "calendar_dates.txt"):
            sid = row.get("service_id", "")
            d_str = row.get("date", "").replace("-", "")
            exc = row.get("exception_type", "")
            if sid and d_str and exc in ("1", "2"):
                cal_exceptions[d_str].append((sid, exc))

        freq_by_trip = defaultdict(list)
        freq_trip_ids = set()
        for row in iter_gtfs_dicts(feed_src, "frequencies.txt"):
            tid = row.get("trip_id", "")
            if tid not in trip_info:
                continue
            freq_trip_ids.add(tid)
            st_us = parse_gtfs_time_us(row.get("start_time", ""))
            et_us = parse_gtfs_time_us(row.get("end_time", ""))
            hw_s = row.get("headway_secs", "")
            if st_us is None or et_us is None or not hw_s:
                continue
            hw_us = Fraction(hw_s) * 1_000_000 if "." in hw_s else int(hw_s) * 1_000_000
            if isinstance(hw_us, Fraction) and hw_us.denominator == 1:
                hw_us = int(hw_us)
            if hw_us > 0 and et_us > st_us:
                freq_by_trip[tid].append((st_us, et_us, hw_us))

        st_by_trip = defaultdict(list)
        with open_gtfs_table(feed_src, "stop_times.txt") as f:
            if f is None:
                continue
            reader = csv.reader(f)
            header = [c.strip() for c in next(reader, [])]
            if not header:
                continue
            col_idx = {name: i for i, name in enumerate(header)}
            i_trip = col_idx["trip_id"]
            i_seq = col_idx["stop_sequence"]
            i_stop = col_idx["stop_id"]
            i_arr = col_idx.get("arrival_time")
            i_dep = col_idx.get("departure_time")
            i_dist = col_idx.get("shape_dist_traveled")
            for row_num, row in enumerate(reader):
                if not row:
                    continue
                tid = row[i_trip].strip()
                if tid not in trip_info:
                    continue
                seq_s = row[i_seq].strip()
                if not seq_s:
                    continue
                st_by_trip[tid].append(
                    (
                        int(seq_s),
                        row_num,
                        row[i_stop].strip(),
                        row[i_arr].strip() if i_arr is not None and i_arr < len(row) else "",
                        row[i_dep].strip() if i_dep is not None and i_dep < len(row) else "",
                        row[i_dist].strip() if i_dist is not None and i_dist < len(row) else "",
                    )
                )

        prepared_regular = []
        prepared_freq = []
        max_gtfs_us = 0

        for tid, raw_rows in st_by_trip.items():
            if len(raw_rows) <= 1:
                continue
            raw_rows.sort(key=lambda r: (r[0], r[1]))
            if not any(r[2] in stop_to_hubs for r in raw_rows[:-1]):
                continue
            events = resolve_trip_times(raw_rows)
            if not events:
                continue

            if tid in freq_trip_ids:
                windows = freq_by_trip.get(tid)
                if not windows:
                    continue
                first_dep = events[0][3]
                offsets = []
                for _, sid, _, dep_us, _ in events[:-1]:
                    hubs = stop_to_hubs.get(sid)
                    if hubs:
                        off = dep_us - first_dep
                        offsets.append((off, hubs))
                        for _, et_us, _ in windows:
                            if et_us + off > max_gtfs_us:
                                max_gtfs_us = et_us + off
                if offsets:
                    prepared_freq.append((tid, windows, offsets))
            else:
                hub_deps = []
                for _, sid, _, dep_us, _ in events[:-1]:
                    hubs = stop_to_hubs.get(sid)
                    if hubs:
                        hub_deps.append((dep_us, hubs))
                        if dep_us > max_gtfs_us:
                            max_gtfs_us = dep_us
                if hub_deps:
                    prepared_regular.append((tid, hub_deps))

        if not prepared_regular and not prepared_freq:
            continue

        days_back = int(max_gtfs_us // (86400 * 1_000_000)) + 3
        d_cur = utc_start_date - timedelta(days=days_back)
        d_last = utc_end_date + timedelta(days=2)

        service_dates = defaultdict(list)
        while d_cur <= d_last:
            d_str = d_cur.strftime("%Y%m%d")
            wd = d_cur.weekday()
            active = {
                sid
                for sid, (s_d, e_d, wds) in calendars.items()
                if s_d <= d_str <= e_d and wds[wd]
            }
            for sid, exc in cal_exceptions.get(d_str, ()):
                if exc == "1":
                    active.add(sid)
                elif exc == "2":
                    active.discard(sid)
            for sid in active:
                service_dates[sid].append(d_cur)
            d_cur += timedelta(days=1)

        for tid, hub_deps in prepared_regular:
            svc_id, tz_name = trip_info[tid]
            for svc_date in service_dates.get(svc_id, ()):
                anchor = get_anchor_us(tz_name, svc_date)
                for dep_us, hubs in hub_deps:
                    if in_window(anchor + dep_us):
                        for h in hubs:
                            counts[h] += 1

        for tid, windows, offsets in prepared_freq:
            svc_id, tz_name = trip_info[tid]
            for svc_date in service_dates.get(svc_id, ()):
                anchor = get_anchor_us(tz_name, svc_date)
                for st_us, et_us, hw_us in windows:
                    n_trips = int(-((st_us - et_us) // hw_us))
                    for off_us, hubs in offsets:
                        base = anchor + off_us + st_us
                        k_lo = max(0, int((start_us - base) // hw_us) - 1)
                        k_hi = min(n_trips, int((end_us - base) // hw_us) + 2)
                        hit = sum(
                            1
                            for k in range(k_lo, k_hi)
                            if st_us + k * hw_us < et_us and in_window(base + k * hw_us)
                        )
                        if hit:
                            for h in hubs:
                                counts[h] += hit

    with Path("answer.json").open("w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
```
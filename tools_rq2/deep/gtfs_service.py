"""RQ2 Family S Active Non-Oracle Tool: Multi-Feed GTFS Service-Day & Departure Expander.

Implements ONLY Knowledge Capsule K_S:
  - `departures <feed_dir> [<feed_dir> ...] --date YYYYMMDD --out <departures.csv> [--tz IANA] [--prev-day] [--stop-events <path>]`
  - Evaluates service_id activation per feed from optional `calendar.txt` + `calendar_dates.txt`
    overrides (`exception_type=1` add, `exception_type=2` remove), strictly isolating namespaces
    across feeds (`feed_id`).
  - Expands `frequencies.txt` (`exact_times=1`: `start_time, start_time + headway_secs, ... < end_time`;
    template trip's own `stop_times` define relative offsets, NOT an extra departure).
  - Converts GTFS `HH:MM:SS` times (including `>= 24:00:00`) using the GTFS Specification
    **"noon minus 12 hours"** service-day anchor in `agency_timezone` (handling DST days
    accurately via stdlib `zoneinfo`).
  - Writes the `service_date` column as YYYY-MM-DD.
  - With `--prev-day`, also evaluates service date `D - 1` and appends trips whose departure
    occurs at GTFS time `>= 24:00:00`.

DOES NOT DO (O2 non-oracle contract):
  - Does NOT filter specific routes or agencies.
  - Does NOT filter to a target UTC/local time window.
  - Does NOT map stops to regional hubs via a crosswalk.
  - Does NOT count departures or compute headway statistics.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

WEEKDAY_COLS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_gtfs_hms(hms: str) -> int:
    parts = hms.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS HH:MM:SS timestamp: {hms!r}")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def format_gtfs_hms(secs: int) -> str:
    h, rem = divmod(int(secs), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def service_day_anchor_utc(service_date: date, tz_name: str) -> tuple[datetime, ZoneInfo]:
    """GTFS Schedule spec: 'noon minus 12h' on the service date in agency_timezone."""
    tz = ZoneInfo(tz_name)
    noon_local = datetime(service_date.year, service_date.month, service_date.day, 12, 0, 0, tzinfo=tz)
    anchor_utc = noon_local.astimezone(timezone.utc) - timedelta(hours=12)
    return anchor_utc, tz


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _resolve_agency_tz(feed_dir: Path, tz_override: str | None) -> str:
    if tz_override:
        return tz_override
    agencies = _read_csv_rows(feed_dir / "agency.txt")
    for row in agencies:
        tz = (row.get("agency_timezone") or "").strip()
        if tz:
            return tz
    raise ValueError(f"Could not determine agency_timezone from {feed_dir / 'agency.txt'}; pass --tz")


def active_services_for_date(feed_dir: Path, yyyymmdd: str) -> tuple[set[str], dict[str, int]]:
    d = date(int(yyyymmdd[:4]), int(yyyymmdd[4:6]), int(yyyymmdd[6:8]))
    wd_col = WEEKDAY_COLS[d.weekday()]
    active: set[str] = set()
    stats = {"from_calendar": 0, "added_exception": 0, "removed_exception": 0}

    cal_p = feed_dir / "calendar.txt"
    cd_p = feed_dir / "calendar_dates.txt"
    if not cal_p.exists() and not cd_p.exists():
        raise ValueError(f"Feed {feed_dir} has neither calendar.txt nor calendar_dates.txt")

    for row in _read_csv_rows(cal_p):
        sid = row["service_id"].strip()
        sd = row["start_date"].strip()
        ed = row["end_date"].strip()
        if sd <= yyyymmdd <= ed and row.get(wd_col, "0").strip() == "1":
            active.add(sid)
            stats["from_calendar"] += 1

    for row in _read_csv_rows(cd_p):
        if row.get("date", "").strip() != yyyymmdd:
            continue
        sid = row["service_id"].strip()
        et = row.get("exception_type", "").strip()
        if et == "1":
            if sid not in active:
                active.add(sid)
                stats["added_exception"] += 1
        elif et == "2":
            if sid in active:
                active.discard(sid)
                stats["removed_exception"] += 1

    return active, stats


def expand_departures(
    feed_dirs: list[str],
    date_str: str,
    out_csv: str,
    *,
    tz_override: str | None = None,
    include_prev_day: bool = False,
    stop_events_csv: str | None = None,
    allow_inexact: bool = False,
) -> dict[str, int]:
    raw_dates = [d.strip() for d in str(date_str).split(",") if d.strip()]
    if not raw_dates:
        raise ValueError(f"Invalid --date {date_str!r}; expected YYYYMMDD (or comma-separated YYYYMMDD values)")
    target_dates: list[date] = []
    seen_targets: set[date] = set()
    for ds in raw_dates:
        if len(ds) != 8 or not ds.isdigit():
            raise ValueError(f"Invalid --date {ds!r}; expected YYYYMMDD")
        td = date(int(ds[:4]), int(ds[4:6]), int(ds[6:8]))
        if td not in seen_targets:
            seen_targets.add(td)
            target_dates.append(td)

    # Order service dates chronologically; if D-1 is already requested directly, evaluate it once as full day (is_prev=False)
    eval_map: dict[date, bool] = {}
    for td in target_dates:
        eval_map[td] = False
    if include_prev_day:
        for td in target_dates:
            pd_prev = td - timedelta(days=1)
            if pd_prev not in eval_map:
                eval_map[pd_prev] = True
    eval_dates: list[tuple[date, bool]] = sorted(eval_map.items(), key=lambda x: x[0])

    dep_rows: list[dict] = []
    stop_rows: list[dict] = []
    seen_dep_keys: set[tuple[str, str, str, int]] = set()
    seen_stop_keys: set[tuple[str, str, str, int, int]] = set()
    total_freq_templates = 0
    max_gtfs_sec = 0

    for fstr in feed_dirs:
        fdir = Path(fstr)
        if not fdir.is_dir():
            raise ValueError(f"GTFS feed directory not found: {fdir}")
        feed_id = fdir.name
        tz_name = _resolve_agency_tz(fdir, tz_override)

        routes = {r["route_id"].strip(): r for r in _read_csv_rows(fdir / "routes.txt")}
        trips = _read_csv_rows(fdir / "trips.txt")
        if not trips:
            raise ValueError(f"Feed {fdir} missing or empty trips.txt")

        st_by_trip: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        for row in _read_csv_rows(fdir / "stop_times.txt"):
            tid = row["trip_id"].strip()
            seq = int(row["stop_sequence"])
            sid = row["stop_id"].strip()
            dep_t = (row.get("departure_time") or row.get("arrival_time") or "").strip()
            if dep_t:
                st_by_trip[tid].append((seq, sid, parse_gtfs_hms(dep_t)))
        for tid in st_by_trip:
            st_by_trip[tid].sort(key=lambda x: x[0])

        freq_by_trip: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in _read_csv_rows(fdir / "frequencies.txt"):
            ex = (row.get("exact_times") or "0").strip()
            if ex != "1" and not allow_inexact:
                raise ValueError(
                    f"Feed {feed_id} frequencies.txt trip {row.get('trip_id')} has exact_times={ex!r} != '1'; "
                    "pass --allow-inexact to expand non-exact headway windows."
                )
            freq_by_trip[row["trip_id"].strip()].append(row)

        for sdate, is_prev in eval_dates:
            sdate_str = sdate.strftime("%Y%m%d")
            act_sids, s_stats = active_services_for_date(fdir, sdate_str)
            anchor_utc, tz_obj = service_day_anchor_utc(sdate, tz_name)
            n_dep_feed = 0
            n_freq_feed = 0

            for tr in trips:
                sid = tr["service_id"].strip()
                if sid not in act_sids:
                    continue
                tid = tr["trip_id"].strip()
                rid = tr["route_id"].strip()
                rshort = (routes.get(rid, {}).get("route_short_name") or "").strip()
                stops_list = st_by_trip.get(tid)
                if not stops_list:
                    continue

                base_dep = stops_list[0][2]
                origin_stop = stops_list[0][1]
                rel_stops = [
                    (seq, st_id, t_sec - base_dep, idx == len(stops_list) - 1)
                    for idx, (seq, st_id, t_sec) in enumerate(stops_list)
                ]

                if tid in freq_by_trip:
                    n_freq_feed += 1
                    total_freq_templates += 1
                    inst_starts: list[tuple[int, bool]] = []
                    for fr in freq_by_trip[tid]:
                        t0 = parse_gtfs_hms(fr["start_time"])
                        t1 = parse_gtfs_hms(fr["end_time"])
                        hw = int(fr["headway_secs"])
                        if hw <= 0:
                            raise ValueError(f"Invalid headway_secs={hw} for trip {tid}")
                        cur = t0
                        while cur < t1:
                            inst_starts.append((cur, True))
                            cur += hw
                else:
                    inst_starts = [(base_dep, False)]

                for inst_idx, (dep_sec, is_freq) in enumerate(inst_starts):
                    max_gtfs_sec = max(max_gtfs_sec, dep_sec)
                    if is_prev and dep_sec < 86400:
                        # For prev service day, check whether any stop event crosses >= 24:00:00
                        last_sec = dep_sec + rel_stops[-1][2]
                        if last_sec < 86400:
                            continue
                    if not (is_prev and dep_sec < 86400):
                        dep_key = (feed_id, sdate_str, tid, inst_idx)
                        if dep_key not in seen_dep_keys:
                            seen_dep_keys.add(dep_key)
                            dt_utc = anchor_utc + timedelta(seconds=dep_sec)
                            dt_loc = dt_utc.astimezone(tz_obj)
                            dep_rows.append({
                                "feed_id": feed_id,
                                "service_date": sdate.isoformat(),
                                "from_prev_service_day": 1 if is_prev else 0,
                                "trip_id": tid,
                                "instance_idx": inst_idx,
                                "route_id": rid,
                                "route_short_name": rshort,
                                "service_id": sid,
                                "origin_stop_id": origin_stop,
                                "origin_gtfs_time": format_gtfs_hms(dep_sec),
                                "origin_epoch_utc": int(dt_utc.timestamp()),
                                "origin_iso_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "origin_iso_local": dt_loc.isoformat(),
                                "is_frequency_based": 1 if is_freq else 0,
                            })
                            n_dep_feed += 1

                    if stop_events_csv:
                        for st_seq, st_id, rel_off, is_final in rel_stops:
                            st_sec = dep_sec + rel_off
                            if is_prev and st_sec < 86400:
                                continue
                            st_key = (feed_id, sdate_str, tid, inst_idx, st_seq)
                            if st_key in seen_stop_keys:
                                continue
                            seen_stop_keys.add(st_key)
                            dt_utc_s = anchor_utc + timedelta(seconds=st_sec)
                            stop_rows.append({
                                "feed_id": feed_id,
                                "service_date": sdate.isoformat(),
                                "from_prev_service_day": 1 if is_prev else 0,
                                "trip_id": tid,
                                "instance_idx": inst_idx,
                                "route_id": rid,
                                "stop_id": st_id,
                                "gtfs_time": format_gtfs_hms(st_sec),
                                "epoch_utc": int(dt_utc_s.timestamp()),
                                "iso_utc": dt_utc_s.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "is_final_stop": 1 if is_final else 0,
                                "is_frequency_based": 1 if is_freq else 0,
                            })

            print(
                f"GTFS_FEED feed={feed_id} date={sdate_str} (prev={int(is_prev)}) tz={tz_name} "
                f"anchor_utc={anchor_utc.strftime('%Y-%m-%dT%H:%M:%SZ')} | "
                f"active_services={len(act_sids)} {s_stats} | freq_templates={n_freq_feed} departures={n_dep_feed}"
            )

    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dep_fields = [
        "feed_id", "service_date", "from_prev_service_day", "trip_id", "instance_idx",
        "route_id", "route_short_name", "service_id", "origin_stop_id", "origin_gtfs_time",
        "origin_epoch_utc", "origin_iso_utc", "origin_iso_local", "is_frequency_based",
    ]
    with out_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=dep_fields)
        w.writeheader()
        w.writerows(dep_rows)

    if stop_events_csv:
        sp = Path(stop_events_csv)
        sp.parent.mkdir(parents=True, exist_ok=True)
        st_fields = [
            "feed_id", "service_date", "from_prev_service_day", "trip_id", "instance_idx",
            "route_id", "stop_id", "gtfs_time", "epoch_utc", "iso_utc", "is_final_stop", "is_frequency_based",
        ]
        with sp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=st_fields)
            w.writeheader()
            w.writerows(stop_rows)

    print(
        f"Done: wrote {len(dep_rows)} departures to {out_p} "
        f"(freq_templates={total_freq_templates}, max_gtfs_time={format_gtfs_hms(max_gtfs_sec)})"
    )
    return {"departures": len(dep_rows), "stop_events": len(stop_rows), "freq_templates": total_freq_templates}


def _run_selftest(data_dir: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        fdir = Path(td) / "op_a"
        fdir.mkdir()
        (fdir / "agency.txt").write_text("agency_id,agency_name,agency_url,agency_timezone\nA,OpA,https://a.test,Europe/Vienna\n", encoding="utf-8")
        (fdir / "routes.txt").write_text("route_id,route_short_name\nR1,10\n", encoding="utf-8")
        (fdir / "trips.txt").write_text("route_id,service_id,trip_id\nR1,S1,T1\n", encoding="utf-8")
        (fdir / "stop_times.txt").write_text(
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,00:00:00,00:00:00,ST1,1\nT1,00:10:00,00:10:00,ST2,2\n",
            encoding="utf-8",
        )
        # calendar_dates-only feed on DST fall-back day 2026-10-25 (noon-12h = 2026-10-24T23:00:00Z!)
        (fdir / "calendar_dates.txt").write_text("service_id,date,exception_type\nS1,20261025,1\n", encoding="utf-8")
        (fdir / "frequencies.txt").write_text(
            "trip_id,start_time,end_time,headway_secs,exact_times\nT1,01:00:00,02:00:00,1800,1\n",
            encoding="utf-8",
        )
        out = Path(td) / "deps.csv"
        st = expand_departures([str(fdir)], "20261025", str(out))
        rows = _read_csv_rows(out)
        assert st["departures"] == 2 and rows[0]["origin_iso_utc"] == "2026-10-25T00:00:00Z", f"Unexpected {rows}"
        print(f"SELFTEST OK: {st} dst_first_utc={rows[0]['origin_iso_utc']} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Expand GTFS service-day departures across one or more feeds (DST-aware).")
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_d = sub.add_parser("departures", help="Expand scheduled departures for service date YYYYMMDD")
    p_d.add_argument("feed_dirs", nargs="+", help="One or more GTFS feed directories")
    p_d.add_argument(
        "--date",
        required=True,
        help="Local service date(s) YYYYMMDD in each feed's agency_timezone (comma-separated to expand multiple dates without duplicate --prev-day rows)",
    )
    p_d.add_argument("--out", required=True, help="Output departures CSV path (service_date is written YYYY-MM-DD)")
    p_d.add_argument("--tz", default=None, help="Optional IANA timezone override")
    p_d.add_argument("--prev-day", action="store_true", help="Also include D-1 trips with times >= 24:00:00")
    p_d.add_argument("--stop-events", default=None, help="Optional output CSV of all expanded stop-level events (service_date is written YYYY-MM-DD)")
    p_d.add_argument("--allow-inexact", action="store_true", help="Allow expanding frequencies with exact_times=0")

    args = ap.parse_args()
    try:
        if args.selftest is not None:
            _run_selftest(args.selftest)
            return
        if args.cmd == "departures":
            expand_departures(
                args.feed_dirs,
                args.date,
                args.out,
                tz_override=args.tz,
                include_prev_day=args.prev_day,
                stop_events_csv=args.stop_events,
                allow_inexact=args.allow_inexact,
            )
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Transit pairs (family S) of the tool-depth study; called by `benchmarks/gen_v3_depth.py`.

Both items of a pair count the same departures; only the service day differs:
  - `active`: day D is a daylight-saving transition day, so "noon minus 12 hours" is not local midnight;
  - `twin`  : one week earlier, where the two are the same.

Design of one pair (minutes are counted from the time origin of D):
  - the UTC window opens at minute 32..56 and lasts 216..264 minutes, drawn per pair;
  - every hub has departures of D 4..28 minutes inside and outside both window edges, and departures of
    D-1 (GTFS time 24:00:00 or later) around the edges as well. On a spring day the first of those falls
    60 minutes after the origin of D, hence none can stand before the window opens;
  - relative to the window all departures stand at the same minutes in both items, so the answers agree;
  - trip ids and file order are shuffled and say nothing about the role of a trip.

A hub is redrawn until all ten wrong time origins (`WRONG_ORIGINS`) miscount it on the active item and
count it right on the twin, and all eleven ways to skip a step (`SKIPPED_STEPS`) miscount it on both.
The same conditions are checked again on the written files. Nothing is relaxed: a seed that fails is
rejected. Drawing uses the seed alone, never a model result. `gen_rq2_rns.py` is imported, not changed.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools_rq2.gtfs_service import expand_departures as expand_deep  # noqa: E402
from tools_rq2.gtfs_service import service_day_anchor_utc  # noqa: E402
from tools_rq2.shallow.gtfs_service import expand_departures as expand_shallow  # noqa: E402
from tools_rq2.shallow.gtfs_service import format_gtfs_hms, parse_gtfs_hms  # noqa: E402

UTC = timezone.utc
DAY = timedelta(days=1)
DAY_S = 86400
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

N_HUBS = 8
START_MIN = (32, 56)     # window start, minutes after the time origin of D
LENGTH_MIN = (216, 264)  # window length
EDGE_MIN = (4, 28)       # distance of the edge departures from a window edge; a one-hour error moves them across
TWIN_SHIFT = timedelta(days=7)
RUN_SECONDS = 600        # every trip reaches the terminus ten minutes later
# A hub needs about three draws. The caps only turn an impossible design into a refusal.
MAX_DRAWS_PER_HUB = 200
MAX_PLANS = 50

S_KEY_TRAP = "trap_midnight_plus_offset"
S_OTHER_TRAPS = frozenset({
    "trap_ignore_frequencies", "trap_ignore_calendar_dates", "trap_drop_prev_service_day",
    "trap_freq_inclusive_end", "trap_concat_ids_collide",
})
LOCAL_CLOCK_FILE = "local_clock.json"

# Word for word the prompt of the frozen generator (compared in the unit tests).
PROMPT = """The regional transit platform keys scheduled vehicle departures by UTC. Operator GTFS Schedule feeds are stored under `data/feeds/<operator>/`, and hub stop mappings are in `data/hub_crosswalk.csv` (`hub_id`, `feed_id`, `stop_id`).

For each `hub_id` in `data/hub_crosswalk.csv`, count scheduled vehicle departures (a trip's stop event at any of that hub's stops, excluding the trip's final stop) whose departure instant falls in the UTC half-open interval `[{start}, {end})`.

Write `answer.json` mapping each `hub_id` (string) to its integer departure count.
"""


class PairRejected(RuntimeError):
    """This seed cannot produce a valid pair; the whole pair moves to the next backup seed."""


# ---------------------------------------------------------------------------
# Ways to place a departure in time, right and wrong
# ---------------------------------------------------------------------------
# (service day, GTFS seconds, zone, D, window start, window end) -> comparable (time, start, end), None = dropped
Placed = tuple[Any, Any, Any] | None
Origin = Callable[[date, int, ZoneInfo, date, datetime, datetime], Placed]


def _naive(d: date) -> datetime:
    return datetime(d.year, d.month, d.day)


def _sec(s: int) -> timedelta:
    return timedelta(seconds=s)


def _rule(d: date, z: ZoneInfo) -> datetime:
    """The key rule: local noon, converted to UTC, minus 12 hours."""
    return _naive(d).replace(hour=12, tzinfo=z).astimezone(UTC) - timedelta(hours=12)


def _midnight(d: date, z: ZoneInfo) -> datetime:
    return _naive(d).replace(tzinfo=z).astimezone(UTC)


def _local_noon_minus_12h(d: date, z: ZoneInfo) -> datetime:
    """Subtraction in local time; Python keeps the wall clock, so this is local midnight."""
    return (_naive(d).replace(hour=12, tzinfo=z) - timedelta(hours=12)).astimezone(UTC)


def _clock(d: date, s: int, z: ZoneInfo, fold: int = 0) -> datetime:
    return (_naive(d) + _sec(s)).replace(tzinfo=z, fold=fold).astimezone(UTC)


def _wall(t: datetime, z: ZoneInfo) -> datetime:
    return t.astimezone(z).replace(tzinfo=None)


def _clock_or_drop(d: date, s: int, z: ZoneInfo, _day: date, a: datetime, b: datetime) -> Placed:
    t = _clock(d, s, z)
    return (t, a, b) if _wall(t, z) == _naive(d) + _sec(s) else None


def _with_offset_at(d: date, s: int, at: datetime, z: ZoneInfo) -> datetime:
    offset = at.astimezone(z).utcoffset()
    assert offset is not None
    return (_naive(d) + _sec(s) - offset).replace(tzinfo=UTC)


ORIGINS: dict[str, Origin] = {
    "rule": lambda d, s, z, day, a, b: (_rule(d, z) + _sec(s), a, b),
    # Ten wrong time origins: right on an ordinary day, wrong around a transition.
    "midnight_utc_plus_seconds": lambda d, s, z, day, a, b: (_midnight(d, z) + _sec(s), a, b),
    "local_noon_minus_12h": lambda d, s, z, day, a, b: (_local_noon_minus_12h(d, z) + _sec(s), a, b),
    "local_clock": lambda d, s, z, day, a, b: (_clock(d, s, z), a, b),
    "local_clock_second_fold": lambda d, s, z, day, a, b: (_clock(d, s, z, 1), a, b),
    "local_clock_drop_nonexistent": _clock_or_drop,
    "window_to_local_clock": lambda d, s, z, day, a, b: (_naive(d) + _sec(s), _wall(a, z), _wall(b, z)),
    "origin_of_D_for_both_days": lambda d, s, z, day, a, b: (_rule(day, z) - (day - d) + _sec(s), a, b),
    "origin_of_previous_day_for_both_days": (
        lambda d, s, z, day, a, b: (_rule(day - DAY, z) + (d - day + DAY) + _sec(s), a, b)
    ),
    "offset_at_window_start": lambda d, s, z, day, a, b: (_with_offset_at(d, s, a, z), a, b),
    "offset_at_window_end": lambda d, s, z, day, a, b: (_with_offset_at(d, s, b, z), a, b),
    # Wrong on every day.
    "gtfs_time_read_as_utc": lambda d, s, z, day, a, b: ((_naive(d) + _sec(s)).replace(tzinfo=UTC), a, b),
    "old_fixed_interval_0015_0345": lambda d, s, z, day, a, b: (s % DAY_S, 900, 13500),
}
_ALWAYS_WRONG = ("gtfs_time_read_as_utc", "old_fixed_interval_0015_0345")
WRONG_ORIGINS: tuple[str, ...] = tuple(k for k in ORIGINS if k != "rule" and k not in _ALWAYS_WRONG)

FILTERS: dict[str, Callable[[Any, Any, Any], bool]] = {
    "both": lambda t, a, b: a <= t < b,
    "start": lambda t, a, b: a <= t,
    "end": lambda t, a, b: t < b,
    "none": lambda t, a, b: True,
}
# method -> (time origin, window filter for D, window filter for D-1, service days read)
METHODS: dict[str, tuple[str, str, str, str]] = {
    **{k: (k, "both", "both", "both days") for k in ORIGINS},
    "no_window": ("rule", "none", "none", "both days"),
    "only_window_start": ("rule", "start", "start", "both days"),
    "only_window_end": ("rule", "end", "end", "both days"),
    "no_window_for_previous_day": ("rule", "both", "none", "both days"),
    "no_window_for_D": ("rule", "none", "both", "both days"),
    "midnight_and_only_window_start": ("midnight_utc_plus_seconds", "start", "start", "both days"),
    "midnight_and_only_window_end": ("midnight_utc_plus_seconds", "end", "end", "both days"),
    "service_day_D_only": ("rule", "both", "both", "D"),
    "previous_day_only": ("rule", "both", "both", "D-1"),
}
SKIPPED_STEPS: tuple[str, ...] = tuple(k for k in METHODS if k != "rule" and k not in WRONG_ORIGINS)


def counts_event(method: str, d: date, s: int, z: ZoneInfo, day: date, a: datetime, b: datetime) -> bool:
    """Does `method` count a departure at GTFS time `s` of service day `d`, asked about day `day`?"""
    origin, for_day, for_prev, days = METHODS[method]
    if (days == "D" and d != day) or (days == "D-1" and d == day):
        return False
    placed = ORIGINS[origin](d, s, z, day, a, b)
    return placed is not None and FILTERS[for_day if d == day else for_prev](*placed)


# ---------------------------------------------------------------------------
# Plan of a pair
# ---------------------------------------------------------------------------
def draw_hub(rng: random.Random, a: int, b: int, spring: bool) -> dict[str, Any]:
    """Departures of one hub in minutes after the origin of D; the window is [a, b).

    `d` and `prev`: scheduled trips of D and D-1 (op_alpha); `freq`: frequency trip (start, headway,
    departures, end time an exact multiple); `removed`: trips of the service cancelled on D; `beta`: op_beta.
    """
    near, far = EDGE_MIN
    before, after = range(a - far, a - near + 1), range(b + near, b + far + 1)
    early, late = range(a + near, a + far + 1), range(b - far, b - near + 1)

    def pick(pool: range, lo: int, hi: int) -> list[int]:
        return rng.sample(pool, rng.randint(lo, hi))

    d = pick(before, 2, 4) + pick(early, 2, 4) + pick(late, 2, 4) + pick(after, 2, 4)
    first = 62 if spring else a + near
    prev = [] if spring else pick(before, 1, 3)
    prev = prev + pick(range(first, a + 57), 1, 3) + pick(late, 1, 3) + pick(after, 1, 3)
    headway, n = rng.choice((15, 20, 25)), rng.choice((4, 5))
    start = a + 32 + 5 * rng.randint(0, 2)
    return {
        "d": sorted(d), "prev": sorted(prev), "freq": (start, headway, n, rng.random() < 0.75),
        "removed": sorted(rng.sample(range(a + 40, b - 40), 3)),
        "beta": sorted(rng.sample(range(a + 32, b - 32), rng.randint(3, 4))),
    }


def hub_minutes(h: dict[str, Any]) -> list[tuple[int, bool]]:
    """All real departures of a hub as (minute, belongs to D-1)."""
    start, headway, n, _ = h["freq"]
    of_day = [*h["d"], *(start + headway * k for k in range(n)), *h["beta"]]
    return [(m, False) for m in of_day] + [(m, True) for m in h["prev"]]


def hub_counts(h: dict[str, Any], a: int, b: int, day: date, tz: str) -> dict[str, int]:
    """Count of the hub under every method; refuses departures outside the GTFS hours of their service day."""
    z, prev = ZoneInfo(tz), day - DAY
    origin, origin_prev = service_day_anchor_utc(day, tz)[0], service_day_anchor_utc(prev, tz)[0]
    t0, t1 = origin + timedelta(minutes=a), origin + timedelta(minutes=b)
    rows = []
    for m, of_prev in hub_minutes(h):
        s = int((origin + timedelta(minutes=m) - (origin_prev if of_prev else origin)).total_seconds())
        if of_prev and s < DAY_S:
            raise PairRejected("a departure of the previous service day is before 24:00:00")
        if not of_prev and not 0 <= s < DAY_S:
            raise PairRejected("a departure of the service day is outside 00:00:00..24:00:00")
        rows.append((prev if of_prev else day, s))
    return {k: sum(counts_event(k, d, s, z, day, t0, t1) for d, s in rows) for k in METHODS}


def method_problems(role: str, counts: dict[str, Any], truth: Any) -> list[str]:
    """Methods that break the design on one hub: a shortcut that works, or a twin that needs the key rule."""
    bad = [f"{m} gives the right count" for m in SKIPPED_STEPS if counts[m] == truth]
    if role == "active":
        return bad + [f"{m} gives the right count" for m in WRONG_ORIGINS if counts[m] == truth]
    return bad + [f"{m} gives a wrong count" for m in WRONG_ORIGINS if counts[m] != truth]


def draw_plan(seed: int, days: dict[str, date], tz: str, spring: bool) -> dict[str, Any]:
    """Window and departures of a pair; each hub is redrawn until `method_problems` is empty on both items."""
    rng, draws = random.Random(f"v3_depth_s/{seed}"), 0
    a = rng.randint(*START_MIN)
    b = a + rng.randint(*LENGTH_MIN)
    for _ in range(MAX_PLANS):
        hubs, two_errors = [], []
        while len(hubs) < N_HUBS:
            for _ in range(MAX_DRAWS_PER_HUB):
                draws += 1
                h = draw_hub(rng, a, b, spring)
                n = {role: hub_counts(h, a, b, day, tz) for role, day in days.items()}
                inside = sum(a <= m < b for m, _ in hub_minutes(h))
                assert all(c["rule"] == inside for c in n.values())
                problems = [p for role, c in n.items() for p in method_problems(role, c, c["rule"])]
                if not problems:
                    break
            else:
                raise PairRejected(f"no valid hub in {MAX_DRAWS_PER_HUB} draws; last: {problems[0]}")
            hubs.append(h)
            two_errors.append((n["active"]["midnight_utc_plus_seconds"], n["active"]["local_clock"]))
        # The two commonest errors must differ somewhere, so that an answer tells them apart.
        if any(x != y for x, y in two_errors):
            return {"start": a, "end": b, "hubs": hubs, "redraws": draws - N_HUBS}
    raise PairRejected(f"midnight and clock-time answers agree in {MAX_PLANS} plans")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def write_item(dst: Path, plan: dict[str, Any], day: date, city: str, seed: int) -> tuple[str, str]:
    """Write feeds and crosswalk of one item into `dst`; return the UTC window."""
    from benchmarks import gen_rq2_rns as g

    tz, prev, ds = g.CITY_TZ[city], day - DAY, day.strftime("%Y%m%d")
    origin, origin_prev = service_day_anchor_utc(day, tz)[0], service_day_anchor_utc(prev, tz)[0]
    between_origins = int((origin - origin_prev).total_seconds())
    rng = random.Random(f"v3_depth_s/{seed}/files")  # same file order and ids in both items
    alpha, beta = dst / "feeds/op_alpha", dst / "feeds/op_beta"

    def calendar_row(service: str, weekday: int) -> dict[str, Any]:
        return {"service_id": service, **{c: int(i == weekday) for i, c in enumerate(WEEKDAYS)},
                "start_date": f"{day.year - 1}0101", "end_date": f"{day.year + 1}1231"}

    for feed, agency, name, host in ((alpha, "A1", "Metro Alpha", "alpha"), (beta, "B1", "Regional Beta", "beta")):
        g._write_csv(feed / "agency.txt", ["agency_id", "agency_name", "agency_url", "agency_timezone"], [{
            "agency_id": agency, "agency_name": f"{city.title()} {name}",
            "agency_url": f"https://{host}.transit.example", "agency_timezone": tz,
        }])
    # op_alpha: S1 is cancelled on D, S2 runs on D by exception only, S3 runs on D-1.
    g._write_csv(alpha / "calendar.txt", ["service_id", *WEEKDAYS, "start_date", "end_date"], [
        calendar_row("S1", day.weekday()), calendar_row("S2", (day.weekday() + 2) % 7), calendar_row("S3", prev.weekday()),
    ])
    exceptions = ["service_id", "date", "exception_type"]
    g._write_csv(alpha / "calendar_dates.txt", exceptions, [
        {"service_id": "S1", "date": ds, "exception_type": 2}, {"service_id": "S2", "date": ds, "exception_type": 1},
    ])
    # op_beta uses the id S1 as well, but there the service runs.
    g._write_csv(beta / "calendar_dates.txt", exceptions, [{"service_id": "S1", "date": ds, "exception_type": 1}])

    crosswalk: list[dict[str, str]] = []
    for feed, stop, terminus, route in ((alpha, "ST", "ST_TERM", "R"), (beta, "B", "B_TERM", "RB")):
        trips, times, freqs = [], [], []
        for i, h in enumerate(plan["hubs"], 1):
            stop_id = f"{stop}_{i:02d}"
            crosswalk.append({"hub_id": f"HUB_{i:02d}", "feed_id": feed.name, "stop_id": stop_id})
            planned: list[tuple[str, int | None]]
            if feed is alpha:
                planned = [
                    *(("S2", m * 60) for m in h["d"]), *(("S1", m * 60) for m in h["removed"]),
                    *(("S3", m * 60 + between_origins) for m in h["prev"]), ("S2", None),
                ]
            else:
                planned = [("S1", m * 60) for m in h["beta"]]
            rng.shuffle(planned)
            for k, (service, s) in enumerate(planned, 1):
                trip = f"T{i:02d}_{k:02d}"
                trips.append({"route_id": f"{route}{i:02d}", "service_id": service, "trip_id": trip})
                if s is None:  # the frequency trip; its own stop times are only a template
                    start, headway, n, exact = h["freq"]
                    s = 0
                    end = (start + headway * n) * 60 - (0 if exact else headway * 60 // 2)
                    freqs.append({"trip_id": trip, "start_time": format_gtfs_hms(start * 60),
                                  "end_time": format_gtfs_hms(end), "headway_secs": headway * 60, "exact_times": 1})
                for seq, (at, t) in enumerate(((stop_id, s), (terminus, s + RUN_SECONDS)), 1):
                    times.append({"trip_id": trip, "arrival_time": format_gtfs_hms(t),
                                  "departure_time": format_gtfs_hms(t), "stop_id": at, "stop_sequence": seq})
        label = "Alpha" if feed is alpha else "Beta"
        hubs = range(1, N_HUBS + 1)
        g._write_csv(feed / "stops.txt", ["stop_id", "stop_name"], [
            *({"stop_id": f"{stop}_{i:02d}", "stop_name": f"{label} Hub {i}"} for i in hubs),
            {"stop_id": terminus, "stop_name": "Terminus"},
        ])
        g._write_csv(feed / "routes.txt", ["route_id", "route_short_name"], [
            {"route_id": f"{route}{i:02d}", "route_short_name": f"{'N' if feed is alpha else 'B'}{i}"} for i in hubs
        ])
        g._write_csv(feed / "trips.txt", ["route_id", "service_id", "trip_id"], trips)
        g._write_csv(feed / "stop_times.txt",
                     ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"], times)
        if freqs:
            g._write_csv(feed / "frequencies.txt",
                         ["trip_id", "start_time", "end_time", "headway_secs", "exact_times"], freqs)
    g._write_csv(dst / "hub_crosswalk.csv", ["hub_id", "feed_id", "stop_id"], crosswalk)
    start, end = ((origin + timedelta(minutes=plan[k])).strftime("%Y-%m-%dT%H:%M:%SZ") for k in ("start", "end"))
    return start, end


# ---------------------------------------------------------------------------
# Reading the files back
# ---------------------------------------------------------------------------
Event = tuple[str, str, date, int, ZoneInfo]  # feed, stop, service day, GTFS seconds, zone


def _csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def raw_events(
    dst: Path, day: date, *, use_dates: bool = True, use_freq: bool = True, inclusive_end: bool = False,
    pool_ids: bool = False, previous_days: bool = True,
) -> list[Event]:
    """Departures of service days D-2..D+1 straight from the GTFS files, without either tool; the flags are traps."""
    feeds = sorted((dst / "feeds").iterdir())
    cancelled = {(r["service_id"], r["date"]) for f in feeds for r in _csv(f / "calendar_dates.txt")
                 if r["exception_type"] == "2"}
    out: list[Event] = []
    for f in feeds:
        tz = ZoneInfo(_csv(f / "agency.txt")[0]["agency_timezone"])
        stops: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        for r in _csv(f / "stop_times.txt"):
            stops[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"], parse_gtfs_hms(r["departure_time"])))
        freqs: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in _csv(f / "frequencies.txt"):
            freqs[r["trip_id"]].append(r)
        for shift in (-2, -1, 0, 1) if previous_days else (0, 1):
            d = day + shift * DAY
            ds = d.strftime("%Y%m%d")
            active = {r["service_id"] for r in _csv(f / "calendar.txt")
                      if r[WEEKDAYS[d.weekday()]] == "1" and r["start_date"] <= ds <= r["end_date"]}
            for r in _csv(f / "calendar_dates.txt") if use_dates else []:
                if r["date"] == ds:
                    (active.add if r["exception_type"] == "1" else active.discard)(r["service_id"])
            if pool_ids:
                active -= {s for s, x in cancelled if x == ds}
            for t in _csv(f / "trips.txt"):
                if t["service_id"] not in active:
                    continue
                seq = sorted(stops[t["trip_id"]])
                base = seq[0][2]
                starts = [base]
                if use_freq and t["trip_id"] in freqs:
                    starts = []
                    for r in freqs[t["trip_id"]]:
                        cur, end = parse_gtfs_hms(r["start_time"]), parse_gtfs_hms(r["end_time"])
                        while cur < end or (inclusive_end and cur == end):
                            starts.append(cur)
                            cur += int(r["headway_secs"])
                out += [(f.name, stop, d, s0 + s - base, tz) for s0 in starts for _, stop, s in seq[:-1]]
    return out


def tool_rows(expand: Callable[..., Any], dst: Path, day: date) -> list[dict[str, str]]:
    """Stop events of D and D-1 as one of the two tools writes them, final stops left out."""
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        expand([str(p) for p in sorted((dst / "feeds").iterdir())], day.strftime("%Y%m%d"), f"{td}/d.csv",
               include_prev_day=True, stop_events_csv=f"{td}/s.csv")
        return [r for r in _csv(Path(td) / "s.csv") if r["is_final_stop"] == "0"]


def hubs_of(dst: Path) -> dict[tuple[str, str], str]:
    return {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in _csv(dst / "hub_crosswalk.csv")}


def _utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def count_by_hub(dst: Path, events: Iterable[Event], window: tuple[str, str], day: date, method: str) -> dict[str, int]:
    hubs, (a, b) = hubs_of(dst), (_utc(x) for x in window)
    out = dict.fromkeys(sorted(set(hubs.values())), 0)
    for feed, stop, d, s, z in events:
        if (feed, stop) in hubs:
            out[hubs[feed, stop]] += counts_event(method, d, s, z, day, a, b)
    return out


def file_problems(dst: Path, window: tuple[str, str], day: date) -> list[str]:
    """Departures on a window edge, and D-1 departures inside the window that the tools would drop."""
    a, b = (_utc(x) for x in window)
    hubs, bad = hubs_of(dst), []
    for feed, stop, d, s, z in raw_events(dst, day):
        t = _rule(d, z) + _sec(s)
        if (feed, stop) not in hubs:
            continue
        if t in (a, b):
            bad.append("a departure falls on a window edge")
        if d != day and a <= t < b and (d != day - DAY or s < DAY_S):
            bad.append("a departure inside the window belongs to the previous day before 24:00:00 or to another day")
    return sorted(set(bad))


# ---------------------------------------------------------------------------
# One pair
# ---------------------------------------------------------------------------
def build_item(
    out_root: Path, case: str, plan: dict[str, Any], day: date, *, role: str, city: str, seed: int, seed_band: str, kind: str,
) -> dict[str, Any]:
    """Write one item with truth, traps and the sealed clock-time answer; raise `PairRejected` if a gate fails."""
    from benchmarks import gen_rq2_rns as g

    dst = out_root / case / "input/data"
    window = write_item(dst, plan, day, city, seed)
    truth = count_by_hub(dst, raw_events(dst, day), window, day, "rule")

    hubs, (a, b) = hubs_of(dst), (_utc(x).timestamp() for x in window)
    deep = Counter(hubs[r["feed_id"], r["stop_id"]] for r in tool_rows(expand_deep, dst, day) if a <= int(r["epoch_utc"]) < b)
    shallow: list[Event] = [
        (r["feed_id"], r["stop_id"], datetime.strptime(r["service_date"], "%Y%m%d").date(),
         parse_gtfs_hms(r["gtfs_time"]), ZoneInfo(r["agency_timezone"]))
        for r in tool_rows(expand_shallow, dst, day)
    ]
    answers = {m: count_by_hub(dst, shallow, window, day, m) for m in METHODS}
    planned = [sum(plan["start"] <= m < plan["end"] for m, _ in hub_minutes(h)) for h in plan["hubs"]]
    if not dict(deep) == answers["rule"] == truth or [truth[h] for h in sorted(truth)] != planned:
        raise PairRejected(f"{role}: plan, raw files, deep tool and shallow tool plus rule disagree")
    problems = file_problems(dst, window, day) + sorted({
        p for h in truth for p in method_problems(role, {m: v[h] for m, v in answers.items()}, truth[h])
    })
    if role == "active" and answers["midnight_utc_plus_seconds"] == answers["local_clock"]:
        problems.append("midnight and clock-time answers agree")
    if problems:
        raise PairRejected(f"{role}: " + "; ".join(problems))

    def trap(**flags: bool) -> dict[str, int]:
        return count_by_hub(dst, raw_events(dst, day, **flags), window, day, "rule")

    variants = {
        "valid_via_gtfs_service_tool": dict(deep),
        "valid_shallow_tool_plus_rule": answers["rule"],
        "trap_ignore_frequencies": trap(use_freq=False),
        "trap_ignore_calendar_dates": trap(use_dates=False),
        "trap_drop_prev_service_day": trap(previous_days=False),
        "trap_freq_inclusive_end": trap(inclusive_end=True),
        "trap_concat_ids_collide": trap(pool_ids=True),
        S_KEY_TRAP: answers["midnight_utc_plus_seconds"],
    }
    tz = g.CITY_TZ[city]
    try:
        meta = g._save_rq2_case(
            out_root, case, rq2_family="S", seed=seed, seed_band=seed_band, difficulty_h=3, city=city,
            source_id=f"gtfs_spec_{city}_{tz.replace('/', '_')}", window=[day.strftime("%Y%m%d"), *window, 3, kind],
            provenance="synthetic", source_ref="GTFS Schedule Reference",
            prompt=PROMPT.format(start=window[0], end=window[1]),
            truth={"tolerance": {"type": "abs", "value": 0.1}, "answer": truth},
            variants={k: {"values": v} for k, v in variants.items()},
            extra_meta={"service_date": day.strftime("%Y%m%d"), "tz": tz, "dst_kind": kind, "n_feeds": 2},
            min_active_traps=len(S_OTHER_TRAPS),
        )
    except RuntimeError as exc:
        raise PairRejected(f"{role}: {exc}") from exc
    want = S_OTHER_TRAPS | ({S_KEY_TRAP} if role == "active" else set())
    if set(meta["active_traps"]) != want:
        raise PairRejected(f"{role}: active traps are {meta['active_traps']}")
    (out_root / case / "hidden" / LOCAL_CLOCK_FILE).write_text(
        json.dumps({"values": answers["local_clock"]}, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def build_pair(
    staging: Path, case: str, *, seed: int, seed_band: str, city: str, years: tuple[int, int], occurrence: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Both items of one pair below `staging/<role>/<case>`; returns their meta data and the manifest entry."""
    from benchmarks import gen_rq2_rns as g

    tz = g.CITY_TZ[city]
    transition, kind = g._discover_dst_dates(tz, *years)[occurrence]
    day = datetime.strptime(transition, "%Y%m%d").date()
    days = {"active": day, "twin": day - TWIN_SHIFT}
    if any(not years[0] <= d.year <= years[1] for d in days.values()):
        raise AssertionError(f"service dates {days} outside {years}")
    plan = draw_plan(seed, days, tz, kind == "spring")
    metas = {
        role: build_item(staging / role, case, plan, d, role=role, city=city, seed=seed, seed_band=seed_band, kind=kind)
        for role, d in days.items()
    }
    truth = {role: json.loads((staging / role / case / "hidden/truth.json").read_text(encoding="utf-8"))["answer"]
             for role in days}
    if truth["active"] != truth["twin"]:
        raise PairRejected("the two items have different answers")
    info = {
        "service_date_active": metas["active"]["service_date"], "service_date_twin": metas["twin"]["service_date"],
        "dst_kind": kind, "window_start_min": plan["start"], "window_length_min": plan["end"] - plan["start"],
        "hub_redraws": plan["redraws"],
    }
    return metas, info

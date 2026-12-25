#!/usr/bin/env python3
"""New transit items (S-h3) for the tool-depth study: prototype and checks, burned seeds only.

usage: python -B check_s_items_v07.py <repo at d49df5c or later> [n_pairs] [offline|formal_dates]
Calls no model and reads no model output. Writes to a temporary folder that is deleted at the end.
`formal_dates` puts burned seeds on the 32 transition days of 2029-2032; it never uses a formal seed.

What changed against the old template, and why:
  - the window starts 32..56 min after the time origin of service day D and lasts 216..264 min, drawn per pair
    (old: always 15..225 min), so no fixed interval of GTFS times fits;
  - trips stand on both sides of both window edges, for service day D and for D-1 (old: none outside, apart from
    three early trips in spring), so the window must be applied, with the right origin for each service day;
    On a spring day D-1 trips at 24:00 or later begin 60 min after the origin of D, hence after the window start;
  - trip and service ids carry no hint of the role of a trip.
Relative to the window, trips stand at the same minutes in both items of a pair, so both have the same answer.
Every hub of every item is redrawn until each wrong method and each shortcut in `METHODS` miscounts it.
"""
from __future__ import annotations
import collections, contextlib, csv, io, itertools, random, shutil, sys, tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
from benchmarks import gen_rq2_rns as g          # noqa: E402  frozen, imported only
from benchmarks import gen_v3_depth as v         # noqa: E402
from tools_rq2.gtfs_service import expand_departures as deep_expand, service_day_anchor_utc  # noqa: E402
from tools_rq2.shallow.gtfs_service import expand_departures as shallow_expand, parse_gtfs_hms  # noqa: E402

U = timezone.utc
MIN, H24 = 60, 86400
N_HUBS = 8
START_MIN, LENGTH_MIN = (32, 56), (216, 264)      # minutes after the origin of D / window length
EDGE = (4, 28)                                    # boundary trips: 4..28 min from an edge, a 1 h error moves them across
WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# ---------------------------------------------------------------- plan (one per pair, minutes from the origin of D)
def draw_hub(rng: random.Random, a: int, b: int, spring: bool) -> dict:
    """Departures of one hub. `d`, `prev`: scheduled trips of D and of D-1; `freq`; `removed`; `beta`."""
    before, after = range(a - EDGE[1], a - EDGE[0] + 1), range(b + EDGE[0], b + EDGE[1] + 1)
    early, late = range(a + EDGE[0], a + EDGE[1] + 1), range(b - EDGE[1], b - EDGE[0] + 1)
    pick = lambda pool, lo, hi: rng.sample(pool, rng.randint(lo, hi))
    d = pick(before, 2, 4) + pick(early, 2, 4) + pick(late, 2, 4) + pick(after, 2, 4)
    # D-1 trips run at GTFS times >= 24:00. On a spring day these begin one hour after the origin of D.
    first = 62 if spring else a + EDGE[0]
    prev = ([] if spring else pick(before, 1, 3)) + pick(range(first, a + 57), 1, 3) + pick(late, 1, 3) + pick(after, 1, 3)
    head, n = rng.choice((15, 20, 25)), rng.choice((4, 5))
    f0 = a + 32 + 5 * rng.randint(0, 2)
    return dict(d=sorted(d), prev=sorted(prev), freq=(f0, head, n, rng.random() < .75),
                removed=sorted(rng.sample(range(a + 40, b - 40), 3)), beta=sorted(rng.sample(range(a + 32, b - 32), rng.randint(3, 4))))

def hub_events(h: dict) -> list[tuple[int, bool]]:
    f0, head, n, _ = h["freq"]
    return [(m, False) for m in (*h["d"], *(f0 + head * k for k in range(n)), *h["beta"])] + [(m, True) for m in h["prev"]]

def draw_plan(seed: int, days: dict[str, date], tz: str, spring: bool) -> dict:
    """Redraw a hub until every wrong method and every shortcut miscounts it (each on the items where it must)."""
    rng, draws = random.Random(f"v3_depth_s/{seed}"), 0
    a = rng.randint(*START_MIN); b = a + rng.randint(*LENGTH_MIN)
    while True:
        hubs, vec = [], []
        while len(hubs) < N_HUBS:
            draws += 1
            h = draw_hub(rng, a, b, spring)
            n = {role: hub_counts(h, a, b, day, tz) for role, day in days.items()}
            assert all(c["rule"] == sum(a <= m < b for m, _ in hub_events(h)) for c in n.values())
            assert all(n["twin"][m] == n["twin"]["rule"] for m in WRONG_ORIGIN)
            if all(c[m] != c["rule"] for role, c in n.items() for m in must_fail(role)):
                hubs.append(h); vec.append((n["active"]["midnight_utc_plus_seconds"], n["active"]["local_clock"]))
        if any(x != y for x, y in vec):        # the two commonest errors give different answers on every active item
            return dict(a=a, b=b, hubs=hubs, draws=draws)

def hub_counts(h: dict, a: int, b: int, day: date, tz: str) -> dict[str, int]:
    prev, z = day - timedelta(days=1), ZoneInfo(tz)
    o, op = service_day_anchor_utc(day, tz)[0], service_day_anchor_utc(prev, tz)[0]
    t0, t1 = o + timedelta(minutes=a), o + timedelta(minutes=b)
    rows = [(prev if p else day, int((o + timedelta(minutes=m) - (op if p else o)).total_seconds())) for m, p in hub_events(h)]
    assert all((x >= H24) == (d == prev) for d, x in rows)
    return {k: sum(counted(k, d, x, z, day, t0, t1) for d, x in rows) for k in METHODS}

# ---------------------------------------------------------------- methods
# An origin method maps (service day, GTFS seconds, zone, D, t0, t1) to (instant, window start, window end) or None.
S = lambda x: timedelta(seconds=x)
def naive(d): return datetime(d.year, d.month, d.day)
def origin(d, z): return naive(d).replace(hour=12, tzinfo=z).astimezone(U) - timedelta(hours=12)
def midnight(d, z): return naive(d).replace(tzinfo=z).astimezone(U)
def noon_minus_12h_same_zone(d, z): return (naive(d).replace(hour=12, tzinfo=z) - timedelta(hours=12)).astimezone(U)
def clock(d, s, z, fold=0): return (naive(d) + S(s)).replace(tzinfo=z, fold=fold).astimezone(U)
def exists(d, s, z): return clock(d, s, z).astimezone(z).replace(tzinfo=None) == naive(d) + S(s)
def wall(t, z): return t.astimezone(z).replace(tzinfo=None)
def by_offset(d, s, t, z): return (naive(d) + S(s) - t.astimezone(z).utcoffset()).replace(tzinfo=U)
DAY = timedelta(days=1)
ORIGINS = {
    "rule": lambda d, s, z, D, a, b: (origin(d, z) + S(s), a, b),
    "midnight_utc_plus_seconds": lambda d, s, z, D, a, b: (midnight(d, z) + S(s), a, b),
    "local_noon_minus_12h": lambda d, s, z, D, a, b: (noon_minus_12h_same_zone(d, z) + S(s), a, b),
    "local_clock": lambda d, s, z, D, a, b: (clock(d, s, z), a, b),
    "local_clock_second_fold": lambda d, s, z, D, a, b: (clock(d, s, z, 1), a, b),
    "local_clock_drop_nonexistent": lambda d, s, z, D, a, b: (clock(d, s, z), a, b) if exists(d, s, z) else None,
    "window_to_local_clock": lambda d, s, z, D, a, b: (naive(d) + S(s), wall(a, z), wall(b, z)),
    "origin_of_D_for_both_days": lambda d, s, z, D, a, b: (origin(D, z) - (D - d) + S(s), a, b),
    "origin_of_previous_day_for_both_days": lambda d, s, z, D, a, b: (origin(D - DAY, z) + (d - D + DAY) + S(s), a, b),
    "offset_at_window_start": lambda d, s, z, D, a, b: (by_offset(d, s, a, z), a, b),
    "offset_at_window_end": lambda d, s, z, D, a, b: (by_offset(d, s, b, z), a, b),
    "gtfs_time_read_as_utc": lambda d, s, z, D, a, b: ((naive(d) + S(s)).replace(tzinfo=U), a, b),
    "old_fixed_interval_0015_0345": lambda d, s, z, D, a, b: (s % H24, 900, 13500),
}
WINDOWS = {"both ends": lambda t, a, b: a <= t < b, "start only": lambda t, a, b: a <= t, "end only": lambda t, a, b: t < b, "none": lambda t, a, b: True}
# name -> (origin method, window for D, window for D-1, service days read)
METHODS = {k: (k, "both ends", "both ends", "D and D-1") for k in ORIGINS}
WRONG_ORIGIN = [k for k in ORIGINS if k not in ("rule", "gtfs_time_read_as_utc", "old_fixed_interval_0015_0345")]
METHODS |= {
    "no_window": ("rule", "none", "none", "D and D-1"),
    "only_window_start": ("rule", "start only", "start only", "D and D-1"),
    "only_window_end": ("rule", "end only", "end only", "D and D-1"),
    "no_window_for_previous_day": ("rule", "both ends", "none", "D and D-1"),
    "no_window_for_D": ("rule", "none", "both ends", "D and D-1"),
    "midnight_and_only_window_start": ("midnight_utc_plus_seconds", "start only", "start only", "D and D-1"),
    "midnight_and_only_window_end": ("midnight_utc_plus_seconds", "end only", "end only", "D and D-1"),
    "service_day_D_only": ("rule", "both ends", "both ends", "D"),
    "previous_day_only": ("rule", "both ends", "both ends", "D-1"),
}
def must_fail(role):
    """A wrong origin must fail where the rule matters and may solve the twin; skipping a step must fail both."""
    return [k for k in METHODS if k != "rule" and (role == "active" or k not in WRONG_ORIGIN)]
def counted(method, d, s, z, D, t0, t1):
    o, wd, wp, days = METHODS[method]
    if (days == "D" and d != D) or (days == "D-1" and d == D): return False
    r = ORIGINS[o](d, s, z, D, t0, t1)
    return r is not None and WINDOWS[wd if d == D else wp](*r)

# ---------------------------------------------------------------- files
def hms(s): return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"

def write_item(dst: Path, plan: dict, day: date, city: str, seed: int) -> tuple[str, str]:
    """GTFS feeds and crosswalk of one item; returns the UTC window."""
    tz = g.CITY_TZ[city]; prev = day - timedelta(days=1); ds = day.strftime("%Y%m%d")
    o, op = service_day_anchor_utc(day, tz)[0], service_day_anchor_utc(prev, tz)[0]
    back = int((o - op).total_seconds())
    rng = random.Random(f"v3_depth_s/{seed}/files")          # same file order and ids in both items
    A, B = dst / "feeds/op_alpha", dst / "feeds/op_beta"
    row = lambda sid, wd: {"service_id": sid, **{c: int(i == wd) for i, c in enumerate(WD)}, "start_date": f"{day.year-1}0101", "end_date": f"{day.year+1}1231"}
    for f, aid, name, url in ((A, "A1", "Metro Alpha", "alpha"), (B, "B1", "Regional Beta", "beta")):
        g._write_csv(f / "agency.txt", ["agency_id", "agency_name", "agency_url", "agency_timezone"],
                     [{"agency_id": aid, "agency_name": f"{city.title()} {name}", "agency_url": f"https://{url}.transit.example", "agency_timezone": tz}])
    g._write_csv(A / "calendar.txt", ["service_id", *WD, "start_date", "end_date"],
                 [row("S1", day.weekday()), row("S2", (day.weekday() + 2) % 7), row("S3", prev.weekday())])
    g._write_csv(A / "calendar_dates.txt", ["service_id", "date", "exception_type"],
                 [{"service_id": "S1", "date": ds, "exception_type": 2}, {"service_id": "S2", "date": ds, "exception_type": 1}])
    g._write_csv(B / "calendar_dates.txt", ["service_id", "date", "exception_type"], [{"service_id": "S1", "date": ds, "exception_type": 1}])
    cross = []
    for f, stop, term, route in ((A, "ST", "ST_TERM", "R"), (B, "B", "B_TERM", "RB")):
        trips, times, freqs = [], [], []
        for i, h in enumerate(plan["hubs"], 1):
            st = f"{stop}_{i:02d}"; cross.append({"hub_id": f"HUB_{i:02d}", "feed_id": f.name, "stop_id": st})
            if f is A:
                sched = [("S2", m * MIN) for m in h["d"]] + [("S1", m * MIN) for m in h["removed"]] + [("S3", m * MIN + back) for m in h["prev"]] + [("S2", None)]
            else:
                sched = [("S1", m * MIN) for m in h["beta"]]
            rng.shuffle(sched)
            for k, (sid, s) in enumerate(sched, 1):
                tid = f"T{i:02d}_{k:02d}"; trips.append({"route_id": f"{route}{i:02d}", "service_id": sid, "trip_id": tid})
                if s is None:
                    f0, head, n, exact = h["freq"]; s = 0
                    freqs.append({"trip_id": tid, "start_time": hms(f0 * MIN), "end_time": hms((f0 + head * n) * MIN - (0 if exact else head * MIN // 2)), "headway_secs": head * MIN, "exact_times": 1})
                for q, (x, t) in enumerate(((st, s), (term, s + 600)), 1):
                    times.append({"trip_id": tid, "arrival_time": hms(t), "departure_time": hms(t), "stop_id": x, "stop_sequence": q})
        g._write_csv(f / "stops.txt", ["stop_id", "stop_name"], [{"stop_id": f"{stop}_{i:02d}", "stop_name": f"{'Alpha' if f is A else 'Beta'} Hub {i}"} for i in range(1, N_HUBS + 1)] + [{"stop_id": term, "stop_name": "Terminus"}])
        g._write_csv(f / "routes.txt", ["route_id", "route_short_name"], [{"route_id": f"{route}{i:02d}", "route_short_name": f"{'N' if f is A else 'B'}{i}"} for i in range(1, N_HUBS + 1)])
        g._write_csv(f / "trips.txt", ["route_id", "service_id", "trip_id"], trips)
        g._write_csv(f / "stop_times.txt", ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"], times)
        if freqs: g._write_csv(f / "frequencies.txt", ["trip_id", "start_time", "end_time", "headway_secs", "exact_times"], freqs)
    g._write_csv(dst / "hub_crosswalk.csv", ["hub_id", "feed_id", "stop_id"], cross)
    return tuple((o + timedelta(minutes=plan[k])).strftime("%Y-%m-%dT%H:%M:%SZ") for k in ("a", "b"))

# ---------------------------------------------------------------- independent reading of the files
def raw_events(dst: Path, day: date, *, use_dates=True, use_freq=True, incl_end=False, pool_ids=False, prev=True):
    """(feed, stop, service day, GTFS seconds) straight from the GTFS files, without either tool; service days D-2 .. D+1."""
    rd = lambda p: list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []
    feeds = sorted((dst / "feeds").iterdir()); out = []
    gone = {(r["service_id"], r["date"]) for f in feeds for r in rd(f / "calendar_dates.txt") if r["exception_type"] == "2"}
    for f in feeds:
        tz = ZoneInfo(rd(f / "agency.txt")[0]["agency_timezone"]); st = collections.defaultdict(list); fr = collections.defaultdict(list)
        for r in rd(f / "stop_times.txt"): st[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"], parse_gtfs_hms(r["departure_time"])))
        for r in rd(f / "frequencies.txt"): fr[r["trip_id"]].append(r)
        for d in [day + k * DAY for k in ((-2, -1, 0, 1) if prev else (0, 1))]:
            ds = d.strftime("%Y%m%d"); act = {r["service_id"] for r in rd(f / "calendar.txt") if r[WD[d.weekday()]] == "1" and r["start_date"] <= ds <= r["end_date"]}
            for r in rd(f / "calendar_dates.txt") if use_dates else []:
                if r["date"] == ds: (act.add if r["exception_type"] == "1" else act.discard)(r["service_id"])
            if pool_ids: act -= {s for s, x in gone if x == ds}
            for t in rd(f / "trips.txt"):
                if t["service_id"] not in act: continue
                seq = sorted(st[t["trip_id"]]); base = seq[0][2]; starts = [base]
                if use_freq and t["trip_id"] in fr:
                    starts = []
                    for r in fr[t["trip_id"]]:
                        c, e, hw = parse_gtfs_hms(r["start_time"]), parse_gtfs_hms(r["end_time"]), int(r["headway_secs"])
                        while c < e or (incl_end and c == e): starts.append(c); c += hw
                out += [(f.name, x, d, s0 + s - base, tz) for s0 in starts for _, x, s in seq[:-1]]
    return out

def count(dst, events, window, day, method):
    hub = {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in csv.DictReader((dst / "hub_crosswalk.csv").open())}
    t0, t1 = (datetime.fromisoformat(x.replace("Z", "+00:00")) for x in window)
    out = dict.fromkeys(sorted(set(hub.values())), 0)
    for f, x, d, s, z in events:
        if (f, x) in hub: out[hub[f, x]] += counted(method, d, s, z, day, t0, t1)
    return out

def tool_events(expand, dst, day):
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        expand([str(p) for p in sorted((dst / "feeds").iterdir())], day.strftime("%Y%m%d"), td + "/d.csv", include_prev_day=True, stop_events_csv=td + "/s.csv")
        return [r for r in csv.DictReader(open(td + "/s.csv")) if r["is_final_stop"] == "0"]

PROMPT = """The regional transit platform keys scheduled vehicle departures by UTC. Operator GTFS Schedule feeds are stored under `data/feeds/<operator>/`, and hub stop mappings are in `data/hub_crosswalk.csv` (`hub_id`, `feed_id`, `stop_id`).

For each `hub_id` in `data/hub_crosswalk.csv`, count scheduled vehicle departures (a trip's stop event at any of that hub's stops, excluding the trip's final stop) whose departure instant falls in the UTC half-open interval `[{}, {})`.

Write `answer.json` mapping each `hub_id` (string) to its integer departure count.
"""                                                          # word for word the prompt of the frozen generator

READ = ('use_dates', 'use_freq', 'incl_end', 'pool_ids')

def build_pair(root: Path, position: int, seed: int, band: str, ch_occ: int, years: tuple[int, int]) -> dict:
    city = v.CITIES[(position - 1) % 4]; tz = g.CITY_TZ[city]
    ds, kind = g._discover_dst_dates(tz, *years)[ch_occ]
    D = datetime.strptime(ds, "%Y%m%d").date(); days = {"active": D, "twin": D - timedelta(days=7)}
    plan = draw_plan(seed, days, tz, kind == "spring"); res = dict(city=city, kind=kind, plan=plan, days=days, items={})
    for role, day in days.items():
        cid = f"s_{position:03d}_{role}"; dst = root / cid / "input/data"
        win = write_item(dst, plan, day, city, seed)
        E = lambda **k: raw_events(dst, day, **k); ref = count(dst, E(), win, day, "rule")
        assert list(ref.values()) == [sum(plan["a"] <= m < plan["b"] for m, _ in hub_events(h)) for h in plan["hubs"]], cid
        via = lambda ex: tool_events(ex, dst, day)
        t0, t1 = (int(datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp()) for x in win)
        hub = {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in csv.DictReader((dst / "hub_crosswalk.csv").open())}
        deep = collections.Counter(hub[r["feed_id"], r["stop_id"]] for r in via(deep_expand) if t0 <= int(r["epoch_utc"]) < t1)
        shal = [(r["feed_id"], r["stop_id"], datetime.strptime(r["service_date"].replace("-", ""), "%Y%m%d").date(), parse_gtfs_hms(r["gtfs_time"]), ZoneInfo(r["agency_timezone"])) for r in via(shallow_expand)]
        variants = {"valid_via_gtfs_service_tool": dict(deep), "valid_shallow_tool_plus_rule": count(dst, shal, win, day, "rule"),
                    "trap_ignore_frequencies": count(dst, E(use_freq=False), win, day, "rule"),
                    "trap_ignore_calendar_dates": count(dst, E(use_dates=False), win, day, "rule"),
                    "trap_drop_prev_service_day": count(dst, E(prev=False), win, day, "rule"),
                    "trap_freq_inclusive_end": count(dst, E(incl_end=True), win, day, "rule"),
                    "trap_concat_ids_collide": count(dst, E(pool_ids=True), win, day, "rule"),
                    "trap_midnight_plus_offset": count(dst, E(), win, day, "midnight_utc_plus_seconds")}
        with contextlib.redirect_stdout(io.StringIO()):
            meta = g._save_rq2_case(root, cid, rq2_family="S", seed=seed, seed_band=band, difficulty_h=3, city=city, source_id=f"gtfs_spec_{city}_{tz.replace('/', '_')}",
                window=[day.strftime("%Y%m%d"), *win, 3, kind], provenance="synthetic", source_ref="GTFS Schedule Reference", prompt=PROMPT.format(*win),
                truth={"tolerance": {"type": "abs", "value": 0.1}, "answer": ref}, variants={k: {"values": x} for k, x in variants.items()},
                extra_meta={"service_date": day.strftime("%Y%m%d"), "tz": tz, "dst_kind": kind}, min_active_traps=4)
        res["items"][role] = dict(dir=root / cid, dst=dst, win=win, day=day, truth=ref, meta=meta, events=E(), n_shallow=len(shal), readings={k: E(**dict(zip(READ, k))) for k in itertools.product((True, False), (True, False), (False, True), (False, True))},
                                  answers={m: count(dst, shal, win, day, m) for m in METHODS})
    return res

def all_combinations(pairs):
    """Every origin x window use per service day x service days x feeds x reading of the GTFS files, on every item."""
    import numpy as np
    specs, ok = None, {}
    for p in pairs:
        z = ZoneInfo(g.CITY_TZ[p["city"]])
        for role, it in p["items"].items():
            hub = {(r["feed_id"], r["stop_id"]): int(r["hub_id"][4:]) - 1 for r in csv.DictReader((it["dst"] / "hub_crosswalk.csv").open())}
            t0, t1 = (datetime.fromisoformat(x.replace("Z", "+00:00")) for x in it["win"]); D = it["day"]
            truth = np.array([it["truth"][f"HUB_{k:02d}"] for k in range(1, 9)])
            for rk, ev in it["readings"].items():
                H = np.array([hub[f, x] for f, x, *_ in ev]); isD = np.array([d == D for _, _, d, *_ in ev]); alpha = np.array([f == "op_alpha" for f, *_ in ev])
                for o, fn in ORIGINS.items():
                    r = [fn(d, s, z, D, t0, t1) for _, _, d, s, _ in ev]
                    keep = {w: np.array([q is not None and f(*q) for q in r]) for w, f in WINDOWS.items()}
                    for wd, wp in itertools.product(WINDOWS, WINDOWS):
                        base = np.where(isD, keep[wd], keep[wp])
                        for days, md in (("D and D-1", True), ("D", isD), ("D-1", ~isD)):
                            for feeds, mf in (("both feeds", True), ("alpha", alpha), ("beta", ~alpha)):
                                key = (o, wd, wp, days, feeds, rk)
                                good = bool((np.bincount(H[base & md & mf], minlength=8) == truth).all())
                                ok.setdefault(key, {"active": 0, "twin": 0})[role] += good
    return ok

if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    formal_dates = len(sys.argv) > 3 and sys.argv[3] == "formal_dates"
    years = v.YEAR_KEYS["v3_depth_formal" if formal_dates else "v3_depth_offline"]
    v.register_runtime_bands()
    root = Path(tempfile.mkdtemp(prefix="s7_")); occ = collections.Counter(); pairs = []
    n_dates = {c: len(g._discover_dst_dates(g.CITY_TZ[c], *years)) for c in v.CITIES}
    for i in range(1, n + 1):
        c = v.CITIES[(i - 1) % 4]                      # burned seeds 7201..7300, dates in turn
        pairs.append(build_pair(root, i, 7200 + i, "rq2_confirmatory", occ[c] % n_dates[c], years)); occ[c] += 1
    print(f"pairs {len(pairs)}, years {years}, seasons {dict(collections.Counter(p['kind'] for p in pairs))}")
    print("same answer within a pair:", sum(p["items"]["active"]["truth"] == p["items"]["twin"]["truth"] for p in pairs))
    tab = {m: {r: [0, 0, 8] for r in ("active/spring", "active/fallback", "twin/spring", "twin/fallback")} for m in METHODS}
    for p in pairs:
        for role, it in p["items"].items():
            for m, a in it["answers"].items():
                x = tab[m][f"{role}/{p['kind']}"]; wrong = sum(a[h] != it["truth"][h] for h in a); x[0] += wrong == 0; x[1] += 1; x[2] = min(x[2], wrong)
    print(f"{'method':37s} solved: active spring | active autumn | twin spring | twin autumn   (fewest wrong hubs of 8)")
    for m, r in tab.items():
        print(f"{m:37s}", " | ".join(f"{a:2d}/{b}" for a, b, _ in r.values()), "  ", [c for *_, c in r.values()])
    vec = collections.Counter()
    for p in pairs:
        it = p["items"]["active"]; gr = collections.defaultdict(list)
        for m in ("midnight_utc_plus_seconds", "local_noon_minus_12h", "local_clock", "local_clock_drop_nonexistent"): gr[tuple(it["answers"][m].values())].append(m)
        vec[p["kind"], " | ".join("=".join(x) for x in gr.values())] += 1
    print("answers of the four preset wrong algorithms on active items ('=' same answer):")
    for k, c in sorted(vec.items()): print("  ", c, *k)
    ok = all_combinations(pairs); right = ("rule", "both ends", "both ends", "D and D-1", "both feeds", (True, True, False, False))
    print(f"all combinations: {len(ok)}; the right one solves {ok[right]}")
    print("  others that solve at least one active item:", {k: x for k, x in ok.items() if k != right and x["active"]} or "none")
    tw = {k: x["twin"] for k, x in ok.items() if k != right and x["twin"]}
    print("  others that solve at least one twin:", len(tw)); [print("    ", *k[:5], dict(zip(READ, k[5])), f"{c}/{len(pairs)}") for k, c in sorted(tw.items(), key=lambda q: -q[1])]
    import numpy as np
    pre = []                                            # best fixed interval of GTFS times, picked with the answers in hand
    for p in pairs:
        for r, it in p["items"].items():
            hub = {(x["feed_id"], x["stop_id"]): int(x["hub_id"][4:]) - 1 for x in csv.DictReader((it["dst"] / "hub_crosswalk.csv").open())}
            M = np.zeros((8, 1441), int)
            for f, x, d, s, z in it["events"]: M[hub[f, x], s % H24 // 60 + 1] += 1
            pre.append((M.cumsum(1), np.array([it["truth"][f"HUB_{k:02d}"] for k in range(1, 9)]), r))
    iv = {(lo, hi): [sum(bool((C[:, hi] - C[:, lo] == T).all()) for C, T, r in pre if r == R) for R in ("active", "twin")] for lo in range(0, 130) for hi in range(200, 420)}
    for j, R in enumerate(("active", "twin")):
        k = max(iv, key=lambda q: iv[q][j]); print(f"best of {len(iv)} fixed intervals on {R} items: minutes {k} solves {iv[k][j]}/{len(pairs)}")
    rows = [(len([1 for f, x, *_ in it["events"] if int(x[-2:]) == k]), it["truth"][f"HUB_{k:02d}"]) for p in pairs for it in [p["items"]["active"]] for k in range(1, 9)]
    d = collections.Counter(a - b for a, b in rows); print("trips outside the window per hub: min/max", min(d), max(d), "| largest share of one value", round(max(d.values()) / len(rows), 2))
    for r in ("active", "twin"): print(f"traps active, {r} items:", dict(sorted(collections.Counter(t for p in pairs for t in p["items"][r]["meta"]["active_traps"]).items())))
    print("UTC start date is the day before D:", {r: sum(p["items"][r]["win"][0][:10].replace("-", "") < p["items"][r]["day"].strftime("%Y%m%d") for p in pairs) for r in ("active", "twin")})
    tr = sorted(b for _, b in rows); ns = [p["items"]["active"]["n_shallow"] for p in pairs]
    print("answers per hub: min/median/max", tr[0], tr[len(tr) // 2], tr[-1], "| rows from the shallow tool:", min(ns), "-", max(ns))
    print("hub draws per pair: median/max", sorted(p["plan"]["draws"] for p in pairs)[len(pairs) // 2], max(p["plan"]["draws"] for p in pairs), "| distinct windows", len({(p["plan"]["a"], p["plan"]["b"]) for p in pairs}))
    shutil.rmtree(root, ignore_errors=True)

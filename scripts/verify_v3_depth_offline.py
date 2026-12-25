#!/usr/bin/env python3
"""Offline checks A-M of the tool-depth study (burned seeds only, no model calls).

Usage (GIS python from `python3 scripts/repo_ops.py find-gis-python`):
  "$GIS_PY" -B scripts/verify_v3_depth_offline.py --work-dir /tmp/v3_depth_check

  A frozen deep tools            G solver + deep output, no rule handling
  B system prompts               H road twin distances, city road file digests
  C shallow tool wording         I tools only process data
  D shared shallow/deep output   J change scope and repository guard
  E solver + shallow + rule      K unit tests
  F solver + shallow, wrong methods (N: ignore or over-block; S: wrong time origins and skipped steps)
  L transit checks of C-G and I again, burned seeds on the 32 formal transition days
  M real containers: visible files per arm, time zone databases of both sides (needs podman)

With `--formal-pool DIR` it checks the finished formal instances instead, without showing anything about
them: passes and counts only. If all is well it leaves the receipt that the runner asks for.

The solvers below work only on tool CSVs, `input/` files and `prompt.md`. They share no code with
`benchmarks/gen_rq2_rns.py`; hidden files are opened by the scorer alone, after an answer exists.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import heapq
import importlib.util
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import tokenize
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.score import score_answer  # noqa: E402

NEW_FILES = (
    "docs/PREREG_V3_DEPTH.md",
    "scripts/v3_depth_design/check_n_twin_v3.py",
    "scripts/v3_depth_design/check_s_items_v07.py",
    "scripts/v3_depth_design/check_s_equivalents.py",
    "scripts/v3_depth_design/h2_joint_counterexamples.py",
    "tools_rq2/shallow/osm_graph.py",
    "tools_rq2/shallow/gtfs_service.py",
    "tools_rq2/deep/gtfs_service.py",
    "benchmarks/gen_v3_depth.py",
    "benchmarks/gen_v3_depth_transit.py",
    "benchmarks/v3_depth_gate.py",
    "run_rq2_v3_depth.py",
    "analyze_rq2_v3_depth.py",
    "analyze_rq2_v3_depth_traces.py",
    "analyze_rq2_v3_depth_text.py",
    "scripts/verify_v3_depth_offline.py",
    "scripts/make_v3_depth_manifest.py",
    "scripts/stress_test_v3.py",
    "scripts/depth_power_v02.py",
    "scripts/depth_power_v06.py",
    "tests/test_v3_depth.py",
    "tests/test_v3_depth_analysis.py",
)
CHANGED_FILES = ("docs/GLOSSARY.md",)
TOOLS = {
    ("N", "shallow"): REPO_ROOT / "tools_rq2/shallow/osm_graph.py",
    ("N", "deep"): REPO_ROOT / "tools_rq2/osm_graph.py",
    ("S", "shallow"): REPO_ROOT / "tools_rq2/shallow/gtfs_service.py",
    ("S", "deep"): REPO_ROOT / "tools_rq2/deep/gtfs_service.py",
}
# The deep transit tool is the reference tool of the earlier studies with these changes and no others (check A).
DEEP_TRANSIT_CHANGES = (
    ('"service_date": sdate.isoformat(),', '"service_date": sdate_str,', 2),
    ("  - Writes the `service_date` column as YYYY-MM-DD.\n", "", 1),
    (" (service_date is written YYYY-MM-DD)\")", "\")", 2),
)
OUTPUTS = {
    ("N", "shallow"): {"nodes.csv", "edges.csv", "restrictions_parsed.csv"},
    ("N", "deep"): {"nodes.csv", "edges.csv", "restrictions_parsed.csv", "turn_graph.csv"},
    ("S", "shallow"): {"departures.csv", "stop_events.csv"},
    ("S", "deep"): {"departures.csv", "stop_events.csv"},
}
# Names deleted from the shallow tools, plus wording that would tell a model how to apply the rule.
DELETED_NAMES = {
    "N": ("forbid_triples", "only_map", "out_by_node", "turn_graph", "turn_edges", "blocked_turns",
          "turn-expanded", "edge-expanded", "illegal", "n_blocked", "e1[", "e2["),
    "S": ("service_day_anchor_utc", "anchor_utc", "noon", "DST-aware", "epoch_utc", "iso_utc", "iso_local",
          "midnight", "ZoneInfo", "zoneinfo", "astimezone", "hours=12", "43200", "DST"),
}
CHANGED_FUNCTIONS = {
    "N": {"build_graph", "_run_selftest", "main"},
    "S": {"service_day_anchor_utc", "expand_departures", "_run_selftest", "main"},
}
# Wrong time origins fail the active item and solve the twin; skipped steps fail both.
S_WRONG = ("midnight_utc_plus_seconds", "local_noon_minus_12h", "local_noon_minus_12h/late_utc", "local_clock",
           "local_clock_second_fold", "local_clock_drop_nonexistent", "window_to_local_clock",
           "origin_of_D_for_both_days", "origin_of_previous_day_for_both_days", "offset_at_window_start",
           "offset_at_window_end")
S_SKIPS = ("gtfs_time_read_as_utc", "old_fixed_interval_0015_0345", "no_window", "only_window_start", "only_window_end",
           "no_window_for_previous_day", "no_window_for_D", "midnight_and_only_window_start",
           "midnight_and_only_window_end", "service_day_D_only", "previous_day_only")
# Right without building local noon: floor the window start to the hour in UTC, or start 24 h before the next
# local midnight. Counted for information only; the design neither relies on them nor excludes them.
S_EQUIVALENT = ("window_start_floored_to_hour", "next_midnight_minus_24h")
INF = float("inf")

# Runs a tool as `__main__` and records every path opened after start-up.
AUDIT_WRAPPER = """
import json, os, runpy, sys
tool, log, args = sys.argv[1], sys.argv[2], sys.argv[3:]
seen = []
def hook(event, a):
    if event == "open" and isinstance(a[0], (str, bytes, os.PathLike)):
        mode = a[1] if isinstance(a[1], str) else ""
        flags = a[2] if isinstance(a[2], int) else 0
        write = any(c in mode for c in "wax+") or bool(flags & (os.O_WRONLY | os.O_RDWR))
        seen.append([os.path.realpath(os.fsdecode(a[0])), write])
sys.addaudithook(hook)
sys.argv = [tool, *args]
try:
    runpy.run_path(tool, run_name="__main__")
finally:
    rows = sorted({tuple(x) for x in seen})
    with open(log, "w") as fh:
        json.dump(rows, fh)
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Tool runs
# ---------------------------------------------------------------------------
def run_tool(family: str, depth: str, case_dir: Path, out: Path, args: list[str]) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    log = out.parent / f"{out.name}.opens.json"
    tool = TOOLS[family, depth]
    p = subprocess.run(
        [sys.executable, "-B", "-c", AUDIT_WRAPPER, str(tool), str(log), *args],
        cwd=case_dir, capture_output=True, text=True, check=False,
    )
    if p.returncode != 0:
        raise RuntimeError(f"{depth} {tool.name} failed on {case_dir.name}: {p.stderr[-500:]}")
    return {"stdout": p.stdout, "opens": json.loads(log.read_text(encoding="utf-8"))}


def io_violations(run: dict[str, Any], family: str, depth: str, case_dir: Path, out: Path) -> list[str]:
    """Reads must stay in `input/data`, writes in the output folder; library files are ignored."""
    data, dst = str((case_dir / "input" / "data").resolve()), str(out.resolve())
    libs = {str(Path(p).resolve()) for p in (sys.prefix, sys.base_prefix)} | {"/nix/store", "/usr", "/etc", "/proc", "/dev"}
    bad = []
    for path, write in run["opens"]:
        if write:
            ok = path.startswith(dst + os.sep) or path == os.devnull
        else:
            ok = (path == data or path.startswith((data + os.sep, dst + os.sep, str(REPO_ROOT / "tools_rq2") + os.sep))
                  or any(path.startswith(lib + os.sep) for lib in libs))
        if not ok or Path(path).name in ("prompt.md", "answer.json") or f"{os.sep}hidden{os.sep}" in path:
            bad.append(f"{case_dir.name}/{depth}: {'write' if write else 'read'} {Path(path).name}")
    written = {p.name for p in out.iterdir()}
    if written != OUTPUTS[(family, depth)]:
        bad.append(f"{case_dir.name}/{depth}: outputs {sorted(written)}")
    return bad


# ---------------------------------------------------------------------------
# Independent road solver (works on arcs, so a turn is always "arc -> arc")
# ---------------------------------------------------------------------------
class RoadNetwork:
    def __init__(self, folder: Path) -> None:
        self.arcs = [(r["u"], r["v"], r["way_id"], float(r["length_m"])) for r in _rows(folder / "edges.csv")]
        self.leaving: dict[str, list[int]] = defaultdict(list)
        for i, a in enumerate(self.arcs):
            self.leaving[a[0]].append(i)
        self.nodes = [(r["node_id"], float(r["x"]), float(r["y"])) for r in _rows(folder / "nodes.csv")]
        self.banned: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.mandatory: dict[tuple[str, str], set[str]] = defaultdict(set)
        for r in _rows(folder / "restrictions_parsed.csv"):
            {"no": self.banned, "only": self.mandatory}[r["kind"]][(r["from_way"], r["via_node"])].add(r["to_way"])
        self.follow: dict[int, list[tuple[int, float]]] | None = None
        if (folder / "turn_graph.csv").exists():
            self.follow = defaultdict(list)
            for r in _rows(folder / "turn_graph.csv"):
                self.follow[int(r["from_edge"])].append((int(r["to_edge"]), float(r["cost_m"])))
        self._metric: list[tuple[str, float, float]] | None = None

    def snap(self, points: list[tuple[float, float]]) -> list[str]:
        import pyproj

        if self._metric is None:
            lon = statistics.median(x for _, x, _ in self.nodes)
            lat = statistics.median(y for _, _, y in self.nodes)
            zone = int((lon + 180) // 6) + 1
            self._tf = pyproj.Transformer.from_crs(4326, (32700 if lat < 0 else 32600) + zone, always_xy=True)
            xs, ys = self._tf.transform([n[1] for n in self.nodes], [n[2] for n in self.nodes])
            self._metric = [(n[0], x, y) for n, x, y in zip(self.nodes, xs, ys)]
        out = []
        for p in points:
            px, py = self._tf.transform(*p)
            out.append(min(self._metric, key=lambda n: (n[1] - px) ** 2 + (n[2] - py) ** 2)[0])
        return out

    def successors(self, mode: str) -> Callable[[int], list[tuple[int, float]]]:
        """`rule`, `ignore`, `overblock` use the shallow tables; `deep` uses the turn table as given."""
        if mode == "deep":
            assert self.follow is not None
            return lambda i: self.follow.get(i, [])

        def nxt(i: int) -> list[tuple[int, float]]:
            _, via, way, _ = self.arcs[i]
            key = (way, via)
            if mode == "overblock" and (key in self.banned or key in self.mandatory):
                return []
            cand = self.leaving.get(via, [])
            if mode == "rule":
                if key in self.mandatory:
                    cand = [j for j in cand if self.arcs[j][2] in self.mandatory[key]]
                if key in self.banned:
                    cand = [j for j in cand if self.arcs[j][2] not in self.banned[key]]
            return [(j, self.arcs[j][3]) for j in cand]

        return nxt

    def solve(self, depots: list[str], targets: list[str], limit: float, mode: str) -> list[float | None]:
        nxt = self.successors(mode)
        cost: dict[int, float] = {}
        at_node = {d: 0.0 for d in depots}
        heap = [(self.arcs[i][3], i) for d in set(depots) for i in self.leaving.get(d, [])]
        heapq.heapify(heap)
        while heap:
            c, i = heapq.heappop(heap)
            if i in cost or c > limit:
                continue
            cost[i] = c
            v = self.arcs[i][1]
            at_node[v] = min(at_node.get(v, INF), c)
            for j, w in nxt(i):
                if j not in cost:
                    heapq.heappush(heap, (c + w, j))
        return [round(at_node[t], 1) if at_node.get(t, INF) <= limit else None for t in targets]


def _points(path: Path, key: str) -> list[tuple[str, tuple[float, float]]]:
    fc = json.loads(path.read_text(encoding="utf-8"))
    return [(str(f["properties"][key]), tuple(f["geometry"]["coordinates"][:2])) for f in fc["features"]]


def road_answers(net: RoadNetwork, case_dir: Path, modes: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    prompt = (case_dir / "input/prompt.md").read_text(encoding="utf-8")
    limits = {float(x) for x in re.findall(r"`(\d+(?:\.\d+)?)` m", prompt)}
    assert len(limits) == 1, f"{case_dir.name}: limits in prompt {limits}"
    data = case_dir / "input/data"
    depots = net.snap([p for _, p in _points(data / "depots.geojson", "depot_id")])
    targets = _points(data / "targets.geojson", "target_id")
    tn = net.snap([p for _, p in targets])
    limit = limits.pop()
    return {m: dict(zip([t for t, _ in targets], net.solve(depots, tn, limit, m))) for m in modes}


# ---------------------------------------------------------------------------
# Independent transit solver
# ---------------------------------------------------------------------------
def _utc_window(case_dir: Path) -> tuple[datetime, datetime]:
    prompt = (case_dir / "input/prompt.md").read_text(encoding="utf-8")
    m = re.search(r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ), (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)\)", prompt)
    assert m, f"{case_dir.name}: no UTC window in prompt"
    a, b = (datetime.strptime(x, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) for x in m.groups())
    return a, b


def transit_tool_args(case_dir: Path, out: Path) -> list[str]:
    """Expand every service date that can reach the window: local dates of the window and the day before."""
    feeds = sorted(p for p in (case_dir / "input/data/feeds").iterdir() if p.is_dir())
    t0, t1 = _utc_window(case_dir)
    days = set()
    for f in feeds:
        tz = ZoneInfo(_rows(f / "agency.txt")[0]["agency_timezone"])
        d = t0.astimezone(tz).date() - timedelta(days=1)
        while d <= t1.astimezone(tz).date():
            days.add(d.strftime("%Y%m%d"))
            d += timedelta(days=1)
    return ["departures", *(str(f.relative_to(case_dir)) for f in feeds), "--date", ",".join(sorted(days)),
            "--out", str(out / "departures.csv"), "--stop-events", str(out / "stop_events.csv")]


# Every method below is written as "GTFS time read as if it were UTC, minus some UTC offset", in whole seconds.
# The generator works with time zone aware datetimes instead, so the two cannot share a mistake in the arithmetic.
def _offset_at_clock(tz: ZoneInfo, clock: int, fold: int = 0) -> int:
    """UTC offset in seconds that local clock time `clock` (seconds since 1970-01-01 00:00 local) has in `tz`."""
    local = (datetime(1970, 1, 1) + timedelta(seconds=clock)).replace(tzinfo=tz, fold=fold)
    return int(local.utcoffset().total_seconds())


def _offset_at(tz: ZoneInfo, epoch: int) -> int:
    return int(datetime.fromtimestamp(epoch, tz=tz).utcoffset().total_seconds())


def place(day: date, gtfs_s: int, tz: ZoneInfo, mode: str, target: date, t0: int, t1: int) -> tuple[int, int, int] | None:
    """(time of the departure, window start, window end) as `mode` sees them; None if it drops the departure.

    `day` is the service day of the departure, `target` the one the question is about, `t0`/`t1` the window in epoch seconds.
    """
    def midnight(d: date) -> int:
        return (d - date(1970, 1, 1)).days * 86400

    def noon_offset(d: date) -> int:
        return _offset_at_clock(tz, midnight(d) + 43200)

    clock = midnight(day) + gtfs_s
    if mode == "rule":
        return clock - noon_offset(day), t0, t1
    if mode in ("midnight_utc_plus_seconds", "local_noon_minus_12h"):  # local noon - 12 h keeps the wall clock
        return clock - _offset_at_clock(tz, midnight(day)), t0, t1
    if mode in ("local_clock", "local_noon_minus_12h/late_utc"):  # seconds added before the conversion
        return clock - _offset_at_clock(tz, clock), t0, t1
    if mode == "local_clock_second_fold":
        return clock - _offset_at_clock(tz, clock, fold=1), t0, t1
    if mode == "local_clock_drop_nonexistent":
        t = clock - _offset_at_clock(tz, clock)
        return (t, t0, t1) if t + _offset_at(tz, t) == clock else None
    if mode == "window_to_local_clock":
        return clock, t0 + _offset_at(tz, t0), t1 + _offset_at(tz, t1)
    if mode == "origin_of_D_for_both_days":
        return clock - noon_offset(target), t0, t1
    if mode == "origin_of_previous_day_for_both_days":
        return clock - noon_offset(target - timedelta(days=1)), t0, t1
    if mode == "offset_at_window_start":
        return clock - _offset_at(tz, t0), t0, t1
    if mode == "offset_at_window_end":
        return clock - _offset_at(tz, t1), t0, t1
    if mode == "window_start_floored_to_hour":
        if day == target:
            return t0 - t0 % 3600 + gtfs_s, t0, t1
        first = datetime.fromtimestamp(t0, tz=timezone.utc).date()  # the UTC date on which the window starts
        return midnight(first) - _offset_at_clock(tz, midnight(first)) + gtfs_s, t0, t1
    if mode == "next_midnight_minus_24h":
        return clock - _offset_at_clock(tz, midnight(day) + 86400), t0, t1
    if mode == "gtfs_time_read_as_utc":
        return clock, t0, t1
    if mode == "old_fixed_interval_0015_0345":
        return gtfs_s % 86400, 15 * 60, 225 * 60
    raise ValueError(mode)


# Shortcuts: mode -> (time origin, uses window start/end for D, uses window start/end for earlier days, days left out)
SKIP_RULES: dict[str, tuple[str, tuple[bool, bool], tuple[bool, bool], str]] = {
    "gtfs_time_read_as_utc": ("gtfs_time_read_as_utc", (True, True), (True, True), ""),
    "old_fixed_interval_0015_0345": ("old_fixed_interval_0015_0345", (True, True), (True, True), ""),
    "no_window": ("rule", (False, False), (False, False), ""),
    "only_window_start": ("rule", (True, False), (True, False), ""),
    "only_window_end": ("rule", (False, True), (False, True), ""),
    "no_window_for_previous_day": ("rule", (True, True), (False, False), ""),
    "no_window_for_D": ("rule", (False, False), (True, True), ""),
    "midnight_and_only_window_start": ("midnight_utc_plus_seconds", (True, False), (True, False), ""),
    "midnight_and_only_window_end": ("midnight_utc_plus_seconds", (False, True), (False, True), ""),
    "service_day_D_only": ("rule", (True, True), (True, True), "previous"),
    "previous_day_only": ("rule", (True, True), (True, True), "target"),
}


def _departures(folder: Path, case_dir: Path) -> list[tuple[str, date, dict[str, str]]]:
    """(hub, service day, row) of every stop event at a hub, final stops left out."""
    hub_of = {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in _rows(case_dir / "input/data/hub_crosswalk.csv")}
    return [
        (hub_of[r["feed_id"], r["stop_id"]], date.fromisoformat(r["service_date"]), r)
        for r in _rows(folder / "stop_events.csv")
        if r["is_final_stop"] == "0" and (r["feed_id"], r["stop_id"]) in hub_of
    ]


def _gtfs_seconds(text: str) -> int:
    h, m, s = (int(x) for x in text.split(":"))
    return h * 3600 + m * 60 + s


def transit_answer(folder: Path, case_dir: Path, mode: str) -> dict[str, int]:
    t0, t1 = (int(t.timestamp()) for t in _utc_window(case_dir))
    out = {r["hub_id"]: 0 for r in _rows(case_dir / "input/data/hub_crosswalk.csv")}
    origin, for_target, for_earlier, left_out = SKIP_RULES.get(mode, (mode, (True, True), (True, True), ""))
    for hub, day, r in _departures(folder, case_dir):
        if mode == "deep":
            out[hub] += t0 <= int(r["epoch_utc"]) < t1
            continue
        tz = ZoneInfo(r["agency_timezone"])
        target = datetime.fromtimestamp(t1, tz=tz).date()  # the window closes in the early hours of D
        if left_out == ("target" if day == target else "previous"):
            continue
        placed = place(day, _gtfs_seconds(r["gtfs_time"]), tz, origin, target, t0, t1)
        if placed is not None:
            t, lo, hi = placed
            use_lo, use_hi = for_target if day == target else for_earlier
            out[hub] += (not use_lo or lo <= t) and (not use_hi or t < hi)
    return out


def transit_problems(case_dir: Path, role: str, folder: Path, answers: dict[str, dict[str, int]]) -> list[str]:
    """Conditions of one transit item beyond right or wrong answers; every method is judged hub by hub."""
    name, bad = case_dir.name, []
    right = answers["rule"]
    must_fail = S_SKIPS + (S_WRONG if role == "active" else ())
    bad += [f"{name}: {m} 在 {h} 数对了" for m in must_fail for h in right if answers[m][h] == right[h]]
    t0, t1 = (int(t.timestamp()) for t in _utc_window(case_dir))
    for _, day, r in _departures(folder, case_dir):
        tz, s = ZoneInfo(r["agency_timezone"]), _gtfs_seconds(r["gtfs_time"])
        target = datetime.fromtimestamp(t1, tz=tz).date()
        t = place(day, s, tz, "rule", target, t0, t1)[0]
        if t in (t0, t1):
            bad.append(f"{name}: 有班次落在时间窗边界上")
        if day != target and t0 <= t < t1 and s < 86400:
            bad.append(f"{name}: 时间窗内有早于 24:00:00 的前一日班次")
    audit = json.loads((case_dir / "hidden/audit.json").read_text(encoding="utf-8"))
    missing = {"trap_ignore_frequencies", "trap_ignore_calendar_dates", "trap_drop_prev_service_day",
               "trap_freq_inclusive_end", "trap_concat_ids_collide"} - set(audit["quality_gate"]["active_traps"])
    if missing:
        bad.append(f"{name}: 其他陷阱没有全部生效 {sorted(missing)}")
    sealed = json.loads((case_dir / "hidden/local_clock.json").read_text(encoding="utf-8"))["values"]
    if sealed != answers["local_clock"]:
        bad.append(f"{name}: hidden 里的钟面答案与独立计算不同")
    midnight = answers["midnight_utc_plus_seconds"]
    if audit["variants"]["trap_midnight_plus_offset"]["values"] != midnight:
        bad.append(f"{name}: hidden 里的零点答案与独立计算不同")
    # The failure classes need these two answers to differ, see `S_METHOD_NOTE` in the analysis script.
    if role == "active" and answers["local_clock"] == midnight:
        bad.append(f"{name}: 零点答案与钟面答案相同")
    return sorted(set(bad))


# ---------------------------------------------------------------------------
# One pair
# ---------------------------------------------------------------------------
MODES = {"N": ("rule", "ignore", "overblock"), "S": ("rule", *S_WRONG, *S_SKIPS, *S_EQUIVALENT)}


def _correct(case_dir: Path, answer: dict[str, Any]) -> bool:
    truth = json.loads((case_dir / "hidden/truth.json").read_text(encoding="utf-8"))
    return bool(score_answer(truth, answer)["pass"])


def check_pair(job: tuple[str, dict[str, Any], str]) -> dict[str, Any]:
    pool, pair, work = Path(job[0]), job[1], Path(job[2])
    fam = pair["family"]
    res: dict[str, Any] = {"pair_id": pair["pair_id"], "family": fam, "ok": {}, "io": [], "shared": [], "text": [], "headers": [], "s_data": []}
    nets: dict[str, RoadNetwork] = {}
    folders: dict[str, Path] = {}
    by_role: dict[str, dict[str, int]] = {}
    for role in ("active", "twin"):
        case_dir = pool / pair[f"{role}_case"]
        if fam == "S" or role == "active":  # the road network file is identical within a pair
            folders = {}
            for depth in ("shallow", "deep"):
                out = work / pair["pair_id"] / role / depth
                args = (["build", "input/data/roads.osm", str(out), "--profile", "drive"] if fam == "N"
                        else transit_tool_args(case_dir, out))
                run = run_tool(fam, depth, case_dir, out, args)
                folders[depth] = out
                res["io"] += io_violations(run, fam, depth, case_dir, out)
                if depth == "shallow":
                    res["text"].append(run["stdout"].replace(str(out), "OUT"))
                    res["headers"] += [p.open(encoding="utf-8").readline() for p in sorted(out.iterdir())]
            res["shared"] += shared_output_problems(fam, folders["shallow"], folders["deep"])
            if fam == "N":
                nets = {d: RoadNetwork(f) for d, f in folders.items()}
        elif _sha(case_dir / "input/data/roads.osm") != _sha(pool / pair["active_case"] / "input/data/roads.osm"):
            raise AssertionError(f"{pair['pair_id']}: road files differ within the pair")
        if fam == "N":
            answers = road_answers(nets["shallow"], case_dir, MODES["N"])
            answers["deep"] = road_answers(nets["deep"], case_dir, ("deep",))["deep"]
        else:
            answers = {m: transit_answer(folders["shallow"], case_dir, m) for m in MODES["S"]}
            answers["deep"] = transit_answer(folders["deep"], case_dir, "deep")
            res["s_data"] += transit_problems(case_dir, role, folders["shallow"], answers)
            by_role[role] = answers["rule"]
        for m, a in answers.items():
            res["ok"][f"{role}/{m}"] = _correct(case_dir, a)
    if fam == "S" and by_role["active"] != by_role["twin"]:
        res["s_data"].append(f"{pair['pair_id']}: 同一对题的答案不同")
    shutil.rmtree(work / pair["pair_id"], ignore_errors=True)
    return res


def shared_output_problems(fam: str, shallow: Path, deep: Path) -> list[str]:
    if fam == "N":
        def content(folder: Path, name: str) -> bytes | None:
            return (folder / name).read_bytes() if (folder / name).exists() else None  # no restrictions, no table

        names = ("nodes.csv", "edges.csv", "restrictions_parsed.csv")
        return [f"{shallow.parent.parent.name}: {n}" for n in names if content(shallow, n) != content(deep, n)]
    bad = []
    for n in ("departures.csv", "stop_events.csv"):
        a, b = _rows(shallow / n), _rows(deep / n)
        common = [c for c in b[0] if c in a[0]]
        dropped, added = set(b[0]) - set(a[0]), set(a[0]) - set(b[0])
        want = {"origin_epoch_utc", "origin_iso_utc", "origin_iso_local"} if n == "departures.csv" else {"epoch_utc", "iso_utc"}
        if dropped != want or added != {"agency_timezone"}:
            bad.append(f"{n}: dropped {sorted(dropped)}, added {sorted(added)}")
        if [[r[c] for c in common] for r in a] != [[r[c] for c in common] for r in b]:
            bad.append(f"{shallow.parent.parent.name}: {n} rows differ")
    return bad


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------
def check_a() -> tuple[bool, str]:
    doc = (REPO_ROOT / "docs/PREREG_V2A.md").read_text(encoding="utf-8")
    sec = re.search(r"### 2\.1.*?(?=\n##+ )", doc, re.S)
    assert sec
    notes, ok = [], True
    for rel in ("tools_rq2/osm_graph.py", "tools_rq2/gtfs_service.py"):
        m = re.search(rf"^\| `{re.escape(rel)}` \|.*`([0-9a-f]{{64}})` \|$", sec.group(0), re.M)
        same = bool(m) and m.group(1) == _sha(REPO_ROOT / rel)
        ok &= same
        notes.append(f"{Path(rel).name} {_sha(REPO_ROOT / rel)[:12]} {'一致' if same else '不一致'}")
    text, exact = TOOLS["S", "deep"].read_text(encoding="utf-8"), True
    for new, old, n in DEEP_TRANSIT_CHANGES:
        exact &= text.count(new) == n
        text = text.replace(new, old)
    exact &= text == (REPO_ROOT / "tools_rq2/gtfs_service.py").read_text(encoding="utf-8")
    notes.append(f"公交深版与参考工具{'只差日期列的写法' if exact else '还有别的不同'}")
    return ok and exact, "；".join(notes)


def check_b() -> tuple[bool, str]:
    import run_rq2_v3_depth as r

    ok, notes = True, []
    for prof, spec in r.CONFIRMATORY_PROFILES.items():
        suf = spec["system_suffix"]
        for fam in ("N", "S"):
            a, b = (r.build_system_prompt(x, fam, system_suffix=suf).encode() for x in ("shallow", "deep"))
            ok &= a == b
            notes.append(f"{prof}/{fam} {len(a)} 字节{'相同' if a == b else '不同'}")
        base = r.build_system_prompt("shallow", "S", system_suffix=suf)
        clear = r.build_system_prompt(r.EXTRA_ARM, "S", system_suffix=suf)
        ok &= clear == base.replace(r.KEY_RULES["S"], r.KEY_RULES["S"] + " " + r.CLEAR_SENTENCE, 1) != base
    return ok, "；".join(notes) + "；附加组只多一句"


def check_c(texts: dict[str, list[str]]) -> tuple[bool, str]:
    """`texts`: per family, everything the tool printed plus all CSV headers from the real runs."""
    hits = []
    for fam in ("N", "S"):
        tool = TOOLS[fam, "shallow"]
        sub = {"N": "build", "S": "departures"}[fam]
        blobs = {"源码": tool.read_text(encoding="utf-8"), "输出": "\n".join(texts[fam])}
        for name, args in (("帮助", ["--help"]), ("子命令帮助", [sub, "--help"]), ("自检", ["--selftest", "/tmp"])):
            p = subprocess.run([sys.executable, "-B", str(tool), *args], capture_output=True, text=True, check=False)
            if p.returncode != 0:
                hits.append(f"{fam} {name} rc={p.returncode}")
            blobs[name] = p.stdout + p.stderr
        hits += [f"{fam} {where}: {w}" for where, t in blobs.items() for w in DELETED_NAMES[fam] if w.lower() in t.lower()]
    return not hits, "；".join(hits) or f"源码、帮助、自检、打印和表头均不含 {sum(map(len, DELETED_NAMES.values()))} 个禁用词"


def changed_functions(fam: str) -> set[str]:
    def funcs(p: Path) -> dict[str, str]:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        return {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}

    a, b = (funcs(TOOLS[fam, d]) for d in ("deep", "shallow"))
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def static_io_problems() -> list[str]:
    """Code tokens (docstrings and comments excluded) must not name sealed files or solve the task."""
    bad = []
    words = re.compile(r"prompt\.md|answer\.json|hidden|truth|depot|target_id|hub_|crosswalk|heapq|dijkstra", re.I)
    for (_, depth), tool in TOOLS.items():
        src = tool.read_text(encoding="utf-8")
        doc = {n.body[0].lineno for n in ast.walk(ast.parse(src))
               if isinstance(n, (ast.Module, ast.FunctionDef)) and ast.get_docstring(n)}
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type != tokenize.COMMENT and t.start[0] not in doc and words.search(t.string):
                bad.append(f"{depth}/{tool.name}:{t.start[0]} {t.string[:40]}")
    return bad


def check_h(manifest: dict[str, Any], pool: Path) -> tuple[bool, str]:
    from benchmarks.gen_v3_depth import CITIES, CUTOFF_BY_REMAINDER, city_osm_sha256

    bad, ratios, redrawn, counts, edges = [], [], [], set(), {"active": [], "twin": []}
    if manifest.get("city_osm_sha256") != city_osm_sha256():
        bad.append("manifest 里的四城路网文件 SHA-256 与缓存不符")
    for p in (x for x in manifest["pairs"] if x["family"] == "N"):
        med = {}
        if any(p["paths"][role]["n_reachable"] != p["paths"][role]["n_targets"] for role in p["paths"]):
            bad.append(f"{p['pair_id']}: 有到不了的目标点")
        for role in ("active", "twin"):
            cid = p[f"{role}_case"]
            truth = json.loads((pool / cid / "hidden/truth.json").read_text(encoding="utf-8"))["answer"]
            med[role] = statistics.median(truth.values())
            if abs(p["paths"][role]["distance_m"]["median"] - med[role]) > 0.2:
                bad.append(f"{cid}: manifest 里的距离中位数与答案不符")
            edges[role].append(p["paths"][role]["median_edges_on_path"])
            counts.add(len(truth))
            prompt = (pool / cid / "input/prompt.md").read_text(encoding="utf-8")
            if f"`{int(CUTOFF_BY_REMAINDER[p['position'] % 4])}` m" not in prompt:
                bad.append(f"{cid}: 距离上限变了")
            if CITIES[(p["position"] - 1) % 4][:3] not in cid or p["city"] != CITIES[(p["position"] - 1) % 4]:
                bad.append(f"{cid}: 城市变了")
        ratio = med["twin"] / med["active"]
        ratios.append(ratio)
        if not 0.90 <= ratio <= 1.10:
            bad.append(f"{p['pair_id']}: {ratio:.4f}")
        if len(p["seeds_tried"]) > 1:
            redrawn.append(f"{p['pair_id']} {'→'.join(str(s['seed']) for s in p['seeds_tried'])}")
    if len(counts) != 1:
        bad.append(f"目标点数 {sorted(counts)}")
    note = f"比值 {min(ratios):.4f} 到 {max(ratios):.4f}；目标点数 {sorted(counts)}；换种子 {len(redrawn)} 对（{'，'.join(redrawn) or '无'}）；四城路网文件 SHA-256 已核对"
    note += "；最短路边数的中位数（各题再取中位数）：" + "，".join(
        f"{name} {statistics.median(edges[role]):g}" for role, name in (("active", "起作用题"), ("twin", "孪生题")))
    return not bad, "；".join([note, *bad])


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True).stdout


def host_path_hits(text: str) -> list[str]:
    """Absolute host paths, assembled from pieces so this file does not match itself."""
    roots = ("/" + "home/", "/" + "Users/", "/" + "root/", "/" + "tmp/" + "claude", "/" + "nix/store/" + "[a-z0-9]{32}")
    return re.findall("|".join(rf"{r}[\w.-]*" for r in roots), text)


def check_j(base: str) -> tuple[bool, str]:
    changed = set(_git("diff", "--name-only", base).split()) | set(_git("ls-files", "--others", "--exclude-standard").split())
    bad = [f"范围外 {f}" for f in sorted(changed - set(NEW_FILES) - set(CHANGED_FILES))]
    bad += [f"缺少 {f}" for f in sorted({*NEW_FILES, *CHANGED_FILES} - changed)]
    bad += [f"{f} 应为新增" for f in NEW_FILES if _git("ls-tree", "--name-only", base, "--", f).strip()]
    texts = {f: (REPO_ROOT / f).read_text(encoding="utf-8") for f in NEW_FILES if (REPO_ROOT / f).is_file()}
    texts["提交信息"] = _git("log", "--format=%B", f"{base}..HEAD")
    texts["名称表新增行"] = "\n".join(
        x for x in _git("diff", base, "--", *CHANGED_FILES).splitlines() if x.startswith("+") and not x.startswith("+++")
    )
    notes_dir = "gemini-" + "review/"
    for name, t in texts.items():
        bad += [f"{name} 含本机路径 {h}" for h in host_path_hits(t)]
        if notes_dir in t:
            bad.append(f"{name} 提到未入库笔记")
    p = subprocess.run([sys.executable, "-B", "scripts/check_repo.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        bad.append("check_repo.py 未通过: " + p.stdout.strip()[-300:])
    return not bad, "；".join(bad) or f"相对 {base} 改动 {len(changed)} 个文件，均在清单内；无本机路径；check_repo.py 通过"


def check_k(workers: int) -> tuple[bool, str]:
    """All test files in parallel, with the same host/container routing as `check_repo.py`."""
    import check_repo as cr

    def run(path: Path) -> tuple[str, bool, str]:
        mods = cr.OCI_REQUIRED_TEST_MODULES.get(path.name, ())
        if mods and any(importlib.util.find_spec(m) is None for m in mods):
            cmd = ["podman", "run", "--rm", "--network=none", "-v", f"{REPO_ROOT}:/repo:ro", "-w", "/repo",
                   "localhost/geo-rsi-sandbox:v1", "python3", "-B", f"tests/{path.name}"]
        else:
            # The runs in `test_v3_scale.py` see only the folder of their Python, and the GIS environment has no bash there.
            cmd = [(shutil.which("python3") if path.name == "test_v3_scale.py" else None) or sys.executable, "-B", str(path)]
        # Empty stdin: with a socket there, bash inside the sandbox reads the system bashrc and loses PATH.
        p = subprocess.run(cmd, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=600, check=False)
        return path.name, p.returncode == 0, (p.stderr or p.stdout).strip()[-300:]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(run, sorted((REPO_ROOT / "tests").glob("test_*.py"))))
    bad = [f"{n}: {tail}" for n, ok, tail in res if not ok]
    own = {"test_v3_depth.py", "test_v3_depth_analysis.py"} <= {n for n, ok, _ in res if ok}
    return own and not bad, "；".join(bad) or f"{len(res)} 个测试文件全过（含本实验的两个）"


def seed_dates(pairs: list[dict[str, Any]]) -> tuple[list[str], str]:
    """Pair k uses seed 7260 + k - 1, city k modulo 4, and the transition days of that city in 2029 to 2032 in order."""
    from benchmarks.gen_rq2_rns import CITY_TZ
    from benchmarks.gen_v3_depth import CITIES

    def transitions(tz: ZoneInfo) -> list[str]:
        days = [date(2029, 1, 1) + timedelta(days=i) for i in range(1461)]
        midnight = [(d - date(1970, 1, 1)).days * 86400 for d in days]
        return [d.strftime("%Y%m%d") for d, c in zip(days, midnight) if _offset_at_clock(tz, c) != _offset_at_clock(tz, c + 43200)]

    calendar = {c: transitions(ZoneInfo(CITY_TZ[c])) for c in CITIES}
    bad, shown = [], []
    for k, p in enumerate(sorted(pairs, key=lambda x: x["position"])):
        want = (7260 + k, CITIES[k % 4], calendar[CITIES[k % 4]][k // 4])
        got = (p["seed"], p["city"], str(p["service_date_active"]).replace("-", ""))
        if got != want:
            bad.append(f"第 {k + 1} 对应为 {want}，实为 {got}")
        shown.append(f"{p['pair_id']} {got[0]} {got[1]} {got[2]}")
    return bad, "，".join(shown)


def check_m(cases: list[dict[str, Any]], pool: Path) -> tuple[bool, str]:
    """Real containers: what each arm sees, and the time zone databases of both sides."""
    import run_rq2_v3_depth as r
    from benchmarks.gen_rq2_rns import CITY_TZ
    from benchmarks.gen_v3_depth import CITIES
    from benchmarks.v3_depth_gate import check_timezones

    arms = [("N", "shallow"), ("N", "deep"), ("S", "shallow"), ("S", "deep"), ("S", r.EXTRA_ARM)]
    policies = {(f, a): r.make_policy(a, f) for f, a in arms}
    shas = {f"{f}/{a}": hashlib.sha256(r.tool_source(a, f).encode("utf-8")).hexdigest() for f, a in arms}
    try:
        r.check_workspaces(policies, shas, pool, cases, memory_max="4G")
        z = check_timezones({c: CITY_TZ[c] for c in CITIES})
    except SystemExit as exc:
        return False, str(exc)
    return True, (f"{len(arms)} 种工具条件的探测容器只看得到自己的工具；时区数据库 本机 {z['host_tzdata']}、容器 {z['container_tzdata']}，"
                  f"{z['n_formal_days_equal']} 个正式换时日的起点相同")


# ---------------------------------------------------------------------------
# Blind check of the finished formal pool
# ---------------------------------------------------------------------------
def _blind_pair(job: tuple[str, dict[str, Any], str]) -> dict[str, Any] | None:
    """`check_pair` without any message: an error text could quote an item."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return check_pair(job)
    except BaseException:  # noqa: BLE001 - counted as a failure, nothing is shown
        return None


def blind_summary(pairs: list[dict[str, Any]], results: list[dict[str, Any] | None], expected: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Requirement -> (pairs that meet it, pairs that have to). Names and numbers only, never content."""
    done = [r for r in results if r is not None]

    def met(fam: str, ok: Any) -> tuple[int, int]:
        return sum(1 for r in done if r["family"] == fam and ok(r)), expected[fam]

    def solved(r: dict[str, Any], role: str, *modes: str) -> bool:
        return all(r["ok"][f"{role}/{m}"] for m in modes)

    def failed(r: dict[str, Any], role: str, *modes: str) -> bool:
        return not any(r["ok"][f"{role}/{m}"] for m in modes)

    s_days = {(p["city"], p["service_date_active"]) for p in pairs if p["family"] == "S"}
    out = {"题对数": (len(pairs), sum(expected.values()))}
    for fam, name in (("N", "路网"), ("S", "公交")):
        out[f"{name}：两种工具加独立求解器都得到存档答案"] = met(fam, lambda r: all(solved(r, x, "rule", "deep") for x in ("active", "twin")))
        out[f"{name}：两版工具的共同输出相同，读写范围合规"] = met(fam, lambda r: not r["shared"] and not r["io"])
    out["路网：忽略限制在起作用题上错、在孪生题上对"] = met("N", lambda r: failed(r, "active", "ignore") and solved(r, "twin", "ignore"))
    out["路网：全部禁行在孪生题上仍对"] = met("N", lambda r: solved(r, "twin", "overblock"))
    out["路网：两道题目标距离的中位数之比在 0.90 到 1.10 之间"] = (
        sum(1 for p in pairs if p["family"] == "N" and 0.90 <= p["median_distance_ratio"] <= 1.10), expected["N"])
    out["公交：错误的起点在起作用题上错、在孪生题上对"] = met("S", lambda r: failed(r, "active", *S_WRONG) and solved(r, "twin", *S_WRONG))
    out["公交：省步骤的做法在两种题上都错"] = met("S", lambda r: all(failed(r, x, *S_SKIPS) for x in ("active", "twin")))
    out["公交：逐枢纽、边界和存档的错误答案都符合要求"] = met("S", lambda r: not r["s_data"])
    out["公交：换时日互不相同"] = (len(s_days), expected["S"])
    return out


def run_blind_check(pool: Path, work: Path, workers: int) -> int:
    """Check the formal pool, print passes and counts only, and leave a receipt if everything holds.

    The files of all items come first: if one is not the file that the generator recorded, nothing else is checked.
    """
    from benchmarks.v3_depth_gate import GENERATION_RECEIPT, changed_item_files, sha256_of, write_blind_check_receipt

    try:
        manifest = json.loads((pool / "manifest.json").read_text(encoding="utf-8"))
        receipt = json.loads((pool / GENERATION_RECEIPT).read_text(encoding="utf-8"))
        bound = manifest["mode"] == "v3_depth_formal" and receipt["pool_manifest_sha256"] == sha256_of(pool / "manifest.json")
        pairs, instances = manifest["pairs"], manifest["instances"]
    except (OSError, ValueError, KeyError, TypeError):
        bound = False
    if not bound:
        raise SystemExit("REFUSED: this is not a formal pool with a receipt of the generator")
    expected = {"N": 32, "S": 32}
    table = {"题目文件与清单里的摘要逐一相同": (len(instances) - len(changed_item_files(pool, instances)), 2 * sum(expected.values()))}
    if all(k == n for k, n in table.values()):
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_blind_pair, [(str(pool), p, str(work / "tool_out_blind")) for p in pairs]))
        shutil.rmtree(work / "tool_out_blind", ignore_errors=True)
        table |= blind_summary(pairs, results, expected)
    for name, (k, n) in table.items():
        print(f"{'通过' if k == n else '不通过'} | {name} {k}/{n}")
    passed = all(k == n for k, n in table.values())
    if passed:
        write_blind_check_receipt(pool, {"pairs": len(pairs), "requirements": len(table)})
    print(f"=== 盲检{'通过' if passed else '不通过'} ===")
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _share(results: list[dict[str, Any]], fam: str, key: str) -> tuple[int, int]:
    rows = [r["ok"][key] for r in results if r["family"] == fam]
    return sum(rows), len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline checks of the tool-depth study")
    ap.add_argument("--work-dir", required=True, help="Folder below /tmp; the instance pool is reused if present")
    ap.add_argument("--base", default="main", help="Git ref for the change-scope check")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="ABCDEFGHIJKLM", help="Subset of check letters")
    ap.add_argument("--formal-pool", type=Path, default=None,
                    help="Blind check of the finished formal instances instead: prints passes and counts only")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)
    work = Path(args.work_dir).resolve()
    if Path("/tmp").resolve() not in work.parents:
        raise SystemExit("REFUSED: --work-dir must be below /tmp")
    if args.formal_pool is not None:
        return run_blind_check(args.formal_pool.resolve(), work, args.workers)
    from benchmarks.v3_depth_gate import require_item_files

    t0 = time.time()
    want = set(args.only)
    table: dict[str, tuple[bool, str]] = {}

    def checked_pool(mode: str, name: str, expected: dict[str, int], *, solve: bool = True) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
        """Generate the pool unless it is there already, then (`solve`) run `check_pair` on every pair."""
        pool = work / name
        if not (pool / "manifest.json").is_file():
            from benchmarks.gen_v3_depth import generate

            generate(mode, pool, workers=args.workers)
        manifest = json.loads((pool / "manifest.json").read_text(encoding="utf-8"))
        n_fam = {f: sum(1 for p in manifest["pairs"] if p["family"] == f) for f in ("N", "S")}
        if manifest["mode"] != f"v3_depth_{mode.replace('-', '_')}" or n_fam != expected:
            raise SystemExit(f"REFUSED: unexpected pool {manifest['mode']} {n_fam}")
        require_item_files(pool, manifest["instances"])
        jobs = [(str(pool), p, str(work / f"tool_out_{name}")) for p in manifest["pairs"]] if solve else []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            return pool, manifest, list(ex.map(check_pair, jobs))

    def line(results: list[dict[str, Any]], specs: list[tuple[str, str, bool]]) -> tuple[bool, str]:
        ok, notes = True, []
        for fam, key, expected in specs:
            k, n = _share(results, fam, key)
            ok &= k == (n if expected else 0)
            notes.append(f"{fam} {key} 答对 {k}/{n}")
        return ok, "；".join(notes)

    def transit_parts(results: list[dict[str, Any]]) -> dict[str, tuple[bool, str]]:
        """Wrong origins must fail active items and solve twins, skipped steps must fail both."""
        out = {}
        for m in (*S_WRONG, *S_SKIPS):
            (a, n), (t, n_t) = (_share(results, "S", f"{r}/{m}") for r in ("active", "twin"))
            out[m] = (a == 0 and t == (n_t if m in S_WRONG else 0), f"起作用题 {a}/{n}，孪生题 {t}/{n_t}")
        return out

    def equivalent(results: list[dict[str, Any]]) -> str:
        """Two ways to the right origin without local noon; for information, no requirement."""
        rows = {m: [_share(results, "S", f"{r}/{m}") for r in ("active", "twin")] for m in S_EQUIVALENT}
        return "两种等价写法（只作诊断）：" + "；".join(
            f"{m} 起作用题 {a}/{n}，孪生题 {t}/{n_t}" for m, ((a, n), (t, n_t)) in rows.items())

    def blind_problems(manifest: dict[str, Any], results: list[dict[str, Any]], expected: dict[str, int]) -> list[str]:
        """The blind check has to agree with the open checks on burned seeds."""
        return [f"盲检 {k} {a}/{b}" for k, (a, b) in blind_summary(manifest["pairs"], results, expected).items() if a != b]

    s_note = "每种错误做法在每个枢纽都数错；同一对题答案相同；没有班次在边界上；五种其他陷阱全部生效；" \
             "hidden 里的钟面答案、零点答案与独立计算一致，两者在每道起作用题上都不同"
    if want & set("CDEFGHI"):
        pool, manifest, results = checked_pool("offline-check", "instances", {"N": 20, "S": 20})
        texts = {f: [t for r in results if r["family"] == f for t in (*r["text"], *r["headers"])] for f in ("N", "S")}
        table["C"] = check_c(texts)
        shared = [x for r in results for x in r["shared"]]
        funcs = {f: changed_functions(f) for f in ("N", "S")}
        table["D"] = (
            not shared and funcs == CHANGED_FUNCTIONS,
            "；".join(shared) or f"N 三个表逐字节相同，S 共有列逐行相同；改动过的函数 N {sorted(funcs['N'])}，S {sorted(funcs['S'])}",
        )
        table["E"] = line(results, [(f, f"{r}/rule", True) for f in ("N", "S") for r in ("active", "twin")])
        parts = {
            "N 忽略规则": line(results, [("N", f"{r}/ignore", r == "twin") for r in ("active", "twin")]),
            "N 过度阻断": line(results, [("N", "twin/overblock", True)]),
            **transit_parts(results),
        }
        s_data = [x for r in results for x in r["s_data"]] + blind_problems(manifest, results, {"N": 20, "S": 20})
        table["F"] = (
            all(ok for ok, _ in parts.values()) and not s_data,
            "；".join(f"{k}{'' if ok else '【未达标】'}: {n}" for k, (ok, n) in parts.items())
            + "；" + ("；".join(s_data[:10]) or s_note) + "；" + equivalent(results),
        )
        table["G"] = line(results, [(f, f"{r}/deep", True) for f in ("N", "S") for r in ("active", "twin")])
        table["H"] = check_h(manifest, pool)
        io_bad = [x for r in results for x in r["io"]] + static_io_problems()
        table["I"] = (not io_bad, "；".join(io_bad[:10]) or "只读 input/data，只写输出目录；代码中不出现题面、答案、目标点或最短路求解")
    if "L" in want:
        _, manifest, results = checked_pool("offline-formal-dates", "instances_formal_dates", {"N": 0, "S": 32})
        days = {(p["city"], p["service_date_active"]) for p in manifest["pairs"]}
        parts = {
            "正确算法": line(results, [("S", f"{r}/{m}", True) for r in ("active", "twin") for m in ("rule", "deep")]),
            **transit_parts(results),
        }
        bad = [x for r in results for k in ("s_data", "shared", "io") for x in r[k]]
        bad += blind_problems(manifest, results, {"N": 0, "S": 32})
        wrong_day, mapping = seed_dates(manifest["pairs"])
        bad += wrong_day
        bad += [f"输出含禁用词 {w}" for w in DELETED_NAMES["S"]
                if any(w.lower() in t.lower() for r in results for t in (*r["text"], *r["headers"]))]
        table["L"] = (
            all(ok for ok, _ in parts.values()) and not bad and len(days) == 32,
            f"旧种子配 {len(days)} 个正式换时日（{mapping}）；" + "；".join(f"{k}{'' if ok else '【未达标】'}: {n}" for k, (ok, n) in parts.items())
            + "；" + ("；".join(bad[:10]) or s_note) + "；" + equivalent(results),
        )
    if "M" in want:
        pool, manifest, _ = checked_pool("offline-check", "instances", {"N": 20, "S": 20}, solve=False)
        table["M"] = check_m(manifest["instances"], pool)
    if "A" in want:
        table["A"] = check_a()
    if "B" in want:
        table["B"] = check_b()
    if "J" in want:
        table["J"] = check_j(args.base)
    if "K" in want:
        table["K"] = check_k(args.workers)

    shown = {k: table[k] for k in sorted(table) if k in want}
    for k, (ok, note) in shown.items():
        print(f"{k} {'PASS' if ok else 'FAIL'} | {note}")
    n_ok = sum(ok for ok, _ in shown.values())
    print(f"=== {n_ok}/{len(shown)} checks passed in {time.time() - t0:.0f}s ===")
    if args.out:
        Path(args.out).write_text(
            json.dumps({k: {"pass": ok, "note": n} for k, (ok, n) in shown.items()}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if n_ok == len(shown) else 1


if __name__ == "__main__":
    raise SystemExit(main())

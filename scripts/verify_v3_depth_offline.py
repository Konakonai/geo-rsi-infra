#!/usr/bin/env python3
"""Offline checks A-K of the tool-depth study (burned seeds only, no model calls).

Usage (GIS python from `python3 scripts/repo_ops.py find-gis-python`):
  "$GIS_PY" -B scripts/verify_v3_depth_offline.py --work-dir /tmp/v3_depth_check

  A frozen deep tools            G solver + deep output, no rule handling
  B system prompts               H road twin distances, city road file digests
  C shallow tool wording         I tools only process data
  D shared shallow/deep output   J change scope and repository guard
  E solver + shallow + rule      K unit tests
  F solver + shallow, wrong methods (N: ignore or over-block; S: four wrong time origins)

The solvers below work only on tool CSVs, `input/` files and `prompt.md`. They share no code with
`benchmarks/gen_rq2_rns.py`; hidden files are opened by the scorer alone, after an answer exists.
"""

from __future__ import annotations

import argparse
import ast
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarks.score import score_answer  # noqa: E402

NEW_FILES = (
    "tools_rq2/shallow/osm_graph.py",
    "tools_rq2/shallow/gtfs_service.py",
    "benchmarks/gen_v3_depth.py",
    "run_rq2_v3_depth.py",
    "analyze_rq2_v3_depth.py",
    "scripts/verify_v3_depth_offline.py",
    "tests/test_v3_depth.py",
)
CHANGED_FILES = ("docs/GLOSSARY.md",)
TOOL_FILE = {"N": "osm_graph.py", "S": "gtfs_service.py"}
TOOL_DIR = {"deep": REPO_ROOT / "tools_rq2", "shallow": REPO_ROOT / "tools_rq2" / "shallow"}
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
    tool = TOOL_DIR[depth] / TOOL_FILE[family]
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


def _instant(row: dict[str, str], mode: str) -> datetime | None:
    if mode == "deep":
        return datetime.fromtimestamp(int(row["epoch_utc"]), tz=timezone.utc)
    h, m, s = (int(x) for x in row["gtfs_time"].split(":"))
    since = timedelta(hours=h, minutes=m, seconds=s)
    day = datetime.strptime(row["service_date"], "%Y%m%d")
    tz = ZoneInfo(row["agency_timezone"])
    noon = day.replace(hour=12, tzinfo=tz)
    if mode == "rule":
        return noon.astimezone(timezone.utc) - timedelta(hours=12) + since
    # Wrong methods. Same-zone arithmetic in Python keeps the wall clock, so noon - 12 h is local midnight.
    if mode == "midnight_utc_plus_seconds":
        return day.replace(tzinfo=tz).astimezone(timezone.utc) + since
    if mode == "local_noon_minus_12h":
        return (noon - timedelta(hours=12)).astimezone(timezone.utc) + since
    if mode == "local_noon_minus_12h/late_utc":  # seconds added before the conversion
        return (noon - timedelta(hours=12) + since).astimezone(timezone.utc)
    clock = (day + since).replace(tzinfo=tz)
    if mode == "local_clock":
        return clock.astimezone(timezone.utc)
    if mode == "local_clock_drop_nonexistent":
        exists = clock.astimezone(timezone.utc).astimezone(tz).replace(tzinfo=None) == day + since
        return clock.astimezone(timezone.utc) if exists else None
    raise ValueError(mode)


def transit_answer(folder: Path, case_dir: Path, mode: str) -> dict[str, int]:
    hub_of = {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in _rows(case_dir / "input/data/hub_crosswalk.csv")}
    t0, t1 = _utc_window(case_dir)
    out = {h: 0 for h in hub_of.values()}
    for r in _rows(folder / "stop_events.csv"):
        hub = hub_of.get((r["feed_id"], r["stop_id"]))
        if hub is None or r["is_final_stop"] != "0":
            continue
        t = _instant(r, mode)
        if t is not None and t0 <= t < t1:
            out[hub] += 1
    return out


def early_trip_problems(case_dir: Path, spring: bool) -> list[str]:
    """Spring instances carry S2 trips at 00:03, 00:06, 00:09 at every op_alpha hub; others have none."""
    feed = case_dir / "input/data/feeds/op_alpha"
    service = {r["trip_id"]: r["service_id"] for r in _rows(feed / "trips.txt")}
    templates = {r["trip_id"] for r in _rows(feed / "frequencies.txt")}  # templates start at 00:00:00, not real trips
    stops: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in _rows(feed / "stop_times.txt"):
        stops[r["trip_id"]].append((r["stop_id"], r["departure_time"]))
    got = sorted((service[t], *v) for t, v in stops.items() if t not in templates and v[0][1] < "00:15:00")
    want = sorted(("S2", (f"ST_{h:02d}", f"00:0{m}:00"), ("ST_TERM", f"00:{m + 10}:00")) for h in range(1, 9) for m in (3, 6, 9))
    return [] if got == (want if spring else []) else [f"{case_dir.name}: 早班车不符（{len(got)} 班）"]


# ---------------------------------------------------------------------------
# One pair
# ---------------------------------------------------------------------------
S_WRONG = ("midnight_utc_plus_seconds", "local_clock", "local_clock_drop_nonexistent",
           "local_noon_minus_12h", "local_noon_minus_12h/late_utc")
MODES = {"N": ("rule", "ignore", "overblock"), "S": ("rule", *S_WRONG)}


def _correct(case_dir: Path, answer: dict[str, Any]) -> bool:
    truth = json.loads((case_dir / "hidden/truth.json").read_text(encoding="utf-8"))
    return bool(score_answer(truth, answer)["pass"])


def check_pair(job: tuple[str, dict[str, Any], str]) -> dict[str, Any]:
    pool, pair, work = Path(job[0]), job[1], Path(job[2])
    fam = pair["family"]
    res: dict[str, Any] = {"pair_id": pair["pair_id"], "family": fam, "ok": {}, "io": [], "shared": [], "text": [], "headers": [], "s_data": []}
    nets: dict[str, RoadNetwork] = {}
    folders: dict[str, Path] = {}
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
            res["s_data"] += early_trip_problems(case_dir, pair["dst_kind"] == "spring")
            sealed = json.loads((case_dir / "hidden/local_clock.json").read_text(encoding="utf-8"))["values"]
            if sealed != answers["local_clock"]:
                res["s_data"].append(f"{case_dir.name}: hidden 里的钟面答案与独立计算不同")
            # The failure classes compare these two answers, see `S_SUBTYPE_NOTE` in the analysis script.
            midnight = answers["midnight_utc_plus_seconds"]
            audit = json.loads((case_dir / "hidden/audit.json").read_text(encoding="utf-8"))["variants"]
            if audit["trap_midnight_plus_offset"]["values"] != midnight:
                res["s_data"].append(f"{case_dir.name}: hidden 里的零点答案与独立计算不同")
            distinct = role == "active" and pair["dst_kind"] == "spring" and pair["city"] != "helsinki"
            if (answers["local_clock"] != midnight) != distinct:
                res["s_data"].append(f"{case_dir.name}: 钟面答案与零点答案{'相同' if distinct else '不同'}，与分类说明不符")
        for m, a in answers.items():
            res["ok"][f"{role}/{m}"] = _correct(case_dir, a)
    shutil.rmtree(work / pair["pair_id"], ignore_errors=True)
    return res


def shared_output_problems(fam: str, shallow: Path, deep: Path) -> list[str]:
    if fam == "N":
        names = ("nodes.csv", "edges.csv", "restrictions_parsed.csv")
        return [f"{shallow.parent.parent.name}: {n}" for n in names if (shallow / n).read_bytes() != (deep / n).read_bytes()]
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
    return ok, "；".join(notes)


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
        tool = TOOL_DIR["shallow"] / TOOL_FILE[fam]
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

    a, b = (funcs(TOOL_DIR[d] / TOOL_FILE[fam]) for d in ("deep", "shallow"))
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def static_io_problems() -> list[str]:
    """Code tokens (docstrings and comments excluded) must not name sealed files or solve the task."""
    bad = []
    words = re.compile(r"prompt\.md|answer\.json|hidden|truth|depot|target_id|hub_|crosswalk|heapq|dijkstra", re.I)
    for depth, base in TOOL_DIR.items():
        for name in TOOL_FILE.values():
            src = (base / name).read_text(encoding="utf-8")
            doc = {n.body[0].lineno for n in ast.walk(ast.parse(src))
                   if isinstance(n, (ast.Module, ast.FunctionDef)) and ast.get_docstring(n)}
            for t in tokenize.generate_tokens(io.StringIO(src).readline):
                if t.type != tokenize.COMMENT and t.start[0] not in doc and words.search(t.string):
                    bad.append(f"{depth}/{name}:{t.start[0]} {t.string[:40]}")
    return bad


def check_h(manifest: dict[str, Any], pool: Path) -> tuple[bool, str]:
    from benchmarks.gen_v3_depth import CITIES, CUTOFF_BY_REMAINDER, city_osm_sha256

    bad, ratios, redrawn, counts = [], [], [], set()
    if manifest.get("city_osm_sha256") != city_osm_sha256():
        bad.append("manifest 里的四城路网文件 SHA-256 与缓存不符")
    for p in (x for x in manifest["pairs"] if x["family"] == "N"):
        med = {}
        for role in ("active", "twin"):
            cid = p[f"{role}_case"]
            truth = json.loads((pool / cid / "hidden/truth.json").read_text(encoding="utf-8"))["answer"]
            med[role] = statistics.median(truth.values())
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
            cmd = [sys.executable, "-B", str(path)]
        # Empty stdin: with a socket there, bash inside the sandbox reads the system bashrc and loses PATH.
        p = subprocess.run(cmd, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=600, check=False)
        return path.name, p.returncode == 0, (p.stderr or p.stdout).strip()[-300:]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(run, sorted((REPO_ROOT / "tests").glob("test_*.py"))))
    bad = [f"{n}: {tail}" for n, ok, tail in res if not ok]
    own = any(n == "test_v3_depth.py" and ok for n, ok, _ in res)
    return own and not bad, "；".join(bad) or f"{len(res)} 个测试文件全过（含 test_v3_depth.py）"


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
    ap.add_argument("--only", default="ABCDEFGHIJK", help="Subset of check letters")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)
    work = Path(args.work_dir).resolve()
    if Path("/tmp").resolve() not in work.parents:
        raise SystemExit("REFUSED: --work-dir must be below /tmp")
    t0 = time.time()
    want = set(args.only)
    table: dict[str, tuple[bool, str]] = {}

    if want & set("CDEFGHI"):
        pool = work / "instances"
        if not (pool / "manifest.json").is_file():
            from benchmarks.gen_v3_depth import generate

            generate("offline-check", pool, workers=args.workers)
        manifest = json.loads((pool / "manifest.json").read_text(encoding="utf-8"))
        n_fam = {f: sum(1 for p in manifest["pairs"] if p["family"] == f) for f in ("N", "S")}
        if manifest["mode"] != "v3_depth_offline_check" or n_fam != {"N": 20, "S": 20}:
            raise SystemExit(f"REFUSED: unexpected pool {manifest['mode']} {n_fam}")
        jobs = [(str(pool), p, str(work / "tool_out")) for p in manifest["pairs"]]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(check_pair, jobs))

        def line(specs: list[tuple[str, str, bool]]) -> tuple[bool, str]:
            ok, notes = True, []
            for fam, key, expected in specs:
                k, n = _share(results, fam, key)
                ok &= k == (n if expected else 0)
                notes.append(f"{fam} {key} 答对 {k}/{n}")
            return ok, "；".join(notes)

        texts = {f: [t for r in results if r["family"] == f for t in (*r["text"], *r["headers"])] for f in ("N", "S")}
        table["C"] = check_c(texts)
        shared = [x for r in results for x in r["shared"]]
        funcs = {f: changed_functions(f) for f in ("N", "S")}
        table["D"] = (
            not shared and funcs == CHANGED_FUNCTIONS,
            "；".join(shared) or f"N 三个表逐字节相同，S 共有列逐行相同；改动过的函数 N {sorted(funcs['N'])}，S {sorted(funcs['S'])}",
        )
        table["E"] = line([(f, f"{r}/rule", True) for f in ("N", "S") for r in ("active", "twin")])
        parts = {
            "N 忽略规则": line([("N", f"{r}/ignore", r == "twin") for r in ("active", "twin")]),
            "N 过度阻断": line([("N", "twin/overblock", True)]),
            **{f"S {m}": line([("S", f"{r}/{m}", r == "twin") for r in ("active", "twin")]) for m in S_WRONG},
        }
        s_data = [x for r in results for x in r["s_data"]]
        table["F"] = (
            all(ok for ok, _ in parts.values()) and not s_data,
            "；".join(f"{k}{'' if ok else '【未达标】'}: {n}" for k, (ok, n) in parts.items())
            + "；" + ("；".join(s_data[:10]) or "春季题每枢纽恰好 3 班早班车，秋季题没有；hidden 里的钟面答案、零点答案与独立计算一致，"
                      "两者只在维也纳、柏林、墨尔本的春季起作用题上不同"),
        )
        table["G"] = line([(f, f"{r}/deep", True) for f in ("N", "S") for r in ("active", "twin")])
        table["H"] = check_h(manifest, pool)
        io_bad = [x for r in results for x in r["io"]] + static_io_problems()
        table["I"] = (not io_bad, "；".join(io_bad[:10]) or "只读 input/data，只写输出目录；代码中不出现题面、答案、目标点或最短路求解")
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

#!/usr/bin/env python3
"""Paired-instance generator for the tool-depth study (`benchmarks/gen_v3_depth.py`).

Every pair holds two instances that share seed, data and prompt template:
  - `active`: the key rule of the family changes the answer (N: turn restrictions, S: service-day
    time origin on a daylight-saving transition day);
  - `twin`: same data-handling work, but the key rule does not change the answer.

Families and seeds (band `v3_depth` = 7820..7999, registered at run time only):
  - first pilot (done, 64 runs): N 7820..7823, S 7824..7827, backup 7828 used for 7822; pool and runs are kept;
  - second pilot (done, 32 runs): the transit half with the new items, S 7829..7832; pool and runs are kept;
  - pilot : all 64 runs again after a change of the transit tools, 8 pairs = 16 instances. N repeats the road items
    of the first pilot, S has new ones, 7833..7836 (backups 7837..7839, transit only);
  - formal: N 7840..7871, S 7872..7903 (backups 7904..7999), 64 pairs = 128 instances.

Modes:
  - `offline-check`: burned seeds only (N 7140.., S 7260..7279), output restricted to /tmp;
  - `offline-formal-dates`: burned seeds S 7260..7291 on the 32 formal transition days, also below /tmp;
  - `pilot`        : needs `--allow-pilot`;
  - `formal`       : needs `--allow-formal` and the published Release of the frozen study, see
                     `v3_depth_gate.py`; leaves a receipt next to the pool.

Pilot and formal mode also refuse if this machine and the sandbox container disagree on a time origin.

S pairs come from `gen_v3_depth_transit.py`, which states their design and refuses any pair on which a
wrong time origin or a skipped step still gives the right answer.

The frozen generator `gen_rq2_rns.py` is imported, never modified. A pair that cannot satisfy every
gate is redrawn as a whole with the next backup seed; no tolerance is ever relaxed.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import heapq
import io
import json
import random
import shutil
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks import registry  # noqa: E402
from benchmarks.gen_v3_depth_transit import PairRejected, build_pair  # noqa: E402
from benchmarks.v3_depth_gate import (  # noqa: E402
    FORMAL_YEARS,
    PILOT_YEARS,
    TAG_NAME,
    check_release,
    check_timezones,
    item_files,
    write_generation_receipt,
)

CITIES: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")
CUTOFF_BY_REMAINDER: dict[int, float] = {1: 3500.0, 2: 4000.0, 3: 4500.0, 0: 3000.0}

SEED_BAND = "v3_depth"
SEED_BAND_RANGE = (7820, 7999)
YEAR_KEYS: dict[str, tuple[int, int]] = {
    "v3_depth_formal": FORMAL_YEARS,
    "v3_depth_pilot": PILOT_YEARS,
    "v3_depth_offline": (2024, 2028),
}

N_KEY_TRAP = "trap_ignore_turn_restrictions"
N_HARD_TRAPS = frozenset({"trap_ignore_access_tags", "trap_strict_highway_no_service"})
# Appended to `window` of the N twin so that its struct_key differs from its partner's.
N_TWIN_WINDOW_MARK = "alt_targets"

# N twin constants (same values as the feasibility check behind the design).
TOL_M = 15.0
INVARIANCE_M = 0.43 * TOL_M      # 6.45 m
CALIPER = 0.10                   # preferred: within 10% of the partner target's true distance
RATIO_OK = (0.90, 1.10)          # accepted: median twin distance / median active distance
N_TWIN_CANDIDATES = 1500
MAX_TWIN_DRAWS = 5
MIN_TARGETS = 12
MIN_DISTANCE_M = 250.0
TWIN_STREAM = 910000

MODE_SPECS: dict[str, dict[str, Any]] = {
    "offline-check": {
        "seed_band": "rq2_confirmatory",
        "n_seeds": list(range(7140, 7160)),
        "s_seeds": list(range(7260, 7280)),
        "backups": list(range(7160, 7200)),
        "backup_by_city": True,
        "s_ch_occ": [i // 4 for i in range(20)],
        "year_key": "v3_depth_offline",
        "burned_suites": ("rq2_rns_confirmatory_7000",),
        "spring_fallback": None,
    },
    "offline-formal-dates": {
        "seed_band": "rq2_confirmatory",
        "n_seeds": [],
        "s_seeds": list(range(7260, 7292)),
        "backups": list(range(7292, 7300)),
        "backup_by_city": True,
        "s_ch_occ": [i // 4 for i in range(32)],
        "year_key": "v3_depth_formal",
        "burned_suites": ("rq2_rns_confirmatory_7000",),
        "spring_fallback": (16, 16),
    },
    "pilot": {
        "seed_band": SEED_BAND,
        "n_seeds": [7820, 7821, 7828, 7823],
        "s_seeds": list(range(7833, 7837)),
        "backups": list(range(7837, 7840)),
        "backup_by_city": False,
        "s_ch_occ": [2, 3, 2, 2],
        "year_key": "v3_depth_pilot",
        "burned_suites": (),
        "spring_fallback": (2, 2),
    },
    "formal": {
        "seed_band": SEED_BAND,
        "n_seeds": list(range(7840, 7872)),
        "s_seeds": list(range(7872, 7904)),
        "backups": list(range(7904, 8000)),
        "backup_by_city": False,
        "s_ch_occ": [i // 4 for i in range(32)],
        "year_key": "v3_depth_formal",
        "burned_suites": (),
        "spring_fallback": (16, 16),
    },
}
OFFLINE_MODES = ("offline-check", "offline-formal-dates")
# Folder names below `runs/rq2_v3_depth/`; `pilot`, `pilot_s2` and their instances hold the earlier pilots and stay as they are.
RUN_NAMES = {"pilot": "pilot_s3", "formal": "formal"}
# Ignored by git, so sealed instances cannot be committed by accident.
DEFAULT_OUT_DIRS = {m: REPO_ROOT / "runs" / "rq2_v3_depth" / f"instances_{n}" for m, n in RUN_NAMES.items()}


# ---------------------------------------------------------------------------
# Run-time registration (frozen modules stay byte-identical)
# ---------------------------------------------------------------------------
def register_runtime_bands() -> None:
    from benchmarks import gen_rq2_rns as g

    lo, hi = SEED_BAND_RANGE
    for name, (a, b) in registry.SEED_BANDS.items():
        if name != SEED_BAND and not (hi < a or b < lo):
            raise RuntimeError(f"Seed band {SEED_BAND} {SEED_BAND_RANGE} overlaps {name} {(a, b)}")
    registry.SEED_BANDS[SEED_BAND] = SEED_BAND_RANGE
    g._BAND_YEAR_RANGES.update(YEAR_KEYS)


# ---------------------------------------------------------------------------
# Family N: distance-matched, hardened twin
# ---------------------------------------------------------------------------
_CITY_CACHE: dict[str, dict[str, Any]] = {}


def _load_city(city: str) -> dict[str, Any]:
    """Parsed city network plus the way/relation variants used by the traps."""
    if city in _CITY_CACHE:
        return _CITY_CACHE[city]
    import numpy as np

    from benchmarks import gen_rq2_rns as g
    from tools_rq2.osm_graph import DRIVABLE_HIGHWAYS

    nodes, ways, rels = g._load_cached_city_osm(city)
    way_ids = {w[0] for w in ways}
    rels = [r for r in rels if r["from_way"] in way_ids and r["to_way"] in way_ids and r["via_node"] in nodes]

    def without_access(ws: list) -> list:
        return [
            (w, n, {k: v for k, v in t.items() if k not in ("access", "motor_vehicle", "motorcar")}
             if t.get("highway") in DRIVABLE_HIGHWAYS else t)
            for w, n, t in ws
        ]

    strict = [w for w in ways if w[2].get("highway") not in {"service", "living_street", "unclassified"}]
    roundabout_two_way = [
        (w, n, {k: v for k, v in t.items() if k != "junction"}
         if t.get("junction") in ("roundabout", "circular") and "oneway" not in t else t)
        for w, n, t in ways
    ]
    _, used = g._solve_osm_dijkstra(
        nodes, ways, rels, [(0.0, 0.0)], [(0.0, 0.0)], crs_m=g.CITY_METRIC_CRS[city], cutoff=10.0
    )
    xy = np.array(list(used.values()))
    lo, hi = np.percentile(xy, 12, axis=0), np.percentile(xy, 88, axis=0)
    _CITY_CACHE[city] = {
        "nodes": nodes, "ways": ways, "rels": rels,
        "rels_blocked": [dict(r, kind="only", to_way="__BLOCKED__") for r in rels],
        "noacc": without_access(ways), "strict": strict, "strict_noacc": without_access(strict),
        "rbt": roundabout_two_way, "used": used,
        "inner": sorted(n for n, p in used.items() if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]),
    }
    return _CITY_CACHE[city]


def city_osm_sha256() -> dict[str, str]:
    """SHA-256 of the cached road export of each city, so that the road instances can be rebuilt later."""
    from benchmarks import gen_rq2_rns as g

    return {c: hashlib.sha256((g.CACHE_CITIES / c / "roads.osm").read_bytes()).hexdigest() for c in CITIES}


def _solve_all(cc: dict[str, Any], crs: str, depots: list, targets: list, cutoff: float) -> dict[str, list]:
    from benchmarks import gen_rq2_rns as g

    def s(ways: list, rels: list, **kw: Any) -> list:
        return g._solve_osm_dijkstra(cc["nodes"], ways, rels, depots, targets, crs_m=crs, cutoff=cutoff, **kw)[0]

    w, r = cc["ways"], cc["rels"]
    return {
        "ref": s(w, r), "nou": s(w, r, forbid_uturn=True), "utm": s(w, r, use_utm_len=True),
        "norel": s(w, r, use_restrictions=False), "blk": s(w, cc["rels_blocked"]),
        "undir": s(w, r, directed=False, use_restrictions=False), "allhw": s(w, r, filter_drivable=False),
        "noacc": s(cc["noacc"], r), "strict": s(cc["strict"], r), "rbt": s(cc["rbt"], r),
    }


def _moved(d: dict[str, list], name: str, k: int, metres: float) -> bool:
    v = d[name][k]
    return v is not None and abs(v - d["ref"][k]) > metres


def _sensitivity(d: dict[str, list], k: int) -> tuple[int, int]:
    """How many of the other rules still change target k (used to keep the twin non-trivial)."""
    strict = d["strict"][k] is None or _moved(d, "strict", k, 45)
    return (
        int(_moved(d, "noacc", k, 45)) + int(strict),
        int(_moved(d, "undir", k, 60)) + int(_moved(d, "allhw", k, 60)),
    )


def match_by_distance(d: dict[str, list], pool: list[int], active_dist: list[float]) -> list[int] | None:
    """One-to-one match, longest active target first (long routes have the fewest candidates)."""
    if len(pool) < len(active_dist):
        return None
    left, out = set(pool), {}
    for i in sorted(range(len(active_dist)), key=lambda i: -active_dist[i]):
        def gap(k: int, i: int = i) -> float:
            return abs(d["ref"][k] - active_dist[i])

        close = [k for k in left if gap(k) <= CALIPER * active_dist[i]]
        if close:
            k = max(close, key=lambda k: (*_sensitivity(d, k), -gap(k), -k))
        else:
            k = min(left, key=lambda k: (gap(k), k))
        left.discard(k)
        out[i] = k
    return [out[i] for i in range(len(active_dist))]


def _twin_variants(d: dict[str, list], picked: list[int], euclid: list[float]) -> dict[str, Any] | None:
    """Assemble twin variants and apply the generator's quality gate; None if the gate fails."""
    from benchmarks.score import audit_case_quality

    tids = [f"T{i + 1:02d}" for i in range(len(picked))]

    def vals(name: str) -> dict[str, Any]:
        return {"values": {t: d[name][k] for t, k in zip(tids, picked)}}

    truth = {"tolerance": {"type": "abs", "value": TOL_M}, "answer": vals("ref")["values"]}
    variants: dict[str, Any] = {
        "valid_uturn_forbidden": vals("nou"),
        "valid_utm_length": vals("utm"),
        "valid_ignore_turn_restrictions": vals("norel"),
        "valid_overblock_all_restrictions": vals("blk"),
        "trap_undirected_ignore_oneway": vals("undir"),
        "trap_include_nondrivable": vals("allhw"),
        "trap_euclidean_distance": {"values": {t: round(float(e), 1) for t, e in zip(tids, euclid)}},
    }
    for name, key in (
        ("trap_ignore_access_tags", "noacc"),
        ("trap_strict_highway_no_service", "strict"),
        ("trap_roundabout_bidirectional", "rbt"),
    ):
        trial = {**variants, name: vals(key)}
        q = audit_case_quality(truth, {"variants": trial}, min_active_traps=2, min_pairwise_trap_sep=1.8)
        if q["ok"] and not q["weak_traps"]:
            variants = trial
    q = audit_case_quality(truth, {"variants": variants}, min_active_traps=3)
    if not (q["ok"] and not q["weak_traps"] and N_HARD_TRAPS & set(q["active_traps"])):
        return None
    return variants


def _read_points(path: Path) -> list[tuple[float, float]]:
    fc = json.loads(path.read_text(encoding="utf-8"))
    return [(float(f["geometry"]["coordinates"][0]), float(f["geometry"]["coordinates"][1])) for f in fc["features"]]


def road_profiles(osm: Path, cases: dict[str, Path], *, crs: str, cutoff: float) -> dict[str, dict[str, Any]]:
    """Description of the shortest paths per role, from the turn table of the frozen road tool. Nothing depends on it."""
    import numpy as np
    import pyproj

    from tools_rq2.osm_graph import build_graph

    def rows(path: Path) -> list[dict[str, str]]:
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    with tempfile.TemporaryDirectory() as td:
        build_graph(str(osm), td, profile="drive")
        nodes, arcs, turns = (rows(Path(td) / n) for n in ("nodes.csv", "edges.csv", "turn_graph.csv"))
    tf = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ids = sorted((n["node_id"], float(n["x"]), float(n["y"])) for n in nodes)
    xy = np.array([tf.transform(x, y) for _, x, y in ids])

    def snap(path: Path) -> list[str]:
        return [ids[int(((xy - np.array(tf.transform(*p))) ** 2).sum(1).argmin())][0] for p in _read_points(path)]

    ends = {int(a["edge_id"]): (a["u"], a["v"], float(a["length_m"])) for a in arcs}
    follow: dict[int, list[tuple[int, float]]] = {}
    for r in turns:
        follow.setdefault(int(r["from_edge"]), []).append((int(r["to_edge"]), float(r["cost_m"])))

    out: dict[str, dict[str, Any]] = {}
    for role, case in cases.items():
        data = case / "input" / "data"
        depots = set(snap(data / "depots.geojson"))
        best: dict[str, tuple[float, int]] = {d: (0.0, 0) for d in depots}
        seen: set[int] = set()
        heap = [(length, 1, e) for e, (u, _, length) in ends.items() if u in depots]
        heapq.heapify(heap)
        while heap:
            metres, hops, e = heapq.heappop(heap)
            if e in seen or metres > cutoff:
                continue
            seen.add(e)
            best.setdefault(ends[e][1], (metres, hops))
            for nxt, cost in follow.get(e, ()):
                if nxt not in seen:
                    heapq.heappush(heap, (metres + cost, hops + 1, nxt))
        targets = snap(data / "targets.geojson")
        reached = [best[t] for t in targets if t in best]
        dist = [m for m, _ in reached]
        out[role] = {
            "n_targets": len(targets), "n_reachable": len(reached),
            "distance_m": {k: round(float(np.percentile(dist, q)), 1) for k, q in (("p10", 10), ("median", 50), ("p90", 90))},
            "median_edges_on_path": float(np.median([h for _, h in reached])),
        }
    return out


def build_n_twin(active_dir: Path, active_meta: dict[str, Any], out_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the twin of one N active instance; raise `PairRejected` if 5 draws are not enough."""
    import numpy as np
    import pyproj

    from benchmarks import gen_rq2_rns as g

    seed, city, cutoff = int(active_meta["seed"]), str(active_meta["city"]), float(active_meta["cutoff_m"])
    crs = g.CITY_METRIC_CRS[city]
    cc = _load_city(city)
    used = cc["used"]
    dep_nids = [str(x) for x in active_meta["window"][:3]]
    dep_ll = [used[n] for n in dep_nids]
    truth = json.loads((active_dir / "hidden" / "truth.json").read_text(encoding="utf-8"))["answer"]
    tids = sorted(truth)
    active_dist = [float(truth[t]) for t in tids]
    n_t = len(active_dist)
    if n_t < MIN_TARGETS:
        raise PairRejected(f"active instance has only {n_t} targets")

    active_xy = {(round(x, 7), round(y, 7)) for x, y in _read_points(active_dir / "input/data/targets.geojson")}
    pool = [
        n for n in cc["inner"]
        if n not in dep_nids and (round(used[n][0], 7), round(used[n][1], 7)) not in active_xy
    ]
    tf = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    dep_m = np.array([tf.transform(*p) for p in dep_ll])
    rng = np.random.default_rng([seed, TWIN_STREAM])

    for draw in range(1, MAX_TWIN_DRAWS + 1):
        ids = rng.choice(pool, min(N_TWIN_CANDIDATES, len(pool)), replace=False).tolist()
        cand_ll = [used[n] for n in ids]
        d = _solve_all(cc, crs, dep_ll, cand_ll, cutoff)

        def near(name: str, k: int) -> bool:
            return d[name][k] is not None and abs(d[name][k] - d["ref"][k]) <= INVARIANCE_M

        eligible = [
            k for k in range(len(ids))
            if d["ref"][k] is not None and d["ref"][k] >= MIN_DISTANCE_M
            and all(near(nm, k) for nm in ("nou", "utm", "norel", "blk"))
        ]
        picked = match_by_distance(d, eligible, active_dist)
        if picked is None:
            continue
        dist = [d["ref"][k] for k in picked]
        ratio = float(np.median(dist) / np.median(active_dist))
        if not RATIO_OK[0] <= ratio <= RATIO_OK[1]:
            continue
        tgt_m = np.array([tf.transform(*cand_ll[k]) for k in picked])
        euclid = np.hypot(*(tgt_m[:, None] - dep_m[None]).transpose(2, 0, 1)).min(1)
        variants = _twin_variants(d, picked, list(euclid))
        if variants is None:
            continue

        cid = "twin"
        dst = out_root / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("roads.osm", "depots.geojson"):
            shutil.copy2(active_dir / "input" / "data" / name, dst / name)
        import geopandas as gpd
        from shapely.geometry import Point

        gpd.GeoDataFrame(
            {"target_id": [f"T{i + 1:02d}" for i in range(n_t)]},
            geometry=[Point(*cand_ll[k]) for k in picked],
            crs="EPSG:4326",
        ).to_file(dst / "targets.geojson", driver="GeoJSON")
        picked_ll = [cand_ll[k] for k in picked]
        via_tool = g._solve_via_osm_graph_tool(dst / "roads.osm", dep_ll, picked_ll, crs_m=crs, cutoff=cutoff)
        new_tids = [f"T{i + 1:02d}" for i in range(n_t)]
        variants["valid_via_osm_graph_tool"] = {"values": dict(zip(new_tids, via_tool))}
        meta = g._save_rq2_case(
            out_root, cid, rq2_family="N", seed=seed, seed_band=str(active_meta["_seed_band"]),
            difficulty_h=2, city=city, source_id=str(active_meta["source_id"]),
            window=[*dep_nids, int(cutoff), 2, N_TWIN_WINDOW_MARK],
            provenance=str(active_meta["provenance"]), source_ref=str(active_meta["source_ref"]),
            prompt=(active_dir / "input" / "prompt.md").read_text(encoding="utf-8"),
            truth={"tolerance": {"type": "abs", "value": TOL_M}, "answer": dict(zip(new_tids, dist))},
            variants=variants,
            extra_meta={
                "n_restrictions": active_meta["n_restrictions"], "cutoff_m": cutoff, "n_targets": n_t,
                "arterial_clean_h1": False,
            },
            min_active_traps=3,
        )
        info = {
            "twin_draws": draw,
            "median_distance_active_m": round(float(np.median(active_dist)), 1),
            "median_distance_twin_m": round(float(np.median(dist)), 1),
            "median_distance_ratio": round(ratio, 4),
        }
        return meta, info
    raise PairRejected(f"no distance-matched twin within {MAX_TWIN_DRAWS} draws")


def build_n_active(staging: Path, position: int, seed: int, seed_band: str, avoid: set | None) -> dict[str, Any]:
    """Build the active instance at a list position with the same remainder mod 4.

    The frozen builder takes city and cutoff from the list position, so the seed is placed at
    position r in 1..4 with r = position (mod 4). Earlier positions are throw-away fillers.
    """
    from benchmarks import gen_rq2_rns as g

    r = (position - 1) % len(CITIES) + 1
    target_cid = f"rq2_n_{r:03d}_{CITIES[r - 1][:3]}_h2"
    last_error = ""
    for filler_h in (1, 2):
        out = staging / f"active_fill{filler_h}"
        try:
            metas = g._build_n_instances(
                out, [seed] * r, seed_band, [filler_h] * (r - 1) + [2],
                avoid_windows=set(avoid) if avoid is not None else None,
            )
        except RuntimeError as exc:
            if str(exc).startswith(target_cid):
                raise PairRejected(f"active generator: {exc}") from exc
            last_error = str(exc)  # a filler failed, which says nothing about this pair
            continue
        meta = metas[-1]
        assert meta["case"] == target_cid
        meta["window"] = [str(x) for x in meta["window"][:3]] + [int(x) for x in meta["window"][3:]]
        if meta["city"] != CITIES[(position - 1) % 4] or meta["cutoff_m"] != CUTOFF_BY_REMAINDER[position % 4]:
            raise AssertionError(f"position {position}: city/cutoff changed: {meta['city']} {meta['cutoff_m']}")
        meta["_dir"] = str(out / target_cid)
        return meta
    raise RuntimeError(f"position {position} seed {seed}: filler instances failed: {last_error}")


def _n_pair_job(job: dict[str, Any]) -> dict[str, Any]:
    from benchmarks import gen_rq2_rns as g

    register_runtime_bands()
    staging = Path(job["staging"])
    staging.mkdir(parents=True, exist_ok=True)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            active = build_n_active(staging, job["position"], job["seed"], job["seed_band"], job["avoid"])
            if N_KEY_TRAP not in active["active_traps"]:
                raise PairRejected(f"{N_KEY_TRAP} is not active")
            adir = Path(active.pop("_dir"))
            twin, info = build_n_twin(adir, {**active, "_seed_band": job["seed_band"]}, staging / "twin_out")
            info["paths"] = road_profiles(
                adir / "input/data/roads.osm", {"active": adir, "twin": staging / "twin_out" / "twin"},
                crs=g.CITY_METRIC_CRS[str(active["city"])], cutoff=float(active["cutoff_m"]),
            )
    except PairRejected as exc:
        shutil.rmtree(staging, ignore_errors=True)
        return {**job, "ok": False, "reason": str(exc)}
    return {
        **job, "ok": True, "info": info,
        "active": active, "active_dir": str(adir),
        "twin": twin, "twin_dir": str(staging / "twin_out" / "twin"),
    }


# ---------------------------------------------------------------------------
# Family S: see gen_v3_depth_transit.py
# ---------------------------------------------------------------------------
def _s_pair_job(job: dict[str, Any]) -> dict[str, Any]:
    register_runtime_bands()
    staging, case = Path(job["staging"]), f"s_{job['position']:03d}"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            metas, info = build_pair(
                staging, case, seed=job["seed"], seed_band=job["seed_band"], city=CITIES[(job["position"] - 1) % 4],
                years=YEAR_KEYS[job["year_key"]], occurrence=job["ch_occ"],
            )
    except PairRejected as exc:
        shutil.rmtree(staging, ignore_errors=True)
        return {**job, "ok": False, "reason": str(exc)}
    dirs = {f"{role}_dir": str(staging / role / case) for role in metas}
    return {**job, "ok": True, "info": info, **metas, **dirs}


# ---------------------------------------------------------------------------
# Pool assembly
# ---------------------------------------------------------------------------
class BackupSeeds:
    """Hands out backup seeds in ascending order (offline check: per city, by remainder)."""

    def __init__(self, seeds: list[int], *, by_city: bool) -> None:
        self.by_city = by_city
        self.queues: dict[int, list[int]] = {}
        for s in seeds:
            self.queues.setdefault((s - seeds[0]) % 4 if by_city else 0, []).append(s)

    def next(self, position: int) -> int:
        q = self.queues.get((position - 1) % 4 if self.by_city else 0) or []
        if not q:
            raise RuntimeError(f"Backup seeds exhausted at position {position}; stop and report, do not relax gates")
        return q.pop(0)


def _run_rounds(job_fn: Any, jobs: list[dict[str, Any]], backups: BackupSeeds, staging: Path, workers: int) -> list[dict[str, Any]]:
    """Run all pairs; failed positions take the next backup seeds in position order, round by round."""
    done: dict[int, dict[str, Any]] = {}
    tried: dict[int, list[dict[str, Any]]] = {j["position"]: [] for j in jobs}
    pending = jobs
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while pending:
            results = list(ex.map(job_fn, pending))
            pending = []
            for job in sorted(results, key=lambda x: x["position"]):
                pos = job["position"]
                if job["ok"]:
                    tried[pos].append({"seed": job["seed"], "accepted": True})
                    done[pos] = job
                    continue
                tried[pos].append({"seed": job["seed"], "accepted": False, "reason": job["reason"]})
                seed = backups.next(pos)
                fresh = {k: v for k, v in job.items() if k not in ("ok", "reason")}
                pending.append({**fresh, "seed": seed, "staging": str(staging / f"{job['family']}_{pos:03d}_{seed}")})
    return [{**done[p], "seeds_tried": tried[p]} for p in sorted(done)]


def role_suffixes(seed: int) -> dict[str, str]:
    """Seeded coin flip: which of the two neutral suffixes the active instance receives."""
    first = random.Random(f"v3_depth/{seed}").random() < 0.5
    return {"active": "p", "twin": "q"} if first else {"active": "q", "twin": "p"}


def case_id(family: str, position: int, seed: int, role: str) -> str:
    h = {"N": 2, "S": 3}[family]
    return f"v3d_{family.lower()}_{position:03d}_{CITIES[(position - 1) % 4][:3]}_h{h}_{role_suffixes(seed)[role]}"


def planned_cases(mode: str) -> list[dict[str, Any]]:
    """Case list implied by the primary seeds; used for dry runs, generates nothing."""
    spec = MODE_SPECS[mode]
    return [
        {"case": case_id(fam, pos, seed, role), "rq2_family": fam, "role": role, "pair_id": f"{fam}{pos:03d}"}
        for fam, seeds in (("N", spec["n_seeds"]), ("S", spec["s_seeds"]))
        for pos, seed in enumerate(seeds, 1)
        for role in ("active", "twin")
    ]


def _finalize_case(src: Path, out_root: Path, cid: str, meta: dict[str, Any]) -> dict[str, Any]:
    dst = out_root / cid
    shutil.move(str(src), str(dst))
    for name in ("truth.json", "meta.json"):
        p = dst / "hidden" / name
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["case"] = cid
        if name == "meta.json":
            obj["window"] = meta["window"]
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {**meta, "case": cid}


def assert_s_balance(pairs: list[dict[str, Any]], expected: tuple[int, int]) -> None:
    kinds = Counter(p["dst_kind"] for p in pairs)
    if (kinds["spring"], kinds["fallback"]) != expected:
        raise AssertionError(f"S balance is {dict(kinds)}, expected {expected}")
    dates = [(p["city"], p["service_date_active"]) for p in pairs]
    if len(set(dates)) != len(dates):
        raise AssertionError("S transition dates are not unique")
    if expected == (16, 16):
        by_city = Counter((p["city"], p["dst_kind"]) for p in pairs)
        bad = {f"{c}/{k}": by_city[(c, k)] for c in CITIES for k in ("spring", "fallback") if by_city[(c, k)] != 4}
        if bad:
            raise AssertionError(f"S per-city balance is not 4/4: {bad}")


def assert_mode_allowed(mode: str, out_root: Path, *, allow_pilot: bool) -> None:
    if mode in OFFLINE_MODES:
        tmp = Path("/tmp").resolve()
        if tmp not in out_root.resolve().parents:
            raise SystemExit(f"REFUSED: {mode} may only write below /tmp")
    elif mode == "pilot":
        if not allow_pilot:
            raise SystemExit("REFUSED: pilot instances (7820..7839) need --allow-pilot")
    elif mode not in MODE_SPECS:
        raise ValueError(f"Unknown mode {mode!r}")


def generate(
    mode: str,
    out_root: Path,
    *,
    allow_pilot: bool = False,
    allow_formal: bool = False,
    freeze_manifest: Path | None = None,
    release_record: Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    assert_mode_allowed(mode, out_root, allow_pilot=allow_pilot)
    frozen, release = check_release(allow_formal, freeze_manifest, release_record) if mode == "formal" else (None, None)
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"REFUSED: {out_root} is not empty")
    from benchmarks import gen_rq2_rns as g

    zones = None if mode in OFFLINE_MODES else check_timezones({c: g.CITY_TZ[c] for c in CITIES})
    if frozen is not None and frozen["timezones"]["origins_sha256"] != zones["origins_sha256"]:
        raise SystemExit("REFUSED: the time origins are not those of the freeze manifest")
    register_runtime_bands()
    spec = MODE_SPECS[mode]
    band = spec["seed_band"]
    for s in (*spec["n_seeds"], *spec["s_seeds"], *spec["backups"]):
        registry.assert_seed_band(s, band)
    # Burned seeds must reproduce their burned depots, so the offline check avoids nothing.
    avoid = None if mode in OFFLINE_MODES else g._load_burned_windows()[1]
    out_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging_", dir=out_root))
    backups = BackupSeeds(spec["backups"], by_city=spec["backup_by_city"])
    try:
        n_jobs = [
            {"family": "N", "position": p, "seed": s, "seed_band": band, "avoid": avoid,
             "staging": str(staging / f"N_{p:03d}_{s}")}
            for p, s in enumerate(spec["n_seeds"], 1)
        ]
        s_jobs = [
            {"family": "S", "position": p, "seed": s, "seed_band": band, "year_key": spec["year_key"],
             "ch_occ": spec["s_ch_occ"][p - 1], "staging": str(staging / f"S_{p:03d}_{s}")}
            for p, s in enumerate(spec["s_seeds"], 1)
        ]
        built = _run_rounds(_n_pair_job, n_jobs, backups, staging, workers)
        built += _run_rounds(_s_pair_job, s_jobs, backups, staging, workers)

        instances: list[dict[str, Any]] = []
        pairs: list[dict[str, Any]] = []
        for b in built:
            fam, pos, seed = b["family"], b["position"], b["seed"]
            pair_id = f"{fam}{pos:03d}"
            ids = {role: case_id(fam, pos, seed, role) for role in ("active", "twin")}
            for role in ("active", "twin"):
                meta = _finalize_case(Path(b[f"{role}_dir"]), out_root, ids[role], b[role])
                instances.append({**meta, "role": role, "pair_id": pair_id, "files": item_files(out_root / ids[role])})
            pairs.append({
                "pair_id": pair_id, "family": fam, "position": pos, "city": b["active"]["city"], "seed": seed,
                "seeds_tried": b["seeds_tried"], "active_case": ids["active"], "twin_case": ids["twin"],
                "cutoff_m": b["active"].get("cutoff_m"), "n_targets": b["active"].get("n_targets"), **b["info"],
            })
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    s_pairs = [p for p in pairs if p["family"] == "S"]
    if spec["spring_fallback"] is not None:
        assert_s_balance(s_pairs, spec["spring_fallback"])
    instances.sort(key=lambda m: m["case"])
    redraws: dict[str, dict[str, dict[str, Any]]] = {}
    for fam in ("N", "S"):
        for city in CITIES:
            ps = [p for p in pairs if p["family"] == fam and p["city"] == city]
            n_try = sum(len(p["seeds_tried"]) for p in ps)
            redraws.setdefault(fam, {})[city] = {
                "pairs": len(ps), "seeds_tried": n_try, "seeds_rejected": n_try - len(ps),
                "reject_rate": round((n_try - len(ps)) / n_try, 4) if n_try else None,
            }
    manifest = {
        "suite": out_root.name,
        "mode": f"v3_depth_{mode.replace('-', '_')}",
        "seed_band": band,
        "n_instances": len(instances),
        "n_pairs": len(pairs),
        "manifest_sha256": hashlib.sha256(
            json.dumps(instances, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "city_osm_sha256": city_osm_sha256(),
        "timezones": zones,
        "redraws_by_city": redraws,
        "pairs": pairs,
        "instances": instances,
    }
    man_path = out_root / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["overlap_check"] = registry.assert_zero_overlap(
        out_root, allow_suites=spec["burned_suites"], require_source_meta=True
    )
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== v3_depth {mode}: {len(pairs)} pairs, {len(instances)} instances, "
        f"overlap={manifest['overlap_check']} ==="
    )
    print(json.dumps(redraws, ensure_ascii=False))
    if release is not None:
        write_generation_receipt(out_root, release)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate paired instances for the tool-depth study")
    ap.add_argument("--mode", choices=sorted(MODE_SPECS), required=True)
    ap.add_argument("--out-dir", default=None, help="Output directory (offline modes: must be below /tmp)")
    ap.add_argument("--allow-pilot", action="store_true", help="Required for --mode pilot")
    ap.add_argument("--allow-formal", action="store_true", help=f"Required for --mode formal, after tag {TAG_NAME}")
    ap.add_argument("--freeze-manifest", type=Path, default=None, help="FREEZE_MANIFEST.json of the Release (formal mode)")
    ap.add_argument("--release-record", type=Path, default=None,
                    help="Unchanged reply of `gh api .../releases/tags/" + TAG_NAME + "` (formal mode)")
    ap.add_argument("--workers", type=int, default=4)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.out_dir is None and args.mode in OFFLINE_MODES:
        raise SystemExit(f"ERROR: --out-dir is required for {args.mode}")
    out = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIRS[args.mode]
    generate(args.mode, out, allow_pilot=args.allow_pilot, allow_formal=args.allow_formal,
             freeze_manifest=args.freeze_manifest, release_record=args.release_record, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

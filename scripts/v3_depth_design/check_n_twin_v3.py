"""Feasibility check of the distance-matched N twin (draft v0.3).

Adds one rule to check_n_twin_v2.py: twin targets are matched one-to-one to the active targets by
true driving distance, so that the twin is not easier just because its targets are closer.

For every burned h2 depot set (no pilot or formal seed is used):
  1. pick the active targets with the generator's own ordering and quality gates;
  2. draw 1,500 twin candidates (the generator uses 180); keep those unaffected by ignoring OR
     over-applying the turn restrictions (both within 0.43 * 15 m = 6.45 m of the truth);
  3. match each active target one-to-one to a candidate of similar distance (within CALIPER), preferring
     the ones that the other rules (access, service, one-way, highway type) still affect; if none is
     within CALIPER, take the nearest;
  4. accept only if the quality gate passes and the ratio of the median distances lies in RATIO_OK.
     After 5 draws the depot set counts as failed: the real generator must then redraw the depots
     for the whole pair. The tolerances are never relaxed.

Usage (GIS python from `python3 scripts/repo_ops.py find-gis-python`):
  "$GIS_PY" check_n_twin_v3.py /path/to/geo-rsi-infra /path/to/geo-rsi-infra/benchmarks/.cache/cities [city ...]
Runs the four cities in parallel; about one to two minutes on four cores.
"""
from __future__ import annotations

import collections
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyproj

REPO = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2])
CACHE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(REPO) / "benchmarks/.cache/cities"
sys.path.insert(0, REPO)

from benchmarks import gen_rq2_rns as g
from benchmarks.score import audit_case_quality
from tools_rq2.osm_graph import DRIVABLE_HIGHWAYS, _load_osm_xml

ACC = ("access", "motor_vehicle", "motorcar")
DROP = {"service", "living_street", "unclassified"}
TOL = 15.0
INV = 0.43 * TOL
CALIPER = 0.10           # preferred: a twin target within 10% of its active partner's distance
RATIO_OK = (0.90, 1.10)  # accepted: median twin distance / median active distance
N_CAND = {"active": 180, "twin": 1500}  # a larger twin pool costs almost no extra solver time
MAX_DRAWS = {"active": 30, "twin": 5}   # then redraw the depots (here: report the set as not matched)


def load_city(c: str) -> dict:
    nodes, ways, rels, *_ = _load_osm_xml(CACHE / c / "roads.osm")
    ids = {w[0] for w in ways}
    rels = [r for r in rels if r["from_way"] in ids and r["to_way"] in ids and r["via_node"] in nodes]
    strip = lambda W: [
        (w, n, {k: v for k, v in t.items() if k not in ACC} if t.get("highway") in DRIVABLE_HIGHWAYS else t)
        for w, n, t in W
    ]
    strict = [x for x in ways if x[2].get("highway") not in DROP]
    rbt = [
        (w, n, {k: v for k, v in t.items() if k != "junction"}
         if t.get("junction") in ("roundabout", "circular") and "oneway" not in t else t)
        for w, n, t in ways
    ]
    return {
        "nodes": nodes, "ways": ways, "rels": rels,
        "rels_blocked": [dict(r, kind="only", to_way="__BLOCKED__") for r in rels],
        "noacc": strip(ways), "strict": strict, "strict_noacc": strip(strict), "rbt": rbt,
    }


def solve_all(cc: dict, crs, dep, tg, cut) -> dict[str, list]:
    s = lambda W, R, **k: g._solve_osm_dijkstra(cc["nodes"], W, R, dep, tg, crs_m=crs, cutoff=cut, **k)[0]
    w, r = cc["ways"], cc["rels"]
    return {
        "ref": s(w, r), "nou": s(w, r, forbid_uturn=True), "utm": s(w, r, use_utm_len=True),
        "norel": s(w, r, use_restrictions=False), "blk": s(w, cc["rels_blocked"]),
        "undir": s(w, r, directed=False, use_restrictions=False), "allhw": s(w, r, filter_drivable=False),
        "noacc": s(cc["noacc"], r), "strict": s(cc["strict"], r), "rbt": s(cc["rbt"], r),
        "norel_noacc": s(cc["noacc"], []), "norel_strict": s(cc["strict_noacc"], []),
    }


def moved(D, name, k, m) -> bool:
    v = D[name][k]
    return v is not None and abs(v - D["ref"][k]) > m


def sens(D, k) -> tuple[int, int]:
    strict = D["strict"][k] is None or moved(D, "strict", k, 45)
    return (int(moved(D, "noacc", k, 45)) + int(strict), int(moved(D, "undir", k, 60)) + int(moved(D, "allhw", k, 60)))


def gate(D, pk, euc, twin: bool) -> set[str] | None:
    """Return the active traps if the quality gate passes, else None."""
    T = lambda name: {"values": {f"T{i+1:02d}": D[name][k] for i, k in enumerate(pk)}}
    truth = {"tolerance": {"type": "abs", "value": TOL}, "answer": T("ref")["values"]}
    V = {
        "valid_uturn_forbidden": T("nou"), "valid_utm_length": T("utm"),
        "trap_undirected_ignore_oneway": T("undir"), "trap_include_nondrivable": T("allhw"),
        "trap_euclidean_distance": {"values": {f"T{i+1:02d}": round(float(e), 1) for i, e in enumerate(euc)}},
    }
    extra = [("trap_ignore_access_tags", "noacc"), ("trap_strict_highway_no_service", "strict"),
             ("trap_roundabout_bidirectional", "rbt")]
    if twin:
        V |= {"valid_ignore_turn_restrictions": T("norel"), "valid_overblock_all_restrictions": T("blk")}
    else:
        extra = [("trap_ignore_turn_restrictions", "norel"), *extra,
                 ("trap_ignore_restrictions_and_access", "norel_noacc"),
                 ("trap_strict_highway_and_no_restrictions", "norel_strict")]
    for nm, key in extra:
        q = audit_case_quality(truth, {"variants": {**V, nm: T(key)}}, min_active_traps=2, min_pairwise_trap_sep=1.8)
        if q["ok"] and not q["weak_traps"]:
            V[nm] = T(key)
    q = audit_case_quality(truth, {"variants": V}, min_active_traps=3)
    act = set(q["active_traps"])
    hard = {"trap_ignore_access_tags", "trap_strict_highway_no_service"} & act
    if not (q["ok"] and not q["weak_traps"] and hard):
        return None
    if not twin and "trap_ignore_turn_restrictions" not in act:
        return None
    return act


def match(D, pool: list[int], act_d: list[float]) -> list[int] | None:
    """One-to-one match, longest active target first (long routes have the fewest candidates).

    Inside CALIPER the most rule-sensitive candidate wins; if none is inside, take the nearest one.
    """
    if len(pool) < len(act_d):
        return None
    left, out = set(pool), {}
    for i in sorted(range(len(act_d)), key=lambda i: -act_d[i]):
        gap = lambda k: abs(D["ref"][k] - act_d[i])
        ok = [k for k in left if gap(k) <= CALIPER * act_d[i]]
        k = max(ok, key=lambda k: (*sens(D, k), -gap(k), -k)) if ok else min(left, key=lambda k: (gap(k), k))
        left.discard(k)
        out[i] = k
    return [out[i] for i in range(len(act_d))]


def city_job(args):
    c, wins = args
    cc, crs = load_city(c), g.CITY_METRIC_CRS[c]
    _, used = g._solve_osm_dijkstra(cc["nodes"], cc["ways"], cc["rels"], [(0.0, 0.0)], [(0.0, 0.0)], crs_m=crs, cutoff=10.0)
    X = np.array(list(used.values()))
    lo, hi = np.percentile(X, 12, axis=0), np.percentile(X, 88, axis=0)
    inner = sorted(n for n, p in used.items() if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1])
    tf = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    out = []
    for j, (deps, cut) in enumerate(wins):
        dep = [used[d] for d in deps]
        dm = np.array([tf.transform(*p) for p in dep])
        near = lambda D, nm, k: D[nm][k] is not None and abs(D[nm][k] - D["ref"][k]) <= INV
        base = lambda D: [k for k in range(len(D["ref"])) if D["ref"][k] is not None and D["ref"][k] >= 250
                          and near(D, "nou", k) and near(D, "utm", k)]
        euc = lambda tg, pk: np.hypot(*(np.array([tf.transform(*tg[k]) for k in pk])[:, None] - dm[None]).transpose(2, 0, 1)).min(1)

        def draw(rng, role, skip=()):
            pool = [n for n in inner if n not in deps and n not in skip]
            ids = rng.choice(pool, min(N_CAND[role], len(pool)), replace=False).tolist()
            tg = [used[n] for n in ids]
            return ids, tg, solve_all(cc, crs, dep, tg, cut)

        # 1. active targets, same ordering and gates as the generator
        rng, active = np.random.default_rng(920000 + j), None
        for _ in range(MAX_DRAWS["active"]):
            ids, tg, D = draw(rng, "active")
            pk = sorted(base(D), key=lambda k: (int(moved(D, "norel", k, 45)), *sens(D, k), int(rng.integers(0, 1000))), reverse=True)[:20]
            if len(pk) >= 12 and gate(D, pk, euc(tg, pk), twin=False):
                active, chosen = [D["ref"][k] for k in pk], {ids[k] for k in pk}
                break
        if active is None:
            out.append((c, None, None))
            continue
        # 2-4. matched twin
        rng, done = np.random.default_rng(910000 + j), None
        for tr in range(1, MAX_DRAWS["twin"] + 1):
            ids, tg, D = draw(rng, "twin", chosen)
            pk = match(D, [k for k in base(D) if near(D, "norel", k) and near(D, "blk", k)], active)
            if pk is None:
                continue
            dist = [D["ref"][k] for k in pk]
            ratio = float(np.median(dist) / np.median(active))
            if not RATIO_OK[0] <= ratio <= RATIO_OK[1]:
                continue
            act = gate(D, pk, euc(tg, pk), twin=True)
            if act:
                done = (tr, len(pk), ratio, float(np.median(active)), float(np.median(dist)), len(act))
                break
        out.append((c, len(active), done))
    return out


if __name__ == "__main__":
    W = collections.defaultdict(list)
    for f in sorted(glob.glob(REPO + "/benchmarks/BURNED_REGISTRY*.json")):
        for e in json.load(open(f))["entries"]:
            w = e.get("window")
            if e["family"] == "RQ2_N" and w and len(w) >= 5 and int(w[4]) == 2:
                W[e["city"]].append(([str(x) for x in w[:3]], float(w[3])))
    W = {c: v for c, v in W.items() if len(sys.argv) <= 3 or c in sys.argv[3:]}  # optional city filter
    with ProcessPoolExecutor(4) as ex:
        R = [r for rs in ex.map(city_job, W.items()) for r in rs]
    for c in [*W, "all"]:
        r = [x for x in R if c in ("all", x[0])]
        ok = [x[2] for x in r if x[2]]
        if not ok:
            print(f"{c:10s} 0/{len(r)} matched")
            continue
        a = np.array(ok, float)
        print(f"{c:10s} {len(ok)}/{len(r)} matched (no active set: {sum(x[1] is None for x in r)}) | draws median "
              f"{np.median(a[:, 0]):.0f} max {a[:, 0].max():.0f} | targets min {a[:, 1].min():.0f} | median distance "
              f"active {np.median(a[:, 3]):.0f} m twin {np.median(a[:, 4]):.0f} m | ratio {a[:, 2].min():.2f}-{a[:, 2].max():.2f}")

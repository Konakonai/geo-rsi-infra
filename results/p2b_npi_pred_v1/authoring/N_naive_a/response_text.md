```python
import heapq
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyproj
from scipy.spatial import cKDTree

DRIVABLE_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
}

EXCLUDED_SERVICE_TYPES = {
    "emergency_access",
    "private",
    "parking_aisle",
    "parking",
    "driveway",
    "bus",
    "psv",
}

NO_ACCESS = {
    "no",
    "private",
    "agricultural",
    "forestry",
    "emergency",
    "psv",
    "bus",
    "taxi",
    "military",
    "delivery",
    "customers",
    "permit",
    "restricted",
    "discouraged",
    "use_sidepath",
    "none",
}

ALLOW_ACCESS = {"yes", "designated", "permissive", "destination"}

NON_CAR_MODES = (
    "bus",
    "psv",
    "taxi",
    "bicycle",
    "foot",
    "horse",
    "tram",
    "emergency",
    "agricultural",
    "forestry",
)

BLOCKING_BARRIERS = {
    "bollard",
    "block",
    "cycle_barrier",
    "motorcycle_barrier",
    "stile",
    "kissing_gate",
    "turnstile",
    "full-height_turnstile",
    "jersey_barrier",
    "planter",
    "bus_trap",
    "sump_buster",
    "chain",
    "log",
    "debris",
    "wall",
    "fence",
    "ditch",
    "berm",
    "wicket_gate",
    "horse_stile",
    "wedge",
    "bar",
    "spikes",
}


def parse_prompt(prompt_path: Path):
    text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""
    m = re.search(r"(?:within|>)\s*`?(\d+(?:\.\d+)?)`?\s*m\b", text, re.IGNORECASE)
    max_dist = float(m.group(1)) if m else 3500.0
    return text, max_dist


def find_inputs(data_dir: Path, prompt_text: str):
    def resolve(pattern_in_prompt: str, glob_patterns):
        for match in re.findall(pattern_in_prompt, prompt_text):
            p = Path(match)
            if p.exists():
                return p
            p2 = data_dir / p.name
            if p2.exists():
                return p2
        for gp in glob_patterns:
            matches = sorted(data_dir.glob(gp))
            if matches:
                return matches[0]
        raise FileNotFoundError(f"Could not locate input matching {glob_patterns} in {data_dir}")

    osm_path = resolve(r"[\w./-]+\.osm\b", ["*.osm", "*.xml"])
    depots_path = resolve(r"[\w./-]*depot[\w./-]*\.(?:geojson|gpkg|shp)\b", ["*depot*.geojson", "*depot*.gpkg"])
    targets_path = resolve(r"[\w./-]*target[\w./-]*\.(?:geojson|gpkg|shp)\b", ["*target*.geojson", "*target*.gpkg"])
    return osm_path, depots_path, targets_path


def get_effective_access(tags: dict, direction: str = None):
    if direction:
        keys = (
            f"motorcar:{direction}",
            f"motor_vehicle:{direction}",
            f"vehicle:{direction}",
            "motorcar",
            "motor_vehicle",
            "vehicle",
            f"access:{direction}",
            "access",
        )
    else:
        keys = ("motorcar", "motor_vehicle", "vehicle", "access")
    for k in keys:
        v = tags.get(k)
        if v is not None:
            return v.strip().lower()
    return None


def is_node_blocked(tags: dict) -> bool:
    if not tags:
        return False
    acc = get_effective_access(tags)
    if acc in NO_ACCESS:
        return True
    if acc not in ALLOW_ACCESS:
        if any(tags.get(m, "").strip().lower() == "only" for m in NON_CAR_MODES):
            return True
        if tags.get("locked", "").strip().lower() == "yes":
            return True
        if tags.get("barrier", "").strip().lower() in BLOCKING_BARRIERS:
            return True
    return False


def way_directions(tags: dict):
    hw = tags.get("highway", "").strip().lower()
    if hw not in DRIVABLE_HIGHWAYS:
        return False, False
    if tags.get("area", "").strip().lower() == "yes":
        return False, False
    if hw == "service" and tags.get("service", "").strip().lower() in EXCLUDED_SERVICE_TYPES:
        return False, False

    def dir_allowed(direction: str) -> bool:
        acc = get_effective_access(tags, direction)
        if acc in NO_ACCESS:
            return False
        if acc not in ALLOW_ACCESS:
            if any(
                tags.get(m, "").strip().lower() == "only"
                or tags.get(f"{m}:{direction}", "").strip().lower() == "only"
                for m in NON_CAR_MODES
            ):
                return False
        return True

    allow_fwd = dir_allowed("forward")
    allow_bwd = dir_allowed("backward")
    if not (allow_fwd or allow_bwd):
        return False, False

    oneway_val = None
    for k in ("oneway:motorcar", "oneway:motor_vehicle", "oneway:vehicle", "oneway"):
        if k in tags:
            oneway_val = tags[k].strip().lower()
            break

    if oneway_val in {"yes", "1", "true"}:
        allow_bwd = False
    elif oneway_val in {"-1", "reverse"}:
        allow_fwd = False
    elif oneway_val in {"no", "0", "false", "alternating", "reversible"}:
        pass
    else:
        junc = tags.get("junction", "").strip().lower()
        if junc in {"roundabout", "circular"} or hw == "motorway":
            allow_bwd = False

    return allow_fwd, allow_bwd


def order_via_ways(from_way: int, via_ways: list, to_ways: list, way_nodes_set: dict):
    if len(via_ways) <= 1:
        return list(via_ways)
    from_nodes = way_nodes_set.get(from_way, set())
    to_nodes = set()
    for tw in to_ways:
        to_nodes.update(way_nodes_set.get(tw, set()))

    def dfs(path, remaining):
        last_nodes = way_nodes_set.get(path[-1], set())
        if not remaining:
            return path if (last_nodes & to_nodes) else None
        for idx, w in enumerate(remaining):
            if last_nodes & way_nodes_set.get(w, set()):
                res = dfs(path + [w], remaining[:idx] + remaining[idx + 1 :])
                if res is not None:
                    return res
        return None

    for idx, w in enumerate(via_ways):
        if from_nodes & way_nodes_set.get(w, set()):
            res = dfs([w], via_ways[:idx] + via_ways[idx + 1 :])
            if res is not None:
                return res
    return list(via_ways)


def parse_osm(osm_path: Path):
    nodes = {}
    blocked_nodes = set()
    ways = {}
    way_nodes_set = {}
    raw_restrictions = []

    root = None
    for event, elem in ET.iterparse(osm_path, events=("start", "end")):
        if event == "start":
            if root is None:
                root = elem
            continue

        tag = elem.tag.rsplit("}", 1)[-1]
        if tag not in ("node", "way", "relation"):
            continue

        attrib = elem.attrib
        if attrib.get("visible") == "false" or attrib.get("action") == "delete":
            elem.clear()
            root.clear()
            continue

        if tag == "node":
            nid = int(attrib["id"])
            nodes[nid] = (float(attrib["lon"]), float(attrib["lat"]))
            ntags = {
                c.attrib["k"]: c.attrib["v"]
                for c in elem
                if c.tag.rsplit("}", 1)[-1] == "tag"
            }
            if ntags and is_node_blocked(ntags):
                blocked_nodes.add(nid)
        elif tag == "way":
            wid = int(attrib["id"])
            nds = []
            wtags = {}
            for c in elem:
                ctag = c.tag.rsplit("}", 1)[-1]
                if ctag == "nd":
                    nds.append(int(c.attrib["ref"]))
                elif ctag == "tag":
                    wtags[c.attrib["k"]] = c.attrib["v"]
            if len(nds) >= 2:
                allow_fwd, allow_bwd = way_directions(wtags)
                if allow_fwd or allow_bwd:
                    ways[wid] = (nds, allow_fwd, allow_bwd)
                    way_nodes_set[wid] = set(nds)
        elif tag == "relation":
            rtags = {}
            from_ways, to_ways, via_nodes, via_ways = [], [], [], []
            for c in elem:
                ctag = c.tag.rsplit("}", 1)[-1]
                if ctag == "tag":
                    rtags[c.attrib["k"]] = c.attrib["v"]
                elif ctag == "member":
                    role = c.attrib.get("role", "")
                    mtype = c.attrib.get("type", "")
                    ref = int(c.attrib["ref"])
                    if role == "from" and mtype == "way":
                        from_ways.append(ref)
                    elif role == "to" and mtype == "way":
                        to_ways.append(ref)
                    elif role == "via" and mtype == "node":
                        via_nodes.append(ref)
                    elif role == "via" and mtype == "way":
                        via_ways.append(ref)

            rtype = rtags.get("type", "").strip().lower()
            if rtype in {"restriction", "restriction:motor_vehicle", "restriction:motorcar", "restriction:vehicle"}:
                except_raw = rtags.get("except", "")
                except_set = {x.strip().lower() for x in except_raw.split(";") if x.strip()}
                if not (except_set & {"motorcar", "motor_vehicle", "vehicle"}):
                    rval = None
                    for k in ("restriction:motorcar", "restriction:motor_vehicle", "restriction:vehicle", "restriction"):
                        if k in rtags:
                            rval = rtags[k].strip().lower()
                            break
                    if rval and (rval.startswith("no_") or rval.startswith("only_")) and from_ways and to_ways and (via_nodes or via_ways):
                        raw_restrictions.append((rval, from_ways, via_nodes, via_ways, to_ways))

        elem.clear()
        root.clear()

    return nodes, blocked_nodes, ways, way_nodes_set, raw_restrictions


def build_graph(nodes, blocked_nodes, ways, way_nodes_set, raw_restrictions):
    raw_edges = []
    for wid, (nds, allow_fwd, allow_bwd) in ways.items():
        for i in range(len(nds) - 1):
            u, v = nds[i], nds[i + 1]
            if u == v or u not in nodes or v not in nodes or u in blocked_nodes or v in blocked_nodes:
                continue
            if allow_fwd:
                raw_edges.append((u, v, wid))
            if allow_bwd:
                raw_edges.append((v, u, wid))

    if not raw_edges:
        return [], defaultdict(list), [], {}, {}, set(), set(), {}, {}, {}

    lon1 = np.fromiter((nodes[u][0] for u, _, _ in raw_edges), dtype=np.float64, count=len(raw_edges))
    lat1 = np.fromiter((nodes[u][1] for u, _, _ in raw_edges), dtype=np.float64, count=len(raw_edges))
    lon2 = np.fromiter((nodes[v][0] for _, v, _ in raw_edges), dtype=np.float64, count=len(raw_edges))
    lat2 = np.fromiter((nodes[v][1] for _, v, _ in raw_edges), dtype=np.float64, count=len(raw_edges))

    geod = pyproj.Geod(ellps="WGS84")
    _, _, lengths = geod.inv(lon1, lat1, lon2, lat2)

    edges = []
    adj = defaultdict(list)
    routable_set = set()
    for eid, ((u, v, wid), length) in enumerate(zip(raw_edges, lengths)):
        edges.append((u, v, wid, float(length)))
        adj[u].append(eid)
        routable_set.add(u)
        routable_set.add(v)

    routable_nodes = sorted(routable_set)

    no_node_turns = set()
    only_node_turns = defaultdict(set)
    no_uturn_same_way = set()
    valid_via_prefixes = set()
    no_way_turns = defaultdict(set)
    only_way_turns = defaultdict(set)
    only_way_exit_nodes = defaultdict(set)

    for rval, from_ways, via_nodes, via_ways, to_ways in raw_restrictions:
        is_no = rval.startswith("no_")
        if via_ways:
            for fw in from_ways:
                ordered_vias = order_via_ways(fw, via_ways, to_ways, way_nodes_set)
                seq = (fw,) + tuple(ordered_vias)
                for k in range(1, len(seq) + 1):
                    valid_via_prefixes.add(seq[:k])
                if is_no:
                    no_way_turns[seq].update(to_ways)
                else:
                    only_way_turns[seq].update(to_ways)
                    last_via_nodes = way_nodes_set.get(ordered_vias[-1], set())
                    for tw in to_ways:
                        only_way_exit_nodes[seq].update(last_via_nodes & way_nodes_set.get(tw, set()))
        else:
            for fw in from_ways:
                for vn in via_nodes:
                    if is_no:
                        for tw in to_ways:
                            if rval == "no_u_turn" and fw == tw:
                                no_uturn_same_way.add((fw, vn))
                            else:
                                no_node_turns.add((fw, vn, tw))
                    else:
                        only_node_turns[(fw, vn)].update(to_ways)
                        if rval == "only_straight_on" and fw in to_ways:
                            no_uturn_same_way.add((fw, vn))

    return (
        edges,
        adj,
        routable_nodes,
        no_node_turns,
        dict(only_node_turns),
        no_uturn_same_way,
        valid_via_prefixes,
        dict(no_way_turns),
        dict(only_way_turns),
        dict(only_way_exit_nodes),
    )


def load_points(path: Path):
    gdf = gpd.read_file(path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    lons = np.array([g.centroid.x for g in gdf.geometry], dtype=np.float64)
    lats = np.array([g.centroid.y for g in gdf.geometry], dtype=np.float64)
    return gdf, lons, lats


def pick_id_column(gdf: gpd.GeoDataFrame, preferred: str) -> str:
    if preferred in gdf.columns:
        return preferred
    non_geom = [c for c in gdf.columns if c != gdf.geometry.name]
    for c in non_geom:
        if c.lower().endswith("_id") or c.lower() == "id":
            return c
    return non_geom[0]


def format_id(val) -> str:
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val)


def main():
    prompt_text, max_dist = parse_prompt(Path("prompt.md"))
    osm_path, depots_path, targets_path = find_inputs(Path("data"), prompt_text)

    depots_gdf, depot_lons, depot_lats = load_points(depots_path)
    targets_gdf, target_lons, target_lats = load_points(targets_path)
    target_id_col = pick_id_column(targets_gdf, "target_id")
    target_ids = [format_id(v) for v in targets_gdf[target_id_col].tolist()]

    if len(target_ids) == 0:
        Path("answer.json").write_text("{}", encoding="utf-8")
        return

    nodes, blocked_nodes, ways, way_nodes_set, raw_restrictions = parse_osm(osm_path)
    (
        edges,
        adj,
        routable_nodes,
        no_node_turns,
        only_node_turns,
        no_uturn_same_way,
        valid_via_prefixes,
        no_way_turns,
        only_way_turns,
        only_way_exit_nodes,
    ) = build_graph(nodes, blocked_nodes, ways, way_nodes_set, raw_restrictions)

    if not routable_nodes or len(depot_lons) == 0:
        answer = {tid: None for tid in target_ids}
        Path("answer.json").write_text(json.dumps(answer, indent=2), encoding="utf-8")
        return

    r_lons = np.fromiter((nodes[n][0] for n in routable_nodes), dtype=np.float64, count=len(routable_nodes))
    r_lats = np.fromiter((nodes[n][1] for n in routable_nodes), dtype=np.float64, count=len(routable_nodes))

    lat0 = float(np.mean(r_lats))
    lon0 = float(np.mean(r_lons))
    aeqd = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
    transformer = pyproj.Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)

    rx, ry = transformer.transform(r_lons, r_lats)
    tree = cKDTree(np.column_stack([rx, ry]))

    dx, dy = transformer.transform(depot_lons, depot_lats)
    _, depot_idx = tree.query(np.column_stack([dx, dy]))
    depot_nodes = {routable_nodes[int(i)] for i in np.atleast_1d(depot_idx)}

    tx, ty = transformer.transform(target_lons, target_lats)
    _, target_idx = tree.query(np.column_stack([tx, ty]))
    target_nodes = [routable_nodes[int(i)] for i in np.atleast_1d(target_idx)]

    node_best = {}
    dist_state = {}
    pq = []
    has_via_ways = bool(valid_via_prefixes)

    for dn in depot_nodes:
        node_best[dn] = 0.0
        for neid in adj.get(dn, ()):
            _, _, nw, wlen = edges[neid]
            if wlen <= max_dist:
                init_vp = (nw,) if (has_via_ways and (nw,) in valid_via_prefixes) else ()
                state = (neid, init_vp)
                if wlen < dist_state.get(state, float("inf")):
                    dist_state[state] = wlen
                    heapq.heappush(pq, (wlen, neid, init_vp))

    while pq:
        d, eid, vp = heapq.heappop(pq)
        if d > dist_state.get((eid, vp), float("inf")):
            continue
        prev_u, curr_u, prev_way, _ = edges[eid]
        if curr_u not in node_best or d < node_best[curr_u]:
            node_best[curr_u] = d

        only_node = only_node_turns.get((prev_way, curr_u))
        forbid_same_uturn = (prev_way, curr_u) in no_uturn_same_way
        no_way = no_way_turns.get(vp) if vp else None
        only_way = (
            only_way_turns.get(vp)
            if (vp and vp in only_way_turns and curr_u in only_way_exit_nodes.get(vp, ()))
            else None
        )

        for neid in adj.get(curr_u, ()):
            _, next_u, next_way, wlen = edges[neid]
            nd = d + wlen
            if nd > max_dist:
                continue

            if only_node is not None and next_way not in only_node:
                continue
            if (prev_way, curr_u, next_way) in no_node_turns:
                continue
            if forbid_same_uturn and next_way == prev_way and next_u == prev_u:
                continue

            if has_via_ways:
                if next_way == prev_way:
                    new_vp = vp
                else:
                    if only_way is not None and next_way not in only_way:
                        continue
                    if no_way is not None and next_way in no_way:
                        continue
                    cand = vp + (next_way,)
                    new_vp = ()
                    for i in range(len(cand)):
                        if cand[i:] in valid_via_prefixes:
                            new_vp = cand[i:]
                            break
            else:
                new_vp = ()

            nstate = (neid, new_vp)
            if nd < dist_state.get(nstate, float("inf")):
                dist_state[nstate] = nd
                heapq.heappush(pq, (nd, neid, new_vp))

    answer = {}
    for tid, tnode in zip(target_ids, target_nodes):
        best = node_best.get(tnode)
        if best is None or best > max_dist:
            answer[tid] = None
        else:
            answer[tid] = round(float(best), 1)

    Path("answer.json").write_text(json.dumps(answer, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
```
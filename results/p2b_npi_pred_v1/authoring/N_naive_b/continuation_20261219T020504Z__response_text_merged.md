```python
import glob
import heapq
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections import deque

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

ALLOWED_ACCESS = {
    "yes",
    "permissive",
    "designated",
    "official",
    "destination",
    "discouraged",
    "public",
    "open",
    "unrestricted",
    "toll",
    "unknown",
}

PASSABLE_BARRIERS = {
    "no",
    "cattle_grid",
    "border_control",
    "toll_booth",
    "sally_port",
    "gate",
    "lift_gate",
    "swing_gate",
    "sliding_gate",
    "hampshire_gate",
    "bump_gate",
    "entrance",
    "height_restrictor",
    "arch",
    "kerb",
}

POI_KEYS = {
    "amenity",
    "shop",
    "building",
    "entrance",
    "tourism",
    "leisure",
    "office",
}


def resolve_data_path(path_str: str) -> str | None:
    if not path_str:
        return None
    if os.path.isfile(path_str):
        return path_str
    candidate = os.path.join("data", os.path.basename(path_str))
    if os.path.isfile(candidate):
        return candidate
    return None


def parse_config() -> tuple[str, str, str, str | None, float, int]:
    prompt_text = ""
    if os.path.isfile("prompt.md"):
        with open("prompt.md", "r", encoding="utf-8") as f:
            prompt_text = f.read()

    max_dist_m = float("inf")
    m_dist = re.search(
        r"(?:within|>\s*|exceeds?\s*|beyond\s*|up\s+to\s*|max(?:imum)?[^0-9\n]{0,20})"
        r"`?([\d,]+(?:\.\d+)?)`?\s*(km|kilometres|kilometers|m|metres|meters)\b",
        prompt_text,
        re.IGNORECASE,
    )
    if m_dist:
        val = float(m_dist.group(1).replace(",", ""))
        unit = m_dist.group(2).lower()
        max_dist_m = val * 1000.0 if unit.startswith("k") else val

    decimals = 1
    m_dec = re.search(r"`?(\d+)`?\s+decimal\s+places?\b", prompt_text, re.IGNORECASE)
    if m_dec:
        decimals = int(m_dec.group(1))
    elif re.search(r"nearest\s+(?:whole\s+)?(?:integer|metre|meter)\b", prompt_text, re.IGNORECASE):
        decimals = 0

    osm_path = None
    m_osm = re.search(r"`([^`\s]+\.osm(?:\.xml)?)`", prompt_text, re.IGNORECASE)
    if m_osm:
        osm_path = resolve_data_path(m_osm.group(1))
    if not osm_path:
        osm_candidates = sorted(
            glob.glob("data/**/*.osm", recursive=True)
            + glob.glob("data/**/*.osm.xml", recursive=True)
        )
        osm_path = osm_candidates[0]

    target_id_col = None
    m_tid = re.search(r"mapping\s+each\s+`([^`]+)`", prompt_text, re.IGNORECASE)
    if m_tid:
        target_id_col = m_tid.group(1)

    src_path = dst_path = None
    m_pair = re.search(
        r"from\b[^.\n]*?`([^`]+\.(?:geojson|json|gpkg|shp))`(?:\s*\(`([^`]+)`\))?"
        r"[^.\n]*?\bto\b[^.\n]*?`([^`]+\.(?:geojson|json|gpkg|shp))`(?:\s*\(`([^`]+)`\))?",
        prompt_text,
        re.IGNORECASE,
    )
    if m_pair:
        src_path = resolve_data_path(m_pair.group(1))
        dst_path = resolve_data_path(m_pair.group(3))
        if not target_id_col and m_pair.group(4):
            target_id_col = m_pair.group(4)

    if not (src_path and dst_path):
        vec_files = sorted(
            p
            for ext in ("*.geojson", "*.gpkg", "*.shp", "*.json")
            for p in glob.glob(os.path.join("data", "**", ext), recursive=True)
        )
        if target_id_col and len(vec_files) >= 2:
            for vf in vec_files:
                cols = set(gpd.read_file(vf, rows=1).columns)
                if target_id_col in cols and not dst_path:
                    dst_path = vf
                elif not src_path:
                    src_path = vf
        if not dst_path:
            for vf in vec_files:
                if any(k in os.path.basename(vf).lower() for k in ("target", "dest", "incident", "customer")):
                    dst_path = vf
                    break
        if not src_path:
            for vf in vec_files:
                if vf != dst_path:
                    src_path = vf
                    break

    return osm_path, src_path, dst_path, target_id_col, max_dist_m, decimals


def is_access_allowed(val: str) -> bool:
    parts = [p.strip() for p in val.lower().replace(",", ";").split(";") if p.strip()]
    return True if not parts else any(p in ALLOWED_ACCESS for p in parts)


def dir_access_allowed(tags: dict[str, str], direction: str) -> bool:
    for key in (
        f"motor_vehicle:{direction}",
        "motor_vehicle",
        f"motorcar:{direction}",
        "motorcar",
        f"vehicle:{direction}",
        "vehicle",
        f"access:{direction}",
        "access",
    ):
        val = tags.get(key, "").strip()
        if val:
            return is_access_allowed(val)
    return True


def is_node_blocked(ntags: dict[str, str]) -> bool:
    explicit_mv = None
    for key in ("motor_vehicle", "motorcar", "vehicle"):
        val = ntags.get(key, "").strip()
        if val:
            explicit_mv = is_access_allowed(val)
            break

    barrier = ntags.get("barrier", "").strip().lower()
    if barrier:
        if explicit_mv is not None:
            return not explicit_mv
        if ntags.get("locked", "").strip().lower() == "yes":
            return True
        acc = ntags.get("access", "").strip()
        if acc and not is_access_allowed(acc):
            return True
        return barrier not in PASSABLE_BARRIERS

    if explicit_mv is not None:
        return not explicit_mv

    acc = ntags.get("access", "").strip()
    if acc and not (POI_KEYS & ntags.keys()):
        if ntags.get("highway", "").strip().lower() not in {"bus_stop", "crossing", "elevator"}:
            return not is_access_allowed(acc)

    return False


def get_way_directions(tags: dict[str, str]) -> tuple[bool, bool]:
    hw = tags.get("highway", "").strip().lower()
    if hw not in DRIVABLE_HIGHWAYS:
        return False, False
    if tags.get("area", "").strip().lower() == "yes":
        return False, False
    if tags.get("impassable", "").strip().lower() == "yes" or tags.get("status", "").strip().lower() == "impassable":
        return False, False

    if hw == "service":
        srv = tags.get("service", "").strip().lower()
        if srv in {"emergency_access", "bus", "slipway"}:
            mv_override = tags.get("motor_vehicle", "").strip() or tags.get("motorcar", "").strip()
            if not (mv_override and is_access_allowed(mv_override)):
                return False, False

    junction = tags.get("junction", "").strip().lower()
    default_ow = "yes" if (hw == "motorway" or junction in {"roundabout", "circular"}) else "no"

    ow_val = None
    for key in ("oneway:motor_vehicle", "oneway:motorcar", "oneway:vehicle", "oneway"):
        val = tags.get(key, "").strip().lower()
        if val:
            ow_val = val
            break
    if ow_val is None:
        ow_val = default_ow

    if ow_val in {"yes", "true", "1"}:
        ow_fwd, ow_bwd = True, False
    elif ow_val in {"-1", "reverse"}:
        ow_fwd, ow_bwd = False, True
    elif ow_val == "reversible":
        return False, False
    else:
        ow_fwd, ow_bwd = True, True

    return ow_fwd and dir_access_allowed(tags, "forward"), ow_bwd and dir_access_allowed(tags, "backward")


def parse_osm(osm_path: str):
    node_lon: dict[int, float] = {}
    node_lat: dict[int, float] = {}
    node_tags: dict[int, dict[str, str]] = {}
    ways: list[tuple[int, tuple[int, ...], dict[str, str]]] = []
    relations: list[tuple[int, list[tuple[str, int, str]], dict[str, str]]] = []

    for _, elem in ET.iterparse(osm_path, events=("end",)):
        tag = elem.tag
        if tag == "node":
            nid = int(elem.attrib["id"])
            node_lon[nid] = float(elem.attrib["lon"])
            node_lat[nid] = float(elem.attrib["lat"])
            if len(elem):
                nt = {c.attrib["k"]: c.attrib["v"] for c in elem if c.tag == "tag" and "k" in c.attrib and "v" in c.attrib}
                if nt:
                    node_tags[nid] = nt
            elem.clear()
        elif tag == "way":
            nds = []
            wtags = {}
            for c in elem:
                if c.tag == "nd" and "ref" in c.attrib:
                    ref = int(c.attrib["ref"])
                    if not nds or nds[-1] != ref:
                        nds.append(ref)
                elif c.tag == "tag" and "k" in c.attrib and "v" in c.attrib:
                    wtags[c.attrib["k"]] = c.attrib["v"]
            if "highway" in wtags and len(nds) >= 2:
                ways.append((int(elem.attrib["id"]), tuple(nds), wtags))
            elem.clear()
        elif tag == "relation":
            members = []
            rtags = {}
            for c in elem:
                if c.tag == "member" and "type" in c.attrib and "ref" in c.attrib:
                    members.append((c.attrib["type"], int(c.attrib["ref"]), c.attrib.get("role", "")))
                elif c.tag == "tag" and "k" in c.attrib and "v" in c.attrib:
                    rtags[c.attrib["k"]] = c.attrib["v"]
            if rtags.get("type", "").startswith("restriction"):
                relations.append((int(elem.attrib["id"]), members, rtags))
            elem.clear()

    return node_lon, node_lat, node_tags, ways, relations


def build_restriction_trie(
    relations,
    raw_way_nds,
    osm_to_idx,
    in_edges,
    out_edges,
    edge_u,
    edge_v,
    edge_way,
):
    way_directed_edges: dict[tuple[int, int, int], int] = {}
    for e_idx in range(len(edge_u)):
        way_directed_edges[(edge_way[e_idx], edge_u[e_idx], edge_v[e_idx])] = e_idx

    def oriented_way_traversals(wid: int) -> list[tuple[int, int, tuple[int, ...]]]:
        nds = raw_way_nds.get(wid)
        if not nds or len(nds) < 2:
            return []
        idxs = [osm_to_idx.get(n) for n in nds]
        if any(x is None for x in idxs):
            return []
        res = []
        fwd = [way_directed_edges.get((wid, idxs[i], idxs[i + 1])) for i in range(len(idxs) - 1)]
        if all(e is not None for e in fwd):
            res.append((idxs[0], idxs[-1], tuple(fwd)))
        bwd = [way_directed_edges.get((wid, idxs[i], idxs[i - 1])) for i in range(len(idxs) - 1, 0, -1)]
        if all(e is not None for e in bwd):
            res.append((idxs[-1], idxs[0], tuple(bwd)))
        return res

    forbidden_seqs: set[tuple[int, ...]] = set()

    for _, members, rtags in relations:
        rtype = rtags.get("type", "").strip().lower()
        if rtype not in {"restriction", "restriction:motor_vehicle", "restriction:motorcar", "restriction:vehicle"}:
            continue

        exc = {m.strip().lower() for m in rtags.get("except", "").replace(",", ";").split(";") if m.strip()}
        if exc & {"motor_vehicle", "motorcar", "vehicle"}:
            continue

        rval = None
        for k in ("restriction:motor_vehicle", "restriction:motorcar", "restriction:vehicle", "restriction"):
            if k in rtags and rtags[k].strip():
                rval = rtags[k].strip().lower()
                break
        if not rval or rval == "none":
            continue
        if rval.startswith("no_"):
            mode = "no"
        elif rval.startswith("only_"):
            mode = "only"
        else:
            continue

        from_ways = [ref for mtype, ref, role in members if role == "from" and mtype == "way"]
        to_ways = [ref for mtype, ref, role in members if role == "to" and mtype == "way"]
        via_nodes = [ref for mtype, ref, role in members if role == "via" and mtype == "node"]
        via_ways = [ref for mtype, ref, role in members if role == "via" and mtype == "way"]

        if not from_ways or not to_ways:
            continue

        if len(via_nodes) == 1 and not via_ways:
            v_osm = via_nodes[0]
            v = osm_to_idx.get(v_osm)
            if v is None:
                continue
            in_e_list = []
            for fw in from_ways:
                matches = [e for e in in_edges[v] if edge_way[e] == fw]
                if len(matches) == 1:
                    in_e_list.append(matches[0])
            if not in_e_list:
                continue

            out_e_list = []
            valid_to_touch = False
            for tw in to_ways:
                if v_osm in raw_way_nds.get(tw, ()):
                    valid_to_touch = True
                matches = [e for e in out_edges[v] if edge_way[e] == tw]
                if len(matches) == 1:
                    out_e_list.append(matches[0])

            if mode == "no":
                for ei in in_e_list:
                    for eo in out_e_list:
                        forbidden_seqs.add((ei, eo))
            elif mode == "only" and valid_to_touch:
                allowed_set = set(out_e_list)
                for ei in in_e_list:
                    for eo in out_edges[v]:
                        if eo not in allowed_set:
                            forbidden_seqs.add((ei, eo))

        elif via_ways and len(via_ways) <= 6:
            way_travs = [oriented_way_traversals(vw) for vw in via_ways]
            if any(not t for t in way_travs):
                continue

            chains: list[tuple[int, int, tuple[int, ...]]] = []

            def dfs(used_mask: int, start_v: int, curr_v: int, acc_edges: tuple[int, ...]):
                if used_mask == (1 << len(via_ways)) - 1:
                    chains.append((start_v, curr_v, acc_edges))
                    return
                for i in range(len(via_ways)):
                    if not (used_mask & (1 << i)):
                        for s, e, es in way_travs[i]:
                            if s == curr_v:
                                dfs(used_mask | (1 << i), start_v, e, acc_edges + es)

            for i in range(len(via_ways)):
                for s, e, es in way_travs[i]:
                    dfs(1 << i, s, e, es)

            for v_start, v_end, via_es in chains:
                in_e_list = []
                for fw in from_ways:
                    matches = [e for e in in_edges[v_start] if edge_way[e] == fw]
                    if len(matches) == 1:
                        in_e_list.append(matches[0])
                if not in_e_list:
                    continue

                out_e_list = []
                valid_to_touch = False
                for tw in to_ways:
                    if any(osm_to_idx.get(n) == v_end for n in raw_way_nds.get(tw, ())):
                        valid_to_touch = True
                    matches = [e for e in out_edges[v_end] if edge_way[e] == tw]
                    if len(matches) == 1:
                        out_e_list.append(matches[0])

                if mode == "no":
                    for ei in in_e_list:
                        for eo in out_e_list:
                            forbidden_seqs.add((ei, *via_es, eo))
                elif mode == "only" and valid_to_touch:
                    allowed_set = set(out_e_list)
                    for ei in in_e_list:
                        for eo in out_edges[v_end]:
                            if eo not in allowed_set:
                                forbidden_seqs.add((ei, *via_es, eo))

    trie_children: list[dict[int, int]] = [{}]
    trie_forbidden: list[bool] = [False]

    for seq in forbidden_seqs:
        if len(seq) < 2:
            continue
        cur = 0
        for e_idx in seq:
            nxt = trie_children[cur].get(e_idx)
            if nxt is None:
                nxt = len(trie_children)
                trie_children.append({})
                trie_forbidden.append(False)
                trie_children[cur][e_idx] = nxt
            cur = nxt
        trie_forbidden[cur] = True

    trie_fail = [0] * len(trie_children)
    q = deque()
    for _, nxt in trie_children[0].items():
        q.append(nxt)

    while q:
        state = q.popleft()
        f = trie_fail[state]
        if trie_forbidden[f]:
            trie_forbidden[state] = True
        for e_idx, nxt in trie_children[state].items():
            cur_f = f
            while cur_f != 0 and e_idx not in trie_children[cur_f]:
                cur_f = trie_fail[cur_f]
            trie_fail[nxt] = trie_children[cur_f].get(e_idx, 0)
            q.append(nxt)

    return trie_children, trie_fail, trie_forbidden


def extract_lon_lat(gdf: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if gdf.crs is not None and not gdf.crs.equals("EPSG:4326"):
        gdf = gdf.to_crs("EPSG:4326")
    lons, lats, valid = [], [], []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            lons.append(0.0)
            lats.append(0.0)
            valid.append(False)
        else:
            pt = geom if geom.geom_type == "Point" else geom.centroid
            lons.append(float(pt.x))
            lats.append(float(pt.y))
            valid.append(True)
    return np.array(lons, dtype=np.float64), np.array(lats, dtype=np.float64), np.array(valid, dtype=bool)


def snap_to_nearest_nodes(
    qlons: np.ndarray,
    qlats: np.ndarray,
    node_lons: np.ndarray,
    node_lats: np.ndarray,
    idx_to_osm: list[int],
    tree: cKDTree,
    ecef_transformer: pyproj.Transformer,
    geod: pyproj.Geod,
) -> np.ndarray:
    if len(qlons) == 0:
        return np.empty(0, dtype=np.int64)
    qx, qy, qz = ecef_transformer.transform(qlons, qlats, np.zeros_like(qlons))
    q_ecef = np.column_stack([qx, qy, qz])
    k = min(16, len(node_lons))
    _, cand_idxs = tree.query(q_ecef, k=k)
    if cand_idxs.ndim == 1:
        cand_idxs = cand_idxs[:, None]

    n_q = len(qlons)
    rep_qlons = np.repeat(qlons, k)
    rep_qlats = np.repeat(qlats, k)
    flat_cands = cand_idxs.ravel()
    _, _, dists = geod.inv(rep_qlons, rep_qlats, node_lons[flat_cands], node_lats[flat_cands])
    dists = dists.reshape(n_q, k)

    snapped = np.empty(n_q, dtype=np.int64)
    for i in range(n_q):
        best_j = 0
        best_d = dists[i, 0]
        best_osm = idx_to_osm[cand_idxs[i, 0]]
        for j in range(1, k):
            d_j = dists[i, j]
            osm_j = idx_to_osm[cand_idxs[i, j]]
            if d_j < best_d or (d_j == best_d and osm_j < best_osm):
                best_d = d_j
                best_j = j
                best_osm = osm_j
        snapped[i] = cand_idxs[i, best_j]
    return snapped


def main():
    osm_path, src_path, dst_path, target_id_col, max_dist_m, decimals = parse_config()

    depots_gdf = gpd.read_file(src_path)
    targets_gdf = gpd.read_file(dst_path)

    if not target_id_col or target_id_col not in targets_gdf.columns:
        id_cols = [c for c in targets_gdf.columns if c != "geometry" and c.lower().endswith("_id")]
        if id_cols:
            target_id_col = id_cols[0]
        elif "id" in targets_gdf.columns:
            target_id_col = "id"
        else:
            target_id_col = [c for c in targets_gdf.columns if c != "geometry"][0]

    target_ids = [str(v) for v in targets_gdf[target_id_col]]
    if len(target_ids) == 0:
        with open("answer.json", "w", encoding="utf-8") as f:
            json.dump({}, f, indent=2)
        return

    node_lon, node_lat, node_tags, ways, relations = parse_osm(osm_path)
    blocked_nodes = {nid for nid, ntags in node_tags.items() if is_node_blocked(ntags)}

    raw_way_nds: dict[int, tuple[int, ...]] = {}
    seg_u_osm: list[int] = []
    seg_v_osm: list[int] = []
    seg_way: list[int] = []
    seg_fwd: list[bool] = []
    seg_bwd: list[bool] = []

    for wid, nds, wtags in ways:
        raw_way_nds[wid] = nds
        can_fwd, can_bwd = get_way_directions(wtags)
        if not (can_fwd or can_bwd):
            continue
        for i in range(len(nds) - 1):
            u, v = nds[i], nds[i + 1]
            if u == v or u not in node_lon or v not in node_lon:
                continue
            if u in blocked_nodes or v in blocked_nodes:
                continue
            seg_u_osm.append(u)
            seg_v_osm.append(v)
            seg_way.append(wid)
            seg_fwd.append(can_fwd)
            seg_bwd.append(can_bwd)

    depot_lons, depot_lats, depot_valid = extract_lon_lat(depots_gdf)
    target_lons, target_lats, target_valid = extract_lon_lat(targets_gdf)

    if not seg_u_osm or not np.any(depot_valid):
        ans = {tid: None for tid in target_ids}
        with open("answer.json", "w", encoding="utf-8") as f:
            json.dump(ans, f, indent=2)
        return

    routable_osm_ids = sorted(set(seg_u_osm) | set(seg_v_osm))
    osm_to_idx = {nid: idx for idx, nid in enumerate(routable_osm_ids)}
    num_nodes = len(routable_osm_ids)

    node_lons_arr = np.array([node_lon[nid] for nid in routable_osm_ids], dtype=np.float64)
    node_lats_arr = np.array([node_lat[nid] for nid in routable_osm_ids], dtype=np.float64)

    geod = pyproj.Geod(ellps="WGS84")
    u_idxs = np.array([osm_to_idx[u] for u in seg_u_osm], dtype=np.int64)
    v_idxs = np.array([osm_to_idx[v] for v in seg_v_osm], dtype=np.int64)
    _, _, seg_dists = geod.inv(
        node_lons_arr[u_idxs],
        node_lats_arr[u_idxs],
        node_lons_arr[v_idxs],
        node_lats_arr[v_idxs],
    )

    out_edges: list[list[int]] = [[] for _ in range(num_nodes)]
    in_edges: list[list[int]] = [[] for _ in range(num_nodes)]
    neighbors: list[set[int]] = [set() for _ in range(num_nodes)]
    edge_u: list[int] = []
    edge_v: list[int] = []
    edge_w: list[float] = []
    edge_way: list[int] = []
    seen_directed: set[tuple[int, int, int]] = set()

    for i in range(len(seg_way)):
        ui = int(u_idxs[i])
        vi = int(v_idxs[i])
        w = float(seg_dists[i])
        wid = seg_way[i]
        neighbors[ui].add(vi)
        neighbors[vi].add(ui)
        if seg_fwd[i] and (wid, ui, vi) not in seen_directed:
            seen_directed.add((wid, ui, vi))
            e_idx = len(edge_u)
            edge_u.append(ui)
            edge_v.append(vi)
            edge_w.append(w)
            edge_way.append(wid)
            out_edges[ui].append(e_idx)
            in_edges[vi].append(e_idx)
        if seg_bwd[i] and (wid, vi, ui) not in seen_directed:
            seen_directed.add((wid, vi, ui))
            e_idx = len(edge_u)
            edge_u.append(vi)
            edge_v.append(ui)
            edge_w.append(w)
            edge_way.append(wid)
            out_edges[vi].append(e_idx)
            in_edges[ui].append(e_idx)

    trie_children, trie_fail, trie_forbidden = build_restriction_trie(
        relations,
        raw_way_nds,
        osm_to_idx,
        in_edges,
        out_edges,
        edge_u,
        edge_v,
        edge_way,
    )
    has_restrictions = len(trie_children) > 1

    ecef_transformer = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    nx_ecef, ny_ecef, nz_ecef = ecef_transformer.transform(
        node_lons_arr, node_lats_arr, np.zeros_like(node_lons_arr)
    )
    tree = cKDTree(np.column_stack([nx_ecef, ny_ecef, nz_ecef]))

    snapped_depots = snap_to_nearest_nodes(
        depot_lons[depot_valid],
        depot_lats[depot_valid],
        node_lons_arr,
        node_lats_arr,
        routable_osm_ids,
        tree,
        ecef_transformer,
        geod,
    )

    valid_target_idxs = np.where(target_valid)[0]
    snapped_valid_targets = snap_to_nearest_nodes(
        target_lons[target_valid],
        target_lats[target_valid],
        node_lons_arr,
        node_lats_arr,
        routable_osm_ids,
        tree,
        ecef_transformer,
        geod,
    )
    target_node_map: list[int | None] = [None] * len(target_ids)
    for idx_pos, t_idx in enumerate(valid_target_idxs):
        target_node_map[t_idx] = int(snapped_valid_targets[idx_pos])

    best_dist = [float("inf")] * num_nodes
    depot_node_set = sorted(set(int(x) for x in snapped_depots))

    if not has_restrictions:
        heap: list[tuple[float, int]] = []
        for dn in depot_node_set:
            best_dist[dn] = 0.0
            heap.append((0.0, dn))
        heapq.heapify(heap)

        while heap:
            d, u = heapq.heappop(heap)
            if d > max_dist_m:
                break
            if d > best_dist[u]:
                continue
            for e_idx in out_edges[u]:
                v = edge_v[e_idx]
                nd = d + edge_w[e_idx]
                if nd <= max_dist_m and nd < best_dist[v]:
                    best_dist[v] = nd
                    heapq.heappush(heap, (nd, v))
    else:
        can_uturn = [
            len(neighbors[i]) >= 3
            or node_tags.get(routable_osm_ids[i], {}).get("highway", "").strip().lower()
            in {"turning_circle", "turning_loop", "mini_roundabout"}
            for i in range(num_nodes)
        ]
        state_dist: dict[tuple[int, int, int], float] = {}
        heap_r: list[tuple[float, int, int, int]] = []
        for dn in depot_node_set:
            best_dist[dn] = 0.0
            key = (dn, -1, 0)
            state_dist[key] = 0.0
            heap_r.append((0.0, dn, -1, 0))
        heapq.heapify(heap_r)

        while heap_r:
            d, u, prev_u, tstate = heapq.heappop(heap_r)
            if d > max_dist_m:
                break
            if d > state_dist.get((u, prev_u, tstate), float("inf")):
                continue
            for e_idx in out_edges[u]:
                v = edge_v[e_idx]
                if v == prev_u:
                    continue
                nd = d + edge_w[e_idx]
                if nd > max_dist_m:
                    continue
                cur = tstate
                while cur != 0 and e_idx not in trie_children[cur]:
                    cur = trie_fail[cur]
                nt = trie_children[cur].get(e_idx, 0)
                if trie_forbidden[nt]:
                    continue
                nprev = -1 if can_uturn[v] else u
                nkey = (v, nprev, nt)
                if nd < state_dist.get(nkey, float("inf")):
                    state_dist[nkey] = nd
                    if nd < best_dist[v]:
                        best_dist[v] = nd
                    heapq.heappush(heap_r, (nd, v, nprev, nt))

    answer: dict[str, float | int | None] = {}
    for tid, tnode in zip(target_ids, target_node_map):
        if tnode is None:
            answer[tid] = None
        else:
            d = best_dist[tnode]
            if math.isfinite(d) and d <= max_dist_m:
                answer[tid] = int(round(d)) if decimals == 0 else round(d, decimals)
            else:
                answer[tid] = None

    with open("answer.json", "w", encoding="utf-8") as f:
        json.dump(answer, f, indent=2)


if __name__ == "__main__":
    main()
```
"""RQ2 Family N Active Non-Oracle Tool: OSM Legal Directed Road & Turn-Expanded Graph Builder.

Implements ONLY Knowledge Capsule K_N:
  - `build <input_osm_or_gpkg> <out_dir> --profile {drive,bike,walk} [--restrictions <layer_or_csv>]`
  - Reads either an OSM XML file (`.osm`, with `<node>`, `<way>`, `<relation>` turn restrictions)
    or a GeoPackage (`.gpkg`, layer `ways` + optional `--restrictions` layer/CSV).
  - Applies exact profile-specific highway allowlists & restricted-access filters
    (drive explicitly excludes `busway` and `access`/`motor_vehicle`/`motorcar` in
    `{no, private, military, customers}`).
  - Enforces OSM directionality (`oneway=yes/true/1`, `oneway=-1/reverse`, `oneway=no`,
    and `junction=roundabout/circular` implied forward unless `oneway=no`).
  - Connects ways strictly at shared OSM node IDs (or shared exact vertices in GPKG),
    never planar-noding bridges/tunnels without a shared node.
  - Computes exact physical edge lengths in metres.
  - When turn restrictions (`type=restriction`, node-via `no_*` and `only_*`) are present,
    outputs `restrictions_parsed.csv` and the edge-expanded `turn_graph.csv` with illegal
    transitions removed.

DOES NOT DO (O2 non-oracle contract):
  - Does NOT snap depots/origins/targets to nodes.
  - Does NOT run Dijkstra or shortest-path routing.
  - Does NOT apply distance thresholds or produce `null` reachability outputs.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pyproj

DRIVABLE_HIGHWAYS = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "living_street", "service",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}
NON_DRIVABLE_HIGHWAYS = {
    "footway", "path", "cycleway", "steps", "pedestrian", "track", "bridleway",
    "corridor", "platform", "construction", "proposed", "busway", "elevator", "raceway",
}
WALKABLE_EXCLUDED = {"motorway", "motorway_link", "trunk", "trunk_link", "construction", "proposed", "busway", "raceway"}
BIKE_EXCLUDED = {"motorway", "motorway_link", "trunk", "trunk_link", "steps", "construction", "proposed", "busway", "raceway"}
RESTRICTED_ACCESS = {"no", "private", "military", "customers"}

GEOD = pyproj.Geod(ellps="WGS84")


def _parse_other_tags(raw: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw or not isinstance(raw, str):
        return out
    for k, v in re.findall(r'"([^"]+)"=>"([^"]*)"', raw):
        out[k.strip().lower()] = v.strip().lower()
    return out


def _is_routable(tags: dict[str, str], profile: str) -> tuple[bool, str]:
    hw = tags.get("highway", "").strip().lower()
    if not hw:
        return False, "missing_highway"
    if profile == "drive":
        if hw in NON_DRIVABLE_HIGHWAYS or hw not in DRIVABLE_HIGHWAYS:
            return False, f"highway:{hw}"
        for k in ("access", "motor_vehicle", "motorcar"):
            if tags.get(k, "").strip().lower() in RESTRICTED_ACCESS:
                return False, f"{k}:{tags[k]}"
        return True, "ok"
    if profile == "walk":
        if hw in WALKABLE_EXCLUDED:
            return False, f"highway:{hw}"
        if tags.get("foot", "").strip().lower() in ("no", "private"):
            return False, "foot:no"
        if tags.get("access", "").strip().lower() in RESTRICTED_ACCESS and tags.get("foot", "").strip().lower() not in ("yes", "designated", "permissive"):
            return False, f"access:{tags['access']}"
        return True, "ok"
    if profile == "bike":
        if hw in BIKE_EXCLUDED:
            return False, f"highway:{hw}"
        if tags.get("bicycle", "").strip().lower() in ("no", "private"):
            return False, "bicycle:no"
        if tags.get("access", "").strip().lower() in RESTRICTED_ACCESS and tags.get("bicycle", "").strip().lower() not in ("yes", "designated", "permissive"):
            return False, f"access:{tags['access']}"
        return True, "ok"
    raise ValueError(f"Unknown routing profile: {profile!r}")


def _direction_mode(tags: dict[str, str], profile: str) -> str:
    """Return 'forward', 'backward', or 'both' per K_N."""
    if profile == "walk":
        return "both"
    ow = tags.get("oneway", "").strip().lower()
    junc = tags.get("junction", "").strip().lower()
    if ow in ("yes", "true", "1"):
        return "forward"
    if ow in ("-1", "reverse"):
        return "backward"
    if ow == "no":
        return "both"
    if junc in ("roundabout", "circular"):
        return "forward"
    return "both"


def _seg_len_m(x1: float, y1: float, x2: float, y2: float, is_geographic: bool) -> float:
    if is_geographic:
        _, _, dist = GEOD.inv(x1, y1, x2, y2)
        return float(dist)
    return math.hypot(x2 - x1, y2 - y1)


def _load_osm_xml(osm_path: Path):
    nodes: dict[str, tuple[float, float]] = {}
    ways: list[tuple[str, list[str], dict[str, str]]] = []
    restrictions: list[dict] = []

    tree = ET.parse(osm_path)
    root = tree.getroot()
    for elem in root:
        if elem.tag == "node":
            nid = str(elem.attrib["id"])
            nodes[nid] = (float(elem.attrib["lon"]), float(elem.attrib["lat"]))
        elif elem.tag == "way":
            wid = str(elem.attrib["id"])
            nds = [str(c.attrib["ref"]) for c in elem if c.tag == "nd"]
            tags = {c.attrib["k"].strip().lower(): c.attrib["v"].strip().lower() for c in elem if c.tag == "tag"}
            ways.append((wid, nds, tags))
        elif elem.tag == "relation":
            rid = str(elem.attrib["id"])
            tags = {c.attrib["k"].strip().lower(): c.attrib["v"].strip().lower() for c in elem if c.tag == "tag"}
            if tags.get("type") != "restriction":
                continue
            rval = tags.get("restriction") or tags.get("restriction:motorcar") or tags.get("restriction:motor_vehicle") or ""
            if not (rval.startswith("no_") or rval.startswith("only_")):
                continue
            kind = "no" if rval.startswith("no_") else "only"
            from_ways, via_nodes, via_ways, to_ways = [], [], [], []
            for m in elem:
                if m.tag != "member":
                    continue
                role = m.attrib.get("role", "")
                mtype = m.attrib.get("type", "")
                ref = str(m.attrib.get("ref", ""))
                if role == "from" and mtype == "way":
                    from_ways.append(ref)
                elif role == "to" and mtype == "way":
                    to_ways.append(ref)
                elif role == "via" and mtype == "node":
                    via_nodes.append(ref)
                elif role == "via" and mtype == "way":
                    via_ways.append(ref)
            if len(from_ways) == 1 and len(to_ways) == 1 and len(via_nodes) == 1 and not via_ways:
                restrictions.append({
                    "relation_id": rid,
                    "kind": kind,
                    "restriction": rval,
                    "from_way": from_ways[0],
                    "via_node": via_nodes[0],
                    "to_way": to_ways[0],
                })
    return nodes, ways, restrictions, "EPSG:4326", True


def _load_gpkg(gpkg_path: Path, layer: str | None, restrictions_arg: str | None):
    import geopandas as gpd
    import shapely

    gdf = gpd.read_file(gpkg_path, layer=layer) if layer else gpd.read_file(gpkg_path)
    if "highway" not in gdf.columns:
        raise ValueError(f"GeoPackage {gpkg_path} missing required 'highway' column (cols={list(gdf.columns)})")
    crs_str = str(gdf.crs) if gdf.crs else "EPSG:4326"
    is_geo = bool(gdf.crs.is_geographic) if gdf.crs else True

    node_id_by_xy: dict[tuple[int, int], str] = {}
    nodes: dict[str, tuple[float, float]] = {}
    ways: list[tuple[str, list[str], dict[str, str]]] = []

    def _get_nid(x: float, y: float) -> str:
        scale = 1_000_000 if is_geo else 100
        key = (round(x * scale), round(y * scale))
        nid = node_id_by_xy.get(key)
        if nid is None:
            nid = f"N{len(nodes)}"
            node_id_by_xy[key] = nid
            nodes[nid] = (x, y)
        return nid

    for idx, row in gdf.iterrows():
        tags = _parse_other_tags(row.get("other_tags") if "other_tags" in gdf.columns else None)
        for col in ("highway", "oneway", "access", "motor_vehicle", "motorcar", "foot", "bicycle", "junction", "layer"):
            if col in gdf.columns:
                val = row[col]
                if val is not None and str(val).strip() and str(val).lower() != "nan":
                    tags[col] = str(val).strip().lower()
        wid = str(row["osm_id"]) if "osm_id" in gdf.columns and row["osm_id"] is not None else f"W{idx}"
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        lines = [geom] if geom.geom_type == "LineString" else list(shapely.get_parts(geom))
        for part_i, ln in enumerate(lines):
            if ln.geom_type != "LineString":
                continue
            coords = list(ln.coords)
            if len(coords) < 2:
                continue
            nds = [_get_nid(float(c[0]), float(c[1])) for c in coords]
            ways.append((wid if part_i == 0 else f"{wid}_{part_i}", nds, tags))

    restrictions: list[dict] = []
    if restrictions_arg:
        rp = Path(restrictions_arg)
        if rp.exists() and rp.suffix.lower() == ".csv":
            with rp.open(encoding="utf-8") as fh:
                for rec in csv.DictReader(fh):
                    restrictions.append({
                        "relation_id": str(rec.get("relation_id", "")),
                        "kind": str(rec["kind"]).strip().lower(),
                        "restriction": str(rec.get("restriction", rec["kind"])),
                        "from_way": str(rec["from_way"]),
                        "via_node": str(rec["via_node"]),
                        "to_way": str(rec["to_way"]),
                    })
        else:
            rgdf = gpd.read_file(gpkg_path, layer=restrictions_arg)
            for _, rec in rgdf.iterrows():
                restrictions.append({
                    "relation_id": str(rec.get("relation_id", "")),
                    "kind": str(rec["kind"]).strip().lower(),
                    "restriction": str(rec.get("restriction", rec["kind"])),
                    "from_way": str(rec["from_way"]),
                    "via_node": str(rec["via_node"]),
                    "to_way": str(rec["to_way"]),
                })
    return nodes, ways, restrictions, crs_str, is_geo


def build_graph(
    input_path: str,
    out_dir: str,
    *,
    profile: str = "drive",
    layer: str | None = None,
    restrictions_arg: str | None = None,
) -> dict[str, int]:
    inp = Path(input_path)
    out = Path(out_dir)
    if not inp.exists():
        raise ValueError(f"Input file not found: {inp}")
    out.mkdir(parents=True, exist_ok=True)

    suf = inp.suffix.lower()
    if suf in (".osm", ".xml"):
        nodes, ways, restrictions, crs_str, is_geo = _load_osm_xml(inp)
    elif suf in (".gpkg", ".geojson", ".fgb", ".shp"):
        nodes, ways, restrictions, crs_str, is_geo = _load_gpkg(inp, layer, restrictions_arg)
    else:
        raise ValueError(f"Unsupported input format {suf!r}; expected .osm/.xml or .gpkg/.geojson")

    excl_counts: dict[str, int] = defaultdict(int)
    dir_counts: dict[str, int] = defaultdict(int)
    used_nodes: set[str] = set()
    edges: list[dict] = []

    for wid, nds, tags in ways:
        ok, reason = _is_routable(tags, profile)
        if not ok:
            excl_counts[reason.split(":")[0]] += 1
            continue
        mode = _direction_mode(tags, profile)
        dir_counts[mode] += 1
        if tags.get("junction") in ("roundabout", "circular") and tags.get("oneway") != "no" and profile != "walk":
            dir_counts["roundabout_implied_oneway"] += 1

        for i in range(len(nds) - 1):
            u, v = nds[i], nds[i + 1]
            if u not in nodes or v not in nodes or u == v:
                continue
            x1, y1 = nodes[u]
            x2, y2 = nodes[v]
            length_m = _seg_len_m(x1, y1, x2, y2, is_geo)
            used_nodes.add(u)
            used_nodes.add(v)
            if mode in ("forward", "both"):
                edges.append({
                    "edge_id": len(edges),
                    "u": u,
                    "v": v,
                    "way_id": wid,
                    "length_m": round(length_m, 3),
                    "highway": tags.get("highway", ""),
                    "direction": mode,
                })
            if mode in ("backward", "both"):
                edges.append({
                    "edge_id": len(edges),
                    "u": v,
                    "v": u,
                    "way_id": wid,
                    "length_m": round(length_m, 3),
                    "highway": tags.get("highway", ""),
                    "direction": mode,
                })

    with (out / "nodes.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["node_id", "x", "y", "crs"])
        for nid in sorted(used_nodes):
            x, y = nodes[nid]
            w.writerow([nid, f"{x:.7f}", f"{y:.7f}", crs_str])

    with (out / "edges.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["edge_id", "u", "v", "way_id", "length_m", "highway", "direction"])
        w.writeheader()
        w.writerows(edges)

    # Build edge-expanded turn graph whenever turn restrictions are present (for drive/bike)
    n_turn_edges = 0
    n_blocked = 0
    if restrictions and profile == "drive":
        with (out / "restrictions_parsed.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["relation_id", "kind", "restriction", "from_way", "via_node", "to_way"])
            w.writeheader()
            w.writerows(restrictions)

        forbid_triples: set[tuple[str, str, str]] = set()
        only_map: dict[tuple[str, str], set[str]] = defaultdict(set)
        for r in restrictions:
            if r["kind"] == "no":
                forbid_triples.add((r["from_way"], r["via_node"], r["to_way"]))
            elif r["kind"] == "only":
                only_map[(r["from_way"], r["via_node"])].add(r["to_way"])

        out_by_node: dict[str, list[dict]] = defaultdict(list)
        for e in edges:
            out_by_node[e["u"]].append(e)

        with (out / "turn_graph.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["from_edge", "to_edge", "via_node", "cost_m"])
            for e1 in edges:
                via = e1["v"]
                fw = e1["way_id"]
                allowed_only = only_map.get((fw, via))
                for e2 in out_by_node.get(via, ()):
                    tw = e2["way_id"]
                    if allowed_only is not None and tw not in allowed_only:
                        n_blocked += 1
                        continue
                    if (fw, via, tw) in forbid_triples:
                        n_blocked += 1
                        continue
                    w.writerow([e1["edge_id"], e2["edge_id"], via, e2["length_m"]])
                    n_turn_edges += 1

    print(
        f"OSM_GRAPH profile={profile} crs={crs_str} | nodes={len(used_nodes)} edges={len(edges)} | "
        f"excluded={dict(excl_counts)} | directions={dict(dir_counts)} | "
        f"restrictions={len(restrictions)} turn_edges={n_turn_edges} blocked_turns={n_blocked}"
    )
    return {
        "nodes": len(used_nodes),
        "edges": len(edges),
        "restrictions": len(restrictions),
        "turn_edges": n_turn_edges,
        "blocked_turns": n_blocked,
    }


def _run_selftest(data_dir: str) -> None:
    sample_osm = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6">
  <node id="1" lat="48.2000" lon="16.3700"/>
  <node id="2" lat="48.2000" lon="16.3710"/>
  <node id="3" lat="48.2010" lon="16.3710"/>
  <node id="4" lat="48.2000" lon="16.3720"/>
  <way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>
  <way id="11"><nd ref="2"/><nd ref="3"/><tag k="highway" v="residential"/></way>
  <way id="12"><nd ref="2"/><nd ref="4"/><tag k="highway" v="residential"/></way>
  <way id="13"><nd ref="1"/><nd ref="3"/><tag k="highway" v="busway"/></way>
  <relation id="99">
    <member type="way" ref="10" role="from"/>
    <member type="node" ref="2" role="via"/>
    <member type="way" ref="11" role="to"/>
    <tag k="type" v="restriction"/><tag k="restriction" v="no_left_turn"/>
  </relation>
</osm>
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mini.osm"
        p.write_text(sample_osm, encoding="utf-8")
        st = build_graph(str(p), str(Path(td) / "out"), profile="drive")
        assert st["edges"] == 5 and st["restrictions"] == 1 and st["blocked_turns"] == 1, f"Unexpected {st}"
        print(f"SELFTEST OK: {st} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build legal OSM directed & turn-expanded graph CSV tables.")
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_b = sub.add_parser("build", help="Build nodes.csv, edges.csv, and (if restrictions present) turn_graph.csv")
    p_b.add_argument("input_path", help="Path to .osm/.xml or .gpkg/.geojson road network")
    p_b.add_argument("out_dir", help="Output directory for CSV tables")
    p_b.add_argument("--profile", default="drive", choices=["drive", "bike", "walk"])
    p_b.add_argument("--layer", default=None, help="Optional layer name for GeoPackage input")
    p_b.add_argument("--restrictions", default=None, help="Optional restrictions CSV path or GPKG layer name")

    args = ap.parse_args()
    try:
        if args.selftest is not None:
            _run_selftest(args.selftest)
            return
        if args.cmd == "build":
            build_graph(
                args.input_path,
                args.out_dir,
                profile=args.profile,
                layer=args.layer,
                restrictions_arg=args.restrictions,
            )
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

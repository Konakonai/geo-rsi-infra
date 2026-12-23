#!/usr/bin/env python3
"""Preprocess OpenStreetMap road data (.osm or .gpkg) into directed motor-vehicle graph CSVs."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

EARTH_RADIUS_M = 6371008.8

BASE_HIGHWAYS = frozenset(
    {
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "unclassified",
        "residential",
        "living_street",
        "service",
    }
)
DRIVABLE_HIGHWAYS = BASE_HIGHWAYS | frozenset(f"{h}_link" for h in BASE_HIGHWAYS)
RESTRICTED_ACCESS = frozenset({"no", "private", "military", "customers"})
ONEWAY_FORWARD = frozenset({"yes", "true", "1"})
ONEWAY_REVERSE = frozenset({"-1", "reverse"})
ROUNDABOUT_JUNCTIONS = frozenset({"roundabout", "circular"})


def normalize_tag(value: object) -> str:
    """Trim whitespace and lowercase a tag value; return empty string for missing/NaN values."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip().lower()


def is_drivable_motor_way(tags: Dict[str, str]) -> Tuple[bool, str]:
    """Return (keep, normalized_highway) based on highway class and access restriction rules."""
    highway = normalize_tag(tags.get("highway"))
    if highway not in DRIVABLE_HIGHWAYS:
        return False, ""
    for key in ("access", "motor_vehicle", "motorcar"):
        if normalize_tag(tags.get(key)) in RESTRICTED_ACCESS:
            return False, ""
    return True, highway


def resolve_directionality(tags: Dict[str, str]) -> Tuple[bool, bool]:
    """Return (allow_forward, allow_reverse) from oneway and junction tags."""
    oneway = normalize_tag(tags.get("oneway"))
    junction = normalize_tag(tags.get("junction"))

    if oneway in ONEWAY_FORWARD:
        return True, False
    if oneway in ONEWAY_REVERSE:
        return False, True
    if oneway == "no":
        return True, True
    if junction in ROUNDABOUT_JUNCTIONS:
        return True, False
    return True, True


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute geodesic distance in metres between two WGS84 (lon, lat) points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


WayRecord = Tuple[str, str, bool, bool, List[str]]


def parse_osm_xml(input_path: Path) -> Tuple[Dict[str, Tuple[float, float]], List[WayRecord]]:
    """Stream-parse an .osm XML file into node coordinates and retained motor-vehicle ways."""
    nodes: Dict[str, Tuple[float, float]] = {}
    retained_ways: List[WayRecord] = []

    try:
        context = ET.iterparse(str(input_path), events=("end",))
        for _, elem in context:
            tag = elem.tag
            if tag == "node":
                node_id = elem.attrib.get("id")
                lat_str = elem.attrib.get("lat")
                lon_str = elem.attrib.get("lon")
                if node_id is not None and lat_str is not None and lon_str is not None:
                    nodes[node_id] = (float(lon_str), float(lat_str))
                elem.clear()
            elif tag == "way":
                way_id = elem.attrib.get("id", "")
                nd_refs: List[str] = []
                tags: Dict[str, str] = {}
                for child in elem:
                    if child.tag == "nd":
                        ref = child.attrib.get("ref")
                        if ref is not None:
                            nd_refs.append(ref)
                    elif child.tag == "tag":
                        k = child.attrib.get("k")
                        v = child.attrib.get("v")
                        if k is not None and v is not None:
                            tags[k] = v
                keep, highway = is_drivable_motor_way(tags)
                if keep and len(nd_refs) >= 2:
                    allow_fwd, allow_rev = resolve_directionality(tags)
                    retained_ways.append((way_id, highway, allow_fwd, allow_rev, nd_refs))
                elem.clear()
    except (ET.ParseError, OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to parse OSM XML '{input_path}': {exc}") from exc

    return nodes, retained_ways


def _extract_linestrings(geom: object) -> Iterable[Sequence[Tuple[float, ...]]]:
    """Yield coordinate sequences from LineString or MultiLineString geometries."""
    if geom is None or getattr(geom, "is_empty", True):
        return
    geom_type = getattr(geom, "geom_type", "")
    if geom_type == "LineString":
        yield list(geom.coords)
    elif geom_type == "MultiLineString":
        for part in geom.geoms:
            if not part.is_empty:
                yield list(part.coords)


def parse_gpkg(input_path: Path) -> Tuple[Dict[str, Tuple[float, float]], List[WayRecord]]:
    """Read a .gpkg road dataset in WGS84 into synthesized vertex nodes and retained ways."""
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise RuntimeError("geopandas is required to read .gpkg inputs") from exc

    try:
        gdf = gpd.read_file(str(input_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read GeoPackage '{input_path}': {exc}") from exc

    if gdf.crs is not None:
        try:
            if gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs(epsg=4326)
        except Exception as exc:
            raise RuntimeError(f"Failed to reproject GeoPackage to EPSG:4326: {exc}") from exc

    coord_to_node_id: Dict[Tuple[float, float], str] = {}
    nodes: Dict[str, Tuple[float, float]] = {}
    retained_ways: List[WayRecord] = []
    next_node_num = 1

    tag_cols = ("highway", "access", "motor_vehicle", "motorcar", "oneway", "junction")
    id_col: Optional[str] = None
    for candidate in ("osm_id", "way_id", "id"):
        if candidate in gdf.columns:
            id_col = candidate
            break

    for idx, row in gdf.iterrows():
        tags = {col: normalize_tag(row[col]) for col in tag_cols if col in gdf.columns}
        keep, highway = is_drivable_motor_way(tags)
        if not keep:
            continue

        allow_fwd, allow_rev = resolve_directionality(tags)
        raw_way_id = row[id_col] if id_col is not None else idx
        way_id = "" if raw_way_id is None else str(raw_way_id)

        for coords in _extract_linestrings(row.geometry):
            nd_refs: List[str] = []
            for pt in coords:
                key = (round(float(pt[0]), 7), round(float(pt[1]), 7))
                node_id = coord_to_node_id.get(key)
                if node_id is None:
                    node_id = str(next_node_num)
                    next_node_num += 1
                    coord_to_node_id[key] = node_id
                    nodes[node_id] = key
                nd_refs.append(node_id)
            if len(nd_refs) >= 2:
                retained_ways.append((way_id, highway, allow_fwd, allow_rev, nd_refs))

    return nodes, retained_ways


def build_and_write_graph(
    nodes: Dict[str, Tuple[float, float]],
    retained_ways: List[WayRecord],
    output_dir: Path,
) -> Tuple[int, int]:
    """Emit directed edges and routable nodes to CSV tables in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    edges_path = output_dir / "edges.csv"
    nodes_path = output_dir / "nodes.csv"

    routable_nodes: Set[str] = set()
    edge_count = 0

    with edges_path.open("w", encoding="utf-8", newline="") as ef:
        writer = csv.writer(ef)
        writer.writerow(["u", "v", "length_m", "way_id", "highway"])
        for way_id, highway, allow_fwd, allow_rev, nd_refs in retained_ways:
            for u, v in zip(nd_refs, nd_refs[1:]):
                if u == v or u not in nodes or v not in nodes:
                    continue
                lon1, lat1 = nodes[u]
                lon2, lat2 = nodes[v]
                length_str = f"{haversine_m(lon1, lat1, lon2, lat2):.6f}"
                if allow_fwd:
                    writer.writerow([u, v, length_str, way_id, highway])
                    routable_nodes.add(u)
                    routable_nodes.add(v)
                    edge_count += 1
                if allow_rev:
                    writer.writerow([v, u, length_str, way_id, highway])
                    routable_nodes.add(u)
                    routable_nodes.add(v)
                    edge_count += 1

    sorted_node_ids = sorted(
        routable_nodes,
        key=lambda nid: (0, int(nid)) if nid.lstrip("-").isdigit() else (1, nid),
    )
    with nodes_path.open("w", encoding="utf-8", newline="") as nf:
        writer = csv.writer(nf)
        writer.writerow(["node_id", "lon", "lat"])
        for nid in sorted_node_ids:
            lon, lat = nodes[nid]
            writer.writerow([nid, f"{lon:.7f}", f"{lat:.7f}"])

    return len(sorted_node_ids), edge_count


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess an OSM (.osm) or GeoPackage (.gpkg) road dataset into directed motor-vehicle CSV tables."
    )
    parser.add_argument("input_path", help="Path to input .osm or .gpkg road file.")
    parser.add_argument("output_dir", help="Directory where nodes.csv and edges.csv will be written.")
    args = parser.parse_args(argv)

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    if not input_path.exists() or not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1
    if not os.access(input_path, os.R_OK):
        print(f"Error: input file is not readable: {input_path}", file=sys.stderr)
        return 1

    ext = input_path.suffix.lower()
    try:
        if ext == ".osm":
            nodes, retained_ways = parse_osm_xml(input_path)
        elif ext == ".gpkg":
            nodes, retained_ways = parse_gpkg(input_path)
        else:
            print(f"Error: unsupported file extension '{ext}' (expected .osm or .gpkg)", file=sys.stderr)
            return 1

        build_and_write_graph(nodes, retained_ways, output_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

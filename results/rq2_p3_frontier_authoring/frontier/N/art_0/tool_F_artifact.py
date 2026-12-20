#!/usr/bin/env python3
"""Preprocess OpenStreetMap road networks (.osm or .gpkg) into directed CSV tables.

Writes `nodes.csv` (routable nodes only) and `edges.csv` (directed legal
motor-vehicle segments with haversine lengths in metres) to the output directory.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

EARTH_RADIUS_M = 6371008.8

BASE_DRIVABLE_HIGHWAYS: Set[str] = {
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

DRIVABLE_HIGHWAYS: Set[str] = BASE_DRIVABLE_HIGHWAYS | {
    f"{cls}_link" for cls in BASE_DRIVABLE_HIGHWAYS
}

ACCESS_TAG_KEYS: Tuple[str, ...] = ("access", "motor_vehicle", "motorcar")

FORBIDDEN_ACCESS_VALUES: Set[str] = {
    "no",
    "private",
    "military",
    "customers",
}

ONEWAY_FORWARD_VALUES: Set[str] = {"yes", "true", "1"}
ONEWAY_REVERSE_VALUES: Set[str] = {"-1", "reverse"}
ROUNDABOUT_JUNCTION_VALUES: Set[str] = {"roundabout", "circular"}

OTHER_TAGS_RE = re.compile(r'"([^"]+)"=>"([^"]*)"')


def normalize_tag(value: Optional[str]) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def is_legal_motor_vehicle_way(tags: Dict[str, str]) -> bool:
    highway = normalize_tag(tags.get("highway"))
    if highway not in DRIVABLE_HIGHWAYS:
        return False
    for key in ACCESS_TAG_KEYS:
        if normalize_tag(tags.get(key)) in FORBIDDEN_ACCESS_VALUES:
            return False
    return True


def classify_directionality(tags: Dict[str, str]) -> str:
    """Return 'forward', 'reverse', or 'bidirectional' per motor-vehicle rules."""
    oneway = normalize_tag(tags.get("oneway"))
    if oneway in ONEWAY_FORWARD_VALUES:
        return "forward"
    if oneway in ONEWAY_REVERSE_VALUES:
        return "reverse"
    if oneway == "no":
        return "bidirectional"
    junction = normalize_tag(tags.get("junction"))
    if junction in ROUNDABOUT_JUNCTION_VALUES:
        return "forward"
    return "bidirectional"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlam = math.radians(lon2 - lon1)
    sin_dphi = math.sin(dphi * 0.5)
    sin_dlam = math.sin(dlam * 0.5)
    a = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlam * sin_dlam
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def parse_osm_xml(
    osm_path: Path,
) -> Tuple[Dict[int, Tuple[float, float]], List[Tuple[int, str, str, List[int]]]]:
    """Stream-parse an .osm XML file into node coordinates and retained ways."""
    node_coords: Dict[int, Tuple[float, float]] = {}
    retained_ways: List[Tuple[int, str, str, List[int]]] = []

    try:
        context = ET.iterparse(str(osm_path), events=("end",))
        for _event, elem in context:
            lname = _local_tag(elem.tag)
            if lname == "node":
                nid_str = elem.attrib.get("id")
                lat_str = elem.attrib.get("lat")
                lon_str = elem.attrib.get("lon")
                if nid_str is not None and lat_str is not None and lon_str is not None:
                    node_coords[int(nid_str)] = (float(lat_str), float(lon_str))
                elem.clear()
            elif lname == "way":
                tags: Dict[str, str] = {}
                nd_refs: List[int] = []
                for child in elem:
                    clname = _local_tag(child.tag)
                    if clname == "nd":
                        ref = child.attrib.get("ref")
                        if ref is not None:
                            nd_refs.append(int(ref))
                    elif clname == "tag":
                        k = child.attrib.get("k")
                        v = child.attrib.get("v")
                        if k is not None and v is not None:
                            tags[k] = v
                if len(nd_refs) >= 2 and is_legal_motor_vehicle_way(tags):
                    way_id = int(elem.attrib.get("id", "0"))
                    highway = normalize_tag(tags.get("highway"))
                    direction = classify_directionality(tags)
                    retained_ways.append((way_id, highway, direction, nd_refs))
                elem.clear()
            elif lname == "relation":
                elem.clear()
    except (ET.ParseError, ValueError, OSError) as exc:
        raise RuntimeError(f"Failed to parse OSM XML '{osm_path}': {exc}") from exc

    return node_coords, retained_ways


def _parse_other_tags(raw: Optional[str]) -> Dict[str, str]:
    if not raw or not isinstance(raw, str):
        return {}
    return {k: v for k, v in OTHER_TAGS_RE.findall(raw)}


def _extract_linestrings(geom) -> Iterable[Sequence[Tuple[float, float]]]:
    gtype = getattr(geom, "geom_type", None)
    if gtype == "LineString":
        yield list(geom.coords)
    elif gtype == "MultiLineString":
        for part in geom.geoms:
            yield list(part.coords)


def parse_gpkg(
    gpkg_path: Path,
) -> Tuple[Dict[int, Tuple[float, float]], List[Tuple[int, str, str, List[int]]]]:
    """Parse a GeoPackage (.gpkg) road layer into node coordinates and retained ways."""
    try:
        import geopandas as gpd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Reading .gpkg files requires geopandas (and pyogrio/fiona) to be installed."
        ) from exc

    try:
        gdf = gpd.read_file(str(gpkg_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read GeoPackage '{gpkg_path}': {exc}") from exc

    if gdf.crs is not None and not gdf.crs.is_geographic:
        gdf = gdf.to_crs(epsg=4326)

    coord_to_id: Dict[Tuple[float, float], int] = {}
    node_coords: Dict[int, Tuple[float, float]] = {}
    retained_ways: List[Tuple[int, str, str, List[int]]] = []
    next_node_id = 1

    tag_fields = ("highway", "access", "motor_vehicle", "motorcar", "oneway", "junction")
    columns = set(gdf.columns)

    for idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        tags: Dict[str, str] = {}
        if "other_tags" in columns and row["other_tags"] is not None:
            tags.update(_parse_other_tags(str(row["other_tags"])))
        for field in tag_fields:
            if field in columns:
                val = row[field]
                if val is not None and str(val).strip() != "" and str(val).lower() != "nan":
                    tags[field] = str(val)

        if not is_legal_motor_vehicle_way(tags):
            continue

        highway = normalize_tag(tags.get("highway"))
        direction = classify_directionality(tags)
        raw_id = row["osm_id"] if "osm_id" in columns and row["osm_id"] is not None else idx
        try:
            way_id = int(raw_id)
        except (ValueError, TypeError):
            way_id = int(idx) + 1

        for coords in _extract_linestrings(geom):
            if len(coords) < 2:
                continue
            nd_refs: List[int] = []
            for pt in coords:
                lon, lat = float(pt[0]), float(pt[1])
                key = (round(lon, 7), round(lat, 7))
                nid = coord_to_id.get(key)
                if nid is None:
                    nid = next_node_id
                    next_node_id += 1
                    coord_to_id[key] = nid
                    node_coords[nid] = (lat, lon)
                nd_refs.append(nid)
            retained_ways.append((way_id, highway, direction, nd_refs))

    return node_coords, retained_ways


def build_and_write_graph(
    node_coords: Dict[int, Tuple[float, float]],
    retained_ways: List[Tuple[int, str, str, List[int]]],
    output_dir: Path,
) -> Tuple[int, int, int]:
    """Build directed edges and write nodes.csv and edges.csv into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes_csv = output_dir / "nodes.csv"
    edges_csv = output_dir / "edges.csv"

    routable_nodes: Set[int] = set()
    edge_count = 0

    with edges_csv.open("w", newline="", encoding="utf-8") as ef:
        writer = csv.writer(ef)
        writer.writerow(["u", "v", "length_m", "way_id", "highway", "direction"])

        for way_id, highway, direction, nd_refs in retained_ways:
            for i in range(len(nd_refs) - 1):
                u = nd_refs[i]
                v = nd_refs[i + 1]
                if u == v:
                    continue
                coord_u = node_coords.get(u)
                coord_v = node_coords.get(v)
                if coord_u is None or coord_v is None:
                    continue
                length_m = haversine_m(coord_u[0], coord_u[1], coord_v[0], coord_v[1])
                length_str = f"{length_m:.6f}"

                if direction == "forward":
                    writer.writerow([u, v, length_str, way_id, highway, direction])
                    routable_nodes.add(u)
                    routable_nodes.add(v)
                    edge_count += 1
                elif direction == "reverse":
                    writer.writerow([v, u, length_str, way_id, highway, direction])
                    routable_nodes.add(u)
                    routable_nodes.add(v)
                    edge_count += 1
                else:
                    writer.writerow([u, v, length_str, way_id, highway, direction])
                    writer.writerow([v, u, length_str, way_id, highway, direction])
                    routable_nodes.add(u)
                    routable_nodes.add(v)
                    edge_count += 2

    with nodes_csv.open("w", newline="", encoding="utf-8") as nf:
        writer = csv.writer(nf)
        writer.writerow(["node_id", "lon", "lat"])
        for nid in sorted(routable_nodes):
            lat, lon = node_coords[nid]
            writer.writerow([nid, f"{lon:.7f}", f"{lat:.7f}"])

    return len(routable_nodes), edge_count, len(retained_ways)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess an OpenStreetMap road file (.osm or .gpkg) into directed "
            "legal motor-vehicle road-network CSV tables (nodes.csv, edges.csv)."
        )
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to input OpenStreetMap road file (.osm or .gpkg).",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where nodes.csv and edges.csv will be written.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    input_path: Path = args.input_file
    output_dir: Path = args.output_dir

    if not input_path.exists() or not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    suffix = input_path.suffix.lower()
    if suffix not in {".osm", ".gpkg"}:
        print(
            f"Error: unsupported input format '{input_path.suffix}'. Expected .osm or .gpkg.",
            file=sys.stderr,
        )
        return 1

    try:
        if suffix == ".osm":
            node_coords, retained_ways = parse_osm_xml(input_path)
        else:
            node_coords, retained_ways = parse_gpkg(input_path)
        n_nodes, n_edges, n_ways = build_and_write_graph(
            node_coords, retained_ways, output_dir
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Wrote {n_nodes} routable nodes and {n_edges} directed edges "
        f"from {n_ways} legal motor-vehicle ways to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Preprocess an OpenStreetMap road file (.osm or .gpkg) into directed
legal motor-vehicle road-network CSV tables (nodes.csv, edges.csv).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sqlite3
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

EARTH_RADIUS_M = 6371008.8

DRIVABLE_BASE_HIGHWAYS = frozenset({
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "living_street",
    "service",
})

RESTRICTED_ACCESS_VALUES = frozenset({
    "no",
    "private",
    "military",
    "customers",
})

ACCESS_TAG_KEYS = ("access", "motor_vehicle", "motorcar")
ONEWAY_FORWARD = frozenset({"yes", "true", "1"})
ONEWAY_REVERSE = frozenset({"-1", "reverse"})
ROUNDABOUT_JUNCTIONS = frozenset({"roundabout", "circular"})

HSTORE_PAIR_RE = re.compile(r'"([^"]+)"=>"([^"]*)"')


def is_drivable_highway(highway: str) -> bool:
    hw = highway.strip().lower()
    if hw in DRIVABLE_BASE_HIGHWAYS:
        return True
    if hw.endswith("_link") and hw[:-5] in DRIVABLE_BASE_HIGHWAYS:
        return True
    return False


def is_access_allowed(tags: Dict[str, str]) -> bool:
    for key in ACCESS_TAG_KEYS:
        val = tags.get(key, "").strip().lower()
        if val in RESTRICTED_ACCESS_VALUES:
            return False
    return True


def resolve_direction(tags: Dict[str, str]) -> str:
    oneway = tags.get("oneway", "").strip().lower()
    junction = tags.get("junction", "").strip().lower()
    if oneway in ONEWAY_FORWARD:
        return "forward"
    if oneway in ONEWAY_REVERSE:
        return "reverse"
    if oneway == "no":
        return "both"
    if junction in ROUNDABOUT_JUNCTIONS:
        return "forward"
    return "both"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    sin_dphi = math.sin(dphi * 0.5)
    sin_dlon = math.sin(dlambda * 0.5)
    a = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlon * sin_dlon
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def parse_osm_xml(
    osm_path: Path,
) -> Tuple[Dict[str, Tuple[float, float]], List[Tuple[str, str, float, str, str, str]]]:
    """Stream-parse an .osm XML file and return routable nodes and directed edges."""
    all_nodes: Dict[str, Tuple[float, float]] = {}
    accepted_ways: List[Tuple[str, str, str, List[str]]] = []

    root = None
    context = ET.iterparse(str(osm_path), events=("start", "end"))
    for event, elem in context:
        tag = _strip_ns(elem.tag)
        if event == "start":
            if root is None:
                root = elem
                if tag != "osm":
                    raise ValueError(f"Expected <osm> root element, got <{tag}>")
            continue

        if tag == "node":
            nid = elem.attrib.get("id")
            lat_s = elem.attrib.get("lat")
            lon_s = elem.attrib.get("lon")
            if nid is not None and lat_s is not None and lon_s is not None:
                all_nodes[nid] = (float(lat_s), float(lon_s))
            elem.clear()
            if root is not None:
                root.clear()
        elif tag == "way":
            way_id = elem.attrib.get("id", "")
            nd_refs: List[str] = []
            tags: Dict[str, str] = {}
            for child in elem:
                ctag = _strip_ns(child.tag)
                if ctag == "nd":
                    ref = child.attrib.get("ref")
                    if ref is not None:
                        nd_refs.append(ref)
                elif ctag == "tag":
                    k = child.attrib.get("k")
                    v = child.attrib.get("v")
                    if k is not None and v is not None:
                        tags[k] = v

            highway = tags.get("highway", "")
            if len(nd_refs) >= 2 and is_drivable_highway(highway) and is_access_allowed(tags):
                direction = resolve_direction(tags)
                accepted_ways.append((way_id, highway.strip().lower(), direction, nd_refs))

            elem.clear()
            if root is not None:
                root.clear()
        elif tag == "relation":
            elem.clear()
            if root is not None:
                root.clear()

    if root is None:
        raise ValueError("Empty or invalid OSM XML file")

    routable_nodes: Dict[str, Tuple[float, float]] = {}
    edges: List[Tuple[str, str, float, str, str, str]] = []

    for way_id, highway, direction, nd_refs in accepted_ways:
        for i in range(len(nd_refs) - 1):
            u = nd_refs[i]
            v = nd_refs[i + 1]
            if u == v:
                continue
            coord_u = all_nodes.get(u)
            coord_v = all_nodes.get(v)
            if coord_u is None or coord_v is None:
                continue
            dist = haversine_m(coord_u[0], coord_u[1], coord_v[0], coord_v[1])
            routable_nodes[u] = coord_u
            routable_nodes[v] = coord_v

            if direction == "forward":
                edges.append((u, v, dist, way_id, highway, "forward"))
            elif direction == "reverse":
                edges.append((v, u, dist, way_id, highway, "reverse"))
            else:
                edges.append((u, v, dist, way_id, highway, "both"))
                edges.append((v, u, dist, way_id, highway, "both"))

    return routable_nodes, edges


def _parse_wkb_lines(blob: bytes) -> List[List[Tuple[float, float]]]:
    """Parse GeoPackage Binary (GPKG) header + WKB LineString/MultiLineString."""
    if len(blob) < 8 or blob[0:2] != b"GP":
        raise ValueError("Invalid GeoPackage geometry binary header")
    flags = blob[3]
    envelope_indicator = (flags >> 1) & 0x07
    envelope_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    if envelope_indicator not in envelope_sizes:
        raise ValueError(f"Unsupported GeoPackage envelope indicator: {envelope_indicator}")
    offset = 8 + envelope_sizes[envelope_indicator]
    return _read_wkb_geom(blob, offset)[0]


def _read_wkb_geom(blob: bytes, offset: int) -> Tuple[List[List[Tuple[float, float]]], int]:
    if offset + 5 > len(blob):
        raise ValueError("Truncated WKB geometry")
    byte_order = blob[offset]
    endian = "<" if byte_order == 1 else ">"
    geom_type = struct.unpack_from(f"{endian}I", blob, offset + 1)[0]
    offset += 5

    base_type = geom_type % 1000
    has_z = (geom_type // 1000) in (1, 3) or bool(geom_type & 0x80000000)
    has_m = (geom_type // 1000) in (2, 3) or bool(geom_type & 0x40000000)
    if geom_type & 0x20000000:
        offset += 4  # SRID in EWKB
    base_type = (geom_type & 0xFF) if (geom_type & 0xE0000000) else base_type
    dims = 2 + (1 if has_z else 0) + (1 if has_m else 0)
    coord_fmt = f"{endian}{dims}d"
    coord_size = 8 * dims

    if base_type == 2:  # LineString
        n_pts = struct.unpack_from(f"{endian}I", blob, offset)[0]
        offset += 4
        coords: List[Tuple[float, float]] = []
        for _ in range(n_pts):
            vals = struct.unpack_from(coord_fmt, blob, offset)
            offset += coord_size
            coords.append((vals[0], vals[1]))
        return [coords], offset
    if base_type == 5:  # MultiLineString
        n_geoms = struct.unpack_from(f"{endian}I", blob, offset)[0]
        offset += 4
        lines: List[List[Tuple[float, float]]] = []
        for _ in range(n_geoms):
            sub_lines, offset = _read_wkb_geom(blob, offset)
            lines.extend(sub_lines)
        return lines, offset
    return [], offset


def _extract_tags_from_row(col_names: Sequence[str], row: Sequence[object]) -> Tuple[str, Dict[str, str]]:
    tags: Dict[str, str] = {}
    way_id = ""
    for name, val in zip(col_names, row):
        if val is None:
            continue
        lname = name.lower()
        if lname in ("osm_id", "way_id", "fid", "id") and not way_id:
            way_id = str(val)
        elif lname == "other_tags" and isinstance(val, str):
            for k, v in HSTORE_PAIR_RE.findall(val):
                tags.setdefault(k, v)
        elif isinstance(val, (str, int, float)):
            tags[lname] = str(val)
    return way_id, tags


def parse_gpkg(
    gpkg_path: Path,
) -> Tuple[Dict[str, Tuple[float, float]], List[Tuple[str, str, float, str, str, str]]]:
    """Parse a GeoPackage (.gpkg) road layer into routable nodes and directed edges."""
    conn = sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT table_name, column_name, geometry_type_name "
            "FROM gpkg_geometry_columns"
        )
        layers = cur.fetchall()
        if not layers:
            raise ValueError("GeoPackage contains no geometry layers")

        chosen = None
        for table_name, geom_col, geom_type in layers:
            if geom_type and "LINE" in geom_type.upper():
                chosen = (table_name, geom_col)
                break
        if chosen is None:
            chosen = (layers[0][0], layers[0][1])

        table_name, geom_col = chosen
        safe_table = table_name.replace('"', '""')
        cur.execute(f'SELECT * FROM "{safe_table}"')
        col_names = [desc[0] for desc in cur.description]
        geom_idx = col_names.index(geom_col)

        coord_to_id: Dict[Tuple[float, float], str] = {}
        routable_nodes: Dict[str, Tuple[float, float]] = {}
        edges: List[Tuple[str, str, float, str, str, str]] = []
        next_node_id = 1

        def get_node_id(lon: float, lat: float) -> str:
            nonlocal next_node_id
            key = (round(lon, 7), round(lat, 7))
            nid = coord_to_id.get(key)
            if nid is None:
                nid = str(next_node_id)
                next_node_id += 1
                coord_to_id[key] = nid
            return nid

        for row_idx, row in enumerate(cur):
            geom_blob = row[geom_idx]
            if not isinstance(geom_blob, (bytes, bytearray)):
                continue
            way_id, tags = _extract_tags_from_row(col_names, row)
            if not way_id:
                way_id = str(row_idx + 1)

            highway = tags.get("highway", "")
            if not is_drivable_highway(highway) or not is_access_allowed(tags):
                continue

            direction = resolve_direction(tags)
            hw_norm = highway.strip().lower()
            lines = _parse_wkb_lines(bytes(geom_blob))

            for line in lines:
                if len(line) < 2:
                    continue
                for i in range(len(line) - 1):
                    lon1, lat1 = line[i]
                    lon2, lat2 = line[i + 1]
                    u = get_node_id(lon1, lat1)
                    v = get_node_id(lon2, lat2)
                    if u == v:
                        continue
                    dist = haversine_m(lat1, lon1, lat2, lon2)
                    routable_nodes[u] = (lat1, lon1)
                    routable_nodes[v] = (lat2, lon2)
                    if direction == "forward":
                        edges.append((u, v, dist, way_id, hw_norm, "forward"))
                    elif direction == "reverse":
                        edges.append((v, u, dist, way_id, hw_norm, "reverse"))
                    else:
                        edges.append((u, v, dist, way_id, hw_norm, "both"))
                        edges.append((v, u, dist, way_id, hw_norm, "both"))
    finally:
        conn.close()

    return routable_nodes, edges


def write_csv_tables(
    output_dir: Path,
    routable_nodes: Dict[str, Tuple[float, float]],
    edges: Iterable[Tuple[str, str, float, str, str, str]],
) -> Tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes_path = output_dir / "nodes.csv"
    edges_path = output_dir / "edges.csv"

    def _node_sort_key(item: Tuple[str, Tuple[float, float]]) -> Tuple[int, str]:
        nid = item[0]
        return (0, f"{int(nid):020d}") if nid.isdigit() else (1, nid)

    node_count = 0
    with nodes_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "lon", "lat"])
        for nid, (lat, lon) in sorted(routable_nodes.items(), key=_node_sort_key):
            writer.writerow([nid, f"{lon:.7f}", f"{lat:.7f}"])
            node_count += 1

    edge_count = 0
    with edges_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["u", "v", "length_m", "way_id", "highway", "oneway_dir"])
        for u, v, dist, way_id, highway, oneway_dir in edges:
            writer.writerow([u, v, f"{dist:.3f}", way_id, highway, oneway_dir])
            edge_count += 1

    return node_count, edge_count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build directed legal motor-vehicle road-network CSV tables from .osm or .gpkg."
    )
    parser.add_argument("input_path", help="Input OpenStreetMap road file (.osm or .gpkg)")
    parser.add_argument("output_dir", help="Output directory for nodes.csv and edges.csv")
    args = parser.parse_args(argv)

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)

    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if output_dir.exists() and not output_dir.is_dir():
        print(f"Error: output path is not a directory: {output_dir}", file=sys.stderr)
        return 1

    suffix = input_path.suffix.lower()
    if suffix not in (".osm", ".gpkg"):
        print(f"Error: unsupported input extension '{suffix}' (expected .osm or .gpkg)", file=sys.stderr)
        return 1

    try:
        if suffix == ".osm":
            routable_nodes, edges = parse_osm_xml(input_path)
        else:
            routable_nodes, edges = parse_gpkg(input_path)
        node_count, edge_count = write_csv_tables(output_dir, routable_nodes, edges)
    except (ET.ParseError, sqlite3.Error, ValueError, OSError, struct.error) as exc:
        print(f"Error: failed to process {input_path}: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {node_count} nodes and {edge_count} directed edges to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

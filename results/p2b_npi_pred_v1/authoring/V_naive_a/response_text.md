```python
import json
import re
from collections import Counter
from pathlib import Path

import geopandas as gpd
import pyogrio
import pyproj
import shapely
from shapely.errors import GEOSException


def is_good_metric_crs(crs) -> bool:
    if crs is None:
        return False
    crs = pyproj.CRS.from_user_input(crs)
    if not crs.is_projected:
        return False
    if crs.to_epsg() in (3857, 3785, 900913):
        return False
    name_l = crs.name.lower()
    if "pseudo-mercator" in name_l or "web mercator" in name_l:
        return False
    op = crs.coordinate_operation
    if op and "pseudo-mercator" in op.method_name.lower():
        return False
    if not crs.axis_info:
        return False
    return crs.axis_info[0].unit_name.lower() in ("metre", "meter", "m")


def extract_polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if hasattr(shapely, "force_2d"):
        geom = shapely.force_2d(geom)
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    t = geom.geom_type
    if t == "Polygon":
        return [geom] if not geom.is_empty and geom.area > 0 else []
    if t == "MultiPolygon":
        return [p for p in geom.geoms if not p.is_empty and p.area > 0]
    if t == "GeometryCollection":
        out = []
        for part in geom.geoms:
            out.extend(extract_polygons(part))
        return out
    return []


def safe_union(geoms):
    if not geoms:
        return None
    if len(geoms) == 1:
        return geoms[0]
    try:
        return shapely.union_all(geoms)
    except GEOSException:
        return shapely.union_all(geoms, grid_size=1e-4)


def safe_intersection(a, b):
    try:
        return a.intersection(b)
    except GEOSException:
        return shapely.intersection(a, b, grid_size=1e-4)


def looks_like_lonlat(bounds) -> bool:
    minx, miny, maxx, maxy = bounds
    return -180.0 <= minx <= maxx <= 180.0 and -90.0 <= miny <= maxy <= 90.0


def discover_inputs():
    data_dir = Path("data")
    prompt_path = Path("prompt.md")
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

    gpkg_files = []
    zones_file = None

    for match in re.finditer(r"data/[^\s`'\"(),;]+", prompt_text):
        p = Path(match.group(0).rstrip("."))
        if not p.exists():
            continue
        suf = p.suffix.lower()
        if suf == ".gpkg" and p not in gpkg_files:
            gpkg_files.append(p)
        elif suf in (".geojson", ".json") and zones_file is None:
            zones_file = p

    if not gpkg_files:
        gpkg_files = sorted(data_dir.rglob("*.gpkg"))
    if zones_file is None:
        geojsons = sorted(data_dir.rglob("*.geojson"))
        if geojsons:
            zones_file = geojsons[0]
        elif len(gpkg_files) > 1:
            zone_candidates = [p for p in gpkg_files if "zone" in p.name.lower()]
            if zone_candidates:
                zones_file = zone_candidates[0]
                gpkg_files = [p for p in gpkg_files if p != zones_file]

    id_col_hint = "ZONE_ID"
    m = re.search(r"(?:For|mapping)\s+each\s+`([A-Za-z0-9_]+)`", prompt_text)
    if m:
        id_col_hint = m.group(1)

    return zones_file, gpkg_files, id_col_hint


def choose_target_crs(zones_gdf, green_layers):
    if is_good_metric_crs(zones_gdf.crs):
        return pyproj.CRS.from_user_input(zones_gdf.crs)

    metric_crs_counts = Counter()
    crs_by_key = {}
    for gdf in green_layers:
        if is_good_metric_crs(gdf.crs):
            crs = pyproj.CRS.from_user_input(gdf.crs)
            key = crs.to_wkt()
            metric_crs_counts[key] += 1
            crs_by_key[key] = crs
    if metric_crs_counts:
        best_key, _ = metric_crs_counts.most_common(1)[0]
        return crs_by_key[best_key]

    try:
        return zones_gdf.estimate_utm_crs()
    except Exception:
        zones_wgs84 = zones_gdf.to_crs(4326)
        minx, miny, maxx, maxy = zones_wgs84.total_bounds
        lon0 = (minx + maxx) / 2.0
        lat0 = (miny + maxy) / 2.0
        return pyproj.CRS.from_proj4(
            f"+proj=laea +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"
        )


def resolve_id_column(columns, hint):
    if hint in columns:
        return hint
    lower_map = {c.lower(): c for c in columns}
    if hint.lower() in lower_map:
        return lower_map[hint.lower()]
    if "zone_id" in lower_map:
        return lower_map["zone_id"]
    for c in columns:
        if c != "geometry" and "id" in c.lower():
            return c
    return next(c for c in columns if c != "geometry")


def main():
    zones_file, gpkg_files, id_col_hint = discover_inputs()
    if zones_file is None:
        raise FileNotFoundError("Could not locate planning zones file in ./data/")

    zones_gdf = gpd.read_file(zones_file)
    if zones_gdf.crs is None and len(zones_gdf) > 0 and looks_like_lonlat(zones_gdf.total_bounds):
        zones_gdf = zones_gdf.set_crs(4326)

    id_col = resolve_id_column(zones_gdf.columns, id_col_hint)

    green_layers = []
    for gpkg_path in gpkg_files:
        for layer_name, geom_type in pyogrio.list_layers(gpkg_path):
            gt = "" if geom_type is None else str(geom_type).strip().lower()
            if gt in ("", "none"):
                continue
            if any(tok in gt for tok in ("point", "linestring", "curve")) and "polygon" not in gt and "surface" not in gt:
                continue
            gdf = gpd.read_file(gpkg_path, layer=layer_name)
            if not isinstance(gdf, gpd.GeoDataFrame) or gdf.empty or gdf.geometry is None:
                continue
            gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
            if not gdf.empty:
                green_layers.append(gdf)

    target_crs = choose_target_crs(zones_gdf, green_layers)

    if zones_gdf.crs is None:
        zones_gdf = zones_gdf.set_crs(target_crs)
    elif pyproj.CRS.from_user_input(zones_gdf.crs) != target_crs:
        zones_gdf = zones_gdf.to_crs(target_crs)

    zones_by_id = {}
    for zone_id, group in zones_gdf.groupby(id_col, sort=False):
        polys = []
        for geom in group.geometry:
            polys.extend(extract_polygons(geom))
        zones_by_id[str(zone_id)] = safe_union(polys)

    green_polys = []
    for gdf in green_layers:
        if gdf.crs is None:
            if looks_like_lonlat(gdf.total_bounds):
                gdf = gdf.set_crs(4326).to_crs(target_crs)
            else:
                gdf = gdf.set_crs(target_crs)
        elif pyproj.CRS.from_user_input(gdf.crs) != target_crs:
            gdf = gdf.to_crs(target_crs)
        for geom in gdf.geometry:
            green_polys.extend(extract_polygons(geom))

    tree = shapely.STRtree(green_polys) if green_polys else None

    result = {}
    for zone_id in sorted(zones_by_id):
        zone_geom = zones_by_id[zone_id]
        zone_area = zone_geom.area if zone_geom is not None and not zone_geom.is_empty else 0.0
        green_area = 0.0

        if zone_area > 0.0 and tree is not None:
            shapely.prepare(zone_geom)
            idxs = tree.query(zone_geom, predicate="intersects")
            if len(idxs) > 0:
                clipped = []
                for i in idxs:
                    g = green_polys[i]
                    if shapely.covers(zone_geom, g):
                        clipped.append(g)
                    else:
                        inter = safe_intersection(g, zone_geom)
                        clipped.extend(extract_polygons(inter))
                if clipped:
                    green_union = safe_union(clipped)
                    if green_union is not None and not green_union.is_empty:
                        green_area = green_union.area

        green_ha = round(green_area / 10000.0, 2) + 0.0
        green_pct = (
            round(min(100.0, max(0.0, 100.0 * green_area / zone_area)), 1) + 0.0
            if zone_area > 0.0
            else 0.0
        )
        result[zone_id] = {"green_ha": green_ha, "green_pct": green_pct}

    Path("answer.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
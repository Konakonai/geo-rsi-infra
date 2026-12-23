```python
import json
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely
from pyproj import CRS
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.validation import make_valid

VECTOR_EXTS = {".gpkg", ".geojson", ".json", ".shp", ".fgb", ".gml", ".kml"}


def to_2d(geom):
    if geom is None or geom.is_empty:
        return geom
    if hasattr(shapely, "force_2d"):
        return shapely.force_2d(geom)
    return shapely.wkb.loads(shapely.wkb.dumps(geom, output_dimension=2))


def clean_polygons(geom):
    if geom is None or geom.is_empty:
        return []
    geom = to_2d(geom)
    if not geom.is_valid:
        geom = make_valid(geom)
    polys = []
    stack = [geom]
    while stack:
        g = stack.pop()
        if g is None or g.is_empty:
            continue
        gt = g.geom_type
        if gt == "Polygon":
            if g.area > 0:
                polys.append(g)
        elif gt in ("MultiPolygon", "GeometryCollection"):
            stack.extend(g.geoms)
    return polys


def safe_union(geoms):
    if not geoms:
        return Polygon()
    if len(geoms) == 1:
        return geoms[0]
    try:
        u = unary_union(geoms)
    except Exception:
        u = shapely.union_all(geoms, grid_size=1e-6)
    return u if u.is_valid else make_valid(u)


def safe_intersection(a, b):
    try:
        inter = a.intersection(b)
    except Exception:
        inter = shapely.intersection(a, b, grid_size=1e-6)
    return inter if inter.is_valid else make_valid(inter)


def is_accurate_local_metric_crs(crs_obj, lon0, lat0):
    if crs_obj is None:
        return False
    try:
        crs = CRS.from_user_input(crs_obj)
        if not crs.is_projected or len(crs.axis_info) < 2:
            return False
        for ax in crs.axis_info[:2]:
            if abs((ax.unit_conversion_factor or 0.0) - 1.0) > 1e-6:
                return False
        op = crs.coordinate_operation
        method = (op.method_name if op and op.method_name else "").lower()
        good_methods = (
            "transverse mercator",
            "equal area",
            "lambert conic conformal",
            "oblique stereographic",
            "oblique mercator",
            "cassini",
            "polyconic",
        )
        if not any(m in method for m in good_methods):
            return False
        aou = crs.area_of_use
        if aou is not None:
            if not (aou.west <= lon0 <= aou.east and aou.south <= lat0 <= aou.north):
                return False
            if (aou.east - aou.west) > 180 and "equal area" not in method:
                return False
        return True
    except Exception:
        return False


def parse_prompt_and_discover():
    prompt_text = Path("prompt.md").read_text(encoding="utf-8") if Path("prompt.md").exists() else ""

    m_id = (
        re.search(r"For each\s+`([^`]+)`", prompt_text)
        or re.search(r"mapping each\s+`([^`]+)`", prompt_text)
    )
    id_col = m_id.group(1).strip() if m_id else "ZONE_ID"

    m_ha = re.search(r"`green_ha`[^\n]*?rounded to\s+(\d+)\s+decimal", prompt_text)
    m_pct = re.search(r"`green_pct`[^\n]*?rounded to\s+(\d+)\s+decimal", prompt_text)
    ha_digits = int(m_ha.group(1)) if m_ha else 2
    pct_digits = int(m_pct.group(1)) if m_pct else 1

    explicit_crs = None
    m_epsg = re.search(r"compute[^\n]*?\bEPSG:(\d+)\b", prompt_text, re.IGNORECASE)
    if m_epsg:
        cand_crs = CRS.from_epsg(int(m_epsg.group(1)))
        if cand_crs.is_projected:
            explicit_crs = cand_crs

    all_files = sorted(
        p for p in Path("data").rglob("*") if p.is_file() and p.suffix.lower() in VECTOR_EXTS
    )
    mentioned = []
    for tok in re.findall(r"`([^`]+)`", prompt_text):
        cand = Path(tok) if Path(tok).is_file() else Path("data") / tok
        if cand.is_file() and cand.suffix.lower() in VECTOR_EXTS:
            rp = cand.resolve()
            if all(rp != x.resolve() for x in mentioned):
                mentioned.append(cand)
    candidates = mentioned if len(mentioned) >= 2 else all_files

    file_fields = {}
    for p in candidates:
        cols = set()
        for layer_name, _ in pyogrio.list_layers(p):
            try:
                info = pyogrio.read_info(p, layer=layer_name)
                cols.update(str(c) for c in info.get("fields", []))
            except Exception:
                pass
        file_fields[p] = cols

    def zone_score(p):
        score = 0
        cols = file_fields[p]
        cols_lower = {c.lower() for c in cols}
        if id_col in cols or id_col.lower() in cols_lower:
            score += 5
        else:
            score -= 100
        for line in prompt_text.splitlines():
            if p.name in line and f"`{id_col}`" in line:
                score += 10
        stem = p.stem.lower()
        if any(k in stem for k in ("zone", "district", "ward", "sector", "tract", "borough")):
            score += 3
        if any(k in stem for k in ("green", "park", "canopy", "forest", "garden")):
            score -= 5
        return score

    zones_path = max(candidates, key=zone_score)
    green_paths = [p for p in candidates if p.resolve() != zones_path.resolve()]
    if not green_paths:
        green_paths = [p for p in all_files if p.resolve() != zones_path.resolve()]

    return id_col, ha_digits, pct_digits, explicit_crs, zones_path, green_paths


def main():
    id_col, ha_digits, pct_digits, explicit_crs, zones_path, green_paths = parse_prompt_and_discover()

    zone_frames = []
    actual_id_col = None
    zone_layers = pyogrio.list_layers(zones_path)
    for layer_name, _ in zone_layers:
        try:
            gdf = gpd.read_file(zones_path, layer=layer_name)
            _ = gdf.geometry
        except Exception:
            continue
        col_map = {c.lower(): c for c in gdf.columns}
        matched = id_col if id_col in gdf.columns else col_map.get(id_col.lower())
        if matched is None and len(zone_layers) == 1:
            for c in gdf.columns:
                if c != gdf.geometry.name and ("id" in c.lower() or "zone" in c.lower()):
                    matched = c
                    break
        if matched is not None:
            actual_id_col = matched
            if matched != id_col:
                gdf = gdf.rename(columns={matched: id_col})
                actual_id_col = id_col
            zone_frames.append(gdf[[actual_id_col, gdf.geometry.name]])

    zones_gdf = pd.concat(zone_frames, ignore_index=True)
    if zones_gdf.crs is None:
        zones_gdf = zones_gdf.set_crs("EPSG:4326")

    zones_non_empty = zones_gdf[zones_gdf.geometry.notna() & ~zones_gdf.geometry.is_empty]
    zones_4326 = zones_non_empty.to_crs("EPSG:4326")
    minx, miny, maxx, maxy = zones_4326.total_bounds
    lon0, lat0 = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    green_layers = []
    for gp in green_paths:
        for layer_name, _ in pyogrio.list_layers(gp):
            try:
                gdf = gpd.read_file(gp, layer=layer_name)
                geoms = gdf.geometry
            except Exception:
                continue
            gdf = gdf[geoms.notna() & ~geoms.is_empty]
            if len(gdf) > 0:
                green_layers.append(gdf)

    if explicit_crs is not None:
        metric_crs = explicit_crs
    elif is_accurate_local_metric_crs(zones_gdf.crs, lon0, lat0):
        metric_crs = CRS.from_user_input(zones_gdf.crs)
    else:
        g_crs_set = set()
        all_have_crs = len(green_layers) > 0
        for gdf in green_layers:
            if gdf.crs is None:
                all_have_crs = False
                break
            g_crs_set.add(CRS.from_user_input(gdf.crs))
        if all_have_crs and len(g_crs_set) == 1:
            only_crs = next(iter(g_crs_set))
            if is_accurate_local_metric_crs(only_crs, lon0, lat0):
                metric_crs = only_crs
            else:
                metric_crs = zones_4326.estimate_utm_crs()
        else:
            metric_crs = zones_4326.estimate_utm_crs()

    zones_proj = zones_gdf.to_crs(metric_crs)
    is_float_id = pd.api.types.is_float_dtype(zones_proj[actual_id_col].dtype)

    zone_polys_by_id = {}
    for raw_id, geom in zip(zones_proj[actual_id_col], zones_proj.geometry):
        if pd.isna(raw_id):
            continue
        zid = str(int(raw_id)) if (is_float_id and float(raw_id).is_integer()) else str(raw_id)
        zone_polys_by_id.setdefault(zid, []).extend(clean_polygons(geom))

    green_polys = []
    for gdf in green_layers:
        if gdf.crs is None:
            bx0, by0, bx1, by1 = gdf.total_bounds
            if -180.5 <= bx0 <= bx1 <= 180.5 and -90.5 <= by0 <= by1 <= 90.5:
                gdf = gdf.set_crs("EPSG:4326")
            else:
                gdf = gdf.set_crs(metric_crs)
        gdf_proj = gdf.to_crs(metric_crs)
        for geom in gdf_proj.geometry:
            green_polys.extend(clean_polygons(geom))

    sindex = gpd.GeoSeries(green_polys, crs=metric_crs).sindex if green_polys else None

    answer = {}
    for zid, zpolys in zone_polys_by_id.items():
        if not zpolys:
            answer[zid] = {"green_ha": 0.0, "green_pct": 0.0}
            continue
        zone_geom = safe_union(zpolys)
        zone_area = zone_geom.area
        if zone_area <= 0 or sindex is None:
            answer[zid] = {"green_ha": 0.0, "green_pct": 0.0}
            continue

        cand_idxs = sindex.query(zone_geom, predicate="intersects")
        if len(cand_idxs) == 0:
            answer[zid] = {"green_ha": 0.0, "green_pct": 0.0}
            continue

        pzone = prep(zone_geom)
        clipped = []
        for idx in cand_idxs:
            gp_poly = green_polys[int(idx)]
            if pzone.covers(gp_poly):
                clipped.append(gp_poly)
            else:
                clipped.extend(clean_polygons(safe_intersection(zone_geom, gp_poly)))

        green_area = safe_union(clipped).area if clipped else 0.0
        green_ha = round(max(0.0, green_area / 10000.0), ha_digits) + 0.0
        pct_val = min(100.0, max(0.0, (green_area / zone_area) * 100.0))
        green_pct = round(pct_val, pct_digits) + 0.0
        answer[zid] = {"green_ha": float(green_ha), "green_pct": float(green_pct)}

    Path("answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
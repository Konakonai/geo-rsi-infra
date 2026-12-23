```python
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage
from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import linemerge
from shapely.prepared import prep


def find_col(df, candidates):
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"None of {candidates} found in columns {list(df.columns)}")


def normalize_id_series(series):
    if pd.api.types.is_integer_dtype(series):
        return series.astype(str)
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if len(non_null) > 0 and np.all(np.isclose(non_null, np.round(non_null))):
            return series.apply(lambda v: str(int(round(v))) if pd.notna(v) else None)
    return series.apply(lambda v: str(v) if pd.notna(v) else None)


def discover_files(data_dir=Path("data"), prompt_path=Path("prompt.md")):
    all_files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""
    mentioned = []
    for match in re.findall(r"(?:data/[^\s`'\"),;]+)", prompt_text):
        p = Path(match.rstrip("."))
        if p.exists() and p.is_file():
            mentioned.append(p)

    pool = list(dict.fromkeys(mentioned + all_files))
    tifs = [p for p in pool if p.suffix.lower() in {".tif", ".tiff"}]
    csvs = [p for p in pool if p.suffix.lower() == ".csv"]
    vecs = [p for p in pool if p.suffix.lower() in {".geojson", ".gpkg", ".shp", ".json"}]

    def pick(candidates, include_kw, exclude_kw=()):
        for p in candidates:
            name = p.name.lower()
            if any(k in name for k in include_kw) and not any(k in name for k in exclude_kw):
                return p
        return None

    datum = pick(tifs, ("datum", "egm", "geoid", "shift", "vertical"))
    dem = pick(tifs, ("dem", "dtm", "elev"), ("datum", "egm", "geoid"))
    if dem is None:
        rem_tifs = [p for p in tifs if p != datum]
        dem = rem_tifs[0] if rem_tifs else None

    gauges = pick(csvs, ("gauge", "station", "hydro")) or (csvs[0] if csvs else None)
    centerline = pick(vecs, ("centerline", "centreline", "river_line", "center_line"))
    vertices = pick(vecs, ("vert", "chainage", "river_km", "river_point"))
    zones = pick(vecs, ("zone",))
    buildings = pick(vecs, ("building", "bldg"))

    files = {
        "dem": dem,
        "datum": datum,
        "gauges": gauges,
        "centerline": centerline,
        "vertices": vertices,
        "zones": zones,
        "buildings": buildings,
    }
    missing = [k for k, v in files.items() if v is None]
    if missing:
        raise FileNotFoundError(f"Could not locate required input files: {missing}")
    return files


def read_vector(path):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf


def get_work_crs(dem_src):
    dem_crs = pyproj.CRS.from_user_input(dem_src.crs)
    if dem_crs.is_projected:
        return dem_crs
    bounds = dem_src.bounds
    lon_c = 0.5 * (bounds.left + bounds.right)
    lat_c = 0.5 * (bounds.bottom + bounds.top)
    utm_zone = int((lon_c + 180.0) // 6.0) + 1
    epsg = (32600 if lat_c >= 0 else 32700) + utm_zone
    return pyproj.CRS.from_epsg(epsg)


def sample_datum_shifts(datum_path, lons, lats):
    with rasterio.open(datum_path) as src:
        arr = src.read(1).astype(np.float64)
        nodata = src.nodata
        valid = np.isfinite(arr)
        if nodata is not None and not np.isnan(nodata):
            valid &= arr != nodata

        src_crs = src.crs if src.crs is not None else "EPSG:4326"
        transformer = pyproj.Transformer.from_crs("EPSG:4326", src_crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)
        inv_t = ~src.transform
        dh, dw = arr.shape

        valid_rc = None
        valid_tree = None
        shifts = np.empty(len(lons), dtype=np.float64)

        for i, (x, y) in enumerate(zip(xs, ys)):
            col_f, row_f = inv_t * (x, y)
            c = np.clip(col_f - 0.5, 0.0, dw - 1.0)
            r = np.clip(row_f - 0.5, 0.0, dh - 1.0)

            r0 = int(np.floor(r))
            c0 = int(np.floor(c))
            r1 = min(r0 + 1, dh - 1)
            c1 = min(c0 + 1, dw - 1)
            dr = r - r0
            dc = c - c0

            corners = [
                (r0, c0, (1.0 - dr) * (1.0 - dc)),
                (r0, c1, (1.0 - dr) * dc),
                (r1, c0, dr * (1.0 - dc)),
                (r1, c1, dr * dc),
            ]
            w_sum = 0.0
            v_sum = 0.0
            for ri, ci, w in corners:
                if valid[ri, ci] and w > 0.0:
                    w_sum += w
                    v_sum += w * arr[ri, ci]

            if w_sum > 0.0:
                shifts[i] = v_sum / w_sum
            else:
                if valid_tree is None:
                    vr, vc = np.nonzero(valid)
                    valid_rc = np.column_stack((vr, vc))
                    valid_tree = cKDTree(valid_rc)
                _, idx = valid_tree.query([row_f - 0.5, col_f - 0.5])
                ri, ci = valid_rc[idx]
                shifts[i] = arr[ri, ci]

    return shifts


def extract_linestrings(geoms):
    lines = []
    for geom in geoms:
        if geom is None or geom.is_empty:
            continue
        if isinstance(geom, LineString):
            lines.append(geom)
        elif isinstance(geom, MultiLineString):
            lines.extend(g for g in geom.geoms if not g.is_empty)
        elif hasattr(geom, "geoms"):
            lines.extend(extract_linestrings(geom.geoms))
    return lines


def build_densified_river(centerline_gdf, vertices_gdf, work_crs, step_m=10.0):
    cl_proj = centerline_gdf.to_crs(work_crs)
    rv_proj = vertices_gdf.to_crs(work_crs)

    km_col = find_col(rv_proj, ["river_km", "chainage", "km"])
    rv_proj = rv_proj[rv_proj.geometry.notna() & ~rv_proj.geometry.is_empty].copy()
    rv_proj[km_col] = pd.to_numeric(rv_proj[km_col], errors="coerce")
    rv_proj = rv_proj.dropna(subset=[km_col])

    rv_coords = np.array([[g.x, g.y] for g in rv_proj.geometry], dtype=np.float64)
    rv_kms = rv_proj[km_col].to_numpy(dtype=np.float64)
    rv_tree = cKDTree(rv_coords)

    lines = extract_linestrings(cl_proj.geometry)
    pts_list = []
    km_list = []

    if lines:
        all_cl_verts = np.vstack([np.asarray([c[:2] for c in ln.coords], dtype=np.float64) for ln in lines])
        dists, _ = rv_tree.query(all_cl_verts)

        if len(dists) > 0 and float(np.max(dists)) < 5.0:
            for ln in lines:
                coords = np.asarray([c[:2] for c in ln.coords], dtype=np.float64)
                if len(coords) < 2:
                    continue
                _, v_idx = rv_tree.query(coords)
                l_kms = rv_kms[v_idx]
                for i in range(len(coords) - 1):
                    p0, p1 = coords[i], coords[i + 1]
                    k0, k1 = l_kms[i], l_kms[i + 1]
                    seg_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                    n_seg = max(1, int(np.ceil(seg_len / step_m)))
                    t = np.linspace(0.0, 1.0, n_seg + 1)
                    if i > 0:
                        t = t[1:]
                    pts_list.append(p0 + t[:, None] * (p1 - p0))
                    km_list.append(k0 + t * (k1 - k0))
        else:
            merged = linemerge(lines)
            merged_lines = extract_linestrings([merged]) if not isinstance(merged, LineString) else [merged]
            rv_points = [Point(xy) for xy in rv_coords]
            line_assignments = [[] for _ in merged_lines]
            for pt_i, pt in enumerate(rv_points):
                best_l = int(np.argmin([ln.distance(pt) for ln in merged_lines]))
                line_assignments[best_l].append(pt_i)

            for l_idx, ln in enumerate(merged_lines):
                if ln.length == 0:
                    continue
                n_pts = max(2, int(np.ceil(ln.length / step_m)) + 1)
                s_dense = np.linspace(0.0, ln.length, n_pts)
                xy_dense = np.array([[ln.interpolate(s).x, ln.interpolate(s).y] for s in s_dense], dtype=np.float64)

                assigned = line_assignments[l_idx]
                if len(assigned) >= 2:
                    s_v = np.array([ln.project(rv_points[i]) for i in assigned], dtype=np.float64)
                    k_v = rv_kms[assigned]
                    df_sk = pd.DataFrame({"s": s_v, "km": k_v}).groupby("s", as_index=False)["km"].mean().sort_values("s")
                    if len(df_sk) >= 2:
                        km_fn = interp1d(df_sk["s"].to_numpy(), df_sk["km"].to_numpy(), kind="linear", fill_value="extrapolate")
                        k_dense = km_fn(s_dense)
                    else:
                        k_dense = np.full(len(s_dense), df_sk["km"].iloc[0], dtype=np.float64)
                elif len(assigned) == 1:
                    k_dense = np.full(len(s_dense), rv_kms[assigned[0]], dtype=np.float64)
                else:
                    _, nn = rv_tree.query(xy_dense)
                    k_dense = rv_kms[nn]

                pts_list.append(xy_dense)
                km_list.append(k_dense)

    if not pts_list:
        order = np.argsort(rv_kms)
        coords = rv_coords[order]
        kms = rv_kms[order]
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            k0, k1 = kms[i], kms[i + 1]
            seg_len = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            n_seg = max(1, int(np.ceil(seg_len / step_m)))
            t = np.linspace(0.0, 1.0, n_seg + 1)
            if i > 0:
                t = t[1:]
            pts_list.append(p0 + t[:, None] * (p1 - p0))
            km_list.append(k0 + t * (k1 - k0))

    return np.vstack(pts_list), np.concatenate(km_list)


def compute_gauge_wse(gauges_path, datum_path, river_pts, river_kms, work_crs):
    df = pd.read_csv(gauges_path)
    gid_col = find_col(df, ["gauge_id", "station_id", "id"])
    km_col = find_col(df, ["river_km", "chainage", "km"])
    lon_col = find_col(df, ["lon", "longitude", "x"])
    lat_col = find_col(df, ["lat", "latitude", "y"])
    zero_col = find_col(df, ["zero_height_m", "gauge_zero_m", "zero_m"])
    datum_col = find_col(df, ["zero_datum", "datum", "vertical_datum"])
    stage_col = find_col(df, ["W_cm", "stage_cm", "level_cm", "W_m"])

    for col in (km_col, lon_col, lat_col, zero_col, stage_col):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[lon_col, lat_col, zero_col, stage_col]).copy()
    df = df.sort_values(stage_col, ascending=False).drop_duplicates(subset=[gid_col], keep="first")

    if df[km_col].isna().any():
        to_work = pyproj.Transformer.from_crs("EPSG:4326", work_crs, always_xy=True)
        river_tree = cKDTree(river_pts)
        miss = df[km_col].isna()
        gx, gy = to_work.transform(df.loc[miss, lon_col].to_numpy(), df.loc[miss, lat_col].to_numpy())
        _, idx = river_tree.query(np.column_stack((gx, gy)))
        df.loc[miss, km_col] = river_kms[idx]

    lons = df[lon_col].to_numpy(dtype=np.float64)
    lats = df[lat_col].to_numpy(dtype=np.float64)
    sampled_shifts = sample_datum_shifts(datum_path, lons, lats)

    shifts = np.empty(len(df), dtype=np.float64)
    for i, d_val in enumerate(df[datum_col]):
        norm = re.sub(r"[^a-z0-9]", "", str(d_val).lower())
        if "egm2008" in norm or "egm08" in norm:
            shifts[i] = 0.0
        else:
            shifts[i] = sampled_shifts[i]

    stage_m = df[stage_col].to_numpy(dtype=np.float64)
    if stage_col.lower().endswith("_cm"):
        stage_m = stage_m / 100.0

    df["wse_egm2008"] = df[zero_col].to_numpy(dtype=np.float64) + stage_m + shifts
    prof = df.groupby(km_col, as_index=False)["wse_egm2008"].mean().sort_values(km_col)
    return prof[km_col].to_numpy(dtype=np.float64), prof["wse_egm2008"].to_numpy(dtype=np.float64)


def building_intersects_flood(geom, flooded, dem_transform, inv_t, is_axis_aligned):
    if geom is None or geom.is_empty:
        return False
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
        if geom.is_empty:
            return False

    h, w = flooded.shape
    minx, miny, maxx, maxy = geom.bounds
    corners = [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]
    cs, rs = zip(*(inv_t * pt for pt in corners))
    c_min, c_max = min(cs), max(cs)
    r_min, r_max = min(rs), max(rs)

    c0 = max(0, int(np.ceil(c_min)) - 1)
    c1 = min(w, int(np.floor(c_max)) + 1)
    r0 = max(0, int(np.ceil(r_min)) - 1)
    r1 = min(h, int(np.floor(r_max)) + 1)

    if r0 >= r1 or c0 >= c1:
        return False

    sub = flooded[r0:r1, c0:c1]
    if not sub.any():
        return False

    inside_raster = c_min >= 0.0 and c_max <= w and r_min >= 0.0 and r_max <= h
    if inside_raster and sub.all():
        return True

    a, b, c, d, e, f = (
        dem_transform.a,
        dem_transform.b,
        dem_transform.c,
        dem_transform.d,
        dem_transform.e,
        dem_transform.f,
    )
    fl_r, fl_c = np.nonzero(sub)
    for dr, dc in zip(fl_r, fl_c):
        rr = r0 + int(dr)
        cc = c0 + int(dc)
        if is_axis_aligned:
            x0 = c + cc * a
            x1 = c + (cc + 1) * a
            y0 = f + rr * e
            y1 = f + (rr + 1) * e
            cell_poly = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        else:
            cell_poly = Polygon(
                [
                    dem_transform * (cc, rr),
                    dem_transform * (cc + 1, rr),
                    dem_transform * (cc + 1, rr + 1),
                    dem_transform * (cc, rr + 1),
                ]
            )
        if geom.intersects(cell_poly):
            return True
    return False


def main():
    files = discover_files()
    centerline_gdf = read_vector(files["centerline"])
    vertices_gdf = read_vector(files["vertices"])
    zones_gdf = read_vector(files["zones"])
    buildings_gdf = read_vector(files["buildings"])

    with rasterio.open(files["dem"]) as dem_src:
        dem = dem_src.read(1).astype(np.float32)
        dem_nodata = dem_src.nodata
        dem_transform = dem_src.transform
        dem_crs = pyproj.CRS.from_user_input(dem_src.crs)
        work_crs = get_work_crs(dem_src)
        height, width = dem.shape

    if dem_crs.is_projected:
        unit_m = dem_crs.axis_info[0].unit_conversion_factor or 1.0
        px_size_m = np.sqrt(abs(dem_transform.a * dem_transform.e - dem_transform.b * dem_transform.d)) * unit_m
    else:
        px_size_m = 30.0
    step_m = min(10.0, max(2.0, px_size_m / 3.0))

    river_pts, river_kms = build_densified_river(centerline_gdf, vertices_gdf, work_crs, step_m=step_m)
    g_kms, g_wses = compute_gauge_wse(files["gauges"], files["datum"], river_pts, river_kms, work_crs)

    if len(g_kms) >= 2:
        wse_fn = interp1d(g_kms, g_wses, kind="linear", fill_value="extrapolate")
        river_wse = wse_fn(river_kms).astype(np.float64)
    else:
        river_wse = np.full(len(river_kms), g_wses[0], dtype=np.float64)

    valid_dem = np.isfinite(dem)
    if dem_nodata is not None and not np.isnan(dem_nodata):
        valid_dem &= dem != dem_nodata

    max_wse = float(np.max(river_wse))
    cand_rows, cand_cols = np.nonzero(valid_dem & (dem <= max_wse))

    river_tree = cKDTree(river_pts)
    need_reproj = dem_crs != work_crs
    to_work = pyproj.Transformer.from_crs(dem_crs, work_crs, always_xy=True) if need_reproj else None

    candidate = np.zeros((height, width), dtype=bool)
    chunk_size = 500_000
    a, b, c, d, e, f = (
        dem_transform.a,
        dem_transform.b,
        dem_transform.c,
        dem_transform.d,
        dem_transform.e,
        dem_transform.f,
    )

    for start in range(0, len(cand_rows), chunk_size):
        end = start + chunk_size
        rc = cand_rows[start:end]
        cc = cand_cols[start:end]
        cx = a * (cc + 0.5) + b * (rc + 0.5) + c
        cy = d * (cc + 0.5) + e * (rc + 0.5) + f
        if need_reproj:
            wx, wy = to_work.transform(cx, cy)
        else:
            wx, wy = cx, cy
        _, nn_idx = river_tree.query(np.column_stack((wx, wy)), workers=-1)
        is_wet = dem[rc, cc] < river_wse[nn_idx]
        candidate[rc[is_wet], cc[is_wet]] = True

    cl_dem = centerline_gdf.to_crs(dem_crs)
    rv_dem = vertices_gdf.to_crs(dem_crs)
    seed_geoms = [
        (g, 1)
        for g in list(cl_dem.geometry) + list(rv_dem.geometry)
        if g is not None and not g.is_empty
    ]
    river_mask = rasterize(
        seed_geoms,
        out_shape=(height, width),
        transform=dem_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    ).astype(bool)

    labels, n_comp = ndimage.label(candidate, structure=np.ones((3, 3), dtype=np.int8))
    keep = np.zeros(n_comp + 1, dtype=bool)
    if n_comp > 0:
        seed_labels = np.unique(labels[river_mask & (labels > 0)])
        keep[seed_labels] = True
    flooded = keep[labels]

    # Compute flooded cell centres and per-cell areas (ha)
    f_rows, f_cols = np.nonzero(flooded)
    fx = a * (f_cols + 0.5) + b * (f_rows + 0.5) + c
    fy = d * (f_cols + 0.5) + e * (f_rows + 0.5) + f

    if dem_crs.is_projected:
        unit_m = dem_crs.axis_info[0].unit_conversion_factor or 1.0
        cell_area_ha_const = abs(a * e - b * d) * (unit_m ** 2) / 10000.0
        f_area_ha = None
    else:
        geod = pyproj.Geod(ellps="WGS84")
        unique_rows = np.unique(f_rows)
        row_area_ha = np.zeros(height, dtype=np.float64)
        for rr in unique_rows:
            pts = [
                dem_transform * (0, int(rr)),
                dem_transform * (1, int(rr)),
                dem_transform * (1, int(rr) + 1),
                dem_transform * (0, int(rr) + 1),
            ]
            lons_p = [p[0] for p in pts]
            lats_p = [p[1] for p in pts]
            area_m2, _ = geod.polygon_area_perimeter(lons_p, lats_p)
            row_area_ha[rr] = abs(area_m2) / 10000.0
        cell_area_ha_const = None
        f_area_ha = row_area_ha[f_rows]

    zones_dem = zones_gdf.to_crs(dem_crs).copy()
    z_col = find_col(zones_dem, ["ZONE_ID", "zone_id"])
    zones_dem["_zid"] = normalize_id_series(zones_dem[z_col])
    zone_ids = sorted(zones_dem["_zid"].dropna().unique())
    zone_geoms = {
        zid: shapely.unary_union(grp.geometry.dropna().tolist())
        for zid, grp in zones_dem.groupby("_zid")
    }

    buildings_dem = buildings_gdf.to_crs(dem_crs).copy()
    try:
        b_zcol = find_col(buildings_dem, ["ZONE_ID", "zone_id"])
        buildings_dem["_zid"] = normalize_id_series(buildings_dem[b_zcol])
    except KeyError:
        joined = gpd.sjoin(
            buildings_dem.set_geometry(buildings_dem.geometry.centroid),
            zones_dem[["_zid", "geometry"]],
            how="left",
            predicate="within",
        )
        buildings_dem["_zid"] = joined["_zid"].groupby(level=0).first()

    bldg_by_zone = {zid: grp.geometry.tolist() for zid, grp in buildings_dem.groupby("_zid")}
    inv_t = ~dem_transform
    is_axis_aligned = b == 0.0 and d == 0.0
    has_contains_xy = hasattr(shapely, "contains_xy")

    answer = {}
    for zid in zone_ids:
        z_geom = zone_geoms.get(zid)
        flooded_ha = 0.0
        if z_geom is not None and not z_geom.is_empty and len(fx) > 0:
            if not z_geom.is_valid:
                z_geom = shapely.make_valid(z_geom)
            minx, miny, maxx, maxy = z_geom.bounds
            in_bbox = (fx >= minx) & (fx <= maxx) & (fy >= miny) & (fy <= maxy)
            if np.any(in_bbox):
                sub_x = fx[in_bbox]
                sub_y = fy[in_bbox]
                if has_contains_xy:
                    inside = shapely.contains_xy(z_geom, sub_x, sub_y)
                else:
                    pz = prep(z_geom)
                    inside = np.array([pz.contains(Point(x, y)) for x, y in zip(sub_x, sub_y)], dtype=bool)
                if cell_area_ha_const is not None:
                    flooded_ha = float(np.count_nonzero(inside) * cell_area_ha_const)
                else:
                    flooded_ha = float(f_area_ha[in_bbox][inside].sum())

        exposed = 0
        for b_geom in bldg_by_zone.get(zid, ()):
            if building_intersects_flood(b_geom, flooded, dem_transform, inv_t, is_axis_aligned):
                exposed += 1

        answer[str(zid)] = {
            "flooded_ha": round(flooded_ha, 1) + 0.0,
            "buildings_exposed": int(exposed),
        }

    with open("answer.json", "w", encoding="utf-8") as f_out:
        json.dump(answer, f_out, indent=2)


if __name__ == "__main__":
    main()
```
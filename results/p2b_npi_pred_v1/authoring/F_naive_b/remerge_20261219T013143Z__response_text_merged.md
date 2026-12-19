```python
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.features
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Point
from shapely.ops import linemerge


def norm_token(val: str) -> str:
    t = re.sub(r"[^a-z0-9]", "", str(val).strip().lower())
    aliases = {
        "egm08": "egm2008",
        "navd1988": "navd88",
        "ngvd1929": "ngvd29",
    }
    return aliases.get(t, t)


def discover_inputs(data_dir: Path, prompt_text: str):
    referenced = [Path(m) for m in re.findall(r"data/[A-Za-z0-9_./-]+", prompt_text)]
    all_files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    candidates = [p for p in referenced if p.is_file()] + [p for p in all_files if p not in referenced]

    tifs = [p for p in candidates if p.suffix.lower() in {".tif", ".tiff"}]
    csvs = [p for p in candidates if p.suffix.lower() == ".csv"]
    vecs = [p for p in candidates if p.suffix.lower() in {".geojson", ".gpkg", ".shp", ".json"}]

    dem_path = next((p for p in tifs if re.search(r"dem|dtm|elev", p.stem, re.I)), tifs[0])
    datum_path = next((p for p in tifs if p != dem_path), None)
    gauges_path = next((p for p in csvs if re.search(r"gauge|station|obs", p.stem, re.I)), csvs[0])

    buildings_path = zones_path = vertices_path = centerline_path = None
    vec_meta = []
    for p in vecs:
        gdf = gpd.read_file(p)
        cols_lower = {c.lower(): c for c in gdf.columns}
        gtypes = set(gdf.geom_type.dropna().unique())
        vec_meta.append((p, gdf, cols_lower, gtypes))

    for p, gdf, cols, gtypes in vec_meta:
        stem = p.stem.lower()
        if buildings_path is None and ("bldg" in stem or "build" in stem or "bldg_id" in cols or "building_id" in cols):
            buildings_path = (p, gdf)
        elif vertices_path is None and (
            "vert" in stem or "chainage" in stem or (gtypes <= {"Point", "MultiPoint"} and any("km" in c or "chain" in c for c in cols))
        ):
            vertices_path = (p, gdf)
        elif centerline_path is None and (
            "centerline" in stem or "centreline" in stem or gtypes <= {"LineString", "MultiLineString"}
        ):
            centerline_path = (p, gdf)
        elif zones_path is None and ("zone" in stem or "zone_id" in cols):
            zones_path = (p, gdf)

    used = {x[0] for x in (buildings_path, vertices_path, centerline_path, zones_path) if x is not None}
    for p, gdf, cols, gtypes in vec_meta:
        if p in used:
            continue
        if centerline_path is None and (gtypes & {"LineString", "MultiLineString"}):
            centerline_path = (p, gdf)
        elif vertices_path is None and (gtypes & {"Point", "MultiPoint"}):
            vertices_path = (p, gdf)
        elif zones_path is None and "zone_id" in cols and "bldg_id" not in cols:
            zones_path = (p, gdf)
        elif buildings_path is None:
            buildings_path = (p, gdf)

    return dem_path, datum_path, gauges_path, centerline_path[1], vertices_path[1], zones_path[1], buildings_path[1]


def find_col(columns, exact_names, substrs=()):
    col_map = {c.lower(): c for c in columns}
    for name in exact_names:
        if name.lower() in col_map:
            return col_map[name.lower()]
    for sub in substrs:
        for cl, orig in col_map.items():
            if sub in cl:
                return orig
    return None


def sample_datum_band(src, band_idx: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    raw = src.read(band_idx, masked=True)
    scale = src.scales[band_idx - 1] if src.scales else 1.0
    offset = src.offsets[band_idx - 1] if src.offsets else 0.0
    unit = (src.units[band_idx - 1] or "").lower() if src.units else ""
    u_fac = 0.01 if ("cm" in unit or "centimet" in unit) else (0.001 if ("mm" in unit or "millimet" in unit) else 1.0)

    valid = (~np.ma.getmaskarray(raw)) & np.isfinite(raw.data)
    grid = (raw.data.astype(np.float64) * scale + offset) * u_fac
    h, w = grid.shape

    if not valid.all() and valid.any():
        _, nearest_idx = ndi.distance_transform_edt(~valid, return_indices=True)
        filled = grid[nearest_idx[0], nearest_idx[1]]
    else:
        filled = grid

    inv_t = ~src.transform
    out = np.empty(len(xs), dtype=np.float64)
    for i, (x, y) in enumerate(zip(xs, ys)):
        cf, rf = inv_t * (float(x), float(y))
        u, v = cf - 0.5, rf - 0.5
        c0, r0 = int(np.floor(u)), int(np.floor(v))
        c1, r1 = c0 + 1, r0 + 1
        if 0 <= r0 and r1 < h and 0 <= c0 and c1 < w:
            p_valid = valid[r0 : r1 + 1, c0 : c1 + 1]
            patch = grid[r0 : r1 + 1, c0 : c1 + 1]
            if p_valid.all() and (patch.max() - patch.min()) < 0.05:
                du, dv = u - c0, v - r0
                out[i] = (1.0 - dv) * ((1.0 - du) * patch[0, 0] + du * patch[0, 1]) + dv * (
                    (1.0 - du) * patch[1, 0] + du * patch[1, 1]
                )
                continue
        cc = int(np.clip(np.floor(cf), 0, w - 1))
        rr = int(np.clip(np.floor(rf), 0, h - 1))
        out[i] = filled[rr, cc]
    return out


def extract_lines(geoms):
    parts = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        if g.geom_type == "LineString":
            parts.append(g)
        elif g.geom_type == "MultiLineString":
            parts.extend(p for p in g.geoms if not p.is_empty)
        elif hasattr(g, "geoms"):
            parts.extend(extract_lines(g.geoms))
    merged = linemerge(parts)
    if merged.is_empty:
        return []
    return [merged] if merged.geom_type == "LineString" else list(merged.geoms)


def build_river_projector(centerline_w: gpd.GeoDataFrame, vertices_w: gpd.GeoDataFrame, km_col: str):
    lines = extract_lines(centerline_w.geometry)
    verts = vertices_w.explode(index_parts=False)
    verts = verts[~verts.geometry.isna() & ~verts.geometry.is_empty & verts[km_col].notna()]
    v_xy = np.column_stack([verts.geometry.x.to_numpy(float), verts.geometry.y.to_numpy(float)])
    v_km = verts[km_col].to_numpy(float)
    v_pts = [Point(xy[0], xy[1]) for xy in v_xy]

    if len(lines) == 1:
        assigned = [list(range(len(v_pts)))]
    else:
        assigned = [[] for _ in lines]
        for vi, pt in enumerate(v_pts):
            dists = [ls.distance(pt) for ls in lines]
            d_min = min(dists)
            for li, d in enumerate(dists):
                if d <= d_min + 1.0:
                    assigned[li].append(vi)

    seg_a_list, seg_b_list, seg_lid_list, seg_s0_list, seg_len_list = [], [], [], [], []
    sub_xy_list, sub_seg_list = [], []
    profiles = []

    for lid, ls in enumerate(lines):
        coords = np.asarray(ls.coords, dtype=np.float64)[:, :2]
        dxy = coords[1:] - coords[:-1]
        lens = np.hypot(dxy[:, 0], dxy[:, 1])
        cum_s = np.concatenate(([0.0], np.cumsum(lens)))

        u_vals, km_vals = [], []
        for vi in assigned[lid]:
            px, py = v_xy[vi]
            dc = np.hypot(coords[:, 0] - px, coords[:, 1] - py)
            k_min = int(np.argmin(dc))
            u = float(cum_s[k_min]) if dc[k_min] < 0.1 else float(ls.project(v_pts[vi]))
            u_vals.append(u)
            km_vals.append(v_km[vi])

        if len(u_vals) < 2:
            v_tree = cKDTree(v_xy)
            _, idx_ends = v_tree.query([coords[0], coords[-1]])
            u_vals = [0.0, float(cum_s[-1])]
            km_vals = [float(v_km[idx_ends[0]]), float(v_km[idx_ends[1]])]

        prof_df = pd.DataFrame({"u": np.round(u_vals, 6), "km": km_vals}).groupby("u", as_index=False)["km"].mean()
        prof_df = prof_df.sort_values("u")
        profiles.append((prof_df["u"].to_numpy(float), prof_df["km"].to_numpy(float)))

        for k in range(len(lens)):
            if lens[k] <= 1e-9:
                continue
            seg_idx = len(seg_a_list)
            a_pt, b_pt = coords[k], coords[k + 1]
            seg_a_list.append(a_pt)
            seg_b_list.append(b_pt)
            seg_lid_list.append(lid)
            seg_s0_list.append(cum_s[k])
            seg_len_list.append(lens[k])

            n_steps = max(1, int(np.ceil(lens[k] / 5.0)))
            ts = np.linspace(0.0, 1.0, n_steps + 1)[:, None]
            pts = a_pt[None, :] + ts * (b_pt - a_pt)[None, :]
            sub_xy_list.append(pts)
            sub_seg_list.append(np.full(len(pts), seg_idx, dtype=np.int32))

    seg_a = np.asarray(seg_a_list, dtype=np.float64)
    seg_ab = np.asarray(seg_b_list, dtype=np.float64) - seg_a
    seg_ab2 = seg_ab[:, 0] ** 2 + seg_ab[:, 1] ** 2
    seg_lid = np.asarray(seg_lid_list, dtype=np.int32)
    seg_s0 = np.asarray(seg_s0_list, dtype=np.float64)
    seg_len = np.asarray(seg_len_list, dtype=np.float64)

    sub_xy = np.vstack(sub_xy_list)
    sub_seg = np.concatenate(sub_seg_list)
    tree = cKDTree(sub_xy)
    n_segs = len(seg_a)
    k_q = min(4, len(sub_xy))

    def project_km(xy: np.ndarray) -> np.ndarray:
        _, s_idx = tree.query(xy, k=k_q, workers=-1)
        if k_q == 1:
            s_idx = s_idx[:, None]
        base = sub_seg[s_idx]
        cands = np.hstack(
            [
                base,
                np.clip(base[:, 0:1] - 1, 0, n_segs - 1),
                np.clip(base[:, 0:1] + 1, 0, n_segs - 1),
            ]
        )
        best_d2 = np.full(len(xy), np.inf, dtype=np.float64)
        best_j = np.zeros(len(xy), dtype=np.int32)
        best_t = np.zeros(len(xy), dtype=np.float64)

        for col in range(cands.shape[1]):
            cj = cands[:, col]
            ap = xy - seg_a[cj]
            ab = seg_ab[cj]
            t = np.clip((ap[:, 0] * ab[:, 0] + ap[:, 1] * ab[:, 1]) / seg_ab2[cj], 0.0, 1.0)
            dx = ap[:, 0] - t * ab[:, 0]
            dy = ap[:, 1] - t * ab[:, 1]
            d2 = dx * dx + dy * dy
            imp = d2 < best_d2
            best_d2[imp] = d2[imp]
            best_j[imp] = cj[imp]
            best_t[imp] = t[imp]

        s_proj = seg_s0[best_j] + best_t * seg_len[best_j]
        if len(profiles) == 1:
            return np.interp(s_proj, profiles[0][0], profiles[0][1])

        out_km = np.empty(len(xy), dtype=np.float64)
        lids = seg_lid[best_j]
        for lid, (u_arr, km_arr) in enumerate(profiles):
            m = lids == lid
            if m.any():
                out_km[m] = np.interp(s_proj[m], u_arr, km_arr)
        return out_km

    return project_km


def main():
    prompt_path = Path("prompt.md")
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else ""

    dec_match = re.search(r"rounded\s+to\s+(\d+)\s+decimal", prompt_text, re.I)
    decimals = int(dec_match.group(1)) if dec_match else 1

    depth_match = re.search(
        r"(?:water\s+|inundation\s+|flood\s+)?depth\s*(?:>=|>|of\s+at\s+least|exceeding|above)\s*(\d+(?:\.\d+)?)\s*(cm|mm|m)\b",
        prompt_text,
        re.I,
    )
    min_depth_m = 0.0
    if depth_match:
        d_val, d_unit = float(depth_match.group(1)), depth_match.group(2).lower()
        min_depth_m = d_val * (0.01 if d_unit == "cm" else (0.001 if d_unit == "mm" else 1.0))

    dem_path, datum_path, gauges_path, centerline_gdf, vertices_gdf, zones_gdf, buildings_gdf = discover_inputs(
        Path("data"), prompt_text
    )

    with rasterio.open(dem_path) as dem_src:
        dem_crs = dem_src.crs
        dem_transform = dem_src.transform
        dem_raw = dem_src.read(1, masked=True)
        dem_scale = dem_src.scales[0] if dem_src.scales else 1.0
        dem_offset = dem_src.offsets[0] if dem_src.offsets else 0.0
        dem_unit = (dem_src.units[0] or "").lower() if dem_src.units else ""
        dem_ufac = 0.01 if "cm" in dem_unit else (0.001 if "mm" in dem_unit else 1.0)
        valid_dem = (~np.ma.getmaskarray(dem_raw)) & np.isfinite(dem_raw.data)
        dem = (dem_raw.data.astype(np.float64) * dem_scale + dem_offset) * dem_ufac

    utm_crs = zones_gdf.to_crs("EPSG:4326").estimate_utm_crs()
    if dem_crs.is_projected:
        unit_factor = dem_crs.axis_info[0].unit_conversion_factor
        det = abs(dem_transform.a * dem_transform.e - dem_transform.b * dem_transform.d)
        if dem_crs.to_epsg() == 3857 or "pseudo-mercator" in (dem_crs.name or "").lower():
            work_crs = utm_crs
            r_idx = np.arange(dem.shape[0], dtype=np.float64) + 0.5
            y_merc = dem_transform.f + r_idx * dem_transform.e
            lat_rad = 2.0 * np.arctan(np.exp(y_merc / 6378137.0)) - 0.5 * np.pi
            cell_area_m2 = (det * (unit_factor**2) * (np.cos(lat_rad) ** 2))[:, None]
        else:
            cell_area_m2 = float(det * (unit_factor**2))
            work_crs = dem_crs if abs(unit_factor - 1.0) < 1e-6 else utm_crs
    else:
        work_crs = utm_crs
        ellps = dem_crs.ellipsoid
        a_ell = ellps.semi_major_metre
        inv_f = ellps.inverse_flattening
        f_ell = 0.0 if not inv_f else 1.0 / inv_f
        e2 = 2.0 * f_ell - f_ell * f_ell
        det_rad2 = abs(dem_transform.a * dem_transform.e - dem_transform.b * dem_transform.d) * (np.pi / 180.0) ** 2
        if dem_transform.d == 0.0:
            r_idx = np.arange(dem.shape[0], dtype=np.float64) + 0.5
            lat_rad = np.deg2rad(dem_transform.f + r_idx * dem_transform.e)[:, None]
        else:
            rr, cc = np.indices(dem.shape, dtype=np.float64)
            lat_rad = np.deg2rad(dem_transform.f + (cc + 0.5) * dem_transform.d + (rr + 0.5) * dem_transform.e)
        sin_lat = np.sin(lat_rad)
        denom = 1.0 - e2 * sin_lat * sin_lat
        cell_area_m2 = (a_ell * a_ell * (1.0 - e2) * np.cos(lat_rad) / (denom * denom)) * det_rad2

    vert_km_col = find_col(vertices_gdf.columns, ["river_km", "chainage_km", "km"], ["km", "chain"])
    project_km = build_river_projector(centerline_gdf.to_crs(work_crs), vertices_gdf.to_crs(work_crs), vert_km_col)

    gauges = pd.read_csv(gauges_path)
    time_col = find_col(gauges.columns, ["timestamp", "datetime", "date", "time"])
    if time_col is not None and prompt_text:
        ts_matches = re.findall(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?", prompt_text)
        if ts_matches:
            g_ts = pd.to_datetime(gauges[time_col], utc=True, errors="coerce")
            if len(ts_matches) == 1:
                t0 = pd.to_datetime(ts_matches[0], utc=True)
                sel = (g_ts == t0) if ("T" in ts_matches[0] or ":" in ts_matches[0]) else (g_ts.dt.date == t0.date())
                if sel.any():
                    gauges = gauges[sel].copy()
            elif len(ts_matches) >= 2:
                t0, t1 = pd.to_datetime(ts_matches[0], utc=True), pd.to_datetime(ts_matches[1], utc=True)
                sel = (g_ts >= min(t0, t1)) & (g_ts <= max(t0, t1))
                if sel.any():
                    gauges = gauges[sel].copy()

    g_km_col = find_col(gauges.columns, ["river_km", "chainage_km", "km"], ["km", "chain"])
    lon_col = find_col(gauges.columns, ["lon", "longitude", "x"], ["lon"])
    lat_col = find_col(gauges.columns, ["lat", "latitude", "y"], ["lat"])
    zero_col = find_col(gauges.columns, ["zero_height_m", "zero_m", "gauge_zero_m"], ["zero_height", "gauge_zero"])
    datum_col = find_col(gauges.columns, ["zero_datum", "vertical_datum", "datum"], ["datum"])
    stage_col = find_col(
        gauges.columns,
        ["W_cm", "W_m", "W_mm", "stage_cm", "stage_m", "water_level_cm", "water_level_m"],
        ["w_", "stage", "level"],
    )
    wse_direct_col = find_col(gauges.columns, ["wse_m", "water_surface_m"], ["wse"])

    if zero_col is not None and stage_col is not None:
        gauges = gauges[gauges[zero_col].notna() & gauges[stage_col].notna()].copy()
        sc_low = stage_col.lower()
        s_fac = 0.01 if sc_low.endswith("_cm") else (0.001 if sc_low.endswith("_mm") else 1.0)
        zc_low = zero_col.lower()
        z_fac = 0.01 if zc_low.endswith("_cm") else (0.001 if zc_low.endswith("_mm") else 1.0)
        gauges = gauges[gauges[stage_col] * s_fac > -50.0].copy()
        base_wse = gauges[zero_col].to_numpy(float) * z_fac + gauges[stage_col].to_numpy(float) * s_fac
    else:
        gauges = gauges[gauges[wse_direct_col].notna()].copy()
        base_wse = gauges[wse_direct_col].to_numpy(float)

    shifts = np.zeros(len(gauges), dtype=np.float64)
    if datum_path is not None and lon_col is not None and lat_col is not None:
        target_datum = "egm2008"
        if "_to_" in datum_path.stem.lower():
            target_datum = norm_token(datum_path.stem.lower().split("_to_")[-1])

        with rasterio.open(datum_path) as d_src:
            to_dcrs = pyproj.Transformer.from_crs("EPSG:4326", d_src.crs, always_xy=True)
            gx, gy = to_dcrs.transform(gauges[lon_col].to_numpy(float), gauges[lat_col].to_numpy(float))
            gx = np.asarray(gx, dtype=np.float64)
            gy = np.asarray(gy, dtype=np.float64)
            if d_src.crs.is_geographic:
                b_left, b_right = d_src.bounds.left, d_src.bounds.right
                wrap_pos = (gx < b_left) & ((gx + 360.0) >= b_left) & ((gx + 360.0) <= b_right)
                wrap_neg = (gx > b_right) & ((gx - 360.0) >= b_left) & ((gx - 360.0) <= b_right)
                gx[wrap_pos] += 360.0
                gx[wrap_neg] -= 360.0

            band_meta = {}
            for b in range(1, d_src.count + 1):
                desc = (d_src.descriptions[b - 1] or "") if d_src.descriptions else ""
                tags_str = " ".join(str(v) for v in d_src.tags(b).values())
                band_meta[b] = norm_token(desc + " " + tags_str)

            req_bands = np.ones(len(gauges), dtype=np.int32)
            need_shift = np.ones(len(gauges), dtype=bool)
            if datum_col is not None:
                for idx_g, d_val in enumerate(gauges[datum_col]):
                    if pd.notna(d_val):
                        nd = norm_token(d_val)
                        if nd == target_datum:
                            need_shift[idx_g] = False
                        elif d_src.count > 1:
                            for b, meta_str in band_meta.items():
                                if nd and nd in meta_str:
                                    req_bands[idx_g] = b
                                    break

            for b in np.unique(req_bands[need_shift]):
                sel = need_shift & (req_bands == b)
                shifts[sel] = sample_datum_band(d_src, int(b), gx[sel], gy[sel])

    gauges["wse_target"] = base_wse + shifts

    if g_km_col is None or gauges[g_km_col].isna().any():
        to_work = pyproj.Transformer.from_crs("EPSG:4326", work_crs, always_xy=True)
        gwx, gwy = to_work.transform(gauges[lon_col].to_numpy(float), gauges[lat_col].to_numpy(float))
        proj_g_km = project_km(np.column_stack([gwx, gwy]))
        if g_km_col is None:
            g_km_col = "_river_km"
            gauges[g_km_col] = proj_g_km
        else:
            miss = gauges[g_km_col].isna().to_numpy()
            gauges.loc[miss, g_km_col] = proj_g_km[miss]

    g_prof = gauges.groupby(g_km_col, as_index=False)["wse_target"].mean().sort_values(g_km_col)
    gk = g_prof[g_km_col].to_numpy(float)
    gwse = g_prof["wse_target"].to_numpy(float)

    v_rows, v_cols = np.nonzero(valid_dem)
    px_km = np.empty(len(v_rows), dtype=np.float64)
    dem_to_work = None if dem_crs == work_crs else pyproj.Transformer.from_crs(dem_crs, work_crs, always_xy=True)

    chunk_size = 500_000
    a_t, b_t, c_t, d_t, e_t, f_t = (
        dem_transform.a,
        dem_transform.b,
        dem_transform.c,
        dem_transform.d,
        dem_transform.e,
        dem_transform.f,
    )
    for start in range(0, len(v_rows), chunk_size):
        end = min(start + chunk_size, len(v_rows))
        cf = v_cols[start:end].astype(np.float64) + 0.5
        rf = v_rows[start:end].astype(np.float64) + 0.5
        xd = c_t + a_t * cf + b_t * rf
        yd = f_t + d_t * cf + e_t * rf
        if dem_to_work is not None:
            xw, yw = dem_to_work.transform(xd, yd)
            xy_chunk = np.column_stack([xw, yw])
        else:
            xy_chunk = np.column_stack([xd, yd])
        px_km[start:end] = project_km(xy_chunk)

    centerline_dem = centerline_gdf.to_crs(dem_crs)
    river_geoms = [g for g in centerline_dem.geometry if g is not None and not g.is_empty]
    river_mask = rasterio.features.rasterize(
        river_geoms,
        out_shape=dem.shape,
        transform=dem_transform,
        all_touched=True,
        dtype="uint8",
    ).astype(bool)

    wse_valid = np.interp(px_km, gk, gwse)
    if len(gk) >= 2 and (px_km.min() < gk[0] or px_km.max() > gk[-1]):
        rv_on_valid = river_mask[v_rows, v_cols]
        rv_km = px_km[rv_on_valid]
        rv_dem = dem[v_rows[rv_on_valid], v_cols[rv_on_valid]]
        in_rng = (rv_km >= gk[0]) & (rv_km <= gk[-1])
        if in_rng.any():
            med_depth = float(np.median(np.interp(rv_km[in_rng], gk, gwse) - rv_dem[in_rng]))
            if med_depth > 0.5:
                slope_lo = (gwse[1] - gwse[0]) / (gk[1] - gk[0])
                slope_hi = (gwse[-1] - gwse[-2]) / (gk[-1] - gk[-2])
                low_rv = rv_km < gk[0]
                if low_rv.any() and np.median(gwse[0] - rv_dem[low_rv]) <= 0.0:
                    ext_lo = gwse[0] + slope_lo * (rv_km[low_rv] - gk[0])
                    if np.median(ext_lo - rv_dem[low_rv]) > 0.25 * med_depth:
                        m_lo = px_km < gk[0]
                        wse_valid[m_lo] = gwse[0] + slope_lo * (px_km[m_lo] - gk[0])
                high_rv = rv_km > gk[-1]
                if high_rv.any() and np.median(gwse[-1] - rv_dem[high_rv]) <= 0.0:
                    ext_hi = gwse[-1] + slope_hi * (rv_km[high_rv] - gk[-1])
                    if np.median(ext_hi - rv_dem[high_rv]) > 0.25 * med_depth:
                        m_hi = px_km > gk[-1]
                        wse_valid[m_hi] = gwse[-1] + slope_hi * (px_km[m_hi] - gk[-1])

    dem_valid_vals = dem[v_rows, v_cols]
    wet_0 = np.zeros(dem.shape, dtype=bool)
    wet_0[v_rows, v_cols] = wse_valid > dem_valid_vals

    labels, _ = ndi.label(wet_0, structure=np.ones((3, 3), dtype=int))
    seed_labels = np.unique(labels[river_mask & (labels > 0)])
    if len(seed_labels) == 0 and wet_0.any():
        dilated = ndi.binary_dilation(river_mask, structure=np.ones((3, 3), dtype=bool))
        seed_labels = np.unique(labels[dilated & (labels > 0)])

    flooded = np.isin(labels, seed_labels) if len(seed_labels) > 0 else np.zeros(dem.shape, dtype=bool)
    if min_depth_m > 0.0:
        depth_ok = np.zeros(dem.shape, dtype=bool)
        depth_ok[v_rows, v_cols] = (wse_valid - dem_valid_vals) >= min_depth_m
        flooded &= depth_ok

    zone_col = find_col(zones_gdf.columns, ["ZONE_ID", "zone_id", "id"], ["zone"])
    zones_dem = zones_gdf.to_crs(dem_crs).copy()
    zones_dem[zone_col] = zones_dem[zone_col].astype(str)
    zone_order = list(dict.fromkeys(zones_dem[zone_col]))
    zone_geoms = {
        zid: [g for g in grp.geometry if g is not None and not g.is_empty]
        for zid, grp in zones_dem.groupby(zone_col, sort=False)
    }

    buildings_dem = buildings_gdf.to_crs(dem_crs).copy()
    buildings_dem = buildings_dem[~buildings_dem.geometry.isna() & ~buildings_dem.geometry.is_empty].copy()
    b_zone_col = find_col(buildings_dem.columns, [zone_col, "ZONE_ID", "zone_id"], ["zone"])
    bldg_id_col = find_col(buildings_dem.columns, ["bldg_id", "building_id", "id"], ["bldg", "build"])

    if b_zone_col is None or buildings_dem[b_zone_col].isna().any():
        if b_zone_col is None:
            b_zone_col = "_zone_id"
            buildings_dem[b_zone_col] = pd.NA
        miss_mask = buildings_dem[b_zone_col].isna()
        miss_pts = buildings_dem.loc[miss_mask].geometry.representative_point().to_numpy()
        valid_zones = zones_dem[~zones_dem.geometry.isna() & ~zones_dem.geometry.is_empty]
        z_tree = shapely.STRtree(np.asarray(valid_zones.geometry, dtype=object))
        p_idx, z_idx = z_tree.query(miss_pts, predicate="intersects")
        assigned_z = pd.Series(pd.NA, index=buildings_dem.loc[miss_mask].index, dtype="object")
        if len(p_idx) > 0:
            _, first_occ = np.unique(p_idx, return_index=True)
            z_ids = valid_zones[zone_col].to_numpy()[z_idx[first_occ]]
            assigned_z.iloc[p_idx[first_occ]] = z_ids
        buildings_dem.loc[miss_mask, b_zone_col] = assigned_z

    buildings_dem[b_zone_col] = buildings_dem[b_zone_col].astype(str)

    exposed_counts = {}
    f_rows, f_cols = np.nonzero(flooded)
    if len(f_rows) > 0 and len(buildings_dem) > 0:
        r0 = f_rows.astype(np.float64)
        c0 = f_cols.astype(np.float64)
        r1 = r0 + 1.0
        c1 = c0 + 1.0
        if b_t == 0.0 and d_t == 0.0:
            x0, x1 = c_t + a_t * c0, c_t + a_t * c1
            y0, y1 = f_t + e_t * r0, f_t + e_t * r1
            flood_cells = shapely.box(
                np.minimum(x0, x1),
                np.minimum(y0, y1),
                np.maximum(x0, x1),
                np.maximum(y0, y1),
            )
        else:
            corners = np.empty((len(f_rows), 5, 2), dtype=np.float64)
            for idx_c, (cc, rr) in enumerate(((c0, r0), (c1, r0), (c1, r1), (c0, r1), (c0, r0))):
                corners[:, idx_c, 0] = c_t + a_t * cc + b_t * rr
                corners[:, idx_c, 1] = f_t + d_t * cc + e_t * rr
            flood_cells = shapely.polygons(corners)

        cell_tree = shapely.STRtree(flood_cells)
        hit_b_idx, _ = cell_tree.query(np.asarray(buildings_dem.geometry, dtype=object), predicate="intersects")
        if len(hit_b_idx) > 0:
            exposed_df = buildings_dem.iloc[np.unique(hit_b_idx)]
            if bldg_id_col is not None and exposed_df[bldg_id_col].notna().all():
                exposed_counts = exposed_df.groupby(b_zone_col)[bldg_id_col].nunique().to_dict()
            else:
                exposed_counts = exposed_df.groupby(b_zone_col).size().to_dict()

    area_grid = np.broadcast_to(cell_area_m2, dem.shape)
    answer = {}
    for zid in zone_order:
        geoms = zone_geoms.get(zid, [])
        if geoms and len(f_rows) > 0:
            z_mask = rasterio.features.geometry_mask(
                geoms,
                out_shape=dem.shape,
                transform=dem_transform,
                invert=True,
                all_touched=False,
            )
            ha = round(float(area_grid[flooded & z_mask].sum()) / 10000.0, decimals)
            ha = 0.0 if ha == 0 else ha
        else:
            ha = 0.0
        answer[zid] = {
            "flooded_ha": float(ha),
            "buildings_exposed": int(exposed_counts.get(zid, 0)),
        }

    Path("answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
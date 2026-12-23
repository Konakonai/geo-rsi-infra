```python
from collections import deque
import heapq
import json
import math
from pathlib import Path
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import scipy.ndimage as ndi


DIRS = [
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
]


def discover_inputs(data_dir: Path, prompt_text: str):
    files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    raster_exts = {".tif", ".tiff", ".vrt", ".img"}
    vector_exts = {".geojson", ".json", ".gpkg", ".shp"}

    rasters = [p for p in files if p.suffix.lower() in raster_exts]
    vectors = [p for p in files if p.suffix.lower() in vector_exts]

    def score_file(p: Path, keywords: tuple[str, ...]) -> tuple[int, int, str]:
        in_prompt = int(p.as_posix() in prompt_text or p.name in prompt_text)
        kw_hit = int(any(k in p.stem.lower() for k in keywords))
        return (-in_prompt, -kw_hit, p.name)

    rasters.sort(key=lambda p: score_file(p, ("dem", "elev", "dtm", "terrain")))
    vectors.sort(key=lambda p: score_file(p, ("pour", "gauge", "outlet", "station", "point")))

    if not rasters or not vectors:
        raise FileNotFoundError("Could not locate DEM raster and pour points vector inside ./data/")
    return rasters[0], vectors[0]


def fill_depressions(work_dem: np.ndarray, valid: np.ndarray, is_boundary: np.ndarray) -> np.ndarray:
    h, w = work_dem.shape
    hp, wp = h + 2, w + 2

    dem_pad = np.zeros((hp, wp), dtype=np.float64)
    dem_pad[1:-1, 1:-1] = work_dem

    closed_pad = np.ones((hp, wp), dtype=np.uint8)
    closed_pad[1:-1, 1:-1] = (~valid).astype(np.uint8)

    bnd_pad = np.zeros((hp, wp), dtype=bool)
    bnd_pad[1:-1, 1:-1] = is_boundary
    closed_pad[bnd_pad] = 1

    closed = bytearray(closed_pad.tobytes())
    z_list = dem_pad.ravel().tolist()

    bnd_idx = np.flatnonzero(bnd_pad).tolist()
    heap = [(z_list[i], i) for i in bnd_idx]
    heapq.heapify(heap)

    offsets = (-wp - 1, -wp, -wp + 1, -1, 1, wp - 1, wp, wp + 1)
    heappop = heapq.heappop
    heappush = heapq.heappush
    pit = deque()
    pit_append = pit.append
    pit_popleft = pit.popleft

    while heap:
        z, idx = heappop(heap)
        for off in offsets:
            ni = idx + off
            if not closed[ni]:
                closed[ni] = 1
                nz = z_list[ni]
                if nz <= z:
                    z_list[ni] = z
                    pit_append(ni)
                else:
                    heappush(heap, (nz, ni))
        while pit:
            p_idx = pit_popleft()
            for off in offsets:
                ni = p_idx + off
                if not closed[ni]:
                    closed[ni] = 1
                    nz = z_list[ni]
                    if nz <= z:
                        z_list[ni] = z
                        pit_append(ni)
                    else:
                        heappush(heap, (nz, ni))

    return np.array(z_list, dtype=np.float64).reshape(hp, wp)[1:-1, 1:-1]


def resolve_flats(flooded: np.ndarray, valid: np.ndarray, is_boundary: np.ndarray):
    h, w = flooded.shape
    hp, wp = h + 2, w + 2

    f_pad = np.full((hp, wp), np.inf, dtype=np.float64)
    f_pad[1:-1, 1:-1] = np.where(valid, flooded, np.inf)

    v_pad = np.zeros((hp, wp), dtype=bool)
    v_pad[1:-1, 1:-1] = valid

    min_nbr = np.minimum.reduce([f_pad[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w] for dr, dc in DIRS])
    has_lower = valid & (min_nbr < flooded)
    is_flat = valid & (~is_boundary) & (~has_lower)

    if not np.any(is_flat):
        return is_flat, np.zeros((h, w), dtype=np.int64)

    drain_pad = np.zeros((hp, wp), dtype=bool)
    drain_pad[1:-1, 1:-1] = valid & (~is_flat)

    has_same_drain = np.zeros((h, w), dtype=bool)
    has_higher = np.zeros((h, w), dtype=bool)
    for dr, dc in DIRS:
        r_sl = slice(1 + dr, 1 + dr + h)
        c_sl = slice(1 + dc, 1 + dc + w)
        nbr_f = f_pad[r_sl, c_sl]
        has_same_drain |= drain_pad[r_sl, c_sl] & (nbr_f == flooded)
        has_higher |= v_pad[r_sl, c_sl] & (nbr_f > flooded)

    low_seeds_pad = np.zeros((hp, wp), dtype=bool)
    low_seeds_pad[1:-1, 1:-1] = is_flat & has_same_drain

    high_seeds_pad = np.zeros((hp, wp), dtype=bool)
    high_seeds_pad[1:-1, 1:-1] = is_flat & has_higher

    flat_pad = np.zeros((hp, wp), dtype=np.uint8)
    flat_pad[1:-1, 1:-1] = is_flat.astype(np.uint8)
    flat_bytes = flat_pad.tobytes()

    z_pad = np.zeros((hp, wp), dtype=np.float64)
    z_pad[1:-1, 1:-1] = flooded
    z_list = z_pad.ravel().tolist()
    offsets = (-wp - 1, -wp, -wp + 1, -1, 1, wp - 1, wp, wp + 1)

    def bfs_flat(seed_pad: np.ndarray) -> np.ndarray:
        avail = bytearray(flat_bytes)
        dist = [0] * (hp * wp)
        seeds = np.flatnonzero(seed_pad).tolist()
        for s in seeds:
            avail[s] = 0
            dist[s] = 1
        q = deque(seeds)
        q_popleft = q.popleft
        q_append = q.append
        while q:
            u = q_popleft()
            zu = z_list[u]
            nd = dist[u] + 1
            for off in offsets:
                ni = u + off
                if avail[ni] and z_list[ni] == zu:
                    avail[ni] = 0
                    dist[ni] = nd
                    q_append(ni)
        return np.array(dist, dtype=np.int64).reshape(hp, wp)[1:-1, 1:-1]

    low_dist = bfs_flat(low_seeds_pad)
    high_step = bfs_flat(high_seeds_pad)

    h_max = int(high_step.max())
    away = np.where(high_step > 0, h_max - high_step + 1, 0)
    flat_height = np.where(is_flat, 2 * low_dist + away, 0)
    return is_flat, flat_height


def compute_d8_targets(
    flooded: np.ndarray,
    valid: np.ndarray,
    is_flat: np.ndarray,
    flat_height: np.ndarray,
    dir_dists: list,
) -> np.ndarray:
    h, w = flooded.shape
    hp, wp = h + 2, w + 2

    idx_pad = np.full((hp, wp), -1, dtype=np.int64)
    idx_pad[1:-1, 1:-1] = np.where(valid, np.arange(h * w, dtype=np.int64).reshape(h, w), -1)

    f_pad = np.full((hp, wp), np.inf, dtype=np.float64)
    f_pad[1:-1, 1:-1] = np.where(valid, flooded, np.inf)

    fh_pad = np.zeros((hp, wp), dtype=np.int64)
    fh_pad[1:-1, 1:-1] = flat_height

    draining = valid & (~is_flat)
    best_slope = np.zeros((h, w), dtype=np.float64)
    best_nbr_fh = np.full((h, w), np.iinfo(np.int64).max, dtype=np.int64)
    target = np.full((h, w), -1, dtype=np.int64)

    for (dr, dc), dist_d in zip(DIRS, dir_dists):
        r_sl = slice(1 + dr, 1 + dr + h)
        c_sl = slice(1 + dc, 1 + dc + w)
        nbr_idx = idx_pad[r_sl, c_sl]
        nbr_f = f_pad[r_sl, c_sl]
        nbr_fh = fh_pad[r_sl, c_sl]

        slope = (flooded - nbr_f) / dist_d
        better = draining & (nbr_idx >= 0) & (
            (slope > best_slope)
            | ((slope == best_slope) & (slope > 0.0) & (nbr_fh < best_nbr_fh))
        )
        best_slope = np.where(better, slope, best_slope)
        best_nbr_fh = np.where(better, nbr_fh, best_nbr_fh)
        target = np.where(better, nbr_idx, target)

    if np.any(is_flat):
        best_fslope = np.zeros((h, w), dtype=np.float64)
        for (dr, dc), dist_d in zip(DIRS, dir_dists):
            r_sl = slice(1 + dr, 1 + dr + h)
            c_sl = slice(1 + dc, 1 + dc + w)
            nbr_idx = idx_pad[r_sl, c_sl]
            nbr_f = f_pad[r_sl, c_sl]
            nbr_fh = fh_pad[r_sl, c_sl]

            same_elev = is_flat & (nbr_idx >= 0) & (nbr_f == flooded) & (nbr_fh < flat_height)
            fslope = np.where(same_elev, (flat_height - nbr_fh) / dist_d, 0.0)
            better = fslope > best_fslope
            best_fslope = np.where(better, fslope, best_fslope)
            target = np.where(better, nbr_idx, target)

    return target


def accumulate_flow(
    target: np.ndarray,
    valid: np.ndarray,
    orig_valid: np.ndarray,
    cell_area_m2: np.ndarray,
    raw_dem: np.ndarray,
):
    h, w = valid.shape
    n = h * w
    target_flat = target.ravel()
    valid_flat = valid.ravel()

    active_targets = target_flat[valid_flat & (target_flat >= 0)]
    in_deg = np.bincount(active_targets, minlength=n)

    area_list = np.where(valid, cell_area_m2, 0.0).ravel().tolist()
    elev_list = np.where(orig_valid, raw_dem, 0.0).ravel().tolist()
    cnt_list = orig_valid.astype(np.int64).ravel().tolist()
    target_list = target_flat.tolist()
    in_deg_list = in_deg.tolist()

    q = np.flatnonzero(valid_flat & (in_deg == 0)).tolist()
    while q:
        u = q.pop()
        t = target_list[u]
        if t >= 0:
            area_list[t] += area_list[u]
            elev_list[t] += elev_list[u]
            cnt_list[t] += cnt_list[u]
            d = in_deg_list[t] - 1
            in_deg_list[t] = d
            if d == 0:
                q.append(t)

    acc_area = np.array(area_list, dtype=np.float64).reshape(h, w)
    acc_elev = np.array(elev_list, dtype=np.float64).reshape(h, w)
    acc_cnt = np.array(cnt_list, dtype=np.int64).reshape(h, w)
    return acc_area, acc_elev, acc_cnt


def main():
    prompt_path = Path("prompt.md")
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

    area_dec_m = re.search(r"`catchment_km2`[^\n]*?rounded to (\d+) decimal", prompt_text, re.I)
    elev_dec_m = re.search(r"`mean_elev_m`[^\n]*?rounded to (\d+) decimal", prompt_text, re.I)
    area_decimals = int(area_dec_m.group(1)) if area_dec_m else 3
    elev_decimals = int(elev_dec_m.group(1)) if elev_dec_m else 2

    dem_path, points_path = discover_inputs(Path("data"), prompt_text)

    with rasterio.open(dem_path) as src:
        masked = src.read(1, masked=True)
        raw_dem = np.asarray(masked.data, dtype=np.float64)
        orig_valid = (~np.ma.getmaskarray(masked)) & np.isfinite(raw_dem)

        scale = src.scales[0] if src.scales else 1.0
        offset = src.offsets[0] if src.offsets else 0.0
        if scale != 1.0 or offset != 0.0:
            raw_dem = raw_dem * scale + offset

        transform = src.transform
        dem_crs = src.crs
        dem_bounds = src.bounds

    h, w = raw_dem.shape

    if np.all(orig_valid):
        valid = orig_valid
        work_dem = raw_dem
    else:
        inv_labels, _ = ndi.label(~orig_valid, structure=np.ones((3, 3), dtype=int))
        border_ids = (
            set(np.unique(inv_labels[0, :]).tolist())
            | set(np.unique(inv_labels[-1, :]).tolist())
            | set(np.unique(inv_labels[:, 0]).tolist())
            | set(np.unique(inv_labels[:, -1]).tolist())
        )
        border_ids.discard(0)
        ext_nodata = np.isin(inv_labels, list(border_ids)) if border_ids else np.zeros_like(orig_valid)
        valid = ~ext_nodata
        work_dem = raw_dem.copy()
        int_voids = valid & (~orig_valid)
        if np.any(int_voids):
            ind = ndi.distance_transform_edt(~orig_valid, return_distances=False, return_indices=True)
            work_dem[int_voids] = raw_dem[ind[0][int_voids], ind[1][int_voids]]

    v_pad = np.zeros((h + 2, w + 2), dtype=bool)
    v_pad[1:-1, 1:-1] = valid
    all_nbr_valid = np.logical_and.reduce(
        [v_pad[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w] for dr, dc in DIRS]
    )
    is_boundary = valid & (~all_nbr_valid)

    proj_crs = pyproj.CRS.from_user_input(dem_crs) if dem_crs is not None else None
    if proj_crs is not None and proj_crs.is_geographic:
        is_geographic = True
        geod = proj_crs.get_geod() or pyproj.Geod(ellps="WGS84")
        rows = np.arange(h, dtype=np.float64)
        c0 = float(w // 2)
        xs0 = transform.c + c0 * transform.a + rows * transform.b
        ys0 = transform.f + c0 * transform.d + rows * transform.e
        xs1, ys1 = xs0 + transform.a, ys0 + transform.d
        xs2, ys2 = xs1 + transform.b, ys1 + transform.e
        xs3, ys3 = xs0 + transform.b, ys0 + transform.e
        row_areas = np.empty(h, dtype=np.float64)
        for r in range(h):
            area, _ = geod.polygon_area_perimeter(
                [xs0[r], xs1[r], xs2[r], xs3[r]],
                [ys0[r], ys1[r], ys2[r], ys3[r]],
            )
            row_areas[r] = abs(area)
        cell_area_m2 = np.broadcast_to(row_areas[:, None], (h, w))

        mid_c = w * 0.5
        lon_c = transform.c + mid_c * transform.a + (rows + 0.5) * transform.b
        lat_c = transform.f + mid_c * transform.d + (rows + 0.5) * transform.e
        dir_dists = []
        for dr, dc in DIRS:
            lon_n = lon_c + dc * transform.a + dr * transform.b
            lat_n = lat_c + dc * transform.d + dr * transform.e
            _, _, d_m = geod.inv(lon_c, lat_c, lon_n, lat_n)
            dir_dists.append(d_m[:, None])
        min_step_m = float(min(np.min(dir_dists[0]), np.min(dir_dists[2])))
        ux = uy = 1.0
    else:
        is_geographic = False
        geod = None
        ux = uy = 1.0
        if proj_crs is not None and len(proj_crs.axis_info) >= 2:
            ux = float(proj_crs.axis_info[0].unit_conversion_factor or 1.0)
            uy = float(proj_crs.axis_info[1].unit_conversion_factor or 1.0)
        pixel_area = abs(transform.a * transform.e - transform.b * transform.d) * ux * uy
        cell_area_m2 = np.full((h, w), pixel_area, dtype=np.float64)
        dir_dists = [
            math.hypot((dc * transform.a + dr * transform.b) * ux, (dc * transform.d + dr * transform.e) * uy)
            for dr, dc in DIRS
        ]
        dx_m = math.hypot(transform.a * ux, transform.d * uy)
        dy_m = math.hypot(transform.b * ux, transform.e * uy)
        min_step_m = min(dx_m, dy_m)

    flooded = fill_depressions(work_dem, valid, is_boundary)
    is_flat, flat_height = resolve_flats(flooded, valid, is_boundary)
    target = compute_d8_targets(flooded, valid, is_flat, flat_height, dir_dists)
    acc_area, acc_elev, acc_cnt = accumulate_flow(target, valid, orig_valid, cell_area_m2, raw_dem)

    gdf = gpd.read_file(points_path)
    if dem_crs is not None:
        if gdf.crs is None:
            minx, miny, maxx, maxy = gdf.total_bounds
            in_dem_bounds = (
                dem_bounds.left <= minx
                and maxx <= dem_bounds.right
                and dem_bounds.bottom <= miny
                and maxy <= dem_bounds.top
            )
            if proj_crs is not None and proj_crs.is_projected and not in_dem_bounds and (
                -180.0 <= minx <= 180.0 and -90.0 <= miny <= 90.0
            ):
                gdf = gdf.set_crs("EPSG:4326").to_crs(dem_crs)
            else:
                gdf = gdf.set_crs(dem_crs)
        elif gdf.crs != dem_crs:
            gdf = gdf.to_crs(dem_crs)

    non_geom_cols = [c for c in gdf.columns if c != gdf.geometry.name]

    if "gauge_id" in non_geom_cols:
        id_col = "gauge_id"
    else:
        prompt_tokens = re.findall(r"`([A-Za-z0-9_]+)`", prompt_text)
        cand_ids = [t for t in prompt_tokens if t in non_geom_cols and "snap" not in t.lower()]
        if cand_ids:
            id_col = cand_ids[0]
        else:
            id_like = [c for c in non_geom_cols if c.lower() == "id" or c.lower().endswith("_id")]
            id_col = id_like[0] if id_like else non_geom_cols[0]

    if "snap_radius_m" in non_geom_cols:
        snap_col = "snap_radius_m"
    else:
        snap_cands = [c for c in non_geom_cols if "snap" in c.lower() or "radius" in c.lower()]
        snap_col = snap_cands[0] if snap_cands else None

    snap_match = re.search(r"snap[^\n0-9]*(\d+(?:\.\d+)?)\s*(km|m)\b", prompt_text, re.I)
    default_snap_m = (
        float(snap_match.group(1)) * (1000.0 if snap_match.group(2).lower() == "km" else 1.0)
        if snap_match
        else 0.0
    )

    inv_transform = ~transform
    answer = {}

    for _, row in gdf.iterrows():
        raw_id = row[id_col]
        if isinstance(raw_id, float) and raw_id.is_integer():
            gauge_id = str(int(raw_id))
        else:
            gauge_id = str(raw_id)

        if snap_col is not None and pd.notna(row[snap_col]):
            snap_r = float(row[snap_col])
            if snap_col.lower().endswith("_km"):
                snap_r *= 1000.0
        else:
            snap_r = default_snap_m

        geom = row.geometry
        pt = (
            geom.geoms[0]
            if geom.geom_type == "MultiPoint"
            else (geom if geom.geom_type == "Point" else geom.representative_point())
        )
        gx, gy = float(pt.x), float(pt.y)

        col_f, row_f = inv_transform * (gx, gy)
        r0 = int(math.floor(row_f))
        c0 = int(math.floor(col_f))
        r0_c = min(max(r0, 0), h - 1)
        c0_c = min(max(c0, 0), w - 1)

        pad = int(math.ceil(max(snap_r, 0.0) / min_step_m)) + 2
        r_min = max(0, r0_c - pad)
        r_max = min(h - 1, r0_c + pad)
        c_min = max(0, c0_c - pad)
        c_max = min(w - 1, c0_c + pad)

        rr, cc = np.meshgrid(
            np.arange(r_min, r_max + 1, dtype=np.int64),
            np.arange(c_min, c_max + 1, dtype=np.int64),
            indexing="ij",
        )
        xc = transform.c + (cc + 0.5) * transform.a + (rr + 0.5) * transform.b
        yc = transform.f + (cc + 0.5) * transform.d + (rr + 0.5) * transform.e

        if is_geographic:
            _, _, dist_m = geod.inv(np.full(xc.shape, gx), np.full(yc.shape, gy), xc, yc)
        else:
            dist_m = np.hypot((xc - gx) * ux, (yc - gy) * uy)

        win_valid = valid[r_min : r_max + 1, c_min : c_max + 1]
        cand = win_valid & (dist_m <= snap_r + 1e-9)

        if np.any(cand):
            c_rr = rr[cand]
            c_cc = cc[cand]
            c_acc = acc_area[r_min : r_max + 1, c_min : c_max + 1][cand]
            c_dist = dist_m[cand]
            best_k = int(np.lexsort((c_dist, -c_acc))[0])
            r_snap, c_snap = int(c_rr[best_k]), int(c_cc[best_k])
        elif 0 <= r0 < h and 0 <= c0 < w and valid[r0, c0]:
            r_snap, c_snap = r0, c0
        else:
            v_rr = rr[win_valid]
            v_cc = cc[win_valid]
            v_dist = dist_m[win_valid]
            best_k = int(np.argmin(v_dist))
            r_snap, c_snap = int(v_rr[best_k]), int(v_cc[best_k])

        catchment_km2 = round(float(acc_area[r_snap, c_snap]) / 1e6, area_decimals) + 0.0
        mean_elev_m = (
            round(float(acc_elev[r_snap, c_snap]) / int(acc_cnt[r_snap, c_snap]), elev_decimals) + 0.0
        )

        answer[gauge_id] = {
            "catchment_km2": catchment_km2,
            "mean_elev_m": mean_elev_m,
        }

    Path("answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
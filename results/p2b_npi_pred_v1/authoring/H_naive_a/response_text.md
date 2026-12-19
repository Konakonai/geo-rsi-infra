```python
from collections import deque
import heapq
import json
import math
from pathlib import Path
import re

import geopandas as gpd
import numpy as np
from pyproj import Geod
import rasterio


def discover_inputs(data_dir: Path, prompt_path: Path) -> tuple[Path, Path]:
    prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""
    mentioned = [Path(m) for m in re.findall(r"data/[^\s`'\",);]+", prompt_text)]

    dem_exts = {".tif", ".tiff"}
    vec_exts = {".geojson", ".gpkg", ".shp"}

    dem_path = next((p for p in mentioned if p.suffix.lower() in dem_exts and p.exists()), None)
    if dem_path is None:
        dem_candidates = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in dem_exts)
        if not dem_candidates:
            raise FileNotFoundError(f"No DEM raster found in {data_dir}")
        dem_path = dem_candidates[0]

    vec_path = next((p for p in mentioned if p.suffix.lower() in vec_exts and p.exists()), None)
    if vec_path is None:
        vec_candidates = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in vec_exts)
        if not vec_candidates:
            raise FileNotFoundError(f"No pour points vector file found in {data_dir}")
        vec_path = vec_candidates[0]

    return dem_path, vec_path


def priority_flood(elev: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wang & Liu (2006) / Barnes et al. (2014) Priority-Flood depression filling on a 1-cell-padded grid."""
    h2, w2 = elev.shape
    h, w = h2 - 2, w2 - 2

    valid_interior = valid.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            valid_interior[1:-1, 1:-1] &= valid[1 + dr : h + 1 + dr, 1 + dc : w + 1 + dc]
    is_boundary = valid & (~valid_interior)

    filled_l = elev.ravel().tolist()
    closed = bytearray((~valid).ravel().tobytes())

    open_heap = []
    for idx in np.flatnonzero(is_boundary).tolist():
        closed[idx] = 1
        open_heap.append((filled_l[idx], idx))
    heapq.heapify(open_heap)

    pit = deque()
    pit_append = pit.append
    pit_popleft = pit.popleft
    heappush = heapq.heappush
    heappop = heapq.heappop
    offsets = (-w2 - 1, -w2, -w2 + 1, -1, 1, w2 - 1, w2, w2 + 1)

    while open_heap or pit:
        if pit:
            c = pit_popleft()
            c_elev = filled_l[c]
        else:
            c_elev, c = heappop(open_heap)

        for off in offsets:
            n = c + off
            if not closed[n]:
                closed[n] = 1
                nz = filled_l[n]
                if nz <= c_elev:
                    filled_l[n] = c_elev
                    pit_append(n)
                else:
                    heappush(open_heap, (nz, n))

    filled = np.array(filled_l, dtype=np.float64).reshape(h2, w2)
    return filled, is_boundary


def compute_d8_flow_direction(
    filled: np.ndarray,
    valid: np.ndarray,
    is_boundary: np.ndarray,
    dx_m: float,
    dy_m: float,
) -> np.ndarray:
    """Compute D8 receiver 1D indices with Barnes et al. (2014) flat resolution."""
    h2, w2 = filled.shape
    h, w = h2 - 2, w2 - 2
    size = h2 * w2
    ddiag = math.hypot(dx_m, dy_m)

    dirs = [
        (0, 1, dx_m),
        (1, 0, dy_m),
        (0, -1, dx_m),
        (-1, 0, dy_m),
        (1, 1, ddiag),
        (1, -1, ddiag),
        (-1, -1, ddiag),
        (-1, 1, ddiag),
    ]

    receiver = np.full((h2, w2), -1, dtype=np.int64)
    best_slope = np.zeros((h2, w2), dtype=np.float64)
    idx_grid = np.arange(size, dtype=np.int64).reshape(h2, w2)

    v_c = valid[1:-1, 1:-1]
    z_c = filled[1:-1, 1:-1]
    idx_c = idx_grid[1:-1, 1:-1]

    for dr, dc, dist in dirs:
        off = dr * w2 + dc
        nb_v = valid[1 + dr : h + 1 + dr, 1 + dc : w + 1 + dc]
        slope = (z_c - filled[1 + dr : h + 1 + dr, 1 + dc : w + 1 + dc]) / dist
        better = v_c & nb_v & (slope > best_slope[1:-1, 1:-1])
        if np.any(better):
            best_slope[1:-1, 1:-1][better] = slope[better]
            receiver[1:-1, 1:-1][better] = idx_c[better] + off

    flat_mask = valid & (receiver == -1) & (~is_boundary)
    rec_1d = receiver.ravel()

    if np.any(flat_mask):
        non_flat_valid = valid & (~flat_mask)
        low_seed = np.zeros((h2, w2), dtype=bool)
        high_seed = np.zeros((h2, w2), dtype=bool)
        f_c = flat_mask[1:-1, 1:-1]

        for dr, dc, _ in dirs:
            nb_z = filled[1 + dr : h + 1 + dr, 1 + dc : w + 1 + dc]
            nb_nfv = non_flat_valid[1 + dr : h + 1 + dr, 1 + dc : w + 1 + dc]
            nb_v = valid[1 + dr : h + 1 + dr, 1 + dc : w + 1 + dc]
            low_seed[1:-1, 1:-1] |= f_c & nb_nfv & (nb_z == z_c)
            high_seed[1:-1, 1:-1] |= f_c & nb_v & (nb_z > z_c)

        filled_l = filled.ravel().tolist()
        flat_b = bytearray(flat_mask.ravel().tobytes())
        valid_b = bytearray(valid.ravel().tobytes())
        flat_indices = np.flatnonzero(flat_mask).tolist()
        offsets = tuple(dr * w2 + dc for dr, dc, _ in dirs)
        offsets_inv_d = tuple((dr * w2 + dc, 1.0 / dist) for dr, dc, dist in dirs)

        # Gradient towards lower terrain
        d_low = [0] * size
        q = deque()
        for idx in np.flatnonzero(low_seed).tolist():
            d_low[idx] = 1
            q.append(idx)
        while q:
            u = q.popleft()
            du = d_low[u] + 1
            zu = filled_l[u]
            for off in offsets:
                n = u + off
                if flat_b[n] and d_low[n] == 0 and filled_l[n] == zu:
                    d_low[n] = du
                    q.append(n)

        # Connected components of equal-elevation flat cells
        comp_id = [-1] * size
        num_comps = 0
        for idx in flat_indices:
            if comp_id[idx] != -1:
                continue
            cid = num_comps
            num_comps += 1
            comp_id[idx] = cid
            z0 = filled_l[idx]
            cq = deque([idx])
            while cq:
                u = cq.popleft()
                for off in offsets:
                    n = u + off
                    if flat_b[n] and comp_id[n] == -1 and filled_l[n] == z0:
                        comp_id[n] = cid
                        cq.append(n)

        # Gradient away from higher terrain
        d_high = [0] * size
        max_dh = [0] * num_comps
        q = deque()
        for idx in np.flatnonzero(high_seed).tolist():
            d_high[idx] = 1
            cid = comp_id[idx]
            if max_dh[cid] < 1:
                max_dh[cid] = 1
            q.append(idx)
        while q:
            u = q.popleft()
            du = d_high[u] + 1
            zu = filled_l[u]
            for off in offsets:
                n = u + off
                if flat_b[n] and d_high[n] == 0 and filled_l[n] == zu:
                    d_high[n] = du
                    cid = comp_id[n]
                    if du > max_dh[cid]:
                        max_dh[cid] = du
                    q.append(n)

        flat_height = [0] * size
        for idx in flat_indices:
            dh = d_high[idx]
            ga = (max_dh[comp_id[idx]] - dh) if dh > 0 else 0
            flat_height[idx] = 2 * d_low[idx] + ga

        for u in flat_indices:
            zu = filled_l[u]
            hu = flat_height[u]
            best_s = 0.0
            best_n = -1
            for off, inv_d in offsets_inv_d:
                n = u + off
                if valid_b[n] and filled_l[n] == zu:
                    diff = hu - flat_height[n]
                    if diff > 0:
                        s = diff * inv_d
                        if s > best_s:
                            best_s = s
                            best_n = n
            rec_1d[u] = best_n

    return rec_1d


def compute_flow_accumulation(rec_1d: np.ndarray, valid_1d: np.ndarray) -> np.ndarray:
    size = rec_1d.size
    has_rec = valid_1d & (rec_1d >= 0)
    indeg = np.bincount(rec_1d[has_rec], minlength=size).astype(np.int32)
    acc = valid_1d.astype(np.int32)

    frontier = np.flatnonzero(valid_1d & (indeg == 0))
    while frontier.size > 0:
        rec = rec_1d[frontier]
        mask = rec >= 0
        if not np.any(mask):
            break
        f_v = frontier[mask]
        r_v = rec[mask]
        np.add.at(acc, r_v, acc[f_v])
        np.add.at(indeg, r_v, -1)
        uniq_r = np.unique(r_v)
        frontier = uniq_r[indeg[uniq_r] == 0]

    return acc


def main() -> None:
    dem_path, vec_path = discover_inputs(Path("data"), Path("prompt.md"))

    with rasterio.open(dem_path) as src:
        raw = src.read(1)
        transform = src.transform
        dem_crs = src.crs
        nodata = src.nodata

    h, w = raw.shape
    h2, w2 = h + 2, w + 2
    size = h2 * w2

    raw_valid = np.isfinite(raw)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        raw_valid &= raw != nodata

    valid = np.zeros((h2, w2), dtype=bool)
    valid[1:-1, 1:-1] = raw_valid

    elev = np.zeros((h2, w2), dtype=np.float64)
    elev[1:-1, 1:-1] = np.where(raw_valid, raw.astype(np.float64), 0.0)

    is_geo = dem_crs is not None and dem_crs.is_geographic
    geod = Geod(ellps="WGS84") if is_geo else None

    if is_geo:
        lat_rows = transform.f + (np.arange(h) + 0.5) * transform.e
        dlat = abs(transform.e)
        dlon = abs(transform.a)
        _, _, dy_rows = geod.inv(np.zeros(h), lat_rows - dlat / 2.0, np.zeros(h), lat_rows + dlat / 2.0)
        _, _, dx_rows = geod.inv(np.zeros(h), lat_rows, np.full(h, dlon), lat_rows)
        row_area_m2 = np.zeros(h2, dtype=np.float64)
        row_area_m2[1:-1] = dx_rows * dy_rows
        dx_m = float(np.median(dx_rows))
        dy_m = float(np.median(dy_rows))
        unit_m = 1.0
        cell_area_m2 = None
    else:
        unit_m = float(dem_crs.linear_units_factor[1]) if (dem_crs is not None and dem_crs.is_projected) else 1.0
        dx_m = math.hypot(transform.a, transform.d) * unit_m
        dy_m = math.hypot(transform.b, transform.e) * unit_m
        cell_area_m2 = abs(transform.a * transform.e - transform.b * transform.d) * (unit_m ** 2)
        row_area_m2 = None

    filled, is_boundary = priority_flood(elev, valid)
    rec_1d = compute_d8_flow_direction(filled, valid, is_boundary, dx_m, dy_m)
    valid_1d = valid.ravel()
    acc_1d = compute_flow_accumulation(rec_1d, valid_1d)
    acc_2d = acc_1d.reshape(h2, w2)

    # CSR reverse adjacency for upstream catchment traversal
    has_rec = valid_1d & (rec_1d >= 0)
    sources = np.flatnonzero(has_rec)
    targets = rec_1d[sources]
    order = np.argsort(targets, kind="mergesort")
    sorted_targets = targets[order]
    sorted_sources = sources[order].tolist()
    starts = np.searchsorted(sorted_targets, np.arange(size), side="left").tolist()
    ends = np.searchsorted(sorted_targets, np.arange(size), side="right").tolist()

    gdf = gpd.read_file(vec_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    if dem_crs is not None and gdf.crs != dem_crs:
        gdf = gdf.to_crs(dem_crs)

    id_col = "gauge_id" if "gauge_id" in gdf.columns else next(
        (c for c in gdf.columns if c != gdf.geometry.name), None
    )
    has_snap_col = "snap_radius_m" in gdf.columns
    inv_transform = ~transform
    elev_1d = elev.ravel()

    results = {}
    for row_idx, row in gdf.iterrows():
        gid = str(row[id_col]) if id_col is not None else str(row_idx)
        geom = row.geometry
        pt = geom if geom.geom_type == "Point" else geom.centroid
        gx, gy = float(pt.x), float(pt.y)

        snap_r = 0.0
        if has_snap_col:
            val = row["snap_radius_m"]
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                snap_r = max(0.0, float(val))

        col_f, row_f = inv_transform * (gx, gy)
        r0 = int(math.floor(row_f))
        c0 = int(math.floor(col_f))

        r_rad = int(math.ceil(snap_r / dy_m)) + 1
        c_rad = int(math.ceil(snap_r / dx_m)) + 1
        r_min = max(0, r0 - r_rad)
        r_max = min(h - 1, r0 + r_rad)
        c_min = max(0, c0 - c_rad)
        c_max = min(w - 1, c0 + c_rad)

        best_r, best_c = None, None
        if r_min <= r_max and c_min <= c_max:
            rr, cc = np.mgrid[r_min : r_max + 1, c_min : c_max + 1]
            cx = transform.c + (cc + 0.5) * transform.a + (rr + 0.5) * transform.b
            cy = transform.f + (cc + 0.5) * transform.d + (rr + 0.5) * transform.e
            if is_geo:
                _, _, dist_m = geod.inv(np.full_like(cx, gx), np.full_like(cy, gy), cx, cy)
            else:
                dist_m = np.hypot((cx - gx) * unit_m, (cy - gy) * unit_m)

            v_sub = valid[r_min + 1 : r_max + 2, c_min + 1 : c_max + 2]
            a_sub = acc_2d[r_min + 1 : r_max + 2, c_min + 1 : c_max + 2]
            cand = v_sub & (dist_m <= snap_r)

            if np.any(cand):
                cand_rr = rr[cand]
                cand_cc = cc[cand]
                cand_acc = a_sub[cand]
                cand_dist = dist_m[cand]
                best_i = int(np.lexsort((cand_dist, -cand_acc))[0])
                best_r = int(cand_rr[best_i])
                best_c = int(cand_cc[best_i])
            elif 0 <= r0 < h and 0 <= c0 < w and valid[r0 + 1, c0 + 1]:
                best_r, best_c = r0, c0
            elif np.any(v_sub):
                cand_rr = rr[v_sub]
                cand_cc = cc[v_sub]
                best_i = int(np.argmin(dist_m[v_sub]))
                best_r = int(cand_rr[best_i])
                best_c = int(cand_cc[best_i])

        if best_r is None:
            valid_rc = np.argwhere(raw_valid)
            vr = valid_rc[:, 0]
            vc = valid_rc[:, 1]
            cx = transform.c + (vc + 0.5) * transform.a + (vr + 0.5) * transform.b
            cy = transform.f + (vc + 0.5) * transform.d + (vr + 0.5) * transform.e
            best_i = int(np.argmin((cx - gx) ** 2 + (cy - gy) ** 2))
            best_r, best_c = int(vr[best_i]), int(vc[best_i])

        pour_idx = (best_r + 1) * w2 + (best_c + 1)

        stack = [pour_idx]
        cells = []
        while stack:
            u = stack.pop()
            cells.append(u)
            s = starts[u]
            e = ends[u]
            if s < e:
                stack.extend(sorted_sources[s:e])

        cells_arr = np.asarray(cells, dtype=np.int64)
        if is_geo:
            area_km2 = float(np.sum(row_area_m2[cells_arr // w2]) / 1e6)
        else:
            area_km2 = float(cells_arr.size * cell_area_m2 / 1e6)

        mean_elev = float(np.mean(elev_1d[cells_arr]))
        results[gid] = {
            "catchment_km2": round(area_km2, 3),
            "mean_elev_m": round(mean_elev, 2),
        }

    Path("answer.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
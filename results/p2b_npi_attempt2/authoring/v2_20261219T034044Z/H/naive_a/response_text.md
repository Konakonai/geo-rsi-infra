```python
import glob
import json
from collections import deque

import geopandas as gpd
import numpy as np
import rasterio
from scipy import sparse


def main():
    dem_path = sorted(glob.glob("./data/*.tif"))[0]
    pts_path = sorted(glob.glob("./data/*.geojson"))[0]

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float64)
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
        dx = abs(transform.a)
        dy = abs(transform.e)

    nrows, ncols = dem.shape
    ncells = nrows * ncols
    cell_area_km2 = (dx * dy) / 1e6

    valid = np.isfinite(dem)
    if nodata is not None:
        valid &= dem != nodata

    # D8 neighbor offsets: (dr, dc, distance)
    offsets = [
        (-1, 0, dy),
        (1, 0, dy),
        (0, -1, dx),
        (0, 1, dx),
        (-1, -1, np.hypot(dx, dy)),
        (-1, 1, np.hypot(dx, dy)),
        (1, -1, np.hypot(dx, dy)),
        (1, 1, np.hypot(dx, dy)),
    ]

    best_slope = np.zeros((nrows, ncols), dtype=np.float64)
    downstream = np.full((nrows, ncols), -1, dtype=np.int64)

    for dr, dc, dist in offsets:
        r_src = slice(max(0, -dr), nrows - max(0, dr))
        c_src = slice(max(0, -dc), ncols - max(0, dc))
        r_dst = slice(max(0, dr), nrows - max(0, -dr))
        c_dst = slice(max(0, dc), ncols - max(0, -dc))

        v = valid[r_src, c_src] & valid[r_dst, c_dst]
        slope = np.zeros_like(best_slope[r_src, c_src])
        slope[v] = (dem[r_src, c_src][v] - dem[r_dst, c_dst][v]) / dist

        better = v & (slope > best_slope[r_src, c_src])
        best_slope[r_src, c_src][better] = slope[better]

        rr, cc = np.indices(slope.shape)
        dst_r = rr + r_dst.start
        dst_c = cc + c_dst.start
        ds_view = downstream[r_src, c_src]
        ds_view[better] = dst_r[better] * ncols + dst_c[better]

    ds_flat = downstream.ravel()
    valid_flat = valid.ravel()
    dem_flat = dem.ravel()

    # Build sparse upstream adjacency matrix: edge downstream -> upstream
    src_idx = np.nonzero((ds_flat >= 0) & valid_flat)[0]
    dst_idx = ds_flat[src_idx]
    up_adj = sparse.csr_matrix(
        (np.ones(len(src_idx), dtype=np.int8), (dst_idx, src_idx)),
        shape=(ncells, ncells),
    )

    # Flow accumulation via Kahn's algorithm (topological order from headwaters)
    in_deg = np.bincount(dst_idx, minlength=ncells)
    acc = np.where(valid_flat, 1, 0).astype(np.int64)
    q = deque(np.nonzero(valid_flat & (in_deg == 0))[0].tolist())
    while q:
        u = q.popleft()
        v = ds_flat[u]
        if v >= 0:
            acc[v] += acc[u]
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(int(v))

    acc_2d = acc.reshape((nrows, ncols))
    inv_t = ~transform

    gdf = gpd.read_file(pts_path)
    if crs is not None and gdf.crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    indptr = up_adj.indptr
    indices = up_adj.indices

    results = {}
    for _, row in gdf.iterrows():
        gid = str(row["gauge_id"])
        snap_r = float(row["snap_radius_m"])
        geom = row.geometry
        col_f, row_f = inv_t * (geom.x, geom.y)
        r0, c0 = int(np.floor(row_f)), int(np.floor(col_f))

        # Snap to highest flow accumulation within snap_radius_m
        r_rad = int(np.ceil(snap_r / dy))
        c_rad = int(np.ceil(snap_r / dx))
        r_min, r_max = max(0, r0 - r_rad), min(nrows, r0 + r_rad + 1)
        c_min, c_max = max(0, c0 - c_rad), min(ncols, c0 + c_rad + 1)

        rr, cc = np.mgrid[r_min:r_max, c_min:c_max]
        dist_m = np.hypot((rr - r0) * dy, (cc - c0) * dx)
        mask = (dist_m <= snap_r) & valid[r_min:r_max, c_min:c_max]

        if np.any(mask):
            sub_acc = np.where(mask, acc_2d[r_min:r_max, c_min:c_max], -1)
            best_pos = np.unravel_index(np.argmax(sub_acc), sub_acc.shape)
            sr = r_min + best_pos[0]
            sc = c_min + best_pos[1]
        else:
            sr = int(np.clip(r0, 0, nrows - 1))
            sc = int(np.clip(c0, 0, ncols - 1))

        seed = sr * ncols + sc

        # BFS upstream to delineate catchment
        visited = {seed}
        bfs = deque([seed])
        while bfs:
            curr = bfs.popleft()
            for nxt in indices[indptr[curr] : indptr[curr + 1]]:
                n = int(nxt)
                if n not in visited:
                    visited.add(n)
                    bfs.append(n)

        cells = np.fromiter(visited, dtype=np.int64, count=len(visited))
        area_km2 = round(len(cells) * cell_area_km2, 3)
        mean_elev = round(float(np.mean(dem_flat[cells])), 2)
        results[gid] = {
            "catchment_km2": area_km2,
            "mean_elev_m": mean_elev,
        }

    with open("./answer.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
```
```python
import json, glob, os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from scipy import ndimage

dem_path = glob.glob("data/*.tif")[0]
pp_path = glob.glob("data/*.geojson")[0]

with rasterio.open(dem_path) as src:
    dem = src.read(1).astype(float)
    nodata = src.nodata
    transform = src.transform
    crs = src.crs
    px_area = abs(transform.a * transform.e)

if nodata is not None:
    dem = np.where(dem == nodata, np.nan, dem)

pp = gpd.read_file(pp_path)
if pp.crs is not None and crs is not None and pp.crs != crs:
    pp = pp.to_crs(crs)

# Fill depressions (simple priority-flood via iterative approach using scipy)
def fill_dem(d):
    valid = ~np.isnan(d)
    filled = d.copy()
    filled[~valid] = np.nanmax(d[valid]) if valid.any() else 0
    # iterative fill
    for _ in range(200):
        prev = filled.copy()
        for shift, axis in [((1,0),0),((-1,0),0),((0,1),1),((0,-1),1)]:
            rolled = np.roll(filled, shift, axis=axis)
            if axis == 0:
                if shift[0] == 1:
                    rolled[0,:] = filled[0,:]
                else:
                    rolled[-1,:] = filled[-1,:]
            else:
                if shift[1] == 1:
                    rolled[:,0] = filled[:,0]
                else:
                    rolled[:,-1] = filled[:,-1]
            filled = np.maximum(filled, np.minimum(rolled, filled))
        if np.allclose(prev, filled):
            break
    filled[~valid] = np.nan
    return filled

filled = fill_dem(dem)

# D8 flow directions
rows, cols = dem.shape
dirs = np.array([(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)])
dist = np.array([1, np.sqrt(2), 1, np.sqrt(2), 1, np.sqrt(2), 1, np.sqrt(2)])

flow_dir = np.full((rows, cols), -1, dtype=np.int8)
valid = ~np.isnan(filled)

for i in range(rows):
    for j in range(cols):
        if not valid[i,j]:
            continue
        best = -1
        best_slope = 0
        for k,(di,dj) in enumerate(dirs):
            ni, nj = i+di, j+dj
            if 0 <= ni < rows and 0 <= nj < cols and valid[ni,nj]:
                drop = (filled[i,j] - filled[ni,nj]) / dist[k]
                if drop > best_slope:
                    best_slope = drop
                    best = k
        flow_dir[i,j] = best

# Flow accumulation via topological order (sort by elevation descending)
order = np.argsort(-filled[valid].ravel())
flat_idx = np.arange(rows*cols).reshape(rows,cols)
acc = np.ones((rows,cols), dtype=np.int64)
acc[~valid] = 0

# Build receiver array
receiver = np.full(rows*cols, -1, dtype=np.int64)
for i in range(rows):
    for j in range(cols):
        if valid[i,j] and flow_dir[i,j] >= 0:
            di, dj = dirs[flow_dir[i,j]]
            receiver[i*cols+j] = (i+di)*cols + (j+dj)

# Process in order of decreasing elevation
valid_idx = np.where(valid.ravel())[0]
elev_valid = filled.ravel()[valid_idx]
sorted_idx = valid_idx[np.argsort(-elev_valid)]

for idx in sorted_idx:
    r = receiver[idx]
    if r >= 0:
        acc[r] += acc[idx]

# Snap pour points to max accumulation cell within snap radius
results = {}
for _, row in pp.iterrows():
    gid = str(row['gauge_id'])
    snap_r = float(row.get('snap_radius_m', 0))
    geom = row.geometry
    # convert to pixel coords
    px, py = geom.x, geom.y
    col_f, row_f = ~transform * (px, py)
    ci, ri = int(round(row_f)), int(round(col_f))
    # search window
    if snap_r > 0:
        rad_px = int(np.ceil(snap_r / abs(transform.a)))
    else:
        rad_px = 0
    best_acc = -1
    best_ij = None
    for di in range(-rad_px, rad_px+1):
        for dj in range(-rad_px, rad_px+1):
            ni, nj = ri+di, ci+dj
            if 0 <= ni < rows and 0 <= nj < cols and valid[ni,nj]:
                if acc[ni,nj] > best_acc:
                    best_acc = acc[ni,nj]
                    best_ij = (ni,nj)
    if best_ij is None:
        results[gid] = {"catchment_km2": 0.0, "mean_elev_m": 0.0}
        continue
    # Delineate catchment: all cells that drain to best_ij
    # Use reverse traversal: mark cells whose flow path reaches target
    target = best_ij[0]*cols + best_ij[1]
    # Build upstream by walking from target using accumulation: cells upstream are those whose receiver chain hits target
    # Efficient: compute labels by following receivers from all cells
    # Simpler: BFS on reverse graph
    # Build reverse adjacency
    # For efficiency, use iterative: mark target, then propagate upstream
    mask = np.zeros(rows*cols, dtype=bool)
    mask[target] = True
    # Process in order of increasing elevation (downstream to upstream)
    # Actually process in order of decreasing elevation: if a cell's receiver is in mask, add it
    # But we need to process from target upstream. Use sorted by elevation ascending won't work.
    # Use: iterate sorted by elevation descending, if receiver in mask, add cell
    # This works because upstream cells have higher elevation
    for idx in sorted_idx:
        if mask[idx]:
            continue
        r = receiver[idx]
        if r >= 0 and mask[r]:
            mask[idx] = True
    # But this only propagates one step per pass. Need multiple passes.
    # Better: use the fact that we can process in descending elevation order and check if receiver is in mask
    # Since we process high to low, when we reach a cell, its receiver (lower) may already be in mask
    # But mask starts with target only. Cells flowing to target have higher elevation, so they come before target in descending order.
    # So we need to process in ascending order? No.
    # Correct approach: process in descending elevation. For each cell, if its receiver is in mask, add it.
    # But target is lowest, so it's processed last. We need to start from target and go upstream.
    # Use iterative propagation until no change.
    changed = True
    while changed:
        changed = False
        for idx in sorted_idx:
            if not mask[idx]:
                r = receiver[idx]
                if r >= 0 and mask[r]:
                    mask[idx] = True
                    changed = True
    mask2d = mask.reshape(rows, cols)
    n_cells = mask2d.sum()
    area_km2 = n_cells * px_area / 1e6
    mean_elev = np.nanmean(dem[mask2d]) if n_cells > 0 else 0.0
    results[gid] = {
        "catchment_km2": round(float(area_km2), 3),
        "mean_elev_m": round(float(mean_elev), 2)
    }

with open("answer.json", "w") as f:
    json.dump(results, f, indent=2)
```
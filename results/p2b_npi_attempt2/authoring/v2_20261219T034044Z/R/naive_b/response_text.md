```python
import glob, os, json, re
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping

# --- target grid ---
with rasterio.open("data/target_grid_10m.tif") as src:
    grid = src.read(1)
    transform = src.transform
    crs = src.crs
    H, W = grid.shape

# cell centres in grid CRS
rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
xs, ys = rasterio.transform.xy(transform, rows.ravel(), cols.ravel())
xs = np.array(xs).reshape(H, W)
ys = np.array(ys).reshape(H, W)

zones = gpd.read_file("data/zones.geojson").to_crs(crs)

# --- group product folders by acquisition (satellite + date) ---
acqs = {}
for folder in sorted(glob.glob("data/products/*")):
    name = os.path.basename(folder)
    m = re.match(r"(S2[AB])_(\d{8})", name)
    if not m:
        continue
    key = (m.group(1), m.group(2))
    acqs.setdefault(key, []).append(folder)

# --- per acquisition: build clear mask and NDVI on target grid ---
# For each zone accumulate: per-cell list of NDVI values, and clear-acq count.
zone_cells = {}
for _, z in zones.iterrows():
    zid = str(z["ZONE_ID"])
    geom = mapping(z.geometry)
    # cells whose centre falls in zone
    from shapely.geometry import Point
    from shapely.prepared import prep
    pg = prep(z.geometry)
    inside = np.array([pg.contains(Point(x, y)) for x, y in zip(xs.ravel(), ys.ravel())]).reshape(H, W)
    zone_cells[zid] = inside

zone_ndvi = {zid: [[] for _ in range(int(inside.sum()))] for zid, inside in zone_cells.items()}
zone_clear = {zid: 0 for zid in zone_cells}

for key, folders in acqs.items():
    # merge masks across folders of same acquisition (take first valid)
    clear = np.zeros((H, W), dtype=bool)
    ndvi = np.full((H, W), np.nan)
    for folder in folders:
        with rasterio.open(os.path.join(folder, "B04.tif")) as b4s, \
             rasterio.open(os.path.join(folder, "B08.tif")) as b8s, \
             rasterio.open(os.path.join(folder, "SCL.tif")) as scls:
            b4 = b4s.read(1, out_shape=(H, W), resampling=rasterio.enums.Resampling.nearest).astype("float32")
            b8 = b8s.read(1, out_shape=(H, W), resampling=rasterio.enums.Resampling.nearest).astype("float32")
            scl = scls.read(1, out_shape=(H, W), resampling=rasterio.enums.Resampling.nearest)
        c = np.isin(scl, [4, 5, 6])
        with np.errstate(invalid="ignore", divide="ignore"):
            n = (b8 - b4) / (b8 + b4)
        n[~c] = np.nan
        clear |= c
        ndvi = np.where(np.isnan(ndvi), n, ndvi)
        ndvi = np.where(np.isnan(ndvi) & ~np.isnan(n), n, ndvi)

    for zid, inside in zone_cells.items():
        ncell = int(inside.sum())
        if ncell == 0:
            continue
        if clear[inside].sum() >= 0.5 * ncell:
            zone_clear[zid] += 1
        vals = ndvi[inside]
        for i, v in enumerate(vals):
            if not np.isnan(v):
                zone_ndvi[zid][i].append(v)

answer = {}
for zid in zone_cells:
    meds = [np.median(v) for v in zone_ndvi[zid] if len(v) > 0]
    p50 = float(np.mean(meds)) if meds else float("nan")
    answer[zid] = {"n_clear_acq": int(zone_clear[zid]), "ndvi_p50": round(p50, 3)}

with open("answer.json", "w") as f:
    json.dump(answer, f, indent=2)
```
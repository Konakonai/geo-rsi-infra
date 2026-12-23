```python
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask, rasterize
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
from pyproj import Transformer

# Load DEM
with rasterio.open("data/dem_30m.tif") as src:
    dem = src.read(1).astype(np.float64)
    dem_crs = src.crs
    dem_transform = src.transform
    dem_nodata = src.nodata
    height, width = dem.shape

valid = np.isfinite(dem)
if dem_nodata is not None:
    valid &= dem != dem_nodata

# Cell area in hectares
cell_area_ha = abs(dem_transform.a * dem_transform.e - dem_transform.b * dem_transform.d) / 10000.0

# Load gauges and compute water surface elevation in EGM2008
gauges = pd.read_csv("data/gauges.csv")
with rasterio.open("data/datum_to_egm2008.tif") as dsrc:
    d_crs = dsrc.crs
    transformer = Transformer.from_crs("EPSG:4326", d_crs, always_xy=True)
    gx, gy = transformer.transform(gauges["lon"].values, gauges["lat"].values)
    offsets = np.array([v[0] for v in dsrc.sample(zip(gx, gy))], dtype=np.float64)
    if dsrc.nodata is not None:
        offsets = np.where(offsets == dsrc.nodata, 0.0, offsets)
    offsets = np.where(np.isfinite(offsets), offsets, 0.0)

zero_datum = gauges["zero_datum"].astype(str).str.upper()
use_offset = ~zero_datum.str.contains("EGM")
gauges["wse_m"] = gauges["zero_height_m"] + np.where(use_offset, offsets, 0.0) + gauges["W_cm"] / 100.0
gauges = gauges.sort_values("river_km")

# Load river vertices and interpolate WSE along river_km
rv = gpd.read_file("data/river_vertices.geojson").to_crs(dem_crs)
rv_km = rv["river_km"].astype(float).values
rv_wse = np.interp(rv_km, gauges["river_km"].astype(float).values, gauges["wse_m"].values)
rv_coords = np.column_stack([rv.geometry.x.values, rv.geometry.y.values])

# Assign each DEM cell center the WSE of its nearest river vertex
rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
xs = dem_transform.c + (cols + 0.5) * dem_transform.a + (rows + 0.5) * dem_transform.b
ys = dem_transform.f + (cols + 0.5) * dem_transform.d + (rows + 0.5) * dem_transform.e

tree = cKDTree(rv_coords)
_, nearest_idx = tree.query(np.column_stack([xs.ravel(), ys.ravel()]))
wse_grid = rv_wse[nearest_idx].reshape(height, width)

# Determine flooded cells
flooded = valid & (dem <= wse_grid)

# Load zones and buildings in DEM CRS
zones = gpd.read_file("data/zones.geojson").to_crs(dem_crs)
buildings = gpd.read_file("data/buildings.geojson").to_crs(dem_crs)

# Rasterize zone IDs by cell center (all_touched=False)
zone_ids = zones["ZONE_ID"].astype(str).tolist()
zone_shapes = [(geom, idx + 1) for idx, geom in enumerate(zones.geometry)]
zone_grid = rasterize(
    zone_shapes,
    out_shape=(height, width),
    transform=dem_transform,
    fill=0,
    dtype=np.int32,
    all_touched=False,
)

# Compute flooded area (ha) and exposed buildings per zone
buildings["ZONE_ID"] = buildings["ZONE_ID"].astype(str)
flooded_ha_by_zone = {}
for idx, zid in enumerate(zone_ids, start=1):
    count = int(np.sum(flooded & (zone_grid == idx)))
    flooded_ha_by_zone[zid] = round(count * cell_area_ha, 1)

# Check each building footprint for intersection with at least one flooded cell
exposed_by_zone = {zid: 0 for zid in zone_ids}
dem_bounds = (
    min(dem_transform.c, dem_transform.c + width * dem_transform.a),
    min(dem_transform.f, dem_transform.f + height * dem_transform.e),
    max(dem_transform.c, dem_transform.c + width * dem_transform.a),
    max(dem_transform.f, dem_transform.f + height * dem_transform.e),
)

for _, row in buildings.iterrows():
    zid = row["ZONE_ID"]
    if zid not in exposed_by_zone:
        continue
    geom = row.geometry
    if geom is None or geom.is_empty:
        continue
    minx, miny, maxx, maxy = geom.bounds
    if maxx < dem_bounds[0] or minx > dem_bounds[2] or maxy < dem_bounds[1] or miny > dem_bounds[3]:
        continue
    win = from_bounds(minx, miny, maxx, maxy, transform=dem_transform)
    r0 = max(0, int(np.floor(win.row_off)))
    c0 = max(0, int(np.floor(win.col_off)))
    r1 = min(height, int(np.ceil(win.row_off + win.height)))
    c1 = min(width, int(np.ceil(win.col_off + win.width)))
    if r1 <= r0 or c1 <= c0:
        continue
    sub_flooded = flooded[r0:r1, c0:c1]
    if not sub_flooded.any():
        continue
    sub_transform = dem_transform * rasterio.Affine.translation(c0, r0)
    mask = geometry_mask(
        [geom],
        out_shape=sub_flooded.shape,
        transform=sub_transform,
        all_touched=True,
        invert=True,
    )
    if np.any(sub_flooded & mask):
        exposed_by_zone[zid] += 1

result = {
    zid: {
        "flooded_ha": float(flooded_ha_by_zone[zid]),
        "buildings_exposed": int(exposed_by_zone[zid]),
    }
    for zid in zone_ids
}

with open("answer.json", "w") as f:
    json.dump(result, f, indent=2)
```
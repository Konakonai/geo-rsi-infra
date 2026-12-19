```python
import json, glob, re
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.geometry import Point
from shapely.ops import unary_union

# --- read prompt for any instance-specific parameters (none strictly needed) ---
prompt = open("prompt.md").read()

# --- load rasters ---
dem_src = rasterio.open("data/dem_30m.tif")
dem = dem_src.read(1).astype(float)
dem_nodata = dem_src.nodata
transform = dem_src.transform
crs = dem_src.crs

datum_src = rasterio.open("data/datum_to_egm2008.tif")
datum = datum_src.read(1).astype(float)
datum_nodata = datum_src.nodata

# --- gauges ---
gauges = pd.read_csv("data/gauges.csv")

# --- river vertices (chainage) ---
verts = gpd.read_file("data/river_vertices.geojson")
# find chainage column
km_col = None
for c in verts.columns:
    if "km" in c.lower() or "chain" in c.lower():
        km_col = c
        break
if km_col is None:
    km_col = verts.columns[0]

# --- build water surface elevation profile along river ---
# For each gauge, compute water surface elevation in EGM2008:
# WSE = zero_height_m (in zero_datum) + W_cm/100  -> convert zero_datum to EGM2008 via datum grid
def datum_offset(lon, lat):
    row, col = dem_src.index(lon, lat)
    row = int(np.clip(row, 0, datum.shape[0]-1))
    col = int(np.clip(col, 0, datum.shape[1]-1))
    v = datum[row, col]
    if datum_nodata is not None and v == datum_nodata:
        # fallback: nearest valid
        return np.nanmean(datum[datum != datum_nodata]) if datum_nodata is not None else 0.0
    return v

gauge_km = gauges["river_km"].values.astype(float)
gauge_wse = []
for _, g in gauges.iterrows():
    off = datum_offset(g["lon"], g["lat"])
    wse = g["zero_height_m"] + g["W_cm"]/100.0 + off
    gauge_wse.append(wse)
gauge_wse = np.array(gauge_wse)

# sort by km
order = np.argsort(gauge_km)
gauge_km = gauge_km[order]
gauge_wse = gauge_wse[order]

# --- interpolate WSE at each river vertex chainage ---
vkm = verts[km_col].values.astype(float)
# linear interpolation, clamp at ends
vkm_sorted_idx = np.argsort(vkm)
vkm_sorted = vkm[vkm_sorted_idx]
wse_at_verts = np.interp(vkm_sorted, gauge_km, gauge_wse)

# --- build flooded mask: for each DEM cell, find nearest river vertex, compare elevation ---
# Get vertex coordinates
geom = verts.geometry
vx = np.array([p.x for p in geom])
vy = np.array([p.y for p in geom])
# reorder to sorted
vx = vx[vkm_sorted_idx]
vy = vy[vkm_sorted_idx]

# DEM cell centers
nrows, ncols = dem.shape
rows, cols = np.meshgrid(np.arange(nrows), np.arange(ncols), indexing="ij")
xs, ys = rasterio.transform.xy(transform, rows.ravel(), cols.ravel())
xs = np.array(xs).reshape(nrows, ncols)
ys = np.array(ys).reshape(nrows, ncols)

# For efficiency, use KDTree on vertices
from scipy.spatial import cKDTree
tree = cKDTree(np.column_stack([vx, vy]))
pts = np.column_stack([xs.ravel(), ys.ravel()])
_, idx = tree.query(pts)
nearest_wse = wse_at_verts[idx].reshape(nrows, ncols)

valid = np.ones_like(dem, dtype=bool)
if dem_nodata is not None:
    valid &= (dem != dem_nodata)
valid &= np.isfinite(dem)

flooded = valid & (dem <= nearest_wse)

# --- cell area in hectares ---
# transform is affine; pixel size
px = abs(transform.a)
py = abs(transform.e)
cell_area_m2 = px * py
cell_ha = cell_area_m2 / 10000.0

# --- zones ---
zones = gpd.read_file("data/zones.geojson")
buildings = gpd.read_file("data/buildings.geojson")

# Build flooded cell polygons (only flooded cells) as points for spatial join
flood_rows, flood_cols = np.where(flooded)
if len(flood_rows) > 0:
    fxs, fys = rasterio.transform.xy(transform, flood_rows, flood_cols)
    flood_pts = gpd.GeoDataFrame(
        {"geometry": [Point(x, y) for x, y in zip(fxs, fys)]}, crs=crs
    )
else:
    flood_pts = gpd.GeoDataFrame({"geometry": []}, crs=crs)

# ensure same CRS
if zones.crs != crs:
    zones = zones.to_crs(crs)
if buildings.crs != crs:
    buildings = buildings.to_crs(crs)

# zone id column
zone_id_col = "ZONE_ID" if "ZONE_ID" in zones.columns else zones.columns[0]

# spatial join flooded points to zones
result = {}
if len(flood_pts) > 0:
    joined = gpd.sjoin(flood_pts, zones[[zone_id_col, "geometry"]], how="inner", predicate="within")
    counts = joined.groupby(zone_id_col).size()
else:
    counts = pd.Series(dtype=int)

# buildings exposed: building intersects at least one flooded cell
# use flooded cell polygons (buffered points to cell extent) for intersection
if len(flood_pts) > 0:
    # create cell polygons
    half = px / 2.0
    halfy = py / 2.0
    from shapely.geometry import box
    cell_polys = [box(x - half, y - halfy, x + half, y + halfy) for x, y in zip(fxs, fys)]
    flood_union = unary_union(cell_polys)
    bldg_exposed = buildings[buildings.geometry.intersects(flood_union)]
else:
    bldg_exposed = buildings.iloc[0:0]

bldg_zone_col = "ZONE_ID" if "ZONE_ID" in buildings.columns else None
if bldg_zone_col is not None:
    bldg_counts = bldg_exposed.groupby(bldg_zone_col).size()
else:
    # spatial join buildings to zones
    bj = gpd.sjoin(bldg_exposed, zones[[zone_id_col, "geometry"]], how="inner", predicate="within")
    bldg_counts = bj.groupby(zone_id_col).size()

# --- assemble answer ---
for _, z in zones.iterrows():
    zid = str(z[zone_id_col])
    n_cells = int(counts.get(z[zone_id_col], 0))
    flooded_ha = round(n_cells * cell_ha, 1)
    nb = int(bldg_counts.get(z[zone_id_col], 0))
    result[zid] = {"flooded_ha": flooded_ha, "buildings_exposed": nb}

with open("answer.json", "w") as f:
    json.dump(result, f, indent=2)
```
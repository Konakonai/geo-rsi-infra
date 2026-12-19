```python
import json
import glob
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.warp import reproject, Resampling
from shapely.geometry import Point

# Load target grid template
with rasterio.open("data/target_grid_250m.tif") as tgt:
    target_meta = tgt.meta.copy()
    target_crs = tgt.crs
    target_transform = tgt.transform
    target_shape = (tgt.height, tgt.width)

# Reproject population raster onto target grid
with rasterio.open("data/pop_100m.tif") as src:
    pop = np.zeros(target_shape, dtype=np.float64)
    reproject(
        source=rasterio.band(src, 1),
        destination=pop,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.sum,
    )

# Build cell centre points
rows, cols = np.indices(target_shape)
xs, ys = rasterio.transform.xy(target_transform, rows.ravel(), cols.ravel())
centres = gpd.GeoDataFrame(
    {"pop": pop.ravel()},
    geometry=[Point(x, y) for x, y in zip(xs, ys)],
    crs=target_crs,
)

# Assign zones
zones = gpd.read_file("data/zones.geojson")
joined = gpd.sjoin(centres, zones[["ZONE_ID", "geometry"]], how="inner", predicate="within")

# Aggregate
result = {}
for zone_id, grp in joined.groupby("ZONE_ID"):
    total = int(round(grp["pop"].sum()))
    high = int(round(grp.loc[grp["pop"] >= 400, "pop"].sum()))
    result[str(zone_id)] = {"total_pop": total, "high_density_pop": high}

with open("answer.json", "w") as f:
    json.dump(result, f, indent=2)
```
```python
import json, re, glob
import numpy as np
import xarray as xr
import geopandas as gpd
from shapely.geometry import Point

# Parse date range from prompt
prompt = open("prompt.md").read()
dates = re.findall(r"\d{4}-\d{2}-\d{2}", prompt)
start, end = dates[0], dates[1]

# Load zones
zones = gpd.read_file(glob.glob("data/*.geojson")[0])

# Load precipitation
ds = xr.open_dataset(glob.glob("data/*.nc")[0])
var = "tp" if "tp" in ds else list(ds.data_vars)[0]
da = ds[var]

# Determine time coordinate name
tname = "time" if "time" in da.coords else [c for c in da.coords if "time" in c.lower()][0]

# Select UTC calendar days start..end inclusive
sel = da.sel({tname: slice(start, end + "T23:59:59")})

# Sum over time -> total precipitation (m), convert to mm
total = sel.sum(dim=tname) * 1000.0

# Grid cell centres
latname = "latitude" if "latitude" in total.coords else "lat"
lonname = "longitude" if "longitude" in total.coords else "lon"
lats = total[latname].values
lons = total[lonname].values
lon2d, lat2d = np.meshgrid(lons, lats)
vals = total.values

# Build points for all cells
pts = gpd.GeoDataFrame(
    {"v": vals.ravel()},
    geometry=[Point(x, y) for x, y in zip(lon2d.ravel(), lat2d.ravel())],
    crs="EPSG:4326",
)

# Spatial join: cells whose centres fall inside zones
joined = gpd.sjoin(pts, zones, predicate="within", how="inner")

# Mean per zone
result = joined.groupby("ZONE_ID")["v"].mean().round(2)

answer = {str(k): float(v) for k, v in result.items()}
with open("answer.json", "w") as f:
    json.dump(answer, f)
```
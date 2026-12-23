```python
import glob
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point


def main():
    prompt_text = Path("prompt.md").read_text(encoding="utf-8")
    dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", prompt_text)
    if len(dates) >= 2:
        start_date, end_date = dates[0], dates[1]
    elif len(dates) == 1:
        start_date = end_date = dates[0]
    else:
        start_date = end_date = None

    nc_path = sorted(glob.glob("data/*.nc"))[0]
    geojson_path = sorted(glob.glob("data/*.geojson"))[0]

    ds = xr.open_dataset(nc_path)
    var_name = "tp" if "tp" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[var_name]

    # Identify coordinate names
    time_dim = next(d for d in da.dims if "time" in d.lower() or "valid" in d.lower())
    lat_dim = next(d for d in da.dims if "lat" in d.lower())
    lon_dim = next(d for d in da.dims if "lon" in d.lower())

    # Filter time window (UTC calendar days, inclusive)
    times = pd.to_datetime(da[time_dim].values)
    if start_date and end_date:
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1)
        mask = (times >= start_ts) & (times < end_ts)
        da = da.isel({time_dim: mask})

    # Convert units to mm if in metres (standard ECMWF tp is in metres)
    units = str(da.attrs.get("units", "")).lower().strip()
    factor = 1000.0 if units in ("m", "meter", "meters", "metre", "metres", "") else 1.0

    # Total precipitation over the period per grid cell
    total_tp = da.sum(dim=time_dim, skipna=True).values * factor
    lats = da[lat_dim].values
    lons = da[lon_dim].values

    # Build grid cell centre points
    lon_grid, lat_grid = np.meshgrid(lons, lats) if da.dims.index(lat_dim) < da.dims.index(lon_dim) else (
        np.meshgrid(lats, lons)[1], np.meshgrid(lats, lons)[0]
    )
    # Match array layout of total_tp
    if list(da.sum(dim=time_dim).dims) == [lat_dim, lon_dim]:
        lon_grid, lat_grid = np.meshgrid(lons, lats)
    else:
        lat_grid, lon_grid = np.meshgrid(lats, lons)

    pts_df = pd.DataFrame({
        "tp": total_tp.ravel(),
        "geometry": [Point(x, y) for x, y in zip(lon_grid.ravel(), lat_grid.ravel())],
    })
    pts_gdf = gpd.GeoDataFrame(pts_df, crs="EPSG:4326")

    zones = gpd.read_file(geojson_path)
    if zones.crs is not None and zones.crs.to_epsg() != 4326:
        zones = zones.to_crs("EPSG:4326")

    # Spatial join: grid centres inside each zone
    joined = gpd.sjoin(pts_gdf, zones[["ZONE_ID", "geometry"]], how="inner", predicate="within")
    means = joined.groupby("ZONE_ID")["tp"].mean()

    result = {}
    for zone_id in zones["ZONE_ID"].astype(str):
        val = means.get(zone_id, means.get(int(zone_id) if zone_id.isdigit() else None, np.nan))
        if pd.isna(val):
            result[zone_id] = None
        else:
            result[zone_id] = round(float(val), 2)

    Path("answer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
```
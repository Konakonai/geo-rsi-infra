```python
import json
import glob
import geopandas as gpd

zones = gpd.read_file("data/zones.geojson")
green = gpd.read_file("data/municipal_green.gpkg")

# Metric projection: use an equal-area projection appropriate for the data
metric_crs = zones.estimate_utm_crs()
zones_m = zones.to_crs(metric_crs)
green_m = green.to_crs(metric_crs)

# Union all green parcels into a single geometry
green_union = green_m.geometry.union_all()

answer = {}
for _, row in zones_m.iterrows():
    zid = str(row["ZONE_ID"])
    zone_geom = row.geometry
    zone_area = zone_geom.area
    inter = zone_geom.intersection(green_union)
    green_area = inter.area
    green_ha = round(green_area / 10000.0, 2)
    green_pct = round((green_area / zone_area) * 100.0, 1) if zone_area > 0 else 0.0
    answer[zid] = {"green_ha": green_ha, "green_pct": green_pct}

with open("answer.json", "w") as f:
    json.dump(answer, f, indent=2)
```
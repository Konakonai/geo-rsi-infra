```python
import glob
import json
import geopandas as gpd
from shapely.ops import unary_union


def main():
    gpkg_files = sorted(glob.glob("data/*.gpkg"))
    zone_files = sorted(glob.glob("data/*.geojson"))
    if not gpkg_files or not zone_files:
        raise FileNotFoundError("Expected .gpkg and .geojson files in ./data/")

    green = gpd.read_file(gpkg_files[0])
    zones = gpd.read_file(zone_files[0])

    # Project to a local metric CRS
    metric_crs = zones.estimate_utm_crs()
    zones = zones.to_crs(metric_crs)
    green = green.to_crs(metric_crs)

    # Fix any invalid geometries and dissolve green space to avoid double-counting overlaps
    zones["geometry"] = zones.geometry.buffer(0)
    green_union = unary_union(green.geometry.buffer(0))

    result = {}
    for _, row in zones.iterrows():
        zone_id = str(row["ZONE_ID"])
        geom = row.geometry
        zone_area = geom.area
        green_area = geom.intersection(green_union).area if zone_area > 0 else 0.0
        green_ha = round(green_area / 10_000.0, 2)
        green_pct = round((green_area / zone_area) * 100.0, 1) if zone_area > 0 else 0.0
        result[zone_id] = {
            "green_ha": float(green_ha),
            "green_pct": float(green_pct),
        }

    with open("answer.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
```
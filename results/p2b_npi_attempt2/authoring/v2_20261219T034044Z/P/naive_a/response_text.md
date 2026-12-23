```python
import glob
import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject


def find_file(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern}")
    return Path(matches[0])


def parse_threshold(prompt_path: Path, default: float = 400.0) -> float:
    if not prompt_path.exists():
        return default
    text = prompt_path.read_text(encoding="utf-8")
    m = re.search(r">=\s*([\d,]+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    return default


def main() -> None:
    threshold = parse_threshold(Path("prompt.md"), default=400.0)

    pop_path = find_file("data/*pop*.tif")
    target_path = find_file("data/*target_grid*.tif")
    zones_path = find_file("data/*.geojson")

    with rasterio.open(target_path) as dst:
        dst_crs = dst.crs
        dst_transform = dst.transform
        dst_height = dst.height
        dst_width = dst.width

    pop_250m = np.zeros((dst_height, dst_width), dtype=np.float64)

    with rasterio.open(pop_path) as src:
        src_data = src.read(1).astype(np.float64)
        nodata = src.nodata
        if nodata is not None:
            src_data[src_data == nodata] = 0.0
        src_data[~np.isfinite(src_data)] = 0.0
        src_data[src_data < 0] = 0.0

        reproject(
            source=src_data,
            destination=pop_250m,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=None,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=0.0,
            resampling=Resampling.sum,
        )

    zones = gpd.read_file(zones_path)
    if zones.crs != dst_crs:
        zones = zones.to_crs(dst_crs)

    zone_ids = zones["ZONE_ID"].astype(str).tolist()
    shapes = [(geom, idx + 1) for idx, geom in enumerate(zones.geometry)]

    zone_raster = rasterize(
        shapes=shapes,
        out_shape=(dst_height, dst_width),
        transform=dst_transform,
        fill=0,
        all_touched=False,
        dtype=np.int32,
    )

    result = {}
    for idx, zid in enumerate(zone_ids, start=1):
        mask = zone_raster == idx
        vals = pop_250m[mask]
        total_pop = int(round(float(vals.sum())))
        high_density_pop = int(round(float(vals[vals >= threshold].sum())))
        result[zid] = {
            "total_pop": total_pop,
            "high_density_pop": high_density_pop,
        }

    Path("answer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
```
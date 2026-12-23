```python
import glob
import json
import os
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject


def parse_metadata(xml_path, folder_name):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    quant = 10000.0
    offsets = {}
    acq_time = None
    spacecraft = None
    baseline = ""

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        text = (elem.text or "").strip()
        if not text:
            continue
        if tag == "QUANTIFICATION_VALUE":
            quant = float(text)
        elif tag == "BOA_ADD_OFFSET":
            band_id = elem.attrib.get("band_id")
            if band_id is not None:
                offsets[band_id] = float(text)
            else:
                offsets.setdefault("default", float(text))
        elif tag in ("DATATAKE_SENSING_START", "PRODUCT_START_TIME", "SENSING_TIME"):
            if acq_time is None:
                acq_time = text
        elif tag == "SPACECRAFT_NAME":
            spacecraft = text
        elif tag == "PROCESSING_BASELINE":
            baseline = text

    if acq_time and spacecraft:
        acq_key = (spacecraft, acq_time[:19])
    elif acq_time:
        acq_key = (folder_name.split("_")[0], acq_time[:19])
    else:
        parts = folder_name.split("_")
        acq_key = (parts[0], parts[1] if len(parts) > 1 else folder_name)

    off_b04 = offsets.get("3", offsets.get("B04", offsets.get("default", 0.0)))
    off_b08 = offsets.get("7", offsets.get("B08", offsets.get("default", 0.0)))
    return acq_key, baseline, quant, off_b04, off_b08


def read_to_target(src_path, dst_shape, dst_transform, dst_crs, resampling, dtype):
    dst = np.zeros(dst_shape, dtype=dtype)
    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
        )
    return dst


def main():
    with rasterio.open("data/target_grid_10m.tif") as ref:
        dst_shape = (ref.height, ref.width)
        dst_transform = ref.transform
        dst_crs = ref.crs

    product_dirs = sorted(
        d for d in glob.glob("data/products/*") if os.path.isdir(d)
    )

    acquisitions = {}
    for pdir in product_dirs:
        xml_path = os.path.join(pdir, "MTD_MSIL2A.xml")
        if not os.path.exists(xml_path):
            continue
        folder_name = os.path.basename(pdir)
        acq_key, baseline, quant, off_b04, off_b08 = parse_metadata(xml_path, folder_name)
        if acq_key not in acquisitions or baseline > acquisitions[acq_key][0]:
            acquisitions[acq_key] = (baseline, pdir, quant, off_b04, off_b08)

    clear_list = []
    ndvi_list = []

    for acq_key in sorted(acquisitions):
        _, pdir, quant, off_b04, off_b08 = acquisitions[acq_key]
        b04_dn = read_to_target(
            os.path.join(pdir, "B04.tif"),
            dst_shape,
            dst_transform,
            dst_crs,
            Resampling.bilinear,
            np.float32,
        )
        b08_dn = read_to_target(
            os.path.join(pdir, "B08.tif"),
            dst_shape,
            dst_transform,
            dst_crs,
            Resampling.bilinear,
            np.float32,
        )
        scl = read_to_target(
            os.path.join(pdir, "SCL.tif"),
            dst_shape,
            dst_transform,
            dst_crs,
            Resampling.nearest,
            np.uint8,
        )

        clear = np.isin(scl, [4, 5, 6])
        b04 = (b04_dn + off_b04) / quant
        b08 = (b08_dn + off_b08) / quant
        denom = b08 + b04

        ndvi = np.full(dst_shape, np.nan, dtype=np.float32)
        valid = clear & (denom != 0) & np.isfinite(denom)
        ndvi[valid] = (b08[valid] - b04[valid]) / denom[valid]

        clear_list.append(clear)
        ndvi_list.append(ndvi)

    clear_stack = np.stack(clear_list, axis=0)
    ndvi_stack = np.stack(ndvi_list, axis=0)

    zones = gpd.read_file("data/zones.geojson")
    if zones.crs != dst_crs:
        zones = zones.to_crs(dst_crs)

    answer = {}
    for _, row in zones.iterrows():
        zone_id = str(row["ZONE_ID"])
        mask = rasterize(
            [(row.geometry, 1)],
            out_shape=dst_shape,
            transform=dst_transform,
            fill=0,
            all_touched=False,
            dtype=np.uint8,
        ).astype(bool)

        n_cells = int(mask.sum())
        if n_cells == 0:
            answer[zone_id] = {"n_clear_acq": 0, "ndvi_p50": None}
            continue

        clear_counts = clear_stack[:, mask].sum(axis=1)
        n_clear_acq = int((clear_counts >= n_cells / 2.0).sum())

        zone_ndvi = ndvi_stack[:, mask]
        cell_medians = np.nanmedian(zone_ndvi, axis=0)
        ndvi_p50 = round(float(np.nanmean(cell_medians)), 3)

        answer[zone_id] = {"n_clear_acq": n_clear_acq, "ndvi_p50": ndvi_p50}

    with open("answer.json", "w") as f:
        json.dump(answer, f, indent=2)


if __name__ == "__main__":
    main()
```
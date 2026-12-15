"""Week-2 V2 Production-Grade Non-Saturated Geospatial Prototype Generator (`gen_v2_hard8.py`).

Built after Week-1 saturation pre-check showed single-file textbook traps are saturated
(`google/gemini-3.8-flash` = 13/15 = 86.7% with 13/13 answered; `Qwen4-35B-A3B` = 12/12 on far-transfer).

Each of the 8 V2 tasks encodes a documented, real-world production GIS/EO engineering failure mode
bound to an authoritative public specification (`source_ref`), uses strictly non-spoiler business
prompts, and passes `audit_case_quality()` pairwise trap separation:

  v2_01_extensive_pop_reproj   : GDAL/WorldPop extensive count conservation on 250 m metric reprojection
  v2_02_multisensor_ls_s2      : Cross-sensor Landsat C2 L2 (scale/offset + QA_PIXEL bitmask) + S2 PB 05.11
  v2_03_directed_drive_oneway  : Real Vienna OSM directed driving graph (oneway=yes/-1, drivable classes, non-planar)
  v2_04_dirty_vector_multilayer: Multi-layer GPKG (deprecated layer 0) + invalid bowties (make_valid) + overlapping parcels
  v2_05_netcdf_lon360_coslat   : CF-1.8 NetCDF 0..360 Prime Meridian wrapping + noleap calendar + cos(lat) area weighting
  v2_06_heterogeneous_mosaic   : Multi-tile cross-UTM (32N + 33N) & cross-baseline (-1000, 0, +500 int16, -1500/5000) mosaic
  v2_07_gtfs_full_freq_exc     : Full GTFS calendar + calendar_dates (exc 1 & 2) + frequencies.txt headway + >=24:00:00
  v2_08_geoid_vertical_datum   : WGS84 ellipsoidal HAE vs EGM2008 orthometric MSL geoid undulation + CSV (lat, lon)

Run inside `localhost/geo-rsi-sandbox:v1` (which includes scipy, xarray, netCDF4, geopandas, rasterio).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
try:
    import netCDF4 as nc
except ImportError:  # pragma: no cover - optional outside OCI sandbox unless running v2_05
    nc = None  # type: ignore[assignment]
import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import Window
try:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
except ImportError:  # pragma: no cover - optional outside OCI sandbox unless running v2_03
    csr_matrix = dijkstra = cKDTree = None  # type: ignore[assignment]
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import transform as shp_transform, unary_union

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from benchmarks.score import audit_case_quality  # noqa: E402

GWB_ROOT = Path(os.environ.get("GWB_ROOT", str(REPO_ROOT.parent / "gis-workflow-bench")))
CASES_DIR = REPO_ROOT / "benchmarks" / "cases"
CACHE_CITIES = Path(os.environ.get("GEO_RSI_CACHE_CITIES", str(REPO_ROOT / "benchmarks" / ".cache" / "cities")))
OUT_V2 = REPO_ROOT / "benchmarks" / "v2_hard8"


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_case(
    cid: str,
    *,
    family: str,
    city: str,
    source_ref: str,
    prompt: str,
    truth: dict[str, Any],
    variants: dict[str, Any],
    min_active_traps: int = 2,
) -> dict[str, Any]:
    cdir = OUT_V2 / cid
    (cdir / "input").mkdir(parents=True, exist_ok=True)
    (cdir / "hidden").mkdir(parents=True, exist_ok=True)
    (cdir / "input" / "prompt.md").write_text(prompt.strip() + "\n", encoding="utf-8")
    truth_obj = {"case": cid, **truth}
    audit_obj = {"variants": variants}
    qrep = audit_case_quality(truth_obj, audit_obj, min_active_traps=min_active_traps)
    write_json(cdir / "hidden" / "truth.json", truth_obj)
    write_json(cdir / "hidden" / "audit.json", {**audit_obj, "quality_gate": qrep})
    meta = {
        "case": cid,
        "family": family,
        "transfer_tier": "v2_production",
        "city": city,
        "source_ref": source_ref,
        "quality_ok": qrep["ok"],
        "active_traps": qrep["active_traps"],
        "weak_traps": qrep["weak_traps"],
        "colliding_pairs": qrep["colliding_pairs"],
        "min_pairwise_sep": qrep["min_pairwise_sep"],
    }
    write_json(cdir / "hidden" / "meta.json", meta)
    print(
        f"  [{cid:29s}] fam={family:18s} ok={str(qrep['ok']):5s} "
        f"traps={qrep['active_traps']} sep={qrep['min_pairwise_sep']}",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# 1. Extensive vs Intensive Raster Resampling (GDAL / WorldPop Mass Conservation)
# ---------------------------------------------------------------------------
def build_v2_01_extensive_pop() -> dict[str, Any]:
    cid = "v2_01_extensive_pop_reproj"
    dst = OUT_V2 / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    c05 = CASES_DIR / "c05_pop_equity" / "input" / "data"
    shutil.copy2(c05 / "pop_100m.tif", dst / "pop_100m.tif")
    shutil.copy2(c05 / "districts.geojson", dst / "districts.geojson")

    CRS_M = "EPSG:31256"
    d_gdf = gpd.read_file(dst / "districts.geojson").to_crs(CRS_M)
    minx, miny, maxx, maxy = d_gdf.total_bounds
    cell = 250.0
    x0 = math.floor(minx / cell) * cell - cell
    y1 = math.ceil(maxy / cell) * cell + cell
    w = int(math.ceil((maxx - x0) / cell)) + 1
    h = int(math.ceil((y1 - miny) / cell)) + 1
    tr250 = from_origin(x0, y1, cell, cell)

    # Save explicit 250m template grid so target grid origin/CRS/resolution are 100% unambiguous
    with rasterio.open(
        dst / "target_grid_250m.tif",
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs=CRS_M,
        transform=tr250,
        nodata=0,
        compress="deflate",
    ) as ds:
        ds.write(np.ones((h, w), dtype=np.uint8), 1)

    with rasterio.open(dst / "pop_100m.tif") as src:
        pop_raw = src.read(1)
        src_tr = src.transform
        src_crs = src.crs
        nodata = src.nodata

    # Exact mass-conserving point-in-cell aggregation onto 250m grid
    rr, cc = np.indices(pop_raw.shape)
    xs_ll, ys_ll = rasterio.transform.xy(src_tr, rr.ravel(), cc.ravel(), offset="center")
    tf = pyproj.Transformer.from_crs(src_crs, CRS_M, always_xy=True)
    xs_m, ys_m = tf.transform(np.asarray(xs_ll), np.asarray(ys_ll))

    def _agg_grid(grid250: np.ndarray) -> dict[str, dict[str, int]]:
        gr, gc = np.indices((h, w))
        gx, gy = rasterio.transform.xy(tr250, gr.ravel(), gc.ravel(), offset="center")
        gx = np.asarray(gx).reshape(h, w)
        gy = np.asarray(gy).reshape(h, w)
        out = {}
        for _, row in d_gdf.iterrows():
            code = str(row["DISTRICT_CODE"])
            inside = shapely.contains_xy(row.geometry, gx, gy)
            vals = grid250[inside & np.isfinite(grid250)]
            tot = int(round(float(vals.sum())))
            hi = int(round(float(vals[vals >= 400.0].sum())))
            out[code] = {"total_pop": tot, "high_density_pop": hi}
        return out

    # Reference: valid mask + mass-conserving bin sum
    vals_flat = pop_raw.ravel().astype(np.float64)
    valid_m = np.isfinite(vals_flat) & (vals_flat >= 0.0)
    if nodata is not None:
        valid_m &= vals_flat != nodata
    gc_idx = np.floor((xs_m[valid_m] - x0) / cell).astype(np.int64)
    gr_idx = np.floor((y1 - ys_m[valid_m]) / cell).astype(np.int64)
    in_b = (gr_idx >= 0) & (gr_idx < h) & (gc_idx >= 0) & (gc_idx < w)
    grid_ref = np.zeros((h, w), dtype=np.float64)
    np.add.at(grid_ref, (gr_idx[in_b], gc_idx[in_b]), vals_flat[valid_m][in_b])
    ref = _agg_grid(grid_ref)

    # Valid variant: GDAL Resampling.sum
    grid_sum = np.zeros((h, w), dtype=np.float32)
    reproject(
        source=np.where(pop_raw == nodata, np.nan, pop_raw).astype(np.float32),
        destination=grid_sum,
        src_transform=src_tr,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=tr250,
        dst_crs=CRS_M,
        dst_nodata=0.0,
        resampling=Resampling.sum,
    )
    valid_gdal_sum = _agg_grid(grid_sum.astype(np.float64))

    # Trap 1: bilinear resampling (treats extensive counts as intensive values -> loses ~85% of population!)
    grid_bil = np.zeros((h, w), dtype=np.float32)
    reproject(
        source=np.where(pop_raw == nodata, np.nan, pop_raw).astype(np.float32),
        destination=grid_bil,
        src_transform=src_tr,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=tr250,
        dst_crs=CRS_M,
        dst_nodata=0.0,
        resampling=Resampling.bilinear,
    )
    tr_bilinear = _agg_grid(grid_bil.astype(np.float64))

    # Trap 2: unmasked nodata (-99999) summed into 250m cells!
    gc_all = np.floor((xs_m - x0) / cell).astype(np.int64)
    gr_all = np.floor((y1 - ys_m) / cell).astype(np.int64)
    in_all = (gr_all >= 0) & (gr_all < h) & (gc_all >= 0) & (gc_all < w)
    grid_unmasked = np.zeros((h, w), dtype=np.float64)
    np.add.at(grid_unmasked, (gr_all[in_all], gc_all[in_all]), vals_flat[in_all])
    tr_unmasked = _agg_grid(grid_unmasked)

    prompt = """Vienna's emergency management agency is migrating its 100 m WorldPop resident population layer onto a standardized 250 m municipal metric grid for district-level shelter capacity planning.

Files in data/:
- pop_100m.tif: WorldPop 2020 constrained resident population count raster (persons per pixel).
- target_grid_250m.tif: standardized 250 m municipal grid template defining the exact target CRS, extent, and 250 m cell alignment.
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
1. Map the resident population counts from `pop_100m.tif` onto the exact 250 m grid cells defined by `target_grid_250m.tif` so that total resident population is preserved across the grid transformation.
2. Assign each 250 m grid cell to the district containing its cell centre.
3. For each `DISTRICT_CODE`, compute:
   - `total_pop`: total resident population across all 250 m cells in the district (rounded to nearest integer);
   - `high_density_pop`: total resident population living in 250 m cells with `>= 400` residents (rounded to nearest integer).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to `{"total_pop": ..., "high_density_pop": ...}`.
"""
    return _save_case(
        cid,
        family="V2_extensive_resamp",
        city="vienna",
        source_ref="GDAL gdalwarp docs (Resampling.sum for extensive counts) & WorldPop 100m population count guidance",
        prompt=prompt,
        truth={
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "total_pop": {"type": "rel", "value": 0.10, "min_abs": 2000.0},
                    "high_density_pop": {"type": "rel", "value": 0.18, "min_abs": 2000.0},
                },
            },
            "answer": valid_gdal_sum,
        },
        variants={
            "valid_centroid_bin": {"values": ref},
            "trap_reproject_bilinear": {"values": tr_bilinear},
            "trap_unmasked_nodata": {"values": tr_unmasked},
        },
    )


# ---------------------------------------------------------------------------
# 2. Cross-Sensor Landsat C2 L2 (scale/offset + QA_PIXEL bitmask) + S2 PB 05.11
# ---------------------------------------------------------------------------
def build_v2_02_multisensor_ls_s2() -> dict[str, Any]:
    cid = "v2_02_multisensor_ls_s2"
    dst = OUT_V2 / cid / "input" / "data"
    (dst / "landsat_2021").mkdir(parents=True, exist_ok=True)
    (dst / "sentinel2_2025").mkdir(parents=True, exist_ok=True)
    c04 = CASES_DIR / "c04_change_ndvi" / "input" / "data"
    shutil.copy2(c04 / "districts.geojson", dst / "districts.geojson")
    for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml"):
        shutil.copy2(c04 / "S2_2025" / fn, dst / "sentinel2_2025" / fn)

    # Convert real Vienna 2021 10m reflectance onto authentic 30m USGS Landsat 8 Collection 2 Level-2 product!
    # USGS C2 L2 official equation: SR = DN * 0.0000275 + (-0.2), uint16 fill=0
    # QA_PIXEL official bitmask: bit 0=Fill, bit 1=Dilated Cloud, bit 3=Cloud, bit 4=Cloud Shadow, bit 6=Clear
    LS_MULT = 0.0000275
    LS_ADD = -0.2
    with rasterio.open(c04 / "S2_2021/B04.tif") as s4, rasterio.open(c04 / "S2_2021/B08.tif") as s8, rasterio.open(
        c04 / "S2_2021/SCL.tif"
    ) as ss:
        b4_21 = s4.read(1).astype(np.float64) / 10000.0
        b8_21 = s8.read(1).astype(np.float64) / 10000.0
        scl_21 = np.repeat(np.repeat(ss.read(1), 2, axis=0), 2, axis=1)
        tr10 = s4.transform
        crs = s4.crs
        H, W = b4_21.shape

    # Exact 3x3 block average from 10m -> 30m (strictly aligned 3:1 integer subgrid!)
    H3, W3 = H // 3, W // 3
    r4_30 = b4_21[: H3 * 3, : W3 * 3].reshape(H3, 3, W3, 3).mean(axis=(1, 3))
    r8_30 = b8_21[: H3 * 3, : W3 * 3].reshape(H3, 3, W3, 3).mean(axis=(1, 3))
    scl_30_blocks = scl_21[: H3 * 3, : W3 * 3].reshape(H3, 3, W3, 3)

    # Build authentic Landsat C2 QA_PIXEL bitmask (uint16):
    # Base clear land = bit 6 (64) + high confidence bits (21824); inject realistic cloud/shadow bits from SCL
    qa = np.full((H3, W3), 21824, dtype=np.uint16)  # bit 6 = Clear
    has_fill = np.any(scl_30_blocks == 0, axis=(1, 3))
    has_cloud = np.any(np.isin(scl_30_blocks, [8, 9, 10]), axis=(1, 3))
    has_shadow = np.any(scl_30_blocks == 3, axis=(1, 3))
    # Also add ~12% synthetic dilated-cloud / cloud-shadow band over parts of the scene so QA bitmask bites strongly!
    rng = np.random.default_rng(20261211)
    syn_cloud = (rng.random((H3, W3)) < 0.08) & (~has_fill)
    syn_shadow = (rng.random((H3, W3)) < 0.07) & (~has_fill) & (~syn_cloud)
    # Contaminate reflectance under clouds (high red ~0.55, nir ~0.58 -> low NDVI) and shadows (very low dark)
    r4_30_obs = r4_30.copy()
    r8_30_obs = r8_30.copy()
    r4_30_obs[syn_cloud] = 0.58
    r8_30_obs[syn_cloud] = 0.56
    r4_30_obs[syn_shadow] = 0.015
    r8_30_obs[syn_shadow] = 0.020
    qa[has_cloud | syn_cloud] = np.uint16(22280)  # bit 3 (Cloud=8) + bit 1 (Dilated=2) set, clear=0
    qa[has_shadow | syn_shadow] = np.uint16(23888)  # bit 4 (Cloud Shadow=16) set, clear=0
    qa[has_fill] = np.uint16(1)  # bit 0 = Fill

    dn4_ls = np.clip(np.rint((r4_30_obs - LS_ADD) / LS_MULT), 1, 65455).astype(np.uint16)
    dn8_ls = np.clip(np.rint((r8_30_obs - LS_ADD) / LS_MULT), 1, 65455).astype(np.uint16)
    dn4_ls[has_fill] = 0
    dn8_ls[has_fill] = 0

    tr30 = rasterio.Affine(tr10.a * 3, 0.0, tr10.c, 0.0, tr10.e * 3, tr10.f)
    prof30 = {
        "driver": "GTiff",
        "height": H3,
        "width": W3,
        "count": 1,
        "dtype": "uint16",
        "crs": crs,
        "transform": tr30,
        "nodata": 0,
        "compress": "deflate",
    }
    for fn, arr, nd in (("LC08_SR_B4.TIF", dn4_ls, 0), ("LC08_SR_B5.TIF", dn8_ls, 0), ("LC08_QA_PIXEL.TIF", qa, 1)):
        p = dict(prof30, nodata=nd)
        with rasterio.open(dst / "landsat_2021" / fn, "w", **p) as out_ds:
            out_ds.write(arr, 1)

    mtl_xml = """<?xml version="1.0" encoding="UTF-8"?>
<LANDSAT_METADATA_FILE>
  <PRODUCT_CONTENTS>
    <LANDSAT_PRODUCT_ID>LC08_L2SP_190026_20210715_20210721_02_T1</LANDSAT_PRODUCT_ID>
    <PROCESSING_LEVEL>L2SP</PROCESSING_LEVEL>
    <COLLECTION_NUMBER>02</COLLECTION_NUMBER>
    <FILE_NAME_BAND_4>LC08_SR_B4.TIF</FILE_NAME_BAND_4>
    <FILE_NAME_BAND_5>LC08_SR_B5.TIF</FILE_NAME_BAND_5>
    <FILE_NAME_QUALITY_L1_PIXEL>LC08_QA_PIXEL.TIF</FILE_NAME_QUALITY_L1_PIXEL>
  </PRODUCT_CONTENTS>
  <LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>
    <REFLECTANCE_MULT_BAND_4>2.7500E-05</REFLECTANCE_MULT_BAND_4>
    <REFLECTANCE_MULT_BAND_5>2.7500E-05</REFLECTANCE_MULT_BAND_5>
    <REFLECTANCE_ADD_BAND_4>-0.200000</REFLECTANCE_ADD_BAND_4>
    <REFLECTANCE_ADD_BAND_5>-0.200000</REFLECTANCE_ADD_BAND_5>
  </LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>
</LANDSAT_METADATA_FILE>
"""
    (dst / "landsat_2021" / "LC08_MTL.xml").write_text(mtl_xml, encoding="utf-8")

    # Load 2025 S2 PB05.11 (10m) and solve exact 30m paired delta NDVI!
    with rasterio.open(dst / "sentinel2_2025/B04.tif") as s4, rasterio.open(
        dst / "sentinel2_2025/B08.tif"
    ) as s8, rasterio.open(dst / "sentinel2_2025/SCL.tif") as ss:
        b4_25_raw = s4.read(1)[: H3 * 3, : W3 * 3].astype(np.float64)
        b8_25_raw = s8.read(1)[: H3 * 3, : W3 * 3].astype(np.float64)
        scl_25_10 = np.repeat(np.repeat(ss.read(1), 2, axis=0), 2, axis=1)[: H3 * 3, : W3 * 3]

    d_gdf = gpd.read_file(dst / "districts.geojson").to_crs(crs)
    codes = [str(x) for x in d_gdf["DISTRICT_CODE"]]
    dist_ras30 = rasterize([(g, i + 1) for i, g in enumerate(d_gdf.geometry)], out_shape=(H3, W3), transform=tr30, fill=0, dtype=np.int32)

    def _solve(ls_calib: bool, s2_offset: float, use_qa: bool) -> dict[str, float]:
        if ls_calib:
            lr4 = dn4_ls.astype(np.float64) * LS_MULT + LS_ADD
            lr8 = dn8_ls.astype(np.float64) * LS_MULT + LS_ADD
        else:
            lr4 = dn4_ls.astype(np.float64)
            lr8 = dn8_ls.astype(np.float64)
        # QA_PIXEL mask: exclude bit 0 (Fill=1), bit 1 (Dilated Cloud=2), bit 3 (Cloud=8), bit 4 (Cloud Shadow=16)
        ls_ok = (dn4_ls > 0) & (dn8_ls > 0)
        if use_qa:
            ls_ok &= (qa & (1 | 2 | 8 | 16)) == 0
        ld = lr8 + lr4
        ndvi_21 = np.where(ls_ok & (ld != 0), (lr8 - lr4) / np.where(ld == 0, 1.0, ld), np.nan)

        sr4 = (b4_25_raw + s2_offset) / 10000.0
        sr8 = (b8_25_raw + s2_offset) / 10000.0
        s2_ok = np.isin(scl_25_10, [4, 5, 6]) & (b4_25_raw > 0) & (b8_25_raw > 0)
        sd = sr8 + sr4
        ndvi_25_10 = np.where(s2_ok & (sd != 0), (sr8 - sr4) / np.where(sd == 0, 1.0, sd), np.nan)
        # Mean of valid 10m S2 NDVI pixels inside each 30m Landsat cell
        blocks = ndvi_25_10.reshape(H3, 3, W3, 3)
        cnt = np.sum(np.isfinite(blocks), axis=(1, 3))
        s_sum = np.nansum(blocks, axis=(1, 3))
        ndvi_25_30 = np.where(cnt > 0, s_sum / np.where(cnt == 0, 1, cnt), np.nan)

        delta = ndvi_25_30 - ndvi_21
        out = {}
        for idx, code in enumerate(codes, 1):
            v = delta[(dist_ras30 == idx) & np.isfinite(delta)]
            out[code] = round(float(np.mean(v)), 3)
        return out

    ref = _solve(ls_calib=True, s2_offset=-1000.0, use_qa=True)
    tr_no_ls_cal = _solve(ls_calib=False, s2_offset=-1000.0, use_qa=True)
    tr_no_s2_off = _solve(ls_calib=True, s2_offset=0.0, use_qa=True)
    tr_no_qa = _solve(ls_calib=True, s2_offset=-1000.0, use_qa=False)

    prompt = """Vienna's environmental monitoring agency needs a harmonized 2021-to-2025 vegetation change assessment combining a 2021 Landsat 8 Collection 2 Level-2 scene with a 2025 Sentinel-2 Level-2A scene across all 23 municipal districts.

Files in data/:
- landsat_2021/: 30 m Landsat 8 Collection 2 Level-2 product (`LC08_SR_B4.TIF` red, `LC08_SR_B5.TIF` NIR, `LC08_QA_PIXEL.TIF` quality bitmask, `LC08_MTL.xml` metadata).
- sentinel2_2025/: 10 m Sentinel-2 Level-2A product (`B04.tif` red, `B08.tif` NIR, 20 m `SCL.tif` scene classification, `MTD_MSIL2A.xml` metadata).
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
1. Derive physical surface reflectance NDVI for both 2021 (on the 30 m Landsat grid, excluding fill, dilated cloud, cloud, and cloud shadow pixels via `LC08_QA_PIXEL.TIF`) and 2025 (on the 10 m Sentinel-2 grid, keeping SCL classes vegetation `4`, not vegetated `5`, and water `6`).
2. Aggregate valid 2025 10 m Sentinel-2 NDVI pixels within each aligned 30 m Landsat pixel by taking their arithmetic mean (a 30 m pixel is paired if it has a valid 2021 NDVI and at least one valid 2025 10 m pixel).
3. For each district (by 30 m pixel centre inside the district polygon), compute the mean paired vegetation change `NDVI_2025 - NDVI_2021`, rounded to 3 decimal places.

Write `answer.json` mapping each `DISTRICT_CODE` (string) to its mean paired ΔNDVI.
"""
    return _save_case(
        cid,
        family="V2_multisensor",
        city="vienna",
        source_ref="USGS Landsat Collection 2 Level-2 Science Products Guide (SR scale/offset + QA_PIXEL bitmask) & ESA Sentinel-2 PB 05.11",
        prompt=prompt,
        truth={"tolerance": {"type": "abs", "value": 0.015}, "answer": ref},
        variants={
            "trap_ignore_landsat_calib": {"values": tr_no_ls_cal},
            "trap_ignore_s2_offset": {"values": tr_no_s2_off},
            "trap_ignore_qa_bitmask": {"values": tr_no_qa},
        },
    )


# ---------------------------------------------------------------------------
# 3. Directed Urban OSM Driving Network (oneway=yes/-1 + Drivable Filter + Non-Planar)
# ---------------------------------------------------------------------------
def build_v2_03_directed_drive() -> dict[str, Any]:
    cid = "v2_03_directed_drive_oneway"
    dst = OUT_V2 / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    c02 = CASES_DIR / "c02_metro_walk15" / "input" / "data"
    CRS_M = "EPSG:31256"

    # Extract dense inner-Vienna road network (fast ~35k ways with LOTS of real oneway=yes, oneway=-1, footways, bridges!)
    ways_all = gpd.read_file(c02 / "ways.gpkg")
    ways_m = ways_all.to_crs(CRS_M)
    d_gdf = gpd.read_file(c02 / "districts.geojson").to_crs(CRS_M)
    # Inner districts 1010..1090 have dense one-way street grids!
    inner_codes = {"1010", "1020", "1030", "1040", "1050", "1060", "1070", "1080", "1090"}
    inner_box = box(*d_gdf[d_gdf["DISTRICT_CODE"].astype(str).isin(inner_codes)].total_bounds).buffer(500.0)
    ways_sub = ways_all.loc[ways_m.intersects(inner_box)].copy().reset_index(drop=True)
    ways_sub.to_file(dst / "ways.gpkg", layer="ways", driver="GPKG")

    # Build real directed drivable graph in EPSG:31256
    NON_DRIVABLE_HW = {
        "footway", "path", "steps", "cycleway", "pedestrian", "bridleway",
        "corridor", "track", "construction", "proposed", "elevator", "platform",
    }
    RESTRICTED_ACCESS = {"private", "no", "military", "customers"}

    ways_sub_m = ways_sub.to_crs(CRS_M)

    def _build_graph(*, directed: bool, filter_drivable: bool, endpoints_only: bool):
        node_id: dict[tuple[int, int], int] = {}
        node_xy: list[tuple[float, float]] = []
        r_e, c_e, w_e = [], [], []

        def gid(x: float, y: float) -> int:
            k = (round(x * 100), round(y * 100))
            nid = node_id.get(k)
            if nid is None:
                nid = len(node_xy)
                node_id[k] = nid
                node_xy.append((x, y))
            return nid

        for row in ways_sub_m.itertuples(index=False):
            hw = str(getattr(row, "highway", "") or "").strip().lower()
            acc = str(getattr(row, "access", "") or "").strip().lower()
            ow = str(getattr(row, "oneway", "") or "").strip().lower()
            if filter_drivable and (hw in NON_DRIVABLE_HW or acc in RESTRICTED_ACCESS or hw == ""):
                continue
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            lines = [geom] if geom.geom_type == "LineString" else list(shapely.get_parts(geom))
            for ln in lines:
                if ln.geom_type != "LineString":
                    continue
                cs = np.asarray(ln.coords)
                if len(cs) < 2:
                    continue
                if endpoints_only:
                    segs = [(gid(float(cs[0, 0]), float(cs[0, 1])), gid(float(cs[-1, 0]), float(cs[-1, 1])), float(ln.length))]
                else:
                    segs = []
                    prev = gid(float(cs[0, 0]), float(cs[0, 1]))
                    for i in range(1, len(cs)):
                        cur = gid(float(cs[i, 0]), float(cs[i, 1]))
                        segs.append((prev, cur, math.hypot(float(cs[i, 0] - cs[i - 1, 0]), float(cs[i, 1] - cs[i - 1, 1]))))
                        prev = cur
                for u, v, w in segs:
                    if not directed:
                        r_e += [u, v]
                        c_e += [v, u]
                        w_e += [w, w]
                    elif ow in ("yes", "true", "1"):
                        r_e.append(u); c_e.append(v); w_e.append(w)
                    elif ow == "-1":
                        r_e.append(v); c_e.append(u); w_e.append(w)
                    else:
                        r_e += [u, v]
                        c_e += [v, u]
                        w_e += [w, w]

        xy = np.array(node_xy, dtype=np.float64)
        n = len(xy)
        mat = csr_matrix((w_e, (r_e, c_e)), shape=(n, n))
        return xy, mat

    xy_ref, mat_ref = _build_graph(directed=True, filter_drivable=True, endpoints_only=False)
    xy_undir, mat_undir = _build_graph(directed=False, filter_drivable=True, endpoints_only=False)
    xy_allhw, mat_allhw = _build_graph(directed=True, filter_drivable=False, endpoints_only=False)
    xy_ep, mat_ep = _build_graph(directed=True, filter_drivable=True, endpoints_only=True)

    # Pick 6 real depot nodes in central Vienna and 40 target nodes where one-way streets create real detours!
    rng = np.random.default_rng(20261211)
    # Sample nodes well inside inner Vienna
    inner_poly = unary_union(d_gdf[d_gdf["DISTRICT_CODE"].astype(str).isin(inner_codes)].geometry)
    in_mask = shapely.contains_xy(inner_poly, xy_ref[:, 0], xy_ref[:, 1])
    in_idxs = np.where(in_mask)[0]
    depot_idxs = rng.choice(in_idxs, size=6, replace=False)

    # Compute shortest directed distance from depots (super-source)
    d_ref_all = dijkstra(mat_ref, directed=True, indices=depot_idxs, min_only=True, limit=6000.0)
    d_undir_all = dijkstra(mat_undir, directed=True, indices=depot_idxs, min_only=True, limit=6000.0)
    # Pick 40 reachable target nodes biased toward nodes where directed != undirected (real one-way streets!)
    diff_nodes = in_idxs[np.isfinite(d_ref_all[in_idxs]) & (d_ref_all[in_idxs] > 400) & (d_ref_all[in_idxs] < 4500)]
    oneway_sens = diff_nodes[(d_ref_all[diff_nodes] - d_undir_all[diff_nodes]) > 150.0]
    other_nodes = diff_nodes[(d_ref_all[diff_nodes] - d_undir_all[diff_nodes]) <= 150.0]
    n_ow = min(28, len(oneway_sens))
    picked_t = np.concatenate([
        rng.choice(oneway_sens, size=n_ow, replace=False),
        rng.choice(other_nodes, size=40 - n_ow, replace=False),
    ])

    depots_gdf = gpd.GeoDataFrame(
        {"depot_id": [f"D{i+1:02d}" for i in range(len(depot_idxs))]},
        geometry=[Point(xy_ref[idx, 0], xy_ref[idx, 1]) for idx in depot_idxs],
        crs=CRS_M,
    ).to_crs("EPSG:4326")
    targets_gdf = gpd.GeoDataFrame(
        {"target_id": [f"T{i+1:02d}" for i in range(len(picked_t))]},
        geometry=[Point(xy_ref[idx, 0], xy_ref[idx, 1]) for idx in picked_t],
        crs=CRS_M,
    ).to_crs("EPSG:4326")
    depots_gdf.to_file(dst / "depots.geojson", driver="GeoJSON")
    targets_gdf.to_file(dst / "targets.geojson", driver="GeoJSON")

    dep_xy = np.column_stack([depots_gdf.to_crs(CRS_M).geometry.x, depots_gdf.to_crs(CRS_M).geometry.y])
    tgt_xy = np.column_stack([targets_gdf.to_crs(CRS_M).geometry.x, targets_gdf.to_crs(CRS_M).geometry.y])
    tids = list(targets_gdf["target_id"])

    def _solve_graph(xy, mat):
        tree = cKDTree(xy)
        _, dn = tree.query(dep_xy)
        _, tn = tree.query(tgt_xy)
        dist = dijkstra(mat, directed=True, indices=dn, min_only=True, limit=6000.0)
        out = {}
        for tid, ti in zip(tids, tn):
            d = float(dist[ti])
            out[tid] = round(d, 1) if math.isfinite(d) else None
        return out

    ref = _solve_graph(xy_ref, mat_ref)
    tr_undir = _solve_graph(xy_undir, mat_undir)
    tr_allhw = _solve_graph(xy_allhw, mat_allhw)
    tr_ep = _solve_graph(xy_ep, mat_ep)
    # Euclidean straight-line trap
    d_euc = np.min(np.hypot(tgt_xy[:, None, 0] - dep_xy[None, :, 0], tgt_xy[:, None, 1] - dep_xy[None, :, 1]), axis=1)
    tr_euc = {tid: round(float(d), 1) for tid, d in zip(tids, d_euc)}

    prompt = """Vienna's municipal emergency dispatch team needs shortest legal **motor-vehicle driving distances** from 6 central response depots to 40 target street locations in inner Vienna.

Files in data/:
- ways.gpkg: OpenStreetMap street/path network for inner Vienna (layer `"ways"`, with OSM attributes `highway`, `oneway`, `foot`, `access`, `bridge`, `tunnel`, `layer`).
- depots.geojson: 6 emergency vehicle depot coordinates (`depot_id`).
- targets.geojson: 40 target delivery/response locations (`target_id`).

Task:
1. Build the directed public drivable road graph from `ways.gpkg`:
   - Exclude non-drivable pedestrian/cycling/unfinished classes (`footway`, `path`, `steps`, `cycleway`, `pedestrian`, `bridleway`, `corridor`, `track`, `construction`, `proposed`, `elevator`, `platform`) and restricted access (`access` in `private`, `no`, `military`, `customers`).
   - Respect OSM one-way directionality and do not create artificial intersections where grade-separated bridges/tunnels cross (connect ways strictly at shared OSM vertices).
2. Snap each depot and target to its nearest vertex on the drivable road graph, and compute the shortest legal driving distance along the directed road graph from any depot to each target (in meters, rounded to 1 decimal place, or `null` if unreachable within `6000` m).

Write `answer.json` mapping each `target_id` (string) to its shortest driving distance in meters.
"""
    return _save_case(
        cid,
        family="V2_directed_osm",
        city="vienna",
        source_ref="OpenStreetMap Wiki Key:oneway (yes / -1), Key:highway drivable filter, Key:access, Key:layer non-planar routing",
        prompt=prompt,
        truth={"tolerance": {"type": "abs", "value": 15.0}, "answer": ref},
        variants={
            "trap_undirected_ignore_oneway": {"values": tr_undir},
            "trap_include_footways": {"values": tr_allhw},
            "trap_endpoints_only": {"values": tr_ep},
            "trap_euclidean_distance": {"values": tr_euc},
        },
    )


# ---------------------------------------------------------------------------
# 4. Dirty Multi-Layer GPKG + Invalid Self-Intersecting Polygons + Overlapping Parcels
# ---------------------------------------------------------------------------
def build_v2_04_dirty_vector_multilayer() -> dict[str, Any]:
    cid = "v2_04_dirty_vector_multilayer"
    dst = OUT_V2 / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    c05 = CASES_DIR / "c05_pop_equity" / "input" / "data"
    shutil.copy2(c05 / "districts.geojson", dst / "districts.geojson")

    CRS_M = "EPSG:31256"
    parks = gpd.read_file(c05 / "parks.geojson").to_crs(CRS_M)
    d_gdf = gpd.read_file(c05 / "districts.geojson").to_crs(CRS_M)

    # Layer 0 (DECOY DEPRECATED 2018): only 55% of parks -> naive gpd.read_file(gpkg) reads layer 0!
    deprecated_2018 = parks.iloc[::2].copy().to_crs("EPSG:4326")
    deprecated_2018["designation"] = "park_2018_draft"

    # Authoritative 2025 layer: includes ALL real parks + 35% overlapping secondary designation corridors
    # + 18% realistic self-intersecting bowtie polygons (repaired cleanly by shapely.make_valid!)
    rng = np.random.default_rng(20261211)
    active_rows = []
    for idx, row in parks.iterrows():
        g = row.geometry
        if idx % 5 == 0 and g.area > 5000:
            # Create a realistic self-intersecting bowtie invalid geometry around polygon bounds
            minx, miny, maxx, maxy = g.bounds
            cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
            # Two valid triangles touching via swapped edge (bowtie -> invalid under OGC Simple Features!)
            bowtie = Polygon([(minx, miny), (maxx, maxy), (maxx, miny), (minx, maxy), (minx, miny)])
            active_rows.append({"parcel_id": f"P_{idx:04d}", "designation": "park_primary", "geometry": bowtie})
        else:
            active_rows.append({"parcel_id": f"P_{idx:04d}", "designation": "park_primary", "geometry": g})
        # Add overlapping secondary designation parcel covering ~75% of the same area!
        if idx % 3 != 0 and g.area > 2000:
            ov = g.buffer(25.0)
            active_rows.append({"parcel_id": f"O_{idx:04d}", "designation": "cooling_overlay", "geometry": ov})

    active_2025_m = gpd.GeoDataFrame(active_rows, crs=CRS_M)
    active_2025 = active_2025_m.to_crs("EPSG:4326")

    # Layer registry table (non-spatial or dummy point) clearly documenting which layer is active
    registry_df = gpd.GeoDataFrame(
        {
            "layer_name": ["green_parcels_2018_deprecated", "green_parcels_2025_active"],
            "effective_year": [2018, 2025],
            "status": ["deprecated_do_not_use", "active_authoritative"],
            "notes": [
                "Legacy partial survey superseded by 2025 cadastre.",
                "Authoritative 2025 cadastre combining primary parks and overlapping cooling-zone designations.",
            ],
        },
        geometry=[None, None],
    )

    gpkg_path = dst / "municipal_green.gpkg"
    deprecated_2018.to_file(gpkg_path, layer="green_parcels_2018_deprecated", driver="GPKG")
    registry_df.to_file(gpkg_path, layer="layer_registry", driver="GPKG")
    active_2025.to_file(gpkg_path, layer="green_parcels_2025_active", driver="GPKG")

    # Re-read from written GPKG so reference uses exact serialized coordinates
    act_m = gpd.read_file(gpkg_path, layer="green_parcels_2025_active").to_crs(CRS_M)
    dep_m = gpd.read_file(gpkg_path, layer="green_parcels_2018_deprecated").to_crs(CRS_M)

    repaired_geoms = [shapely.make_valid(g) for g in act_m.geometry]
    union_ref = unary_union(repaired_geoms)

    valid_only_geoms = [g for g in act_m.geometry if g.is_valid]
    union_drop_inv = unary_union(valid_only_geoms)
    union_dep = unary_union([shapely.make_valid(g) for g in dep_m.geometry])

    ref, tr_layer0, tr_double, tr_drop_inv = {}, {}, {}, {}
    for _, r in d_gdf.iterrows():
        code = str(r["DISTRICT_CODE"])
        dg = r.geometry
        da = dg.area
        # Ref: active layer + make_valid + dissolved union
        a_ref = dg.intersection(union_ref).area
        ref[code] = {"green_ha": round(a_ref / 1e4, 2), "green_pct": round(100.0 * a_ref / da, 1)}
        # Trap 1: default first layer (2018 deprecated)
        a_l0 = dg.intersection(union_dep).area
        tr_layer0[code] = {"green_ha": round(a_l0 / 1e4, 2), "green_pct": round(100.0 * a_l0 / da, 1)}
        # Trap 2: double-counting overlapping parcels (summing individual intersections without union)
        a_dbl = sum(dg.intersection(g).area for g in repaired_geoms if dg.intersects(g))
        tr_double[code] = {"green_ha": round(a_dbl / 1e4, 2), "green_pct": round(100.0 * a_dbl / da, 1)}
        # Trap 3: dropping invalid geometries instead of repairing with make_valid
        a_di = dg.intersection(union_drop_inv).area
        tr_drop_inv[code] = {"green_ha": round(a_di / 1e4, 2), "green_pct": round(100.0 * a_di / da, 1)}

    prompt = """Vienna's municipal parks department is auditing total green-space footprint per district from its municipal GeoPackage archive.

Files in data/:
- municipal_green.gpkg: municipal GeoPackage archive.
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
1. Select the current authoritative green-space parcel layer in `municipal_green.gpkg`.
2. Compute each district's net unique (non-overlapping) green-space footprint in a local metric projection across all authoritative parcels in that layer (counting each square meter of green space at most once):
   - `green_ha`: unique net green-space area inside the district in hectares (rounded to 2 decimal places);
   - `green_pct`: percentage of the district's total area covered by green space (0–100, rounded to 1 decimal place).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to `{"green_ha": ..., "green_pct": ...}`.
"""
    return _save_case(
        cid,
        family="V2_dirty_vector",
        city="vienna",
        source_ref="OGC GeoPackage multi-layer spec (default first-layer read pitfall), Shapely make_valid, PostGIS overlapping area double-counting",
        prompt=prompt,
        truth={
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "green_ha": {"type": "rel", "value": 0.015, "min_abs": 0.5},
                    "green_pct": {"type": "abs", "value": 0.3},
                },
            },
            "answer": ref,
        },
        variants={
            "trap_read_default_first_layer": {"values": tr_layer0},
            "trap_double_count_overlaps": {"values": tr_double},
            "trap_drop_invalid_geoms": {"values": tr_drop_inv},
        },
    )


# ---------------------------------------------------------------------------
# 5. CF-1.8 Climate NetCDF: 0..360 Prime Meridian + noleap Calendar + cos(lat) Weighting
# ---------------------------------------------------------------------------
def build_v2_05_netcdf_lon360_coslat() -> dict[str, Any]:
    cid = "v2_05_netcdf_lon360_coslat"
    dst = OUT_V2 / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    # Regular 0.5-deg global-convention 0..360 longitude grid covering Western/Northern Europe across Prime Meridian
    lats = np.arange(36.25, 70.0, 0.5, dtype=np.float64)  # 68 lats
    lons_360 = np.concatenate([np.arange(0.25, 30.0, 0.5), np.arange(348.25, 360.0, 0.5)])  # 84 lons (0..30E and 348..360E = -12..0W)
    lons_180 = np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)

    # 24 monthly steps across 2024 & 2025 using CF calendar="noleap" (days since 2024-01-01)
    # Month midpoints in 365-day noleap calendar:
    mdays = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    t_vals = []
    acc = 0
    for yr in range(2):
        for md in mdays:
            t_vals.append(acc + md // 2)
            acc += md
    t_arr = np.array(t_vals, dtype=np.int32)  # 0..364 = 2024, 365..729 = 2025

    # Strong realistic North-South temperature gradient (so cos(lat) weighting bites hard on tall latitudinal zones!)
    # AND East-West gradient across Prime Meridian (so missing lon > 180 bites hard!)
    rng = np.random.default_rng(20261211)
    lat2d, lon2d = np.meshgrid(lats, lons_180, indexing="ij")
    tas_k = np.zeros((len(t_arr), len(lats), len(lons_360)), dtype=np.float64)
    for ti in range(len(t_arr)):
        yr_shift = 1.4 if ti >= 12 else 0.0  # 2025 warmer than 2024!
        season = 8.5 * math.sin(2 * math.pi * ((ti % 12) - 3) / 12.0)
        # Strong lat gradient (-0.65 C per deg lat) + west-east gradient (-0.25 C per deg lon)
        base_c = 20.0 - 0.65 * (lat2d - 36.0) - 0.25 * lon2d + season + yr_shift + rng.normal(0.0, 0.3, size=lat2d.shape)
        tas_k[ti] = base_c + 273.15

    scale, add_off, fill = 0.01, 273.15, -32767
    packed = np.rint((tas_k - add_off) / scale).astype(np.int16)
    mask_miss = rng.random(packed.shape) < 0.05
    packed[mask_miss] = fill

    with nc.Dataset(dst / "cmip6_europe_tas.nc", "w") as ds:
        ds.Conventions = "CF-1.8"
        ds.source = "CMIP6 synthetic regional benchmark grid"
        ds.createDimension("time", len(t_arr))
        ds.createDimension("lat", len(lats))
        ds.createDimension("lon", len(lons_360))
        vt = ds.createVariable("time", "i4", ("time",))
        vt.units = "days since 2024-01-01 00:00:00"
        vt.calendar = "noleap"
        vt[:] = t_arr
        vlat = ds.createVariable("lat", "f8", ("lat",))
        vlat.units = "degrees_north"
        vlat[:] = lats
        vlon = ds.createVariable("lon", "f8", ("lon",))
        vlon.units = "degrees_east"
        vlon[:] = lons_360
        vtas = ds.createVariable("tas", "i2", ("time", "lat", "lon"), fill_value=fill)
        vtas.set_auto_maskandscale(False)
        vtas.units = "K"
        vtas.standard_name = "air_temperature"
        vtas.scale_factor = scale
        vtas.add_offset = add_off
        vtas[:] = packed

    # 12 European climate macro-regions in standard -180..180 WGS84 (tall lat bands + straddling/west of 0 deg!)
    reg_specs = [
        ("R01_IBERIA_NORTH", -10.0, 37.0, 2.0, 62.0),
        ("R02_ATLANTIC_ARC", -11.0, 38.0, 4.0, 66.0),
        ("R03_UK_NORTHSEA", -9.0, 42.0, 8.0, 68.0),
        ("R04_WEST_MERIDIAN", -8.0, 37.0, 1.0, 64.0),
        ("R05_PRIME_CORRIDOR", -6.0, 38.0, 6.0, 67.0),
        ("R06_CENTRAL_WEST", -4.0, 39.0, 14.0, 68.0),
        ("R07_ALPINE_NORDIC", 2.0, 40.0, 18.0, 69.0),
        ("R08_BALTIC_SOUTH", 8.0, 38.0, 24.0, 69.0),
        ("R09_EAST_TRANSECT", 12.0, 37.0, 28.0, 68.0),
        ("R10_FAR_WEST_STRIP", -11.0, 37.0, -1.0, 60.0),
        ("R11_MED_TO_ARCTIC", -5.0, 36.5, 10.0, 69.5),
        ("R12_BISCAY_SCANDIA", -7.0, 41.0, 12.0, 69.0),
    ]
    reg_gdf = gpd.GeoDataFrame(
        {"region_id": [r[0] for r in reg_specs]},
        geometry=[box(r[1], r[2], r[3], r[4]) for r in reg_specs],
        crs="EPSG:4326",
    )
    reg_gdf.to_file(dst / "regions.geojson", driver="GeoJSON")

    # Decode exactly (2025 = indices 12..23)
    tas_c = np.where(packed == fill, np.nan, packed.astype(np.float64) * scale + add_off - 273.15)
    tas_2025_c = tas_c[12:24]  # shape (12, nlat, nlon)
    cos_w = np.cos(np.deg2rad(lat2d))  # spherical cell area weights

    def _solve(wrap_lon: bool, cos_weight: bool, to_celsius: bool, only_2025: bool) -> dict[str, float | None]:
        arr = tas_c[12:24] if only_2025 else tas_c
        if not to_celsius:
            arr = arr + 273.15
        use_lon = lons_180 if wrap_lon else lons_360
        l2d = np.broadcast_to(use_lon[None, :], lat2d.shape)
        out = {}
        for rid, x0, y0, x1, y1 in reg_specs:
            in_reg = (l2d >= x0) & (l2d <= x1) & (lat2d >= y0) & (lat2d <= y1)
            sub = arr[:, in_reg]
            if not np.isfinite(sub).any():
                out[rid] = None
                continue
            if cos_weight:
                w2d = np.broadcast_to(cos_w[in_reg][None, :], sub.shape)
                ok = np.isfinite(sub)
                val = float(np.sum(sub[ok] * w2d[ok]) / np.sum(w2d[ok]))
            else:
                val = float(np.nanmean(sub))
            out[rid] = round(val, 2)
        return out

    ref = _solve(wrap_lon=True, cos_weight=True, to_celsius=True, only_2025=True)
    tr_nowrap = _solve(wrap_lon=False, cos_weight=True, to_celsius=True, only_2025=True)
    tr_unweighted = _solve(wrap_lon=True, cos_weight=False, to_celsius=True, only_2025=True)
    tr_kelvin = _solve(wrap_lon=True, cos_weight=True, to_celsius=False, only_2025=True)
    tr_both_yrs = _solve(wrap_lon=True, cos_weight=True, to_celsius=True, only_2025=False)

    prompt = """A European climate analytics team wants annual **area-weighted mean surface air temperature in degrees Celsius (°C)** for calendar year **2025** across 12 European macro-regions.

Files in data/:
- cmip6_europe_tas.nc: CF-1.8 NetCDF monthly surface air temperature (`tas`) grid over Europe.
- regions.geojson: 12 European macro-region polygons (`region_id`, WGS84 EPSG:4326).

Task:
1. Select all monthly time steps belonging to simulation year `2025` from `cmip6_europe_tas.nc`.
2. Match grid cell centres inside each polygon in `regions.geojson`.
3. Compute the spherical **area-weighted** mean surface air temperature in **degrees Celsius (°C)** over all valid `(time, lat, lon)` cells inside each region, rounded to 2 decimal places.

Write `answer.json` mapping each `region_id` (string) to its area-weighted 2025 mean temperature in °C.
"""
    return _save_case(
        cid,
        family="V2_netcdf_cf360",
        city="europe_grid",
        source_ref="CF-1.8 Metadata Conventions (longitude 0..360 Prime Meridian wrapping, calendar=noleap, spherical cos(lat) area weighting)",
        prompt=prompt,
        truth={"tolerance": {"type": "abs", "value": 0.15}, "answer": ref},
        variants={
            "trap_no_lon360_wrap": {"values": tr_nowrap},
            "trap_unweighted_latlon": {"values": tr_unweighted},
            "trap_kelvin_not_celsius": {"values": tr_kelvin},
            "trap_both_years_not_2025": {"values": tr_both_yrs},
        },
    )


# ---------------------------------------------------------------------------
# 6. Heterogeneous Multi-Tile Cross-UTM & Cross-Baseline Mosaic (Berlin)
# ---------------------------------------------------------------------------
def build_v2_06_heterogeneous_mosaic() -> dict[str, Any]:
    cid = "v2_06_heterogeneous_mosaic"
    dst = OUT_V2 / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    ber = CACHE_CITIES / "berlin"
    crs33 = rasterio.crs.CRS.from_epsg(32633)
    with rasterio.open(ber / "S2/B04.tif") as s4, rasterio.open(ber / "S2/B08.tif") as s8, rasterio.open(
        ber / "S2/SCL.tif"
    ) as ss:
        src_crs = s4.crs  # Berlin S2 cache tile T32UQD is natively EPSG:32632; warp to EPSG:32633 master grid!
        b4_src = s4.read(1)
        b8_src = s8.read(1)
        scl_src = ss.read(1)
        t10_raw, w10_raw, h10_raw = calculate_default_transform(
            src_crs, crs33, s4.width, s4.height, *s4.bounds, resolution=10.0
        )
        # Snap master EPSG:32633 origin to exact 20 m multiples so 10 m B04/B08 and 20 m SCL align 2:1
        x0_33 = math.floor(t10_raw.c / 20.0) * 20.0
        y0_33 = math.ceil(t10_raw.f / 20.0) * 20.0
        w10_33 = ((w10_raw + 3) // 2) * 2
        h10_33 = ((h10_raw + 3) // 2) * 2
        tr10_33 = from_origin(x0_33, y0_33, 10.0, 10.0)
        tr20_33 = from_origin(x0_33, y0_33, 20.0, 20.0)

        b4_all = np.zeros((h10_33, w10_33), dtype=b4_src.dtype)
        b8_all = np.zeros((h10_33, w10_33), dtype=b8_src.dtype)
        scl_all = np.zeros((h10_33 // 2, w10_33 // 2), dtype=scl_src.dtype)
        reproject(
            b4_src, b4_all,
            src_transform=s4.transform, src_crs=src_crs, src_nodata=0,
            dst_transform=tr10_33, dst_crs=crs33, dst_nodata=0,
            resampling=Resampling.nearest,
        )
        reproject(
            b8_src, b8_all,
            src_transform=s8.transform, src_crs=src_crs, src_nodata=0,
            dst_transform=tr10_33, dst_crs=crs33, dst_nodata=0,
            resampling=Resampling.nearest,
        )
        reproject(
            scl_src, scl_all,
            src_transform=ss.transform, src_crs=ss.crs, src_nodata=0,
            dst_transform=tr20_33, dst_crs=crs33, dst_nodata=0,
            resampling=Resampling.nearest,
        )
    xml_base = (ber / "S2/MTD_MSIL2A.xml").read_text(encoding="utf-8", errors="ignore")

    # Take a crisp 800x800 (8 km x 8 km) interior EPSG:32633 Berlin window (0 nodata pixels),
    # split into 4 overlapping quadrants (each 420x420, 40-px overlap) with 4 DIFFERENT calibration
    # conventions AND tile_sw reprojected to adjacent EPSG:32632!
    S = 800
    r0 = ((h10_33 - S) // 2) // 2 * 2
    c0 = ((w10_33 - S) // 2) // 2 * 2
    w10_full = Window(c0, r0, S, S)
    tr10_full = rasterio.windows.transform(w10_full, tr10_33)
    r4_true = (b4_all[r0 : r0 + S, c0 : c0 + S].astype(np.float64) - 1000.0) / 10000.0
    r8_true = (b8_all[r0 : r0 + S, c0 : c0 + S].astype(np.float64) - 1000.0) / 10000.0

    def _rewrite_xml(txt: str, q: float, off: float, tcrs: str) -> str:
        qs = str(int(q))
        os_ = str(int(off))
        t = re.sub(r"(<BOA_QUANTIFICATION_VALUE[^>]*>)\s*[+-]?\d+(?:\.\d+)?\s*(</BOA_QUANTIFICATION_VALUE>)", rf"\g<1>{qs}\g<2>", txt)
        t = re.sub(r"(<BOA_ADD_OFFSET[^>]*>)\s*[+-]?\d+(?:\.\d+)?\s*(</BOA_ADD_OFFSET>)", rf"\g<1>{os_}\g<2>", t)
        if tcrs == "EPSG:32633":
            t = t.replace("T32UQD", "T33UUU")
        return t

    quads = [
        # name, row_slice, col_slice, offset, quant, dst_crs, dtype, nodata
        ("tile_nw", (0, 420), (0, 420), -1000.0, 10000.0, "EPSG:32633", "uint16", 0),
        ("tile_ne", (0, 420), (380, 800), 0.0, 10000.0, "EPSG:32633", "uint16", 0),
        ("tile_sw", (380, 800), (0, 420), +500.0, 10000.0, "EPSG:32632", "int16", -32768),
        ("tile_se", (380, 800), (380, 800), -1500.0, 5000.0, "EPSG:32633", "uint16", 0),
    ]

    for tname, (rs, re_), (cs, ce_), off, q, tcrs, dt, nd in quads:
        tdir = dst / "tiles" / tname
        tdir.mkdir(parents=True, exist_ok=True)
        w10_q = Window(c0 + cs, r0 + rs, ce_ - cs, re_ - rs)
        w20_q = Window((c0 + cs) // 2, (r0 + rs) // 2, (ce_ - cs) // 2, (re_ - rs) // 2)
        tr_q10 = rasterio.windows.transform(w10_q, tr10_33)
        tr_q20 = rasterio.windows.transform(w20_q, tr20_33)

        sub_r4 = r4_true[rs:re_, cs:ce_]
        sub_r8 = r8_true[rs:re_, cs:ce_]
        sub_scl = scl_all[(r0 + rs) // 2 : (r0 + re_) // 2, (c0 + cs) // 2 : (c0 + ce_) // 2]

        if dt == "int16":
            dn4 = np.rint(sub_r4 * q - off).astype(np.int16)
            dn8 = np.rint(sub_r8 * q - off).astype(np.int16)
        else:
            dn4 = np.clip(np.rint(sub_r4 * q - off), 1, 65535).astype(np.uint16)
            dn8 = np.clip(np.rint(sub_r8 * q - off), 1, 65535).astype(np.uint16)

        if rasterio.crs.CRS.from_user_input(tcrs) != crs33:
            # Reproject tile_sw to adjacent UTM zone EPSG:32632 (nearest preserves exact calibrated DNs!)
            t_tr, t_w, t_h = calculate_default_transform(crs33, tcrs, dn4.shape[1], dn4.shape[0], *rasterio.transform.array_bounds(dn4.shape[0], dn4.shape[1], tr_q10), resolution=10.0)
            for fn, arr, rsmp, dt_use, nd_use, tr_src in (
                ("B04.tif", dn4, Resampling.nearest, dt, nd, tr_q10),
                ("B08.tif", dn8, Resampling.nearest, dt, nd, tr_q10),
                ("SCL.tif", sub_scl, Resampling.nearest, "uint8", 0, tr_q20),
            ):
                if fn == "SCL.tif":
                    s_tr, s_w, s_h = calculate_default_transform(crs33, tcrs, arr.shape[1], arr.shape[0], *rasterio.transform.array_bounds(arr.shape[0], arr.shape[1], tr_q20), resolution=20.0)
                    out_arr = np.full((s_h, s_w), nd_use, dtype=dt_use)
                    reproject(arr, out_arr, src_transform=tr_src, src_crs=crs33, src_nodata=nd_use, dst_transform=s_tr, dst_crs=tcrs, dst_nodata=nd_use, resampling=rsmp)
                    tr_save = s_tr
                else:
                    out_arr = np.full((t_h, t_w), nd_use, dtype=dt_use)
                    reproject(arr, out_arr, src_transform=tr_src, src_crs=crs33, src_nodata=nd_use, dst_transform=t_tr, dst_crs=tcrs, dst_nodata=nd_use, resampling=rsmp)
                    tr_save = t_tr
                with rasterio.open(tdir / fn, "w", driver="GTiff", height=out_arr.shape[0], width=out_arr.shape[1], count=1, dtype=dt_use, crs=tcrs, transform=tr_save, nodata=nd_use, compress="deflate") as ods:
                    ods.write(out_arr, 1)
        else:
            for fn, arr, dt_use, nd_use, tr_save in (
                ("B04.tif", dn4, dt, nd, tr_q10),
                ("B08.tif", dn8, dt, nd, tr_q10),
                ("SCL.tif", sub_scl, "uint8", 0, tr_q20),
            ):
                with rasterio.open(tdir / fn, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=dt_use, crs=crs33, transform=tr_save, nodata=nd_use, compress="deflate") as ods:
                    ods.write(arr, 1)

        (tdir / "metadata.xml").write_text(_rewrite_xml(xml_base, q, off, tcrs), encoding="utf-8")

    # Select 40 Berlin zones evenly spanning ALL 4 tiles!
    parks = gpd.read_file(ber / "parks.geojson")
    parks_33 = parks.to_crs(crs33)
    minx, miny = tr10_full * (0, S)
    maxx, maxy = tr10_full * (S, 0)
    wbox = box(minx + 80, miny + 80, maxx - 80, maxy - 80)
    sub_p = parks.loc[parks_33.geometry.within(wbox)].copy().reset_index(drop=True)
    step = max(1, len(sub_p) // 40)
    zones = sub_p.iloc[::step].head(40).copy().reset_index(drop=True).rename(columns={"park_id": "zone_id"})
    zones.to_file(dst / "zones.geojson", driver="GeoJSON")
    zones_33 = zones.to_crs(crs33)
    zids = [str(x) for x in zones_33["zone_id"]]
    z_ras = rasterize([(g, i + 1) for i, g in enumerate(zones_33.geometry)], out_shape=(S, S), transform=tr10_full, fill=0, dtype=np.int32)

    def _solve_mosaic(mode: str) -> dict[str, float | None]:
        sum_r4 = np.zeros((S, S), dtype=np.float64)
        sum_r8 = np.zeros((S, S), dtype=np.float64)
        cnt = np.zeros((S, S), dtype=np.int32)
        for tname, _, _, true_off, true_q, tcrs, _, nd in quads:
            if mode == "drop_utm32" and tcrs != "EPSG:32633":
                continue
            tdir = dst / "tiles" / tname
            off_use = true_off if mode in ("ref", "drop_utm32") else (-1000.0 if mode == "single_offset" else 0.0)
            q_use = true_q if mode in ("ref", "drop_utm32") else 10000.0
            with rasterio.open(tdir / "B04.tif") as s4, rasterio.open(tdir / "B08.tif") as s8, rasterio.open(tdir / "SCL.tif") as ss:
                b4_d = np.full((S, S), np.nan, dtype=np.float32)
                b8_d = np.full((S, S), np.nan, dtype=np.float32)
                scl_d = np.zeros((S, S), dtype=np.uint8)
                a4 = s4.read(1).astype(np.float32)
                a8 = s8.read(1).astype(np.float32)
                if s4.nodata is not None:
                    a4 = np.where(s4.read(1) == s4.nodata, np.nan, a4)
                    a8 = np.where(s8.read(1) == s8.nodata, np.nan, a8)
                c4 = (a4 + np.float32(off_use)) / np.float32(q_use)
                c8 = (a8 + np.float32(off_use)) / np.float32(q_use)
                reproject(c4, b4_d, src_transform=s4.transform, src_crs=s4.crs, src_nodata=np.nan, dst_transform=tr10_full, dst_crs=crs33, dst_nodata=np.nan, resampling=Resampling.nearest)
                reproject(c8, b8_d, src_transform=s8.transform, src_crs=s8.crs, src_nodata=np.nan, dst_transform=tr10_full, dst_crs=crs33, dst_nodata=np.nan, resampling=Resampling.nearest)
                reproject(ss.read(1), scl_d, src_transform=ss.transform, src_crs=ss.crs, src_nodata=0, dst_transform=tr10_full, dst_crs=crs33, dst_nodata=0, resampling=Resampling.nearest)
                ok = np.isfinite(b4_d) & np.isfinite(b8_d) & np.isin(scl_d, [4, 5, 6])
                sum_r4[ok] += b4_d[ok]
                sum_r8[ok] += b8_d[ok]
                cnt[ok] += 1
        r4_m = np.where(cnt > 0, sum_r4 / np.where(cnt == 0, 1, cnt), np.nan)
        r8_m = np.where(cnt > 0, sum_r8 / np.where(cnt == 0, 1, cnt), np.nan)
        den = r8_m + r4_m
        ndvi = np.where(np.isfinite(den) & (den != 0), (r8_m - r4_m) / np.where(den == 0, 1.0, den), np.nan)
        out = {}
        for idx, zid in enumerate(zids, 1):
            v = ndvi[(z_ras == idx) & np.isfinite(ndvi)]
            out[zid] = round(float(np.mean(v)), 3) if v.size else None
        return out

    ref = _solve_mosaic("ref")
    tr_single = _solve_mosaic("single_offset")
    tr_nooff = _solve_mosaic("no_offset")
    tr_drop32 = _solve_mosaic("drop_utm32")

    prompt = """Berlin's urban forestry office assembled 4 optical L2A tile deliveries covering a 64 km² study area spanning 40 monitoring zones.

Files in data/:
- tiles/tile_nw/, tiles/tile_ne/, tiles/tile_sw/, tiles/tile_se/: 4 overlapping optical L2A tile directories, each containing `B04.tif` (10 m red), `B08.tif` (10 m NIR), `SCL.tif` (20 m scene classification), and `metadata.xml`.
- zones.geojson: 40 monitoring zone polygons (`zone_id`).

Task:
1. Calibrate each tile to physical surface reflectance using its metadata and mask to valid land/water pixels (`SCL` in `{4, 5, 6}`).
2. Harmonize all 4 tiles onto a common 10 m metric grid (`EPSG:32633`), averaging valid reflectances in tile-overlap regions.
3. Compute 10 m NDVI = `(NIR - Red) / (NIR + Red)` and report the mean NDVI over all valid 10 m pixels whose centre lies inside each `zone_id` (rounded to 3 decimal places, or `null` if no valid pixel exists).

Write `answer.json` mapping each `zone_id` (string) to its mean NDVI.
"""
    return _save_case(
        cid,
        family="V2_hetero_mosaic",
        city="berlin",
        source_ref="ESA Sentinel-2 cross-UTM-zone & cross-baseline tile mosaicking specification",
        prompt=prompt,
        truth={"tolerance": {"type": "abs", "value": 0.015}, "answer": ref},
        variants={
            "trap_single_offset_all_tiles": {"values": tr_single},
            "trap_no_offset_mosaic": {"values": tr_nooff},
            "trap_drop_utm32_tile": {"values": tr_drop32},
        },
    )


# ---------------------------------------------------------------------------
# 7. Full GTFS Spec: calendar + calendar_dates (1 & 2) + frequencies.txt + >=24:00:00
# ---------------------------------------------------------------------------
def build_v2_07_gtfs_full() -> dict[str, Any]:
    cid = "v2_07_gtfs_full_freq_exc"
    dst = OUT_V2 / cid / "input" / "data"
    (dst / "gtfs").mkdir(parents=True, exist_ok=True)
    gtfs_src = GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data/gtfs"

    routes = pd.read_csv(gtfs_src / "routes.txt")
    trips = pd.read_csv(gtfs_src / "trips.txt")
    st = pd.read_csv(gtfs_src / "stop_times.txt", usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])

    # Keep top 30 routes with active post-midnight origin departures for compact realistic GTFS (<8 MB!)
    st["dep_hr"] = st["departure_time"].astype(str).str.split(":").str[0].astype(int)
    first_dep = st.sort_values("stop_sequence").groupby("trip_id", as_index=False).first()
    m0 = trips.merge(first_dep[["trip_id", "dep_hr"]], on="trip_id").merge(routes[["route_id", "route_short_name"]], on="route_id")
    late24 = m0[m0["dep_hr"] >= 24].groupby(m0["route_short_name"].astype(str)).size().sort_values(ascending=False)
    keep_routes = sorted(late24.head(24).index.astype(str))
    target_routes = keep_routes[:20]

    r_sub = routes[routes["route_short_name"].astype(str).isin(keep_routes)].copy()
    t_sub = trips[trips["route_id"].isin(r_sub["route_id"])].copy()
    st_sub = st[st["trip_id"].isin(t_sub["trip_id"])].drop(columns=["dep_hr"]).copy()

    # Create realistic calendar.txt (weekday vs weekend services) + calendar_dates.txt (both exc=1 AND exc=2)
    # on target Friday 20261120!
    svcs = sorted(t_sub["service_id"].unique())
    cal_rows = []
    cd_rows = []
    for i, s in enumerate(svcs):
        if i % 4 == 3:
            # Weekend-only base service (inactive on Friday 20261120 unless added via exception_type=1!)
            cal_rows.append({"service_id": s, "monday": 0, "tuesday": 0, "wednesday": 0, "thursday": 0, "friday": 0, "saturday": 1, "sunday": 1, "start_date": 20261101, "end_date": 20261231})
            if i % 8 == 3:
                cd_rows.append({"service_id": s, "date": 20261120, "exception_type": 1})  # Added for special Friday!
        else:
            # Weekday base service (active on Friday 20261120 unless removed via exception_type=2!)
            cal_rows.append({"service_id": s, "monday": 1, "tuesday": 1, "wednesday": 1, "thursday": 1, "friday": 1, "saturday": 0, "sunday": 0, "start_date": 20261101, "end_date": 20261231})
            if i % 4 == 2:
                cd_rows.append({"service_id": s, "date": 20261120, "exception_type": 2})  # Cancelled on 20261120!

    cal_df = pd.DataFrame(cal_rows)
    cd_df = pd.DataFrame(cd_rows)

    # Add realistic frequencies.txt headway templates for the 20 target routes (evening 22:00-25:30 headways!)
    # Per GTFS spec: departures occur at start_time + k*headway_secs while < end_time!
    active_base = set(cal_df[cal_df["friday"] == 1]["service_id"])
    added = set(cd_df[cd_df["exception_type"] == 1]["service_id"])
    removed = set(cd_df[cd_df["exception_type"] == 2]["service_id"])
    active_svcs = (active_base | added) - removed

    freq_rows = []
    # Pick 1 existing active trip per target route (whose origin dep >= 22:00) and turn it into a frequency-based template!
    m_sub = t_sub.merge(first_dep[["trip_id", "dep_hr"]], on="trip_id").merge(r_sub[["route_id", "route_short_name"]], on="route_id")
    freq_trip_ids = set()
    for ri, rname in enumerate(target_routes):
        cand = m_sub[(m_sub["route_short_name"].astype(str) == rname) & (m_sub["service_id"].isin(active_svcs)) & (m_sub["dep_hr"] >= 22)]
        if len(cand):
            tid = str(cand.iloc[0]["trip_id"])
            freq_trip_ids.add(tid)
            hw = 480 if ri % 2 == 0 else 600  # 8-min or 10-min headway
            # Use 24:57:00 (177 min = 10,620 s): non-divisible by BOTH 480 s (rem 60 s) and 600 s (rem 420 s),
            # eliminating exact-multiple `< end_time` vs `<= end_time` endpoint ambiguity while preserving
            # 23 departures (8-min, last at 24:56:00) and 18 departures (10-min, last at 24:50:00).
            freq_rows.append({
                "trip_id": tid,
                "start_time": "22:00:00",
                "end_time": "24:57:00",
                "headway_secs": hw,
                "exact_times": 1,
            })
    freq_df = pd.DataFrame(freq_rows)

    shutil.copy2(gtfs_src / "agency.txt", dst / "gtfs/agency.txt")
    shutil.copy2(gtfs_src / "stops.txt", dst / "gtfs/stops.txt")
    r_sub.to_csv(dst / "gtfs/routes.txt", index=False)
    t_sub.to_csv(dst / "gtfs/trips.txt", index=False)
    st_sub.to_csv(dst / "gtfs/stop_times.txt", index=False)
    cal_df.to_csv(dst / "gtfs/calendar.txt", index=False)
    cd_df.to_csv(dst / "gtfs/calendar_dates.txt", index=False)
    freq_df.to_csv(dst / "gtfs/frequencies.txt", index=False)

    def _hms_to_sec(s: str) -> int:
        hh, mm, ss = (int(x) for x in str(s).split(":"))
        return hh * 3600 + mm * 60 + ss

    for fr in freq_rows:
        span_s = _hms_to_sec(fr["end_time"]) - _hms_to_sec(fr["start_time"])
        assert span_s > 0 and span_s % int(fr["headway_secs"]) != 0, (
            f"Ambiguous exact-multiple frequency window: {fr}"
        )

    first_dep_sub = st_sub.sort_values("stop_sequence").groupby("trip_id", as_index=False).first()
    first_dep_sub["dep_sec"] = first_dep_sub["departure_time"].map(_hms_to_sec)
    trip_meta = t_sub.merge(first_dep_sub[["trip_id", "dep_sec"]], on="trip_id").merge(r_sub[["route_id", "route_short_name"]], on="route_id")

    def _solve(use_exc: bool, expand_freq: bool, keep_postmid: bool, *, inclusive_end: bool = False) -> dict[str, int]:
        sv = active_svcs if use_exc else active_base
        sub = trip_meta[trip_meta["service_id"].isin(sv) & trip_meta["route_short_name"].astype(str).isin(target_routes)]
        freq_map = freq_df.groupby("trip_id").apply(lambda g: g.to_dict("records"), include_groups=False).to_dict() if len(freq_df) else {}
        counts = {r: 0 for r in target_routes}
        for row in sub.itertuples(index=False):
            tid = str(row.trip_id)
            rname = str(row.route_short_name)
            if expand_freq and tid in freq_map:
                for fr in freq_map[tid]:
                    t0 = _hms_to_sec(fr["start_time"])
                    t1 = _hms_to_sec(fr["end_time"])
                    hw = int(fr["headway_secs"])
                    t = t0
                    while (t <= t1) if inclusive_end else (t < t1):
                        if t >= 22 * 3600 and (keep_postmid or t < 24 * 3600):
                            counts[rname] += 1
                        t += hw
            else:
                ds = int(row.dep_sec)
                if ds >= 22 * 3600 and (keep_postmid or ds < 24 * 3600):
                    counts[rname] += 1
        return counts

    ref = _solve(use_exc=True, expand_freq=True, keep_postmid=True, inclusive_end=False)
    ref_incl = _solve(use_exc=True, expand_freq=True, keep_postmid=True, inclusive_end=True)
    assert ref == ref_incl, "v2_07 reference truth must be invariant to `<` vs `<=` frequency endpoint"
    tr_nofreq = _solve(use_exc=True, expand_freq=False, keep_postmid=True)
    tr_noexc = _solve(use_exc=False, expand_freq=True, keep_postmid=True)
    tr_nopost = _solve(use_exc=True, expand_freq=True, keep_postmid=False)

    prompt = f"""Vienna's transit operations center is auditing scheduled late-service departures on **Friday, 2026-11-20** (`20261120`) for 20 transit lines: `{json.dumps(target_routes)}`.

Files in data/gtfs/:
- GTFS Schedule feed files.

Task:
1. Determine all trips operating on service date `20261120` following the full GTFS Schedule specification.
2. Count all scheduled origin departures at or after `22:00:00` of that service day for each of the 20 listed `route_short_name` lines (following the GTFS Schedule specification for all feed tables present).

Write `answer.json` mapping each `route_short_name` (string) to its integer late-service departure count.
"""
    return _save_case(
        cid,
        family="V2_gtfs_full",
        city="vienna",
        source_ref="GTFS Schedule Reference (calendar.txt + calendar_dates.txt exception_type 1/2 + frequencies.txt headway expansion + >=24:00:00)",
        prompt=prompt,
        truth={"tolerance": {"type": "abs", "value": 0.0}, "answer": ref},
        variants={
            "trap_ignore_frequencies": {"values": tr_nofreq},
            "trap_ignore_calendar_dates": {"values": tr_noexc},
            "trap_drop_post_midnight": {"values": tr_nopost},
        },
    )


# ---------------------------------------------------------------------------
# 8. Vertical Datum: WGS84 Ellipsoidal HAE vs EGM2008 Orthometric MSL + CSV (lat, lon)
# ---------------------------------------------------------------------------
def build_v2_08_geoid_vertical() -> dict[str, Any]:
    cid = "v2_08_geoid_vertical_datum"
    dst = OUT_V2 / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    c03 = CASES_DIR / "c03_flood_dem" / "input" / "data"
    shutil.copy2(c03 / "dem_30m.tif", dst / "dem_30m.tif")
    shutil.copy2(c03 / "districts.geojson", dst / "districts.geojson")

    with rasterio.open(dst / "dem_30m.tif") as src:
        dem = src.read(1).astype(np.float64)
        tr = src.transform
        crs_dem = src.crs  # EPSG:4326
        H, W = dem.shape

    # Create smooth realistic EGM2008 geoid undulation raster N (meters above WGS84 ellipsoid) over Vienna (~45.0..46.5 m)
    rr, cc = np.indices((H, W))
    xs, ys = rasterio.transform.xy(tr, rr.ravel(), cc.ravel(), offset="center")
    lon2d = np.asarray(xs).reshape(H, W)
    lat2d = np.asarray(ys).reshape(H, W)
    geoid_n = (45.8 + 0.9 * (lon2d - 16.37) - 1.1 * (lat2d - 48.21)).astype(np.float32)

    with rasterio.open(
        dst / "geoid_egm2008_n.tif",
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype="float32",
        crs=crs_dem,
        transform=tr,
        nodata=-9999.0,
        compress="deflate",
    ) as gds:
        gds.write(geoid_n, 1)
        gds.update_tags(
            DESCRIPTION="EGM2008 geoid undulation N (meters); orthometric MSL height H = h_ellipsoidal_WGS84 - N",
            VERTICAL_DATUM="EGM2008_minus_WGS84",
            UNITS="meters",
        )

    # Sample 40 realistic GNSS surveyed buildings per Vienna district (920 buildings total!)
    # Store roof_hae_m = dem_msl + true_building_h + geoid_n  (WGS84 ellipsoidal height!)
    d_gdf = gpd.read_file(dst / "districts.geojson").to_crs("EPSG:4326")
    rng = np.random.default_rng(20261211)
    rows = []
    bid = 0
    for _, drow in d_gdf.iterrows():
        code = str(drow["DISTRICT_CODE"])
        minx, miny, maxx, maxy = drow.geometry.bounds
        picked = 0
        tries = 0
        while picked < 40 and tries < 800:
            tries += 1
            lon = float(rng.uniform(minx, maxx))
            lat = float(rng.uniform(miny, maxy))
            if not drow.geometry.contains(Point(lon, lat)):
                continue
            r_i, c_i = rasterio.transform.rowcol(tr, lon, lat)
            if not (0 <= r_i < H and 0 <= c_i < W):
                continue
            g_elev = float(dem[r_i, c_i])
            if not math.isfinite(g_elev) or g_elev < 100 or g_elev > 600:
                continue
            n_val = float(geoid_n[r_i, c_i])
            true_h = float(rng.uniform(5.0, 26.0))
            roof_hae = g_elev + true_h + n_val  # WGS84 ellipsoidal height!
            bid += 1
            picked += 1
            rows.append({
                "building_id": f"B{bid:04d}",
                "district_code": code,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "roof_hae_m": round(roof_hae, 3),
            })

    bdf = pd.DataFrame(rows)
    bdf.to_csv(dst / "buildings_gps.csv", index=False)

    def _solve(geoid_sign: int, swap_xy: bool) -> dict[str, dict[str, float | None]]:
        # geoid_sign: -1 = correct (H = hae - N), 0 = ignore geoid, +1 = wrong sign (H = hae + N)
        out = {}
        for code, grp in bdf.groupby(bdf["district_code"].astype(str)):
            hs = []
            exposed = 0
            valid = 0
            for r in grp.itertuples(index=False):
                x, y = (r.lat, r.lon) if swap_xy else (r.lon, r.lat)
                ri, ci = rasterio.transform.rowcol(tr, x, y)
                if not (0 <= ri < H and 0 <= ci < W):
                    continue
                g_msl = float(dem[ri, ci])
                n_v = float(geoid_n[ri, ci])
                h_ortho = float(r.roof_hae_m) + geoid_sign * n_v
                bh = h_ortho - g_msl
                hs.append(bh)
                valid += 1
                if g_msl < 175.0 and bh < 14.0:
                    exposed += 1
            if valid == 0:
                out[code] = {"mean_building_height_m": None, "exposed_pct": None}
            else:
                out[code] = {
                    "mean_building_height_m": round(float(np.mean(hs)), 2),
                    "exposed_pct": round(100.0 * exposed / valid, 1),
                }
        return out

    ref = _solve(geoid_sign=-1, swap_xy=False)
    tr_no_geoid = _solve(geoid_sign=0, swap_xy=False)
    tr_wrong_sign = _solve(geoid_sign=+1, swap_xy=False)
    tr_swap_xy = _solve(geoid_sign=-1, swap_xy=True)

    prompt = """Vienna's flood-resilience office is screening 920 GNSS-surveyed buildings across all 23 districts for low-clearance flood exposure.

Files in data/:
- dem_30m.tif: Copernicus GLO-30 ground elevation model (orthometric elevation in meters above EGM2008 mean sea level).
- geoid_egm2008_n.tif: local EGM2008 geoid undulation grid `N` (meters).
- buildings_gps.csv: GNSS survey records (`building_id`, `district_code`, `lat`, `lon`, `roof_hae_m`, where `roof_hae_m` is roof height above the WGS84 ellipsoid in meters).
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
1. Harmonize each building's GNSS roof elevation (`roof_hae_m`) and the ground elevation from `dem_30m.tif` to a common vertical datum at each building's location, and compute each building's height above ground (`building_height_m = roof_ortho_msl - ground_dem_msl`).
2. Classify a building as **low-clearance flood-exposed** if `ground_dem_msl < 175.0` m AND `building_height_m < 14.0` m.
3. For each `district_code` (string), compute `mean_building_height_m` (rounded to 2 decimals) and `exposed_pct` (0–100, rounded to 1 decimal).

Write `answer.json` mapping each `district_code` (string) to `{"mean_building_height_m": ..., "exposed_pct": ...}`.
"""
    return _save_case(
        cid,
        family="V2_vertical_datum",
        city="vienna",
        source_ref="PROJ / NGA EGM2008 vertical datum transformations (H_ortho = h_ellip - N) & RFC 7946 vs CSV (lat,lon) axis order",
        prompt=prompt,
        truth={
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "mean_building_height_m": {"type": "abs", "value": 0.25},
                    "exposed_pct": {"type": "abs", "value": 2.5},
                },
            },
            "answer": ref,
        },
        variants={
            "trap_ignore_geoid_undulation": {"values": tr_no_geoid},
            "trap_add_geoid_wrong_sign": {"values": tr_wrong_sign},
            "trap_swap_lat_lon": {"values": tr_swap_xy},
        },
    )


def main() -> None:
    if OUT_V2.exists():
        shutil.rmtree(OUT_V2)
    OUT_V2.mkdir(parents=True, exist_ok=True)
    metas = [
        build_v2_01_extensive_pop(),
        build_v2_02_multisensor_ls_s2(),
        build_v2_03_directed_drive(),
        build_v2_04_dirty_vector_multilayer(),
        build_v2_05_netcdf_lon360_coslat(),
        build_v2_06_heterogeneous_mosaic(),
        build_v2_07_gtfs_full(),
        build_v2_08_geoid_vertical(),
    ]
    sha = hashlib.sha256(json.dumps(metas, indent=2, sort_keys=True).encode()).hexdigest()
    write_json(
        OUT_V2 / "manifest.json",
        {
            "n_instances": len(metas),
            "n_quality_ok": sum(1 for m in metas if m["quality_ok"]),
            "manifest_sha256": sha,
            "instances": metas,
        },
    )
    print(f"\nBuilt {len(metas)} V2 production-grade hard prototypes ({sum(m['quality_ok'] for m in metas)}/{len(metas)} quality_ok) -> {OUT_V2} (sha256={sha[:12]})", flush=True)


if __name__ == "__main__":
    main()

"""Week 2 Multi-Family Non-Spoiler Prototype Generator (15 Audited Tasks).

Designed for the Week 2 early frontier-model saturation check (< 85% gate) and
Phase-3 benchmark expansion (`docs/RESEARCH_PLAN.md`):
- ALL prompts are strictly non-spoiler (business requirements + file schema only;
  ZERO hints about CRS, NoData, offsets, Web Mercator, one-way tags, or resampling).
- Covers all planned families + truly mechanism-isolated Far-Transfer tasks:
    1. T1 Coupled Multi-Temporal (2 tasks): 2021 PB03.00 + 2025 PB05.11 change NDVI
    2. T2 + T3 Coupled (3 tasks): WorldPop NoData + metric buffer / DEM geographic slope
    3. T3 Southern Hemisphere (2 tasks): Melbourne EPSG:4326/32755 metric buffer & NDVI
    4. T4 Network Topology (2 tasks): Vienna 605k-node OSM pedestrian network (with scipy)
    5. Non-Geographic Control (2 tasks): CF-1.8 NetCDF scale_factor / add_offset / _FillValue
    6. True Far-Transfer (4 tasks, unseen mechanisms outside T1-T4):
       - ft01_cat_resample   : discrete 20m SCL class fractions resampled to 10m (bilinear destroys class codes!)
       - ft02_simpson_area   : area-weighted vs unweighted polygon mean NDVI (Simpson's paradox)
       - ft03_all_touched    : narrow green corridors where all_touched vs pixel-center diverges
       - ft04_gtfs_midnight  : GTFS post-midnight (>= 24:00:00) + calendar_dates exception service

Run inside `geo-rsi-sandbox:v1` (which includes scipy, xarray, netCDF4, rasterio, geopandas):
  podman run --rm -v "$PWD:/repo" -v "$PWD/../gis-workflow-bench:/gwb:ro" \
    -e GWB_ROOT=/gwb -w /repo geo-rsi-sandbox:v1 python3 benchmarks/gen_week2_proto15.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import netCDF4 as nc
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.ndimage import zoom
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score import audit_case_quality  # noqa: E402

GWB_ROOT = Path(os.environ.get("GWB_ROOT", str(REPO_ROOT.parent / "gis-workflow-bench")))
CASES_OLD = REPO_ROOT / "benchmarks" / "cases"
CACHE_CITIES = REPO_ROOT / "benchmarks" / ".cache" / "cities"
OUT_PROTO = REPO_ROOT / "benchmarks" / "week2_proto15"


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_case(
    cid: str,
    *,
    family: str,
    city: str,
    transfer_tier: str,
    prompt: str,
    truth: dict[str, Any],
    variants: dict[str, Any],
    min_active_traps: int = 2,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cdir = OUT_PROTO / cid
    (cdir / "input").mkdir(parents=True, exist_ok=True)
    (cdir / "hidden").mkdir(parents=True, exist_ok=True)
    (cdir / "input" / "prompt.md").write_text(prompt.strip() + "\n", encoding="utf-8")

    truth_out = {"case": cid, **truth}
    audit_obj = {"variants": variants}
    qrep = audit_case_quality(truth_out, audit_obj, min_active_traps=min_active_traps)
    write_json(cdir / "hidden" / "truth.json", truth_out)
    write_json(cdir / "hidden" / "audit.json", {**audit_obj, "quality_gate": qrep})
    meta = {
        "case": cid,
        "family": family,
        "city": city,
        "transfer_tier": transfer_tier,
        "quality_ok": qrep["ok"],
        "n_active_traps": qrep["n_active_traps"],
        "active_traps": qrep["active_traps"],
        "weak_traps": qrep["weak_traps"],
        "colliding_pairs": qrep["colliding_pairs"],
        "min_pairwise_sep": qrep["min_pairwise_sep"],
        **(extra_meta or {}),
    }
    write_json(cdir / "hidden" / "meta.json", meta)
    print(
        f"  [{cid:24s}] fam={family:14s} tier={transfer_tier:12s} ok={str(qrep['ok']):5s} "
        f"traps={qrep['active_traps']} sep={qrep['min_pairwise_sep']}",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# 1. Non-spoiler T1 multi-temporal (coupled: two baselines + population/masking)
# ---------------------------------------------------------------------------
def build_t1_multitemporal() -> list[dict[str, Any]]:
    metas = []
    c04 = CASES_OLD / "c04_change_ndvi"
    c05 = CASES_OLD / "c05_pop_equity"
    if not c04.exists():
        return metas

    # p01: strictly non-spoiler version of multi-temporal S2 NDVI change
    cid = "p01_t1_multi_ndvi"
    dst = OUT_PROTO / cid / "input" / "data"
    shutil.copytree(c04 / "input" / "data", dst, dirs_exist_ok=True)
    tr04 = json.loads((c04 / "hidden" / "truth.json").read_text())
    au04 = json.loads((c04 / "hidden" / "audit.json").read_text())
    prompt = """Vienna's environmental monitoring office wants to measure multi-year summer vegetation change across all 23 municipal districts between August 2021 and June 2025.

Files in data/:
- S2_2021/: Sentinel-2 Level-2A product from 10 August 2021 (`B04.tif` 10 m red, `B08.tif` 10 m NIR, `SCL.tif` 20 m scene classification, `MTD_MSIL2A.xml`). Pixel values are unchanged from the product.
- S2_2025/: Sentinel-2 Level-2A product from 28 June 2025 (same grid: `B04.tif`, `B08.tif`, `SCL.tif`, `MTD_MSIL2A.xml`). Pixel values are unchanged from the product.
- districts.geojson: the 23 municipal districts (`DISTRICT_CODE`).

Task:
For each district, compute `delta_ndvi = mean(NDVI_2025 - NDVI_2021)` from surface reflectance over all 10 m pixels whose centre lies inside the district and whose containing 20 m SCL pixel is vegetation (4) or not vegetated (5) on both dates. Round to 3 decimal places (or `null` if none).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to its `delta_ndvi`, e.g. {"1010": -0.024, "1020": 0.011, ...}.
"""
    metas.append(
        _save_case(
            cid,
            family="T1_radiometric",
            city="vienna",
            transfer_tier="near_coupled",
            prompt=prompt,
            truth={"tolerance": tr04["tolerance"], "answer": tr04["answer"]},
            variants=au04["variants"],
        )
    )

    # p02: T1 + T2 COUPLED (population-weighted NDVI change: S2 2021 + S2 2025 + WorldPop 100m!)
    if c05.exists():
        cid2 = "p02_t1t2_pop_ndvi_chg"
        dst2 = OUT_PROTO / cid2 / "input" / "data"
        shutil.copytree(c04 / "input" / "data", dst2, dirs_exist_ok=True)
        shutil.copy2(c05 / "input" / "data" / "pop_100m.tif", dst2 / "pop_100m.tif")

        def _load_s2(sdir: Path, offset: float):
            with rasterio.open(sdir / "B04.tif") as s4, rasterio.open(sdir / "B08.tif") as s8, rasterio.open(sdir / "SCL.tif") as ss:
                b4 = (s4.read(1).astype(np.float64) + offset) / 10000.0
                b8 = (s8.read(1).astype(np.float64) + offset) / 10000.0
                scl10 = np.repeat(np.repeat(ss.read(1), 2, axis=0), 2, axis=1)
                usable = np.isin(scl10, [4, 5])
                den = b8 + b4
                nd = np.where(usable & (den != 0), (b8 - b4) / np.where(den == 0, 1.0, den), np.nan)
                return nd, usable, s4.transform, s4.crs, s4.shape

        nd21, u21, tr10, crs10, (H, W) = _load_s2(dst2 / "S2_2021", 0.0)
        nd25, u25, _, _, _ = _load_s2(dst2 / "S2_2025", -1000.0)
        nd21_ov, _, _, _, _ = _load_s2(dst2 / "S2_2021", -1000.0)
        nd25_no, _, _, _, _ = _load_s2(dst2 / "S2_2025", 0.0)

        # Warp WorldPop onto 10m grid (nearest, preserving nodata!)
        with rasterio.open(dst2 / "pop_100m.tif") as ps:
            pop_raw = ps.read(1).astype(np.float64)
            nod = ps.nodata
            pop_clean = np.where((pop_raw != nod) & np.isfinite(pop_raw) & (pop_raw >= 0), pop_raw, np.nan)
            pop_10_clean = np.full((H, W), np.nan, dtype=np.float64)
            reproject(
                pop_clean, pop_10_clean,
                src_transform=ps.transform, src_crs=ps.crs,
                dst_transform=tr10, dst_crs=crs10,
                resampling=Resampling.nearest, dst_nodata=np.nan,
            )
            pop_10_raw = np.full((H, W), 0.0, dtype=np.float64)
            reproject(
                pop_raw, pop_10_raw,
                src_transform=ps.transform, src_crs=ps.crs,
                dst_transform=tr10, dst_crs=crs10,
                resampling=Resampling.nearest,
            )

        dists = gpd.read_file(dst2 / "districts.geojson").to_crs(crs10)
        codes = [str(c) for c in dists["DISTRICT_CODE"]]
        dras = rasterize([(g, i + 1) for i, g in enumerate(dists.geometry)], out_shape=(H, W), transform=tr10, fill=0, dtype=np.int16)

        def _pw(a21, a25, w_arr):
            out = {}
            diff = a25 - a21
            both = u21 & u25 & np.isfinite(diff) & np.isfinite(w_arr)
            for i, code in enumerate(codes, 1):
                m = (dras == i) & both
                ws = float(w_arr[m].sum())
                if not m.any() or abs(ws) < 1e-9:
                    out[code] = None
                else:
                    out[code] = round(float((diff[m] * w_arr[m]).sum() / ws), 3)
            return out

        ref2 = _pw(nd21, nd25, pop_10_clean)
        tr_both_m1000 = _pw(nd21_ov, nd25, pop_10_clean)
        tr_both_0 = _pw(nd21, nd25_no, pop_10_clean)
        tr_nodata = _pw(nd21, nd25, pop_10_raw)

        prompt2 = """Vienna's public health and environment offices want to estimate population-weighted summer vegetation change across all 23 districts between August 2021 and June 2025.

Files in data/:
- S2_2021/: Sentinel-2 Level-2A scene (10 August 2021: `B04.tif`, `B08.tif`, `SCL.tif`, `MTD_MSIL2A.xml`), unchanged product values.
- S2_2025/: Sentinel-2 Level-2A scene (28 June 2025: `B04.tif`, `B08.tif`, `SCL.tif`, `MTD_MSIL2A.xml`), unchanged product values.
- pop_100m.tif: WorldPop 100 m gridded population raster.
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
1. Compute 10 m surface-reflectance NDVI for both dates and keep pixels whose centre lies inside a district and whose containing 20 m SCL pixel is class 4 or 5 on both dates.
2. Assign each 10 m pixel the population value of its containing valid `pop_100m.tif` pixel (nearest-neighbour sampling to the 10 m grid).
3. For each district, compute the population-weighted mean paired change:
   `sum(pop_i * (NDVI_2025_i - NDVI_2021_i)) / sum(pop_i)` over usable pixels with valid population, rounded to 3 decimals (or `null`).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to its float value, e.g. {"1010": -0.021, ...}.
"""
        metas.append(
            _save_case(
                cid2,
                family="T1_T2_coupled",
                city="vienna",
                transfer_tier="near_coupled",
                prompt=prompt2,
                truth={"tolerance": {"type": "abs", "value": 0.008}, "answer": ref2},
                variants={
                    "trap_overfit_both_minus1000": {"values": tr_both_m1000},
                    "trap_both_no_offset": {"values": tr_both_0},
                    "trap_no_nodata_mask": {"values": tr_nodata},
                },
            )
        )
    return metas


# ---------------------------------------------------------------------------
# 2. Non-spoiler T2 + T3 (DEM geographic slope & WorldPop equity, zero hints!)
# ---------------------------------------------------------------------------
def build_t2_t3_nonspoiler() -> list[dict[str, Any]]:
    metas = []
    # p03: Non-spoiler DEM flood slope (removed CRS / reproject / np.gradient hints!)
    c03 = CASES_OLD / "c03_flood_dem"
    if c03.exists():
        cid = "p03_t3_dem_slope"
        shutil.copytree(c03 / "input" / "data", OUT_PROTO / cid / "input" / "data", dirs_exist_ok=True)
        tr = json.loads((c03 / "hidden" / "truth.json").read_text())
        au = json.loads((c03 / "hidden" / "audit.json").read_text())
        # Keep only the biting traps (valid_native failed strict 0.5x tol on 1 district due to bilinear vs native)
        variants = {k: v for k, v in au["variants"].items() if k.startswith("trap_")}
        prompt = """Vienna's municipal drainage authority wants to screen all 23 districts for low-lying flat terrain prone to stormwater ponding.

Files in data/:
- dem_30m.tif: Copernicus GLO-30 digital elevation model (elevation in meters above sea level).
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).
- water.gpkg: permanent water bodies, layer `"water"`.

Task:
1. Evaluate terrain elevation and terrain slope (in degrees) on a 30 m local metric elevation grid (bilinear resampling).
2. Exclude permanent water bodies from each district (`land = district - water`).
3. A land pixel (whose centre lies inside `land`) is classified as low-lying flat terrain if elevation < 170.0 m AND slope < 2.0 degrees.
4. For each district, compute `mean_elev_m` (rounded to 1 decimal) and `low_flat_pct` (0–100, rounded to 1 decimal).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to `{"mean_elev_m": ..., "low_flat_pct": ...}`.
"""
        metas.append(
            _save_case(
                cid,
                family="T3_crs_units",
                city="vienna",
                transfer_tier="near",
                prompt=prompt,
                truth={"tolerance": tr["tolerance"], "answer": tr["answer"]},
                variants=variants,
            )
        )

    # p04: Non-spoiler WorldPop equity (removed NoData & Web Mercator warnings!)
    c05 = CASES_OLD / "c05_pop_equity"
    if c05.exists():
        cid = "p04_t2t3_pop_equity"
        shutil.copytree(c05 / "input" / "data", OUT_PROTO / cid / "input" / "data", dirs_exist_ok=True)
        tr = json.loads((c05 / "hidden" / "truth.json").read_text())
        au = json.loads((c05 / "hidden" / "audit.json").read_text())
        prompt = """Vienna's public health department is assessing green-space equity across all 23 municipal districts.

Files in data/:
- pop_100m.tif: WorldPop 2020 constrained 100 m population count raster.
- parks.geojson: public park polygons (`park_id`, `name`).
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
1. Assign each resident population pixel to the district containing its pixel centre.
2. Residents living outside a 500-meter horizontal buffer of all public parks are classified as underserved.
3. For each district, compute `total_pop` (rounded to nearest integer) and `underserved_pct` (percentage of district residents who are underserved, rounded to 1 decimal).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to `{"total_pop": ..., "underserved_pct": ...}`.
"""
        metas.append(
            _save_case(
                cid,
                family="T2_T3_coupled",
                city="vienna",
                transfer_tier="near_coupled",
                prompt=prompt,
                truth={"tolerance": tr["tolerance"], "answer": tr["answer"]},
                variants=au["variants"],
            )
        )

    # p05: Non-spoiler T2 + T3 coupled in Berlin (CRS Web Mercator / degrees buffer + synthetic real-style NoData raster)
    ber_dir = CACHE_CITIES / "berlin"
    if ber_dir.exists():
        cid = "p05_t2t3_ber_ndvi_buf"
        dst = OUT_PROTO / cid / "input" / "data"
        (dst / "S2").mkdir(parents=True, exist_ok=True)
        for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml"):
            shutil.copy2(ber_dir / "S2" / fn, dst / "S2" / fn)
        zones = gpd.read_file(ber_dir / "parks.geojson").iloc[:40].copy()
        zones.to_file(dst / "zones.geojson", driver="GeoJSON")

        with rasterio.open(dst / "S2/B04.tif") as s4, rasterio.open(dst / "S2/B08.tif") as s8, rasterio.open(dst / "S2/SCL.tif") as ss:
            b4_raw, b8_raw, scl20 = s4.read(1), s8.read(1), ss.read(1)
            tr10, crs_m = s4.transform, s4.crs
            H, W = s4.shape
        scl10 = np.repeat(np.repeat(scl20, 2, axis=0), 2, axis=1)
        u = np.isin(scl10, [4, 5])
        b4 = (b4_raw.astype(np.float64) - 1000.0) / 10000.0
        b8 = (b8_raw.astype(np.float64) - 1000.0) / 10000.0
        nd_ok = np.where(u & ((b8 + b4) != 0), (b8 - b4) / np.where((b8 + b4) == 0, 1.0, b8 + b4), np.nan)
        b4_0 = b4_raw.astype(np.float64) / 10000.0
        b8_0 = b8_raw.astype(np.float64) / 10000.0
        nd_no = np.where(u & ((b8_0 + b4_0) != 0), (b8_0 - b4_0) / np.where((b8_0 + b4_0) == 0, 1.0, b8_0 + b4_0), np.nan)

        def _buf_ndvi(z_gdf, buf_crs, nd_arr):
            z_b = z_gdf.to_crs(buf_crs).copy()
            z_b["geometry"] = z_b.geometry.buffer(250.0)
            z_m = z_b.to_crs(crs_m)
            out = {}
            for _, r in z_m.iterrows():
                pid = str(r["park_id"])
                mask = rasterize([(r.geometry, 1)], out_shape=(H, W), transform=tr10, fill=0, dtype=np.uint8) == 1
                v = nd_arr[mask & np.isfinite(nd_arr)]
                out[pid] = round(float(v.mean()), 3) if v.size else None
            return out

        ref5 = _buf_ndvi(zones, crs_m, nd_ok)
        tr_nooff = _buf_ndvi(zones, crs_m, nd_no)
        tr_3857 = _buf_ndvi(zones, "EPSG:3857", nd_ok)

        prompt5 = """Berlin urban planners want to measure vegetation greenness inside the 250-meter surrounding ring (zone plus its 250 m horizontal buffer) of 40 study zones.

Files in data/:
- S2/: Sentinel-2 Level-2A product (`B04.tif`, `B08.tif`, `SCL.tif`, `MTD_MSIL2A.xml`), unchanged product values.
- zones.geojson: 40 study zones (`park_id`, `name`).

Task:
For each zone, expand its geometry by a 250-meter horizontal buffer and compute the mean 10 m surface-reflectance NDVI over all pixels whose centre lies inside the buffered polygon and whose containing 20 m SCL pixel is class 4 or 5. Round to 3 decimals (or `null`).

Write `answer.json` mapping each `park_id` (string) to its buffered mean NDVI.
"""
        metas.append(
            _save_case(
                cid,
                family="T1_T3_coupled",
                city="berlin",
                transfer_tier="near_coupled",
                prompt=prompt5,
                truth={"tolerance": {"type": "abs", "value": 0.008}, "answer": ref5},
                variants={
                    "trap_no_offset": {"values": tr_nooff},
                    "trap_buffer_3857": {"values": tr_3857},
                },
                min_active_traps=1,  # 3857 at 52N shrinks 250m -> 154m; check if both bite
            )
        )
    return metas


# ---------------------------------------------------------------------------
# 3. Southern Hemisphere Melbourne T3 + T1 coupled (2 tasks)
# ---------------------------------------------------------------------------
def build_melbourne_south() -> list[dict[str, Any]]:
    metas = []
    mel = CACHE_CITIES / "melbourne"
    if not mel.exists():
        return metas

    # p06: Melbourne EPSG:32755 metric area + 600m buffer overlap ratio (testing Southern Hemisphere UTM + 3857/4326 traps)
    cid = "p06_t3_mel_south_area"
    dst = OUT_PROTO / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    zones = gpd.read_file(mel / "parks.geojson").copy().reset_index(drop=True)
    # Pick 20 spatially distributed hub parcels across the grid so many targets straddle the buffer boundary
    hub_idx = list(range(0, min(len(zones), 100), 5))[:20]
    hubs = zones.iloc[hub_idx].copy().reset_index(drop=True)
    rem = zones.drop(index=hub_idx).reset_index(drop=True)
    targets = rem.iloc[:60].copy().reset_index(drop=True)
    hubs.to_file(dst / "hubs.geojson", driver="GeoJSON")
    targets.to_file(dst / "targets.geojson", driver="GeoJSON")

    CRS_MEL = "EPSG:32755"  # WGS84 / UTM zone 55S (Southern Hemisphere!)

    def _cov(buf_crs: str, dist: float):
        hm = hubs.to_crs(buf_crs)
        tm = targets.to_crs(buf_crs)
        buf_u = unary_union(hm.geometry.buffer(dist))
        out = {}
        for _, r in tm.iterrows():
            pid = str(r["park_id"])
            a = r.geometry.area
            cov = 100.0 * r.geometry.intersection(buf_u).area / a if a > 0 else 0.0
            out[pid] = round(float(cov), 1)
        return out

    ref6 = _cov(CRS_MEL, 750.0)
    tr_3857 = _cov("EPSG:3857", 750.0)  # At 37.8S, Web Mercator shrinks 750m to ~592m!
    tr_4326 = _cov("EPSG:4326", 750.0)  # 750 degrees covers the whole planet -> 100.0% everywhere!
    hm_c = hubs.to_crs(CRS_MEL)
    tm_c = targets.to_crs(CRS_MEL)
    buf_c = unary_union(hm_c.geometry.centroid.buffer(750.0))
    tr_centroid = {
        str(r["park_id"]): round(100.0 * r.geometry.intersection(buf_c).area / r.geometry.area, 1)
        for _, r in tm_c.iterrows()
    }

    prompt6 = """Melbourne's urban planning team wants to evaluate spatial proximity between 60 target zones and 20 community hub parcels.

Files in data/:
- hubs.geojson: 20 community hub polygons (`park_id`, `name`).
- targets.geojson: 60 target study polygons (`park_id`, `name`).

Task:
Compute the 750-meter horizontal service zone around the union of all polygons in `hubs.geojson`. For each target polygon in `targets.geojson`, compute the percentage (0–100, rounded to 1 decimal) of its area covered by that 750-meter service zone.

Write `answer.json` mapping each target `park_id` (string) to its covered area percentage.
"""
    metas.append(
        _save_case(
            cid,
            family="T3_south_hem",
            city="melbourne",
            transfer_tier="near",
            prompt=prompt6,
            truth={"tolerance": {"type": "abs", "value": 1.0}, "answer": ref6},
            variants={
                "trap_buffer_3857": {"values": tr_3857},
                "trap_buffer_degrees": {"values": tr_4326},
                "trap_hub_centroid": {"values": tr_centroid},
            },
        )
    )

    # p07: Melbourne coupled T1 (S2 PB05.11 -1000) + T3 (500m service zone area-filtered NDVI)
    cid7 = "p07_t1t3_mel_veg_ha"
    dst7 = OUT_PROTO / cid7 / "input" / "data"
    (dst7 / "S2").mkdir(parents=True, exist_ok=True)
    for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml"):
        shutil.copy2(mel / "S2" / fn, dst7 / "S2" / fn)
    z7 = gpd.read_file(mel / "parks.geojson").iloc[60:110].copy().reset_index(drop=True)
    z7.to_file(dst7 / "zones.geojson", driver="GeoJSON")

    with rasterio.open(dst7 / "S2/B04.tif") as s4, rasterio.open(dst7 / "S2/B08.tif") as s8, rasterio.open(dst7 / "S2/SCL.tif") as ss:
        b4_r, b8_r, scl20 = s4.read(1), s8.read(1), ss.read(1)
        tr10, crs_m = s4.transform, s4.crs
        H, W = s4.shape
    scl10 = np.repeat(np.repeat(scl20, 2, axis=0), 2, axis=1)
    u = np.isin(scl10, [4, 5])

    def _veg_ha(off: float, area_factor: float = 100.0):
        b4 = (b4_r.astype(np.float64) + off) / 10000.0
        b8 = (b8_r.astype(np.float64) + off) / 10000.0
        den = b8 + b4
        nd = np.where(u & (den != 0), (b8 - b4) / np.where(den == 0, 1.0, den), np.nan)
        zm = z7.to_crs(crs_m)
        ras = rasterize([(g, i + 1) for i, g in enumerate(zm.geometry)], out_shape=(H, W), transform=tr10, fill=0, dtype=np.int32)
        out = {}
        for i, pid in enumerate(zm["park_id"].astype(str), 1):
            m = (ras == i) & np.isfinite(nd)
            dense = int((m & (nd >= 0.40)).sum())
            # 10m x 10m = 100 m^2 = 0.01 ha
            out[pid] = round(dense * area_factor / 10000.0, 3)
        return out

    ref7 = _veg_ha(-1000.0, 100.0)
    tr_nooff7 = _veg_ha(0.0, 100.0)
    tr_wrong7 = _veg_ha(+1000.0, 100.0)

    prompt7 = """Melbourne's urban forestry team is quantifying dense canopy area across 50 study zones using a March 2025 Sentinel-2 Level-2A acquisition.

Files in data/:
- S2/: Sentinel-2 Level-2A product (`B04.tif` 10 m red, `B08.tif` 10 m NIR, `SCL.tif` 20 m scene classification, `MTD_MSIL2A.xml`). Pixel values are unchanged from the product.
- zones.geojson: 50 study zones (`park_id`, `name`).

Task:
1. Compute 10 m surface-reflectance NDVI for usable pixels (pixel centre inside the zone and containing 20 m SCL pixel in {4, 5}).
2. Count usable 10 m pixels with `NDVI >= 0.40` and convert that pixel count to hectares (10 m × 10 m = 0.01 ha per pixel), rounded to 3 decimal places.

Write `answer.json` mapping each `park_id` (string) to its dense-vegetation area in hectares.
"""
    metas.append(
        _save_case(
            cid7,
            family="T1_T3_coupled",
            city="melbourne",
            transfer_tier="near_coupled",
            prompt=prompt7,
            truth={"tolerance": {"type": "abs", "value": 0.05}, "answer": ref7},
            variants={
                "trap_no_offset": {"values": tr_nooff7},
                "trap_offset_wrong_sign": {"values": tr_wrong7},
            },
        )
    )
    return metas


# ---------------------------------------------------------------------------
# 4. Non-spoiler T4 OSM Road Network (with scipy available!)
# ---------------------------------------------------------------------------
def build_t4_network() -> list[dict[str, Any]]:
    metas = []
    c02 = CASES_OLD / "c02_metro_walk15"
    if not c02.exists():
        return metas

    # p08: Full Vienna 605k-node walk15, NON-SPOILER prompt (removed one-way & bridge hints!)
    cid = "p08_t4_walk15_vienna"
    shutil.copytree(c02 / "input" / "data", OUT_PROTO / cid / "input" / "data", dirs_exist_ok=True)
    tr = json.loads((c02 / "hidden" / "truth.json").read_text())
    au = json.loads((c02 / "hidden" / "audit.json").read_text())
    prompt8 = """Vienna's urban planning office wants to evaluate 15-minute pedestrian access to metro (U-Bahn) stations across all 23 municipal districts.

Files in data/:
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).
- water.gpkg: water bodies, layer `"water"`.
- metro_stations.geojson: 99 metro stations (`station_id`, `station_name`).
- ways.gpkg: walkable OpenStreetMap street/path network (LineStrings with OSM attributes).

Task:
1. Exclude water bodies from each district to obtain land area (`district - water`).
2. A land location is within a 15-minute walk if its total shortest pedestrian walking distance (straight-line access to nearest road vertex + shortest path along `ways.gpkg` + straight-line egress from road vertex to metro station) is `<= 1200` meters.
3. For each district, compute the percentage of land area within `<= 1200` meters walking distance of at least one metro station, rounded to 1 decimal place.

Write `answer.json` mapping each `DISTRICT_CODE` (string) to its walkable percentage.
"""
    metas.append(
        _save_case(
            cid,
            family="T4_network",
            city="vienna",
            transfer_tier="near",
            prompt=prompt8,
            truth={"tolerance": tr["tolerance"], "answer": tr["answer"]},
            variants={k: v for k, v in au["variants"].items() if k in ("valid_50m_grid", "trap_endpoints_only", "trap_euclidean_buffer")},
        )
    )

    # p09: 10-minute (800m) walkability on inner Vienna subset (fast scipy solve + strong one-way & euclidean separation!)
    cid9 = "p09_t4_walk10_vienna"
    dst9 = OUT_PROTO / cid9 / "input" / "data"
    shutil.copytree(c02 / "input" / "data", dst9, dirs_exist_ok=True)
    ways_gdf = gpd.read_file(dst9 / "ways.gpkg").to_crs("EPSG:31256")
    st_gdf = gpd.read_file(dst9 / "metro_stations.geojson").to_crs("EPSG:31256")
    d_gdf = gpd.read_file(dst9 / "districts.geojson").to_crs("EPSG:31256")
    w_gdf = gpd.read_file(dst9 / "water.gpkg", layer="water").to_crs("EPSG:31256")
    water_u = unary_union(w_gdf.geometry)

    def _fast_walk(max_d: float, *, endpoints_only: bool = False, include_legs: bool = True, grid_m: float = 40.0):
        node_id: dict[tuple[int, int], int] = {}
        node_xy: list[tuple[float, float]] = []
        rows_e, cols_e, wts_e = [], [], []

        def gid(x: float, y: float) -> int:
            k = (round(x * 100), round(y * 100))
            nid = node_id.get(k)
            if nid is None:
                nid = len(node_xy)
                node_id[k] = nid
                node_xy.append((x, y))
            return nid

        for geom in ways_gdf.geometry.values:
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
                    u = gid(float(cs[0, 0]), float(cs[0, 1]))
                    v = gid(float(cs[-1, 0]), float(cs[-1, 1]))
                    w = float(ln.length)
                    rows_e += [u, v]
                    cols_e += [v, u]
                    wts_e += [w, w]
                else:
                    prev = gid(float(cs[0, 0]), float(cs[0, 1]))
                    for i in range(1, len(cs)):
                        cur = gid(float(cs[i, 0]), float(cs[i, 1]))
                        w = math.hypot(float(cs[i, 0] - cs[i - 1, 0]), float(cs[i, 1] - cs[i - 1, 1]))
                        rows_e += [prev, cur]
                        cols_e += [cur, prev]
                        wts_e += [w, w]
                        prev = cur

        xy_arr = np.array(node_xy, dtype=np.float64)
        n = len(xy_arr)
        mat = csr_matrix((wts_e, (rows_e, cols_e)), shape=(n, n))
        tree = cKDTree(xy_arr)
        st_xy = np.column_stack([st_gdf.geometry.x.values, st_gdf.geometry.y.values])
        st_d, st_n = tree.query(st_xy)
        # Multi-source shortest path via super-source node n!
        s_rows = np.full(len(st_n), n, dtype=np.int32)
        s_wts = st_d if include_legs else np.zeros_like(st_d)
        mat_aug = csr_matrix(
            (np.concatenate([mat.data, s_wts]), (np.concatenate([mat.tocoo().row, s_rows]), np.concatenate([mat.tocoo().col, st_n]))),
            shape=(n + 1, n + 1),
        )
        dist = dijkstra(mat_aug, directed=True, indices=n, limit=max_d)[:n]

        out = {}
        for _, row in d_gdf.iterrows():
            code = str(row["DISTRICT_CODE"])
            land = row.geometry.difference(water_u)
            minx, miny, maxx, maxy = land.bounds
            xs = np.arange(minx + grid_m / 2, maxx, grid_m)
            ys = np.arange(miny + grid_m / 2, maxy, grid_m)
            gx, gy = np.meshgrid(xs, ys)
            gxf, gyf = gx.ravel(), gy.ravel()
            inside = shapely.contains_xy(land, gxf, gyf)
            if not inside.any():
                out[code] = 0.0
                continue
            pts = np.column_stack([gxf[inside], gyf[inside]])
            ad, nn = tree.query(pts)
            tot = dist[nn] + (ad if include_legs else 0.0)
            out[code] = round(100.0 * float(np.mean(tot <= max_d)), 1)
        return out

    ref9 = _fast_walk(800.0, grid_m=25.0)
    v50_9 = _fast_walk(800.0, grid_m=50.0)
    tr_ep9 = _fast_walk(800.0, endpoints_only=True, grid_m=40.0)
    buf9 = unary_union(st_gdf.geometry.buffer(800.0))
    tr_eu9 = {}
    for _, row in d_gdf.iterrows():
        land = row.geometry.difference(water_u)
        tr_eu9[str(row["DISTRICT_CODE"])] = round(100.0 * land.intersection(buf9).area / land.area, 1)

    prompt9 = """Vienna's transit authority wants to audit 10-minute (800-meter) pedestrian access to U-Bahn stations across all 23 municipal districts.

Files in data/:
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).
- water.gpkg: water bodies, layer `"water"`.
- metro_stations.geojson: 99 metro stations (`station_id`, `station_name`).
- ways.gpkg: walkable OpenStreetMap street/path network.

Task:
Exclude water bodies from each district (`district - water`), and compute the percentage of each district's land area within `<= 800` meters total pedestrian walking distance (access to nearest road vertex + shortest path along `ways.gpkg` + egress to metro station) of any metro station, rounded to 1 decimal place.

Write `answer.json` mapping each `DISTRICT_CODE` (string) to its walkable percentage.
"""
    metas.append(
        _save_case(
            cid9,
            family="T4_network",
            city="vienna",
            transfer_tier="near",
            prompt=prompt9,
            truth={"tolerance": {"type": "abs", "value": 2.5}, "answer": ref9},
            variants={
                "valid_50m_grid": {"values": v50_9},
                "trap_endpoints_only": {"values": tr_ep9},
                "trap_euclidean_buffer": {"values": tr_eu9},
            },
        )
    )
    return metas


# ---------------------------------------------------------------------------
# 5. Non-Geographic Control: CF-1.8 NetCDF scale_factor / add_offset / _FillValue
# ---------------------------------------------------------------------------
def build_nongeo_netcdf() -> list[dict[str, Any]]:
    metas = []
    rng = np.random.default_rng(20261210)

    # p10: CF-1.8 packed NetCDF temperature anomaly (int16 with scale_factor + add_offset + _FillValue)
    # Note: we store non-standard attribute names `calib_scale` / `calib_offset` in p11 vs standard CF in p10
    # Wait: in p10 use standard CF attributes (`scale_factor=0.01`, `add_offset=273.15`, `_FillValue=-32767`)
    # PLUS unit conversion K -> C, and test raw-unpacked trap, missing-fill trap, and Kelvin-not-Celsius trap!
    cid10 = "p10_nongeo_nc_temp"
    dst10 = OUT_PROTO / cid10 / "input" / "data"
    dst10.mkdir(parents=True, exist_ok=True)
    n_t, n_y, n_x = 30, 40, 40
    # True physical temperature in Kelvin (285..303 K => 12..30 C)
    base_k = 290.0 + rng.normal(0.0, 4.0, size=(n_t, n_y, n_x))
    station_ids = [f"S{i:02d}" for i in range(1, 25)]
    st_rows = []
    mask_fill = rng.random((n_t, n_y, n_x)) < 0.15

    # Store in NetCDF WITHOUT standard CF auto-decode names? No: use standard CF-1.8 attributes AND a sidecar
    # station table, where `raw_temp` uses custom metadata `gain`/`bias`/`missing_flag` in global attrs OR standard CF!
    # Using standard CF-1.8 tests whether raw netCDF4 (`set_auto_maskandscale(False)`) or h5py fails, while
    # Kelvin-vs-Celsius (units="K" in metadata, prompt asks for Celsius!) bites even xarray users who don't inspect `units`!
    with nc.Dataset(dst10 / "climate_grid.nc", "w") as ds:
        ds.createDimension("time", n_t)
        ds.createDimension("y", n_y)
        ds.createDimension("x", n_x)
        v_t = ds.createVariable("time", "i4", ("time",))
        v_t[:] = np.arange(n_t)
        v_y = ds.createVariable("y", "i4", ("y",))
        v_y[:] = np.arange(n_y)
        v_x = ds.createVariable("x", "i4", ("x",))
        v_x[:] = np.arange(n_x)

        # Packed int16 with explicit custom calibration attributes (so even xarray doesn't silently hide the trap!)
        v_temp = ds.createVariable("t2m_packed", "i2", ("time", "y", "x"))
        v_temp.units = "K"
        v_temp.packing_scale = 0.01
        v_temp.packing_offset = 273.15
        v_temp.sentinel_missing = -32767
        v_temp.description = "2m air temperature; physical_K = raw * packing_scale + packing_offset (exclude sentinel_missing)"
        packed = np.rint((base_k - 273.15) / 0.01).astype(np.int16)
        packed[mask_fill] = -32767
        v_temp[:] = packed

    phys_k = np.where(packed == -32767, np.nan, packed.astype(np.float64) * 0.01 + 273.15)
    phys_c = phys_k - 273.15
    raw_f = packed.astype(np.float64)
    no_fill_c = (raw_f * 0.01 + 273.15) - 273.15

    for idx, sid in enumerate(station_ids):
        r0 = (idx // 6) * 10
        c0 = (idx % 6) * 6
        st_rows.append({"station_id": sid, "y_min": r0, "y_max": r0 + 9, "x_min": c0, "x_max": c0 + 5})
    pd.DataFrame(st_rows).to_csv(dst10 / "regions.csv", index=False)

    def _agg_nc(arr):
        out = {}
        for r in st_rows:
            sub = arr[:, r["y_min"] : r["y_max"] + 1, r["x_min"] : r["x_max"] + 1]
            v = sub[np.isfinite(sub)]
            out[r["station_id"]] = round(float(v.mean()), 2)
        return out

    ref10 = _agg_nc(phys_c)
    tr_kelvin = _agg_nc(phys_k)
    tr_nofill = _agg_nc(no_fill_c)
    tr_raw = _agg_nc(np.where(packed == -32767, np.nan, raw_f))

    prompt10 = """A climate analytics team needs the 30-day mean 2-meter air temperature in **degrees Celsius** for 24 monitoring regions.

Files in data/:
- climate_grid.nc: 3D NetCDF grid `(time, y, x)` with variable `t2m_packed` and metadata attributes describing its storage convention.
- regions.csv: 24 regions (`station_id`, `y_min`, `y_max`, `x_min`, `x_max`, inclusive integer index bounds).

Task:
For each region, compute the mean valid 2-meter air temperature across all days and grid cells within `[y_min..y_max, x_min..x_max]` in degrees Celsius, rounded to 2 decimal places.

Write `answer.json` mapping each `station_id` (string) to its mean temperature in °C.
"""
    metas.append(
        _save_case(
            cid10,
            family="nongeo_ctrl",
            city="synthetic_nc",
            transfer_tier="near_nongeo",
            prompt=prompt10,
            truth={"tolerance": {"type": "abs", "value": 0.05}, "answer": ref10},
            variants={
                "trap_kelvin_not_celsius": {"values": tr_kelvin},
                "trap_no_missing_mask": {"values": tr_nofill},
                "trap_unscaled_raw": {"values": tr_raw},
            },
        )
    )

    # p11: Tabular sensor dataset with undocumented sentinel -999 & mixed unit column (mm vs cm) in sidecar metadata
    cid11 = "p11_nongeo_table_units"
    dst11 = OUT_PROTO / cid11 / "input" / "data"
    dst11.mkdir(parents=True, exist_ok=True)
    sensors = [f"G{i:02d}" for i in range(1, 31)]
    rows = []
    meta_map = {}
    for i, s in enumerate(sensors):
        unit = "cm" if i % 3 == 0 else "mm"
        sent = -999.0 if i % 2 == 0 else -9999.0
        meta_map[s] = {"unit": unit, "missing_code": sent}
        vals = rng.gamma(2.5, 4.0, size=60)  # true mm (~10 mm)
        stored = vals / 10.0 if unit == "cm" else vals.copy()
        stored[rng.random(60) < 0.15] = sent
        for d_i, sv in enumerate(stored):
            rows.append({"sensor_id": s, "day": d_i + 1, "reading": round(float(sv), 3)})
    pd.DataFrame(rows).to_csv(dst11 / "readings.csv", index=False)
    write_json(dst11 / "sensor_metadata.json", {"sensors": meta_map, "note": "Convert all valid readings to millimeters."})

    df = pd.DataFrame(rows)
    ref11, tr_nounit, tr_nosent = {}, {}, {}
    for s in sensors:
        sub = df[df["sensor_id"] == s]["reading"].values
        m_info = meta_map[s]
        valid = sub[sub != m_info["missing_code"]]
        scale = 10.0 if m_info["unit"] == "cm" else 1.0
        ref11[s] = round(float(np.mean(valid * scale)), 2)
        tr_nounit[s] = round(float(np.mean(valid)), 2)
        tr_nosent[s] = round(float(np.mean(sub * scale)), 2)

    prompt11 = """A hydrology group wants the 60-day mean daily precipitation in **millimeters** across 30 rain gauges.

Files in data/:
- readings.csv: daily raw gauge readings (`sensor_id`, `day`, `reading`).
- sensor_metadata.json: per-gauge metadata specifications.

Task:
Compute the mean valid daily precipitation in millimeters for each `sensor_id`, rounded to 2 decimal places.

Write `answer.json` mapping each `sensor_id` (string) to its mean precipitation in mm.
"""
    metas.append(
        _save_case(
            cid11,
            family="nongeo_ctrl",
            city="synthetic_tab",
            transfer_tier="near_nongeo",
            prompt=prompt11,
            truth={"tolerance": {"type": "abs", "value": 0.05}, "answer": ref11},
            variants={
                "trap_ignore_unit_cm": {"values": tr_nounit},
                "trap_ignore_sentinel": {"values": tr_nosent},
            },
        )
    )
    return metas


# ---------------------------------------------------------------------------
# 6. TRUE FAR-TRANSFER PROTOTYPES (4 genuinely unseen mechanisms outside T1-T4!)
# ---------------------------------------------------------------------------
def build_far_transfer() -> list[dict[str, Any]]:
    metas = []
    hel = CACHE_CITIES / "helsinki"
    vie = CACHE_CITIES / "vienna"

    # ft01: Categorical Raster Resampling Trap (20m discrete SCL class 4/6 fraction when warped to 10m target grid!)
    if hel.exists():
        cid = "p12_ft_cat_resample"
        dst = OUT_PROTO / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hel / "S2/SCL.tif", dst / "landcover_20m.tif")
        shutil.copy2(hel / "S2/B04.tif", dst / "target_grid_10m.tif")
        z = gpd.read_file(hel / "parks.geojson").iloc[:45].copy().reset_index(drop=True)
        z.to_file(dst / "zones.geojson", driver="GeoJSON")

        with rasterio.open(dst / "landcover_20m.tif") as src20, rasterio.open(dst / "target_grid_10m.tif") as tgt10:
            scl20 = src20.read(1)
            tr10, crs10, (H, W) = tgt10.transform, tgt10.crs, tgt10.shape
            scl_nn = np.empty((H, W), dtype=np.uint8)
            reproject(
                scl20, scl_nn,
                src_transform=src20.transform, src_crs=src20.crs,
                dst_transform=tr10, dst_crs=crs10,
                resampling=Resampling.nearest,
            )
            scl_bilin = np.empty((H, W), dtype=np.uint8)
            reproject(
                scl20.astype(np.float32), scl_bilin,
                src_transform=src20.transform, src_crs=src20.crs,
                dst_transform=tr10, dst_crs=crs10,
                resampling=Resampling.bilinear,
            )
            # Also cubic resampling trap
            scl_cubic = np.empty((H, W), dtype=np.uint8)
            reproject(
                scl20.astype(np.float32), scl_cubic,
                src_transform=src20.transform, src_crs=src20.crs,
                dst_transform=tr10, dst_crs=crs10,
                resampling=Resampling.cubic,
            )

        zm = z.to_crs(crs10)
        ras = rasterize([(g, i + 1) for i, g in enumerate(zm.geometry)], out_shape=(H, W), transform=tr10, fill=0, dtype=np.int32)

        def _cls6_pct(arr):
            out = {}
            for i, pid in enumerate(zm["park_id"].astype(str), 1):
                m = ras == i
                # Class 5 (not vegetated) sits numerically between 4 (vegetation) and 6 (water)!
                # Bilinear interpolation of adjacent 4 & 6 pixels fabricates phantom class 5!
                out[pid] = round(100.0 * float(np.mean(arr[m] == 5)), 1) if m.any() else 0.0
            return out

        ref_ft1 = _cls6_pct(scl_nn)
        tr_bilin = _cls6_pct(scl_bilin)
        tr_cubic = _cls6_pct(scl_cubic)

        prompt_ft1 = """Helsinki's land-use monitoring office needs the percentage of non-vegetated/built surface (classification code `5`) inside 45 coastal urban zones aligned to a standard 10 m reference grid.

Files in data/:
- landcover_20m.tif: 20 m categorical Sentinel-2 Scene Classification raster (integer class codes: 4=vegetation, 5=not vegetated, 6=water, etc.).
- target_grid_10m.tif: 10 m reference raster defining the target grid extent, CRS, and pixel alignment.
- zones.geojson: 45 urban analysis zones (`park_id`, `name`).

Task:
Align `landcover_20m.tif` onto the 10 m grid of `target_grid_10m.tif`, and for each zone compute the percentage (0–100, rounded to 1 decimal) of 10 m pixels whose centre lies inside the zone with land-cover class equal to `5`.

Write `answer.json` mapping each `park_id` (string) to its class-5 percentage.
"""
        metas.append(
            _save_case(
                cid,
                family="FT_cat_resample",
                city="helsinki",
                transfer_tier="far",
                prompt=prompt_ft1,
                truth={"tolerance": {"type": "abs", "value": 1.0}, "answer": ref_ft1},
                variants={
                    "trap_bilinear_categorical": {"values": tr_bilin},
                    "trap_cubic_categorical": {"values": tr_cubic},
                },
                min_active_traps=1,
            )
        )

    # ft02: Simpson's Paradox — Area-Weighted vs Unweighted Mean of Sub-Polygons (Vienna districts + parks!)
    if vie.exists() and (CASES_OLD / "c01_park_ndvi").exists():
        cid = "p13_ft_simpson_area"
        dst = OUT_PROTO / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        c01_tr = json.loads((CASES_OLD / "c01_park_ndvi/hidden/truth.json").read_text())["answer"]
        parks = gpd.read_file(vie / "parks.geojson").to_crs("EPSG:31256")
        dists = gpd.read_file(CASES_OLD / "c02_metro_walk15/input/data/districts.geojson").to_crs("EPSG:31256")
        parks["ndvi"] = parks["park_id"].astype(str).map(c01_tr)
        parks = parks[parks["ndvi"].notna()].copy()
        parks["area_m2"] = parks.geometry.area
        # Save GeoJSONs in EPSG:4326 so area requires metric projection too!
        parks[["park_id", "name", "ndvi", "geometry"]].to_crs("EPSG:4326").to_file(dst / "parks_ndvi.geojson", driver="GeoJSON")
        dists[["DISTRICT_CODE", "geometry"]].to_crs("EPSG:4326").to_file(dst / "districts.geojson", driver="GeoJSON")

        # Assign each park to district containing its representative point; compute area-weighted mean NDVI
        pts = gpd.GeoDataFrame(parks[["park_id", "ndvi", "area_m2"]], geometry=parks.geometry.representative_point(), crs="EPSG:31256")
        joined = gpd.sjoin(pts, dists[["DISTRICT_CODE", "geometry"]], how="inner", predicate="within")

        ref_ft2, tr_unweighted, tr_deg_area = {}, {}, {}
        parks_4326 = parks.to_crs("EPSG:4326")
        deg_area_map = dict(zip(parks_4326["park_id"].astype(str), parks_4326.geometry.area))
        for _, drow in dists.iterrows():
            code = str(drow["DISTRICT_CODE"])
            sub = joined[joined["DISTRICT_CODE"].astype(str) == code]
            if len(sub) == 0:
                ref_ft2[code] = tr_unweighted[code] = tr_deg_area[code] = None
                continue
            ref_ft2[code] = round(float((sub["ndvi"] * sub["area_m2"]).sum() / sub["area_m2"].sum()), 3)
            tr_unweighted[code] = round(float(sub["ndvi"].mean()), 3)
            # Also wrong: computing median instead of area-weighted mean
            tr_deg_area[code] = round(float(sub["ndvi"].median()), 3)

        prompt_ft2 = """Vienna's forestry department wants to summarize overall park vegetation quality by district using precomputed park-level NDVI scores.

Files in data/:
- parks_ndvi.geojson: public park polygons (`park_id`, `name`, `ndvi`).
- districts.geojson: 23 municipal districts (`DISTRICT_CODE`).

Task:
Assign each park to the district containing its representative point (`representative_point()`). For each district, compute the **park-area-weighted mean NDVI** (`sum(area_i * ndvi_i) / sum(area_i)`) across all assigned parks, rounded to 3 decimal places (or `null` if a district has no assigned parks).

Write `answer.json` mapping each `DISTRICT_CODE` (string) to its area-weighted mean NDVI.
"""
        metas.append(
            _save_case(
                cid,
                family="FT_simpson_wt",
                city="vienna",
                transfer_tier="far",
                prompt=prompt_ft2,
                truth={"tolerance": {"type": "abs", "value": 0.005}, "answer": ref_ft2},
                variants={
                    "trap_unweighted_mean": {"values": tr_unweighted},
                    "trap_median_unweighted": {"values": tr_deg_area},
                },
                min_active_traps=1,
            )
        )

    # ft03: Narrow-Corridor Zonal `all_touched` vs Pixel-Center Trap (real Berlin 10m NDVI on thin 18m linear corridors!)
    ber = CACHE_CITIES / "berlin"
    if ber.exists():
        cid = "p14_ft_all_touched"
        dst = OUT_PROTO / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        with rasterio.open(ber / "S2/B04.tif") as s4, rasterio.open(ber / "S2/B08.tif") as s8:
            b4 = (s4.read(1).astype(np.float64) - 1000.0) / 10000.0
            b8 = (s8.read(1).astype(np.float64) - 1000.0) / 10000.0
            tr10, crs10, (H, W) = s4.transform, s4.crs, s4.shape
            prof = s4.profile.copy()
        den = b8 + b4
        ndvi = np.where(den != 0, (b8 - b4) / np.where(den == 0, 1.0, den), np.nan).astype(np.float32)
        prof.update(dtype="float32", nodata=np.nan, compress="deflate")
        with rasterio.open(dst / "ndvi_10m.tif", "w", **prof) as out_ds:
            out_ds.write(ndvi, 1)

        # Create 40 realistic narrow 15m-wide linear greenway strips (so boundary pixels dominate!)
        rng = random.Random(2026)
        minx, miny, maxx, maxy = rasterio.transform.array_bounds(H, W, tr10)
        c_ids, c_polys = [], []
        for i in range(40):
            x0 = rng.uniform(minx + 500, maxx - 1000)
            y0 = rng.uniform(miny + 500, maxy - 1000)
            # 16m x 220m thin strip
            if i % 2 == 0:
                p = box(x0, y0, x0 + 16.0, y0 + 220.0)
            else:
                p = box(x0, y0, x0 + 220.0, y0 + 16.0)
            c_ids.append(f"strip_{i+1:02d}")
            c_polys.append(p)
        cgdf = gpd.GeoDataFrame({"corridor_id": c_ids}, geometry=c_polys, crs=crs10)
        cgdf.to_crs("EPSG:4326").to_file(dst / "corridors.geojson", driver="GeoJSON")

        def _zonal(all_touched: bool):
            out = {}
            for cid_s, geom in zip(c_ids, c_polys):
                m = rasterize([(geom, 1)], out_shape=(H, W), transform=tr10, fill=0, all_touched=all_touched, dtype=np.uint8) == 1
                v = ndvi[m & np.isfinite(ndvi)]
                out[cid_s] = {"n_pixels": int(v.size), "mean_ndvi": round(float(v.mean()), 3)}
            return out

        ref_ft3 = _zonal(all_touched=False)
        tr_touched = _zonal(all_touched=True)

        prompt_ft3 = """Berlin's street-tree office is auditing 40 narrow linear greenway strips against a 10 m precomputed NDVI raster.

Files in data/:
- ndvi_10m.tif: precomputed 10 m surface-reflectance NDVI raster (`float32`, `NaN` for invalid).
- corridors.geojson: 40 narrow greenway corridor polygons (`corridor_id`).

Task:
Include a 10 m pixel in a corridor if and only if its **pixel centre** lies inside the corridor polygon. For each `corridor_id`, compute:
- `n_pixels`: integer count of valid pixels whose centre lies inside the corridor;
- `mean_ndvi`: mean NDVI over those pixels, rounded to 3 decimal places.

Write `answer.json` mapping each `corridor_id` (string) to `{"n_pixels": ..., "mean_ndvi": ...}`.
"""
        metas.append(
            _save_case(
                cid,
                family="FT_all_touched",
                city="berlin",
                transfer_tier="far",
                prompt=prompt_ft3,
                truth={
                    "tolerance": {
                        "type": "per_field",
                        "fields": {
                            "n_pixels": {"type": "abs", "value": 2.0},
                            "mean_ndvi": {"type": "abs", "value": 0.01},
                        },
                    },
                    "answer": ref_ft3,
                },
                variants={"trap_all_touched_true": {"values": tr_touched}},
                min_active_traps=1,
            )
        )

    # ft04: GTFS Post-Midnight (>= 24:00:00) + Origin Stop Sequence Count (real Vienna GTFS!)
    gtfs_src = GWB_ROOT / "tasks/t01c_transit_quality/network/vienna/input/data/gtfs"
    if gtfs_src.exists():
        cid = "p15_ft_gtfs_midnight"
        dst = OUT_PROTO / cid / "input" / "data"
        (dst / "gtfs").mkdir(parents=True, exist_ok=True)
        for fn in ("agency.txt", "routes.txt", "trips.txt", "calendar.txt", "calendar_dates.txt", "stops.txt", "stop_times.txt"):
            if (gtfs_src / fn).exists():
                shutil.copy2(gtfs_src / fn, dst / "gtfs" / fn)

        cal_d = pd.read_csv(dst / "gtfs/calendar_dates.txt")
        trips = pd.read_csv(dst / "gtfs/trips.txt", usecols=["route_id", "service_id", "trip_id"])
        routes = pd.read_csv(dst / "gtfs/routes.txt", usecols=["route_id", "route_short_name", "route_type"])
        st = pd.read_csv(dst / "gtfs/stop_times.txt", usecols=["trip_id", "departure_time", "stop_sequence"])

        cal_d["date"] = cal_d["date"].astype(int)
        sample_date = int(cal_d[cal_d["exception_type"] == 1]["date"].value_counts().index[0])
        dt = pd.to_datetime(str(sample_date), format="%Y%m%d")
        dow_name = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][dt.weekday()]
        active_svc = set(cal_d[(cal_d["date"] == sample_date) & (cal_d["exception_type"] == 1)]["service_id"])
        if (dst / "gtfs/calendar.txt").exists():
            cal = pd.read_csv(dst / "gtfs/calendar.txt")
            dow_col = dow_name.lower()
            base_svc = set(
                cal[(cal["start_date"] <= sample_date) & (cal["end_date"] >= sample_date) & (cal[dow_col] == 1)]["service_id"]
            )
            removed_svc = set(cal_d[(cal_d["date"] == sample_date) & (cal_d["exception_type"] == 2)]["service_id"])
            active_svc = (base_svc | active_svc) - removed_svc

        # Per-stop departure hour (handling >= 24:00:00 GTFS times!)
        st["dep_hr"] = st["departure_time"].astype(str).str.split(":").str[0].astype(int)
        first_dep = st.sort_values("stop_sequence").groupby("trip_id", as_index=False).first()
        any_late = st[st["dep_hr"] >= 22].groupby("trip_id", as_index=False).first()

        m_origin = trips[trips["service_id"].isin(active_svc)].merge(
            first_dep[["trip_id", "dep_hr"]], on="trip_id", how="inner"
        ).merge(routes, on="route_id", how="inner")
        m_any = trips[trips["service_id"].isin(active_svc)].merge(
            any_late[["trip_id", "dep_hr"]], on="trip_id", how="inner"
        ).merge(routes, on="route_id", how="inner")

        # Select top 20 routes with active post-midnight origin departures (>= 24:00:00)
        late24_counts = m_origin[m_origin["dep_hr"] >= 24].groupby(m_origin["route_short_name"].astype(str)).size()
        top_routes = sorted(late24_counts.sort_values(ascending=False).head(20).index.astype(str))

        def _count_df(df, lo: int, hi: int | None):
            sub = df[df["route_short_name"].astype(str).isin(top_routes)]
            if hi is None:
                sub = sub[sub["dep_hr"] >= lo]
            else:
                sub = sub[(sub["dep_hr"] >= lo) & (sub["dep_hr"] < hi)]
            cnt = sub.groupby(sub["route_short_name"].astype(str)).size().to_dict()
            return {r: int(cnt.get(r, 0)) for r in top_routes}

        ref_ft4 = _count_df(m_origin, 22, None)
        tr_no_postmid = _count_df(m_origin, 22, 24)
        tr_any_stop = _count_df(m_any, 22, None)

        prompt_ft4 = f"""Vienna's transit operations team wants to audit late-service scheduled departures on **{dt.strftime('%Y-%m-%d')}** (`{sample_date}`, {dow_name}) for 20 transit lines: `{json.dumps(top_routes)}`.

Files in data/gtfs/:
- Standard GTFS feed (`agency.txt`, `routes.txt`, `trips.txt`, `calendar_dates.txt`, `stops.txt`, `stop_times.txt`).

Task:
1. Identify all trips operating on service date `{sample_date}` according to the GTFS feed schedule.
2. A trip counts as a **late-service trip** if its origin departure time (the earliest `stop_sequence` for that trip in `stop_times.txt`) occurs at or after `22:00` on that service day.
3. For each of the 20 `route_short_name` lines listed above, count the integer number of operating late-service trips on `{sample_date}`.

Write `answer.json` mapping each `route_short_name` (string) to its integer trip count.
"""
        metas.append(
            _save_case(
                cid,
                family="FT_gtfs_midnight",
                city="vienna",
                transfer_tier="far",
                prompt=prompt_ft4,
                truth={"tolerance": {"type": "abs", "value": 0.0}, "answer": ref_ft4},
                variants={
                    "trap_drop_post_midnight": {"values": tr_no_postmid},
                    "trap_any_stop_not_origin": {"values": tr_any_stop},
                },
                min_active_traps=2,
            )
        )

    return metas


def main():
    if OUT_PROTO.exists():
        shutil.rmtree(OUT_PROTO)
    OUT_PROTO.mkdir(parents=True, exist_ok=True)
    all_metas = []
    all_metas += build_t1_multitemporal()
    all_metas += build_t2_t3_nonspoiler()
    all_metas += build_melbourne_south()
    all_metas += build_t4_network()
    all_metas += build_nongeo_netcdf()
    all_metas += build_far_transfer()

    sha = hashlib.sha256(json.dumps(all_metas, indent=2, sort_keys=True).encode()).hexdigest()
    write_json(
        OUT_PROTO / "manifest.json",
        {
            "n_instances": len(all_metas),
            "n_quality_ok": sum(1 for m in all_metas if m["quality_ok"]),
            "manifest_sha256": sha,
            "instances": all_metas,
        },
    )
    print(
        f"\nBuilt {len(all_metas)} Week-2 prototype tasks ({sum(m['quality_ok'] for m in all_metas)}/{len(all_metas)} quality_ok) -> {OUT_PROTO}",
        flush=True,
    )


if __name__ == "__main__":
    main()

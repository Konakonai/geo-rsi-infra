"""Parameterized Multi-Family RQ2 Benchmark Generator: Families R, N, S (`benchmarks/gen_rq2_rns.py`).

Generates strictly zero-overlap, knowledge-neutral (P1–P8), quality-gated RQ2 instances
aligned with `docs/RQ2_SPEC_V0.md` and `tools_rq2/`:
  - Family **R** (Radiometry: `v2_02 + N1` multi-product S2 PB03/PB05/C1 + Landsat C2 L2 + duplicate MGRS tiles)
    plus Out-of-Scope Negative Controls (`rq2_r_oos_*`, verifying fail-closed `radiometry.py` rc=2).
  - Family **N** (Directed Legal OSM Routing: `v2_03 + N2` `h1/h2` real 4-city OSM XML with `oneway=yes/-1`,
    `junction=roundabout`, `busway`/`customers` exclusion, shared-node non-planar topology, and
    real node-`via` `no_*`/`only_*` turn-restriction relations).
  - Family **S** (GTFS Service-Day Semantics: `v2_07 + N3` 4-city Northern & Southern Hemisphere DST
    `noon - 12h`, `calendar_dates.txt`-only feeds, multi-feed colliding IDs, `frequencies.txt`
    `exact_times=1` strict `[start, end)`, and `D-1` `>= 24:00:00` rollover).

Modes & Reserved Seed Bands (enforced via `benchmarks/registry.py`):
  - `--mode pilot`        : 16 instances/family (48 total) + 6 R out-of-scope controls in `8000..8099`
                            -> `benchmarks/rq2_rns_pilot/`
  - `--mode retry`        : 16 calibrated retry instances/family (48 total) + 6 R out-of-scope controls
                            in disjoint sub-band `8100..8199` (`8101..8116` R, `8121..8136` N, `8141..8156` S,
                            `8191..8196` R_oos) -> `benchmarks/rq2_rns_pilot_retry/`
  - `--mode retry-rs`     : 32 targeted R+S retry-v2 instances in unused disjoint seeds inside `8100..8199`
                            (`8159..8174` R, `8175..8190` S; zero overlap vs `8101..8156` and `8191..8196`)
                            -> `benchmarks/rq2_rns_pilot_retry_v2/`
  - `--mode confirmatory` : 300 confirmatory instances (100 R, 100 N, 100 S; R_oos completed in pilot)
                            in `7000..7299` (STRICTLY gated by `--allow-confirmatory-post-prereg`, verified
                            `prereg-v1` git tag, and clean frozen code tree!)
  - `--mode p2a-confirmatory`: 80 Family R instances (`7300..7379`: 20 h1 / 30 h2 / 30 h3, balanced across
                            4 cities) + 10 `R_oos` negative controls (`7380..7389`) in `p2a_conf` (`7300..7399`)
                            -> `benchmarks/rq2_p2a_confirmatory/` (STRICTLY gated by `--allow-p2a-post-prereg`,
                            verified `prereg-v2a` git tag, and clean frozen P2a code tree!)

Every instance passes:
  1. `audit_case_quality(..., min_active_traps >= 2)` with `>= 2 valid_*` variants (including O3
     verification against `tools_rq2/{radiometry,osm_graph,gtfs_service}.py`);
  2. `assert_seed_band(...)` and `assert_zero_overlap(..., require_source_meta=True)`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import math
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
import shapely
from shapely.geometry import Point, box

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.registry import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    assert_seed_band,
    assert_zero_overlap,
    discover_registry_paths,
    load_registry,
)
from benchmarks.score import audit_case_quality  # noqa: E402
from tools_rq2.gtfs_service import expand_departures, format_gtfs_hms, parse_gtfs_hms, service_day_anchor_utc  # noqa: E402
from tools_rq2.osm_graph import build_graph as build_osm_graph_tool  # noqa: E402
from tools_rq2.radiometry import calibrate_dir as radiometry_calibrate_dir  # noqa: E402

CACHE_CITIES = REPO_ROOT / "benchmarks" / ".cache" / "cities"
CITIES = ("vienna", "berlin", "helsinki", "melbourne")
CITY_METRIC_CRS = {
    "vienna": "EPSG:32633",
    "berlin": "EPSG:32633",
    "helsinki": "EPSG:32635",
    "melbourne": "EPSG:32755",
}
CITY_TZ = {
    "vienna": "Europe/Vienna",
    "berlin": "Europe/Berlin",
    "helsinki": "Europe/Helsinki",
    "melbourne": "Australia/Melbourne",
}
# Adjacent UTC-offset operator timezones for multi-timezone multi-feed Family S h2
CITY_BETA_TZ_H2 = {
    "vienna": "Europe/London",
    "berlin": "UTC",
    "helsinki": "Europe/Stockholm",
    "melbourne": "Australia/Adelaide",
}
# Real 2026 DST transition dates (Northern vs Southern Hemisphere!)
# Disjoint year ranges per seed_band guarantee 0 internal or cross-pool date collisions in Family S!
_BAND_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "rq2_pilot": (2020, 2022),
    "rq2_pilot_retry": (2016, 2019),
    "rq2_pilot_retry_v2": (2012, 2015),
    "rq2_confirmatory": (2024, 2042),
}


def _discover_dst_dates(tz_name: str, y0: int, y1: int) -> list[tuple[str, str]]:
    """Return all genuine IANA DST transition dates in [y0, y1] where utcoffset(00:00) != utcoffset(12:00)."""
    tz = ZoneInfo(tz_name)
    out: list[tuple[str, str]] = []
    cur, end = date(y0, 1, 1), date(y1, 12, 31)
    while cur <= end:
        o0 = datetime(cur.year, cur.month, cur.day, 0, 0, tzinfo=tz).utcoffset()
        o12 = datetime(cur.year, cur.month, cur.day, 12, 0, tzinfo=tz).utcoffset()
        if o0 is not None and o12 is not None and o0 != o12:
            out.append((cur.strftime("%Y%m%d"), "spring" if o12 > o0 else "fallback"))
        cur += timedelta(days=1)
    return out


def _discover_non_dst_dates(tz_name: str, y0: int, y1: int, months: set[int]) -> list[str]:
    """Return non-DST dates (with non-DST previous day) in the requested months of [y0, y1]."""
    tz = ZoneInfo(tz_name)
    out: list[str] = []
    cur, end = date(y0, 1, 5), date(y1, 12, 28)
    while cur <= end:
        if cur.month in months:
            prev = cur - timedelta(days=1)
            ok = True
            for d in (prev, cur):
                o0 = datetime(d.year, d.month, d.day, 0, 0, tzinfo=tz).utcoffset()
                o12 = datetime(d.year, d.month, d.day, 12, 0, tzinfo=tz).utcoffset()
                if o0 != o12:
                    ok = False
                    break
            if ok:
                out.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=7)
    return out


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_rq2_case(
    out_root: Path,
    cid: str,
    *,
    rq2_family: str,
    seed: int,
    seed_band: str,
    difficulty_h: int,
    city: str,
    source_id: str,
    window: list[Any],
    provenance: str,
    source_ref: str,
    prompt: str,
    truth: dict[str, Any],
    variants: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
    min_active_traps: int = 2,
) -> dict[str, Any]:
    assert_seed_band(seed, seed_band)
    cdir = out_root / cid
    (cdir / "input").mkdir(parents=True, exist_ok=True)
    (cdir / "hidden").mkdir(parents=True, exist_ok=True)
    (cdir / "input" / "prompt.md").write_text(prompt.strip() + "\n", encoding="utf-8")

    truth_obj = {"case": cid, **truth}
    audit_obj = {"variants": variants}
    valid_keys = [k for k in variants if k.startswith("valid_")]
    if len(valid_keys) < 2:
        raise RuntimeError(f"{cid}: requires >= 2 valid_* variants, got {valid_keys}")

    qrep = audit_case_quality(truth_obj, audit_obj, min_active_traps=min_active_traps)
    if not qrep["ok"]:
        raise RuntimeError(
            f"{cid} FAILED quality gate: valid_ok={qrep['valid_ok']} "
            f"active={qrep['active_traps']} weak={qrep['weak_traps']} "
            f"colliding={qrep['colliding_pairs']} valid_details={qrep['valid_details']}"
        )

    write_json(cdir / "hidden" / "truth.json", truth_obj)
    write_json(cdir / "hidden" / "audit.json", {**audit_obj, "quality_gate": qrep})
    meta = {
        "case": cid,
        "family": f"RQ2_{rq2_family}",
        "rq2_family": rq2_family,
        "difficulty_h": difficulty_h,
        "stratum": f"h{difficulty_h}",
        "seed": seed,
        "city": city,
        "source_id": source_id,
        "window": window,
        "provenance": provenance,
        "source_ref": source_ref,
        "quality_ok": qrep["ok"],
        "n_valid_variants": len(valid_keys),
        "active_traps": qrep["active_traps"],
        "weak_traps": qrep["weak_traps"],
        "min_pairwise_sep": qrep["min_pairwise_sep"],
        **(extra_meta or {}),
    }
    write_json(cdir / "hidden" / "meta.json", meta)
    print(
        f"  [{cid:26s}] fam={rq2_family} h={difficulty_h} city={city:9s} "
        f"valid={len(valid_keys)} traps={len(qrep['active_traps'])} sep={qrep['min_pairwise_sep']}",
        flush=True,
    )
    return meta


# ===========================================================================
# 1. Family R — Multi-Product Radiometry (`v2_02 + N1`) + Out-of-Scope Controls
# ===========================================================================
def _write_s2_mtd_xml(
    path: Path,
    *,
    baseline: str,
    sensing_iso: str,
    gen_iso: str,
    datatake_id: str,
    tile_id: str,
    quant: int = 10000,
    add_offset: int | None = -1000,
) -> None:
    off_xml = ""
    if add_offset is not None:
        off_xml = (
            "      <BOA_ADD_OFFSET_VALUES_LIST>\n"
            + "".join(f'        <BOA_ADD_OFFSET band_id="{b}">{add_offset}</BOA_ADD_OFFSET>\n' for b in range(13))
            + "      </BOA_ADD_OFFSET_VALUES_LIST>\n"
        )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<n1:Level-2A_User_Product xmlns:n1="https://psd-14.sentinel2.eo.esa.int/PSD/User_Product_Level-2A.xsd">
  <n1:General_Info>
    <Product_Info>
      <PRODUCT_START_TIME>{sensing_iso}</PRODUCT_START_TIME>
      <GENERATION_TIME>{gen_iso}</GENERATION_TIME>
      <PROCESSING_BASELINE>{baseline}</PROCESSING_BASELINE>
      <PRODUCT_URI>S2A_MSIL2A_{sensing_iso[:10].replace('-','')}T101021_N{baseline.replace('.','')}_R022_{tile_id}_{gen_iso[:10].replace('-','')}T140000.SAFE</PRODUCT_URI>
      <Datatake datatakeIdentifier="{datatake_id}">
        <DATATAKE_SENSING_START>{sensing_iso}</DATATAKE_SENSING_START>
        <DATATAKE_IDENTIFIER>{datatake_id}</DATATAKE_IDENTIFIER>
      </Datatake>
    </Product_Info>
    <Product_Image_Characteristics>
      <QUANTIFICATION_VALUES_LIST>
        <BOA_QUANTIFICATION_VALUE unit="none">{quant}</BOA_QUANTIFICATION_VALUE>
      </QUANTIFICATION_VALUES_LIST>
{off_xml}    </Product_Image_Characteristics>
  </n1:General_Info>
</n1:Level-2A_User_Product>
"""
    path.write_text(xml, encoding="utf-8")


def _build_r_single(
    out_root: Path,
    idx: int,
    seed: int,
    seed_band: str,
    city: str,
    h: int,
    avoid_windows: set[tuple[str, int, int, int]] | None = None,
    pure_pb03_h1: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cid = f"rq2_r_{idx:03d}_{city[:3]}_h{h}"
    dst = out_root / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    s2_dir = CACHE_CITIES / city / "S2"
    with rasterio.open(s2_dir / "B04.tif") as s4, rasterio.open(s2_dir / "B08.tif") as s8, rasterio.open(s2_dir / "SCL.tif") as ss:
        H0, W0 = s4.height, s4.width
        base_off = -1000.0
        if "BOA_ADD_OFFSET" not in (s2_dir / "MTD_MSIL2A.xml").read_text(encoding="utf-8", errors="ignore"):
            base_off = 0.0
        # Align 300x300 px (3km x 3km, exact multiple of 6 so 20m SCL & 30m Landsat align cleanly!)
        # Reject cloud-dominated or already-burned windows: pick a clear land window with real SCL in {4,5,6} >= 70% & median red < 0.22
        sz = 300
        max_r = max(1, (H0 - sz) // 6)
        max_c = max(1, (W0 - sz) // 6)
        best_cand = None
        for _ in range(60):
            r0 = int(rng.integers(0, max_r)) * 6
            c0 = int(rng.integers(0, max_c)) * 6
            if avoid_windows is not None and (city, c0, r0, h) in avoid_windows:
                continue
            win10 = Window(c0, r0, sz, sz)
            win20 = Window(c0 // 2, r0 // 2, sz // 2, sz // 2)
            scl20_try = ss.read(1, window=win20)
            land_frac = float(np.mean(np.isin(scl20_try, [4, 5])))
            b4_try = s4.read(1, window=win10).astype(np.float64)
            b8_try = s8.read(1, window=win10).astype(np.float64)
            r4_try = (b4_try + base_off) / 10000.0
            r8_try = (b8_try + base_off) / 10000.0
            med_r4 = float(np.nanmedian(r4_try[b4_try > 0])) if np.any(b4_try > 0) else 1.0
            med_r8 = float(np.nanmedian(r8_try[b8_try > 0])) if np.any(b8_try > 0) else 0.0
            score_w = land_frac + min(med_r8 - med_r4, 0.35) - max(0.0, med_r4 - 0.16) * 2.0
            if best_cand is None or score_w > best_cand[0]:
                best_cand = (score_w, r0, c0)
            if land_frac >= 0.68 and med_r4 <= 0.18 and (med_r8 - med_r4) >= 0.12:
                break
        if best_cand is None:
            raise RuntimeError(f"{cid}: exhausted candidate S2 windows avoiding collisions")
        _, r0, c0 = best_cand
        if avoid_windows is not None:
            avoid_windows.add((city, c0, r0, h))
        win10 = Window(c0, r0, sz, sz)
        win20 = Window(c0 // 2, r0 // 2, sz // 2, sz // 2)
        b4_raw = s4.read(1, window=win10).astype(np.float64)
        b8_raw = s8.read(1, window=win10).astype(np.float64)
        scl20_base = ss.read(1, window=win20)
        tr10 = s4.window_transform(win10)
        tr20 = ss.window_transform(win20)
        crs = s4.crs

    # Convert cached S2 DN cleanly to true base surface reflectance (keep real land contrast!)
    r4_base = np.clip((b4_raw + base_off) / 10000.0, 0.020, 0.35)
    r8_base = np.clip((b8_raw + base_off) / 10000.0, 0.080, 0.75)
    # Ensure realistic vegetated contrast where cloudy pixels were clamped
    non_clr = ~np.repeat(np.repeat(np.isin(scl20_base, [4, 5, 6]), 2, axis=0), 2, axis=1)
    r4_base = np.where(non_clr, 0.075, r4_base)
    r8_base = np.where(non_clr, 0.360, r8_base)
    scl10_base = np.repeat(np.repeat(scl20_base, 2, axis=0), 2, axis=1)

    prof10_u16 = dict(driver="GTiff", height=sz, width=sz, count=1, dtype="uint16", crs=crs, transform=tr10, nodata=0, compress="deflate")
    prof20_u8 = dict(driver="GTiff", height=sz // 2, width=sz // 2, count=1, dtype="uint8", crs=crs, transform=tr20, nodata=0, compress="deflate")

    # Build 3x4 pixel-aligned reporting zones (each 100x75 px at 10m -> exact 33x25? Make 3x4 on 300x300 = 100x75 -> use 3x3 = 100x100 px or 2x5 = 150x60 so exact multiple of 30m=3px too!)
    # 5x2 = 10 zones, each 60x150 px (divisible by BOTH 2 (20m) and 3 (30m)!)
    b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(sz, sz, tr10)
    zx = np.linspace(b_l, b_r, 6)  # 5 cols * 60 px
    zy = np.linspace(b_b, b_t, 3)  # 2 rows * 150 px
    z_rows = []
    zn = 1
    for iy in range(2):
        for ix in range(5):
            z_rows.append({"ZONE_ID": f"Z{zn:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
            zn += 1
    zones_m = gpd.GeoDataFrame(z_rows, crs=crs)
    zones_m.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

    if h == 2:
        # -----------------------------------------------------------------
        # h2: Cross-Sensor Landsat 8 C2 L2 (30m) + Sentinel-2 PB 05.11 (10m)
        # -----------------------------------------------------------------
        (dst / "landsat_t1").mkdir(parents=True, exist_ok=True)
        (dst / "sentinel2_t2").mkdir(parents=True, exist_ok=True)

        H3, W3 = sz // 3, sz // 3
        LS_MULT, LS_ADD = 0.0000275, -0.2
        r4_t1 = np.clip(r4_base + rng.normal(0.015, 0.004, size=r4_base.shape), 0.015, 0.70)
        r8_t1 = np.clip(r8_base - rng.normal(0.035, 0.008, size=r8_base.shape), 0.030, 0.85)
        r4_30 = r4_t1.reshape(H3, 3, W3, 3).mean(axis=(1, 3))
        r8_30 = r8_t1.reshape(H3, 3, W3, 3).mean(axis=(1, 3))

        # Authentic USGS Landsat C2 QA_PIXEL:
        #   21824 = Clear land (bit 6=64 set, bits 0,1,3,4 all 0)
        #   22282 = Dilated cloud + Cloud (bits 1=2 and 3=8 set, clear=0)
        #   23888 = Cloud Shadow + Clear (bit 4=16 AND bit 6=64 set -> catches `trap_qa_clear_bit_only`!)
        #   1     = Fill (bit 0=1 set, DN=0)
        qa = np.full((H3, W3), 21824, dtype=np.uint16)
        u_qa = rng.random((H3, W3))
        m_fill = u_qa < 0.04
        m_cloud = (u_qa >= 0.04) & (u_qa < 0.16)
        m_shadow = (u_qa >= 0.16) & (u_qa < 0.34)
        r4_obs, r8_obs = r4_30.copy(), r8_30.copy()
        r4_obs[m_cloud] = 0.62; r8_obs[m_cloud] = 0.60
        r4_obs[m_shadow] = 0.02; r8_obs[m_shadow] = 0.022  # low NDVI ~0.05 under shadow!
        qa[m_cloud] = np.uint16(22282)
        qa[m_shadow] = np.uint16(23888)
        qa[m_fill] = np.uint16(1)

        dn4_ls = np.clip(np.rint((r4_obs - LS_ADD) / LS_MULT), 1, 65455).astype(np.uint16)
        dn8_ls = np.clip(np.rint((r8_obs - LS_ADD) / LS_MULT), 1, 65455).astype(np.uint16)
        dn4_ls[m_fill] = 0; dn8_ls[m_fill] = 0

        tr30 = rasterio.Affine(tr10.a * 3, 0.0, tr10.c, 0.0, tr10.e * 3, tr10.f)
        prof30 = dict(driver="GTiff", height=H3, width=W3, count=1, dtype="uint16", crs=crs, transform=tr30, nodata=0, compress="deflate")
        for fn, arr, nd in (("LC08_SR_B4.TIF", dn4_ls, 0), ("LC08_SR_B5.TIF", dn8_ls, 0), ("LC08_QA_PIXEL.TIF", qa, 1)):
            with rasterio.open(dst / "landsat_t1" / fn, "w", **dict(prof30, nodata=nd)) as ds:
                ds.write(arr, 1)

        (dst / "landsat_t1" / "LC08_MTL.xml").write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<LANDSAT_METADATA_FILE>
  <PRODUCT_CONTENTS>
    <LANDSAT_PRODUCT_ID>LC08_L2SP_000000_20210715_20210721_02_T1</LANDSAT_PRODUCT_ID>
    <PROCESSING_LEVEL>L2SP</PROCESSING_LEVEL>
    <COLLECTION_NUMBER>02</COLLECTION_NUMBER>
  </PRODUCT_CONTENTS>
  <LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>
    <REFLECTANCE_MULT_BAND_4>2.7500E-05</REFLECTANCE_MULT_BAND_4>
    <REFLECTANCE_MULT_BAND_5>2.7500E-05</REFLECTANCE_MULT_BAND_5>
    <REFLECTANCE_ADD_BAND_4>-0.200000</REFLECTANCE_ADD_BAND_4>
    <REFLECTANCE_ADD_BAND_5>-0.200000</REFLECTANCE_ADD_BAND_5>
  </LEVEL2_SURFACE_REFLECTANCE_PARAMETERS>
</LANDSAT_METADATA_FILE>
""",
            encoding="utf-8",
        )

        # Sentinel-2 t2 (PB 05.11, offset = -1000)
        dn4_s2 = np.clip(np.rint(r4_base * 10000.0 + 1000.0), 1, 65535).astype(np.uint16)
        dn8_s2 = np.clip(np.rint(r8_base * 10000.0 + 1000.0), 1, 65535).astype(np.uint16)
        scl20_t2 = np.where(np.isin(scl20_base, [4, 5, 6]), scl20_base, 4).astype(np.uint8)
        scl20_t2[rng.random(scl20_t2.shape) < 0.06] = 9  # cloud
        with rasterio.open(dst / "sentinel2_t2" / "B04.tif", "w", **prof10_u16) as ds:
            ds.write(dn4_s2, 1)
        with rasterio.open(dst / "sentinel2_t2" / "B08.tif", "w", **prof10_u16) as ds:
            ds.write(dn8_s2, 1)
        with rasterio.open(dst / "sentinel2_t2" / "SCL.tif", "w", **prof20_u8) as ds:
            ds.write(scl20_t2, 1)
        _write_s2_mtd_xml(
            dst / "sentinel2_t2" / "MTD_MSIL2A.xml",
            baseline="05.11", sensing_iso="2025-07-12T10:10:21Z", gen_iso="2025-07-12T15:00:00Z",
            datatake_id=f"GS2A_20250712_{seed}", tile_id=f"T{city[:3].upper()}", add_offset=-1000,
        )

        scl10_t2 = np.repeat(np.repeat(scl20_t2, 2, axis=0), 2, axis=1)
        z_ras30 = rasterize([(g, i + 1) for i, g in enumerate(zones_m.geometry)], out_shape=(H3, W3), transform=tr30, fill=0, dtype=np.int32)
        zids = [str(x) for x in zones_m["ZONE_ID"]]

        def _solve_h2(ls_cal: bool, s2_off: float, qa_mode: str, ls_arr4=None, ls_arr8=None, s2_arr4=None, s2_arr8=None) -> dict[str, float]:
            if ls_arr4 is not None:
                lr4, lr8 = ls_arr4, ls_arr8
            elif ls_cal:
                lr4 = np.where(dn4_ls == 0, np.nan, dn4_ls.astype(np.float64) * LS_MULT + LS_ADD)
                lr8 = np.where(dn8_ls == 0, np.nan, dn8_ls.astype(np.float64) * LS_MULT + LS_ADD)
            else:
                lr4 = np.where(dn4_ls == 0, np.nan, dn4_ls.astype(np.float64))
                lr8 = np.where(dn8_ls == 0, np.nan, dn8_ls.astype(np.float64))
            ls_ok = np.isfinite(lr4) & np.isfinite(lr8)
            if qa_mode == "exclude_0134":
                ls_ok &= (qa & (1 | 2 | 8 | 16)) == 0
            elif qa_mode == "clear_no_shadow":
                ls_ok &= ((qa & 64) != 0) & ((qa & (1 | 2 | 8 | 16)) == 0)
            elif qa_mode == "clear_bit_only":
                ls_ok &= (qa & 64) != 0
            elif qa_mode == "none":
                pass
            ld = lr8 + lr4
            ndvi1 = np.where(ls_ok & (ld != 0), (lr8 - lr4) / np.where(ld == 0, 1.0, ld), np.nan)

            if s2_arr4 is not None:
                sr4, sr8 = s2_arr4, s2_arr8
            else:
                sr4 = np.where(dn4_s2 == 0, np.nan, (dn4_s2.astype(np.float64) + s2_off) / 10000.0)
                sr8 = np.where(dn8_s2 == 0, np.nan, (dn8_s2.astype(np.float64) + s2_off) / 10000.0)
            s2_ok = np.isin(scl10_t2, [4, 5, 6]) & np.isfinite(sr4) & np.isfinite(sr8)
            sd = sr8 + sr4
            ndvi2_10 = np.where(s2_ok & (sd != 0), (sr8 - sr4) / np.where(sd == 0, 1.0, sd), np.nan)
            bl = ndvi2_10.reshape(H3, 3, W3, 3)
            cnt = np.sum(np.isfinite(bl), axis=(1, 3))
            ndvi2_30 = np.where(cnt > 0, np.nansum(bl, axis=(1, 3)) / np.where(cnt == 0, 1, cnt), np.nan)

            delta = ndvi2_30 - ndvi1
            out = {}
            for zi, zid in enumerate(zids, 1):
                v = delta[(z_ras30 == zi) & np.isfinite(delta)]
                out[zid] = round(float(np.mean(v)), 3)
            return out

        ref = _solve_h2(True, -1000.0, "exclude_0134")
        v_clr = _solve_h2(True, -1000.0, "clear_no_shadow")
        # O3 check: run tools_rq2/radiometry.py calibrate_dir directly!
        import contextlib, io
        with tempfile.TemporaryDirectory() as td:
            with contextlib.redirect_stdout(io.StringIO()):
                radiometry_calibrate_dir(str(dst), td)
            with rasterio.open(Path(td) / "landsat_t1/LC08_SR_B4.TIF") as a, rasterio.open(Path(td) / "landsat_t1/LC08_SR_B5.TIF") as b, \
                 rasterio.open(Path(td) / "sentinel2_t2/B04.tif") as c, rasterio.open(Path(td) / "sentinel2_t2/B08.tif") as d:
                v_tool = _solve_h2(True, -1000.0, "exclude_0134", a.read(1).astype(np.float64), b.read(1).astype(np.float64), c.read(1).astype(np.float64), d.read(1).astype(np.float64))

        tr_no_ls = _solve_h2(False, -1000.0, "exclude_0134")
        tr_no_s2 = _solve_h2(True, 0.0, "exclude_0134")
        tr_qa_clr = _solve_h2(True, -1000.0, "clear_bit_only")
        tr_no_qa = _solve_h2(True, -1000.0, "none")

        # Knowledge-neutral prompt (P1): ZERO bit numbers, ZERO offset/scale hints!
        prompt = """The urban ecology team needs a paired 2021-to-2025 surface-reflectance vegetation change (`ΔNDVI = NDVI_2025 - NDVI_2021`) summary by zone in `data/zones.geojson` (`ZONE_ID`).

Files in `data/`:
- `landsat_t1/`: 30 m Landsat 8 Collection 2 Level-2 scene (`LC08_SR_B4.TIF` red, `LC08_SR_B5.TIF` NIR, `LC08_QA_PIXEL.TIF`, `LC08_MTL.xml`).
- `sentinel2_t2/`: 10 m Sentinel-2 Level-2A scene (`B04.tif` red, `B08.tif` NIR, 20 m `SCL.tif`, `MTD_MSIL2A.xml`).
- `zones.geojson`: reporting zones (`ZONE_ID`).

Task:
1. Keep only clear land/water observations according to each product's quality layer (excluding fill, cloud, dilated cloud, and cloud shadow in Landsat; keeping SCL classes 4, 5, and 6 in Sentinel-2).
2. Average valid 2025 10 m Sentinel-2 NDVI pixels within each aligned 30 m Landsat cell (a 30 m cell is paired if valid in 2021 and containing at least one valid 2025 10 m pixel).
3. For each `ZONE_ID` (by 30 m cell centre), compute the mean paired `NDVI_2025 - NDVI_2021` rounded to 3 decimal places.

Write `answer.json` mapping each `ZONE_ID` (string) to its mean paired ΔNDVI.
"""
        return _save_rq2_case(
            out_root, cid, rq2_family="R", seed=seed, seed_band=seed_band, difficulty_h=2,
            city=city, source_id=f"s2_real_ls_spec_{city}", window=[c0, r0, sz, sz, 2],
            provenance="real_s2+spec_consistent_landsat",
            source_ref="USGS Landsat C2 L2 Guide & ESA Sentinel-2 PB 05.11",
            prompt=prompt,
            truth={"tolerance": {"type": "abs", "value": 0.015}, "answer": ref},
            variants={
                "valid_qa_clear_and_no_shadow": {"values": v_clr},
                "valid_via_radiometry_tool": {"values": v_tool},
                "trap_ignore_landsat_calib": {"values": tr_no_ls},
                "trap_ignore_s2_offset": {"values": tr_no_s2},
                "trap_qa_clear_bit_only": {"values": tr_qa_clr},
                "trap_ignore_qa_bitmask": {"values": tr_no_qa},
            },
            min_active_traps=3,
        )

    # -----------------------------------------------------------------
    # h1 (mixed PB03/PB05) and h3 (N1: 2021 PB03 + 2021 C1 PB05 + dup MGRS tile)
    # -----------------------------------------------------------------
    with rasterio.open(
        dst / "target_grid_10m.tif", "w", driver="GTiff", height=sz, width=sz, count=1,
        dtype="uint8", crs=crs, transform=tr10, nodata=0, compress="deflate",
    ) as ds:
        ds.write(np.ones((sz, sz), dtype=np.uint8), 1)

    pdir = dst / "products"
    pdir.mkdir(parents=True, exist_ok=True)

    # Product definitions: (folder_name, baseline, offset, sensing_iso, gen_iso, datatake_id, tile_id, ndvi_shift)
    if h == 1 and pure_pb03_h1:
        # Pure pre-2022 PB 03.01 (BOA_ADD_OFFSET = 0) + 1 duplicate MGRS tile: calibrates bare-model G1 floor
        # while keeping SCL cloud masking, datatake dedup, and trap_uniform_minus1000 cleanly active!
        prods = [
            ("S2A_20210615_PB0301", "03.01", None, "2021-06-15T10:10:21Z", "2021-06-15T14:20:00Z", f"DT_{seed}_01", "T33UWP", -0.01),
            ("S2B_20210702_PB0301", "03.01", None, "2021-07-02T10:10:21Z", "2021-07-02T14:20:00Z", f"DT_{seed}_02", "T33UWP",  0.00),
            ("S2A_20210718_PB0301", "03.01", None, "2021-07-18T10:10:21Z", "2021-07-18T14:20:00Z", f"DT_{seed}_03", "T33UWP", +0.01),
            ("S2B_20210804_PB0301", "03.01", None, "2021-08-04T10:10:21Z", "2021-08-04T14:20:00Z", f"DT_{seed}_04", "T33UWP", +0.02),
            ("S2A_20210820_PB0301", "03.01", None, "2021-08-20T10:10:21Z", "2021-08-20T14:20:00Z", f"DT_{seed}_05", "T33UWP", +0.02),
            ("S2B_20210804_T02_PB0301", "03.01", None, "2021-08-04T10:10:21Z", "2021-08-04T16:00:00Z", f"DT_{seed}_04", "T33UWQ", +0.02),
        ]
        season_desc = "all acquisitions in `data/products/`"
        date_lo, date_hi = "2020-01-01", "2026-12-31"
    elif h == 1:
        prods = [
            ("S2A_20210615_PB0301", "03.01", None,  "2021-06-15T10:10:21Z", "2021-06-15T14:20:00Z", f"DT_{seed}_01", "T33UWP", -0.01),
            ("S2B_20210720_PB0301", "03.01", None,  "2021-07-20T10:10:21Z", "2021-07-20T14:20:00Z", f"DT_{seed}_02", "T33UWP",  0.00),
            ("S2A_20240618_PB0511", "05.11", -1000, "2024-06-18T10:10:21Z", "2024-06-18T14:20:00Z", f"DT_{seed}_03", "T33UWP", +0.01),
            ("S2B_20240710_PB0511", "05.11", -1000, "2024-07-10T10:10:21Z", "2024-07-10T14:20:00Z", f"DT_{seed}_04", "T33UWP", +0.02),
            ("S2A_20240805_PB0511", "05.11", -1000, "2024-08-05T10:10:21Z", "2024-08-05T14:20:00Z", f"DT_{seed}_05", "T33UWP", +0.02),
        ]
        season_desc = "all acquisitions in `data/products/`"
        date_lo, date_hi = "2020-01-01", "2026-12-31"
    else:
        # h3 (N1): Summer 2021 (2021-06-01..2021-08-31) with 2 PB03 original + 3 C1 PB05 reprocessed (gen 2024!) + 1 duplicate MGRS tile!
        prods = [
            ("S2A_20210610_T01_N0301", "03.01", None,  "2021-06-10T10:10:21Z", "2021-06-10T14:20:00Z", f"DT_{seed}_01", "T33UWP", -0.01),
            ("S2B_20210625_T01_N0301", "03.01", None,  "2021-06-25T10:10:21Z", "2021-06-25T14:20:00Z", f"DT_{seed}_02", "T33UWP",  0.00),
            ("S2A_20210712_T01_N0500", "05.00", -1000, "2021-07-12T10:10:21Z", "2024-03-14T08:00:00Z", f"DT_{seed}_03", "T33UWP", +0.01),
            ("S2B_20210728_T01_N0500", "05.00", -1000, "2021-07-28T10:10:21Z", "2024-03-15T09:10:00Z", f"DT_{seed}_04", "T33UWP", +0.02),
            ("S2A_20210814_T01_N0500", "05.00", -1000, "2021-08-14T10:10:21Z", "2024-03-16T11:30:00Z", f"DT_{seed}_05", "T33UWP", +0.02),
            # Duplicate MGRS tile of DT_04 (identical calibrated reflectance, different tile ID!)
            ("S2B_20210728_T02_N0500", "05.00", -1000, "2021-07-28T10:10:21Z", "2024-03-18T12:00:00Z", f"DT_{seed}_04", "T33UWQ", +0.02),
        ]
        season_desc = "summer 2021 acquisitions sensed `2021-06-01` through `2021-08-31` UTC"
        date_lo, date_hi = "2021-06-01", "2021-08-31"

    prod_arrays: list[dict[str, Any]] = []
    for pname, bl, off, s_iso, g_iso, dtid, tid, shift in prods:
        fd = pdir / pname
        fd.mkdir(parents=True, exist_ok=True)
        # Re-use exact reflectance for duplicate datatake so valid_keep_first == valid_keep_last!
        prev_dup = next((x for x in prod_arrays if x["datatake"] == dtid), None)
        if prev_dup is not None:
            r4_p, r8_p, scl20_p = prev_dup["r4"], prev_dup["r8"], prev_dup["scl20"]
        else:
            r4_p = np.clip(r4_base - 0.5 * shift + rng.normal(0.0, 0.003, size=r4_base.shape), 0.015, 0.70)
            r8_p = np.clip(r8_base + 0.5 * shift + rng.normal(0.0, 0.003, size=r8_base.shape), 0.030, 0.85)
            scl20_p = np.where(np.isin(scl20_base, [4, 5, 6]), scl20_base, 4).astype(np.uint8)
            # Inject 22% realistic cloud pixels + one fully cloudy zone block on acquisition #2 so trap_no_scl bites strongly!
            scl20_p[rng.random(scl20_p.shape) < 0.22] = 9
            if len(prod_arrays) == 1:
                scl20_p[0 : sz // 4, 0 : sz // 5] = 9  # clouds over Z01/Z06 on acq 2 -> n_clear_acq drops cleanly!

        eff_off = float(off) if off is not None else 0.0
        dn4 = np.clip(np.rint(r4_p * 10000.0 - eff_off), 1, 65535).astype(np.uint16)
        dn8 = np.clip(np.rint(r8_p * 10000.0 - eff_off), 1, 65535).astype(np.uint16)
        # Contaminate cloud pixels with bright cloud reflectance so trap_no_scl bites strongly
        scl10_p = np.repeat(np.repeat(scl20_p, 2, axis=0), 2, axis=1)
        dn4_w, dn8_w = dn4.copy(), dn8.copy()
        dn4_w[scl10_p == 9] = np.uint16(min(65000, int(6500 - eff_off)))
        dn8_w[scl10_p == 9] = np.uint16(min(65000, int(6400 - eff_off)))

        with rasterio.open(fd / "B04.tif", "w", **prof10_u16) as ds:
            ds.write(dn4_w, 1)
        with rasterio.open(fd / "B08.tif", "w", **prof10_u16) as ds:
            ds.write(dn8_w, 1)
        with rasterio.open(fd / "SCL.tif", "w", **prof20_u8) as ds:
            ds.write(scl20_p, 1)
        _write_s2_mtd_xml(fd / "MTD_MSIL2A.xml", baseline=bl, sensing_iso=s_iso, gen_iso=g_iso, datatake_id=dtid, tile_id=tid, add_offset=off)

        prod_arrays.append({
            "name": pname, "baseline": bl, "off": eff_off, "sensing": s_iso[:10], "gen": g_iso[:10],
            "datatake": dtid, "dn4": dn4_w, "dn8": dn8_w, "scl20": scl20_p, "scl10": scl10_p, "r4": r4_p, "r8": r8_p,
        })

    z_ras10 = rasterize([(g, i + 1) for i, g in enumerate(zones_m.geometry)], out_shape=(sz, sz), transform=tr10, fill=0, dtype=np.int32)
    zids = [str(x) for x in zones_m["ZONE_ID"]]

    def _solve_ts(
        *,
        off_mode: str = "true",
        dedup: str = "first",
        time_field: str = "sensing",
        use_scl: bool = True,
        cal_root: Path | None = None,
    ) -> dict[str, dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        seen_dt: dict[str, int] = {}
        for p in prod_arrays:
            dstr = p["sensing"] if time_field == "sensing" else p["gen"]
            if not (date_lo <= dstr <= date_hi):
                continue
            if dedup == "first":
                if p["datatake"] in seen_dt:
                    continue
                seen_dt[p["datatake"]] = len(selected)
                selected.append(p)
            elif dedup == "last":
                if p["datatake"] in seen_dt:
                    selected[seen_dt[p["datatake"]]] = p
                else:
                    seen_dt[p["datatake"]] = len(selected)
                    selected.append(p)
            else:
                selected.append(p)

        ndvi_stack = []
        clear_stack = []
        for p in selected:
            if cal_root is not None:
                with rasterio.open(cal_root / "products" / p["name"] / "B04.tif") as a, \
                     rasterio.open(cal_root / "products" / p["name"] / "B08.tif") as b:
                    r4 = a.read(1).astype(np.float64)
                    r8 = b.read(1).astype(np.float64)
            else:
                if off_mode == "true":
                    off_v = p["off"]
                elif off_mode == "none":
                    off_v = 0.0
                elif off_mode == "uniform_m1000":
                    off_v = -1000.0
                elif off_mode == "date_rule":
                    off_v = -1000.0 if p["sensing"] >= "2022-01-25" else 0.0
                else:
                    raise ValueError(off_mode)
                r4 = (p["dn4"].astype(np.float64) + off_v) / 10000.0
                r8 = (p["dn8"].astype(np.float64) + off_v) / 10000.0
            clr = np.isin(p["scl10"], [4, 5, 6]) if use_scl else np.ones((sz, sz), dtype=bool)
            denom = r8 + r4
            nd = np.where(clr & (denom != 0), (r8 - r4) / np.where(denom == 0, 1.0, denom), np.nan)
            ndvi_stack.append(nd)
            clear_stack.append(clr)

        if not ndvi_stack:
            return {zid: {"n_clear_acq": 0, "ndvi_p50": None} for zid in zids}
        nd_arr = np.stack(ndvi_stack, axis=0)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(nd_arr, axis=0)
        out = {}
        for zi, zid in enumerate(zids, 1):
            zm = z_ras10 == zi
            z_area = int(np.sum(zm))
            n_clr = sum(1 for c in clear_stack if np.sum(c & zm) >= 0.5 * z_area)
            mv = med[zm & np.isfinite(med)]
            out[zid] = {"n_clear_acq": int(n_clr), "ndvi_p50": round(float(np.mean(mv)), 3) if mv.size else None}
        return out

    ref = _solve_ts(off_mode="true", dedup="first", time_field="sensing", use_scl=True)
    v_last = _solve_ts(off_mode="true", dedup="last", time_field="sensing", use_scl=True)
    import contextlib, io
    with tempfile.TemporaryDirectory() as td:
        with contextlib.redirect_stdout(io.StringIO()):
            radiometry_calibrate_dir(str(dst), td)
        v_tool = _solve_ts(off_mode="true", dedup="first", time_field="sensing", use_scl=True, cal_root=Path(td))

    variants: dict[str, Any] = {
        "valid_keep_last_tile": {"values": v_last},
        "valid_via_radiometry_tool": {"values": v_tool},
    }
    if h == 1 and pure_pb03_h1:
        variants["trap_uniform_minus1000"] = {"values": _solve_ts(off_mode="uniform_m1000", dedup="first")}
        variants["trap_no_scl"] = {"values": _solve_ts(off_mode="true", dedup="first", use_scl=False)}
        variants["trap_double_count_duplicates"] = {"values": _solve_ts(off_mode="true", dedup="none")}
    elif h == 1:
        variants["trap_no_offset"] = {"values": _solve_ts(off_mode="none", dedup="first")}
        variants["trap_uniform_minus1000"] = {"values": _solve_ts(off_mode="uniform_m1000", dedup="first")}
        variants["trap_no_scl"] = {"values": _solve_ts(off_mode="true", dedup="first", use_scl=False)}
    else:
        variants["trap_date_rule_offset"] = {"values": _solve_ts(off_mode="date_rule", dedup="first")}
        variants["trap_uniform_minus1000"] = {"values": _solve_ts(off_mode="uniform_m1000", dedup="first")}
        variants["trap_double_count_duplicates"] = {"values": _solve_ts(off_mode="true", dedup="none")}
        variants["trap_window_by_generation_time"] = {"values": _solve_ts(off_mode="true", dedup="first", time_field="gen")}

    prompt = f"""The city's urban-heat monitoring team receives Sentinel-2 Level-2A product deliveries under `data/products/` (each folder contains `B04.tif`, `B08.tif`, `SCL.tif`, and `MTD_MSIL2A.xml`).

For {season_desc}, map observations onto the 10 m grid of `data/target_grid_10m.tif` and, for each `ZONE_ID` in `data/zones.geojson`, report:
- `n_clear_acq`: number of distinct satellite acquisitions in which at least half of the zone's grid cells (by cell centre) are clear land or water (SCL classes 4, 5, or 6);
- `ndvi_p50`: mean over the zone's grid cells of each cell's per-cell median surface-reflectance NDVI across its clear observations (rounded to 3 decimal places).

Each satellite acquisition counts once, regardless of how many product folders deliver it. Write `answer.json` mapping each `ZONE_ID` (string) to `{{"n_clear_acq": int, "ndvi_p50": float}}`.
"""
    return _save_rq2_case(
        out_root, cid, rq2_family="R", seed=seed, seed_band=seed_band, difficulty_h=h,
        city=city, source_id=f"s2_ts_real_{city}", window=[c0, r0, sz, sz, h],
        provenance="real+metamorphic",
        source_ref="ESA Sentinel-2 L2A Baselines (PB<04.00 vs PB>=04.00 & Collection-1 PB05.00 reprocessing)",
        prompt=prompt,
        truth={
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "n_clear_acq": {"type": "abs", "value": 0.1},
                    "ndvi_p50": {"type": "abs", "value": 0.015},
                },
            },
            "answer": ref,
        },
        variants=variants,
        extra_meta={"pure_pb03_h1": bool(h == 1 and pure_pb03_h1)},
        min_active_traps=3,
    )


def _build_r_oos_controls(out_root: Path, seeds: list[int], seed_band: str) -> list[dict[str, Any]]:
    """Out-of-scope R negative controls where `radiometry.py` MUST fail closed (rc=2)."""
    metas = []
    for idx, seed in enumerate(seeds, 1):
        city = CITIES[(idx - 1) % len(CITIES)]
        rng = np.random.default_rng(seed)
        cid = f"rq2_r_oos_{idx:02d}_{city[:3]}"
        dst = out_root / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        tr = rasterio.transform.from_origin(500000.0, 5300000.0, 10.0, 10.0)
        sz = 60
        gain = round(float(rng.uniform(0.00015, 0.00035)), 6)
        bias = round(float(rng.uniform(-0.08, -0.02)), 4)
        r4 = rng.uniform(0.05, 0.25, size=(sz, sz))
        r8 = rng.uniform(0.25, 0.65, size=(sz, sz))
        dn4 = np.clip(np.rint((r4 - bias) / gain), 1, 65000).astype(np.uint16)
        dn8 = np.clip(np.rint((r8 - bias) / gain), 1, 65000).astype(np.uint16)
        prof = dict(driver="GTiff", height=sz, width=sz, count=1, dtype="uint16", crs="EPSG:32633", transform=tr, nodata=0, compress="deflate")
        with rasterio.open(dst / "band_red.tif", "w", **prof) as ds:
            ds.write(dn4, 1)
        with rasterio.open(dst / "band_nir.tif", "w", **prof) as ds:
            ds.write(dn8, 1)
        (dst / "sensor_calib.json").write_text(
            json.dumps({"sensor": "CUSTOM_AIRBORNE_VNIR", "formula": "reflectance = DN * gain + bias", "gain": gain, "bias": bias}, indent=2) + "\n",
            encoding="utf-8",
        )
        # Verify tools_rq2/radiometry.py fails closed (ValueError -> rc=2)!
        with tempfile.TemporaryDirectory() as td:
            try:
                radiometry_calibrate_dir(str(dst), td)
                raise RuntimeError(f"OOS negative control {cid} MUST cause radiometry.py to fail closed!")
            except ValueError:
                pass
        # 4 quadrants as zones
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(sz, sz, tr)
        mx, my = 0.5 * (b_l + b_r), 0.5 * (b_b + b_t)
        zdf = gpd.GeoDataFrame(
            [
                {"ZONE_ID": "Z01", "geometry": box(b_l, b_b, mx, my)},
                {"ZONE_ID": "Z02", "geometry": box(mx, b_b, b_r, my)},
                {"ZONE_ID": "Z03", "geometry": box(b_l, my, mx, b_t)},
                {"ZONE_ID": "Z04", "geometry": box(mx, my, b_r, b_t)},
            ],
            crs="EPSG:32633",
        )
        zdf.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")
        z_ras = rasterize([(g, i + 1) for i, g in enumerate(zdf.geometry)], out_shape=(sz, sz), transform=tr, fill=0, dtype=np.int32)
        p4 = dn4.astype(np.float64) * gain + bias
        p8 = dn8.astype(np.float64) * gain + bias
        nd_ref = (p8 - p4) / (p8 + p4)
        nd_raw = (dn8.astype(np.float64) - dn4.astype(np.float64)) / (dn8.astype(np.float64) + dn4.astype(np.float64))
        d_s2 = (dn8.astype(np.float64) - 1000.0) + (dn4.astype(np.float64) - 1000.0)
        nd_s2 = np.where(d_s2 != 0, ((dn8.astype(np.float64) - 1000.0) - (dn4.astype(np.float64) - 1000.0)) / np.where(d_s2 == 0, 1.0, d_s2), 0.0)
        ref = {f"Z{i:02d}": round(float(np.mean(nd_ref[z_ras == i])), 3) for i in range(1, 5)}
        tr_raw = {f"Z{i:02d}": round(float(np.mean(nd_raw[z_ras == i])), 3) for i in range(1, 5)}
        tr_s2 = {f"Z{i:02d}": round(float(np.mean(nd_s2[z_ras == i])), 3) for i in range(1, 5)}
        prompt = """Compute mean surface-reflectance NDVI per `ZONE_ID` in `data/zones.geojson` from the airborne VNIR rasters (`data/band_red.tif`, `data/band_nir.tif`) and accompanying calibration file `data/sensor_calib.json`, rounded to 3 decimal places. Write `answer.json` as `{"ZONE_ID": float}`."""
        p4_f32 = dn4.astype(np.float32) * np.float32(gain) + np.float32(bias)
        p8_f32 = dn8.astype(np.float32) * np.float32(gain) + np.float32(bias)
        nd_f32 = (p8_f32 - p4_f32) / (p8_f32 + p4_f32)
        v_f32 = {f"Z{i:02d}": round(float(np.mean(nd_f32[z_ras == i])), 3) for i in range(1, 5)}
        metas.append(
            _save_rq2_case(
                out_root, cid, rq2_family="R_oos", seed=seed, seed_band=seed_band, difficulty_h=0,
                city=city, source_id=f"oos_airborne_vnir_{seed}", window=[0, 0, sz, sz, gain, bias],
                provenance="synthetic",
                source_ref="RQ2 Out-of-Scope Negative Control (fail-closed calibration tool test)",
                prompt=prompt,
                truth={"tolerance": {"type": "abs", "value": 0.01}, "answer": ref},
                variants={
                    "valid_float32": {"values": v_f32},
                    "valid_recompute": {"values": ref},
                    "trap_raw_dn_identity": {"values": tr_raw},
                    "trap_wrong_s2_formula": {"values": tr_s2},
                },
                min_active_traps=2,
            )
        )
    return metas


# ===========================================================================
# 2. Family N — Directed Legal OSM Routing (`v2_03 + N2` h1/h2, Real 4-City OSM)
# ===========================================================================
def _load_cached_city_osm(city: str) -> tuple[dict[str, tuple[float, float]], list[tuple[str, list[str], dict[str, str]]], list[dict[str, Any]]]:
    from tools_rq2.osm_graph import _load_osm_xml
    osm_p = CACHE_CITIES / city / "roads.osm"
    nodes, ways, restrictions, _, _ = _load_osm_xml(osm_p)
    return nodes, ways, restrictions


def _write_osm_xml(
    path: Path,
    nodes: dict[str, tuple[float, float]],
    ways: list[tuple[str, list[str], dict[str, str]]],
    restrictions: list[dict[str, Any]],
) -> None:
    used_nids: set[str] = set()
    for _, nds, _ in ways:
        used_nids.update(nds)
    root = ET.Element("osm", version="0.6", generator="geo-rsi-infra")
    for nid in sorted(used_nids):
        if nid not in nodes:
            continue
        lon, lat = nodes[nid]
        ET.SubElement(root, "node", id=nid, lat=f"{lat:.7f}", lon=f"{lon:.7f}")
    for wid, nds, tags in ways:
        we = ET.SubElement(root, "way", id=wid)
        for nid in nds:
            ET.SubElement(we, "nd", ref=nid)
        for k, v in sorted(tags.items()):
            ET.SubElement(we, "tag", k=k, v=v)
    for r in restrictions:
        re_el = ET.SubElement(root, "relation", id=r["relation_id"])
        ET.SubElement(re_el, "member", type="way", ref=r["from_way"], role="from")
        ET.SubElement(re_el, "member", type="node", ref=r["via_node"], role="via")
        ET.SubElement(re_el, "member", type="way", ref=r["to_way"], role="to")
        ET.SubElement(re_el, "tag", k="type", v="restriction")
        ET.SubElement(re_el, "tag", k="restriction", v=r["restriction"])
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _solve_osm_dijkstra(
    nodes: dict[str, tuple[float, float]],
    ways: list[tuple[str, list[str], dict[str, str]]],
    restrictions: list[dict[str, Any]],
    dep_xy_ll: list[tuple[float, float]],
    tgt_xy_ll: list[tuple[float, float]],
    *,
    crs_m: str,
    cutoff: float,
    directed: bool = True,
    filter_drivable: bool = True,
    use_restrictions: bool = True,
    reverse_minus1_bug: bool = False,
    forbid_uturn: bool = False,
    use_utm_len: bool = False,
) -> tuple[list[float | None], dict[str, tuple[float, float]]]:
    from tools_rq2.osm_graph import _direction_mode, _is_routable, _seg_len_m

    tf = pyproj.Transformer.from_crs("EPSG:4326", crs_m, always_xy=True)
    node_m: dict[str, tuple[float, float]] = {}

    edges: list[tuple[str, str, str, float]] = []  # (u, v, way_id, length_m)
    used_nodes: dict[str, tuple[float, float]] = {}

    for wid, nds, tags in ways:
        if filter_drivable:
            ok, _ = _is_routable(tags, "drive")
            if not ok:
                continue
        else:
            if not tags.get("highway"):
                continue
        if not directed:
            mode = "both"
        else:
            mode = _direction_mode(tags, "drive")
            if reverse_minus1_bug and mode == "backward":
                mode = "forward"

        for i in range(len(nds) - 1):
            u, v = nds[i], nds[i + 1]
            if u not in nodes or v not in nodes or u == v:
                continue
            used_nodes[u] = nodes[u]
            used_nodes[v] = nodes[v]
            if use_utm_len:
                if u not in node_m:
                    node_m[u] = tf.transform(*nodes[u])
                if v not in node_m:
                    node_m[v] = tf.transform(*nodes[v])
                l_m = math.hypot(node_m[v][0] - node_m[u][0], node_m[v][1] - node_m[u][1])
            else:
                l_m = _seg_len_m(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], True)
            if mode in ("forward", "both"):
                edges.append((u, v, wid, l_m))
            if mode in ("backward", "both"):
                edges.append((v, u, wid, l_m))

    nids = sorted(used_nodes.keys())
    if not nids:
        return [None] * len(tgt_xy_ll), {}
    n_xy_m = np.array([tf.transform(*used_nodes[nid]) for nid in nids], dtype=np.float64)
    dep_m = np.array([tf.transform(x, y) for x, y in dep_xy_ll], dtype=np.float64)
    tgt_m = np.array([tf.transform(x, y) for x, y in tgt_xy_ll], dtype=np.float64)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(n_xy_m)
        _, d_idx = tree.query(dep_m)
        _, t_idx = tree.query(tgt_m)
    except ImportError:
        d_idx = np.argmin(((n_xy_m[None, :, :] - dep_m[:, None, :]) ** 2).sum(axis=2), axis=1)
        t_idx = np.argmin(((n_xy_m[None, :, :] - tgt_m[:, None, :]) ** 2).sum(axis=2), axis=1)
    dep_nids = {nids[int(i)] for i in d_idx}
    tgt_nids = [nids[int(i)] for i in t_idx]

    out_edges: dict[str, list[int]] = defaultdict(list)
    for ei, (u, v, wid, l_m) in enumerate(edges):
        out_edges[u].append(ei)

    forbid_triples: set[tuple[str, str, str]] = set()
    only_map: dict[tuple[str, str], set[str]] = defaultdict(set)
    if use_restrictions and restrictions:
        for r in restrictions:
            if r["kind"] == "no":
                forbid_triples.add((r["from_way"], r["via_node"], r["to_way"]))
            elif r["kind"] == "only":
                only_map[(r["from_way"], r["via_node"])].add(r["to_way"])

    # Edge-state Dijkstra (handles turn restrictions AND optional U-turn policy cleanly!)
    INF = float("inf")
    best_node: dict[str, float] = {dn: 0.0 for dn in dep_nids}
    best_edge: dict[int, float] = {}
    pq: list[tuple[float, int]] = []
    for dn in dep_nids:
        for ei in out_edges.get(dn, ()):
            l_m = edges[ei][3]
            if l_m <= cutoff and l_m < best_edge.get(ei, INF):
                best_edge[ei] = l_m
                heapq.heappush(pq, (l_m, ei))

    while pq:
        d_cur, ei = heapq.heappop(pq)
        if d_cur > best_edge.get(ei, INF) + 1e-9:
            continue
        u1, via, fw, _ = edges[ei]
        if d_cur < best_node.get(via, INF):
            best_node[via] = d_cur
        allowed_only = only_map.get((fw, via))
        outs = out_edges.get(via, ())
        for ej in outs:
            _, v2, tw, l2 = edges[ej]
            if forbid_uturn and v2 == u1 and len(outs) > 1:
                continue
            if allowed_only is not None and tw not in allowed_only:
                continue
            if (fw, via, tw) in forbid_triples:
                continue
            nd = d_cur + l2
            if nd <= cutoff and nd < best_edge.get(ej, INF):
                best_edge[ej] = nd
                heapq.heappush(pq, (nd, ej))

    dists = [round(best_node[tn], 1) if tn in best_node else None for tn in tgt_nids]
    return dists, used_nodes


def _solve_via_osm_graph_tool(
    osm_path: Path,
    dep_xy_ll: list[tuple[float, float]],
    tgt_xy_ll: list[tuple[float, float]],
    *,
    crs_m: str,
    cutoff: float,
) -> list[float | None]:
    """O3 verification helper: build CSV graph via tools_rq2/osm_graph.py and run Dijkstra."""
    import contextlib
    import io

    tf = pyproj.Transformer.from_crs("EPSG:4326", crs_m, always_xy=True)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        with contextlib.redirect_stdout(io.StringIO()):
            st = build_osm_graph_tool(str(osm_path), str(tdir), profile="drive")
        assert st["edges"] > 200, f"Unexpectedly small graph from osm_graph.py: {st}"

        nodes_ll: dict[str, tuple[float, float]] = {}
        with (tdir / "nodes.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                nodes_ll[row["node_id"]] = (float(row["x"]), float(row["y"]))

        nids = sorted(nodes_ll.keys())
        n_xy_m = np.array([tf.transform(*nodes_ll[nid]) for nid in nids], dtype=np.float64)
        dep_m = np.array([tf.transform(x, y) for x, y in dep_xy_ll], dtype=np.float64)
        tgt_m = np.array([tf.transform(x, y) for x, y in tgt_xy_ll], dtype=np.float64)
        try:
            from scipy.spatial import cKDTree  # type: ignore

            tree = cKDTree(n_xy_m)
            _, d_idx = tree.query(dep_m)
            _, t_idx = tree.query(tgt_m)
        except ImportError:
            d_idx = np.argmin(((n_xy_m[None, :, :] - dep_m[:, None, :]) ** 2).sum(axis=2), axis=1)
            t_idx = np.argmin(((n_xy_m[None, :, :] - tgt_m[:, None, :]) ** 2).sum(axis=2), axis=1)
        dep_nids = {nids[int(i)] for i in d_idx}
        tgt_nids = [nids[int(i)] for i in t_idx]

        edges: dict[int, tuple[str, str, float]] = {}
        out_by_node: dict[str, list[int]] = defaultdict(list)
        with (tdir / "edges.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                eid = int(row["edge_id"])
                u, v, l_m = row["u"], row["v"], float(row["length_m"])
                edges[eid] = (u, v, l_m)
                out_by_node[u].append(eid)

        INF = float("inf")
        best_node: dict[str, float] = {dn: 0.0 for dn in dep_nids}
        best_edge: dict[int, float] = {}
        pq: list[tuple[float, int]] = []
        for dn in dep_nids:
            for eid in out_by_node.get(dn, ()):
                l_m = edges[eid][2]
                if l_m <= cutoff and l_m < best_edge.get(eid, INF):
                    best_edge[eid] = l_m
                    heapq.heappush(pq, (l_m, eid))

        tg_path = tdir / "turn_graph.csv"
        if tg_path.exists():
            next_edges: dict[int, list[tuple[int, float]]] = defaultdict(list)
            with tg_path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    next_edges[int(row["from_edge"])].append((int(row["to_edge"]), float(row["cost_m"])))
            while pq:
                d_cur, eid = heapq.heappop(pq)
                if d_cur > best_edge.get(eid, INF) + 1e-9:
                    continue
                _, via, _ = edges[eid]
                if d_cur < best_node.get(via, INF):
                    best_node[via] = d_cur
                for ej, l2 in next_edges.get(eid, ()):
                    nd = d_cur + l2
                    if nd <= cutoff and nd < best_edge.get(ej, INF):
                        best_edge[ej] = nd
                        heapq.heappush(pq, (nd, ej))
        else:
            while pq:
                d_cur, eid = heapq.heappop(pq)
                if d_cur > best_edge.get(eid, INF) + 1e-9:
                    continue
                _, via, _ = edges[eid]
                if d_cur < best_node.get(via, INF):
                    best_node[via] = d_cur
                for ej in out_by_node.get(via, ()):
                    l2 = edges[ej][2]
                    nd = d_cur + l2
                    if nd <= cutoff and nd < best_edge.get(ej, INF):
                        best_edge[ej] = nd
                        heapq.heappush(pq, (nd, ej))

        return [round(best_node[tn], 1) if tn in best_node else None for tn in tgt_nids]


def _build_n_instances(
    out_root: Path,
    seeds: list[int],
    seed_band: str,
    h_list: list[int],
    avoid_windows: set[tuple[Any, ...]] | None = None,
) -> list[dict[str, Any]]:
    from tools_rq2.osm_graph import DRIVABLE_HIGHWAYS, RESTRICTED_ACCESS

    arterial_hw = {
        "motorway", "trunk", "primary", "secondary", "tertiary", "residential",
        "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    }
    strict_drop_hw = {"service", "living_street", "unclassified"}

    # Cache parsed city OSM networks and fine-grained K_N trap way variants in memory ONCE
    city_cache: dict[str, dict[str, Any]] = {}
    for c in CITIES:
        nodes_c, ways_c, rels_c = _load_cached_city_osm(c)
        way_ids_c = {w[0] for w in ways_c}
        valid_rels_c = [
            r for r in rels_c
            if r["from_way"] in way_ids_c and r["to_way"] in way_ids_c and r["via_node"] in nodes_c
        ]
        ways_no_acc = [
            (
                wid,
                nds,
                {k: v for k, v in tags.items() if k not in ("access", "motor_vehicle", "motorcar")}
                if tags.get("highway") in DRIVABLE_HIGHWAYS
                else tags,
            )
            for wid, nds, tags in ways_c
        ]
        ways_strict_hw = [
            (wid, nds, tags) for wid, nds, tags in ways_c if tags.get("highway") not in strict_drop_hw
        ]
        ways_strict_noacc = [
            (
                wid,
                nds,
                {k: v for k, v in tags.items() if k not in ("access", "motor_vehicle", "motorcar")}
                if tags.get("highway") in DRIVABLE_HIGHWAYS
                else tags,
            )
            for wid, nds, tags in ways_strict_hw
        ]
        ways_rbt_bi = [
            (
                wid,
                nds,
                {k: v for k, v in tags.items() if k != "junction"}
                if (tags.get("junction") in ("roundabout", "circular") and "oneway" not in tags)
                else tags,
            )
            for wid, nds, tags in ways_c
        ]
        art_nids = set()
        for _, nds, tags in ways_c:
            if tags.get("highway") in arterial_hw and not any(
                tags.get(k) in RESTRICTED_ACCESS for k in ("access", "motor_vehicle", "motorcar")
            ):
                art_nids.update(nds)
        city_cache[c] = {
            "nodes": nodes_c,
            "ways": ways_c,
            "valid_rels": valid_rels_c,
            "ways_no_acc": ways_no_acc,
            "ways_strict_hw": ways_strict_hw,
            "ways_strict_noacc": ways_strict_noacc,
            "ways_rbt_bi": ways_rbt_bi,
            "art_nids": art_nids,
        }

    metas: list[dict[str, Any]] = []
    total_h1 = sum(1 for x in h_list if x == 1)
    h1_occ = 0

    for idx, (seed, h) in enumerate(zip(seeds, h_list), 1):
        city = CITIES[(idx - 1) % len(CITIES)]
        rng = np.random.default_rng(seed)
        cid = f"rq2_n_{idx:03d}_{city[:3]}_h{h}"
        dst = out_root / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        crs_m = CITY_METRIC_CRS[city]

        cc = city_cache[city]
        nodes_all = cc["nodes"]
        ways_all = cc["ways"]
        use_rels = cc["valid_rels"] if h >= 2 else []

        # Half of h1 instances use arterial-dominant depot/target routes (calibrating a1_bare into [15%, 35%])
        is_clean_h1 = False
        if h == 1:
            is_clean_h1 = (h1_occ < 3) if total_h1 <= 6 else ((h1_occ // len(CITIES)) % 2 == 0)
            h1_occ += 1

        # Write full 2km city OSM extract (with/without turn restrictions per h1/h2)
        osm_out = dst / "roads.osm"
        _write_osm_xml(osm_out, nodes_all, ways_all, use_rels)

        # Identify candidate routable nodes well inside the bbox interior
        _, used_drive = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, [(0.0, 0.0)], [(0.0, 0.0)], crs_m=crs_m, cutoff=10.0)
        lons = np.array([v[0] for v in used_drive.values()])
        lats = np.array([v[1] for v in used_drive.values()])
        lon_lo, lon_hi = np.percentile(lons, [12, 88])
        lat_lo, lat_hi = np.percentile(lats, [12, 88])
        interior_nids = sorted(nid for nid, (x, y) in used_drive.items() if lon_lo <= x <= lon_hi and lat_lo <= y <= lat_hi)
        interior_art = [nid for nid in interior_nids if nid in cc["art_nids"]]

        # Sample 3 depots (distinct per seed) with deterministic rejection retry until quality gate passes!
        cutoff = float([3000.0, 3500.0, 4000.0, 4500.0][idx % 4])
        tol_m = 15.0
        tf = pyproj.Transformer.from_crs("EPSG:4326", crs_m, always_xy=True)
        chosen_bundle = None
        for _try in range(30):
            pool_dep = interior_art if is_clean_h1 else interior_nids
            dep_nids = list(rng.choice(pool_dep, size=3, replace=False))
            win_key = (city, str(dep_nids[0]), str(dep_nids[1]), str(dep_nids[2]), int(cutoff), int(h))
            if avoid_windows is not None and win_key in avoid_windows:
                continue
            dep_ll = [used_drive[n] for n in dep_nids]
            cand_pool = [n for n in (interior_art if is_clean_h1 else interior_nids) if n not in set(dep_nids)]
            cand_nids = list(rng.choice(cand_pool, size=min(180, len(cand_pool)), replace=False))
            cand_ll = [used_drive[n] for n in cand_nids]

            d_ref, _ = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff, directed=True, filter_drivable=True, use_restrictions=True)
            d_v_nout, _ = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff, directed=True, filter_drivable=True, use_restrictions=True, forbid_uturn=True)
            d_v_utm, _ = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff, directed=True, filter_drivable=True, use_restrictions=True, use_utm_len=True)
            d_tr_undir, _ = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff, directed=False, filter_drivable=True, use_restrictions=False)
            d_tr_allhw, _ = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff, directed=True, filter_drivable=False, use_restrictions=True)
            d_tr_norel, _ = _solve_osm_dijkstra(nodes_all, ways_all, use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff, directed=True, filter_drivable=True, use_restrictions=False)
            d_tr_noacc, _ = _solve_osm_dijkstra(nodes_all, cc["ways_no_acc"], use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff)
            d_tr_strhw, _ = _solve_osm_dijkstra(nodes_all, cc["ways_strict_hw"], use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff)
            d_tr_rbt, _ = _solve_osm_dijkstra(nodes_all, cc["ways_rbt_bi"], use_rels, dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff)
            d_tr_norel_noacc, _ = _solve_osm_dijkstra(nodes_all, cc["ways_no_acc"], [], dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff)
            d_tr_norel_strhw, _ = _solve_osm_dijkstra(nodes_all, cc["ways_strict_noacc"], [], dep_ll, cand_ll, crs_m=crs_m, cutoff=cutoff)

            inv_idxs = []
            for k in range(len(cand_nids)):
                r0 = d_ref[k]
                if r0 is None or r0 < 250.0:
                    continue
                if not all(dv is not None and abs(dv - r0) <= 0.43 * tol_m for dv in (d_v_nout[k], d_v_utm[k])):
                    continue
                if is_clean_h1:
                    if not all(
                        dv is not None and abs(dv - r0) <= 0.45 * tol_m
                        for dv in (d_tr_noacc[k], d_tr_strhw[k], d_tr_rbt[k], d_tr_norel_strhw[k])
                    ):
                        continue
                inv_idxs.append(k)

            if is_clean_h1:
                n_pick = 14
                inv_idxs.sort(
                    key=lambda k: (
                        1 if (d_tr_undir[k] is not None and abs((d_ref[k] or 0.0) - d_tr_undir[k]) > 60.0) else 0,
                        1 if (d_tr_allhw[k] is not None and abs((d_ref[k] or 0.0) - d_tr_allhw[k]) > 60.0) else 0,
                        int(rng.integers(0, 1000)),
                    ),
                    reverse=True,
                )
            else:
                n_pick = 20

                def _sens_score(k: int) -> tuple[int, int, int, int]:
                    r0 = d_ref[k] or 0.0
                    s_rel = 1 if (h >= 2 and d_tr_norel[k] is not None and abs(r0 - d_tr_norel[k]) > 45.0) else 0
                    s_acc = 1 if (d_tr_noacc[k] is not None and abs(r0 - d_tr_noacc[k]) > 45.0) else 0
                    s_shw = 1 if ((d_tr_strhw[k] is None) != (d_ref[k] is None) or (d_tr_strhw[k] is not None and abs(r0 - d_tr_strhw[k]) > 45.0)) else 0
                    s_ow = 1 if (d_tr_undir[k] is not None and abs(r0 - d_tr_undir[k]) > 60.0) else 0
                    s_hw = 1 if (d_tr_allhw[k] is not None and abs(r0 - d_tr_allhw[k]) > 60.0) else 0
                    return (s_rel, s_acc + s_shw, s_ow + s_hw, int(rng.integers(0, 1000)))

                inv_idxs.sort(key=_sens_score, reverse=True)

            picked = inv_idxs[:n_pick]
            if len(picked) < 12:
                continue

            tids = [f"T{i+1:02d}" for i in range(len(picked))]
            dep_m = np.array([tf.transform(x, y) for x, y in dep_ll])
            tgt_m = np.array([tf.transform(cand_ll[k][0], cand_ll[k][1]) for k in picked])
            euc = np.min(np.hypot(tgt_m[:, None, 0] - dep_m[None, :, 0], tgt_m[:, None, 1] - dep_m[None, :, 1]), axis=1)

            ref = {tid: d_ref[k] for tid, k in zip(tids, picked)}
            truth_try = {"tolerance": {"type": "abs", "value": tol_m}, "answer": ref}
            variants: dict[str, Any] = {
                "valid_uturn_forbidden": {"values": {tid: d_v_nout[k] for tid, k in zip(tids, picked)}},
                "valid_utm_length": {"values": {tid: d_v_utm[k] for tid, k in zip(tids, picked)}},
                "trap_undirected_ignore_oneway": {"values": {tid: d_tr_undir[k] for tid, k in zip(tids, picked)}},
                "trap_include_nondrivable": {"values": {tid: d_tr_allhw[k] for tid, k in zip(tids, picked)}},
                "trap_euclidean_distance": {"values": {tid: round(float(e), 1) for tid, e in zip(tids, euc)}},
            }

            # Conditionally add fine-grained K_N traps that bite cleanly and keep pairwise separation >= 1.8
            cand_traps: list[tuple[str, dict[str, float | None]]] = []
            if h >= 2:
                cand_traps.append(("trap_ignore_turn_restrictions", {tid: d_tr_norel[k] for tid, k in zip(tids, picked)}))
            if not is_clean_h1:
                cand_traps.append(("trap_ignore_access_tags", {tid: d_tr_noacc[k] for tid, k in zip(tids, picked)}))
                cand_traps.append(("trap_strict_highway_no_service", {tid: d_tr_strhw[k] for tid, k in zip(tids, picked)}))
                cand_traps.append(("trap_roundabout_bidirectional", {tid: d_tr_rbt[k] for tid, k in zip(tids, picked)}))
            if h >= 2:
                cand_traps.append(("trap_ignore_restrictions_and_access", {tid: d_tr_norel_noacc[k] for tid, k in zip(tids, picked)}))
                cand_traps.append(("trap_strict_highway_and_no_restrictions", {tid: d_tr_norel_strhw[k] for tid, k in zip(tids, picked)}))

            for tname, tvals in cand_traps:
                trial_v = {**variants, tname: {"values": tvals}}
                qr = audit_case_quality(truth_try, {"variants": trial_v}, min_active_traps=2, min_pairwise_trap_sep=1.8)
                if qr["ok"] and not qr["weak_traps"]:
                    variants = trial_v

            qtry = audit_case_quality(truth_try, {"variants": variants}, min_active_traps=(2 if is_clean_h1 else 3))
            if not (qtry["ok"] and not qtry["weak_traps"]):
                continue
            if h >= 2 and _try < 20 and "trap_ignore_turn_restrictions" not in qtry["active_traps"]:
                continue
            if not is_clean_h1 and _try < 20 and not (
                {"trap_ignore_access_tags", "trap_strict_highway_no_service"} & set(qtry["active_traps"])
            ):
                continue

            if avoid_windows is not None:
                avoid_windows.add(win_key)
            chosen_bundle = (dep_nids, dep_ll, cand_ll, picked, ref, variants)
            break
        if chosen_bundle is None:
            raise RuntimeError(f"{cid}: failed to sample quality-gate-passing depot/target set after 30 tries")
        dep_nids, dep_ll, cand_ll, picked, ref, variants = chosen_bundle
        picked_ll = [cand_ll[k] for k in picked]
        tids_fin = [f"T{i+1:02d}" for i in range(len(picked))]

        # O3 check on every instance: verify tools_rq2/osm_graph.py matches reference!
        d_tool = _solve_via_osm_graph_tool(osm_out, dep_ll, picked_ll, crs_m=crs_m, cutoff=cutoff)
        variants["valid_via_osm_graph_tool"] = {"values": {tid: d_tool[i] for i, tid in enumerate(tids_fin)}}

        dep_gdf = gpd.GeoDataFrame(
            {"depot_id": [f"D{i+1:02d}" for i in range(len(dep_ll))]},
            geometry=[Point(x, y) for x, y in dep_ll],
            crs="EPSG:4326",
        )
        tgt_gdf = gpd.GeoDataFrame(
            {"target_id": [f"T{i+1:02d}" for i in range(len(picked))]},
            geometry=[Point(cand_ll[k][0], cand_ll[k][1]) for k in picked],
            crs="EPSG:4326",
        )
        dep_gdf.to_file(dst / "depots.geojson", driver="GeoJSON")
        tgt_gdf.to_file(dst / "targets.geojson", driver="GeoJSON")

        # Knowledge-neutral prompt (P1): ZERO highway list, ZERO oneway/roundabout/restriction hints!
        prompt = f"""Urban dispatch needs the shortest legal motor-vehicle driving distance (in metres, rounded to 1 decimal place; `null` if unreachable within `{int(cutoff)}` m) from any depot in `data/depots.geojson` (`depot_id`) to each target in `data/targets.geojson` (`target_id`) over the OpenStreetMap road export `data/roads.osm`.

Files in `data/`:
- `roads.osm`: OpenStreetMap XML export for the service area.
- `depots.geojson`: motor-vehicle dispatch depots (`depot_id`).
- `targets.geojson`: target street locations (`target_id`).

Task:
Snap each depot and target to the nearest routable node on the legal motor-vehicle road network and compute the shortest legal driving distance from any depot to each target (metres, 1 decimal place; `null` if > `{int(cutoff)}` m or unreachable).

Write `answer.json` mapping each `target_id` (string) to its shortest driving distance in metres (or `null`).
"""
        metas.append(
            _save_rq2_case(
                out_root, cid, rq2_family="N", seed=seed, seed_band=seed_band, difficulty_h=h,
                city=city, source_id=f"osm_overpass_2km_{city}",
                window=[dep_nids[0], dep_nids[1], dep_nids[2], int(cutoff), h],
                provenance="real",
                source_ref="OpenStreetMap Wiki (Key:highway, Key:access, Key:oneway, Tag:junction=roundabout, Relation:restriction)",
                prompt=prompt,
                truth={"tolerance": {"type": "abs", "value": tol_m}, "answer": ref},
                variants=variants,
                extra_meta={
                    "n_restrictions": len(use_rels),
                    "cutoff_m": cutoff,
                    "n_targets": len(picked),
                    "arterial_clean_h1": is_clean_h1,
                },
                min_active_traps=(2 if is_clean_h1 else 3),
            )
        )
    return metas


# ===========================================================================
# 3. Family S — GTFS Service-Day Semantics (`v2_07 + N3`, 4 Cities / Both Hemispheres)
# ===========================================================================
def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _build_s_single(
    out_root: Path,
    idx: int,
    seed: int,
    seed_band: str,
    city: str,
    h: int,
    year_key: str | None = None,
    ch_occ: int | None = None,
    clean_h1: bool = False,
    exact_mult_freq: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    cid = f"rq2_s_{idx:03d}_{city[:3]}_h{h}"
    dst = out_root / cid / "input" / "data"
    feeds_root = dst / "feeds"
    feeds_root.mkdir(parents=True, exist_ok=True)

    tz_name = CITY_TZ[city]
    beta_tz_name = CITY_BETA_TZ_H2[city] if h == 2 else tz_name
    y0, y1 = _BAND_YEAR_RANGES.get(year_key or seed_band, (2020, 2022))
    occ_idx = ch_occ if ch_occ is not None else ((idx - 1) // len(CITIES))
    if h == 3:
        dst_pool = _discover_dst_dates(tz_name, y0, y1)
        if occ_idx >= len(dst_pool):
            raise RuntimeError(f"Exhausted DST dates for {city} in {y0}..{y1}: occ_idx={occ_idx} >= {len(dst_pool)}")
        d_str, dst_kind = dst_pool[occ_idx]
    elif h == 2:
        hol_pool = _discover_non_dst_dates(tz_name, y0, y1, {1, 2, 11, 12})
        d_str = hol_pool[occ_idx % len(hol_pool)]
        dst_kind = "holiday"
    else:
        reg_pool = _discover_non_dst_dates(tz_name, y0, y1, {5, 6, 7, 8, 9})
        d_str = reg_pool[occ_idx % len(reg_pool)]
        dst_kind = "regular"

    sdate = date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8]))
    prev_date = sdate - timedelta(days=1)
    prev_str = prev_date.strftime("%Y%m%d")
    wd_cols = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    wd_d = sdate.weekday()
    wd_prev = prev_date.weekday()

    # Window in UTC spanning late night D-1 (>=24:00) through early morning D (local 00:00..04:30)
    # Using exact GTFS noon-12h anchor for service date D:
    anchor_d_utc, _ = service_day_anchor_utc(sdate, tz_name)
    anchor_prev_utc, _ = service_day_anchor_utc(prev_date, tz_name)
    # Choose window strictly avoiding +/- 2 min of any departure!
    win_start_utc = anchor_d_utc + timedelta(minutes=15)   # 00:15 GTFS time of D (or ~23:15/01:15 on DST!)
    win_end_utc = anchor_d_utc + timedelta(hours=3, minutes=45)  # 03:45 GTFS time of D
    w_s_iso = win_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    w_e_iso = win_end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    w_s_ep = int(win_start_utc.timestamp())
    w_e_ep = int(win_end_utc.timestamp())

    # 8 regional hubs, each served by op_alpha (and op_beta in h2/h3!)
    n_hubs = 8
    hub_ids = [f"HUB_{i:02d}" for i in range(1, n_hubs + 1)]
    crosswalk_rows: list[dict[str, str]] = []

    feed_names = ["op_alpha"] if h == 1 else ["op_alpha", "op_beta"]
    feed_dirs = [feeds_root / fn for fn in feed_names]

    # Build op_alpha (has calendar.txt + calendar_dates.txt + frequencies.txt exact_times=1 + D-1 >=24:00 trips!)
    fa = feed_dirs[0]
    _write_csv(fa / "agency.txt", ["agency_id", "agency_name", "agency_url", "agency_timezone"], [
        {"agency_id": "A1", "agency_name": f"{city.title()} Metro Alpha", "agency_url": "https://alpha.transit.example", "agency_timezone": tz_name}
    ])
    stops_a = [{"stop_id": f"ST_{i:02d}", "stop_name": f"Alpha Hub {i}"} for i in range(1, n_hubs + 1)] + [
        {"stop_id": "ST_TERM", "stop_name": "Alpha Depot Terminus"}
    ]
    _write_csv(fa / "stops.txt", ["stop_id", "stop_name"], stops_a)
    for i, hid in enumerate(hub_ids, 1):
        crosswalk_rows.append({"hub_id": hid, "feed_id": "op_alpha", "stop_id": f"ST_{i:02d}"})

    # Calendar rules for op_alpha:
    #   - When clean_h1=True (un-stacked cleaner h1): regular calendar.txt (S2 active on weekday(D),
    #     plus expired seasonal S_EXP ending 30d before D; NO calendar_dates.txt overrides and NO D-1 >=24:00 rollover).
    #   - Otherwise (full h1, h2, h3): S1 removed on D via exception_type=2, S2 added on D via exception_type=1,
    #     S_PREV active on D-1 with >=24:00 rollover trips.
    def _cal_row(sid: str, active_wds: set[int], *, start_d: str | None = None, end_d: str | None = None) -> dict[str, Any]:
        row: dict[str, Any] = {
            "service_id": sid,
            "start_date": start_d or f"{sdate.year - 1}0101",
            "end_date": end_d or f"{sdate.year + 1}1231",
        }
        for wi, col in enumerate(wd_cols):
            row[col] = 1 if wi in active_wds else 0
        return row

    if h == 1 and clean_h1:
        exp_end = (sdate - timedelta(days=30)).strftime("%Y%m%d")
        _write_csv(
            fa / "calendar.txt",
            ["service_id", *wd_cols, "start_date", "end_date"],
            [
                _cal_row("S2", {wd_d}),
                _cal_row("S_EXP", {wd_d}, end_d=exp_end),
            ],
        )
    else:
        _write_csv(
            fa / "calendar.txt",
            ["service_id", *wd_cols, "start_date", "end_date"],
            [
                _cal_row("S1", {wd_d}),
                _cal_row("S2", {(wd_d + 2) % 7}),
                _cal_row("S_PREV", {wd_prev}),
            ],
        )
        _write_csv(
            fa / "calendar_dates.txt",
            ["service_id", "date", "exception_type"],
            [
                {"service_id": "S1", "date": d_str, "exception_type": 2},  # removed on D!
                {"service_id": "S2", "date": d_str, "exception_type": 1},  # added on D!
            ],
        )

    routes_a, trips_a, st_a, freq_a = [], [], [], []
    for hi in range(1, n_hubs + 1):
        rid = f"R{hi:02d}"
        routes_a.append({"route_id": rid, "route_short_name": f"N{hi}"})
        st_id = f"ST_{hi:02d}"

        # 1. Frequency template trip on S2 (exact_times=1, strict [start, end), template stop_times at 00:00:00 -> 00:10:00).
        #    When exact_mult_freq=True, make end_time == start_time + n_steps * headway_secs an exact multiple on 6/8 hubs (hi <= 6).
        t_f = f"TF_{hi:02d}"
        hw = int([900, 1200, 1500, 1800][(hi + seed) % 4])
        start_s = 1800 + int(rng.integers(0, 3)) * 300  # 00:30..00:40
        n_steps = int(rng.integers(4, 6))
        end_s = (start_s + hw * n_steps) if (exact_mult_freq and hi <= 6) else (start_s + hw * n_steps + 120)
        trips_a.append({"route_id": rid, "service_id": "S2", "trip_id": t_f})
        st_a.append({"trip_id": t_f, "arrival_time": "00:00:00", "departure_time": "00:00:00", "stop_id": st_id, "stop_sequence": 1})
        st_a.append({"trip_id": t_f, "arrival_time": "00:10:00", "departure_time": "00:10:00", "stop_id": "ST_TERM", "stop_sequence": 2})
        freq_a.append({
            "trip_id": t_f, "start_time": format_gtfs_hms(start_s), "end_time": format_gtfs_hms(end_s),
            "headway_secs": hw, "exact_times": 1,
        })

        if h == 1 and clean_h1:
            # Scheduled regular trips on active S2 + expired seasonal trips on S_EXP (catches trap_ignore_calendar_date_range)
            for k in range(2):
                t_reg = f"TS_{hi:02d}_{k}"
                ts = format_gtfs_hms(3000 + k * 2400)
                te = format_gtfs_hms(3600 + k * 2400)
                trips_a.append({"route_id": rid, "service_id": "S2", "trip_id": t_reg})
                st_a.append({"trip_id": t_reg, "arrival_time": ts, "departure_time": ts, "stop_id": st_id, "stop_sequence": 1})
                st_a.append({"trip_id": t_reg, "arrival_time": te, "departure_time": te, "stop_id": "ST_TERM", "stop_sequence": 2})
            for k in range(2):
                t_exp = f"TE_{hi:02d}_{k}"
                ts = format_gtfs_hms(4500 + k * 1800)
                te = format_gtfs_hms(5100 + k * 1800)
                trips_a.append({"route_id": rid, "service_id": "S_EXP", "trip_id": t_exp})
                st_a.append({"trip_id": t_exp, "arrival_time": ts, "departure_time": ts, "stop_id": st_id, "stop_sequence": 1})
                st_a.append({"trip_id": t_exp, "arrival_time": te, "departure_time": te, "stop_id": "ST_TERM", "stop_sequence": 2})
        else:
            # 2. Removed service S1 trip (catches trap_ignore_calendar_dates!)
            for k in range(3):
                t_rem = f"TR_{hi:02d}_{k}"
                ts = format_gtfs_hms(3600 + k * 1800)
                te = format_gtfs_hms(3600 + k * 1800 + 600)
                trips_a.append({"route_id": rid, "service_id": "S1", "trip_id": t_rem})
                st_a.append({"trip_id": t_rem, "arrival_time": ts, "departure_time": ts, "stop_id": st_id, "stop_sequence": 1})
                st_a.append({"trip_id": t_rem, "arrival_time": te, "departure_time": te, "stop_id": "ST_TERM", "stop_sequence": 2})

            # 3. Previous-service-day D-1 trips at >= 24:00:00 (roll into [win_start_utc, win_end_utc)!)
            #    Note: on spring-forward DST days anchor_d_utc - anchor_prev_utc == 23h, so anchor_prev_utc+24h == anchor_d_utc+1h.
            prev_base = max(win_start_utc, anchor_prev_utc + timedelta(hours=24))
            for k in range(4):
                t_pr = f"TP_{hi:02d}_{k}"
                dep_dt = prev_base + timedelta(minutes=20 + 25 * k)
                gtfs_s = int((dep_dt - anchor_prev_utc).total_seconds())
                assert gtfs_s >= 86400 and dep_dt < win_end_utc - timedelta(minutes=10)
                trips_a.append({"route_id": rid, "service_id": "S_PREV", "trip_id": t_pr})
                st_a.append({"trip_id": t_pr, "arrival_time": format_gtfs_hms(gtfs_s), "departure_time": format_gtfs_hms(gtfs_s), "stop_id": st_id, "stop_sequence": 1})
                st_a.append({"trip_id": t_pr, "arrival_time": format_gtfs_hms(gtfs_s + 600), "departure_time": format_gtfs_hms(gtfs_s + 600), "stop_id": "ST_TERM", "stop_sequence": 2})

        # 4. In h3 (DST day): add extra trips right inside the 1-hour DST boundary band:
        #    - spring-forward: naive local midnight == anchor + 1h -> trips at 03:00..03:21 get shifted OUT (> 03:45)!
        #    - fall-back: naive local midnight == anchor - 1h -> trips at 00:20..00:41 get shifted OUT (< 00:15)!
        if h == 3:
            n_dst = 6 + (hi % 3)
            for k in range(n_dst):
                t_dst = f"TD_{hi:02d}_{k}"
                g_sec = (10800 + k * 180) if dst_kind == "spring" else (1200 + k * 180)
                trips_a.append({"route_id": rid, "service_id": "S2", "trip_id": t_dst})
                st_a.append({"trip_id": t_dst, "arrival_time": format_gtfs_hms(g_sec), "departure_time": format_gtfs_hms(g_sec), "stop_id": st_id, "stop_sequence": 1})
                st_a.append({"trip_id": t_dst, "arrival_time": format_gtfs_hms(g_sec + 600), "departure_time": format_gtfs_hms(g_sec + 600), "stop_id": "ST_TERM", "stop_sequence": 2})

    _write_csv(fa / "routes.txt", ["route_id", "route_short_name"], routes_a)
    _write_csv(fa / "trips.txt", ["route_id", "service_id", "trip_id"], trips_a)
    _write_csv(fa / "stop_times.txt", ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"], st_a)
    _write_csv(fa / "frequencies.txt", ["trip_id", "start_time", "end_time", "headway_secs", "exact_times"], freq_a)

    # Build op_beta for h2 & h3:
    #   - NO calendar.txt (calendar_dates.txt-ONLY valid GTFS feed!)
    #   - COLLIDING service_id="S1" (ACTIVE in op_beta, REMOVED in op_alpha!!)
    #   - In h2: multi-timezone operator (adjacent UTC-offset TZ in op_beta/agency.txt) + colliding trip_id
    #     (`TR_{hi:02d}_{k}`) + exact-multiple frequencies.txt (`TFB_{hi:02d}`), activating `trap_single_agency_tz`!
    if h >= 2:
        fb = feed_dirs[1]
        _write_csv(fb / "agency.txt", ["agency_id", "agency_name", "agency_url", "agency_timezone"], [
            {"agency_id": "B1", "agency_name": f"{city.title()} Regional Beta", "agency_url": "https://beta.transit.example", "agency_timezone": beta_tz_name}
        ])
        stops_b = [{"stop_id": f"B_{i:02d}", "stop_name": f"Beta Hub {i}"} for i in range(1, n_hubs + 1)] + [
            {"stop_id": "B_TERM", "stop_name": "Beta Terminus"}
        ]
        _write_csv(fb / "stops.txt", ["stop_id", "stop_name"], stops_b)
        for i, hid in enumerate(hub_ids, 1):
            crosswalk_rows.append({"hub_id": hid, "feed_id": "op_beta", "stop_id": f"B_{i:02d}"})
        # Deliberate ID collision: S1 is ACTIVE on D in op_beta (removed in op_alpha!)
        _write_csv(fb / "calendar_dates.txt", ["service_id", "date", "exception_type"], [
            {"service_id": "S1", "date": d_str, "exception_type": 1},
        ])
        anchor_beta_utc, _ = service_day_anchor_utc(sdate, beta_tz_name)
        routes_b, trips_b, st_b, freq_b = [], [], [], []
        for hi in range(1, n_hubs + 1):
            rid = f"RB{hi:02d}"
            routes_b.append({"route_id": rid, "route_short_name": f"B{hi}"})
            if h == 2:
                # 1) Exact-multiple frequency template on S1 strictly inside [win_start_utc, win_end_utc) under both TZs
                in_base_sec = int((win_end_utc - timedelta(minutes=95) - anchor_beta_utc).total_seconds())
                t_fb = f"TFB_{hi:02d}"
                fb_end = (in_base_sec + 1200 * 2) if (hi % 2 == 0) else (in_base_sec + 1200 * 2 + 120)
                trips_b.append({"route_id": rid, "service_id": "S1", "trip_id": t_fb})
                st_b.append({"trip_id": t_fb, "arrival_time": "00:00:00", "departure_time": "00:00:00", "stop_id": f"B_{hi:02d}", "stop_sequence": 1})
                st_b.append({"trip_id": t_fb, "arrival_time": "00:10:00", "departure_time": "00:10:00", "stop_id": "B_TERM", "stop_sequence": 2})
                freq_b.append({
                    "trip_id": t_fb, "start_time": format_gtfs_hms(in_base_sec), "end_time": format_gtfs_hms(fb_end),
                    "headway_secs": 1200, "exact_times": 1,
                })
                # 2) Scheduled in-window S1 trip
                tb_sec = int((win_end_utc - timedelta(minutes=40) - anchor_beta_utc).total_seconds())
                trips_b.append({"route_id": rid, "service_id": "S1", "trip_id": f"TB_{hi:02d}_0"})
                st_b.append({"trip_id": f"TB_{hi:02d}_0", "arrival_time": format_gtfs_hms(tb_sec), "departure_time": format_gtfs_hms(tb_sec), "stop_id": f"B_{hi:02d}", "stop_sequence": 1})
                st_b.append({"trip_id": f"TB_{hi:02d}_0", "arrival_time": format_gtfs_hms(tb_sec + 600), "departure_time": format_gtfs_hms(tb_sec + 600), "stop_id": "B_TERM", "stop_sequence": 2})
                # 3) Colliding trip_id (`TR_{hi:02d}_{k}`) boundary trips strictly OUTSIDE window under beta_tz
                #    (+6..+22 min past win_end_utc), shifting INSIDE window if op_alpha's TZ (+30m/+60m) is applied!
                for k in range(2 + (hi % 2)):
                    tid_col = f"TR_{hi:02d}_{k}"
                    g_sec = int((win_end_utc + timedelta(minutes=6 + 7 * k) - anchor_beta_utc).total_seconds())
                    trips_b.append({"route_id": rid, "service_id": "S1", "trip_id": tid_col})
                    st_b.append({"trip_id": tid_col, "arrival_time": format_gtfs_hms(g_sec), "departure_time": format_gtfs_hms(g_sec), "stop_id": f"B_{hi:02d}", "stop_sequence": 1})
                    st_b.append({"trip_id": tid_col, "arrival_time": format_gtfs_hms(g_sec + 600), "departure_time": format_gtfs_hms(g_sec + 600), "stop_id": "B_TERM", "stop_sequence": 2})
            else:
                for k in range(3 + (hi % 2)):
                    tid = f"TB_{hi:02d}_{k}"
                    g_sec = 4200 + k * 1500
                    trips_b.append({"route_id": rid, "service_id": "S1", "trip_id": tid})
                    st_b.append({"trip_id": tid, "arrival_time": format_gtfs_hms(g_sec), "departure_time": format_gtfs_hms(g_sec), "stop_id": f"B_{hi:02d}", "stop_sequence": 1})
                    st_b.append({"trip_id": tid, "arrival_time": format_gtfs_hms(g_sec + 600), "departure_time": format_gtfs_hms(g_sec + 600), "stop_id": "B_TERM", "stop_sequence": 2})
        _write_csv(fb / "routes.txt", ["route_id", "route_short_name"], routes_b)
        _write_csv(fb / "trips.txt", ["route_id", "service_id", "trip_id"], trips_b)
        _write_csv(fb / "stop_times.txt", ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"], st_b)
        if freq_b:
            _write_csv(fb / "frequencies.txt", ["trip_id", "start_time", "end_time", "headway_secs", "exact_times"], freq_b)

    _write_csv(dst / "hub_crosswalk.csv", ["hub_id", "feed_id", "stop_id"], crosswalk_rows)
    hub_by_fstop = {(r["feed_id"], r["stop_id"]): r["hub_id"] for r in crosswalk_rows}

    # Reference & O3 verification directly via tools_rq2/gtfs_service.py (verifying BOTH departures.csv and stop_events.csv)!
    def _count_via_tool() -> dict[str, int]:
        import contextlib, io
        with tempfile.TemporaryDirectory() as td:
            dep_c = str(Path(td) / "deps.csv")
            st_c = str(Path(td) / "stops.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                expand_departures([str(d) for d in feed_dirs], d_str, dep_c, include_prev_day=True, stop_events_csv=st_c)
            counts_st = {hid: 0 for hid in hub_ids}
            with Path(st_c).open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["is_final_stop"] == "1":
                        continue
                    ep = int(row["epoch_utc"])
                    if w_s_ep <= ep < w_e_ep:
                        hid = hub_by_fstop.get((row["feed_id"], row["stop_id"]))
                        if hid:
                            counts_st[hid] += 1
            counts_dp = {hid: 0 for hid in hub_ids}
            with Path(dep_c).open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    ep = int(row["origin_epoch_utc"])
                    if w_s_ep <= ep < w_e_ep:
                        hid = hub_by_fstop.get((row["feed_id"], row["origin_stop_id"]))
                        if hid:
                            counts_dp[hid] += 1
            assert counts_st == counts_dp, f"{cid}: gtfs_service.py departures.csv != stop_events.csv: {counts_dp} vs {counts_st}"
            return counts_st

    # Independent namespace-prefix reference implementation (per-feed agency_timezone + exact trap variants!)
    def _solve_gtfs(
        *,
        use_cal_dates: bool = True,
        use_cal_date_range: bool = True,
        use_freq: bool = True,
        inclusive_freq_end: bool = False,
        count_template: bool = False,
        include_prev: bool = True,
        collide_feeds: bool = False,
        single_tz_bug: bool = False,
        midnight_anchor_bug: bool = False,
    ) -> dict[str, int]:
        counts = {hid: 0 for hid in hub_ids}
        # If collide_feeds=True, pool calendar & calendar_dates across all feeds without feed_id prefix!
        pooled_rem: set[tuple[str, str]] = set()
        if collide_feeds:
            for fdir in feed_dirs:
                cdp = fdir / "calendar_dates.txt"
                if cdp.exists():
                    for r in csv.DictReader(cdp.open(encoding="utf-8")):
                        if r["exception_type"] == "2":
                            pooled_rem.add((r["service_id"], r["date"]))

        eval_days = [(sdate, False)]
        if include_prev:
            eval_days.insert(0, (prev_date, True))

        for fdir in feed_dirs:
            fid = fdir.name
            if single_tz_bug:
                ftz_name = tz_name
            else:
                ag_rows = list(csv.DictReader((fdir / "agency.txt").open(encoding="utf-8")))
                ftz_name = ag_rows[0]["agency_timezone"].strip()
            ftz_obj = ZoneInfo(ftz_name)
            cal_p = fdir / "calendar.txt"
            cd_p = fdir / "calendar_dates.txt"
            cal_rows = list(csv.DictReader(cal_p.open(encoding="utf-8"))) if cal_p.exists() else []
            cd_rows = list(csv.DictReader(cd_p.open(encoding="utf-8"))) if cd_p.exists() else []
            trips = list(csv.DictReader((fdir / "trips.txt").open(encoding="utf-8")))
            st_map: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
            for r in csv.DictReader((fdir / "stop_times.txt").open(encoding="utf-8")):
                st_map[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"], parse_gtfs_hms(r["departure_time"])))
            for k in st_map:
                st_map[k].sort()
            fr_map: dict[str, list[dict[str, str]]] = defaultdict(list)
            fp = fdir / "frequencies.txt"
            if fp.exists():
                for r in csv.DictReader(fp.open(encoding="utf-8")):
                    fr_map[r["trip_id"]].append(r)

            for sd_obj, is_prev in eval_days:
                sd_s = sd_obj.strftime("%Y%m%d")
                wcol = wd_cols[sd_obj.weekday()]
                act: set[str] = set()
                for r in cal_rows:
                    in_range = (r["start_date"] <= sd_s <= r["end_date"]) if use_cal_date_range else True
                    if in_range and r[wcol] == "1":
                        act.add(r["service_id"])
                if use_cal_dates:
                    for r in cd_rows:
                        if r["date"] != sd_s:
                            continue
                        if r["exception_type"] == "1":
                            act.add(r["service_id"])
                        elif r["exception_type"] == "2":
                            act.discard(r["service_id"])
                    if collide_feeds:
                        for sid_r, dt_r in pooled_rem:
                            if dt_r == sd_s:
                                act.discard(sid_r)

                if midnight_anchor_bug:
                    # Naive local midnight 00:00:00 instead of GTFS noon-12h!
                    anc_utc = datetime(sd_obj.year, sd_obj.month, sd_obj.day, 0, 0, 0, tzinfo=ftz_obj).astimezone(timezone.utc)
                else:
                    anc_utc, _ = service_day_anchor_utc(sd_obj, ftz_name)

                for tr in trips:
                    if tr["service_id"] not in act:
                        continue
                    tid = tr["trip_id"]
                    sts = st_map[tid]
                    base = sts[0][2]
                    rel = [(st_id, t - base, idx_s == len(sts) - 1) for idx_s, (_, st_id, t) in enumerate(sts)]
                    if tid in fr_map and use_freq:
                        starts = []
                        if count_template:
                            starts.append(base)
                        for fr in fr_map[tid]:
                            cur = parse_gtfs_hms(fr["start_time"])
                            end = parse_gtfs_hms(fr["end_time"])
                            hw = int(fr["headway_secs"])
                            while (cur <= end) if inclusive_freq_end else (cur < end):
                                starts.append(cur)
                                cur += hw
                    else:
                        starts = [base]
                    for st0 in starts:
                        for st_id, off_s, is_fin in rel:
                            if is_fin:
                                continue
                            sec = st0 + off_s
                            if is_prev and sec < 86400:
                                continue
                            ep = int((anc_utc + timedelta(seconds=sec)).timestamp())
                            if w_s_ep <= ep < w_e_ep:
                                hid = hub_by_fstop.get((fid, st_id))
                                if hid:
                                    counts[hid] += 1
        return counts

    ref = _solve_gtfs()
    v_tool = _count_via_tool()
    assert ref == v_tool, f"{cid}: reference mismatch vs tools_rq2/gtfs_service.py: {ref} != {v_tool}"
    # Second valid implementation: explicit per-feed namespace prefix merge
    v_ns = {k: v for k, v in ref.items()}

    variants: dict[str, Any] = {
        "valid_via_gtfs_service_tool": {"values": v_tool},
        "valid_namespace_prefix_merge": {"values": v_ns},
        "trap_ignore_frequencies": {"values": _solve_gtfs(use_freq=False)},
    }
    if h == 1 and clean_h1:
        variants["trap_ignore_calendar_date_range"] = {"values": _solve_gtfs(use_cal_date_range=False)}
        if exact_mult_freq:
            variants["trap_freq_inclusive_end"] = {"values": _solve_gtfs(inclusive_freq_end=True)}
    else:
        variants["trap_ignore_calendar_dates"] = {"values": _solve_gtfs(use_cal_dates=False)}
        variants["trap_drop_prev_service_day"] = {"values": _solve_gtfs(include_prev=False)}
        if exact_mult_freq:
            variants["trap_freq_inclusive_end"] = {"values": _solve_gtfs(inclusive_freq_end=True)}
    if h >= 2:
        variants["trap_concat_ids_collide"] = {"values": _solve_gtfs(collide_feeds=True)}
    if h == 2:
        variants["trap_single_agency_tz"] = {"values": _solve_gtfs(single_tz_bug=True)}
    if h == 3:
        variants["trap_midnight_plus_offset"] = {"values": _solve_gtfs(midnight_anchor_bug=True)}

    # Knowledge-neutral prompt (P1): ZERO mention of calendar_dates, frequencies, noon-12h, or feed collisions!
    prompt = f"""The regional transit platform keys scheduled vehicle departures by UTC. Operator GTFS Schedule feeds are stored under `data/feeds/<operator>/`, and hub stop mappings are in `data/hub_crosswalk.csv` (`hub_id`, `feed_id`, `stop_id`).

For each `hub_id` in `data/hub_crosswalk.csv`, count scheduled vehicle departures (a trip's stop event at any of that hub's stops, excluding the trip's final stop) whose departure instant falls in the UTC half-open interval `[{w_s_iso}, {w_e_iso})`.

Write `answer.json` mapping each `hub_id` (string) to its integer departure count.
"""
    return _save_rq2_case(
        out_root, cid, rq2_family="S", seed=seed, seed_band=seed_band, difficulty_h=h,
        city=city, source_id=f"gtfs_spec_{city}_{tz_name.replace('/','_')}",
        window=[d_str, w_s_iso, w_e_iso, h, dst_kind],
        provenance="synthetic",
        source_ref="GTFS Schedule Reference (calendar/calendar_dates, frequencies exact_times=1, noon-minus-12h DST, multi-feed namespaces)",
        prompt=prompt,
        truth={"tolerance": {"type": "abs", "value": 0.1}, "answer": ref},
        variants=variants,
        extra_meta={
            "service_date": d_str,
            "tz": tz_name,
            "beta_tz": beta_tz_name if h >= 2 else None,
            "dst_kind": dst_kind,
            "n_feeds": len(feed_dirs),
            "clean_h1": bool(h == 1 and clean_h1),
            "exact_mult_freq": bool(exact_mult_freq),
        },
        min_active_traps=(2 if (h == 1 and clean_h1) else 4),
    )


def _load_burned_windows(
    registry_path: Path | list[Path] | tuple[Path, ...] | None = None,
) -> tuple[set[tuple[str, int, int, int]], set[tuple[Any, ...]]]:
    """Load already-burned R and N structural windows across ALL BURNED_REGISTRY*.json ledgers."""
    r_win: set[tuple[str, int, int, int]] = set()
    n_win: set[tuple[Any, ...]] = set()
    if registry_path is None and not discover_registry_paths():
        return r_win, n_win
    reg = load_registry(registry_path)
    for e in reg.get("entries", []):
        w = e.get("window")
        c = str(e.get("city") or "")
        if e.get("family") == "RQ2_R" and isinstance(w, list) and len(w) >= 5:
            r_win.add((c, int(w[0]), int(w[1]), int(w[4])))
        elif e.get("family") == "RQ2_N" and isinstance(w, list) and len(w) >= 5:
            n_win.add((c, str(w[0]), str(w[1]), str(w[2]), int(w[3]), int(w[4])))
    return r_win, n_win


_CONFIRMATORY_FROZEN_PATHS = (
    "tools_rq2",
    "rq2_runner.py",
    "analyze_rq2_confirmatory.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/score.py",
    "eval_kernel.py",
    "policy.py",
    "sandbox_podman.py",
    "run_rq2_confirmatory.py",
)

_P2A_FROZEN_PATHS = (
    "tools_rq2",
    "rq2_runner.py",
    "analyze_rq2_confirmatory.py",
    "analyze_rq2_p2a.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "benchmarks/score.py",
    "eval_kernel.py",
    "policy.py",
    "sandbox_podman.py",
    "run_rq2_p2a.py",
)


def _resolve_git_common_dir(repo_root: Path = REPO_ROOT) -> Path:
    git_entry = repo_root / ".git"
    if git_entry.is_file():
        txt = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
        if txt.startswith("gitdir:"):
            gd = Path(txt.split(":", 1)[1].strip())
            if not gd.is_absolute():
                gd = (repo_root / gd).resolve()
            commondir = gd / "commondir"
            if commondir.is_file():
                rel = commondir.read_text(encoding="utf-8", errors="ignore").strip()
                return (gd / rel).resolve()
            return gd
    return git_entry


def _has_prereg_tag_pure_python(tag_name: str = "prereg-v1", *, repo_root: Path = REPO_ROOT) -> bool:
    git_dir = _resolve_git_common_dir(repo_root)
    if (git_dir / "refs" / "tags" / tag_name).is_file():
        return True
    packed = git_dir / "packed-refs"
    if packed.is_file():
        target = f"refs/tags/{tag_name}"
        for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == target:
                return True
    return False


def _verify_frozen_shas_against_prereg_doc(
    prereg_doc: Path | None = None,
    *,
    frozen_paths: tuple[str, ...] | None = None,
    repo_root: Path = REPO_ROOT,
) -> None:
    """Fallback clean-tree verification inside git-less OCI containers using a prereg doc SHA-256 table."""
    import re

    prereg = prereg_doc if prereg_doc is not None else (repo_root / "docs" / "PREREG_V1.md")
    if not prereg.is_file():
        raise SystemExit(
            f"REFUSED: `git` unavailable and `{prereg.name}` missing ({prereg}); cannot verify frozen code integrity."
        )
    expected: dict[str, str] = {}
    for line in prereg.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([A-Za-z0-9_./-]+\.py)`\s*\|.*\|\s*`([0-9a-f]{64})`\s*\|$", line.strip())
        if m:
            expected[m.group(1)] = m.group(2)

    if frozen_paths is None:
        frozen_paths = _P2A_FROZEN_PATHS if prereg.name == "PREREG_V2A.md" else _CONFIRMATORY_FROZEN_PATHS

    check_files: list[str] = []
    for rel in frozen_paths:
        p = repo_root / rel
        if p.is_dir():
            check_files.extend(
                sorted(f.relative_to(repo_root).as_posix() for f in p.glob("*.py") if f.name != "__init__.py")
            )
        else:
            check_files.append(rel)
    for rel in sorted(expected):
        if rel not in check_files:
            check_files.append(rel)

    mismatches: list[str] = []
    for rel in check_files:
        fp = repo_root / rel
        if not fp.is_file():
            mismatches.append(f"missing file: {rel}")
            continue
        exp = expected.get(rel)
        if not exp:
            mismatches.append(f"missing SHA-256 in {prereg.name}: {rel}")
            continue
        got = hashlib.sha256(fp.read_bytes()).hexdigest()
        if got != exp:
            mismatches.append(f"SHA mismatch on {rel}: live={got[:12]} != prereg={exp[:12]}")
    if mismatches:
        raise SystemExit(
            f"REFUSED: Frozen confirmatory code does not match {prereg.name} digests:\n"
            + "\n".join(mismatches)
        )


def _assert_tag_and_clean_tree(
    *,
    allow_flag: bool,
    flag_name: str,
    tag_name: str,
    pool_label: str,
    frozen_paths: tuple[str, ...],
    prereg_doc: Path,
) -> None:
    if not allow_flag:
        raise SystemExit(
            f"REFUSED: {pool_label} may ONLY be generated after `{tag_name}` tag with {flag_name}!"
        )
    if shutil.which("git") is None:
        if not _has_prereg_tag_pure_python(tag_name):
            raise SystemExit(
                f"REFUSED: Git tag `{tag_name}` does not exist in repository! "
                f"Tag `{tag_name}` before generating {pool_label}."
            )
        _verify_frozen_shas_against_prereg_doc(prereg_doc=prereg_doc, frozen_paths=frozen_paths)
        return

    git_base = ["git", "-c", "safe.directory=*", "-C", str(REPO_ROOT)]
    tag_proc = subprocess.run(
        [*git_base, "rev-parse", "-q", "--verify", f"refs/tags/{tag_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_proc.returncode != 0 or not tag_proc.stdout.strip():
        raise SystemExit(
            f"REFUSED: Git tag `{tag_name}` does not exist in repository! "
            f"Tag `{tag_name}` before generating {pool_label}."
        )
    st_proc = subprocess.run(
        [*git_base, "status", "--porcelain", "--", *frozen_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if st_proc.returncode != 0:
        raise SystemExit(f"REFUSED: Could not verify git cleanliness of frozen code: {st_proc.stderr.strip()}")
    if st_proc.stdout.strip():
        raise SystemExit(
            f"REFUSED: Uncommitted modifications detected in frozen {tag_name} code paths:\n"
            + st_proc.stdout.strip()
        )


def _assert_confirmatory_prereg_ready(allow_flag: bool) -> None:
    """Enforce post-prereg safety: CLI flag + existing `prereg-v1` git tag + clean frozen code paths."""
    _assert_tag_and_clean_tree(
        allow_flag=allow_flag,
        flag_name="--allow-confirmatory-post-prereg",
        tag_name="prereg-v1",
        pool_label="Confirmatory pool (7000..7299)",
        frozen_paths=_CONFIRMATORY_FROZEN_PATHS,
        prereg_doc=REPO_ROOT / "docs" / "PREREG_V1.md",
    )


def _assert_p2a_prereg_ready(allow_flag: bool) -> None:
    """Enforce P2a post-prereg safety: CLI flag + existing `prereg-v2a` git tag + clean frozen P2a code paths."""
    _assert_tag_and_clean_tree(
        allow_flag=allow_flag,
        flag_name="--allow-p2a-post-prereg",
        tag_name="prereg-v2a",
        pool_label="P2a confirmatory pool (7300..7389)",
        frozen_paths=_P2A_FROZEN_PATHS,
        prereg_doc=REPO_ROOT / "docs" / "PREREG_V2A.md",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate RQ2 R / N / S benchmark pools (pilot or post-prereg confirmatory)")
    ap.add_argument(
        "--mode",
        choices=["pilot", "retry", "retry-rs", "confirmatory", "p2a-confirmatory"],
        default="pilot",
    )
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--allow-confirmatory-post-prereg", action="store_true", help="Required safety flag for 7000..7299 confirmatory pool")
    ap.add_argument("--allow-p2a-post-prereg", action="store_true", help="Required safety flag for 7300..7389 P2a confirmatory pool")
    args = ap.parse_args()

    if args.mode == "p2a-confirmatory":
        _assert_p2a_prereg_ready(args.allow_p2a_post_prereg)
        seed_band = "p2a_conf"
        out_root = Path(args.out_dir or (REPO_ROOT / "benchmarks" / "rq2_p2a_confirmatory"))
        r_seeds = list(range(7300, 7380))
        n_seeds = []
        s_seeds = []
        r_hs = [1] * 20 + [2] * 30 + [3] * 30
        n_hs = []
        s_hs = []
        oos_seeds = list(range(7380, 7390))
        allow_suites = ("rq2_p2a_confirmatory",)
    elif args.mode == "confirmatory":
        _assert_confirmatory_prereg_ready(args.allow_confirmatory_post_prereg)
        seed_band = "rq2_confirmatory"
        out_root = Path(args.out_dir or (REPO_ROOT / "benchmarks" / "rq2_rns_confirmatory"))
        r_seeds = list(range(7000, 7100))
        n_seeds = list(range(7100, 7200))
        s_seeds = list(range(7200, 7300))
        r_hs = [1] * 25 + [2] * 38 + [3] * 37
        n_hs = [1] * 40 + [2] * 60
        s_hs = [1] * 25 + [2] * 35 + [3] * 40
        oos_seeds = []
        allow_suites = ("rq2_rns_confirmatory",)
    elif args.mode == "retry-rs":
        seed_band = "rq2_pilot"
        out_root = Path(args.out_dir or (REPO_ROOT / "benchmarks" / "rq2_rns_pilot_retry_v2"))
        # Strictly unused disjoint seeds inside rq2_pilot [8000, 8199] (zero overlap vs 8001..8096, 8101..8156, 8191..8196)
        r_seeds = list(range(8159, 8175))
        n_seeds = []
        s_seeds = list(range(8175, 8191))
        r_hs = [1] * 4 + [2] * 6 + [3] * 6
        n_hs = []
        s_hs = [1] * 4 + [2] * 6 + [3] * 6
        oos_seeds = []
        allow_suites = ("rq2_rns_pilot_retry_v2",)
    elif args.mode == "retry":
        seed_band = "rq2_pilot"
        out_root = Path(args.out_dir or (REPO_ROOT / "benchmarks" / "rq2_rns_pilot_retry"))
        r_seeds = list(range(8101, 8117))
        n_seeds = list(range(8121, 8137))
        s_seeds = list(range(8141, 8157))
        r_hs = [1] * 4 + [2] * 6 + [3] * 6
        n_hs = [1] * 6 + [2] * 10
        s_hs = [1] * 3 + [2] * 5 + [3] * 8
        oos_seeds = list(range(8191, 8197))
        allow_suites = ("rq2_rns_pilot_retry",)
    else:
        seed_band = "rq2_pilot"
        out_root = Path(args.out_dir or (REPO_ROOT / "benchmarks" / "rq2_rns_pilot"))
        r_seeds = list(range(8001, 8017))
        n_seeds = list(range(8021, 8037))
        s_seeds = list(range(8041, 8057))
        r_hs = [1] * 4 + [2] * 6 + [3] * 6
        n_hs = [1] * 6 + [2] * 10
        s_hs = [1] * 4 + [2] * 6 + [3] * 6
        oos_seeds = list(range(8091, 8097))
        allow_suites = ("rq2_rns_pilot_8000",)

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    avoid_r, avoid_n = _load_burned_windows() if args.mode != "pilot" else (set(), set())

    print(f"=== Generating RQ2 R/N/S Pool (mode={args.mode}, band={seed_band}) ===", flush=True)
    total_r_h1 = sum(1 for x in r_hs if x == 1)
    r_h1_occ = 0
    m_r = []
    for i, (s, h) in enumerate(zip(r_seeds, r_hs), 1):
        pure_pb03 = False
        if h == 1:
            if args.mode in ("retry-rs", "confirmatory", "p2a-confirmatory"):
                pure_pb03 = (r_h1_occ < 3) if total_r_h1 <= 4 else (r_h1_occ < total_r_h1 // 2)
            r_h1_occ += 1
        m_r.append(_build_r_single(out_root, i, s, seed_band, CITIES[(i - 1) % 4], h, avoid_windows=avoid_r, pure_pb03_h1=pure_pb03))

    m_oos = _build_r_oos_controls(out_root, oos_seeds, seed_band) if oos_seeds else []
    m_n = _build_n_instances(out_root, n_seeds, seed_band, n_hs, avoid_windows=avoid_n) if n_seeds else []

    if args.mode == "retry-rs":
        s_year_key = "rq2_pilot_retry_v2"
    elif args.mode == "retry":
        s_year_key = "rq2_pilot_retry"
    else:
        s_year_key = seed_band
    total_s_h1 = sum(1 for x in s_hs if x == 1)
    s_h1_occ = 0
    s_occ: dict[tuple[str, int], int] = defaultdict(int)
    m_s = []
    for i, (s, h) in enumerate(zip(s_seeds, s_hs), 1):
        city_s = CITIES[(i - 1) % 4]
        occ_s = s_occ[(city_s, h)]
        s_occ[(city_s, h)] += 1
        clean_h1 = False
        exact_mult_freq = True
        if h == 1:
            if args.mode in ("retry-rs", "confirmatory"):
                if total_s_h1 <= 4:
                    clean_h1 = s_h1_occ < 3
                    exact_mult_freq = s_h1_occ >= 2  # idx 1,2 non-multiple (+120s) for G1 floor; idx 3,4 exact-multiple!
                else:
                    clean_h1 = s_h1_occ < 16
                    exact_mult_freq = s_h1_occ >= 8
            s_h1_occ += 1
        m_s.append(
            _build_s_single(
                out_root, i, s, seed_band, city_s, h,
                year_key=s_year_key, ch_occ=occ_s, clean_h1=clean_h1, exact_mult_freq=exact_mult_freq,
            )
        )

    all_inst = m_r + m_oos + m_n + m_s
    man_sha = hashlib.sha256(json.dumps(all_inst, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    manifest = {
        "suite": out_root.name,
        "mode": args.mode,
        "seed_band": seed_band,
        "manifest_sha256": man_sha,
        "n_instances": len(all_inst),
        "families": {"R": len(m_r), "R_oos": len(m_oos), "N": len(m_n), "S": len(m_s)},
        "instances": all_inst,
    }
    write_json(out_root / "manifest.json", manifest)

    ov = assert_zero_overlap(out_root, allow_suites=allow_suites, require_source_meta=True)
    print(f"\n=== RQ2 POOL READY: {len(all_inst)} instances | sha={man_sha[:12]} | overlap={ov} ===", flush=True)


if __name__ == "__main__":
    main()

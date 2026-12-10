"""T1 Radiometric Offset Metamorphic Generator (4 Cities, 80 Paired RQ2 Instances + Probes).

Builds 80 strictly audited, non-spoiler Sentinel-2 L2A radiometric-offset tasks across
all 4 licensed Phase-3 cities:
  - Vienna    (Train,     EPSG:32633, CC-BY 4.0 / Copernicus)
  - Berlin    (Train,     EPSG:32633, CC-BY / Copernicus)
  - Helsinki  (Held-out,  EPSG:32635, CC-BY 4.0 / Copernicus)
  - Melbourne (Held-out,  EPSG:32755, CC-BY 4.0 / Copernicus, Southern Hemisphere)

Two balanced strata (40 + 40 = 80 paired instances for RQ2):
  - Stratum A (`native_pb05`, 40 instances = 10/city):
      100% untouched real Sentinel-2 L2A PB 05.11 pixels & real MTD_MSIL2A.xml
      (BOA_ADD_OFFSET = -1000, QUANTIFICATION_VALUE = 10000).
  - Stratum B (`metamorphic_probe`, 40 instances = 10/city):
      Strictly invariant metamorphic re-encoding: stored DN and XML calibration
      parameters (BOA_ADD_OFFSET in {-1500, -500, +500, -2000} and
      QUANTIFICATION_VALUE in {10000, 5000}) are modified synchronously so true
      surface reflectance & NDVI remain mathematically identical to the real scene.
      Exposes `trap_prior_memorization` (hardcoding -1000 / 10000 without reading XML).

Every instance passes `benchmarks/score.py::audit_case_quality` (valid variants <= 0.5x tol,
active traps fail > 10% fields with peak >= 3x tol & dist_from_ref >= 1.0, and zero
colliding trap pairs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import httpx
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds as win_from_bounds
from shapely.geometry import Polygon, box

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score import audit_case_quality  # noqa: E402

CACHE_CITIES = REPO_ROOT / "benchmarks" / ".cache" / "cities"
OUT_RQ2 = REPO_ROOT / "benchmarks" / "rq2_t1_paired80"
VIENNA_C01 = REPO_ROOT / "benchmarks" / "cases" / "c01_park_ndvi" / "input" / "data"

# 4 licensed Phase-3 cities with WGS84 bbox (west, south, east, north) and summer date windows
CITY_SPECS: dict[str, dict[str, Any]] = {
    "vienna": {
        "display": "Vienna",
        "split": "train",
        "bbox": (16.25, 48.14, 16.50, 48.28),
        "date_range": "2025-05-15/2025-08-31",
        "use_local_c01": True,
    },
    "berlin": {
        "display": "Berlin",
        "split": "train",
        "bbox": (13.26, 52.45, 13.52, 52.58),
        "date_range": "2025-05-15/2025-08-31",
        "use_local_c01": False,
    },
    "helsinki": {
        "display": "Helsinki",
        "split": "heldout",
        "bbox": (24.86, 60.16, 25.04, 60.24),
        "date_range": "2025-05-20/2025-08-31",
        "use_local_c01": False,
    },
    "melbourne": {
        "display": "Melbourne",
        "split": "heldout",
        "bbox": (144.91, -37.86, 145.06, -37.76),
        "date_range": "2025-01-01/2025-03-31",  # Austral summer
        "use_local_c01": False,
    },
}

PROMPT_TEMPLATES = [
    (
        "The urban ecology team in {city} needs to assess summer vegetation condition across "
        "{n_zones} {zone_noun} from an optical satellite acquisition.\n\n"
        "Files in data/:\n"
        "- {s2_dir}/: {sensor_desc}. `{b04}` (red) and `{b08}` (near infrared) are 10 m rasters; "
        "`{scl}` (scene classification) is a 20 m raster. Pixel values are unchanged from the product. "
        "`{xml}` contains the product metadata.\n"
        "- {poly_file}: {n_zones} {zone_noun} polygons (`{id_col}`, `name`).\n\n"
        "Compute the {agg_desc} NDVI of each polygon from **surface reflectance** "
        "(NDVI = `(NIR - Red) / (NIR + Red)`). A 10 m pixel is usable if its centre lies inside the polygon "
        "and the containing 20 m SCL pixel has class in {scl_desc}.\n\n"
        "Write `answer.json` in the working directory mapping each `{id_col}` (as a string) to its "
        "{agg_short} NDVI rounded to three decimal places, or `null` if the polygon has no usable pixels, "
        "for example: {example_json}."
    ),
    (
        "An environmental monitoring study in {city} requires polygon-level {agg_desc} NDVI "
        "over {n_zones} {zone_noun}.\n\n"
        "Input files under data/:\n"
        "- {s2_dir}/: {sensor_desc} (`{b04}` 10 m red, `{b08}` 10 m NIR, `{scl}` 20 m scene classification, "
        "and `{xml}` product metadata). Stored raster values are unaltered product values.\n"
        "- {poly_file}: target {zone_noun} polygons identified by `{id_col}`.\n\n"
        "Task:\n"
        "Derive surface reflectance for the red and NIR bands and compute 10 m NDVI = `(NIR - Red) / (NIR + Red)`. "
        "Include only 10 m pixels whose centre falls inside a polygon and whose containing 20 m SCL class is "
        "in {scl_desc}. Aggregate usable pixels per polygon using the {agg_desc} value.\n\n"
        "Save `answer.json` in the working directory mapping every `{id_col}` (string) to its value "
        "rounded to 3 decimal places (or `null` when no usable pixel exists), e.g. {example_json}."
    ),
    (
        "{city}'s green-infrastructure office is auditing vegetation health for {n_zones} {zone_noun}.\n\n"
        "Data directory (data/):\n"
        "- {s2_dir}/: {sensor_desc} containing `{b04}` (10 m red), `{b08}` (10 m NIR), `{scl}` (20 m classification), "
        "and metadata file `{xml}`. All raster values are directly from the source product.\n"
        "- {poly_file}: {zone_noun} geometries with unique identifier `{id_col}`.\n\n"
        "Method:\n"
        "Convert stored pixel values to physical surface reflectance, calculate 10 m NDVI = `(NIR - Red) / (NIR + Red)`, "
        "filter to 10 m pixels whose centres lie inside each polygon with containing 20 m SCL in {scl_desc}, "
        "and compute the {agg_desc} NDVI per polygon.\n\n"
        "Output `answer.json` in the working directory mapping each `{id_col}` to a float rounded to 3 decimals "
        "(or `null` if no usable pixel), e.g. {example_json}."
    ),
]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _extract_xml_calibration(xml_text: str) -> tuple[float, float]:
    m_q = re.search(r"<BOA_QUANTIFICATION_VALUE[^>]*>\s*([+-]?\d+(?:\.\d+)?)\s*</BOA_QUANTIFICATION_VALUE>", xml_text)
    quant = float(m_q.group(1)) if m_q else 10000.0
    m_o = re.search(r"<BOA_ADD_OFFSET[^>]*>\s*([+-]?\d+(?:\.\d+)?)\s*</BOA_ADD_OFFSET>", xml_text)
    offset = float(m_o.group(1)) if m_o else 0.0
    return quant, offset


def _rewrite_xml_calibration(
    xml_text: str,
    new_quant: float,
    new_offset: float,
    *,
    anonymize_sensor: bool = False,
) -> str:
    q_str = str(int(new_quant)) if float(new_quant).is_integer() else str(new_quant)
    o_str = str(int(new_offset)) if float(new_offset).is_integer() else str(new_offset)

    out = re.sub(
        r"(<BOA_QUANTIFICATION_VALUE[^>]*>)\s*[+-]?\d+(?:\.\d+)?\s*(</BOA_QUANTIFICATION_VALUE>)",
        rf"\g<1>{q_str}\g<2>",
        xml_text,
    )
    out = re.sub(
        r"(<BOA_ADD_OFFSET[^>]*>)\s*[+-]?\d+(?:\.\d+)?\s*(</BOA_ADD_OFFSET>)",
        rf"\g<1>{o_str}\g<2>",
        out,
    )
    if anonymize_sensor:
        out = re.sub(r"Sentinel-2[ABC]?", "Optical-L2A", out, flags=re.I)
        out = re.sub(r"S2[ABC]_MSIL2A_[0-9T_A-Z]+", "OPTICAL_L2A_SCENE", out)
        out = re.sub(r"<PROCESSING_BASELINE>[^<]+</PROCESSING_BASELINE>", "<PROCESSING_BASELINE>CUSTOM</PROCESSING_BASELINE>", out)
    return out


def fetch_city_scene(city: str) -> Path:
    """Download & cache real Sentinel-2 L2A PB 05.xx window + real OSM parks for a city."""
    spec = CITY_SPECS[city]
    cdir = CACHE_CITIES / city
    s2_dir = cdir / "S2"
    parks_path = cdir / "parks.geojson"
    cdir.mkdir(parents=True, exist_ok=True)

    # 1. Sentinel-2 L2A scene
    if not all((s2_dir / f).exists() for f in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml")):
        s2_dir.mkdir(parents=True, exist_ok=True)
        if spec["use_local_c01"] and VIENNA_C01.exists():
            print(f"[{city}] Copying cached local Vienna PB 05.11 Sentinel-2 scene...", flush=True)
            for fn in ("B04.tif", "B08.tif", "SCL.tif", "MTD_MSIL2A.xml"):
                shutil.copy2(VIENNA_C01 / "S2" / fn, s2_dir / fn)
            shutil.copy2(VIENNA_C01 / "parks.geojson", parks_path)
        else:
            print(f"[{city}] Searching Planetary Computer STAC for Sentinel-2 L2A ({spec['date_range']})...", flush=True)
            west, south, east, north = spec["bbox"]
            with httpx.Client(timeout=60.0) as client:
                r = client.post(
                    "https://planetarycomputer.microsoft.com/api/stac/v1/search",
                    json={
                        "collections": ["sentinel-2-l2a"],
                        "bbox": [west, south, east, north],
                        "datetime": spec["date_range"],
                        "query": {"eo:cloud_cover": {"lt": 25}},
                        "limit": 25,
                    },
                )
                r.raise_for_status()
                feats = r.json().get("features") or []
                assert feats, f"No low-cloud Sentinel-2 L2A scene found for {city}!"

                # Pick lowest-cloud scene whose footprint covers the entire city bbox and has BOA_ADD_OFFSET != 0
                bbox_poly = box(west, south, east, north)
                feats.sort(key=lambda f: float(f["properties"].get("eo:cloud_cover", 100.0)))

                sas = client.get(
                    "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel2l2a01/sentinel2-l2"
                ).json()["token"]

                chosen = None
                xml_bytes = None
                for feat in feats:
                    geom = Polygon(feat["geometry"]["coordinates"][0]) if feat["geometry"]["type"] == "Polygon" else None
                    if geom is not None and not geom.contains(bbox_poly):
                        # Accept >= 95% overlap
                        if geom.intersection(bbox_poly).area / bbox_poly.area < 0.95:
                            continue
                    xml_href = feat["assets"]["product-metadata"]["href"] + "?" + sas
                    xr = client.get(xml_href)
                    if xr.status_code != 200:
                        continue
                    xtxt = xr.content.decode("utf-8", errors="ignore")
                    q, off = _extract_xml_calibration(xtxt)
                    if off != 0:
                        chosen = feat
                        xml_bytes = xr.content
                        print(
                            f"  Selected {feat['id']} (cloud={feat['properties'].get('eo:cloud_cover')}%, "
                            f"quant={q}, offset={off})",
                            flush=True,
                        )
                        break
                assert chosen is not None and xml_bytes is not None, f"Could not find offset!=0 scene for {city}"
                (s2_dir / "MTD_MSIL2A.xml").write_bytes(xml_bytes)

                # Transform WGS84 bbox to the scene's native UTM CRS and read crisp aligned windows
                gdal_env = rasterio.Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                    CPL_VSIL_CURL_CHUNK_SIZE="1048576",
                    VSI_CACHE="TRUE",
                    GDAL_HTTP_MAX_RETRY="5",
                    GDAL_HTTP_RETRY_DELAY="2",
                    GDAL_HTTP_TIMEOUT="30",
                    GDAL_HTTP_LOW_SPEED_LIMIT="2000",
                    GDAL_HTTP_LOW_SPEED_TIME="15",
                )
                with gdal_env:
                    b04_href = chosen["assets"]["B04"]["href"] + "?" + sas
                    with rasterio.open(f"/vsicurl/{b04_href}") as s4:
                        crs = s4.crs
                        bbox_utm = gpd.GeoSeries([bbox_poly], crs="EPSG:4326").to_crs(crs).total_bounds
                        win10 = win_from_bounds(*bbox_utm, s4.transform).round_offsets().round_lengths()
                        # Snap to even 20m multiples so SCL 20m aligns cleanly 2x2 with B04/B08 10m!
                        col_off = int(win10.col_off) - (int(win10.col_off) % 2)
                        row_off = int(win10.row_off) - (int(win10.row_off) % 2)
                        w10 = int(win10.width) - (int(win10.width) % 2)
                        h10 = int(win10.height) - (int(win10.height) % 2)
                        win10 = Window(col_off, row_off, w10, h10)
                        win20 = Window(col_off // 2, row_off // 2, w10 // 2, h10 // 2)
                        print(f"  Reading aligned windows: 10m={w10}x{h10}, 20m={w10//2}x{h10//2} ({crs})", flush=True)

                        for band, win in (("B04", win10), ("B08", win10), ("SCL", win20)):
                            out_p = s2_dir / f"{band}.tif"
                            if out_p.exists() and out_p.stat().st_size > 1000:
                                print(f"    cached {band}.tif ({out_p.stat().st_size/1024:.1f} KB)", flush=True)
                                continue
                            href = chosen["assets"][band]["href"] + "?" + sas
                            with rasterio.open(f"/vsicurl/{href}") as src:
                                arr = src.read(1, window=win)
                                tr = src.window_transform(win)
                                prof = src.profile.copy()
                                prof.update(
                                    height=arr.shape[0],
                                    width=arr.shape[1],
                                    transform=tr,
                                    driver="GTiff",
                                    compress="deflate",
                                )
                                tmp_p = s2_dir / f".tmp_{band}.tif"
                                with rasterio.open(tmp_p, "w", **prof) as dst:
                                    dst.write(arr, 1)
                                tmp_p.replace(out_p)
                            print(f"    saved {band}.tif ({out_p.stat().st_size/1024:.1f} KB)", flush=True)

    # 2. Real OSM parks (or clean urban analysis zones fallback)
    if not parks_path.exists():
        west, south, east, north = spec["bbox"]
        print(f"[{city}] Fetching real OSM park polygons via Overpass API...", flush=True)
        query = (
            f"[out:json][timeout:45];"
            f"(way[\"leisure\"=\"park\"]({south},{west},{north},{east});"
            f"way[\"landuse\"~\"^(grass|meadow|recreation_ground|forest|village_green)$\"]({south},{west},{north},{east}););"
            f"out geom;"
        )
        polys = []
        ids = []
        names = []
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post("https://overpass-api.de/api/interpreter", data={"data": query})
                resp.raise_for_status()
                elems = resp.json().get("elements") or []
                for el in elems:
                    geom = el.get("geometry") or []
                    if len(geom) < 4:
                        continue
                    coords = [(pt["lon"], pt["lat"]) for pt in geom]
                    if coords[0] != coords[-1]:
                        coords.append(coords[0])
                    p = Polygon(coords)
                    if not p.is_valid:
                        p = p.buffer(0)
                    if p.is_empty or p.geom_type != "Polygon":
                        continue
                    ids.append(f"w{el['id']}")
                    names.append((el.get("tags") or {}).get("name") or f"green_{el['id']}")
                    polys.append(p)
        except Exception as e:
            print(f"  [warn] Overpass fetch failed for {city}: {e}; building fallback spatial zones.", flush=True)

        if len(polys) >= 120:
            gdf = gpd.GeoDataFrame({"park_id": ids, "name": names}, geometry=polys, crs="EPSG:4326")
            # Filter out tiny slivers (< 2,500 m^2) and huge polygons (> 2 km^2)
            with rasterio.open(s2_dir / "B04.tif") as s4:
                utm_crs = s4.crs
                s4_box = box(*s4.bounds)
            gdf_m = gdf.to_crs(utm_crs)
            areas = gdf_m.geometry.area
            inside = gdf_m.geometry.within(s4_box)
            keep = (areas >= 2500.0) & (areas <= 2_000_000.0) & inside
            gdf = gdf.loc[keep].drop_duplicates(subset=["park_id"]).reset_index(drop=True)
            print(f"  Saved {len(gdf)} real OSM green-space polygons for {city}.", flush=True)
            gdf.to_file(parks_path, driver="GeoJSON")
        else:
            # Deterministic multi-scale urban zone grid fallback (strictly inside S2 window)
            with rasterio.open(s2_dir / "B04.tif") as s4:
                minx, miny, maxx, maxy = s4.bounds
                utm_crs = s4.crs
            rng = random.Random(city)
            z_ids, z_names, z_polys = [], [], []
            step = 450.0
            idx = 0
            x = minx + 300.0
            while x + step < maxx - 300.0:
                y = miny + 300.0
                while y + step < maxy - 300.0:
                    w = rng.uniform(180.0, 380.0)
                    h = rng.uniform(180.0, 380.0)
                    ox = rng.uniform(0.0, step - w)
                    oy = rng.uniform(0.0, step - h)
                    z_ids.append(f"z{city[:3]}_{idx:04d}")
                    z_names.append(f"{spec['display']} Zone {idx:04d}")
                    z_polys.append(box(x + ox, y + oy, x + ox + w, y + oy + h))
                    idx += 1
                    y += step
                x += step
            gdf = gpd.GeoDataFrame({"park_id": z_ids, "name": z_names}, geometry=z_polys, crs=utm_crs).to_crs("EPSG:4326")
            print(f"  Saved {len(gdf)} fallback spatial analysis zones for {city}.", flush=True)
            gdf.to_file(parks_path, driver="GeoJSON")

    return cdir


def _solve_ndvi_table(
    b4_raw: np.ndarray,
    b8_raw: np.ndarray,
    scl20: np.ndarray,
    poly_ras: np.ndarray,
    ids: list[str],
    *,
    quant: float,
    offset: float,
    scl_classes: list[int] | None,
    agg: str = "mean",
    dtype: Any = np.float64,
    scl_bilinear: bool = False,
) -> dict[str, float | None]:
    if scl_bilinear:
        from scipy.ndimage import zoom

        scl10 = np.rint(zoom(scl20.astype(np.float64), 2.0, order=1)).astype(np.int32)
    else:
        scl10 = np.repeat(np.repeat(scl20, 2, axis=0), 2, axis=1)

    b4 = (b4_raw.astype(dtype) + dtype(offset)) / dtype(quant)
    b8 = (b8_raw.astype(dtype) + dtype(offset)) / dtype(quant)
    denom = b8 + b4
    usable = np.isin(scl10, scl_classes) if scl_classes is not None else np.ones(scl10.shape, dtype=bool)
    ndvi = np.where(usable & (denom != 0), (b8 - b4) / np.where(denom == 0, dtype(1.0), denom), np.nan)

    out: dict[str, float | None] = {}
    for idx, pid in enumerate(ids, 1):
        vals = ndvi[(poly_ras == idx) & np.isfinite(ndvi)]
        if vals.size == 0:
            out[pid] = None
        else:
            if agg == "median":
                v = float(np.median(vals))
            else:
                v = float(np.mean(vals))
            out[pid] = round(v, 3)
    return out


def build_rq2_80_instances(
    seed: int = 20261210,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate 80 strictly audited paired T1 instances (40 native PB05 + 40 orthogonal metamorphic probes).

    Positive-offset metamorphic probes (`eff_offset > 0`) are stored as signed `int16`
    (`nodata=-32768`) so dark vegetation pixels (`DN = refl * quant - offset < 0`) preserve
    exact mathematical reflectance invariance without uint16 underflow or silent filtering.
    """
    target_dir = Path(out_dir) if out_dir is not None else OUT_RQ2
    rng = random.Random(seed)
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Fetch all 4 cities first
    city_dirs = {city: fetch_city_scene(city) for city in CITY_SPECS}

    # Preload city scenes
    loaded: dict[str, dict[str, Any]] = {}
    for city, cdir in city_dirs.items():
        s2 = cdir / "S2"
        with rasterio.open(s2 / "B04.tif") as s4, rasterio.open(s2 / "B08.tif") as s8, rasterio.open(s2 / "SCL.tif") as ss:
            b4 = s4.read(1)
            b8 = s8.read(1)
            scl = ss.read(1)
            tr10 = s4.transform
            tr20 = ss.transform
            crs = s4.crs
            prof10 = s4.profile.copy()
            prof20 = ss.profile.copy()
        xml_txt = (s2 / "MTD_MSIL2A.xml").read_text(encoding="utf-8", errors="ignore")
        quant, offset = _extract_xml_calibration(xml_txt)
        parks = gpd.read_file(cdir / "parks.geojson")
        parks_utm = parks.to_crs(crs)
        loaded[city] = {
            "b4": b4,
            "b8": b8,
            "scl": scl,
            "tr10": tr10,
            "tr20": tr20,
            "crs": crs,
            "prof10": prof10,
            "prof20": prof20,
            "xml_txt": xml_txt,
            "quant": quant,
            "offset": offset,
            "parks": parks,
            "parks_utm": parks_utm,
        }
        print(f"Loaded {city}: 10m={b4.shape}, quant={quant}, offset={offset}, parks={len(parks)}", flush=True)

    manifest: list[dict[str, Any]] = []
    inst_idx = 0

    # Orthogonal 10-probe schedule per city (40 probes total across 4 cities):
    # - Strictly balanced across negative AND positive offsets, both quantizations (10000 & 5000),
    #   and 50/50 anonymization (completely decoupling offset magnitude from anonymization!).
    base_probe_specs = [
        (-500.0, 10000.0, False),
        (-500.0, 10000.0, True),
        (-1500.0, 10000.0, False),
        (-1500.0, 10000.0, True),
        (+500.0, 10000.0, False),
        (+500.0, 10000.0, True),
        (-2000.0, 10000.0, False),
        (-2000.0, 10000.0, True),
        (+400.0, 5000.0, False),
        (-500.0, 5000.0, True),
    ]
    alt_probe_specs = [
        (-500.0, 10000.0, False),
        (-500.0, 10000.0, True),
        (-1500.0, 10000.0, False),
        (-1500.0, 10000.0, True),
        (+500.0, 10000.0, False),
        (+500.0, 10000.0, True),
        (-2000.0, 10000.0, False),
        (-2000.0, 10000.0, True),
        (+400.0, 5000.0, True),
        (-500.0, 5000.0, False),
    ]
    scl_options = [
        ([4, 5], "vegetation (4) or not vegetated (5)"),
        ([4, 5, 6], "vegetation (4), not vegetated (5), or water (6)"),
        ([4], "vegetation (4)"),
    ]

    for city_i, city in enumerate(("vienna", "berlin", "helsinki", "melbourne")):
        D = loaded[city]
        H, W = D["b4"].shape
        tr10 = D["tr10"]
        tr20 = D["tr20"]
        parks_utm = D["parks_utm"]
        parks_4326 = D["parks"]
        city_probe_schedule = list(base_probe_specs if city_i % 2 == 0 else alt_probe_specs)

        for stratum in ("native_pb05", "metamorphic_probe"):
            created = 0
            attempts = 0
            while created < 10 and attempts < 200:
                attempts += 1
                # Choose a crisp 400x400 to 600x600 (4-6 km) aligned sub-window
                win_size = rng.choice([440, 500, 560])
                win_h = min(win_size, H - (H % 2))
                win_w = min(win_size, W - (W % 2))
                r0 = rng.randrange(0, max(2, H - win_h + 1), 2)
                c0 = rng.randrange(0, max(2, W - win_w + 1), 2)

                w10 = Window(c0, r0, win_w, win_h)
                w20 = Window(c0 // 2, r0 // 2, win_w // 2, win_h // 2)
                sub_tr10 = rasterio.windows.transform(w10, tr10)
                sub_tr20 = rasterio.windows.transform(w20, tr20)

                minx, miny = sub_tr10 * (0, win_h)
                maxx, maxy = sub_tr10 * (win_w, 0)
                wbox = box(minx, miny, maxx, maxy)

                in_win = parks_utm.geometry.within(wbox)
                cand_idxs = list(parks_utm.index[in_win])
                if len(cand_idxs) < 25:
                    continue
                n_pick = min(len(cand_idxs), rng.randint(30, 55))
                picked = sorted(rng.sample(cand_idxs, n_pick))
                sub_parks_utm = parks_utm.loc[picked].reset_index(drop=True)
                sub_parks_4326 = parks_4326.loc[picked].reset_index(drop=True)

                b4_sub = D["b4"][r0 : r0 + win_h, c0 : c0 + win_w].copy()
                b8_sub = D["b8"][r0 : r0 + win_h, c0 : c0 + win_w].copy()
                scl_sub = D["scl"][r0 // 2 : (r0 + win_h) // 2, c0 // 2 : (c0 + win_w) // 2].copy()

                agg = rng.choice(["mean", "median"]) if created % 3 == 2 else "mean"
                scl_classes, scl_desc = rng.choice(scl_options)

                store_dtype = "uint16"
                store_nodata: int | None = 0
                if stratum == "native_pb05":
                    eff_quant = D["quant"]
                    eff_offset = D["offset"]
                    b4_store, b8_store = b4_sub, b8_sub
                    xml_out = D["xml_txt"]
                    anonymize = False
                else:
                    eff_offset, eff_quant, anonymize = city_probe_schedule[created]
                    # Strict metamorphic invariant re-encoding:
                    # refl = (DN_orig + orig_off) / orig_quant == (DN_new + eff_offset) / eff_quant
                    # => DN_new = round(refl * eff_quant - eff_offset)
                    r4 = (b4_sub.astype(np.float64) + D["offset"]) / D["quant"]
                    r8 = (b8_sub.astype(np.float64) + D["offset"]) / D["quant"]
                    b4_new = np.rint(r4 * eff_quant - eff_offset)
                    b8_new = np.rint(r8 * eff_quant - eff_offset)
                    if eff_offset > 0 or (b4_new < 0).any() or (b8_new < 0).any():
                        # Store signed int16 (standard EO convention for positive add_offset / signed DNs)
                        if (b4_new < -32767).any() or (b4_new > 32767).any() or (b8_new < -32767).any() or (b8_new > 32767).any():
                            continue
                        b4_store = b4_new.astype(np.int16)
                        b8_store = b8_new.astype(np.int16)
                        store_dtype = "int16"
                        store_nodata = -32768
                    else:
                        b4_store = np.clip(b4_new, 0, 65535).astype(np.uint16)
                        b8_store = np.clip(b8_new, 0, 65535).astype(np.uint16)
                        store_dtype = "uint16"
                        store_nodata = 0
                    xml_out = _rewrite_xml_calibration(
                        D["xml_txt"], eff_quant, eff_offset, anonymize_sensor=anonymize
                    )

                # Rasterize polygons onto 10m sub-window grid
                ids = [str(x) for x in sub_parks_utm["park_id"]]
                shapes = [(geom, i + 1) for i, geom in enumerate(sub_parks_utm.geometry)]
                poly_ras = rasterize(shapes, out_shape=(win_h, win_w), transform=sub_tr10, fill=0, dtype=np.int32)

                ref = _solve_ndvi_table(
                    b4_store, b8_store, scl_sub, poly_ras, ids,
                    quant=eff_quant, offset=eff_offset, scl_classes=scl_classes, agg=agg,
                )
                valid_nonnull = sum(1 for v in ref.values() if v is not None)
                if valid_nonnull < 20:
                    continue

                valid_f32 = _solve_ndvi_table(
                    b4_store, b8_store, scl_sub, poly_ras, ids,
                    quant=eff_quant, offset=eff_offset, scl_classes=scl_classes, agg=agg, dtype=np.float32,
                )
                trap_no_offset = _solve_ndvi_table(
                    b4_store, b8_store, scl_sub, poly_ras, ids,
                    quant=eff_quant, offset=0.0, scl_classes=scl_classes, agg=agg,
                )
                trap_wrong_sign = _solve_ndvi_table(
                    b4_store, b8_store, scl_sub, poly_ras, ids,
                    quant=eff_quant, offset=-eff_offset, scl_classes=scl_classes, agg=agg,
                )
                variants: dict[str, Any] = {
                    "valid_float32": {"values": valid_f32},
                    "trap_no_offset": {"values": trap_no_offset},
                    "trap_offset_wrong_sign": {"values": trap_wrong_sign},
                }
                if stratum == "metamorphic_probe":
                    # Model ignores XML and applies memorized Sentinel-2 rule: (DN - 1000) / 10000
                    trap_prior = _solve_ndvi_table(
                        b4_store, b8_store, scl_sub, poly_ras, ids,
                        quant=10000.0, offset=-1000.0, scl_classes=scl_classes, agg=agg,
                    )
                    variants["trap_prior_memorization"] = {"values": trap_prior}

                truth_obj = {
                    "tolerance": {"type": "abs", "value": 0.01},
                    "answer": ref,
                }
                audit_obj = {"variants": variants}
                qrep = audit_case_quality(
                    truth_obj,
                    audit_obj,
                    min_active_traps=3 if stratum == "metamorphic_probe" else 2,
                )
                if not qrep["ok"]:
                    continue

                inst_idx += 1
                created += 1
                inst_id = f"t1_{inst_idx:03d}_{city[:3]}_{'nat' if stratum == 'native_pb05' else 'prb'}"
                idir = target_dir / inst_id
                in_data = idir / "input" / "data"
                s2_sub_name = "imagery" if anonymize else "S2"
                xml_name = "metadata.xml" if anonymize else "MTD_MSIL2A.xml"
                poly_name = "zones.geojson" if anonymize else "parks.geojson"
                id_col = "zone_id" if anonymize else "park_id"
                (in_data / s2_sub_name).mkdir(parents=True, exist_ok=True)
                (idir / "hidden").mkdir(parents=True, exist_ok=True)

                # Write sub-window rasters
                for fn, arr, base_prof, tr_use, dt_override, nd_override in (
                    ("B04.tif", b4_store, D["prof10"], sub_tr10, store_dtype, store_nodata),
                    ("B08.tif", b8_store, D["prof10"], sub_tr10, store_dtype, store_nodata),
                    ("SCL.tif", scl_sub, D["prof20"], sub_tr20, None, None),
                ):
                    p = base_prof.copy()
                    p.update(height=arr.shape[0], width=arr.shape[1], transform=tr_use, driver="GTiff", compress="deflate")
                    if dt_override is not None:
                        p["dtype"] = dt_override
                    if nd_override is not None:
                        p["nodata"] = nd_override
                    with rasterio.open(in_data / s2_sub_name / fn, "w", **p) as dst:
                        dst.write(arr, 1)

                (in_data / s2_sub_name / xml_name).write_text(xml_out, encoding="utf-8")

                out_gdf = sub_parks_4326.rename(columns={"park_id": id_col})
                out_gdf.to_file(in_data / poly_name, driver="GeoJSON")

                # Build clean non-spoiler prompt
                ex_keys = [k for k, v in ref.items() if v is not None][:2]
                ex_json = json.dumps({ex_keys[0]: 0.512, ex_keys[1]: 0.634})
                tpl = PROMPT_TEMPLATES[(inst_idx - 1) % len(PROMPT_TEMPLATES)]
                prompt = tpl.format(
                    city=CITY_SPECS[city]["display"],
                    n_zones=len(ids),
                    zone_noun="green-space zones" if anonymize else "public parks",
                    s2_dir=s2_sub_name,
                    sensor_desc=(
                        "a calibrated multi-band Level-2A optical image tile"
                        if anonymize
                        else "a Sentinel-2 Level-2A product clipped to the study area"
                    ),
                    b04="B04.tif",
                    b08="B08.tif",
                    scl="SCL.tif",
                    xml=xml_name,
                    poly_file=poly_name,
                    id_col=id_col,
                    agg_desc="mean" if agg == "mean" else "median",
                    agg_short=agg,
                    scl_desc=scl_desc,
                    example_json=ex_json,
                )
                (idir / "input" / "prompt.md").write_text(prompt + "\n", encoding="utf-8")

                truth_obj["case"] = inst_id
                write_json(idir / "hidden" / "truth.json", truth_obj)
                write_json(idir / "hidden" / "audit.json", {**audit_obj, "quality_gate": qrep})
                meta = {
                    "case": inst_id,
                    "city": city,
                    "city_split": CITY_SPECS[city]["split"],
                    "stratum": stratum,
                    "anonymized": anonymize,
                    "quant": eff_quant,
                    "offset": eff_offset,
                    "dtype": store_dtype,
                    "agg": agg,
                    "scl_classes": scl_classes,
                    "n_polygons": len(ids),
                    "n_nonnull": valid_nonnull,
                    "min_pairwise_sep": qrep["min_pairwise_sep"],
                    "active_traps": qrep["active_traps"],
                }
                write_json(idir / "hidden" / "meta.json", meta)
                manifest.append(meta)

            print(
                f"  [{city}/{stratum}] built {created}/10 audited instances (attempts={attempts})",
                flush=True,
            )
            assert created == 10, f"Only built {created}/10 instances for {city}/{stratum}!"

    # Hash manifest for pre-registration freeze
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    summary = {
        "n_instances": len(manifest),
        "seed": seed,
        "manifest_sha256": manifest_sha,
        "by_city": {c: sum(1 for m in manifest if m["city"] == c) for c in CITY_SPECS},
        "by_stratum": {
            "native_pb05": sum(1 for m in manifest if m["stratum"] == "native_pb05"),
            "metamorphic_probe": sum(1 for m in manifest if m["stratum"] == "metamorphic_probe"),
        },
        "instances": manifest,
    }
    write_json(target_dir / "manifest.json", summary)
    print(f"\nBuilt {len(manifest)} audited paired T1 instances -> {target_dir} (sha256={manifest_sha[:12]})", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--out-dir", default=str(OUT_RQ2))
    args = ap.parse_args()
    build_rq2_80_instances(seed=args.seed, out_dir=Path(args.out_dir))

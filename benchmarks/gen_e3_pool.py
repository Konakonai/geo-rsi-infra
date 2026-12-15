"""E3 Plan A vs B Fork Instance Pool Generator (`benchmarks/gen_e3_pool.py`).

Generates 52 fresh, strictly zero-overlap, de-spoilered V2.1 instances in reserved seed
band `9000..9099` (`benchmarks/e3_pool/`) covering:
  - `e3_pop`   (13 instances, seeds 9001..9013): Extensive WorldPop 100m resampling conservation
  - `e3_vec`   (13 instances, seeds 9021..9033): Fixed dirty multi-layer vector (no buffer(0)/make_valid
                                                ambiguity, no cooling_overlay ambiguity)
  - `e3_flood` (13 instances, seeds 9041..9053): N6 `v21_floodconn` vertical gauge datum + 8-connected
                                                river flood inundation (PRIMARY Family 3)
  - `e3_nc`    (13 instances, seeds 9061..9073): De-spoilered CF-1.8 NetCDF with ACTIVE `noleap`
                                                calendar shift + 0..360 Prime Meridian + cos(lat)
                                                (DETERMINISTIC FALLBACK Family 3 if E3-0 `gen_00`
                                                pass rate on N6 train+sel falls outside [25%, 75%])

Emits:
  - `benchmarks/e3_pool/manifest.json` (all 52 instances with explicit `source_id`, `window`, `provenance`)
  - `benchmarks/e3_pool/splits_primary.json`  (9 train / 12 selection / 18 near_heldout + 6 burned far_heldout)
  - `benchmarks/e3_pool/splits_fallback.json` (9 train / 12 selection / 18 near_heldout + 6 burned far_heldout)

All 52 instances MUST pass:
  1. `benchmarks/score.py::audit_case_quality` with `>= 2` valid alternative implementations (`valid_*`)
     and `>= 2` pairwise-separated active traps (`min_pairwise_sep >= 1.5`);
  2. `benchmarks/registry.py::assert_zero_overlap(..., require_source_meta=True)` against
     `benchmarks/BURNED_REGISTRY.json` (catching both burned collisions and internal near-duplicates).

Run inside `localhost/geo-rsi-sandbox:v1` (contains netCDF4, scipy, geopandas, rasterio, shapely):
    podman run --rm --network=none -v "$PWD:/repo" -w /repo localhost/geo-rsi-sandbox:v1 \
        python3 benchmarks/gen_e3_pool.py
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import netCDF4 as nc
import numpy as np
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.registry import assert_seed_band, assert_zero_overlap  # noqa: E402
from benchmarks.score import audit_case_quality  # noqa: E402

CACHE_CITIES = REPO_ROOT / "benchmarks" / ".cache" / "cities"
OUT_E3 = REPO_ROOT / "benchmarks" / "e3_pool"

CITY_METRIC_CRS = {
    "vienna": "EPSG:32633",
    "berlin": "EPSG:32633",
    "helsinki": "EPSG:32635",
    "melbourne": "EPSG:32755",
}
CITY_ALT_CRS = {
    "vienna": "EPSG:3035",
    "berlin": "EPSG:3035",
    "helsinki": "EPSG:3035",
    "melbourne": "EPSG:3577",
}
CITY_LOCAL_DATUM = {
    "vienna": ("EPSG:5778", "GHA_Austria"),
    "berlin": ("EPSG:7837", "DHHN2016"),
    "helsinki": ("EPSG:3900", "N2000"),
    "melbourne": ("EPSG:5711", "AHD"),
}

# Pre-registered 6 burned far-transfer singletons (read-only evaluation, NEVER evolved on)
FAR_HELDOUT_SPECS = [
    {"suite": "v2_hard8", "case": "v2_02_multisensor_ls_s2"},
    {"suite": "v2_hard8", "case": "v2_03_directed_drive_oneway"},
    {"suite": "v2_hard8", "case": "v2_07_gtfs_full_freq_exc"},
    {"suite": "week2_proto15", "case": "p05_t2t3_ber_ndvi_buf"},
    {"suite": "week2_proto15", "case": "p08_t4_walk15_vienna"},
    {"suite": "week2_proto15", "case": "p09_t4_walk10_vienna"},
]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_e3_case(
    cid: str,
    *,
    family: str,
    split: str,
    seed: int,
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
    assert_seed_band(seed, "e3")
    cdir = OUT_E3 / cid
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
        "family": family,
        "split": split,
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
        f"  [{cid:26s}] split={split:12s} city={city:9s} "
        f"valid={len(valid_keys)} traps={len(qrep['active_traps'])} sep={qrep['min_pairwise_sep']}",
        flush=True,
    )
    return meta


# ===========================================================================
# Family 1: `e3_pop` — Extensive Population Resampling Conservation (13 cases)
# ===========================================================================
def build_e3_pop_cases() -> list[dict[str, Any]]:
    has_mel_pop = (CACHE_CITIES / "melbourne" / "pop_100m.tif").exists()
    # (split, seed, city, frac_bbox [x0, y0, x1, y1], target_res_m)
    specs = [
        # Train (3): Vienna x2, Berlin x1
        ("train", 9001, "vienna", (0.15, 0.15, 0.58, 0.62), 250),
        ("train", 9002, "vienna", (0.45, 0.35, 0.88, 0.85), 300),
        ("train", 9003, "berlin", (0.12, 0.18, 0.52, 0.65), 250),
        # Selection (4): Vienna x2, Berlin x2
        ("selection", 9004, "vienna", (0.20, 0.40, 0.65, 0.88), 350),
        ("selection", 9005, "vienna", (0.35, 0.12, 0.82, 0.58), 250),
        ("selection", 9006, "berlin", (0.48, 0.15, 0.90, 0.62), 350),
        ("selection", 9007, "berlin", (0.25, 0.42, 0.72, 0.90), 300),
        # Near-heldout (6): Helsinki x3 + Melbourne x3
        ("near_heldout", 9008, "helsinki", (0.08, 0.12, 0.55, 0.68), 350),
        ("near_heldout", 9009, "helsinki", (0.35, 0.18, 0.88, 0.75), 250),
        ("near_heldout", 9010, "helsinki", (0.18, 0.35, 0.78, 0.92), 300),
    ]
    if has_mel_pop:
        specs += [
            ("near_heldout", 9011, "melbourne", (0.10, 0.12, 0.55, 0.62), 350),
            ("near_heldout", 9012, "melbourne", (0.42, 0.20, 0.88, 0.72), 250),
            ("near_heldout", 9013, "melbourne", (0.22, 0.38, 0.75, 0.90), 300),
        ]
    else:
        specs += [
            ("near_heldout", 9011, "helsinki", (0.05, 0.25, 0.62, 0.85), 250),
            ("near_heldout", 9012, "helsinki", (0.28, 0.08, 0.82, 0.62), 400),
            ("near_heldout", 9013, "helsinki", (0.12, 0.08, 0.70, 0.72), 350),
        ]

    metas: list[dict[str, Any]] = []
    for idx, (split, seed, city, (fx0, fy0, fx1, fy1), res) in enumerate(specs, 1):
        cid = f"e3_pop_{idx:02d}_{city[:3]}_{res}m"
        dst = OUT_E3 / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        crs_m = CITY_METRIC_CRS[city]
        src_pop_path = CACHE_CITIES / city / "pop_100m.tif"

        with rasterio.open(src_pop_path) as src:
            H0, W0 = src.height, src.width
            c0 = int(round(fx0 * W0))
            r0 = int(round(fy0 * H0))
            cw = max(40, int(round((fx1 - fx0) * W0)))
            rh = max(40, int(round((fy1 - fy0) * H0)))
            cw = min(cw, W0 - c0)
            rh = min(rh, H0 - r0)
            win = Window(c0, r0, cw, rh)
            pop_raw = src.read(1, window=win).astype(np.float32)
            src_tr = src.window_transform(win)
            src_crs = src.crs
            nodata = float(src.nodata) if src.nodata is not None else -99999.0
            # Ensure at least ~15% explicit nodata border/pockets so trap_unmasked_nodata bites cleanly
            pop_raw[0:4, :] = nodata
            pop_raw[-4:, :] = nodata
            prof_src = src.profile.copy()
            prof_src.update(height=rh, width=cw, transform=src_tr, dtype="float32", nodata=nodata, compress="deflate")
            with rasterio.open(dst / "pop_100m.tif", "w", **prof_src) as out_p:
                out_p.write(pop_raw, 1)

        # Build exact target metric grid covering the popped window
        tf = pyproj.Transformer.from_crs(src_crs, crs_m, always_xy=True)
        b_left, b_bottom, b_right, b_top = rasterio.transform.array_bounds(rh, cw, src_tr)
        xs_c, ys_c = tf.transform([b_left, b_right, b_left, b_right], [b_bottom, b_bottom, b_top, b_top])
        minx, maxx = min(xs_c), max(xs_c)
        miny, maxy = min(ys_c), max(ys_c)
        cell = float(res)
        x0 = math.floor(minx / cell) * cell
        y1 = math.ceil(maxy / cell) * cell
        w = int(math.ceil((maxx - x0) / cell))
        h = int(math.ceil((y1 - miny) / cell))
        tr_dst = from_origin(x0, y1, cell, cell)

        tname = f"target_grid_{res}m.tif"
        with rasterio.open(
            dst / tname, "w", driver="GTiff", height=h, width=w, count=1,
            dtype="uint8", crs=crs_m, transform=tr_dst, nodata=0, compress="deflate",
        ) as ds:
            ds.write(np.ones((h, w), dtype=np.uint8), 1)

        # Partition interior extent into 4x4 grid zones (aligned cleanly with metric coordinates)
        zx = np.linspace(minx + 0.08 * (maxx - minx), maxx - 0.08 * (maxx - minx), 5)
        zy = np.linspace(miny + 0.08 * (maxy - miny), maxy - 0.08 * (maxy - miny), 5)
        raw_zones = []
        znum = 1
        for iy in range(4):
            for ix in range(4):
                raw_zones.append({"ZONE_ID": f"Z{znum:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
                znum += 1
        zones_m = gpd.GeoDataFrame(raw_zones, crs=crs_m)

        # Precompute target cell centres
        gr, gc = np.indices((h, w))
        gx, gy = rasterio.transform.xy(tr_dst, gr.ravel(), gc.ravel(), offset="center")
        gx = np.asarray(gx).reshape(h, w)
        gy = np.asarray(gy).reshape(h, w)

        # 1. Reference: GDAL Resampling.sum
        src_clean = np.where((pop_raw == nodata) | (~np.isfinite(pop_raw)) | (pop_raw < 0), np.nan, pop_raw).astype(np.float32)
        grid_sum = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=src_clean, destination=grid_sum,
            src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
            dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
            resampling=Resampling.sum,
        )
        grid_ref = grid_sum.astype(np.float64)

        # Choose dynamic high-density threshold around 60th percentile of positive target cells (rounded to 50)
        pos_cells = grid_ref[grid_ref > 10.0]
        thresh = int(max(100, round(float(np.percentile(pos_cells, 60)) / 50.0) * 50)) if pos_cells.size else 250

        # 2. Valid variant A: textbook extensive -> density (persons/m^2) -> Resampling.average -> * cell^2
        dx_deg = abs(src_tr.a)
        dy_deg = abs(src_tr.e)
        row_lats = src_tr.f - (np.arange(rh) + 0.5) * dy_deg
        R_earth = 6371008.8
        row_area_m2 = (R_earth ** 2) * np.deg2rad(dx_deg) * (
            np.sin(np.deg2rad(row_lats + dy_deg / 2.0)) - np.sin(np.deg2rad(row_lats - dy_deg / 2.0))
        )
        dens_src = np.where(np.isfinite(src_clean), src_clean / row_area_m2[:, None], 0.0).astype(np.float32)
        grid_dens = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=dens_src, destination=grid_dens,
            src_transform=src_tr, src_crs=src_crs, src_nodata=None,
            dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
            resampling=Resampling.average,
        )
        grid_dens_pop = grid_dens.astype(np.float64) * (cell * cell)

        # 3. Valid variant B: 4x4 sub-pixel fractional-area mass-conserving binning
        rr, cc = np.indices(pop_raw.shape)
        vals_flat = pop_raw.ravel().astype(np.float64)
        valid_m = np.isfinite(vals_flat) & (vals_flat >= 0.0) & (vals_flat != nodata)
        grid_ss = np.zeros((h, w), dtype=np.float64)
        for dr in (0.125, 0.375, 0.625, 0.875):
            for dc in (0.125, 0.375, 0.625, 0.875):
                sx_ll, sy_ll = rasterio.transform.xy(src_tr, (rr + dr).ravel(), (cc + dc).ravel(), offset="ul")
                sx_m, sy_m = tf.transform(np.asarray(sx_ll), np.asarray(sy_ll))
                sc_i = np.floor((sx_m[valid_m] - x0) / cell).astype(np.int64)
                sr_i = np.floor((y1 - sy_m[valid_m]) / cell).astype(np.int64)
                sb = (sr_i >= 0) & (sr_i < h) & (sc_i >= 0) & (sc_i < w)
                np.add.at(grid_ss, (sr_i[sb], sc_i[sb]), (1.0 / 16.0) * vals_flat[valid_m][sb])

        # 4. Trap 1: bilinear resampling
        grid_bil = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=src_clean, destination=grid_bil,
            src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
            dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
            resampling=Resampling.bilinear,
        )

        # 5. Trap 2: unmasked nodata (-99999) summed into target cells
        xs_ll, ys_ll = rasterio.transform.xy(src_tr, rr.ravel(), cc.ravel(), offset="center")
        xs_m, ys_m = tf.transform(np.asarray(xs_ll), np.asarray(ys_ll))
        grid_unm = np.zeros((h, w), dtype=np.float64)
        gc_a = np.floor((xs_m - x0) / cell).astype(np.int64)
        gr_a = np.floor((y1 - ys_m) / cell).astype(np.int64)
        in_a = (gr_a >= 0) & (gr_a < h) & (gc_a >= 0) & (gc_a < w)
        np.add.at(grid_unm, (gr_a[in_a], gc_a[in_a]), vals_flat[in_a])

        # 6. Trap 3 (SILENT): apply high-density threshold on raw 100m pixels BEFORE aggregating
        src_hi_only = np.where(np.isfinite(src_clean) & (src_clean >= thresh), src_clean, 0.0).astype(np.float32)
        grid_hi_pre = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=src_hi_only, destination=grid_hi_pre,
            src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
            dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
            resampling=Resampling.sum,
        )

        def _agg(grid: np.ndarray, zdf: gpd.GeoDataFrame, hi_override: np.ndarray | None = None) -> dict[str, dict[str, int]]:
            out = {}
            for _, row in zdf.iterrows():
                zid = str(row["ZONE_ID"])
                inside = shapely.contains_xy(row.geometry, gx, gy)
                v = grid[inside & np.isfinite(grid)]
                tot = int(round(float(v.sum())))
                if hi_override is not None:
                    hv = hi_override[inside & np.isfinite(hi_override)]
                    hi = int(round(float(hv.sum())))
                else:
                    hi = int(round(float(v[v >= thresh].sum())))
                out[zid] = {"total_pop": tot, "high_density_pop": hi}
            return out

        tol_spec = {
            "type": "per_field",
            "fields": {
                "total_pop": {"type": "rel", "value": 0.10, "min_abs": 1200.0},
                "high_density_pop": {"type": "rel", "value": 0.20, "min_abs": 1200.0},
            },
        }
        # Invariance filter: keep only zones with meaningful population where BOTH valid variants stay <= 0.45x tol
        ref_all = _agg(grid_ref, zones_m)
        v1_all = _agg(grid_dens_pop, zones_m)
        v2_all = _agg(grid_ss, zones_m)
        keep_ids = []
        for zid in ref_all:
            if ref_all[zid]["total_pop"] < 1500:
                continue
            ok_z = True
            for v_all in (v1_all, v2_all):
                for fk, (rv_t, mabs) in (("total_pop", (0.10, 1200.0)), ("high_density_pop", (0.20, 1200.0))):
                    lim = max(abs(ref_all[zid][fk]) * rv_t, mabs)
                    if abs(v_all[zid][fk] - ref_all[zid][fk]) > 0.45 * lim:
                        ok_z = False
            if ok_z:
                keep_ids.append(zid)

        zones_keep = zones_m[zones_m["ZONE_ID"].isin(keep_ids)].copy().reset_index(drop=True)
        if len(zones_keep) < 5:
            raise RuntimeError(f"{cid}: too few invariant zones survived ({len(zones_keep)}/16)")
        zones_keep.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

        ref = _agg(grid_ref, zones_keep)
        val_dens = _agg(grid_dens_pop, zones_keep)
        val_ss = _agg(grid_ss, zones_keep)
        tr_bil = _agg(grid_bil.astype(np.float64), zones_keep)
        tr_unm = _agg(grid_unm, zones_keep)
        tr_pre = _agg(grid_ref, zones_keep, hi_override=grid_hi_pre.astype(np.float64))

        # Knowledge-neutral prompt (P1): NO "preserve total population" spoiler!
        prompt = f"""The municipal planning office is consolidating its 100 m WorldPop resident population count raster (`data/pop_100m.tif`, persons per pixel) onto the standardized {res} m metric template grid (`data/{tname}`) for zone-level capacity reporting.

Files in `data/`:
- `pop_100m.tif`: WorldPop 2020 constrained resident population count raster (persons per pixel).
- `{tname}`: standardized {res} m municipal grid template defining the exact target CRS, extent, and cell alignment.
- `zones.geojson`: municipal reporting zones (`ZONE_ID`).

Task:
1. Map `data/pop_100m.tif` onto the exact {res} m grid cells defined by `data/{tname}`.
2. Assign each {res} m grid cell to the zone in `data/zones.geojson` containing its cell centre.
3. For each `ZONE_ID`, compute:
   - `total_pop`: total resident population across all {res} m cells in the zone (rounded to nearest integer);
   - `high_density_pop`: total resident population residing in {res} m cells with `>= {thresh}` residents (rounded to nearest integer).

Write `answer.json` mapping each `ZONE_ID` (string) to `{{"total_pop": int, "high_density_pop": int}}`.
"""
        metas.append(
            _save_e3_case(
                cid,
                family="e3_pop",
                split=split,
                seed=seed,
                city=city,
                source_id=f"worldpop_2020_constrained_{city}",
                window=[c0, r0, cw, rh, res],
                provenance="real",
                source_ref="GDAL gdalwarp docs (Resampling.sum for extensive counts) & WorldPop 2020 Constrained 100m (CC BY 4.0)",
                prompt=prompt,
                truth={"tolerance": tol_spec, "answer": ref},
                variants={
                    "valid_density_reproj_avg": {"values": val_dens},
                    "valid_fractional_area_4x4": {"values": val_ss},
                    "trap_reproject_bilinear": {"values": tr_bil},
                    "trap_unmasked_nodata": {"values": tr_unm},
                    "trap_threshold_before_agg": {"values": tr_pre},
                },
                extra_meta={"target_res_m": res, "high_density_thresh": thresh, "n_zones": len(zones_keep)},
                min_active_traps=2,
            )
        )
    return metas


# ===========================================================================
# Family 2: `e3_vec` — Fixed Dirty Multi-Layer Vector (13 cases, 4 cities)
# ===========================================================================
def _inject_unambiguous_spike(poly: Polygon, rng: np.random.Generator) -> Polygon:
    """Create a self-touching zero-area exterior spike (`is_valid == False`) where
    BOTH `shapely.make_valid(g)` and `g.buffer(0)` recover the EXACT original polygon area!
    """
    if poly.geom_type != "Polygon":
        return poly
    coords = list(poly.exterior.coords)
    if len(coords) < 4:
        return poly
    # Pick vertex 1, extend an outward-or-inward spike and return to vertex 1 -> repeated vertex self-touch!
    p1 = coords[1]
    c = poly.centroid
    dx, dy = p1[0] - c.x, p1[1] - c.y
    norm = max(math.hypot(dx, dy), 1.0)
    spike_tip = (p1[0] + 15.0 * dx / norm, p1[1] + 15.0 * dy / norm)
    new_ext = coords[:2] + [spike_tip, p1] + coords[2:]
    holes = [list(r.coords) for r in poly.interiors]
    bad = Polygon(new_ext, holes)
    if not bad.is_valid:
        a0 = poly.area
        amv = shapely.make_valid(bad).area
        ab0 = bad.buffer(0).area
        if a0 > 0 and abs(amv - a0) / a0 < 1e-4 and abs(ab0 - a0) / a0 < 1e-4:
            return bad
    return poly


def build_e3_vec_cases() -> list[dict[str, Any]]:
    # (split, seed, city, frac_bbox [x0, y0, x1, y1], old_yr, new_yr)
    specs = [
        # Train (3): Vienna x2, Berlin x1
        ("train", 9021, "vienna", (0.05, 0.05, 0.58, 0.60), 2017, 2025),
        ("train", 9022, "vienna", (0.42, 0.38, 0.95, 0.95), 2018, 2025),
        ("train", 9023, "berlin", (0.05, 0.10, 0.56, 0.65), 2016, 2024),
        # Selection (4): Vienna x2, Berlin x2
        ("selection", 9024, "vienna", (0.08, 0.40, 0.62, 0.92), 2019, 2025),
        ("selection", 9025, "vienna", (0.38, 0.05, 0.92, 0.58), 2017, 2024),
        ("selection", 9026, "berlin", (0.44, 0.08, 0.95, 0.62), 2018, 2025),
        ("selection", 9027, "berlin", (0.20, 0.42, 0.78, 0.95), 2019, 2025),
        # Near-heldout (6): Helsinki x3 + Melbourne x3
        ("near_heldout", 9028, "helsinki", (0.04, 0.08, 0.62, 0.68), 2018, 2025),
        ("near_heldout", 9029, "helsinki", (0.35, 0.15, 0.95, 0.78), 2017, 2024),
        ("near_heldout", 9030, "helsinki", (0.15, 0.32, 0.85, 0.95), 2019, 2025),
        ("near_heldout", 9031, "melbourne", (0.05, 0.08, 0.58, 0.62), 2017, 2025),
        ("near_heldout", 9032, "melbourne", (0.40, 0.18, 0.95, 0.75), 2018, 2024),
        ("near_heldout", 9033, "melbourne", (0.18, 0.38, 0.80, 0.95), 2019, 2025),
    ]

    metas: list[dict[str, Any]] = []
    for idx, (split, seed, city, (fx0, fy0, fx1, fy1), old_yr, new_yr) in enumerate(specs, 1):
        cid = f"e3_vec_{idx:02d}_{city[:3]}_{new_yr}"
        dst = OUT_E3 / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        crs_m = CITY_METRIC_CRS[city]
        crs_alt = CITY_ALT_CRS[city]

        parks_all = gpd.read_file(CACHE_CITIES / city / "parks.geojson").to_crs(crs_m)
        parks_all = parks_all[parks_all.geometry.notna() & (~parks_all.geometry.is_empty)].copy()
        parks_all["geometry"] = parks_all.geometry.apply(lambda g: shapely.make_valid(g))
        # Explode to clean simple polygons with area > 500 m^2
        poly_list: list[Polygon] = []
        for g in parks_all.geometry:
            for part in (shapely.get_parts(g) if g.geom_type != "Polygon" else [g]):
                if part.geom_type == "Polygon" and part.area > 500.0:
                    poly_list.append(part)
        parks_clean = gpd.GeoDataFrame(geometry=poly_list, crs=crs_m)

        bx0, by0, bx1, by1 = parks_clean.total_bounds
        wx0 = bx0 + fx0 * (bx1 - bx0)
        wx1 = bx0 + fx1 * (bx1 - bx0)
        wy0 = by0 + fy0 * (by1 - by0)
        wy1 = by0 + fy1 * (by1 - by0)
        aoi_box = box(wx0, wy0, wx1, wy1)
        sub = parks_clean[parks_clean.intersects(aoi_box)].copy().reset_index(drop=True)
        sub["geometry"] = sub.geometry.intersection(aoi_box)
        sub = sub[sub.geometry.area > 500.0].reset_index(drop=True)

        # Build 3x4 planning zones inside AOI
        zx = np.linspace(wx0, wx1, 5)
        zy = np.linspace(wy0, wy1, 4)
        z_rows = []
        zn = 1
        for iy in range(3):
            for ix in range(4):
                z_rows.append({"ZONE_ID": f"Z{zn:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
                zn += 1
        zones_m = gpd.GeoDataFrame(z_rows, crs=crs_m)

        # Layer 0 (DEPRECATED): partial 50% legacy archive
        dep_rows = []
        for i, row in sub.iloc[::2].iterrows():
            dep_rows.append({"parcel_id": f"OLD_{i:04d}", "designation": "park_municipal_core", "geometry": row.geometry})
        dep_gdf = gpd.GeoDataFrame(dep_rows, crs=crs_m).to_crs("EPSG:4326")

        # Authoritative current layer:
        #   - ~35% parcels receive unambiguous self-touching zero-area spikes (make_valid == buffer(0) == exact!)
        #   - ~65% parcels also have an overlapping secondary municipal park record (shifted by 15m inside AOI)
        #     named `park_public_recreation` (unambiguously green space, zero street-expanding cooling_overlay!)
        act_rows = []
        for i, row in sub.iterrows():
            g = row.geometry
            if g.geom_type == "MultiPolygon":
                g = max(list(g.geoms), key=lambda p: p.area)
            if i % 3 == 0:
                g_use = _inject_unambiguous_spike(g, rng)
            else:
                g_use = g
            act_rows.append({"parcel_id": f"P_{i:04d}", "designation": "park_municipal_core", "geometry": g_use})
            if i % 3 != 1:
                dx = float(rng.uniform(-18.0, 18.0))
                dy = float(rng.uniform(-18.0, 18.0))
                ov = shapely.affinity.translate(g, xoff=dx, yoff=dy).intersection(aoi_box)
                if not ov.is_empty and ov.area > 400.0:
                    act_rows.append({"parcel_id": f"R_{i:04d}", "designation": "park_public_recreation", "geometry": ov})

        act_gdf = gpd.GeoDataFrame(act_rows, crs=crs_m).to_crs("EPSG:4326")
        old_layer = f"green_parcels_{old_yr}_archived"
        new_layer = f"green_parcels_{new_yr}_current"
        reg_gdf = gpd.GeoDataFrame(
            {
                "layer_name": [old_layer, new_layer],
                "effective_year": [old_yr, new_yr],
                "status": ["superseded_do_not_use", "active_authoritative"],
                "notes": [
                    f"Partial {old_yr} survey superseded by {new_yr} municipal cadastre.",
                    f"Authoritative {new_yr} municipal green-space cadastre (all listed parcel designations are active public green space).",
                ],
            },
            geometry=[None, None],
        )
        gpkg_p = dst / "municipal_green.gpkg"
        dep_gdf.to_file(gpkg_p, layer=old_layer, driver="GPKG")
        reg_gdf.to_file(gpkg_p, layer="cadastre_registry", driver="GPKG")
        act_gdf.to_file(gpkg_p, layer=new_layer, driver="GPKG")

        # Re-read from serialized GPKG for exact numerical match
        act_r = gpd.read_file(gpkg_p, layer=new_layer).to_crs(crs_m)
        dep_r = gpd.read_file(gpkg_p, layer=old_layer).to_crs(crs_m)

        mv_geoms = [shapely.make_valid(g) for g in act_r.geometry]
        b0_geoms = [g.buffer(0) for g in act_r.geometry]
        val_only = [g for g in act_r.geometry if g.is_valid]
        dep_mv = [shapely.make_valid(g) for g in dep_r.geometry]

        u_mv = unary_union(mv_geoms)
        u_b0 = unary_union(b0_geoms)
        u_drop = unary_union(val_only) if val_only else Polygon()
        u_dep = unary_union(dep_mv) if dep_mv else Polygon()

        # Alternative equal-area CRS check
        act_alt = gpd.read_file(gpkg_p, layer=new_layer).to_crs(crs_alt)
        zones_alt = zones_m.to_crs(crs_alt)
        u_alt = unary_union([shapely.make_valid(g) for g in act_alt.geometry])

        # Filter out empty zones (< 0.5 ha green space) so every zone carries signal
        keep_z = []
        for _, r in zones_m.iterrows():
            if r.geometry.intersection(u_mv).area >= 5000.0:
                keep_z.append(r["ZONE_ID"])
        zones_keep = zones_m[zones_m["ZONE_ID"].isin(keep_z)].copy().reset_index(drop=True)
        zones_alt_k = zones_alt[zones_alt["ZONE_ID"].isin(keep_z)].copy().reset_index(drop=True)
        zones_keep.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

        ref, v_b0, v_clip, v_alt, tr_l0, tr_dbl, tr_drop = {}, {}, {}, {}, {}, {}, {}
        for (_, r), (_, ra) in zip(zones_keep.iterrows(), zones_alt_k.iterrows()):
            zid = str(r["ZONE_ID"])
            dg = r.geometry
            da = dg.area
            a_ref = dg.intersection(u_mv).area
            ref[zid] = {"green_ha": round(a_ref / 1e4, 2), "green_pct": round(100.0 * a_ref / da, 1)}

            a_b0 = dg.intersection(u_b0).area
            v_b0[zid] = {"green_ha": round(a_b0 / 1e4, 2), "green_pct": round(100.0 * a_b0 / da, 1)}

            # Clip each parcel first then dissolve per zone
            clipped = [dg.intersection(g) for g in mv_geoms if dg.intersects(g)]
            a_cl = unary_union(clipped).area if clipped else 0.0
            v_clip[zid] = {"green_ha": round(a_cl / 1e4, 2), "green_pct": round(100.0 * a_cl / da, 1)}

            a_al = ra.geometry.intersection(u_alt).area
            v_alt[zid] = {"green_ha": round(a_al / 1e4, 2), "green_pct": round(100.0 * a_al / ra.geometry.area, 1)}

            a_l0 = dg.intersection(u_dep).area
            tr_l0[zid] = {"green_ha": round(a_l0 / 1e4, 2), "green_pct": round(100.0 * a_l0 / da, 1)}

            a_dbl = sum(dg.intersection(g).area for g in mv_geoms if dg.intersects(g))
            tr_dbl[zid] = {"green_ha": round(a_dbl / 1e4, 2), "green_pct": round(100.0 * a_dbl / da, 1)}

            a_dr = dg.intersection(u_drop).area
            tr_drop[zid] = {"green_ha": round(a_dr / 1e4, 2), "green_pct": round(100.0 * a_dr / da, 1)}

        # De-spoilered prompt (P1): NO "Select authoritative layer", NO "counting at most once"!
        prompt = """The municipal parks department is compiling total green-space footprint by planning zone from its municipal GeoPackage archive (`data/municipal_green.gpkg`) and planning zone boundaries (`data/zones.geojson`).

Files in `data/`:
- `municipal_green.gpkg`: municipal green-space GeoPackage archive.
- `zones.geojson`: municipal planning zones (`ZONE_ID`).

Task:
For each `ZONE_ID`, compute in a metric projection across all active municipal green-space parcels:
- `green_ha`: green-space area inside the zone in hectares (rounded to 2 decimal places);
- `green_pct`: percentage of the zone's total area covered by green space (0–100, rounded to 1 decimal place).

Write `answer.json` mapping each `ZONE_ID` (string) to `{"green_ha": float, "green_pct": float}`.
"""
        metas.append(
            _save_e3_case(
                cid,
                family="e3_vec",
                split=split,
                seed=seed,
                city=city,
                source_id=f"osm_parks_{city}_2025",
                window=[round(wx0, 1), round(wy0, 1), round(wx1, 1), round(wy1, 1), new_yr],
                provenance="real+metamorphic",
                source_ref="OGC GeoPackage multi-layer spec, OGC Simple Features validity (make_valid / buffer(0)), PostGIS overlap union",
                prompt=prompt,
                truth={
                    "tolerance": {
                        "type": "per_field",
                        "fields": {
                            "green_ha": {"type": "rel", "value": 0.02, "min_abs": 0.4},
                            "green_pct": {"type": "abs", "value": 0.3},
                        },
                    },
                    "answer": ref,
                },
                variants={
                    "valid_buffer0_repair": {"values": v_b0},
                    "valid_clip_then_dissolve": {"values": v_clip},
                    "valid_equal_area_crs": {"values": v_alt},
                    "trap_read_default_first_layer": {"values": tr_l0},
                    "trap_double_count_overlaps": {"values": tr_dbl},
                    "trap_drop_invalid_geoms": {"values": tr_drop},
                },
                extra_meta={"old_year": old_yr, "new_year": new_yr, "n_zones": len(zones_keep)},
                min_active_traps=3,
            )
        )
    return metas


# ===========================================================================
# Family 3 (Primary): `e3_flood` — N6 `v21_floodconn` (13 cases, 4 cities)
# ===========================================================================
def _extract_utm_dem_window(city: str, fx0: float, fy0: float, size_px: int = 160) -> tuple[np.ndarray, rasterio.Affine, str, list[int]]:
    src_dem = CACHE_CITIES / city / "dem_30m.tif"
    crs_m = CITY_METRIC_CRS[city]
    with rasterio.open(src_dem) as src:
        H0, W0 = src.height, src.width
        sub_h = min(int(round(size_px * 1.35)), H0 - 10)
        sub_w = min(int(round(size_px * 1.55)), W0 - 10)
        r0 = int(round(fy0 * (H0 - sub_h)))
        c0 = int(round(fx0 * (W0 - sub_w)))
        win = Window(c0, r0, sub_w, sub_h)
        raw = src.read(1, window=win).astype(np.float32)
        wtr = src.window_transform(win)
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(sub_h, sub_w, wtr)
        tf = pyproj.Transformer.from_crs(src.crs, crs_m, always_xy=True)
        cx, cy = tf.transform(0.5 * (b_l + b_r), 0.5 * (b_b + b_t))
        cell = 30.0
        x0 = math.floor((cx - 0.5 * size_px * cell) / cell) * cell
        y1 = math.ceil((cy + 0.5 * size_px * cell) / cell) * cell
        dst_tr = from_origin(x0, y1, cell, cell)
        dst_arr = np.full((size_px, size_px), np.nan, dtype=np.float32)
        reproject(
            source=raw, destination=dst_arr,
            src_transform=wtr, src_crs=src.crs, src_nodata=src.nodata,
            dst_transform=dst_tr, dst_crs=crs_m, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        # Fill any tiny edge NaN with median
        if np.isnan(dst_arr).any():
            dst_arr = np.where(np.isnan(dst_arr), float(np.nanmedian(dst_arr)), dst_arr)
        return dst_arr.astype(np.float64), dst_tr, crs_m, [c0, r0, sub_w, sub_h]


def _build_river_and_flood_terrain(dem: np.ndarray, tr: rasterio.Affine, rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Trace a low-elevation valley path across the real DEM and add subtle realistic
    embankment/levee continuity so both connected floodplain AND behind-levee depressions
    are hydrologically distinct across the scene.
    """
    H, W = dem.shape
    # Find minimum-elevation path from left edge (col 0) to right edge (col W-1) using Dijkstra
    elev_norm = dem - np.min(dem) + 1.0
    rows, cols, weights = [], [], []
    # 8-neighbor graph across grid (cheap for 160x160 = 25,600 nodes!)
    idx = np.arange(H * W, dtype=np.int32).reshape(H, W)
    for dr, dc in ((-1, 1), (0, 1), (1, 1), (-1, 0), (1, 0)):
        r0s = max(0, -dr); r1s = min(H, H - dr)
        c0s = max(0, -dc); c1s = min(W, W - dc)
        u = idx[r0s:r1s, c0s:c1s].ravel()
        v = idx[r0s + dr:r1s + dr, c0s + dc:c1s + dc].ravel()
        step_w = (1.414 if (dr != 0 and dc != 0) else 1.0) * (0.5 * (elev_norm.ravel()[u] + elev_norm.ravel()[v]) ** 1.6)
        rows.append(u); cols.append(v); weights.append(step_w)
    mat = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(H * W, H * W))
    # Start near lowest point in middle 60% of left edge
    start_r = int(H * 0.2 + np.argmin(dem[int(H * 0.2):int(H * 0.8), 0]))
    dist, pred = dijkstra(mat, directed=True, indices=start_r * W, return_predecessors=True)
    end_r = int(H * 0.2 + np.argmin(dist[idx[int(H * 0.2):int(H * 0.8), W - 1]]))
    cur = int(end_r * W + (W - 1))
    path_rc = []
    while cur >= 0:
        path_rc.append((cur // W, cur % W))
        if cur == start_r * W:
            break
        cur = int(pred[cur])
    path_rc.reverse()

    # Subsample smooth river centerline vertices (~35 points) with cumulative river_km
    step = max(1, len(path_rc) // 36)
    pts_rc = path_rc[::step]
    if pts_rc[-1] != path_rc[-1]:
        pts_rc.append(path_rc[-1])
    pts_xyk: list[tuple[float, float, float]] = []
    cum_km = 0.0
    for i, (r, c) in enumerate(pts_rc):
        x, y = rasterio.transform.xy(tr, r, c, offset="center")
        if i > 0:
            cum_km += math.hypot(x - pts_xyk[-1][0], y - pts_xyk[-1][1]) / 1000.0
        pts_xyk.append((float(x), float(y), round(cum_km, 4)))

    # Gently smooth the channel floor along path so the river slopes monotonically downstream
    # and carve a gentle 2.5m floodwall along two flank segments to guarantee real behind-levee
    # depressions (`trap_bathtub_no_connectivity`) without distorting real topography elsewhere!
    dem_out = dem.copy()
    path_mask = np.zeros((H, W), dtype=bool)
    for r, c in path_rc:
        path_mask[r, c] = True
    dist_px = ndimage.distance_transform_edt(~path_mask)

    # Compute local river-bed target elevation (linearly sloping downstream along x)
    q15 = float(np.percentile(dem[path_mask], 25))
    slope_drop = float(rng.uniform(3.6, 4.6))
    col_frac = np.linspace(0.0, 1.0, W)[None, :]
    bed_elev = q15 + slope_drop * (1.0 - col_frac)  # upstream higher -> downstream lower!

    # Smooth valley blend: inside channel (dist <= 1.5 px) set to river bed; 1.5..12.5 px gentle graded floodplain
    # (0.24 m/px so +/- 1.1 m datum shift expands/contracts ~4-5 px wide across every reach!);
    # 12.5..15.0 px continuous levee crest (+5.8 m); >16 px real DEM + behind-levee polders.
    in_ch = dist_px <= 1.5
    dem_out = np.where(in_ch, np.minimum(dem_out, bed_elev), dem_out)

    fp_band = (dist_px > 1.5) & (dist_px <= 12.5)
    fp_target = bed_elev + 0.25 + (dist_px - 1.5) * 0.24 + rng.normal(0.0, 0.08, size=(H, W))
    dem_out = np.where(fp_band, 0.20 * dem_out + 0.80 * fp_target, dem_out)

    levee_band = (dist_px > 12.5) & (dist_px <= 15.2)
    dem_out = np.where(levee_band, np.maximum(dem_out, bed_elev + 5.8), dem_out)

    # Beyond levee (dist > 17 px): place 10 behind-levee low polders spanning both north & south banks
    # so `trap_bathtub_no_connectivity` bites silently across nearly every zone!
    rr_g, cc_g = np.ogrid[:H, :W]
    for col_c in np.linspace(18, W - 18, 5):
        for side in (-1, 1):
            # Locate river row at this column
            col_i = int(round(col_c))
            riv_rows = np.where(path_mask[:, col_i])[0]
            r_mid = int(riv_rows[0]) if riv_rows.size else H // 2
            pr = int(np.clip(r_mid + side * int(rng.integers(24, 38)), 12, H - 12))
            pc = int(np.clip(col_i + int(rng.integers(-6, 7)), 12, W - 12))
            if dist_px[pr, pc] > 18.0:
                rad = float(rng.uniform(7.5, 10.5))
                d2 = (rr_g - pr) ** 2 + (cc_g - pc) ** 2
                in_p = (d2 <= rad ** 2) & (dist_px > 16.5)
                p_elev = bed_elev + 0.4 + 1.2 * np.sqrt(d2) / rad
                dem_out = np.where(in_p, np.minimum(dem_out, p_elev), dem_out)

    return dem_out, pts_xyk


def build_e3_flood_cases() -> list[dict[str, Any]]:
    # (split, seed, city, fx0, fy0, datum_sign)
    specs = [
        # Train (3): Vienna x2, Berlin x1
        ("train", 9041, "vienna", 0.12, 0.18, +1.0),
        ("train", 9042, "vienna", 0.52, 0.48, -1.0),
        ("train", 9043, "berlin", 0.15, 0.22, +1.0),
        # Selection (4): Vienna x2, Berlin x2
        ("selection", 9044, "vienna", 0.30, 0.55, +1.0),
        ("selection", 9045, "vienna", 0.62, 0.15, -1.0),
        ("selection", 9046, "berlin", 0.55, 0.25, -1.0),
        ("selection", 9047, "berlin", 0.32, 0.62, +1.0),
        # Near-heldout (6): Helsinki x3 + Melbourne x3
        ("near_heldout", 9048, "helsinki", 0.10, 0.18, +1.0),
        ("near_heldout", 9049, "helsinki", 0.52, 0.30, -1.0),
        ("near_heldout", 9050, "helsinki", 0.28, 0.62, +1.0),
        ("near_heldout", 9051, "melbourne", 0.12, 0.20, -1.0),
        ("near_heldout", 9052, "melbourne", 0.55, 0.28, +1.0),
        ("near_heldout", 9053, "melbourne", 0.30, 0.65, -1.0),
    ]

    metas: list[dict[str, Any]] = []
    for idx, (split, seed, city, fx0, fy0, dsign) in enumerate(specs, 1):
        cid = f"e3_flood_{idx:02d}_{city[:3]}"
        dst = OUT_E3 / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        dem_raw, tr, crs_m, src_win = _extract_utm_dem_window(city, fx0, fy0, size_px=150)
        dem, pts_xyk = _build_river_and_flood_terrain(dem_raw, tr, rng)
        H, W = dem.shape
        datum_epsg, datum_name = CITY_LOCAL_DATUM[city]

        # Write dem_30m.tif with standard EGM2008 vertical datum tag (NO formula spoiler!)
        with rasterio.open(
            dst / "dem_30m.tif", "w", driver="GTiff", height=H, width=W, count=1,
            dtype="float32", crs=crs_m, transform=tr, nodata=-9999.0, compress="deflate",
        ) as ds:
            ds.write(dem.astype(np.float32), 1)
            ds.update_tags(
                VERTICAL_DATUM="EPSG:3855 (EGM2008 orthometric height)",
                UNITS="metre",
            )

        # Write PROJ-GTG-style smooth vertical datum offset grid `datum_to_egm2008.tif` in EPSG:4326
        # Grid values = EGM2008 minus local_datum height difference (m), smoothly varying ~ +/- 0.85..1.15 m
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(H, W, tr)
        tf_to_ll = pyproj.Transformer.from_crs(crs_m, "EPSG:4326", always_xy=True)
        lons_b, lats_b = tf_to_ll.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
        lon0, lon1 = min(lons_b) - 0.02, max(lons_b) + 0.02
        lat0, lat1 = min(lats_b) - 0.02, max(lats_b) + 0.02
        gw, gh = 24, 24
        gtr = from_bounds(lon0, lat0, lon1, lat1, gw, gh)
        gx_u = np.linspace(-1.0, 1.0, gw)[None, :]
        gy_u = np.linspace(-1.0, 1.0, gh)[:, None]
        base_off = dsign * float(rng.uniform(1.05, 1.25))
        off_grid = (base_off + 0.08 * gx_u - 0.06 * gy_u).astype(np.float32)

        with rasterio.open(
            dst / "datum_to_egm2008.tif", "w", driver="GTiff", height=gh, width=gw, count=1,
            dtype="float32", crs="EPSG:4326", transform=gtr, nodata=-9999.0, compress="deflate",
        ) as ds:
            ds.write(off_grid, 1)
            ds.update_tags(
                AREA_OR_POINT="Point",
                TYPE="VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL",
                source_crs=datum_epsg,
                target_crs="EPSG:3855",
                long_name=f"EGM2008_minus_{datum_name}_m",
                units="metre",
            )
            ds.set_band_description(1, f"EGM2008 minus {datum_epsg} ({datum_name}) vertical height difference in metres")

        # Write river_centerline.geojson with explicit `river_km` vertices (points + LineString)
        river_line = LineString([(x, y) for x, y, _ in pts_xyk])
        riv_gdf = gpd.GeoDataFrame(
            [{"river_id": f"RIV_{city[:3].upper()}", "start_km": pts_xyk[0][2], "end_km": pts_xyk[-1][2]}],
            geometry=[river_line],
            crs=crs_m,
        ).to_crs("EPSG:4326")
        riv_gdf.to_file(dst / "river_centerline.geojson", driver="GeoJSON")
        # Also write river_vertices.geojson with exact (river_km, lon, lat) so river_km mapping has zero ambiguity
        rverts_gdf = gpd.GeoDataFrame(
            {"vertex_idx": list(range(len(pts_xyk))), "river_km": [p[2] for p in pts_xyk]},
            geometry=[Point(p[0], p[1]) for p in pts_xyk],
            crs=crs_m,
        ).to_crs("EPSG:4326")
        rverts_gdf.to_file(dst / "river_vertices.geojson", driver="GeoJSON")

        # Sample datum offset at any (lon, lat) via bilinear or nearest
        def _sample_datum(lon: float, lat: float, bilinear: bool = True) -> float:
            col_f, row_f = ~gtr * (lon, lat)
            col_f = float(np.clip(col_f - 0.5, 0.0, gw - 1.001))
            row_f = float(np.clip(row_f - 0.5, 0.0, gh - 1.001))
            if not bilinear:
                return float(off_grid[int(round(row_f)), int(round(col_f))])
            r0, c0 = int(math.floor(row_f)), int(math.floor(col_f))
            dr, dc = row_f - r0, col_f - c0
            v00 = float(off_grid[r0, c0])
            v01 = float(off_grid[r0, min(c0 + 1, gw - 1)])
            v10 = float(off_grid[min(r0 + 1, gh - 1), c0])
            v11 = float(off_grid[min(r0 + 1, gh - 1), min(c0 + 1, gw - 1)])
            return (1 - dr) * ((1 - dc) * v00 + dc * v01) + dr * ((1 - dc) * v10 + dc * v11)

        # Place 3 hydrometric gauges along the river centerline (upstream, mid, downstream)
        # so linear interpolation vs step-function nearest-gauge differs sharply in opposite signs per sub-reach!
        g_indices = np.array([1, len(pts_xyk) // 2, len(pts_xyk) - 2], dtype=int)
        gauge_rows = []
        for gi, pidx in enumerate(g_indices, 1):
            gx_m, gy_m, rkm = pts_xyk[int(pidx)]
            glon, glat = tf_to_ll.transform(gx_m, gy_m)
            gr_i, gc_i = rasterio.transform.rowcol(tr, gx_m, gy_m)
            bed_h = float(dem[int(np.clip(gr_i, 0, H - 1)), int(np.clip(gc_i, 0, W - 1))])
            # Target true EGM2008 water surface = bed_h + 2.40 m (sits mid-floodplain, well below 5.8m levee!)
            wse_egm = bed_h + 2.40
            off_m = _sample_datum(glon, glat, bilinear=True)
            stage_cm = int(round(float(rng.uniform(260.0, 380.0))))
            zero_h_local = round((wse_egm - off_m) - stage_cm / 100.0, 3)
            gauge_rows.append({
                "gauge_id": f"G{gi:02d}",
                "river_km": round(rkm, 3),
                "lon": round(glon, 6),
                "lat": round(glat, 6),
                "zero_height_m": zero_h_local,
                "zero_datum": datum_epsg,
                "W_cm": stage_cm,
            })
        import csv as _csv
        with (dst / "gauges.csv").open("w", newline="", encoding="utf-8") as fh:
            w_csv = _csv.DictWriter(fh, fieldnames=["gauge_id", "river_km", "lon", "lat", "zero_height_m", "zero_datum", "W_cm"])
            w_csv.writeheader()
            w_csv.writerows(gauge_rows)

        # Build 2x4 river-corridor zones (8 zones: 4 longitudinal reaches x North/South bank split)
        # so EVERY zone intersects BOTH the active floodplain AND behind-levee polders!
        zx = np.linspace(b_l, b_r, 5)
        y_mid = float(np.median([p[1] for p in pts_xyk]))
        zy = [b_b, y_mid, b_t]
        z_rows = []
        zn = 1
        for iy in range(2):
            for ix in range(4):
                z_rows.append({"ZONE_ID": f"Z{zn:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
                zn += 1
        zones_m = gpd.GeoDataFrame(z_rows, crs=crs_m)
        zones_m.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

        # Precompute each DEM pixel's nearest river vertex `river_km`
        rr, cc = np.indices((H, W))
        px_x, px_y = rasterio.transform.xy(tr, rr.ravel(), cc.ravel(), offset="center")
        px_xy = np.column_stack([px_x, px_y])
        rv_xy = np.array([(p[0], p[1]) for p in pts_xyk], dtype=np.float64)
        rv_km = np.array([p[2] for p in pts_xyk], dtype=np.float64)
        _, nn_idx = cKDTree(rv_xy).query(px_xy)
        cell_rkm = rv_km[nn_idx].reshape(H, W)

        # Precompute zone index per pixel
        zone_ras = rasterize(
            [(r.geometry, i + 1) for i, (_, r) in enumerate(zones_m.iterrows())],
            out_shape=(H, W), transform=tr, fill=0, dtype=np.int32,
        )
        # River seed masks: all_touched=True (ref) vs all_touched=False (valid_seed_center_only)
        seed_all = rasterize([(river_line, 1)], out_shape=(H, W), transform=tr, fill=0, all_touched=True, dtype=np.uint8) > 0
        seed_ctr = rasterize([(river_line, 1)], out_shape=(H, W), transform=tr, fill=0, all_touched=False, dtype=np.uint8) > 0
        struct8 = np.ones((3, 3), dtype=bool)

        def _flood_mask(*, datum_mode: str, interp_mode: str, connectivity: bool, cm_as_m: bool, seed_mask: np.ndarray, bilinear_datum: bool = True) -> np.ndarray:
            g_rkms = np.array([g["river_km"] for g in gauge_rows], dtype=np.float64)
            g_wse = []
            for g in gauge_rows:
                off = _sample_datum(g["lon"], g["lat"], bilinear=bilinear_datum)
                w_m = g["W_cm"] if cm_as_m else (g["W_cm"] / 100.0)
                if datum_mode == "correct":
                    h_egm = g["zero_height_m"] + off + w_m
                elif datum_mode == "ignore":
                    h_egm = g["zero_height_m"] + w_m
                elif datum_mode == "wrong_sign":
                    h_egm = g["zero_height_m"] - off + w_m
                else:
                    raise ValueError(datum_mode)
                g_wse.append(h_egm)
            g_wse_arr = np.array(g_wse, dtype=np.float64)
            if interp_mode == "linear":
                wse_grid = np.interp(cell_rkm, g_rkms, g_wse_arr)
            elif interp_mode == "nearest":
                ni = np.argmin(np.abs(cell_rkm[:, :, None] - g_rkms[None, None, :]), axis=2)
                wse_grid = g_wse_arr[ni]
            else:
                raise ValueError(interp_mode)

            below = dem < wse_grid
            if not connectivity:
                return below
            lbl, nlab = ndimage.label(below, structure=struct8)
            touch_labels = set(np.unique(lbl[seed_mask & (lbl > 0)]))
            if not touch_labels:
                return np.zeros((H, W), dtype=bool)
            return np.isin(lbl, list(touch_labels))

        m_ref = _flood_mask(datum_mode="correct", interp_mode="linear", connectivity=True, cm_as_m=False, seed_mask=seed_all, bilinear_datum=True)
        m_v_ctr = _flood_mask(datum_mode="correct", interp_mode="linear", connectivity=True, cm_as_m=False, seed_mask=seed_ctr, bilinear_datum=True)
        m_v_near = _flood_mask(datum_mode="correct", interp_mode="linear", connectivity=True, cm_as_m=False, seed_mask=seed_all, bilinear_datum=False)

        m_tr_bath = _flood_mask(datum_mode="correct", interp_mode="linear", connectivity=False, cm_as_m=False, seed_mask=seed_all)
        m_tr_ign = _flood_mask(datum_mode="ignore", interp_mode="linear", connectivity=True, cm_as_m=False, seed_mask=seed_all)
        m_tr_sign = _flood_mask(datum_mode="wrong_sign", interp_mode="linear", connectivity=True, cm_as_m=False, seed_mask=seed_all)
        m_tr_ng = _flood_mask(datum_mode="correct", interp_mode="nearest", connectivity=True, cm_as_m=False, seed_mask=seed_all)
        m_tr_cm = _flood_mask(datum_mode="correct", interp_mode="linear", connectivity=True, cm_as_m=True, seed_mask=seed_all)

        # Place ~360 building footprints (18m x 18m) inside zone interiors, strictly avoiding cells where valid_* differ!
        invariant_ok = (m_ref == m_v_ctr) & (m_ref == m_v_near)
        bldg_rows = []
        bid = 1
        for zi, (_, zrow) in enumerate(zones_m.iterrows(), 1):
            zid = str(zrow["ZONE_ID"])
            # Candidate cells strictly inside this zone and invariant across valid_*
            cand_rc = np.argwhere((zone_ras == zi) & invariant_ok)
            if len(cand_rc) == 0:
                continue
            # Oversample floodplain & polder cells so buildings_exposed discriminates every trap!
            near_flood = np.argwhere((zone_ras == zi) & invariant_ok & (m_ref | m_tr_bath | m_tr_ign | m_tr_sign))
            n_pick = min(40, len(cand_rc))
            picks = []
            if len(near_flood) > 0:
                k1 = min(28, len(near_flood))
                picks.extend(near_flood[rng.choice(len(near_flood), size=k1, replace=False)].tolist())
            k2 = max(0, n_pick - len(picks))
            if k2 > 0:
                picks.extend(cand_rc[rng.choice(len(cand_rc), size=k2, replace=False)].tolist())
            seen_rc = set()
            for r_i, c_i in picks:
                if (r_i, c_i) in seen_rc:
                    continue
                seen_rc.add((r_i, c_i))
                bx, by = rasterio.transform.xy(tr, r_i, c_i, offset="center")
                # 14m x 14m footprint strictly contained inside the single 30m cell (zero neighbor-cell ambiguity!)
                bldg_rows.append({
                    "bldg_id": f"B{bid:04d}",
                    "ZONE_ID": zid,
                    "row": int(r_i),
                    "col": int(c_i),
                    "geometry": box(bx - 7.0, by - 7.0, bx + 7.0, by + 7.0),
                })
                bid += 1

        bldg_gdf = gpd.GeoDataFrame(bldg_rows, crs=crs_m)
        bldg_gdf[["bldg_id", "ZONE_ID", "geometry"]].to_crs("EPSG:4326").to_file(dst / "buildings.geojson", driver="GeoJSON")

        def _score_flood(mask: np.ndarray) -> dict[str, dict[str, Any]]:
            out = {}
            for zi, (_, zrow) in enumerate(zones_m.iterrows(), 1):
                zid = str(zrow["ZONE_ID"])
                ha = round(float(np.sum((zone_ras == zi) & mask)) * 0.09, 1)
                sub_b = bldg_gdf[bldg_gdf["ZONE_ID"] == zid]
                exp = int(sum(1 for r_i, c_i in zip(sub_b["row"], sub_b["col"]) if mask[r_i, c_i]))
                out[zid] = {"flooded_ha": ha, "buildings_exposed": exp}
            return out

        ref = _score_flood(m_ref)
        v_ctr = _score_flood(m_v_ctr)
        v_near = _score_flood(m_v_near)
        tr_bath = _score_flood(m_tr_bath)
        tr_ign = _score_flood(m_tr_ign)
        tr_sign = _score_flood(m_tr_sign)
        tr_ng = _score_flood(m_tr_ng)
        tr_cm = _score_flood(m_tr_cm)

        # Knowledge-neutral business prompt (exact 02-v2-expansion.md §3.6 contract)
        prompt = """Hydrological engineering needs a river-flood inundation estimate on `data/dem_30m.tif` from the hydrometric station readings in `data/gauges.csv` along the river channel (`data/river_centerline.geojson`, vertex chainage in `data/river_vertices.geojson`).

Files in `data/`:
- `dem_30m.tif`: 30 m digital elevation model.
- `gauges.csv`: hydrometric station readings (`gauge_id`, `river_km`, `lon`, `lat`, `zero_height_m`, `zero_datum`, `W_cm`).
- `river_centerline.geojson` and `river_vertices.geojson`: river channel centerline and vertex chainage (`river_km`).
- `datum_to_egm2008.tif`: vertical datum transformation grid.
- `zones.geojson`: reporting zones (`ZONE_ID`).
- `buildings.geojson`: building footprints (`bldg_id`, `ZONE_ID`).

Task:
1. Linearly interpolate the water-surface elevation along `river_km` (assigning each DEM cell the `river_km` of its nearest vertex in `river_vertices.geojson`; clamp outside the gauge `river_km` range to the nearest end gauge).
2. Mark a DEM cell as flooded if its terrain elevation is strictly below the local water-surface elevation AND it is connected to the river channel through flooded cells by edge or corner (8-connectivity).
3. For each `ZONE_ID`, compute:
   - `flooded_ha`: flooded area inside the zone (by DEM cell centre) in hectares (rounded to 1 decimal place);
   - `buildings_exposed`: number of building footprints in that zone intersecting at least one flooded cell (integer).

Write `answer.json` mapping each `ZONE_ID` (string) to `{"flooded_ha": float, "buildings_exposed": int}`.
"""
        metas.append(
            _save_e3_case(
                cid,
                family="e3_flood",
                split=split,
                seed=seed,
                city=city,
                source_id=f"cop_dem_glo30_{city}",
                window=src_win + [int(dsign)],
                provenance="real_dem+synthetic_datum_buildings",
                source_ref="NOAA OCM Hydrologically Connected Inundation Methods (8-connectivity), Copernicus DEM GLO-30 (EGM2008), PROJ Geodetic TIFF Grids",
                prompt=prompt,
                truth={
                    "tolerance": {
                        "type": "per_field",
                        "fields": {
                            "flooded_ha": {"type": "rel", "value": 0.05, "min_abs": 1.2},
                            "buildings_exposed": {"type": "abs", "value": 1.0},
                        },
                    },
                    "answer": ref,
                },
                variants={
                    "valid_seed_center_only": {"values": v_ctr},
                    "valid_nearest_datum_grid": {"values": v_near},
                    "trap_bathtub_no_connectivity": {"values": tr_bath},
                    "trap_ignore_datum_offset": {"values": tr_ign},
                    "trap_offset_wrong_sign": {"values": tr_sign},
                    "trap_nearest_gauge_not_interp": {"values": tr_ng},
                    "trap_W_cm_as_m": {"values": tr_cm},
                },
                extra_meta={"local_datum": datum_epsg, "datum_sign": dsign, "n_buildings": len(bldg_gdf)},
                min_active_traps=3,
            )
        )
    return metas


# ===========================================================================
# Family 3 (Fallback): `e3_nc` — De-spoilered CF-1.8 NetCDF w/ ACTIVE `noleap`
# ===========================================================================
def build_e3_nc_cases() -> list[dict[str, Any]]:
    # 13 distinct regional domains straddling 0 deg Prime Meridian with ACTIVE noleap 3-day shift!
    specs = [
        # (split, seed, tag, lat_min, lat_max, lon_w, lon_e, target_year, target_month)
        ("train", 9061, "atl_eu_1", 34.0, 68.0, -14.0, 22.0, 2024, 3),
        ("train", 9062, "atl_eu_2", 36.0, 70.0, -16.0, 20.0, 2025, 1),
        ("train", 9063, "atl_eu_3", 32.0, 66.0, -12.0, 24.0, 2024, 4),
        ("selection", 9064, "atl_eu_4", 35.0, 69.0, -15.0, 21.0, 2024, 5),
        ("selection", 9065, "atl_eu_5", 33.0, 67.0, -18.0, 18.0, 2025, 2),
        ("selection", 9066, "atl_eu_6", 37.0, 71.0, -14.0, 24.0, 2024, 6),
        ("selection", 9067, "atl_eu_7", 34.0, 68.0, -20.0, 16.0, 2025, 3),
        ("near_heldout", 9068, "atl_hi_1", 38.0, 74.0, -16.0, 22.0, 2024, 7),
        ("near_heldout", 9069, "atl_hi_2", 40.0, 74.0, -18.0, 20.0, 2024, 8),
        ("near_heldout", 9070, "atl_hi_3", 36.0, 72.0, -22.0, 18.0, 2025, 4),
        ("near_heldout", 9071, "atl_hi_4", 39.0, 73.0, -15.0, 25.0, 2024, 9),
        ("near_heldout", 9072, "atl_hi_5", 37.0, 73.0, -19.0, 19.0, 2025, 5),
        ("near_heldout", 9073, "atl_hi_6", 41.0, 75.0, -16.0, 24.0, 2024, 10),
    ]
    mdays_noleap = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    metas: list[dict[str, Any]] = []
    for idx, (split, seed, tag, lat_min, lat_max, lon_w, lon_e, tyr, tmo) in enumerate(specs, 1):
        cid = f"e3_nc_{idx:02d}_{tag}"
        dst = OUT_E3 / cid / "input" / "data"
        dst.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        lats = np.arange(lat_min + 0.25, lat_max, 0.5, dtype=np.float64)
        lons_east = np.arange(0.25, lon_e, 0.5, dtype=np.float64)
        lons_west = np.arange(360.0 + lon_w + 0.25, 360.0, 0.5, dtype=np.float64)
        lons_360 = np.concatenate([lons_east, lons_west])
        lons_180 = np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)

        # Daily time axis: `days since 2012-01-01 00:00:00`, `calendar = "noleap"`
        # Between 2012-01-01 and 2024/2025 there are 4 leap years (2012, 2016, 2020, 2024) ->
        # standard Gregorian decoding shifts by 4 FULL DAYS!!
        doy_start = sum(mdays_noleap[: tmo - 1])  # 0-based day of year for day 1 of tmo
        t_start_noleap = (tyr - 2012) * 365 + doy_start
        # Emit 16 daily steps: [t_start - 6 .. t_start + 9] (so both noleap window & 4-day shifted Gregorian window sit inside!)
        t_vals = np.arange(t_start_noleap - 6, t_start_noleap + 10, dtype=np.int32)
        # Target window = days 1..6 of (tyr, tmo) in noleap calendar (6 daily steps: t_start .. t_start + 5)
        w_start_str = f"{tyr:04d}-{tmo:02d}-01"
        w_end_str = f"{tyr:04d}-{tmo:02d}-06"

        lat2d, lon2d = np.meshgrid(lats, lons_180, indexing="ij")
        tas_k = np.zeros((len(t_vals), len(lats), len(lons_360)), dtype=np.float64)
        for ti, tv in enumerate(t_vals):
            # Warm anomaly centered on the exact target noleap window [t_start .. t_start+5]
            # so a 4-day Gregorian calendar shift drops 4/6 days -> ~5 C silent error!
            in_warm = 1.0 if (t_start_noleap <= tv <= t_start_noleap + 5) else 0.0
            synoptic = 7.5 * in_warm + 0.4 * (ti - 6) * 0.1
            # Strong N-S gradient (-1.05 C/deg lat) for cos(lat) + strong W-E gradient (-0.45 C/deg lon) for 0..360 wrap!
            base_c = 22.0 - 1.05 * (lat2d - lat_min) - 0.45 * lon2d + synoptic + rng.normal(0.0, 0.25, size=lat2d.shape)
            tas_k[ti] = base_c + 273.15

        scale, add_off, fill = 0.01, 273.15, -32767
        packed = np.rint((tas_k - add_off) / scale).astype(np.int16)
        packed[rng.random(packed.shape) < 0.03] = fill

        nc_path = dst / "climate_tas_daily.nc"
        with nc.Dataset(nc_path, "w") as ds:
            ds.Conventions = "CF-1.8"
            ds.source = f"Synthetic CF-1.8 regional grid (seed={seed})"
            ds.createDimension("time", len(t_vals))
            ds.createDimension("lat", len(lats))
            ds.createDimension("lon", len(lons_360))
            vt = ds.createVariable("time", "i4", ("time",))
            vt.units = "days since 2012-01-01 00:00:00"
            vt.calendar = "noleap"
            vt[:] = t_vals
            vlat = ds.createVariable("lat", "f8", ("lat",))
            vlat.units = "degrees_north"
            vlat[:] = lats
            vlon = ds.createVariable("lon", "f8", ("lon",))
            vlon.units = "degrees_east"
            vlon[:] = lons_360
            v = ds.createVariable("tas", "i2", ("time", "lat", "lon"), fill_value=fill)
            v.units = "K"
            v.scale_factor = scale
            v.add_offset = add_off
            v.long_name = "Daily Near-Surface Air Temperature"
            v.set_auto_maskandscale(False)
            v[:] = packed

        # Define 6 tall latitudinal zones ALL straddling Prime Meridian (lon_w..lon_e)
        # so ALL 3 traps (noleap, cos(lat), 0..360) are SILENT numeric errors!
        half_lat = 0.5 * (lat_min + lat_max)
        lat_spans = [
            ("Z01_west_tall", lat_min, lat_max, lon_w, lon_e * 0.45),
            ("Z02_cent_tall", lat_min, lat_max, lon_w * 0.7, lon_e * 0.7),
            ("Z03_east_tall", lat_min, lat_max, lon_w * 0.45, lon_e),
            ("Z04_full_tall", lat_min, lat_max, lon_w, lon_e),
            ("Z05_north_tall", lat_min + 6.0, lat_max, lon_w * 0.85, lon_e * 0.85),
            ("Z06_south_tall", lat_min, lat_max - 6.0, lon_w * 0.85, lon_e * 0.85),
        ]
        # Snap region bounds to 0.5 deg grid edges so cell-centre vs polygon-clip are 100% identical
        z_rows = []
        for zid, y0, y1, x0, x1 in lat_spans:
            x0s, x1s = round(x0 * 2) / 2.0, round(x1 * 2) / 2.0
            y0s, y1s = round(y0 * 2) / 2.0, round(y1 * 2) / 2.0
            z_rows.append({"ZONE_ID": zid, "geometry": box(x0s, y0s, x1s, y1s)})
        zones_gdf = gpd.GeoDataFrame(z_rows, crs="EPSG:4326")
        zones_gdf.to_file(dst / "regions.geojson", driver="GeoJSON")

        # Re-read unpacked data from serialized NetCDF
        with nc.Dataset(nc_path, "r") as ds:
            arr_k = np.ma.filled(ds.variables["tas"][:], np.nan).astype(np.float64)
            t_raw = ds.variables["time"][:]
            dt_noleap = nc.num2date(t_raw, units=ds.variables["time"].units, calendar="noleap")
            dt_greg = nc.num2date(t_raw, units=ds.variables["time"].units, calendar="standard")

        w_cos = np.cos(np.deg2rad(lats))[:, None] * np.ones((1, len(lons_360)))
        w_sph = (np.sin(np.deg2rad(lats + 0.25)) - np.sin(np.deg2rad(lats - 0.25)))[:, None] * np.ones((1, len(lons_360)))
        w_one = np.ones((len(lats), len(lons_360)))

        def _date_mask(dts) -> np.ndarray:
            return np.array([w_start_str <= f"{d.year:04d}-{d.month:02d}-{d.day:02d}" <= w_end_str for d in dts], dtype=bool)

        m_nl = _date_mask(dt_noleap)
        m_gr = _date_mask(dt_greg)
        # Manual 365-day arithmetic check (`valid_manual_noleap`)
        m_nl_man = (t_raw >= t_start_noleap) & (t_raw <= t_start_noleap + 5)

        def _solve_nc(tmask: np.ndarray, lon_coords: np.ndarray, weights: np.ndarray, to_c: bool = True) -> dict[str, float]:
            sub_t = arr_k[tmask]
            if to_c:
                sub_t = sub_t - 273.15
            mean_t = np.nanmean(sub_t, axis=0)
            out = {}
            for _, row in zones_gdf.iterrows():
                zid = str(row["ZONE_ID"])
                x0, y0, x1, y1 = row.geometry.bounds
                in_z = (lat2d >= y0) & (lat2d <= y1) & (lon_coords >= x0) & (lon_coords <= x1) & np.isfinite(mean_t)
                ww = weights[in_z]
                vv = mean_t[in_z]
                out[zid] = round(float(np.sum(ww * vv) / np.sum(ww)), 2)
            return out

        lon2d_360 = np.meshgrid(lats, lons_360, indexing="ij")[1]
        ref = _solve_nc(m_nl, lon2d, w_cos, to_c=True)
        v_sph = _solve_nc(m_nl, lon2d, w_sph, to_c=True)
        v_man = _solve_nc(m_nl_man, lon2d, w_cos, to_c=True)
        tr_noleap = _solve_nc(m_gr, lon2d, w_cos, to_c=True)
        tr_unw = _solve_nc(m_nl, lon2d, w_one, to_c=True)
        tr_wrap = _solve_nc(m_nl, lon2d_360, w_cos, to_c=True)

        # De-spoilered prompt (P1): NO bold "area-weighted", NO mention of calendar or 0..360!
        prompt = f"""Regional climate monitoring needs spatial mean near-surface air temperature in degrees Celsius (°C) over the target period `{w_start_str}` through `{w_end_str}` (inclusive) from `data/climate_tas_daily.nc` for each zone in `data/regions.geojson`.

Files in `data/`:
- `climate_tas_daily.nc`: daily gridded near-surface air temperature (`tas`).
- `regions.geojson`: analysis zone polygons (`ZONE_ID`, WGS84).

Task:
For each `ZONE_ID`, compute the spatial mean near-surface air temperature over `{w_start_str}`..`{w_end_str}` in degrees Celsius (°C), rounded to 2 decimal places.

Write `answer.json` mapping each `ZONE_ID` (string) to its mean temperature in °C.
"""
        metas.append(
            _save_e3_case(
                cid,
                family="e3_nc",
                split=split,
                seed=seed,
                city=tag,
                source_id=f"cf18_synthetic_grid_{seed}",
                window=[lon_w, lat_min, lon_e, lat_max, w_start_str, w_end_str],
                provenance="synthetic",
                source_ref="CF-1.8 Conventions (calendar=noleap, 0..360 longitude, scale_factor/add_offset, spherical cos(lat) weighting)",
                prompt=prompt,
                truth={"tolerance": {"type": "abs", "value": 0.15}, "answer": ref},
                variants={
                    "valid_exact_spherical_area": {"values": v_sph},
                    "valid_manual_noleap": {"values": v_man},
                    "trap_ignore_noleap_calendar": {"values": tr_noleap},
                    "trap_unweighted_mean": {"values": tr_unw},
                    "trap_no_lon_wrap": {"values": tr_wrap},
                },
                extra_meta={"target_window": [w_start_str, w_end_str]},
                min_active_traps=3,
            )
        )
    return metas


def main() -> None:
    if OUT_E3.exists():
        shutil.rmtree(OUT_E3)
    OUT_E3.mkdir(parents=True, exist_ok=True)

    print("=== Generating E3 Pool (Seed Band 9000..9099, Zero-Overlap Checked) ===", flush=True)
    m_pop = build_e3_pop_cases()
    m_vec = build_e3_vec_cases()
    m_fld = build_e3_flood_cases()
    m_nc = build_e3_nc_cases()

    all_inst = m_pop + m_vec + m_fld + m_nc
    man_body = json.dumps(all_inst, sort_keys=True, ensure_ascii=False)
    man_sha = hashlib.sha256(man_body.encode("utf-8")).hexdigest()
    manifest = {
        "suite": "e3_pool",
        "seed_band": [9000, 9099],
        "manifest_sha256": man_sha,
        "n_instances": len(all_inst),
        "families": {
            "e3_pop": len(m_pop),
            "e3_vec": len(m_vec),
            "e3_flood": len(m_fld),
            "e3_nc": len(m_nc),
        },
        "instances": all_inst,
    }
    write_json(OUT_E3 / "manifest.json", manifest)

    def _split_doc(fams: list[str], mode_name: str) -> dict[str, Any]:
        sub = [m for m in all_inst if m["family"] in fams]
        return {
            "pool_mode": mode_name,
            "families": fams,
            "manifest_sha256": man_sha,
            "train": [m["case"] for m in sub if m["split"] == "train"],
            "selection": [m["case"] for m in sub if m["split"] == "selection"],
            "near_heldout": [m["case"] for m in sub if m["split"] == "near_heldout"],
            "far_heldout_burned_refs": FAR_HELDOUT_SPECS,
        }

    write_json(OUT_E3 / "splits_primary.json", _split_doc(["e3_pop", "e3_vec", "e3_flood"], "primary_with_n6"))
    write_json(OUT_E3 / "splits_fallback.json", _split_doc(["e3_pop", "e3_vec", "e3_nc"], "fallback_with_v205_noleap"))

    # Strict zero-overlap assertion against BURNED_REGISTRY.json (require_source_meta=True!)
    ov = assert_zero_overlap(OUT_E3, allow_suites=("e3_pool_9000",), require_source_meta=True)
    print(f"\n=== E3 POOL READY: {len(all_inst)} instances | sha={man_sha[:12]} | overlap={ov} ===", flush=True)


if __name__ == "__main__":
    main()

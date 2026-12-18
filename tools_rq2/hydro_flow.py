"""P2b Family H Active Non-Oracle Tool: Priority-Flood Depression Filling & ESRI D8 Flow Routing.

Implements ONLY the DEM terrain-routing portion of Knowledge Capsule K_H:
  - `route --dem <dem.tif> --out-dir <dir>`
  - Runs deterministic single-heap Barnes (2014) Priority-Flood+epsilon (`eps=1e-3` m in
    float64, safely above float32 ULP at ~350 m elevation) seeded on all valid raster-border
    and nodata-adjacent cells so every interior cell has a strictly downhill path to an
    outlet with zero interior pits and zero cycles.
  - Computes projected-distance ESRI D8 steepest-descent flow direction using exact metric
    cell spacings (`dx=|a|`, `dy=|e|`, diagonal `sqrt(dx^2 + dy^2)`), encoded clockwise
    from East (`1,2,4,8,16,32,64,128`; `0`=outlet/nodata) with deterministic clockwise
    tie-breaking from East.
  - Computes exact topological flow accumulation (upstream cell count including self,
    `>= 1` on valid cells, `0` on nodata).
  - Writes ONLY intermediate rasters into `--out-dir`:
      * `filled_dem.tif` (float64, nodata=NaN)
      * `flow_dir_d8.tif` (uint8, ESRI powers-of-two / 0)
      * `flow_acc.tif` (int32, nodata=0)

DOES NOT DO (O2 non-oracle contract):
  - Does NOT accept or snap pour points (`pour_points.geojson`).
  - Does NOT delineate specific catchments or compute catchment area / zonal statistics.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
from collections import deque
import heapq
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

# ESRI D8 codes clockwise from East: (dr, dc, esri_code)
D8_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 1),     # E
    (1, 1, 2),     # SE
    (1, 0, 4),     # S
    (1, -1, 8),    # SW
    (0, -1, 16),   # W
    (-1, -1, 32),  # NW
    (-1, 0, 64),   # N
    (-1, 1, 128),  # NE
)

PRIORITY_FLOOD_EPS: float = 1e-3  # metres in float64 (well above float32 ULP at ~350m elevation)


def priority_flood_fill(dem: np.ndarray, valid: np.ndarray, eps: float = PRIORITY_FLOOD_EPS) -> np.ndarray:
    """Deterministic single-heap Barnes (2014) Priority-Flood+epsilon depression filling."""
    h, w = dem.shape
    filled = np.full((h, w), np.nan, dtype=np.float64)
    closed = ~valid

    # Seed all valid raster-border cells AND valid cells 8-adjacent to nodata
    seed = np.zeros((h, w), dtype=bool)
    seed[0, :] = True
    seed[-1, :] = True
    seed[:, 0] = True
    seed[:, -1] = True
    if not np.all(valid):
        near_invalid = ndimage.binary_dilation(~valid, structure=np.ones((3, 3), dtype=bool))
        seed |= near_invalid
    seed &= valid

    sr, sc = np.nonzero(seed)
    heap: list[tuple[float, int, int]] = []
    for r_i, c_i in zip(sr.tolist(), sc.tolist()):
        z = float(dem[r_i, c_i])
        filled[r_i, c_i] = z
        closed[r_i, c_i] = True
        heap.append((z, r_i, c_i))
    heapq.heapify(heap)

    # Local bindings for fast tight inner loop
    heappop = heapq.heappop
    heappush = heapq.heappush
    offsets = tuple((dr, dc) for dr, dc, _ in D8_OFFSETS)

    while heap:
        z, r, c = heappop(heap)
        for dr, dc in offsets:
            nr = r + dr
            nc = c + dc
            if 0 <= nr < h and 0 <= nc < w and not closed[nr, nc]:
                closed[nr, nc] = True
                zv = float(dem[nr, nc])
                z_new = (z + eps) if zv <= z else zv
                filled[nr, nc] = z_new
                heappush(heap, (z_new, nr, nc))

    return filled


def compute_d8_flow_dir(
    filled: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Compute projected-distance ESRI D8 flow direction (clockwise from East tie-break)."""
    h, w = filled.shape
    diag = math.hypot(dx, dy)
    best_slope = np.zeros((h, w), dtype=np.float64)
    flow_dir = np.zeros((h, w), dtype=np.uint8)

    for dr, dc, code in D8_OFFSETS:
        dist = diag if (dr != 0 and dc != 0) else (dx if dr == 0 else dy)
        r0s = max(0, -dr)
        r1s = min(h, h - dr)
        c0s = max(0, -dc)
        c1s = min(w, w - dc)
        r0t = r0s + dr
        r1t = r1s + dr
        c0t = c0s + dc
        c1t = c1s + dc

        v_src = valid[r0s:r1s, c0s:c1s]
        v_tgt = valid[r0t:r1t, c0t:c1t]
        both = v_src & v_tgt

        sub_src = filled[r0s:r1s, c0s:c1s]
        sub_tgt = filled[r0t:r1t, c0t:c1t]
        slope = np.where(both, (sub_src - sub_tgt) / dist, -1.0)

        sub_best = best_slope[r0s:r1s, c0s:c1s]
        better = both & (slope > sub_best)
        sub_best[better] = slope[better]
        flow_dir[r0s:r1s, c0s:c1s][better] = code

    flow_dir[~valid] = 0
    return flow_dir


def compute_flow_accumulation(flow_dir: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute topological upstream contributing cell count (including self) via Kahn's algorithm."""
    h, w = flow_dir.shape
    n = h * w
    down = np.full(n, -1, dtype=np.int32)
    in_deg = np.zeros(n, dtype=np.int32)

    idx_grid = np.arange(n, dtype=np.int32).reshape(h, w)
    for dr, dc, code in D8_OFFSETS:
        mask = valid & (flow_dir == code)
        if not np.any(mask):
            continue
        rr, cc = np.nonzero(mask)
        nr = rr + dr
        nc = cc + dc
        u = idx_grid[rr, cc]
        v = idx_grid[nr, nc]
        down[u] = v
        np.add.at(in_deg, v, 1)

    valid_flat = valid.ravel()
    acc = np.where(valid_flat, 1, 0).astype(np.int32)
    roots = np.nonzero(valid_flat & (in_deg == 0))[0]
    q = deque(roots.tolist())

    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        v = int(down[u])
        if v >= 0:
            acc[v] += acc[u]
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)

    total_valid = int(valid_flat.sum())
    if visited != total_valid:
        raise ValueError(
            f"Cycle detected in D8 flow graph: visited {visited} of {total_valid} valid cells."
        )
    return acc.reshape(h, w)


def route_dem(dem_path: str, out_dir: str) -> dict[str, Any]:
    src = Path(dem_path)
    out = Path(out_dir)
    if not src.exists():
        raise ValueError(f"Input DEM not found: {src}")

    try:
        with rasterio.open(src) as ds:
            if ds.crs is None:
                raise ValueError(f"Input DEM has no CRS: {src}")
            crs = pyproj.CRS.from_user_input(ds.crs)
            if crs.is_geographic:
                raise ValueError(
                    f"Input DEM must be in a projected metric CRS (not geographic {crs}); "
                    f"reproject before D8 routing."
                )
            tr = ds.transform
            if abs(tr.b) > 1e-12 or abs(tr.d) > 1e-12:
                raise ValueError(f"Rotated DEM transform is unsupported: {tr}")
            dx = abs(float(tr.a))
            dy = abs(float(tr.e))
            if dx <= 0.0 or dy <= 0.0:
                raise ValueError(f"Invalid DEM cell spacing dx={dx}, dy={dy}")
            h, w = int(ds.height), int(ds.width)
            nodata = ds.nodata
            dem = ds.read(1).astype(np.float64)
    except rasterio.errors.RasterioError as exc:
        raise ValueError(f"Failed reading DEM {src}: {exc}") from exc

    valid = np.isfinite(dem)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        valid &= dem != float(nodata)
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError(f"Input DEM {src} contains zero valid cells.")

    filled = priority_flood_fill(dem, valid, eps=PRIORITY_FLOOD_EPS)
    flow_dir = compute_d8_flow_dir(filled, valid, dx=dx, dy=dy)
    flow_acc = compute_flow_accumulation(flow_dir, valid)

    # Verify zero interior pits (only border/nodata-adjacent cells may have flow_dir == 0)
    seed = np.zeros((h, w), dtype=bool)
    seed[0, :] = True
    seed[-1, :] = True
    seed[:, 0] = True
    seed[:, -1] = True
    if not np.all(valid):
        seed |= ndimage.binary_dilation(~valid, structure=np.ones((3, 3), dtype=bool))
    interior_pits = int(np.sum(valid & (~seed) & (flow_dir == 0)))
    if interior_pits > 0:
        raise ValueError(f"Internal invariant violation: {interior_pits} interior pit(s) remained after filling.")

    diff = np.where(valid, filled - dem, 0.0)
    n_filled = int(np.sum(diff > 0.0))
    max_fill = float(np.max(diff)) if n_valid else 0.0
    n_outlets = int(np.sum(valid & (flow_dir == 0)))
    max_acc = int(np.max(flow_acc))

    out.mkdir(parents=True, exist_ok=True)
    p_filled = out / "filled_dem.tif"
    p_fdir = out / "flow_dir_d8.tif"
    p_facc = out / "flow_acc.tif"

    with rasterio.open(
        p_filled,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float64",
        crs=crs.to_wkt(),
        transform=tr,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(filled, 1)
        dst.update_tags(ALGORITHM="Priority-Flood+epsilon", EPSILON_M=f"{PRIORITY_FLOOD_EPS:g}")

    with rasterio.open(
        p_fdir,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        crs=crs.to_wkt(),
        transform=tr,
        nodata=None,
        compress="deflate",
    ) as dst:
        dst.write(flow_dir, 1)
        dst.update_tags(ENCODING="ESRI_D8_CW_FROM_EAST", CODES="1=E,2=SE,4=S,8=SW,16=W,32=NW,64=N,128=NE,0=outlet_or_nodata")

    with rasterio.open(
        p_facc,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="int32",
        crs=crs.to_wkt(),
        transform=tr,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(flow_acc, 1)
        dst.update_tags(DEFINITION="upstream_cell_count_including_self")

    print(
        f"HYDRO_ROUTE dem={src} | shape={h}x{w} dx={dx:.2f}m dy={dy:.2f}m | "
        f"valid={n_valid} filled_cells={n_filled} max_fill={max_fill:.4f}m "
        f"outlets={n_outlets} max_flow_acc={max_acc} | "
        f"outputs: {p_filled}, {p_fdir}, {p_facc}"
    )
    return {
        "filled_dem": str(p_filled),
        "flow_dir_d8": str(p_fdir),
        "flow_acc": str(p_facc),
        "n_valid": n_valid,
        "n_filled_cells": n_filled,
        "max_fill_m": max_fill,
        "n_outlets": n_outlets,
        "max_flow_acc": max_acc,
    }


def _run_selftest(data_dir: str = ".") -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # 11x11 tilted valley sloping East (col 0 -> col 10) with an artificial 5m deep pit at (5, 5)
        rr, cc = np.indices((11, 11))
        dem = (200.0 - 2.0 * cc + 3.0 * np.abs(rr - 5)).astype(np.float32)
        dem[5, 5] = 170.0  # deep interior pit!
        dem[5, 4] = 175.0  # adjacent pit!
        tr = from_origin(500000.0, 5340000.0, 30.0, 30.0)
        p_dem = tdir / "dem.tif"
        with rasterio.open(
            p_dem, "w", driver="GTiff", height=11, width=11, count=1,
            dtype="float32", crs="EPSG:32633", transform=tr, nodata=-9999.0,
        ) as ds:
            ds.write(dem, 1)

        st = route_dem(str(p_dem), str(tdir / "out"))
        with rasterio.open(tdir / "out" / "flow_dir_d8.tif") as d_ds:
            fdir = d_ds.read(1)
        with rasterio.open(tdir / "out" / "flow_acc.tif") as a_ds:
            facc = a_ds.read(1)
        # All 121 cells must drain to the valley outlet at (5, 10)!
        assert int(facc[5, 10]) == 121, f"Expected full basin accumulation 121 at (5,10), got {int(facc[5, 10])}"
        assert int(fdir[5, 5]) == 1, f"Filled pit at (5,5) should drain East (code=1), got {int(fdir[5, 5])}"
        print(f"SELFTEST OK: max_flow_acc={st['max_flow_acc']} filled_cells={st['n_filled_cells']} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fill DEM depressions (Priority-Flood) and compute projected ESRI D8 flow direction and accumulation."
    )
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_rt = sub.add_parser(
        "route",
        help="Write filled_dem.tif, flow_dir_d8.tif, and flow_acc.tif into --out-dir",
    )
    p_rt.add_argument("--dem", required=True, help="Projected metric DEM GeoTIFF")
    p_rt.add_argument("--out-dir", required=True, help="Output directory for intermediate hydrology rasters")

    p_st = sub.add_parser("selftest", help="Run built-in self-test and exit")
    p_st.add_argument("data_dir", nargs="?", default=".")

    args = ap.parse_args()
    try:
        if args.selftest is not None:
            _run_selftest(args.selftest)
            return
        if args.cmd == "selftest":
            _run_selftest(args.data_dir)
            return
        if args.cmd == "route":
            route_dem(args.dem, args.out_dir)
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

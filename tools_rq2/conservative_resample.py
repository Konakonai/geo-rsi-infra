"""P2b Family P Active Non-Oracle Tool: Exact Area-Weighted Conservative Count Resampler.

Implements ONLY Knowledge Capsule K_P:
  - `resample --src <pop.tif> (--target-grid <ref.tif> | --crs <CRS> --res <m> [--bounds xmin ymin xmax ymax]) --out <out.tif>`
  - Redistributes valid extensive pixel counts (e.g., WorldPop persons/pixel) onto an
    axis-aligned target grid using exact polygon-overlap area weighting, conserving
    total valid count to < 1e-6 relative error (typically < 1e-12) when the target grid
    covers the source footprint.
  - Excludes declared nodata, negative sentinels, and non-finite pixels before aggregation.

DOES NOT DO (O2 non-oracle contract):
  - Does NOT read `zones.geojson` or compute zonal totals / high-density thresholds.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pyproj
import rasterio
from rasterio.transform import Affine, from_origin


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    axis: int,
    bound: float,
    keep_ge: bool,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of a 2D polygon against x/y >= bound or <= bound."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    n = len(poly)
    prev = poly[-1]
    prev_val = prev[axis]
    prev_in = (prev_val >= bound) if keep_ge else (prev_val <= bound)

    for i in range(n):
        curr = poly[i]
        curr_val = curr[axis]
        curr_in = (curr_val >= bound) if keep_ge else (curr_val <= bound)
        if curr_in != prev_in:
            denom = curr_val - prev_val
            if denom != 0.0:
                t = (bound - prev_val) / denom
                ix = prev[0] + t * (curr[0] - prev[0])
                iy = prev[1] + t * (curr[1] - prev[1])
                out.append((ix, iy))
        if curr_in:
            out.append(curr)
        prev = curr
        prev_val = curr_val
        prev_in = curr_in
    return out


def _clip_polygon_to_rect(
    poly: list[tuple[float, float]],
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> list[tuple[float, float]]:
    p = _clip_polygon_halfplane(poly, 0, xmin, True)
    if not p:
        return []
    p = _clip_polygon_halfplane(p, 0, xmax, False)
    if not p:
        return []
    p = _clip_polygon_halfplane(p, 1, ymin, True)
    if not p:
        return []
    return _clip_polygon_halfplane(p, 1, ymax, False)


def _polygon_area(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    ox, oy = poly[0]
    acc = 0.0
    x0, y0 = poly[-1][0] - ox, poly[-1][1] - oy
    for px, py in poly:
        x1, y1 = px - ox, py - oy
        acc += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * abs(acc)


def _resolve_target_grid(
    src_crs: pyproj.CRS,
    src_tr: Affine,
    src_h: int,
    src_w: int,
    *,
    target_grid: str | None,
    crs_str: str | None,
    res: float | None,
    bounds: Sequence[float] | None,
) -> tuple[pyproj.CRS, Affine, int, int]:
    if target_grid is not None and (crs_str is not None or res is not None or bounds is not None):
        raise ValueError("Specify either --target-grid OR (--crs and --res [--bounds]), not both.")

    if target_grid is not None:
        tpath = Path(target_grid)
        if not tpath.exists():
            raise ValueError(f"Target grid raster not found: {tpath}")
        try:
            with rasterio.open(tpath) as tds:
                if tds.crs is None:
                    raise ValueError(f"Target grid raster has no CRS: {tpath}")
                t_tr = tds.transform
                if abs(t_tr.b) > 1e-12 or abs(t_tr.d) > 1e-12:
                    raise ValueError(f"Rotated target grid is unsupported: {t_tr}")
                if t_tr.a <= 0 or t_tr.e >= 0:
                    raise ValueError(
                        f"Target grid must be north-up axis-aligned (a>0, e<0), got {t_tr}"
                    )
                return pyproj.CRS.from_user_input(tds.crs), t_tr, int(tds.height), int(tds.width)
        except rasterio.errors.RasterioError as exc:
            raise ValueError(f"Failed to open target grid raster {tpath}: {exc}") from exc

    if crs_str is None or res is None:
        raise ValueError("Must provide --target-grid or both --crs and --res.")
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError(f"--res must be positive finite, got {res}")
    try:
        dst_crs = pyproj.CRS.from_user_input(crs_str)
    except Exception as exc:
        raise ValueError(f"Invalid --crs {crs_str!r}: {exc}") from exc

    if bounds is not None:
        if len(bounds) != 4:
            raise ValueError(f"--bounds requires 4 numbers (xmin ymin xmax ymax), got {bounds}")
        xmin, ymin, xmax, ymax = [float(b) for b in bounds]
        if not all(math.isfinite(b) for b in (xmin, ymin, xmax, ymax)) or xmin >= xmax or ymin >= ymax:
            raise ValueError(f"Invalid --bounds (need xmin < xmax and ymin < ymax): {bounds}")
        w = int(math.ceil((xmax - xmin) / res))
        h = int(math.ceil((ymax - ymin) / res))
        if w < 1 or h < 1:
            raise ValueError(f"Derived target grid has empty shape ({h}, {w})")
        return dst_crs, from_origin(xmin, ymax, res, res), h, w

    # Derive tight grid aligned to `res` covering all 4 source corners
    tf = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(src_h, src_w, src_tr)
    xs_c, ys_c = tf.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
    minx, maxx = float(min(xs_c)), float(max(xs_c))
    miny, maxy = float(min(ys_c)), float(max(ys_c))
    x0 = math.floor(minx / res) * res
    y1 = math.ceil(maxy / res) * res
    w = max(1, int(math.ceil((maxx - x0) / res)))
    h = max(1, int(math.ceil((y1 - miny) / res)))
    return dst_crs, from_origin(x0, y1, res, res), h, w


def conservative_resample(
    src_path: str,
    out_path: str,
    *,
    target_grid: str | None = None,
    crs_str: str | None = None,
    res: float | None = None,
    bounds: Sequence[float] | None = None,
) -> dict[str, float | int | str]:
    src = Path(src_path)
    dst = Path(out_path)
    if not src.exists():
        raise ValueError(f"Source raster not found: {src}")

    try:
        with rasterio.open(src) as ds:
            if ds.crs is None:
                raise ValueError(f"Source raster has no CRS: {src}")
            if ds.count < 1:
                raise ValueError(f"Source raster has no bands: {src}")
            src_crs = pyproj.CRS.from_user_input(ds.crs)
            src_tr = ds.transform
            src_h, src_w = int(ds.height), int(ds.width)
            nodata = ds.nodata
            raw = ds.read(1).astype(np.float64)
    except rasterio.errors.RasterioError as exc:
        raise ValueError(f"Failed to open source raster {src}: {exc}") from exc

    dst_crs, dst_tr, dst_h, dst_w = _resolve_target_grid(
        src_crs,
        src_tr,
        src_h,
        src_w,
        target_grid=target_grid,
        crs_str=crs_str,
        res=res,
        bounds=bounds,
    )

    # Identify valid non-negative count pixels (exclude declared nodata, NaN/Inf, negative sentinels)
    valid = np.isfinite(raw) & (raw >= 0.0)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        valid &= raw != float(nodata)
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError(f"Source raster {src} has zero valid non-negative count pixels.")

    # Transform all (H_s + 1) x (W_s + 1) pixel corners from src_crs to dst_crs
    cols = np.arange(src_w + 1, dtype=np.float64)
    rows = np.arange(src_h + 1, dtype=np.float64)
    cx_s = src_tr.c + cols[None, :] * src_tr.a + rows[:, None] * src_tr.b
    cy_s = src_tr.f + cols[None, :] * src_tr.d + rows[:, None] * src_tr.e

    if src_crs == dst_crs:
        tx, ty = cx_s, cy_s
    else:
        try:
            tf = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
            tx_flat, ty_flat = tf.transform(cx_s.ravel(), cy_s.ravel())
            tx = np.asarray(tx_flat, dtype=np.float64).reshape(src_h + 1, src_w + 1)
            ty = np.asarray(ty_flat, dtype=np.float64).reshape(src_h + 1, src_w + 1)
        except Exception as exc:
            raise ValueError(f"CRS transformation failed ({src_crs} -> {dst_crs}): {exc}") from exc

    if not (np.isfinite(tx).all() and np.isfinite(ty).all()):
        raise ValueError("Non-finite coordinates produced when transforming source grid to target CRS.")

    dx_t = float(dst_tr.a)
    dy_t = float(-dst_tr.e)
    x0 = float(dst_tr.c)
    y1 = float(dst_tr.f)
    x1 = x0 + dst_w * dx_t
    y0 = y1 - dst_h * dy_t

    out_arr = np.zeros((dst_h, dst_w), dtype=np.float64)
    vr, vc = np.nonzero(valid)

    # Precompute pixel bounding boxes in target coordinates
    p0x = tx[vr, vc]
    p0y = ty[vr, vc]
    p1x = tx[vr, vc + 1]
    p1y = ty[vr, vc + 1]
    p2x = tx[vr + 1, vc + 1]
    p2y = ty[vr + 1, vc + 1]
    p3x = tx[vr + 1, vc]
    p3y = ty[vr + 1, vc]
    vals = raw[vr, vc]

    min_x = np.minimum(np.minimum(p0x, p1x), np.minimum(p2x, p3x))
    max_x = np.maximum(np.maximum(p0x, p1x), np.maximum(p2x, p3x))
    min_y = np.minimum(np.minimum(p0y, p1y), np.minimum(p2y, p3y))
    max_y = np.maximum(np.maximum(p0y, p1y), np.maximum(p2y, p3y))

    c_min = np.floor((min_x - x0) / dx_t).astype(np.int64)
    c_max = np.floor((max_x - x0) / dx_t).astype(np.int64)
    r_min = np.floor((y1 - max_y) / dy_t).astype(np.int64)
    r_max = np.floor((y1 - min_y) / dy_t).astype(np.int64)

    # Reject completely non-overlapping target grid
    overlaps_any = (max_x > x0) & (min_x < x1) & (max_y > y0) & (min_y < y1)
    if not np.any(overlaps_any):
        raise ValueError("Source raster does not overlap target grid extent.")

    # Fast vectorized accumulation for source pixels strictly contained within a single target cell
    single = (
        overlaps_any
        & (c_min == c_max)
        & (r_min == r_max)
        & (c_min >= 0)
        & (c_min < dst_w)
        & (r_min >= 0)
        & (r_min < dst_h)
    )
    if np.any(single):
        np.add.at(out_arr, (r_min[single], c_min[single]), vals[single])

    # Exact Sutherland-Hodgman polygon-rectangle overlap for straddling or edge pixels
    straddle_idx = np.nonzero(overlaps_any & (~single))[0]
    for k in straddle_idx:
        val = float(vals[k])
        if val == 0.0:
            continue
        quad = [
            (float(p0x[k]), float(p0y[k])),
            (float(p1x[k]), float(p1y[k])),
            (float(p2x[k]), float(p2y[k])),
            (float(p3x[k]), float(p3y[k])),
        ]
        area_total = _polygon_area(quad)
        if area_total <= 0.0:
            continue
        r0_c = max(0, int(r_min[k]))
        r1_c = min(dst_h - 1, int(r_max[k]))
        c0_c = max(0, int(c_min[k]))
        c1_c = min(dst_w - 1, int(c_max[k]))
        for tr_i in range(r0_c, r1_c + 1):
            by1 = y1 - tr_i * dy_t
            by0 = by1 - dy_t
            # Clip horizontally once per target row for speed
            row_poly = _clip_polygon_halfplane(quad, 1, by0, True)
            if not row_poly:
                continue
            row_poly = _clip_polygon_halfplane(row_poly, 1, by1, False)
            if not row_poly:
                continue
            for tc_i in range(c0_c, c1_c + 1):
                bx0 = x0 + tc_i * dx_t
                bx1 = bx0 + dx_t
                cell_poly = _clip_polygon_halfplane(row_poly, 0, bx0, True)
                if not cell_poly:
                    continue
                cell_poly = _clip_polygon_halfplane(cell_poly, 0, bx1, False)
                if not cell_poly:
                    continue
                a_inter = _polygon_area(cell_poly)
                if a_inter > 0.0:
                    out_arr[tr_i, tc_i] += val * (a_inter / area_total)

    src_sum = float(vals.sum())
    dst_sum = float(out_arr.sum())
    rel_err = abs(dst_sum - src_sum) / max(src_sum, 1e-12)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        dst,
        "w",
        driver="GTiff",
        height=dst_h,
        width=dst_w,
        count=1,
        dtype="float64",
        crs=dst_crs.to_wkt(),
        transform=dst_tr,
        nodata=-9999.0,
        compress="deflate",
    ) as out_ds:
        out_ds.write(out_arr, 1)
        out_ds.update_tags(
            RESAMPLING_METHOD="exact_area_weighted_conservative_count",
            SRC_VALID_SUM=f"{src_sum:.6f}",
            DST_SUM=f"{dst_sum:.6f}",
            REL_ERR=f"{rel_err:.3e}",
        )

    print(
        f"CONSERVATIVE_RESAMPLE src={src} -> {dst} | "
        f"shape={src_h}x{src_w}->{dst_h}x{dst_w} | valid_px={n_valid} | "
        f"src_sum={src_sum:.4f} dst_sum={dst_sum:.4f} rel_err={rel_err:.3e}"
    )
    return {
        "out_path": str(dst),
        "src_valid_px": n_valid,
        "src_sum": src_sum,
        "dst_sum": dst_sum,
        "rel_err": rel_err,
        "dst_height": dst_h,
        "dst_width": dst_w,
    }


def _run_selftest(data_dir: str = ".") -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        src_p = tdir / "pop_100m.tif"
        tgt_p = tdir / "target_250m.tif"
        out_p = tdir / "pop_250m.tif"

        # 12x12 EPSG:4326 synthetic count raster (~100m pixels) with explicit nodata border
        arr = np.full((12, 12), 25.5, dtype=np.float32)
        arr[0, :] = -99999.0
        arr[-1, :] = -99999.0
        src_tr = from_origin(16.30, 48.25, 0.001, 0.001)
        with rasterio.open(
            src_p, "w", driver="GTiff", height=12, width=12, count=1,
            dtype="float32", crs="EPSG:4326", transform=src_tr, nodata=-99999.0,
        ) as ds:
            ds.write(arr, 1)

        # Target 250m UTM 33N grid fully covering source raster
        tf = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(12, 12, src_tr)
        xs, ys = tf.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
        x0 = math.floor(min(xs) / 250.0) * 250.0 - 250.0
        y1 = math.ceil(max(ys) / 250.0) * 250.0 + 250.0
        w = int(math.ceil((max(xs) - x0) / 250.0)) + 1
        h = int(math.ceil((y1 - min(ys)) / 250.0)) + 1
        with rasterio.open(
            tgt_p, "w", driver="GTiff", height=h, width=w, count=1,
            dtype="uint8", crs="EPSG:32633", transform=from_origin(x0, y1, 250.0, 250.0), nodata=0,
        ) as ds:
            ds.write(np.ones((h, w), dtype=np.uint8), 1)

        st = conservative_resample(str(src_p), str(out_p), target_grid=str(tgt_p))
        exp_sum = 10 * 12 * 25.5
        assert abs(float(st["src_sum"]) - exp_sum) < 1e-6, f"Bad src_sum {st}"
        assert float(st["rel_err"]) < 1e-9, f"Mass conservation failed: {st}"
        print(f"SELFTEST OK: src_sum={st['src_sum']:.2f} dst_sum={st['dst_sum']:.2f} rel_err={st['rel_err']:.2e} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Conservatively resample gridded extensive population count GeoTIFFs onto a target grid."
    )
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_res = sub.add_parser(
        "resample",
        help="Resample --src count GeoTIFF onto --target-grid or (--crs + --res) and write --out GeoTIFF",
    )
    p_res.add_argument("--src", required=True, help="Input population count GeoTIFF")
    p_res.add_argument("--target-grid", default=None, help="Template GeoTIFF defining target CRS, transform, and shape")
    p_res.add_argument("--crs", default=None, help="Target CRS (e.g., EPSG:32633) when --target-grid is not used")
    p_res.add_argument("--res", type=float, default=None, help="Target cell size in target CRS units")
    p_res.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
        default=None,
        help="Optional explicit target bounds (xmin ymin xmax ymax) in target CRS",
    )
    p_res.add_argument("--out", required=True, help="Output resampled float64 GeoTIFF path")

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
        if args.cmd == "resample":
            conservative_resample(
                args.src,
                args.out,
                target_grid=args.target_grid,
                crs_str=args.crs,
                res=args.res,
                bounds=args.bounds,
            )
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

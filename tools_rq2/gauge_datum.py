"""P2b Family F Active Non-Oracle Tool: Vertical Datum Gauge Converter & 8-Connected River Flood Mask.

Implements ONLY Knowledge Capsule K_F:
  - `inundate --dem <dem.tif> --datum-shift <datum_to_egm2008.tif> --gauges <gauges.csv> --river <river.gpkg|geojson> [--river-vertices <pts.geojson>] --out-dir <dir>`
  - Converts staff-gauge stage readings `W_cm` (cm above `zero_height_m` in `zero_datum`)
    into DEM EGM2008 orthometric elevation:
      `wse_local_m = zero_height_m + W_cm / 100.0`
      `wse_egm2008_m = wse_local_m + datum_offset_m`
    where `datum_offset_m = EGM2008 - local_datum` is bilinearly sampled from `--datum-shift`.
  - Linearly interpolates `wse_egm2008` along river chainage (`river_km`, clamped at ends).
  - Restricts inundation to DEM cells with `dem < wse_egm2008` that are 8-connected to
    rasterized river-channel cells (`all_touched=True`).
  - Writes ONLY intermediate outputs into `--out-dir`:
      * `wse_egm2008.tif` (float32, nodata=NaN)
      * `flood_mask_8conn.tif` (uint8, 0/1)
      * `gauges_egm2008.csv`

DOES NOT DO (O2 non-oracle contract):
  - Does NOT read `zones.geojson` or `buildings.geojson`.
  - Does NOT compute `flooded_ha` or `buildings_exposed`.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds, from_origin
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point

REQUIRED_GAUGE_COLS = {
    "gauge_id",
    "river_km",
    "lon",
    "lat",
    "zero_height_m",
    "zero_datum",
    "W_cm",
}


def _sample_datum_bilinear(
    off_arr: np.ndarray,
    off_tr: rasterio.Affine,
    off_nodata: float | None,
    x: float,
    y: float,
) -> float:
    gh, gw = off_arr.shape
    col_raw, row_raw = ~off_tr * (x, y)
    # Fail closed if point lies outside raster extent
    if col_raw < 0.0 or col_raw > gw or row_raw < 0.0 or row_raw > gh:
        raise ValueError(
            f"Gauge coordinate ({x:.6f}, {y:.6f}) falls outside datum-shift raster bounds "
            f"(col={col_raw:.2f}, row={row_raw:.2f}, shape={gh}x{gw})."
        )
    col_f = float(np.clip(col_raw - 0.5, 0.0, max(0.0, gw - 1.0)))
    row_f = float(np.clip(row_raw - 0.5, 0.0, max(0.0, gh - 1.0)))
    r0 = int(math.floor(row_f))
    c0 = int(math.floor(col_f))
    r1 = min(r0 + 1, gh - 1)
    c1 = min(c0 + 1, gw - 1)
    dr = row_f - r0
    dc = col_f - c0

    corners = [
        float(off_arr[r0, c0]),
        float(off_arr[r0, c1]),
        float(off_arr[r1, c0]),
        float(off_arr[r1, c1]),
    ]
    for v in corners:
        if not math.isfinite(v):
            raise ValueError(f"Datum-shift raster has non-finite value at gauge ({x:.6f}, {y:.6f}).")
        if off_nodata is not None and not math.isnan(off_nodata) and v == float(off_nodata):
            raise ValueError(f"Datum-shift raster has nodata ({off_nodata}) at gauge ({x:.6f}, {y:.6f}).")

    v00, v01, v10, v11 = corners
    return (1.0 - dr) * ((1.0 - dc) * v00 + dc * v01) + dr * ((1.0 - dc) * v10 + dc * v11)


def _extract_river_vertices(
    river_gdf: gpd.GeoDataFrame,
    vertices_path: str | None,
    dem_crs: pyproj.CRS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rv_xy [N,2], rv_km [N]) in DEM CRS."""
    if vertices_path is not None:
        vp = Path(vertices_path)
        if not vp.exists():
            raise ValueError(f"River vertices file not found: {vp}")
        try:
            vgdf = gpd.read_file(vp)
        except Exception as exc:
            raise ValueError(f"Failed reading river vertices {vp}: {exc}") from exc
        if vgdf.crs is None:
            raise ValueError(f"River vertices file has no CRS: {vp}")
        if "river_km" not in vgdf.columns:
            raise ValueError(f"River vertices file missing 'river_km' column: {list(vgdf.columns)}")
        vgdf = vgdf.to_crs(dem_crs)
        pts_xy = []
        pts_km = []
        for _, row in vgdf.iterrows():
            g = row.geometry
            if g is None or g.is_empty:
                continue
            if g.geom_type != "Point":
                raise ValueError(f"Expected Point geometries in --river-vertices, got {g.geom_type}")
            pts_xy.append((float(g.x), float(g.y)))
            pts_km.append(float(row["river_km"]))
        if not pts_xy:
            raise ValueError(f"No valid Point vertices found in {vp}")
        return np.asarray(pts_xy, dtype=np.float64), np.asarray(pts_km, dtype=np.float64)

    # Derive cumulative river_km directly from ordered river centerline vertices
    pts_xy = []
    pts_km = []
    cum_km = 0.0
    start_km_offset = 0.0
    if "start_km" in river_gdf.columns and len(river_gdf) > 0:
        try:
            v = float(river_gdf["start_km"].iloc[0])
            if math.isfinite(v):
                start_km_offset = v
        except (TypeError, ValueError):
            pass

    cum_km = start_km_offset
    for g in river_gdf.geometry:
        if g is None or g.is_empty:
            continue
        lines = []
        if g.geom_type == "LineString":
            lines = [g]
        elif g.geom_type == "MultiLineString":
            lines = list(g.geoms)
        else:
            raise ValueError(f"Unsupported river geometry type {g.geom_type!r}; expected LineString/MultiLineString.")
        for line in lines:
            coords = list(line.coords)
            for coord in coords:
                x, y = float(coord[0]), float(coord[1])
                if pts_xy:
                    cum_km += math.hypot(x - pts_xy[-1][0], y - pts_xy[-1][1]) / 1000.0
                pts_xy.append((x, y))
                pts_km.append(cum_km)

    if len(pts_xy) < 2:
        raise ValueError("River centerline must contain at least 2 vertices.")
    return np.asarray(pts_xy, dtype=np.float64), np.asarray(pts_km, dtype=np.float64)


def run_inundate(
    dem_path: str,
    datum_shift_path: str,
    gauges_path: str,
    river_path: str,
    out_dir: str,
    *,
    river_vertices_path: str | None = None,
) -> dict[str, Any]:
    p_dem = Path(dem_path)
    p_dat = Path(datum_shift_path)
    p_gau = Path(gauges_path)
    p_riv = Path(river_path)
    out = Path(out_dir)

    for label, p in (("DEM", p_dem), ("datum-shift", p_dat), ("gauges", p_gau), ("river", p_riv)):
        if not p.exists():
            raise ValueError(f"Input {label} file not found: {p}")

    # 1. Read DEM
    try:
        with rasterio.open(p_dem) as ds:
            if ds.crs is None:
                raise ValueError(f"DEM has no CRS: {p_dem}")
            dem_crs = pyproj.CRS.from_user_input(ds.crs)
            if dem_crs.is_geographic:
                raise ValueError(f"DEM must use a projected metric CRS, got geographic CRS {dem_crs}")
            dem_tr = ds.transform
            dem_h, dem_w = int(ds.height), int(ds.width)
            dem_nodata = ds.nodata
            dem = ds.read(1).astype(np.float64)
    except rasterio.errors.RasterioError as exc:
        raise ValueError(f"Failed reading DEM {p_dem}: {exc}") from exc

    valid_dem = np.isfinite(dem)
    if dem_nodata is not None and not (isinstance(dem_nodata, float) and math.isnan(dem_nodata)):
        valid_dem &= dem != float(dem_nodata)
    if not np.any(valid_dem):
        raise ValueError(f"DEM {p_dem} has zero valid elevation pixels.")

    # 2. Read datum-shift raster
    try:
        with rasterio.open(p_dat) as dds:
            if dds.crs is None:
                raise ValueError(f"Datum-shift raster has no CRS: {p_dat}")
            dat_crs = pyproj.CRS.from_user_input(dds.crs)
            dat_tr = dds.transform
            dat_nodata = dds.nodata
            dat_arr = dds.read(1).astype(np.float64)
    except rasterio.errors.RasterioError as exc:
        raise ValueError(f"Failed reading datum-shift raster {p_dat}: {exc}") from exc

    tf_wgs_to_dat = pyproj.Transformer.from_crs("EPSG:4326", dat_crs, always_xy=True)

    # 3. Read & convert gauges CSV
    try:
        with p_gau.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"Gauges CSV is empty: {p_gau}")
            missing_cols = REQUIRED_GAUGE_COLS - set(reader.fieldnames)
            if missing_cols:
                raise ValueError(f"Gauges CSV missing required columns {sorted(missing_cols)} (got {reader.fieldnames})")
            raw_rows = list(reader)
    except OSError as exc:
        raise ValueError(f"Failed reading gauges CSV {p_gau}: {exc}") from exc

    if not raw_rows:
        raise ValueError(f"Gauges CSV has zero rows: {p_gau}")

    converted_rows: list[dict[str, Any]] = []
    seen_rkm: dict[float, float] = {}
    for row in raw_rows:
        try:
            gid = str(row["gauge_id"]).strip()
            rkm = float(row["river_km"])
            lon = float(row["lon"])
            lat = float(row["lat"])
            zero_h = float(row["zero_height_m"])
            z_datum = str(row["zero_datum"]).strip()
            w_cm = float(row["W_cm"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Malformed numeric value in gauges CSV row {row}: {exc}") from exc
        if not gid:
            raise ValueError(f"Empty gauge_id in row {row}")
        if not all(math.isfinite(v) for v in (rkm, lon, lat, zero_h, w_cm)):
            raise ValueError(f"Non-finite value in gauge row {gid}")

        dx_pt, dy_pt = tf_wgs_to_dat.transform(lon, lat)
        off_m = _sample_datum_bilinear(dat_arr, dat_tr, dat_nodata, float(dx_pt), float(dy_pt))
        wse_local = zero_h + (w_cm / 100.0)
        wse_egm = wse_local + off_m

        if rkm in seen_rkm and abs(seen_rkm[rkm] - wse_egm) > 1e-6:
            raise ValueError(f"Conflicting duplicate river_km={rkm} in gauges CSV")
        seen_rkm[rkm] = wse_egm

        converted_rows.append(
            {
                "gauge_id": gid,
                "river_km": rkm,
                "lon": lon,
                "lat": lat,
                "zero_height_m": zero_h,
                "zero_datum": z_datum,
                "W_cm": w_cm,
                "datum_offset_m": round(off_m, 6),
                "wse_local_m": round(wse_local, 6),
                "wse_egm2008_m": round(wse_egm, 6),
            }
        )

    converted_rows.sort(key=lambda r: float(r["river_km"]))
    g_rkms = np.array([r["river_km"] for r in converted_rows], dtype=np.float64)
    g_wses = np.array([r["wse_local_m"] + r["datum_offset_m"] for r in converted_rows], dtype=np.float64)

    # 4. Read river centerline & derive chainage vertices
    try:
        riv_gdf = gpd.read_file(p_riv)
    except Exception as exc:
        raise ValueError(f"Failed reading river vector {p_riv}: {exc}") from exc
    if riv_gdf.crs is None:
        raise ValueError(f"River vector has no CRS: {p_riv}")
    riv_proj = riv_gdf.to_crs(dem_crs)
    riv_geoms = [g for g in riv_proj.geometry if g is not None and not g.is_empty]
    if not riv_geoms:
        raise ValueError(f"River vector has zero non-empty geometries: {p_riv}")

    rv_xy, rv_km = _extract_river_vertices(riv_proj, river_vertices_path, dem_crs)

    # 5. Interpolate WSE along nearest river vertex chainage (clamped at ends)
    rr, cc = np.indices((dem_h, dem_w))
    px_x, px_y = rasterio.transform.xy(dem_tr, rr.ravel(), cc.ravel(), offset="center")
    px_xy = np.column_stack([np.asarray(px_x, dtype=np.float64), np.asarray(px_y, dtype=np.float64)])
    _, nn_idx = cKDTree(rv_xy).query(px_xy)
    cell_rkm = rv_km[nn_idx].reshape(dem_h, dem_w)
    wse_grid = np.interp(cell_rkm, g_rkms, g_wses)

    # 6. 8-connected flood inundation mask seeded from river channel cells
    below = valid_dem & (dem < wse_grid)
    river_seed = (
        rasterize(
            [(g, 1) for g in riv_geoms],
            out_shape=(dem_h, dem_w),
            transform=dem_tr,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
        > 0
    )
    lbl, _ = ndimage.label(below, structure=np.ones((3, 3), dtype=bool))
    touch_labels = np.unique(lbl[river_seed & (lbl > 0)])
    if touch_labels.size > 0:
        flood_mask = np.isin(lbl, touch_labels).astype(np.uint8)
    else:
        flood_mask = np.zeros((dem_h, dem_w), dtype=np.uint8)

    # 7. Write ONLY intermediate artifacts
    out.mkdir(parents=True, exist_ok=True)
    wse_tif = out / "wse_egm2008.tif"
    mask_tif = out / "flood_mask_8conn.tif"
    gauges_csv = out / "gauges_egm2008.csv"

    wse_out = np.where(valid_dem, wse_grid, np.nan).astype(np.float32)
    with rasterio.open(
        wse_tif,
        "w",
        driver="GTiff",
        height=dem_h,
        width=dem_w,
        count=1,
        dtype="float32",
        crs=dem_crs.to_wkt(),
        transform=dem_tr,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(wse_out, 1)
        dst.update_tags(VERTICAL_DATUM="EPSG:3855 (EGM2008)", UNITS="metre")

    with rasterio.open(
        mask_tif,
        "w",
        driver="GTiff",
        height=dem_h,
        width=dem_w,
        count=1,
        dtype="uint8",
        crs=dem_crs.to_wkt(),
        transform=dem_tr,
        nodata=None,
        compress="deflate",
    ) as dst:
        dst.write(flood_mask, 1)
        dst.update_tags(CONNECTIVITY="8", SEED_ALL_TOUCHED="true")

    out_cols = [
        "gauge_id",
        "river_km",
        "lon",
        "lat",
        "zero_height_m",
        "zero_datum",
        "W_cm",
        "datum_offset_m",
        "wse_local_m",
        "wse_egm2008_m",
    ]
    with gauges_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out_cols)
        w.writeheader()
        w.writerows(converted_rows)

    n_below = int(below.sum())
    n_flood = int(flood_mask.sum())
    print(
        f"GAUGE_DATUM gauges={len(converted_rows)} | below_wse={n_below} -> "
        f"flooded_8conn={n_flood} (excluded_disconnected={n_below - n_flood}) | "
        f"outputs: {wse_tif}, {mask_tif}, {gauges_csv}"
    )
    return {
        "wse_tif": str(wse_tif),
        "flood_mask_tif": str(mask_tif),
        "gauges_csv": str(gauges_csv),
        "n_gauges": len(converted_rows),
        "below_cells": n_below,
        "flooded_cells": n_flood,
    }


def _run_selftest(data_dir: str = ".") -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        H, W = 20, 20
        cell = 30.0
        tr = from_origin(500000.0, 5340000.0, cell, cell)

        # Flat valley at row 10 (elev=100), levee at row 5 (elev=110), behind-levee polder at rows 0..4 (elev=99)
        dem = np.full((H, W), 106.0, dtype=np.float32)
        dem[8:13, :] = 100.0  # river + connected floodplain (5 rows x 20 cols = 100 cells)
        dem[5:8, :] = 110.0   # levee
        dem[0:4, :] = 99.0    # disconnected low polder (4 rows x 20 cols = 80 cells)
        with rasterio.open(
            tdir / "dem_30m.tif", "w", driver="GTiff", height=H, width=W, count=1,
            dtype="float32", crs="EPSG:32633", transform=tr, nodata=-9999.0,
        ) as ds:
            ds.write(dem, 1)

        # Datum shift = +1.5 m across scene
        tf_ll = pyproj.Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(H, W, tr)
        lons, lats = tf_ll.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
        gtr = from_bounds(min(lons) - 0.05, min(lats) - 0.05, max(lons) + 0.05, max(lats) + 0.05, 8, 8)
        with rasterio.open(
            tdir / "datum_to_egm2008.tif", "w", driver="GTiff", height=8, width=8, count=1,
            dtype="float32", crs="EPSG:4326", transform=gtr, nodata=-9999.0,
        ) as ds:
            ds.write(np.full((8, 8), 1.5, dtype=np.float32), 1)

        # River along row 10
        x_start, y_mid = rasterio.transform.xy(tr, 10, 0, offset="center")
        x_end, _ = rasterio.transform.xy(tr, 10, W - 1, offset="center")
        riv = gpd.GeoDataFrame([{"river_id": "R1"}], geometry=[LineString([(x_start, y_mid), (x_end, y_mid)])], crs="EPSG:32633").to_crs("EPSG:4326")
        riv.to_file(tdir / "river.geojson", driver="GeoJSON")

        # Gauges: zero_height_m=99.0, W_cm=250 (2.5m), datum_offset=+1.5m -> wse_egm2008 = 103.0m
        glon0, glat0 = tf_ll.transform(x_start, y_mid)
        glon1, glat1 = tf_ll.transform(x_end, y_mid)
        rlen_km = (x_end - x_start) / 1000.0
        with (tdir / "gauges.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["gauge_id", "river_km", "lon", "lat", "zero_height_m", "zero_datum", "W_cm"])
            w.writeheader()
            w.writerow({"gauge_id": "G1", "river_km": 0.0, "lon": glon0, "lat": glat0, "zero_height_m": 99.0, "zero_datum": "EPSG:5778", "W_cm": 250})
            w.writerow({"gauge_id": "G2", "river_km": round(rlen_km, 4), "lon": glon1, "lat": glat1, "zero_height_m": 99.0, "zero_datum": "EPSG:5778", "W_cm": 250})

        st = run_inundate(
            str(tdir / "dem_30m.tif"),
            str(tdir / "datum_to_egm2008.tif"),
            str(tdir / "gauges.csv"),
            str(tdir / "river.geojson"),
            str(tdir / "out"),
        )
        # Connected floodplain = 100 cells; disconnected polder (80 cells) MUST be excluded!
        assert st["below_cells"] == 180 and st["flooded_cells"] == 100, f"Unexpected counts: {st}"
        print(f"SELFTEST OK: below={st['below_cells']} flooded_8conn={st['flooded_cells']} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert hydrometric gauge elevations to EGM2008 and generate 8-connected river flood inundation rasters."
    )
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_in = sub.add_parser(
        "inundate",
        help="Write wse_egm2008.tif, flood_mask_8conn.tif, and gauges_egm2008.csv into --out-dir",
    )
    p_in.add_argument("--dem", required=True, help="Projected EGM2008 DEM GeoTIFF")
    p_in.add_argument("--datum-shift", required=True, help="Vertical datum shift GeoTIFF (EGM2008 - local_datum, m)")
    p_in.add_argument("--gauges", required=True, help="Hydrometric gauges CSV")
    p_in.add_argument("--river", required=True, help="River centerline GeoJSON or GeoPackage")
    p_in.add_argument("--river-vertices", default=None, help="Optional river vertices Point layer with river_km column")
    p_in.add_argument("--out-dir", required=True, help="Output directory for intermediate rasters and CSV")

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
        if args.cmd == "inundate":
            run_inundate(
                args.dem,
                args.datum_shift,
                args.gauges,
                args.river,
                args.out_dir,
                river_vertices_path=args.river_vertices,
            )
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

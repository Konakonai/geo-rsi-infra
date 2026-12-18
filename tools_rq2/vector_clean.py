"""P2b Family V Active Non-Oracle Tool: Multi-Layer GeoPackage Vector Cleaner & Dissolver.

Implements ONLY Knowledge Capsule K_V:
  - `clean --input <in.gpkg> --target-crs <EPSG:...> --out <out.gpkg> [--dissolve-by <col>] [--layers <l1,l2>] [--exclude-layers <l1,...>] [--min-area <float>] [--summary-json <path>]`
  - Enumerates ALL layers in the input GeoPackage (via pyogrio.list_layers), skipping
    non-spatial metadata tables while reporting every layer in the JSON summary.
  - Reprojects each selected spatial layer to `--target-crs`, repairs invalid/self-intersecting
    geometries via `shapely.make_valid`, extracts polygonal components only, drops empty or
    zero-area slivers, and writes:
      * Layer 0 (`cleaned_dissolved`): overlap-dissolved polygon footprint (globally or per
        `--dissolve-by` column) so default reads have zero overlap double-counting.
      * Layer 1 (`cleaned_features`): individual repaired polygonal features with `_source_layer`.
      * Companion JSON summary (`<out>.summary.json` or `--summary-json`).

DOES NOT DO (O2 non-oracle contract):
  - Does NOT read `zones.geojson`, clip to reporting zones, or compute `green_ha`/`green_pct`.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio
import pyproj
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union


def _extract_polygonal(geom: Any, min_area: float) -> Polygon | MultiPolygon | None:
    """Repair geometry and keep only valid Polygon/MultiPolygon parts above min_area."""
    if geom is None or geom.is_empty:
        return None
    repaired = shapely.make_valid(geom)
    if repaired is None or repaired.is_empty:
        return None

    polys: list[Polygon] = []

    def _collect(g: Any) -> None:
        if g is None or g.is_empty:
            return
        gt = g.geom_type
        if gt == "Polygon":
            if g.area > min_area:
                polys.append(g)
        elif gt in ("MultiPolygon", "GeometryCollection"):
            for sub in g.geoms:
                _collect(sub)

    _collect(repaired)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    u = unary_union(polys)
    if u.is_empty:
        return None
    if u.geom_type == "Polygon":
        return u if u.area > min_area else None
    if u.geom_type == "MultiPolygon":
        parts = [p for p in u.geoms if p.area > min_area]
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(parts)
    # Fallback for unexpected GeometryCollection after union
    final_polys = []
    for sub in getattr(u, "geoms", []):
        if sub.geom_type == "Polygon" and sub.area > min_area:
            final_polys.append(sub)
        elif sub.geom_type == "MultiPolygon":
            final_polys.extend([p for p in sub.geoms if p.area > min_area])
    if not final_polys:
        return None
    return final_polys[0] if len(final_polys) == 1 else MultiPolygon(final_polys)


def clean_gpkg(
    input_path: str,
    target_crs_str: str,
    out_path: str,
    *,
    dissolve_by: str | None = None,
    include_layers: list[str] | None = None,
    exclude_layers: list[str] | None = None,
    min_area: float = 1e-6,
    summary_json: str | None = None,
) -> dict[str, Any]:
    src = Path(input_path)
    dst = Path(out_path)
    if not src.exists():
        raise ValueError(f"Input vector file not found: {src}")
    if min_area < 0.0:
        raise ValueError(f"--min-area must be non-negative, got {min_area}")

    try:
        target_crs = pyproj.CRS.from_user_input(target_crs_str)
    except Exception as exc:
        raise ValueError(f"Invalid --target-crs {target_crs_str!r}: {exc}") from exc
    if target_crs.is_geographic:
        raise ValueError(
            f"--target-crs must be a projected metric CRS (not geographic {target_crs}); "
            f"refusing planar area computation in square degrees."
        )

    try:
        raw_layers = pyogrio.list_layers(str(src))
    except Exception as exc:
        raise ValueError(f"Failed to list layers in {src}: {exc}") from exc

    all_layers: list[tuple[str, str | None]] = [
        (str(row[0]), (None if row[1] is None or str(row[1]) in ("", "None") else str(row[1])))
        for row in raw_layers
    ]
    if not all_layers:
        raise ValueError(f"No layers found in {src}")

    layer_map = dict(all_layers)
    spatial_names = [name for name, gtype in all_layers if gtype is not None]
    non_spatial_names = [name for name, gtype in all_layers if gtype is None]

    if include_layers:
        missing = [n for n in include_layers if n not in layer_map]
        if missing:
            raise ValueError(f"Requested --layers not found in {src.name}: {missing} (available: {list(layer_map)})")
        non_sp_req = [n for n in include_layers if n in non_spatial_names]
        if non_sp_req:
            raise ValueError(f"Requested --layers are non-spatial tables: {non_sp_req}")
        selected = list(include_layers)
    else:
        selected = list(spatial_names)

    if exclude_layers:
        excl = set(exclude_layers)
        selected = [n for n in selected if n not in excl]

    if not selected:
        raise ValueError(f"No spatial layers selected in {src} (all layers: {all_layers})")

    cleaned_frames: list[gpd.GeoDataFrame] = []
    layer_reports: list[dict[str, Any]] = []
    explicit_include = bool(include_layers)

    for lname in selected:
        try:
            gdf = gpd.read_file(src, layer=lname)
        except Exception as exc:
            raise ValueError(f"Failed reading layer {lname!r} from {src}: {exc}") from exc

        # Detect geometry-less metadata/registry tables written by geopandas with geometry=[None]
        all_null_geom = (len(gdf) > 0) and bool(gdf.geometry.isna().all())
        if gdf.crs is None and all_null_geom:
            if explicit_include:
                raise ValueError(f"Requested --layers entry {lname!r} is a non-spatial table (all-null geometry, no CRS).")
            non_spatial_names.append(lname)
            continue

        if gdf.crs is None:
            raise ValueError(f"Spatial layer {lname!r} in {src.name} has no CRS; refusing silent assumption.")

        raw_crs_str = str(gdf.crs)
        n_in = len(gdf)
        # Count raw invalid geometries before reprojection/repair
        n_invalid_raw = 0
        for g in gdf.geometry:
            if g is not None and not g.is_empty and not g.is_valid:
                n_invalid_raw += 1

        gdf_proj = gdf.to_crs(target_crs)
        kept_rows = []
        n_dropped = 0
        raw_area_sum = 0.0
        for _, row in gdf_proj.iterrows():
            poly = _extract_polygonal(row.geometry, min_area=min_area)
            if poly is None:
                n_dropped += 1
                continue
            rec = row.drop(labels=["geometry"]).to_dict()
            rec["_source_layer"] = lname
            rec["geometry"] = poly
            raw_area_sum += float(poly.area)
            kept_rows.append(rec)

        if kept_rows:
            cleaned_frames.append(gpd.GeoDataFrame(kept_rows, geometry="geometry", crs=target_crs))

        layer_reports.append(
            {
                "layer": lname,
                "geometry_type": layer_map[lname],
                "source_crs": raw_crs_str,
                "input_features": n_in,
                "invalid_geoms_repaired": n_invalid_raw,
                "dropped_empty_or_non_polygon": n_dropped,
                "kept_features": len(kept_rows),
                "sum_feature_area": round(raw_area_sum, 3),
            }
        )

    if not cleaned_frames:
        raise ValueError(f"Zero valid polygonal geometries remained after cleaning {src}.")

    combined = gpd.GeoDataFrame(
        pd.concat(cleaned_frames, ignore_index=True),
        geometry="geometry",
        crs=target_crs,
    )

    # Dissolve overlapping polygons (globally or grouped by --dissolve-by)
    dissolved_rows: list[dict[str, Any]] = []
    if dissolve_by is not None:
        if dissolve_by not in combined.columns:
            raise ValueError(
                f"--dissolve-by column {dissolve_by!r} not found in cleaned features "
                f"(columns: {sorted(c for c in combined.columns if c != 'geometry')})"
            )
        for key, grp in combined.groupby(dissolve_by, dropna=False, sort=True):
            u = _extract_polygonal(unary_union(list(grp.geometry)), min_area=min_area)
            if u is not None:
                dissolved_rows.append(
                    {
                        dissolve_by: key,
                        "feature_count": int(len(grp)),
                        "area_m2": float(u.area),
                        "geometry": u,
                    }
                )
    else:
        u = _extract_polygonal(unary_union(list(combined.geometry)), min_area=min_area)
        if u is None:
            raise ValueError("Dissolved geometry became empty after union.")
        dissolved_rows.append(
            {
                "dissolve_id": "all",
                "feature_count": int(len(combined)),
                "area_m2": float(u.area),
                "geometry": u,
            }
        )

    dissolved_gdf = gpd.GeoDataFrame(dissolved_rows, geometry="geometry", crs=target_crs)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()

    # Layer 0 = dissolved footprint (safe default read!); Layer 1 = per-feature cleaned polygons
    dissolved_gdf.to_file(dst, layer="cleaned_dissolved", driver="GPKG")
    combined.to_file(dst, layer="cleaned_features", driver="GPKG")

    sum_path = Path(summary_json) if summary_json else Path(f"{dst}.summary.json")
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    total_raw_area = float(combined.geometry.area.sum())
    total_dissolved_area = float(dissolved_gdf.geometry.area.sum())

    summary = {
        "input": str(src),
        "output": str(dst),
        "summary_json": str(sum_path),
        "target_crs": target_crs.to_string(),
        "output_layers": ["cleaned_dissolved", "cleaned_features"],
        "all_input_layers": [{"name": n, "geometry_type": gt} for n, gt in all_layers],
        "non_spatial_layers_skipped": non_spatial_names,
        "selected_layers": layer_reports,
        "total_cleaned_features": int(len(combined)),
        "total_dissolved_groups": int(len(dissolved_gdf)),
        "dissolve_by": dissolve_by,
        "sum_feature_area_m2": round(total_raw_area, 3),
        "dissolved_area_m2": round(total_dissolved_area, 3),
        "overlap_removed_m2": round(max(0.0, total_raw_area - total_dissolved_area), 3),
    }
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"VECTOR_CLEAN input={src} -> {dst} (layers=cleaned_dissolved,cleaned_features) | "
        f"summary={sum_path} | target_crs={target_crs.to_string()} | "
        f"spatial_layers_read={len(layer_reports)} non_spatial_skipped={len(non_spatial_names)} | "
        f"features={len(combined)} raw_area={total_raw_area:.1f} dissolved_area={total_dissolved_area:.1f}"
    )
    return summary


def _run_selftest(data_dir: str = ".") -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        gpkg = tdir / "dirty.gpkg"
        out = tdir / "cleaned.gpkg"

        # Layer 1 (EPSG:32633): bow-tie self-intersecting polygon (two 50x50 triangles = 2500 m^2) + valid 100x100 square (10000 m^2)
        bowtie = Polygon([(0, 0), (100, 100), (100, 0), (0, 100), (0, 0)])
        assert not bowtie.is_valid
        sq1 = Polygon([(200, 0), (300, 0), (300, 100), (200, 100), (200, 0)])
        gdf1 = gpd.GeoDataFrame(
            {"parcel_id": ["B1", "S1"], "cat": ["park", "park"]},
            geometry=[bowtie, sq1],
            crs="EPSG:32633",
        )
        # Layer 2 (EPSG:4326): overlapping 100x100 square shifted 50m E over sq1 (5000 m^2 overlap!)
        sq2 = Polygon([(250, 0), (350, 0), (350, 100), (250, 100), (250, 0)])
        gdf2 = gpd.GeoDataFrame(
            {"parcel_id": ["S2"], "cat": ["park"]},
            geometry=[sq2],
            crs="EPSG:32633",
        ).to_crs("EPSG:4326")
        # Non-spatial registry table
        reg = gpd.GeoDataFrame({"note": ["test"]}, geometry=[None])

        gdf1.to_file(gpkg, layer="layer_a", driver="GPKG")
        reg.to_file(gpkg, layer="registry", driver="GPKG")
        gdf2.to_file(gpkg, layer="layer_b", driver="GPKG")

        st = clean_gpkg(str(gpkg), "EPSG:32633", str(out))
        # Expected dissolved area: bowtie (5000 m^2 = two 100*50/2 triangles) + union(sq1, sq2) (150x100 = 15000 m^2) = 20000 m^2
        assert abs(st["dissolved_area_m2"] - 20000.0) < 5.0, f"Unexpected dissolved area: {st}"
        assert st["non_spatial_layers_skipped"] == ["registry"]
        out_gdf = gpd.read_file(out)
        assert len(out_gdf) == 1 and out_gdf.geometry.iloc[0].is_valid
        print(f"SELFTEST OK: dissolved_area_m2={st['dissolved_area_m2']:.1f} layers={len(st['selected_layers'])} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Clean, reproject, repair, and dissolve multi-layer GeoPackage polygon archives."
    )
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_cln = sub.add_parser(
        "clean",
        help="Read all (or selected) spatial layers from --input .gpkg, reproject, repair, and dissolve to --out .gpkg",
    )
    p_cln.add_argument("--input", required=True, help="Input GeoPackage (.gpkg) path")
    p_cln.add_argument("--target-crs", required=True, help="Target projected metric CRS (e.g., EPSG:32633)")
    p_cln.add_argument("--out", required=True, help="Output cleaned GeoPackage (.gpkg) path")
    p_cln.add_argument("--dissolve-by", default=None, help="Optional attribute column to group dissolved output")
    p_cln.add_argument("--layers", default=None, help="Optional comma-separated subset of spatial layer names to include")
    p_cln.add_argument("--exclude-layers", default=None, help="Optional comma-separated spatial layer names to exclude")
    p_cln.add_argument("--min-area", type=float, default=1e-6, help="Minimum polygon area in target CRS units (default 1e-6)")
    p_cln.add_argument("--summary-json", default=None, help="Optional explicit path for JSON summary")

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
        if args.cmd == "clean":
            inc = [s.strip() for s in args.layers.split(",") if s.strip()] if args.layers else None
            exc = [s.strip() for s in args.exclude_layers.split(",") if s.strip()] if args.exclude_layers else None
            clean_gpkg(
                args.input,
                args.target_crs,
                args.out,
                dissolve_by=args.dissolve_by,
                include_layers=inc,
                exclude_layers=exc,
                min_area=args.min_area,
                summary_json=args.summary_json,
            )
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

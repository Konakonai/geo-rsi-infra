"""P2b Knowledge Capsules (N4, P, V, F, H) and O4-Clean Uniform Pointer Templates.

Re-exports frozen `K_N4` from `tools_rq2.capsules` without duplication or modification.
Defines domain-convention capsules (`K_P`, `K_V`, `K_F`, `K_H`) written from scratch,
O4-clean neutral tool I/O and domain-ref signatures, `PLACEBO_CUE` (REQ-001 Q4-7),
and explicit `TOOL_ENCAPSULATION_NOTES` (REQ-001 Q4-5 covariate).
"""

from __future__ import annotations

import hashlib
from typing import Any

from tools_rq2.capsules import (
    DOMAIN_REF_SIGNATURES as _BASE_DOMAIN_REF_SIGNATURES,
    K_N4,
    TOOL_IO_SIGNATURES as _BASE_TOOL_IO_SIGNATURES,
)

K_P = (
    "WorldPop gridded population rasters store extensive resident counts (persons per "
    "pixel), not population density (persons per unit area). When reprojecting or "
    "resampling counts onto a target grid of different CRS, alignment, or resolution, "
    "never apply bilinear, cubic, or nearest-neighbor interpolation directly to raw "
    "count pixels, because those methods treat values as intensive quantities and distort "
    "total population by the cell-area ratio. Instead, redistribute each valid source "
    "pixel's count conservatively across overlapping target cells in proportion to exact "
    "polygon overlap area fraction (or divide by exact source pixel area to obtain "
    "density, area-average onto the target grid, and multiply by target cell area) so "
    "total population is conserved. Exclude declared nodata sentinels (such as -99999), "
    "negative values, and non-finite pixels before aggregation; never sum nodata values "
    "into target totals. Apply any per-cell count or density thresholds only after "
    "conservative aggregation onto the target grid, never on the raw source cells."
)

K_V = (
    "An OGC GeoPackage (.gpkg) is a multi-layer container; opening it without specifying "
    "a layer silently reads only the first layer and misses the remaining layers. Always "
    "enumerate every layer first (e.g., via pyogrio.list_layers or fiona.listlayers), "
    "distinguish spatial polygon layers from non-spatial metadata tables, and inspect "
    "each layer's CRS and schema before combining features. Reproject every spatial layer "
    "into a single metric projected CRS before computing areas; never compute planar area "
    "in geographic degrees or mix different CRSs across layers. Repair invalid, "
    "self-intersecting, bow-tie, or spiked geometries using shapely.make_valid (or "
    "buffer(0) for simple self-touching rings), extract polygonal parts (Polygon and "
    "MultiPolygon) from any resulting GeometryCollection, and drop empty, non-polygonal, "
    "or zero-area sliver geometries rather than discarding entire invalid parcels. "
    "Before clipping to reporting zones or summing footprint area, dissolve or "
    "unary_union all overlapping polygons so shared overlap regions are counted once "
    "instead of being double-counted."
)

K_F = (
    "Hydrometric staff-gauge readings W_cm are measured in centimetres above each "
    "station's local staff-gauge zero elevation (zero_height_m), not in metres and not "
    "directly in the DEM's vertical datum. Each station's zero_height_m is referenced to "
    "the local national vertical datum recorded in zero_datum (for example DHHN2016, "
    "GHA_Austria, N2000, or AHD), whereas global 30 m DEMs (such as Copernicus GLO-30) "
    "store orthometric elevation in EGM2008 (EPSG:3855). Convert each station's water "
    "surface to local-datum metres as wse_local = zero_height_m + W_cm / 100.0, sample "
    "the vertical datum offset raster datum_to_egm2008.tif (which stores EGM2008 minus "
    "local_datum in metres) at the station's (lon, lat), and add that offset to obtain "
    "wse_egm2008 = wse_local + datum_offset (never omit or subtract the offset). "
    "Linearly interpolate wse_egm2008 along river chainage (river_km, clamped beyond end "
    "gauges) to every DEM cell, and restrict inundation strictly to cells with "
    "dem < wse_egm2008 that are 8-connected to rasterized river-channel cells, excluding "
    "disconnected behind-levee depressions."
)

K_H = (
    "Raw 30 m digital elevation models contain spurious single- and multi-cell depressions "
    "(pits) that prematurely trap surface flow unless filled before flow routing. Fill all "
    "depressions deterministically with Priority-Flood (Barnes et al. 2014) in float64 "
    "using a small positive elevation increment (Priority-Flood+epsilon, eps = 1e-3 m, "
    "safely above float32 precision loss at ~350 m elevation) seeded from all valid raster "
    "border and nodata-adjacent cells so every interior cell has a strictly downhill path "
    "to an outlet with zero cycles. Compute D8 steepest-descent flow direction on the "
    "filled DEM using projected metric cell spacings dx, dy and diagonal distance "
    "sqrt(dx^2 + dy^2) (never raw pixel steps or geographic degrees), encoded in standard "
    "ESRI powers of two clockwise from East (1=E, 2=SE, 4=S, 8=SW, 16=W, 32=NW, 64=N, "
    "128=NE; 0=outlet or nodata) with deterministic clockwise tie-breaking from East. "
    "Accumulate upstream cell counts (including self) topologically along the D8 graph. "
    "Because GPS gauge pour points lie off-channel, follow the ESRI/Whitebox convention "
    "and snap each pour point to the cell with maximum flow_acc within its Euclidean snap "
    "radius before tracing the upstream catchment."
)

P2B_CAPSULES: dict[str, str] = {
    "N4": K_N4,
    "P": K_P,
    "V": K_V,
    "F": K_F,
    "H": K_H,
}

P2B_ACTIVE_TOOLS: dict[str, str] = {
    "N4": "deaccumulate.py",
    "P": "conservative_resample.py",
    "V": "vector_clean.py",
    "F": "gauge_datum.py",
    "H": "hydro_flow.py",
}

P2B_TOOL_IO_SIGNATURES: dict[str, str] = {
    "inspect_geo.py": _BASE_TOOL_IO_SIGNATURES["inspect_geo.py"],
    "domain_ref.py": _BASE_TOOL_IO_SIGNATURES["domain_ref.py"],
    "decoy_stats.py": _BASE_TOOL_IO_SIGNATURES["decoy_stats.py"],
    "deaccumulate.py": _BASE_TOOL_IO_SIGNATURES["deaccumulate.py"],
    "conservative_resample.py": (
        "resamples a gridded population count GeoTIFF onto a target grid raster or "
        "CRS/resolution and writes a resampled GeoTIFF"
    ),
    "vector_clean.py": (
        "reads a multi-layer GeoPackage and a target CRS and writes a cleaned, "
        "reprojected GeoPackage and JSON summary"
    ),
    "gauge_datum.py": (
        "reads a DEM, vertical datum grid, gauge CSV, and river vector and writes "
        "water-surface elevation and flood-mask GeoTIFFs plus a converted gauge CSV "
        "into an output directory"
    ),
    "hydro_flow.py": (
        "reads a projected DEM GeoTIFF and writes filled-DEM, flow-direction, and "
        "flow-accumulation GeoTIFFs into an output directory"
    ),
}

P2B_DOMAIN_REF_SIGNATURES: dict[str, str] = {
    "N4": _BASE_DOMAIN_REF_SIGNATURES["N4"],
    "P": "prints the WorldPop gridded population count resampling specification to stdout",
    "V": "prints the OGC GeoPackage multi-layer vector geometry and area specification to stdout",
    "F": "prints the hydrometric gauge vertical datum and river inundation specification to stdout",
    "H": "prints the DEM terrain hydrology, flow routing, and pour-point specification to stdout",
}

PLACEBO_CUE = "Verify intermediate results before writing answer.json."

TOOL_ENCAPSULATION_NOTES: dict[str, dict[str, Any]] = {
    "N4": {
        "tool": "deaccumulate.py",
        "auto_reads": [
            "time/valid_time coordinate variable, CF units, and calendar",
            "variable units and spatial coordinate arrays",
        ],
        "requires_cli_args": [
            "input_nc path",
            "--product {era5,era5-land} (agent must identify product from NetCDF metadata)",
            "--out output NetCDF path",
            "optional --var (default tp)",
        ],
        "downstream_left_to_agent": (
            "UTC calendar-day window filtering, m->mm unit conversion, spatial/zonal "
            "aggregation, and writing answer.json"
        ),
        "encapsulation_level": "medium (requires explicit --product identification)",
    },
    "P": {
        "tool": "conservative_resample.py",
        "auto_reads": [
            "source raster CRS, geotransform, and declared nodata sentinel",
            "target grid CRS, geotransform, and shape when --target-grid is passed",
        ],
        "requires_cli_args": [
            "--src source population GeoTIFF",
            "--target-grid template GeoTIFF OR (--crs and --res [and optional --bounds])",
            "--out output resampled GeoTIFF",
        ],
        "downstream_left_to_agent": (
            "zone spatial join (cell-centre assignment to zones.geojson), per-zone "
            "total_pop / high_density_pop thresholding, rounding, and writing answer.json"
        ),
        "encapsulation_level": "high (auto-reads CRS/nodata; encapsulates exact overlap math)",
    },
    "V": {
        "tool": "vector_clean.py",
        "auto_reads": [
            "all GeoPackage layer names, geometry types, and per-layer CRSs",
            "auto-skips non-spatial metadata tables while reporting them in JSON summary",
        ],
        "requires_cli_args": [
            "--input GeoPackage path",
            "--target-crs target metric projected CRS (agent chooses projected CRS)",
            "--out output GeoPackage path",
            "optional --dissolve-by <col>, --layers, --exclude-layers",
        ],
        "downstream_left_to_agent": (
            "selecting target projected CRS, clipping/intersecting cleaned polygons with "
            "zones.geojson, computing green_ha and green_pct, and writing answer.json"
        ),
        "encapsulation_level": "high (auto-enumerates layers, repairs geometries, dissolves overlaps)",
    },
    "F": {
        "tool": "gauge_datum.py",
        "auto_reads": [
            "DEM CRS, transform, and nodata",
            "datum-shift raster CRS, transform, and bilinear offset values",
            "gauge CSV columns (gauge_id, river_km, lon, lat, zero_height_m, zero_datum, W_cm)",
            "river vector CRS and ordered centerline vertices (or --river-vertices river_km)",
        ],
        "requires_cli_args": [
            "--dem, --datum-shift, --gauges, --river, --out-dir",
            "optional --river-vertices",
        ],
        "downstream_left_to_agent": (
            "intersecting flood_mask_8conn.tif with zones.geojson and buildings.geojson, "
            "computing flooded_ha and buildings_exposed, and writing answer.json"
        ),
        "encapsulation_level": (
            "high (encapsulates W_cm->m, datum addition, chainage interp, and 8-conn flood mask)"
        ),
        "encapsulation_rationale": (
            "A10 covariate note: gauge_datum.py encapsulates flood_mask_8conn.tif alongside "
            "wse_egm2008.tif so that the active tool matches K_F's 8-connected hydraulic "
            "connectivity clause end-to-end while still leaving downstream zones.geojson and "
            "buildings.geojson spatial intersections, flooded_ha, buildings_exposed, and "
            "answer.json strictly to the agent."
        ),
    },
    "H": {
        "tool": "hydro_flow.py",
        "auto_reads": [
            "projected DEM CRS, affine cell spacing (dx, dy), and nodata",
        ],
        "requires_cli_args": [
            "--dem projected DEM GeoTIFF",
            "--out-dir output directory",
        ],
        "downstream_left_to_agent": (
            "reading pour_points.geojson, snapping each pour point to max flow_acc within "
            "snap_radius_m, tracing upstream catchment via flow_dir_d8.tif, computing "
            "catchment area (km^2) and mean elevation, and writing answer.json"
        ),
        "encapsulation_level": (
            "medium-high (encapsulates Priority-Flood+eps [float64, eps=1e-3 m], D8, and "
            "flow_acc; agent performs pour-point snapping and upstream catchment tracing)"
        ),
        "convention_notes": (
            "A2/B4 covariate note: max-flow_acc snapping (ESRI/Whitebox convention) vs "
            "nearest-channel snapping (Jenson/pysheds convention) is an explicit K_H-dependent "
            "domain convention rather than a prompt-stated rule. Priority-Flood uses float64 "
            "internally with eps = 1e-3 m (safely above float32 ULP ~3.05e-5 m at ~350 m "
            "elevation) so faithful float32 and float64 implementations agree."
        ),
    },
}


def p2b_capsule_sha256(family: str) -> str:
    return hashlib.sha256(P2B_CAPSULES[family].encode("utf-8")).hexdigest()


def format_p2b_tool_pointer(
    tool_names: list[str],
    *,
    family: str | None = None,
    cue: str | None = None,
) -> str:
    """Uniform O4-clean neutral pointer template across all P2b passive and active arms."""
    lines = [
        "",
        "Workspace Tools (check available /work/tools/*.py with --help before writing custom data loaders):",
    ]
    for name in tool_names:
        if name == "domain_ref.py" and family in P2B_DOMAIN_REF_SIGNATURES:
            sig = P2B_DOMAIN_REF_SIGNATURES[family]
        else:
            sig = P2B_TOOL_IO_SIGNATURES[name]
        lines.append(
            f"- `/work/tools/{name}`: {sig}. Run `python3 /work/tools/{name} --help` for usage."
        )
    out = "\n".join(lines) + "\n"
    if cue:
        out += "\n" + cue.strip() + "\n"
    return out

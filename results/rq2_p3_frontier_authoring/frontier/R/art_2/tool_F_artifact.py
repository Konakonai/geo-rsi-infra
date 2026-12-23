#!/usr/bin/env python3
"""Surface-reflectance radiometric preprocessing CLI for Sentinel-2 L2A and Landsat C2 L2.

Normalizes optical satellite scenes to physical bottom-of-atmosphere surface reflectance,
applies quality masks, filters by optional UTC sensing-date bounds, deduplicates Sentinel-2
deliveries by DATATAKE_IDENTIFIER, and optionally aligns outputs onto a target grid.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

S2_BAND_ID_MAP: dict[int, str] = {
    0: "B01",
    1: "B02",
    2: "B03",
    3: "B04",
    4: "B05",
    5: "B06",
    6: "B07",
    7: "B08",
    8: "B8A",
    9: "B09",
    10: "B10",
    11: "B11",
    12: "B12",
}

S2_CLEAR_SCL_CLASSES = (4, 5, 6)
# Landsat C2 L2 QA_PIXEL exclude bits: fill (0), dilated cloud (1), cloud (3), cloud shadow (4)
LANDSAT_QA_EXCLUDE_MASK = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)

S2_BAND_RE = re.compile(r"^(?:.*_)?(B(?:0[1-9]|1[0-2]|8A))(?:_.*)?$", re.IGNORECASE)
LANDSAT_BAND_RE = re.compile(r"^(?:.*_)?SR_B([1-7])$", re.IGNORECASE)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find_first_text(root: ET.Element, tag_name: str) -> str | None:
    for elem in root.iter():
        if _local_tag(elem.tag) == tag_name and elem.text is not None:
            text = elem.text.strip()
            if text:
                return text
    return None


def _find_first_element(root: ET.Element, tag_name: str) -> ET.Element | None:
    for elem in root.iter():
        if _local_tag(elem.tag) == tag_name:
            return elem
    return None


def _parse_iso_date(value: str) -> dt.date:
    match = re.match(r"^(\d{4}-\d{2}-\d{2})", value.strip())
    if not match:
        raise ValueError(f"Unparseable UTC date string: {value!r}")
    return dt.date.fromisoformat(match.group(1))


def _parse_baseline_tuple(baseline: str | None) -> tuple[int, ...]:
    if not baseline:
        return (0, 0)
    parts = re.findall(r"\d+", baseline)
    return tuple(int(p) for p in parts) if parts else (0, 0)


def _sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "acquisition"


def _is_tif(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in {".tif", ".tiff"}


def _detect_scene_type(scene_dir: Path) -> tuple[str, Path] | None:
    s2_meta = scene_dir / "MTD_MSIL2A.xml"
    if s2_meta.is_file():
        return ("sentinel2_l2a", s2_meta)
    mtl_candidates = sorted(p for p in scene_dir.glob("*MTL.xml") if p.is_file())
    if mtl_candidates:
        return ("landsat_c2_l2", mtl_candidates[0])
    return None


def discover_scene_dirs(input_paths: list[Path]) -> list[tuple[Path, str, Path]]:
    discovered: list[tuple[Path, str, Path]] = []
    for path in input_paths:
        if not path.is_dir():
            raise ValueError(f"Input path is not a directory: {path}")
        detected = _detect_scene_type(path)
        if detected is not None:
            discovered.append((path, detected[0], detected[1]))
            continue
        sub_found = False
        for child in sorted(path.iterdir()):
            if child.is_dir():
                sub_detected = _detect_scene_type(child)
                if sub_detected is not None:
                    discovered.append((child, sub_detected[0], sub_detected[1]))
                    sub_found = True
        if not sub_found:
            raise ValueError(
                f"No supported metadata (MTD_MSIL2A.xml or *MTL.xml) found in {path}"
            )
    if not discovered:
        raise ValueError("No valid scene directories discovered.")
    return discovered


def parse_sentinel2_scene(scene_dir: Path, meta_path: Path) -> dict[str, Any]:
    try:
        root = ET.parse(meta_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML in {meta_path}: {exc}") from exc

    quant_text = _find_first_text(root, "BOA_QUANTIFICATION_VALUE")
    if quant_text is None:
        raise ValueError(f"Missing BOA_QUANTIFICATION_VALUE in {meta_path}")
    quant_value = float(quant_text)
    if quant_value <= 0:
        raise ValueError(f"Invalid BOA_QUANTIFICATION_VALUE={quant_value} in {meta_path}")

    offsets: dict[str, float] = {}
    for elem in root.iter():
        if _local_tag(elem.tag) == "BOA_ADD_OFFSET" and elem.text is not None:
            band_attr = elem.attrib.get("band_id", "").strip()
            offset_val = float(elem.text.strip())
            if band_attr.upper().startswith("B"):
                offsets[band_attr.upper()] = offset_val
            elif band_attr.isdigit():
                band_idx = int(band_attr)
                if band_idx in S2_BAND_ID_MAP:
                    offsets[S2_BAND_ID_MAP[band_idx]] = offset_val

    datatake_id = (
        _find_first_text(root, "DATATAKE_IDENTIFIER")
        or _find_first_text(root, "PRODUCT_URI")
        or scene_dir.name
    )
    sensing_time = (
        _find_first_text(root, "DATATAKE_SENSING_START")
        or _find_first_text(root, "PRODUCT_START_TIME")
    )
    sensing_date = _parse_iso_date(sensing_time) if sensing_time else None
    baseline = _find_first_text(root, "PROCESSING_BASELINE")

    bands: dict[str, Path] = {}
    scl_path: Path | None = None
    for fpath in sorted(scene_dir.iterdir()):
        if not _is_tif(fpath):
            continue
        stem = fpath.stem
        if stem.upper() == "SCL" or stem.upper().endswith("_SCL"):
            scl_path = fpath
            continue
        m = S2_BAND_RE.match(stem)
        if m:
            bands[m.group(1).upper()] = fpath

    if not bands:
        raise ValueError(f"No Sentinel-2 optical band GeoTIFFs found in {scene_dir}")
    if scl_path is None:
        raise ValueError(f"Missing SCL quality layer GeoTIFF in {scene_dir}")

    return {
        "sensor": "sentinel2_l2a",
        "scene_dir": scene_dir,
        "meta_path": meta_path,
        "acquisition_id": datatake_id,
        "sensing_time": sensing_time,
        "sensing_date": sensing_date,
        "processing_baseline": baseline or "00.00",
        "baseline_tuple": _parse_baseline_tuple(baseline),
        "quant_value": quant_value,
        "offsets": offsets,
        "bands": bands,
        "quality_path": scl_path,
    }


def parse_landsat_scene(scene_dir: Path, meta_path: Path) -> dict[str, Any]:
    try:
        root = ET.parse(meta_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML in {meta_path}: {exc}") from exc

    l2_section = _find_first_element(root, "LEVEL2_SURFACE_REFLECTANCE_PARAMETERS")
    search_root = l2_section if l2_section is not None else root

    mults: dict[str, float] = {}
    adds: dict[str, float] = {}
    for elem in search_root.iter():
        tag = _local_tag(elem.tag)
        if elem.text is None:
            continue
        m_mult = re.match(r"^REFLECTANCE_MULT_BAND_(\d+)$", tag)
        if m_mult:
            mults[f"B{m_mult.group(1)}"] = float(elem.text.strip())
        m_add = re.match(r"^REFLECTANCE_ADD_BAND_(\d+)$", tag)
        if m_add:
            adds[f"B{m_add.group(1)}"] = float(elem.text.strip())

    acq_id = (
        _find_first_text(root, "LANDSAT_PRODUCT_ID")
        or _find_first_text(root, "LANDSAT_SCENE_ID")
        or scene_dir.name
    )
    date_acquired = _find_first_text(root, "DATE_ACQUIRED")
    center_time = _find_first_text(root, "SCENE_CENTER_TIME")
    sensing_time = (
        f"{date_acquired}T{center_time}" if date_acquired and center_time else date_acquired
    )
    sensing_date = _parse_iso_date(date_acquired) if date_acquired else None

    bands: dict[str, Path] = {}
    qa_path: Path | None = None
    for fpath in sorted(scene_dir.iterdir()):
        if not _is_tif(fpath):
            continue
        stem = fpath.stem
        if "QA_PIXEL" in stem.upper():
            qa_path = fpath
            continue
        m = LANDSAT_BAND_RE.match(stem)
        if m:
            bands[f"B{m.group(1)}"] = fpath

    if not bands:
        raise ValueError(f"No Landsat SR optical band GeoTIFFs found in {scene_dir}")
    if qa_path is None:
        raise ValueError(f"Missing QA_PIXEL quality layer GeoTIFF in {scene_dir}")

    for band_name in bands:
        if band_name not in mults or band_name not in adds:
            raise ValueError(
                f"Missing REFLECTANCE_MULT/ADD_BAND scaling parameters for {band_name} in {meta_path}"
            )

    return {
        "sensor": "landsat_c2_l2",
        "scene_dir": scene_dir,
        "meta_path": meta_path,
        "acquisition_id": acq_id,
        "sensing_time": sensing_time,
        "sensing_date": sensing_date,
        "processing_baseline": None,
        "baseline_tuple": (0, 0),
        "mults": mults,
        "adds": adds,
        "bands": bands,
        "quality_path": qa_path,
    }


def _align_array(
    src_arr: np.ndarray,
    src_transform: Any,
    src_crs: Any,
    dst_shape: tuple[int, int],
    dst_transform: Any,
    dst_crs: Any,
    resampling: Resampling,
    src_nodata: Any,
    dst_nodata: Any,
) -> np.ndarray:
    if (
        src_arr.shape == dst_shape
        and src_transform == dst_transform
        and src_crs == dst_crs
    ):
        return src_arr.copy()
    dst_arr = np.full(dst_shape, dst_nodata, dtype=src_arr.dtype)
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        src_nodata=src_nodata,
        dst_nodata=dst_nodata,
    )
    return dst_arr


def _resolve_output_grid(
    target_grid_path: Path | None, reference_band_paths: list[Path]
) -> dict[str, Any]:
    if target_grid_path is not None:
        with rasterio.open(target_grid_path) as ds:
            return {
                "crs": ds.crs,
                "transform": ds.transform,
                "width": ds.width,
                "height": ds.height,
            }
    best_grid: dict[str, Any] | None = None
    best_res: float | None = None
    for bpath in reference_band_paths:
        with rasterio.open(bpath) as ds:
            res = min(abs(ds.transform.a), abs(ds.transform.e))
            if best_res is None or res < best_res:
                best_res = res
                best_grid = {
                    "crs": ds.crs,
                    "transform": ds.transform,
                    "width": ds.width,
                    "height": ds.height,
                }
    if best_grid is None:
        raise ValueError("Unable to resolve output raster grid.")
    return best_grid


def _write_geotiff(
    out_path: Path,
    array: np.ndarray,
    grid: dict[str, Any],
    nodata: float | int | None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": 1,
        "dtype": str(array.dtype),
        "crs": grid["crs"],
        "transform": grid["transform"],
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(array, 1)


def _process_sentinel2_group(
    scenes: list[dict[str, Any]],
    target_grid_path: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    ordered = sorted(
        scenes,
        key=lambda s: (s["baseline_tuple"], str(s["scene_dir"])),
        reverse=True,
    )
    ref_paths = list(ordered[0]["bands"].values())
    grid = _resolve_output_grid(target_grid_path, ref_paths)
    dst_shape = (grid["height"], grid["width"])

    all_band_names = sorted({b for s in ordered for b in s["bands"]})
    comp_sr: dict[str, np.ndarray] = {
        b: np.full(dst_shape, np.nan, dtype=np.float32) for b in all_band_names
    }
    comp_clear = np.zeros(dst_shape, dtype=np.uint8)
    covered = np.zeros(dst_shape, dtype=bool)

    for scene in ordered:
        with rasterio.open(scene["quality_path"]) as scl_ds:
            scl_raw = scl_ds.read(1)
            scl_aligned = _align_array(
                scl_raw,
                scl_ds.transform,
                scl_ds.crs,
                dst_shape,
                grid["transform"],
                grid["crs"],
                Resampling.nearest,
                src_nodata=0,
                dst_nodata=0,
            )

        tile_footprint = scl_aligned != 0
        tile_clear = np.isin(scl_aligned, S2_CLEAR_SCL_CLASSES)
        take_mask = (~covered) & tile_footprint

        if not np.any(take_mask):
            continue

        comp_clear[take_mask] = tile_clear[take_mask].astype(np.uint8)

        quant_val = scene["quant_value"]
        for band_name, band_path in scene["bands"].items():
            offset = scene["offsets"].get(band_name, 0.0)
            with rasterio.open(band_path) as b_ds:
                dn = b_ds.read(1)
                valid_dn = dn != 0
                sr = np.where(
                    valid_dn,
                    (dn.astype(np.float32) + np.float32(offset)) / np.float32(quant_val),
                    np.nan,
                ).astype(np.float32)
                sr_aligned = _align_array(
                    sr,
                    b_ds.transform,
                    b_ds.crs,
                    dst_shape,
                    grid["transform"],
                    grid["crs"],
                    Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
            sr_masked = np.where(tile_clear, sr_aligned, np.nan).astype(np.float32)
            comp_sr[band_name][take_mask] = sr_masked[take_mask]

        covered |= tile_footprint

    acq_id = ordered[0]["acquisition_id"]
    acq_dir = out_dir / _sanitize_name(acq_id)
    band_outputs: dict[str, str] = {}
    for band_name, arr in comp_sr.items():
        b_out = acq_dir / f"{band_name}_sr.tif"
        _write_geotiff(b_out, arr, grid, nodata=np.nan)
        band_outputs[band_name] = str(b_out)

    mask_out = acq_dir / "clear_mask.tif"
    _write_geotiff(mask_out, comp_clear, grid, nodata=0)

    return {
        "acquisition_id": acq_id,
        "sensor": "sentinel2_l2a",
        "sensing_time": ordered[0]["sensing_time"],
        "sensing_date": (
            ordered[0]["sensing_date"].isoformat() if ordered[0]["sensing_date"] else None
        ),
        "processing_baseline": ordered[0]["processing_baseline"],
        "source_dirs": [str(s["scene_dir"]) for s in ordered],
        "bands": band_outputs,
        "clear_mask": str(mask_out),
    }


def _process_landsat_scene(
    scene: dict[str, Any],
    target_grid_path: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    grid = _resolve_output_grid(target_grid_path, list(scene["bands"].values()))
    dst_shape = (grid["height"], grid["width"])

    with rasterio.open(scene["quality_path"]) as qa_ds:
        qa_raw = qa_ds.read(1)
        qa_aligned = _align_array(
            qa_raw,
            qa_ds.transform,
            qa_ds.crs,
            dst_shape,
            grid["transform"],
            grid["crs"],
            Resampling.nearest,
            src_nodata=1,
            dst_nodata=1,
        )

    clear_bool = (qa_aligned.astype(np.uint32) & LANDSAT_QA_EXCLUDE_MASK) == 0
    clear_u8 = clear_bool.astype(np.uint8)

    acq_id = scene["acquisition_id"]
    acq_dir = out_dir / _sanitize_name(acq_id)
    band_outputs: dict[str, str] = {}

    for band_name, band_path in sorted(scene["bands"].items()):
        mult = scene["mults"][band_name]
        add = scene["adds"][band_name]
        with rasterio.open(band_path) as b_ds:
            dn = b_ds.read(1)
            valid_dn = dn != 0
            sr = np.where(
                valid_dn,
                dn.astype(np.float32) * np.float32(mult) + np.float32(add),
                np.nan,
            ).astype(np.float32)
            sr_aligned = _align_array(
                sr,
                b_ds.transform,
                b_ds.crs,
                dst_shape,
                grid["transform"],
                grid["crs"],
                Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
        sr_masked = np.where(clear_bool, sr_aligned, np.nan).astype(np.float32)
        b_out = acq_dir / f"{band_name}_sr.tif"
        _write_geotiff(b_out, sr_masked, grid, nodata=np.nan)
        band_outputs[band_name] = str(b_out)

    mask_out = acq_dir / "clear_mask.tif"
    _write_geotiff(mask_out, clear_u8, grid, nodata=0)

    return {
        "acquisition_id": acq_id,
        "sensor": "landsat_c2_l2",
        "sensing_time": scene["sensing_time"],
        "sensing_date": (
            scene["sensing_date"].isoformat() if scene["sensing_date"] else None
        ),
        "processing_baseline": None,
        "source_dirs": [str(scene["scene_dir"])],
        "bands": band_outputs,
        "clear_mask": str(mask_out),
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess Sentinel-2 L2A and Landsat Collection 2 L2 scenes into "
            "quality-masked surface-reflectance GeoTIFFs."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more scene directories (or parent directories of scene folders).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        type=Path,
        help="Output directory for preprocessed GeoTIFFs and manifest.json.",
    )
    parser.add_argument(
        "--target-grid",
        type=Path,
        default=None,
        help="Optional reference GeoTIFF defining the output CRS, transform, and extent.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional inclusive UTC start date filter (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional inclusive UTC end date filter (YYYY-MM-DD).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    start_date = _parse_iso_date(args.start_date) if args.start_date else None
    end_date = _parse_iso_date(args.end_date) if args.end_date else None
    if start_date and end_date and start_date > end_date:
        raise ValueError(f"start-date ({start_date}) exceeds end-date ({end_date})")

    if args.target_grid is not None and not args.target_grid.is_file():
        raise ValueError(f"Target grid file not found: {args.target_grid}")

    scene_entries = discover_scene_dirs(args.inputs)

    parsed_scenes: list[dict[str, Any]] = []
    for scene_dir, sensor, meta_path in scene_entries:
        if sensor == "sentinel2_l2a":
            parsed = parse_sentinel2_scene(scene_dir, meta_path)
        elif sensor == "landsat_c2_l2":
            parsed = parse_landsat_scene(scene_dir, meta_path)
        else:
            raise ValueError(f"Unsupported sensor type: {sensor}")

        if start_date or end_date:
            sdate = parsed["sensing_date"]
            if sdate is None:
                raise ValueError(f"Missing sensing date in {meta_path} for date filtering")
            if start_date and sdate < start_date:
                continue
            if end_date and sdate > end_date:
                continue

        parsed_scenes.append(parsed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    s2_groups: dict[str, list[dict[str, Any]]] = {}
    landsat_scenes: list[dict[str, Any]] = []
    for scene in parsed_scenes:
        if scene["sensor"] == "sentinel2_l2a":
            s2_groups.setdefault(scene["acquisition_id"], []).append(scene)
        else:
            landsat_scenes.append(scene)

    manifest_entries: list[dict[str, Any]] = []
    for acq_id in sorted(s2_groups):
        manifest_entries.append(
            _process_sentinel2_group(s2_groups[acq_id], args.target_grid, args.output_dir)
        )
    for scene in sorted(landsat_scenes, key=lambda s: (s["sensing_date"] or dt.date.min, s["acquisition_id"])):
        manifest_entries.append(
            _process_landsat_scene(scene, args.target_grid, args.output_dir)
        )

    manifest_entries.sort(
        key=lambda e: (e["sensing_date"] or "", e["acquisition_id"])
    )
    manifest_path = args.output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump({"acquisitions": manifest_entries}, fh, indent=2)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

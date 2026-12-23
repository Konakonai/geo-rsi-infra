#!/usr/bin/env python3
"""Optical surface-reflectance radiometric preprocessing CLI.

Standardizes Sentinel-2 Level-2A and Landsat Collection 2 Level-2 scene
directories into calibrated Float32 GeoTIFFs (nodata=NaN), UInt8 clear masks
(1=clear, 0=masked), and an acquisition manifest.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

S2_BAND_ID_TO_NAME: dict[str, str] = {
    "0": "B01",
    "1": "B02",
    "2": "B03",
    "3": "B04",
    "4": "B05",
    "5": "B06",
    "6": "B07",
    "7": "B08",
    "8": "B8A",
    "9": "B09",
    "10": "B10",
    "11": "B11",
    "12": "B12",
}

S2_CLEAR_SCL_CLASSES = (4, 5, 6)
LANDSAT_QA_EXCLUDE_MASK = 0x1B  # Bits 0 (Fill), 1 (Dilated Cloud), 3 (Cloud), 4 (Cloud Shadow)

S2_BAND_RE = re.compile(r"^(B(?:0[1-9]|1[0-2]|8A))\.tiff?$", re.IGNORECASE)
LANDSAT_SR_RE = re.compile(r".*SR_B(\d+)\.tiff?$", re.IGNORECASE)


class RadiometryError(RuntimeError):
    """Raised when input scene metadata, bands, or quality layers are missing or unsupported."""


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _parse_utc_timestamp(value: str, is_end: bool = False) -> datetime:
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        dt = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if is_end:
            return dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _baseline_sort_key(baseline: str) -> tuple[int, ...]:
    nums = [int(tok) for tok in re.findall(r"\d+", baseline)]
    return tuple(nums) if nums else (0,)


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or "acquisition"


def _discover_scene_dirs(inputs: list[Path]) -> list[Path]:
    scene_dirs: list[Path] = []
    for raw_path in inputs:
        if not raw_path.exists() or not raw_path.is_dir():
            raise RadiometryError(f"Input path is not an existing directory: {raw_path}")
        if _has_supported_metadata(raw_path):
            scene_dirs.append(raw_path)
            continue
        child_dirs = sorted(p for p in raw_path.iterdir() if p.is_dir())
        if not child_dirs:
            raise RadiometryError(f"No supported metadata found in directory: {raw_path}")
        for child in child_dirs:
            if not _has_supported_metadata(child):
                raise RadiometryError(f"Unsupported or missing metadata in scene directory: {child}")
            scene_dirs.append(child)
    if not scene_dirs:
        raise RadiometryError("No input scene directories discovered.")
    return scene_dirs


def _find_s2_xml(scene_dir: Path) -> Path | None:
    candidate = scene_dir / "MTD_MSIL2A.xml"
    if candidate.is_file():
        return candidate
    for p in sorted(scene_dir.iterdir()):
        if p.is_file() and p.name.lower() == "mtd_msil2a.xml":
            return p
    return None


def _find_landsat_xml(scene_dir: Path) -> Path | None:
    for p in sorted(scene_dir.iterdir()):
        if p.is_file() and p.name.lower().endswith("mtl.xml"):
            return p
    return None


def _has_supported_metadata(scene_dir: Path) -> bool:
    return _find_s2_xml(scene_dir) is not None or _find_landsat_xml(scene_dir) is not None


def _read_target_grid(target_grid_path: Path) -> dict[str, Any]:
    if not target_grid_path.is_file():
        raise RadiometryError(f"Target grid file not found: {target_grid_path}")
    with rasterio.open(target_grid_path) as ds:
        if ds.crs is None:
            raise RadiometryError(f"Target grid lacks CRS: {target_grid_path}")
        return {
            "crs": ds.crs,
            "transform": ds.transform,
            "width": ds.width,
            "height": ds.height,
        }


def _grid_from_raster(raster_path: Path) -> dict[str, Any]:
    with rasterio.open(raster_path) as ds:
        if ds.crs is None:
            raise RadiometryError(f"Raster lacks CRS: {raster_path}")
        return {
            "crs": ds.crs,
            "transform": ds.transform,
            "width": ds.width,
            "height": ds.height,
        }


def _reproject_array(
    src_array: np.ndarray,
    src_crs: Any,
    src_transform: Any,
    grid: dict[str, Any],
    resampling: Resampling,
    src_nodata: float | int | None,
    dst_nodata: float | int | None,
    dst_dtype: np.dtype,
) -> np.ndarray:
    dst = np.full((grid["height"], grid["width"]), dst_nodata if dst_nodata is not None else 0, dtype=dst_dtype)
    reproject(
        source=src_array,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=grid["transform"],
        dst_crs=grid["crs"],
        dst_nodata=dst_nodata,
        resampling=resampling,
    )
    return dst


def _write_geotiff(
    out_path: Path,
    array: np.ndarray,
    grid: dict[str, Any],
    dtype: str,
    nodata: float | int | None,
) -> None:
    profile = {
        "driver": "GTiff",
        "height": grid["height"],
        "width": grid["width"],
        "count": 1,
        "dtype": dtype,
        "crs": grid["crs"],
        "transform": grid["transform"],
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(array.astype(dtype, copy=False), 1)


def _parse_s2_scene(scene_dir: Path, xml_path: Path) -> dict[str, Any]:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise RadiometryError(f"Failed to parse Sentinel-2 XML {xml_path}: {exc}") from exc

    quant_value: float | None = None
    offsets: dict[str, float] = {}
    default_offset = 0.0
    datatake_id: str | None = None
    sensing_start: str | None = None
    processing_baseline: str = "00.00"

    for elem in root.iter():
        tag = _local_tag(elem.tag)
        text = (elem.text or "").strip()
        if tag == "BOA_QUANTIFICATION_VALUE" and text:
            quant_value = float(text)
        elif tag == "BOA_ADD_OFFSET" and text:
            val = float(text)
            band_attr = elem.attrib.get("band_id")
            if band_attr is not None:
                band_name = S2_BAND_ID_TO_NAME.get(band_attr.strip(), band_attr.strip().upper())
                offsets[band_name] = val
            else:
                default_offset = val
        elif tag == "DATATAKE_IDENTIFIER" and text:
            datatake_id = text
        elif tag == "Datatake" and not datatake_id:
            attr_id = elem.attrib.get("datatakeIdentifier")
            if attr_id:
                datatake_id = attr_id.strip()
        elif tag == "DATATAKE_SENSING_START" and text:
            sensing_start = text
        elif tag == "PROCESSING_BASELINE" and text:
            processing_baseline = text

    if quant_value is None or quant_value <= 0:
        raise RadiometryError(f"Missing or invalid BOA_QUANTIFICATION_VALUE in {xml_path}")
    if not datatake_id:
        raise RadiometryError(f"Missing DATATAKE_IDENTIFIER in {xml_path}")
    if not sensing_start:
        raise RadiometryError(f"Missing DATATAKE_SENSING_START in {xml_path}")

    scl_path: Path | None = None
    bands: dict[str, Path] = {}
    for p in sorted(scene_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.lower() in ("scl.tif", "scl.tiff"):
            scl_path = p
            continue
        m = S2_BAND_RE.match(p.name)
        if m:
            bands[m.group(1).upper()] = p

    if scl_path is None:
        raise RadiometryError(f"Missing SCL.tif in Sentinel-2 scene: {scene_dir}")
    if not bands:
        raise RadiometryError(f"No spectral band GeoTIFFs found in Sentinel-2 scene: {scene_dir}")

    return {
        "sensor": "sentinel2_l2a",
        "scene_dir": scene_dir,
        "xml_path": xml_path,
        "quant_value": quant_value,
        "offsets": offsets,
        "default_offset": default_offset,
        "datatake_id": datatake_id,
        "sensing_start": sensing_start,
        "sensing_dt": _parse_utc_timestamp(sensing_start),
        "processing_baseline": processing_baseline,
        "scl_path": scl_path,
        "bands": bands,
    }


def _process_s2_group(
    scenes: list[dict[str, Any]],
    out_dir: Path,
    target_grid: dict[str, Any] | None,
) -> dict[str, Any]:
    ordered = sorted(
        scenes,
        key=lambda s: (_baseline_sort_key(s["processing_baseline"]), s["scene_dir"].name),
    )

    if target_grid is not None:
        grid = target_grid
    else:
        first_band_path = next(iter(ordered[-1]["bands"].values()))
        grid = _grid_from_raster(first_band_path)

    all_band_names = sorted({b for s in ordered for b in s["bands"]})
    band_accum: dict[str, np.ndarray] = {
        b: np.full((grid["height"], grid["width"]), np.nan, dtype=np.float32)
        for b in all_band_names
    }
    clear_accum = np.zeros((grid["height"], grid["width"]), dtype=bool)

    for scene in ordered:
        with rasterio.open(scene["scl_path"]) as scl_ds:
            scl_raw = scl_ds.read(1)
            scl_grid = _reproject_array(
                src_array=scl_raw,
                src_crs=scl_ds.crs,
                src_transform=scl_ds.transform,
                grid=grid,
                resampling=Resampling.nearest,
                src_nodata=None,
                dst_nodata=0,
                dst_dtype=np.dtype(np.uint8),
            )

        covered = scl_grid != 0
        scene_clear = np.isin(scl_grid, S2_CLEAR_SCL_CLASSES)
        clear_accum[covered] = scene_clear[covered]

        for band_name, band_path in scene["bands"].items():
            offset = scene["offsets"].get(band_name, scene["default_offset"])
            quant = scene["quant_value"]
            with rasterio.open(band_path) as band_ds:
                dn = band_ds.read(1).astype(np.float32)
                invalid_dn = dn <= 0
                if band_ds.nodata is not None and not np.isnan(band_ds.nodata):
                    invalid_dn |= dn == float(band_ds.nodata)
                sr = (dn + float(offset)) / float(quant)
                sr[invalid_dn] = np.nan

                sr_grid = _reproject_array(
                    src_array=sr,
                    src_crs=band_ds.crs,
                    src_transform=band_ds.transform,
                    grid=grid,
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                    dst_dtype=np.dtype(np.float32),
                )

            masked_sr = np.where(scene_clear, sr_grid, np.nan).astype(np.float32)
            band_accum[band_name][covered] = masked_sr[covered]

    rep = ordered[-1]
    acq_key = _sanitize_name(f"{rep['datatake_id']}_{rep['sensing_dt'].strftime('%Y%m%dT%H%M%SZ')}")
    acq_dir = out_dir / acq_key
    acq_dir.mkdir(parents=True, exist_ok=True)

    written_bands: dict[str, str] = {}
    for band_name, arr in band_accum.items():
        arr_out = np.where(clear_accum, arr, np.nan).astype(np.float32)
        out_path = acq_dir / f"{band_name}.tif"
        _write_geotiff(out_path, arr_out, grid, dtype="float32", nodata=np.nan)
        written_bands[band_name] = str(out_path.relative_to(out_dir))

    mask_path = acq_dir / "clear_mask.tif"
    _write_geotiff(mask_path, clear_accum.astype(np.uint8), grid, dtype="uint8", nodata=None)

    return {
        "acquisition_id": acq_key,
        "sensor": "sentinel2_l2a",
        "datatake_identifier": rep["datatake_id"],
        "datatake_sensing_start": rep["sensing_start"],
        "processing_baselines": [s["processing_baseline"] for s in ordered],
        "source_dirs": [str(s["scene_dir"]) for s in ordered],
        "bands": written_bands,
        "clear_mask": str(mask_path.relative_to(out_dir)),
    }


def _parse_landsat_scene(scene_dir: Path, xml_path: Path) -> dict[str, Any]:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise RadiometryError(f"Failed to parse Landsat MTL XML {xml_path}: {exc}") from exc

    mults: dict[str, float] = {}
    adds: dict[str, float] = {}
    scene_id: str | None = None
    date_acquired: str | None = None
    scene_center_time: str | None = None

    for elem in root.iter():
        tag = _local_tag(elem.tag)
        text = (elem.text or "").strip().strip('"')
        if not text:
            continue
        m_mult = re.fullmatch(r"REFLECTANCE_MULT_BAND_(\d+)", tag)
        if m_mult:
            mults[f"B{m_mult.group(1)}"] = float(text)
            continue
        m_add = re.fullmatch(r"REFLECTANCE_ADD_BAND_(\d+)", tag)
        if m_add:
            adds[f"B{m_add.group(1)}"] = float(text)
            continue
        if tag in ("LANDSAT_PRODUCT_ID", "LANDSAT_SCENE_ID") and scene_id is None:
            scene_id = text
        elif tag == "DATE_ACQUIRED":
            date_acquired = text
        elif tag == "SCENE_CENTER_TIME":
            scene_center_time = text

    qa_path: Path | None = None
    bands: dict[str, Path] = {}
    for p in sorted(scene_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.lower().endswith("qa_pixel.tif") or p.name.lower().endswith("qa_pixel.tiff"):
            qa_path = p
            continue
        m_band = LANDSAT_SR_RE.match(p.name)
        if m_band:
            bands[f"B{m_band.group(1)}"] = p

    if qa_path is None:
        raise RadiometryError(f"Missing *QA_PIXEL.TIF in Landsat scene: {scene_dir}")
    if not bands:
        raise RadiometryError(f"No *SR_B*.TIF bands found in Landsat scene: {scene_dir}")

    for band_name in bands:
        if band_name not in mults or band_name not in adds:
            raise RadiometryError(
                f"Missing REFLECTANCE_MULT/ADD_BAND parameters for {band_name} in {xml_path}"
            )

    sensing_dt: datetime | None = None
    sensing_str: str | None = None
    if date_acquired:
        if scene_center_time:
            clean_time = scene_center_time.rstrip("Z")
            if "." in clean_time:
                hhmmss, frac = clean_time.split(".", 1)
                clean_time = f"{hhmmss}.{frac[:6]}"
            sensing_str = f"{date_acquired}T{clean_time}Z"
        else:
            sensing_str = date_acquired
        sensing_dt = _parse_utc_timestamp(sensing_str)

    return {
        "sensor": "landsat_c2_l2",
        "scene_dir": scene_dir,
        "xml_path": xml_path,
        "scene_id": scene_id or scene_dir.name,
        "sensing_start": sensing_str,
        "sensing_dt": sensing_dt,
        "mults": mults,
        "adds": adds,
        "qa_path": qa_path,
        "bands": bands,
    }


def _process_landsat_scene(
    scene: dict[str, Any],
    out_dir: Path,
    target_grid: dict[str, Any] | None,
) -> dict[str, Any]:
    if target_grid is not None:
        grid = target_grid
    else:
        first_band_path = next(iter(scene["bands"].values()))
        grid = _grid_from_raster(first_band_path)

    with rasterio.open(scene["qa_path"]) as qa_ds:
        qa_raw = qa_ds.read(1)
        qa_grid = _reproject_array(
            src_array=qa_raw,
            src_crs=qa_ds.crs,
            src_transform=qa_ds.transform,
            grid=grid,
            resampling=Resampling.nearest,
            src_nodata=None,
            dst_nodata=1,  # Bit 0 = Fill
            dst_dtype=np.dtype(np.uint16),
        )

    clear_mask = (qa_grid.astype(np.uint32) & LANDSAT_QA_EXCLUDE_MASK) == 0

    acq_key = _sanitize_name(scene["scene_dir"].name)
    acq_dir = out_dir / acq_key
    acq_dir.mkdir(parents=True, exist_ok=True)

    written_bands: dict[str, str] = {}
    for band_name, band_path in sorted(scene["bands"].items()):
        mult = scene["mults"][band_name]
        add = scene["adds"][band_name]
        with rasterio.open(band_path) as band_ds:
            dn = band_ds.read(1).astype(np.float32)
            invalid_dn = dn <= 0
            if band_ds.nodata is not None and not np.isnan(band_ds.nodata):
                invalid_dn |= dn == float(band_ds.nodata)
            sr = dn * float(mult) + float(add)
            sr[invalid_dn] = np.nan

            sr_grid = _reproject_array(
                src_array=sr,
                src_crs=band_ds.crs,
                src_transform=band_ds.transform,
                grid=grid,
                resampling=Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                dst_dtype=np.dtype(np.float32),
            )

        sr_grid[~clear_mask] = np.nan
        out_path = acq_dir / f"{band_name}.tif"
        _write_geotiff(out_path, sr_grid, grid, dtype="float32", nodata=np.nan)
        written_bands[band_name] = str(out_path.relative_to(out_dir))

    mask_path = acq_dir / "clear_mask.tif"
    _write_geotiff(mask_path, clear_mask.astype(np.uint8), grid, dtype="uint8", nodata=None)

    return {
        "acquisition_id": acq_key,
        "sensor": "landsat_c2_l2",
        "scene_id": scene["scene_id"],
        "sensing_start": scene["sensing_start"],
        "source_dirs": [str(scene["scene_dir"])],
        "bands": written_bands,
        "clear_mask": str(mask_path.relative_to(out_dir)),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess Sentinel-2 L2A and Landsat C2 L2 scenes into calibrated surface-reflectance GeoTIFFs."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input scene directory(ies) or parent directory containing scene subdirectories.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        type=Path,
        help="Output directory for calibrated GeoTIFFs, clear masks, and manifest.json.",
    )
    parser.add_argument(
        "--target-grid",
        type=Path,
        default=None,
        help="Optional reference GeoTIFF defining output CRS, transform, width, and height.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional inclusive UTC start date (YYYY-MM-DD or ISO-8601).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional inclusive UTC end date (YYYY-MM-DD or ISO-8601).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        start_dt = _parse_utc_timestamp(args.start_date, is_end=False) if args.start_date else None
        end_dt = _parse_utc_timestamp(args.end_date, is_end=True) if args.end_date else None
        target_grid = _read_target_grid(args.target_grid) if args.target_grid else None
        scene_dirs = _discover_scene_dirs(args.inputs)

        s2_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        landsat_scenes: list[dict[str, Any]] = []

        for scene_dir in scene_dirs:
            s2_xml = _find_s2_xml(scene_dir)
            landsat_xml = _find_landsat_xml(scene_dir)
            if s2_xml is not None:
                parsed = _parse_s2_scene(scene_dir, s2_xml)
                if start_dt is not None and parsed["sensing_dt"] < start_dt:
                    continue
                if end_dt is not None and parsed["sensing_dt"] > end_dt:
                    continue
                key = (parsed["datatake_id"], parsed["sensing_start"])
                s2_groups.setdefault(key, []).append(parsed)
            elif landsat_xml is not None:
                parsed = _parse_landsat_scene(scene_dir, landsat_xml)
                if parsed["sensing_dt"] is not None:
                    if start_dt is not None and parsed["sensing_dt"] < start_dt:
                        continue
                    if end_dt is not None and parsed["sensing_dt"] > end_dt:
                        continue
                landsat_scenes.append(parsed)
            else:
                raise RadiometryError(f"Unsupported or missing metadata in scene directory: {scene_dir}")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_entries: list[dict[str, Any]] = []

        for _, group in sorted(s2_groups.items(), key=lambda kv: kv[0][1]):
            manifest_entries.append(_process_s2_group(group, args.output_dir, target_grid))

        for scene in landsat_scenes:
            manifest_entries.append(_process_landsat_scene(scene, args.output_dir, target_grid))

        manifest_path = args.output_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as fh:
            json.dump({"acquisitions": manifest_entries}, fh, indent=2)

    except RadiometryError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR: Unexpected preprocessing failure: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

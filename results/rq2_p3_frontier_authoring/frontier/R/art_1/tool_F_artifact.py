#!/usr/bin/env python3
"""Non-Oracle radiometric calibration, quality masking, and grid alignment CLI."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

S2_BAND_ID_MAP = {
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

S2_CLEAR_SCL = {4, 5, 6}  # Vegetation, bare soil, water
LANDSAT_EXCLUDE_BITS = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)  # Fill, dilated cloud, cloud, cloud shadow


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _find_first_text(root: ET.Element, tag_names: Tuple[str, ...]) -> Optional[str]:
    for elem in root.iter():
        if _local_name(elem.tag) in tag_names and elem.text and elem.text.strip():
            return elem.text.strip()
    return None


def _parse_utc_date(ts: str) -> date:
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) == 10:
        return date.fromisoformat(s)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.date()


def _parse_sort_timestamp(ts: Optional[str]) -> str:
    return ts.strip() if ts else ""


def _parse_baseline(val: Optional[str]) -> float:
    if not val:
        return 0.0
    m = re.search(r"(\d+(?:\.\d+)?)", val)
    return float(m.group(1)) if m else 0.0


def _discover_scene_dirs(inputs: List[Path]) -> List[Path]:
    scenes: List[Path] = []
    for p in inputs:
        if not p.exists() or not p.is_dir():
            raise ValueError(f"Input path is not an existing directory: {p}")
        if _is_scene_dir(p):
            scenes.append(p)
        else:
            children = sorted(c for c in p.iterdir() if c.is_dir() and _is_scene_dir(c))
            if not children:
                raise ValueError(f"No supported Sentinel-2 or Landsat scene directories found in: {p}")
            scenes.extend(children)
    return scenes


def _find_file_ci(directory: Path, pattern: str) -> Optional[Path]:
    regex = re.compile(pattern, re.IGNORECASE)
    matches = sorted(p for p in directory.iterdir() if p.is_file() and regex.fullmatch(p.name))
    return matches[0] if matches else None


def _is_scene_dir(directory: Path) -> bool:
    return (
        _find_file_ci(directory, r"MTD_MSIL2A\.xml") is not None
        or _find_file_ci(directory, r".*MTL\.xml") is not None
    )


def _parse_s2_scene(scene_dir: Path) -> Dict:
    xml_path = _find_file_ci(scene_dir, r"MTD_MSIL2A\.xml")
    if xml_path is None:
        raise ValueError(f"Missing MTD_MSIL2A.xml in {scene_dir}")

    scl_path = _find_file_ci(scene_dir, r".*SCL.*\.tif")
    if scl_path is None:
        raise ValueError(f"Missing SCL raster in {scene_dir}")

    band_paths: Dict[str, Path] = {}
    for p in sorted(scene_dir.iterdir()):
        if p.is_file() and re.fullmatch(r"B(?:0[1-9]|1[0-2]|8A)\.tif", p.name, re.IGNORECASE):
            band_paths[p.stem.upper()] = p
    if not band_paths:
        raise ValueError(f"No Sentinel-2 band GeoTIFFs (B*.tif) found in {scene_dir}")

    root = ET.parse(xml_path).getroot()

    quant_text = _find_first_text(root, ("BOA_QUANTIFICATION_VALUE",))
    if quant_text is None:
        raise ValueError(f"Missing BOA_QUANTIFICATION_VALUE in {xml_path}")
    quant_val = float(quant_text)
    if quant_val <= 0.0:
        raise ValueError(f"Invalid BOA_QUANTIFICATION_VALUE ({quant_val}) in {xml_path}")

    offsets: Dict[str, float] = {}
    default_offset = 0.0
    for elem in root.iter():
        if _local_name(elem.tag) == "BOA_ADD_OFFSET" and elem.text and elem.text.strip():
            val = float(elem.text.strip())
            band_id = elem.attrib.get("band_id") or elem.attrib.get("band")
            if band_id is None:
                default_offset = val
            else:
                key = S2_BAND_ID_MAP.get(band_id.strip(), band_id.strip().upper())
                offsets[key] = val

    sensing_time = _find_first_text(root, ("DATATAKE_SENSING_START", "PRODUCT_START_TIME"))
    datatake_id = _find_first_text(root, ("DATATAKE_IDENTIFIER",)) or scene_dir.name
    baseline = _parse_baseline(_find_first_text(root, ("PROCESSING_BASELINE",)))
    generation_time = _parse_sort_timestamp(_find_first_text(root, ("GENERATION_TIME",)))

    return {
        "sensor": "sentinel2_l2a",
        "scene_name": scene_dir.name,
        "source_dir": str(scene_dir),
        "datatake_id": datatake_id,
        "sensing_time": sensing_time,
        "processing_baseline": baseline,
        "generation_time": generation_time,
        "qa_path": scl_path,
        "band_paths": band_paths,
        "quant_val": quant_val,
        "offsets": offsets,
        "default_offset": default_offset,
    }


def _parse_landsat_scene(scene_dir: Path) -> Dict:
    xml_path = _find_file_ci(scene_dir, r".*MTL\.xml")
    if xml_path is None:
        raise ValueError(f"Missing *MTL.xml in {scene_dir}")

    qa_path = _find_file_ci(scene_dir, r".*QA_PIXEL\.tif")
    if qa_path is None:
        raise ValueError(f"Missing QA_PIXEL raster in {scene_dir}")

    band_paths: Dict[str, Path] = {}
    band_nums: Dict[str, str] = {}
    for p in sorted(scene_dir.iterdir()):
        m = re.fullmatch(r".*_SR_B(\d+)\.tif", p.name, re.IGNORECASE)
        if p.is_file() and m:
            bname = f"B{m.group(1)}"
            band_paths[bname] = p
            band_nums[bname] = m.group(1)
    if not band_paths:
        raise ValueError(f"No Landsat SR band GeoTIFFs (*_SR_B*.tif) found in {scene_dir}")

    root = ET.parse(xml_path).getroot()

    mults: Dict[str, float] = {}
    adds: Dict[str, float] = {}
    for bname, bnum in band_nums.items():
        m_text = _find_first_text(root, (f"REFLECTANCE_MULT_BAND_{bnum}",))
        a_text = _find_first_text(root, (f"REFLECTANCE_ADD_BAND_{bnum}",))
        if m_text is None or a_text is None:
            raise ValueError(
                f"Missing REFLECTANCE_MULT_BAND_{bnum} or REFLECTANCE_ADD_BAND_{bnum} in {xml_path}"
            )
        mults[bname] = float(m_text)
        adds[bname] = float(a_text)

    sensing_time = _find_first_text(root, ("DATE_ACQUIRED",))
    datatake_id = _find_first_text(root, ("LANDSAT_SCENE_ID", "LANDSAT_PRODUCT_ID")) or scene_dir.name
    generation_time = _parse_sort_timestamp(_find_first_text(root, ("DATE_PRODUCT_GENERATED",)))

    return {
        "sensor": "landsat_c2_l2",
        "scene_name": scene_dir.name,
        "source_dir": str(scene_dir),
        "datatake_id": datatake_id,
        "sensing_time": sensing_time,
        "processing_baseline": 0.0,
        "generation_time": generation_time,
        "qa_path": qa_path,
        "band_paths": band_paths,
        "mults": mults,
        "adds": adds,
    }


def _parse_scene(scene_dir: Path) -> Dict:
    if _find_file_ci(scene_dir, r"MTD_MSIL2A\.xml") is not None:
        return _parse_s2_scene(scene_dir)
    if _find_file_ci(scene_dir, r".*MTL\.xml") is not None:
        return _parse_landsat_scene(scene_dir)
    raise ValueError(f"Unsupported scene directory (missing MTD_MSIL2A.xml or *MTL.xml): {scene_dir}")


def _align_array(
    src_arr: np.ndarray,
    src_crs,
    src_transform,
    dst_crs,
    dst_transform,
    dst_shape: Tuple[int, int],
    resampling: Resampling,
    src_nodata,
    dst_nodata,
) -> np.ndarray:
    if src_crs == dst_crs and src_transform == dst_transform and src_arr.shape == dst_shape:
        return src_arr.copy()
    dst_arr = np.full(dst_shape, dst_nodata, dtype=src_arr.dtype)
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=dst_nodata,
        resampling=resampling,
    )
    return dst_arr


def _process_scene(scene: Dict, out_dir: Path, target_grid: Optional[Dict]) -> Dict:
    scene_out = out_dir / scene["scene_name"]
    scene_out.mkdir(parents=True, exist_ok=True)

    first_band_path = next(iter(scene["band_paths"].values()))
    if target_grid is not None:
        dst_crs = target_grid["crs"]
        dst_transform = target_grid["transform"]
        dst_shape = (target_grid["height"], target_grid["width"])
    else:
        with rasterio.open(first_band_path) as ref:
            dst_crs = ref.crs
            dst_transform = ref.transform
            dst_shape = (ref.height, ref.width)

    with rasterio.open(scene["qa_path"]) as qa_src:
        qa_raw = qa_src.read(1)
        qa_nodata = 0 if qa_src.nodata is None else int(qa_src.nodata)
        qa_aligned = _align_array(
            qa_raw,
            qa_src.crs,
            qa_src.transform,
            dst_crs,
            dst_transform,
            dst_shape,
            Resampling.nearest,
            qa_nodata,
            0,
        )

    if scene["sensor"] == "sentinel2_l2a":
        clear_mask = np.isin(qa_aligned, list(S2_CLEAR_SCL))
    else:
        clear_mask = (qa_aligned.astype(np.uint32) & LANDSAT_EXCLUDE_BITS) == 0

    sr_arrays: Dict[str, np.ndarray] = {}
    finite_mask = np.ones(dst_shape, dtype=bool)

    for bname, bpath in scene["band_paths"].items():
        with rasterio.open(bpath) as src:
            dn = src.read(1).astype(np.float32)
            invalid = dn == 0
            if src.nodata is not None and not np.isnan(src.nodata):
                invalid |= dn == src.nodata

            if scene["sensor"] == "sentinel2_l2a":
                offset = scene["offsets"].get(bname, scene["default_offset"])
                sr = (dn + offset) / scene["quant_val"]
            else:
                sr = dn * scene["mults"][bname] + scene["adds"][bname]

            sr[invalid] = np.nan
            sr_aligned = _align_array(
                sr,
                src.crs,
                src.transform,
                dst_crs,
                dst_transform,
                dst_shape,
                Resampling.bilinear,
                np.nan,
                np.nan,
            )
            sr_arrays[bname] = sr_aligned
            finite_mask &= np.isfinite(sr_aligned)

    valid_mask = clear_mask & finite_mask

    out_bands: Dict[str, str] = {}
    base_profile = {
        "driver": "GTiff",
        "height": dst_shape[0],
        "width": dst_shape[1],
        "count": 1,
        "crs": dst_crs,
        "transform": dst_transform,
        "compress": "deflate",
    }

    for bname, sr_arr in sr_arrays.items():
        sr_masked = sr_arr.copy()
        sr_masked[~valid_mask] = np.nan
        out_path = scene_out / f"{bname}_sr.tif"
        profile = {**base_profile, "dtype": "float32", "nodata": float("nan")}
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(sr_masked.astype(np.float32), 1)
        out_bands[bname] = str(out_path)

    mask_path = scene_out / "valid_mask.tif"
    mask_profile = {**base_profile, "dtype": "uint8", "nodata": 0}
    with rasterio.open(mask_path, "w", **mask_profile) as dst:
        dst.write(valid_mask.astype(np.uint8), 1)

    return {
        "scene_name": scene["scene_name"],
        "sensor": scene["sensor"],
        "datatake_id": scene["datatake_id"],
        "sensing_time": scene["sensing_time"],
        "processing_baseline": scene["processing_baseline"],
        "source_dir": scene["source_dir"],
        "bands": out_bands,
        "valid_mask": str(mask_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate surface reflectance, apply quality masks, and optionally align to a target grid."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Input scene directory(ies) or parent directory containing scene folders.",
    )
    parser.add_argument("-o", "--output-dir", required=True, type=Path, help="Output directory for GeoTIFFs.")
    parser.add_argument("--target-grid", type=Path, default=None, help="Optional reference GeoTIFF grid.")
    parser.add_argument("--start-date", type=str, default=None, help="Inclusive UTC start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", type=str, default=None, help="Inclusive UTC end date (YYYY-MM-DD).")
    parser.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="Disable deduplication across folders sharing the same acquisition identifier.",
    )
    args = parser.parse_args(argv)

    try:
        start_d = date.fromisoformat(args.start_date) if args.start_date else None
        end_d = date.fromisoformat(args.end_date) if args.end_date else None

        target_grid = None
        if args.target_grid is not None:
            if not args.target_grid.exists():
                raise ValueError(f"Target grid GeoTIFF not found: {args.target_grid}")
            with rasterio.open(args.target_grid) as ref:
                target_grid = {
                    "crs": ref.crs,
                    "transform": ref.transform,
                    "width": ref.width,
                    "height": ref.height,
                }

        scene_dirs = _discover_scene_dirs(args.inputs)
        scenes = [_parse_scene(d) for d in scene_dirs]

        if start_d is not None or end_d is not None:
            filtered = []
            for sc in scenes:
                if not sc["sensing_time"]:
                    raise ValueError(f"Missing sensing timestamp for date filtering in {sc['source_dir']}")
                s_date = _parse_utc_date(sc["sensing_time"])
                if start_d is not None and s_date < start_d:
                    continue
                if end_d is not None and s_date > end_d:
                    continue
                filtered.append(sc)
            scenes = filtered

        if not args.no_deduplicate:
            by_id: Dict[str, Dict] = {}
            for sc in scenes:
                key = sc["datatake_id"]
                rank = (sc["processing_baseline"], sc["generation_time"], sc["scene_name"])
                if key not in by_id or rank > by_id[key][0]:
                    by_id[key] = (rank, sc)
            scenes = [item[1] for item in by_id.values()]

        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = [_process_scene(sc, args.output_dir, target_grid) for sc in scenes]
        with open(args.output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump({"scenes": manifest}, f, indent=2)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

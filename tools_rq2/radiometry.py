"""RQ2 Family R Active Non-Oracle Tool: Multi-Product Radiometric Calibration & QA Bit Unpacker.

Implements ONLY Knowledge Capsule K_R:
  1. `calibrate <input_dir> <output_dir>`:
     Converts integer spectral band GeoTIFFs to float32 physical surface reflectance using
     per-product metadata (Sentinel-2 `MTD_MSIL2A.xml`, Landsat C2 L2 `*_MTL.xml`/`*_MTL.txt`,
     or explicit GeoTIFF `scale_factor`/`add_offset` tags). Fill/nodata pixels become NaN.
     Non-spectral rasters (SCL/QA masks) and vectors/tables are copied unchanged.
     Fails closed (exit code 2) if an integer spectral raster lacks recognized calibration metadata.
  2. `qa-bits <qa_tif> <output_dir> --product landsat-c2`:
     Unpacks USGS Landsat Collection 2 QA_PIXEL uint16 bit fields into 0/1 uint8 GeoTIFFs.

DOES NOT DO (O2 non-oracle contract):
  - Does NOT select which QA/SCL classes to keep or mask.
  - Does NOT align/reproject grids or aggregate across resolutions (e.g. 10m -> 30m).
  - Does NOT deduplicate datatakes or filter acquisition dates.
  - Does NOT compute NDVI/NDWI or zonal statistics.
  - Does NOT read `prompt.md`, `hidden/`, or write `answer.json`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio

MASK_PAT = re.compile(r"(^|[_\-/])(scl|qa|qa_pixel|mask|class|cloud|bqa|radsat)", re.I)
BAND_NUM_PAT = re.compile(r"(?:^|[_\-/])b0?(\d{1,2}[a]?)(?:$|[_\-\.])", re.I)

S2_BAND_ID_MAP = {
    "1": "0", "01": "0",
    "2": "1", "02": "1",
    "3": "2", "03": "2",
    "4": "3", "04": "3",
    "5": "4", "05": "4",
    "6": "5", "06": "5",
    "7": "6", "07": "6",
    "8": "7", "08": "7",
    "8a": "8", "08a": "8",
    "9": "9", "09": "9",
    "10": "10",
    "11": "11",
    "12": "12",
}

LANDSAT_C2_QA_BITS: dict[str, int] = {
    "fill": 0,
    "dilated_cloud": 1,
    "cirrus": 2,
    "cloud": 3,
    "cloud_shadow": 4,
    "snow": 5,
    "clear": 6,
    "water": 7,
}


def _extract_band_key(stem: str) -> str | None:
    m = BAND_NUM_PAT.search(stem)
    return m.group(1).lower().lstrip("0") or None if m else None


def _parse_s2_mtd(xml_path: Path) -> dict:
    quant: float | None = None
    offsets_by_bid: dict[str, float] = {}
    default_offset: float | None = None
    baseline: str | None = None
    sensing_time: str | None = None
    datatake: str | None = None

    for _, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag.split("}")[-1].lower()
        txt = (elem.text or "").strip()
        if txt:
            if tag in ("boa_quantification_value", "quantification_value") and quant is None:
                try:
                    quant = float(txt)
                except ValueError:
                    pass
            elif tag in ("boa_add_offset", "add_offset", "radiometric_add_offset"):
                try:
                    val = float(txt)
                    bid = elem.attrib.get("band_id")
                    if bid is not None:
                        offsets_by_bid[str(bid)] = val
                    if default_offset is None:
                        default_offset = val
                except ValueError:
                    pass
            elif tag == "processing_baseline" and baseline is None:
                baseline = txt
            elif tag in ("product_start_time", "datatake_sensing_start") and sensing_time is None:
                sensing_time = txt
            elif tag == "datatake_identifier" and datatake is None:
                datatake = txt
        elem.clear()

    if quant is None:
        raise ValueError(f"Missing BOA_QUANTIFICATION_VALUE in Sentinel-2 XML {xml_path.name}")
    return {
        "product": "sentinel-2-l2a",
        "quant": quant,
        "offsets_by_bid": offsets_by_bid,
        "default_offset": default_offset if default_offset is not None else 0.0,
        "baseline": baseline,
        "sensing_time": sensing_time,
        "datatake": datatake,
    }


def _parse_landsat_mtl(mtl_path: Path) -> dict:
    mults: dict[str, float] = {}
    adds: dict[str, float] = {}
    product_id: str | None = None

    if mtl_path.suffix.lower() == ".xml":
        for _, elem in ET.iterparse(mtl_path, events=("end",)):
            tag = elem.tag.split("}")[-1].upper()
            txt = (elem.text or "").strip()
            if txt:
                if tag == "LANDSAT_PRODUCT_ID" and product_id is None:
                    product_id = txt
                elif tag.startswith("REFLECTANCE_MULT_BAND_"):
                    b = tag.replace("REFLECTANCE_MULT_BAND_", "").lstrip("0")
                    try:
                        mults[b] = float(txt)
                    except ValueError:
                        pass
                elif tag.startswith("REFLECTANCE_ADD_BAND_"):
                    b = tag.replace("REFLECTANCE_ADD_BAND_", "").lstrip("0")
                    try:
                        adds[b] = float(txt)
                    except ValueError:
                        pass
            elem.clear()
    else:
        for line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*\"?([^\"]+)\"?\s*$", line)
            if not m:
                continue
            k, v = m.group(1), m.group(2).strip()
            if k == "LANDSAT_PRODUCT_ID":
                product_id = v
            elif k.startswith("REFLECTANCE_MULT_BAND_"):
                b = k.replace("REFLECTANCE_MULT_BAND_", "").lstrip("0")
                try:
                    mults[b] = float(v)
                except ValueError:
                    pass
            elif k.startswith("REFLECTANCE_ADD_BAND_"):
                b = k.replace("REFLECTANCE_ADD_BAND_", "").lstrip("0")
                try:
                    adds[b] = float(v)
                except ValueError:
                    pass

    if not mults:
        raise ValueError(f"Missing REFLECTANCE_MULT_BAND_n tags in Landsat MTL {mtl_path.name}")
    return {
        "product": "landsat-c2-l2",
        "product_id": product_id,
        "mults": mults,
        "adds": adds,
    }


def _detect_dir_metadata(d: Path) -> tuple[str, Path, dict] | None:
    xmls = sorted(d.glob("*.xml"))
    txts = sorted(d.glob("*MTL*.txt")) + sorted(d.glob("*mtl*.txt"))
    for x in xmls:
        head = x.read_text(encoding="utf-8", errors="ignore")[:4000]
        if "LANDSAT_METADATA_FILE" in head or "REFLECTANCE_MULT_BAND_" in head:
            return "landsat", x, _parse_landsat_mtl(x)
        if "BOA_QUANTIFICATION_VALUE" in head or "Level-2A" in head or "QUANTIFICATION_VALUE" in head:
            return "s2", x, _parse_s2_mtd(x)
    for t in txts:
        txt = t.read_text(encoding="utf-8", errors="ignore")
        if "REFLECTANCE_MULT_BAND_" in txt:
            return "landsat", t, _parse_landsat_mtl(t)
    return None


def calibrate_dir(src_root: str, dst_root: str) -> int:
    src = Path(src_root)
    dst = Path(dst_root)
    if not src.exists():
        raise ValueError(f"Input directory not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    meta_by_dir: dict[Path, tuple[str, Path, dict] | None] = {}
    all_files = sorted(p for p in src.rglob("*") if p.is_file())
    dirs = sorted({f.parent for f in all_files})
    for d in dirs:
        meta_by_dir[d] = _detect_dir_metadata(d)

    n_cal = 0
    for f in all_files:
        rel = f.relative_to(src)
        out_f = dst / rel
        out_f.parent.mkdir(parents=True, exist_ok=True)
        is_raster = f.suffix.lower() in (".tif", ".tiff", ".jp2")
        if is_raster and not MASK_PAT.search(f.stem):
            with rasterio.open(f) as ds:
                dt = str(ds.dtypes[0])
                if dt in ("uint16", "int16", "uint32", "int32"):
                    arr = ds.read(1)
                    nodata = ds.nodata
                    tags = ds.tags()
                    btags = ds.tags(1)
                    dmeta = meta_by_dir.get(f.parent)

                    if dmeta is not None and dmeta[0] == "s2":
                        _, mpath, info = dmeta
                        bkey = _extract_band_key(f.stem)
                        bid = S2_BAND_ID_MAP.get(bkey or "")
                        off = info["offsets_by_bid"].get(bid, info["default_offset"]) if bid is not None else info["default_offset"]
                        quant = info["quant"]
                        phys = (arr.astype(np.float32) + np.float32(off)) / np.float32(quant)
                        fill_mask = arr == 0
                        if nodata is not None:
                            fill_mask |= arr == nodata
                        phys = np.where(fill_mask, np.nan, phys)
                        formula = f"reflectance = (DN + ({off:g})) / {quant:g}"
                        meta_str = (
                            f"product=sentinel-2-l2a xml={mpath.name} baseline={info['baseline']} "
                            f"datatake={info['datatake']} sensing={info['sensing_time']}"
                        )
                    elif dmeta is not None and dmeta[0] == "landsat":
                        _, mpath, info = dmeta
                        bkey = _extract_band_key(f.stem)
                        if bkey not in info["mults"]:
                            raise ValueError(
                                f"Band {bkey!r} from {rel} not found in {mpath.name} "
                                f"(available: {sorted(info['mults'])})"
                            )
                        mult = info["mults"][bkey]
                        add = info["adds"].get(bkey, 0.0)
                        phys = arr.astype(np.float32) * np.float32(mult) + np.float32(add)
                        fill_mask = arr == 0
                        if nodata is not None:
                            fill_mask |= arr == nodata
                        phys = np.where(fill_mask, np.nan, phys)
                        formula = f"reflectance = DN * {mult:g} + ({add:g})"
                        meta_str = f"product=landsat-c2-l2 mtl={mpath.name} product_id={info['product_id']}"
                    elif ("scale_factor" in tags or "scale_factor" in btags) or (ds.scales and ds.scales[0] != 1.0):
                        sf = float(btags.get("scale_factor", tags.get("scale_factor", ds.scales[0])))
                        ao = float(btags.get("add_offset", tags.get("add_offset", ds.offsets[0] if ds.offsets else 0.0)))
                        phys = arr.astype(np.float32) * np.float32(sf) + np.float32(ao)
                        if nodata is not None:
                            phys = np.where(arr == nodata, np.nan, phys)
                        formula = f"reflectance = DN * {sf:g} + ({ao:g})"
                        meta_str = "product=generic-tag"
                    else:
                        raise ValueError(
                            f"Unsupported or missing radiometric calibration metadata for integer raster {rel} "
                            f"(dtype={dt}); refusing silent identity calibration."
                        )

                    prof = ds.profile.copy()
                    prof.update(dtype="float32", nodata=np.nan, driver="GTiff", compress="deflate")
                    with rasterio.open(out_f, "w", **prof) as out_ds:
                        out_ds.write(phys.astype(np.float32), 1)
                    valid = phys[np.isfinite(phys)]
                    p5, p50, p95 = (np.percentile(valid, [5, 50, 95]).tolist() if valid.size else [None] * 3)
                    print(
                        f"CALIBRATED {rel} -> {out_f} | {meta_str} | {formula} | "
                        f"valid_p5/50/95={[round(v, 4) if v is not None else None for v in (p5, p50, p95)]}"
                    )
                    n_cal += 1
                    continue
        shutil.copy2(f, out_f)
    print(f"Done: calibrated {n_cal} spectral raster(s) into {dst} (all other files copied unchanged).")
    return n_cal


def unpack_qa_bits(qa_path: str, out_dir: str, product: str) -> None:
    if product != "landsat-c2":
        raise ValueError(f"Unsupported QA product {product!r}; supported: ['landsat-c2']")
    src = Path(qa_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src) as ds:
        qa = ds.read(1)
        if not np.issubdtype(qa.dtype, np.integer):
            raise ValueError(f"QA raster {src} must have integer dtype, got {qa.dtype}")
        prof = ds.profile.copy()
        prof.update(dtype="uint8", count=1, nodata=None, driver="GTiff", compress="deflate")
        total = qa.size
        for name, bit in LANDSAT_C2_QA_BITS.items():
            mask = ((qa.astype(np.uint32) & (1 << bit)) != 0).astype(np.uint8)
            out_f = dst / f"qa_{name}.tif"
            with rasterio.open(out_f, "w", **prof) as out_ds:
                out_ds.write(mask, 1)
            cnt = int(mask.sum())
            print(f"QA_BIT {name:14s} (bit {bit}): {cnt}/{total} ({100.0*cnt/max(total,1):.2f}%) -> {out_f}")


def _run_selftest(data_dir: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        src = tdir / "src"
        src.mkdir()
        (src / "MTD_MSIL2A.xml").write_text(
            "<MTD><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>"
            "<BOA_ADD_OFFSET band_id=\"3\">-1000</BOA_ADD_OFFSET></MTD>\n",
            encoding="utf-8",
        )
        from rasterio.transform import from_origin
        with rasterio.open(
            src / "B04.tif", "w", driver="GTiff", height=4, width=4, count=1,
            dtype="uint16", crs="EPSG:4326", transform=from_origin(0, 1, 0.1, 0.1), nodata=0,
        ) as ds:
            ds.write(np.full((4, 4), 2500, dtype=np.uint16), 1)
        n = calibrate_dir(str(src), str(tdir / "out"))
        with rasterio.open(tdir / "out" / "B04.tif") as out_ds:
            val = float(out_ds.read(1)[0, 0])
            assert abs(val - 0.15) < 1e-5, f"Unexpected reflectance {val}"
        print(f"SELFTEST OK: calibrated={n} reflectance={val:.4f} fixture_dir={data_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Radiometric calibrator (Sentinel-2 L2A, Landsat C2 L2, tagged rasters) and Landsat QA bit unpacker."
    )
    ap.add_argument("--selftest", metavar="DATA_DIR", default=None, help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_cal = sub.add_parser(
        "calibrate",
        help="Calibrate integer spectral bands in <input_dir> (supports nested scene folders) into <output_dir>",
    )
    p_cal.add_argument("input_dir", help="Input scene directory (supports nested scene folders)")
    p_cal.add_argument("output_dir")

    p_qa = sub.add_parser("qa-bits", help="Unpack bit-field QA GeoTIFF into per-bit 0/1 GeoTIFFs")
    p_qa.add_argument("qa_tif")
    p_qa.add_argument("output_dir")
    p_qa.add_argument("--product", required=True, choices=["landsat-c2"])

    args = ap.parse_args()
    try:
        if args.selftest is not None:
            _run_selftest(args.selftest)
            return
        if args.cmd == "calibrate":
            calibrate_dir(args.input_dir, args.output_dir)
        elif args.cmd == "qa-bits":
            unpack_qa_bits(args.qa_tif, args.output_dir, args.product)
        else:
            ap.print_help()
            sys.exit(2)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

```python
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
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


def local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def normalize_band_name(name: str) -> str:
    s = name.strip().upper()
    if s in {"B4", "B04"}:
        return "B04"
    if s in {"B8", "B08"}:
        return "B08"
    return s


def normalize_spacecraft(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"S(?:ENTINEL-?)?2([A-Z])", text.upper())
    return f"S2{m.group(1)}" if m else None


def normalize_timestamp(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})T(\d{2}):?(\d{2}):?(\d{2})", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}T{m.group(4)}:{m.group(5)}:{m.group(6)}"
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return text.strip()


def parse_baseline(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    m = re.search(r"(\d{2})\.(\d{2})", text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.search(r"(?:PB|_N)(\d{2})(\d{2})", text.upper())
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"\s*(\d{2})(\d{2})\s*", text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None


def parse_prompt_config(prompt_path: Path) -> dict:
    cfg = {
        "products_dir": Path("data/products"),
        "target_grid": None,
        "zones_path": None,
        "zone_id_col": "ZONE_ID",
        "clear_classes": [4, 5, 6],
        "min_clear_frac": 0.5,
        "decimals": 3,
    }
    if not prompt_path.exists():
        return cfg

    text = prompt_path.read_text(encoding="utf-8")

    m = re.search(r"`(data/[^`]+/)`", text)
    if m:
        p = Path(m.group(1))
        if p.exists():
            cfg["products_dir"] = p

    for m in re.finditer(r"`(data/[^`]+\.tif)`", text):
        p = Path(m.group(1))
        if p.exists():
            cfg["target_grid"] = p
            break

    for m in re.finditer(r"`(data/[^`]+\.(?:geojson|gpkg|shp|json))`", text):
        p = Path(m.group(1))
        if p.exists():
            cfg["zones_path"] = p
            break

    m = re.search(r"for each\s+`([^`]+)`\s+in", text, re.IGNORECASE)
    if m:
        cfg["zone_id_col"] = m.group(1)

    m = re.search(r"SCL classes?\s+([0-9,\s]+(?:(?:or|and)\s+\d+)?)", text, re.IGNORECASE)
    if m:
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        if nums:
            cfg["clear_classes"] = sorted(set(nums))

    if re.search(r"at least\s+half", text, re.IGNORECASE):
        cfg["min_clear_frac"] = 0.5
    else:
        m = re.search(r"at least\s+(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE)
        if m:
            cfg["min_clear_frac"] = float(m.group(1)) / 100.0
        else:
            m = re.search(r"at least\s+(0?\.\d+)", text, re.IGNORECASE)
            if m:
                cfg["min_clear_frac"] = float(m.group(1))

    m = re.search(r"rounded to\s+(\d+)\s+decimal", text, re.IGNORECASE)
    if m:
        cfg["decimals"] = int(m.group(1))

    return cfg


def discover_inputs(cfg: dict) -> tuple[Path, Path, Path]:
    data_dir = Path("data")
    products_dir = cfg["products_dir"]
    if not products_dir.exists():
        for sub in sorted(data_dir.iterdir()):
            if sub.is_dir():
                products_dir = sub
                break

    target_grid = cfg["target_grid"]
    if target_grid is None or not target_grid.exists():
        tifs = sorted(data_dir.glob("*.tif"))
        if not tifs:
            raise FileNotFoundError("Target grid GeoTIFF not found in ./data/")
        target_grid = tifs[0]

    zones_path = cfg["zones_path"]
    if zones_path is None or not zones_path.exists():
        for ext in ("*.geojson", "*.gpkg", "*.shp"):
            matches = sorted(data_dir.glob(ext))
            if matches:
                zones_path = matches[0]
                break
        if zones_path is None:
            raise FileNotFoundError("Zones vector file not found in ./data/")

    return products_dir, target_grid, zones_path


def find_product_files(folder: Path) -> tuple[Path, Path, Path, Path | None] | None:
    def pick(exact: str, pattern: str) -> Path | None:
        p = folder / exact
        if p.exists():
            return p
        matches = sorted(folder.glob(pattern))
        return matches[0] if matches else None

    b04 = pick("B04.tif", "*B04*.tif")
    b08 = pick("B08.tif", "*B08*.tif")
    scl = pick("SCL.tif", "*SCL*.tif")
    xml = pick("MTD_MSIL2A.xml", "*MTD*.xml")
    if xml is None:
        xmls = sorted(folder.glob("*.xml"))
        xml = xmls[0] if xmls else None

    if b04 is None or b08 is None or scl is None:
        return None
    return b04, b08, scl, xml


def parse_metadata(xml_path: Path | None, folder_name: str) -> dict:
    tags: dict[str, str] = {}
    datatake_id_attr: str | None = None
    granule_ids: list[str] = []
    spectral_band_map: dict[str, str] = {}
    boa_offsets: list[tuple[str | None, float]] = []
    radio_offsets: list[tuple[str | None, float]] = []

    if xml_path is not None and xml_path.exists():
        root = ET.parse(xml_path).getroot()
        for elem in root.iter():
            name = local_tag(elem.tag)
            txt = (elem.text or "").strip()

            if txt and name not in tags:
                tags[name] = txt

            if name == "Datatake" and "datatakeIdentifier" in elem.attrib:
                datatake_id_attr = elem.attrib["datatakeIdentifier"].strip()

            if name == "Granule" and "granuleIdentifier" in elem.attrib:
                granule_ids.append(elem.attrib["granuleIdentifier"].strip())

            if name == "Spectral_Information":
                bid = elem.attrib.get("bandId") or elem.attrib.get("band_id")
                pband = elem.attrib.get("physicalBand")
                if bid is not None and pband is not None:
                    spectral_band_map[bid.strip()] = normalize_band_name(pband)

            if name in {"BOA_ADD_OFFSET", "RADIO_ADD_OFFSET"} and txt:
                try:
                    val = float(txt)
                except ValueError:
                    continue
                bid = (
                    elem.attrib.get("band_id")
                    or elem.attrib.get("bandId")
                    or elem.attrib.get("band")
                    or elem.attrib.get("name")
                )
                bid = bid.strip() if bid is not None else None
                if name == "BOA_ADD_OFFSET":
                    boa_offsets.append((bid, val))
                else:
                    radio_offsets.append((bid, val))

    quant_txt = tags.get("BOA_QUANTIFICATION_VALUE") or tags.get("QUANTIFICATION_VALUE")
    quant = float(quant_txt) if quant_txt else 10000.0

    baseline = (
        parse_baseline(tags.get("PROCESSING_BASELINE"))
        or parse_baseline(tags.get("PRODUCT_URI"))
        or parse_baseline(datatake_id_attr)
        or parse_baseline(folder_name)
        or (0, 0)
    )

    def resolve_offsets(entries: list[tuple[str | None, float]]) -> tuple[float | None, float | None]:
        if not entries:
            return None, None
        by_band: dict[str, float] = {}
        generic: float | None = None
        for bid, val in entries:
            if bid is None:
                generic = val
                continue
            bname = spectral_band_map.get(bid)
            if bname is None:
                norm = normalize_band_name(bid)
                if norm in {"B04", "B08"}:
                    bname = norm
                elif bid in S2_BAND_ID_MAP:
                    bname = S2_BAND_ID_MAP[bid]
            if bname is not None:
                by_band[bname] = val

        vals = [v for _, v in entries]
        common = vals[0] if len(set(vals)) == 1 else generic
        return by_band.get("B04", common), by_band.get("B08", common)

    off_b04, off_b08 = resolve_offsets(boa_offsets)
    if off_b04 is None and off_b08 is None:
        off_b04, off_b08 = resolve_offsets(radio_offsets)

    default_offset = -1000.0 if baseline >= (4, 0) else 0.0
    if off_b04 is None:
        off_b04 = default_offset
    if off_b08 is None:
        off_b08 = default_offset

    spacecraft = (
        normalize_spacecraft(tags.get("SPACECRAFT_NAME", ""))
        or normalize_spacecraft(datatake_id_attr or "")
        or normalize_spacecraft(tags.get("PRODUCT_URI", ""))
        or normalize_spacecraft(folder_name)
        or "S2"
    )

    tile_id = None
    for candidate in [tags.get("TILE_ID", ""), *granule_ids, tags.get("PRODUCT_URI", ""), folder_name]:
        m = re.search(r"\b(T\d{2}[A-Z]{3})\b|_(T\d{2}[A-Z]{3})(?:_|$)", candidate)
        if m:
            tile_id = m.group(1) or m.group(2)
            break
    if tile_id is None and tags.get("TILE_ID"):
        tile_id = tags["TILE_ID"]

    dt_start = tags.get("DATATAKE_SENSING_START")
    prod_start = tags.get("PRODUCT_START_TIME") or tags.get("SENSING_TIME")
    orbit_num = tags.get("SENSING_ORBIT_NUMBER")

    if dt_start:
        acq_key = (spacecraft, normalize_timestamp(dt_start))
    elif datatake_id_attr or tags.get("DATATAKE_IDENTIFIER"):
        dt_raw = datatake_id_attr or tags["DATATAKE_IDENTIFIER"]
        dt_clean = re.sub(r"_N\d+\.?\d*$", "", dt_raw)
        acq_key = ("DT", dt_clean)
    elif tags.get("ACQUISITION_ID"):
        acq_key = ("ACQ", tags["ACQUISITION_ID"])
    elif orbit_num and (prod_start or tags.get("PRODUCT_URI") or folder_name):
        ts_src = prod_start or tags.get("PRODUCT_URI") or folder_name
        ts_norm = normalize_timestamp(ts_src) or folder_name
        acq_key = (spacecraft, ts_norm[:10], int(orbit_num))
    elif prod_start:
        acq_key = (spacecraft, normalize_timestamp(prod_start))
    else:
        ts_uri = normalize_timestamp(tags.get("PRODUCT_URI", ""))
        ts_folder = normalize_timestamp(folder_name)
        acq_key = (spacecraft, ts_uri or ts_folder or folder_name)

    gen_time = normalize_timestamp(tags.get("GENERATION_TIME", "")) or ""

    return {
        "acq_key": acq_key,
        "tile_id": tile_id,
        "baseline": baseline,
        "gen_time": gen_time,
        "quant": quant,
        "offset_b04": off_b04,
        "offset_b08": off_b08,
        "folder_name": folder_name,
    }


def reproject_reflectance(
    path: Path,
    dst_shape: tuple[int, int],
    dst_transform,
    dst_crs,
    offset: float,
    quant: float,
) -> np.ndarray:
    with rasterio.open(path) as src:
        raw = src.read(1)
        src_nodata = src.nodata
        src_crs = src.crs
        src_transform = src.transform

    sr = raw.astype(np.float64)
    nodata_mask = np.zeros(raw.shape, dtype=bool)
    if src_nodata is not None:
        if isinstance(src_nodata, float) and np.isnan(src_nodata):
            nodata_mask |= np.isnan(sr)
        else:
            nodata_mask |= raw == src_nodata
    elif np.issubdtype(raw.dtype, np.integer) and offset < 0:
        nodata_mask |= raw == 0

    sr = (sr + offset) / quant
    sr[nodata_mask] = np.nan

    if src_crs == dst_crs and src_transform == dst_transform and raw.shape == dst_shape:
        return sr

    dst = np.full(dst_shape, np.nan, dtype=np.float64)
    reproject(
        source=sr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return dst


def reproject_scl(path: Path, dst_shape: tuple[int, int], dst_transform, dst_crs) -> np.ndarray:
    with rasterio.open(path) as src:
        raw = src.read(1)
        src_nodata = src.nodata
        src_crs = src.crs
        src_transform = src.transform

    scl = raw.astype(np.uint8)
    if src_nodata is not None and not (isinstance(src_nodata, float) and np.isnan(src_nodata)):
        scl[raw == src_nodata] = 0

    if src_crs == dst_crs and src_transform == dst_transform and raw.shape == dst_shape:
        return scl

    dst = np.zeros(dst_shape, dtype=np.uint8)
    reproject(
        source=scl,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=0,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    return dst


def main() -> None:
    cfg = parse_prompt_config(Path("prompt.md"))
    products_dir, target_grid_path, zones_path = discover_inputs(cfg)

    with rasterio.open(target_grid_path) as dst:
        dst_crs = dst.crs
        dst_transform = dst.transform
        dst_shape = (dst.height, dst.width)

    zones = gpd.read_file(zones_path)
    zone_col = cfg["zone_id_col"]
    if zone_col not in zones.columns:
        lower_map = {c.lower(): c for c in zones.columns}
        if zone_col.lower() in lower_map:
            zone_col = lower_map[zone_col.lower()]
        else:
            non_geom = [c for c in zones.columns if c != zones.geometry.name]
            zone_col = non_geom[0]

    if zones.crs is not None and zones.crs != dst_crs:
        zones = zones.to_crs(dst_crs)

    zone_masks: dict[str, np.ndarray] = {}
    zone_counts: dict[str, int] = {}
    for zid, grp in zones.groupby(zone_col, sort=True):
        geoms = [g for g in grp.geometry if g is not None and not g.is_empty]
        zid_str = str(zid)
        if not geoms:
            mask = np.zeros(dst_shape, dtype=bool)
        else:
            mask = geometry_mask(
                geoms,
                out_shape=dst_shape,
                transform=dst_transform,
                invert=True,
                all_touched=False,
            )
        zone_masks[zid_str] = mask
        zone_counts[zid_str] = int(np.count_nonzero(mask))

    union_mask = (
        np.logical_or.reduce(list(zone_masks.values()))
        if zone_masks
        else np.zeros(dst_shape, dtype=bool)
    )

    candidate_dirs = sorted(p for p in products_dir.iterdir() if p.is_dir())
    products = []
    for folder in candidate_dirs:
        files = find_product_files(folder)
        if files is not None:
            b04_p, b08_p, scl_p, xml_p = files
            meta = parse_metadata(xml_p, folder.name)
            meta["paths"] = (b04_p, b08_p, scl_p)
            products.append(meta)

    if not products:
        for b04_p in sorted(products_dir.rglob("*B04*.tif")):
            folder = b04_p.parent
            files = find_product_files(folder)
            if files is not None:
                b04_f, b08_f, scl_f, xml_f = files
                meta = parse_metadata(xml_f, folder.name)
                meta["paths"] = (b04_f, b08_f, scl_f)
                products.append(meta)

    by_acq: dict[tuple, list[dict]] = defaultdict(list)
    for prod in products:
        by_acq[prod["acq_key"]].append(prod)

    clear_classes = np.array(cfg["clear_classes"], dtype=np.uint8)
    min_clear_frac = cfg["min_clear_frac"]
    decimals = cfg["decimals"]

    n_clear_acq = {zid: 0 for zid in zone_masks}
    ndvi_rows: list[np.ndarray] = []

    for acq_key in sorted(by_acq.keys()):
        group = sorted(
            by_acq[acq_key],
            key=lambda p: (p["baseline"], p["gen_time"], p["folder_name"]),
            reverse=True,
        )

        # Deduplicate reprocessed deliveries of the same MGRS tile within an acquisition
        deduped = []
        seen_tiles: set[str] = set()
        for prod in group:
            tid = prod["tile_id"]
            if tid is not None:
                if tid in seen_tiles:
                    continue
                seen_tiles.add(tid)
            deduped.append(prod)

        acq_scl = np.zeros(dst_shape, dtype=np.uint8)
        acq_b04 = np.full(dst_shape, np.nan, dtype=np.float64)
        acq_b08 = np.full(dst_shape, np.nan, dtype=np.float64)
        filled_full = np.zeros(dst_shape, dtype=bool)
        filled_scl = np.zeros(dst_shape, dtype=bool)

        for prod in deduped:
            b04_p, b08_p, scl_p = prod["paths"]
            scl = reproject_scl(scl_p, dst_shape, dst_transform, dst_crs)
            b04 = reproject_reflectance(
                b04_p, dst_shape, dst_transform, dst_crs, prod["offset_b04"], prod["quant"]
            )
            b08 = reproject_reflectance(
                b08_p, dst_shape, dst_transform, dst_crs, prod["offset_b08"], prod["quant"]
            )

            has_scl = scl != 0
            has_full = has_scl & np.isfinite(b04) & np.isfinite(b08)

            take_full = (~filled_full) & has_full
            if np.any(take_full):
                acq_scl[take_full] = scl[take_full]
                acq_b04[take_full] = b04[take_full]
                acq_b08[take_full] = b08[take_full]
                filled_full[take_full] = True
                filled_scl[take_full] = True

            take_scl = (~filled_scl) & has_scl
            if np.any(take_scl):
                acq_scl[take_scl] = scl[take_scl]
                filled_scl[take_scl] = True

        is_clear = np.isin(acq_scl, clear_classes)

        for zid, mask in zone_masks.items():
            total = zone_counts[zid]
            if total == 0:
                continue
            clear_cnt = int(np.count_nonzero(is_clear[mask]))
            if min_clear_frac == 0.5:
                passes = 2 * clear_cnt >= total
            else:
                passes = clear_cnt + 1e-12 >= min_clear_frac * total
            if passes:
                n_clear_acq[zid] += 1

        b04_u = acq_b04[union_mask]
        b08_u = acq_b08[union_mask]
        clr_u = is_clear[union_mask]
        denom = b08_u + b04_u
        valid = clr_u & np.isfinite(b04_u) & np.isfinite(b08_u) & (denom != 0)
        ndvi_u = np.full(b04_u.shape, np.nan, dtype=np.float64)
        ndvi_u[valid] = (b08_u[valid] - b04_u[valid]) / denom[valid]
        ndvi_rows.append(ndvi_u)

    cell_med = np.full(dst_shape, np.nan, dtype=np.float64)
    if ndvi_rows and np.any(union_mask):
        ndvi_stack = np.vstack(ndvi_rows)
        med_u = np.full(ndvi_stack.shape[1], np.nan, dtype=np.float64)
        has_obs = np.any(np.isfinite(ndvi_stack), axis=0)
        if np.any(has_obs):
            med_u[has_obs] = np.nanmedian(ndvi_stack[:, has_obs], axis=0)
        cell_med[union_mask] = med_u

    answer = {}
    for zid in sorted(zone_masks.keys()):
        vals = cell_med[zone_masks[zid]]
        valid_vals = vals[np.isfinite(vals)]
        ndvi_p50 = round(float(np.mean(valid_vals)), decimals) if valid_vals.size > 0 else None
        answer[zid] = {
            "n_clear_acq": int(n_clear_acq[zid]),
            "ndvi_p50": ndvi_p50,
        }

    Path("answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
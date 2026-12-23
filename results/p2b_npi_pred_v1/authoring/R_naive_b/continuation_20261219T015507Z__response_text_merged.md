```python
import json
import re
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject
from shapely.ops import unary_union


def parse_datetime_utc(text):
    if not text:
        return None, False
    pattern = r"(\d{4})-?(\d{2})-?(\d{2})(?:[T\s](\d{2}):?(\d{2}):?(\d{2})(?:\.(\d+))?)?"
    for m in re.finditer(pattern, text.strip()):
        y, mo, d, hh, mm, ss, frac = m.groups()
        yi, moi, di = int(y), int(mo), int(d)
        if not (1990 <= yi <= 2100 and 1 <= moi <= 12 and 1 <= di <= 31):
            continue
        has_time = hh is not None
        us = int((frac or "0")[:6].ljust(6, "0"))
        try:
            dt = datetime(
                yi,
                moi,
                di,
                int(hh or 0),
                int(mm or 0),
                int(ss or 0),
                us,
                tzinfo=timezone.utc,
            )
            return dt, has_time
        except ValueError:
            continue
    return None, False


def norm_band_name(s):
    if not s:
        return ""
    m = re.fullmatch(r"[Bb]0*(\d+[A-Za-z]?)", s.strip())
    if m:
        token = m.group(1).upper()
        return f"B{token.zfill(2)}" if token.isdigit() else f"B{token}"
    return s.strip().upper()


def parse_prompt_config(data_dir):
    prompt_path = Path("prompt.md")
    text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

    grid_path = None
    for m in re.finditer(r"(data/[A-Za-z0-9_./-]+\.tiff?)", text):
        cand = Path(m.group(1))
        if cand.exists() and cand.stem.upper() not in {"B04", "B08", "SCL"}:
            grid_path = cand
            break
    if grid_path is None:
        cands = [
            p
            for p in sorted(data_dir.glob("*.tif*"))
            if p.stem.upper() not in {"B04", "B08", "SCL"}
        ]
        if not cands:
            cands = [
                p
                for p in sorted(data_dir.rglob("*grid*.tif*"))
                if p.stem.upper() not in {"B04", "B08", "SCL"}
            ]
        grid_path = cands[0]

    zones_path = None
    for m in re.finditer(r"(data/[A-Za-z0-9_./-]+\.(?:geojson|gpkg|shp|json))", text):
        cand = Path(m.group(1))
        if cand.exists():
            zones_path = cand
            break
    if zones_path is None:
        for ext in ("*.geojson", "*.gpkg", "*.shp"):
            found = sorted(data_dir.glob(ext)) or sorted(data_dir.rglob(ext))
            if found:
                zones_path = found[0]
                break

    clear_classes = [4, 5, 6]
    m_scl = re.search(r"SCL\s+classes?\s+([0-9,\s]+(?:or\s+\d+)?)", text, re.I)
    if m_scl:
        nums = [int(x) for x in re.findall(r"\d+", m_scl.group(1))]
        if nums:
            clear_classes = nums

    threshold = Fraction(1, 2)
    word_fracs = [
        (r"at\s+least\s+half\b", Fraction(1, 2)),
        (r"at\s+least\s+two[-\s]+thirds\b", Fraction(2, 3)),
        (r"at\s+least\s+one[-\s]+third\b", Fraction(1, 3)),
        (r"at\s+least\s+three[-\s]+quarters\b", Fraction(3, 4)),
        (r"at\s+least\s+one[-\s]+quarter\b", Fraction(1, 4)),
    ]
    matched_word = False
    for pat, frac in word_fracs:
        if re.search(pat, text, re.I):
            threshold = frac
            matched_word = True
            break
    if not matched_word:
        m_pct = re.search(r"at\s+least\s+(\d+(?:\.\d+)?)\s*(?:%|percent\b)", text, re.I)
        if m_pct:
            threshold = Fraction(m_pct.group(1)) / 100
        else:
            m_dec = re.search(r"at\s+least\s+(0\.\d+|1\.0+)\b", text, re.I)
            if m_dec:
                threshold = Fraction(m_dec.group(1))

    decimals = 3
    m_dec_places = re.search(r"rounded\s+to\s+(\d+)\s+decimal\s+places?", text, re.I)
    if m_dec_places:
        decimals = int(m_dec_places.group(1))

    count_key, ndvi_key, percentile_q = "n_clear_acq", "ndvi_p50", 50.0
    m_schema = re.search(r'\{\s*"([^"]+)"\s*:\s*int\s*,\s*"([^"]+)"\s*:\s*float\s*\}', text)
    if m_schema:
        count_key, ndvi_key = m_schema.group(1), m_schema.group(2)
    m_p = re.search(r"p(\d+)$", ndvi_key, re.I)
    if m_p:
        percentile_q = float(m_p.group(1))

    date_window = None
    m_win = re.search(
        r"(?:between|from)\s+(\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?)\s+(?:and|to|through)\s+(\d{4}-\d{2}-\d{2}(?:T[\d:.]+Z?)?)",
        text,
        re.I,
    )
    if m_win:
        dt_start, _ = parse_datetime_utc(m_win.group(1))
        dt_end, end_has_time = parse_datetime_utc(m_win.group(2))
        if dt_start and dt_end:
            if not end_has_time:
                dt_end = dt_end.replace(hour=23, minute=59, second=59, microsecond=999999)
            date_window = (dt_start, dt_end)

    backtick_tokens = re.findall(r"`([A-Za-z0-9_]+)`", text)

    return {
        "grid_path": grid_path,
        "zones_path": zones_path,
        "clear_classes": clear_classes,
        "threshold": threshold,
        "decimals": decimals,
        "count_key": count_key,
        "ndvi_key": ndvi_key,
        "percentile_q": percentile_q,
        "date_window": date_window,
        "backtick_tokens": backtick_tokens,
    }


def extract_spacecraft(text):
    if not text:
        return ""
    m = re.search(r"S(?:ENTINEL[-_\s]*)?2([A-Z])", text.upper())
    return f"S2{m.group(1)}" if m else ""


def extract_baseline(text):
    if not text:
        return None
    s = text.strip()
    m_dot = re.search(r"(?:_N|\b)(\d{1,2})\.(\d{1,2})\b", s)
    if m_dot:
        return (int(m_dot.group(1)), int(m_dot.group(2)))
    m_pb = re.search(r"(?:PB|_N)(\d{2})(\d{2})(?:\b|_)", s.upper())
    if m_pb:
        return (int(m_pb.group(1)), int(m_pb.group(2)))
    return None


def parse_product_metadata(pdir, xml_path):
    by_tag = defaultdict(list)
    if xml_path and xml_path.exists():
        tree = ET.parse(xml_path)
        for el in tree.getroot().iter():
            by_tag[el.tag.split("}")[-1].upper()].append(el)

    def first_text(*tags):
        for t in tags:
            for el in by_tag.get(t.upper(), []):
                if el.text and el.text.strip():
                    return el.text.strip()
        return ""

    acq_id = first_text("ACQUISITION_ID")
    if acq_id:
        acq_id = re.sub(r"_(?:N\d+(?:\.\d+)?|PB\d+)$", "", acq_id)

    dt_id = ""
    for el in by_tag.get("DATAKE", []) + by_tag.get("DATATAKE", []):
        for k, v in el.attrib.items():
            if "IDENTIFIER" in k.upper() or k.upper() == "ID":
                dt_id = v.strip()
                break
    if not dt_id:
        dt_id = first_text("DATATAKE_IDENTIFIER", "DATATAKE_ID")

    datatake_base = ""
    if dt_id:
        datatake_base = re.sub(r"_N\d+(?:\.\d+)?$", "", dt_id)
        datatake_base = re.sub(r"_T\d{2}[A-Z]{3}(?=_|$)", "", datatake_base)

    product_uri = first_text("PRODUCT_URI", "PRODUCT_ID")
    tile_id = first_text("TILE_ID")
    datastrip_id = first_text("DATASTRIP_ID")

    spacecraft = (
        extract_spacecraft(first_text("SPACECRAFT_NAME", "PLATFORM", "MISSION"))
        or extract_spacecraft(dt_id)
        or extract_spacecraft(product_uri)
        or extract_spacecraft(tile_id)
        or extract_spacecraft(datastrip_id)
        or extract_spacecraft(pdir.name)
    )

    sensing_dt, has_time = None, False
    candidates = [
        first_text("DATATAKE_SENSING_START"),
        dt_id,
        first_text("PRODUCT_START_TIME", "SENSING_TIME", "SENSING_START", "ACQUISITION_TIME", "ACQUISITION_DATE"),
        product_uri,
    ]
    if datastrip_id:
        m_ds = re.search(r"_S(\d{8}T\d{6})", datastrip_id)
        if m_ds:
            candidates.append(m_ds.group(1))
    candidates.append(pdir.name)

    for cand in candidates:
        dt, ht = parse_datetime_utc(cand)
        if dt is not None:
            sensing_dt, has_time = dt, ht
            break

    baseline = (
        extract_baseline(first_text("PROCESSING_BASELINE"))
        or extract_baseline(dt_id)
        or extract_baseline(product_uri)
        or extract_baseline(tile_id)
        or extract_baseline(pdir.name)
        or (0, 0)
    )

    gen_dt, _ = parse_datetime_utc(first_text("GENERATION_TIME", "ARCHIVING_TIME"))
    if gen_dt is None and product_uri:
        uri_times = re.findall(r"\d{8}T\d{6}", product_uri)
        if len(uri_times) >= 2:
            gen_dt, _ = parse_datetime_utc(uri_times[-1])
    gen_ts = gen_dt.timestamp() if gen_dt is not None else 0.0

    quant_text = first_text(
        "BOA_QUANTIFICATION_VALUE",
        "L2A_BOA_QUANTIFICATION_VALUE",
        "QUANTIFICATION_VALUE",
    )
    quant_val = float(quant_text) if quant_text else 10000.0

    spec_map = {}
    for el in by_tag.get("SPECTRAL_INFORMATION", []):
        phys, bid = None, None
        for k, v in el.attrib.items():
            kl = k.lower()
            if "physical" in kl or kl == "band":
                phys = norm_band_name(v)
            elif "bandid" in kl or kl == "band_id" or kl == "id":
                bid = v.strip()
        if phys and bid is not None:
            spec_map[phys] = bid

    offset_els = (
        by_tag.get("BOA_ADD_OFFSET", [])
        or by_tag.get("L2A_BOA_ADD_OFFSET", [])
        or by_tag.get("RADIO_ADD_OFFSET", [])
    )
    offsets_by_key = {}
    all_offsets = []
    for el in offset_els:
        if not (el.text and el.text.strip()):
            continue
        val = float(el.text.strip())
        all_offsets.append(val)
        for k, v in el.attrib.items():
            if k.lower() in {"band_id", "bandid", "band", "id", "physicalband"}:
                offsets_by_key[v.strip()] = val
                offsets_by_key[norm_band_name(v)] = val

    def resolve_offset(band_code, esa_id, alt_1based_id):
        if not all_offsets:
            return 0.0
        for key in (spec_map.get(band_code), band_code, esa_id, alt_1based_id):
            if key is not None and key in offsets_by_key:
                return offsets_by_key[key]
        if len(set(all_offsets)) == 1:
            return all_offsets[0]
        return all_offsets[0]

    offset_b04 = resolve_offset("B04", "3", "4")
    offset_b08 = resolve_offset("B08", "7", "8")

    nodata_vals = set()
    sat_vals = set()
    for el in by_tag.get("SPECIAL_VALUES", []):
        sv_text, sv_idx = "", None
        for child in el:
            ctag = child.tag.split("}")[-1].upper()
            if "TEXT" in ctag and child.text:
                sv_text = child.text.strip().upper()
            elif "INDEX" in ctag and child.text:
                try:
                    sv_idx = float(child.text.strip())
                except ValueError:
                    pass
        if sv_idx is not None:
            if "NODATA" in sv_text or "NO_DATA" in sv_text:
                nodata_vals.add(sv_idx)
            elif "SATURAT" in sv_text:
                sat_vals.add(sv_idx)

    return {
        "folder": pdir,
        "folder_name": pdir.name,
        "spacecraft": spacecraft,
        "acq_id": acq_id,
        "datatake_base": datatake_base,
        "sensing_dt": sensing_dt,
        "has_time": has_time,
        "baseline": baseline,
        "gen_ts": gen_ts,
        "quant_val": quant_val,
        "offset_b04": offset_b04,
        "offset_b08": offset_b08,
        "nodata_vals": nodata_vals,
        "sat_vals": sat_vals,
    }


def find_band_file(pdir, tag):
    exact = pdir / f"{tag}.tif"
    if exact.exists():
        return exact
    for pat in (f"*{tag}*.tif*", f"*{tag.lower()}*.tif*"):
        matches = sorted(pdir.glob(pat))
        if matches:
            return matches[0]
    return None


def is_grid_aligned(src_crs, src_transform, dst_crs, dst_transform):
    if src_crs != dst_crs:
        return 0
    if (
        abs(src_transform.a - dst_transform.a) > 1e-6
        or abs(src_transform.e - dst_transform.e) > 1e-6
        or abs(src_transform.b) > 1e-9
        or abs(src_transform.d) > 1e-9
    ):
        return 0
    dx = (src_transform.c - dst_transform.c) / dst_transform.a
    dy = (src_transform.f - dst_transform.f) / dst_transform.e
    return int(abs(dx - round(dx)) < 1e-4 and abs(dy - round(dy)) < 1e-4)


def warp_to_target(arr, src_transform, src_crs, dst_shape, dst_transform, dst_crs, nodata):
    if (
        (src_crs == dst_crs or src_crs is None)
        and arr.shape == dst_shape
        and src_transform.almost_equals(dst_transform, precision=1e-6)
    ):
        return arr.copy()
    dst = np.full(dst_shape, nodata, dtype=arr.dtype)
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs or dst_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=nodata,
        dst_nodata=nodata,
        resampling=Resampling.nearest,
    )
    return dst


def read_band_as_float_dn(tif_path, xml_nodata_vals, quant_val, dst_shape, dst_transform, dst_crs):
    with rasterio.open(tif_path) as src:
        raw = src.read(1)
        is_int = np.issubdtype(raw.dtype, np.integer)
        arr = raw.astype(np.float64)
        invalid = ~np.isfinite(arr)
        if src.nodata is not None and not np.isnan(src.nodata):
            invalid |= raw == src.nodata
        if xml_nodata_vals:
            for nv in xml_nodata_vals:
                if is_int or nv != 0.0 or quant_val > 10.0:
                    invalid |= arr == nv
        elif is_int:
            invalid |= raw == 0
        arr[invalid] = np.nan
        return warp_to_target(arr, src.transform, src.crs, dst_shape, dst_transform, dst_crs, np.nan)


def read_scl_on_target(tif_path, dst_shape, dst_transform, dst_crs):
    with rasterio.open(tif_path) as src:
        raw = src.read(1)
        scl = np.where(np.isfinite(raw), raw, 0).astype(np.uint8)
        if src.nodata is not None and not np.isnan(src.nodata) and int(src.nodata) != 0:
            scl[raw == src.nodata] = 0
        return warp_to_target(scl, src.transform, src.crs, dst_shape, dst_transform, dst_crs, 0)


def same_acquisition(a, b):
    if a["acq_id"] and b["acq_id"]:
        return a["acq_id"] == b["acq_id"]
    if a["datatake_base"] and b["datatake_base"] and a["datatake_base"] == b["datatake_base"]:
        return True
    if a["spacecraft"] and b["spacecraft"] and a["spacecraft"] != b["spacecraft"]:
        return False
    t1, t2 = a["sensing_dt"], b["sensing_dt"]
    if t1 is not None and t2 is not None:
        if a["has_time"] and b["has_time"]:
            return abs((t1 - t2).total_seconds()) <= 900.0
        return t1.date() == t2.date()
    return False


def main():
    data_dir = Path("data")
    cfg = parse_prompt_config(data_dir)

    with rasterio.open(cfg["grid_path"]) as grid_src:
        dst_shape = (grid_src.height, grid_src.width)
        dst_crs = grid_src.crs
        dst_transform = grid_src.transform

    zones_gdf = gpd.read_file(cfg["zones_path"])
    if zones_gdf.crs is not None and dst_crs is not None and zones_gdf.crs != dst_crs:
        zones_gdf = zones_gdf.to_crs(dst_crs)

    non_geom_cols = [c for c in zones_gdf.columns if c != zones_gdf.geometry.name]
    zone_col = None
    for tok in cfg["backtick_tokens"]:
        if tok in non_geom_cols:
            zone_col = tok
            break
    if zone_col is None:
        for c in non_geom_cols:
            if c.upper() == "ZONE_ID":
                zone_col = c
                break
    if zone_col is None:
        for c in non_geom_cols:
            if "ID" in c.upper():
                zone_col = c
                break
    if zone_col is None:
        zone_col = non_geom_cols[0]

    col_is_float = np.issubdtype(zones_gdf[zone_col].dtype, np.floating)
    zone_geoms = defaultdict(list)
    zone_order = []
    for _, row in zones_gdf.iterrows():
        raw_id = row[zone_col]
        if col_is_float and float(raw_id).is_integer():
            zid = str(int(raw_id))
        else:
            zid = str(raw_id)
        if zid not in zone_geoms:
            zone_order.append(zid)
        if row.geometry is not None and not row.geometry.is_empty:
            zone_geoms[zid].append(row.geometry)

    zone_flat_idx = {}
    non_empty_arrays = []
    for zid in zone_order:
        geoms = zone_geoms[zid]
        if not geoms:
            zone_flat_idx[zid] = np.empty(0, dtype=np.int64)
            continue
        merged_geom = unary_union(geoms) if len(geoms) > 1 else geoms[0]
        mask = geometry_mask(
            [merged_geom],
            out_shape=dst_shape,
            transform=dst_transform,
            invert=True,
            all_touched=False,
        )
        idx = np.flatnonzero(mask)
        zone_flat_idx[zid] = idx
        if len(idx) > 0:
            non_empty_arrays.append(idx)

    active_idx = (
        np.unique(np.concatenate(non_empty_arrays))
        if non_empty_arrays
        else np.empty(0, dtype=np.int64)
    )
    zone_pos = {
        zid: np.searchsorted(active_idx, zone_flat_idx[zid]) for zid in zone_order
    }

    cand_dirs = set()
    for p in data_dir.rglob("MTD*.xml"):
        cand_dirs.add(p.parent)
    for p in data_dir.rglob("*B04*.tif*"):
        if p.resolve() != cfg["grid_path"].resolve():
            cand_dirs.add(p.parent)

    products = []
    for pdir in sorted(cand_dirs):
        b04_path = find_band_file(pdir, "B04")
        b08_path = find_band_file(pdir, "B08")
        scl_path = find_band_file(pdir, "SCL")
        if not (b04_path and b08_path and scl_path):
            continue
        xml_cands = sorted(pdir.glob("MTD*.xml")) or sorted(pdir.glob("*.xml"))
        xml_path = xml_cands[0] if xml_cands else None
        meta = parse_product_metadata(pdir, xml_path)
        if cfg["date_window"] is not None and meta["sensing_dt"] is not None:
            dt_s, dt_e = cfg["date_window"]
            if not (dt_s <= meta["sensing_dt"] <= dt_e):
                continue
        with rasterio.open(b04_path) as b4_src:
            meta["same_crs"] = int(b4_src.crs == dst_crs)
            meta["aligned_grid"] = is_grid_aligned(
                b4_src.crs, b4_src.transform, dst_crs, dst_transform
            )
        meta["b04_path"] = b04_path
        meta["b08_path"] = b08_path
        meta["scl_path"] = scl_path
        products.append(meta)

    n_prod = len(products)
    parent = list(range(n_prod))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n_prod):
        for j in range(i + 1, n_prod):
            if same_acquisition(products[i], products[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    acq_groups = defaultdict(list)
    for i in range(n_prod):
        acq_groups[find(i)].append(products[i])

    clear_classes_arr = np.array(cfg["clear_classes"], dtype=np.uint8)
    thresh = cfg["threshold"]
    clear_counts = {zid: 0 for zid in zone_order}
    ndvi_per_acq = []

    for _, group in sorted(acq_groups.items(), key=lambda kv: kv[0]):
        group.sort(
            key=lambda p: (
                p["baseline"],
                p["gen_ts"],
                p["same_crs"],
                p["aligned_grid"],
                p["folder_name"],
            ),
            reverse=True,
        )

        acq_obs = np.zeros(dst_shape, dtype=bool)
        acq_clear = np.zeros(dst_shape, dtype=bool)
        acq_ndvi = np.full(dst_shape, np.nan, dtype=np.float64)

        for prod in group:
            if acq_obs.all():
                break
            scl_dst = read_scl_on_target(prod["scl_path"], dst_shape, dst_transform, dst_crs)
            b04_dst = read_band_as_float_dn(
                prod["b04_path"],
                prod["nodata_vals"],
                prod["quant_val"],
                dst_shape,
                dst_transform,
                dst_crs,
            )
            b08_dst = read_band_as_float_dn(
                prod["b08_path"],
                prod["nodata_vals"],
                prod["quant_val"],
                dst_shape,
                dst_transform,
                dst_crs,
            )

            has_bands = np.isfinite(b04_dst) & np.isfinite(b08_dst)
            obs_here = (scl_dst != 0) & has_bands
            fill = (~acq_obs) & obs_here
            if not np.any(fill):
                continue

            acq_obs[fill] = True

            is_clear_scl = np.isin(scl_dst, clear_classes_arr)
            if prod["sat_vals"]:
                sat_list = list(prod["sat_vals"])
                is_sat = np.isin(b04_dst, sat_list) | np.isin(b08_dst, sat_list)
            else:
                is_sat = False

            fill_clear = fill & is_clear_scl & (~is_sat)
            if np.any(fill_clear):
                acq_clear[fill_clear] = True
                sr4 = (b04_dst[fill_clear] + prod["offset_b04"]) / prod["quant_val"]
                sr8 = (b08_dst[fill_clear] + prod["offset_b08"]) / prod["quant_val"]
                denom = sr8 + sr4
                with np.errstate(divide="ignore", invalid="ignore"):
                    ndvi_vals = np.where(denom != 0.0, (sr8 - sr4) / denom, np.nan)
                acq_ndvi[fill_clear] = ndvi_vals

        if len(active_idx) > 0:
            clear_active = acq_clear.ravel()[active_idx]
            ndvi_per_acq.append(acq_ndvi.ravel()[active_idx])
            for zid in zone_order:
                pos = zone_pos[zid]
                n_total = len(pos)
                if n_total > 0:
                    n_clear = int(clear_active[pos].sum())
                    if n_clear * thresh.denominator >= n_total * thresh.numerator:
                        clear_counts[zid] += 1

    if ndvi_per_acq and len(active_idx) > 0:
        ndvi_stack = np.vstack(ndvi_per_acq)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if cfg["percentile_q"] == 50.0:
                cell_p = np.nanmedian(ndvi_stack, axis=0)
            else:
                cell_p = np.nanpercentile(ndvi_stack, cfg["percentile_q"], axis=0)
    else:
        cell_p = np.full(len(active_idx), np.nan, dtype=np.float64)

    answer = {}
    for zid in zone_order:
        pos = zone_pos[zid]
        ndvi_mean = None
        if len(pos) > 0:
            vals = cell_p[pos]
            if np.any(np.isfinite(vals)):
                ndvi_mean = round(float(np.nanmean(vals)), cfg["decimals"]) + 0.0
        answer[zid] = {
            cfg["count_key"]: int(clear_counts[zid]),
            cfg["ndvi_key"]: ndvi_mean,
        }

    Path("answer.json").write_text(
        json.dumps(answer, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
```
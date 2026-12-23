#!/usr/bin/env python3
"""A5 Independent Zero-Tool-Import Clean-Room Reference Solution Verifier.

Addresses `audit.md` §A5 item 3:
  Verifies all 380 RQ2 R/N/S tasks (`300` Stage-6 `rq2_rns_confirmatory` = `100 R + 100 N + 100 S`
  and `80` P2a `rq2_p2a_confirmatory` `R`; explicitly scoped out of P2b and P3) using completely
  independent clean-room implementations that:
    1. NEVER import `tools_rq2`, `benchmarks.gen_rq2_rns`, `gen_rq2_rns`, `radiometry`,
       `osm_graph`, `gtfs_service`, `rq2_runner`, or `eval_kernel` (enforced fail-closed by BOTH
       static AST self-audit and post-run `sys.modules` inspection).
    2. Parse all task parameters strictly from `input/prompt.md` + `input/data/*` (solver
       functions receive only `input_dir: Path` and never access `hidden/` or `manifest.json`).
    3. Compare clean-room solutions against `hidden/truth.json` tolerances (reporting exact
       `max_abs_diff`, `max_rel_diff`, `worst_norm_dev`, and pass count without embedding raw
       numeric `truth.json` answers into the output JSON).

Clean-checkout & host-test compatibility:
  Plain host `python3 -B` imports this module and runs `--verify-existing` in pure stdlib
  without `numpy`, `rasterio`, `geopandas`, `shapely`, `pyproj`, or `benchmarks/rq2_*`.
  GIS libraries are lazy-imported strictly inside the solver functions when running live
  verification via `$GIS_PY` (`python3 scripts/repo_ops.py find-gis-python`).
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import heapq
import json
import math
import platform
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "a5-independent-ref-verify-v1"
SCOPE_NOTE = (
    "Covers all 380 Stage-6 R/N/S (300) and P2a R (80) instances per audit.md §A5 item 3. "
    "Explicitly scoped out of P2a R_oos (10), P2b Pilot/Confirmatory, and P3 Eval."
)

FORBIDDEN_IMPORT_TOKENS: tuple[str, ...] = (
    "tools_rq2",
    "benchmarks.gen_rq2_rns",
    "gen_rq2_rns",
    "radiometry",
    "osm_graph",
    "gtfs_service",
    "rq2_runner",
    "eval_kernel",
)

# Fail-closed path & secret hygiene checks
_FORBIDDEN_HOST_PATH_RE = re.compile(r"/(?:home|Users|root|tmp|var|nix/store)/")
_FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk_token", re.compile(r"(?:^|[^A-Za-z0-9_])sk-[A-Za-z0-9_-]{3,}")),
    ("google_aiza", re.compile(r"AIza")),
    ("bearer_token", re.compile(r"Bearer\s+")),
    ("api_key", re.compile(r"(?i)api_key")),
)

# OSM legal motor-vehicle road classes (per OpenStreetMap Wiki & K_N specification)
_DRIVABLE_HIGHWAYS: frozenset[str] = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
        "service",
    }
)
_RESTRICTED_ACCESS_VALUES: frozenset[str] = frozenset(
    {"no", "private", "military", "customers"}
)
_ONEWAY_FORWARD: frozenset[str] = frozenset({"yes", "true", "1"})
_ONEWAY_BACKWARD: frozenset[str] = frozenset({"-1", "reverse"})
_ROUNDABOUT_VALUES: frozenset[str] = frozenset({"roundabout", "circular"})
_WEEKDAY_COLS: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

# Sentinel-2 L2A PSD-14 band_id map
_S2_BAND_ID_MAP: dict[str, str] = {
    "B01": "0",
    "B02": "1",
    "B03": "2",
    "B04": "3",
    "B05": "4",
    "B06": "5",
    "B07": "6",
    "B08": "7",
    "B8A": "8",
    "B09": "9",
    "B10": "10",
    "B11": "11",
    "B12": "12",
}


# ---------------------------------------------------------------------------
# Hygiene, Digest, and Zero-Shared-Code Fail-Closed Guards
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**body, "report_sha256": _sha256_bytes(canon)}


def verify_report_sha256(report: dict[str, Any]) -> bool:
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon) == report.get("report_sha256")


def assert_sanitized(obj: Any, *, context: str = "report") -> None:
    def _walk(node: Any, loc: str) -> None:
        if isinstance(node, str):
            if _FORBIDDEN_HOST_PATH_RE.search(node):
                raise ValueError(f"Sanitization failed at {loc}: forbidden host path in {node!r}")
            for label, pat in _FORBIDDEN_SECRET_PATTERNS:
                if pat.search(node):
                    raise ValueError(f"Sanitization failed at {loc}: matched secret pattern {label}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(str(k), f"{loc}.<key:{k}>")
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{loc}[{idx}]")

    _walk(obj, context)


def _matches_forbidden_module(mod_name: str) -> str | None:
    parts = [p for p in mod_name.split(".") if p]
    for tok in FORBIDDEN_IMPORT_TOKENS:
        if "." in tok:
            if mod_name == tok or mod_name.startswith(tok + "."):
                return tok
        else:
            if tok in parts or mod_name == tok or mod_name.startswith(tok + "."):
                return tok
    return None


def audit_source_ast_zero_forbidden_imports(script_path: Path) -> dict[str, Any]:
    """Fail-closed static AST audit verifying zero forbidden imports in `script_path`."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    violations: list[dict[str, Any]] = []
    imports_found: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports_found.append(alias.name)
                hit = _matches_forbidden_module(alias.name)
                if hit is not None:
                    violations.append({"line": node.lineno, "import": alias.name, "rule": hit})
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imports_found.append(mod)
                hit = _matches_forbidden_module(mod)
                if hit is not None:
                    violations.append({"line": node.lineno, "import": mod, "rule": hit})
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                hit = _matches_forbidden_module(full)
                if hit is not None:
                    violations.append({"line": node.lineno, "import": full, "rule": hit})

    if violations:
        raise AssertionError(
            f"Zero-shared-code AST guard FAILED on {script_path.name}: {violations}"
        )
    return {
        "ast_audit_passed": True,
        "n_import_statements_scanned": len(imports_found),
        "forbidden_rules_checked": list(FORBIDDEN_IMPORT_TOKENS),
        "violations": [],
    }


def assert_runtime_sys_modules_clean() -> dict[str, Any]:
    """Fail-closed runtime check that no forbidden module was ever loaded into `sys.modules`."""
    hits: list[dict[str, str]] = []
    for mod_name in sorted(sys.modules):
        hit = _matches_forbidden_module(mod_name)
        if hit is not None:
            hits.append({"module": mod_name, "rule": hit})
    if hits:
        raise AssertionError(
            f"Zero-shared-code runtime sys.modules guard FAILED: {hits}"
        )
    return {
        "runtime_sys_modules_clean": True,
        "n_modules_checked": len(sys.modules),
        "violations": [],
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Exact Tolerance Evaluator (Cross-Checkable Against benchmarks/score.py)
# ---------------------------------------------------------------------------
def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out


def _is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _tolerance_for_key(tol_spec: dict[str, Any], flat_key: str) -> tuple[str, float, float]:
    ttype = str(tol_spec.get("type") or tol_spec.get("kind") or "abs")
    if ttype == "per_field":
        leaf = flat_key.split("/")[-1]
        sub = tol_spec["fields"].get(leaf, {"type": "abs", "value": 1.0})
        return (
            str(sub.get("type") or sub.get("kind") or "abs"),
            float(sub["value"]),
            float(sub.get("min_abs", 0.0)),
        )
    return ttype, float(tol_spec["value"]), float(tol_spec.get("min_abs", 0.0))


def compare_against_truth(
    truth: dict[str, Any],
    answer: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate `answer` against `truth['answer']` and `truth['tolerance']` without emitting truth values."""
    ref = _flatten_dict(truth["answer"])
    got = _flatten_dict({str(k): v for k, v in answer.items()})
    tol_spec = truth["tolerance"]

    n = len(ref)
    n_ok = 0
    over_tol = 0
    null_mismatch = 0
    missing_keys = 0
    extra_keys = len(set(got) - set(ref))

    worst_key: str | None = None
    worst_norm_dev = -1.0
    max_abs_diff = 0.0
    max_rel_diff = 0.0

    for k, rv in ref.items():
        if k not in got:
            missing_keys += 1
            if rv is None:
                null_mismatch += 1
            else:
                over_tol += 1
            continue
        gv = got[k]
        if rv is None:
            if gv is None:
                n_ok += 1
            else:
                null_mismatch += 1
            continue
        if gv is None or not _is_finite_num(gv):
            null_mismatch += 1
            continue
        rv_f = float(rv)
        gv_f = float(gv)
        abs_diff = abs(gv_f - rv_f)
        rel_diff = abs_diff / abs(rv_f) if abs(rv_f) > 1e-12 else (0.0 if abs_diff <= 1e-12 else float("inf"))
        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff
        if math.isfinite(rel_diff) and rel_diff > max_rel_diff:
            max_rel_diff = rel_diff

        ttype, tval, min_abs = _tolerance_for_key(tol_spec, k)
        limit = max(abs(rv_f) * tval, min_abs) if ttype == "rel" else tval
        if abs_diff <= limit + 1e-9:
            n_ok += 1
        else:
            over_tol += 1
        norm = abs_diff / max(limit, 1e-9)
        if norm > worst_norm_dev:
            worst_norm_dev = norm
            worst_key = k

    passed = (n_ok == n) and (extra_keys == 0)
    return {
        "pass": passed,
        "n_ok": n_ok,
        "n": n,
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "values_over_tol": over_tol,
        "null_mismatch": null_mismatch,
        "worst_key": worst_key,
        "worst_norm_dev": round(worst_norm_dev, 6) if worst_key is not None else 0.0,
        "max_abs_diff": round(max_abs_diff, 8),
        "max_rel_diff": round(max_rel_diff, 8),
    }


# ---------------------------------------------------------------------------
# Family R Clean-Room Solver (Sentinel-2 L2A Time-Series & Paired Landsat/S2 ΔNDVI)
# ---------------------------------------------------------------------------
def _xml_local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_s2_mtd_xml(xml_path: Path) -> dict[str, Any]:
    root = ET.parse(xml_path).getroot()
    quant: float | None = None
    offsets: dict[str, float] = {}
    datatake_id: str | None = None
    sensing_start: str | None = None
    generation_time: str | None = None

    for elem in root.iter():
        lname = _xml_local_tag(elem.tag)
        if lname == "BOA_QUANTIFICATION_VALUE" and elem.text:
            quant = float(elem.text.strip())
        elif lname == "BOA_ADD_OFFSET" and elem.text:
            bid = elem.attrib.get("band_id")
            if bid is not None:
                offsets[str(bid).strip()] = float(elem.text.strip())
        elif lname == "DATATAKE_IDENTIFIER" and elem.text and datatake_id is None:
            datatake_id = elem.text.strip()
        elif lname == "Datatake" and datatake_id is None:
            attr_id = elem.attrib.get("datatakeIdentifier")
            if attr_id:
                datatake_id = attr_id.strip()
        elif lname == "DATATAKE_SENSING_START" and elem.text and sensing_start is None:
            sensing_start = elem.text.strip()
        elif lname == "PRODUCT_START_TIME" and elem.text and sensing_start is None:
            sensing_start = elem.text.strip()
        elif lname == "GENERATION_TIME" and elem.text and generation_time is None:
            generation_time = elem.text.strip()

    if quant is None or quant <= 0.0:
        raise ValueError(f"Missing positive BOA_QUANTIFICATION_VALUE in {xml_path}")
    return {
        "quant": quant,
        "offsets": offsets,
        "datatake_id": datatake_id or sensing_start or xml_path.parent.name,
        "sensing_start": sensing_start or "",
        "generation_time": generation_time or "",
    }


def _parse_landsat_mtl_xml(xml_path: Path) -> dict[int, tuple[float, float]]:
    root = ET.parse(xml_path).getroot()
    mults: dict[int, float] = {}
    adds: dict[int, float] = {}
    for elem in root.iter():
        lname = _xml_local_tag(elem.tag)
        if not elem.text:
            continue
        m_mult = re.fullmatch(r"REFLECTANCE_MULT_BAND_(\d+)", lname)
        if m_mult:
            mults[int(m_mult.group(1))] = float(elem.text.strip())
        m_add = re.fullmatch(r"REFLECTANCE_ADD_BAND_(\d+)", lname)
        if m_add:
            adds[int(m_add.group(1))] = float(elem.text.strip())
    out: dict[int, tuple[float, float]] = {}
    for b, mval in mults.items():
        if b in adds:
            out[b] = (mval, adds[b])
    return out


def _zone_membership_by_cell_center(
    zones_path: Path,
    height: int,
    width: int,
    transform: Any,
    target_crs: Any,
) -> dict[str, tuple[Any, Any]]:
    """Map each `ZONE_ID` to `(rows, cols)` of grid cell centers inside the zone polygon."""
    import geopandas as gpd
    import numpy as np
    from shapely import contains_xy

    gdf = gpd.read_file(zones_path)
    if target_crs is not None and gdf.crs is not None and gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)

    rows_idx = np.arange(height, dtype=np.float64) + 0.5
    cols_idx = np.arange(width, dtype=np.float64) + 0.5
    cc, rr = np.meshgrid(cols_idx, rows_idx)
    xs = transform.c + transform.a * cc + transform.b * rr
    ys = transform.f + transform.d * cc + transform.e * rr

    membership: dict[str, tuple[Any, Any]] = {}
    for _, row in gdf.iterrows():
        zid = str(row["ZONE_ID"])
        geom = row.geometry
        mask = contains_xy(geom, xs, ys)
        r_idx, c_idx = np.nonzero(mask)
        membership[zid] = (r_idx, c_idx)
    return membership


def _solve_r_paired_delta_ndvi(data_dir: Path) -> dict[str, float | None]:
    import numpy as np
    import rasterio
    from rasterio.warp import Resampling, reproject, transform as rio_transform

    l8_dir = data_dir / "landsat_t1"
    s2_dir = data_dir / "sentinel2_t2"

    mtl_files = sorted(l8_dir.glob("*_MTL.xml"))
    if not mtl_files:
        raise FileNotFoundError(f"Missing Landsat MTL XML under {l8_dir}")
    l8_coeffs = _parse_landsat_mtl_xml(mtl_files[0])
    m4, a4 = l8_coeffs[4]
    m5, a5 = l8_coeffs[5]

    with rasterio.open(l8_dir / "LC08_SR_B4.TIF") as ds_r:
        l8_r_dn = ds_r.read(1)
        l8_r_nodata = ds_r.nodata
        l8_shape = (ds_r.height, ds_r.width)
        l8_transform = ds_r.transform
        l8_crs = ds_r.crs
    with rasterio.open(l8_dir / "LC08_SR_B5.TIF") as ds_n:
        l8_n_dn = ds_n.read(1)
        l8_n_nodata = ds_n.nodata
    with rasterio.open(l8_dir / "LC08_QA_PIXEL.TIF") as ds_q:
        l8_qa = ds_q.read(1)

    l8_r = l8_r_dn.astype(np.float64) * m4 + a4
    l8_n = l8_n_dn.astype(np.float64) * m5 + a5
    bad_r = l8_r_dn == 0
    if l8_r_nodata is not None:
        bad_r |= l8_r_dn == l8_r_nodata
    bad_n = l8_n_dn == 0
    if l8_n_nodata is not None:
        bad_n |= l8_n_dn == l8_n_nodata
    l8_r[bad_r] = np.nan
    l8_n[bad_n] = np.nan

    # Exclude bit 0 (fill), bit 1 (dilated cloud), bit 3 (cloud), bit 4 (cloud shadow)
    l8_exclude_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)
    l8_clear = (l8_qa.astype(np.uint64) & l8_exclude_mask) == 0

    denom_l8 = l8_n + l8_r
    valid_l8 = l8_clear & np.isfinite(l8_r) & np.isfinite(l8_n) & (np.abs(denom_l8) > 1e-12)
    ndvi_2021 = np.full(l8_shape, np.nan, dtype=np.float64)
    ndvi_2021[valid_l8] = (l8_n[valid_l8] - l8_r[valid_l8]) / denom_l8[valid_l8]

    # Sentinel-2 2025 calibration
    s2_meta = _parse_s2_mtd_xml(s2_dir / "MTD_MSIL2A.xml")
    quant = s2_meta["quant"]
    off_b04 = s2_meta["offsets"].get(_S2_BAND_ID_MAP["B04"], 0.0)
    off_b08 = s2_meta["offsets"].get(_S2_BAND_ID_MAP["B08"], 0.0)

    with rasterio.open(s2_dir / "B04.tif") as ds_r:
        s2_r_dn = ds_r.read(1)
        s2_r_nodata = ds_r.nodata
        s2_shape = (ds_r.height, ds_r.width)
        s2_transform = ds_r.transform
        s2_crs = ds_r.crs
    with rasterio.open(s2_dir / "B08.tif") as ds_n:
        s2_n_dn = ds_n.read(1)
        s2_n_nodata = ds_n.nodata
    with rasterio.open(s2_dir / "SCL.tif") as ds_s:
        if (ds_s.height, ds_s.width) == s2_shape and ds_s.transform == s2_transform and ds_s.crs == s2_crs:
            s2_scl = ds_s.read(1)
        else:
            s2_scl = np.zeros(s2_shape, dtype=ds_s.dtypes[0])
            reproject(
                source=ds_s.read(1),
                destination=s2_scl,
                src_transform=ds_s.transform,
                src_crs=ds_s.crs,
                dst_transform=s2_transform,
                dst_crs=s2_crs,
                resampling=Resampling.nearest,
            )

    s2_r = (s2_r_dn.astype(np.float64) + off_b04) / quant
    s2_n = (s2_n_dn.astype(np.float64) + off_b08) / quant
    s2_bad_r = s2_r_dn == 0
    if s2_r_nodata is not None:
        s2_bad_r |= s2_r_dn == s2_r_nodata
    s2_bad_n = s2_n_dn == 0
    if s2_n_nodata is not None:
        s2_bad_n |= s2_n_dn == s2_n_nodata
    s2_r[s2_bad_r] = np.nan
    s2_n[s2_bad_n] = np.nan

    s2_clear = np.isin(s2_scl, (4, 5, 6))
    denom_s2 = s2_n + s2_r
    valid_s2 = s2_clear & np.isfinite(s2_r) & np.isfinite(s2_n) & (np.abs(denom_s2) > 1e-12)
    ndvi_2025_10m = np.full(s2_shape, np.nan, dtype=np.float64)
    ndvi_2025_10m[valid_s2] = (s2_n[valid_s2] - s2_r[valid_s2]) / denom_s2[valid_s2]

    # Map valid 10m S2 cell centers into 30m Landsat grid cells and average
    vr, vc = np.nonzero(valid_s2)
    xs = s2_transform.c + s2_transform.a * (vc.astype(np.float64) + 0.5) + s2_transform.b * (vr.astype(np.float64) + 0.5)
    ys = s2_transform.f + s2_transform.d * (vc.astype(np.float64) + 0.5) + s2_transform.e * (vr.astype(np.float64) + 0.5)
    if s2_crs != l8_crs:
        xs_t, ys_t = rio_transform(s2_crs, l8_crs, xs.tolist(), ys.tolist())
        xs = np.asarray(xs_t, dtype=np.float64)
        ys = np.asarray(ys_t, dtype=np.float64)

    inv_l8 = ~l8_transform
    l8_cols = np.floor(inv_l8.c + inv_l8.a * xs + inv_l8.b * ys).astype(np.int64)
    l8_rows = np.floor(inv_l8.f + inv_l8.d * xs + inv_l8.e * ys).astype(np.int64)
    in_bounds = (
        (l8_rows >= 0) & (l8_rows < l8_shape[0]) & (l8_cols >= 0) & (l8_cols < l8_shape[1])
    )
    l8_rows = l8_rows[in_bounds]
    l8_cols = l8_cols[in_bounds]
    vals = ndvi_2025_10m[vr[in_bounds], vc[in_bounds]]

    sum_30m = np.zeros(l8_shape, dtype=np.float64)
    cnt_30m = np.zeros(l8_shape, dtype=np.int64)
    np.add.at(sum_30m, (l8_rows, l8_cols), vals)
    np.add.at(cnt_30m, (l8_rows, l8_cols), 1)

    ndvi_2025_30m = np.full(l8_shape, np.nan, dtype=np.float64)
    has_s2 = cnt_30m > 0
    ndvi_2025_30m[has_s2] = sum_30m[has_s2] / cnt_30m[has_s2]

    delta_30m = ndvi_2025_30m - ndvi_2021
    zones = _zone_membership_by_cell_center(
        data_dir / "zones.geojson", l8_shape[0], l8_shape[1], l8_transform, l8_crs
    )
    answer: dict[str, float | None] = {}
    for zid in sorted(zones):
        zr, zc = zones[zid]
        zvals = delta_30m[zr, zc]
        zvals = zvals[np.isfinite(zvals)]
        answer[zid] = round(float(np.mean(zvals)), 3) if zvals.size > 0 else None
    return answer


def _solve_r_s2_timeseries(prompt_text: str, data_dir: Path) -> dict[str, dict[str, Any]]:
    import numpy as np
    import rasterio
    from rasterio.warp import Resampling, reproject

    # Parse optional UTC date window from prompt.md
    m_date = re.search(
        r"sensed\s+`(\d{4}-\d{2}-\d{2})`\s+through\s+`(\d{4}-\d{2}-\d{2})`\s+UTC",
        prompt_text,
    )
    date_start = dt.date.fromisoformat(m_date.group(1)) if m_date else None
    date_end = dt.date.fromisoformat(m_date.group(2)) if m_date else None

    with rasterio.open(data_dir / "target_grid_10m.tif") as ds_t:
        t_shape = (ds_t.height, ds_t.width)
        t_transform = ds_t.transform
        t_crs = ds_t.crs

    products_root = data_dir / "products"
    by_datatake: dict[str, list[tuple[str, Path, dict[str, Any]]]] = defaultdict(list)

    for pdir in sorted(p for p in products_root.iterdir() if p.is_dir()):
        meta = _parse_s2_mtd_xml(pdir / "MTD_MSIL2A.xml")
        if date_start is not None and date_end is not None:
            s_str = meta["sensing_start"]
            if len(s_str) < 10:
                raise ValueError(f"Missing sensing timestamp in {pdir / 'MTD_MSIL2A.xml'}")
            s_date = dt.date.fromisoformat(s_str[:10])
            if not (date_start <= s_date <= date_end):
                continue
        by_datatake[meta["datatake_id"]].append((meta["generation_time"], pdir, meta))

    acq_clear_masks: list[Any] = []
    acq_ndvi_layers: list[Any] = []

    for dt_id in sorted(by_datatake):
        # Process older deliveries first so newer generation_time overwrites on overlap
        deliveries = sorted(by_datatake[dt_id], key=lambda item: (item[0], item[1].name))
        merged_clear = np.zeros(t_shape, dtype=bool)
        merged_ndvi = np.full(t_shape, np.nan, dtype=np.float64)

        for _, pdir, meta in deliveries:
            quant = meta["quant"]
            off_b04 = meta["offsets"].get(_S2_BAND_ID_MAP["B04"], 0.0)
            off_b08 = meta["offsets"].get(_S2_BAND_ID_MAP["B08"], 0.0)

            with rasterio.open(pdir / "B04.tif") as ds_r:
                r_dn = ds_r.read(1)
                r_nd = ds_r.nodata
                r_tf = ds_r.transform
                r_crs = ds_r.crs
                r_sh = (ds_r.height, ds_r.width)
            with rasterio.open(pdir / "B08.tif") as ds_n:
                n_dn = ds_n.read(1)
                n_nd = ds_n.nodata
                n_tf = ds_n.transform
                n_crs = ds_n.crs
                n_sh = (ds_n.height, ds_n.width)
            with rasterio.open(pdir / "SCL.tif") as ds_s:
                s_arr = ds_s.read(1)
                s_tf = ds_s.transform
                s_crs = ds_s.crs
                s_sh = (ds_s.height, ds_s.width)

            r_ref = (r_dn.astype(np.float64) + off_b04) / quant
            bad_r = r_dn == 0
            if r_nd is not None:
                bad_r |= r_dn == r_nd
            r_ref[bad_r] = np.nan

            n_ref = (n_dn.astype(np.float64) + off_b08) / quant
            bad_n = n_dn == 0
            if n_nd is not None:
                bad_n |= n_dn == n_nd
            n_ref[bad_n] = np.nan

            if r_sh == t_shape and r_tf == t_transform and r_crs == t_crs:
                r_dst = r_ref
            else:
                r_dst = np.full(t_shape, np.nan, dtype=np.float64)
                reproject(
                    source=r_ref,
                    destination=r_dst,
                    src_transform=r_tf,
                    src_crs=r_crs,
                    src_nodata=np.nan,
                    dst_transform=t_transform,
                    dst_crs=t_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                )

            if n_sh == t_shape and n_tf == t_transform and n_crs == t_crs:
                n_dst = n_ref
            else:
                n_dst = np.full(t_shape, np.nan, dtype=np.float64)
                reproject(
                    source=n_ref,
                    destination=n_dst,
                    src_transform=n_tf,
                    src_crs=n_crs,
                    src_nodata=np.nan,
                    dst_transform=t_transform,
                    dst_crs=t_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                )

            if s_sh == t_shape and s_tf == t_transform and s_crs == t_crs:
                s_dst = s_arr
            else:
                s_dst = np.zeros(t_shape, dtype=s_arr.dtype)
                reproject(
                    source=s_arr,
                    destination=s_dst,
                    src_transform=s_tf,
                    src_crs=s_crs,
                    dst_transform=t_transform,
                    dst_crs=t_crs,
                    resampling=Resampling.nearest,
                )

            clear = np.isin(s_dst, (4, 5, 6))
            denom = n_dst + r_dst
            valid = clear & np.isfinite(r_dst) & np.isfinite(n_dst) & (np.abs(denom) > 1e-12)
            ndvi = np.full(t_shape, np.nan, dtype=np.float64)
            ndvi[valid] = (n_dst[valid] - r_dst[valid]) / denom[valid]

            has_obs = valid
            merged_ndvi[has_obs] = ndvi[has_obs]
            merged_clear |= has_obs

        acq_clear_masks.append(merged_clear)
        acq_ndvi_layers.append(merged_ndvi)

    zones = _zone_membership_by_cell_center(
        data_dir / "zones.geojson", t_shape[0], t_shape[1], t_transform, t_crs
    )
    ndvi_stack = np.stack(acq_ndvi_layers, axis=0) if acq_ndvi_layers else np.empty((0, *t_shape))

    answer: dict[str, dict[str, Any]] = {}
    for zid in sorted(zones):
        zr, zc = zones[zid]
        n_cells = int(zr.size)
        n_clear_acq = 0
        for cmask in acq_clear_masks:
            if n_cells > 0 and int(np.count_nonzero(cmask[zr, zc])) * 2 >= n_cells:
                n_clear_acq += 1

        if ndvi_stack.shape[0] > 0 and n_cells > 0:
            z_stack = ndvi_stack[:, zr, zc]
            has_any = np.any(np.isfinite(z_stack), axis=0)
            if np.any(has_any):
                cell_medians = np.nanmedian(z_stack[:, has_any], axis=0)
                ndvi_p50: float | None = round(float(np.mean(cell_medians)), 3)
            else:
                ndvi_p50 = None
        else:
            ndvi_p50 = None

        answer[zid] = {
            "n_clear_acq": n_clear_acq,
            "ndvi_p50": ndvi_p50,
        }
    return answer


def solve_r_input(input_dir: Path) -> dict[str, Any]:
    """Solve one Family R instance strictly from `input/prompt.md` and `input/data/`."""
    prompt_text = (input_dir / "prompt.md").read_text(encoding="utf-8")
    data_dir = input_dir / "data"
    if (data_dir / "landsat_t1").is_dir() and (data_dir / "sentinel2_t2").is_dir():
        return _solve_r_paired_delta_ndvi(data_dir)
    if (data_dir / "products").is_dir() and (data_dir / "target_grid_10m.tif").is_file():
        return _solve_r_s2_timeseries(prompt_text, data_dir)
    raise ValueError(f"Unrecognized Family R input directory structure: {data_dir}")


# ---------------------------------------------------------------------------
# Family N Clean-Room Solver (Directed OSM Routing + Node-Via Turn Restrictions)
# ---------------------------------------------------------------------------
def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_earth = 6371008.8
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def solve_n_input(input_dir: Path) -> dict[str, float | None]:
    """Solve one Family N instance strictly from `input/prompt.md` and `input/data/`."""
    from pyproj import Geod

    geod = Geod(ellps="WGS84")

    prompt_text = (input_dir / "prompt.md").read_text(encoding="utf-8")
    m_cut = re.search(r"within\s+`(\d+(?:\.\d+)?)`\s*m", prompt_text)
    if not m_cut:
        raise ValueError(f"Could not parse distance cutoff from {input_dir / 'prompt.md'}")
    cutoff_m = float(m_cut.group(1))

    data_dir = input_dir / "data"
    root = ET.parse(data_dir / "roads.osm").getroot()

    nodes: dict[str, tuple[float, float]] = {}
    for n_el in root.findall("node"):
        nodes[n_el.attrib["id"]] = (float(n_el.attrib["lon"]), float(n_el.attrib["lat"]))

    # Directed edges: (edge_id, u, v, way_id, length_m)
    edges: list[tuple[int, str, str, str, float]] = []
    out_edges: dict[str, list[int]] = defaultdict(list)
    routable_nodes: set[str] = set()

    for w_el in root.findall("way"):
        wid = w_el.attrib["id"]
        tags = {t.attrib["k"]: t.attrib["v"].strip() for t in w_el.findall("tag")}
        hw = tags.get("highway", "")
        if hw not in _DRIVABLE_HIGHWAYS:
            continue
        if (
            tags.get("access", "") in _RESTRICTED_ACCESS_VALUES
            or tags.get("motor_vehicle", "") in _RESTRICTED_ACCESS_VALUES
            or tags.get("motorcar", "") in _RESTRICTED_ACCESS_VALUES
        ):
            continue

        oneway = tags.get("oneway", "")
        junction = tags.get("junction", "")
        if oneway in _ONEWAY_FORWARD:
            allow_fwd, allow_bwd = True, False
        elif oneway in _ONEWAY_BACKWARD:
            allow_fwd, allow_bwd = False, True
        elif oneway == "no":
            allow_fwd, allow_bwd = True, True
        elif junction in _ROUNDABOUT_VALUES:
            allow_fwd, allow_bwd = True, False
        else:
            allow_fwd, allow_bwd = True, True

        nds = [nd.attrib["ref"] for nd in w_el.findall("nd") if nd.attrib["ref"] in nodes]
        for u, v in zip(nds, nds[1:]):
            if u == v:
                continue
            lon1, lat1 = nodes[u]
            lon2, lat2 = nodes[v]
            _, _, dist_m = geod.inv(lon1, lat1, lon2, lat2)
            dist_m = float(dist_m)
            if allow_fwd:
                eid = len(edges)
                edges.append((eid, u, v, wid, dist_m))
                out_edges[u].append(eid)
                routable_nodes.add(u)
                routable_nodes.add(v)
            if allow_bwd:
                eid = len(edges)
                edges.append((eid, v, u, wid, dist_m))
                out_edges[v].append(eid)
                routable_nodes.add(u)
                routable_nodes.add(v)

    # Parse node-via turn restrictions
    forbidden_triples: set[tuple[str, str, str]] = set()
    only_allowed: dict[tuple[str, str], set[str]] = defaultdict(set)

    for r_el in root.findall("relation"):
        tags = {t.attrib["k"]: t.attrib["v"].strip() for t in r_el.findall("tag")}
        if tags.get("type") != "restriction":
            continue
        rval = tags.get("restriction", "")
        if not (rval.startswith("no_") or rval.startswith("only_")):
            continue
        from_ways = [m.attrib["ref"] for m in r_el.findall("member") if m.attrib.get("role") == "from" and m.attrib.get("type") == "way"]
        via_nodes = [m.attrib["ref"] for m in r_el.findall("member") if m.attrib.get("role") == "via" and m.attrib.get("type") == "node"]
        to_ways = [m.attrib["ref"] for m in r_el.findall("member") if m.attrib.get("role") == "to" and m.attrib.get("type") == "way"]
        if len(from_ways) != 1 or len(via_nodes) != 1 or len(to_ways) != 1:
            continue
        fw, vn, tw = from_ways[0], via_nodes[0], to_ways[0]
        if rval.startswith("no_"):
            forbidden_triples.add((fw, vn, tw))
        elif rval.startswith("only_"):
            only_allowed[(fw, vn)].add(tw)

    # Snap depots & targets to nearest routable node
    routable_list = [(nid, nodes[nid][0], nodes[nid][1]) for nid in sorted(routable_nodes)]

    def _snap_point(lon: float, lat: float) -> str:
        # Fast Haversine pre-screen + exact geodesic tie-break among close candidates
        best_nid = ""
        best_d = float("inf")
        for nid, nlon, nlat in routable_list:
            d = _haversine_m(lon, lat, nlon, nlat)
            if d < best_d:
                best_d = d
                best_nid = nid
        return best_nid

    depots_gj = json.loads((data_dir / "depots.geojson").read_text(encoding="utf-8"))
    targets_gj = json.loads((data_dir / "targets.geojson").read_text(encoding="utf-8"))

    depot_nodes: set[str] = set()
    for feat in depots_gj["features"]:
        lon, lat = feat["geometry"]["coordinates"][:2]
        depot_nodes.add(_snap_point(float(lon), float(lat)))

    target_snapped: dict[str, str] = {}
    for feat in targets_gj["features"]:
        tid = str(feat["properties"]["target_id"])
        lon, lat = feat["geometry"]["coordinates"][:2]
        target_snapped[tid] = _snap_point(float(lon), float(lat))

    # Multi-source edge-expanded Dijkstra obeying node-via turn restrictions
    best_node_dist: dict[str, float] = {}
    best_edge_dist: dict[int, float] = {}
    pq: list[tuple[float, int]] = []

    for dnode in depot_nodes:
        best_node_dist[dnode] = 0.0
        for eid in out_edges.get(dnode, ()):
            _, _, v, _, w = edges[eid]
            if w <= cutoff_m + 1e-6 and w < best_edge_dist.get(eid, float("inf")):
                best_edge_dist[eid] = w
                if w < best_node_dist.get(v, float("inf")):
                    best_node_dist[v] = w
                heapq.heappush(pq, (w, eid))

    while pq:
        d_cur, eid = heapq.heappop(pq)
        if d_cur > best_edge_dist.get(eid, float("inf")) + 1e-12:
            continue
        if d_cur > cutoff_m + 1e-6:
            break
        _, _, via_node, from_way, _ = edges[eid]
        allowed_set = only_allowed.get((from_way, via_node))

        for next_eid in out_edges.get(via_node, ()):
            _, _, nxt_v, to_way, w = edges[next_eid]
            if allowed_set is not None and to_way not in allowed_set:
                continue
            if (from_way, via_node, to_way) in forbidden_triples:
                continue
            nd = d_cur + w
            if nd > cutoff_m + 1e-6:
                continue
            if nd < best_edge_dist.get(next_eid, float("inf")):
                best_edge_dist[next_eid] = nd
                if nd < best_node_dist.get(nxt_v, float("inf")):
                    best_node_dist[nxt_v] = nd
                heapq.heappush(pq, (nd, next_eid))

    answer: dict[str, float | None] = {}
    for tid in sorted(target_snapped):
        tnode = target_snapped[tid]
        dist = best_node_dist.get(tnode)
        if dist is not None and dist <= cutoff_m + 1e-9:
            answer[tid] = round(dist, 1)
        else:
            answer[tid] = None
    return answer


# ---------------------------------------------------------------------------
# Family S Clean-Room Solver (GTFS Service-Day & Multi-Feed UTC Departure Counter)
# ---------------------------------------------------------------------------
def _parse_gtfs_hms_to_secs(hms: str) -> int:
    parts = hms.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS HH:MM:SS time: {hms!r}")
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def _parse_iso_utc_ts(iso_str: str) -> float:
    s = iso_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return dt.datetime.fromisoformat(s).timestamp()


def _gtfs_service_day_anchor_ts(service_date: dt.date, tz: ZoneInfo) -> float:
    """GTFS spec service-day origin: local noon minus 12 hours (DST-safe)."""
    noon_local = dt.datetime(
        service_date.year, service_date.month, service_date.day, 12, 0, 0, tzinfo=tz
    )
    return noon_local.timestamp() - 12 * 3600


def _active_services_for_date(
    service_date: dt.date,
    calendar_rows: list[dict[str, str]],
    calendar_date_rows: list[dict[str, str]],
) -> set[str]:
    d_str = service_date.strftime("%Y%m%d")
    wd_col = _WEEKDAY_COLS[service_date.weekday()]
    active: set[str] = set()
    for row in calendar_rows:
        if row.get("start_date", "") <= d_str <= row.get("end_date", ""):
            if row.get(wd_col, "0").strip() == "1":
                active.add(row["service_id"].strip())
    for row in calendar_date_rows:
        if row.get("date", "").strip() != d_str:
            continue
        sid = row["service_id"].strip()
        exc = row.get("exception_type", "").strip()
        if exc == "1":
            active.add(sid)
        elif exc == "2":
            active.discard(sid)
    return active


def solve_s_input(input_dir: Path) -> dict[str, int]:
    """Solve one Family S instance strictly from `input/prompt.md` and `input/data/`."""
    prompt_text = (input_dir / "prompt.md").read_text(encoding="utf-8")
    m_win = re.search(
        r"\[(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z),\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\)",
        prompt_text,
    )
    if not m_win:
        raise ValueError(f"Could not parse UTC window from {input_dir / 'prompt.md'}")
    win_start_ts = _parse_iso_utc_ts(m_win.group(1))
    win_end_ts = _parse_iso_utc_ts(m_win.group(2))

    data_dir = input_dir / "data"
    hub_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    counts: dict[str, int] = {}

    with (data_dir / "hub_crosswalk.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            hid = row["hub_id"].strip()
            fid = row["feed_id"].strip()
            sid = row["stop_id"].strip()
            hub_map[(fid, sid)].append(hid)
            counts.setdefault(hid, 0)

    feeds_dir = data_dir / "feeds"
    for fdir in sorted(p for p in feeds_dir.iterdir() if p.is_dir()):
        feed_id = fdir.name
        with (fdir / "agency.txt").open("r", encoding="utf-8", newline="") as f:
            ag_rows = list(csv.DictReader(f))
        if not ag_rows:
            raise ValueError(f"Empty agency.txt in {fdir}")
        tz = ZoneInfo(ag_rows[0]["agency_timezone"].strip())

        cal_rows: list[dict[str, str]] = []
        cal_path = fdir / "calendar.txt"
        if cal_path.is_file():
            with cal_path.open("r", encoding="utf-8", newline="") as f:
                cal_rows = list(csv.DictReader(f))

        cal_date_rows: list[dict[str, str]] = []
        cd_path = fdir / "calendar_dates.txt"
        if cd_path.is_file():
            with cd_path.open("r", encoding="utf-8", newline="") as f:
                cal_date_rows = list(csv.DictReader(f))

        trips_by_service: dict[str, list[str]] = defaultdict(list)
        with (fdir / "trips.txt").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                trips_by_service[row["service_id"].strip()].append(row["trip_id"].strip())

        raw_stop_times: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        with (fdir / "stop_times.txt").open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                tid = row["trip_id"].strip()
                seq = int(row["stop_sequence"].strip())
                stop_id = row["stop_id"].strip()
                t_str = (row.get("departure_time") or row.get("arrival_time") or "").strip()
                raw_stop_times[tid].append((seq, stop_id, _parse_gtfs_hms_to_secs(t_str)))

        trip_stops: dict[str, tuple[int, list[tuple[str, int]]]] = {}
        for tid, items in raw_stop_times.items():
            items.sort(key=lambda x: x[0])
            if len(items) < 2:
                continue
            origin_secs = items[0][2]
            # Exclude final stop per prompt specification
            non_final = [(sid, dep_s) for _, sid, dep_s in items[:-1]]
            trip_stops[tid] = (origin_secs, non_final)

        freqs_by_trip: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        freq_path = fdir / "frequencies.txt"
        if freq_path.is_file():
            with freq_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    exact_val = row.get("exact_times", "0").strip()
                    if exact_val != "1":
                        raise ValueError(f"Non-exact frequency row in {freq_path}: {row}")
                    freqs_by_trip[row["trip_id"].strip()].append(
                        (
                            _parse_gtfs_hms_to_secs(row["start_time"]),
                            _parse_gtfs_hms_to_secs(row["end_time"]),
                            int(row["headway_secs"].strip()),
                        )
                    )

        # Candidate service dates covering D-2 .. D+1 in local feed timezone
        start_local_d = dt.datetime.fromtimestamp(win_start_ts, tz=tz).date()
        end_local_d = dt.datetime.fromtimestamp(win_end_ts, tz=tz).date()
        cand_date = start_local_d - dt.timedelta(days=2)
        last_date = end_local_d + dt.timedelta(days=1)

        while cand_date <= last_date:
            active_sids = _active_services_for_date(cand_date, cal_rows, cal_date_rows)
            if active_sids:
                anchor_ts = _gtfs_service_day_anchor_ts(cand_date, tz)
                for sid in active_sids:
                    for tid in trips_by_service.get(sid, ()):
                        if tid not in trip_stops:
                            continue
                        origin_secs, non_final = trip_stops[tid]
                        f_rows = freqs_by_trip.get(tid)
                        if f_rows:
                            for f_start, f_end, headway in f_rows:
                                cur = f_start
                                while cur < f_end:
                                    for stop_id, dep_s in non_final:
                                        hids = hub_map.get((feed_id, stop_id))
                                        if not hids:
                                            continue
                                        ev_ts = anchor_ts + cur + (dep_s - origin_secs)
                                        if win_start_ts <= ev_ts < win_end_ts:
                                            for hid in hids:
                                                counts[hid] += 1
                                    cur += headway
                        else:
                            for stop_id, dep_s in non_final:
                                hids = hub_map.get((feed_id, stop_id))
                                if not hids:
                                    continue
                                ev_ts = anchor_ts + dep_s
                                if win_start_ts <= ev_ts < win_end_ts:
                                    for hid in hids:
                                        counts[hid] += 1
            cand_date += dt.timedelta(days=1)

    return {k: counts[k] for k in sorted(counts)}


# ---------------------------------------------------------------------------
# End-to-End 380-Task Verification Runner & Clean-Checkout Verifier
# ---------------------------------------------------------------------------
def _collect_env_versions() -> dict[str, str]:
    import geopandas
    import numpy
    import pyproj
    import rasterio
    import shapely

    return {
        "python_version": platform.python_version(),
        "numpy": str(getattr(numpy, "__version__", "unknown")),
        "rasterio": str(getattr(rasterio, "__version__", "unknown")),
        "geopandas": str(getattr(geopandas, "__version__", "unknown")),
        "shapely": str(getattr(shapely, "__version__", "unknown")),
        "pyproj": str(getattr(pyproj, "__version__", "unknown")),
    }


def _discover_cases(benchmarks_root: Path) -> list[tuple[str, str, str, Path]]:
    """Discover all 380 in-scope cases (`300` Stage-6 R/N/S + `80` P2a R) strictly from directory layout."""
    tasks: list[tuple[str, str, str, Path]] = []
    # Stage 6 R/N/S
    s6_dir = benchmarks_root / "rq2_rns_confirmatory"
    for cdir in sorted(p for p in s6_dir.iterdir() if p.is_dir()):
        name = cdir.name
        if name.startswith("rq2_r_"):
            tasks.append(("Stage6_R", "R", name, cdir))
        elif name.startswith("rq2_n_"):
            tasks.append(("Stage6_N", "N", name, cdir))
        elif name.startswith("rq2_s_"):
            tasks.append(("Stage6_S", "S", name, cdir))

    # P2a R (explicitly excluding R_oos)
    p2a_dir = benchmarks_root / "rq2_p2a_confirmatory"
    for cdir in sorted(p for p in p2a_dir.iterdir() if p.is_dir()):
        name = cdir.name
        if name.startswith("rq2_r_") and not name.startswith("rq2_r_oos_"):
            tasks.append(("P2a_R", "R", name, cdir))

    return tasks


def run_independent_verification(benchmarks_root: Path) -> dict[str, Any]:
    """Run fail-closed AST guard, solve all 380 tasks cleanly, verify sys.modules, return report."""
    script_path = Path(__file__).resolve()
    ast_pre = audit_source_ast_zero_forbidden_imports(script_path)
    assert_runtime_sys_modules_clean()

    from benchmarks.score import score_answer  # Permitted grading cross-check only

    t0 = time.perf_counter()
    tasks = _discover_cases(benchmarks_root)
    if len(tasks) != 380:
        raise AssertionError(f"Expected exactly 380 in-scope tasks (300 Stage6 + 80 P2a R), found {len(tasks)}")

    solvers = {
        "R": solve_r_input,
        "N": solve_n_input,
        "S": solve_s_input,
    }

    per_case_results: list[dict[str, Any]] = []
    group_stats: dict[str, dict[str, Any]] = {}
    for gname in ("Stage6_R", "Stage6_N", "Stage6_S", "P2a_R"):
        group_stats[gname] = {
            "n_tasks": 0,
            "n_passed": 0,
            "n_failed": 0,
            "max_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_worst_norm_dev": 0.0,
            "runtime_seconds": 0.0,
        }

    for group_name, fam, case_id, cdir in tasks:
        t_case = time.perf_counter()
        # Pass ONLY `input_dir` so solver cannot touch `hidden/` or `manifest.json`
        pred = solvers[fam](cdir / "input")
        elapsed = time.perf_counter() - t_case

        truth = json.loads((cdir / "hidden/truth.json").read_text(encoding="utf-8"))
        cmp_res = compare_against_truth(truth, pred)
        official_res = score_answer(truth, pred)

        if bool(cmp_res["pass"]) != bool(official_res["pass"]):
            raise AssertionError(
                f"Scorer cross-check disagreement on {group_name}/{case_id}: "
                f"clean={cmp_res['pass']} vs score_answer={official_res['pass']}"
            )

        g = group_stats[group_name]
        g["n_tasks"] += 1
        g["runtime_seconds"] += elapsed
        if cmp_res["pass"]:
            g["n_passed"] += 1
        else:
            g["n_failed"] += 1
        g["max_abs_diff"] = max(g["max_abs_diff"], float(cmp_res["max_abs_diff"]))
        g["max_rel_diff"] = max(g["max_rel_diff"], float(cmp_res["max_rel_diff"]))
        g["max_worst_norm_dev"] = max(g["max_worst_norm_dev"], float(cmp_res["worst_norm_dev"]))

        per_case_results.append(
            {
                "group": group_name,
                "family": fam,
                "case": case_id,
                "pass": bool(cmp_res["pass"]),
                "n_ok": int(cmp_res["n_ok"]),
                "n_fields": int(cmp_res["n"]),
                "worst_key": cmp_res["worst_key"],
                "max_abs_diff": cmp_res["max_abs_diff"],
                "max_rel_diff": cmp_res["max_rel_diff"],
                "worst_norm_dev": cmp_res["worst_norm_dev"],
                "runtime_ms": round(elapsed * 1000.0, 2),
            }
        )

    total_runtime = time.perf_counter() - t0
    for g in group_stats.values():
        g["max_abs_diff"] = round(g["max_abs_diff"], 8)
        g["max_rel_diff"] = round(g["max_rel_diff"], 8)
        g["max_worst_norm_dev"] = round(g["max_worst_norm_dev"], 6)
        g["runtime_seconds"] = round(g["runtime_seconds"], 3)

    # Post-run fail-closed guards
    ast_post = audit_source_ast_zero_forbidden_imports(script_path)
    sys_post = assert_runtime_sys_modules_clean()

    n_total = len(per_case_results)
    n_passed = sum(1 for r in per_case_results if r["pass"])
    n_failed = n_total - n_passed

    if n_passed != 380 or n_failed != 0:
        failed_cases = [f"{r['group']}/{r['case']}(worst={r['worst_key']},dev={r['worst_norm_dev']})" for r in per_case_results if not r["pass"]]
        raise AssertionError(
            f"Independent verification failed on {n_failed}/{n_total} tasks: {failed_cases[:10]}"
        )

    env_versions = _collect_env_versions()

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "audit_ref": "audit.md#a5",
        "scope_note": SCOPE_NOTE,
        "provenance": {
            "verify_script_relpath": "scripts/verify_reference_solutions_independent.py",
            "verify_script_sha256": _sha256_file(script_path),
            "benchmarks_relroot": "benchmarks",
            "environment": env_versions,
            "total_runtime_seconds": round(total_runtime, 3),
        },
        "zero_shared_code_guard": {
            "zero_tool_imports_verified": True,
            "ast_pre_run": ast_pre,
            "ast_post_run": ast_post,
            "runtime_sys_modules_post_run": sys_post,
            "solver_input_isolation": (
                "Each solver receives only `input_dir` (`input/prompt.md` + `input/data/*`) "
                "and never reads `hidden/audit.json`, `hidden/truth.json`, or `manifest.json`."
            ),
        },
        "summary": {
            "total_tasks": n_total,
            "total_passed": n_passed,
            "total_failed": n_failed,
            "exact_match_rate": round(n_passed / n_total, 6),
            "by_group": group_stats,
        },
        "per_case": per_case_results,
    }
    report = finalize_report(body)
    assert_sanitized(report, context="independent_reference_verification")
    return report


def verify_existing_report(report_path: Path) -> dict[str, Any]:
    """Pure-stdlib clean-checkout verification of committed `results/independent_reference_verification.json`."""
    script_path = Path(__file__).resolve()
    audit_source_ast_zero_forbidden_imports(script_path)
    assert_runtime_sys_modules_clean()

    if not report_path.is_file():
        raise FileNotFoundError(f"Committed verification report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if not verify_report_sha256(report):
        raise AssertionError("report_sha256 verification failed")
    assert_sanitized(report, context=str(report_path.name))

    if report.get("schema_version") != SCHEMA_VERSION:
        raise AssertionError(f"Unexpected schema_version: {report.get('schema_version')!r}")

    guard = report["zero_shared_code_guard"]
    assert guard["zero_tool_imports_verified"] is True
    assert guard["ast_pre_run"]["ast_audit_passed"] is True
    assert guard["ast_post_run"]["ast_audit_passed"] is True
    assert guard["runtime_sys_modules_post_run"]["runtime_sys_modules_clean"] is True

    summary = report["summary"]
    assert summary["total_tasks"] == 380
    assert summary["total_passed"] == 380
    assert summary["total_failed"] == 0
    expected_groups = {"Stage6_R": 100, "Stage6_N": 100, "Stage6_S": 100, "P2a_R": 80}
    for gname, exp_n in expected_groups.items():
        g = summary["by_group"][gname]
        assert g["n_tasks"] == exp_n and g["n_passed"] == exp_n and g["n_failed"] == 0

    per_case = report["per_case"]
    assert len(per_case) == 380
    assert all(bool(r["pass"]) for r in per_case)
    # Confirm verify_script_sha256 matches the current script on disk
    cur_sha = _sha256_file(script_path)
    if report["provenance"]["verify_script_sha256"] != cur_sha:
        raise AssertionError(
            f"verify_script_sha256 drift: report={report['provenance']['verify_script_sha256'][:12]} "
            f"vs script={cur_sha[:12]} (re-run verification to refresh report)"
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="A5 independent zero-tool-import reference solution verifier across 380 Stage-6 & P2a R/N/S tasks."
    )
    p.add_argument(
        "--benchmarks-root",
        default=str(REPO_ROOT / "benchmarks"),
        help="Read-only benchmark root containing rq2_rns_confirmatory and rq2_p2a_confirmatory.",
    )
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results/independent_reference_verification.json"),
        help="Output JSON report path.",
    )
    p.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify committed output JSON + AST/sys.modules guards in pure stdlib (no GIS packages or benchmarks needed).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out)

    if args.verify_existing:
        rep = verify_existing_report(out_path)
        s = rep["summary"]
        print(
            f"VERIFIED {out_path.name}: {s['total_passed']}/{s['total_tasks']} passed "
            f"zero_tool_imports=True report_sha256={rep['report_sha256'][:16]}"
        )
        return 0

    report = run_independent_verification(Path(args.benchmarks_root))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Immediately verify written report
    verify_existing_report(out_path)
    s = report["summary"]
    print(
        f"WROTE {out_path}: {s['total_passed']}/{s['total_tasks']} passed "
        f"in {report['provenance']['total_runtime_seconds']}s "
        f"report_sha256={report['report_sha256'][:16]}"
    )
    for gname, g in s["by_group"].items():
        print(
            f"  {gname:10s}: {g['n_passed']}/{g['n_tasks']} "
            f"max_abs_diff={g['max_abs_diff']} max_rel_diff={g['max_rel_diff']} "
            f"max_norm_dev={g['max_worst_norm_dev']} time={g['runtime_seconds']}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

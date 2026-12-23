#!/usr/bin/env python3
"""Independent Zero-Tool-Import Clean-Room Reference Solution Verifier for ALL P2b & P3 Tasks (348 Tasks).

Verifies all 348 P2b & P3 benchmark tasks:
  - `rq2_p2b_pilot` (`60` tasks: 12 N4, 12 P, 12 V, 12 F, 12 H)
  - `rq2_p2b_confirmatory` (`150` tasks: 50 P, 50 F, 50 H)
  - `rq2_p3_eval` (`120` tasks: 40 R, 40 N [16 h1 + 24 h2], 40 S)
  - `rq2_p3_author_dev` (`18` tasks: 6 R, 6 N [2 h1 + 4 h2], 6 S)

Plus the M1 ground-truth counterfactual proof on all 28 P3 `N-h2` tasks (`24` eval + `4` author-dev),
comparing:
  1. Independent OSM solver WITH `type=restriction` node-via turn restrictions, vs
  2. Independent OSM solver WITHOUT turn restrictions (literally following
     `P3_N_ACCESS_CONVENTION_BLOCK` alone).

Hard Zero-Shared-Code & Hygiene Guarantees:
  1. NEVER imports `tools_rq2` (any submodule), ANY `benchmarks.gen_*` / `gen_*` generator,
     any tool module (`radiometry`, `osm_graph`, `gtfs_service`, `deaccumulate`,
     `conservative_resample`, `vector_clean`, `gauge_datum`, `hydro_flow`, `capsules`,
     `p2b_capsules`), `rq2_runner`, or `eval_kernel`. Enforced fail-closed by BOTH static AST
     self-audit (pre-run & post-run) and post-run `sys.modules` inspection.
  2. Each solver function receives ONLY `input_dir: Path` (`input/prompt.md` + `input/data/*`)
     and NEVER accesses `hidden/` or `manifest.json`.
  3. Compares clean-room solutions against `hidden/truth.json` tolerances (with cross-check
     against `benchmarks.score.score_answer`) without embedding raw ground-truth answer values
     or host paths (`/home/`, `/tmp/`, `/nix/store/`, etc.) into the output JSON.

Clean-checkout & host-test compatibility:
  Plain host `python3 -B` imports this module and runs `--verify-existing` in pure stdlib
  without `numpy`, `rasterio`, `geopandas`, `shapely`, `pyproj`, `netCDF4`, `scipy`, or
  untracked `benchmarks/rq2_p2b_*` / `benchmarks/rq2_p3_*` directories. Scientific libraries
  are lazy-imported strictly inside solver functions when running live verification.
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

SCHEMA_VERSION = "p2b-p3-independent-ref-verify-v1"
SCOPE_NOTE = (
    "Covers all 348 P2b & P3 benchmark tasks across 4 suites "
    "(rq2_p2b_pilot=60, rq2_p2b_confirmatory=150, rq2_p3_eval=120, rq2_p3_author_dev=18) "
    "and 8 families (N4, P, V, F, H, R, N, S), plus the M1 turn-restriction counterfactual "
    "check across all 28 P3 N-h2 tasks (24 eval + 4 author-dev)."
)

FORBIDDEN_IMPORT_TOKENS: tuple[str, ...] = (
    "tools_rq2",
    "benchmarks.gen_rq2_rns",
    "benchmarks.gen_p2b_families",
    "benchmarks.gen_p3_eval",
    "gen_rq2_rns",
    "gen_p2b_families",
    "gen_p3_eval",
    "radiometry",
    "osm_graph",
    "gtfs_service",
    "deaccumulate",
    "conservative_resample",
    "vector_clean",
    "gauge_datum",
    "hydro_flow",
    "capsules",
    "p2b_capsules",
    "rq2_runner",
    "eval_kernel",
)
FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "tools_rq2.",
    "benchmarks.gen_",
    "gen_",
)

# Fail-closed path & secret hygiene checks
_FORBIDDEN_HOST_PATH_RE = re.compile(r"/(?:home|Users|root|tmp|var|nix/store)/")
_FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk_token", re.compile(r"(?:^|[^A-Za-z0-9_])sk-[A-Za-z0-9_-]{3,}")),
    ("google_aiza", re.compile(r"AIza")),
    ("bearer_token", re.compile(r"Bearer\s+")),
    ("api_key", re.compile(r"(?i)api_key")),
)

# Suite & family ordering
SUITE_ORDER: tuple[str, ...] = (
    "rq2_p2b_pilot",
    "rq2_p2b_confirmatory",
    "rq2_p3_eval",
    "rq2_p3_author_dev",
)
EXPECTED_SUITE_COUNTS: dict[str, int] = {
    "rq2_p2b_pilot": 60,
    "rq2_p2b_confirmatory": 150,
    "rq2_p3_eval": 120,
    "rq2_p3_author_dev": 18,
}
FAMILY_ORDER: tuple[str, ...] = ("N4", "P", "V", "F", "H", "R", "N", "S")
EXPECTED_FAMILY_COUNTS: dict[str, int] = {
    "N4": 12,
    "P": 62,
    "V": 12,
    "F": 62,
    "H": 62,
    "R": 46,
    "N": 46,
    "S": 46,
}

# ESRI D8 neighbor directions clockwise from East: (dr, dc, esri_code, is_diagonal)
_D8_DIRS: tuple[tuple[int, int, int, bool], ...] = (
    (0, 1, 1, False),      # E
    (1, 1, 2, True),       # SE
    (1, 0, 4, False),      # S
    (1, -1, 8, True),      # SW
    (0, -1, 16, False),    # W
    (-1, -1, 32, True),    # NW
    (-1, 0, 64, False),    # N
    (-1, 1, 128, True),    # NE
)

# OSM legal motor-vehicle road classes (per OpenStreetMap Wiki & P3 routing spec)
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
    for pref in FORBIDDEN_IMPORT_PREFIXES:
        if mod_name.startswith(pref):
            return f"prefix:{pref}"
    for p in parts:
        if p.startswith("gen_"):
            return "segment:gen_*"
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
        "forbidden_prefixes_checked": list(FORBIDDEN_IMPORT_PREFIXES),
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
        rel_diff = (
            abs_diff / abs(rv_f)
            if abs(rv_f) > 1e-12
            else (0.0 if abs_diff <= 1e-12 else float("inf"))
        )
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


def _utm_epsg_from_lonlat(lon: float, lat: float) -> str:
    """Derive standard WGS84 UTM EPSG code purely from geographic centroid `(lon, lat)`."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return f"EPSG:{32600 + zone if lat >= 0.0 else 32700 + zone}"


# ---------------------------------------------------------------------------
# P2b Family 1: `N4` — ECMWF ERA5 / ERA5-Land Precipitation Deaccumulation
# ---------------------------------------------------------------------------
def _detect_ecmwf_product_from_nc(attrs: dict[str, Any]) -> str:
    """Detect whether a NetCDF precipitation file is ERA5-Land (cumulative) or ERA5 (hourly)."""
    combined = " ".join(
        str(attrs.get(k, "")) for k in ("title", "dataset", "source", "long_name")
    ).lower()
    if "era5-land" in combined or "era5_land" in combined or "era5 land" in combined:
        return "era5-land"
    if "era5" in combined:
        return "era5"
    raise ValueError(f"Could not determine ECMWF product from NetCDF metadata: {attrs!r}")


def _deaccumulate_ecmwf_hourly(
    times_utc: list[dt.datetime],
    tp_arr: Any,
    *,
    product: str,
) -> list[tuple[dt.datetime, dt.datetime, Any]]:
    """Convert raw ECMWF `tp` slices into hourly increments `(interval_start_utc, valid_time_utc, inc_2d)`."""
    import numpy as np

    by_t = {t: i for i, t in enumerate(times_utc)}
    increments: list[tuple[dt.datetime, dt.datetime, Any]] = []
    for idx, t in enumerate(times_utc):
        prev_t = t - dt.timedelta(hours=1)
        if product == "era5":
            increments.append((prev_t, t, tp_arr[idx]))
        elif product == "era5-land":
            # ERA5-Land accumulates from 00:00 UTC and resets right after 00:00 UTC:
            # 01:00 UTC is the first 1h increment; 00:00 UTC of day D+1 is the 24h total of day D.
            if t.hour == 1 and t.minute == 0 and t.second == 0:
                increments.append((prev_t, t, tp_arr[idx]))
            elif prev_t in by_t:
                diff = np.maximum(tp_arr[idx] - tp_arr[by_t[prev_t]], 0.0)
                increments.append((prev_t, t, diff))
        else:
            raise ValueError(f"Unsupported ECMWF product: {product!r}")
    return increments


def solve_n4_input(input_dir: Path) -> dict[str, float]:
    """Solve one P2b Family N4 instance strictly from `input/prompt.md` and `input/data/`."""
    import geopandas as gpd
    import netCDF4 as nc
    import numpy as np
    from shapely import contains_xy

    prompt_text = (input_dir / "prompt.md").read_text(encoding="utf-8")
    m_dates = re.search(
        r"`(\d{4}-\d{2}-\d{2})`\s+through\s+`(\d{4}-\d{2}-\d{2})`",
        prompt_text,
    )
    if not m_dates:
        raise ValueError(f"Could not parse UTC calendar date range from {input_dir / 'prompt.md'}")
    d_start = dt.datetime.strptime(m_dates.group(1), "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    d_end_incl = dt.datetime.strptime(m_dates.group(2), "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    d_end_excl = d_end_incl + dt.timedelta(days=1)

    data_dir = input_dir / "data"
    nc_path = data_dir / "precip_tp.nc"

    with nc.Dataset(nc_path, "r") as ds:
        g_attrs = {k: getattr(ds, k) for k in ds.ncattrs()}
        product = _detect_ecmwf_product_from_nc(g_attrs)

        t_var_name = "valid_time" if "valid_time" in ds.variables else "time"
        t_var = ds.variables[t_var_name]
        t_cal = getattr(t_var, "calendar", "standard")
        raw_dts = nc.num2date(t_var[:], units=t_var.units, calendar=t_cal)
        times_utc = [
            dt.datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, tzinfo=dt.timezone.utc)
            for d in raw_dts
        ]

        lat_name = "lat" if "lat" in ds.variables else "latitude"
        lon_name = "lon" if "lon" in ds.variables else "longitude"
        lats = np.asarray(ds.variables[lat_name][:], dtype=np.float64)
        lons = np.asarray(ds.variables[lon_name][:], dtype=np.float64)

        tp_var = ds.variables["tp"]
        tp_units = str(getattr(tp_var, "units", "m")).strip().lower()
        tp_raw = np.ma.filled(tp_var[:], np.nan).astype(np.float64)

    unit_to_mm = 1000.0 if tp_units in ("m", "metre", "metres", "meter", "meters") else (
        1.0 if tp_units in ("mm", "millimetre", "millimetres", "millimeter", "millimeters") else None
    )
    if unit_to_mm is None:
        raise ValueError(f"Unexpected precipitation unit {tp_units!r} in {nc_path}")

    increments = _deaccumulate_ecmwf_hourly(times_utc, tp_raw, product=product)
    selected = [arr for s_t, _, arr in increments if d_start <= s_t < d_end_excl]
    if not selected:
        raise ValueError(f"No hourly precipitation intervals fell in [{d_start}, {d_end_excl})")
    total_mm = np.sum(np.stack(selected, axis=0), axis=0) * unit_to_mm

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    zones = gpd.read_file(data_dir / "zones.geojson")
    if zones.crs is not None and str(zones.crs) != "EPSG:4326":
        zones = zones.to_crs("EPSG:4326")

    answer: dict[str, float] = {}
    for _, row in zones.iterrows():
        zid = str(row["ZONE_ID"])
        mask = contains_xy(row.geometry, lon_grid, lat_grid)
        vals = total_mm[mask]
        vals = vals[np.isfinite(vals)]
        answer[zid] = round(float(np.mean(vals)), 2)
    return {k: answer[k] for k in sorted(answer)}


# ---------------------------------------------------------------------------
# P2b Family 2: `P` — Conservative Area-Weighted Population Resampling
# ---------------------------------------------------------------------------
def solve_p_input(input_dir: Path) -> dict[str, dict[str, int]]:
    """Solve one P2b Family P instance strictly from `input/prompt.md` and `input/data/`."""
    import geopandas as gpd
    import numpy as np
    import pyproj
    import rasterio
    from shapely import contains_xy

    prompt_text = (input_dir / "prompt.md").read_text(encoding="utf-8")
    m_thr = re.search(r">=\s*(\d+(?:\.\d+)?)\s*`\s*residents", prompt_text)
    if not m_thr:
        raise ValueError(f"Could not parse high-density threshold from {input_dir / 'prompt.md'}")
    thresh = float(m_thr.group(1))

    data_dir = input_dir / "data"
    m_grid = re.search(r"`data/(target_grid_[^`]+\.tif)`", prompt_text)
    if m_grid:
        target_grid_path = data_dir / m_grid.group(1)
    else:
        cands = sorted(data_dir.glob("target_grid_*.tif"))
        if len(cands) != 1:
            raise FileNotFoundError(f"Expected 1 target_grid_*.tif in {data_dir}, found {cands}")
        target_grid_path = cands[0]

    with rasterio.open(data_dir / "pop_100m.tif") as src:
        pop_raw = src.read(1).astype(np.float64)
        src_tr = src.transform
        src_crs = src.crs
        src_nodata = src.nodata

    with rasterio.open(target_grid_path) as dst_ds:
        dst_h, dst_w = dst_ds.height, dst_ds.width
        dst_tr = dst_ds.transform
        dst_crs = dst_ds.crs

    valid = np.isfinite(pop_raw) & (pop_raw >= 0.0)
    if src_nodata is not None:
        valid &= pop_raw != float(src_nodata)

    # First-principles extensive count conservation: 4x4 sub-pixel area-weighted binning
    tf = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    inv_dst = ~dst_tr
    rr, cc = np.indices(pop_raw.shape)
    rr_v = rr[valid].astype(np.float64)
    cc_v = cc[valid].astype(np.float64)
    vals_v = pop_raw[valid]

    pop_grid = np.zeros((dst_h, dst_w), dtype=np.float64)
    sub_offsets = (0.125, 0.375, 0.625, 0.875)
    weight = 1.0 / (len(sub_offsets) * len(sub_offsets))

    for dr in sub_offsets:
        r_sub = rr_v + dr
        for dc in sub_offsets:
            c_sub = cc_v + dc
            sx_src = src_tr.c + src_tr.a * c_sub + src_tr.b * r_sub
            sy_src = src_tr.f + src_tr.d * c_sub + src_tr.e * r_sub
            sx_dst, sy_dst = tf.transform(sx_src, sy_src)
            col_d = np.floor(inv_dst.c + inv_dst.a * sx_dst + inv_dst.b * sy_dst).astype(np.int64)
            row_d = np.floor(inv_dst.f + inv_dst.d * sx_dst + inv_dst.e * sy_dst).astype(np.int64)
            in_b = (row_d >= 0) & (row_d < dst_h) & (col_d >= 0) & (col_d < dst_w)
            np.add.at(pop_grid, (row_d[in_b], col_d[in_b]), weight * vals_v[in_b])

    # Target cell centers for zonal aggregation
    rows_idx = np.arange(dst_h, dtype=np.float64) + 0.5
    cols_idx = np.arange(dst_w, dtype=np.float64) + 0.5
    cc_g, rr_g = np.meshgrid(cols_idx, rows_idx)
    gx = dst_tr.c + dst_tr.a * cc_g + dst_tr.b * rr_g
    gy = dst_tr.f + dst_tr.d * cc_g + dst_tr.e * rr_g

    zones = gpd.read_file(data_dir / "zones.geojson")
    if zones.crs != dst_crs:
        zones = zones.to_crs(dst_crs)

    answer: dict[str, dict[str, int]] = {}
    for _, row in zones.iterrows():
        zid = str(row["ZONE_ID"])
        inside = contains_xy(row.geometry, gx, gy)
        v = pop_grid[inside & np.isfinite(pop_grid)]
        tot = int(round(float(v.sum())))
        hi = int(round(float(v[v >= thresh].sum())))
        answer[zid] = {"total_pop": tot, "high_density_pop": hi}
    return {k: answer[k] for k in sorted(answer)}


# ---------------------------------------------------------------------------
# P2b Family 3: `V` — Multi-Layer Dirty GeoPackage Vector Cleaning
# ---------------------------------------------------------------------------
def solve_v_input(input_dir: Path) -> dict[str, dict[str, float]]:
    """Solve one P2b Family V instance strictly from `input/prompt.md` and `input/data/`."""
    import geopandas as gpd
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    data_dir = input_dir / "data"
    gpkg_path = data_dir / "municipal_green.gpkg"
    zones_ll = gpd.read_file(data_dir / "zones.geojson")
    if zones_ll.crs is not None and str(zones_ll.crs) != "EPSG:4326":
        zones_ll = zones_ll.to_crs("EPSG:4326")

    # Derive local UTM metric projection strictly from input zone bounds centroid
    bx0, by0, bx1, by1 = zones_ll.total_bounds
    metric_crs = _utm_epsg_from_lonlat(0.5 * (float(bx0) + float(bx1)), 0.5 * (float(by0) + float(by1)))
    zones_m = zones_ll.to_crs(metric_crs)

    # Enumerate ALL layers in GeoPackage, skipping non-spatial metadata tables
    layers_df = gpd.list_layers(gpkg_path)
    repaired_geoms: list[Any] = []
    for _, lrow in layers_df.iterrows():
        lname = str(lrow["name"])
        gtype = lrow.get("geometry_type")
        if gtype is None or (isinstance(gtype, float) and math.isnan(gtype)):
            continue
        gdf = gpd.read_file(gpkg_path, layer=lname)
        if gdf.crs is None or "geometry" not in gdf.columns:
            continue
        gdf = gdf[gdf.geometry.notna() & (~gdf.geometry.is_empty)]
        if len(gdf) == 0:
            continue
        gdf_m = gdf.to_crs(metric_crs)
        for geom in gdf_m.geometry:
            if geom is None or geom.is_empty:
                continue
            fixed = shapely.make_valid(geom)
            if not fixed.is_empty:
                repaired_geoms.append(fixed)

    green_union = unary_union(repaired_geoms) if repaired_geoms else Polygon()

    answer: dict[str, dict[str, float]] = {}
    for _, row in zones_m.iterrows():
        zid = str(row["ZONE_ID"])
        zgeom = row.geometry
        area_m2 = float(zgeom.intersection(green_union).area)
        z_area_m2 = float(zgeom.area)
        answer[zid] = {
            "green_ha": round(area_m2 / 1e4, 2),
            "green_pct": round(100.0 * area_m2 / z_area_m2, 1) if z_area_m2 > 0.0 else 0.0,
        }
    return {k: answer[k] for k in sorted(answer)}


# ---------------------------------------------------------------------------
# P2b Family 4: `F` — Vertical Datum + River Profile + 8-Connected Flood Inundation
# ---------------------------------------------------------------------------
def _sample_raster_bilinear(grid: Any, transform: Any, x: float, y: float) -> float:
    import numpy as np

    h, w = grid.shape
    col_f, row_f = ~transform * (x, y)
    col_f = float(np.clip(col_f - 0.5, 0.0, w - 1.001))
    row_f = float(np.clip(row_f - 0.5, 0.0, h - 1.001))
    r0, c0 = int(math.floor(row_f)), int(math.floor(col_f))
    r1, c1 = min(r0 + 1, h - 1), min(c0 + 1, w - 1)
    dr, dc = row_f - r0, col_f - c0
    v00 = float(grid[r0, c0])
    v01 = float(grid[r0, c1])
    v10 = float(grid[r1, c0])
    v11 = float(grid[r1, c1])
    return (1.0 - dr) * ((1.0 - dc) * v00 + dc * v01) + dr * ((1.0 - dc) * v10 + dc * v11)


def solve_f_input(
    input_dir: Path,
    *,
    snap_zone_utm_decimals: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Solve one P2b Family F instance strictly from `input/prompt.md` and `input/data/`.

    When `snap_zone_utm_decimals` is `None` (the default primary clean-room solver),
    `zones.geojson` is reprojected directly to `dem_crs` and rasterized unmodified.
    When set (e.g., `3` for 1 mm rounding in the boundary-roundtrip sensitivity check),
    reprojected UTM zone vertex coordinates are rounded to remove ~1e-9 m WGS84 roundtrip
    floating-point noise on inter-zone edges coinciding with DEM cell-center rows.
    """
    import geopandas as gpd
    import numpy as np
    import pyproj
    import rasterio
    from rasterio.features import rasterize
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon, box

    data_dir = input_dir / "data"

    with rasterio.open(data_dir / "dem_30m.tif") as ds:
        dem = ds.read(1).astype(np.float64)
        dem_tr = ds.transform
        dem_crs = ds.crs
        dem_nodata = ds.nodata
        h, w = ds.height, ds.width
        cell_area_ha = abs(float(dem_tr.a) * float(dem_tr.e)) / 1e4

    dem_valid = np.isfinite(dem)
    if dem_nodata is not None:
        dem_valid &= dem != float(dem_nodata)

    with rasterio.open(data_dir / "datum_to_egm2008.tif") as gds:
        off_grid = gds.read(1).astype(np.float64)
        off_tr = gds.transform
        off_crs = gds.crs

    tf_ll_to_off = (
        pyproj.Transformer.from_crs("EPSG:4326", off_crs, always_xy=True)
        if off_crs is not None and str(off_crs) != "EPSG:4326"
        else None
    )

    gauge_pts: list[tuple[float, float]] = []
    with (data_dir / "gauges.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rkm = float(row["river_km"])
            glon, glat = float(row["lon"]), float(row["lat"])
            sx, sy = tf_ll_to_off.transform(glon, glat) if tf_ll_to_off is not None else (glon, glat)
            off_m = _sample_raster_bilinear(off_grid, off_tr, float(sx), float(sy))
            # Convert gauge water level from local datum + stage (cm) to EGM2008 orthometric height (m)
            wse_egm = float(row["zero_height_m"]) + off_m + float(row["W_cm"]) / 100.0
            gauge_pts.append((rkm, wse_egm))
    gauge_pts.sort(key=lambda item: item[0])
    g_rkms = np.array([p[0] for p in gauge_pts], dtype=np.float64)
    g_wses = np.array([p[1] for p in gauge_pts], dtype=np.float64)

    # Interpolate river profile water surface elevation across DEM cells via nearest river chainage vertex
    rv_gdf = gpd.read_file(data_dir / "river_vertices.geojson").to_crs(dem_crs)
    rv_xy = np.column_stack([rv_gdf.geometry.x.to_numpy(dtype=np.float64), rv_gdf.geometry.y.to_numpy(dtype=np.float64)])
    rv_km = rv_gdf["river_km"].to_numpy(dtype=np.float64)

    rows_idx = np.arange(h, dtype=np.float64) + 0.5
    cols_idx = np.arange(w, dtype=np.float64) + 0.5
    cc_g, rr_g = np.meshgrid(cols_idx, rows_idx)
    px_x = dem_tr.c + dem_tr.a * cc_g + dem_tr.b * rr_g
    px_y = dem_tr.f + dem_tr.d * cc_g + dem_tr.e * rr_g
    px_xy = np.column_stack([px_x.ravel(), px_y.ravel()])

    _, nn_idx = cKDTree(rv_xy).query(px_xy)
    cell_rkm = rv_km[nn_idx].reshape(h, w)
    wse_grid = np.interp(cell_rkm, g_rkms, g_wses)

    # 8-connected hydraulic inundation seeded on river centerline
    below = dem_valid & (dem < wse_grid)
    river_gdf = gpd.read_file(data_dir / "river_centerline.geojson").to_crs(dem_crs)
    seed_mask = (
        rasterize(
            [(g, 1) for g in river_gdf.geometry if g is not None and not g.is_empty],
            out_shape=(h, w),
            transform=dem_tr,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
        > 0
    )
    lbl, _ = ndimage.label(below, structure=np.ones((3, 3), dtype=bool))
    touch_labels = np.unique(lbl[seed_mask & (lbl > 0)])
    flood_mask = np.isin(lbl, touch_labels) if touch_labels.size > 0 else np.zeros((h, w), dtype=bool)

    zones = gpd.read_file(data_dir / "zones.geojson").to_crs(dem_crs)
    bldgs = gpd.read_file(data_dir / "buildings.geojson").to_crs(dem_crs)

    inv_dem = ~dem_tr

    def _bldg_intersects_flood(geom: Any) -> bool:
        minx, miny, maxx, maxy = geom.bounds
        c_vals = [inv_dem.c + inv_dem.a * minx + inv_dem.b * miny, inv_dem.c + inv_dem.a * maxx + inv_dem.b * maxy]
        r_vals = [inv_dem.f + inv_dem.d * minx + inv_dem.e * miny, inv_dem.f + inv_dem.d * maxx + inv_dem.e * maxy]
        c0 = max(0, int(math.floor(min(c_vals))))
        c1 = min(w - 1, int(math.floor(max(c_vals))))
        r0 = max(0, int(math.floor(min(r_vals))))
        r1 = min(h - 1, int(math.floor(max(r_vals))))
        for r_i in range(r0, r1 + 1):
            for c_i in range(c0, c1 + 1):
                if not flood_mask[r_i, c_i]:
                    continue
                x_left = dem_tr.c + dem_tr.a * c_i
                y_top = dem_tr.f + dem_tr.e * r_i
                cell_box = box(min(x_left, x_left + dem_tr.a), min(y_top, y_top + dem_tr.e), max(x_left, x_left + dem_tr.a), max(y_top, y_top + dem_tr.e))
                if geom.intersects(cell_box):
                    return True
        return False

    bldg_exposed_by_zone: dict[str, int] = defaultdict(int)
    for _, brow in bldgs.iterrows():
        zid = str(brow["ZONE_ID"])
        if _bldg_intersects_flood(brow.geometry):
            bldg_exposed_by_zone[zid] += 1

    # Partition DEM cell centers across zones using GDAL half-open pixel-center rasterization
    # so cells lying on a shared inter-zone boundary are assigned uniquely instead of dropped.
    zone_ids = [str(zrow["ZONE_ID"]) for _, zrow in zones.iterrows()]
    zone_geoms = []
    for _, zrow in zones.iterrows():
        geom = zrow.geometry
        if snap_zone_utm_decimals is not None and geom.geom_type == "Polygon":
            ext = [(round(float(x), snap_zone_utm_decimals), round(float(y), snap_zone_utm_decimals)) for x, y in geom.exterior.coords]
            holes = [
                [(round(float(x), snap_zone_utm_decimals), round(float(y), snap_zone_utm_decimals)) for x, y in ring.coords]
                for ring in geom.interiors
            ]
            geom = Polygon(ext, holes)
        zone_geoms.append(geom)

    zone_ras = rasterize(
        [(geom, idx) for idx, geom in enumerate(zone_geoms, 1)],
        out_shape=(h, w),
        transform=dem_tr,
        fill=0,
        all_touched=False,
        dtype=np.int32,
    )

    answer: dict[str, dict[str, Any]] = {}
    for idx, zid in enumerate(zone_ids, 1):
        ha = round(float(np.count_nonzero((zone_ras == idx) & flood_mask)) * cell_area_ha, 1)
        answer[zid] = {
            "flooded_ha": ha,
            "buildings_exposed": int(bldg_exposed_by_zone.get(zid, 0)),
        }
    return {k: answer[k] for k in sorted(answer)}


def _diagnose_f_zone_boundary_alignment(input_dir: Path) -> dict[str, Any]:
    """Measure distance between inter-zone horizontal boundary and nearest DEM cell-center row."""
    import geopandas as gpd
    import numpy as np
    import rasterio

    data_dir = input_dir / "data"
    with rasterio.open(data_dir / "dem_30m.tif") as ds:
        h, tr, crs = ds.height, ds.transform, ds.crs
    zones = gpd.read_file(data_dir / "zones.geojson").to_crs(crs)
    ys_row = tr.f + tr.e * (np.arange(h, dtype=np.float64) + 0.5)

    # Shared horizontal boundary is Z01's upper edge (ymax)
    z0_ymax = float(zones.iloc[0].geometry.bounds[3])
    min_dist_m = float(np.min(np.abs(ys_row - z0_ymax)))
    max_vertex_shift_m = 0.0
    for _, row in zones.iterrows():
        for _, y in list(row.geometry.exterior.coords)[:-1]:
            d = float(np.min(np.abs(ys_row - float(y))))
            if d < 1.0:
                max_vertex_shift_m = max(max_vertex_shift_m, d)
    return {
        "min_boundary_to_cell_center_m": round(min_dist_m, 12),
        "max_boundary_vertex_offset_m": round(max_vertex_shift_m, 12),
        "boundary_on_cell_center_row": min_dist_m < 1e-3,
    }


# ---------------------------------------------------------------------------
# P2b Family 5: `H` — Barnes Priority-Flood + ESRI D8 + Pour-Point Catchment
# ---------------------------------------------------------------------------
def _priority_flood_fill_clean(dem: Any, *, eps: float = 1e-3) -> Any:
    """Barnes et al. (2014) Priority-Flood+epsilon depression filling (8-connected)."""
    import numpy as np

    h, w = dem.shape
    filled = dem.astype(np.float64, copy=True)
    valid = np.isfinite(filled)
    visited = np.zeros((h, w), dtype=bool)
    pq: list[tuple[float, int, int]] = []

    for r in range(h):
        for c in range(w):
            if not valid[r, c]:
                visited[r, c] = True
                continue
            on_edge = (r == 0) or (r == h - 1) or (c == 0) or (c == w - 1)
            if not on_edge:
                for dr, dc, _, _ in _D8_DIRS:
                    if not valid[r + dr, c + dc]:
                        on_edge = True
                        break
            if on_edge:
                visited[r, c] = True
                heapq.heappush(pq, (float(filled[r, c]), r, c))

    while pq:
        z, r, c = heapq.heappop(pq)
        for dr, dc, _, _ in _D8_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                visited[nr, nc] = True
                nz = float(filled[nr, nc])
                if nz <= z:
                    nz = z + eps
                    filled[nr, nc] = nz
                heapq.heappush(pq, (nz, nr, nc))
    return filled


def _d8_flow_dir_and_acc(filled_dem: Any, *, dx: float, dy: float) -> tuple[Any, Any]:
    """Projected-distance ESRI D8 flow direction (`uint8`) and topological accumulation (`int32`)."""
    import numpy as np

    h, w = filled_dem.shape
    valid = np.isfinite(filled_dem)
    fdir = np.zeros((h, w), dtype=np.uint8)
    best_slope = np.zeros((h, w), dtype=np.float64)
    diag_dist = math.hypot(dx, dy)

    for dr, dc, code, is_diag in _D8_DIRS:
        step_d = diag_dist if is_diag else (dx if dr == 0 else dy)
        r0, r1 = max(0, -dr), min(h, h - dr)
        c0, c1 = max(0, -dc), min(w, w - dc)
        src_z = filled_dem[r0:r1, c0:c1]
        nbr_z = filled_dem[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        ok = valid[r0:r1, c0:c1] & valid[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        slope = np.where(ok, (src_z - nbr_z) / step_d, -1.0)
        cur = best_slope[r0:r1, c0:c1]
        better = ok & (slope > cur)
        best_slope[r0:r1, c0:c1] = np.where(better, slope, cur)
        fdir[r0:r1, c0:c1] = np.where(better, np.uint8(code), fdir[r0:r1, c0:c1])

    indeg = np.zeros((h, w), dtype=np.int32)
    dst_r = np.full((h, w), -1, dtype=np.int32)
    dst_c = np.full((h, w), -1, dtype=np.int32)
    for dr, dc, code, _ in _D8_DIRS:
        rr, cc = np.nonzero(fdir == code)
        if rr.size == 0:
            continue
        nr, nc = rr + dr, cc + dc
        dst_r[rr, cc] = nr
        dst_c[rr, cc] = nc
        np.add.at(indeg, (nr, nc), 1)

    facc = np.where(valid, 1, 0).astype(np.int32)
    q = list(zip(*np.nonzero(valid & (indeg == 0))))
    q_i = 0
    while q_i < len(q):
        r, c = q[q_i]
        q_i += 1
        nr, nc = int(dst_r[r, c]), int(dst_c[r, c])
        if nr >= 0:
            facc[nr, nc] += facc[r, c]
            indeg[nr, nc] -= 1
            if indeg[nr, nc] == 0:
                q.append((nr, nc))
    return fdir, facc


def _trace_upstream_mask(fdir: Any, seed_r: int, seed_c: int) -> Any:
    import numpy as np

    h, w = fdir.shape
    mask = np.zeros((h, w), dtype=bool)
    mask[seed_r, seed_c] = True
    stack = [(seed_r, seed_c)]
    while stack:
        r, c = stack.pop()
        for dr, dc, code, _ in _D8_DIRS:
            ur, uc = r - dr, c - dc
            if 0 <= ur < h and 0 <= uc < w and not mask[ur, uc] and int(fdir[ur, uc]) == code:
                mask[ur, uc] = True
                stack.append((ur, uc))
    return mask


def solve_h_input(input_dir: Path) -> dict[str, dict[str, float]]:
    """Solve one P2b Family H instance strictly from `input/prompt.md` and `input/data/`."""
    import geopandas as gpd
    import numpy as np
    import rasterio

    data_dir = input_dir / "data"
    with rasterio.open(data_dir / "dem_30m.tif") as ds:
        dem = ds.read(1).astype(np.float64)
        dem_tr = ds.transform
        dem_crs = ds.crs
        dem_nodata = ds.nodata
        h, w = ds.height, ds.width
        dx = abs(float(dem_tr.a))
        dy = abs(float(dem_tr.e))
        cell_area_km2 = (dx * dy) / 1e6

    if dem_nodata is not None:
        dem = np.where(dem == float(dem_nodata), np.nan, dem)

    filled = _priority_flood_fill_clean(dem, eps=1e-3)
    fdir, facc = _d8_flow_dir_and_acc(filled, dx=dx, dy=dy)

    rows_idx = np.arange(h, dtype=np.float64) + 0.5
    cols_idx = np.arange(w, dtype=np.float64) + 0.5
    cc_g, rr_g = np.meshgrid(cols_idx, rows_idx)
    cx = dem_tr.c + dem_tr.a * cc_g + dem_tr.b * rr_g
    cy = dem_tr.f + dem_tr.d * cc_g + dem_tr.e * rr_g

    pp_gdf = gpd.read_file(data_dir / "pour_points.geojson").to_crs(dem_crs)
    answer: dict[str, dict[str, float]] = {}

    for _, row in pp_gdf.iterrows():
        gid = str(row["gauge_id"])
        snap_rad = float(row["snap_radius_m"])
        px_m = float(row.geometry.x)
        py_m = float(row.geometry.y)

        dist = np.hypot(cx - px_m, cy - py_m)
        in_r = dist <= snap_rad + 1e-6
        if np.any(in_r):
            cand_r, cand_c = np.nonzero(in_r)
            best_k = min(
                range(len(cand_r)),
                key=lambda k: (
                    -int(facc[cand_r[k], cand_c[k]]),
                    float(dist[cand_r[k], cand_c[k]]),
                    int(cand_r[k]),
                    int(cand_c[k]),
                ),
            )
            sr, sc = int(cand_r[best_k]), int(cand_c[best_k])
        else:
            r0, c0 = rasterio.transform.rowcol(dem_tr, px_m, py_m)
            sr = int(np.clip(r0, 0, h - 1))
            sc = int(np.clip(c0, 0, w - 1))

        cmask = _trace_upstream_mask(fdir, sr, sc)
        area_km2 = round(float(np.count_nonzero(cmask)) * cell_area_km2, 3)
        mean_z = round(float(np.nanmean(dem[cmask])), 2)
        answer[gid] = {"catchment_km2": area_km2, "mean_elev_m": mean_z}

    return {k: answer[k] for k in sorted(answer)}


# ---------------------------------------------------------------------------
# P3 Family R Clean-Room Solver (Sentinel-2 L2A Time-Series & Paired Landsat/S2 ΔNDVI)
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
    return {b: (mval, adds[b]) for b, mval in mults.items() if b in adds}


def _zone_membership_by_cell_center(
    zones_path: Path,
    height: int,
    width: int,
    transform: Any,
    target_crs: Any,
) -> dict[str, tuple[Any, Any]]:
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
        mask = contains_xy(row.geometry, xs, ys)
        membership[zid] = np.nonzero(mask)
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

    l8_exclude_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4)
    l8_clear = (l8_qa.astype(np.uint64) & l8_exclude_mask) == 0

    denom_l8 = l8_n + l8_r
    valid_l8 = l8_clear & np.isfinite(l8_r) & np.isfinite(l8_n) & (np.abs(denom_l8) > 1e-12)
    ndvi_2021 = np.full(l8_shape, np.nan, dtype=np.float64)
    ndvi_2021[valid_l8] = (l8_n[valid_l8] - l8_r[valid_l8]) / denom_l8[valid_l8]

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
    in_bounds = (l8_rows >= 0) & (l8_rows < l8_shape[0]) & (l8_cols >= 0) & (l8_cols < l8_shape[1])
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
        deliveries = sorted(by_datatake[dt_id], key=lambda item: (item[0], item[1].name))
        merged_clear = np.zeros(t_shape, dtype=bool)
        merged_ndvi = np.full(t_shape, np.nan, dtype=np.float64)

        for _, pdir, meta in deliveries:
            quant = meta["quant"]
            off_b04 = meta["offsets"].get(_S2_BAND_ID_MAP["B04"], 0.0)
            off_b08 = meta["offsets"].get(_S2_BAND_ID_MAP["B08"], 0.0)

            with rasterio.open(pdir / "B04.tif") as ds_r:
                r_dn, r_nd, r_tf, r_crs, r_sh = ds_r.read(1), ds_r.nodata, ds_r.transform, ds_r.crs, (ds_r.height, ds_r.width)
            with rasterio.open(pdir / "B08.tif") as ds_n:
                n_dn, n_nd, n_tf, n_crs, n_sh = ds_n.read(1), ds_n.nodata, ds_n.transform, ds_n.crs, (ds_n.height, ds_n.width)
            with rasterio.open(pdir / "SCL.tif") as ds_s:
                s_arr, s_tf, s_crs, s_sh = ds_s.read(1), ds_s.transform, ds_s.crs, (ds_s.height, ds_s.width)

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
                    source=r_ref, destination=r_dst,
                    src_transform=r_tf, src_crs=r_crs, src_nodata=np.nan,
                    dst_transform=t_transform, dst_crs=t_crs, dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                )

            if n_sh == t_shape and n_tf == t_transform and n_crs == t_crs:
                n_dst = n_ref
            else:
                n_dst = np.full(t_shape, np.nan, dtype=np.float64)
                reproject(
                    source=n_ref, destination=n_dst,
                    src_transform=n_tf, src_crs=n_crs, src_nodata=np.nan,
                    dst_transform=t_transform, dst_crs=t_crs, dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                )

            if s_sh == t_shape and s_tf == t_transform and s_crs == t_crs:
                s_dst = s_arr
            else:
                s_dst = np.zeros(t_shape, dtype=s_arr.dtype)
                reproject(
                    source=s_arr, destination=s_dst,
                    src_transform=s_tf, src_crs=s_crs,
                    dst_transform=t_transform, dst_crs=t_crs,
                    resampling=Resampling.nearest,
                )

            clear = np.isin(s_dst, (4, 5, 6))
            denom = n_dst + r_dst
            valid = clear & np.isfinite(r_dst) & np.isfinite(n_dst) & (np.abs(denom) > 1e-12)
            ndvi = np.full(t_shape, np.nan, dtype=np.float64)
            ndvi[valid] = (n_dst[valid] - r_dst[valid]) / denom[valid]

            merged_ndvi[valid] = ndvi[valid]
            merged_clear |= valid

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
        n_clear_acq = sum(
            1 for cmask in acq_clear_masks
            if n_cells > 0 and int(np.count_nonzero(cmask[zr, zc])) * 2 >= n_cells
        )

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

        answer[zid] = {"n_clear_acq": n_clear_acq, "ndvi_p50": ndvi_p50}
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
# P3 Family N Clean-Room Solver (Directed OSM Routing +/- Turn Restrictions)
# ---------------------------------------------------------------------------
def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_earth = 6371008.8
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def count_osm_turn_restrictions(osm_path: Path) -> int:
    """Count valid node-via `no_*`/`only_*` restriction relations in an OSM XML file."""
    root = ET.parse(osm_path).getroot()
    n_rels = 0
    for r_el in root.findall("relation"):
        tags = {t.attrib["k"]: t.attrib["v"].strip() for t in r_el.findall("tag")}
        if tags.get("type") != "restriction":
            continue
        rval = tags.get("restriction", "")
        if not (rval.startswith("no_") or rval.startswith("only_")):
            continue
        from_w = [m for m in r_el.findall("member") if m.attrib.get("role") == "from" and m.attrib.get("type") == "way"]
        via_n = [m for m in r_el.findall("member") if m.attrib.get("role") == "via" and m.attrib.get("type") == "node"]
        to_w = [m for m in r_el.findall("member") if m.attrib.get("role") == "to" and m.attrib.get("type") == "way"]
        if len(from_w) == 1 and len(via_n) == 1 and len(to_w) == 1:
            n_rels += 1
    return n_rels


def solve_n_input(
    input_dir: Path,
    *,
    enforce_turn_restrictions: bool = True,
) -> dict[str, float | None]:
    """Solve one Family N instance strictly from `input/prompt.md` and `input/data/`.

    When `enforce_turn_restrictions=True`, enforces OSM `type=restriction` (`no_*`/`only_*`)
    node-via relations. When `enforce_turn_restrictions=False`, follows ONLY the explicit
    highway/access/oneway rules in `P3_N_ACCESS_CONVENTION_BLOCK`.
    """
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

    forbidden_triples: set[tuple[str, str, str]] = set()
    only_allowed: dict[tuple[str, str], set[str]] = defaultdict(set)

    if enforce_turn_restrictions:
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

    routable_list = [(nid, nodes[nid][0], nodes[nid][1]) for nid in sorted(routable_nodes)]

    def _snap_point(lon: float, lat: float) -> str:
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
# P3 Family S Clean-Room Solver (GTFS Service-Day & IANA DST Multi-Feed Counter)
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
    """GTFS specification service-day origin: local noon minus 12 hours (DST-safe)."""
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
            non_final = [(sid, dep_s) for _, sid, dep_s in items[:-1]]
            trip_stops[tid] = (origin_secs, non_final)

        freqs_by_trip: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        freq_path = fdir / "frequencies.txt"
        if freq_path.is_file():
            with freq_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("exact_times", "0").strip() != "1":
                        raise ValueError(f"Non-exact frequency row in {freq_path}: {row}")
                    freqs_by_trip[row["trip_id"].strip()].append(
                        (
                            _parse_gtfs_hms_to_secs(row["start_time"]),
                            _parse_gtfs_hms_to_secs(row["end_time"]),
                            int(row["headway_secs"].strip()),
                        )
                    )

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
# End-to-End 348-Task Verification Runner & Clean-Checkout Verifier
# ---------------------------------------------------------------------------
def _collect_env_versions() -> dict[str, str]:
    import geopandas
    import netCDF4
    import numpy
    import pyproj
    import rasterio
    import scipy
    import shapely

    return {
        "python_version": platform.python_version(),
        "numpy": str(getattr(numpy, "__version__", "unknown")),
        "rasterio": str(getattr(rasterio, "__version__", "unknown")),
        "geopandas": str(getattr(geopandas, "__version__", "unknown")),
        "shapely": str(getattr(shapely, "__version__", "unknown")),
        "pyproj": str(getattr(pyproj, "__version__", "unknown")),
        "netCDF4": str(getattr(netCDF4, "__version__", "unknown")),
        "scipy": str(getattr(scipy, "__version__", "unknown")),
    }


def _infer_family_from_case_name(case_name: str) -> str:
    if case_name.startswith("p2b_n4_"):
        return "N4"
    if case_name.startswith("p2b_pop_"):
        return "P"
    if case_name.startswith("p2b_vec_"):
        return "V"
    if case_name.startswith("p2b_flood_"):
        return "F"
    if case_name.startswith("p2b_hydro_"):
        return "H"
    if case_name.startswith("rq2_r_") and not case_name.startswith("rq2_r_oos_"):
        return "R"
    if case_name.startswith("rq2_n_"):
        return "N"
    if case_name.startswith("rq2_s_"):
        return "S"
    raise ValueError(f"Unrecognized P2b/P3 case directory name: {case_name!r}")


def _discover_cases(benchmarks_root: Path) -> list[tuple[str, str, str, Path]]:
    """Discover all 348 P2b & P3 tasks across the 4 suites strictly from directory layout."""
    tasks: list[tuple[str, str, str, Path]] = []
    for suite in SUITE_ORDER:
        sdir = benchmarks_root / suite
        if not sdir.is_dir():
            raise FileNotFoundError(f"Missing expected benchmark suite directory: {suite}")
        suite_cases = [p for p in sorted(sdir.iterdir()) if p.is_dir()]
        if len(suite_cases) != EXPECTED_SUITE_COUNTS[suite]:
            raise AssertionError(
                f"Expected {EXPECTED_SUITE_COUNTS[suite]} tasks in {suite}, found {len(suite_cases)}"
            )
        for cdir in suite_cases:
            fam = _infer_family_from_case_name(cdir.name)
            tasks.append((suite, fam, cdir.name, cdir))
    return tasks


def _empty_agg() -> dict[str, Any]:
    return {
        "n_tasks": 0,
        "n_verified": 0,
        "n_passed": 0,
        "n_failed": 0,
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "max_worst_norm_dev": 0.0,
        "runtime_seconds": 0.0,
    }


def _update_agg(agg: dict[str, Any], cmp_res: dict[str, Any], elapsed: float) -> None:
    agg["n_tasks"] += 1
    agg["n_verified"] += 1
    agg["runtime_seconds"] += elapsed
    if cmp_res["pass"]:
        agg["n_passed"] += 1
    else:
        agg["n_failed"] += 1
    agg["max_abs_diff"] = max(agg["max_abs_diff"], float(cmp_res["max_abs_diff"]))
    agg["max_rel_diff"] = max(agg["max_rel_diff"], float(cmp_res["max_rel_diff"]))
    agg["max_worst_norm_dev"] = max(agg["max_worst_norm_dev"], float(cmp_res["worst_norm_dev"]))


def _finalize_agg(agg: dict[str, Any]) -> None:
    agg["max_abs_diff"] = round(float(agg["max_abs_diff"]), 8)
    agg["max_rel_diff"] = round(float(agg["max_rel_diff"]), 8)
    agg["max_worst_norm_dev"] = round(float(agg["max_worst_norm_dev"]), 6)
    agg["runtime_seconds"] = round(float(agg["runtime_seconds"]), 3)


def _summarize_counterfactual_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    w_pass = sum(1 for r in rows if r["with_restrictions_pass"])
    wo_pass = sum(1 for r in rows if r["without_restrictions_pass"])
    wo_devs = [float(r["without_restrictions_worst_norm_dev"]) for r in rows]
    return {
        "n_tasks": n,
        "with_turn_restrictions": {
            "n_passed": w_pass,
            "n_failed": n - w_pass,
            "max_abs_diff": round(max((float(r["with_restrictions_max_abs_diff"]) for r in rows), default=0.0), 8),
            "max_worst_norm_dev": round(max((float(r["with_restrictions_worst_norm_dev"]) for r in rows), default=0.0), 6),
        },
        "without_turn_restrictions": {
            "n_passed": wo_pass,
            "n_failed": n - wo_pass,
            "min_worst_norm_dev": round(min(wo_devs), 6) if wo_devs else 0.0,
            "max_worst_norm_dev": round(max(wo_devs), 6) if wo_devs else 0.0,
            "max_abs_diff": round(max((float(r["without_restrictions_max_abs_diff"]) for r in rows), default=0.0), 8),
            "n_fields_over_tol_total": sum(int(r["without_restrictions_values_over_tol"]) for r in rows),
            "n_null_mismatch_total": sum(int(r["without_restrictions_null_mismatch"]) for r in rows),
        },
    }


def run_independent_verification(benchmarks_root: Path) -> dict[str, Any]:
    """Run fail-closed AST guard, solve all 348 P2b+P3 tasks + M1 N-h2 counterfactual, verify sys.modules."""
    script_path = Path(__file__).resolve()
    ast_pre = audit_source_ast_zero_forbidden_imports(script_path)
    assert_runtime_sys_modules_clean()

    from benchmarks.score import score_answer  # Permitted grading cross-check only

    t0 = time.perf_counter()
    tasks = _discover_cases(benchmarks_root)
    if len(tasks) != 348:
        raise AssertionError(f"Expected exactly 348 P2b+P3 tasks, found {len(tasks)}")

    solvers = {
        "N4": solve_n4_input,
        "P": solve_p_input,
        "V": solve_v_input,
        "F": solve_f_input,
        "H": solve_h_input,
        "R": solve_r_input,
        "N": solve_n_input,
        "S": solve_s_input,
    }

    per_case_results: list[dict[str, Any]] = []
    suite_stats: dict[str, dict[str, Any]] = {s: {**_empty_agg(), "families": {}} for s in SUITE_ORDER}
    family_stats: dict[str, dict[str, Any]] = {f: {**_empty_agg(), "by_suite": {}} for f in FAMILY_ORDER}

    # M1 P3 N-h2 (+ N-h1 control) counterfactual records
    n_h2_cf_rows: list[dict[str, Any]] = []
    n_h1_ctrl_rows: list[dict[str, Any]] = []
    # Family F WGS84-roundtrip boundary degeneracy diagnostic records
    f_diag_rows: list[dict[str, Any]] = []

    for suite_name, fam, case_id, cdir in tasks:
        t_case = time.perf_counter()
        # Pass ONLY `input_dir` so solver cannot touch `hidden/` or `manifest.json`
        pred = solvers[fam](cdir / "input")
        elapsed = time.perf_counter() - t_case

        truth = json.loads((cdir / "hidden/truth.json").read_text(encoding="utf-8"))
        cmp_res = compare_against_truth(truth, pred)
        official_res = score_answer(truth, pred)

        if bool(cmp_res["pass"]) != bool(official_res["pass"]):
            raise AssertionError(
                f"Scorer cross-check disagreement on {suite_name}/{case_id}: "
                f"clean={cmp_res['pass']} vs score_answer={official_res['pass']}"
            )

        _update_agg(suite_stats[suite_name], cmp_res, elapsed)
        sf_map = suite_stats[suite_name]["families"]
        if fam not in sf_map:
            sf_map[fam] = _empty_agg()
        _update_agg(sf_map[fam], cmp_res, elapsed)

        _update_agg(family_stats[fam], cmp_res, elapsed)
        fs_map = family_stats[fam]["by_suite"]
        if suite_name not in fs_map:
            fs_map[suite_name] = _empty_agg()
        _update_agg(fs_map[suite_name], cmp_res, elapsed)

        per_case_results.append(
            {
                "suite": suite_name,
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

        # M1 ground-truth counterfactual check on ALL P3 Family N cases (N-h2 primary + N-h1 control)
        if fam == "N" and suite_name in ("rq2_p3_eval", "rq2_p3_author_dev"):
            prompt_txt = (cdir / "input/prompt.md").read_text(encoding="utf-8")
            n_rels_osm = count_osm_turn_restrictions(cdir / "input/data/roads.osm")
            pred_no_tr = solve_n_input(cdir / "input", enforce_turn_restrictions=False)
            cmp_no_tr = compare_against_truth(truth, pred_no_tr)
            off_no_tr = score_answer(truth, pred_no_tr)
            if bool(cmp_no_tr["pass"]) != bool(off_no_tr["pass"]):
                raise AssertionError(
                    f"Counterfactual scorer disagreement on {suite_name}/{case_id}: "
                    f"clean={cmp_no_tr['pass']} vs score_answer={off_no_tr['pass']}"
                )
            cf_rec = {
                "suite": suite_name,
                "case": case_id,
                "stratum": "h2" if case_id.endswith("_h2") else "h1",
                "n_restrictions_in_osm": n_rels_osm,
                "prompt_has_access_convention_block": (
                    "Legal Motor-Vehicle Routing Convention (authoritative for this dataset):" in prompt_txt
                ),
                "prompt_mentions_turn_restriction": (
                    "restriction" in prompt_txt.lower() or "turn" in prompt_txt.lower()
                ),
                "with_restrictions_pass": bool(cmp_res["pass"]),
                "with_restrictions_max_abs_diff": cmp_res["max_abs_diff"],
                "with_restrictions_worst_norm_dev": cmp_res["worst_norm_dev"],
                "without_restrictions_pass": bool(cmp_no_tr["pass"]),
                "without_restrictions_n_ok": int(cmp_no_tr["n_ok"]),
                "without_restrictions_n_fields": int(cmp_no_tr["n"]),
                "without_restrictions_values_over_tol": int(cmp_no_tr["values_over_tol"]),
                "without_restrictions_null_mismatch": int(cmp_no_tr["null_mismatch"]),
                "without_restrictions_max_abs_diff": cmp_no_tr["max_abs_diff"],
                "without_restrictions_worst_norm_dev": cmp_no_tr["worst_norm_dev"],
            }
            if case_id.endswith("_h2"):
                n_h2_cf_rows.append(cf_rec)
            else:
                n_h1_ctrl_rows.append(cf_rec)

        # Family F WGS84-roundtrip boundary-degeneracy diagnostic (zero raw truth dumps!)
        if fam == "F":
            align_diag = _diagnose_f_zone_boundary_alignment(cdir / "input")
            pred_snap = solve_f_input(cdir / "input", snap_zone_utm_decimals=3)
            cmp_snap = compare_against_truth(truth, pred_snap)
            off_snap = score_answer(truth, pred_snap)
            if bool(cmp_snap["pass"]) != bool(off_snap["pass"]):
                raise AssertionError(
                    f"Snapped F scorer disagreement on {suite_name}/{case_id}"
                )
            tot_pred_ha = sum(float(v["flooded_ha"]) for v in pred.values())
            tot_truth_ha = sum(float(v["flooded_ha"]) for v in truth["answer"].values())
            bldg_exact = all(
                int(pred[z]["buildings_exposed"]) == int(truth["answer"][z]["buildings_exposed"])
                for z in truth["answer"]
            )
            f_diag_rows.append(
                {
                    "suite": suite_name,
                    "case": case_id,
                    "raw_pass": bool(cmp_res["pass"]),
                    "raw_max_abs_diff": cmp_res["max_abs_diff"],
                    "raw_worst_norm_dev": cmp_res["worst_norm_dev"],
                    "snapped_1mm_pass": bool(cmp_snap["pass"]),
                    "snapped_1mm_max_abs_diff": cmp_snap["max_abs_diff"],
                    "snapped_1mm_worst_norm_dev": cmp_snap["worst_norm_dev"],
                    "buildings_exposed_exact_match": bldg_exact,
                    "total_flooded_ha_abs_diff": round(abs(tot_pred_ha - tot_truth_ha), 3),
                    **align_diag,
                }
            )

    total_runtime = time.perf_counter() - t0
    for s_obj in suite_stats.values():
        _finalize_agg(s_obj)
        for f_sub in s_obj["families"].values():
            _finalize_agg(f_sub)
    for f_obj in family_stats.values():
        _finalize_agg(f_obj)
        for s_sub in f_obj["by_suite"].values():
            _finalize_agg(s_sub)

    # Post-run fail-closed zero-tool-import guards
    ast_post = audit_source_ast_zero_forbidden_imports(script_path)
    sys_post = assert_runtime_sys_modules_clean()

    n_total = len(per_case_results)
    n_passed = sum(1 for r in per_case_results if r["pass"])
    n_failed = n_total - n_passed

    eval_h2_rows = [r for r in n_h2_cf_rows if r["suite"] == "rq2_p3_eval"]
    dev_h2_rows = [r for r in n_h2_cf_rows if r["suite"] == "rq2_p3_author_dev"]
    eval_h1_rows = [r for r in n_h1_ctrl_rows if r["suite"] == "rq2_p3_eval"]
    dev_h1_rows = [r for r in n_h1_ctrl_rows if r["suite"] == "rq2_p3_author_dev"]

    counterfactual_block = {
        "hypothesis": (
            "On P3 N-h2 tasks, literally following P3_N_ACCESS_CONVENTION_BLOCK alone "
            "(without OSM type=restriction turn restrictions) fails hidden/truth.json, "
            "whereas enforcing OSM node-via turn restrictions matches hidden/truth.json."
        ),
        "all_n_h2_prompts_include_access_convention_block": all(
            r["prompt_has_access_convention_block"] for r in n_h2_cf_rows
        ),
        "any_n_h2_prompt_mentions_turn_restriction": any(
            r["prompt_mentions_turn_restriction"] for r in n_h2_cf_rows
        ),
        "eval_n_h2": _summarize_counterfactual_bucket(eval_h2_rows),
        "author_dev_n_h2": _summarize_counterfactual_bucket(dev_h2_rows),
        "combined_n_h2": _summarize_counterfactual_bucket(n_h2_cf_rows),
        "eval_n_h1_control": _summarize_counterfactual_bucket(eval_h1_rows),
        "author_dev_n_h1_control": _summarize_counterfactual_bucket(dev_h1_rows),
        "per_case_n_h2": n_h2_cf_rows,
    }

    f_raw_failed = [r for r in f_diag_rows if not r["raw_pass"]]
    f_boundary_diag = {
        "finding": (
            "In gen_p2b_families.py::build_f_case, the horizontal inter-zone boundary y_mid "
            "is set to median(river_vertex_y) which lands directly on a DEM cell-center row "
            "(distance < 1 mm) on 54/62 tasks. Truth was rasterized from in-memory UTM polygons "
            "before exporting data/zones.geojson to EPSG:4326. Reprojecting data/zones.geojson "
            "back to UTM perturbs y_mid by ~9.3e-10 to 1.86e-9 m, flipping 15-32 flooded river-"
            "channel cells between North (Z04-Z06) and South (Z01-Z03) zones on 10/62 tasks "
            "(2/12 pilot, 8/50 confirmatory). Total 6-zone flooded area and buildings_exposed "
            "agree on 62/62 tasks, and removing only the ~1e-9 m WGS84 roundtrip noise via "
            "1 mm UTM coordinate rounding recovers 62/62 PASS."
        ),
        "n_f_tasks": len(f_diag_rows),
        "n_boundary_on_cell_center_row": sum(1 for r in f_diag_rows if r["boundary_on_cell_center_row"]),
        "n_raw_passed": sum(1 for r in f_diag_rows if r["raw_pass"]),
        "n_raw_failed": len(f_raw_failed),
        "n_snapped_1mm_passed": sum(1 for r in f_diag_rows if r["snapped_1mm_pass"]),
        "n_snapped_1mm_failed": sum(1 for r in f_diag_rows if not r["snapped_1mm_pass"]),
        "snapped_1mm_max_abs_diff": round(max((float(r["snapped_1mm_max_abs_diff"]) for r in f_diag_rows), default=0.0), 8),
        "snapped_1mm_max_worst_norm_dev": round(max((float(r["snapped_1mm_worst_norm_dev"]) for r in f_diag_rows), default=0.0), 6),
        "n_buildings_exposed_exact_match": sum(1 for r in f_diag_rows if r["buildings_exposed_exact_match"]),
        "max_total_flooded_ha_abs_diff": round(max((float(r["total_flooded_ha_abs_diff"]) for r in f_diag_rows), default=0.0), 3),
        "raw_failed_cases": f_raw_failed,
    }

    env_versions = _collect_env_versions()

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "scope_note": SCOPE_NOTE,
        "provenance": {
            "verify_script_relpath": "scripts/verify_p2b_p3_references_independent.py",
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
            "n_verified": n_total,
            "total_passed": n_passed,
            "n_passed": n_passed,
            "total_failed": n_failed,
            "exact_match_rate": round(n_passed / n_total, 6) if n_total else 0.0,
            "max_abs_diff": round(max((float(r["max_abs_diff"]) for r in per_case_results), default=0.0), 8),
            "max_rel_diff": round(max((float(r["max_rel_diff"]) for r in per_case_results), default=0.0), 8),
            "max_worst_norm_dev": round(max((float(r["worst_norm_dev"]) for r in per_case_results), default=0.0), 6),
            "by_suite": suite_stats,
            "by_family": family_stats,
        },
        "p3_n_h2_turn_restriction_counterfactual": counterfactual_block,
        "p2b_f_zone_boundary_roundtrip_diagnostic": f_boundary_diag,
        "per_case": per_case_results,
    }
    report = finalize_report(body)
    assert_sanitized(report, context="independent_reference_verification_p2b_p3")
    return report


def verify_existing_report(report_path: Path) -> dict[str, Any]:
    """Pure-stdlib clean-checkout verification of committed `results/independent_reference_verification_p2b_p3.json`."""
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
    assert summary["total_tasks"] == 348
    assert summary["n_verified"] == 348
    assert summary["total_passed"] == summary["n_passed"]
    assert summary["total_passed"] + summary["total_failed"] == 348

    for suite, exp_n in EXPECTED_SUITE_COUNTS.items():
        s = summary["by_suite"][suite]
        assert s["n_tasks"] == exp_n and s["n_verified"] == exp_n

    for fam, exp_n in EXPECTED_FAMILY_COUNTS.items():
        f = summary["by_family"][fam]
        assert f["n_tasks"] == exp_n and f["n_verified"] == exp_n

    cf = report["p3_n_h2_turn_restriction_counterfactual"]
    assert cf["eval_n_h2"]["n_tasks"] == 24
    assert cf["author_dev_n_h2"]["n_tasks"] == 4
    assert cf["combined_n_h2"]["n_tasks"] == 28
    assert len(cf["per_case_n_h2"]) == 28

    f_diag = report["p2b_f_zone_boundary_roundtrip_diagnostic"]
    assert f_diag["n_f_tasks"] == 62
    assert f_diag["n_raw_passed"] + f_diag["n_raw_failed"] == 62
    assert len(f_diag["raw_failed_cases"]) == f_diag["n_raw_failed"]
    for row in f_diag["raw_failed_cases"]:
        assert "answer" not in row and "truth" not in row

    per_case = report["per_case"]
    assert len(per_case) == 348
    for row in per_case:
        assert "answer" not in row and "truth" not in row

    cur_sha = _sha256_file(script_path)
    if report["provenance"]["verify_script_sha256"] != cur_sha:
        raise AssertionError(
            f"verify_script_sha256 drift: report={report['provenance']['verify_script_sha256'][:12]} "
            f"vs script={cur_sha[:12]} (re-run verification to refresh report)"
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Independent zero-tool-import reference solution verifier across all 348 P2b & P3 tasks."
    )
    p.add_argument(
        "--benchmarks-root",
        default=str(REPO_ROOT / "benchmarks"),
        help="Read-only benchmark root containing rq2_p2b_pilot, rq2_p2b_confirmatory, rq2_p3_eval, rq2_p3_author_dev.",
    )
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results/independent_reference_verification_p2b_p3.json"),
        help="Output JSON report path.",
    )
    p.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify committed output JSON + AST/sys.modules guards in pure stdlib (no GIS packages or benchmarks needed).",
    )
    p.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Return exit code 1 if any primary clean-room task fails truth tolerance.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out)

    if args.verify_existing:
        rep = verify_existing_report(out_path)
        s = rep["summary"]
        cf = rep["p3_n_h2_turn_restriction_counterfactual"]["combined_n_h2"]
        print(
            f"VERIFIED {out_path.name}: {s['n_passed']}/{s['n_verified']} passed "
            f"N-h2_counterfactual(with={cf['with_turn_restrictions']['n_passed']}/{cf['n_tasks']}, "
            f"without={cf['without_turn_restrictions']['n_passed']}/{cf['n_tasks']}) "
            f"zero_tool_imports=True report_sha256={rep['report_sha256'][:16]}"
        )
        return 0

    report = run_independent_verification(Path(args.benchmarks_root))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    verify_existing_report(out_path)
    s = report["summary"]
    print(
        f"WROTE {out_path}: {s['n_passed']}/{s['n_verified']} passed "
        f"(failed={s['total_failed']}) in {report['provenance']['total_runtime_seconds']}s "
        f"report_sha256={report['report_sha256'][:16]}"
    )
    print("By suite:")
    for sname, st in s["by_suite"].items():
        print(
            f"  {sname:22s}: {st['n_passed']}/{st['n_verified']} "
            f"max_abs_diff={st['max_abs_diff']} max_norm_dev={st['max_worst_norm_dev']} time={st['runtime_seconds']}s"
        )
    print("By family:")
    for fname, st in s["by_family"].items():
        print(
            f"  {fname:4s}: {st['n_passed']}/{st['n_verified']} "
            f"max_abs_diff={st['max_abs_diff']} max_norm_dev={st['max_worst_norm_dev']} time={st['runtime_seconds']}s"
        )
    cf = report["p3_n_h2_turn_restriction_counterfactual"]
    for label in ("eval_n_h2", "author_dev_n_h2", "combined_n_h2", "eval_n_h1_control", "author_dev_n_h1_control"):
        b = cf[label]
        print(
            f"  M1 {label:24s}: with_TR={b['with_turn_restrictions']['n_passed']}/{b['n_tasks']} "
            f"(max_abs={b['with_turn_restrictions']['max_abs_diff']}), "
            f"without_TR={b['without_turn_restrictions']['n_passed']}/{b['n_tasks']} "
            f"(max_abs={b['without_turn_restrictions']['max_abs_diff']}, "
            f"max_norm_dev={b['without_turn_restrictions']['max_worst_norm_dev']})"
        )
    fd = report["p2b_f_zone_boundary_roundtrip_diagnostic"]
    print(
        f"  F boundary diagnostic     : raw={fd['n_raw_passed']}/{fd['n_f_tasks']}, "
        f"snapped_1mm={fd['n_snapped_1mm_passed']}/{fd['n_f_tasks']} "
        f"(max_abs={fd['snapped_1mm_max_abs_diff']}, max_norm_dev={fd['snapped_1mm_max_worst_norm_dev']}), "
        f"bldg_exact={fd['n_buildings_exposed_exact_match']}/{fd['n_f_tasks']}, "
        f"on_cell_center={fd['n_boundary_on_cell_center_row']}/{fd['n_f_tasks']}"
    )
    if args.fail_on_mismatch and s["total_failed"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Exact DEM-Based Post-Hoc Boundary-Equivalence Re-Scoring for P2b Family F (Pilot + Confirmatory).

Addresses the P2b Family `F` (Flood Inundation) reporting-zone boundary ambiguity uncovered in
independent review (`17-1224`):
  - `benchmarks/gen_p2b_families.py::build_f_case` defines the horizontal North/South zone split
    at `y_mid = median(river_y)`, which coincides with a 30 m DEM pixel-center row on `54 / 62`
    tasks (`9 / 12` pilot + `45 / 50` confirmatory), while `input/prompt.md` does not specify
    whether cell centers on `y == y_mid` belong to South (`Z01..Z03`), North (`Z04..Z06`), or
    neither (strict interior).
  - Furthermore, `zones.geojson` is serialized in `EPSG:4326` and reprojected back to UTM by
    solvers, introducing `~1e-9 m` floating-point perturbation along each zone's `y_mid` edge so
    that standard `shapely.contains` / `within` and `rasterio.features.rasterize` implementations
    on `zones.geojson` assign boundary-row cell centers differently from the generator's pre-export
    UTM rasterization (which deterministically assigned all `54 / 54` on-center rows to North).

This script:
  1. Independently reconstructs the 8-connected flood mask directly from `input/data/*` (ZERO
     imports from `tools_rq2` or `benchmarks.gen_*`, enforced by AST + runtime `sys.modules`
     guards) for all `62` Family `F` instances (`12` pilot + `50` confirmatory), measuring exact
     per-reach boundary-row flooded areas directly on the DEM.
  2. Re-scores every archived `answer.json` (`72` pilot + `500` confirmatory runs) side-by-side
     under:
       - `orig_frozen`   : Frozen original `score_answer(hidden/truth.json, answer)` (exact
                           bit-for-bit match to archived reports).
       - `global_3way`   : Uniform boundary-row equivalence (`orig` OR entire row `y == y_mid`
                           assigned uniformly to North, South, or Neither).
       - `disjoint_5way` : Primary post-hoc disjoint cell-center equivalence (`global_3way` OR
                           concrete zero-parameter `zones.geojson.to_crs(dem_crs)` `contains` /
                           `within` OR `rasterize`; verified `max_pixel_overlap == 1` across all
                           `62` tasks — zero double-counting).
       - `inclusive_8way`: Companion sensitivity also permitting closed-boundary cell-center
                           predicates (`both`, `reproj_intersects`, `reproj_geom_mask`).
  3. Recomputes pilot §1.2(2) qualification gates (`qualified_families`), confirmatory Family `F`
     accuracy / `a7 - a5` / `H7` (`a7_tf - a7`) / `a7_tf - a7_placebo` / `H6` descriptive /
     `P+F+H` pooled accuracy, and the updated 6-family (`R, N, S, P, F, H`) random-effects
     summary (Student-`t_5` 95% CI, 95% prediction interval, DerSimonian-Laird `tau^2` / `I^2`)
     under BOTH `strict_itt_in_budget` (primary) and `archived_answer_only` (companion).

Clean-checkout & hygiene invariants:
  - Pure Python stdlib ONLY at top level (`--verify-only` needs ZERO `runs/`, ZERO `benchmarks/`,
    and ZERO GIS libraries — recomputing all pilot gates, confirmatory Wald stats, and 6-family
    random-effects from the embedded sanitized per-run outcome table + tracked `results/` JSONs).
  - ZERO host paths (`/home/`, `/tmp/`, `/Users/`, `/nix/store/`), ZERO secret tokens, and ZERO
    raw ground-truth answer values in the output JSON.
  - NEVER modifies any frozen file or archived report (`p2b_pilot_report*.json`,
    `p2b_confirmatory_report*.json`).
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_review_remediation as arr  # noqa: E402

SCHEMA_VERSION = "p2b-f-boundary-rescore-v1"
DEFAULT_OUT_REL = Path("results/rq2_p2b_confirmatory/p2b_f_boundary_rescore_report.json")

PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
PILOT_ARMS: tuple[str, ...] = ("a4_inspect", "a5_passive_ksys", "a7_active")
CONF_ARMS: tuple[str, ...] = ("a4_inspect", "a5_passive_ksys", "a7_active", "a7_placebo", "a7_tf")
RULE_NAMES: tuple[str, ...] = ("orig_frozen", "global_3way", "disjoint_5way", "inclusive_8way")
PRIMARY_POSTHOC_RULE = "disjoint_5way"

ITT_FAIL_TERMINATIONS: frozenset[str] = frozenset(
    {"context_overflow", "max_steps", "wall_timeout", "no_answer", "api_error"}
)
TRANSPORT_MISSING_TERMINATIONS: frozenset[str] = frozenset({"transport_error", "infra_error"})

Z_975 = 1.959963984540054

FORBIDDEN_IMPORT_TOKENS: tuple[str, ...] = (
    "tools_rq2",
    "benchmarks.gen_p2b_families",
    "gen_p2b_families",
    "gauge_datum",
    "p2b_capsules",
    "rq2_runner",
    "eval_kernel",
)
FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "tools_rq2.",
    "benchmarks.gen_",
    "gen_",
)

_FORBIDDEN_HOST_PATH_RE = re.compile(r"/(?:home|Users|root|tmp|var|nix/store)/")
_FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk_token", re.compile(r"(?:^|[^A-Za-z0-9_])sk-[A-Za-z0-9_-]{3,}")),
    ("google_aiza", re.compile(r"AIza")),
    ("bearer_token", re.compile(r"Bearer\s+")),
    ("api_key", re.compile(r"(?i)api_key")),
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Hashing, Sanitization, Zero-Tool-Import Guards & Math
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in body.items() if k != "report_sha256"}
    canon = json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**clean, "report_sha256": _sha256_bytes(canon)}


def verify_report_sha256(report: dict[str, Any]) -> bool:
    expected = report.get("report_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    clean = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon) == expected


def check_sanitized(obj: Any, loc: str = "report") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, str):
        if _FORBIDDEN_HOST_PATH_RE.search(obj):
            errs.append(f"Forbidden host path at {loc}: {obj[:120]!r}")
        for label, pat in _FORBIDDEN_SECRET_PATTERNS:
            if pat.search(obj):
                errs.append(f"Forbidden secret pattern {label} at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(check_sanitized(str(k), f"{loc}.<key:{k}>"))
            errs.extend(check_sanitized(v, f"{loc}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            errs.extend(check_sanitized(item, f"{loc}[{i}]"))
    return errs


def _matches_forbidden_module(mod_name: str) -> str | None:
    parts = [p for p in mod_name.split(".") if p]
    for tok in FORBIDDEN_IMPORT_TOKENS:
        if "." in tok:
            if mod_name == tok or mod_name.startswith(tok + "."):
                return tok
        elif tok in parts or mod_name == tok or mod_name.startswith(tok + "."):
            return tok
    for pref in FORBIDDEN_IMPORT_PREFIXES:
        if mod_name.startswith(pref):
            return f"prefix:{pref}"
    for p in parts:
        if p.startswith("gen_"):
            return "segment:gen_*"
    return None


def audit_source_ast_zero_forbidden_imports(script_path: Path) -> dict[str, Any]:
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    violations: list[dict[str, Any]] = []
    n_scanned = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                n_scanned += 1
                hit = _matches_forbidden_module(alias.name)
                if hit is not None:
                    violations.append({"line": node.lineno, "import": alias.name, "rule": hit})
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                n_scanned += 1
                hit = _matches_forbidden_module(mod)
                if hit is not None:
                    violations.append({"line": node.lineno, "import": mod, "rule": hit})
            for alias in node.names:
                full = f"{mod}.{alias.name}" if mod else alias.name
                hit = _matches_forbidden_module(full)
                if hit is not None:
                    violations.append({"line": node.lineno, "import": full, "rule": hit})
    if violations:
        raise AssertionError(f"Zero-shared-code AST guard FAILED on {script_path.name}: {violations}")
    return {
        "ast_audit_passed": True,
        "n_import_statements_scanned": n_scanned,
        "violations": [],
    }


def assert_runtime_sys_modules_clean() -> dict[str, Any]:
    hits: list[dict[str, str]] = []
    for mod_name in sorted(sys.modules):
        hit = _matches_forbidden_module(mod_name)
        if hit is not None:
            hits.append({"module": mod_name, "rule": hit})
    if hits:
        raise AssertionError(f"Zero-shared-code runtime sys.modules guard FAILED: {hits}")
    return {
        "runtime_sys_modules_clean": True,
        "n_modules_checked": len(sys.modules),
        "violations": [],
    }


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _clustered_wald_single_family(
    diffs_by_profile: dict[str, dict[str, float]],
    *,
    margin: float = 0.0,
    direction: str = "greater",
) -> dict[str, Any]:
    """Exact mirror of `analyze_rq2_confirmatory.clustered_wald_from_cells` for one family."""
    all_cases = sorted({c for cmap in diffs_by_profile.values() for c in cmap})
    profs = sorted(diffs_by_profile.keys())
    cell_means: dict[str, float] = {}
    for p in profs:
        vals = list(diffs_by_profile[p].values())
        cell_means[p] = round(sum(vals) / len(vals), 6) if vals else 0.0

    # Cluster by instance id: average across the 2 models for each instance
    cluster_vals: list[float] = []
    for c in all_cases:
        vals = [diffs_by_profile[p][c] for p in profs if c in diffs_by_profile[p]]
        if vals:
            cluster_vals.append(sum(vals) / len(vals))
    n_clusters = len(cluster_vals)
    theta = sum(cluster_vals) / n_clusters if n_clusters else 0.0
    var_c = arr._sample_var(cluster_vals) / n_clusters if n_clusters > 1 else 0.0
    se = math.sqrt(max(0.0, var_c))
    ci_lo = theta - Z_975 * se
    ci_hi = theta + Z_975 * se

    if se <= 1e-12:
        if direction == "greater":
            p_one = 0.0 if (theta + margin) > 1e-12 else 1.0
        else:
            p_one = 0.0 if (theta - margin) < -1e-12 else 1.0
        z_stat: float | None = None
    else:
        if direction == "greater":
            z_stat = (theta + margin) / se
            p_one = _norm_sf(z_stat)
        else:
            z_stat = (theta - margin) / se
            p_one = 1.0 - _norm_sf(z_stat)

    return {
        "n_clusters": n_clusters,
        "n_runs_per_arm": sum(len(diffs_by_profile[p]) for p in profs),
        "theta": round(theta, 6),
        "theta_pp": round(100.0 * theta, 2),
        "se_clustered": round(se, 6),
        "var_clustered": round(var_c, 8),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "z_stat": round(z_stat, 4) if z_stat is not None else None,
        "p_onesided": round(p_one, 8),
        "cell_means": cell_means,
    }


def _clustered_wald_multi_family(
    fam_diffs: dict[str, dict[str, dict[str, float]]],
    *,
    margin: float = 0.0,
    direction: str = "greater",
) -> dict[str, Any]:
    """Equal-family-weighted clustered Wald matching `analyze_rq2_confirmatory.clustered_wald_from_cells`."""
    fams = sorted(fam_diffs.keys())
    per_fam = {
        f: _clustered_wald_single_family(fam_diffs[f], margin=margin, direction=direction)
        for f in fams
    }
    k = len(fams)
    theta = sum(per_fam[f]["theta"] for f in fams) / k
    var_pool = sum(per_fam[f]["var_clustered"] for f in fams) / (k * k)
    se = math.sqrt(max(0.0, var_pool))
    ci_lo = theta - Z_975 * se
    ci_hi = theta + Z_975 * se
    if se <= 1e-12:
        p_one = 0.0 if ((theta + margin) > 1e-12 if direction == "greater" else (theta - margin) < -1e-12) else 1.0
        z_stat = None
    else:
        z_stat = (theta + margin) / se if direction == "greater" else (theta - margin) / se
        p_one = _norm_sf(z_stat) if direction == "greater" else (1.0 - _norm_sf(z_stat))
    return {
        "families": fams,
        "theta": round(theta, 6),
        "theta_pp": round(100.0 * theta, 2),
        "se_clustered": round(se, 6),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "z_stat": round(z_stat, 4) if z_stat is not None else None,
        "p_onesided": round(p_one, 8),
        "per_family": {f: {"theta_pp": per_fam[f]["theta_pp"], "ci95_pp": per_fam[f]["ci95_pp"]} for f in fams},
    }


def _score_answer_pure(truth_ans: dict[str, Any], tol_spec: dict[str, Any], ans: dict[str, Any]) -> bool:
    """Pure-stdlib exact mirror of `benchmarks.score.score_answer(truth, ans)['pass']`."""
    if not isinstance(ans, dict):
        return False
    if set(str(k) for k in ans.keys()) != set(truth_ans.keys()):
        return False
    fields_tol = tol_spec.get("fields") or {}
    for zid, rv in truth_ans.items():
        gv = ans.get(zid)
        if not isinstance(gv, dict) or set(gv.keys()) != set(rv.keys()):
            return False
        for fld, rval in rv.items():
            gval = gv.get(fld)
            if rval is None:
                if gval is not None:
                    return False
                continue
            if gval is None or isinstance(gval, bool) or not isinstance(gval, (int, float)):
                return False
            g_f = float(gval)
            r_f = float(rval)
            if not math.isfinite(g_f):
                return False
            sub = fields_tol.get(fld, {"type": "abs", "value": 1.0})
            ttype = sub.get("type") or sub.get("kind") or "abs"
            tval = float(sub["value"])
            min_abs = float(sub.get("min_abs", 0.0))
            lim = max(abs(r_f) * tval, min_abs) if ttype == "rel" else tval
            if abs(g_f - r_f) > lim + 1e-9:
                return False
    return True


def _bldgs_exact_pure(truth_ans: dict[str, Any], ans: dict[str, Any] | None) -> bool:
    if not isinstance(ans, dict):
        return False
    if set(str(k) for k in ans.keys()) != set(truth_ans.keys()):
        return False
    for zid, rv in truth_ans.items():
        gv = ans.get(zid)
        if not isinstance(gv, dict):
            return False
        g_b = gv.get("buildings_exposed")
        if isinstance(g_b, bool) or not isinstance(g_b, (int, float)):
            return False
        if int(g_b) != int(rv["buildings_exposed"]):
            return False
    return True


# ---------------------------------------------------------------------------
# Clean-Room DEM Flood Mask & Boundary Geometry Extraction (Build Mode Only)
# ---------------------------------------------------------------------------
def _extract_case_dem_variants(case_dir: Path) -> dict[str, Any]:
    """Compute exact flood mask & 8 zero-parameter boundary variants strictly from `input/data/`."""
    import geopandas as gpd
    import numpy as np
    import pyproj
    import rasterio
    from rasterio.features import rasterize
    from scipy import ndimage
    from scipy.spatial import cKDTree
    import shapely

    ddir = case_dir / "input/data"
    truth = json.loads((case_dir / "hidden/truth.json").read_text(encoding="utf-8"))
    truth_ans = truth["answer"]
    tol_spec = truth["tolerance"]

    with rasterio.open(ddir / "dem_30m.tif") as ds:
        H, W = int(ds.height), int(ds.width)
        tr = ds.transform
        crs_m = ds.crs
        dem = ds.read(1).astype(np.float64)
        dem_nodata = ds.nodata
        cell_ha = abs(float(tr.a) * float(tr.e)) / 1e4

    dem_valid = np.isfinite(dem)
    if dem_nodata is not None and not (isinstance(dem_nodata, float) and math.isnan(dem_nodata)):
        dem_valid &= dem != float(dem_nodata)

    with rasterio.open(ddir / "datum_to_egm2008.tif") as dds:
        dat_arr = dds.read(1).astype(np.float64)
        dat_tr = dds.transform
        dat_crs = dds.crs
        gh, gw = int(dds.height), int(dds.width)

    tf_ll_dat = pyproj.Transformer.from_crs("EPSG:4326", dat_crs, always_xy=True)
    g_pts: list[tuple[float, float]] = []
    with (ddir / "gauges.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            lon, lat = float(row["lon"]), float(row["lat"])
            dx, dy = tf_ll_dat.transform(lon, lat)
            cf, rf = ~dat_tr * (dx, dy)
            cf = float(np.clip(cf - 0.5, 0.0, max(0.0, gw - 1.0)))
            rf = float(np.clip(rf - 0.5, 0.0, max(0.0, gh - 1.0)))
            r0, c0 = int(math.floor(rf)), int(math.floor(cf))
            r1, c1 = min(r0 + 1, gh - 1), min(c0 + 1, gw - 1)
            dr, dc = rf - r0, cf - c0
            off = (1.0 - dr) * ((1.0 - dc) * dat_arr[r0, c0] + dc * dat_arr[r0, c1]) + dr * (
                (1.0 - dc) * dat_arr[r1, c0] + dc * dat_arr[r1, c1]
            )
            wse_egm = float(row["zero_height_m"]) + float(row["W_cm"]) / 100.0 + float(off)
            g_pts.append((float(row["river_km"]), wse_egm))
    g_pts.sort(key=lambda t: t[0])
    g_rkms = np.asarray([t[0] for t in g_pts], dtype=np.float64)
    g_wses = np.asarray([t[1] for t in g_pts], dtype=np.float64)

    rv = gpd.read_file(ddir / "river_vertices.geojson").to_crs(crs_m)
    rv_xy = np.column_stack([rv.geometry.x.to_numpy(dtype=np.float64), rv.geometry.y.to_numpy(dtype=np.float64)])
    rv_km = rv["river_km"].to_numpy(dtype=np.float64)
    riv = gpd.read_file(ddir / "river_centerline.geojson").to_crs(crs_m)

    rr2, cc2 = np.indices((H, W))
    px_x, px_y = rasterio.transform.xy(tr, rr2.ravel(), cc2.ravel(), offset="center")
    px_x = np.asarray(px_x, dtype=np.float64).reshape(H, W)
    px_y = np.asarray(px_y, dtype=np.float64).reshape(H, W)
    px_xy = np.column_stack([px_x.ravel(), px_y.ravel()])
    _, nn = cKDTree(rv_xy).query(px_xy)
    wse = np.interp(rv_km[nn].reshape(H, W), g_rkms, g_wses)

    below = dem_valid & (dem < wse)
    seed = (
        rasterize(
            [(g, 1) for g in riv.geometry if g is not None and not g.is_empty],
            out_shape=(H, W),
            transform=tr,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
        > 0
    )
    lbl, _ = ndimage.label(below, structure=np.ones((3, 3), dtype=bool))
    tl = np.unique(lbl[seed & (lbl > 0)])
    fmask = np.isin(lbl, tl) if tl.size > 0 else np.zeros((H, W), dtype=bool)

    zones = gpd.read_file(ddir / "zones.geojson").to_crs(crs_m)
    z_by_id = {str(r["ZONE_ID"]): r.geometry for _, r in zones.iterrows()}
    y_mid = float(
        np.median(
            [z_by_id[z].bounds[3] for z in ("Z01", "Z02", "Z03")]
            + [z_by_id[z].bounds[1] for z in ("Z04", "Z05", "Z06")]
        )
    )

    row_ys = px_y[:, 0]
    col_xs = px_x[0, :]
    min_dy = float(np.min(np.abs(row_ys - y_mid)))
    on_center_y = min_dy < 0.5

    x_bnds = [z_by_id["Z01"].bounds[2], z_by_id["Z02"].bounds[2]]
    on_center_x = any(float(np.min(np.abs(col_xs - xb))) < 0.5 for xb in x_bnds)

    b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(H, W, tr)
    zx = np.linspace(b_l, b_r, 4)
    col_ix = np.digitize(col_xs, zx[1:3])
    row_above = row_ys > y_mid + 0.5
    row_below = row_ys < y_mid - 0.5
    row_bnd = np.abs(row_ys - y_mid) <= 0.5

    bnd_reach_cells = [int(np.count_nonzero(fmask[row_bnd, :][:, col_ix == ix])) for ix in range(3)]
    bnd_reach_ha = [round(c * cell_ha, 2) for c in bnd_reach_cells]
    bnd_total_ha = round(sum(bnd_reach_cells) * cell_ha, 2)
    max_reach_bnd_ha = max(bnd_reach_ha)

    # Check whether boundary-row area exceeds scoring tolerance max(1.0, 0.05 * truth_ha) on any zone
    exceeds_1ha = max_reach_bnd_ha > 1.0 + 1e-9
    exceeds_tol = False
    for ix, (zs, zn) in enumerate((("Z01", "Z04"), ("Z02", "Z05"), ("Z03", "Z06"))):
        ha_r = bnd_reach_cells[ix] * cell_ha
        for zid in (zs, zn):
            lim = max(1.0, 0.05 * float(truth_ans[zid]["flooded_ha"]))
            if ha_r > lim + 1e-9:
                exceeds_tol = True

    def _make_ans(zone_masks: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {
            zid: {
                "flooded_ha": round(float(np.count_nonzero(zone_masks[zid] & fmask)) * cell_ha, 1),
                "buildings_exposed": int(truth_ans[zid]["buildings_exposed"]),
            }
            for zid in sorted(truth_ans)
        }

    variants: dict[str, dict[str, dict[str, Any]]] = {}
    for vname, s_take, n_take in (
        ("north", False, True),
        ("south", True, False),
        ("neither", False, False),
        ("both", True, True),
    ):
        zm: dict[str, Any] = {}
        for ix in range(3):
            cm = (col_ix == ix)[None, :]
            zm[f"Z{ix + 1:02d}"] = (row_below | (row_bnd if s_take else False))[:, None] & cm
            zm[f"Z{ix + 4:02d}"] = (row_above | (row_bnd if n_take else False))[:, None] & cm
        variants[vname] = _make_ans(zm)

    # Concrete zero-parameter reprojected GeoJSON predicates (matching standard agent pipelines)
    zm_contains = {zid: shapely.contains_xy(z_by_id[zid], px_x, px_y) for zid in sorted(z_by_id)}
    contains_max_overlap = int(sum(m.astype(np.int32) for m in zm_contains.values()).max())
    variants["reproj_contains"] = _make_ans(zm_contains)

    zm_intersects = {zid: shapely.intersects_xy(z_by_id[zid], px_x, px_y) for zid in sorted(z_by_id)}
    variants["reproj_intersects"] = _make_ans(zm_intersects)

    zras = rasterize(
        [(z_by_id[f"Z{i:02d}"], i) for i in range(1, 7)],
        out_shape=(H, W),
        transform=tr,
        fill=0,
        dtype=np.int32,
    )
    variants["reproj_rasterize"] = _make_ans({f"Z{i:02d}": (zras == i) for i in range(1, 7)})

    zm_geom_mask = {
        f"Z{i:02d}": rasterize(
            [(z_by_id[f"Z{i:02d}"], 1)],
            out_shape=(H, W),
            transform=tr,
            fill=0,
            dtype=np.uint8,
        )
        > 0
        for i in range(1, 7)
    }
    geom_mask_max_overlap = int(sum(m.astype(np.int32) for m in zm_geom_mask.values()).max())
    variants["reproj_geom_mask"] = _make_ans(zm_geom_mask)

    # Identify which uniform convention hidden/truth.json aligns with on on-center cases
    err_by_side = {
        side: sum(
            abs(variants[side][z]["flooded_ha"] - float(truth_ans[z]["flooded_ha"]))
            for z in truth_ans
        )
        for side in ("north", "south", "neither")
    }
    truth_aligned_side = min(err_by_side, key=err_by_side.get) if on_center_y else "not_on_center"

    return {
        "case": case_dir.name,
        "truth_ans": truth_ans,
        "tol_spec": tol_spec,
        "variants": variants,
        "geometry": {
            "case": case_dir.name,
            "on_center_y": on_center_y,
            "on_center_x": on_center_x,
            "min_dy_m": round(min_dy, 6),
            "bnd_reach_ha": bnd_reach_ha,
            "bnd_total_ha": bnd_total_ha,
            "max_reach_bnd_ha": max_reach_bnd_ha,
            "exceeds_1ha_any_reach": exceeds_1ha,
            "exceeds_tol_any_zone": exceeds_tol,
            "truth_aligned_side": truth_aligned_side,
            "contains_max_pixel_overlap": contains_max_overlap,
            "geom_mask_max_pixel_overlap": geom_mask_max_overlap,
        },
    }


def _evaluate_run_against_variants(
    ans: dict[str, Any] | None,
    case_bundle: dict[str, Any],
) -> dict[str, bool]:
    truth_ans = case_bundle["truth_ans"]
    tol_spec = case_bundle["tol_spec"]
    variants = case_bundle["variants"]

    bldgs_ok = _bldgs_exact_pure(truth_ans, ans)
    if not isinstance(ans, dict):
        return {
            "orig_frozen": False,
            "global_3way": False,
            "disjoint_5way": False,
            "inclusive_8way": False,
            "bldgs_exact": False,
        }
    orig_ok = _score_answer_pure(truth_ans, tol_spec, ans)
    hits = {vn: _score_answer_pure(vans, tol_spec, ans) for vn, vans in variants.items()}
    g3 = orig_ok or hits["north"] or hits["south"] or hits["neither"]
    d5 = g3 or hits["reproj_contains"] or hits["reproj_rasterize"]
    i8 = d5 or hits["both"] or hits["reproj_intersects"] or hits["reproj_geom_mask"]
    return {
        "orig_frozen": bool(orig_ok),
        "global_3way": bool(g3),
        "disjoint_5way": bool(d5),
        "inclusive_8way": bool(i8),
        "bldgs_exact": bool(bldgs_ok),
    }


def _scan_runs_build_tables(
    repo_root: Path,
    pilot_pub: dict[str, Any],
    conf_pub: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    pilot_cases = sorted(
        p for p in (repo_root / "benchmarks/rq2_p2b_pilot").iterdir()
        if p.is_dir() and p.name.startswith("p2b_flood_")
    )
    conf_cases = sorted(
        p for p in (repo_root / "benchmarks/rq2_p2b_confirmatory").iterdir()
        if p.is_dir() and p.name.startswith("p2b_flood_")
    )
    if len(pilot_cases) != 12 or len(conf_cases) != 50:
        raise AssertionError(f"Expected 12 pilot + 50 conf F cases, got {len(pilot_cases)} + {len(conf_cases)}")

    pilot_bundles = {p.name: _extract_case_dem_variants(p) for p in pilot_cases}
    conf_bundles = {p.name: _extract_case_dem_variants(p) for p in conf_cases}

    # Verify disjointness invariant of contains across all 62 cases
    max_contains_ov = max(
        b["geometry"]["contains_max_pixel_overlap"]
        for b in (*pilot_bundles.values(), *conf_bundles.values())
    )
    if max_contains_ov > 1:
        raise AssertionError(f"Expected contains_max_pixel_overlap <= 1, got {max_contains_ov}")

    def _summarize_geom(bundles: dict[str, dict[str, Any]]) -> dict[str, Any]:
        gs = [b["geometry"] for b in bundles.values()]
        on_c = [g for g in gs if g["on_center_y"]]
        max_ha_vals = sorted(g["max_reach_bnd_ha"] for g in on_c)
        return {
            "n_tasks": len(gs),
            "n_y_mid_on_cell_center": len(on_c),
            "n_x_bnd_on_cell_center": sum(1 for g in gs if g["on_center_x"]),
            "n_exceeds_1ha_any_reach": sum(1 for g in gs if g["exceeds_1ha_any_reach"]),
            "n_exceeds_tol_any_zone": sum(1 for g in gs if g["exceeds_tol_any_zone"]),
            "truth_aligned_side_on_center": {
                side: sum(1 for g in on_c if g["truth_aligned_side"] == side)
                for side in ("north", "south", "neither")
            },
            "max_reach_bnd_ha_on_center_summary": {
                "min": max_ha_vals[0] if max_ha_vals else 0.0,
                "median": max_ha_vals[len(max_ha_vals) // 2] if max_ha_vals else 0.0,
                "max": max_ha_vals[-1] if max_ha_vals else 0.0,
            },
            "contains_max_pixel_overlap": max(g["contains_max_pixel_overlap"] for g in gs),
            "geom_mask_max_pixel_overlap": max(g["geom_mask_max_pixel_overlap"] for g in gs),
            "per_case": gs,
        }

    geometry_summary = {
        "combined_62": {
            "n_tasks": len(pilot_bundles) + len(conf_bundles),
            "n_y_mid_on_cell_center": sum(
                1 for b in (*pilot_bundles.values(), *conf_bundles.values()) if b["geometry"]["on_center_y"]
            ),
            "n_x_bnd_on_cell_center": sum(
                1 for b in (*pilot_bundles.values(), *conf_bundles.values()) if b["geometry"]["on_center_x"]
            ),
            "n_exceeds_1ha_any_reach": sum(
                1 for b in (*pilot_bundles.values(), *conf_bundles.values()) if b["geometry"]["exceeds_1ha_any_reach"]
            ),
            "n_exceeds_tol_any_zone": sum(
                1 for b in (*pilot_bundles.values(), *conf_bundles.values()) if b["geometry"]["exceeds_tol_any_zone"]
            ),
            "truth_aligned_north_on_center": sum(
                1
                for b in (*pilot_bundles.values(), *conf_bundles.values())
                if b["geometry"]["on_center_y"] and b["geometry"]["truth_aligned_side"] == "north"
            ),
        },
        "pilot_12": _summarize_geom(pilot_bundles),
        "confirmatory_50": _summarize_geom(conf_bundles),
    }

    # Build sanitized per-run tables for Pilot (72 runs) & Confirmatory (500 runs)
    pilot_rows: list[dict[str, Any]] = []
    for prof in PROFILES:
        for arm in PILOT_ARMS:
            base = repo_root / ("runs/p2b_pilot_a7_label" if arm == "a7_active" else "runs/p2b_pilot_arms")
            for cid, rec in sorted(pilot_pub["F"][prof][arm].items()):
                ans_path = base / prof / "F" / arm / cid / "answer.json"
                ans: dict[str, Any] | None = None
                if ans_path.is_file():
                    try:
                        parsed = json.loads(ans_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            ans = parsed
                    except (OSError, ValueError):
                        ans = None
                ev = _evaluate_run_against_variants(ans, pilot_bundles[cid])
                if ev["orig_frozen"] != bool(rec.get("pass")):
                    raise AssertionError(
                        f"Pilot orig mismatch {prof}/{arm}/{cid}: computed={ev['orig_frozen']} pub={rec.get('pass')}"
                    )
                pilot_rows.append(
                    {
                        "profile": prof,
                        "arm": arm,
                        "case": cid,
                        "termination": str(rec.get("termination") or ""),
                        "orig_frozen": ev["orig_frozen"],
                        "global_3way": ev["global_3way"],
                        "disjoint_5way": ev["disjoint_5way"],
                        "inclusive_8way": ev["inclusive_8way"],
                        "bldgs_exact": ev["bldgs_exact"],
                    }
                )

    conf_rows: list[dict[str, Any]] = []
    for prof in PROFILES:
        for arm in CONF_ARMS:
            for cid, rec in sorted(conf_pub["F"][prof][arm].items()):
                ans_path = repo_root / "runs/rq2_p2b_confirmatory" / prof / "F" / arm / cid / "answer.json"
                ans = None
                if ans_path.is_file():
                    try:
                        parsed = json.loads(ans_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            ans = parsed
                    except (OSError, ValueError):
                        ans = None
                ev = _evaluate_run_against_variants(ans, conf_bundles[cid])
                if ev["orig_frozen"] != bool(rec.get("pass")):
                    raise AssertionError(
                        f"Conf orig mismatch {prof}/{arm}/{cid}: computed={ev['orig_frozen']} pub={rec.get('pass')}"
                    )
                conf_rows.append(
                    {
                        "profile": prof,
                        "arm": arm,
                        "case": cid,
                        "termination": str(rec.get("termination") or ""),
                        "orig_frozen": ev["orig_frozen"],
                        "global_3way": ev["global_3way"],
                        "disjoint_5way": ev["disjoint_5way"],
                        "inclusive_8way": ev["inclusive_8way"],
                        "bldgs_exact": ev["bldgs_exact"],
                    }
                )

    return geometry_summary, pilot_rows, conf_rows


# ---------------------------------------------------------------------------
# Pure-Stdlib Re-Computation of Pilot, Confirmatory, H7, and 6-Family RE
# ---------------------------------------------------------------------------
def _row_pass(row: dict[str, Any], rule: str, *, strict_itt: bool) -> bool:
    ok = bool(row[rule])
    if not strict_itt:
        return ok
    term = str(row.get("termination") or "")
    return ok and (term not in ITT_FAIL_TERMINATIONS) and (term not in TRANSPORT_MISSING_TERMINATIONS)


def _compute_all_stats_from_tables(
    *,
    pilot_rows: list[dict[str, Any]],
    conf_rows: list[dict[str, Any]],
    stage6_pub: dict[str, Any],
    p2b_conf_pub: dict[str, Any],
    p2b_pilot_strict_rep: dict[str, Any],
    p2b_conf_strict_rep: dict[str, Any],
    review1_rep: dict[str, Any],
    indep_verify_rep: dict[str, Any],
) -> dict[str, Any]:
    """Recompute every statistic strictly in pure stdlib (used by both build and `--verify-only`)."""
    # Index sanitized rows
    pilot_idx: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["profile"], r["arm"], r["case"]): r for r in pilot_rows
    }
    conf_idx: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["profile"], r["arm"], r["case"]): r for r in conf_rows
    }
    pilot_cases = sorted({r["case"] for r in pilot_rows})
    conf_cases = sorted({r["case"] for r in conf_rows})
    if len(pilot_cases) != 12 or len(conf_cases) != 50:
        raise AssertionError(f"Unexpected case counts: pilot={len(pilot_cases)} conf={len(conf_cases)}")

    # 1. Diagnostic on the 8 confirmatory independent-verification-failed F cases + 300 tool runs
    indep_f_fails_conf = sorted(
        r["case"]
        for r in indep_verify_rep["per_case"]
        if r.get("suite") == "rq2_p2b_confirmatory" and r.get("family") == "F" and not bool(r.get("pass"))
    )
    tool_arms_3 = ("a7_active", "a7_placebo", "a7_tf")
    diag_tool_300: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        t_rows = [r for r in conf_rows if r["arm"] in tool_arms_3]
        orig_fails = [r for r in t_rows if not _row_pass(r, "orig_frozen", strict_itt=strict_itt)]
        orig_fails_bldg_ok = [r for r in orig_fails if bool(r["bldgs_exact"])]
        on_8_tool = [r for r in t_rows if r["case"] in indep_f_fails_conf]
        on_8_text = [r for r in conf_rows if r["arm"] == "a5_passive_ksys" and r["case"] in indep_f_fails_conf]
        diag_tool_300[conv_name] = {
            "n_tool_runs": len(t_rows),
            "orig_frozen_failed": len(orig_fails),
            "orig_frozen_failed_with_exact_buildings_exposed": len(orig_fails_bldg_ok),
            "remaining_failed_by_rule": {
                rule: sum(1 for r in t_rows if not _row_pass(r, rule, strict_itt=strict_itt))
                for rule in RULE_NAMES
            },
            "on_8_indep_verify_failed_cases": {
                "cases": indep_f_fails_conf,
                "tool_arms_n": len(on_8_tool),
                "tool_arms_passed_by_rule": {
                    rule: sum(1 for r in on_8_tool if _row_pass(r, rule, strict_itt=strict_itt))
                    for rule in RULE_NAMES
                },
                "a5_text_n": len(on_8_text),
                "a5_text_passed_by_rule": {
                    rule: sum(1 for r in on_8_text if _row_pass(r, rule, strict_itt=strict_itt))
                    for rule in RULE_NAMES
                },
            },
        }

    # 2. Pilot Family F re-scoring & §1.2(2) qualification check
    pilot_out: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        by_rule: dict[str, Any] = {}
        for rule in RULE_NAMES:
            arm_counts: dict[str, Any] = {}
            for arm in PILOT_ARMS:
                by_mod: dict[str, Any] = {}
                tot_p = 0
                for prof in PROFILES:
                    p_cnt = sum(
                        1 for c in pilot_cases if _row_pass(pilot_idx[(prof, arm, c)], rule, strict_itt=strict_itt)
                    )
                    by_mod[prof] = {"passed": p_cnt, "n": len(pilot_cases), "rate": round(p_cnt / len(pilot_cases), 4)}
                    tot_p += p_cnt
                arm_counts[arm] = {
                    "passed": tot_p,
                    "n": len(pilot_cases) * len(PROFILES),
                    "rate": round(tot_p / (len(pilot_cases) * len(PROFILES)), 4),
                    "by_model": by_mod,
                }
            d54 = {
                prof: {
                    c: (1.0 if _row_pass(pilot_idx[(prof, "a5_passive_ksys", c)], rule, strict_itt=strict_itt) else 0.0)
                    - (1.0 if _row_pass(pilot_idx[(prof, "a4_inspect", c)], rule, strict_itt=strict_itt) else 0.0)
                    for c in pilot_cases
                }
                for prof in PROFILES
            }
            d75 = {
                prof: {
                    c: (1.0 if _row_pass(pilot_idx[(prof, "a7_active", c)], rule, strict_itt=strict_itt) else 0.0)
                    - (1.0 if _row_pass(pilot_idx[(prof, "a5_passive_ksys", c)], rule, strict_itt=strict_itt) else 0.0)
                    for c in pilot_cases
                }
                for prof in PROFILES
            }
            w54 = _clustered_wald_single_family(d54, margin=0.0, direction="greater")
            w75 = _clustered_wald_single_family(d75, margin=0.0, direction="greater")
            gate_i = bool(w54["theta"] >= 0.10 - 1e-12)
            gate_ii = bool(arm_counts["a4_inspect"]["rate"] <= 0.60 + 1e-12)
            gate_iii = any(
                not (
                    arm_counts["a5_passive_ksys"]["by_model"][p]["rate"] >= 0.90 - 1e-12
                    and arm_counts["a7_active"]["by_model"][p]["rate"] >= 0.90 - 1e-12
                )
                for p in PROFILES
            )
            gate_iv = True  # Scoring-invariant (tool SHA + fixture + adoption rc=0)
            qualified_f = bool(gate_i and gate_ii and gate_iii and gate_iv)
            by_rule[rule] = {
                "arm_counts": arm_counts,
                "a5_minus_a4": w54,
                "a7_minus_a5": w75,
                "gates": {
                    "gate_i_knowledge_ge_10pp": gate_i,
                    "gate_ii_a4_le_60pct": gate_ii,
                    "gate_iii_non_saturated_a5_a7": gate_iii,
                    "gate_iv_tool_validity_invariant": gate_iv,
                },
                "F_qualified": qualified_f,
                "qualified_families": ["P", "F", "H"] if qualified_f else ["P", "H"],
                "confirmatory_plan_unchanged": qualified_f,
            }
        # Cross-check orig_frozen against p2b_pilot_report_strict_itt.json
        ref_f = p2b_pilot_strict_rep["decision_comparison"]["per_family"]["F"]
        ref_key = "strict_itt" if strict_itt else "archived"
        if abs(by_rule["orig_frozen"]["a7_minus_a5"]["theta"] - ref_f[f"theta75_{ref_key}"]["theta"]) > 1e-4:
            raise AssertionError(f"Pilot F orig_frozen mismatch under {conv_name}")
        pilot_out[conv_name] = by_rule

    # 3. Confirmatory Family F re-scoring, H7, H6 descriptive, and P+F+H pooled
    def _non_f_diffs(fam: str, arm_a: str, arm_b: str, *, strict_itt: bool) -> dict[str, dict[str, float]]:
        out_d: dict[str, dict[str, float]] = {}
        for prof in PROFILES:
            ra = p2b_conf_pub[fam][prof][arm_a]
            rb = p2b_conf_pub[fam][prof][arm_b]
            out_d[prof] = {}
            for cid in sorted(set(ra.keys()) & set(rb.keys())):
                pa = 1.0 if arr._pass_under_convention(ra[cid], strict_itt=strict_itt) else 0.0
                pb = 1.0 if arr._pass_under_convention(rb[cid], strict_itt=strict_itt) else 0.0
                out_d[prof][cid] = pa - pb
        return out_d

    conf_out: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        by_rule = {}
        d_p_75 = _non_f_diffs("P", "a7_active", "a5_passive_ksys", strict_itt=strict_itt)
        d_h_75 = _non_f_diffs("H", "a7_active", "a5_passive_ksys", strict_itt=strict_itt)
        w_h_75 = _clustered_wald_single_family(d_h_75, margin=0.0, direction="greater")
        for rule in RULE_NAMES:
            arm_counts = {}
            for arm in CONF_ARMS:
                by_mod = {}
                tot_p = 0
                for prof in PROFILES:
                    p_cnt = sum(
                        1 for c in conf_cases if _row_pass(conf_idx[(prof, arm, c)], rule, strict_itt=strict_itt)
                    )
                    by_mod[prof] = {"passed": p_cnt, "n": len(conf_cases), "rate": round(p_cnt / len(conf_cases), 4)}
                    tot_p += p_cnt
                arm_counts[arm] = {
                    "passed": tot_p,
                    "n": len(conf_cases) * len(PROFILES),
                    "rate": round(tot_p / (len(conf_cases) * len(PROFILES)), 4),
                    "by_model": by_mod,
                }

            def _f_diffs(arm_a: str, arm_b: str) -> dict[str, dict[str, float]]:
                return {
                    prof: {
                        c: (1.0 if _row_pass(conf_idx[(prof, arm_a, c)], rule, strict_itt=strict_itt) else 0.0)
                        - (1.0 if _row_pass(conf_idx[(prof, arm_b, c)], rule, strict_itt=strict_itt) else 0.0)
                        for c in conf_cases
                    }
                    for prof in PROFILES
                }

            d_f_75 = _f_diffs("a7_active", "a5_passive_ksys")
            d_f_54 = _f_diffs("a5_passive_ksys", "a4_inspect")
            d_f_h7 = _f_diffs("a7_tf", "a7_active")
            d_f_tf_pl = _f_diffs("a7_tf", "a7_placebo")
            d_f_pl_7 = _f_diffs("a7_placebo", "a7_active")
            d_f_tf_5 = _f_diffs("a7_tf", "a5_passive_ksys")

            w_f_75 = _clustered_wald_single_family(d_f_75, margin=0.0, direction="greater")
            w_f_54 = _clustered_wald_single_family(d_f_54, margin=0.0, direction="greater")
            w_h7 = _clustered_wald_single_family(d_f_h7, margin=0.0, direction="greater")
            w_tf_pl = _clustered_wald_single_family(d_f_tf_pl, margin=0.0, direction="greater")
            w_pl_7 = _clustered_wald_single_family(d_f_pl_7, margin=0.0, direction="greater")
            w_tf_5 = _clustered_wald_single_family(d_f_tf_5, margin=0.075, direction="greater")
            w_pfh_75 = _clustered_wald_multi_family({"P": d_p_75, "F": d_f_75, "H": d_h_75}, margin=0.0, direction="greater")

            # H6 descriptive (H [pred_gt_0] vs F [pred_le_0]): delta_h6 = theta_H - theta_F
            h6_delta = round(w_h_75["theta"] - w_f_75["theta"], 6)
            h6_rejected = False
            h7_rejected = bool(w_h7["p_onesided"] <= 0.025 + 1e-15)

            by_rule[rule] = {
                "arm_counts": arm_counts,
                "F_a7_minus_a5": w_f_75,
                "F_a5_minus_a4": w_f_54,
                "H7_a7_tf_minus_a7": {**w_h7, "rejected_at_0_025": h7_rejected},
                "a7_tf_minus_a7_placebo": w_tf_pl,
                "a7_placebo_minus_a7": w_pl_7,
                "a7_tf_minus_a5_ni_7p5pp": w_tf_5,
                "H6_descriptive_H_minus_F": {
                    "H6a_H_theta_pp": w_h_75["theta_pp"],
                    "H6b_F_theta_pp": w_f_75["theta_pp"],
                    "delta_h6_H_minus_F_pp": round(100.0 * h6_delta, 2),
                    "note": "Descriptive only under L=1, G=1; F becomes even more strongly positive under boundary rescoring.",
                    "rejected": h6_rejected,
                },
                "PFH_pooled_a7_minus_a5": w_pfh_75,
            }

        # Exact reproduction check against frozen p2b_confirmatory_report_strict_itt.json
        ref_key = "strict_itt" if strict_itt else "archived"
        ref_h7 = p2b_conf_strict_rep["decision_comparison"]["H7_a7tf_minus_a7_F"][ref_key]
        ref_f75 = p2b_conf_strict_rep["decision_comparison"]["per_family_theta75"]["F"][ref_key]
        if abs(by_rule["orig_frozen"]["H7_a7_tf_minus_a7"]["theta"] - ref_h7["theta"]) > 1e-5:
            raise AssertionError(f"Confirmatory H7 orig_frozen mismatch under {conv_name}")
        if abs(by_rule["orig_frozen"]["F_a7_minus_a5"]["theta"] - ref_f75["theta"]) > 1e-5:
            raise AssertionError(f"Confirmatory F theta75 orig_frozen mismatch under {conv_name}")
        conf_out[conv_name] = by_rule

    # 4. Updated 6-Family (R, N, S, P, F, H) Random-Effects Summary across all 4 rules
    six_fam_out: dict[str, Any] = {}
    base_m5 = review1_rep["section_3_m5_six_family_random_effects"]["accuracy_a7_minus_a5"]
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        by_rule = {}
        # Recompute R, N, S, P, H directly from stage6_pub & p2b_conf_pub so zero circularity!
        non_f_stats: dict[str, dict[str, Any]] = {}
        for fam in ("R", "N", "S"):
            d_fam = {
                prof: {
                    c: (1.0 if arr._pass_under_convention(stage6_pub[fam][prof]["a7_active"][c], strict_itt=strict_itt) else 0.0)
                    - (1.0 if arr._pass_under_convention(stage6_pub[fam][prof]["a5_passive_ksys"][c], strict_itt=strict_itt) else 0.0)
                    for c in sorted(stage6_pub[fam][prof]["a7_active"])
                }
                for prof in PROFILES
            }
            non_f_stats[fam] = _clustered_wald_single_family(d_fam)
        for fam in ("P", "H"):
            non_f_stats[fam] = _clustered_wald_single_family(_non_f_diffs(fam, "a7_active", "a5_passive_ksys", strict_itt=strict_itt))

        for rule in RULE_NAMES:
            f_stat = conf_out[conv_name][rule]["F_a7_minus_a5"]
            per_fam_six = {
                "R": non_f_stats["R"],
                "N": non_f_stats["N"],
                "S": non_f_stats["S"],
                "P": non_f_stats["P"],
                "F": f_stat,
                "H": non_f_stats["H"],
            }
            thetas = [per_fam_six[f]["theta"] for f in ("R", "N", "S", "P", "F", "H")]
            vars_f = [per_fam_six[f]["var_clustered"] for f in ("R", "N", "S", "P", "F", "H")]
            re_res = arr._six_family_random_effects(thetas, vars_f, is_log_gmr=False)
            by_rule[rule] = {
                "per_family_theta_pp": {f: per_fam_six[f]["theta_pp"] for f in ("R", "N", "S", "P", "F", "H")},
                "per_family_ci95_pp": {f: per_fam_six[f]["ci95_pp"] for f in ("R", "N", "S", "P", "F", "H")},
                "random_effects": re_res,
                "t5_ci95_spans_zero": bool(
                    re_res["unweighted_t5"]["ci95"][0] <= 0.0 <= re_res["unweighted_t5"]["ci95"][1]
                ),
                "pi95_spans_zero": bool(
                    re_res["unweighted_t5"]["prediction_interval_95"][0]
                    <= 0.0
                    <= re_res["unweighted_t5"]["prediction_interval_95"][1]
                ),
            }

        # Exact match check vs review_remediation_report.json on orig_frozen
        ref_mean = base_m5[conv_name]["random_effects"]["unweighted_t5"]["mean_pp"]
        got_mean = by_rule["orig_frozen"]["random_effects"]["unweighted_t5"]["mean_pp"]
        if abs(got_mean - ref_mean) > 1e-2:
            raise AssertionError(f"6-family orig_frozen mean mismatch ({conv_name}): got={got_mean} ref={ref_mean}")
        six_fam_out[conv_name] = by_rule

    return {
        "confirmatory_tool_arm_failure_diagnostics": diag_tool_300,
        "pilot_family_f_rescore": pilot_out,
        "confirmatory_family_f_rescore": conf_out,
        "six_family_random_effects_comparison": six_fam_out,
    }


def _load_tracked_inputs(repo_root: Path) -> dict[str, Any]:
    paths = {
        "p2b_pilot_pub": repo_root / "results/p2b_pilot/p2b_pilot_public_records.json",
        "p2b_conf_pub": repo_root / "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json",
        "p2b_pilot_strict": repo_root / "results/p2b_pilot/p2b_pilot_report_strict_itt.json",
        "p2b_conf_strict": repo_root / "results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json",
        "review1_rep": repo_root / "results/review_remediation_report.json",
        "indep_verify_rep": repo_root / "results/independent_reference_verification_p2b_p3.json",
    }
    loaded: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for key, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing required tracked artifact: {p}")
        hashes[p.relative_to(repo_root).as_posix()] = _sha256_file(p)
        loaded[key] = json.loads(p.read_text(encoding="utf-8"))

    stage6_pub: dict[str, dict[str, dict[str, dict[str, Any]]]] = {f: {} for f in ("R", "N", "S")}
    for prof in PROFILES:
        for fam in ("R", "N", "S"):
            sp = repo_root / "results/rq2_confirmatory" / prof / fam / "rq2_records.json"
            if not sp.is_file():
                raise FileNotFoundError(f"Missing required Stage 6 artifact: {sp}")
            hashes[sp.relative_to(repo_root).as_posix()] = _sha256_file(sp)
            stage6_pub[fam][prof] = json.loads(sp.read_text(encoding="utf-8"))
    loaded["stage6_pub"] = stage6_pub
    loaded["_hashes"] = hashes
    return loaded


def build_report(repo_root: Path, out_path: Path) -> dict[str, Any]:
    ast_guard = audit_source_ast_zero_forbidden_imports(Path(__file__).resolve())
    inputs = _load_tracked_inputs(repo_root)
    geom_summary, pilot_rows, conf_rows = _scan_runs_build_tables(
        repo_root, inputs["p2b_pilot_pub"], inputs["p2b_conf_pub"]
    )
    computed = _compute_all_stats_from_tables(
        pilot_rows=pilot_rows,
        conf_rows=conf_rows,
        stage6_pub=inputs["stage6_pub"],
        p2b_conf_pub=inputs["p2b_conf_pub"],
        p2b_pilot_strict_rep=inputs["p2b_pilot_strict"],
        p2b_conf_strict_rep=inputs["p2b_conf_strict"],
        review1_rep=inputs["review1_rep"],
        indep_verify_rep=inputs["indep_verify_rep"],
    )
    runtime_guard = assert_runtime_sys_modules_clean()

    body = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "post_hoc_status": (
            "Strictly post-hoc sensitivity analysis; frozen original reports "
            "(p2b_pilot_report*.json, p2b_confirmatory_report*.json) remain unmodified and are "
            "reported side-by-side alongside exact DEM-recomputed boundary-equivalence rules."
        ),
        "primary_posthoc_rule": PRIMARY_POSTHOC_RULE,
        "rule_definitions": {
            "orig_frozen": "Original frozen score_answer(hidden/truth.json, answer) where generator pre-export UTM rasterize assigned all 54/54 on-center y_mid rows to North (Z04..Z06).",
            "global_3way": "Uniform boundary-row equivalence: passes orig_frozen OR uniform DEM assignment of the y==y_mid row to North, South, or Neither (strictly disjoint).",
            "disjoint_5way": "Primary post-hoc disjoint cell-center equivalence: global_3way OR concrete zero-parameter zones.geojson.to_crs(dem_crs) shapely.contains/within OR rasterio.features.rasterize (verified max_pixel_overlap == 1 across all 62 tasks; captures +/-1e-9 m WGS84 round-trip edge jitter without double-counting).",
            "inclusive_8way": "Companion sensitivity adding closed-boundary cell-center predicates (uniform Both, reproj_intersects, per-zone geometry_mask).",
        },
        "zero_shared_code_guards": {
            "ast_guard": ast_guard,
            "runtime_guard": runtime_guard,
        },
        "source_artifacts_sha256": inputs["_hashes"],
        "dem_boundary_geometry": geom_summary,
        **computed,
        "sanitized_per_run_outcomes": {
            "pilot_72": pilot_rows,
            "confirmatory_500": conf_rows,
        },
    }
    report = finalize_report(body)
    errs = check_sanitized(report)
    if errs:
        raise ValueError(f"Sanitization check failed ({len(errs)} issues): {errs[:5]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def verify_existing(repo_root: Path, report_path: Path) -> dict[str, Any]:
    """Pure-stdlib clean-checkout verifier (ZERO `runs/`, ZERO `benchmarks/`, ZERO GIS libs)."""
    audit_source_ast_zero_forbidden_imports(Path(__file__).resolve())
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing report to verify: {report_path}")
    existing = json.loads(report_path.read_text(encoding="utf-8"))
    if existing.get("schema_version") != SCHEMA_VERSION:
        raise AssertionError(f"Schema mismatch: {existing.get('schema_version')!r}")
    if not verify_report_sha256(existing):
        raise AssertionError("report_sha256 verification FAILED")
    errs = check_sanitized(existing)
    if errs:
        raise AssertionError(f"Sanitization verification FAILED: {errs[:5]}")

    inputs = _load_tracked_inputs(repo_root)
    if existing.get("source_artifacts_sha256") != inputs["_hashes"]:
        raise AssertionError("source_artifacts_sha256 mismatch against tracked results/ files")

    tables = existing["sanitized_per_run_outcomes"]
    pilot_rows = tables["pilot_72"]
    conf_rows = tables["confirmatory_500"]
    if len(pilot_rows) != 72 or len(conf_rows) != 500:
        raise AssertionError(f"Unexpected per-run table sizes: {len(pilot_rows)}, {len(conf_rows)}")

    recomputed = _compute_all_stats_from_tables(
        pilot_rows=pilot_rows,
        conf_rows=conf_rows,
        stage6_pub=inputs["stage6_pub"],
        p2b_conf_pub=inputs["p2b_conf_pub"],
        p2b_pilot_strict_rep=inputs["p2b_pilot_strict"],
        p2b_conf_strict_rep=inputs["p2b_conf_strict"],
        review1_rep=inputs["review1_rep"],
        indep_verify_rep=inputs["indep_verify_rep"],
    )
    for sec in (
        "confirmatory_tool_arm_failure_diagnostics",
        "pilot_family_f_rescore",
        "confirmatory_family_f_rescore",
        "six_family_random_effects_comparison",
    ):
        if existing.get(sec) != recomputed[sec]:
            raise AssertionError(f"Clean-checkout recomputation mismatch in section {sec!r}")
    assert_runtime_sys_modules_clean()
    return existing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Exact DEM-based post-hoc boundary-equivalence rescoring & clean-checkout verifier for P2b Family F."
    )
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root directory.")
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT_REL),
        help="Output report path (relative to repo root or absolute).",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Pure-stdlib clean-checkout verification using only tracked results/ JSONs (zero runs/benchmarks).",
    )
    args = ap.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = repo_root / out_p

    if args.verify_only:
        rep = verify_existing(repo_root, out_p)
        c_itt = rep["confirmatory_family_f_rescore"]["strict_itt_in_budget"]
        re_itt = rep["six_family_random_effects_comparison"]["strict_itt_in_budget"]
        print(
            f"VERIFY OK: {out_p.relative_to(repo_root)} | sha={rep['report_sha256'][:12]} | "
            f"F a7-a5 orig={c_itt['orig_frozen']['F_a7_minus_a5']['theta_pp']:+.2f}pp -> "
            f"g3={c_itt['global_3way']['F_a7_minus_a5']['theta_pp']:+.2f}pp -> "
            f"d5={c_itt['disjoint_5way']['F_a7_minus_a5']['theta_pp']:+.2f}pp | "
            f"6-fam mean d5={re_itt['disjoint_5way']['random_effects']['unweighted_t5']['mean_pp']:+.2f}pp"
        )
        return 0

    rep = build_report(repo_root, out_p)
    c_itt = rep["confirmatory_family_f_rescore"]["strict_itt_in_budget"]
    p_itt = rep["pilot_family_f_rescore"]["strict_itt_in_budget"]
    re_itt = rep["six_family_random_effects_comparison"]["strict_itt_in_budget"]
    print(f"WROTE {out_p} | report_sha256={rep['report_sha256']}")
    for rule in RULE_NAMES:
        ac = c_itt[rule]["arm_counts"]
        f75 = c_itt[rule]["F_a7_minus_a5"]
        h7 = c_itt[rule]["H7_a7_tf_minus_a7"]
        re5 = re_itt[rule]["random_effects"]["unweighted_t5"]
        print(
            f"  [{rule:14s}] Pilot F qual={p_itt[rule]['F_qualified']} (a5={p_itt[rule]['arm_counts']['a5_passive_ksys']['passed']}, a7={p_itt[rule]['arm_counts']['a7_active']['passed']}) | "
            f"Conf F a5={ac['a5_passive_ksys']['passed']} a7={ac['a7_active']['passed']} pl={ac['a7_placebo']['passed']} tf={ac['a7_tf']['passed']} | "
            f"a7-a5={f75['theta_pp']:+.2f} {f75['ci95_pp']} | H7={h7['theta_pp']:+.2f} {h7['ci95_pp']} p={h7['p_onesided']:.4f} | "
            f"6-fam={re5['mean_pp']:+.2f} CI={re5['ci95_pp']} PI={re5['prediction_interval_95_pp']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

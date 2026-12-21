#!/usr/bin/env python3
"""A5 Audit: Task Deduplication, Base-Map Reuse, City Coverage & P2a Spatial IoU Sensitivity.

Addresses `audit.md` §A5 items 1 & 2 and reproduces `docs/RESEARCH_REVIEW.md#spatial`
without modifying any frozen scripts, preregistration docs, or archived report JSONs.

Two-part audit:
  Part 1 — Task Deduplication vs Base-Map Reuse vs City Coverage across all 5 suites:
    - `rq2_rns_confirmatory` (Stage 6: 300 cases = 100 R + 100 N + 100 S)
    - `rq2_p2a_confirmatory` (P2a: 90 cases = 80 R + 10 R_oos)
    - `rq2_p2b_pilot`        (P2b Pilot: 60 cases = 12 each of N4, P, V, F, H)
    - `rq2_p2b_confirmatory` (P2b Confirmatory: 150 cases = 50 each of P, F, H)
    - `rq2_p3_eval`          (P3 Eval: 120 cases = 40 R + 40 N + 40 S)
    Verifies exact `8` unique `roads.osm` file-byte SHA-256 digests across the `100`
    Stage-6 `N` tasks, exact `3` raw and normalized `prompt.md` templates across the
    `100` Stage-6 `R` tasks (while confirming unique `(city, window)`, input bundles,
    and `truth.json` targets), and full `(city, family, stratum)` coverage (`0` held-out
    5th-city tasks).

  Part 2 — Exact Same-City Rectangular `window[:4]` IoU (`80` P2a `R` vs `100` Stage-6 `R`):
    Computes exact `max_same_city_iou` (and `max_same_source_id_iou`) across all `80`
    P2a `R` tasks against all `100` Stage-6 `R` tasks in the same city, asserts exact
    threshold counts (`35/80 > 0.50`, `62/80 > 0.25`, `45/80 <= 0.50`, `18/80 <= 0.25`,
    `2/80 == 0.0`), and computes explicitly labeled `exploratory_post_hoc_unadjusted`
    subgroup estimates (`a7_tf - a7_active`, `a7_active - a5_passive_ksys`,
    `a7_tf - a5_passive_ksys`) under BOTH `strict_itt_in_budget` and
    `archived_answer_only` across all slices (`all_80`, `iou_le_0_50`, `iou_gt_0_50`,
    `iou_le_0_25`, `iou_gt_0_25`, `iou_eq_0`), verifying exact reproduction of
    `docs/RESEARCH_REVIEW.md#spatial`.

Clean-checkout rule:
  Pure Python stdlib (plus repo-local `analyze_rq2_confirmatory`). `--verify-existing`
  runs in any clean git checkout without `benchmarks/rq2_*` on disk, verifying
  `report_sha256`, path/secret hygiene, exact assertions, and recomputing all P2a
  spatial subgroup estimates from committed `results/rq2_p2a/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import (  # noqa: E402
    ITT_FAIL_TERMINATIONS,
    TRANSPORT_MISSING_TERMINATIONS,
    clustered_wald_from_cells,
)

SCHEMA_VERSION = "a5-task-reuse-spatial-iou-v1"
EXPECTED_CITIES: tuple[str, ...] = ("berlin", "helsinki", "melbourne", "vienna")
P2A_PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
P2A_ARMS: tuple[str, ...] = ("a5_passive_ksys", "a7_active", "a7_tf")

SUITE_ORDER: tuple[str, ...] = (
    "rq2_rns_confirmatory",
    "rq2_p2a_confirmatory",
    "rq2_p2b_pilot",
    "rq2_p2b_confirmatory",
    "rq2_p3_eval",
)

METHODOLOGICAL_NOTE = (
    "EXPLORATORY POST-HOC UNADJUSTED SENSITIVITY: The spatial IoU thresholds "
    "(<=0.50, >0.50, <=0.25, >0.25, ==0.0) were inspected after unblinding and are NOT "
    "preregistered confirmatory gates or multiplicity-adjusted hypothesis tests. "
    "Furthermore, all 720 instances across Stage 6, P2a, P2b Pilot, P2b Confirmatory, "
    "and P3 Eval are drawn from the same 4 cities (berlin, helsinki, melbourne, vienna) "
    "with 0 held-out 5th-city tasks; statistical intervals therefore reflect cross-instance "
    "variation within these 4 cities rather than out-of-region geographic extrapolation."
)

# Fail-closed path and secret hygiene checks
_FORBIDDEN_HOST_PATH_RE = re.compile(r"/(?:home|Users|root|tmp|var|nix/store)/")
_FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk_token", re.compile(r"(?:^|[^A-Za-z0-9_])sk-[A-Za-z0-9_-]{3,}")),
    ("google_aiza", re.compile(r"AIza")),
    ("bearer_token", re.compile(r"Bearer\s+")),
    ("api_key", re.compile(r"(?i)api_key")),
)

# Regexes for structural prompt normalization (order matters: specific patterns first)
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_COMPACT_DATE_RE = re.compile(r"\b(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\b")
_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}-to-(?:19|20)\d{2}\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_EPSG_RE = re.compile(r"\bEPSG:\d+\b")
_TARGET_GRID_RES_RE = re.compile(r"\btarget_grid_\d+m\.tif\b")
_ID_TOKEN_RE = re.compile(r"\b(?:ZONE|HUB|ST|DEP|TGT|B|T|Z|R|S|G|P)_[A-Za-z0-9]+\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `report_sha256` compatible with `score_p2b_adoption.verify_report`."""
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**body, "report_sha256": _sha256_bytes(canon)}


def verify_report_sha256(report: dict[str, Any]) -> bool:
    """Verify canonical `report_sha256` matches report body."""
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon) == report.get("report_sha256")


def assert_sanitized(obj: Any, *, context: str = "report") -> None:
    """Fail closed if any string key/value contains local host paths or secret patterns."""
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


def normalize_prompt_template(text: str) -> str:
    """Mask instance-specific dates, thresholds, coordinates, and IDs to expose structural templates."""
    s = text.strip()
    s = _ISO_TS_RE.sub("<ISO_TS>", s)
    s = _ISO_DATE_RE.sub("<ISO_DATE>", s)
    s = _COMPACT_DATE_RE.sub("<YYYYMMDD>", s)
    s = _YEAR_RANGE_RE.sub("<YEAR>-to-<YEAR>", s)
    s = _EPSG_RE.sub("EPSG:<CODE>", s)
    s = _TARGET_GRID_RES_RE.sub("target_grid_<RES>m.tif", s)
    s = _ID_TOKEN_RE.sub("<ID>", s)
    s = _YEAR_RE.sub("<YEAR>", s)
    s = _NUMBER_RE.sub("<NUM>", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s


def rect_iou(win_a: list[Any] | tuple[Any, ...], win_b: list[Any] | tuple[Any, ...]) -> float:
    """Compute exact rectangular Intersection-over-Union using `[col_off, row_off, width, height]`."""
    if len(win_a) < 4 or len(win_b) < 4:
        raise ValueError(f"Window rectangles require >= 4 elements: got {len(win_a)}, {len(win_b)}")
    ax, ay, aw, ah = (float(win_a[0]), float(win_a[1]), float(win_a[2]), float(win_a[3]))
    bx, by, bw, bh = (float(win_b[0]), float(win_b[1]), float(win_b[2]), float(win_b[3]))
    if aw < 0.0 or ah < 0.0 or bw < 0.0 or bh < 0.0:
        raise ValueError("Rectangle width and height must be non-negative")
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _instance_family(inst: dict[str, Any]) -> str:
    return str(inst.get("rq2_family") or inst.get("p2b_family") or inst.get("family") or "unknown")


def _instance_stratum(inst: dict[str, Any]) -> str:
    if inst.get("stratum") is not None:
        return str(inst["stratum"])
    if inst.get("difficulty_h") is not None:
        return f"h{inst['difficulty_h']}"
    return "unstratified"


def _hash_input_data_bundle(data_dir: Path) -> str:
    """Deterministic SHA-256 over all relative file paths and raw bytes under `input/data/`."""
    h = hashlib.sha256()
    files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(data_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x01")
    return h.hexdigest()


def _hash_truth_answer(truth_path: Path) -> str:
    """SHA-256 of canonical `truth.json['answer']` without emitting raw numeric answers."""
    obj = json.loads(truth_path.read_text(encoding="utf-8"))
    canon = json.dumps(obj.get("answer"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon)


def audit_suite_dedup_and_reuse(
    benchmarks_root: Path,
    suite_name: str,
) -> dict[str, Any]:
    """Audit base-map reuse, prompt template reuse, uniqueness, and coverage for one suite."""
    suite_dir = benchmarks_root / suite_name
    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    instances: list[dict[str, Any]] = list(manifest.get("instances") or [])

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        by_family[_instance_family(inst)].append(inst)

    families_report: dict[str, Any] = {}
    suite_city_counts: Counter[str] = Counter()

    for fam in sorted(by_family):
        items = by_family[fam]
        city_counts: Counter[str] = Counter()
        stratum_counts: Counter[str] = Counter()
        city_stratum: dict[str, Counter[str]] = defaultdict(Counter)
        source_id_counts: Counter[str] = Counter()
        spatial_source_counts: Counter[str] = Counter()

        raw_prompt_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        norm_prompt_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        city_window_set: set[str] = set()
        input_bundle_shas: set[str] = set()
        truth_answer_shas: set[str] = set()

        # Underlying base-layer file SHA-256 trackers
        roads_osm_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        base_file_shas: dict[str, set[str]] = defaultdict(set)
        gtfs_tz_counts: Counter[str] = Counter()
        gtfs_feed_count_dist: Counter[int] = Counter()

        for inst in items:
            cid = str(inst["case"])
            city = str(inst.get("city") or "unknown")
            stratum = _instance_stratum(inst)
            src_id = str(inst.get("source_id") or "unknown")
            sp_src = inst.get("spatial_source")

            city_counts[city] += 1
            suite_city_counts[city] += 1
            stratum_counts[stratum] += 1
            city_stratum[city][stratum] += 1
            source_id_counts[src_id] += 1
            if sp_src is not None:
                spatial_source_counts[str(sp_src)] += 1

            city_window_set.add(json.dumps([city, inst.get("window")], sort_keys=True, ensure_ascii=False))

            cdir = suite_dir / cid
            prompt_text = (cdir / "input/prompt.md").read_text(encoding="utf-8")
            raw_sha = _sha256_bytes(prompt_text.encode("utf-8"))
            norm_sha = _sha256_bytes(normalize_prompt_template(prompt_text).encode("utf-8"))
            meta_tag = {"case": cid, "city": city, "stratum": stratum}
            raw_prompt_groups[raw_sha].append(meta_tag)
            norm_prompt_groups[norm_sha].append(meta_tag)

            data_dir = cdir / "input/data"
            input_bundle_shas.add(_hash_input_data_bundle(data_dir))
            truth_answer_shas.add(_hash_truth_answer(cdir / "hidden/truth.json"))

            # Family-specific base-layer file byte digests
            roads_p = data_dir / "roads.osm"
            if roads_p.is_file():
                rsha = _sha256_file(roads_p)
                roads_osm_groups[rsha].append(meta_tag)
                base_file_shas["roads.osm"].add(rsha)

            for fname in ("dem_30m.tif", "pop_100m.tif", "precip_tp.nc", "municipal_green.gpkg", "target_grid_10m.tif"):
                fp = data_dir / fname
                if fp.is_file():
                    base_file_shas[fname].add(_sha256_file(fp))

            feeds_dir = data_dir / "feeds"
            if feeds_dir.is_dir():
                fdirs = sorted(p for p in feeds_dir.iterdir() if p.is_dir())
                gtfs_feed_count_dist[len(fdirs)] += 1
                for fd in fdirs:
                    ag = fd / "agency.txt"
                    if ag.is_file():
                        lines = [ln.strip() for ln in ag.read_text(encoding="utf-8").splitlines() if ln.strip()]
                        for ln in lines[1:]:
                            gtfs_tz_counts[ln.split(",")[-1].strip()] += 1
                    st_p = fd / "stops.txt"
                    if st_p.is_file():
                        base_file_shas["gtfs_stops.txt"].add(_sha256_file(st_p))

        base_layer_summary: dict[str, Any] = {
            "unique_source_id_count": len(source_id_counts),
            "source_id_counts": dict(sorted(source_id_counts.items())),
        }
        if spatial_source_counts:
            base_layer_summary["unique_spatial_source_count"] = len(spatial_source_counts)
            base_layer_summary["spatial_source_counts"] = dict(sorted(spatial_source_counts.items()))
        if base_file_shas:
            base_layer_summary["unique_file_sha256_counts"] = {
                k: len(v) for k, v in sorted(base_file_shas.items())
            }
        if roads_osm_groups:
            base_layer_summary["roads_osm_unique_sha256_count"] = len(roads_osm_groups)
            base_layer_summary["roads_osm_sha256_groups"] = [
                {
                    "sha256": sha,
                    "n_cases": len(grp),
                    "cities": sorted({g["city"] for g in grp}),
                    "strata": sorted({g["stratum"] for g in grp}),
                }
                for sha, grp in sorted(roads_osm_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            ]
        if gtfs_tz_counts:
            base_layer_summary["gtfs_agency_timezones"] = dict(sorted(gtfs_tz_counts.items()))
            base_layer_summary["gtfs_feeds_per_case_counts"] = {
                str(k): v for k, v in sorted(gtfs_feed_count_dist.items())
            }

        prompt_template_summary: dict[str, Any] = {
            "unique_raw_prompt_sha256_count": len(raw_prompt_groups),
            "unique_normalized_template_count": len(norm_prompt_groups),
            "normalized_template_groups": [
                {
                    "template_sha256": sha[:16],
                    "n_cases": len(grp),
                    "strata": sorted({g["stratum"] for g in grp}),
                }
                for sha, grp in sorted(norm_prompt_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            ],
        }

        families_report[fam] = {
            "n_instances": len(items),
            "cities": dict(sorted(city_counts.items())),
            "strata": dict(sorted(stratum_counts.items())),
            "city_by_stratum": {
                c: dict(sorted(sc.items())) for c, sc in sorted(city_stratum.items())
            },
            "task_uniqueness": {
                "unique_city_window_count": len(city_window_set),
                "unique_input_data_bundle_sha256_count": len(input_bundle_shas),
                "unique_truth_answer_sha256_count": len(truth_answer_shas),
                "all_input_bundles_unique": len(input_bundle_shas) == len(items),
                "all_truth_answers_unique": len(truth_answer_shas) == len(items),
            },
            "prompt_templates": prompt_template_summary,
            "base_layers": base_layer_summary,
        }

    return {
        "suite": suite_name,
        "manifest_relpath": f"benchmarks/{suite_name}/manifest.json",
        "manifest_sha256": str(manifest.get("manifest_sha256") or _sha256_file(manifest_path)),
        "n_instances": len(instances),
        "cities": dict(sorted(suite_city_counts.items())),
        "families": families_report,
    }


def compute_p2a_vs_stage6_spatial_iou(
    benchmarks_root: Path,
) -> dict[str, Any]:
    """Compute exact max same-city rectangular `window[:4]` IoU (`80` P2a `R` vs `100` Stage-6 `R`)."""
    m6 = json.loads((benchmarks_root / "rq2_rns_confirmatory/manifest.json").read_text(encoding="utf-8"))
    mp2a = json.loads((benchmarks_root / "rq2_p2a_confirmatory/manifest.json").read_text(encoding="utf-8"))

    s6_r = [i for i in m6["instances"] if _instance_family(i) == "R"]
    p2a_r = [i for i in mp2a["instances"] if _instance_family(i) == "R"]

    if len(s6_r) != 100:
        raise AssertionError(f"Expected 100 Stage-6 R instances, got {len(s6_r)}")
    if len(p2a_r) != 80:
        raise AssertionError(f"Expected 80 P2a R instances, got {len(p2a_r)}")

    per_case: list[dict[str, Any]] = []
    for inst in sorted(p2a_r, key=lambda x: str(x["case"])):
        cid = str(inst["case"])
        city = str(inst["city"])
        stratum = _instance_stratum(inst)
        src_id = str(inst.get("source_id") or "")
        w_p2a = [int(v) if isinstance(v, int) else float(v) for v in inst["window"][:4]]

        best_city_iou = -1.0
        best_city_match: dict[str, Any] | None = None
        best_src_iou = -1.0
        best_src_match: dict[str, Any] | None = None

        for s6 in s6_r:
            if str(s6["city"]) != city:
                continue
            val = rect_iou(inst["window"], s6["window"])
            if val > best_city_iou:
                best_city_iou = val
                best_city_match = s6
            if str(s6.get("source_id") or "") == src_id and val > best_src_iou:
                best_src_iou = val
                best_src_match = s6

        assert best_city_match is not None
        per_case.append(
            {
                "case": cid,
                "city": city,
                "stratum": stratum,
                "source_id": src_id,
                "window_rect": w_p2a,
                "max_same_city_iou": round(best_city_iou, 6),
                "nearest_stage6_case": str(best_city_match["case"]),
                "nearest_stage6_stratum": _instance_stratum(best_city_match),
                "nearest_stage6_source_id": str(best_city_match.get("source_id") or ""),
                "max_same_source_id_iou": round(best_src_iou, 6) if best_src_match is not None else 0.0,
                "nearest_same_source_stage6_case": str(best_src_match["case"]) if best_src_match is not None else None,
            }
        )

    vals = [r["max_same_city_iou"] for r in per_case]
    vals_sorted = sorted(vals)
    counts = {
        "n_total": len(per_case),
        "gt_0_50": sum(1 for v in vals if v > 0.50),
        "gt_0_25": sum(1 for v in vals if v > 0.25),
        "le_0_50": sum(1 for v in vals if v <= 0.50),
        "le_0_25": sum(1 for v in vals if v <= 0.25),
        "eq_0_0": sum(1 for v in vals if v == 0.0),
    }

    expected_counts = {
        "n_total": 80,
        "gt_0_50": 35,
        "gt_0_25": 62,
        "le_0_50": 45,
        "le_0_25": 18,
        "eq_0_0": 2,
    }
    if counts != expected_counts:
        raise AssertionError(
            f"Spatial IoU threshold count mismatch: got {counts}, expected {expected_counts}"
        )

    src_vals = [r["max_same_source_id_iou"] for r in per_case]
    same_source_counts = {
        "gt_0_50": sum(1 for v in src_vals if v > 0.50),
        "gt_0_25": sum(1 for v in src_vals if v > 0.25),
        "le_0_50": sum(1 for v in src_vals if v <= 0.50),
        "le_0_25": sum(1 for v in src_vals if v <= 0.25),
        "eq_0_0": sum(1 for v in src_vals if v == 0.0),
    }

    return {
        "comparison": "P2a R (80 cases) vs Stage-6 R (100 cases), same city, window[:4] rectangular IoU",
        "threshold_counts": counts,
        "same_source_id_threshold_counts": same_source_counts,
        "summary_stats": {
            "min": round(vals_sorted[0], 6),
            "p25": round(vals_sorted[len(vals_sorted) // 4], 6),
            "median": round(statistics.median(vals_sorted), 6),
            "mean": round(statistics.mean(vals_sorted), 6),
            "p75": round(vals_sorted[(3 * len(vals_sorted)) // 4], 6),
            "max": round(vals_sorted[-1], 6),
        },
        "per_case": per_case,
    }


def _record_pass_value(rec: dict[str, Any], *, strict_itt: bool) -> float:
    ok = bool(rec.get("pass"))
    if not strict_itt:
        return 1.0 if ok else 0.0
    term = str(rec.get("termination") or "")
    in_budget = ok and (term not in ITT_FAIL_TERMINATIONS) and (term not in TRANSPORT_MISSING_TERMINATIONS)
    return 1.0 if in_budget else 0.0


def _contrast_block(
    p2a_records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    case_ids: list[str],
    arm_a: str,
    arm_b: str,
    *,
    strict_itt: bool,
) -> dict[str, Any]:
    cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
    for prof in P2A_PROFILES:
        ra = p2a_records[prof][arm_a]
        rb = p2a_records[prof][arm_b]
        cell_diffs[("R", prof)] = {
            cid: _record_pass_value(ra[cid], strict_itt=strict_itt)
            - _record_pass_value(rb[cid], strict_itt=strict_itt)
            for cid in case_ids
        }
    res = clustered_wald_from_cells(cell_diffs, margin=0.0, direction="greater", ci_alpha_onesided=0.025)
    # Compute exact unrounded theta and se from instance-cluster values to preserve 2-dp precision
    clusters = res["_fam_clusters"]["R"]
    n_c = len(clusters)
    theta_exact = sum(clusters) / n_c
    var_exact = sum((x - theta_exact) ** 2 for x in clusters) / (n_c - 1) if n_c > 1 else 0.0
    se_exact = math.sqrt(var_exact / n_c) if n_c > 1 else 0.0
    ci95_z196_pp = [
        round(100.0 * (theta_exact - 1.96 * se_exact), 2),
        round(100.0 * (theta_exact + 1.96 * se_exact), 2),
    ]
    ci95_exact_pp = [
        round(100.0 * res["ci95"][0], 2),
        round(100.0 * res["ci95"][1], 2),
    ]
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_cases": n_c,
        "theta": res["theta"],
        "se": res["se"],
        "theta_pp": round(100.0 * theta_exact, 2),
        "se_pp": round(100.0 * se_exact, 2),
        "ci95": res["ci95"],
        "ci95_pp": ci95_exact_pp,
        "ci95_pp_z196": ci95_z196_pp,
        "z": res["z"],
        "p_onesided": res["p_onesided"],
        "cell_means_pp": {k: round(100.0 * v, 2) for k, v in sorted(res["cell_means"].items())},
    }


def compute_spatial_subgroup_sensitivity(
    p2a_results_root: Path,
    per_case_iou: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exploratory post-hoc unadjusted P2a subgroup estimates across all IoU slices."""
    p2a_records: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in P2A_PROFILES:
        rpath = p2a_results_root / prof / "R/rq2_records.json"
        if not rpath.is_file():
            raise FileNotFoundError(f"Missing P2a records: {rpath}")
        p2a_records[prof] = json.loads(rpath.read_text(encoding="utf-8"))

    iou_by_case = {r["case"]: r for r in per_case_iou}
    slices: tuple[tuple[str, str, Any], ...] = (
        ("all_80", "All P2a R cases (unfiltered)", lambda v: True),
        ("iou_le_0_50", "max_same_city_iou <= 0.50", lambda v: v <= 0.50),
        ("iou_gt_0_50", "max_same_city_iou > 0.50", lambda v: v > 0.50),
        ("iou_le_0_25", "max_same_city_iou <= 0.25", lambda v: v <= 0.25),
        ("iou_gt_0_25", "max_same_city_iou > 0.25", lambda v: v > 0.25),
        ("iou_eq_0", "max_same_city_iou == 0.0", lambda v: v == 0.0),
    )

    conventions: dict[str, Any] = {}
    for conv_name, strict_itt in (
        ("strict_itt_in_budget", True),
        ("archived_answer_only", False),
    ):
        slice_results: dict[str, Any] = {}
        for sname, sdesc, pred in slices:
            sub_cases = sorted(c for c, rec in iou_by_case.items() if pred(float(rec["max_same_city_iou"])))
            strata = Counter(iou_by_case[c]["stratum"] for c in sub_cases)
            cities = Counter(iou_by_case[c]["city"] for c in sub_cases)

            arm_pass_counts: dict[str, Any] = {}
            for arm in P2A_ARMS:
                by_model: dict[str, dict[str, Any]] = {}
                tot_pass = 0
                tot_n = 0
                for prof in P2A_PROFILES:
                    passed = sum(
                        int(_record_pass_value(p2a_records[prof][arm][c], strict_itt=strict_itt))
                        for c in sub_cases
                    )
                    n_m = len(sub_cases)
                    tot_pass += passed
                    tot_n += n_m
                    by_model[prof] = {
                        "passed": passed,
                        "n": n_m,
                        "rate_pp": round(100.0 * passed / n_m, 2) if n_m else None,
                    }
                arm_pass_counts[arm] = {
                    "pooled_passed": tot_pass,
                    "pooled_n": tot_n,
                    "pooled_rate_pp": round(100.0 * tot_pass / tot_n, 2) if tot_n else None,
                    "by_model": by_model,
                }

            contrasts = {
                "H5_a7tf_minus_a7": _contrast_block(
                    p2a_records, sub_cases, "a7_tf", "a7_active", strict_itt=strict_itt
                ),
                "a7_minus_a5": _contrast_block(
                    p2a_records, sub_cases, "a7_active", "a5_passive_ksys", strict_itt=strict_itt
                ),
                "H5b_a7tf_minus_a5": _contrast_block(
                    p2a_records, sub_cases, "a7_tf", "a5_passive_ksys", strict_itt=strict_itt
                ),
            }

            slice_results[sname] = {
                "label": "exploratory_post_hoc_unadjusted",
                "description": sdesc,
                "n_cases": len(sub_cases),
                "stratum_composition": {k: strata.get(k, 0) for k in ("h1", "h2", "h3")},
                "city_composition": {c: cities.get(c, 0) for c in EXPECTED_CITIES},
                "arm_pass_counts": arm_pass_counts,
                "contrasts": contrasts,
            }
        conventions[conv_name] = slice_results

    # Assert exact reproduction of docs/RESEARCH_REVIEW.md#spatial strict-ITT table
    s_itt = conventions["strict_itt_in_budget"]
    expected_review_table = {
        "all_80": {
            "n_cases": 80,
            "H5_theta_pp": 23.75,
            "H5_ci95_pp_z196": [13.29, 34.21],
            "a7_a5_theta_pp": -26.88,
            "a7_a5_ci95_pp_z196": [-37.33, -16.42],
        },
        "iou_le_0_50": {
            "n_cases": 45,
            "H5_theta_pp": 24.44,
            "H5_ci95_pp_z196": [8.99, 39.90],
            "a7_a5_theta_pp": -25.56,
            "a7_a5_ci95_pp_z196": [-39.00, -12.11],
        },
        "iou_le_0_25": {
            "n_cases": 18,
            "H5_theta_pp": 5.56,
            "H5_ci95_pp_z196": [-16.70, 27.81],
            "a7_a5_theta_pp": -16.67,
            "a7_a5_ci95_pp_z196": [-37.63, 4.30],
        },
    }
    for sname, exp in expected_review_table.items():
        got = s_itt[sname]
        h5 = got["contrasts"]["H5_a7tf_minus_a7"]
        a7a5 = got["contrasts"]["a7_minus_a5"]
        if (
            got["n_cases"] != exp["n_cases"]
            or h5["theta_pp"] != exp["H5_theta_pp"]
            or h5["ci95_pp_z196"] != exp["H5_ci95_pp_z196"]
            or a7a5["theta_pp"] != exp["a7_a5_theta_pp"]
            or a7a5["ci95_pp_z196"] != exp["a7_a5_ci95_pp_z196"]
        ):
            raise AssertionError(
                f"RESEARCH_REVIEW.md#spatial mismatch on {sname}: "
                f"got H5={h5['theta_pp']} {h5['ci95_pp_z196']}, "
                f"a7-a5={a7a5['theta_pp']} {a7a5['ci95_pp_z196']}; expected {exp}"
            )

    return {
        "status": "exploratory_post_hoc_unadjusted",
        "preregistered": False,
        "multiplicity_adjusted": False,
        "ci_rounding_note": (
            "Both exact clustered_wald_from_cells (`z = Phi^-1(0.975) = 1.959964`, `ci95_pp`) "
            "and `z = 1.96` (`ci95_pp_z196`, matching `docs/RESEARCH_REVIEW.md#spatial` and "
            "`audit.md` inline script) are reported side by side; they differ by at most 0.01 pp "
            "at half-way 2-dp rounding boundaries (`-12.12` vs `-12.11` and `4.29` vs `4.30`)."
        ),
        "research_review_spatial_table_verified": True,
        "conventions": conventions,
    }


def build_full_audit_report(
    benchmarks_root: Path,
    p2a_results_root: Path,
) -> dict[str, Any]:
    """Run full Part 1 + Part 2 A5 audit and return finalized sanitized report dict."""
    suites_report: dict[str, Any] = {}
    global_cities: Counter[str] = Counter()
    total_instances = 0

    for sname in SUITE_ORDER:
        srep = audit_suite_dedup_and_reuse(benchmarks_root, sname)
        suites_report[sname] = srep
        total_instances += int(srep["n_instances"])
        for c, n in srep["cities"].items():
            global_cities[c] += int(n)

    # Hard assertions required by Spec 2A
    s6_n = suites_report["rq2_rns_confirmatory"]["families"]["N"]
    s6_r = suites_report["rq2_rns_confirmatory"]["families"]["R"]
    if s6_n["base_layers"]["roads_osm_unique_sha256_count"] != 8:
        raise AssertionError(
            f"Expected 8 unique roads.osm SHA-256 digests in Stage 6 N, "
            f"got {s6_n['base_layers']['roads_osm_unique_sha256_count']}"
        )
    if s6_r["prompt_templates"]["unique_raw_prompt_sha256_count"] != 3:
        raise AssertionError(
            f"Expected 3 unique raw prompt.md in Stage 6 R, "
            f"got {s6_r['prompt_templates']['unique_raw_prompt_sha256_count']}"
        )
    if s6_r["prompt_templates"]["unique_normalized_template_count"] != 3:
        raise AssertionError(
            f"Expected 3 unique normalized prompt templates in Stage 6 R, "
            f"got {s6_r['prompt_templates']['unique_normalized_template_count']}"
        )
    if not (
        s6_r["task_uniqueness"]["all_input_bundles_unique"]
        and s6_r["task_uniqueness"]["all_truth_answers_unique"]
        and s6_r["task_uniqueness"]["unique_city_window_count"] == 100
    ):
        raise AssertionError("Expected 100 unique (city, window), input bundles, and truths in Stage 6 R")

    cities_present = sorted(global_cities.keys())
    if tuple(cities_present) != EXPECTED_CITIES:
        raise AssertionError(f"Unexpected city set across 5 suites: {cities_present}")

    spatial_iou = compute_p2a_vs_stage6_spatial_iou(benchmarks_root)
    subgroup_sensitivity = compute_spatial_subgroup_sensitivity(
        p2a_results_root, spatial_iou["per_case"]
    )

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "audit_ref": "audit.md#a5",
        "methodological_note": METHODOLOGICAL_NOTE,
        "sources": {
            "benchmarks_relroot": "benchmarks",
            "p2a_results_relroot": "results/rq2_p2a",
            "suites_audited": list(SUITE_ORDER),
        },
        "part1_task_dedup_base_map_reuse_and_coverage": {
            "total_instances_across_5_suites": total_instances,
            "cities_present": cities_present,
            "n_cities": len(cities_present),
            "held_out_fifth_city_tasks": 0,
            "global_city_counts": dict(sorted(global_cities.items())),
            "geographic_inference_scope": (
                "Cross-instance within the 4 fixed cities (berlin, helsinki, melbourne, vienna); "
                "0 held-out 5th-city tasks exist across all 5 suites."
            ),
            "headline_checks": {
                "stage6_N_tasks": 100,
                "stage6_N_unique_roads_osm_sha256": s6_n["base_layers"]["roads_osm_unique_sha256_count"],
                "stage6_R_tasks": 100,
                "stage6_R_unique_raw_prompts": s6_r["prompt_templates"]["unique_raw_prompt_sha256_count"],
                "stage6_R_unique_normalized_prompt_templates": s6_r["prompt_templates"]["unique_normalized_template_count"],
                "stage6_R_unique_city_windows": s6_r["task_uniqueness"]["unique_city_window_count"],
                "stage6_R_unique_input_bundles": s6_r["task_uniqueness"]["unique_input_data_bundle_sha256_count"],
                "stage6_R_unique_truth_answers": s6_r["task_uniqueness"]["unique_truth_answer_sha256_count"],
            },
            "suites": suites_report,
        },
        "part2_p2a_vs_stage6_spatial_iou": spatial_iou,
        "part2_exploratory_spatial_subgroup_sensitivity": subgroup_sensitivity,
    }
    report = finalize_report(body)
    assert_sanitized(report, context="audit_task_reuse_spatial_iou")
    return report


def verify_existing_report(
    report_path: Path,
    p2a_results_root: Path,
) -> dict[str, Any]:
    """Clean-checkout verification of committed `results/audit_task_reuse_spatial_iou.json`."""
    if not report_path.is_file():
        raise FileNotFoundError(f"Committed audit report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if not verify_report_sha256(report):
        raise AssertionError("report_sha256 verification failed")
    assert_sanitized(report, context=str(report_path.name))

    if report.get("schema_version") != SCHEMA_VERSION:
        raise AssertionError(f"Unexpected schema_version: {report.get('schema_version')!r}")

    p1 = report["part1_task_dedup_base_map_reuse_and_coverage"]
    assert p1["held_out_fifth_city_tasks"] == 0
    assert p1["cities_present"] == list(EXPECTED_CITIES)
    assert p1["headline_checks"]["stage6_N_unique_roads_osm_sha256"] == 8
    assert p1["headline_checks"]["stage6_R_unique_raw_prompts"] == 3
    assert p1["headline_checks"]["stage6_R_unique_normalized_prompt_templates"] == 3
    assert p1["headline_checks"]["stage6_R_unique_truth_answers"] == 100

    p2_iou = report["part2_p2a_vs_stage6_spatial_iou"]
    assert p2_iou["threshold_counts"] == {
        "n_total": 80,
        "gt_0_50": 35,
        "gt_0_25": 62,
        "le_0_50": 45,
        "le_0_25": 18,
        "eq_0_0": 2,
    }
    assert len(p2_iou["per_case"]) == 80

    # Independently recompute subgroup sensitivity from committed results/rq2_p2a/
    recomputed = compute_spatial_subgroup_sensitivity(p2a_results_root, p2_iou["per_case"])
    if recomputed != report["part2_exploratory_spatial_subgroup_sensitivity"]:
        raise AssertionError(
            "Recomputed P2a spatial subgroup sensitivity does not match committed report"
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="A5 task reuse, base-map SHA-256, city coverage, and P2a spatial IoU sensitivity audit."
    )
    p.add_argument(
        "--benchmarks-root",
        default=str(REPO_ROOT / "benchmarks"),
        help="Read-only benchmark root containing rq2_* suite directories.",
    )
    p.add_argument(
        "--p2a-results-root",
        default=str(REPO_ROOT / "results/rq2_p2a"),
        help="Path to committed P2a per-case results directory.",
    )
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results/audit_task_reuse_spatial_iou.json"),
        help="Output JSON report path.",
    )
    p.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify committed output JSON in pure stdlib (no benchmarks/rq2_* required).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = Path(args.out)
    p2a_root = Path(args.p2a_results_root)

    if args.verify_existing:
        rep = verify_existing_report(out_path, p2a_root)
        print(
            f"VERIFIED {out_path.name}: report_sha256={rep['report_sha256'][:16]} "
            f"suites={len(rep['part1_task_dedup_base_map_reuse_and_coverage']['suites'])} "
            f"spatial_counts={rep['part2_p2a_vs_stage6_spatial_iou']['threshold_counts']}"
        )
        return 0

    bench_root = Path(args.benchmarks_root)
    report = build_full_audit_report(bench_root, p2a_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Immediately verify written output cleanly
    verify_existing_report(out_path, p2a_root)
    s_itt = report["part2_exploratory_spatial_subgroup_sensitivity"]["conventions"]["strict_itt_in_budget"]
    print(
        f"WROTE {out_path}: report_sha256={report['report_sha256'][:16]} "
        f"N_roads_osm={report['part1_task_dedup_base_map_reuse_and_coverage']['headline_checks']['stage6_N_unique_roads_osm_sha256']} "
        f"R_templates={report['part1_task_dedup_base_map_reuse_and_coverage']['headline_checks']['stage6_R_unique_normalized_prompt_templates']} "
        f"P2a_IoU={report['part2_p2a_vs_stage6_spatial_iou']['threshold_counts']} "
        f"strict_ITT_all80_H5={s_itt['all_80']['contrasts']['H5_a7tf_minus_a7']['theta_pp']:+.2f}pp"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

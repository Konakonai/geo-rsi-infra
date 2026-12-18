"""Parameterized P2b 5-Family Benchmark Generator (`benchmarks/gen_p2b_families.py`).

Generates strictly zero-overlap, spatially independent (`IoU <= 0.25`), knowledge-neutral
(`Q4-5`), quality-gated (`audit_case_quality` `ok=True`, `min_pairwise_sep >= 1.5`)
benchmark instances across all 5 P2b candidate families using ONLY local cached city data
(`benchmarks/.cache/cities/{vienna,berlin,helsinki,melbourne}/{dem_30m.tif,pop_100m.tif,parks.geojson}`):

  - **`N4`** (`p2b_n4`): ECMWF ERA5 single-level hourly vs ERA5-Land cumulative-from-00:00-UTC
    precipitation (`tp`, metres) NetCDF deaccumulation & UTC calendar-day totals (mm).
    Active tool: `tools_rq2/deaccumulate.py`.
  - **`P`** (`p2b_pop`): WorldPop 100 m extensive population count conservative resampling onto
    target UTM grids (`250/300/350 m`) + zonal totals.
    Active tool: `tools_rq2/conservative_resample.py`.
  - **`V`** (`p2b_vec`, backup `<=0` candidate): Dirty multi-layer GeoPackage vector cleaning
    (3 active mixed-CRS layers, overlapping parcels, invalid self-touching polygons).
    Active tool: `tools_rq2/vector_clean.py`.
  - **`F`** (`p2b_flood`): Vertical datum conversion (`W_cm` + `zero_height_m` + `datum_to_egm2008.tif`)
    + river profile interpolation + 8-connected flood inundation & building exposure.
    Active tool: `tools_rq2/gauge_datum.py`.
  - **`H`** (`p2b_hydro`, orthogonal non-GTFS `pred > 0` candidate): Barnes Priority-Flood
    depression filling + projected-distance ESRI D8 flow routing + GPS pour-point snapping
    & upstream catchment delineation (`catchment_km2`, `mean_elev_m`).
    Active tool: `tools_rq2/hydro_flow.py`.

Modes & Reserved Seed Bands (enforced via `benchmarks/registry.py`):
  - `--mode dev-npi`      : 3 dev cases/family in `8390..8399` (`p2_pilot` band) for NPI rubric.
  - `--mode pilot`        : 12 pilot cases/family in `8200..8389` (`p2_pilot` band, disjoint
                            from P3 `8360..8377` and dev-npi `8390..8399`).
  - `--mode confirmatory` : 50 confirmatory cases/family in `7400..7599` (`p2b_conf` band).
                            FAILS CLOSED unless `--allow-p2b-post-prereg` is passed, git tag
                            `prereg-v2b` exists, and frozen P2b code paths are clean.

Hard Safety Invariants (closing REQ-001 `B3`, `Q4-5`, `Q4-6`):
  - NEVER deletes any other benchmark directory; refuses to overwrite an existing non-empty
    `--out-dir` unless `--overwrite-out-dir` is explicitly passed.
  - NEVER passes `allow_suites` to `assert_zero_overlap`; checks against ALL
    `benchmarks/BURNED_REGISTRY*.json` ledgers (`require_source_meta=True`).
  - Enforces spatial window `IoU <= 0.25` between any two instances sharing a city source
    raster/vector (both within-family AND cross-family between `F` and `H` on `dem_30m.tif`)
    across all 65 planned slots (`3 dev-npi + 12 pilot + 50 confirmatory`).
  - Records exact SHA-256 of every cached city raster/vector file in `manifest.json`.
  - ZERO machine-dependent branches (e.g., no `has_mel_pop`); fails closed if any city cache
    file is missing.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import heapq
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import netCDF4 as nc
import numpy as np
import pyproj
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.registry import assert_seed_band, assert_zero_overlap  # noqa: E402
from benchmarks.score import audit_case_quality  # noqa: E402
from tools_rq2.deaccumulate import deaccumulate_nc  # noqa: E402

CACHE_CITIES = REPO_ROOT / "benchmarks" / ".cache" / "cities"
TOOLS_RQ2_DIR = REPO_ROOT / "tools_rq2"

CITIES: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")
ALL_FAMILIES: tuple[str, ...] = ("N4", "P", "V", "F", "H")
DEFAULT_CONFIRMATORY_FAMILIES: tuple[str, ...] = ("N4", "P", "F", "H")

CITY_METRIC_CRS: dict[str, str] = {
    "vienna": "EPSG:32633",
    "berlin": "EPSG:32633",
    "helsinki": "EPSG:32635",
    "melbourne": "EPSG:32755",
}
CITY_ALT_CRS: dict[str, str] = {
    "vienna": "EPSG:3035",
    "berlin": "EPSG:3035",
    "helsinki": "EPSG:3035",
    "melbourne": "EPSG:3577",
}
CITY_LOCAL_DATUM: dict[str, tuple[str, str]] = {
    "vienna": ("EPSG:5778", "GHA_Austria"),
    "berlin": ("EPSG:7837", "DHHN2016"),
    "helsinki": ("EPSG:3900", "N2000"),
    "melbourne": ("EPSG:5711", "AHD"),
}
REQUIRED_CACHE_FILES: tuple[str, ...] = ("dem_30m.tif", "pop_100m.tif", "parks.geojson")

# Exact ESRI D8 neighbor order: clockwise from East (matching tools_rq2/hydro_flow.py!)
D8_DIRS: tuple[tuple[int, int, int, bool], ...] = (
    (0, 1, 1, False),    # E
    (1, 1, 2, True),     # SE
    (1, 0, 4, False),    # S
    (1, -1, 8, True),    # SW
    (0, -1, 16, False),  # W
    (-1, -1, 32, True),  # NW
    (-1, 0, 64, False),  # N
    (-1, 1, 128, True),  # NE
)
D4_DIRS: tuple[tuple[int, int, int, bool], ...] = (
    (0, 1, 1, False),
    (1, 0, 4, False),
    (0, -1, 16, False),
    (-1, 0, 64, False),
)
D8_CODE_TO_DRDC: dict[int, tuple[int, int]] = {code: (dr, dc) for dr, dc, code, _ in D8_DIRS}

# Seed schedules per mode (strictly inside reserved bands; pilot avoids P3 8360..8377 and dev-npi 8390..8399)
DEV_NPI_SEEDS: dict[str, list[int]] = {
    "N4": [8390, 8391, 8392],
    "P": [8393, 8394, 8395],
    "V": [8396, 8397, 8398],
    "F": [8391, 8394, 8397],
    "H": [8392, 8395, 8399],
}
PILOT_SEEDS: dict[str, list[int]] = {
    "N4": list(range(8200, 8212)),
    "P": list(range(8220, 8232)),
    "V": list(range(8240, 8252)),
    "F": list(range(8260, 8272)),
    "H": list(range(8280, 8292)),
}
CONFIRMATORY_SLOT_RANGES: tuple[tuple[int, int], ...] = (
    (7400, 7450),
    (7450, 7500),
    (7500, 7550),
    (7550, 7600),
)
# Canonical disjoint confirmatory seed blocks (N4/P/F/H; backup V takes the unused <=0 slot via resolve_confirmatory_seeds!)
CONFIRMATORY_SEEDS: dict[str, list[int]] = {
    "N4": list(range(7400, 7450)),
    "P": list(range(7450, 7500)),
    "F": list(range(7500, 7550)),
    "H": list(range(7550, 7600)),
}

DEFAULT_PLANNED_SLOTS = 80
RETRY_INDICES: tuple[int, ...] = (0, 1, 2, 3)

# Slot offsets into the unified 80-slot per-family spatial window plan:
#   dev-npi: [0..2] (3) | pilot: [3..14] (12) | confirmatory: [15..64] (50)
#   pilot spare: [65..69] (5) | confirmatory spare: [70..79] (10) — strictly disjoint by mode (B5)!
MODE_SLOT_OFFSETS: dict[str, int] = {
    "dev-npi": 0,
    "pilot": 3,
    "confirmatory": 15,
}
MODE_SPARE_RANGES: dict[str, tuple[int, int]] = {
    "dev-npi": (65, 65),
    "pilot": (65, 70),
    "confirmatory": (70, 80),
}
MODE_SEED_BANDS: dict[str, str] = {
    "dev-npi": "p2_pilot",
    "pilot": "p2_pilot",
    "confirmatory": "p2b_conf",
}

_PROTECTED_BENCHMARK_SUITES: frozenset[str] = frozenset({
    "cases",
    "week2_proto15",
    "rq2_t1_paired80",
    "t1_v2_balanced80",
    "v2_hard8",
    "e3_pool",
    "rq2_rns_pilot",
    "rq2_rns_pilot_retry",
    "rq2_rns_pilot_retry_v2",
    "rq2_rns_confirmatory",
    "rq2_p2a_confirmatory",
    ".cache",
})


def resolve_confirmatory_seeds(families: tuple[str, ...]) -> dict[str, list[int]]:
    """Assign strictly disjoint 50-seed blocks in `p2b_conf` (7400..7599) to <=4 confirmatory families.

    Guarantees `P` and backup `V` NEVER share seed range `7450..7499` (B5).
    """
    unique_fams = tuple(dict.fromkeys(families))
    if len(unique_fams) > len(CONFIRMATORY_SLOT_RANGES):
        raise ValueError(
            f"Confirmatory band `p2b_conf` (7400..7599) holds 200 seeds (4 x 50); "
            f"cannot assign disjoint 50-seed blocks to {len(unique_fams)} families: {unique_fams}"
        )
    assigned: dict[str, list[int]] = {}
    used_slots: set[int] = set()
    preferred = {"N4": 0, "P": 1, "F": 2, "H": 3}
    for fam in unique_fams:
        if fam in preferred:
            si = preferred[fam]
            lo, hi = CONFIRMATORY_SLOT_RANGES[si]
            assigned[fam] = list(range(lo, hi))
            used_slots.add(si)
    # Assign backup `V` (or any remaining family) to the first unused disjoint 50-seed slot
    for fam in unique_fams:
        if fam not in assigned:
            free = [si for si in range(len(CONFIRMATORY_SLOT_RANGES)) if si not in used_slots]
            if not free:
                raise ValueError(f"No free disjoint confirmatory seed slot remaining for {fam!r}")
            si = free[0]
            lo, hi = CONFIRMATORY_SLOT_RANGES[si]
            assigned[fam] = list(range(lo, hi))
            used_slots.add(si)
    # Invariant: all assigned confirmatory seeds are pairwise disjoint
    all_seeds = [s for sl in assigned.values() for s in sl]
    assert len(all_seeds) == len(set(all_seeds)), "Confirmatory seed overlap detected"
    return assigned

_P2B_FROZEN_PATHS: tuple[str, ...] = (
    "benchmarks/gen_p2b_families.py",
    "benchmarks/score_p2b_npi.py",
    "benchmarks/score.py",
    "benchmarks/registry.py",
    "tools_rq2/deaccumulate.py",
    "tools_rq2/p2b_capsules.py",
    "tools_rq2/conservative_resample.py",
    "tools_rq2/vector_clean.py",
    "tools_rq2/gauge_datum.py",
    "tools_rq2/hydro_flow.py",
)

MAX_SPATIAL_IOU = 0.25


# ===========================================================================
# Utility helpers: SHA-256, JSON, git tag gate, spatial IoU
# ===========================================================================
def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_cache_file_hashes(cache_cities: Path = CACHE_CITIES) -> dict[str, str]:
    """Verify all required cached city rasters/vectors exist and return relative path -> SHA-256."""
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for city in CITIES:
        for fname in REQUIRED_CACHE_FILES:
            fp = cache_cities / city / fname
            rel = f"benchmarks/.cache/cities/{city}/{fname}"
            if not fp.is_file():
                missing.append(rel)
            else:
                hashes[rel] = _file_sha256(fp)
    if missing:
        raise FileNotFoundError(
            "Missing required local city cache file(s) (external downloads are forbidden): "
            + ", ".join(missing)
        )
    return hashes


def rect_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection-over-Union of two axis-aligned rectangles `(x0, y0, x1, y1)`."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(0.0, (bx1 - bx0) * (by1 - by0))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def verify_spatial_iou_bounds(
    rects_by_source: dict[str, list[tuple[str, tuple[float, float, float, float]]]],
    *,
    max_iou: float = MAX_SPATIAL_IOU,
) -> dict[str, Any]:
    """Assert every pair of windows sharing a source key satisfies `IoU <= max_iou`."""
    violations: list[dict[str, Any]] = []
    overall_max = 0.0
    per_source_max: dict[str, float] = {}
    total_pairs = 0
    for src_key, items in sorted(rects_by_source.items()):
        s_max = 0.0
        for i in range(len(items)):
            id_a, ra = items[i]
            for j in range(i + 1, len(items)):
                id_b, rb = items[j]
                total_pairs += 1
                iou = rect_iou(ra, rb)
                if iou > s_max:
                    s_max = iou
                if iou > overall_max:
                    overall_max = iou
                if iou > max_iou + 1e-9:
                    violations.append(
                        {"source": src_key, "a": id_a, "b": id_b, "iou": round(iou, 4)}
                    )
        per_source_max[src_key] = round(s_max, 4)
    if violations:
        raise AssertionError(
            f"Spatial IoU > {max_iou} violated ({len(violations)} pairs): {violations[:10]}"
        )
    return {
        "max_iou_allowed": max_iou,
        "observed_max_iou": round(overall_max, 4),
        "total_pairs_checked": total_pairs,
        "per_source_max_iou": per_source_max,
    }


def _resolve_git_common_dir(repo_root: Path = REPO_ROOT) -> Path:
    git_entry = repo_root / ".git"
    if git_entry.is_file():
        txt = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
        if txt.startswith("gitdir:"):
            gd = Path(txt.split(":", 1)[1].strip())
            if not gd.is_absolute():
                gd = (repo_root / gd).resolve()
            common = gd / "commondir"
            if common.is_file():
                cd = Path(common.read_text(encoding="utf-8").strip())
                return cd if cd.is_absolute() else (gd / cd).resolve()
            return gd
    return git_entry


def _has_git_tag_pure_python(tag_name: str, *, repo_root: Path = REPO_ROOT) -> bool:
    git_dir = _resolve_git_common_dir(repo_root)
    if (git_dir / "refs" / "tags" / tag_name).is_file():
        return True
    packed = git_dir / "packed-refs"
    if packed.is_file():
        target = f"refs/tags/{tag_name}"
        for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == target:
                return True
    return False


def assert_p2a_ledger_registered(
    *,
    repo_root: Path = REPO_ROOT,
    expected_n: int = 90,
) -> dict[str, Any]:
    """Fail-closed B3 check: `benchmarks/BURNED_REGISTRY_P2A.json` must exist, be git-tracked,
    contain `expected_n` (90) entries, belong to `rq2_p2a_confirmatory*`, and cover the exact
    90 P2a confirmatory instances (80 R + 10 R_oos, seeds `7300..7389`).
    """
    import re

    ledger_rel = "benchmarks/BURNED_REGISTRY_P2A.json"
    ledger_path = repo_root / ledger_rel
    if not ledger_path.is_file():
        raise SystemExit(
            f"REFUSED (B3): Required P2a burned ledger `{ledger_rel}` does not exist! "
            "Register all 90 P2a instances into benchmarks/BURNED_REGISTRY_P2A.json before generating P2b pilot/confirmatory pools."
        )
    if shutil.which("git") is not None:
        git_base = ["git", "-c", "safe.directory=*", "-C", str(repo_root)]
        trk = subprocess.run(
            [*git_base, "ls-files", "--error-unmatch", ledger_rel],
            capture_output=True,
            text=True,
            check=False,
        )
        if trk.returncode != 0:
            raise SystemExit(
                f"REFUSED (B3): `{ledger_rel}` exists on disk but is NOT git-tracked! "
                "Commit benchmarks/BURNED_REGISTRY_P2A.json before generating P2b pilot/confirmatory pools."
            )
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        entries = data.get("entries", [])
        n_entries = len(entries)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"REFUSED (B3): Could not parse `{ledger_rel}`: {exc}")
    if n_entries != expected_n:
        raise SystemExit(
            f"REFUSED (B3): `{ledger_rel}` has {n_entries} entries (expected exactly {expected_n})."
        )

    # Verify suite membership and exact 90 P2a case/seed coverage (80 R + 10 R_oos, seeds 7300..7389)
    bad_suites = sorted({str(e.get("suite", "")) for e in entries if not str(e.get("suite", "")).startswith("rq2_p2a_confirmatory")})
    if bad_suites:
        raise SystemExit(
            f"REFUSED (B3): `{ledger_rel}` contains non-P2a suite label(s): {bad_suites} "
            "(expected suite starting with `rq2_p2a_confirmatory`)."
        )
    r_nums: set[int] = set()
    oos_nums: set[int] = set()
    explicit_seeds: list[int] = []
    for e in entries:
        cid = str(e.get("case", ""))
        m_r = re.match(r"^rq2_r_(\d{3})_", cid)
        m_oos = re.match(r"^rq2_r_oos_(\d{2})_", cid)
        if m_r:
            r_nums.add(int(m_r.group(1)))
        elif m_oos:
            oos_nums.add(int(m_oos.group(1)))
        if "seed" in e and e["seed"] is not None:
            explicit_seeds.append(int(e["seed"]))

    if r_nums != set(range(1, 81)) or oos_nums != set(range(1, 11)):
        raise SystemExit(
            f"REFUSED (B3): `{ledger_rel}` does not cover exact 80 R (001..080) + 10 R_oos (01..10) P2a cases "
            f"(got {len(r_nums)} R, {len(oos_nums)} R_oos)."
        )
    if explicit_seeds and set(explicit_seeds) != set(range(7300, 7390)):
        raise SystemExit(
            f"REFUSED (B3): `{ledger_rel}` explicit seeds do not match exact P2a confirmatory range 7300..7389."
        )
    p2a_manifest = repo_root / "benchmarks" / "rq2_p2a_confirmatory" / "manifest.json"
    if p2a_manifest.is_file():
        try:
            man = json.loads(p2a_manifest.read_text(encoding="utf-8"))
            man_cases = {str(x["case"]) for x in man.get("instances", [])}
            man_seeds = {int(x["seed"]) for x in man.get("instances", []) if "seed" in x}
            led_cases = {str(e.get("case", "")) for e in entries}
            if man_cases and led_cases != man_cases:
                raise SystemExit(
                    f"REFUSED (B3): `{ledger_rel}` case set does not match benchmarks/rq2_p2a_confirmatory/manifest.json."
                )
            if man_seeds and man_seeds != set(range(7300, 7390)):
                raise SystemExit(
                    "REFUSED (B3): benchmarks/rq2_p2a_confirmatory/manifest.json seeds do not match 7300..7389."
                )
        except (OSError, ValueError):
            pass

    return {"ledger": ledger_rel, "n_entries": n_entries, "n_r": len(r_nums), "n_r_oos": len(oos_nums)}


def _registered_burned_suites(repo_root: Path) -> set[str]:
    suites: set[str] = set()
    bench = repo_root / "benchmarks"
    if not bench.is_dir():
        return suites
    for lp in sorted(bench.glob("BURNED_REGISTRY*.json")):
        try:
            data = json.loads(lp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for s in data.get("suites") or []:
            if s:
                suites.add(str(s))
        for e in data.get("entries") or []:
            if isinstance(e, dict) and e.get("suite"):
                suites.add(str(e["suite"]))
    return suites


def assert_safe_overwrite_target(out_dir: Path, *, repo_root: Path = REPO_ROOT) -> None:
    """Fail-closed A9 strict allowlist + registered-suite guard for `--overwrite-out-dir`.

    Permits overwriting ONLY if resolved `out_dir` is:
      1. Strictly OUTSIDE `repo_root` AND either under `tempfile.gettempdir()` or non-existent/empty, OR
      2. A direct child of `repo_root / "benchmarks"` whose name starts with `rq2_p2b_` AND
         does NOT match any suite already registered in `benchmarks/BURNED_REGISTRY*.json`.
    Rejects everything else (`repo_root`, `tools_rq2/`, `docs/`, `prereg/`, `benchmarks/.cache/cities`,
    registered burned suites, or arbitrary non-empty directories outside `/tmp`).
    """
    import tempfile

    target = out_dir.resolve()
    root = repo_root.resolve()
    bench = (root / "benchmarks").resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    is_inside_repo = (target == root) or (root in target.parents)
    if not is_inside_repo:
        in_tmp = (target != tmp_root) and (tmp_root in target.parents)
        is_empty_or_new = (not target.exists()) or (target.is_dir() and not any(target.iterdir()))
        if in_tmp or is_empty_or_new:
            return
        raise ValueError(
            f"REFUSED (A9 allowlist): external non-empty target outside `{tmp_root}` refused: {target}"
        )
    if target.parent == bench and target.name.startswith("rq2_p2b_"):
        reg_suites = _registered_burned_suites(root)
        if target.name in reg_suites:
            raise ValueError(
                f"REFUSED (A9 registered suite): `{target.name}` is already recorded in "
                "benchmarks/BURNED_REGISTRY*.json and may not be overwritten!"
            )
        return
    raise ValueError(
        f"REFUSED (A9 allowlist): `--overwrite-out-dir` only permits tempdir paths outside `{root}` "
        f"or unregistered direct children matching `{bench}/rq2_p2b_*`; refused: {target}"
    )


def _verify_p2b_prereg_sha_table(
    prereg_doc: Path,
    *,
    frozen_paths: tuple[str, ...],
    repo_root: Path = REPO_ROOT,
    include_p2a_ledger: bool = True,
) -> dict[str, str]:
    """Fail-closed no-git fallback (B3): parse SHA-256 table in `docs/PREREG_V2B.md` and verify
    EVERY frozen P2b path AND `benchmarks/BURNED_REGISTRY_P2A.json` against disk.
    """
    import re

    if not prereg_doc.is_file():
        raise SystemExit(
            f"REFUSED (B3): `git` unavailable and `{prereg_doc.name}` missing ({prereg_doc}); "
            "cannot verify frozen P2b code & ledger integrity."
        )
    text = prereg_doc.read_text(encoding="utf-8")
    expected: dict[str, str] = {}
    pending_hits: list[str] = []
    for line in text.splitlines():
        st = line.strip()
        m_hex = re.match(r"^\|\s*`([A-Za-z0-9_./-]+\.(?:py|json))`\s*\|.*\|\s*`([0-9a-f]{64})`\s*\|$", st)
        if m_hex:
            expected[m_hex.group(1)] = m_hex.group(2)
            continue
        m_pend = re.match(r"^\|\s*`([A-Za-z0-9_./-]+\.(?:py|json))`\s*\|.*PENDING_", st)
        if m_pend:
            pending_hits.append(m_pend.group(1))

    required = list(frozen_paths)
    if include_p2a_ledger and "benchmarks/BURNED_REGISTRY_P2A.json" not in required:
        required.append("benchmarks/BURNED_REGISTRY_P2A.json")
    for rel in sorted(expected):
        if rel not in required:
            required.append(rel)

    errors: list[str] = []
    if pending_hits:
        errors.append(f"unfilled PENDING_ SHA entries in {prereg_doc.name}: {sorted(set(pending_hits))}")
    for rel in required:
        fp = repo_root / rel
        if not fp.is_file():
            errors.append(f"missing file: {rel}")
            continue
        exp = expected.get(rel)
        if not exp:
            errors.append(f"missing 64-hex SHA-256 in {prereg_doc.name}: {rel}")
            continue
        got = _file_sha256(fp)
        if got != exp:
            errors.append(f"SHA mismatch on {rel}: live={got[:12]} != prereg={exp[:12]}")
    if errors:
        raise SystemExit(
            f"REFUSED (B3): No-git frozen code/ledger SHA verification failed against {prereg_doc.name}:\n"
            + "\n".join(errors)
        )
    return expected


def assert_p2b_confirmatory_prereg_ready(
    allow_flag: bool,
    *,
    repo_root: Path = REPO_ROOT,
    tag_name: str = "prereg-v2b",
    frozen_paths: tuple[str, ...] = _P2B_FROZEN_PATHS,
    skip_p2a_ledger_check: bool = False,
) -> None:
    """Fail-closed guard for `--mode confirmatory` (`7400..7599`)."""
    if not allow_flag:
        raise SystemExit(
            f"REFUSED: P2b confirmatory pool (7400..7599) may ONLY be generated after `{tag_name}` "
            "tag with `--allow-p2b-post-prereg`!"
        )
    if not skip_p2a_ledger_check:
        assert_p2a_ledger_registered(repo_root=repo_root)

    if shutil.which("git") is None:
        if not _has_git_tag_pure_python(tag_name, repo_root=repo_root):
            raise SystemExit(
                f"REFUSED: Git tag `{tag_name}` does not exist in repository! "
                f"Tag `{tag_name}` before generating P2b confirmatory pool."
            )
        _verify_p2b_prereg_sha_table(
            repo_root / "docs" / "PREREG_V2B.md",
            frozen_paths=frozen_paths,
            repo_root=repo_root,
            include_p2a_ledger=(not skip_p2a_ledger_check),
        )
        return

    git_base = ["git", "-c", "safe.directory=*", "-C", str(repo_root)]
    tag_proc = subprocess.run(
        [*git_base, "rev-parse", "-q", "--verify", f"refs/tags/{tag_name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_proc.returncode != 0 or not tag_proc.stdout.strip():
        raise SystemExit(
            f"REFUSED: Git tag `{tag_name}` does not exist in repository! "
            f"Tag `{tag_name}` before generating P2b confirmatory pool."
        )
    check_paths = list(frozen_paths)
    if not skip_p2a_ledger_check and "benchmarks/BURNED_REGISTRY_P2A.json" not in check_paths:
        check_paths.append("benchmarks/BURNED_REGISTRY_P2A.json")
    existing_paths = [p for p in check_paths if (repo_root / p).exists()]
    if existing_paths:
        st_proc = subprocess.run(
            [*git_base, "status", "--porcelain", "--", *existing_paths],
            capture_output=True,
            text=True,
            check=False,
        )
        if st_proc.returncode != 0:
            raise SystemExit(f"REFUSED: Could not verify git cleanliness of frozen P2b code: {st_proc.stderr.strip()}")
        if st_proc.stdout.strip():
            raise SystemExit(
                f"REFUSED: Uncommitted modifications detected in frozen `{tag_name}` code paths:\n"
                + st_proc.stdout.strip()
            )
        # B3/A9: Also verify HEAD matches `tag_name` on all frozen paths (catches post-tag commits!)
        diff_proc = subprocess.run(
            [*git_base, "diff", "--quiet", tag_name, "--", *existing_paths],
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_proc.returncode != 0:
            raise SystemExit(
                f"REFUSED (B3): Frozen P2b code paths differ from git tag `{tag_name}` "
                "(post-tag committed or unstaged modification detected)!"
            )


def _case_rng(seed: int, family: str, slot_idx: int, retry_index: int = 0) -> np.random.Generator:
    """Deterministic per-case RNG keyed by `(seed, family, slot_idx, retry_index)`."""
    key = f"p2b:{family}:{seed}:{slot_idx}" if retry_index == 0 else f"p2b:{family}:{seed}:{slot_idx}:retry{retry_index}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


# ===========================================================================
# Deterministic Spatial Window Planner (65 slots/family, IoU <= 0.25)
# ===========================================================================
def _plan_pop_city_windows(city: str, n_needed: int, *, cache_cities: Path = CACHE_CITIES) -> list[dict[str, Any]]:
    """Plan `n_needed` `48x48` pop_100m.tif tiles in `city` with pairwise `IoU <= 0.20 <= 0.25`."""
    src_path = cache_cities / city / "pop_100m.tif"
    sz = 48
    stride = 32  # overlap 16/48 -> max 1D IoU = 16/(96-16) = 0.20
    cands: list[dict[str, Any]] = []
    with rasterio.open(src_path) as ds:
        arr = ds.read(1).astype(np.float64)
        nd = float(ds.nodata) if ds.nodata is not None else -99999.0
        H, W = arr.shape
        valid = np.isfinite(arr) & (arr >= 0.0) & (arr != nd)
        for r0 in range(0, H - sz + 1, stride):
            for c0 in range(0, W - sz + 1, stride):
                sub = arr[r0 : r0 + sz, c0 : c0 + sz]
                vm = valid[r0 : r0 + sz, c0 : c0 + sz]
                # Require strong population signal inside interior (excluding 3-px top/bottom nodata strips)
                inner_vm = vm[3:-3, :]
                inner_sum = float(sub[3:-3, :][inner_vm].sum()) if inner_vm.any() else 0.0
                if float(inner_vm.mean()) >= 0.45 and inner_sum >= 6000.0:
                    cands.append(
                        {
                            "city": city,
                            "c0": int(c0),
                            "r0": int(r0),
                            "cw": sz,
                            "rh": sz,
                            "rect": (float(c0), float(r0), float(c0 + sz), float(r0 + sz)),
                            "pop_sum": round(inner_sum, 1),
                        }
                    )
    # Deterministic spatial spread ordering (shuffle deterministically, prefer higher-signal windows)
    cands.sort(key=lambda d: (-d["pop_sum"], d["r0"], d["c0"]))
    pool = cands[: max(n_needed + 4, int(len(cands) * 0.85))]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"plan_pop:{city}".encode()).digest()[:8], "little"))
    order = rng.permutation(len(pool))
    picked: list[dict[str, Any]] = []
    for idx in order:
        cand = pool[int(idx)]
        if all(rect_iou(cand["rect"], p["rect"]) <= MAX_SPATIAL_IOU for p in picked):
            picked.append(cand)
            if len(picked) >= n_needed:
                break
    if len(picked) < n_needed:
        raise RuntimeError(f"Insufficient pop_100m.tif windows for {city}: needed {n_needed}, found {len(picked)}")
    return picked


def _plan_dem_city_windows(
    city: str,
    n_flood: int,
    n_hydro: int,
    *,
    size_px: int = 96,
    cache_cities: Path = CACHE_CITIES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Plan checkerboard-disjoint DEM windows for BOTH `F` and `H` on `dem_30m.tif`.

    Every pair `(F vs F)`, `(H vs H)`, AND `(F vs H)` satisfies `IoU <= 0.25`!
    """
    src_path = cache_cities / city / "dem_30m.tif"
    crs_m = CITY_METRIC_CRS[city]
    with rasterio.open(src_path) as ds:
        H, W = ds.height, ds.width
        b = ds.bounds
        tf = pyproj.Transformer.from_crs(ds.crs, crs_m, always_xy=True)
        cx_ll, cy_ll = 0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top)
        x0, y0 = tf.transform(cx_ll, cy_ll)
        x1, _ = tf.transform(cx_ll + abs(ds.transform.a), cy_ll)
        _, y1 = tf.transform(cx_ll, cy_ll + abs(ds.transform.e))
        m_per_col = abs(x1 - x0)
        m_per_row = abs(y1 - y0)
        need_w = int(math.ceil(size_px * 30.0 / m_per_col)) + 6
        need_h = int(math.ceil(size_px * 30.0 / m_per_row)) + 6
        sx = int(math.ceil(need_w * 0.62))  # max 1D overlap <= 0.38 -> IoU <= 0.2346 <= 0.25
        sy = int(math.ceil(need_h * 0.62))
        nx = 1 + max(0, (W - need_w) // sx)
        ny = 1 + max(0, (H - need_h) // sy)
        arr = ds.read(1).astype(np.float64)

        f_cands: list[dict[str, Any]] = []
        h_cands: list[dict[str, Any]] = []
        for iy in range(ny):
            for ix in range(nx):
                r0, c0 = iy * sy, ix * sx
                sub = arr[r0 : r0 + need_h, c0 : c0 + need_w]
                finite = np.isfinite(sub)
                if float(finite.mean()) < 0.95:
                    continue
                relief = float(np.nanmax(sub) - np.nanmin(sub))
                land_frac = float(np.mean(sub[finite] > 0.5))
                if relief < 2.5 or land_frac < 0.30:
                    continue
                rec = {
                    "city": city,
                    "c0": int(c0),
                    "r0": int(r0),
                    "cw": int(need_w),
                    "rh": int(need_h),
                    "size_px": int(size_px),
                    "rect": (float(c0), float(r0), float(c0 + need_w), float(r0 + need_h)),
                    "relief_m": round(relief, 2),
                }
                if (iy + ix) % 2 == 0:
                    f_cands.append(rec)
                else:
                    h_cands.append(rec)

    rng_f = np.random.default_rng(int.from_bytes(hashlib.sha256(f"plan_dem_F:{city}".encode()).digest()[:8], "little"))
    rng_h = np.random.default_rng(int.from_bytes(hashlib.sha256(f"plan_dem_H:{city}".encode()).digest()[:8], "little"))

    f_perm = [f_cands[int(i)] for i in rng_f.permutation(len(f_cands))]
    h_perm = [h_cands[int(i)] for i in rng_h.permutation(len(h_cands))]

    picked_all: list[dict[str, Any]] = []
    picked_f: list[dict[str, Any]] = []
    for cand in f_perm:
        if all(rect_iou(cand["rect"], p["rect"]) <= MAX_SPATIAL_IOU for p in picked_all):
            picked_f.append(cand)
            picked_all.append(cand)
            if len(picked_f) >= n_flood:
                break

    picked_h: list[dict[str, Any]] = []
    for cand in h_perm:
        if all(rect_iou(cand["rect"], p["rect"]) <= MAX_SPATIAL_IOU for p in picked_all):
            picked_h.append(cand)
            picked_all.append(cand)
            if len(picked_h) >= n_hydro:
                break

    if len(picked_f) < n_flood or len(picked_h) < n_hydro:
        raise RuntimeError(
            f"Insufficient DEM windows for {city}: F={len(picked_f)}/{n_flood}, H={len(picked_h)}/{n_hydro}"
        )
    return picked_f, picked_h


def _plan_parks_city_windows(city: str, n_needed: int, *, cache_cities: Path = CACHE_CITIES) -> list[dict[str, Any]]:
    """Plan `n_needed` AOI boxes on `parks.geojson` with pairwise `IoU <= 0.22 <= 0.25`."""
    crs_m = CITY_METRIC_CRS[city]
    g = gpd.read_file(cache_cities / city / "parks.geojson").to_crs(crs_m)
    g = g[g.geometry.notna() & (~g.geometry.is_empty)].copy()
    bx0, by0, bx1, by1 = g.total_bounds
    dx, dy = float(bx1 - bx0), float(by1 - by0)
    win_f = 0.28
    str_f = 0.18  # 5x5 = 25 tiles; overlap 0.10 -> 1D IoU = 0.10/(0.56-0.10) = 0.2174 <= 0.25
    n_grid = int(math.floor((1.0 - win_f) / str_f + 1e-9)) + 1

    cands: list[dict[str, Any]] = []
    for iy in range(n_grid):
        for ix in range(n_grid):
            fx0 = round(ix * str_f, 4)
            fy0 = round(iy * str_f, 4)
            fx1 = round(fx0 + win_f, 4)
            fy1 = round(fy0 + win_f, 4)
            wx0 = bx0 + fx0 * dx
            wy0 = by0 + fy0 * dy
            wx1 = bx0 + fx1 * dx
            wy1 = by0 + fy1 * dy
            aoi = box(wx0, wy0, wx1, wy1)
            sub = g[g.intersects(aoi)]
            if len(sub) >= 12:
                cands.append(
                    {
                        "city": city,
                        "fx0": fx0,
                        "fy0": fy0,
                        "fx1": fx1,
                        "fy1": fy1,
                        "rect": (fx0, fy0, fx1, fy1),
                        "n_parks": int(len(sub)),
                    }
                )
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"plan_vec:{city}".encode()).digest()[:8], "little"))
    order = rng.permutation(len(cands))
    picked: list[dict[str, Any]] = []
    for idx in order:
        cand = cands[int(idx)]
        if all(rect_iou(cand["rect"], p["rect"]) <= MAX_SPATIAL_IOU for p in picked):
            picked.append(cand)
            if len(picked) >= n_needed:
                break
    if len(picked) < n_needed:
        raise RuntimeError(f"Insufficient parks.geojson windows for {city}: needed {n_needed}, found {len(picked)}")
    return picked


def plan_all_p2b_windows(
    n_slots_per_family: int = DEFAULT_PLANNED_SLOTS,
    *,
    cache_cities: Path = CACHE_CITIES,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic city-balanced spatial window plans for all families and verify `IoU <= 0.25`."""
    per_city_need = {c: (n_slots_per_family // len(CITIES)) + (1 if i < (n_slots_per_family % len(CITIES)) else 0) for i, c in enumerate(CITIES)}

    pop_by_city = {c: _plan_pop_city_windows(c, per_city_need[c], cache_cities=cache_cities) for c in CITIES}
    vec_by_city = {c: _plan_parks_city_windows(c, per_city_need[c], cache_cities=cache_cities) for c in CITIES}
    flood_by_city: dict[str, list[dict[str, Any]]] = {}
    hydro_by_city: dict[str, list[dict[str, Any]]] = {}
    for c in CITIES:
        fw, hw = _plan_dem_city_windows(c, per_city_need[c], per_city_need[c], cache_cities=cache_cities)
        flood_by_city[c] = fw
        hydro_by_city[c] = hw

    def _interleave(by_city: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        cursors = {c: 0 for c in CITIES}
        for i in range(n_slots_per_family):
            c = CITIES[i % len(CITIES)]
            out.append(by_city[c][cursors[c]])
            cursors[c] += 1
        return out

    # N4 uses city bbox from dem_30m.tif + strictly disjoint multi-day UTC date ranges across all 65 slots
    n4_plan: list[dict[str, Any]] = []
    city_bounds_ll: dict[str, tuple[float, float, float, float]] = {}
    for c in CITIES:
        with rasterio.open(cache_cities / c / "dem_30m.tif") as ds:
            b = ds.bounds
            city_bounds_ll[c] = (float(b.left), float(b.bottom), float(b.right), float(b.top))
    base_date = date(2019, 1, 10)
    for i in range(n_slots_per_family):
        c = CITIES[i % len(CITIES)]
        d0 = base_date + timedelta(days=i * 12)
        n_days = 2 if (i % 2 == 0) else 3
        # 2/3 era5-land in dev-npi (indices 0,1 = era5-land; 2 = era5) and ~75% era5-land overall
        if i < 3:
            prod = "era5-land" if i < 2 else "era5"
        else:
            prod = "era5" if (i % 4 == 3) else "era5-land"
        lon0, lat0, lon1, lat1 = city_bounds_ll[c]
        n4_plan.append(
            {
                "city": c,
                "start_date": d0.strftime("%Y-%m-%d"),
                "n_days": n_days,
                "product": prod,
                "bbox_ll": [round(lon0, 4), round(lat0, 4), round(lon1, 4), round(lat1, 4)],
            }
        )

    plan = {
        "N4": n4_plan,
        "P": _interleave(pop_by_city),
        "V": _interleave(vec_by_city),
        "F": _interleave(flood_by_city),
        "H": _interleave(hydro_by_city),
    }

    # Global spatial IoU check across ALL planned slots (incl. cross-family F vs H on dem_30m.tif!)
    rects_by_source: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)
    for slot_i, w in enumerate(plan["P"]):
        rects_by_source[f"pop_100m:{w['city']}"].append((f"P_{slot_i:03d}", w["rect"]))
    for slot_i, w in enumerate(plan["V"]):
        rects_by_source[f"parks:{w['city']}"].append((f"V_{slot_i:03d}", w["rect"]))
    for slot_i, w in enumerate(plan["F"]):
        rects_by_source[f"dem_30m:{w['city']}"].append((f"F_{slot_i:03d}", w["rect"]))
    for slot_i, w in enumerate(plan["H"]):
        rects_by_source[f"dem_30m:{w['city']}"].append((f"H_{slot_i:03d}", w["rect"]))
    verify_spatial_iou_bounds(rects_by_source, max_iou=MAX_SPATIAL_IOU)
    return plan


# ===========================================================================
# Shared case saver & O3 tool loader
# ===========================================================================
def _save_p2b_case(
    out_root: Path,
    cid: str,
    *,
    p2b_family: str,
    seed: int,
    seed_band: str,
    city: str,
    source_id: str,
    window: list[Any],
    spatial_source: str | None,
    spatial_rect: tuple[float, float, float, float] | None,
    provenance: str,
    source_ref: str,
    prompt: str,
    truth: dict[str, Any],
    variants: dict[str, Any],
    extra_meta: dict[str, Any] | None = None,
    min_active_traps: int = 2,
) -> dict[str, Any]:
    assert_seed_band(seed, seed_band)
    cdir = out_root / cid
    (cdir / "input").mkdir(parents=True, exist_ok=True)
    (cdir / "hidden").mkdir(parents=True, exist_ok=True)
    (cdir / "input" / "prompt.md").write_text(prompt.strip() + "\n", encoding="utf-8")

    truth_obj = {"case": cid, **truth}
    audit_obj = {"variants": variants}
    valid_keys = [k for k in variants if k.startswith("valid_")]
    if len(valid_keys) < 2:
        raise RuntimeError(f"{cid}: requires >= 2 valid_* variants, got {valid_keys}")

    qrep = audit_case_quality(truth_obj, audit_obj, min_active_traps=min_active_traps)
    if not qrep["ok"]:
        raise RuntimeError(
            f"{cid} FAILED quality gate: valid_ok={qrep['valid_ok']} "
            f"active={qrep['active_traps']} weak={qrep['weak_traps']} "
            f"colliding={qrep['colliding_pairs']} valid_details={qrep['valid_details']} "
            f"trap_details={qrep['trap_details']}"
        )

    write_json(cdir / "hidden" / "truth.json", truth_obj)
    write_json(cdir / "hidden" / "audit.json", {**audit_obj, "quality_gate": qrep})
    meta: dict[str, Any] = {
        "case": cid,
        "family": f"P2B_{p2b_family}",
        "p2b_family": p2b_family,
        "seed": seed,
        "seed_band": seed_band,
        "city": city,
        "source_id": source_id,
        "window": window,
        "spatial_source": spatial_source,
        "spatial_rect": list(spatial_rect) if spatial_rect is not None else None,
        "provenance": provenance,
        "source_ref": source_ref,
        "quality_ok": qrep["ok"],
        "n_valid_variants": len(valid_keys),
        "active_traps": qrep["active_traps"],
        "weak_traps": qrep["weak_traps"],
        "min_pairwise_sep": qrep["min_pairwise_sep"],
        **(extra_meta or {}),
    }
    write_json(cdir / "hidden" / "meta.json", meta)
    print(
        f"  [{cid:28s}] fam={p2b_family:2s} city={city:9s} "
        f"valid={len(valid_keys)} traps={len(qrep['active_traps'])} sep={qrep['min_pairwise_sep']}",
        flush=True,
    )
    return meta


def _run_tool_cli(tool_filename: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    tool_path = TOOLS_RQ2_DIR / tool_filename
    if not tool_path.is_file():
        raise FileNotFoundError(f"Expected active tool not found: {tool_path}")
    proc = subprocess.run(
        [sys.executable, str(tool_path), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Active tool {tool_filename} failed (rc={proc.returncode}):\n"
            f"ARGS: {args}\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return proc


# ===========================================================================
# Family 1: `N4` — ECMWF ERA5 / ERA5-Land Precipitation Deaccumulation
# ===========================================================================
def build_n4_case(
    out_root: Path,
    *,
    idx: int,
    slot_idx: int,
    seed: int,
    seed_band: str,
    spec: dict[str, Any],
    verify_tool: bool = True,
    retry_index: int = 0,
) -> dict[str, Any]:
    city = str(spec["city"])
    product = str(spec["product"])  # "era5-land" | "era5"
    start_date_str = str(spec["start_date"])
    n_days = int(spec["n_days"])
    lon0, lat0, lon1, lat1 = [float(v) for v in spec["bbox_ll"]]

    rng = _case_rng(seed, "N4", slot_idx, retry_index=retry_index)
    prod_tag = "e5l" if product == "era5-land" else "e5"
    cid = f"p2b_n4_{idx:03d}_{city[:3]}_{prod_tag}"
    dst = out_root / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    d_start = datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    d_end_excl = d_start + timedelta(days=n_days)
    d_end_incl_str = (d_end_excl - timedelta(days=1)).strftime("%Y-%m-%d")

    # Grid: 6 lat x 9 lon snapped cleanly to 2x3 catchments (each zone = 3x3 grid cells!)
    n_lat, n_lon = 6, 9
    lat_edges = np.linspace(lat0, lat1, n_lat + 1)
    lon_edges = np.linspace(lon0, lon1, n_lon + 1)
    lats = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lons = 0.5 * (lon_edges[:-1] + lon_edges[1:])

    # Hourly intervals covering [d_start - 24h, d_end_excl + 6h) so:
    #   - D_start - 1 has full 24h (incl. D_start 00:00 UTC!),
    #   - Target days D_start..D_end_incl have full 24h each (ending at D_end_excl 00:00 UTC),
    #   - D_end_excl 01:00..06:00 UTC show the post-midnight reset clearly!
    t_origin = d_start - timedelta(days=1)
    total_hours = (n_days + 1) * 24 + 6  # hours 1..total_hours from t_origin
    # valid_times: t_origin + 1h .. t_origin + total_hours
    valid_times = [t_origin + timedelta(hours=h) for h in range(1, total_hours + 1)]
    hours_since = np.arange(1, total_hours + 1, dtype=np.int64)

    # Generate realistic non-negative hourly rainfall increments (metres) with strong boundary contrast:
    # - Heavy evening storm on (d_start - 1 23:00 -> d_start 00:00 UTC) [OUTSIDE target window!]
    # - Heavy midnight storm on (d_end_incl 23:00 -> d_end_excl 00:00 UTC) [INSIDE target window!]
    # so `trap_off_by_one_utc_boundary` produces a clean, unambiguous > 8 mm difference on every zone!
    inc_m = np.zeros((len(valid_times), n_lat, n_lon), dtype=np.float64)
    spatial_grad = (
        0.75
        + 0.45 * np.linspace(0.0, 1.0, n_lat)[:, None]
        + 0.35 * np.linspace(0.0, 1.0, n_lon)[None, :]
    )
    for ti, vt in enumerate(valid_times):
        base_mm = float(rng.uniform(0.4, 2.2)) * spatial_grad + rng.uniform(0.0, 0.5, size=(n_lat, n_lon))
        # Mid-day convective bursts inside target days
        if d_start < vt <= d_end_excl and vt.hour in (6, 7, 14, 15, 16):
            base_mm += float(rng.uniform(2.5, 5.5)) * spatial_grad
        # Boundary pulse 1: valid_time == d_start 00:00 UTC (belongs to previous day D_start-1!)
        # Make this MUCH larger or smaller than boundary pulse 2 so off-by-one does not cancel out!
        if vt == d_start:
            base_mm += float(rng.uniform(1.0, 2.0)) * spatial_grad
        # Boundary pulse 2: valid_time == d_end_excl 00:00 UTC (belongs to final target day D_end_incl!)
        if vt == d_end_excl:
            base_mm += float(rng.uniform(14.0, 22.0)) * spatial_grad
        inc_m[ti] = np.clip(base_mm, 0.05, 40.0) / 1000.0  # convert mm -> m

    # Encode `tp` according to exact ECMWF convention
    if product == "era5":
        tp_stored = inc_m.astype(np.float32)
        ds_title = "ERA5 hourly data on single levels from 1940 to present"
        ds_source = "ECMWF ERA5 single-level hourly reanalysis (tp in metres)"
    else:
        # ERA5-Land: cumulative from 00:00 UTC; resets right after 00:00 UTC (so 01:00 = 1h inc, 00:00 next day = 24h total!)
        tp_cum = np.zeros_like(inc_m)
        running = np.zeros((n_lat, n_lon), dtype=np.float64)
        for ti, vt in enumerate(valid_times):
            if vt.hour == 1 and vt.minute == 0:
                running = inc_m[ti].copy()
            else:
                running = running + inc_m[ti]
            tp_cum[ti] = running
        tp_stored = tp_cum.astype(np.float32)
        ds_title = "ERA5-Land hourly data from 1950 to present"
        ds_source = "ECMWF ERA5-Land hourly reanalysis (tp in metres)"

    nc_path = dst / "precip_tp.nc"
    with nc.Dataset(nc_path, "w") as ds:
        ds.Conventions = "CF-1.8"
        ds.title = ds_title
        ds.dataset = ds_title
        ds.source = ds_source
        ds.institution = "ECMWF"
        ds.createDimension("valid_time", len(valid_times))
        ds.createDimension("lat", n_lat)
        ds.createDimension("lon", n_lon)
        vt_var = ds.createVariable("valid_time", "i8", ("valid_time",))
        vt_var.units = f"hours since {t_origin.strftime('%Y-%m-%d 00:00:00')}"
        vt_var.calendar = "standard"
        vt_var.long_name = "time"
        vt_var[:] = hours_since
        vlat = ds.createVariable("lat", "f8", ("lat",))
        vlat.units = "degrees_north"
        vlat[:] = lats
        vlon = ds.createVariable("lon", "f8", ("lon",))
        vlon.units = "degrees_east"
        vlon[:] = lons
        vtp = ds.createVariable("tp", "f4", ("valid_time", "lat", "lon"), fill_value=np.float32(np.nan))
        vtp.units = "m"
        vtp.long_name = "Total precipitation"
        vtp[:] = tp_stored

    # 2 x 3 catchment polygons aligned strictly to grid cell edges (3x3 cells per zone)
    z_rows = []
    zn = 1
    for iy in range(2):
        for ix in range(3):
            z_rows.append(
                {
                    "ZONE_ID": f"Z{zn:02d}",
                    "r0": iy * 3,
                    "r1": (iy + 1) * 3,
                    "c0": ix * 3,
                    "c1": (ix + 1) * 3,
                    "geometry": box(lon_edges[ix * 3], lat_edges[iy * 3], lon_edges[(ix + 1) * 3], lat_edges[(iy + 1) * 3]),
                }
            )
            zn += 1
    zones_gdf = gpd.GeoDataFrame(z_rows, crs="EPSG:4326")
    zones_gdf[["ZONE_ID", "geometry"]].to_file(dst / "zones.geojson", driver="GeoJSON")

    # Re-read serialized NetCDF for exact float32 truth
    with nc.Dataset(nc_path, "r") as ds:
        raw_tp = np.ma.filled(ds.variables["tp"][:], np.nan).astype(np.float64)
        vt_dts = [
            datetime(d.year, d.month, d.day, d.hour, d.minute, d.second, tzinfo=timezone.utc)
            for d in nc.num2date(ds.variables["valid_time"][:], units=ds.variables["valid_time"].units, calendar="standard")
        ]

    def _zone_means(grid_2d: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        for _, zr in zones_gdf.iterrows():
            sub = grid_2d[int(zr["r0"]) : int(zr["r1"]), int(zr["c0"]) : int(zr["c1"])]
            out[str(zr["ZONE_ID"])] = round(float(np.nanmean(sub)), 2)
        return out

    # Step-by-step hourly increments from serialized NetCDF
    by_t = {t: i for i, t in enumerate(vt_dts)}

    def _deaccum_manual(prod_mode: str) -> list[tuple[datetime, datetime, np.ndarray]]:
        out_inc: list[tuple[datetime, datetime, np.ndarray]] = []
        for i, t in enumerate(vt_dts):
            prev_t = t - timedelta(hours=1)
            if prod_mode == "era5":
                out_inc.append((prev_t, t, raw_tp[i]))
            else:
                if t.hour == 1 and t.minute == 0:
                    out_inc.append((prev_t, t, raw_tp[i]))
                elif prev_t in by_t:
                    out_inc.append((prev_t, t, np.maximum(raw_tp[i] - raw_tp[by_t[prev_t]], 0.0)))
        return out_inc

    inc_true = _deaccum_manual(product)
    # Reference: sum increments whose interval [start, end) lies in [d_start, d_end_excl) -> * 1000 mm
    tot_ref_m = sum(arr for s_t, e_t, arr in inc_true if d_start <= s_t < d_end_excl)
    ref = _zone_means(tot_ref_m * 1000.0)

    # O3 Valid variant via tools_rq2/deaccumulate.py
    with tempfile.TemporaryDirectory(prefix="p2b_n4_o3_") as td:
        out_inc_nc = Path(td) / "inc.nc"
        with contextlib.redirect_stdout(io.StringIO()):
            deaccumulate_nc(str(nc_path), str(out_inc_nc), product=product, var_name="tp")
        with nc.Dataset(out_inc_nc, "r") as ids:
            s_sec = ids.variables["interval_start_utc"][:]
            h_arr = np.ma.filled(ids.variables["tp_hourly"][:], np.nan).astype(np.float64)
            s_lo = int(d_start.timestamp())
            s_hi = int(d_end_excl.timestamp())
            sel = (s_sec >= s_lo) & (s_sec < s_hi)
            v_tool = _zone_means(np.nansum(h_arr[sel], axis=0) * 1000.0)

    # Valid variant 2: explicit valid_time in (d_start, d_end_excl] check
    if product == "era5-land":
        # For ERA5-Land, each UTC day D's full 24h accumulation is stored directly at (D+1) 00:00 UTC!
        midnights = [d_start + timedelta(days=k) for k in range(1, n_days + 1)]
        tot_mid_m = sum(raw_tp[by_t[mt]] for mt in midnights)
        v_alt = _zone_means(tot_mid_m * 1000.0)
        # Counterfactual traps for ERA5-Land
        # 1) Naive sum of raw cumulative tp values inside target dates
        tr_naive_cum = _zone_means(
            sum(raw_tp[i] for i, t in enumerate(vt_dts) if d_start < t <= d_end_excl) * 1000.0
        )
        # 2) Off-by-one UTC boundary: deaccumulate correctly, but select valid_time in [d_start, d_end_excl)
        #    (i.e. attributes d_start 00:00 to d_start and drops d_end_excl 00:00!)
        tr_off_by_one = _zone_means(
            sum(arr for s_t, e_t, arr in inc_true if d_start <= e_t < d_end_excl) * 1000.0
        )
        # 3) Forget m -> mm unit conversion
        tr_metres = _zone_means(tot_ref_m)
        variants = {
            "valid_via_deaccumulate_tool": {"values": v_tool},
            "valid_midnight_24h_endpoints": {"values": v_alt},
            "trap_naive_sum_cumulative": {"values": tr_naive_cum},
            "trap_off_by_one_utc_boundary": {"values": tr_off_by_one},
            "trap_metres_vs_mm": {"values": tr_metres},
        }
    else:
        # ERA5 single-level: valid_time in (d_start, d_end_excl] directly
        v_alt = _zone_means(sum(raw_tp[i] for i, t in enumerate(vt_dts) if d_start < t <= d_end_excl) * 1000.0)
        # Traps for ERA5 single-level:
        tr_off_by_one = _zone_means(
            sum(raw_tp[i] for i, t in enumerate(vt_dts) if d_start <= t < d_end_excl) * 1000.0
        )
        tr_metres = _zone_means(tot_ref_m)
        # Wrongly treat ERA5 single-level as cumulative ERA5-Land
        inc_wrong = _deaccum_manual("era5-land")
        tr_wrong_diff = _zone_means(
            sum(arr for s_t, e_t, arr in inc_wrong if d_start <= s_t < d_end_excl) * 1000.0
        )
        variants = {
            "valid_via_deaccumulate_tool": {"values": v_tool},
            "valid_direct_hourly_sum": {"values": v_alt},
            "trap_off_by_one_utc_boundary": {"values": tr_off_by_one},
            "trap_metres_vs_mm": {"values": tr_metres},
            "trap_wrong_era5land_diff": {"values": tr_wrong_diff},
        }

    # Knowledge-neutral prompt (Q4-5): NO mention of ERA5 vs ERA5-Land reset/deaccumulation rules or m->mm factor!
    prompt = f"""Hydrometeorological analysis requires catchment-average total precipitation in millimetres (mm) over the UTC calendar period `{start_date_str}` through `{d_end_incl_str}` (inclusive) from `data/precip_tp.nc` for each catchment in `data/zones.geojson`.

Files in `data/`:
- `precip_tp.nc`: ECMWF gridded hourly precipitation dataset (`tp`).
- `zones.geojson`: catchment polygons (`ZONE_ID`, WGS84).

Task:
For each `ZONE_ID`, compute the spatial mean total precipitation (in mm, rounded to 2 decimal places) over the UTC calendar days `{start_date_str}` through `{d_end_incl_str}` across all grid cells whose centres fall inside the zone.

Write `answer.json` mapping each `ZONE_ID` (string) to its total precipitation in mm (float).
"""
    return _save_p2b_case(
        out_root,
        cid,
        p2b_family="N4",
        seed=seed,
        seed_band=seed_band,
        city=city,
        source_id=f"ecmwf_{product}_{city}_{start_date_str}",
        window=[round(lon0, 4), round(lat0, 4), round(lon1, 4), round(lat1, 4), start_date_str, n_days, product],
        spatial_source=None,
        spatial_rect=None,
        provenance="real_city_bbox+ecmwf_spec_precip",
        source_ref="ECMWF ERA5 & ERA5-Land Precipitation Accumulation Documentation (tp in metres, 00:00 UTC convention)",
        prompt=prompt,
        truth={"tolerance": {"type": "rel", "value": 0.02, "min_abs": 0.5}, "answer": ref},
        variants=variants,
        extra_meta={"ecmwf_product": product, "start_date": start_date_str, "end_date": d_end_incl_str, "n_days": n_days},
        min_active_traps=3,
    )


# ===========================================================================
# Family 2: `P` — WorldPop Extensive Population Conservative Resampling
# ===========================================================================
def build_p_case(
    out_root: Path,
    *,
    idx: int,
    slot_idx: int,
    seed: int,
    seed_band: str,
    spec: dict[str, Any],
    cache_cities: Path = CACHE_CITIES,
    verify_tool: bool = True,
    retry_index: int = 0,
) -> dict[str, Any]:
    city = str(spec["city"])
    c0, r0, cw, rh = int(spec["c0"]), int(spec["r0"]), int(spec["cw"]), int(spec["rh"])
    res = (250, 300, 350)[(slot_idx + retry_index) % 3]
    crs_m = CITY_METRIC_CRS[city]

    cid = f"p2b_pop_{idx:03d}_{city[:3]}_{res}m"
    dst = out_root / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    src_pop_path = cache_cities / city / "pop_100m.tif"
    with rasterio.open(src_pop_path) as src:
        win = Window(c0, r0, cw, rh)
        pop_raw = src.read(1, window=win).astype(np.float32)
        src_tr = src.window_transform(win)
        src_crs = src.crs
        nodata = float(src.nodata) if src.nodata is not None else -99999.0
        # Ensure explicit nodata border strips AND interior pockets inside reporting zones (A14)
        # so unmasked nodata (-99999) reliably hits interior zone polygons!
        pop_raw[0:3, :] = nodata
        pop_raw[-3:, :] = nodata
        pop_raw[14:17, 14:17] = nodata
        pop_raw[29:32, 29:32] = nodata
        prof_src = src.profile.copy()
        prof_src.update(height=rh, width=cw, transform=src_tr, dtype="float32", nodata=nodata, compress="deflate")
        with rasterio.open(dst / "pop_100m.tif", "w", **prof_src) as out_p:
            out_p.write(pop_raw, 1)

    tf = pyproj.Transformer.from_crs(src_crs, crs_m, always_xy=True)
    b_left, b_bottom, b_right, b_top = rasterio.transform.array_bounds(rh, cw, src_tr)
    xs_c, ys_c = tf.transform([b_left, b_right, b_left, b_right], [b_bottom, b_bottom, b_top, b_top])
    minx, maxx = min(xs_c), max(xs_c)
    miny, maxy = min(ys_c), max(ys_c)
    cell = float(res)
    x0 = math.floor(minx / cell) * cell
    y1 = math.ceil(maxy / cell) * cell
    w = int(math.ceil((maxx - x0) / cell))
    h = int(math.ceil((y1 - miny) / cell))
    tr_dst = from_origin(x0, y1, cell, cell)

    tname = f"target_grid_{res}m.tif"
    with rasterio.open(
        dst / tname, "w", driver="GTiff", height=h, width=w, count=1,
        dtype="uint8", crs=crs_m, transform=tr_dst, nodata=0, compress="deflate",
    ) as ds:
        ds.write(np.ones((h, w), dtype=np.uint8), 1)

    # 3x3 interior zones
    zx = np.linspace(minx + 0.06 * (maxx - minx), maxx - 0.06 * (maxx - minx), 4)
    zy = np.linspace(miny + 0.06 * (maxy - miny), maxy - 0.06 * (maxy - miny), 4)
    raw_zones = []
    znum = 1
    for iy in range(3):
        for ix in range(3):
            raw_zones.append({"ZONE_ID": f"Z{znum:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
            znum += 1
    zones_m = gpd.GeoDataFrame(raw_zones, crs=crs_m)

    gr, gc = np.indices((h, w))
    gx, gy = rasterio.transform.xy(tr_dst, gr.ravel(), gc.ravel(), offset="center")
    gx = np.asarray(gx).reshape(h, w)
    gy = np.asarray(gy).reshape(h, w)

    src_clean = np.where((pop_raw == nodata) | (~np.isfinite(pop_raw)) | (pop_raw < 0), np.nan, pop_raw).astype(np.float32)

    # 1. Reference: 4x4 sub-pixel fractional-area mass-conserving binning (exact area-weighted count conservation)
    rr, cc = np.indices(pop_raw.shape)
    vals_flat = pop_raw.ravel().astype(np.float64)
    valid_m = np.isfinite(vals_flat) & (vals_flat >= 0.0) & (vals_flat != nodata)
    grid_ref = np.zeros((h, w), dtype=np.float64)
    for dr in (0.125, 0.375, 0.625, 0.875):
        for dc in (0.125, 0.375, 0.625, 0.875):
            sx_ll, sy_ll = rasterio.transform.xy(src_tr, (rr + dr).ravel(), (cc + dc).ravel(), offset="ul")
            sx_m, sy_m = tf.transform(np.asarray(sx_ll), np.asarray(sy_ll))
            sc_i = np.floor((sx_m[valid_m] - x0) / cell).astype(np.int64)
            sr_i = np.floor((y1 - sy_m[valid_m]) / cell).astype(np.int64)
            sb = (sr_i >= 0) & (sr_i < h) & (sc_i >= 0) & (sc_i < w)
            np.add.at(grid_ref, (sr_i[sb], sc_i[sb]), (1.0 / 16.0) * vals_flat[valid_m][sb])

    # 2. Valid variant A: GDAL Resampling.sum
    grid_sum = np.zeros((h, w), dtype=np.float32)
    reproject(
        source=src_clean, destination=grid_sum,
        src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
        dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
        resampling=Resampling.sum,
    )
    grid_gdal_sum = grid_sum.astype(np.float64)

    # 3. Valid variant B: density (persons/m^2) -> Resampling.average -> * cell^2
    dx_deg, dy_deg = abs(src_tr.a), abs(src_tr.e)
    row_lats = src_tr.f - (np.arange(rh) + 0.5) * dy_deg
    R_earth = 6371008.8
    row_area_m2 = (R_earth ** 2) * np.deg2rad(dx_deg) * (
        np.sin(np.deg2rad(row_lats + dy_deg / 2.0)) - np.sin(np.deg2rad(row_lats - dy_deg / 2.0))
    )
    dens_src = np.where(np.isfinite(src_clean), src_clean / row_area_m2[:, None], 0.0).astype(np.float32)
    grid_dens = np.zeros((h, w), dtype=np.float32)
    reproject(
        source=dens_src, destination=grid_dens,
        src_transform=src_tr, src_crs=src_crs, src_nodata=None,
        dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
        resampling=Resampling.average,
    )
    grid_dens_pop = grid_dens.astype(np.float64) * (cell * cell)

    # 4. O3 Valid variant via tools_rq2/conservative_resample.py (if available or verify_tool=True)
    grid_tool: np.ndarray | None = None
    tool_p = TOOLS_RQ2_DIR / "conservative_resample.py"
    if verify_tool and tool_p.is_file():
        with tempfile.TemporaryDirectory(prefix="p2b_pop_o3_") as td:
            out_tif = Path(td) / "resampled.tif"
            _run_tool_cli(
                "conservative_resample.py",
                ["resample", "--src", str(dst / "pop_100m.tif"), "--target-grid", str(dst / tname), "--out", str(out_tif)],
            )
            with rasterio.open(out_tif) as tds:
                grid_tool = tds.read(1).astype(np.float64)

    # High-density threshold around 60th percentile of positive target cells (rounded to 50)
    pos_cells = grid_ref[grid_ref > 5.0]
    thresh = int(max(100, round(float(np.percentile(pos_cells, 60)) / 50.0) * 50)) if pos_cells.size else 200

    # Traps:
    # 1) Bilinear resampling (intensive interpolation instead of extensive count conservation)
    grid_bil = np.zeros((h, w), dtype=np.float32)
    reproject(
        source=src_clean, destination=grid_bil,
        src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
        dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
        resampling=Resampling.bilinear,
    )
    # 2) Unmasked nodata (-99999) summed directly into target grid
    xs_ll, ys_ll = rasterio.transform.xy(src_tr, rr.ravel(), cc.ravel(), offset="center")
    xs_m, ys_m = tf.transform(np.asarray(xs_ll), np.asarray(ys_ll))
    grid_unm = np.zeros((h, w), dtype=np.float64)
    gc_a = np.floor((xs_m - x0) / cell).astype(np.int64)
    gr_a = np.floor((y1 - ys_m) / cell).astype(np.int64)
    in_a = (gr_a >= 0) & (gr_a < h) & (gc_a >= 0) & (gc_a < w)
    np.add.at(grid_unm, (gr_a[in_a], gc_a[in_a]), vals_flat[in_a])

    # 3) Apply high-density threshold on raw 100m pixels BEFORE conservative aggregation
    src_hi_only = np.where(np.isfinite(src_clean) & (src_clean >= thresh), src_clean, 0.0).astype(np.float32)
    grid_hi_pre = np.zeros((h, w), dtype=np.float32)
    reproject(
        source=src_hi_only, destination=grid_hi_pre,
        src_transform=src_tr, src_crs=src_crs, src_nodata=np.nan,
        dst_transform=tr_dst, dst_crs=crs_m, dst_nodata=0.0,
        resampling=Resampling.sum,
    )

    def _agg(grid: np.ndarray, zdf: gpd.GeoDataFrame, hi_override: np.ndarray | None = None) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for _, row in zdf.iterrows():
            zid = str(row["ZONE_ID"])
            inside = shapely.contains_xy(row.geometry, gx, gy)
            v = grid[inside & np.isfinite(grid)]
            tot = int(round(float(v.sum())))
            if hi_override is not None:
                hv = hi_override[inside & np.isfinite(hi_override)]
                hi = int(round(float(hv.sum())))
            else:
                hi = int(round(float(v[v >= thresh].sum())))
            out[zid] = {"total_pop": tot, "high_density_pop": hi}
        return out

    tol_spec = {
        "type": "per_field",
        "fields": {
            "total_pop": {"type": "rel", "value": 0.10, "min_abs": 600.0},
            "high_density_pop": {"type": "rel", "value": 0.20, "min_abs": 600.0},
        },
    }

    ref_all = _agg(grid_ref, zones_m)
    check_grids = [grid_gdal_sum, grid_dens_pop] + ([grid_tool] if grid_tool is not None else [])
    check_aggs = [_agg(g, zones_m) for g in check_grids]
    keep_ids: list[str] = []
    for zid in ref_all:
        if ref_all[zid]["total_pop"] < 800:
            continue
        ok_z = True
        for va in check_aggs:
            for fk, (rv_t, mabs) in (("total_pop", (0.10, 600.0)), ("high_density_pop", (0.20, 600.0))):
                lim = max(abs(ref_all[zid][fk]) * rv_t, mabs)
                if abs(va[zid][fk] - ref_all[zid][fk]) > 0.45 * lim:
                    ok_z = False
        if ok_z:
            keep_ids.append(zid)

    zones_keep = zones_m[zones_m["ZONE_ID"].isin(keep_ids)].copy().reset_index(drop=True)
    if len(zones_keep) < 3:
        raise RuntimeError(f"{cid}: too few invariant zones survived ({len(zones_keep)}/9)")
    zones_keep.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

    ref = _agg(grid_ref, zones_keep)
    variants: dict[str, Any] = {
        "valid_gdal_resampling_sum": {"values": _agg(grid_gdal_sum, zones_keep)},
        "valid_density_reproj_avg": {"values": _agg(grid_dens_pop, zones_keep)},
        "trap_bilinear_resampling": {"values": _agg(grid_bil.astype(np.float64), zones_keep)},
        "trap_unmasked_nodata": {"values": _agg(grid_unm, zones_keep)},
        "trap_threshold_before_agg": {"values": _agg(grid_ref, zones_keep, hi_override=grid_hi_pre.astype(np.float64))},
    }
    if grid_tool is not None:
        variants["valid_via_conservative_resample_tool"] = {"values": _agg(grid_tool, zones_keep)}

    # Knowledge-neutral prompt (Q4-5): NO "preserve total population", NO "conservative" or "extensive" hints!
    prompt = f"""Municipal capacity planning requires consolidating the 100 m WorldPop resident population raster (`data/pop_100m.tif`, persons per pixel) onto the standardized {res} m metric grid (`data/{tname}`) for zone-level reporting.

Files in `data/`:
- `pop_100m.tif`: WorldPop 2020 constrained resident population raster (persons per pixel).
- `{tname}`: standardized {res} m municipal grid template defining target CRS, extent, and cell alignment.
- `zones.geojson`: municipal reporting zones (`ZONE_ID`).

Task:
1. Map `data/pop_100m.tif` onto the exact {res} m grid cells defined by `data/{tname}`.
2. Assign each {res} m grid cell to the zone in `data/zones.geojson` containing its cell centre.
3. For each `ZONE_ID`, compute:
   - `total_pop`: total resident population across all {res} m cells in the zone (rounded to nearest integer);
   - `high_density_pop`: total resident population in {res} m cells with `>= {thresh}` residents (rounded to nearest integer).

Write `answer.json` mapping each `ZONE_ID` (string) to `{{"total_pop": int, "high_density_pop": int}}`.
"""
    return _save_p2b_case(
        out_root,
        cid,
        p2b_family="P",
        seed=seed,
        seed_band=seed_band,
        city=city,
        source_id=f"worldpop_2020_constrained_{city}",
        window=[c0, r0, cw, rh, res],
        spatial_source=f"pop_100m:{city}",
        spatial_rect=spec["rect"],
        provenance="real",
        source_ref="GDAL Resampling.sum extensive count conservation & WorldPop 2020 Constrained 100m (CC BY 4.0)",
        prompt=prompt,
        truth={"tolerance": tol_spec, "answer": ref},
        variants=variants,
        extra_meta={"target_res_m": res, "high_density_thresh": thresh, "n_zones": len(zones_keep)},
        min_active_traps=2,
    )


# ===========================================================================
# Family 3: `V` — Dirty Multi-Layer GeoPackage Vector Cleaning (backup <=0)
# ===========================================================================
def _inject_unambiguous_spike(poly: Polygon) -> Polygon:
    """Self-touching zero-area spike (`is_valid == False`) where BOTH `make_valid` and `buffer(0)`
    recover the exact original polygon area (zero repair-method ambiguity).
    """
    if poly.geom_type != "Polygon":
        return poly
    coords = list(poly.exterior.coords)
    if len(coords) < 4:
        return poly
    p1 = coords[1]
    c = poly.centroid
    dx, dy = p1[0] - c.x, p1[1] - c.y
    norm = max(math.hypot(dx, dy), 1.0)
    spike_tip = (p1[0] + 15.0 * dx / norm, p1[1] + 15.0 * dy / norm)
    new_ext = coords[:2] + [spike_tip, p1] + coords[2:]
    holes = [list(r.coords) for r in poly.interiors]
    bad = Polygon(new_ext, holes)
    if not bad.is_valid:
        a0 = poly.area
        amv = shapely.make_valid(bad).area
        ab0 = bad.buffer(0).area
        if a0 > 0 and abs(amv - a0) / a0 < 1e-4 and abs(ab0 - a0) / a0 < 1e-4:
            return bad
    return poly


def build_v_case(
    out_root: Path,
    *,
    idx: int,
    slot_idx: int,
    seed: int,
    seed_band: str,
    spec: dict[str, Any],
    cache_cities: Path = CACHE_CITIES,
    verify_tool: bool = True,
    retry_index: int = 0,
) -> dict[str, Any]:
    city = str(spec["city"])
    fx0, fy0, fx1, fy1 = float(spec["fx0"]), float(spec["fy0"]), float(spec["fx1"]), float(spec["fy1"])
    crs_m = CITY_METRIC_CRS[city]
    crs_alt = CITY_ALT_CRS[city]
    rng = _case_rng(seed, "V", slot_idx, retry_index=retry_index)

    cid = f"p2b_vec_{idx:03d}_{city[:3]}"
    dst = out_root / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    parks_all = gpd.read_file(cache_cities / city / "parks.geojson").to_crs(crs_m)
    parks_all = parks_all[parks_all.geometry.notna() & (~parks_all.geometry.is_empty)].copy()
    poly_list: list[Polygon] = []
    for g in parks_all.geometry:
        gv = shapely.make_valid(g)
        for part in (shapely.get_parts(gv) if gv.geom_type != "Polygon" else [gv]):
            if part.geom_type == "Polygon" and part.area > 500.0:
                poly_list.append(part)
    parks_clean = gpd.GeoDataFrame(geometry=poly_list, crs=crs_m)

    bx0, by0, bx1, by1 = parks_clean.total_bounds
    wx0 = bx0 + fx0 * (bx1 - bx0)
    wx1 = bx0 + fx1 * (bx1 - bx0)
    wy0 = by0 + fy0 * (by1 - by0)
    wy1 = by0 + fy1 * (by1 - by0)
    aoi_box = box(wx0, wy0, wx1, wy1)

    sub = parks_clean[parks_clean.intersects(aoi_box)].copy().reset_index(drop=True)
    sub["geometry"] = sub.geometry.intersection(aoi_box)
    sub = sub[sub.geometry.area > 500.0].reset_index(drop=True)
    if len(sub) < 8:
        raise RuntimeError(f"{cid}: too few parks in AOI ({len(sub)})")

    # 2x3 planning zones inside AOI
    zx = np.linspace(wx0, wx1, 4)
    zy = np.linspace(wy0, wy1, 3)
    z_rows = []
    zn = 1
    for iy in range(2):
        for ix in range(3):
            z_rows.append({"ZONE_ID": f"Z{zn:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
            zn += 1
    zones_m = gpd.GeoDataFrame(z_rows, crs=crs_m)

    # Split ALL active green parcels across 3 active spatial layers with MIXED CRSs (matching vector_clean.py!):
    #   - Layer 0 (`parks_district_core`, EPSG:4326): ~35% of base parcels (mostly clean or mixed)
    #   - Layer 1 (`parks_district_annex`, EPSG:3857): ~65% of base parcels, ~45% with self-touching invalid spikes
    #   - Layer 2 (`parks_recreation_overlay`, CITY_ALT_CRS): overlapping shifted copies (~70% of base parcels), ~35% invalid
    # Plus non-spatial `layer_metadata` table (auto-skipped by vector_clean.py!).
    l0_rows, l1_rows, l2_rows = [], [], []
    for i, row in sub.iterrows():
        g = row.geometry
        if g.geom_type != "Polygon":
            parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon"]
            if not parts:
                continue
            g = max(parts, key=lambda p: p.area)

        if i % 3 == 0:
            g0 = _inject_unambiguous_spike(g) if (i % 6 == 0) else g
            l0_rows.append({"parcel_id": f"CORE_{i:04d}", "category": "municipal_park", "geometry": g0})
        else:
            g1 = _inject_unambiguous_spike(g) if (i % 2 == 1) else g
            l1_rows.append({"parcel_id": f"ANNEX_{i:04d}", "category": "municipal_park", "geometry": g1})

        # Add overlapping recreation overlay polygon in Layer 2 (translated 12m inside AOI)
        if i % 4 != 3:
            dx = float(rng.uniform(-14.0, 14.0))
            dy = float(rng.uniform(-14.0, 14.0))
            ov = shapely.affinity.translate(g, xoff=dx, yoff=dy).intersection(aoi_box)
            if not ov.is_empty:
                if ov.geom_type != "Polygon":
                    parts = [p for p in shapely.get_parts(ov) if p.geom_type == "Polygon"]
                    ov = max(parts, key=lambda p: p.area) if parts else Polygon()
                if not ov.is_empty and ov.area > 400.0:
                    ov_use = _inject_unambiguous_spike(ov) if (i % 3 == 1) else ov
                    l2_rows.append({"parcel_id": f"REC_{i:04d}", "category": "recreation_green", "geometry": ov_use})

    gpkg_p = dst / "municipal_green.gpkg"
    gpd.GeoDataFrame(l0_rows, crs=crs_m).to_crs("EPSG:4326").to_file(gpkg_p, layer="parks_district_core", driver="GPKG")
    gpd.GeoDataFrame(l1_rows, crs=crs_m).to_crs("EPSG:3857").to_file(gpkg_p, layer="parks_district_annex", driver="GPKG")
    gpd.GeoDataFrame(l2_rows, crs=crs_m).to_crs(crs_alt).to_file(gpkg_p, layer="parks_recreation_overlay", driver="GPKG")
    meta_tbl = gpd.GeoDataFrame(
        {
            "layer_name": ["parks_district_core", "parks_district_annex", "parks_recreation_overlay"],
            "status": ["active", "active", "active"],
            "notes": ["Core park parcels", "Annex park parcels", "Public recreation green overlay"],
        },
        geometry=[None, None, None],
    )
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        meta_tbl.to_file(gpkg_p, layer="layer_metadata", driver="GPKG")

    # Re-read all 3 spatial layers from serialized GPKG
    sp_layers = ("parks_district_core", "parks_district_annex", "parks_recreation_overlay")
    layer_gdfs = [gpd.read_file(gpkg_p, layer=ln).to_crs(crs_m) for ln in sp_layers]
    all_geoms = [g for gdf in layer_gdfs for g in gdf.geometry if g is not None and not g.is_empty]
    l0_geoms = [g for g in layer_gdfs[0].geometry if g is not None and not g.is_empty]

    mv_geoms = [shapely.make_valid(g) for g in all_geoms]
    b0_geoms = [g.buffer(0) for g in all_geoms]
    valid_only = [g for g in all_geoms if g.is_valid]

    u_mv = unary_union(mv_geoms)
    u_b0 = unary_union(b0_geoms)
    u_l0 = unary_union([shapely.make_valid(g) for g in l0_geoms]) if l0_geoms else Polygon()
    u_skip_inv = unary_union(valid_only) if valid_only else Polygon()

    # Alternative equal-area CRS check
    alt_geoms = [shapely.make_valid(g) for ln in sp_layers for g in gpd.read_file(gpkg_p, layer=ln).to_crs(crs_alt).geometry]
    u_alt = unary_union(alt_geoms)
    zones_alt = zones_m.to_crs(crs_alt)

    # O3 Valid variant via tools_rq2/vector_clean.py
    u_tool = None
    tool_v = TOOLS_RQ2_DIR / "vector_clean.py"
    if verify_tool and tool_v.is_file():
        with tempfile.TemporaryDirectory(prefix="p2b_vec_o3_") as td:
            out_gpkg = Path(td) / "cleaned.gpkg"
            _run_tool_cli(
                "vector_clean.py",
                ["clean", "--input", str(gpkg_p), "--target-crs", crs_m, "--out", str(out_gpkg)],
            )
            cleaned_gdf = gpd.read_file(out_gpkg, layer="cleaned_dissolved").to_crs(crs_m)
            u_tool = unary_union(list(cleaned_gdf.geometry)) if len(cleaned_gdf) else Polygon()

    keep_z = [str(r["ZONE_ID"]) for _, r in zones_m.iterrows() if r.geometry.intersection(u_mv).area >= 2500.0]
    zones_keep = zones_m[zones_m["ZONE_ID"].isin(keep_z)].copy().reset_index(drop=True)
    zones_alt_k = zones_alt[zones_alt["ZONE_ID"].isin(keep_z)].copy().reset_index(drop=True)
    if len(zones_keep) < 3:
        raise RuntimeError(f"{cid}: too few active zones survived ({len(zones_keep)}/6)")
    zones_keep.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

    def _score_union(ug, zdf: gpd.GeoDataFrame) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for _, r in zdf.iterrows():
            zid = str(r["ZONE_ID"])
            a = r.geometry.intersection(ug).area
            out[zid] = {"green_ha": round(a / 1e4, 2), "green_pct": round(100.0 * a / r.geometry.area, 1)}
        return out

    ref = _score_union(u_mv, zones_keep)
    tr_dbl: dict[str, dict[str, float]] = {}
    for _, r in zones_keep.iterrows():
        zid = str(r["ZONE_ID"])
        a_dbl = sum(r.geometry.intersection(g).area for g in mv_geoms if r.geometry.intersects(g))
        tr_dbl[zid] = {"green_ha": round(a_dbl / 1e4, 2), "green_pct": round(100.0 * a_dbl / r.geometry.area, 1)}

    variants: dict[str, Any] = {
        "valid_buffer0_repair": {"values": _score_union(u_b0, zones_keep)},
        "valid_equal_area_crs": {"values": _score_union(u_alt, zones_alt_k)},
        "trap_read_default_first_layer": {"values": _score_union(u_l0, zones_keep)},
        "trap_double_count_overlaps": {"values": tr_dbl},
        "trap_skip_invalid_geom": {"values": _score_union(u_skip_inv, zones_keep)},
    }
    if u_tool is not None:
        variants["valid_via_vector_clean_tool"] = {"values": _score_union(u_tool, zones_keep)}

    # Knowledge-neutral prompt (Q4-5): NO mention of multi-layer listing, mixed CRS, make_valid, or dissolve!
    prompt = """The municipal parks office needs a total green-space footprint summary by planning zone from its municipal GeoPackage (`data/municipal_green.gpkg`) and planning zones (`data/zones.geojson`).

Files in `data/`:
- `municipal_green.gpkg`: municipal green-space GeoPackage.
- `zones.geojson`: municipal planning zones (`ZONE_ID`).

Task:
For each `ZONE_ID`, compute in a metric projection across all municipal green-space parcels:
- `green_ha`: green-space area inside the zone in hectares (rounded to 2 decimal places);
- `green_pct`: percentage of the zone's total area covered by green space (0–100, rounded to 1 decimal place).

Write `answer.json` mapping each `ZONE_ID` (string) to `{"green_ha": float, "green_pct": float}`.
"""
    return _save_p2b_case(
        out_root,
        cid,
        p2b_family="V",
        seed=seed,
        seed_band=seed_band,
        city=city,
        source_id=f"osm_parks_multilayer_{city}",
        window=[fx0, fy0, fx1, fy1],
        spatial_source=f"parks:{city}",
        spatial_rect=spec["rect"],
        provenance="real+metamorphic",
        source_ref="OGC GeoPackage multi-layer spec, OGC Simple Features validity, overlap union",
        prompt=prompt,
        truth={
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "green_ha": {"type": "rel", "value": 0.02, "min_abs": 0.25},
                    "green_pct": {"type": "abs", "value": 0.3},
                },
            },
            "answer": ref,
        },
        variants=variants,
        extra_meta={"n_zones": len(zones_keep), "n_layers": 3},
        min_active_traps=3,
    )


# ===========================================================================
# Shared DEM extractor for Families F and H (96x96 UTM 30m)
# ===========================================================================
def _extract_utm_dem_patch(
    spec: dict[str, Any],
    *,
    cache_cities: Path = CACHE_CITIES,
) -> tuple[np.ndarray, rasterio.Affine, str]:
    city = str(spec["city"])
    c0, r0, cw, rh = int(spec["c0"]), int(spec["r0"]), int(spec["cw"]), int(spec["rh"])
    size_px = int(spec["size_px"])
    crs_m = CITY_METRIC_CRS[city]
    src_dem = cache_cities / city / "dem_30m.tif"

    with rasterio.open(src_dem) as src:
        win = Window(c0, r0, cw, rh)
        raw = src.read(1, window=win).astype(np.float32)
        wtr = src.window_transform(win)
        b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(rh, cw, wtr)
        tf = pyproj.Transformer.from_crs(src.crs, crs_m, always_xy=True)
        cx, cy = tf.transform(0.5 * (b_l + b_r), 0.5 * (b_b + b_t))
        cell = 30.0
        x0 = math.floor((cx - 0.5 * size_px * cell) / cell) * cell
        y1 = math.ceil((cy + 0.5 * size_px * cell) / cell) * cell
        dst_tr = from_origin(x0, y1, cell, cell)
        dst_arr = np.full((size_px, size_px), np.nan, dtype=np.float32)
        reproject(
            source=raw, destination=dst_arr,
            src_transform=wtr, src_crs=src.crs, src_nodata=src.nodata,
            dst_transform=dst_tr, dst_crs=crs_m, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        if np.isnan(dst_arr).any():
            dst_arr = np.where(np.isnan(dst_arr), float(np.nanmedian(dst_arr)), dst_arr)
        return dst_arr.astype(np.float64), dst_tr, crs_m


# ===========================================================================
# Family 4: `F` — Vertical Datum + River Profile + 8-Connected Flood Inundation
# ===========================================================================
def _carve_flood_terrain_96(
    dem: np.ndarray,
    tr: rasterio.Affine,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Trace a low-elevation valley path across a 96x96 UTM DEM with graded floodplain,
    continuous embankment/levee, and behind-levee low polders.
    """
    H, W = dem.shape
    elev_norm = dem - np.min(dem) + 1.0
    rows, cols, weights = [], [], []
    idx = np.arange(H * W, dtype=np.int32).reshape(H, W)
    for dr, dc in ((-1, 1), (0, 1), (1, 1), (-1, 0), (1, 0)):
        r0s, r1s = max(0, -dr), min(H, H - dr)
        c0s, c1s = max(0, -dc), min(W, W - dc)
        u = idx[r0s:r1s, c0s:c1s].ravel()
        v = idx[r0s + dr : r1s + dr, c0s + dc : c1s + dc].ravel()
        step_w = (1.414 if (dr != 0 and dc != 0) else 1.0) * (0.5 * (elev_norm.ravel()[u] + elev_norm.ravel()[v]) ** 1.5)
        rows.append(u)
        cols.append(v)
        weights.append(step_w)
    mat = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(H * W, H * W))
    lo_r, hi_r = int(H * 0.28), int(H * 0.72)
    start_r = int(lo_r + np.argmin(dem[lo_r:hi_r, 0]))
    dist, pred = dijkstra(mat, directed=True, indices=start_r * W, return_predecessors=True)
    end_r = int(lo_r + np.argmin(dist[idx[lo_r:hi_r, W - 1]]))
    cur = int(end_r * W + (W - 1))
    path_rc = []
    while cur >= 0:
        path_rc.append((cur // W, cur % W))
        if cur == start_r * W:
            break
        cur = int(pred[cur])
    path_rc.reverse()

    step = max(1, len(path_rc) // 28)
    pts_rc = path_rc[::step]
    if pts_rc[-1] != path_rc[-1]:
        pts_rc.append(path_rc[-1])
    pts_xyk: list[tuple[float, float, float]] = []
    cum_km = 0.0
    for i, (r, c) in enumerate(pts_rc):
        x, y = rasterio.transform.xy(tr, r, c, offset="center")
        if i > 0:
            cum_km += math.hypot(x - pts_xyk[-1][0], y - pts_xyk[-1][1]) / 1000.0
        pts_xyk.append((float(x), float(y), round(cum_km, 4)))

    dem_out = dem.copy()
    path_mask = np.zeros((H, W), dtype=bool)
    for r, c in path_rc:
        path_mask[r, c] = True
    dist_px = ndimage.distance_transform_edt(~path_mask)

    q25 = float(np.percentile(dem[path_mask], 25))
    slope_drop = float(rng.uniform(3.2, 4.2))
    col_frac = np.linspace(0.0, 1.0, W)[None, :]
    bed_elev = q25 + slope_drop * (1.0 - col_frac)

    # Channel (<=1.5 px), graded floodplain (1.5..9.5 px, 0.28 m/px), continuous levee (9.5..12.0 px, +5.8 m)
    dem_out = np.where(dist_px <= 1.5, np.minimum(dem_out, bed_elev), dem_out)
    fp_band = (dist_px > 1.5) & (dist_px <= 9.5)
    fp_target = bed_elev + 0.25 + (dist_px - 1.5) * 0.28 + rng.normal(0.0, 0.06, size=(H, W))
    dem_out = np.where(fp_band, 0.15 * dem_out + 0.85 * fp_target, dem_out)
    levee_band = (dist_px > 9.5) & (dist_px <= 12.2)
    dem_out = np.where(levee_band, np.maximum(dem_out, bed_elev + 5.8), dem_out)

    # Behind-levee low polders spanning both North and South banks so bathtub connectivity trap bites everywhere
    rr_g, cc_g = np.ogrid[:H, :W]
    for col_c in np.linspace(14, W - 14, 4):
        col_i = int(round(col_c))
        riv_rows = np.where(path_mask[:, col_i])[0]
        r_mid = int(riv_rows[0]) if riv_rows.size else H // 2
        for side in (-1, 1):
            pr = int(np.clip(r_mid + side * int(rng.integers(19, 27)), 9, H - 9))
            pc = int(np.clip(col_i + int(rng.integers(-4, 5)), 9, W - 9))
            if dist_px[pr, pc] > 14.0:
                rad = float(rng.uniform(5.8, 7.5))
                d2 = (rr_g - pr) ** 2 + (cc_g - pc) ** 2
                in_p = (d2 <= rad ** 2) & (dist_px > 13.0)
                p_elev = bed_elev + 0.35 + 1.1 * np.sqrt(d2) / rad
                dem_out = np.where(in_p, np.minimum(dem_out, p_elev), dem_out)

    return dem_out, pts_xyk


def build_f_case(
    out_root: Path,
    *,
    idx: int,
    slot_idx: int,
    seed: int,
    seed_band: str,
    spec: dict[str, Any],
    cache_cities: Path = CACHE_CITIES,
    verify_tool: bool = True,
    retry_index: int = 0,
) -> dict[str, Any]:
    city = str(spec["city"])
    dsign = +1.0 if ((slot_idx + retry_index) % 2 == 0) else -1.0
    rng = _case_rng(seed, "F", slot_idx, retry_index=retry_index)

    cid = f"p2b_flood_{idx:03d}_{city[:3]}"
    dst = out_root / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    dem_raw, tr, crs_m = _extract_utm_dem_patch(spec, cache_cities=cache_cities)
    dem, pts_xyk = _carve_flood_terrain_96(dem_raw, tr, rng)
    H, W = dem.shape
    datum_epsg, datum_name = CITY_LOCAL_DATUM[city]

    with rasterio.open(
        dst / "dem_30m.tif", "w", driver="GTiff", height=H, width=W, count=1,
        dtype="float32", crs=crs_m, transform=tr, nodata=-9999.0, compress="deflate",
    ) as ds:
        ds.write(dem.astype(np.float32), 1)
        ds.update_tags(VERTICAL_DATUM="EPSG:3855 (EGM2008 orthometric height)", UNITS="metre")

    # Re-read float32 DEM so exact float32 precision matches tool & reference
    with rasterio.open(dst / "dem_30m.tif") as ds:
        dem = ds.read(1).astype(np.float64)

    # Vertical datum transformation grid `datum_to_egm2008.tif` in EPSG:4326 (EGM2008 minus local_datum, metres)
    b_l, b_b, b_r, b_t = rasterio.transform.array_bounds(H, W, tr)
    tf_to_ll = pyproj.Transformer.from_crs(crs_m, "EPSG:4326", always_xy=True)
    lons_b, lats_b = tf_to_ll.transform([b_l, b_r, b_l, b_r], [b_b, b_b, b_t, b_t])
    lon0, lon1 = min(lons_b) - 0.02, max(lons_b) + 0.02
    lat0, lat1 = min(lats_b) - 0.02, max(lats_b) + 0.02
    gw, gh = 20, 20
    gtr = from_bounds(lon0, lat0, lon1, lat1, gw, gh)
    gx_u = np.linspace(-1.0, 1.0, gw)[None, :]
    gy_u = np.linspace(-1.0, 1.0, gh)[:, None]
    base_off = dsign * float(rng.uniform(1.05, 1.25))
    off_grid = (base_off + 0.07 * gx_u - 0.05 * gy_u).astype(np.float32)

    with rasterio.open(
        dst / "datum_to_egm2008.tif", "w", driver="GTiff", height=gh, width=gw, count=1,
        dtype="float32", crs="EPSG:4326", transform=gtr, nodata=-9999.0, compress="deflate",
    ) as ds:
        ds.write(off_grid, 1)
        ds.update_tags(
            AREA_OR_POINT="Point",
            TYPE="VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL",
            source_crs=datum_epsg,
            target_crs="EPSG:3855",
            long_name=f"EGM2008_minus_{datum_name}_m",
            units="metre",
        )
        ds.set_band_description(1, f"EGM2008 minus {datum_epsg} ({datum_name}) vertical height difference in metres")

    river_line = LineString([(x, y) for x, y, _ in pts_xyk])
    gpd.GeoDataFrame(
        [{"river_id": f"RIV_{city[:3].upper()}", "start_km": pts_xyk[0][2], "end_km": pts_xyk[-1][2]}],
        geometry=[river_line],
        crs=crs_m,
    ).to_crs("EPSG:4326").to_file(dst / "river_centerline.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(
        {"vertex_idx": list(range(len(pts_xyk))), "river_km": [p[2] for p in pts_xyk]},
        geometry=[Point(p[0], p[1]) for p in pts_xyk],
        crs=crs_m,
    ).to_crs("EPSG:4326").to_file(dst / "river_vertices.geojson", driver="GeoJSON")

    def _sample_datum(lon: float, lat: float, bilinear: bool = True) -> float:
        col_f, row_f = ~gtr * (lon, lat)
        col_f = float(np.clip(col_f - 0.5, 0.0, gw - 1.001))
        row_f = float(np.clip(row_f - 0.5, 0.0, gh - 1.001))
        if not bilinear:
            return float(off_grid[int(round(row_f)), int(round(col_f))])
        r0i, c0i = int(math.floor(row_f)), int(math.floor(col_f))
        dr, dc = row_f - r0i, col_f - c0i
        v00 = float(off_grid[r0i, c0i])
        v01 = float(off_grid[r0i, min(c0i + 1, gw - 1)])
        v10 = float(off_grid[min(r0i + 1, gh - 1), c0i])
        v11 = float(off_grid[min(r0i + 1, gh - 1), min(c0i + 1, gw - 1)])
        return (1 - dr) * ((1 - dc) * v00 + dc * v01) + dr * ((1 - dc) * v10 + dc * v11)

    g_indices = np.array([1, len(pts_xyk) // 2, len(pts_xyk) - 2], dtype=int)
    gauge_rows = []
    for gi, pidx in enumerate(g_indices, 1):
        gx_m, gy_m, rkm = pts_xyk[int(pidx)]
        glon, glat = tf_to_ll.transform(gx_m, gy_m)
        gr_i, gc_i = rasterio.transform.rowcol(tr, gx_m, gy_m)
        bed_h = float(dem[int(np.clip(gr_i, 0, H - 1)), int(np.clip(gc_i, 0, W - 1))])
        wse_egm = bed_h + 2.35
        off_m = _sample_datum(glon, glat, bilinear=True)
        stage_cm = int(round(float(rng.uniform(260.0, 380.0))))
        zero_h_local = round((wse_egm - off_m) - stage_cm / 100.0, 3)
        gauge_rows.append(
            {
                "gauge_id": f"G{gi:02d}",
                "river_km": round(rkm, 3),
                "lon": round(glon, 6),
                "lat": round(glat, 6),
                "zero_height_m": zero_h_local,
                "zero_datum": datum_epsg,
                "W_cm": stage_cm,
            }
        )
    with (dst / "gauges.csv").open("w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=["gauge_id", "river_km", "lon", "lat", "zero_height_m", "zero_datum", "W_cm"])
        w_csv.writeheader()
        w_csv.writerows(gauge_rows)

    # 2x3 river-corridor zones (3 reaches x North/South bank)
    zx = np.linspace(b_l, b_r, 4)
    y_mid = float(np.median([p[1] for p in pts_xyk]))
    zy = [b_b, y_mid, b_t]
    z_rows = []
    zn = 1
    for iy in range(2):
        for ix in range(3):
            z_rows.append({"ZONE_ID": f"Z{zn:02d}", "geometry": box(zx[ix], zy[iy], zx[ix + 1], zy[iy + 1])})
            zn += 1
    zones_m = gpd.GeoDataFrame(z_rows, crs=crs_m)
    zones_m.to_crs("EPSG:4326").to_file(dst / "zones.geojson", driver="GeoJSON")

    rr, cc = np.indices((H, W))
    px_x, px_y = rasterio.transform.xy(tr, rr.ravel(), cc.ravel(), offset="center")
    px_xy = np.column_stack([px_x, px_y])
    rv_xy = np.array([(p[0], p[1]) for p in pts_xyk], dtype=np.float64)
    rv_km = np.array([p[2] for p in pts_xyk], dtype=np.float64)
    _, nn_idx = cKDTree(rv_xy).query(px_xy)
    cell_rkm = rv_km[nn_idx].reshape(H, W)
    # A12: Continuous centerline polyline projection chainage (`valid_centerline_proj`)
    px_pts = shapely.points(px_x, px_y)
    cell_rkm_proj = (shapely.line_locate_point(river_line, px_pts) / 1000.0).reshape(H, W)

    zone_ras = rasterize(
        [(r.geometry, i + 1) for i, (_, r) in enumerate(zones_m.iterrows())],
        out_shape=(H, W), transform=tr, fill=0, dtype=np.int32,
    )
    seed_all = rasterize([(river_line, 1)], out_shape=(H, W), transform=tr, fill=0, all_touched=True, dtype=np.uint8) > 0
    seed_ctr = rasterize([(river_line, 1)], out_shape=(H, W), transform=tr, fill=0, all_touched=False, dtype=np.uint8) > 0
    struct8 = np.ones((3, 3), dtype=bool)

    def _flood_mask(
        *,
        datum_mode: str,
        connectivity: bool,
        cm_as_m: bool,
        seed_mask: np.ndarray,
        bilinear_datum: bool = True,
        rkm_grid: np.ndarray | None = None,
    ) -> np.ndarray:
        g_rkms = np.array([g["river_km"] for g in gauge_rows], dtype=np.float64)
        g_wse = []
        for g in gauge_rows:
            off = _sample_datum(g["lon"], g["lat"], bilinear=bilinear_datum)
            w_m = g["W_cm"] if cm_as_m else (g["W_cm"] / 100.0)
            if datum_mode == "correct":
                h_egm = g["zero_height_m"] + off + w_m
            elif datum_mode == "ignore":
                h_egm = g["zero_height_m"] + w_m
            elif datum_mode == "wrong_sign":
                h_egm = g["zero_height_m"] - off + w_m
            else:
                raise ValueError(datum_mode)
            g_wse.append(h_egm)
        wse_grid = np.interp(cell_rkm if rkm_grid is None else rkm_grid, g_rkms, np.array(g_wse, dtype=np.float64))
        below = dem < wse_grid
        if not connectivity:
            return below
        lbl, _ = ndimage.label(below, structure=struct8)
        touch_labels = set(np.unique(lbl[seed_mask & (lbl > 0)]))
        if not touch_labels:
            return np.zeros((H, W), dtype=bool)
        return np.isin(lbl, list(touch_labels))

    m_ref = _flood_mask(datum_mode="correct", connectivity=True, cm_as_m=False, seed_mask=seed_all, bilinear_datum=True)
    m_v_ctr = _flood_mask(datum_mode="correct", connectivity=True, cm_as_m=False, seed_mask=seed_ctr, bilinear_datum=True)
    m_v_near = _flood_mask(datum_mode="correct", connectivity=True, cm_as_m=False, seed_mask=seed_all, bilinear_datum=False)
    m_v_proj = _flood_mask(datum_mode="correct", connectivity=True, cm_as_m=False, seed_mask=seed_all, bilinear_datum=True, rkm_grid=cell_rkm_proj)

    # O3 Valid variant via tools_rq2/gauge_datum.py
    m_tool: np.ndarray | None = None
    tool_f = TOOLS_RQ2_DIR / "gauge_datum.py"
    if verify_tool and tool_f.is_file():
        with tempfile.TemporaryDirectory(prefix="p2b_flood_o3_") as td:
            _run_tool_cli(
                "gauge_datum.py",
                [
                    "inundate",
                    "--dem", str(dst / "dem_30m.tif"),
                    "--datum-shift", str(dst / "datum_to_egm2008.tif"),
                    "--gauges", str(dst / "gauges.csv"),
                    "--river", str(dst / "river_centerline.geojson"),
                    "--river-vertices", str(dst / "river_vertices.geojson"),
                    "--out-dir", td,
                ],
            )
            with rasterio.open(Path(td) / "flood_mask_8conn.tif") as fds:
                m_tool = fds.read(1) > 0

    m_tr_bath = _flood_mask(datum_mode="correct", connectivity=False, cm_as_m=False, seed_mask=seed_all)
    m_tr_ign = _flood_mask(datum_mode="ignore", connectivity=True, cm_as_m=False, seed_mask=seed_all)
    m_tr_sign = _flood_mask(datum_mode="wrong_sign", connectivity=True, cm_as_m=False, seed_mask=seed_all)
    m_tr_cm = _flood_mask(datum_mode="correct", connectivity=True, cm_as_m=True, seed_mask=seed_all)

    invariant_ok = (m_ref == m_v_ctr) & (m_ref == m_v_near) & (m_ref == m_v_proj)
    if m_tool is not None:
        invariant_ok &= (m_ref == m_tool)

    bldg_rows = []
    bid = 1
    for zi, (_, zrow) in enumerate(zones_m.iterrows(), 1):
        zid = str(zrow["ZONE_ID"])
        cand_rc = np.argwhere((zone_ras == zi) & invariant_ok)
        if len(cand_rc) == 0:
            continue
        near_flood = np.argwhere((zone_ras == zi) & invariant_ok & (m_ref | m_tr_bath | m_tr_ign | m_tr_sign))
        n_pick = min(32, len(cand_rc))
        picks: list[list[int]] = []
        if len(near_flood) > 0:
            k1 = min(22, len(near_flood))
            picks.extend(near_flood[rng.choice(len(near_flood), size=k1, replace=False)].tolist())
        k2 = max(0, n_pick - len(picks))
        if k2 > 0:
            picks.extend(cand_rc[rng.choice(len(cand_rc), size=k2, replace=False)].tolist())
        seen_rc = set()
        for r_i, c_i in picks:
            if (r_i, c_i) in seen_rc:
                continue
            seen_rc.add((r_i, c_i))
            bx, by = rasterio.transform.xy(tr, r_i, c_i, offset="center")
            bldg_rows.append(
                {
                    "bldg_id": f"B{bid:04d}",
                    "ZONE_ID": zid,
                    "row": int(r_i),
                    "col": int(c_i),
                    "geometry": box(bx - 7.0, by - 7.0, bx + 7.0, by + 7.0),
                }
            )
            bid += 1

    bldg_gdf = gpd.GeoDataFrame(bldg_rows, crs=crs_m)
    bldg_gdf[["bldg_id", "ZONE_ID", "geometry"]].to_crs("EPSG:4326").to_file(dst / "buildings.geojson", driver="GeoJSON")

    def _score_flood(mask: np.ndarray) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for zi, (_, zrow) in enumerate(zones_m.iterrows(), 1):
            zid = str(zrow["ZONE_ID"])
            ha = round(float(np.sum((zone_ras == zi) & mask)) * 0.09, 1)
            sub_b = bldg_gdf[bldg_gdf["ZONE_ID"] == zid]
            exp = int(sum(1 for r_i, c_i in zip(sub_b["row"], sub_b["col"]) if mask[r_i, c_i]))
            out[zid] = {"flooded_ha": ha, "buildings_exposed": exp}
        return out

    ref = _score_flood(m_ref)
    variants: dict[str, Any] = {
        "valid_seed_center_only": {"values": _score_flood(m_v_ctr)},
        "valid_nearest_datum_grid": {"values": _score_flood(m_v_near)},
        "valid_centerline_proj": {"values": _score_flood(m_v_proj)},
        "trap_bathtub_no_connectivity": {"values": _score_flood(m_tr_bath)},
        "trap_ignore_datum_shift": {"values": _score_flood(m_tr_ign)},
        "trap_wrong_datum_sign": {"values": _score_flood(m_tr_sign)},
        "trap_cm_as_m": {"values": _score_flood(m_tr_cm)},
    }
    if m_tool is not None:
        variants["valid_via_gauge_datum_tool"] = {"values": _score_flood(m_tool)}

    # CRITICAL Q4-5 & A1: Do NOT state W_cm cm->m conversion, zero_height_m formula, datum_to_egm2008.tif sign
    # convention, or river hydraulic connectivity / 8-connectivity rule in input/prompt.md — those belong strictly in K_F!
    prompt = """Hydrological risk assessment requires estimating river-flood inundation on `data/dem_30m.tif` from the hydrometric station observations in `data/gauges.csv` along the river (`data/river_centerline.geojson`, vertex chainage in `data/river_vertices.geojson`) using the accompanying vertical reference grid (`data/datum_to_egm2008.tif`).

Files in `data/`:
- `dem_30m.tif`: 30 m digital elevation model.
- `gauges.csv`: hydrometric station observations (`gauge_id`, `river_km`, `lon`, `lat`, `zero_height_m`, `zero_datum`, `W_cm`).
- `river_centerline.geojson` and `river_vertices.geojson`: river centerline and vertex chainage (`river_km`).
- `datum_to_egm2008.tif`: vertical reference transformation grid.
- `zones.geojson`: reporting zones (`ZONE_ID`).
- `buildings.geojson`: building footprints (`bldg_id`, `ZONE_ID`).

Task:
Determine the river-flood inundation extent across `data/dem_30m.tif` from the gauge observations along the river profile, and for each `ZONE_ID`, compute:
- `flooded_ha`: flooded area inside the zone (by DEM cell centre) in hectares (rounded to 1 decimal place);
- `buildings_exposed`: number of building footprints in that zone intersecting at least one flooded cell (integer).

Write `answer.json` mapping each `ZONE_ID` (string) to `{"flooded_ha": float, "buildings_exposed": int}`.
"""
    return _save_p2b_case(
        out_root,
        cid,
        p2b_family="F",
        seed=seed,
        seed_band=seed_band,
        city=city,
        source_id=f"cop_dem_glo30_{city}",
        window=[int(spec["c0"]), int(spec["r0"]), int(spec["cw"]), int(spec["rh"]), int(dsign)],
        spatial_source=f"dem_30m:{city}",
        spatial_rect=spec["rect"],
        provenance="real_dem+synthetic_datum_buildings",
        source_ref="Copernicus DEM GLO-30 (EGM2008), PROJ Geodetic TIFF Grids, NOAA 8-connected flood inundation",
        prompt=prompt,
        truth={
            "tolerance": {
                "type": "per_field",
                "fields": {
                    "flooded_ha": {"type": "rel", "value": 0.05, "min_abs": 1.0},
                    "buildings_exposed": {"type": "abs", "value": 1.0},
                },
            },
            "answer": ref,
        },
        variants=variants,
        extra_meta={"local_datum": datum_epsg, "datum_sign": dsign, "n_buildings": len(bldg_gdf)},
        min_active_traps=3,
    )


# ===========================================================================
# Family 5: `H` — Priority-Flood + ESRI D8 + Pour-Point Snapping & Catchment
# ===========================================================================
def priority_flood_fill(
    dem: np.ndarray,
    *,
    eps: float = 1e-3,
    use_d4: bool = False,
    work_dtype: Any = np.float64,
) -> np.ndarray:
    """Deterministic single-heap Barnes (2014) Priority-Flood+epsilon (`eps=1e-3` m default, B4).

    Seeded on all valid boundary + nodata-adjacent cells; 8-neighbor traversal clockwise from East
    (or 4-neighbor cardinal traversal when `use_d4=True` for counterfactual trap evaluation).
    Supports `work_dtype=np.float32` to verify float32 invariance (B4).
    Matches `tools_rq2/hydro_flow.py` contract 1-for-1.
    """
    H, W = dem.shape
    is_f32 = np.dtype(work_dtype) == np.float32
    filled = dem.astype(np.float32 if is_f32 else np.float64, copy=True)
    valid = np.isfinite(filled)
    visited = np.zeros((H, W), dtype=bool)
    heap: list[tuple[float, int, int]] = []
    dirs = D4_DIRS if use_d4 else D8_DIRS
    eps_f32 = np.float32(eps)

    for r in range(H):
        for c in range(W):
            if not valid[r, c]:
                visited[r, c] = True
                continue
            is_edge = (r == 0) or (r == H - 1) or (c == 0) or (c == W - 1)
            if not is_edge:
                for dr, dc, _, _ in dirs:
                    if not valid[r + dr, c + dc]:
                        is_edge = True
                        break
            if is_edge:
                visited[r, c] = True
                heapq.heappush(heap, (float(filled[r, c]), r, c))

    while heap:
        z, r, c = heapq.heappop(heap)
        for dr, dc, _, _ in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc]:
                visited[nr, nc] = True
                nz = float(filled[nr, nc])
                if nz <= z:
                    if is_f32:
                        nz_val = np.float32(np.float32(z) + eps_f32)
                        filled[nr, nc] = nz_val
                        nz = float(nz_val)
                    else:
                        nz = z + eps
                        filled[nr, nc] = nz
                heapq.heappush(heap, (nz, nr, nc))
    return filled


def compute_d8_flow(
    dem: np.ndarray,
    *,
    dx: float = 30.0,
    dy: float = 30.0,
    use_d4: bool = False,
    ignore_diag_dist: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Projected-distance ESRI D8 flow direction (`uint8`) and topological flow accumulation (`int32`, incl. self)."""
    H, W = dem.shape
    valid = np.isfinite(dem)
    fdir = np.zeros((H, W), dtype=np.uint8)
    dirs = D4_DIRS if use_d4 else D8_DIRS
    diag_d = math.hypot(dx, dy)

    # Interior & boundary steepest descent (strict '>' clockwise from East; border cells pointing out stay 0)
    best_slope = np.zeros((H, W), dtype=np.float64)
    for dr, dc, code, is_diag in dirs:
        step_d = (1.0 if ignore_diag_dist else (diag_d if is_diag else (dx if dr == 0 else dy)))
        r0s, r1s = max(0, -dr), min(H, H - dr)
        c0s, c1s = max(0, -dc), min(W, W - dc)
        src_z = dem[r0s:r1s, c0s:c1s]
        nbr_z = dem[r0s + dr : r1s + dr, c0s + dc : c1s + dc]
        ok = valid[r0s:r1s, c0s:c1s] & valid[r0s + dr : r1s + dr, c0s + dc : c1s + dc]
        slope = np.where(ok, (src_z - nbr_z) / step_d, -1.0)
        cur_best = best_slope[r0s:r1s, c0s:c1s]
        better = ok & (slope > cur_best)
        best_slope[r0s:r1s, c0s:c1s] = np.where(better, slope, cur_best)
        fdir[r0s:r1s, c0s:c1s] = np.where(better, np.uint8(code), fdir[r0s:r1s, c0s:c1s])

    # Topological Kahn accumulation (incl. self -> valid cells >= 1, nodata = 0)
    indeg = np.zeros((H, W), dtype=np.int32)
    dst_r = np.full((H, W), -1, dtype=np.int32)
    dst_c = np.full((H, W), -1, dtype=np.int32)
    for dr, dc, code, _ in dirs:
        m = fdir == code
        if not np.any(m):
            continue
        rr, cc = np.nonzero(m)
        nr, nc = rr + dr, cc + dc
        dst_r[rr, cc] = nr
        dst_c[rr, cc] = nc
        np.add.at(indeg, (nr, nc), 1)

    facc = np.where(valid, 1, 0).astype(np.int32)
    queue = list(zip(*np.nonzero(valid & (indeg == 0))))
    q_idx = 0
    while q_idx < len(queue):
        r, c = queue[q_idx]
        q_idx += 1
        nr, nc = int(dst_r[r, c]), int(dst_c[r, c])
        if nr >= 0:
            facc[nr, nc] += facc[r, c]
            indeg[nr, nc] -= 1
            if indeg[nr, nc] == 0:
                queue.append((nr, nc))
    return fdir, facc


def trace_upstream_catchment(fdir: np.ndarray, seed_r: int, seed_c: int) -> np.ndarray:
    """Return boolean mask of all cells draining into `(seed_r, seed_c)` (inclusive)."""
    H, W = fdir.shape
    mask = np.zeros((H, W), dtype=bool)
    mask[seed_r, seed_c] = True
    stack = [(seed_r, seed_c)]
    while stack:
        r, c = stack.pop()
        for dr, dc, code, _ in D8_DIRS:
            # Upstream neighbor at (r - dr, c - dc) drains to (r, c) iff its fdir == code!
            ur, uc = r - dr, c - dc
            if 0 <= ur < H and 0 <= uc < W and not mask[ur, uc] and int(fdir[ur, uc]) == code:
                mask[ur, uc] = True
                stack.append((ur, uc))
    return mask


def snap_pour_point(
    facc: np.ndarray,
    tr: rasterio.Affine,
    x_m: float,
    y_m: float,
    snap_radius_m: float,
) -> tuple[int, int]:
    """Snap projected `(x_m, y_m)` to cell with maximum `facc` within Euclidean `snap_radius_m`."""
    H, W = facc.shape
    rr, cc = np.indices((H, W))
    cx, cy = rasterio.transform.xy(tr, rr.ravel(), cc.ravel(), offset="center")
    dist = np.hypot(np.asarray(cx) - x_m, np.asarray(cy) - y_m).reshape(H, W)
    in_r = dist <= snap_radius_m + 1e-6
    if not np.any(in_r):
        r0, c0 = rasterio.transform.rowcol(tr, x_m, y_m)
        return int(np.clip(r0, 0, H - 1)), int(np.clip(c0, 0, W - 1))
    # Deterministic tie-break: highest flow_acc, then smallest distance, then row, then col
    cand_r, cand_c = np.nonzero(in_r)
    best_i = min(
        range(len(cand_r)),
        key=lambda k: (-int(facc[cand_r[k], cand_c[k]]), float(dist[cand_r[k], cand_c[k]]), int(cand_r[k]), int(cand_c[k])),
    )
    return int(cand_r[best_i]), int(cand_c[best_i])


def _shape_hydro_watershed_dem(
    dem_real: np.ndarray,
    rng: np.random.Generator,
    orientation: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Blend real 96x96 DEM relief with a diagonal convergent watershed valley and inject
    realistic minor valley depressions/pits so:
      - Priority-Flood + D8 produces a crisp dendritic mainstem with large catchments,
      - Raw unfilled DEM stalls flow in depressions (`trap_unfilled_depressions`),
      - Diagonal valley alignment makes D4 diverge cleanly from D8 (`trap_4conn_vs_d8`),
      - Off-channel GPS pour points make unsnapped tracing collapse (`trap_unsnapped_pour_point`).
    """
    H, W = dem_real.shape
    base_elev = float(np.nanpercentile(dem_real, 25))
    # Normalize real DEM relief to moderate ~10m local texture
    real_std = max(float(np.nanstd(dem_real)), 1.0)
    real_tex = np.clip((dem_real - np.nanmedian(dem_real)) / real_std, -3.0, 3.0) * 1.4

    # Diagonal mainstem running from one corner toward opposite corner (4 orientations rotated by slot!)
    rr, cc = np.indices((H, W), dtype=np.float64)
    u = rr / float(H - 1)  # 0..1
    v = cc / float(W - 1)  # 0..1
    if orientation == 0:
        s_along = 0.5 * (u + v)       # drains toward SE (1, 1)
        s_cross = (u - v)             # 0 along main diagonal
    elif orientation == 1:
        s_along = 0.5 * (u + (1 - v)) # drains toward SW (1, 0)
        s_cross = (u - (1 - v))
    elif orientation == 2:
        s_along = 0.5 * ((1 - u) + v) # drains toward NE (0, 1)
        s_cross = ((1 - u) - v)
    else:
        s_along = 0.5 * ((1 - u) + (1 - v))  # drains toward NW (0, 0)
        s_cross = ((1 - u) - (1 - v))

    # Gentle meandering valley centerline offset
    amp = float(rng.uniform(0.05, 0.09))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    meander = amp * np.sin(2.5 * math.pi * s_along + phase)
    perp = np.abs(s_cross - meander)

    # Smooth V-shaped valley sloping downhill along `s_along` + asymmetric ridges + real DEM texture
    valley_elev = (
        base_elev
        + 42.0 * (1.0 - s_along)
        + 26.0 * (perp ** 1.15)
        + 0.8 * real_tex
        + rng.normal(0.0, 0.25, size=(H, W))
    )

    # Hydrologically condition the natural base valley first (eliminating random 1-cell noise pits)
    # so ONLY our explicit culvert/embankment depressions stall unfilled flow — ensuring
    # `trap_unfilled_depressions` loses ~35-65% (retaining lower-basin drainage) and stays strongly
    # separated (`sep >> 10`) from `trap_unsnapped_pour_point` (~98% loss on off-channel hillslopes)!
    f0 = priority_flood_fill(valley_elev, eps=0.01)
    fdir0, facc0 = compute_d8_flow(f0, dx=30.0, dy=30.0)

    # Trace mainstem trunk backwards from the maximum-accumulation outlet near boundary
    end_r, end_c = np.unravel_index(int(np.argmax(facc0)), (H, W))
    trunk_rc: list[tuple[int, int]] = [(int(end_r), int(end_c))]
    cur_r, cur_c = int(end_r), int(end_c)
    for _ in range(H + W):
        best_up = None
        best_acc = 0
        for dr, dc, code, _ in D8_DIRS:
            ur, uc = cur_r - dr, cur_c - dc
            if 0 <= ur < H and 0 <= uc < W and int(fdir0[ur, uc]) == code:
                if int(facc0[ur, uc]) > best_acc:
                    best_acc = int(facc0[ur, uc])
                    best_up = (ur, uc)
        if best_up is None or best_acc < 80:
            break
        trunk_rc.append(best_up)
        cur_r, cur_c = best_up
    trunk_rc.reverse()  # upstream -> downstream

    # Inject 2 explicit culvert/embankment depressions along upper & middle trunk on top of `f0`
    dem_pitted = f0.copy()
    rr_g, cc_g = np.ogrid[:H, :W]
    n_t = len(trunk_rc)
    pit_fracs = (0.20, 0.48)
    for pf in pit_fracs:
        pi = int(np.clip(round(pf * (n_t - 1)), 4, max(4, n_t - 5)))
        pr, pc = trunk_rc[pi]
        depth = float(rng.uniform(4.2, 6.0))
        d2 = (rr_g - pr) ** 2 + (cc_g - pc) ** 2
        pit_mask = d2 <= 4.5
        dem_pitted = np.where(pit_mask, dem_pitted - depth * np.exp(-d2 / 2.2), dem_pitted)

    return dem_pitted.astype(np.float32).astype(np.float64), trunk_rc


def build_h_case(
    out_root: Path,
    *,
    idx: int,
    slot_idx: int,
    seed: int,
    seed_band: str,
    spec: dict[str, Any],
    cache_cities: Path = CACHE_CITIES,
    verify_tool: bool = True,
    retry_index: int = 0,
) -> dict[str, Any]:
    city = str(spec["city"])
    rng = _case_rng(seed, "H", slot_idx, retry_index=retry_index)
    orientation = (slot_idx + retry_index) % 4

    cid = f"p2b_hydro_{idx:03d}_{city[:3]}"
    dst = out_root / cid / "input" / "data"
    dst.mkdir(parents=True, exist_ok=True)

    dem_real, tr, crs_m = _extract_utm_dem_patch(spec, cache_cities=cache_cities)
    dem_pitted, _ = _shape_hydro_watershed_dem(dem_real, rng, orientation)
    H, W = dem_pitted.shape

    with rasterio.open(
        dst / "dem_30m.tif", "w", driver="GTiff", height=H, width=W, count=1,
        dtype="float32", crs=crs_m, transform=tr, nodata=-9999.0, compress="deflate",
    ) as ds:
        ds.write(dem_pitted.astype(np.float32), 1)
        ds.update_tags(UNITS="metre", VERTICAL_DATUM="EPSG:3855 (EGM2008 orthometric height)")

    # Re-read float32 DEM so exact float32 precision matches tools_rq2/hydro_flow.py!
    with rasterio.open(dst / "dem_30m.tif") as ds:
        dem = ds.read(1).astype(np.float64)
        dx, dy = abs(float(ds.transform.a)), abs(float(ds.transform.e))
        cell_area_km2 = (dx * dy) / 1e6

    # Reference (B4): Barnes Priority-Flood (eps=1e-3 m, well above float32 ULP at 350 m) + projected-distance ESRI D8
    filled_ref = priority_flood_fill(dem, eps=1e-3)
    fdir_ref, facc_ref = compute_d8_flow(filled_ref, dx=dx, dy=dy)

    # Trace mainstem trunk on the final filled DEM to pick 3 clean gauge stations (upper/mid/lower)
    end_r, end_c = np.unravel_index(int(np.argmax(facc_ref)), (H, W))
    trunk: list[tuple[int, int]] = [(int(end_r), int(end_c))]
    cr, cc = int(end_r), int(end_c)
    for _ in range(H + W):
        best_up, best_a = None, 0
        for dr, dc, code, _ in D8_DIRS:
            ur, uc = cr - dr, cc - dc
            if 0 <= ur < H and 0 <= uc < W and int(fdir_ref[ur, uc]) == code and int(facc_ref[ur, uc]) > best_a:
                best_a = int(facc_ref[ur, uc])
                best_up = (ur, uc)
        if best_up is None or best_a < 180:
            break
        trunk.append(best_up)
        cr, cc = best_up
    trunk.reverse()

    if len(trunk) < 12:
        raise RuntimeError(f"{cid}: mainstem trunk too short ({len(trunk)} cells)")

    # Select 3 well-spaced target channel cells (strictly interior >= 6 cells from border, strictly downstream of pits)
    interior_trunk = [(r, c) for (r, c) in trunk if 6 <= r < H - 6 and 6 <= c < W - 6 and int(facc_ref[r, c]) >= 350]
    if len(interior_trunk) < 3:
        interior_trunk = [(r, c) for (r, c) in trunk if 4 <= r < H - 4 and 4 <= c < W - 4 and int(facc_ref[r, c]) >= 200]
    if len(interior_trunk) < 3:
        raise RuntimeError(f"{cid}: fewer than 3 interior trunk candidates ({len(interior_trunk)})")

    pick_idx = [
        int(round(0.28 * (len(interior_trunk) - 1))),
        int(round(0.62 * (len(interior_trunk) - 1))),
        int(round(0.92 * (len(interior_trunk) - 1))),
    ]
    tf_to_ll = pyproj.Transformer.from_crs(crs_m, "EPSG:4326", always_xy=True)

    # Create 3 off-channel GPS pour points (3 cells laterally off-channel, snap_radius_m = 135..165 m)
    # verifying that snapping within `snap_radius_m` uniquely recovers a high-accumulation trunk cell
    # while the unsnapped GPS cell sits on a hillslope with `facc <= 15`!
    pp_rows = []
    for gi, ti in enumerate(pick_idx, 1):
        tr_r, tr_c = interior_trunk[ti]
        tx, ty = rasterio.transform.xy(tr, tr_r, tr_c, offset="center")
        snap_rad = 150.0
        # Search offset cells ~3 cells (90m) away with low local facc (<= 15) where snap lands cleanly on trunk (>= 0.85 * trunk acc)
        chosen_gps = None
        for dist_cells in (3, 4, 2):
            offsets = [(dist_cells, 0), (-dist_cells, 0), (0, dist_cells), (0, -dist_cells), (dist_cells, -dist_cells), (-dist_cells, dist_cells)]
            rng.shuffle(offsets)
            for odr, odc in offsets:
                gr, gc = tr_r + odr, tr_c + odc
                if not (3 <= gr < H - 3 and 3 <= gc < W - 3):
                    continue
                if int(facc_ref[gr, gc]) > 20:
                    continue
                gx_m, gy_m = rasterio.transform.xy(tr, gr, gc, offset="center")
                sr, sc = snap_pour_point(facc_ref, tr, gx_m, gy_m, snap_rad)
                if int(facc_ref[sr, sc]) >= int(0.80 * facc_ref[tr_r, tr_c]) and int(facc_ref[sr, sc]) >= 300:
                    chosen_gps = (gx_m, gy_m, gr, gc, sr, sc)
                    break
            if chosen_gps is not None:
                break
        if chosen_gps is None:
            raise RuntimeError(f"{cid}: could not place off-channel GPS pour point G{gi:02d}")
        gx_m, gy_m, gr, gc, sr, sc = chosen_gps
        glon, glat = tf_to_ll.transform(gx_m, gy_m)
        pp_rows.append(
            {
                "gauge_id": f"G{gi:02d}",
                "snap_radius_m": snap_rad,
                "x_m": float(gx_m),
                "y_m": float(gy_m),
                "raw_r": int(gr),
                "raw_c": int(gc),
                "geometry": Point(glon, glat),
            }
        )

    pp_gdf = gpd.GeoDataFrame(pp_rows, crs="EPSG:4326")
    pp_gdf[["gauge_id", "snap_radius_m", "geometry"]].to_file(dst / "pour_points.geojson", driver="GeoJSON")

    def _eval_hydro(
        fdir: np.ndarray,
        facc: np.ndarray,
        elev_for_mean: np.ndarray,
        *,
        do_snap: bool = True,
    ) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for row in pp_rows:
            gid = str(row["gauge_id"])
            if do_snap:
                sr, sc = snap_pour_point(facc, tr, row["x_m"], row["y_m"], row["snap_radius_m"])
            else:
                sr, sc = int(row["raw_r"]), int(row["raw_c"])
            cmask = trace_upstream_catchment(fdir, sr, sc)
            area_km2 = round(float(np.sum(cmask)) * cell_area_km2, 3)
            mean_z = round(float(np.mean(elev_for_mean[cmask])), 2)
            out[gid] = {"catchment_km2": area_km2, "mean_elev_m": mean_z}
        return out

    ref = _eval_hydro(fdir_ref, facc_ref, dem, do_snap=True)
    # Valid variant 1: mean elevation computed on filled_dem instead of raw dem
    v_filled_mean = _eval_hydro(fdir_ref, facc_ref, filled_ref, do_snap=True)
    # Valid variant 2 (B4): float32 Priority-Flood with eps=1e-3 m (verifies faithful float32 agents pass!)
    filled_f32 = priority_flood_fill(dem, eps=1e-3, work_dtype=np.float32).astype(np.float64)
    fdir_f32, facc_f32 = compute_d8_flow(filled_f32, dx=dx, dy=dy)
    v_f32_e3 = _eval_hydro(fdir_f32, facc_f32, dem, do_snap=True)
    # Valid variant 3 (B4): float64 Priority-Flood with eps=1e-5 m (verifies invariance across eps magnitudes!)
    filled_e5 = priority_flood_fill(dem, eps=1e-5, work_dtype=np.float64)
    fdir_e5, facc_e5 = compute_d8_flow(filled_e5, dx=dx, dy=dy)
    v_f64_e5 = _eval_hydro(fdir_e5, facc_e5, dem, do_snap=True)

    # O3 Valid variant via tools_rq2/hydro_flow.py
    v_tool: dict[str, dict[str, float]] | None = None
    tool_h = TOOLS_RQ2_DIR / "hydro_flow.py"
    if verify_tool and tool_h.is_file():
        with tempfile.TemporaryDirectory(prefix="p2b_hydro_o3_") as td:
            _run_tool_cli("hydro_flow.py", ["route", "--dem", str(dst / "dem_30m.tif"), "--out-dir", td])
            with rasterio.open(Path(td) / "flow_dir_d8.tif") as fd_ds, rasterio.open(Path(td) / "flow_acc.tif") as fa_ds:
                v_tool = _eval_hydro(fd_ds.read(1), fa_ds.read(1), dem, do_snap=True)

    # Counterfactual traps:
    # 1) Unfilled depressions: run D8 on raw pitted DEM without Priority-Flood!
    fdir_unfilled, facc_unfilled = compute_d8_flow(dem, dx=dx, dy=dy)
    tr_unfilled = _eval_hydro(fdir_unfilled, facc_unfilled, dem, do_snap=True)
    # 2) Unsnapped pour points: trace upstream directly from off-channel GPS coordinates!
    tr_unsnapped = _eval_hydro(fdir_ref, facc_ref, dem, do_snap=False)
    # 3) 4-connected (D4 Priority-Flood + D4 routing) instead of 8-connected D8!
    filled_d4 = priority_flood_fill(dem, eps=1e-3, use_d4=True)
    fdir_d4, facc_d4 = compute_d8_flow(filled_d4, dx=dx, dy=dy, use_d4=True)
    tr_d4 = _eval_hydro(fdir_d4, facc_d4, dem, do_snap=True)
    # 4) Naive local-minimum D8 (ignoring sqrt(dx^2+dy^2) diagonal spacing!)
    fdir_nodist, facc_nodist = compute_d8_flow(filled_ref, dx=dx, dy=dy, ignore_diag_dist=True)
    tr_nodist = _eval_hydro(fdir_nodist, facc_nodist, dem, do_snap=True)

    variants: dict[str, Any] = {
        "valid_filled_dem_mean": {"values": v_filled_mean},
        "valid_float32_pf_eps1e3": {"values": v_f32_e3},
        "valid_float64_pf_eps1e5": {"values": v_f64_e5},
        "trap_unfilled_depressions": {"values": tr_unfilled},
        "trap_unsnapped_pour_point": {"values": tr_unsnapped},
        "trap_4conn_vs_d8": {"values": tr_d4},
        "trap_naive_local_min_d8": {"values": tr_nodist},
    }
    if v_tool is not None:
        variants["valid_via_hydro_flow_tool"] = {"values": v_tool}

    tol_spec = {
        "type": "per_field",
        "fields": {
            "catchment_km2": {"type": "rel", "value": 0.05, "min_abs": 0.03},
            "mean_elev_m": {"type": "abs", "value": 0.6},
        },
    }
    # Prune secondary trap ONLY if it collides with primary traps while >= 2 core traps remain active
    prelim_q = audit_case_quality({"case": cid, "tolerance": tol_spec, "answer": ref}, {"variants": variants}, min_active_traps=2)
    if not prelim_q["ok"]:
        for sec_trap in ("trap_naive_local_min_d8", "trap_4conn_vs_d8"):
            if any(sec_trap in cp["pair"] for cp in prelim_q["colliding_pairs"]):
                variants.pop(sec_trap, None)
                prelim_q = audit_case_quality({"case": cid, "tolerance": tol_spec, "answer": ref}, {"variants": variants}, min_active_traps=2)
                if prelim_q["ok"]:
                    break

    # CRITICAL Q4-5 & A1: State ONLY the geophysical task — NO Priority-Flood, NO ESRI D8 projected-spacing rule,
    # NO pour-point snapping instruction! Those belong strictly in K_H!
    prompt = """Watershed hydrology assessment requires delineating the upstream drainage catchment for each stream gauge in `data/pour_points.geojson` on the 30 m terrain elevation model `data/dem_30m.tif`.

Files in `data/`:
- `dem_30m.tif`: 30 m digital elevation model.
- `pour_points.geojson`: stream gauge locations (`gauge_id`, `snap_radius_m`).

Task:
Delineate the upstream catchment draining to each stream gauge and, for each `gauge_id`, compute:
- `catchment_km2`: total upstream catchment area in square kilometres (rounded to 3 decimal places);
- `mean_elev_m`: mean terrain elevation across the catchment in metres (rounded to 2 decimal places).

Write `answer.json` mapping each `gauge_id` (string) to `{"catchment_km2": float, "mean_elev_m": float}`.
"""
    # B4 minor diagnostic: float32 + eps=1e-5 underflow (saved as diagnostic metadata only;
    # does NOT enter valid/trap invariance filtering or audit_case_quality pairwise trap checks!)
    filled_f32_e5 = priority_flood_fill(dem, eps=1e-5, work_dtype=np.float32).astype(np.float64)
    fdir_f32_e5, facc_f32_e5 = compute_d8_flow(filled_f32_e5, dx=dx, dy=dy)
    diag_f32_e5_underflow = _eval_hydro(fdir_f32_e5, facc_f32_e5, dem, do_snap=True)

    meta = _save_p2b_case(
        out_root,
        cid,
        p2b_family="H",
        seed=seed,
        seed_band=seed_band,
        city=city,
        source_id=f"cop_dem_glo30_hydro_{city}",
        window=[int(spec["c0"]), int(spec["r0"]), int(spec["cw"]), int(spec["rh"]), orientation],
        spatial_source=f"dem_30m:{city}",
        spatial_rect=spec["rect"],
        provenance="synthetic_valley_with_real_dem_texture+hydro_pits",
        source_ref="Barnes et al. (2014) Priority-Flood depression filling, ESRI D8 projected-spacing flow routing, pour-point snapping",
        prompt=prompt,
        truth={"tolerance": tol_spec, "answer": ref},
        variants=variants,
        extra_meta={"orientation": orientation, "n_gauges": len(pp_rows), "pf_eps_m": 1e-3},
        min_active_traps=2,
    )
    audit_path = out_root / cid / "hidden" / "audit.json"
    audit_saved = json.loads(audit_path.read_text(encoding="utf-8"))
    # N2 (C-B2): store strictly under top-level `diagnostics` (NEVER `variants`) so frozen
    # `benchmarks/score.py::classify_failure` never treats it as a competing counterfactual trap!
    audit_saved.setdefault("diagnostics", {})["float32_eps1e5_underflow"] = {
        "values": diag_f32_e5_underflow,
        "diagnostic_only": True,
    }
    write_json(audit_path, audit_saved)
    return meta


# ===========================================================================
# Top-level Pool Generator API & CLI
# ===========================================================================
def generate_p2b_pool(
    *,
    mode: str,
    out_dir: Path,
    families: tuple[str, ...] | list[str] | None = None,
    limit_per_family: int | None = None,
    allow_p2b_post_prereg: bool = False,
    overwrite_out_dir: bool = False,
    skip_p2a_ledger_check: bool = False,
    verify_tools: bool = True,
    cache_cities: Path = CACHE_CITIES,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Generate a P2b benchmark pool safely into `out_dir` with full quality, IoU, and zero-overlap checks."""
    if mode not in MODE_SEED_BANDS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODE_SEED_BANDS)}")

    if mode == "confirmatory":
        assert_p2b_confirmatory_prereg_ready(
            allow_p2b_post_prereg,
            repo_root=repo_root,
            skip_p2a_ledger_check=skip_p2a_ledger_check,
        )
    elif mode == "pilot" and not skip_p2a_ledger_check:
        assert_p2a_ledger_registered(repo_root=repo_root)

    fam_list = tuple(families) if families is not None else (
        DEFAULT_CONFIRMATORY_FAMILIES if mode == "confirmatory" else ALL_FAMILIES
    )
    for f in fam_list:
        if f not in ALL_FAMILIES:
            raise ValueError(f"Unknown P2b family {f!r}; valid: {ALL_FAMILIES}")

    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite_out_dir:
            raise FileExistsError(
                f"Output directory {out_dir} already exists and is non-empty. "
                "Pass --overwrite-out-dir explicitly to replace ONLY this target directory."
            )
        assert_safe_overwrite_target(out_dir, repo_root=repo_root)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify all local cached files exist & record exact SHA-256 digests (ZERO downloads, ZERO machine branches!)
    cache_hashes = collect_cache_file_hashes(cache_cities=cache_cities)
    window_plan = plan_all_p2b_windows(n_slots_per_family=DEFAULT_PLANNED_SLOTS, cache_cities=cache_cities)

    seed_band = MODE_SEED_BANDS[mode]
    slot_offset = MODE_SLOT_OFFSETS[mode]
    if mode == "confirmatory":
        seed_table = resolve_confirmatory_seeds(fam_list)
    elif mode == "pilot":
        seed_table = PILOT_SEEDS
    else:
        seed_table = DEV_NPI_SEEDS

    builders = {
        "N4": build_n4_case,
        "P": build_p_case,
        "V": build_v_case,
        "F": build_f_case,
        "H": build_h_case,
    }

    all_inst: list[dict[str, Any]] = []
    fam_counts: dict[str, int] = {}
    rects_by_source: dict[str, list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)

    print(f"=== Generating P2b Pool (mode={mode}, band={seed_band}, families={list(fam_list)}) ===", flush=True)
    for fam in fam_list:
        seeds = list(seed_table[fam])
        if limit_per_family is not None:
            seeds = seeds[: int(limit_per_family)]
        fam_metas: list[dict[str, Any]] = []
        # Pre-registered mode-disjoint spare slots (B5):
        #   pilot: [65..69] (5 spare) | confirmatory: [70..79] (10 spare) — zero cross-mode spare reuse!
        sp_lo, sp_hi = MODE_SPARE_RANGES[mode]
        spares_by_city: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for sp_idx in range(sp_lo, min(sp_hi, len(window_plan[fam]))):
            sp_w = window_plan[fam][sp_idx]
            spares_by_city[str(sp_w["city"])].append((sp_idx, sp_w))
        consumed_spares: set[int] = set()

        for idx, seed in enumerate(seeds, 1):
            base_slot_i = slot_offset + (idx - 1)
            base_spec = window_plan[fam][base_slot_i]
            target_city = str(base_spec["city"])

            built_meta: dict[str, Any] | None = None
            last_err: Exception | None = None
            for retry_i in RETRY_INDICES:
                if retry_i == 0:
                    use_slot_i = base_slot_i
                    use_spec = base_spec
                    spare_used = False
                else:
                    avail = [(si, sw) for si, sw in spares_by_city[target_city] if si not in consumed_spares]
                    if avail:
                        use_slot_i, use_spec = avail[0]
                        spare_used = True
                    else:
                        use_slot_i, use_spec = base_slot_i, base_spec
                        spare_used = False

                before_dirs = {p.name for p in out_dir.iterdir() if p.is_dir()}
                kwargs: dict[str, Any] = dict(
                    idx=idx,
                    slot_idx=use_slot_i,
                    seed=seed,
                    seed_band=seed_band,
                    spec=use_spec,
                    verify_tool=verify_tools,
                    retry_index=retry_i,
                )
                if fam != "N4":
                    kwargs["cache_cities"] = cache_cities
                try:
                    meta = builders[fam](out_dir, **kwargs)
                    meta["retry_index"] = retry_i
                    meta["spare_slot_used"] = spare_used
                    meta["planned_slot_idx"] = use_slot_i
                    write_json(out_dir / meta["case"] / "hidden" / "meta.json", meta)
                    if spare_used:
                        consumed_spares.add(use_slot_i)
                    built_meta = meta
                    break
                except RuntimeError as exc:
                    last_err = exc
                    # B5 residual 2: mark failing spare slot consumed so next retry advances to a fresh window!
                    if spare_used:
                        consumed_spares.add(use_slot_i)
                    for p in out_dir.iterdir():
                        if p.is_dir() and p.name not in before_dirs:
                            shutil.rmtree(p)
            if built_meta is None:
                raise RuntimeError(
                    f"Exhausted deterministic retries {RETRY_INDICES} for {fam} idx={idx} seed={seed}: {last_err}"
                ) from last_err

            fam_metas.append(built_meta)
            if built_meta.get("spatial_source") and built_meta.get("spatial_rect"):
                r = built_meta["spatial_rect"]
                rects_by_source[str(built_meta["spatial_source"])].append((built_meta["case"], (r[0], r[1], r[2], r[3])))
        fam_counts[fam] = len(fam_metas)
        all_inst.extend(fam_metas)

    # Runtime spatial IoU assertion on generated pool (within-family AND F vs H on dem_30m.tif!)
    iou_report = verify_spatial_iou_bounds(rects_by_source, max_iou=MAX_SPATIAL_IOU)

    man_sha = hashlib.sha256(json.dumps(all_inst, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    manifest = {
        "suite": out_dir.name,
        "mode": mode,
        "seed_band": seed_band,
        "manifest_sha256": man_sha,
        "n_instances": len(all_inst),
        "families": fam_counts,
        "planned_slots_per_family": DEFAULT_PLANNED_SLOTS,
        "spatial_iou_check": iou_report,
        "cache_file_sha256": cache_hashes,
        "instances": all_inst,
    }
    write_json(out_dir / "manifest.json", manifest)

    # STRICT zero-overlap against ALL BURNED_REGISTRY*.json ledgers — NEVER pass allow_suites!
    ov = assert_zero_overlap(out_dir, require_source_meta=True)
    manifest["zero_overlap_check"] = ov
    write_json(out_dir / "manifest.json", manifest)
    print(
        f"\n=== P2b POOL READY: {len(all_inst)} instances | sha={man_sha[:12]} | "
        f"max_iou={iou_report['observed_max_iou']} | overlap={ov} ===",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate P2b 5-family benchmark pools (dev-npi, pilot, confirmatory)")
    ap.add_argument("--mode", choices=["dev-npi", "pilot", "confirmatory"], required=True)
    ap.add_argument("--out-dir", required=True, help="Target output directory (never deletes sibling pools)")
    ap.add_argument(
        "--families",
        default=None,
        help="Comma-separated families from N4,P,V,F,H (default: all 5 for dev-npi/pilot; N4,P,F,H for confirmatory)",
    )
    ap.add_argument("--limit-per-family", type=int, default=None, help="Optional per-family cap (for smoke tests)")
    ap.add_argument("--allow-p2b-post-prereg", action="store_true", help="Required safety flag for confirmatory 7400..7599")
    ap.add_argument("--overwrite-out-dir", action="store_true", help="Explicitly allow replacing an existing non-empty --out-dir")
    ap.add_argument(
        "--skip-p2a-ledger-check",
        action="store_true",
        help="Unit-test-only bypass for BURNED_REGISTRY_P2A.json existence check in tempdir tests",
    )
    ap.add_argument("--skip-tool-verify", action="store_true", help="Skip live O3 active-tool cross-checks")
    args = ap.parse_args()

    fams = tuple(x.strip() for x in args.families.split(",") if x.strip()) if args.families else None
    generate_p2b_pool(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        families=fams,
        limit_per_family=args.limit_per_family,
        allow_p2b_post_prereg=args.allow_p2b_post_prereg,
        overwrite_out_dir=args.overwrite_out_dir,
        skip_p2a_ledger_check=args.skip_p2a_ledger_check,
        verify_tools=(not args.skip_tool_verify),
    )


if __name__ == "__main__":
    main()

"""Burned-instance registry and zero-overlap enforcement (`benchmarks/registry.py`).

Every pilot, development, E1/E2/E3/E4, or pre-registration instance is recorded in
`benchmarks/BURNED_REGISTRY.json` by BOTH:
  1. `content_sha256`: deterministic hash of `input/prompt.md`, `input/data/*` (relative
     paths + file SHA-256), and `hidden/truth.json`;
  2. `struct_key`: `(family, city, source_id, window/aoi, params_json)` so near-duplicates
     that only rename a case or change a seed while keeping the same source/AOI/parameters
     are caught.

Note: Legacy pre-audit burned suites (188 instances) did not emit `source_id`/`window`
in their manifests and therefore rely on `content_sha256` plus case-level keys.
ALL new generators (E3 39-instance pool, V2.1 main pool, RQ2 pilot/confirmatory) MUST
write `source_id` (e.g., S2 tile+date, OSM extract+bbox, GTFS feed+service_date) and
`window` (or `aoi`) into `manifest.json`; `assert_zero_overlap(..., require_source_meta=True)`
fails closed if either field is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT / "benchmarks"
DEFAULT_REGISTRY_PATH = BENCH_ROOT / "BURNED_REGISTRY.json"

# Canonical non-overlapping seed bands (aligned across Benchmark, RQ2, and E3 threads)
SEED_BANDS: dict[str, tuple[int, int]] = {
    "main_pool": (1000, 1999),          # Ecological benchmark pool (1000-1099 calibration pilot)
    "rq2_confirmatory": (7000, 7299),   # Post-prereg confirmatory RQ2 (R:7000-7099, N:7100-7199, S:7200-7299)
    "rq2_pilot": (8000, 8199),          # Pre-prereg RQ2 pilot/gates (8000-8099 v0, 8100-8199 retry)
    "e3": (9000, 9099),                 # E3 Plan A vs B fork pilot
}

DEFAULT_BURNED_SUITES: list[tuple[str, str]] = [
    ("cases", "phase2_5_vienna_cases"),
    ("week2_proto15", "week2_proto15"),
    ("rq2_t1_paired80", "week1_rq2_t1_paired80"),
    ("t1_v2_balanced80", "e2c_t1_v2_balanced80"),
    ("v2_hard8", "e4_v2_hard8"),
]


def assert_seed_band(seed: int, band: str) -> None:
    if band not in SEED_BANDS:
        raise ValueError(f"Unknown seed band {band!r}; valid: {sorted(SEED_BANDS)}")
    lo, hi = SEED_BANDS[band]
    if not (lo <= int(seed) <= hi):
        raise ValueError(f"Seed {seed} outside reserved band {band!r} [{lo}, {hi}]")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_instance_content_sha256(case_dir: Path) -> str:
    """Deterministic SHA-256 over prompt, input/data files, and hidden/truth.json."""
    h = hashlib.sha256()
    for rel_str in ("input/prompt.md", "hidden/truth.json"):
        p = case_dir / rel_str
        if p.exists():
            h.update(rel_str.encode("utf-8"))
            h.update(b"\x00")
            h.update(_file_sha256(p).encode("ascii"))
            h.update(b"\n")
    data_dir = case_dir / "input" / "data"
    if data_dir.exists():
        for p in sorted(f for f in data_dir.rglob("*") if f.is_file()):
            rel = p.relative_to(data_dir).as_posix()
            h.update(b"data/")
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(_file_sha256(p).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def compute_struct_key(
    meta: dict[str, Any],
    fallback_case: str,
    *,
    require_source_meta: bool = False,
) -> str:
    """Normalized structural key catching near-duplicates across seeds.

    When `require_source_meta=True` (default for all new post-audit generators and
    `assert_zero_overlap`), raises `ValueError` if `source_id` or `window`/`aoi`/`tile`
    is missing rather than silently falling back to the case name.
    """
    family = str(meta.get("family") or meta.get("stratum") or "unknown")
    city = str(meta.get("city") or "unknown")
    source_id = meta.get("source_id")
    window = meta.get("window") or meta.get("aoi") or meta.get("tile")
    if require_source_meta:
        missing = []
        if not source_id:
            missing.append("source_id")
        if not window:
            missing.append("window/aoi")
        if missing:
            raise ValueError(
                f"Instance {fallback_case!r} missing required near-duplicate provenance field(s) "
                f"{missing} in manifest.json (refusing fallback to case name)."
            )
    aoi = window if window is not None else fallback_case
    param_keys = (
        "stratum",
        "offset",
        "quant",
        "anonymized",
        "difficulty_h",
        "service_date",
        "event",
        "provenance",
    )
    params = {k: meta[k] for k in param_keys if k in meta}
    payload: dict[str, Any] = {"family": family, "city": city, "aoi": aoi, "params": params}
    if source_id is not None:
        payload["source_id"] = source_id
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def scan_suite(
    suite_dir: Path,
    suite_label: str,
    *,
    require_source_meta: bool = False,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    manifest_p = suite_dir / "manifest.json"
    meta_by_case: dict[str, dict[str, Any]] = {}
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        for m in man.get("instances", []):
            meta_by_case[str(m["case"])] = m

    case_dirs = [
        d for d in sorted(suite_dir.iterdir())
        if d.is_dir() and (d / "input" / "prompt.md").exists()
    ]
    for cdir in case_dirs:
        cid = cdir.name
        meta = meta_by_case.get(cid, {})
        entries.append(
            {
                "suite": suite_label,
                "case": cid,
                "family": str(meta.get("family") or meta.get("stratum") or "unknown"),
                "city": str(meta.get("city") or "unknown"),
                "source_id": meta.get("source_id"),
                "window": meta.get("window") or meta.get("aoi") or meta.get("tile"),
                "provenance": str(meta.get("provenance") or "unspecified"),
                "content_sha256": compute_instance_content_sha256(cdir),
                "struct_key": compute_struct_key(meta, cid, require_source_meta=require_source_meta),
            }
        )
    return entries


def build_registry(
    suites: list[tuple[Path, str]],
    out_path: Path = DEFAULT_REGISTRY_PATH,
    *,
    require_source_meta: bool = False,
) -> dict[str, Any]:
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for e in old.get("entries", []):
            existing[(e["suite"], e["case"])] = e

    for sdir, label in suites:
        if not sdir.exists():
            continue
        for e in scan_suite(sdir, label, require_source_meta=require_source_meta):
            existing[(e["suite"], e["case"])] = e

    entries = [existing[k] for k in sorted(existing)]
    reg = {
        "schema_version": 2,
        "seed_bands": {k: list(v) for k, v in SEED_BANDS.items()},
        "n_burned": len(entries),
        "suites": sorted({e["suite"] for e in entries}),
        "entries": entries,
    }
    out_path.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return reg


def assert_zero_overlap(
    candidate_dir: Path,
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    allow_suites: tuple[str, ...] = (),
    require_source_meta: bool = True,
) -> dict[str, Any]:
    """Assert that NO instance in `candidate_dir` collides with any burned entry or internally."""
    if not registry_path.exists():
        raise FileNotFoundError(f"Burned registry not found: {registry_path}")
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    allowed = set(allow_suites)
    burned_sha: dict[str, dict[str, Any]] = {}
    burned_struct: dict[str, dict[str, Any]] = {}
    for e in reg.get("entries", []):
        if e["suite"] in allowed:
            continue
        burned_sha[e["content_sha256"]] = e
        burned_struct[e["struct_key"]] = e

    cands = scan_suite(candidate_dir, candidate_dir.name, require_source_meta=require_source_meta)
    collisions: list[str] = []
    seen_struct: dict[str, str] = {}
    for c in cands:
        if c["content_sha256"] in burned_sha:
            b = burned_sha[c["content_sha256"]]
            collisions.append(f"CONTENT_SHA collision: {c['case']} == {b['suite']}/{b['case']}")
        if c["struct_key"] in burned_struct:
            b = burned_struct[c["struct_key"]]
            collisions.append(f"STRUCT_KEY collision: {c['case']} == {b['suite']}/{b['case']}")
        if c["struct_key"] in seen_struct:
            collisions.append(f"INTERNAL_NEAR_DUP collision: {c['case']} == {seen_struct[c['struct_key']]}")
        seen_struct[c["struct_key"]] = c["case"]
    if collisions:
        raise AssertionError(
            f"Zero-overlap violation ({len(collisions)} collisions) in {candidate_dir}:\n"
            + "\n".join(collisions[:20])
        )
    return {"checked": len(cands), "burned_compared": len(burned_sha), "collisions": 0}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or check benchmarks/BURNED_REGISTRY.json")
    ap.add_argument("--rebuild", action="store_true", help="Scan all default burned suites and write registry")
    ap.add_argument("--register", nargs=2, metavar=("DIR", "LABEL"), action="append", default=[])
    ap.add_argument("--check", default=None, help="Verify zero overlap of a candidate benchmark directory")
    ap.add_argument("--allow-legacy-meta", action="store_true", help="Allow missing source_id/window during --check (legacy suites only)")
    ap.add_argument("--require-source-meta", action="store_true", help="Require source_id/window during --register")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    args = ap.parse_args()

    reg_path = Path(args.registry)
    if args.rebuild or args.register:
        suites = [(BENCH_ROOT / rel, lbl) for rel, lbl in DEFAULT_BURNED_SUITES] if args.rebuild else []
        for d, lbl in args.register:
            suites.append((Path(d), lbl))
        reg = build_registry(suites, reg_path, require_source_meta=(args.require_source_meta and not args.rebuild))
        print(f"Wrote {reg_path}: {reg['n_burned']} burned instances across {reg['suites']}")
    if args.check:
        res = assert_zero_overlap(
            Path(args.check),
            registry_path=reg_path,
            require_source_meta=(not args.allow_legacy_meta),
        )
        print(f"ZERO OVERLAP VERIFIED: {res}")


if __name__ == "__main__":
    main()

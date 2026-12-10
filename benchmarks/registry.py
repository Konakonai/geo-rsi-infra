"""Burned-instance registry and zero-overlap enforcement (`benchmarks/registry.py`).

Every pilot, development, E1/E2/E3/E4, or pre-registration instance is recorded in
`benchmarks/BURNED_REGISTRY.json` by BOTH:
  1. `content_sha256`: deterministic hash of `input/prompt.md`, `input/data/*` (relative
     paths + file SHA-256), and `hidden/truth.json`;
  2. `struct_key`: `(family, city, aoi_key, params_json)` so near-duplicates that only
     change a random seed or filename while keeping the same AOI/parameters are caught.

All post-preregistration confirmatory generators MUST call `assert_zero_overlap(...)`
and `assert_seed_band(...)` before emitting instances.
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
    "rq2_pilot": (8000, 8099),          # Pre-prereg RQ2 pilot/gates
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


def compute_struct_key(meta: dict[str, Any], fallback_case: str) -> str:
    """Normalized structural key catching near-duplicates across seeds."""
    family = str(meta.get("family") or meta.get("stratum") or "unknown")
    city = str(meta.get("city") or "unknown")
    aoi = meta.get("aoi") or meta.get("window") or meta.get("tile") or fallback_case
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
    return json.dumps(
        {"family": family, "city": city, "aoi": aoi, "params": params},
        sort_keys=True,
        ensure_ascii=False,
    )


def scan_suite(suite_dir: Path, suite_label: str) -> list[dict[str, Any]]:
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
                "provenance": str(meta.get("provenance") or "unspecified"),
                "content_sha256": compute_instance_content_sha256(cdir),
                "struct_key": compute_struct_key(meta, cid),
            }
        )
    return entries


def build_registry(
    suites: list[tuple[Path, str]],
    out_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        for e in old.get("entries", []):
            existing[(e["suite"], e["case"])] = e

    for sdir, label in suites:
        if not sdir.exists():
            continue
        for e in scan_suite(sdir, label):
            existing[(e["suite"], e["case"])] = e

    entries = [existing[k] for k in sorted(existing)]
    reg = {
        "schema_version": 1,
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
) -> dict[str, Any]:
    """Assert that NO instance in `candidate_dir` collides with any burned entry."""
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

    cands = scan_suite(candidate_dir, candidate_dir.name)
    collisions: list[str] = []
    for c in cands:
        if c["content_sha256"] in burned_sha:
            b = burned_sha[c["content_sha256"]]
            collisions.append(f"CONTENT_SHA collision: {c['case']} == {b['suite']}/{b['case']}")
        if c["struct_key"] in burned_struct:
            b = burned_struct[c["struct_key"]]
            collisions.append(f"STRUCT_KEY collision: {c['case']} == {b['suite']}/{b['case']}")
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
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    args = ap.parse_args()

    reg_path = Path(args.registry)
    if args.rebuild or args.register:
        suites = [(BENCH_ROOT / rel, lbl) for rel, lbl in DEFAULT_BURNED_SUITES] if args.rebuild else []
        for d, lbl in args.register:
            suites.append((Path(d), lbl))
        reg = build_registry(suites, reg_path)
        print(f"Wrote {reg_path}: {reg['n_burned']} burned instances across {reg['suites']}")
    if args.check:
        res = assert_zero_overlap(Path(args.check), registry_path=reg_path)
        print(f"ZERO OVERLAP VERIFIED: {res}")


if __name__ == "__main__":
    main()

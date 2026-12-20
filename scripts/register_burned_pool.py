#!/usr/bin/env python3
"""Standalone burned-pool registry builder & validator (`scripts/register_burned_pool.py`).

Generates a schema-v2 `benchmarks/BURNED_REGISTRY_*.json` ledger from a completed benchmark
suite directory (e.g., `benchmarks/rq2_p2a_confirmatory/` -> `benchmarks/BURNED_REGISTRY_P2A.json`),
preserving exact compatibility with:
  - `benchmarks/registry.py` (`load_registry`, `assert_zero_overlap`, `SEED_BANDS`)
  - `benchmarks/gen_p3_eval.py::assert_p2a_burned_ledger_ready`
  - `benchmarks/gen_p2b_families.py::assert_p2a_ledger_registered`

Key safety invariants:
  - Refuses to overwrite an existing `--out` ledger unless `--force` is passed.
  - `--dry-run` performs full scanning, metadata, seed, count, and multi-ledger zero-overlap
    verification in memory while writing ZERO files anywhere on disk.
  - Records explicit integer `seed` on every entry when present in `manifest.json` so downstream
    validators can verify seed coverage even without the pool's `manifest.json` on disk.
  - Enforces `require_source_meta=True` and checks zero overlap against all existing
    `BURNED_REGISTRY*.json` ledgers in `--bench-root` without `allow_suites`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.registry import (  # noqa: E402
    BENCH_ROOT,
    SEED_BANDS,
    assert_seed_band,
    assert_zero_overlap,
    discover_registry_paths,
    scan_suite,
)

_COUNT_PAIR_RE = re.compile(r"^([A-Za-z0-9_.-]+)\s*[=:]\s*(\d+)$")
_SEED_RANGE_RE = re.compile(r"^(\d+)\s*(?:\.\.|-)\s*(\d+)$")


def parse_expected_counts(spec: str) -> dict[str, int]:
    """Parse comma-separated `FAMILY=COUNT` (or `FAMILY:COUNT`) expectations."""
    items = [part.strip() for part in spec.split(",") if part.strip()]
    if not items:
        raise ValueError("Empty --expected-counts specification; expected e.g. 'RQ2_R=80,RQ2_R_oos=10'.")
    out: dict[str, int] = {}
    for item in items:
        m = _COUNT_PAIR_RE.match(item)
        if not m:
            raise ValueError(
                f"Malformed --expected-counts entry {item!r}; expected 'FAMILY=COUNT' or 'FAMILY:COUNT'."
            )
        fam, count = m.group(1), int(m.group(2))
        if fam in out:
            raise ValueError(f"Duplicate family {fam!r} in --expected-counts.")
        out[fam] = count
    return out


def parse_seed_range(spec: str) -> tuple[int, int]:
    """Parse inclusive seed range `LO..HI` or `LO-HI`."""
    m = _SEED_RANGE_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Malformed --expected-seed-range {spec!r}; expected e.g. '7300..7389'.")
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo > hi:
        raise ValueError(f"Invalid --expected-seed-range {spec!r}: lo ({lo}) > hi ({hi}).")
    return lo, hi


def _pool_content_digest(entries: list[dict[str, Any]]) -> str:
    """Compute canonical `<case> TAB <content_sha256>` pool digest matching `prereg/DEVIATIONS.md` §6.6."""
    lines = sorted(f"{e['case']}\t{e['content_sha256']}\n" for e in entries)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def build_burned_pool_ledger(
    suite_dir: Path,
    *,
    suite_name: str | None = None,
    expected_counts: dict[str, int] | None = None,
    expected_seed_range: tuple[int, int] | None = None,
    bench_root: Path = BENCH_ROOT,
    exclude_ledger_path: Path | None = None,
    require_source_meta: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scan `suite_dir`, validate invariants & zero-overlap, and return `(ledger_dict, summary)`."""
    suite_dir = Path(suite_dir)
    if not suite_dir.is_dir():
        raise FileNotFoundError(f"Suite directory not found: {suite_dir}")

    manifest_path = suite_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Required manifest.json not found in suite directory: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("instances"), list):
        raise ValueError(f"Malformed manifest.json in {suite_dir}: expected object with 'instances' list.")

    eff_suite_name = (suite_name or "").strip() or str(manifest.get("suite") or "").strip() or suite_dir.name
    if not eff_suite_name:
        raise ValueError("Unable to determine non-empty suite name.")

    manifest_instances: list[dict[str, Any]] = manifest["instances"]
    manifest_cases: list[str] = [str(m["case"]) for m in manifest_instances if isinstance(m, dict) and "case" in m]
    if len(manifest_cases) != len(manifest_instances):
        raise ValueError(f"Manifest {manifest_path} contains instance(s) without a 'case' field.")
    if len(set(manifest_cases)) != len(manifest_cases):
        raise ValueError(f"Manifest {manifest_path} contains duplicate case names.")

    seed_by_case: dict[str, int] = {}
    for inst in manifest_instances:
        if "seed" in inst and inst["seed"] is not None:
            seed_by_case[str(inst["case"])] = int(inst["seed"])

    scanned = scan_suite(suite_dir, eff_suite_name, require_source_meta=require_source_meta)
    if not scanned:
        raise ValueError(f"No valid case directories with input/prompt.md found in {suite_dir}.")

    scanned_cases = {e["case"] for e in scanned}
    expected_case_set = set(manifest_cases)
    if scanned_cases != expected_case_set:
        missing = sorted(expected_case_set - scanned_cases)[:5]
        extra = sorted(scanned_cases - expected_case_set)[:5]
        raise ValueError(
            f"Suite directory cases do not match manifest.json (missing={missing}, extra={extra})."
        )

    entries: list[dict[str, Any]] = []
    seen_cases: set[str] = set()
    seen_sha: dict[str, str] = {}
    seen_struct: dict[str, str] = {}
    seed_band = str(manifest.get("seed_band") or "").strip()

    for raw in sorted(scanned, key=lambda e: (str(e["suite"]), str(e["case"]))):
        entry = dict(raw)
        cid = str(entry["case"])
        if cid in seen_cases:
            raise ValueError(f"Duplicate case in scanned suite: {cid}")
        seen_cases.add(cid)

        csha = str(entry["content_sha256"])
        if csha in seen_sha:
            raise ValueError(f"Internal content_sha256 collision: {cid} == {seen_sha[csha]}")
        seen_sha[csha] = cid

        skey = str(entry["struct_key"])
        if skey in seen_struct:
            raise ValueError(f"Internal struct_key collision: {cid} == {seen_struct[skey]}")
        seen_struct[skey] = cid

        if cid in seed_by_case:
            seed_val = seed_by_case[cid]
            if seed_band and seed_band in SEED_BANDS:
                assert_seed_band(seed_val, seed_band)
            entry["seed"] = seed_val

        entries.append(entry)

    family_counts = dict(sorted(Counter(str(e["family"]) for e in entries).items()))
    city_counts = dict(sorted(Counter(str(e["city"]) for e in entries).items()))

    if expected_counts is not None and family_counts != expected_counts:
        raise ValueError(
            f"Observed family counts {family_counts} do not match --expected-counts {expected_counts}."
        )

    explicit_seeds = [int(e["seed"]) for e in entries if "seed" in e and e["seed"] is not None]
    seed_min = min(explicit_seeds) if explicit_seeds else None
    seed_max = max(explicit_seeds) if explicit_seeds else None
    seeds_unique = len(set(explicit_seeds)) == len(explicit_seeds)
    seeds_contiguous = bool(
        explicit_seeds
        and len(explicit_seeds) == len(entries)
        and seeds_unique
        and seed_min is not None
        and seed_max is not None
        and (seed_max - seed_min + 1 == len(explicit_seeds))
    )

    if expected_seed_range is not None:
        lo, hi = expected_seed_range
        want_seeds = set(range(lo, hi + 1))
        if len(explicit_seeds) != len(entries):
            raise ValueError(
                f"Missing explicit seed on {len(entries) - len(explicit_seeds)}/{len(entries)} entries."
            )
        if not seeds_unique:
            raise ValueError("Duplicate seeds detected in suite entries.")
        got_seeds = set(explicit_seeds)
        if got_seeds != want_seeds:
            raise ValueError(
                f"Suite seeds do not match expected range {lo}..{hi} "
                f"(missing={sorted(want_seeds - got_seeds)[:5]}, extra={sorted(got_seeds - want_seeds)[:5]})."
            )

    existing_ledgers = discover_registry_paths(bench_root)
    if exclude_ledger_path is not None:
        excl = exclude_ledger_path.resolve()
        existing_ledgers = [p for p in existing_ledgers if p.resolve() != excl]

    if existing_ledgers:
        overlap_check = assert_zero_overlap(
            suite_dir,
            registry_path=existing_ledgers,
            allow_suites=(),
            require_source_meta=require_source_meta,
        )
    else:
        overlap_check = {
            "checked": len(entries),
            "burned_compared": 0,
            "ledgers_checked": 0,
            "collisions": 0,
        }

    ledger: dict[str, Any] = {
        "schema_version": 2,
        "seed_bands": {k: list(v) for k, v in SEED_BANDS.items()},
        "n_burned": len(entries),
        "suites": sorted({str(e["suite"]) for e in entries}),
        "entries": entries,
    }

    payload_bytes = (json.dumps(ledger, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    summary: dict[str, Any] = {
        "suite_dir": str(suite_dir),
        "suite_name": eff_suite_name,
        "schema_version": ledger["schema_version"],
        "n_entries": len(entries),
        "family_counts": family_counts,
        "city_counts": city_counts,
        "seeds_present": len(explicit_seeds),
        "seed_min": seed_min,
        "seed_max": seed_max,
        "seeds_unique": seeds_unique,
        "seeds_contiguous": seeds_contiguous,
        "overlap_check": overlap_check,
        "existing_ledgers": [str(p) for p in existing_ledgers],
        "ledger_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "pool_content_digest": _pool_content_digest(entries),
    }
    return ledger, summary


def register_burned_pool(
    suite_dir: Path,
    out_path: Path,
    *,
    suite_name: str | None = None,
    expected_counts: dict[str, int] | None = None,
    expected_seed_range: tuple[int, int] | None = None,
    bench_root: Path = BENCH_ROOT,
    dry_run: bool = False,
    force: bool = False,
    require_source_meta: bool = True,
) -> dict[str, Any]:
    """Build, validate, and optionally atomically write a burned-pool ledger JSON."""
    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"REFUSED: target ledger already exists ({out_path}); pass --force to overwrite."
        )

    ledger, summary = build_burned_pool_ledger(
        suite_dir,
        suite_name=suite_name,
        expected_counts=expected_counts,
        expected_seed_range=expected_seed_range,
        bench_root=bench_root,
        exclude_ledger_path=(out_path if force else None),
        require_source_meta=require_source_meta,
    )

    if not dry_run:
        payload = json.dumps(ledger, indent=2, ensure_ascii=False) + "\n"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            dir=str(out_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, out_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    return {
        **summary,
        "out_path": str(out_path),
        "dry_run": dry_run,
        "written": not dry_run,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and validate a schema-v2 burned-pool registry ledger from a benchmark suite."
    )
    parser.add_argument(
        "--suite-dir",
        required=True,
        help="Benchmark suite directory containing manifest.json and case folders.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Target burned ledger JSON path (e.g. benchmarks/BURNED_REGISTRY_P2A.json).",
    )
    parser.add_argument(
        "--suite-name",
        default=None,
        help="Optional suite label override (defaults to manifest.json['suite'] or suite directory name).",
    )
    parser.add_argument(
        "--expected-counts",
        default=None,
        help="Optional exact family counts check, e.g. 'RQ2_R=80,RQ2_R_oos=10'.",
    )
    parser.add_argument(
        "--expected-seed-range",
        default=None,
        help="Optional exact inclusive seed range check, e.g. '7300..7389'.",
    )
    parser.add_argument(
        "--bench-root",
        default=str(BENCH_ROOT),
        help="Directory holding existing BURNED_REGISTRY*.json ledgers for zero-overlap checks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all schema, seed, count, and overlap checks without writing any file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing --out ledger file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON summary to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        exp_counts = parse_expected_counts(args.expected_counts) if args.expected_counts else None
        exp_seeds = parse_seed_range(args.expected_seed_range) if args.expected_seed_range else None
        result = register_burned_pool(
            suite_dir=Path(args.suite_dir),
            out_path=Path(args.out),
            suite_name=args.suite_name,
            expected_counts=exp_counts,
            expected_seed_range=exp_seeds,
            bench_root=Path(args.bench_root),
            dry_run=bool(args.dry_run),
            force=bool(args.force),
        )
    except (AssertionError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        mode = "DRY-RUN (no files written)" if result["dry_run"] else f"WROTE {result['out_path']}"
        ov = result["overlap_check"]
        seed_desc = (
            f"{result['seed_min']}..{result['seed_max']} "
            f"({result['seeds_present']}/{result['n_entries']}, contiguous={result['seeds_contiguous']})"
            if result["seeds_present"]
            else "none"
        )
        print(
            f"{mode}\n"
            f"  suite:       {result['suite_name']} (schema v{result['schema_version']})\n"
            f"  entries:     {result['n_entries']} | families={result['family_counts']}\n"
            f"  seeds:       {seed_desc}\n"
            f"  overlap:     {ov['collisions']} collisions vs {ov['burned_compared']} burned entries "
            f"across {ov['ledgers_checked']} ledgers\n"
            f"  ledger_sha:  {result['ledger_sha256']}\n"
            f"  pool_digest: {result['pool_content_digest']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

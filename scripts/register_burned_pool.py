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
from collections.abc import Sequence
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
    """Parse a single inclusive seed span `LO..HI` or `LO-HI`."""
    m = _SEED_RANGE_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Malformed --expected-seed-range {spec!r}; expected e.g. '7300..7389'.")
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo > hi:
        raise ValueError(f"Invalid --expected-seed-range {spec!r}: lo ({lo}) > hi ({hi}).")
    return lo, hi


def parse_seed_ranges(spec: str) -> list[tuple[int, int]]:
    """Parse one or more comma-separated inclusive seed spans `LO..HI[,LO2..HI2,...]`."""
    raw_parts = [p.strip() for p in spec.split(",")]
    if not raw_parts or any(not p for p in raw_parts):
        raise ValueError(
            f"Malformed --expected-seed-range {spec!r}; expected 'LO..HI' or comma-separated 'LO..HI,LO2..HI2'."
        )
    return [parse_seed_range(p) for p in raw_parts]


def _normalize_expected_seed_range(
    expected_seed_range: tuple[int, int] | Sequence[tuple[int, int]] | set[int] | str,
) -> tuple[set[int], str]:
    """Normalize a single `(lo, hi)` tuple, list of spans, set of ints, or comma-separated spec string."""
    if isinstance(expected_seed_range, str):
        spans = parse_seed_ranges(expected_seed_range)
    elif isinstance(expected_seed_range, set):
        if not expected_seed_range:
            raise ValueError("Empty expected_seed_range set.")
        want = {int(s) for s in expected_seed_range}
        return want, f"{min(want)}..{max(want)} ({len(want)} seeds)"
    elif (
        isinstance(expected_seed_range, tuple)
        and len(expected_seed_range) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in expected_seed_range)
    ):
        lo, hi = int(expected_seed_range[0]), int(expected_seed_range[1])
        if lo > hi:
            raise ValueError(f"Invalid expected_seed_range ({lo}, {hi}): lo > hi.")
        spans = [(lo, hi)]
    else:
        spans = []
        for item in expected_seed_range:
            if (
                not isinstance(item, (tuple, list))
                or len(item) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in item)
            ):
                raise ValueError(f"Invalid seed span {item!r} in expected_seed_range.")
            lo, hi = int(item[0]), int(item[1])
            if lo > hi:
                raise ValueError(f"Invalid seed span ({lo}, {hi}): lo > hi.")
            spans.append((lo, hi))
        if not spans:
            raise ValueError("Empty expected_seed_range sequence.")

    want_seeds: set[int] = set()
    for lo, hi in spans:
        want_seeds.update(range(lo, hi + 1))
    label = ",".join(f"{lo}..{hi}" for lo, hi in spans)
    return want_seeds, label


def _parse_suite_dir_cli_arg(raw: str) -> tuple[Path, str | None]:
    """Parse CLI `--suite-dir <DIR>` or `--suite-dir <DIR>=<SUITE_NAME>`."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty --suite-dir argument.")
    p = Path(s)
    if not p.is_dir() and "=" in s:
        dir_part, name_part = s.rsplit("=", 1)
        dir_part = dir_part.strip()
        name_part = name_part.strip()
        if not dir_part or not name_part:
            raise ValueError(f"Malformed --suite-dir {raw!r}; expected '<DIR>' or '<DIR>=<SUITE_NAME>'.")
        return Path(dir_part), name_part
    return p, None


def _normalize_suite_inputs(
    suite_dir: Path | str | Sequence[Path | str | tuple[Path | str, str | None]],
    suite_name: str | Sequence[str | None] | None = None,
) -> list[tuple[Path, str | None]]:
    """Normalize single-suite or multi-suite Python/CLI inputs into `[(Path, explicit_name_or_None), ...]`."""
    items: list[tuple[Path, str | None]] = []
    if isinstance(suite_dir, (Path, str)):
        items.append((Path(suite_dir), None))
    elif isinstance(suite_dir, Sequence):
        if not suite_dir:
            raise ValueError("At least one suite_dir is required.")
        for elem in suite_dir:
            if isinstance(elem, (Path, str)):
                items.append((Path(elem), None))
            elif isinstance(elem, tuple) and len(elem) == 2 and isinstance(elem[0], (Path, str)):
                explicit = (elem[1] or "").strip() or None if isinstance(elem[1], str) else None
                items.append((Path(elem[0]), explicit))
            else:
                raise ValueError(f"Unsupported suite_dir entry: {elem!r}")
    else:
        raise ValueError(f"Unsupported suite_dir type: {type(suite_dir).__name__}")

    names_list: list[str | None]
    if suite_name is None:
        names_list = []
    elif isinstance(suite_name, str):
        names_list = [suite_name]
    elif isinstance(suite_name, Sequence):
        names_list = list(suite_name)
    else:
        raise ValueError(f"Unsupported suite_name type: {type(suite_name).__name__}")

    if len(names_list) not in (0, len(items)):
        raise ValueError(
            f"Number of --suite-name values ({len(names_list)}) must be 0 or match "
            f"number of --suite-dir values ({len(items)})."
        )

    out: list[tuple[Path, str | None]] = []
    for idx, (sd, inline_name) in enumerate(items):
        cli_name = (names_list[idx] or "").strip() or None if names_list else None
        if inline_name and cli_name and inline_name != cli_name:
            raise ValueError(
                f"Conflicting suite names for {sd}: inline {inline_name!r} != --suite-name {cli_name!r}."
            )
        out.append((sd, cli_name or inline_name))
    return out


def _pool_content_digest(entries: list[dict[str, Any]]) -> str:
    """Compute canonical `<case> TAB <content_sha256>` pool digest matching `prereg/DEVIATIONS.md` §6.6."""
    lines = sorted(f"{e['case']}\t{e['content_sha256']}\n" for e in entries)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def build_burned_pool_ledger(
    suite_dir: Path | str | Sequence[Path | str | tuple[Path | str, str | None]],
    *,
    suite_name: str | Sequence[str | None] | None = None,
    expected_count: int | None = None,
    expected_counts: dict[str, int] | None = None,
    expected_seed_range: tuple[int, int] | Sequence[tuple[int, int]] | set[int] | str | None = None,
    bench_root: Path = BENCH_ROOT,
    exclude_ledger_path: Path | None = None,
    require_source_meta: bool = True,
    allow_unbanded: bool = False,
    allow_empty_bench_root: bool = False,
    allow_shared_seeds: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scan one or more suite directories, validate invariants & zero-overlap, and return `(ledger_dict, summary)`."""
    normalized_inputs = _normalize_suite_inputs(suite_dir, suite_name)

    entries: list[dict[str, Any]] = []
    eff_names: list[str] = []
    seen_suite_names: set[str] = set()
    observed_bands: set[str] = set()
    seen_suite_cases: set[tuple[str, str]] = set()
    seen_suite_fam_seed: dict[tuple[str, str, int], str] = {}
    seen_sha: dict[str, str] = {}
    seen_struct: dict[str, str] = {}

    for sd, explicit_name in normalized_inputs:
        if not sd.is_dir():
            raise FileNotFoundError(f"Suite directory not found: {sd}")

        manifest_path = sd / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Required manifest.json not found in suite directory: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("instances"), list):
            raise ValueError(f"Malformed manifest.json in {sd}: expected object with 'instances' list.")

        eff_suite_name = (explicit_name or "").strip() or str(manifest.get("suite") or "").strip() or sd.name
        if not eff_suite_name:
            raise ValueError(f"Unable to determine non-empty suite name for {sd}.")
        if eff_suite_name in seen_suite_names:
            raise ValueError(f"Duplicate resolved suite_name {eff_suite_name!r} across input --suite-dir entries.")
        seen_suite_names.add(eff_suite_name)
        eff_names.append(eff_suite_name)

        seed_band = str(manifest.get("seed_band") or "").strip()
        if not seed_band or seed_band not in SEED_BANDS:
            if not allow_unbanded:
                raise ValueError(
                    f"Missing or unknown manifest['seed_band']={seed_band!r} in {manifest_path}; "
                    f"valid bands: {sorted(SEED_BANDS)} (pass --allow-unbanded to override)."
                )
        else:
            observed_bands.add(seed_band)

        manifest_instances: list[dict[str, Any]] = manifest["instances"]
        manifest_cases: list[str] = [str(m["case"]) for m in manifest_instances if isinstance(m, dict) and "case" in m]
        if len(manifest_cases) != len(manifest_instances):
            raise ValueError(f"Manifest {manifest_path} contains instance(s) without a 'case' field.")
        if len(set(manifest_cases)) != len(manifest_cases):
            raise ValueError(f"Manifest {manifest_path} contains duplicate case names.")

        seed_by_case: dict[str, int] = {}
        for inst in manifest_instances:
            cid = str(inst["case"])
            raw_seed = inst.get("seed")
            if raw_seed is None or isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
                raise ValueError(
                    f"Manifest {manifest_path} instance {cid!r} missing required integer 'seed' "
                    f"(got {raw_seed!r})."
                )
            if seed_band in SEED_BANDS:
                assert_seed_band(raw_seed, seed_band)
            seed_by_case[cid] = raw_seed

        scanned = scan_suite(sd, eff_suite_name, require_source_meta=require_source_meta)
        if not scanned:
            raise ValueError(f"No valid case directories with input/prompt.md found in {sd}.")

        scanned_cases = {e["case"] for e in scanned}
        expected_case_set = set(manifest_cases)
        if scanned_cases != expected_case_set:
            missing = sorted(expected_case_set - scanned_cases)[:5]
            extra = sorted(scanned_cases - expected_case_set)[:5]
            raise ValueError(
                f"Suite directory cases in {sd} do not match manifest.json (missing={missing}, extra={extra})."
            )

        for raw in sorted(scanned, key=lambda e: (str(e["suite"]), str(e["case"]))):
            entry = dict(raw)
            sname = str(entry["suite"])
            cid = str(entry["case"])
            ref_label = f"{sname}/{cid}"

            sc_key = (sname, cid)
            if sc_key in seen_suite_cases:
                raise ValueError(f"Duplicate (suite, case) entry: {sc_key}")
            seen_suite_cases.add(sc_key)

            seed_val = seed_by_case[cid]
            entry["seed"] = seed_val

            sfs_key = (sname, str(entry["family"]), seed_val)
            if sfs_key in seen_suite_fam_seed:
                raise ValueError(
                    f"Duplicate (suite, family, seed) collision: {ref_label} == {seen_suite_fam_seed[sfs_key]} "
                    f"on {sfs_key}"
                )
            seen_suite_fam_seed[sfs_key] = ref_label

            csha = str(entry["content_sha256"])
            if csha in seen_sha:
                raise ValueError(f"content_sha256 collision across merged entries: {ref_label} == {seen_sha[csha]}")
            seen_sha[csha] = ref_label

            skey = str(entry["struct_key"])
            if skey in seen_struct:
                raise ValueError(f"struct_key collision across merged entries: {ref_label} == {seen_struct[skey]}")
            seen_struct[skey] = ref_label

            entries.append(entry)

    entries.sort(key=lambda e: (str(e["suite"]), str(e["case"])))
    family_counts = dict(sorted(Counter(str(e["family"]) for e in entries).items()))
    city_counts = dict(sorted(Counter(str(e["city"]) for e in entries).items()))

    if expected_count is not None and len(entries) != expected_count:
        raise ValueError(
            f"Observed total entry count {len(entries)} does not match --expected-count {expected_count}."
        )

    if expected_counts is not None and family_counts != expected_counts:
        raise ValueError(
            f"Observed family counts {family_counts} do not match --expected-counts {expected_counts}."
        )

    explicit_seeds = [int(e["seed"]) for e in entries if "seed" in e and e["seed"] is not None]
    distinct_seeds = set(explicit_seeds)
    seed_min = min(explicit_seeds) if explicit_seeds else None
    seed_max = max(explicit_seeds) if explicit_seeds else None
    seeds_unique = len(distinct_seeds) == len(explicit_seeds)
    seeds_contiguous = bool(
        explicit_seeds
        and len(explicit_seeds) == len(entries)
        and seeds_unique
        and seed_min is not None
        and seed_max is not None
        and (seed_max - seed_min + 1 == len(explicit_seeds))
    )

    if not seeds_unique and not allow_shared_seeds:
        raise ValueError(
            f"Duplicate seeds detected across entries ({len(explicit_seeds)} entries, "
            f"{len(distinct_seeds)} distinct seeds); pass --allow-shared-seeds if intentional."
        )

    if expected_seed_range is not None:
        want_seeds, range_label = _normalize_expected_seed_range(expected_seed_range)
        if len(explicit_seeds) != len(entries):
            raise ValueError(
                f"Missing explicit seed on {len(entries) - len(explicit_seeds)}/{len(entries)} entries."
            )
        if distinct_seeds != want_seeds:
            raise ValueError(
                f"Suite seeds do not match expected range {range_label} "
                f"(missing={sorted(want_seeds - distinct_seeds)[:5]}, extra={sorted(distinct_seeds - want_seeds)[:5]})."
            )
        if not allow_shared_seeds and len(explicit_seeds) != len(want_seeds):
            raise ValueError(
                f"Expected {len(want_seeds)} unique seeds matching {range_label}, got {len(explicit_seeds)} entries "
                "(pass --allow-shared-seeds if cross-family shared seeds are intentional)."
            )

    existing_ledgers = discover_registry_paths(bench_root)
    if exclude_ledger_path is not None:
        excl = exclude_ledger_path.resolve()
        existing_ledgers = [p for p in existing_ledgers if p.resolve() != excl]

    if not existing_ledgers and not allow_empty_bench_root:
        raise FileNotFoundError(
            f"REFUSED: no existing BURNED_REGISTRY*.json ledgers found in --bench-root={bench_root}; "
            "pass --allow-empty-bench-root explicitly only for isolated initialization/tests."
        )

    if existing_ledgers:
        total_checked = 0
        burned_compared = 0
        for sd, _ in normalized_inputs:
            ov = assert_zero_overlap(
                sd,
                registry_path=existing_ledgers,
                allow_suites=(),
                require_source_meta=require_source_meta,
            )
            total_checked += int(ov["checked"])
            burned_compared = int(ov["burned_compared"])
        overlap_check = {
            "checked": total_checked,
            "burned_compared": burned_compared,
            "ledgers_checked": len(existing_ledgers),
            "collisions": 0,
        }
    else:
        overlap_check = {
            "checked": len(entries),
            "burned_compared": 0,
            "ledgers_checked": 0,
            "collisions": 0,
        }

    sorted_bands = sorted(observed_bands)
    combined_suite_label = eff_names[0] if len(eff_names) == 1 else "+".join(eff_names)
    ledger: dict[str, Any] = {
        "schema_version": 2,
        "suite": combined_suite_label,
        "suites": eff_names,
        "seed_bands": sorted_bands,
        "n_burned": len(entries),
        "entries": entries,
    }

    payload_bytes = (json.dumps(ledger, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    summary: dict[str, Any] = {
        "suite_dir": str(normalized_inputs[0][0]) if len(normalized_inputs) == 1 else ",".join(str(sd) for sd, _ in normalized_inputs),
        "suite_dirs": [str(sd) for sd, _ in normalized_inputs],
        "suite_name": combined_suite_label,
        "suites": eff_names,
        "seed_bands": sorted_bands,
        "schema_version": ledger["schema_version"],
        "n_entries": len(entries),
        "family_counts": family_counts,
        "city_counts": city_counts,
        "seeds_present": len(explicit_seeds),
        "seeds_distinct": len(distinct_seeds),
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
    suite_dir: Path | str | Sequence[Path | str | tuple[Path | str, str | None]],
    out_path: Path,
    *,
    suite_name: str | Sequence[str | None] | None = None,
    expected_count: int | None = None,
    expected_counts: dict[str, int] | None = None,
    expected_seed_range: tuple[int, int] | Sequence[tuple[int, int]] | set[int] | str | None = None,
    bench_root: Path = BENCH_ROOT,
    dry_run: bool = False,
    force: bool = False,
    require_source_meta: bool = True,
    allow_unbanded: bool = False,
    allow_empty_bench_root: bool = False,
    allow_shared_seeds: bool = False,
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
        expected_count=expected_count,
        expected_counts=expected_counts,
        expected_seed_range=expected_seed_range,
        bench_root=bench_root,
        exclude_ledger_path=(out_path if force else None),
        require_source_meta=require_source_meta,
        allow_unbanded=allow_unbanded,
        allow_empty_bench_root=allow_empty_bench_root,
        allow_shared_seeds=allow_shared_seeds,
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
        description="Build and validate a schema-v2 burned-pool registry ledger from one or more benchmark suites."
    )
    parser.add_argument(
        "--suite-dir",
        action="append",
        required=True,
        help="Benchmark suite directory (`<DIR>` or `<DIR>=<SUITE_NAME>`). Repeatable for multi-suite ledgers.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Target burned ledger JSON path (e.g. benchmarks/BURNED_REGISTRY_P2A.json).",
    )
    parser.add_argument(
        "--suite-name",
        action="append",
        default=None,
        help="Optional repeatable suite label override (0 or len(--suite-dir) values; defaults to manifest['suite']).",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Optional exact total entry count across all input suites (e.g. 75).",
    )
    parser.add_argument(
        "--expected-counts",
        default=None,
        help="Optional exact family counts check, e.g. 'RQ2_R=80,RQ2_R_oos=10'.",
    )
    parser.add_argument(
        "--expected-seed-range",
        default=None,
        help="Optional exact inclusive seed range(s) check, e.g. '7300..7389' or '8200..8211,8390..8399'.",
    )
    parser.add_argument(
        "--bench-root",
        default=str(BENCH_ROOT),
        help="Directory holding existing BURNED_REGISTRY*.json ledgers for zero-overlap checks.",
    )
    parser.add_argument(
        "--allow-unbanded",
        action="store_true",
        help="Allow suites with missing or unknown manifest['seed_band'] (default: fail closed).",
    )
    parser.add_argument(
        "--allow-empty-bench-root",
        action="store_true",
        help="Allow registering when --bench-root has no prior BURNED_REGISTRY*.json ledgers (isolated tests only).",
    )
    parser.add_argument(
        "--allow-shared-seeds",
        action="store_true",
        help="Allow shared seed integers across distinct families (e.g. P2b dev-npi + pilot combined ledger).",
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
        parsed_dirs = [_parse_suite_dir_cli_arg(s) for s in args.suite_dir]
        exp_counts = parse_expected_counts(args.expected_counts) if args.expected_counts else None
        exp_seeds = parse_seed_ranges(args.expected_seed_range) if args.expected_seed_range else None
        result = register_burned_pool(
            suite_dir=parsed_dirs,
            out_path=Path(args.out),
            suite_name=args.suite_name,
            expected_count=args.expected_count,
            expected_counts=exp_counts,
            expected_seed_range=exp_seeds,
            bench_root=Path(args.bench_root),
            dry_run=bool(args.dry_run),
            force=bool(args.force),
            allow_unbanded=bool(args.allow_unbanded),
            allow_empty_bench_root=bool(args.allow_empty_bench_root),
            allow_shared_seeds=bool(args.allow_shared_seeds),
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

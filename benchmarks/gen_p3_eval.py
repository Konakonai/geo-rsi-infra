#!/usr/bin/env python3
"""Standalone P3 Author & Self-Compilation Ladder Benchmark Generator (`benchmarks/gen_p3_eval.py`).

Read-only wrapper over `benchmarks/gen_rq2_rns.py` builders (ZERO edits to `gen_rq2_rns.py` or
any Study-1 / P2a frozen file):
  - `--mode eval`: 120 sealed evaluation instances in reserved seed band `p3_eval` (`7700..7819`):
      * Family R (`7700..7739`): 40 instances (`10 h1 / 15 h2 / 15 h3`), exact `10/10/10/10` per city
      * Family N (`7740..7779`): 40 instances (`16 h1 / 24 h2`), exact `10/10/10/10` per city,
        with explicit legal motor-vehicle `access`/`highway`/`oneway` convention appended (`Q3-4`)
      * Family S (`7780..7819`): 40 instances (`10 h1 / 14 h2 / 16 h3`), exact `10/10/10/10` per city,
        disjoint IANA DST year band `2043..2050`
    STRICTLY fail-closed behind `--allow-p3-post-plan`, verified `refs/tags/p3-plan-v1`, clean P3
    code tree, `assert_seed_band(..., "p3_eval")`, and multi-ledger `assert_zero_overlap`.
  - `--mode author-dev`: 18 authoring material instances (6 per family) in `p2_pilot` (`8360..8377`):
      * Family R (`8360..8365`): 6 instances (`2 h1 / 2 h2 / 2 h3`)
      * Family N (`8366..8371`): 6 instances (`2 h1 / 4 h2`) with IDENTICAL explicit legal
        motor-vehicle `access`/`highway`/`oneway` convention (`Q3-4` train/eval parity)
      * Family S (`8372..8377`): 6 instances (`2 h1 / 2 h2 / 2 h3`), disjoint year band `2051..2054`
    Verified against `assert_seed_band(..., "p2_pilot")` and multi-ledger `assert_zero_overlap`.

Anti-collision invariant (`Q3-11`):
  Modifying Family-N `input/prompt.md` changes `content_sha256` and MUST NEVER alter or mask
  `compute_struct_key(...)`. `verify_n_prompt_preserves_struct_key` asserts byte-identical
  `struct_key` before and after appending `P3_N_ACCESS_CONVENTION_BLOCK`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.registry import (  # noqa: E402
    assert_seed_band,
    assert_zero_overlap,
    compute_struct_key,
)

CITIES: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")

# Explicit legal motor-vehicle convention appended identically to BOTH the 6 N authoring
# examples (8366..8371) and all 40 P3 N eval prompts (7740..7779) per Q3-4.
P3_N_ACCESS_CONVENTION_BLOCK = """
Legal Motor-Vehicle Routing Convention (authoritative for this dataset):
- Keep only drivable OSM `highway` classes: `motorway`, `trunk`, `primary`, `secondary`, `tertiary`, `unclassified`, `residential`, `living_street`, `service`, and their `_link` variants; exclude non-drivable classes (`footway`, `path`, `cycleway`, `steps`, `pedestrian`, `track`, `bridleway`, `corridor`, `platform`, `construction`, `proposed`, `busway`, `elevator`, `raceway`).
- Exclude ways where `access`, `motor_vehicle`, or `motorcar` is in `{no, private, military, customers}` (i.e., require `access not in {no, private, military, customers}` and likewise for `motor_vehicle`/`motorcar`).
- Directionality: `oneway` in `{yes, true, 1}` allows travel only along the digitised vertex order; `oneway` in `{-1, reverse}` allows travel only against it; `oneway=no` allows both directions; `junction` in `{roundabout, circular}` implies forward-only one-way travel unless `oneway=no`.
""".strip()

# Exact seed and stratum specifications
P3_EVAL_SPECS: dict[str, Any] = {
    "seed_band": "p3_eval",
    "r_seeds": list(range(7700, 7740)),
    "n_seeds": list(range(7740, 7780)),
    "s_seeds": list(range(7780, 7820)),
    "r_hs": [1] * 10 + [2] * 15 + [3] * 15,
    "n_hs": [1] * 16 + [2] * 24,
    "s_hs": [1] * 10 + [2] * 14 + [3] * 16,
    "s_year_key": "p3_eval",
    "s_year_range": (2043, 2050),
    "default_out_dir": REPO_ROOT / "benchmarks" / "rq2_p3_eval",
    "allow_suites": ("rq2_p3_eval",),
}

P3_AUTHOR_DEV_SPECS: dict[str, Any] = {
    "seed_band": "p2_pilot",
    "r_seeds": list(range(8360, 8366)),
    "n_seeds": list(range(8366, 8372)),
    "s_seeds": list(range(8372, 8378)),
    "r_hs": [1] * 2 + [2] * 2 + [3] * 2,
    "n_hs": [1] * 2 + [2] * 4,
    "s_hs": [1] * 2 + [2] * 2 + [3] * 2,
    "s_year_key": "p3_author_dev",
    "s_year_range": (2051, 2054),
    "default_out_dir": REPO_ROOT / "benchmarks" / "rq2_p3_author_dev",
    "allow_suites": ("rq2_p3_author_dev",),
}

P3_PLAN_FROZEN_PATHS: tuple[str, ...] = (
    "docs/P3_PLAN_V1.md",
    "benchmarks/gen_p3_eval.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "benchmarks/score.py",
    "tools_rq2/capsules.py",
    "tools_rq2/radiometry.py",
    "tools_rq2/osm_graph.py",
    "tools_rq2/gtfs_service.py",
    "run_p3_authoring.py",
    "run_rq2_p3.py",
    "analyze_rq2_p3.py",
)


def _resolve_git_common_dir(repo_root: Path = REPO_ROOT) -> Path:
    git_entry = repo_root / ".git"
    if git_entry.is_file():
        txt = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
        if txt.startswith("gitdir:"):
            gd = Path(txt.split(":", 1)[1].strip())
            if not gd.is_absolute():
                gd = (repo_root / gd).resolve()
            commondir = gd / "commondir"
            if commondir.is_file():
                rel = commondir.read_text(encoding="utf-8", errors="ignore").strip()
                return (gd / rel).resolve()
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


def _verify_p3_shas_against_plan_doc(
    plan_doc: Path,
    *,
    frozen_paths: tuple[str, ...] = P3_PLAN_FROZEN_PATHS,
    required_ledgers: tuple[str, ...] = (),
    repo_root: Path = REPO_ROOT,
) -> None:
    """Fail-closed clean-tree SHA check inside git-less OCI containers using docs/P3_PLAN_V1.md.

    Requires every non-self frozen `.py` path AND required burned-ledger `.json`
    (`BURNED_REGISTRY_P2A.json`, `BURNED_REGISTRY_P3DEV.json`) to have a populated
    64-hex SHA-256 digest in the plan doc's integrity table (`B3`/`N1`).
    """
    if not plan_doc.is_file():
        raise SystemExit(
            f"REFUSED: `git` unavailable and `{plan_doc.name}` missing ({plan_doc}); cannot verify P3 code integrity."
        )
    expected: dict[str, str] = {}
    for line in plan_doc.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*`([A-Za-z0-9_./-]+\.(?:py|md|json))`\s*\|.*\|\s*`([0-9a-f]{64})`\s*\|$", line.strip())
        if m:
            expected[m.group(1)] = m.group(2)

    plan_rel = plan_doc.relative_to(repo_root).as_posix() if plan_doc.is_relative_to(repo_root) else "docs/P3_PLAN_V1.md"
    required = [rel for rel in (*frozen_paths, *required_ledgers) if rel != plan_rel]
    check_set = list(required)
    for rel in sorted(expected):
        if rel not in check_set and rel != plan_rel:
            check_set.append(rel)

    mismatches: list[str] = []
    for rel in check_set:
        if rel not in expected:
            mismatches.append(f"missing/PENDING SHA row in {plan_doc.name}: {rel}")
            continue
        fp = repo_root / rel
        if not fp.is_file():
            mismatches.append(f"missing file: {rel}")
            continue
        got = hashlib.sha256(fp.read_bytes()).hexdigest()
        if got != expected[rel]:
            mismatches.append(f"SHA mismatch on {rel}: live={got[:12]} != plan={expected[rel][:12]}")
    if not expected:
        raise SystemExit(
            f"REFUSED: `{plan_doc.name}` has no frozen 64-hex SHA-256 digests populated yet (PENDING_PRE_TAG_FREEZE)."
        )
    if mismatches:
        raise SystemExit(
            f"REFUSED: Frozen P3 code does not match `{plan_doc.name}` digests:\n" + "\n".join(mismatches)
        )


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


def _assert_safe_overwrite_target(out_root: Path, *, repo_root: Path = REPO_ROOT) -> None:
    """Strict ALLOWLIST + registered-suite guard for `--overwrite-out-dir` (`A9`):

    Permits overwriting ONLY if resolved `out_root` is:
      1. Strictly OUTSIDE `repo_root` AND either under `tempfile.gettempdir()` or non-existent/empty, OR
      2. A direct child matching `repo_root / "benchmarks" / "rq2_p3_*"` AND NOT registered in any
         `benchmarks/BURNED_REGISTRY*.json`.
    Rejects everything else (`docs/`, `tools_rq2/`, `prereg/`, `benchmarks/.cache/cities`,
    registered burned suites, or arbitrary non-empty dirs outside `/tmp`).
    """
    import tempfile

    resolved = out_root.resolve()
    repo_res = repo_root.resolve()
    bench_res = (repo_res / "benchmarks").resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()

    if resolved == repo_res or resolved in repo_res.parents:
        raise ValueError(f"REFUSED: unsafe --overwrite-out-dir target {resolved} (repo root or ancestor)")

    try:
        resolved.relative_to(repo_res)
        inside_repo = True
    except ValueError:
        inside_repo = False

    if not inside_repo:
        in_tmp = (resolved != tmp_root) and (tmp_root in resolved.parents)
        is_empty_or_new = (not resolved.exists()) or (resolved.is_dir() and not any(resolved.iterdir()))
        if in_tmp or is_empty_or_new:
            return
        raise ValueError(
            f"REFUSED: unsafe external non-empty --overwrite-out-dir target outside {tmp_root}: {resolved}"
        )

    if resolved.parent == bench_res and resolved.name.startswith("rq2_p3_"):
        reg_suites = _registered_burned_suites(repo_res)
        if resolved.name in reg_suites:
            raise ValueError(
                f"REFUSED: `{resolved.name}` is already registered in benchmarks/BURNED_REGISTRY*.json "
                "and may not be overwritten!"
            )
        return  # Direct unregistered child `benchmarks/rq2_p3_*` -> allowed

    raise ValueError(
        f"REFUSED: unsafe --overwrite-out-dir target {resolved} inside repository. "
        "Only unregistered direct `benchmarks/rq2_p3_*` directories or tempdir paths outside the repository may be overwritten."
    )


def assert_p2a_burned_ledger_ready(
    *,
    repo_root: Path = REPO_ROOT,
    expected_n_entries: int = 90,
) -> dict[str, Any]:
    """Verify `benchmarks/BURNED_REGISTRY_P2A.json` exists, is git-tracked, has 90 entries
    covering exact P2a confirmatory seeds `7300..7389` and suite `rq2_p2a_confirmatory` (`B3`)."""
    ledger_rel = "benchmarks/BURNED_REGISTRY_P2A.json"
    ledger_path = repo_root / ledger_rel
    if not ledger_path.is_file():
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` is missing! Commit the 90-entry P2a burned ledger "
            "before generating the sealed P3 eval pool (7700..7819)."
        )
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit(f"REFUSED: `{ledger_rel}` is not valid JSON: {exc}") from exc
    entries = data.get("entries") or []
    if len(entries) != expected_n_entries:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` has {len(entries)} entries, expected {expected_n_entries} "
            "(80 R + 10 R_oos covering seeds 7300..7389)."
        )
    suites = {str(e.get("suite") or "") for e in entries}
    if not all(s.startswith("rq2_p2a_confirmatory") for s in suites):
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` contains unexpected suite label(s) {sorted(suites)}; "
            "expected `rq2_p2a_confirmatory*`."
        )
    fam_counts = Counter(str(e.get("family") or "") for e in entries)
    if fam_counts.get("RQ2_R", 0) != 80 or fam_counts.get("RQ2_R_oos", 0) != 10:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` family counts {dict(fam_counts)} do not match expected "
            "{'RQ2_R': 80, 'RQ2_R_oos': 10}."
        )
    if len({str(e.get("case") or "") for e in entries}) != expected_n_entries:
        raise SystemExit(f"REFUSED: `{ledger_rel}` contains duplicate case names.")

    # Verify exact P2a confirmatory seeds 7300..7389 (from entry `seed` field if present,
    # or cross-checked against benchmarks/rq2_p2a_confirmatory/manifest.json if present).
    expected_seeds = set(range(7300, 7390))
    entry_seeds = [e.get("seed") for e in entries if e.get("seed") is not None]
    if entry_seeds:
        got_seeds = {int(s) for s in entry_seeds}
        if got_seeds != expected_seeds:
            raise SystemExit(
                f"REFUSED: `{ledger_rel}` seeds do not match exact P2a confirmatory range 7300..7389 "
                f"(missing={sorted(expected_seeds - got_seeds)[:5]}, extra={sorted(got_seeds - expected_seeds)[:5]})."
            )
    else:
        p2a_man = repo_root / "benchmarks" / "rq2_p2a_confirmatory" / "manifest.json"
        if p2a_man.is_file():
            m_insts = json.loads(p2a_man.read_text(encoding="utf-8")).get("instances") or []
            m_seeds = {int(m["seed"]) for m in m_insts if "seed" in m}
            m_cases = {str(m["case"]) for m in m_insts}
            l_cases = {str(e["case"]) for e in entries}
            if m_seeds != expected_seeds or m_cases != l_cases:
                raise SystemExit(
                    f"REFUSED: `{ledger_rel}` cases/seeds mismatch `benchmarks/rq2_p2a_confirmatory/manifest.json`."
                )

    if shutil.which("git") is not None:
        git_base = ["git", "-c", "safe.directory=*", "-C", str(repo_root)]
        ls_proc = subprocess.run(
            [*git_base, "ls-files", "--error-unmatch", ledger_rel],
            capture_output=True,
            text=True,
            check=False,
        )
        if ls_proc.returncode != 0:
            raise SystemExit(
                f"REFUSED: `{ledger_rel}` exists on disk but is NOT git-tracked! "
                "Commit it before generating 7700..7819."
            )
    return {"path": str(ledger_path), "n_entries": len(entries), "suites": sorted(suites)}


def export_p3dev_burned_ledger(
    dev_dir: Path,
    out_path: Path = REPO_ROOT / "benchmarks" / "BURNED_REGISTRY_P3DEV.json",
    *,
    suite_label: str = "rq2_p3_author_dev",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export `benchmarks/BURNED_REGISTRY_P3DEV.json` from a generated `author-dev` pool (`N1`)."""
    from benchmarks.registry import build_registry  # noqa: E402

    if out_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"REFUSED: P3DEV ledger target already exists ({out_path}); pass overwrite=True to replace cleanly."
            )
        out_path.unlink()
    man = json.loads((dev_dir / "manifest.json").read_text(encoding="utf-8"))
    seed_by_case = {str(m["case"]): int(m["seed"]) for m in man.get("instances", []) if "seed" in m}
    reg = build_registry([(dev_dir, suite_label)], out_path=out_path, require_source_meta=True)
    for e in reg.get("entries", []):
        if e["case"] in seed_by_case:
            e["seed"] = seed_by_case[e["case"]]
    out_path.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return reg


def assert_p3dev_burned_ledger_ready(
    *,
    repo_root: Path = REPO_ROOT,
    expected_n_entries: int = 18,
) -> dict[str, Any]:
    """Verify `benchmarks/BURNED_REGISTRY_P3DEV.json` exists, is git-tracked, and contains all 18
    `rq2_p3_author_dev` entries covering seeds `8360..8377` (`N1`)."""
    ledger_rel = "benchmarks/BURNED_REGISTRY_P3DEV.json"
    ledger_path = repo_root / ledger_rel
    if not ledger_path.is_file():
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` is missing! Export & commit the 18-entry P3 author-dev burned ledger "
            "(seeds 8360..8377) before generating the sealed P3 eval pool (7700..7819)."
        )
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit(f"REFUSED: `{ledger_rel}` is not valid JSON: {exc}") from exc
    entries = data.get("entries") or []
    if len(entries) != expected_n_entries:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` has {len(entries)} entries, expected {expected_n_entries} "
            "(6 R + 6 N + 6 S covering seeds 8360..8377)."
        )
    suites = {str(e.get("suite") or "") for e in entries}
    if not all(s.startswith("rq2_p3_author_dev") for s in suites):
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` contains unexpected suite label(s) {sorted(suites)}; "
            "expected `rq2_p3_author_dev*`."
        )
    fam_counts = Counter(str(e.get("family") or "") for e in entries)
    if any(fam_counts.get(f, 0) != 6 for f in ("RQ2_R", "RQ2_N", "RQ2_S")):
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` family counts {dict(fam_counts)} do not match 6/6/6 (RQ2_R/RQ2_N/RQ2_S)."
        )
    expected_seeds = set(range(8360, 8378))
    entry_seeds = [e.get("seed") for e in entries if e.get("seed") is not None]
    if len(entry_seeds) != expected_n_entries:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` must record explicit `seed` on all {expected_n_entries} entries "
            f"(found {len(entry_seeds)})."
        )
    got_seeds = {int(s) for s in entry_seeds}
    if got_seeds != expected_seeds:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` seeds do not match exact P3 author-dev range 8360..8377."
        )
    if shutil.which("git") is not None:
        git_base = ["git", "-c", "safe.directory=*", "-C", str(repo_root)]
        ls_proc = subprocess.run(
            [*git_base, "ls-files", "--error-unmatch", ledger_rel],
            capture_output=True,
            text=True,
            check=False,
        )
        if ls_proc.returncode != 0:
            raise SystemExit(
                f"REFUSED: `{ledger_rel}` exists on disk but is NOT git-tracked! "
                "Commit it before generating 7700..7819."
            )
    return {"path": str(ledger_path), "n_entries": len(entries), "suites": sorted(suites)}


def assert_p3_plan_ready(
    allow_flag: bool,
    *,
    tag_name: str = "p3-plan-v1",
    repo_root: Path = REPO_ROOT,
    frozen_paths: tuple[str, ...] = P3_PLAN_FROZEN_PATHS,
    skip_p2a_ledger_check: bool = False,
    skip_p3dev_ledger_check: bool = False,
) -> None:
    """Fail-closed guard requiring `--allow-p3-post-plan`, committed `BURNED_REGISTRY_P2A.json` (90),
    committed `BURNED_REGISTRY_P3DEV.json` (18), `p3-plan-v1` tag, clean P3 working tree,
    AND zero post-tag committed drift (`B3` + `N1`)."""
    if not allow_flag:
        raise SystemExit(
            f"REFUSED: P3 evaluation pool (7700..7819) may ONLY be generated after `{tag_name}` tag "
            "with --allow-p3-post-plan!"
        )
    if not skip_p2a_ledger_check:
        assert_p2a_burned_ledger_ready(repo_root=repo_root)
    if not skip_p3dev_ledger_check:
        assert_p3dev_burned_ledger_ready(repo_root=repo_root)

    plan_doc = repo_root / "docs" / "P3_PLAN_V1.md"
    if shutil.which("git") is None:
        if not _has_git_tag_pure_python(tag_name, repo_root=repo_root):
            raise SystemExit(
                f"REFUSED: Git tag `{tag_name}` does not exist in repository! "
                "Commit BURNED_REGISTRY_P2A.json and tag `p3-plan-v1` before generating 7700..7819."
            )
        req_ledgers: list[str] = []
        if not skip_p2a_ledger_check:
            req_ledgers.append("benchmarks/BURNED_REGISTRY_P2A.json")
        if not skip_p3dev_ledger_check:
            req_ledgers.append("benchmarks/BURNED_REGISTRY_P3DEV.json")
        _verify_p3_shas_against_plan_doc(
            plan_doc,
            frozen_paths=frozen_paths,
            required_ledgers=tuple(req_ledgers),
            repo_root=repo_root,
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
            "Commit BURNED_REGISTRY_P2A.json and tag `p3-plan-v1` before generating 7700..7819."
        )
    diff_paths = list(frozen_paths)
    if not skip_p2a_ledger_check and "benchmarks/BURNED_REGISTRY_P2A.json" not in diff_paths:
        diff_paths.append("benchmarks/BURNED_REGISTRY_P2A.json")
    if not skip_p3dev_ledger_check and "benchmarks/BURNED_REGISTRY_P3DEV.json" not in diff_paths:
        diff_paths.append("benchmarks/BURNED_REGISTRY_P3DEV.json")
    st_proc = subprocess.run(
        [*git_base, "status", "--porcelain", "--", *diff_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if st_proc.returncode != 0:
        raise SystemExit(f"REFUSED: Could not verify git cleanliness of P3 frozen code: {st_proc.stderr.strip()}")
    if st_proc.stdout.strip():
        raise SystemExit(
            f"REFUSED: Uncommitted modifications detected in frozen `{tag_name}` code/ledger paths:\n"
            + st_proc.stdout.strip()
        )
    # Also catch post-tag committed changes on frozen paths & ledgers (`B3`)!
    diff_proc = subprocess.run(
        [*git_base, "diff", "--quiet", tag_name, "--", *diff_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        raise SystemExit(
            f"REFUSED: Post-tag committed drift detected vs `{tag_name}` on frozen P3 paths/ledgers! "
            "Check `git diff p3-plan-v1 -- <frozen_paths>`."
        )


def append_explicit_n_access_convention(prompt_text: str) -> str:
    """Append canonical P3 Family-N explicit legal access/highway/oneway convention idempotently."""
    base = prompt_text.strip()
    if P3_N_ACCESS_CONVENTION_BLOCK in base:
        return base + "\n"
    return f"{base}\n\n{P3_N_ACCESS_CONVENTION_BLOCK}\n"


def verify_n_prompt_preserves_struct_key(
    meta_before: dict[str, Any],
    meta_after: dict[str, Any],
    case_id: str,
) -> str:
    """Assert `Q3-11`: modifying Family-N prompt.md MUST NOT alter `compute_struct_key`."""
    sk_before = compute_struct_key(meta_before, case_id, require_source_meta=True)
    sk_after = compute_struct_key(meta_after, case_id, require_source_meta=True)
    if sk_before != sk_after:
        raise AssertionError(
            f"Q3-11 violation on {case_id}: struct_key changed after appending N access convention!\n"
            f"  before={sk_before}\n  after ={sk_after}"
        )
    return sk_after


def _apply_explicit_n_convention_to_cases(
    out_root: Path,
    n_metas: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Patch Family-N prompt.md with explicit access convention and assert struct_key invariance."""
    updated: list[dict[str, Any]] = []
    for meta in n_metas:
        cid = str(meta["case"])
        cdir = out_root / cid
        prompt_path = cdir / "input" / "prompt.md"
        old_prompt = prompt_path.read_text(encoding="utf-8")
        new_prompt = append_explicit_n_access_convention(old_prompt)
        prompt_path.write_text(new_prompt, encoding="utf-8")

        meta_after = {
            **meta,
            "n_access_convention_explicit": True,
            "n_access_convention_sha256": hashlib.sha256(
                P3_N_ACCESS_CONVENTION_BLOCK.encode("utf-8")
            ).hexdigest(),
        }
        verify_n_prompt_preserves_struct_key(meta, meta_after, cid)
        (cdir / "hidden" / "meta.json").write_text(
            json.dumps(meta_after, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        updated.append(meta_after)
    return updated


def generate_p3_pool(
    mode: str,
    *,
    out_dir: Path | None = None,
    allow_p3_post_plan: bool = False,
    overwrite_out_dir: bool = False,
    limit_per_family: int | None = None,
    registry_path: Path | str | list[Path] | tuple[Path, ...] | None = None,
    bench_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Generate a P3 benchmark pool (`eval` or `author-dev`) using frozen `gen_rq2_rns` builders."""
    if mode not in ("eval", "author-dev"):
        raise ValueError(f"Unknown P3 mode {mode!r}; expected 'eval' or 'author-dev'")

    if mode == "eval":
        assert_p3_plan_ready(allow_p3_post_plan, repo_root=repo_root)
        spec = P3_EVAL_SPECS
    else:
        spec = P3_AUTHOR_DEV_SPECS

    # Lazy-import geospatial builders so pure-Python guards & tests work outside the OCI container
    from benchmarks import gen_rq2_rns  # noqa: E402

    seed_band = str(spec["seed_band"])
    out_root = Path(out_dir) if out_dir is not None else Path(spec["default_out_dir"])

    r_seeds = list(spec["r_seeds"])
    n_seeds = list(spec["n_seeds"])
    s_seeds = list(spec["s_seeds"])
    r_hs = list(spec["r_hs"])
    n_hs = list(spec["n_hs"])
    s_hs = list(spec["s_hs"])

    if limit_per_family is not None:
        if mode == "eval" and limit_per_family != 40:
            raise ValueError("Refusing truncated limit_per_family on sealed P3 eval mode (must be 40).")
        k = int(limit_per_family)
        r_seeds, r_hs = r_seeds[:k], r_hs[:k]
        n_seeds, n_hs = n_seeds[:k], n_hs[:k]
        s_seeds, s_hs = s_seeds[:k], s_hs[:k]

    for s in r_seeds + n_seeds + s_seeds:
        assert_seed_band(s, seed_band)

    if out_root.exists():
        if any(out_root.iterdir()):
            if not overwrite_out_dir:
                raise FileExistsError(
                    f"REFUSED: output directory {out_root} already exists and is non-empty. "
                    "Pass --overwrite-out-dir explicitly to replace it."
                )
            _assert_safe_overwrite_target(out_root, repo_root=repo_root)
            shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    avoid_r, avoid_n = gen_rq2_rns._load_burned_windows(registry_path=registry_path)

    s_year_key = str(spec["s_year_key"])
    s_year_range = tuple(spec["s_year_range"])
    had_prev_yr = s_year_key in gen_rq2_rns._BAND_YEAR_RANGES
    prev_yr = gen_rq2_rns._BAND_YEAR_RANGES.get(s_year_key)
    gen_rq2_rns._BAND_YEAR_RANGES[s_year_key] = s_year_range

    try:
        print(
            f"=== Generating P3 Pool (mode={mode}, band={seed_band}, "
            f"R={len(r_seeds)}, N={len(n_seeds)}, S={len(s_seeds)}) ===",
            flush=True,
        )

        # 1. Family R
        total_r_h1 = sum(1 for x in r_hs if x == 1)
        r_h1_occ = 0
        m_r: list[dict[str, Any]] = []
        for i, (s, h) in enumerate(zip(r_seeds, r_hs), 1):
            pure_pb03 = False
            if h == 1:
                pure_pb03 = r_h1_occ < max(1, total_r_h1 // 2)
                r_h1_occ += 1
            m_r.append(
                gen_rq2_rns._build_r_single(
                    out_root,
                    i,
                    s,
                    seed_band,
                    CITIES[(i - 1) % len(CITIES)],
                    h,
                    avoid_windows=avoid_r,
                    pure_pb03_h1=pure_pb03,
                )
            )

        # 2. Family N (+ explicit Q3-4 legal access/highway/oneway convention + Q3-11 struct_key check)
        m_n_raw = (
            gen_rq2_rns._build_n_instances(out_root, n_seeds, seed_band, n_hs, avoid_windows=avoid_n)
            if n_seeds
            else []
        )
        m_n = _apply_explicit_n_convention_to_cases(out_root, m_n_raw)

        # 3. Family S (disjoint year band)
        total_s_h1 = sum(1 for x in s_hs if x == 1)
        s_h1_occ = 0
        s_occ: dict[tuple[str, int], int] = defaultdict(int)
        m_s: list[dict[str, Any]] = []
        for i, (s, h) in enumerate(zip(s_seeds, s_hs), 1):
            city_s = CITIES[(i - 1) % len(CITIES)]
            occ_s = s_occ[(city_s, h)]
            s_occ[(city_s, h)] += 1
            clean_h1 = False
            exact_mult_freq = True
            if h == 1:
                clean_h1 = s_h1_occ < max(1, round(total_s_h1 * 0.6))
                exact_mult_freq = s_h1_occ >= max(1, round(total_s_h1 * 0.3))
                s_h1_occ += 1
            m_s.append(
                gen_rq2_rns._build_s_single(
                    out_root,
                    i,
                    s,
                    seed_band,
                    city_s,
                    h,
                    year_key=s_year_key,
                    ch_occ=occ_s,
                    clean_h1=clean_h1,
                    exact_mult_freq=exact_mult_freq,
                )
            )
    finally:
        if had_prev_yr and prev_yr is not None:
            gen_rq2_rns._BAND_YEAR_RANGES[s_year_key] = prev_yr
        else:
            gen_rq2_rns._BAND_YEAR_RANGES.pop(s_year_key, None)

    all_inst = m_r + m_n + m_s

    # Verify exact 10/10/10/10 city balance on full eval mode
    city_balance = {
        fam: dict(Counter(str(m["city"]) for m in fam_list))
        for fam, fam_list in (("R", m_r), ("N", m_n), ("S", m_s))
    }
    stratum_balance = {
        fam: dict(Counter(f"h{int(m['difficulty_h'])}" for m in fam_list))
        for fam, fam_list in (("R", m_r), ("N", m_n), ("S", m_s))
    }
    if mode == "eval":
        for fam in ("R", "N", "S"):
            for c in CITIES:
                if city_balance[fam].get(c, 0) != 10:
                    raise AssertionError(
                        f"P3 eval city balance violated for family {fam}: {city_balance[fam]}"
                    )

    man_sha = hashlib.sha256(
        json.dumps(all_inst, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    manifest = {
        "suite": out_root.name,
        "mode": f"p3_{mode.replace('-', '_')}",
        "seed_band": seed_band,
        "s_year_range": list(s_year_range),
        "n_access_convention_explicit": True,
        "n_access_convention_sha256": hashlib.sha256(
            P3_N_ACCESS_CONVENTION_BLOCK.encode("utf-8")
        ).hexdigest(),
        "manifest_sha256": man_sha,
        "n_instances": len(all_inst),
        "families": {"R": len(m_r), "N": len(m_n), "S": len(m_s)},
        "city_balance": city_balance,
        "stratum_balance": stratum_balance,
        "instances": all_inst,
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    ov_kwargs: dict[str, Any] = {
        "registry_path": registry_path,
        "allow_suites": tuple(spec["allow_suites"]),
        "require_source_meta": True,
    }
    if bench_root is not None:
        ov_kwargs["bench_root"] = bench_root
    ov = assert_zero_overlap(out_root, **ov_kwargs)
    manifest["overlap_check"] = ov
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"\n=== P3 POOL READY ({mode}): {len(all_inst)} instances | sha={man_sha[:12]} | overlap={ov} ===",
        flush=True,
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Standalone P3 Author & Self-Compilation Ladder Benchmark Generator"
    )
    ap.add_argument(
        "--mode",
        choices=["eval", "author-dev"],
        default="author-dev",
        help="Pool mode: 'eval' (7700..7819, post-plan gated) or 'author-dev' (8360..8377, 6/family)",
    )
    ap.add_argument("--out-dir", default=None, help="Output directory override")
    ap.add_argument(
        "--allow-p3-post-plan",
        action="store_true",
        help="Required safety flag for generating sealed 7700..7819 P3 evaluation pool after `p3-plan-v1` tag",
    )
    ap.add_argument(
        "--overwrite-out-dir",
        action="store_true",
        help="Explicitly allow replacing an existing non-empty --out-dir",
    )
    ap.add_argument(
        "--limit-per-family",
        type=int,
        default=None,
        help="Optional per-family cap (ONLY allowed in --mode author-dev for quick smoke checks)",
    )
    ap.add_argument(
        "--write-p3dev-ledger",
        default=None,
        help="Optional output path (e.g. benchmarks/BURNED_REGISTRY_P3DEV.json) to register author-dev instances",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else None
    generate_p3_pool(
        args.mode,
        out_dir=out_dir,
        allow_p3_post_plan=args.allow_p3_post_plan,
        overwrite_out_dir=args.overwrite_out_dir,
        limit_per_family=args.limit_per_family,
    )
    if args.write_p3dev_ledger:
        if args.mode != "author-dev":
            raise SystemExit("ERROR: --write-p3dev-ledger is only valid with --mode author-dev.")
        eff_dir = out_dir if out_dir is not None else Path(P3_AUTHOR_DEV_SPECS["default_out_dir"])
        export_p3dev_burned_ledger(eff_dir, Path(args.write_p3dev_ledger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

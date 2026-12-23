#!/usr/bin/env python3
"""Standalone P3 Family-N v2 Amendment Generator (`benchmarks/gen_p3_n_v2.py`, `p3-plan-v1.2`).

Read-only wrapper over frozen `benchmarks/gen_rq2_rns.py` Family-N builder (ZERO edits to
`gen_rq2_rns.py`, `gen_p3_eval.py`, `registry.py`, or any Study 1–4 v1.1 frozen file):
  - Fixes M1 (`P3_N_ACCESS_CONVENTION_BLOCK` omission of OSM turn restrictions) by appending
    `P3_N_V2_CONVENTION_BLOCK`, which declaratively includes OSM `type=restriction` enforcement
    alongside `highway`/`access`/`oneway` without leaking `K_N` implementation algorithms.
  - `--mode author-dev`: 6 unburned Family-N authoring material instances (`2 h1 + 4 h2`) in
    frozen band `p2_pilot` (`8378..8383`, immediately after v1 `8360..8377`) ->
    `benchmarks/rq2_p3_n_v2_author_dev/` (+ optional `--write-dev-ledger` ->
    `benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json`).
  - `--mode eval`: 40 unburned Family-N sealed evaluation instances (`16 h1 + 24 h2`, exact
    `10/10/10/10` per city) in frozen band `p2b_conf` (`7400..7439`; `P2b` conf used `7450..7599`)
    -> `benchmarks/rq2_p3_n_v2_eval/`.
    STRICTLY fail-closed behind `--allow-p3-n-v2-post-plan`, verified `refs/tags/p3-plan-v1.2`,
    git-tracked `BURNED_REGISTRY_P3.json` (120) & `BURNED_REGISTRY_P3_NV2_DEV.json` (6),
    clean amendment code tree, `assert_seed_band`, `verify_n_prompt_preserves_struct_key`, and
    multi-ledger `assert_zero_overlap`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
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

# Corrected declarative Family-N legal motor-vehicle routing convention (`p3-plan-v1.2`).
# Appended identically to BOTH the 6 N-v2 author-dev prompts (8378..8383) and all 40 N-v2 eval
# prompts (7400..7439). Explicitly enforces OSM `type=restriction` turn-restriction relations
# without disclosing internal solver algorithms (`K_N` / `osm_graph.py`).
P3_N_V2_CONVENTION_BLOCK = """
Legal Motor-Vehicle Routing Convention (authoritative for this dataset):
- Keep only drivable OSM `highway` classes: `motorway`, `trunk`, `primary`, `secondary`, `tertiary`, `unclassified`, `residential`, `living_street`, `service`, and their `_link` variants; exclude non-drivable classes (`footway`, `path`, `cycleway`, `steps`, `pedestrian`, `track`, `bridleway`, `corridor`, `platform`, `construction`, `proposed`, `busway`, `elevator`, `raceway`).
- Exclude ways where `access`, `motor_vehicle`, or `motorcar` is in `{no, private, military, customers}` (i.e., require `access not in {no, private, military, customers}` and likewise for `motor_vehicle`/`motorcar`).
- Directionality: `oneway` in `{yes, true, 1}` allows travel only along the digitised vertex order; `oneway` in `{-1, reverse}` allows travel only against it; `oneway=no` allows both directions; `junction` in `{roundabout, circular}` implies forward-only one-way travel unless `oneway=no`.
- Turn restrictions: Enforce OSM motor-vehicle turn-restriction relations (`type=restriction`, `restriction` / `restriction:motorcar` / `restriction:motor_vehicle` values `no_*` and `only_*`, unless exempted for motorcars via `except`) whenever present in `roads.osm`.
""".strip()

P3_N_V2_EVAL_SPECS: dict[str, Any] = {
    "seed_band": "p2b_conf",
    "n_seeds": list(range(7400, 7440)),
    "n_hs": [1] * 16 + [2] * 24,
    "default_out_dir": REPO_ROOT / "benchmarks" / "rq2_p3_n_v2_eval",
    "allow_suites": ("rq2_p3_n_v2_eval",),
}

P3_N_V2_AUTHOR_DEV_SPECS: dict[str, Any] = {
    "seed_band": "p2_pilot",
    "n_seeds": list(range(8378, 8384)),
    "n_hs": [1] * 2 + [2] * 4,
    "default_out_dir": REPO_ROOT / "benchmarks" / "rq2_p3_n_v2_author_dev",
    "allow_suites": ("rq2_p3_n_v2_author_dev",),
}

P3_N_V2_FROZEN_PATHS: tuple[str, ...] = (
    "docs/P3_PLAN_V1_2_N_AMENDMENT.md",
    "benchmarks/gen_p3_n_v2.py",
    "benchmarks/gen_rq2_rns.py",
    "benchmarks/registry.py",
    "benchmarks/score.py",
    "tools_rq2/capsules.py",
    "tools_rq2/osm_graph.py",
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


def _verify_shas_against_amendment_doc(
    plan_doc: Path,
    *,
    frozen_paths: tuple[str, ...] = P3_N_V2_FROZEN_PATHS,
    required_ledgers: tuple[str, ...] = (),
    repo_root: Path = REPO_ROOT,
) -> None:
    """Fail-closed SHA integrity check inside git-less OCI containers using docs/P3_PLAN_V1_2_N_AMENDMENT.md."""
    if not plan_doc.is_file():
        raise SystemExit(
            f"REFUSED: `git` unavailable and `{plan_doc.name}` missing ({plan_doc}); cannot verify P3 N-v2 integrity."
        )
    expected: dict[str, str] = {}
    for line in plan_doc.read_text(encoding="utf-8").splitlines():
        m = re.match(
            r"^\|\s*`([A-Za-z0-9_./-]+\.(?:py|md|json))`\s*\|.*\|\s*`([0-9a-f]{64})`\s*\|$",
            line.strip(),
        )
        if m:
            expected[m.group(1)] = m.group(2)

    plan_rel = (
        plan_doc.relative_to(repo_root).as_posix()
        if plan_doc.is_relative_to(repo_root)
        else "docs/P3_PLAN_V1_2_N_AMENDMENT.md"
    )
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
            f"REFUSED: `{plan_doc.name}` has no frozen 64-hex SHA-256 digests populated yet."
        )
    if mismatches:
        raise SystemExit(
            f"REFUSED: Frozen P3 N-v2 code/ledgers do not match `{plan_doc.name}` digests:\n"
            + "\n".join(mismatches)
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
    """Strict allowlist + registered-suite guard for `--overwrite-out-dir`."""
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

    if resolved.parent == bench_res and resolved.name.startswith("rq2_p3_n_v2_"):
        reg_suites = _registered_burned_suites(repo_res)
        if resolved.name in reg_suites:
            raise ValueError(
                f"REFUSED: `{resolved.name}` is already registered in benchmarks/BURNED_REGISTRY*.json "
                "and may not be overwritten!"
            )
        return

    raise ValueError(
        f"REFUSED: unsafe --overwrite-out-dir target {resolved} inside repository. "
        "Only unregistered direct `benchmarks/rq2_p3_n_v2_*` directories or tempdir paths outside the repo may be overwritten."
    )


def export_p3_nv2_dev_burned_ledger(
    dev_dir: Path,
    out_path: Path = REPO_ROOT / "benchmarks" / "BURNED_REGISTRY_P3_NV2_DEV.json",
    *,
    suite_label: str = "rq2_p3_n_v2_author_dev",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export `benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json` from the generated 6-task N-v2 author-dev pool."""
    from benchmarks.registry import build_registry  # noqa: E402

    if out_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"REFUSED: N-v2 dev ledger already exists ({out_path}); pass overwrite=True to replace cleanly."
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


def assert_p3_burned_ledger_ready(
    *,
    repo_root: Path = REPO_ROOT,
    expected_n_entries: int = 120,
) -> dict[str, Any]:
    """Verify `benchmarks/BURNED_REGISTRY_P3.json` exists, is git-tracked, and covers 120 v1.1 eval tasks."""
    ledger_rel = "benchmarks/BURNED_REGISTRY_P3.json"
    ledger_path = repo_root / ledger_rel
    if not ledger_path.is_file():
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` is missing! Commit the 120-entry P3 v1.1 burned ledger "
            "before generating the sealed P3 N-v2 eval pool (7400..7439)."
        )
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit(f"REFUSED: `{ledger_rel}` is not valid JSON: {exc}") from exc
    entries = data.get("entries") or []
    if len(entries) != expected_n_entries:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` has {len(entries)} entries, expected {expected_n_entries}."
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
            raise SystemExit(f"REFUSED: `{ledger_rel}` exists on disk but is NOT git-tracked!")
    return {"path": str(ledger_path), "n_entries": len(entries)}


def assert_p3_nv2_dev_ledger_ready(
    *,
    repo_root: Path = REPO_ROOT,
    expected_n_entries: int = 6,
) -> dict[str, Any]:
    """Verify `benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json` exists, is git-tracked, and covers 8378..8383."""
    ledger_rel = "benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json"
    ledger_path = repo_root / ledger_rel
    if not ledger_path.is_file():
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` is missing! Export & commit the 6-entry P3 N-v2 author-dev ledger "
            "(seeds 8378..8383) before generating the sealed N-v2 eval pool (7400..7439)."
        )
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit(f"REFUSED: `{ledger_rel}` is not valid JSON: {exc}") from exc
    entries = data.get("entries") or []
    if len(entries) != expected_n_entries:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` has {len(entries)} entries, expected {expected_n_entries} "
            "(6 RQ2_N covering seeds 8378..8383)."
        )
    fam_counts = Counter(str(e.get("family") or "") for e in entries)
    if fam_counts.get("RQ2_N", 0) != expected_n_entries:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` family counts {dict(fam_counts)} do not match {{'RQ2_N': 6}}."
        )
    expected_seeds = set(range(8378, 8384))
    entry_seeds = [e.get("seed") for e in entries if e.get("seed") is not None]
    if len(entry_seeds) != expected_n_entries or {int(s) for s in entry_seeds} != expected_seeds:
        raise SystemExit(
            f"REFUSED: `{ledger_rel}` seeds do not match exact N-v2 author-dev range 8378..8383."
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
            raise SystemExit(f"REFUSED: `{ledger_rel}` exists on disk but is NOT git-tracked!")
    return {"path": str(ledger_path), "n_entries": len(entries)}


def assert_p3_n_v2_plan_ready(
    allow_flag: bool,
    *,
    tag_name: str = "p3-plan-v1.2",
    repo_root: Path = REPO_ROOT,
    frozen_paths: tuple[str, ...] = P3_N_V2_FROZEN_PATHS,
    skip_p3_ledger_check: bool = False,
    skip_nv2_dev_ledger_check: bool = False,
) -> None:
    """Fail-closed guard requiring `--allow-p3-n-v2-post-plan`, committed burned ledgers,
    `p3-plan-v1.2` tag, clean working tree, and zero post-tag drift."""
    if not allow_flag:
        raise SystemExit(
            f"REFUSED: P3 N-v2 sealed evaluation pool (7400..7439) may ONLY be generated after `{tag_name}` tag "
            "with --allow-p3-n-v2-post-plan!"
        )
    if not skip_p3_ledger_check:
        assert_p3_burned_ledger_ready(repo_root=repo_root)
    if not skip_nv2_dev_ledger_check:
        assert_p3_nv2_dev_ledger_ready(repo_root=repo_root)

    plan_doc = repo_root / "docs" / "P3_PLAN_V1_2_N_AMENDMENT.md"
    if shutil.which("git") is None:
        if not _has_git_tag_pure_python(tag_name, repo_root=repo_root):
            raise SystemExit(
                f"REFUSED: Git tag `{tag_name}` does not exist in repository! "
                "Commit amendment doc + ledgers and push tag `p3-plan-v1.2` before generating 7400..7439."
            )
        req_ledgers: list[str] = []
        if not skip_p3_ledger_check:
            req_ledgers.append("benchmarks/BURNED_REGISTRY_P3.json")
        if not skip_nv2_dev_ledger_check:
            req_ledgers.append("benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json")
        _verify_shas_against_amendment_doc(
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
            "Commit amendment doc + ledgers and push tag `p3-plan-v1.2` before generating 7400..7439."
        )
    diff_paths = list(frozen_paths)
    if not skip_p3_ledger_check and "benchmarks/BURNED_REGISTRY_P3.json" not in diff_paths:
        diff_paths.append("benchmarks/BURNED_REGISTRY_P3.json")
    if not skip_nv2_dev_ledger_check and "benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json" not in diff_paths:
        diff_paths.append("benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json")
    st_proc = subprocess.run(
        [*git_base, "status", "--porcelain", "--", *diff_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if st_proc.returncode != 0:
        raise SystemExit(f"REFUSED: Could not verify git cleanliness: {st_proc.stderr.strip()}")
    if st_proc.stdout.strip():
        raise SystemExit(
            f"REFUSED: Uncommitted modifications detected in frozen `{tag_name}` paths:\n"
            + st_proc.stdout.strip()
        )
    diff_proc = subprocess.run(
        [*git_base, "diff", "--quiet", tag_name, "--", *diff_paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        raise SystemExit(
            f"REFUSED: Post-tag committed drift detected vs `{tag_name}` on frozen P3 N-v2 paths!"
        )


def append_explicit_n_v2_convention(prompt_text: str) -> str:
    """Append canonical P3 N-v2 legal routing convention (including turn restrictions) idempotently."""
    base = prompt_text.strip()
    if P3_N_V2_CONVENTION_BLOCK in base:
        return base + "\n"
    return f"{base}\n\n{P3_N_V2_CONVENTION_BLOCK}\n"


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
            f"Q3-11 violation on {case_id}: struct_key changed after appending N-v2 convention!\n"
            f"  before={sk_before}\n  after ={sk_after}"
        )
    return sk_after


def init_empty_p3_n_v2_manifest(artifacts_root: Path, *, overwrite: bool = False) -> Path:
    """Pre-initialize an empty schema_version=2 `artifacts_manifest.json` so frozen
    `run_p3_authoring._load_initial_artifacts_manifest` does NOT auto-seed v1 Frontier USD/pairs."""
    artifacts_root.mkdir(parents=True, exist_ok=True)
    mpath = artifacts_root / "artifacts_manifest.json"
    if mpath.exists() and not overwrite:
        return mpath
    payload = {
        "schema_version": 2,
        "amendment": "p3-plan-v1.2-n-v2",
        "frontier": {},
        "tool_SelfCompile": {},
        "text_SelfRefine": {},
    }
    mpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return mpath


def _apply_n_v2_convention_to_cases(
    out_root: Path,
    n_metas: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    updated: list[dict[str, Any]] = []
    conv_sha = hashlib.sha256(P3_N_V2_CONVENTION_BLOCK.encode("utf-8")).hexdigest()
    for meta in n_metas:
        cid = str(meta["case"])
        cdir = out_root / cid
        prompt_path = cdir / "input" / "prompt.md"
        old_prompt = prompt_path.read_text(encoding="utf-8")
        new_prompt = append_explicit_n_v2_convention(old_prompt)
        prompt_path.write_text(new_prompt, encoding="utf-8")

        meta_after = {
            **meta,
            "n_access_convention_explicit": True,
            "n_turn_restrictions_explicit": True,
            "n_access_convention_version": "p3-plan-v1.2-n-v2",
            "n_access_convention_sha256": conv_sha,
        }
        verify_n_prompt_preserves_struct_key(meta, meta_after, cid)
        (cdir / "hidden" / "meta.json").write_text(
            json.dumps(meta_after, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        updated.append(meta_after)
    return updated


def generate_p3_n_v2_pool(
    mode: str,
    *,
    out_dir: Path | None = None,
    allow_p3_n_v2_post_plan: bool = False,
    overwrite_out_dir: bool = False,
    registry_path: Path | str | list[Path] | tuple[Path, ...] | None = None,
    bench_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Generate the clean P3 Family-N v2 pool (`eval` 40 tasks or `author-dev` 6 tasks)."""
    if mode not in ("eval", "author-dev"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'eval' or 'author-dev'")

    if mode == "eval":
        assert_p3_n_v2_plan_ready(allow_p3_n_v2_post_plan, repo_root=repo_root)
        spec = P3_N_V2_EVAL_SPECS
    else:
        spec = P3_N_V2_AUTHOR_DEV_SPECS

    from benchmarks import gen_rq2_rns  # noqa: E402

    seed_band = str(spec["seed_band"])
    out_root = Path(out_dir) if out_dir is not None else Path(spec["default_out_dir"])
    n_seeds = list(spec["n_seeds"])
    n_hs = list(spec["n_hs"])

    for s in n_seeds:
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

    _avoid_r, avoid_n = gen_rq2_rns._load_burned_windows(registry_path=registry_path)

    print(
        f"=== Generating P3 N-v2 Pool (mode={mode}, band={seed_band}, N={len(n_seeds)}) ===",
        flush=True,
    )
    m_n_raw = gen_rq2_rns._build_n_instances(out_root, n_seeds, seed_band, n_hs, avoid_windows=avoid_n)
    m_n = _apply_n_v2_convention_to_cases(out_root, m_n_raw)

    city_balance = {"N": dict(Counter(str(m["city"]) for m in m_n))}
    stratum_balance = {"N": dict(Counter(f"h{int(m['difficulty_h'])}" for m in m_n))}
    if mode == "eval":
        for c in CITIES:
            if city_balance["N"].get(c, 0) != 10:
                raise AssertionError(f"P3 N-v2 eval city balance violated: {city_balance['N']}")

    conv_sha = hashlib.sha256(P3_N_V2_CONVENTION_BLOCK.encode("utf-8")).hexdigest()
    man_sha = hashlib.sha256(
        json.dumps(m_n, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    manifest = {
        "suite": out_root.name,
        "mode": f"p3_n_v2_{mode.replace('-', '_')}",
        "amendment": "p3-plan-v1.2",
        "seed_band": seed_band,
        "n_access_convention_explicit": True,
        "n_turn_restrictions_explicit": True,
        "n_access_convention_version": "p3-plan-v1.2-n-v2",
        "n_access_convention_sha256": conv_sha,
        "manifest_sha256": man_sha,
        "n_instances": len(m_n),
        "families": {"N": len(m_n)},
        "city_balance": city_balance,
        "stratum_balance": stratum_balance,
        "instances": m_n,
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
        f"\n=== P3 N-v2 POOL READY ({mode}): {len(m_n)} instances | sha={man_sha[:12]} | overlap={ov} ===",
        flush=True,
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Standalone P3 Family-N v2 Amendment Generator (`p3-plan-v1.2`)"
    )
    ap.add_argument(
        "--mode",
        choices=["eval", "author-dev"],
        default="author-dev",
        help="Pool mode: 'eval' (7400..7439, 40 tasks, post-plan gated) or 'author-dev' (8378..8383, 6 tasks)",
    )
    ap.add_argument("--out-dir", default=None, help="Output directory override")
    ap.add_argument(
        "--allow-p3-n-v2-post-plan",
        action="store_true",
        help="Required safety flag for generating sealed 7400..7439 N-v2 eval pool after `p3-plan-v1.2` tag",
    )
    ap.add_argument(
        "--overwrite-out-dir",
        action="store_true",
        help="Explicitly allow replacing an existing non-empty --out-dir",
    )
    ap.add_argument(
        "--write-dev-ledger",
        default=None,
        help="Optional output path (e.g. benchmarks/BURNED_REGISTRY_P3_NV2_DEV.json) to register author-dev pool",
    )
    ap.add_argument(
        "--init-artifacts-manifest",
        default=None,
        help="Optional artifacts root directory in which to pre-initialize empty schema_version=2 artifacts_manifest.json",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.init_artifacts_manifest:
        mpath = init_empty_p3_n_v2_manifest(Path(args.init_artifacts_manifest))
        print(f"Initialized clean N-v2 artifacts manifest: {mpath}")
        if not args.write_dev_ledger and args.out_dir is None and not args.allow_p3_n_v2_post_plan:
            return 0
    out_dir = Path(args.out_dir) if args.out_dir else None
    generate_p3_n_v2_pool(
        args.mode,
        out_dir=out_dir,
        allow_p3_n_v2_post_plan=args.allow_p3_n_v2_post_plan,
        overwrite_out_dir=args.overwrite_out_dir,
    )
    if args.write_dev_ledger:
        if args.mode != "author-dev":
            raise SystemExit("ERROR: --write-dev-ledger is only valid with --mode author-dev.")
        eff_dir = out_dir if out_dir is not None else Path(P3_N_V2_AUTHOR_DEV_SPECS["default_out_dir"])
        export_p3_nv2_dev_burned_ledger(eff_dir, Path(args.write_dev_ledger))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

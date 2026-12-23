#!/usr/bin/env python3
"""P2b Pilot Qualification, Plan Handoff & Confirmatory IUT / H7 / Holm Analyzer.

Implements `docs/PREREG_V2B.md` (§1.2, §1.3, §2.6, §2.7, §4, §6) and closes
REQ-006 Condition C1 & advisory N-c without modifying any frozen file:

  1. **Mandatory First-Step Fail-Closed Lock Gate (C1)**:
     Both `--mode pilot` and `--mode confirmatory` execute
     `benchmarks.score_p2b_adoption.assert_labels_locked(labels_path, label_run_root)`
     strictly BEFORE opening `manifest.json`, `hidden/truth.json`, `hidden/audit.json`,
     `result.json`, or `answer.json`.
  2. **Strict Candidate Family Validation (N-c)**:
     Rejects unknown/non-candidate tokens (including Study-1 `R/N/S`), empty tokens,
     and duplicates fail-closed (`ValueError`).
  3. **Read-Only Run-Root Invariant**:
     Scores raw attempt directories strictly in memory across split pilot roots
     (`--label-run-root` for `a7_active`, `--pilot-run-root` for other pilot arms)
     or confirmatory `--run-root`, never writing inside any run root.
  4. **Pilot Qualification (`--mode pilot`, schema `p2b-pilot-v1`)**:
     Evaluates all 5 candidate families (`N4, P, V, F, H`) on §1.2(2) gates (i)–(iv)
     plus completeness, emits mandatory descriptive telemetry (`N2`) for all 5 families,
     and computes the pre-registered `confirmatory_plan` and pure-Python confirmatory
     seed assignment (`7400..7599`).
  5. **Confirmatory Analysis (`--mode confirmatory`, schema `p2b-confirmatory-v1`)**:
     Implements the exhaustive `(L, G)` branch table (§2.7 `B1`–`B3`):
       - `L=2, G=2`: Holm step-down over `{H6 (IUT max(p_H6a, p_H6b)), H7}` at one-sided 0.025
         (`Delta_H6` reported as effect size only);
       - `L>=1` asymmetric: `H7` alone at full one-sided 0.025 (`L=1` single-family), `H6`
         descriptive or not defined;
       - `L=0` fallback: fixed sequence `H3-P2b` (`a5 - a4 > 0`) -> `H1-P2b`
         (`theta75 > -7.5 pp`), each at one-sided 0.025.
     Includes descriptive `label_transfer_check` (`N1`), placebo companions (`Q2-7`/`Q4-7`),
     missingness sensitivities (`itt_transport_missing_as_fail`, `wall_timeout_as_missing`),
     4-city Student-t3 clustered sensitivity (`Q4-6`), fail-closed completion-token GMRs,
     `N6` per-model sign-disagreement flags, and `A10`/`A2`/`B4` encapsulation disclosures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import (  # noqa: E402
    ITT_FAIL_TERMINATIONS,
    TRANSPORT_MISSING_TERMINATIONS,
    _cell_direction_heterogeneity,
    _is_transport_missing,
    _norm_isf,
    _norm_sf,
    _strict_completion_tokens,
    bretz_graphical_holm,
    clustered_wald_from_cells,
    compute_fps_from_snapshots,
)
from benchmarks import score_p2b_adoption  # noqa: E402
from benchmarks.score import classify_failure, flatten, score_answer  # noqa: E402
from benchmarks.score_p2b_adoption import (  # noqa: E402
    CANDIDATE_FAMILIES,
    FAMILY_ORDER,
    FAMILY_TOOL,
    MIN_VALID_FRAC,
    PROBE_PROVENANCE_SHA256,
    PROFILES,
    adoption_from_attempt,
    assert_labels_locked,
    clopper_pearson,
    collect_family,
    confirmatory_plan,
    family_cases,
    family_telemetry,
    verify_report,
)
from tools_rq2.p2b_capsules import TOOL_ENCAPSULATION_NOTES  # noqa: E402

PILOT_SCHEMA_VERSION = "p2b-pilot-v1"
CONFIRMATORY_SCHEMA_VERSION = "p2b-confirmatory-v1"

PILOT_REQUIRED_ARMS: tuple[str, ...] = ("a4_inspect", "a5_passive_ksys", "a7_active")
PILOT_OPTIONAL_ARMS: tuple[str, ...] = ("a1_bare",)
CONFIRMATORY_BASE_ARMS: tuple[str, ...] = ("a4_inspect", "a5_passive_ksys", "a7_active")
CONFIRMATORY_H7_ARMS: tuple[str, ...] = (
    "a4_inspect",
    "a5_passive_ksys",
    "a7_active",
    "a7_tf",
    "a7_placebo",
)
CONFIRMATORY_OPTIONAL_ARMS: tuple[str, ...] = ("a7_tf", "a7_placebo", "a1_bare")

SOURCE_CITIES: tuple[str, ...] = ("vienna", "berlin", "helsinki", "melbourne")
_CITY_ABBR_MAP: dict[str, str] = {
    "vie": "vienna",
    "ber": "berlin",
    "hel": "helsinki",
    "mel": "melbourne",
}

# Two-sided 95% (one-sided 0.025) Student-t critical values by degrees of freedom (df = C - 1).
_STUDENT_T_975: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
}

# Pure-Python 4-slot confirmatory seed resolver (mirrors benchmarks/gen_p2b_families.py without
# importing netCDF4/scipy so this module runs natively on host Python).
CONFIRMATORY_SLOT_RANGES: tuple[tuple[int, int], ...] = (
    (7400, 7450),
    (7450, 7500),
    (7500, 7550),
    (7550, 7600),
)
_CONFIRMATORY_PREFERRED_SLOTS: dict[str, int] = {"N4": 0, "P": 1, "F": 2, "H": 3}

SHARED_PROBE_MATERIAL_FILES: tuple[str, ...] = (
    "tools_rq2/p2b_capsules.py",
    "benchmarks/gen_p2b_families.py",
)

# Keep unused-import linters quiet while exposing required public re-exports.
_REEXPORTS = (assert_labels_locked, clopper_pearson, _norm_sf)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `report_sha256` compatible with `score_p2b_adoption.verify_report`."""
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**body, "report_sha256": _sha256_bytes(canon)}


def validate_candidate_families(
    names: str | Iterable[str],
    *,
    allow_empty: bool = False,
) -> list[str]:
    """Strict REQ-006 N-c candidate family validator.

    Rejects empty tokens (e.g. `"N4,,P"`), duplicates (`"N4,N4"`), and any non-candidate
    token (including Study-1 `R`/`N`/`S` or typos) fail-closed with `ValueError`.
    Returns unique families ordered by `FAMILY_ORDER`.
    """
    raw_tokens: list[str] = []
    if isinstance(names, str):
        if names.strip() == "" and "," not in names:
            raw_tokens = []
        else:
            for tok in names.split(","):
                cleaned = tok.strip()
                if not cleaned:
                    raise ValueError(
                        f"Empty candidate family token in {names!r}; expected comma-separated subset of {CANDIDATE_FAMILIES}"
                    )
                raw_tokens.append(cleaned)
    else:
        for item in names:
            if not isinstance(item, str):
                raise ValueError(f"Candidate family entry must be str, got {type(item).__name__}: {item!r}")
            cleaned = item.strip()
            if not cleaned:
                raise ValueError(f"Empty candidate family token in {names!r}")
            raw_tokens.append(cleaned)

    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in seen:
            raise ValueError(f"Duplicate candidate family {tok!r} in {raw_tokens!r}")
        if tok not in CANDIDATE_FAMILIES:
            raise ValueError(
                f"Invalid candidate family {tok!r}; expected subset of {CANDIDATE_FAMILIES}"
            )
        seen.add(tok)

    if not seen and not allow_empty:
        raise ValueError(
            f"Candidate family list cannot be empty; expected non-empty subset of {CANDIDATE_FAMILIES}"
        )
    return [f for f in FAMILY_ORDER if f in seen]


def validate_profiles(
    profiles: str | Iterable[str],
    *,
    allow_partial: bool = False,
) -> tuple[str, ...]:
    """Validate study model profiles (`("qwen4", "gemma4")` unless `allow_partial=True`)."""
    raw_tokens: list[str] = []
    if isinstance(profiles, str):
        if profiles.strip() == "" and "," not in profiles:
            raw_tokens = []
        else:
            for tok in profiles.split(","):
                cleaned = tok.strip()
                if not cleaned:
                    raise ValueError(f"Empty profile token in {profiles!r}")
                raw_tokens.append(cleaned)
    else:
        for item in profiles:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Invalid profile entry {item!r}")
            raw_tokens.append(item.strip())

    seen: set[str] = set()
    for tok in raw_tokens:
        if tok in seen:
            raise ValueError(f"Duplicate profile {tok!r}")
        if tok not in PROFILES:
            raise ValueError(f"Unknown profile {tok!r}; expected subset of {PROFILES}")
        seen.add(tok)

    ordered = tuple(p for p in PROFILES if p in seen)
    if not ordered:
        raise ValueError("Profile list cannot be empty")
    if not allow_partial and ordered != PROFILES:
        raise ValueError(
            f"Profiles must equal {PROFILES} (got {ordered}); pass --allow-partial-profiles for unit tests only"
        )
    return ordered


def resolve_confirmatory_seeds_pure(families: tuple[str, ...] | list[str]) -> dict[str, list[int]]:
    """Pure-Python 4-slot confirmatory seed resolver for `p2b_conf` (`7400..7599`)."""
    unique_fams = validate_candidate_families(families, allow_empty=True)
    if len(unique_fams) > len(CONFIRMATORY_SLOT_RANGES):
        raise ValueError(
            f"Confirmatory band `p2b_conf` (7400..7599) holds 200 seeds (4 x 50); "
            f"cannot assign disjoint 50-seed blocks to {len(unique_fams)} families: {unique_fams}"
        )
    assigned: dict[str, list[int]] = {}
    used_slots: set[int] = set()
    for fam in unique_fams:
        if fam in _CONFIRMATORY_PREFERRED_SLOTS:
            si = _CONFIRMATORY_PREFERRED_SLOTS[fam]
            lo, hi = CONFIRMATORY_SLOT_RANGES[si]
            assigned[fam] = list(range(lo, hi))
            used_slots.add(si)
    for fam in unique_fams:
        if fam not in assigned:
            free = [si for si in range(len(CONFIRMATORY_SLOT_RANGES)) if si not in used_slots]
            if not free:
                raise ValueError(f"No free disjoint confirmatory seed slot remaining for {fam!r}")
            si = free[0]
            lo, hi = CONFIRMATORY_SLOT_RANGES[si]
            assigned[fam] = list(range(lo, hi))
            used_slots.add(si)
    all_seeds = [s for sl in assigned.values() for s in sl]
    assert len(all_seeds) == len(set(all_seeds)), "Confirmatory seed overlap detected"
    return assigned


def verify_probe_materials(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify PREREG_V2B §2.7 B4 pinned probe materials against `PROBE_PROVENANCE_SHA256`."""
    checked: dict[str, dict[str, Any]] = {}
    drifted_files: list[str] = []
    drifted_families_set: set[str] = set()

    for rel in SHARED_PROBE_MATERIAL_FILES:
        expected = PROBE_PROVENANCE_SHA256[rel]
        fp = repo_root / rel
        actual = _sha256_file(fp) if fp.is_file() else None
        ok = actual == expected
        checked[rel] = {"expected": expected, "actual": actual, "ok": ok, "scope": "all_families"}
        if not ok:
            drifted_files.append(rel)
            drifted_families_set.update(CANDIDATE_FAMILIES)

    for fam in FAMILY_ORDER:
        rel = f"tools_rq2/{FAMILY_TOOL[fam]}"
        expected = PROBE_PROVENANCE_SHA256[rel]
        fp = repo_root / rel
        actual = _sha256_file(fp) if fp.is_file() else None
        ok = actual == expected
        checked[rel] = {"expected": expected, "actual": actual, "ok": ok, "scope": fam}
        if not ok:
            drifted_files.append(rel)
            drifted_families_set.add(fam)

    drifted_families = [f for f in FAMILY_ORDER if f in drifted_families_set]
    return {
        "ok": len(drifted_files) == 0,
        "checked_files": checked,
        "drifted_files": drifted_files,
        "drifted_families": drifted_families,
    }


def _apply_b4_demotion(
    labels_fams: dict[str, dict[str, Any]],
    qualified_set: set[str],
    drifted_families: list[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Apply PREREG_V2B §2.7 B4(b) family demotion for drifted probe materials."""
    drifted_set = set(drifted_families)
    effective_fams: dict[str, dict[str, Any]] = {}
    for f, fr in labels_fams.items():
        if f in drifted_set:
            effective_fams[f] = {
                **fr,
                "label": "uncertain",
                "b4_demoted_from": fr.get("label"),
            }
        else:
            effective_fams[f] = fr

    plan = confirmatory_plan(effective_fams, qualified_set)
    if drifted_set:
        plan = {
            **plan,
            "b4_demotion_applied": True,
            "b4_demoted_families": list(drifted_families),
        }
        # If every run family itself was affected by probe-material drift (e.g. p2b_capsules.py
        # or gen_p2b_families.py changed), no confirmatory fallback endpoint can run either.
        if plan["run_families"] and set(plan["run_families"]).issubset(drifted_set):
            plan["fallback_endpoint"] = None
            plan["alpha"] = "no confirmatory test (B4 probe-material drift)"
            plan["descriptive_only_families"] = list(plan["run_families"])
    return effective_fams, plan


def _assert_path_outside_roots(
    target: Path,
    roots: Iterable[Path],
    *,
    label: str,
) -> None:
    resolved_target = target.resolve()
    for root in roots:
        resolved_root = root.resolve()
        try:
            resolved_target.relative_to(resolved_root)
        except ValueError:
            continue
        raise ValueError(
            f"REFUSED (read-only run root): {label} ({resolved_target}) must not lie inside {resolved_root}"
        )


def _assert_distinct_run_roots(label_run_root: Path, pilot_run_root: Path) -> None:
    lr = label_run_root.resolve()
    pr = pilot_run_root.resolve()
    if lr == pr:
        raise ValueError(
            f"REFUSED: --pilot-run-root ({pr}) must resolve to a different directory than --label-run-root ({lr})"
        )
    for a, b, desc in (
        (pr, lr, "--pilot-run-root must not be nested inside --label-run-root"),
        (lr, pr, "--label-run-root must not be nested inside --pilot-run-root"),
    ):
        try:
            a.relative_to(b)
        except ValueError:
            continue
        raise ValueError(f"REFUSED: {desc} ({a} vs {b})")


def _detect_subprocess_rc0(attempt_dir: Path, family: str) -> bool:
    """True iff an executed subprocess-invoking agent script exited with exit_code == 0."""
    tool = FAMILY_TOOL[family]
    subcmds = score_p2b_adoption.FAMILY_SUBCMDS[family]
    events = score_p2b_adoption._read_events(attempt_dir)
    for pyf in sorted(attempt_dir.glob("*.py")):
        src = pyf.read_text(encoding="utf-8", errors="ignore")
        if not score_p2b_adoption._script_runs_tool(src, tool, subcmds):
            continue
        base = pyf.name.split("__")[-1]
        pat = re.compile(rf"\bpython3?\b[^\n;&|]*\b{re.escape(base)}\b")
        for ev in events:
            cmd = ev.get("command") or ""
            if pat.search(cmd) and ev.get("exit_code") == 0:
                return True
    return False


def _infer_city(cid: str, meta: dict[str, Any] | None) -> str:
    if meta and meta.get("city"):
        return str(meta["city"]).strip().lower()
    for part in cid.lower().split("_"):
        if part in _CITY_ABBR_MAP:
            return _CITY_ABBR_MAP[part]
    return "unknown"


def _score_attempt_in_memory(
    attempt_dir: Path,
    *,
    family: str,
    profile: str,
    arm: str,
    case_id: str,
    truth: dict[str, Any],
    audit: dict[str, Any],
    city: str,
) -> dict[str, Any]:
    """Score one attempt directory strictly read-only in memory."""
    rf = attempt_dir / "result.json"
    if not rf.is_file():
        raise FileNotFoundError(
            f"Missing result.json for {profile}/{family}/{arm}/{case_id}: {rf}"
        )
    res = json.loads(rf.read_text(encoding="utf-8"))
    if res.get("leaked") is True:
        raise ValueError(f"REFUSED: leaked=True in {rf}")

    ans_path = attempt_dir / "answer.json"
    ans: dict[str, Any] | None = None
    if ans_path.is_file():
        try:
            parsed = json.loads(ans_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                ans = parsed
        except (OSError, ValueError):
            ans = None

    if ans is None:
        n_ref = len(flatten(truth["answer"]))
        verdict = {
            "pass": False,
            "n_ok": 0,
            "n": n_ref,
            "missing_keys": n_ref,
            "extra_keys": 0,
            "values_over_tol": 0,
            "null_mismatch": 0,
            "worst_key": None,
            "worst_norm_dev": None,
        }
        diag = {
            "diagnosis_state": "no_valid_answer",
            "label": "no_valid_answer",
            "nearest_variant": None,
            "nearest_norm_dist": None,
            "ref_norm_dist": None,
            "nearest_trap": None,
            "nearest_trap_dist": None,
            "second_trap": None,
            "second_trap_dist": None,
            "trap_margin": None,
            "ambiguous_candidates": [],
        }
    else:
        verdict = score_answer(truth, ans)
        got_flat = flatten({str(k): val for k, val in ans.items()})
        diag = classify_failure(got_flat, verdict, truth, audit)

    ad = adoption_from_attempt(attempt_dir, family)
    invoked_subprocess_rc0 = (
        _detect_subprocess_rc0(attempt_dir, family) if ad["invoked_subprocess"] else False
    )
    active_tool_rc0 = bool(ad["invoked_shell_rc0"] or invoked_subprocess_rc0)
    fps_info = compute_fps_from_snapshots(attempt_dir, truth)

    return {
        "case": case_id,
        "family": family,
        "profile": profile,
        "arm": arm,
        "city": city,
        "termination": res.get("termination"),
        "llm_turns": res.get("llm_turns"),
        "completion_tokens": res.get("completion_tokens"),
        "prompt_tokens": res.get("prompt_tokens"),
        "seconds": res.get("seconds"),
        "leaked": bool(res.get("leaked", False)),
        "pass": bool(verdict["pass"]),
        "n_ok": verdict["n_ok"],
        "n": verdict["n"],
        "worst_key": verdict["worst_key"],
        "worst_norm_dev": verdict["worst_norm_dev"],
        "diagnosis_state": diag["diagnosis_state"],
        "label": diag["label"],
        "valid_adoption": bool(ad["valid"]),
        "adopted": bool(ad["adopted"]),
        "invoked_shell": bool(ad["invoked_shell"]),
        "invoked_shell_rc0": bool(ad["invoked_shell_rc0"]),
        "invoked_subprocess": bool(ad["invoked_subprocess"]),
        "invoked_subprocess_rc0": bool(invoked_subprocess_rc0),
        "active_tool_rc0": active_tool_rc0,
        "fps": fps_info["fps"],
        "regressed": fps_info["regressed"],
        "n_snapshots": fps_info["n_snapshots"],
    }


def _load_suite_cases(
    instances_dir: Path,
    families: Iterable[str],
    *,
    expected_n: int | None,
) -> tuple[
    dict[str, list[str]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, str],
    str,
]:
    """Load manifest, truth, audit, and city metadata for selected families (read-only)."""
    man_path = instances_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing suite manifest: {man_path}")
    man_sha = _sha256_file(man_path)
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    meta_by_case: dict[str, dict[str, Any]] = {
        str(m["case"]): m for m in manifest.get("instances", [])
    }

    cases_by_family: dict[str, list[str]] = {}
    truth_by_case: dict[str, dict[str, Any]] = {}
    audit_by_case: dict[str, dict[str, Any]] = {}
    city_by_case: dict[str, str] = {}

    for fam in families:
        cids = family_cases(instances_dir, fam)
        if not cids:
            raise ValueError(f"No {fam} cases found in {man_path}")
        if expected_n is not None and len(cids) != expected_n:
            raise ValueError(
                f"Family {fam} expected {expected_n} cases in {man_path}, got {len(cids)}"
            )
        cases_by_family[fam] = cids
        for cid in cids:
            cdir = instances_dir / cid
            tp = cdir / "hidden/truth.json"
            if not tp.is_file():
                raise FileNotFoundError(f"Missing truth.json for {cid}: {tp}")
            truth_by_case[cid] = json.loads(tp.read_text(encoding="utf-8"))
            ap = cdir / "hidden/audit.json"
            audit_by_case[cid] = (
                json.loads(ap.read_text(encoding="utf-8")) if ap.is_file() else {"variants": {}}
            )
            city_by_case[cid] = _infer_city(cid, meta_by_case.get(cid))

    return cases_by_family, meta_by_case, truth_by_case, audit_by_case, city_by_case, man_sha


def _effective_onesided_p(
    wald: dict[str, Any],
    *,
    direction: str,
    margin: float = 0.0,
) -> float:
    """Zero-variance Wald boundary helper (`se <= 1e-12` -> 0.0 if strictly favorable else 1.0)."""
    p_raw = wald.get("p_onesided")
    if p_raw is not None:
        return float(p_raw)
    theta = float(wald["theta"])
    if direction == "greater":
        return 0.0 if (theta + margin) > 1e-12 else 1.0
    if direction == "less":
        return 0.0 if (theta - margin) < -1e-12 else 1.0
    raise ValueError(f"Invalid direction: {direction!r}")


def _clean_wald(
    cell_diffs: dict[tuple[str, str], dict[str, float]],
    *,
    margin: float = 0.0,
    direction: str = "greater",
    ci_alpha_onesided: float = 0.025,
) -> dict[str, Any]:
    res = clustered_wald_from_cells(
        cell_diffs,
        margin=margin,
        direction=direction,
        ci_alpha_onesided=ci_alpha_onesided,
    )
    res.pop("_fam_clusters", None)
    res["p_effective"] = _effective_onesided_p(res, direction=direction, margin=margin)
    return res


def _extract_family_pass_diffs(
    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    families: list[str],
    profiles: tuple[str, ...],
    arm_a: str,
    arm_b: str,
    *,
    drop_transport_missing: bool = True,
    drop_wall_timeout: bool = False,
) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, int]]:
    """Build `{(family, profile): {case: pass_a - pass_b}}` and dropped pair counts."""
    cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
    dropped_by_cell: dict[str, int] = {}
    for fam in families:
        for prof in profiles:
            arm_map = records_by_cell[(fam, prof)]
            if arm_a not in arm_map or arm_b not in arm_map:
                raise KeyError(
                    f"Cell ({fam}, {prof}) missing required arm ({arm_a!r} or {arm_b!r}); "
                    f"present={sorted(arm_map)}"
                )
            ra = arm_map[arm_a]
            rb = arm_map[arm_b]
            common = sorted(set(ra.keys()) & set(rb.keys()))
            diffs: dict[str, float] = {}
            dropped = 0
            for cid in common:
                a_rec, b_rec = ra[cid], rb[cid]
                if drop_transport_missing and (
                    _is_transport_missing(a_rec) or _is_transport_missing(b_rec)
                ):
                    dropped += 1
                    continue
                if drop_wall_timeout and (
                    str(a_rec.get("termination") or "") == "wall_timeout"
                    or str(b_rec.get("termination") or "") == "wall_timeout"
                ):
                    dropped += 1
                    continue
                pa = 0.0 if _is_transport_missing(a_rec) else (1.0 if a_rec["pass"] else 0.0)
                pb = 0.0 if _is_transport_missing(b_rec) else (1.0 if b_rec["pass"] else 0.0)
                diffs[cid] = pa - pb
            cell_diffs[(fam, prof)] = diffs
            dropped_by_cell[f"{fam}:{prof}"] = dropped
    return cell_diffs, dropped_by_cell


def _extract_family_log_token_diffs(
    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    families: list[str],
    profiles: tuple[str, ...],
    arm_a: str,
    arm_b: str,
    *,
    drop_wall_timeout: bool = False,
) -> dict[tuple[str, str], dict[str, float]]:
    """Build `{(family, profile): {case: log(tok_a) - log(tok_b)}}` with fail-closed validation."""
    cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
    for fam in families:
        for prof in profiles:
            arm_map = records_by_cell[(fam, prof)]
            ra = arm_map[arm_a]
            rb = arm_map[arm_b]
            common = sorted(set(ra.keys()) & set(rb.keys()))
            diffs: dict[str, float] = {}
            for cid in common:
                a_rec, b_rec = ra[cid], rb[cid]
                if _is_transport_missing(a_rec) or _is_transport_missing(b_rec):
                    continue
                if drop_wall_timeout and (
                    str(a_rec.get("termination") or "") == "wall_timeout"
                    or str(b_rec.get("termination") or "") == "wall_timeout"
                ):
                    continue
                ta = _strict_completion_tokens(a_rec, cell=(fam, prof), arm=arm_a, cid=cid)
                tb = _strict_completion_tokens(b_rec, cell=(fam, prof), arm=arm_b, cid=cid)
                diffs[cid] = math.log(ta) - math.log(tb)
            cell_diffs[(fam, prof)] = diffs
    return cell_diffs


def _token_gmr_summary(
    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    families: list[str],
    profiles: tuple[str, ...],
    arm_a: str,
    arm_b: str,
    *,
    alpha_onesided: float = 0.025,
    drop_wall_timeout: bool = False,
) -> dict[str, Any]:
    diffs = _extract_family_log_token_diffs(
        records_by_cell,
        families,
        profiles,
        arm_a,
        arm_b,
        drop_wall_timeout=drop_wall_timeout,
    )
    w = _clean_wald(diffs, margin=0.0, direction="less", ci_alpha_onesided=alpha_onesided)
    w["gmr"] = round(math.exp(w["theta"]), 4)
    w["gmr_ci95"] = [round(math.exp(w["ci95"][0]), 4), round(math.exp(w["ci95"][1]), 4)]
    w["pct_change"] = round((math.exp(w["theta"]) - 1.0) * 100.0, 2)
    return w


def _summarize_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    non_tr = [r for r in rows if not _is_transport_missing(r)]
    n_non_tr = len(non_tr)
    n_pass_all = sum(1 for r in rows if r["pass"])
    n_pass_non_tr = sum(1 for r in non_tr if r["pass"])
    valid_ad = [r for r in rows if r["valid_adoption"]]
    n_ad = sum(1 for r in valid_ad if r["adopted"])
    n_rc0 = sum(1 for r in valid_ad if r["adopted"] and r["active_tool_rc0"])
    terms = Counter(str(r.get("termination") or "unknown") for r in rows)
    states = Counter(str(r.get("diagnosis_state") or "unknown") for r in rows)
    labels = Counter(str(r.get("label") or "unknown") for r in rows)
    toks = [
        int(r["completion_tokens"])
        for r in non_tr
        if isinstance(r.get("completion_tokens"), (int, float))
        and not isinstance(r.get("completion_tokens"), bool)
        and int(r["completion_tokens"]) > 0
    ]
    fps_vals = [int(r["fps"]) for r in non_tr if r.get("fps") is not None]
    reg_cnt = sum(1 for r in non_tr if r.get("regressed"))
    return {
        "n": n,
        "n_non_transport": n_non_tr,
        "passed": n_pass_all,
        "passed_non_transport": n_pass_non_tr,
        "pass_rate_non_transport": round(n_pass_non_tr / n_non_tr, 6) if n_non_tr else None,
        "pass_rate_itt": round(n_pass_all / n, 6),
        "n_valid_adoption": len(valid_ad),
        "n_adopted": n_ad,
        "adoption_rate": round(n_ad / len(valid_ad), 6) if valid_ad else None,
        "n_adopted_rc0": n_rc0,
        "rc0_given_adopted": round(n_rc0 / n_ad, 6) if n_ad else None,
        "terminations": dict(sorted(terms.items())),
        "five_state_counts": dict(sorted(states.items())),
        "diagnosis_labels": dict(sorted(labels.items())),
        "avg_turns": round(sum(int(r.get("llm_turns") or 0) for r in non_tr) / n_non_tr, 2)
        if n_non_tr
        else None,
        "avg_completion_tokens": round(sum(toks) / len(toks), 1) if toks else None,
        "avg_fps": round(sum(fps_vals) / len(fps_vals), 2) if fps_vals else None,
        "n_regressed": reg_cnt,
    }


def _city_cluster_means(
    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    families: list[str],
    profiles: tuple[str, ...],
    arm_a: str,
    arm_b: str,
    city_by_case: dict[str, str],
) -> dict[str, float]:
    """Compute equal-family-weighted mean paired pass difference per source city."""
    diffs, _ = _extract_family_pass_diffs(
        records_by_cell,
        families,
        profiles,
        arm_a,
        arm_b,
        drop_transport_missing=True,
        drop_wall_timeout=False,
    )
    by_city_fam: dict[str, dict[str, list[float]]] = {}
    for fam in families:
        common = sorted(set.intersection(*(set(diffs[(fam, p)].keys()) for p in profiles)))
        for cid in common:
            city = city_by_case.get(cid, "unknown")
            inst_mean = sum(diffs[(fam, p)][cid] for p in profiles) / len(profiles)
            by_city_fam.setdefault(city, {}).setdefault(fam, []).append(inst_mean)

    city_order = [c for c in SOURCE_CITIES if c in by_city_fam] + sorted(
        c for c in by_city_fam if c not in SOURCE_CITIES
    )
    city_means: dict[str, float] = {}
    for city in city_order:
        f_vals = [
            sum(vals) / len(vals)
            for fam, vals in by_city_fam[city].items()
            if vals
        ]
        if f_vals:
            city_means[city] = sum(f_vals) / len(f_vals)
    return city_means


def _summarize_city_cluster_values(city_means: dict[str, float]) -> dict[str, Any]:
    cities = list(city_means.keys())
    c_count = len(cities)
    if c_count == 0:
        return {"n_cities": 0, "city_means": {}, "mean": None, "se": None, "ci95_t": None, "n_cities_same_sign": 0}
    vals = [city_means[c] for c in cities]
    mean_val = sum(vals) / c_count
    if c_count >= 2:
        df = c_count - 1
        s2 = sum((x - mean_val) ** 2 for x in vals) / df
        se = math.sqrt(s2 / c_count)
        t_crit = _STUDENT_T_975.get(df, _norm_isf(0.025))
        ci95 = [round(mean_val - t_crit * se, 5), round(mean_val + t_crit * se, 5)]
    else:
        df = 0
        se = None
        t_crit = None
        ci95 = None
    same_sign = (
        sum(
            1
            for x in vals
            if (mean_val > 1e-12 and x > 1e-12) or (mean_val < -1e-12 and x < -1e-12)
        )
        if abs(mean_val) > 1e-12
        else 0
    )
    return {
        "n_cities": c_count,
        "df": df,
        "t_crit_95": round(t_crit, 6) if t_crit is not None else None,
        "city_means": {c: round(v, 6) for c, v in city_means.items()},
        "mean": round(mean_val, 6),
        "se": round(se, 6) if se is not None else None,
        "ci95_t": ci95,
        "n_cities_same_sign": same_sign,
    }


def _evaluate_confirmatory_branch(
    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    plan: dict[str, Any],
    profiles: tuple[str, ...],
    *,
    alpha_onesided: float,
    ni_margin: float,
    drop_transport_missing: bool,
    drop_wall_timeout: bool,
) -> dict[str, Any]:
    """Evaluate active confirmatory branch (IUT H6 / H7 / Holm / L=0 fallback) under one missingness policy."""
    n_le = int(plan["L"])
    n_gt = int(plan["G"])
    le_fams: list[str] = list(plan["h6_pred_le_0"])
    gt_fams: list[str] = list(plan["h6_pred_gt_0"])
    run_fams: list[str] = list(plan["run_families"])
    alpha = float(alpha_onesided)

    # 1. H6 (whenever L >= 1 and G >= 1; confirmatory IUT iff L == 2 and G == 2)
    h6_block: dict[str, Any]
    p_h6: float | None = None
    if n_le >= 1 and n_gt >= 1:
        d_75_gt, drop_gt = _extract_family_pass_diffs(
            records_by_cell,
            gt_fams,
            profiles,
            "a7_active",
            "a5_passive_ksys",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        d_75_le, drop_le = _extract_family_pass_diffs(
            records_by_cell,
            le_fams,
            profiles,
            "a7_active",
            "a5_passive_ksys",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        w_h6a = _clean_wald(d_75_gt, margin=0.0, direction="greater", ci_alpha_onesided=alpha)
        w_h6b = _clean_wald(d_75_le, margin=0.0, direction="less", ci_alpha_onesided=alpha)
        p_h6a = w_h6a["p_effective"]
        p_h6b = w_h6b["p_effective"]
        p_h6 = max(p_h6a, p_h6b)

        delta_h6 = float(w_h6a["theta"]) - float(w_h6b["theta"])
        se_delta = math.sqrt(float(w_h6a["se"]) ** 2 + float(w_h6b["se"]) ** 2)
        z_crit = _norm_isf(alpha)
        ci95_delta = [
            round(delta_h6 - z_crit * se_delta, 5),
            round(delta_h6 + z_crit * se_delta, 5),
        ]

        gt_gt_0 = {f: float(w_h6a["family_means"][f]) > 0.0 for f in gt_fams}
        le_le_0 = {f: float(w_h6b["family_means"][f]) <= 0.0 for f in le_fams}
        le_lt_0 = {f: float(w_h6b["family_means"][f]) < 0.0 for f in le_fams}

        h6_block = {
            "status": plan["H6"],
            "pred_gt_0_families": gt_fams,
            "pred_le_0_families": le_fams,
            "H6a_gt": {**w_h6a, "dropped_pairs_by_cell": drop_gt},
            "H6b_le": {**w_h6b, "dropped_pairs_by_cell": drop_le},
            "p_H6a": p_h6a,
            "p_H6b": p_h6b,
            "p_H6": p_h6,
            "delta_effect_size": {
                "role": "effect_size_only_not_confirmatory_test",
                "delta_h6": round(delta_h6, 6),
                "se": round(se_delta, 6),
                "ci95": ci95_delta,
            },
            "per_family_sign_agreement": {
                "pred_gt_0_gt_0": gt_gt_0,
                "pred_le_0_le_0": le_le_0,
                "pred_le_0_lt_0": le_lt_0,
                "all_predicted_signs_hold": all(gt_gt_0.values()) and all(le_le_0.values()),
                "all_strict_signs_hold": all(gt_gt_0.values()) and all(le_lt_0.values()),
            },
            "tested_confirmatory": False,
            "rejected": False,
        }
    else:
        h6_block = {
            "status": "not_defined",
            "tested_confirmatory": False,
            "rejected": False,
        }

    # 2. H7 (whenever L >= 1; confirmatory on le_fams, single_family when L == 1)
    h7_block: dict[str, Any]
    p_h7: float | None = None
    if n_le >= 1:
        d_tf7_le, drop_tf7 = _extract_family_pass_diffs(
            records_by_cell,
            le_fams,
            profiles,
            "a7_tf",
            "a7_active",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        w_h7 = _clean_wald(d_tf7_le, margin=0.0, direction="greater", ci_alpha_onesided=alpha)
        p_h7 = w_h7["p_effective"]

        d_tf_pl, drop_tf_pl = _extract_family_pass_diffs(
            records_by_cell,
            le_fams,
            profiles,
            "a7_tf",
            "a7_placebo",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        d_pl_7, drop_pl_7 = _extract_family_pass_diffs(
            records_by_cell,
            le_fams,
            profiles,
            "a7_placebo",
            "a7_active",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        d_tf_5, drop_tf_5 = _extract_family_pass_diffs(
            records_by_cell,
            le_fams,
            profiles,
            "a7_tf",
            "a5_passive_ksys",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        w_tf_pl = _clean_wald(d_tf_pl, margin=0.0, direction="greater", ci_alpha_onesided=alpha)
        w_pl_7 = _clean_wald(d_pl_7, margin=0.0, direction="greater", ci_alpha_onesided=alpha)
        w_tf_5 = _clean_wald(d_tf_5, margin=ni_margin, direction="greater", ci_alpha_onesided=alpha)

        h7_block = {
            "status": plan["H7"],
            "families": le_fams,
            "single_family": (n_le == 1),
            "wald": {
                **w_h7,
                "dropped_pairs_by_cell": drop_tf7,
                "direction_heterogeneity": _cell_direction_heterogeneity(
                    w_h7["cell_means"], w_h7["theta"]
                ),
            },
            "p_H7": p_h7,
            "descriptive_companions": {
                "note": "Strictly descriptive companions outside confirmatory FWER (Q2-7/Q4-7).",
                "a7_tf_minus_a7_placebo": {**w_tf_pl, "dropped_pairs_by_cell": drop_tf_pl},
                "a7_placebo_minus_a7_active": {**w_pl_7, "dropped_pairs_by_cell": drop_pl_7},
                "a7_tf_minus_a5_passive_ksys": {**w_tf_5, "dropped_pairs_by_cell": drop_tf_5},
            },
            "tested_confirmatory": False,
            "rejected": False,
        }
    else:
        h7_block = {
            "status": "not_defined",
            "tested_confirmatory": False,
            "rejected": False,
        }

    # 3. Exhaustive (L, G) Multiple-Testing & Fallback Decisions
    holm_block: dict[str, Any] | None = None
    fallback_block: dict[str, Any] | None = None

    if n_le == 2 and n_gt == 2 and plan["H6"] == "confirmatory_iut":
        assert p_h6 is not None and p_h7 is not None
        holm_block = bretz_graphical_holm(
            {"H6": p_h6, "H7": p_h7},
            alpha=alpha,
            weights={"H6": 0.5, "H7": 0.5},
            transitions={"H6": {"H7": 1.0}, "H7": {"H6": 1.0}},
        )
        h6_rej = bool(holm_block["rejected_set"]["H6"])
        h7_rej = bool(holm_block["rejected_set"]["H7"])
        h6_block["tested_confirmatory"] = True
        h6_block["rejected"] = h6_rej
        h6_block["local_alpha"] = holm_block["rejected_local_alpha"].get("H6")
        h7_block["tested_confirmatory"] = True
        h7_block["rejected"] = h7_rej
        h7_block["local_alpha"] = holm_block["rejected_local_alpha"].get("H7")
        decisions = {
            "branch": "L2_G2_holm_H6_H7",
            "alpha_rule": plan["alpha"],
            "H6_tested_confirmatory": True,
            "H6_rejected": h6_rej,
            "H7_tested_confirmatory": True,
            "H7_rejected": h7_rej,
            "H3_P2b_rejected": None,
            "H1_P2b_tested": False,
            "H1_P2b_rejected": None,
        }
    elif n_le >= 1:
        assert p_h7 is not None
        h7_rej = bool(p_h7 <= alpha + 1e-15)
        h6_block["tested_confirmatory"] = False
        h6_block["rejected"] = False
        h6_block["confirmatory_alpha"] = 0.0
        h7_block["tested_confirmatory"] = True
        h7_block["rejected"] = h7_rej
        h7_block["confirmatory_alpha"] = alpha
        decisions = {
            "branch": f"L{n_le}_G{n_gt}_H7_only",
            "alpha_rule": plan["alpha"],
            "H6_tested_confirmatory": False,
            "H6_rejected": False,
            "H7_tested_confirmatory": True,
            "H7_rejected": h7_rej,
            "H3_P2b_rejected": None,
            "H1_P2b_tested": False,
            "H1_P2b_rejected": None,
        }
    elif plan.get("fallback_endpoint") == "H3-P2b_then_H1-P2b_fixed_sequence" and run_fams:
        d_54_run, drop_54 = _extract_family_pass_diffs(
            records_by_cell,
            run_fams,
            profiles,
            "a5_passive_ksys",
            "a4_inspect",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        d_75_run, drop_75 = _extract_family_pass_diffs(
            records_by_cell,
            run_fams,
            profiles,
            "a7_active",
            "a5_passive_ksys",
            drop_transport_missing=drop_transport_missing,
            drop_wall_timeout=drop_wall_timeout,
        )
        w_h3 = _clean_wald(d_54_run, margin=0.0, direction="greater", ci_alpha_onesided=alpha)
        p_h3 = w_h3["p_effective"]
        h3_rej = bool(p_h3 <= alpha + 1e-15)

        w_h1 = _clean_wald(d_75_run, margin=ni_margin, direction="greater", ci_alpha_onesided=alpha)
        p_h1 = w_h1["p_effective"]
        h1_tested = h3_rej
        h1_rej = bool(h1_tested and p_h1 <= alpha + 1e-15)

        w_h1_5pp = _clean_wald(d_75_run, margin=0.050, direction="greater", ci_alpha_onesided=alpha)
        p_h1_5pp = w_h1_5pp["p_effective"]
        h1_5pp_rej = bool(h1_tested and p_h1_5pp <= alpha + 1e-15)

        fallback_block = {
            "endpoint": "H3-P2b_then_H1-P2b_fixed_sequence",
            "families": run_fams,
            "alpha_onesided": alpha,
            "ni_margin": ni_margin,
            "H3_P2b": {
                **w_h3,
                "p_H3_P2b": p_h3,
                "alpha_onesided": alpha,
                "rejected": h3_rej,
                "dropped_pairs_by_cell": drop_54,
                "direction_heterogeneity": _cell_direction_heterogeneity(
                    w_h3["cell_means"], w_h3["theta"]
                ),
            },
            "H1_P2b": {
                **w_h1,
                "p_H1_P2b": p_h1,
                "alpha_onesided": alpha,
                "tested_after_h3_gate": h1_tested,
                "blocked_by_h3_gate": not h1_tested,
                "rejected": h1_rej,
                "dropped_pairs_by_cell": drop_75,
                "direction_heterogeneity": _cell_direction_heterogeneity(
                    w_h1["cell_means"], w_h1["theta"]
                ),
            },
            "H1_P2b_sensitivity_5pp": {
                **w_h1_5pp,
                "p_H1_P2b_5pp": p_h1_5pp,
                "tested_after_h3_gate": h1_tested,
                "rejected_at_5pp": h1_5pp_rej,
            },
            "descriptive_h1_superiority_ci95_gt_0": bool(w_h1["ci95"][0] > 0.0),
        }
        decisions = {
            "branch": f"L0_G{n_gt}_fallback_H3_then_H1",
            "alpha_rule": plan["alpha"],
            "H6_tested_confirmatory": False,
            "H6_rejected": False,
            "H7_tested_confirmatory": False,
            "H7_rejected": False,
            "H3_P2b_rejected": h3_rej,
            "H1_P2b_tested": h1_tested,
            "H1_P2b_rejected": h1_rej,
        }
    else:
        decisions = {
            "branch": "no_confirmatory_test",
            "alpha_rule": plan["alpha"],
            "H6_tested_confirmatory": False,
            "H6_rejected": False,
            "H7_tested_confirmatory": False,
            "H7_rejected": False,
            "H3_P2b_rejected": None,
            "H1_P2b_tested": False,
            "H1_P2b_rejected": None,
        }

    return {
        "alpha_onesided": alpha,
        "ni_margin": ni_margin,
        "missingness_policy": {
            "drop_transport_missing": drop_transport_missing,
            "drop_wall_timeout": drop_wall_timeout,
        },
        "decisions": decisions,
        "holm": holm_block,
        "H6": h6_block,
        "H7": h7_block,
        "fallback": fallback_block,
    }


def run_pilot_analysis(
    *,
    labels_path: Path,
    label_run_root: Path,
    pilot_run_root: Path,
    instances_dir: Path,
    profiles: tuple[str, ...] = PROFILES,
    expected_n: int | None = 12,
    repo_root: Path = REPO_ROOT,
    demote_drifted_probe_families: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run P2b pilot qualification & plan handoff (`p2b-pilot-v1`), strictly read-only.

    REQ-006 C1 invariant: executes `score_p2b_adoption.assert_labels_locked` strictly
    BEFORE opening `manifest.json`, `hidden/`, `result.json`, or `answer.json`.
    """
    # Step 0 (C1): Mandatory fail-closed pre-outcome lock gate BEFORE touching any outcome file.
    lock_info = score_p2b_adoption.assert_labels_locked(labels_path, label_run_root)

    if expected_n is not None and expected_n < 1:
        raise ValueError(f"expected_n must be >= 1, got {expected_n}")
    _assert_distinct_run_roots(label_run_root, pilot_run_root)
    labels_rep = json.loads(labels_path.read_text(encoding="utf-8"))
    validate_candidate_families(list((labels_rep.get("families") or {}).keys()), allow_empty=False)
    if set((labels_rep.get("families") or {}).keys()) != set(CANDIDATE_FAMILIES):
        raise ValueError(
            f"labels.json must cover all {CANDIDATE_FAMILIES}, got {sorted(labels_rep.get('families') or {})}"
        )

    probe_check = verify_probe_materials(repo_root=repo_root)
    if not probe_check["ok"] and not demote_drifted_probe_families:
        raise ValueError(
            f"REFUSED (PREREG_V2B §2.7 B4): pinned probe material drifted: {probe_check['drifted_files']}"
        )

    cases_by_fam, _, truth_by_case, audit_by_case, city_by_case, man_sha = _load_suite_cases(
        instances_dir,
        FAMILY_ORDER,
        expected_n=expected_n,
    )

    records_dump: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    per_family_out: dict[str, Any] = {}
    qualified_families: list[str] = []

    for fam in FAMILY_ORDER:
        cids = cases_by_fam[fam]
        n_cases = len(cids)
        min_valid = math.ceil(MIN_VALID_FRAC * n_cases)

        # Determine optional arms present for all profiles in pilot_run_root
        arms_for_fam = list(PILOT_REQUIRED_ARMS)
        for opt_arm in PILOT_OPTIONAL_ARMS:
            if all((pilot_run_root / prof / fam / opt_arm).is_dir() for prof in profiles):
                arms_for_fam.append(opt_arm)

        fam_records: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
        records_dump[fam] = {}
        for prof in profiles:
            arm_map: dict[str, dict[str, dict[str, Any]]] = {}
            for arm in arms_for_fam:
                base_root = label_run_root if arm == "a7_active" else pilot_run_root
                arm_rows: dict[str, dict[str, Any]] = {}
                for cid in cids:
                    adir = base_root / prof / fam / arm / cid
                    arm_rows[cid] = _score_attempt_in_memory(
                        adir,
                        family=fam,
                        profile=prof,
                        arm=arm,
                        case_id=cid,
                        truth=truth_by_case[cid],
                        audit=audit_by_case[cid],
                        city=city_by_case[cid],
                    )
                arm_map[arm] = arm_rows
            fam_records[(fam, prof)] = arm_map
            records_dump[fam][prof] = arm_map

        # 1. Completeness gate
        non_tr_counts: dict[str, dict[str, int]] = {}
        paired_54_counts: dict[str, int] = {}
        paired_75_counts: dict[str, int] = {}
        completeness_ok = True
        for prof in profiles:
            non_tr_counts[prof] = {}
            for arm in PILOT_REQUIRED_ARMS:
                cnt = sum(
                    1 for cid in cids if not _is_transport_missing(fam_records[(fam, prof)][arm][cid])
                )
                non_tr_counts[prof][arm] = cnt
                if cnt < min_valid:
                    completeness_ok = False
            p54 = sum(
                1
                for cid in cids
                if not _is_transport_missing(fam_records[(fam, prof)]["a5_passive_ksys"][cid])
                and not _is_transport_missing(fam_records[(fam, prof)]["a4_inspect"][cid])
            )
            p75 = sum(
                1
                for cid in cids
                if not _is_transport_missing(fam_records[(fam, prof)]["a7_active"][cid])
                and not _is_transport_missing(fam_records[(fam, prof)]["a5_passive_ksys"][cid])
            )
            paired_54_counts[prof] = p54
            paired_75_counts[prof] = p75
            if p54 < min_valid or p75 < min_valid:
                completeness_ok = False

        # 2. Paired contrasts (a5 - a4, and descriptive theta75 = a7 - a5)
        d_54_fam, drop_54 = _extract_family_pass_diffs(
            fam_records, [fam], profiles, "a5_passive_ksys", "a4_inspect", drop_transport_missing=True
        )
        d_75_fam, drop_75 = _extract_family_pass_diffs(
            fam_records, [fam], profiles, "a7_active", "a5_passive_ksys", drop_transport_missing=True
        )
        common_54 = set.intersection(*(set(d_54_fam[(fam, p)].keys()) for p in profiles))
        common_75 = set.intersection(*(set(d_75_fam[(fam, p)].keys()) for p in profiles))
        w_54 = (
            {**_clean_wald(d_54_fam, margin=0.0, direction="greater"), "dropped_pairs_by_cell": drop_54}
            if len(common_54) >= 2
            else None
        )
        w_75 = (
            {**_clean_wald(d_75_fam, margin=0.0, direction="greater"), "dropped_pairs_by_cell": drop_75}
            if len(common_75) >= 2
            else None
        )
        if len(common_54) < 2 or len(common_75) < 2:
            completeness_ok = False

        # Per-model and pooled non-transport pass rates
        per_arm_summary: dict[str, Any] = {}
        rate_a4: dict[str, float | None] = {}
        rate_a5: dict[str, float | None] = {}
        rate_a7: dict[str, float | None] = {}
        five_state_by_arm: dict[str, dict[str, int]] = {}
        for arm in arms_for_fam:
            by_prof = {
                prof: _summarize_arm_rows([fam_records[(fam, prof)][arm][cid] for cid in cids])
                for prof in profiles
            }
            pooled_rows = [
                fam_records[(fam, prof)][arm][cid] for prof in profiles for cid in cids
            ]
            pooled_sum = _summarize_arm_rows(pooled_rows)
            per_arm_summary[arm] = {"pooled": pooled_sum, "per_model": by_prof}
            five_state_by_arm[arm] = pooled_sum["five_state_counts"]
        for prof in profiles:
            rate_a4[prof] = per_arm_summary["a4_inspect"]["per_model"][prof]["pass_rate_non_transport"]
            rate_a5[prof] = per_arm_summary["a5_passive_ksys"]["per_model"][prof]["pass_rate_non_transport"]
            rate_a7[prof] = per_arm_summary["a7_active"]["per_model"][prof]["pass_rate_non_transport"]

        # §1.2(2) Gate (i): knowledge_manipulation_ge_10pp
        gate_i = bool(w_54 is not None and float(w_54["theta"]) >= 0.10 - 1e-12)

        # §1.2(2) Gate (ii): non_ceiling_a4_le_60pct
        if all(rate_a4[p] is not None for p in profiles):
            pooled_a4 = sum(float(rate_a4[p]) for p in profiles) / len(profiles)
            gate_ii = bool(pooled_a4 <= 0.60 + 1e-12)
        else:
            pooled_a4 = None
            gate_ii = False

        # §1.2(2) Gate (iii): non_saturated_a5_a7
        if all(rate_a5[p] is not None and rate_a7[p] is not None for p in profiles):
            gate_iii = any(
                not (
                    float(rate_a5[p]) >= 0.90 - 1e-12
                    and float(rate_a7[p]) >= 0.90 - 1e-12
                )
                for p in profiles
            )
        else:
            gate_iii = False

        # §1.2(2) Gate (iv): tool_validity_ok
        tool_rel = f"tools_rq2/{FAMILY_TOOL[fam]}"
        o1_o6_tool_sha_ok = bool(probe_check["checked_files"][tool_rel]["ok"])
        valid_key = f"valid_via_{Path(FAMILY_TOOL[fam]).stem}_tool"
        fixture_rc0_count = 0
        for cid in cids:
            qg = audit_by_case[cid].get("quality_gate") or {}
            vdet = (qg.get("valid_details") or {}).get(valid_key) or {}
            if qg.get("valid_ok") is True and vdet.get("ok") is True:
                fixture_rc0_count += 1
        fixture_rc0_rate = fixture_rc0_count / n_cases

        valid_a7_rows = [
            fam_records[(fam, prof)]["a7_active"][cid]
            for prof in profiles
            for cid in cids
            if fam_records[(fam, prof)]["a7_active"][cid]["valid_adoption"]
        ]
        n_pilot_adopted = sum(1 for r in valid_a7_rows if r["adopted"])
        n_pilot_rc0 = sum(1 for r in valid_a7_rows if r["adopted"] and r["active_tool_rc0"])
        pilot_only_rc0_rate = (n_pilot_rc0 / n_pilot_adopted) if n_pilot_adopted > 0 else None
        combined_rc0_rate = (fixture_rc0_count + n_pilot_rc0) / (n_cases + n_pilot_adopted)
        gate_iv = bool(
            o1_o6_tool_sha_ok
            and fixture_rc0_rate >= 0.90 - 1e-12
            and combined_rc0_rate >= 0.90 - 1e-12
        )

        qualified = bool(completeness_ok and gate_i and gate_ii and gate_iii and gate_iv)
        if qualified:
            qualified_families.append(fam)

        lbl_fam = labels_rep["families"][fam]
        lbl_tel = (labels_rep.get("telemetry") or {}).get(fam)
        if lbl_tel is None:
            lbl_tel = family_telemetry(lbl_fam)

        per_family_out[fam] = {
            "family": fam,
            "tool": FAMILY_TOOL[fam],
            "n_cases": n_cases,
            "locked_label": lbl_fam["label"],
            "pilot_adoption": {
                "pooled_adoption": lbl_fam["pooled_adoption"],
                "per_model_adoption": lbl_fam["per_model_adoption"],
                "telemetry": lbl_tel,
                "reason": lbl_fam.get("reason"),
            },
            "qualified": qualified,
            "gates": {
                "completeness_ok": completeness_ok,
                "knowledge_manipulation_ge_10pp": gate_i,
                "non_ceiling_a4_le_60pct": gate_ii,
                "non_saturated_a5_a7": gate_iii,
                "tool_validity_ok": gate_iv,
            },
            "gate_metrics": {
                "min_valid_per_model": min_valid,
                "n_non_transport_by_model_arm": non_tr_counts,
                "paired_54_by_model": paired_54_counts,
                "paired_75_by_model": paired_75_counts,
                "pooled_a4": round(pooled_a4, 6) if pooled_a4 is not None else None,
                "per_model_a4": rate_a4,
                "per_model_a5": rate_a5,
                "per_model_a7": rate_a7,
                "o1_o6_tool_sha_ok": o1_o6_tool_sha_ok,
                "fixture_valid_key": valid_key,
                "fixture_rc0_count": fixture_rc0_count,
                "fixture_rc0_rate": round(fixture_rc0_rate, 6),
                "n_pilot_adopted": n_pilot_adopted,
                "n_pilot_rc0": n_pilot_rc0,
                "pilot_only_rc0_rate": round(pilot_only_rc0_rate, 6)
                if pilot_only_rc0_rate is not None
                else None,
                "combined_rc0_rate": round(combined_rc0_rate, 6),
            },
            "a5_minus_a4": w_54,
            "theta75": w_75,
            "per_arm": per_arm_summary,
            "five_state_counts": five_state_by_arm,
            "tool_encapsulation_note": TOOL_ENCAPSULATION_NOTES[fam],
        }

    _, plan = _apply_b4_demotion(
        labels_rep["families"],
        set(qualified_families),
        probe_check["drifted_families"] if demote_drifted_probe_families else [],
    )
    conf_seeds = (
        resolve_confirmatory_seeds_pure(plan["run_families"])
        if plan["stage4_confirmatory_generation"]
        else {}
    )

    body = {
        "schema_version": PILOT_SCHEMA_VERSION,
        "kind": "pilot_qualification",
        "analyzed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels_report_sha256": lock_info["labels_report_sha256"],
        "label_trajectory_tree": lock_info["trajectory_tree"],
        "profiles": list(profiles),
        "expected_n": expected_n,
        "probe_materials_check": probe_check,
        "qualified_families": qualified_families,
        "disqualified_families": [f for f in FAMILY_ORDER if f not in qualified_families],
        "families": per_family_out,
        "confirmatory_plan": plan,
        "confirmatory_seeds": conf_seeds,
        "provenance": {
            "instances_dir": str(instances_dir),
            "instances_manifest_sha256": man_sha,
            "labels_path": str(labels_path),
            "label_run_root": str(label_run_root),
            "pilot_run_root": str(pilot_run_root),
        },
    }
    return _finalize_report(body), records_dump


def run_confirmatory_analysis(
    *,
    labels_path: Path,
    label_run_root: Path,
    run_root: Path,
    instances_dir: Path,
    pilot_report_path: Path | None = None,
    qualified: str | Iterable[str] | None = None,
    profiles: tuple[str, ...] = PROFILES,
    expected_n: int | None = 50,
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    repo_root: Path = REPO_ROOT,
    demote_drifted_probe_families: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run P2b Stage-4 confirmatory unblinding analysis (`p2b-confirmatory-v1`), strictly read-only.

    REQ-006 C1 invariant: executes `score_p2b_adoption.assert_labels_locked` strictly
    BEFORE opening `manifest.json`, `pilot_report`, `hidden/`, `result.json`, or `answer.json`.
    """
    # Step 0 (C1): Mandatory fail-closed pre-outcome lock gate BEFORE touching any outcome file.
    lock_info = score_p2b_adoption.assert_labels_locked(labels_path, label_run_root)

    if expected_n is not None and expected_n < 1:
        raise ValueError(f"expected_n must be >= 1, got {expected_n}")
    if not (0.0 < alpha_onesided < 0.5):
        raise ValueError(f"alpha_onesided must be in (0, 0.5), got {alpha_onesided}")
    if ni_margin < 0.0:
        raise ValueError(f"ni_margin must be >= 0, got {ni_margin}")
    if pilot_report_path is None and qualified is None:
        raise ValueError("Confirmatory mode requires at least one of --pilot-report or --qualified")

    labels_rep = json.loads(labels_path.read_text(encoding="utf-8"))
    validate_candidate_families(list((labels_rep.get("families") or {}).keys()), allow_empty=False)
    if set((labels_rep.get("families") or {}).keys()) != set(CANDIDATE_FAMILIES):
        raise ValueError(
            f"labels.json must cover all {CANDIDATE_FAMILIES}, got {sorted(labels_rep.get('families') or {})}"
        )

    probe_check = verify_probe_materials(repo_root=repo_root)
    if not probe_check["ok"] and not demote_drifted_probe_families:
        raise ValueError(
            f"REFUSED (PREREG_V2B §2.7 B4): pinned probe material drifted: {probe_check['drifted_files']}"
        )

    pilot_rep: dict[str, Any] | None = None
    q_from_report: list[str] | None = None
    if pilot_report_path is not None:
        pilot_rep = json.loads(pilot_report_path.read_text(encoding="utf-8"))
        if pilot_rep.get("schema_version") != PILOT_SCHEMA_VERSION or not verify_report(pilot_rep):
            raise ValueError(
                f"REFUSED: {pilot_report_path} is not an integrity-verified {PILOT_SCHEMA_VERSION} report"
            )
        if pilot_rep.get("labels_report_sha256") != lock_info["labels_report_sha256"]:
            raise ValueError(
                "REFUSED: pilot_report labels_report_sha256 does not match locked labels.json"
            )
        q_from_report = validate_candidate_families(
            pilot_rep["qualified_families"], allow_empty=True
        )

    q_from_arg: list[str] | None = None
    if qualified is not None:
        q_from_arg = validate_candidate_families(qualified, allow_empty=True)

    if q_from_report is not None and q_from_arg is not None and q_from_report != q_from_arg:
        raise ValueError(
            f"Mismatch between --pilot-report qualified_families ({q_from_report}) and --qualified ({q_from_arg})"
        )

    qualified_list = q_from_report if q_from_report is not None else (q_from_arg or [])
    qualified_set = set(qualified_list)

    _, plan = _apply_b4_demotion(
        labels_rep["families"],
        qualified_set,
        probe_check["drifted_families"] if demote_drifted_probe_families else [],
    )
    if pilot_rep is not None and not demote_drifted_probe_families:
        if pilot_rep.get("confirmatory_plan") != plan:
            raise ValueError(
                "REFUSED: recomputed confirmatory_plan differs from pilot_report['confirmatory_plan']"
            )

    run_fams: list[str] = list(plan["run_families"])
    if not run_fams:
        raise ValueError("No qualified families; Stage 4 confirmatory analysis is not defined")

    cases_by_fam, _, truth_by_case, audit_by_case, city_by_case, man_sha = _load_suite_cases(
        instances_dir,
        run_fams,
        expected_n=expected_n,
    )

    h7_fams_set = set(plan["H7_families"])
    n_le = int(plan["L"])
    n_gt = int(plan["G"])
    le_fams = list(plan["h6_pred_le_0"])
    gt_fams = list(plan["h6_pred_gt_0"])

    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    records_dump: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    arms_by_family: dict[str, list[str]] = {}

    for fam in run_fams:
        cids = cases_by_fam[fam]
        if fam in h7_fams_set:
            req_arms = list(CONFIRMATORY_H7_ARMS)
        elif n_le >= 1:
            req_arms = list(CONFIRMATORY_BASE_ARMS) + ["a7_tf"]
        else:
            req_arms = list(CONFIRMATORY_BASE_ARMS)

        arms_for_fam = list(req_arms)
        for opt_arm in CONFIRMATORY_OPTIONAL_ARMS:
            if opt_arm in arms_for_fam:
                continue
            if all((run_root / prof / fam / opt_arm).is_dir() for prof in profiles):
                arms_for_fam.append(opt_arm)
        arms_by_family[fam] = arms_for_fam

        records_dump[fam] = {}
        for prof in profiles:
            arm_map: dict[str, dict[str, dict[str, Any]]] = {}
            for arm in arms_for_fam:
                arm_rows: dict[str, dict[str, Any]] = {}
                for cid in cids:
                    adir = run_root / prof / fam / arm / cid
                    arm_rows[cid] = _score_attempt_in_memory(
                        adir,
                        family=fam,
                        profile=prof,
                        arm=arm,
                        case_id=cid,
                        truth=truth_by_case[cid],
                        audit=audit_by_case[cid],
                        city=city_by_case[cid],
                    )
                arm_map[arm] = arm_rows
            records_by_cell[(fam, prof)] = arm_map
            records_dump[fam][prof] = arm_map

    # 1. Primary confirmatory evaluation + mandatory missingness sensitivities
    primary = _evaluate_confirmatory_branch(
        records_by_cell,
        plan,
        profiles,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        drop_transport_missing=True,
        drop_wall_timeout=False,
    )
    sens_itt = _evaluate_confirmatory_branch(
        records_by_cell,
        plan,
        profiles,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        drop_transport_missing=False,
        drop_wall_timeout=False,
    )
    sens_wt = _evaluate_confirmatory_branch(
        records_by_cell,
        plan,
        profiles,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        drop_transport_missing=True,
        drop_wall_timeout=True,
    )

    # 2. Descriptive label-transfer check (PREREG_V2B §2.7 N1 — never reassigns pilot labels)
    label_transfer_check: dict[str, Any] = {}
    for fam in run_fams:
        fr = collect_family(run_root, fam, cases_by_fam[fam])
        tel = family_telemetry(fr)
        pilot_lbl = labels_rep["families"][fam]["label"]
        conf_lbl = fr["label"]
        label_transfer_check[fam] = {
            "pilot_locked_label": pilot_lbl,
            "confirmatory_observed_label": conf_lbl,
            "stayed_in_pilot_class": (pilot_lbl == conf_lbl),
            "pooled_adoption": fr["pooled_adoption"],
            "per_model_adoption": fr["per_model_adoption"],
            "telemetry": tel,
            "reason": fr["reason"],
        }

    # 3. City-clustered robustness sensitivity (Q4-6, Student-t_{C-1})
    city_clustered: dict[str, Any] = {}
    if n_le >= 1 and n_gt >= 1:
        cm_gt = _city_cluster_means(
            records_by_cell, gt_fams, profiles, "a7_active", "a5_passive_ksys", city_by_case
        )
        cm_le = _city_cluster_means(
            records_by_cell, le_fams, profiles, "a7_active", "a5_passive_ksys", city_by_case
        )
        common_cities = [c for c in cm_gt if c in cm_le]
        cm_delta = {c: cm_gt[c] - cm_le[c] for c in common_cities}
        city_clustered["H6a_gt"] = _summarize_city_cluster_values(cm_gt)
        city_clustered["H6b_le"] = _summarize_city_cluster_values(cm_le)
        city_clustered["Delta_H6"] = _summarize_city_cluster_values(cm_delta)
    if n_le >= 1:
        cm_h7 = _city_cluster_means(
            records_by_cell, le_fams, profiles, "a7_tf", "a7_active", city_by_case
        )
        cm_pl = _city_cluster_means(
            records_by_cell, le_fams, profiles, "a7_tf", "a7_placebo", city_by_case
        )
        city_clustered["H7_a7tf_minus_a7_le"] = _summarize_city_cluster_values(cm_h7)
        city_clustered["placebo_a7tf_minus_a7placebo_le"] = _summarize_city_cluster_values(cm_pl)
    if n_le == 0 and run_fams:
        cm_h3 = _city_cluster_means(
            records_by_cell, run_fams, profiles, "a5_passive_ksys", "a4_inspect", city_by_case
        )
        cm_h1 = _city_cluster_means(
            records_by_cell, run_fams, profiles, "a7_active", "a5_passive_ksys", city_by_case
        )
        city_clustered["H3_P2b_a5_minus_a4"] = _summarize_city_cluster_values(cm_h3)
        city_clustered["H1_P2b_a7_minus_a5"] = _summarize_city_cluster_values(cm_h1)

    # 4. Fail-closed completion-token GMRs via `_strict_completion_tokens`
    token_gmrs: dict[str, Any] = {
        "a7_over_a5_run_families": _token_gmr_summary(
            records_by_cell,
            run_fams,
            profiles,
            "a7_active",
            "a5_passive_ksys",
            alpha_onesided=alpha_onesided,
        ),
    }
    if gt_fams:
        token_gmrs["a7_over_a5_pred_gt_0"] = _token_gmr_summary(
            records_by_cell,
            gt_fams,
            profiles,
            "a7_active",
            "a5_passive_ksys",
            alpha_onesided=alpha_onesided,
        )
    if le_fams:
        token_gmrs["a7_over_a5_pred_le_0"] = _token_gmr_summary(
            records_by_cell,
            le_fams,
            profiles,
            "a7_active",
            "a5_passive_ksys",
            alpha_onesided=alpha_onesided,
        )
        token_gmrs["a7tf_over_a7_pred_le_0"] = _token_gmr_summary(
            records_by_cell,
            le_fams,
            profiles,
            "a7_tf",
            "a7_active",
            alpha_onesided=alpha_onesided,
        )
        token_gmrs["a7tf_over_a5_pred_le_0"] = _token_gmr_summary(
            records_by_cell,
            le_fams,
            profiles,
            "a7_tf",
            "a5_passive_ksys",
            alpha_onesided=alpha_onesided,
        )
        token_gmrs["a7tf_over_a7placebo_pred_le_0"] = _token_gmr_summary(
            records_by_cell,
            le_fams,
            profiles,
            "a7_tf",
            "a7_placebo",
            alpha_onesided=alpha_onesided,
        )

    # 5. Missingness summary table across all scored arms on run_families
    all_seen_arms = sorted({a for fam in run_fams for a in arms_by_family[fam]})
    missingness_by_arm: dict[str, dict[str, Any]] = {
        a: {
            "total": 0,
            "transport_error": 0,
            "context_overflow": 0,
            "wall_timeout": 0,
            "max_steps": 0,
            "no_answer": 0,
            "api_error": 0,
            "by_cell": {},
        }
        for a in all_seen_arms
    }
    for fam in run_fams:
        cids = cases_by_fam[fam]
        for prof in profiles:
            cname = f"{fam}:{prof}"
            for arm in arms_by_family[fam]:
                mblk = missingness_by_arm[arm]
                c_counts = {
                    "total": len(cids),
                    "transport_error": 0,
                    "context_overflow": 0,
                    "wall_timeout": 0,
                    "max_steps": 0,
                    "no_answer": 0,
                    "api_error": 0,
                }
                for cid in cids:
                    term = str(records_by_cell[(fam, prof)][arm][cid].get("termination") or "")
                    mblk["total"] += 1
                    if term in TRANSPORT_MISSING_TERMINATIONS:
                        mblk["transport_error"] += 1
                        c_counts["transport_error"] += 1
                    elif term in c_counts:
                        mblk[term] += 1
                        c_counts[term] += 1
                mblk["by_cell"][cname] = c_counts

    any_arm_transport_gt_3pct = False
    for arm, mblk in missingness_by_arm.items():
        rate = mblk["transport_error"] / max(mblk["total"], 1)
        mblk["transport_missing_rate"] = round(rate, 5)
        if rate > 0.03:
            any_arm_transport_gt_3pct = True

    # 6. Per-family & per-model breakdowns + N6 & A10 disclosures
    selected_set = set(le_fams + gt_fams) if n_le >= 1 else set(run_fams)
    descriptive_only_set = set(plan["descriptive_only_families"])
    per_family_out: dict[str, Any] = {}
    for fam in run_fams:
        cids = cases_by_fam[fam]
        pilot_lbl = labels_rep["families"][fam]["label"]
        per_arm_fam: dict[str, Any] = {}
        for arm in arms_by_family[fam]:
            by_prof = {
                prof: _summarize_arm_rows([records_by_cell[(fam, prof)][arm][cid] for cid in cids])
                for prof in profiles
            }
            pooled = _summarize_arm_rows(
                [records_by_cell[(fam, prof)][arm][cid] for prof in profiles for cid in cids]
            )
            per_arm_fam[arm] = {"pooled": pooled, "per_model": by_prof}

        def _fam_contrast(arm_a: str, arm_b: str, *, direction: str = "greater") -> dict[str, Any]:
            d_all, _ = _extract_family_pass_diffs(
                records_by_cell, [fam], profiles, arm_a, arm_b, drop_transport_missing=True
            )
            pooled_w = _clean_wald(d_all, margin=0.0, direction=direction, ci_alpha_onesided=alpha_onesided)
            by_m = {}
            for prof in profiles:
                d_m, _ = _extract_family_pass_diffs(
                    records_by_cell, [fam], (prof,), arm_a, arm_b, drop_transport_missing=True
                )
                by_m[prof] = _clean_wald(
                    d_m, margin=0.0, direction=direction, ci_alpha_onesided=alpha_onesided
                )
            return {"pooled": pooled_w, "per_model": by_m}

        contrasts_fam: dict[str, Any] = {
            "theta75": _fam_contrast("a7_active", "a5_passive_ksys"),
            "a5_minus_a4": _fam_contrast("a5_passive_ksys", "a4_inspect"),
        }
        if "a7_tf" in arms_by_family[fam]:
            contrasts_fam["a7_tf_minus_a7_active"] = _fam_contrast("a7_tf", "a7_active")
            contrasts_fam["a7_tf_minus_a5_passive_ksys"] = _fam_contrast("a7_tf", "a5_passive_ksys")
        if "a7_tf" in arms_by_family[fam] and "a7_placebo" in arms_by_family[fam]:
            contrasts_fam["a7_tf_minus_a7_placebo"] = _fam_contrast("a7_tf", "a7_placebo")
            contrasts_fam["a7_placebo_minus_a7_active"] = _fam_contrast("a7_placebo", "a7_active")

        model_thetas = {
            prof: float(contrasts_fam["theta75"]["per_model"][prof]["theta"]) for prof in profiles
        }
        theta_vals = list(model_thetas.values())
        models_opposite_sign = bool(
            len(theta_vals) >= 2
            and any(v > 1e-12 for v in theta_vals)
            and any(v < -1e-12 for v in theta_vals)
        )
        disagrees_with_label: dict[str, bool] = {}
        for prof, tv in model_thetas.items():
            if pilot_lbl == "pred_gt_0":
                disagrees_with_label[prof] = tv <= 0.0
            elif pilot_lbl == "pred_le_0":
                disagrees_with_label[prof] = tv > 0.0
            else:
                disagrees_with_label[prof] = False

        per_family_out[fam] = {
            "family": fam,
            "tool": FAMILY_TOOL[fam],
            "n_cases": len(cids),
            "pilot_locked_label": pilot_lbl,
            "in_confirmatory_selection": fam in selected_set,
            "descriptive_only": fam in descriptive_only_set,
            "arms": arms_by_family[fam],
            "per_arm": per_arm_fam,
            "contrasts": contrasts_fam,
            "model_sign_disagreement": {
                "note": "PREREG_V2B §2.7 N6 per-model sign-disagreement disclosure.",
                "per_model_theta75": model_thetas,
                "models_opposite_sign": models_opposite_sign,
                "disagrees_with_pilot_label": disagrees_with_label,
                "any_sign_disagreement": models_opposite_sign or any(disagrees_with_label.values()),
            },
            "tool_encapsulation_note": TOOL_ENCAPSULATION_NOTES[fam],
        }

    per_model_out: dict[str, Any] = {}
    for prof in profiles:
        m_contrasts: dict[str, Any] = {
            "theta75_run_families": _clean_wald(
                _extract_family_pass_diffs(
                    records_by_cell, run_fams, (prof,), "a7_active", "a5_passive_ksys"
                )[0],
                margin=0.0,
                direction="greater",
                ci_alpha_onesided=alpha_onesided,
            ),
            "a5_minus_a4_run_families": _clean_wald(
                _extract_family_pass_diffs(
                    records_by_cell, run_fams, (prof,), "a5_passive_ksys", "a4_inspect"
                )[0],
                margin=0.0,
                direction="greater",
                ci_alpha_onesided=alpha_onesided,
            ),
        }
        if gt_fams:
            m_contrasts["H6a_gt"] = _clean_wald(
                _extract_family_pass_diffs(
                    records_by_cell, gt_fams, (prof,), "a7_active", "a5_passive_ksys"
                )[0],
                margin=0.0,
                direction="greater",
                ci_alpha_onesided=alpha_onesided,
            )
        if le_fams:
            m_contrasts["H6b_le"] = _clean_wald(
                _extract_family_pass_diffs(
                    records_by_cell, le_fams, (prof,), "a7_active", "a5_passive_ksys"
                )[0],
                margin=0.0,
                direction="less",
                ci_alpha_onesided=alpha_onesided,
            )
            m_contrasts["H7_a7tf_minus_a7_le"] = _clean_wald(
                _extract_family_pass_diffs(
                    records_by_cell, le_fams, (prof,), "a7_tf", "a7_active"
                )[0],
                margin=0.0,
                direction="greater",
                ci_alpha_onesided=alpha_onesided,
            )
        per_model_out[prof] = {"contrasts": m_contrasts}

    body = {
        "schema_version": CONFIRMATORY_SCHEMA_VERSION,
        "kind": "confirmatory_analysis",
        "analyzed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels_report_sha256": lock_info["labels_report_sha256"],
        "label_trajectory_tree": lock_info["trajectory_tree"],
        "pilot_report_sha256": pilot_rep["report_sha256"] if pilot_rep is not None else None,
        "profiles": list(profiles),
        "expected_n": expected_n,
        "alpha_onesided": alpha_onesided,
        "ni_margin": ni_margin,
        "probe_materials_check": probe_check,
        "qualified_families": qualified_list,
        "confirmatory_plan": plan,
        "primary": primary,
        "sensitivities": {
            "itt_transport_missing_as_fail": sens_itt,
            "wall_timeout_as_missing": sens_wt,
        },
        "label_transfer_check": label_transfer_check,
        "city_clustered_sensitivity": city_clustered,
        "token_gmrs": token_gmrs,
        "missingness": {
            "taxonomy": {
                "itt_fail": sorted(ITT_FAIL_TERMINATIONS),
                "transport_missing": sorted(TRANSPORT_MISSING_TERMINATIONS),
            },
            "any_arm_transport_missing_gt_3pct": any_arm_transport_gt_3pct,
            "by_arm": missingness_by_arm,
        },
        "per_family": per_family_out,
        "per_model": per_model_out,
        "tool_encapsulation_notes": {f: TOOL_ENCAPSULATION_NOTES[f] for f in run_fams},
        "provenance": {
            "instances_dir": str(instances_dir),
            "instances_manifest_sha256": man_sha,
            "labels_path": str(labels_path),
            "label_run_root": str(label_run_root),
            "run_root": str(run_root),
            "pilot_report_path": str(pilot_report_path) if pilot_report_path is not None else None,
        },
    }
    return _finalize_report(body), records_dump


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--mode",
        choices=("pilot", "confirmatory"),
        required=True,
        help="Analysis mode: pilot qualification (p2b-pilot-v1) or Stage-4 confirmatory unblinding (p2b-confirmatory-v1).",
    )
    ap.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "results/p2b_adoption/labels.json",
        help="Path to locked candidate_labels report (default: results/p2b_adoption/labels.json).",
    )
    ap.add_argument(
        "--label-run-root",
        type=Path,
        default=REPO_ROOT / "runs/p2b_pilot_a7_label",
        help="Path to locked pilot a7_active label block (default: runs/p2b_pilot_a7_label).",
    )
    ap.add_argument(
        "--instances-dir",
        type=Path,
        required=True,
        help="Instance suite directory containing manifest.json and hidden/.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSON report path (must lie outside all run roots).",
    )
    ap.add_argument(
        "--records-out",
        type=Path,
        default=None,
        help="Optional scored records dump JSON path (must lie outside all run roots).",
    )
    ap.add_argument(
        "--profiles",
        default="qwen4,gemma4",
        help="Comma-separated study model profiles (default: qwen4,gemma4).",
    )
    ap.add_argument(
        "--allow-partial-profiles",
        action="store_true",
        help="Unit-test-only flag allowing a strict subset of study profiles.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing --out or --records-out file.",
    )
    # Pilot-mode flags
    ap.add_argument(
        "--pilot-run-root",
        type=Path,
        default=None,
        help="[--mode pilot] Run root holding non-label pilot arms (e.g. runs/p2b_pilot_arms).",
    )
    # Confirmatory-mode flags
    ap.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="[--mode confirmatory] Run root holding Stage-4 confirmatory arms.",
    )
    ap.add_argument(
        "--pilot-report",
        type=Path,
        default=None,
        help="[--mode confirmatory] Path to p2b_pilot_report.json (alternative or check alongside --qualified).",
    )
    ap.add_argument(
        "--qualified",
        default=None,
        help="[--mode confirmatory] Comma-separated qualified candidate families from N4,P,V,F,H.",
    )
    ap.add_argument(
        "--expected-n",
        type=int,
        default=None,
        help="Expected cases per family (default: 12 for pilot, 50 for confirmatory).",
    )
    ap.add_argument(
        "--alpha-onesided",
        type=float,
        default=0.025,
        help="[--mode confirmatory] One-sided familywise alpha (default: 0.025).",
    )
    ap.add_argument(
        "--ni-margin",
        type=float,
        default=0.075,
        help="[--mode confirmatory] Non-inferiority margin delta for L=0 H1-P2b fallback (default: 0.075).",
    )
    return ap


def _write_json_checked(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"REFUSED: {path} already exists; pass --overwrite to replace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    profiles = validate_profiles(args.profiles, allow_partial=args.allow_partial_profiles)

    if args.mode == "pilot":
        if args.pilot_run_root is None:
            raise SystemExit("--mode pilot requires --pilot-run-root")
        run_roots = [args.label_run_root, args.pilot_run_root]
        _assert_path_outside_roots(args.out, run_roots, label="--out")
        if args.records_out is not None:
            _assert_path_outside_roots(args.records_out, run_roots, label="--records-out")
        if args.out.exists() and not args.overwrite:
            raise SystemExit(f"REFUSED: {args.out} exists; pass --overwrite to replace")
        if args.records_out is not None and args.records_out.exists() and not args.overwrite:
            raise SystemExit(f"REFUSED: {args.records_out} exists; pass --overwrite to replace")

        expected_n = 12 if args.expected_n is None else args.expected_n
        report, records = run_pilot_analysis(
            labels_path=args.labels,
            label_run_root=args.label_run_root,
            pilot_run_root=args.pilot_run_root,
            instances_dir=args.instances_dir,
            profiles=profiles,
            expected_n=expected_n,
        )
    else:
        if args.run_root is None:
            raise SystemExit("--mode confirmatory requires --run-root")
        if args.pilot_report is None and args.qualified is None:
            raise SystemExit("--mode confirmatory requires --pilot-report and/or --qualified")
        run_roots = [args.label_run_root, args.run_root]
        _assert_path_outside_roots(args.out, run_roots, label="--out")
        if args.records_out is not None:
            _assert_path_outside_roots(args.records_out, run_roots, label="--records-out")
        if args.out.exists() and not args.overwrite:
            raise SystemExit(f"REFUSED: {args.out} exists; pass --overwrite to replace")
        if args.records_out is not None and args.records_out.exists() and not args.overwrite:
            raise SystemExit(f"REFUSED: {args.records_out} exists; pass --overwrite to replace")

        expected_n = 50 if args.expected_n is None else args.expected_n
        report, records = run_confirmatory_analysis(
            labels_path=args.labels,
            label_run_root=args.label_run_root,
            run_root=args.run_root,
            instances_dir=args.instances_dir,
            pilot_report_path=args.pilot_report,
            qualified=args.qualified,
            profiles=profiles,
            expected_n=expected_n,
            alpha_onesided=args.alpha_onesided,
            ni_margin=args.ni_margin,
        )

    _write_json_checked(args.out, report, overwrite=args.overwrite)
    if args.records_out is not None:
        _write_json_checked(args.records_out, records, overwrite=args.overwrite)

    print(
        f"OK mode={args.mode} schema={report['schema_version']} "
        f"report_sha256={report['report_sha256']} out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

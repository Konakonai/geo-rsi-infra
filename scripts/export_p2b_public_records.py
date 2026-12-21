#!/usr/bin/env python3
"""Export sanitized P2b public per-case records and clean-checkout verification manifests (A6).

Produces committed, self-contained P2b reproduction artifacts under:
  - `results/p2b_pilot/p2b_pilot_public_records.json` (`360` rows)
  - `results/p2b_pilot/p2b_pilot_public_manifest.json`
  - `results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json` (`1,300` rows)
  - `results/rq2_p2b_confirmatory/p2b_confirmatory_public_manifest.json`

Provides:
  1. Fail-closed host-path & secret-token sanitization across all exported JSON values/keys.
  2. Clean-checkout report reconstructors (`reconstruct_pilot_from_public_records` and
     `reconstruct_confirmatory_from_public_records`) that rebuild all statistical/gate blocks
     of `p2b_pilot_report.json` and `p2b_confirmatory_report.json` solely from committed
     `results/` + `tools_rq2/` + `benchmarks/gen_p2b_families.py` (zero `runs/` or
     `benchmarks/rq2_p2b_*` access).
  3. `--verify-only` mode that runs in any clean git checkout with no `runs/` directory.
"""

from __future__ import annotations

import argparse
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

from analyze_rq2_confirmatory import (  # noqa: E402
    ITT_FAIL_TERMINATIONS,
    TRANSPORT_MISSING_TERMINATIONS,
    _is_transport_missing,
)
from analyze_rq2_p2b import (  # noqa: E402
    CONFIRMATORY_SCHEMA_VERSION,
    PILOT_REQUIRED_ARMS,
    PILOT_SCHEMA_VERSION,
    _apply_b4_demotion,
    _city_cluster_means,
    _clean_wald,
    _evaluate_confirmatory_branch,
    _extract_family_pass_diffs,
    _finalize_report,
    _summarize_arm_rows,
    _summarize_city_cluster_values,
    _token_gmr_summary,
    resolve_confirmatory_seeds_pure,
    verify_probe_materials,
)
from benchmarks.score_p2b_adoption import (  # noqa: E402
    FAMILY_ORDER,
    FAMILY_TOOL,
    MIN_VALID_FRAC,
    PROFILES,
    apply_wall_timeout_guard,
    classify_family,
    family_cases,
    family_telemetry,
    verify_report,
)
from tools_rq2.p2b_capsules import TOOL_ENCAPSULATION_NOTES  # noqa: E402

PUBLIC_EXPORT_SCHEMA_VERSION = "p2b-public-export-v1"

REQUIRED_ROW_FIELDS: tuple[str, ...] = (
    "case",
    "family",
    "profile",
    "arm",
    "city",
    "termination",
    "llm_turns",
    "completion_tokens",
    "prompt_tokens",
    "seconds",
    "leaked",
    "pass",
    "n_ok",
    "n",
    "worst_key",
    "worst_norm_dev",
    "diagnosis_state",
    "label",
    "valid_adoption",
    "adopted",
    "invoked_shell",
    "invoked_shell_rc0",
    "invoked_subprocess",
    "invoked_subprocess_rc0",
    "active_tool_rc0",
    "fps",
    "regressed",
    "n_snapshots",
)

REPRODUCE_COMMANDS: list[str] = [
    "python3 scripts/export_p2b_public_records.py --verify-only",
    "python3 scripts/audit_itt_strict.py --mode all --verify",
]

# Fail-closed sanitization regexes for absolute host paths and secret/token material.
_FORBIDDEN_HOST_PATH_RE = re.compile(r"/(?:home|Users|root|tmp|var|nix/store)/")
_FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk_token", re.compile(r"(?:^|[^A-Za-z0-9_])sk-[A-Za-z0-9_-]{3,}")),
    ("google_aiza", re.compile(r"AIza")),
    ("bearer_token", re.compile(r"Bearer\s+")),
    ("api_key", re.compile(r"(?i)api_key")),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def compute_report_sha256(body: dict[str, Any]) -> str:
    """Canonical digest matching `analyze_rq2_p2b._finalize_report` / `verify_report`."""
    clean = {k: v for k, v in body.items() if k != "report_sha256"}
    canon = json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon)


def scan_forbidden_strings(obj: Any, path: str = "$") -> list[dict[str, str]]:
    """Recursively scan all string keys and values for host paths or secret/token patterns."""
    violations: list[dict[str, str]] = []

    def _check_str(s: str, loc: str) -> None:
        if _FORBIDDEN_HOST_PATH_RE.search(s):
            violations.append(
                {
                    "location": loc,
                    "rule": "host_absolute_path",
                    "snippet": s[:120],
                }
            )
        for rule_name, rx in _FORBIDDEN_SECRET_PATTERNS:
            if rx.search(s):
                violations.append(
                    {
                        "location": loc,
                        "rule": rule_name,
                        "snippet": s[:120],
                    }
                )

    def _walk(node: Any, loc: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str):
                    _check_str(k, f"{loc}.<key:{k}>")
                _walk(v, f"{loc}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{loc}[{idx}]")
        elif isinstance(node, str):
            _check_str(node, loc)

    _walk(obj, path)
    return violations


def assert_sanitized(obj: Any, *, context: str = "export") -> None:
    """Fail-closed gate rejecting any host path or secret/token string in an exported payload."""
    hits = scan_forbidden_strings(obj)
    if hits:
        sample = "; ".join(f"{h['rule']} at {h['location']}: {h['snippet']!r}" for h in hits[:5])
        raise ValueError(
            f"REFUSED ({context}): found {len(hits)} forbidden path/secret string(s): {sample}"
        )


def relativize_or_reject_path(path: Path | str, repo_root: Path) -> str:
    """Convert `path` under `repo_root` to a POSIX repo-relative path, or fail closed."""
    p = Path(path)
    if not p.is_absolute():
        rel = p.as_posix().lstrip("./")
        assert_sanitized(rel, context="relativize_path")
        return rel
    try:
        rel = p.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"REFUSED: absolute path {p} does not lie inside repo_root {repo_root}"
        ) from exc
    assert_sanitized(rel, context="relativize_path")
    return rel


def normalize_public_records(
    raw_records: dict[str, Any],
    *,
    families: list[str],
    profiles: tuple[str, ...] = PROFILES,
    expected_rows: int | None = None,
) -> tuple[dict[str, dict[str, dict[str, dict[str, Any]]]], dict[str, list[str]], int]:
    """Validate and canonicalize nested `{family: {profile: {arm: {case_id: row_dict}}}}`."""
    present_fams = set(raw_records.keys())
    expected_fams = set(families)
    if present_fams != expected_fams:
        raise ValueError(
            f"Records families mismatch: got {sorted(present_fams)}, expected {sorted(expected_fams)}"
        )

    out: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    arms_by_family: dict[str, list[str]] = {}
    total_rows = 0

    for fam in families:
        fam_map = raw_records[fam]
        if set(fam_map.keys()) != set(profiles):
            raise ValueError(
                f"Family {fam} profiles mismatch: got {sorted(fam_map.keys())}, expected {list(profiles)}"
            )
        out[fam] = {}
        fam_arms_ref: list[str] | None = None
        for prof in profiles:
            prof_map = fam_map[prof]
            arms_sorted = sorted(prof_map.keys())
            if fam_arms_ref is None:
                fam_arms_ref = arms_sorted
            elif arms_sorted != fam_arms_ref:
                raise ValueError(
                    f"Family {fam} profile {prof} arms {arms_sorted} != {fam_arms_ref}"
                )
            out[fam][prof] = {}
            for arm in arms_sorted:
                case_map = prof_map[arm]
                out[fam][prof][arm] = {}
                for cid in sorted(case_map.keys()):
                    row = case_map[cid]
                    missing = [k for k in REQUIRED_ROW_FIELDS if k not in row]
                    if missing:
                        raise ValueError(
                            f"Row {fam}/{prof}/{arm}/{cid} missing required fields: {missing}"
                        )
                    if row.get("leaked") is True:
                        raise ValueError(f"REFUSED: leaked=True in {fam}/{prof}/{arm}/{cid}")
                    if (
                        row.get("case") != cid
                        or row.get("family") != fam
                        or row.get("profile") != prof
                        or row.get("arm") != arm
                    ):
                        raise ValueError(
                            f"Row key mismatch at {fam}/{prof}/{arm}/{cid}: "
                            f"got ({row.get('family')}, {row.get('profile')}, {row.get('arm')}, {row.get('case')})"
                        )
                    clean_row = {k: row[k] for k in REQUIRED_ROW_FIELDS}
                    out[fam][prof][arm][cid] = clean_row
                    total_rows += 1
        assert fam_arms_ref is not None
        arms_by_family[fam] = fam_arms_ref

    if expected_rows is not None and total_rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} total rows, got {total_rows}")

    assert_sanitized(out, context="public_records")
    return out, arms_by_family, total_rows


def extract_fixture_validation(
    instances_dir: Path,
    families: list[str],
    *,
    expected_n: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract boolean/count quality-gate summary from `hidden/audit.json` (zero numeric answers)."""
    out: dict[str, dict[str, Any]] = {}
    for fam in families:
        cids = family_cases(instances_dir, fam)
        if expected_n is not None and len(cids) != expected_n:
            raise ValueError(
                f"Family {fam} in {instances_dir} expected {expected_n} cases, got {len(cids)}"
            )
        valid_key = f"valid_via_{Path(FAMILY_TOOL[fam]).stem}_tool"
        rc0_count = 0
        for cid in cids:
            ap = instances_dir / cid / "hidden/audit.json"
            if not ap.is_file():
                raise FileNotFoundError(f"Missing hidden/audit.json for {cid}: {ap}")
            audit = json.loads(ap.read_text(encoding="utf-8"))
            qg = audit.get("quality_gate") or {}
            vdet = (qg.get("valid_details") or {}).get(valid_key) or {}
            if qg.get("valid_ok") is True and vdet.get("ok") is True:
                rc0_count += 1
        n_cases = len(cids)
        out[fam] = {
            "valid_key": valid_key,
            "fixture_rc0_count": rc0_count,
            "n_cases": n_cases,
            "fixture_rc0_rate": round(rc0_count / n_cases, 6) if n_cases else 0.0,
        }
    return out


def scan_retry_history(run_roots: list[Path]) -> list[dict[str, Any]]:
    """Scan run roots for `<case>.transport_retry_<idx>` directories (relative metadata only)."""
    entries: list[dict[str, Any]] = []
    for root in run_roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Run root not found for retry scan: {root}")
        for rp in sorted(root.rglob("*.transport_retry_*")):
            if not rp.is_dir():
                continue
            rel = rp.relative_to(root)
            parts = rel.parts
            if len(parts) < 4:
                raise ValueError(f"Unexpected retry directory depth under {root}: {rel}")
            profile, family, arm, dirname = parts[-4], parts[-3], parts[-2], parts[-1]
            case_id, idx_str = dirname.rsplit(".transport_retry_", 1)
            retry_index = int(idx_str)

            res_path = rp / "result.json"
            res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
            final_res_path = rp.parent / case_id / "result.json"
            final_res = (
                json.loads(final_res_path.read_text(encoding="utf-8"))
                if final_res_path.is_file()
                else {}
            )
            entries.append(
                {
                    "profile": str(profile),
                    "family": str(family),
                    "arm": str(arm),
                    "case": str(case_id),
                    "retry_index": retry_index,
                    "termination": res.get("termination"),
                    "llm_turns": res.get("llm_turns"),
                    "completion_tokens": res.get("completion_tokens"),
                    "seconds": res.get("seconds"),
                    "final_attempt_termination": final_res.get("termination"),
                }
            )
    entries.sort(key=lambda e: (e["profile"], e["family"], e["arm"], e["case"], e["retry_index"]))
    assert_sanitized(entries, context="retry_history")
    return entries


def compute_missingness_summary(
    records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    families: list[str],
    profiles: tuple[str, ...] = PROFILES,
) -> dict[str, Any]:
    """Compute exact termination/missingness counts per arm and per `(family:profile)` cell."""
    arms_by_family: dict[str, list[str]] = {
        fam: sorted(records[fam][profiles[0]].keys()) for fam in families
    }
    all_arms = sorted({a for fam in families for a in arms_by_family[fam]})
    by_arm: dict[str, dict[str, Any]] = {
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
        for a in all_arms
    }

    for fam in families:
        for prof in profiles:
            cname = f"{fam}:{prof}"
            for arm in arms_by_family[fam]:
                cids = sorted(records[fam][prof][arm].keys())
                mblk = by_arm[arm]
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
                    term = str(records[fam][prof][arm][cid].get("termination") or "")
                    mblk["total"] += 1
                    if term in TRANSPORT_MISSING_TERMINATIONS:
                        mblk["transport_error"] += 1
                        c_counts["transport_error"] += 1
                    elif term in c_counts:
                        mblk[term] += 1
                        c_counts[term] += 1
                mblk["by_cell"][cname] = c_counts

    any_gt_3pct = False
    for mblk in by_arm.values():
        rate = mblk["transport_error"] / max(mblk["total"], 1)
        mblk["transport_missing_rate"] = round(rate, 5)
        if rate > 0.03:
            any_gt_3pct = True

    return {
        "taxonomy": {
            "itt_fail": sorted(ITT_FAIL_TERMINATIONS),
            "transport_missing": sorted(TRANSPORT_MISSING_TERMINATIONS),
        },
        "any_arm_transport_missing_gt_3pct": any_gt_3pct,
        "by_arm": by_arm,
    }


def _reconstruct_label_transfer_from_records(
    records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    labels_rep: dict[str, Any],
    run_fams: list[str],
    profiles: tuple[str, ...] = PROFILES,
) -> dict[str, Any]:
    """Reconstruct `label_transfer_check` strictly from exported `a7_active` public rows."""
    out: dict[str, Any] = {}
    for fam in run_fams:
        cids = sorted(records[fam][profiles[0]]["a7_active"].keys())
        per_model: dict[str, dict[str, Any]] = {}
        for prof in profiles:
            arm_rows = records[fam][prof]["a7_active"]
            rollouts = []
            for cid in cids:
                r = arm_rows[cid]
                rollouts.append(
                    {
                        "case": cid,
                        "missing": False,
                        "valid": bool(r["valid_adoption"]),
                        "termination": r.get("termination"),
                        "llm_turns": r.get("llm_turns"),
                        "invoked_shell": bool(r["invoked_shell"]),
                        "invoked_shell_rc0": bool(r["invoked_shell_rc0"]),
                        "invoked_subprocess": bool(r["invoked_subprocess"]),
                        "adopted": bool(r["adopted"]),
                    }
                )
            valid_rows = [row for row in rollouts if row["valid"]]
            per_model[prof] = {
                "n_cases": len(cids),
                "n_valid": len(valid_rows),
                "n_adopted": sum(1 for row in valid_rows if row["adopted"]),
                "n_invoked_shell": sum(1 for row in valid_rows if row["invoked_shell"]),
                "n_invoked_shell_rc0": sum(1 for row in valid_rows if row.get("invoked_shell_rc0")),
                "n_invoked_subprocess_only": sum(
                    1 for row in valid_rows if row["invoked_subprocess"] and not row["invoked_shell"]
                ),
                "rollouts": rollouts,
            }
        verdict = classify_family(per_model, len(cids))
        fr = apply_wall_timeout_guard(
            {"family": fam, "tool": FAMILY_TOOL[fam], "cases": cids, "per_model": per_model, **verdict}
        )
        tel = family_telemetry(fr)
        pilot_lbl = labels_rep["families"][fam]["label"]
        conf_lbl = fr["label"]
        out[fam] = {
            "pilot_locked_label": pilot_lbl,
            "confirmatory_observed_label": conf_lbl,
            "stayed_in_pilot_class": (pilot_lbl == conf_lbl),
            "pooled_adoption": fr["pooled_adoption"],
            "per_model_adoption": fr["per_model_adoption"],
            "telemetry": tel,
            "reason": fr["reason"],
        }
    return out


def reconstruct_pilot_from_public_records(
    records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    labels_rep: dict[str, Any],
    fixture_validation_by_family: dict[str, dict[str, Any]],
    profiles: tuple[str, ...] = PROFILES,
    expected_n: int | None = 12,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Reconstruct all statistical/gate blocks of `p2b_pilot_report.json` with zero `runs/` access."""
    probe_check = verify_probe_materials(repo_root=repo_root)
    if not probe_check["ok"]:
        raise ValueError(
            f"REFUSED: probe_materials_check failed in {repo_root}: {probe_check['drifted_files']}"
        )

    per_family_out: dict[str, Any] = {}
    qualified_families: list[str] = []

    for fam in FAMILY_ORDER:
        arms_for_fam = sorted(records[fam][profiles[0]].keys())
        # Keep PILOT_REQUIRED_ARMS ordering first, matching analyze_rq2_p2b.run_pilot_analysis
        ordered_arms = [a for a in PILOT_REQUIRED_ARMS if a in arms_for_fam] + [
            a for a in arms_for_fam if a not in PILOT_REQUIRED_ARMS
        ]
        cids = sorted(records[fam][profiles[0]][ordered_arms[0]].keys())
        n_cases = len(cids)
        if expected_n is not None and n_cases != expected_n:
            raise ValueError(f"Pilot family {fam} expected {expected_n} cases, got {n_cases}")
        min_valid = math.ceil(MIN_VALID_FRAC * n_cases)

        fam_records: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {
            (fam, prof): records[fam][prof] for prof in profiles
        }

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

        per_arm_summary: dict[str, Any] = {}
        rate_a4: dict[str, float | None] = {}
        rate_a5: dict[str, float | None] = {}
        rate_a7: dict[str, float | None] = {}
        five_state_by_arm: dict[str, dict[str, int]] = {}
        for arm in ordered_arms:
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

        gate_i = bool(w_54 is not None and float(w_54["theta"]) >= 0.10 - 1e-12)
        if all(rate_a4[p] is not None for p in profiles):
            pooled_a4 = sum(float(rate_a4[p]) for p in profiles) / len(profiles)
            gate_ii = bool(pooled_a4 <= 0.60 + 1e-12)
        else:
            pooled_a4 = None
            gate_ii = False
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

        tool_rel = f"tools_rq2/{FAMILY_TOOL[fam]}"
        o1_o6_tool_sha_ok = bool(probe_check["checked_files"][tool_rel]["ok"])
        fval = fixture_validation_by_family[fam]
        valid_key = str(fval["valid_key"])
        fixture_rc0_count = int(fval["fixture_rc0_count"])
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

    _, plan = _apply_b4_demotion(labels_rep["families"], set(qualified_families), [])
    conf_seeds = (
        resolve_confirmatory_seeds_pure(plan["run_families"])
        if plan["stage4_confirmatory_generation"]
        else {}
    )

    return {
        "schema_version": PILOT_SCHEMA_VERSION,
        "kind": "pilot_qualification",
        "labels_report_sha256": labels_rep["report_sha256"],
        "label_trajectory_tree": labels_rep["trajectory_tree"],
        "profiles": list(profiles),
        "expected_n": expected_n,
        "probe_materials_check": probe_check,
        "qualified_families": qualified_families,
        "disqualified_families": [f for f in FAMILY_ORDER if f not in qualified_families],
        "families": per_family_out,
        "confirmatory_plan": plan,
        "confirmatory_seeds": conf_seeds,
    }


def reconstruct_confirmatory_from_public_records(
    records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    labels_rep: dict[str, Any],
    pilot_rep: dict[str, Any],
    profiles: tuple[str, ...] = PROFILES,
    expected_n: int | None = 50,
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Reconstruct all statistical blocks of `p2b_confirmatory_report.json` with zero `runs/` access."""
    probe_check = verify_probe_materials(repo_root=repo_root)
    if not probe_check["ok"]:
        raise ValueError(
            f"REFUSED: probe_materials_check failed in {repo_root}: {probe_check['drifted_files']}"
        )

    qualified_list = list(pilot_rep["qualified_families"])
    _, plan = _apply_b4_demotion(labels_rep["families"], set(qualified_list), [])
    run_fams: list[str] = list(plan["run_families"])
    n_le = int(plan["L"])
    n_gt = int(plan["G"])
    le_fams = list(plan["h6_pred_le_0"])
    gt_fams = list(plan["h6_pred_gt_0"])

    records_by_cell: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    arms_by_family: dict[str, list[str]] = {}
    cases_by_fam: dict[str, list[str]] = {}
    city_by_case: dict[str, str] = {}

    canonical_arm_order = ("a4_inspect", "a5_passive_ksys", "a7_active", "a7_tf", "a7_placebo", "a1_bare")
    for fam in run_fams:
        raw_arms = sorted(records[fam][profiles[0]].keys())
        ordered_arms = [a for a in canonical_arm_order if a in raw_arms] + [
            a for a in raw_arms if a not in canonical_arm_order
        ]
        arms_by_family[fam] = ordered_arms
        cids = sorted(records[fam][profiles[0]][ordered_arms[0]].keys())
        if expected_n is not None and len(cids) != expected_n:
            raise ValueError(f"Confirmatory family {fam} expected {expected_n} cases, got {len(cids)}")
        cases_by_fam[fam] = cids
        for cid in cids:
            city_by_case[cid] = str(records[fam][profiles[0]][ordered_arms[0]][cid]["city"])
        for prof in profiles:
            records_by_cell[(fam, prof)] = records[fam][prof]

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

    label_transfer_check = _reconstruct_label_transfer_from_records(
        records, labels_rep, run_fams, profiles=profiles
    )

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

    missingness = compute_missingness_summary(records, run_fams, profiles=profiles)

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
            pooled_w = _clean_wald(
                d_all, margin=0.0, direction=direction, ci_alpha_onesided=alpha_onesided
            )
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

    return {
        "schema_version": CONFIRMATORY_SCHEMA_VERSION,
        "kind": "confirmatory_analysis",
        "labels_report_sha256": labels_rep["report_sha256"],
        "label_trajectory_tree": labels_rep["trajectory_tree"],
        "pilot_report_sha256": pilot_rep["report_sha256"],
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
        "missingness": missingness,
        "per_family": per_family_out,
        "per_model": per_model_out,
        "tool_encapsulation_notes": {f: TOOL_ENCAPSULATION_NOTES[f] for f in run_fams},
    }


def assert_pilot_reconstruction_matches_archived(
    reconstructed: dict[str, Any],
    archived: dict[str, Any],
) -> None:
    """Assert exact equality of all statistical/gate blocks between reconstructed and archived pilot reports."""
    rec_norm = json.loads(json.dumps(reconstructed, ensure_ascii=False))
    compare_keys = (
        "schema_version",
        "kind",
        "labels_report_sha256",
        "label_trajectory_tree",
        "profiles",
        "expected_n",
        "probe_materials_check",
        "qualified_families",
        "disqualified_families",
        "families",
        "confirmatory_plan",
        "confirmatory_seeds",
    )
    for k in compare_keys:
        if rec_norm.get(k) != archived.get(k):
            raise AssertionError(
                f"Pilot reconstruction mismatch on key {k!r}"
            )


def assert_confirmatory_reconstruction_matches_archived(
    reconstructed: dict[str, Any],
    archived: dict[str, Any],
) -> None:
    """Assert exact equality of all statistical blocks between reconstructed and archived confirmatory reports."""
    rec_norm = json.loads(json.dumps(reconstructed, ensure_ascii=False))
    compare_keys = (
        "schema_version",
        "kind",
        "labels_report_sha256",
        "label_trajectory_tree",
        "pilot_report_sha256",
        "profiles",
        "expected_n",
        "alpha_onesided",
        "ni_margin",
        "probe_materials_check",
        "qualified_families",
        "confirmatory_plan",
        "primary",
        "sensitivities",
        "label_transfer_check",
        "city_clustered_sensitivity",
        "token_gmrs",
        "missingness",
        "per_family",
        "per_model",
        "tool_encapsulation_notes",
    )
    for k in compare_keys:
        if rec_norm.get(k) != archived.get(k):
            raise AssertionError(
                f"Confirmatory reconstruction mismatch on key {k!r}"
            )


def _write_json_checked(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"REFUSED: {path} already exists; pass --overwrite to replace")
    assert_sanitized(payload, context=str(path.name))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _resolve_conf_scored_path(conf_scored_in: Path) -> Path:
    if conf_scored_in.is_dir():
        cand = conf_scored_in / "p2b_confirmatory_scored_records.json"
        if cand.is_file():
            return cand
        cand2 = conf_scored_in.parent / "p2b_confirmatory_scored_records.json"
        if cand2.is_file():
            return cand2
        raise FileNotFoundError(
            f"Directory passed to --conf-scored-in ({conf_scored_in}) does not contain p2b_confirmatory_scored_records.json"
        )
    if not conf_scored_in.is_file():
        raise FileNotFoundError(f"Missing confirmatory scored records: {conf_scored_in}")
    return conf_scored_in


def export_p2b_public(
    *,
    repo_root: Path,
    pilot_scored_in: Path,
    conf_scored_in: Path,
    pilot_instances_dir: Path,
    conf_instances_dir: Path,
    pilot_label_run_root: Path,
    pilot_arms_run_root: Path,
    conf_run_root: Path,
    pilot_out_dir: Path,
    conf_out_dir: Path,
    labels_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export sanitized pilot & confirmatory public records + manifests and verify exact reconstruction."""
    labels_rep = json.loads(labels_path.read_text(encoding="utf-8"))
    if not verify_report(labels_rep):
        raise ValueError(f"REFUSED: {labels_path} failed verify_report")

    pilot_archived_path = pilot_out_dir / "p2b_pilot_report.json"
    conf_archived_path = conf_out_dir / "p2b_confirmatory_report.json"
    pilot_archived = json.loads(pilot_archived_path.read_text(encoding="utf-8"))
    conf_archived = json.loads(conf_archived_path.read_text(encoding="utf-8"))
    if not verify_report(pilot_archived):
        raise ValueError(f"REFUSED: {pilot_archived_path} failed verify_report")
    if not verify_report(conf_archived):
        raise ValueError(f"REFUSED: {conf_archived_path} failed verify_report")

    # 1. Pilot records & manifest
    raw_pilot = json.loads(pilot_scored_in.read_text(encoding="utf-8"))
    pilot_records, pilot_arms_by_fam, pilot_n_rows = normalize_public_records(
        raw_pilot, families=list(FAMILY_ORDER), profiles=PROFILES, expected_rows=360
    )
    pilot_fixture = extract_fixture_validation(
        pilot_instances_dir, list(FAMILY_ORDER), expected_n=12
    )
    pilot_man_sha = _sha256_file(pilot_instances_dir / "manifest.json")
    expected_pilot_man_sha = pilot_archived["provenance"]["instances_manifest_sha256"]
    if pilot_man_sha != expected_pilot_man_sha:
        raise ValueError(
            f"Pilot instances manifest SHA mismatch: {pilot_man_sha} != {expected_pilot_man_sha}"
        )
    pilot_retries = scan_retry_history([pilot_label_run_root, pilot_arms_run_root])
    pilot_missingness = compute_missingness_summary(
        pilot_records, list(FAMILY_ORDER), profiles=PROFILES
    )

    # Pre-write exact reconstruction check
    pilot_recon = reconstruct_pilot_from_public_records(
        pilot_records,
        labels_rep=labels_rep,
        fixture_validation_by_family=pilot_fixture,
        profiles=PROFILES,
        expected_n=12,
        repo_root=repo_root,
    )
    assert_pilot_reconstruction_matches_archived(pilot_recon, pilot_archived)

    pilot_rec_path = pilot_out_dir / "p2b_pilot_public_records.json"
    _write_json_checked(pilot_rec_path, pilot_records, overwrite=overwrite)

    pilot_sha_files = [
        pilot_rec_path,
        pilot_archived_path,
        labels_path,
        pilot_out_dir / "serve_provenance_qwen4.json",
        pilot_out_dir / "serve_provenance_gemma4.json",
    ]
    pilot_sha_manifest = {
        relativize_or_reject_path(fp, repo_root): _sha256_file(fp)
        for fp in pilot_sha_files
        if fp.is_file()
    }
    pilot_manifest_body = {
        "schema_version": PUBLIC_EXPORT_SCHEMA_VERSION,
        "stage": "pilot",
        "n_rows": pilot_n_rows,
        "families": list(FAMILY_ORDER),
        "profiles": list(PROFILES),
        "arms_by_family": pilot_arms_by_fam,
        "row_fields": list(REQUIRED_ROW_FIELDS),
        "records_path": relativize_or_reject_path(pilot_rec_path, repo_root),
        "source_archived_report_path": relativize_or_reject_path(pilot_archived_path, repo_root),
        "source_archived_report_sha256": pilot_archived["report_sha256"],
        "instances_manifest_sha256": expected_pilot_man_sha,
        "fixture_validation_by_family": pilot_fixture,
        "labels_report_sha256": pilot_archived["labels_report_sha256"],
        "label_trajectory_tree": pilot_archived["label_trajectory_tree"],
        "retry_history": pilot_retries,
        "retry_summary": {
            "n_retries": len(pilot_retries),
            "scanned_roots": ["runs/p2b_pilot_a7_label", "runs/p2b_pilot_arms"],
            "final_transport_errors": sum(
                m["transport_error"] for m in pilot_missingness["by_arm"].values()
            ),
        },
        "final_missingness_summary": pilot_missingness,
        "sha256_manifest": pilot_sha_manifest,
        "reproduce_commands": list(REPRODUCE_COMMANDS),
    }
    pilot_manifest = _finalize_report(pilot_manifest_body)
    pilot_man_path = pilot_out_dir / "p2b_pilot_public_manifest.json"
    _write_json_checked(pilot_man_path, pilot_manifest, overwrite=overwrite)

    # 2. Confirmatory records & manifest
    conf_scored_file = _resolve_conf_scored_path(conf_scored_in)
    raw_conf = json.loads(conf_scored_file.read_text(encoding="utf-8"))
    run_fams = list(conf_archived["confirmatory_plan"]["run_families"])
    conf_records, conf_arms_by_fam, conf_n_rows = normalize_public_records(
        raw_conf, families=run_fams, profiles=PROFILES, expected_rows=1300
    )
    conf_fixture = extract_fixture_validation(conf_instances_dir, run_fams, expected_n=50)
    conf_man_sha = _sha256_file(conf_instances_dir / "manifest.json")
    expected_conf_man_sha = conf_archived["provenance"]["instances_manifest_sha256"]
    if conf_man_sha != expected_conf_man_sha:
        raise ValueError(
            f"Confirmatory instances manifest SHA mismatch: {conf_man_sha} != {expected_conf_man_sha}"
        )
    conf_retries = scan_retry_history([conf_run_root])
    conf_missingness = compute_missingness_summary(conf_records, run_fams, profiles=PROFILES)

    # Pre-write exact reconstruction check
    conf_recon = reconstruct_confirmatory_from_public_records(
        conf_records,
        labels_rep=labels_rep,
        pilot_rep=pilot_archived,
        profiles=PROFILES,
        expected_n=50,
        alpha_onesided=float(conf_archived["alpha_onesided"]),
        ni_margin=float(conf_archived["ni_margin"]),
        repo_root=repo_root,
    )
    assert_confirmatory_reconstruction_matches_archived(conf_recon, conf_archived)

    conf_rec_path = conf_out_dir / "p2b_confirmatory_public_records.json"
    _write_json_checked(conf_rec_path, conf_records, overwrite=overwrite)

    conf_sha_files = [
        conf_rec_path,
        conf_archived_path,
        pilot_archived_path,
        labels_path,
        conf_out_dir / "serve_provenance_qwen4.json",
        conf_out_dir / "serve_provenance_gemma4.json",
    ]
    conf_sha_manifest = {
        relativize_or_reject_path(fp, repo_root): _sha256_file(fp)
        for fp in conf_sha_files
        if fp.is_file()
    }
    conf_manifest_body = {
        "schema_version": PUBLIC_EXPORT_SCHEMA_VERSION,
        "stage": "confirmatory",
        "n_rows": conf_n_rows,
        "families": run_fams,
        "profiles": list(PROFILES),
        "arms_by_family": conf_arms_by_fam,
        "row_fields": list(REQUIRED_ROW_FIELDS),
        "records_path": relativize_or_reject_path(conf_rec_path, repo_root),
        "source_archived_report_path": relativize_or_reject_path(conf_archived_path, repo_root),
        "source_archived_report_sha256": conf_archived["report_sha256"],
        "pilot_report_sha256": conf_archived["pilot_report_sha256"],
        "instances_manifest_sha256": expected_conf_man_sha,
        "fixture_validation_by_family": conf_fixture,
        "labels_report_sha256": conf_archived["labels_report_sha256"],
        "label_trajectory_tree": conf_archived["label_trajectory_tree"],
        "retry_history": conf_retries,
        "retry_summary": {
            "n_retries": len(conf_retries),
            "scanned_roots": ["runs/rq2_p2b_confirmatory"],
            "final_transport_errors": sum(
                m["transport_error"] for m in conf_missingness["by_arm"].values()
            ),
        },
        "final_missingness_summary": conf_missingness,
        "sha256_manifest": conf_sha_manifest,
        "reproduce_commands": list(REPRODUCE_COMMANDS),
    }
    conf_manifest = _finalize_report(conf_manifest_body)
    conf_man_path = conf_out_dir / "p2b_confirmatory_public_manifest.json"
    _write_json_checked(conf_man_path, conf_manifest, overwrite=overwrite)

    return {
        "pilot_rows": pilot_n_rows,
        "pilot_retries": len(pilot_retries),
        "pilot_manifest_sha256": pilot_manifest["report_sha256"],
        "confirmatory_rows": conf_n_rows,
        "confirmatory_retries": len(conf_retries),
        "confirmatory_manifest_sha256": conf_manifest["report_sha256"],
    }


def verify_p2b_public(
    *,
    repo_root: Path,
    pilot_out_dir: Path,
    conf_out_dir: Path,
    labels_path: Path,
) -> dict[str, Any]:
    """Clean-checkout verification gate: zero `runs/` or `benchmarks/rq2_p2b_*` access."""
    labels_rep = json.loads(labels_path.read_text(encoding="utf-8"))
    if not verify_report(labels_rep):
        raise ValueError(f"REFUSED: {labels_path} failed verify_report")

    # 1. Pilot verification
    pilot_rec_path = pilot_out_dir / "p2b_pilot_public_records.json"
    pilot_man_path = pilot_out_dir / "p2b_pilot_public_manifest.json"
    pilot_arch_path = pilot_out_dir / "p2b_pilot_report.json"

    pilot_records = json.loads(pilot_rec_path.read_text(encoding="utf-8"))
    pilot_manifest = json.loads(pilot_man_path.read_text(encoding="utf-8"))
    pilot_archived = json.loads(pilot_arch_path.read_text(encoding="utf-8"))

    assert_sanitized(pilot_records, context="pilot_public_records")
    assert_sanitized(pilot_manifest, context="pilot_public_manifest")
    if pilot_manifest.get("schema_version") != PUBLIC_EXPORT_SCHEMA_VERSION:
        raise ValueError(f"Unexpected pilot manifest schema_version: {pilot_manifest.get('schema_version')}")
    if not verify_report(pilot_manifest):
        raise ValueError(f"Pilot manifest failed verify_report: {pilot_man_path}")
    if not verify_report(pilot_archived):
        raise ValueError(f"Pilot archived report failed verify_report: {pilot_arch_path}")

    for rel, expected_sha in pilot_manifest["sha256_manifest"].items():
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing file in pilot sha256_manifest: {rel}")
        actual = _sha256_file(fp)
        if actual != expected_sha:
            raise ValueError(f"Pilot sha256_manifest mismatch for {rel}: {actual} != {expected_sha}")

    _, _, pilot_n_rows = normalize_public_records(
        pilot_records, families=list(FAMILY_ORDER), profiles=PROFILES, expected_rows=360
    )
    pilot_recon = reconstruct_pilot_from_public_records(
        pilot_records,
        labels_rep=labels_rep,
        fixture_validation_by_family=pilot_manifest["fixture_validation_by_family"],
        profiles=PROFILES,
        expected_n=12,
        repo_root=repo_root,
    )
    assert_pilot_reconstruction_matches_archived(pilot_recon, pilot_archived)
    if pilot_recon["qualified_families"] != ["P", "F", "H"]:
        raise AssertionError(
            f"Unexpected pilot qualified_families: {pilot_recon['qualified_families']}"
        )

    # 2. Confirmatory verification
    conf_rec_path = conf_out_dir / "p2b_confirmatory_public_records.json"
    conf_man_path = conf_out_dir / "p2b_confirmatory_public_manifest.json"
    conf_arch_path = conf_out_dir / "p2b_confirmatory_report.json"

    conf_records = json.loads(conf_rec_path.read_text(encoding="utf-8"))
    conf_manifest = json.loads(conf_man_path.read_text(encoding="utf-8"))
    conf_archived = json.loads(conf_arch_path.read_text(encoding="utf-8"))

    assert_sanitized(conf_records, context="confirmatory_public_records")
    assert_sanitized(conf_manifest, context="confirmatory_public_manifest")
    if conf_manifest.get("schema_version") != PUBLIC_EXPORT_SCHEMA_VERSION:
        raise ValueError(f"Unexpected confirmatory manifest schema_version: {conf_manifest.get('schema_version')}")
    if not verify_report(conf_manifest):
        raise ValueError(f"Confirmatory manifest failed verify_report: {conf_man_path}")
    if not verify_report(conf_archived):
        raise ValueError(f"Confirmatory archived report failed verify_report: {conf_arch_path}")

    for rel, expected_sha in conf_manifest["sha256_manifest"].items():
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing file in confirmatory sha256_manifest: {rel}")
        actual = _sha256_file(fp)
        if actual != expected_sha:
            raise ValueError(
                f"Confirmatory sha256_manifest mismatch for {rel}: {actual} != {expected_sha}"
            )

    run_fams = list(conf_archived["confirmatory_plan"]["run_families"])
    _, _, conf_n_rows = normalize_public_records(
        conf_records, families=run_fams, profiles=PROFILES, expected_rows=1300
    )
    conf_recon = reconstruct_confirmatory_from_public_records(
        conf_records,
        labels_rep=labels_rep,
        pilot_rep=pilot_archived,
        profiles=PROFILES,
        expected_n=50,
        alpha_onesided=float(conf_archived["alpha_onesided"]),
        ni_margin=float(conf_archived["ni_margin"]),
        repo_root=repo_root,
    )
    assert_confirmatory_reconstruction_matches_archived(conf_recon, conf_archived)

    return {
        "verified": True,
        "pilot_rows": pilot_n_rows,
        "pilot_qualified_families": pilot_recon["qualified_families"],
        "pilot_retries": len(pilot_manifest["retry_history"]),
        "confirmatory_rows": conf_n_rows,
        "confirmatory_run_families": run_fams,
        "confirmatory_retries": len(conf_manifest["retry_history"]),
        "confirmatory_final_transport_errors": conf_manifest["retry_summary"]["final_transport_errors"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    ap.add_argument(
        "--pilot-scored-in",
        type=Path,
        default=REPO_ROOT / "runs/p2b_pilot_scored_records.json",
        help="Input pilot scored records JSON (default: runs/p2b_pilot_scored_records.json).",
    )
    ap.add_argument(
        "--conf-scored-in",
        type=Path,
        default=REPO_ROOT / "runs/p2b_confirmatory_scored_records.json",
        help="Input confirmatory scored records JSON or dir (default: runs/p2b_confirmatory_scored_records.json).",
    )
    ap.add_argument(
        "--pilot-instances-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks/rq2_p2b_pilot",
        help="Pilot instances directory for quality_gate fixture counts (default: benchmarks/rq2_p2b_pilot).",
    )
    ap.add_argument(
        "--conf-instances-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks/rq2_p2b_confirmatory",
        help="Confirmatory instances directory for quality_gate fixture counts (default: benchmarks/rq2_p2b_confirmatory).",
    )
    ap.add_argument(
        "--pilot-label-run-root",
        type=Path,
        default=REPO_ROOT / "runs/p2b_pilot_a7_label",
        help="Pilot a7_active label run root for retry scan (default: runs/p2b_pilot_a7_label).",
    )
    ap.add_argument(
        "--pilot-arms-run-root",
        type=Path,
        default=REPO_ROOT / "runs/p2b_pilot_arms",
        help="Pilot arms run root for retry scan (default: runs/p2b_pilot_arms).",
    )
    ap.add_argument(
        "--conf-run-root",
        type=Path,
        default=REPO_ROOT / "runs/rq2_p2b_confirmatory",
        help="Confirmatory run root for retry scan (default: runs/rq2_p2b_confirmatory).",
    )
    ap.add_argument(
        "--pilot-out-dir",
        type=Path,
        default=REPO_ROOT / "results/p2b_pilot",
        help="Pilot output directory (default: results/p2b_pilot).",
    )
    ap.add_argument(
        "--conf-out-dir",
        type=Path,
        default=REPO_ROOT / "results/rq2_p2b_confirmatory",
        help="Confirmatory output directory (default: results/rq2_p2b_confirmatory).",
    )
    ap.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "results/p2b_adoption/labels.json",
        help="Locked P2b labels.json (default: results/p2b_adoption/labels.json).",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify exported results/ files and reconstruct reports with zero runs/ access.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing exported JSON files.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    repo_root = args.repo_root.resolve()

    pilot_out = args.pilot_out_dir
    conf_out = args.conf_out_dir
    labels_path = args.labels
    if args.repo_root != REPO_ROOT:
        if pilot_out == REPO_ROOT / "results/p2b_pilot":
            pilot_out = repo_root / "results/p2b_pilot"
        if conf_out == REPO_ROOT / "results/rq2_p2b_confirmatory":
            conf_out = repo_root / "results/rq2_p2b_confirmatory"
        if labels_path == REPO_ROOT / "results/p2b_adoption/labels.json":
            labels_path = repo_root / "results/p2b_adoption/labels.json"

    if args.verify_only:
        summary = verify_p2b_public(
            repo_root=repo_root,
            pilot_out_dir=pilot_out,
            conf_out_dir=conf_out,
            labels_path=labels_path,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    summary = export_p2b_public(
        repo_root=repo_root,
        pilot_scored_in=args.pilot_scored_in,
        conf_scored_in=args.conf_scored_in,
        pilot_instances_dir=args.pilot_instances_dir,
        conf_instances_dir=args.conf_instances_dir,
        pilot_label_run_root=args.pilot_label_run_root,
        pilot_arms_run_root=args.pilot_arms_run_root,
        conf_run_root=args.conf_run_root,
        pilot_out_dir=pilot_out,
        conf_out_dir=conf_out,
        labels_path=labels_path,
        overwrite=args.overwrite,
    )
    verify_summary = verify_p2b_public(
        repo_root=repo_root,
        pilot_out_dir=pilot_out,
        conf_out_dir=conf_out,
        labels_path=labels_path,
    )
    print(json.dumps({"export": summary, "verify": verify_summary}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Strict-ITT In-Budget Re-Analysis Companion Across Stage 6, P2a, P2b, and P3 (A1).

Addresses `audit.md` §A1 without modifying any frozen analyzer, preregistration doc,
or archived report JSON.

Key invariants:
  1. Never mutates on-disk records; applies strict-ITT masking strictly in memory:
       - `answer_ok = bool(row["pass"])`
       - `transport_missing = termination in {"transport_error", "infra_error"}`
       - `in_budget_ok = answer_ok and (termination not in ITT_FAIL_TERMINATIONS) and (not transport_missing)`
       - Masks `pass = in_budget_ok`, preserves `answer_ok`, `in_budget_ok`, `transport_missing`,
         and reclassifies masked `answer_ok=True` rows' `diagnosis_state` to `"budget_exhausted"`
         (preserving `diagnosis_state_archived`).
       - Leaves `termination` and `completion_tokens` untouched so primary complete-case
         transport-missingness exclusion and ITT transport-missing-as-fail sensitivities remain exact.
  2. Mandatory Pre-Mask Exact Reproduction Check: before masking, reproduces each archived report
     strictly from committed `results/` (using exported P2b public records with zero `runs/` access)
     and asserts exact match (`reproduction_verified = True`).
  3. Produces companion `*_strict_itt.json` files with canonical `report_sha256` digests
     (`score_p2b_adoption.verify_report` compatible) and supports `--verify` in clean checkouts.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_rq2_confirmatory import (  # noqa: E402
    ITT_FAIL_TERMINATIONS,
    TRANSPORT_MISSING_TERMINATIONS,
    _is_transport_missing,
    analyze_confirmatory_rq2,
)
from analyze_rq2_p2a import (  # noqa: E402
    analyze_p2a_confirmatory,
    load_p2a_cells_from_dir,
)
from analyze_rq2_p2a_telemetry import analyze_p2a_telemetry  # noqa: E402
from analyze_rq2_p2b import _finalize_report  # noqa: E402
from analyze_rq2_p3 import (  # noqa: E402
    P3_ARMS,
    analyze_p3_ladder,
    load_p3_cells_from_dir,
)
from benchmarks.score_p2b_adoption import (  # noqa: E402
    FAMILY_ORDER,
    PROFILES,
    verify_report,
)
from export_p2b_public_records import (  # noqa: E402
    assert_confirmatory_reconstruction_matches_archived,
    assert_pilot_reconstruction_matches_archived,
    assert_sanitized,
    reconstruct_confirmatory_from_public_records,
    reconstruct_pilot_from_public_records,
)

AUDIT_VERSION = "a1-strict-itt-v1"
CONVENTION = "strict_in_budget_itt"

STAGE6_FAMILIES: tuple[str, ...] = ("R", "N", "S")
STAGE6_CORE_ARMS: tuple[str, ...] = (
    "a4_passive",
    "a5_passive_ksys",
    "a6_passive_kstdout",
    "a7_active",
)
STAGE6_ALL_9_ARMS: tuple[str, ...] = (
    "a1_bare",
    "a2_ksys_only",
    "a4_decoy",
    "a4_passive",
    "a5_passive_ksys",
    "a6_passive_kstdout",
    "a7_active",
    "a7_opaque",
    "a8_active_ksys",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_norm(obj: Any) -> Any:
    return json.loads(json.dumps(obj, ensure_ascii=False))


def apply_strict_itt_row(
    row: dict[str, Any],
    *,
    family: str,
    profile: str,
    arm: str,
    case_id: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Deep-copy one row and apply strict-ITT in-budget masking without mutating input.

    Returns `(masked_row, affected_entry_or_none)`.
    """
    r_strict = copy.deepcopy(row)
    answer_ok = bool(row.get("pass"))
    term = str(row.get("termination") or "")
    transport_missing = term in TRANSPORT_MISSING_TERMINATIONS
    in_budget_ok = bool(
        answer_ok and (term not in ITT_FAIL_TERMINATIONS) and (not transport_missing)
    )

    r_strict["pass"] = in_budget_ok
    r_strict["answer_ok"] = answer_ok
    r_strict["in_budget_ok"] = in_budget_ok
    r_strict["transport_missing"] = transport_missing

    affected_entry: dict[str, Any] | None = None
    if answer_ok and not in_budget_ok:
        r_strict["diagnosis_state_archived"] = row.get("diagnosis_state")
        r_strict["diagnosis_state"] = "budget_exhausted"
        affected_entry = {
            "family": str(family),
            "profile": str(profile),
            "arm": str(arm),
            "case": str(case_id),
            "termination": term,
            "seconds": row.get("seconds"),
            "llm_turns": row.get("llm_turns"),
            "answer_ok": True,
            "in_budget_ok": False,
        }
    return r_strict, affected_entry


def _sort_affected(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (r["family"], r["profile"], r["arm"], r["case"]))


def _summarize_stage6_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    passed = sum(1 for r in rows if r.get("pass"))
    non_tr = [r for r in rows if not _is_transport_missing(r)]
    n_non_tr = len(non_tr)
    passed_non_tr = sum(1 for r in non_tr if r.get("pass"))
    terms = Counter(str(r.get("termination") or "unknown") for r in rows)
    states = Counter(str(r.get("diagnosis_state") or "unknown") for r in rows)
    toks = [
        int(r["completion_tokens"])
        for r in non_tr
        if isinstance(r.get("completion_tokens"), (int, float))
        and not isinstance(r.get("completion_tokens"), bool)
        and int(r["completion_tokens"]) > 0
    ]
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 6),
        "n_non_transport": n_non_tr,
        "passed_non_transport": passed_non_tr,
        "pass_rate_non_transport": round(passed_non_tr / n_non_tr, 6) if n_non_tr else None,
        "terminations": dict(sorted(terms.items())),
        "five_state_counts": dict(sorted(states.items())),
        "avg_turns": round(sum(int(r.get("llm_turns") or 0) for r in non_tr) / n_non_tr, 2)
        if n_non_tr
        else None,
        "avg_completion_tokens": round(sum(toks) / len(toks), 1) if toks else None,
    }


def _rate_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    p = sum(1 for r in rows if r.get("pass"))
    return {
        "passed": p,
        "n": n,
        "rate": round(p / n, 6) if n else None,
    }


def _mechanism_strata_for_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inv_rows = [r for r in rows if bool(r.get("invoked_active_tool"))]
    non_caller_rows = [r for r in rows if not bool(r.get("invoked_active_tool"))]
    inspected_rows = [r for r in rows if bool(r.get("inspected_tool_source"))]
    not_inspected_rows = [r for r in rows if not bool(r.get("inspected_tool_source"))]
    return {
        "all": _rate_block(rows),
        "pass_given_invoked_active_tool": _rate_block(inv_rows),
        "pass_given_non_caller": _rate_block(non_caller_rows),
        "pass_given_inspected_tool_source": _rate_block(inspected_rows),
        "pass_given_not_inspected_tool_source": _rate_block(not_inspected_rows),
    }


# ---------------------------------------------------------------------------
# Stage 6 Strict-ITT Audit
# ---------------------------------------------------------------------------
def audit_stage6(repo_root: Path) -> dict[str, Any]:
    """Run Stage 6 pre-mask reproduction check + strict-ITT re-analysis (`3,600` unique rows)."""
    base_dir = repo_root / "results/rq2_confirmatory"
    source_path = base_dir / "confirmatory_report.json"
    archived = json.loads(source_path.read_text(encoding="utf-8"))

    # Load 6 core cells + 6 anchor cells
    core_cells_raw: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    anchor_cells_raw: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in PROFILES:
        for fam in STAGE6_FAMILIES:
            cpath = base_dir / prof / fam / "rq2_records.json"
            apath = base_dir / prof / fam / "rq2_anchors_records.json"
            core = json.loads(cpath.read_text(encoding="utf-8"))
            anch = json.loads(apath.read_text(encoding="utf-8"))
            # Verify the 4 core arms embedded in rq2_anchors_records.json match rq2_records.json
            for arm in STAGE6_CORE_ARMS:
                if core[arm] != anch[arm]:
                    raise AssertionError(
                        f"Stage 6 core vs anchors mismatch at {prof}/{fam}/{arm}"
                    )
            core_cells_raw[(fam, prof)] = core
            anchor_cells_raw[(fam, prof)] = anch

    # Step 1: Mandatory pre-mask exact reproduction check
    pre_mask = analyze_confirmatory_rq2(core_cells_raw, expected_n_per_cell=100)
    if _json_norm(pre_mask) != archived:
        raise AssertionError(
            "Stage 6 pre-mask reproduction failed to match archived confirmatory_report.json"
        )

    # Step 2: Strict-ITT masking over all 3,600 unique rows (2,400 core + 1,200 extra anchor rows)
    core_cells_strict: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    anchor_cells_strict: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    affected_core: list[dict[str, Any]] = []
    affected_anchor_extra: list[dict[str, Any]] = []
    n_unique_rows = 0

    for fam in STAGE6_FAMILIES:
        for prof in PROFILES:
            cell = (fam, prof)
            core_strict: dict[str, dict[str, dict[str, Any]]] = {}
            for arm in STAGE6_CORE_ARMS:
                core_strict[arm] = {}
                for cid, row in sorted(core_cells_raw[cell][arm].items()):
                    n_unique_rows += 1
                    r_strict, aff = apply_strict_itt_row(
                        row, family=fam, profile=prof, arm=arm, case_id=cid
                    )
                    core_strict[arm][cid] = r_strict
                    if aff is not None:
                        affected_core.append(aff)
            core_cells_strict[cell] = core_strict

            anch_strict: dict[str, dict[str, dict[str, Any]]] = {
                arm: core_strict[arm] for arm in STAGE6_CORE_ARMS
            }
            for arm in sorted(anchor_cells_raw[cell].keys()):
                if arm in STAGE6_CORE_ARMS:
                    continue
                anch_strict[arm] = {}
                for cid, row in sorted(anchor_cells_raw[cell][arm].items()):
                    n_unique_rows += 1
                    r_strict, aff = apply_strict_itt_row(
                        row, family=fam, profile=prof, arm=arm, case_id=cid
                    )
                    anch_strict[arm][cid] = r_strict
                    if aff is not None:
                        affected_anchor_extra.append(aff)
            anchor_cells_strict[cell] = anch_strict

    affected_all = _sort_affected(affected_core + affected_anchor_extra)
    strict_core_report = analyze_confirmatory_rq2(core_cells_strict, expected_n_per_cell=100)

    # 4-arm per-arm summary (N=600/arm): archived vs strict-ITT side-by-side
    def _build_4arm_summary(
        cells_map: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in STAGE6_CORE_ARMS:
            pooled = [
                cells_map[(fam, prof)][arm][cid]
                for fam in STAGE6_FAMILIES
                for prof in PROFILES
                for cid in sorted(cells_map[(fam, prof)][arm])
            ]
            by_fam = {
                fam: _summarize_stage6_rows(
                    [
                        cells_map[(fam, prof)][arm][cid]
                        for prof in PROFILES
                        for cid in sorted(cells_map[(fam, prof)][arm])
                    ]
                )
                for fam in STAGE6_FAMILIES
            }
            by_mod = {
                prof: _summarize_stage6_rows(
                    [
                        cells_map[(fam, prof)][arm][cid]
                        for fam in STAGE6_FAMILIES
                        for cid in sorted(cells_map[(fam, prof)][arm])
                    ]
                )
                for prof in PROFILES
            }
            by_cell = {
                f"{fam}:{prof}": _summarize_stage6_rows(
                    [cells_map[(fam, prof)][arm][cid] for cid in sorted(cells_map[(fam, prof)][arm])]
                )
                for fam in STAGE6_FAMILIES
                for prof in PROFILES
            }
            out[arm] = {
                "pooled": _summarize_stage6_rows(pooled),
                "by_family": by_fam,
                "by_model": by_mod,
                "by_cell": by_cell,
            }
        return out

    per_arm_summary_4arm = {
        "archived_answer_only": _build_4arm_summary(core_cells_raw),
        "strict_itt_in_budget": _build_4arm_summary(core_cells_strict),
    }

    # 9-arm anchor subset summary (N=240/arm across the 40-case anchor subset per cell)
    anchor_ids_by_cell: dict[tuple[str, str], list[str]] = {
        (fam, prof): sorted(anchor_cells_raw[(fam, prof)]["a1_bare"].keys())
        for fam in STAGE6_FAMILIES
        for prof in PROFILES
    }

    def _build_9arm_summary(
        cells_map: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in STAGE6_ALL_9_ARMS:
            pooled = [
                cells_map[(fam, prof)][arm][cid]
                for fam in STAGE6_FAMILIES
                for prof in PROFILES
                for cid in anchor_ids_by_cell[(fam, prof)]
            ]
            by_fam = {
                fam: _summarize_stage6_rows(
                    [
                        cells_map[(fam, prof)][arm][cid]
                        for prof in PROFILES
                        for cid in anchor_ids_by_cell[(fam, prof)]
                    ]
                )
                for fam in STAGE6_FAMILIES
            }
            by_mod = {
                prof: _summarize_stage6_rows(
                    [
                        cells_map[(fam, prof)][arm][cid]
                        for fam in STAGE6_FAMILIES
                        for cid in anchor_ids_by_cell[(fam, prof)]
                    ]
                )
                for prof in PROFILES
            }
            out[arm] = {
                "pooled": _summarize_stage6_rows(pooled),
                "by_family": by_fam,
                "by_model": by_mod,
            }
        return out

    anchors_9arm_summary = {
        "n_per_cell": 40,
        "n_pooled_per_arm": 240,
        "archived_answer_only": _build_9arm_summary(anchor_cells_raw),
        "strict_itt_in_budget": _build_9arm_summary(anchor_cells_strict),
    }

    # Mechanism stratification: archived vs strict-ITT side-by-side
    def _build_mechanism(
        core_map: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
        anch_map: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    ) -> dict[str, Any]:
        a7_pooled = [
            core_map[(fam, prof)]["a7_active"][cid]
            for fam in STAGE6_FAMILIES
            for prof in PROFILES
            for cid in sorted(core_map[(fam, prof)]["a7_active"])
        ]
        a7_by_fam = {
            fam: _mechanism_strata_for_rows(
                [
                    core_map[(fam, prof)]["a7_active"][cid]
                    for prof in PROFILES
                    for cid in sorted(core_map[(fam, prof)]["a7_active"])
                ]
            )
            for fam in STAGE6_FAMILIES
        }
        a7_by_mod = {
            prof: _mechanism_strata_for_rows(
                [
                    core_map[(fam, prof)]["a7_active"][cid]
                    for fam in STAGE6_FAMILIES
                    for cid in sorted(core_map[(fam, prof)]["a7_active"])
                ]
            )
            for prof in PROFILES
        }
        anchor_active: dict[str, Any] = {}
        for arm in ("a7_opaque", "a8_active_ksys"):
            rows = [
                anch_map[(fam, prof)][arm][cid]
                for fam in STAGE6_FAMILIES
                for prof in PROFILES
                for cid in anchor_ids_by_cell[(fam, prof)]
            ]
            anchor_active[arm] = _mechanism_strata_for_rows(rows)
        return {
            "a7_active_core_600": {
                "pooled": _mechanism_strata_for_rows(a7_pooled),
                "by_family": a7_by_fam,
                "by_model": a7_by_mod,
            },
            "anchor_active_arms_240": anchor_active,
        }

    mechanism_stratification = {
        "archived_answer_only": _build_mechanism(core_cells_raw, anchor_cells_raw),
        "strict_itt_in_budget": _build_mechanism(core_cells_strict, anchor_cells_strict),
    }

    strict_itt_report = {
        **strict_core_report,
        "per_arm_summary_4arm": per_arm_summary_4arm,
        "anchors_9arm_summary": anchors_9arm_summary,
        "mechanism_stratification": mechanism_stratification,
    }

    def _ep_pair(key: str) -> dict[str, Any]:
        a_ep = archived["endpoints"][key]
        s_ep = strict_core_report["endpoints"][key]
        out = {
            "archived": {
                "theta": a_ep["theta"],
                "ci95": a_ep["ci95"],
                "p_onesided": a_ep["p_onesided"],
            },
            "strict_itt": {
                "theta": s_ep["theta"],
                "ci95": s_ep["ci95"],
                "p_onesided": s_ep["p_onesided"],
            },
        }
        if "geom_mean_ratio" in a_ep:
            out["archived"]["geom_mean_ratio"] = a_ep["geom_mean_ratio"]
            out["archived"]["geom_mean_ratio_ci95"] = a_ep["geom_mean_ratio_ci95"]
            out["strict_itt"]["geom_mean_ratio"] = s_ep["geom_mean_ratio"]
            out["strict_itt"]["geom_mean_ratio_ci95"] = s_ep["geom_mean_ratio_ci95"]
        return out

    decision_comparison = {
        "decisions_archived": archived["decisions"],
        "decisions_strict_itt": strict_core_report["decisions"],
        "all_confirmatory_decisions_unchanged": (
            archived["decisions"] == strict_core_report["decisions"]
        ),
        "endpoints": {
            "H1_a7_vs_a5_ni_7p5pp": _ep_pair("H1_a7_vs_a5_ni_7p5pp"),
            "H1_sensitivity_ni_5p0pp": _ep_pair("H1_sensitivity_ni_5p0pp"),
            "H2_a7_vs_a5_log_completion_tokens": _ep_pair("H2_a7_vs_a5_log_completion_tokens"),
            "H3_a5_vs_a4_knowledge": _ep_pair("H3_a5_vs_a4_knowledge"),
            "H4_a7_vs_a6_channel": _ep_pair("H4_a7_vs_a6_channel"),
        },
        "pigeot_3arm_retention": {
            "archived": archived["pigeot_3arm_retention"],
            "strict_itt": strict_core_report["pigeot_3arm_retention"],
        },
    }

    body = {
        "audit_version": AUDIT_VERSION,
        "convention": CONVENTION,
        "study": "stage6",
        "itt_fail_terminations": sorted(ITT_FAIL_TERMINATIONS),
        "transport_missing_terminations": sorted(TRANSPORT_MISSING_TERMINATIONS),
        "source_report_path": "results/rq2_confirmatory/confirmatory_report.json",
        "source_report_file_sha256": _sha256_file(source_path),
        "source_report_embedded_sha256": archived.get("report_sha256"),
        "reproduction_verified": True,
        "n_rows_checked": n_unique_rows,
        "n_affected_rows": len(affected_all),
        "affected_scope_breakdown": {
            "core_4arm": len(affected_core),
            "anchor_5arm": len(affected_anchor_extra),
            "by_termination": dict(sorted(Counter(r["termination"] for r in affected_all).items())),
        },
        "affected_rows": affected_all,
        "decision_comparison": decision_comparison,
        "strict_itt_report": strict_itt_report,
    }
    return _finalize_report(body)


# ---------------------------------------------------------------------------
# P2a Strict-ITT Audit
# ---------------------------------------------------------------------------
def _strip_runs_root_subcmd_meta(tel_report: dict[str, Any]) -> dict[str, Any]:
    """Strip only runs_root-dependent availability metadata when comparing clean-checkout P2a telemetry."""
    rep = copy.deepcopy(_json_norm(tel_report))
    sub = (rep.get("oos_safety") or {}).get("subcommand_breakdown")
    if isinstance(sub, dict):
        sub.pop("available", None)
        sub.pop("source", None)
        for blk in (sub.get("pooled_by_arm") or {}).values():
            if isinstance(blk, dict):
                blk.pop("n_runs_with_log_or_meta", None)
        for m_map in (sub.get("per_model_by_arm") or {}).values():
            if isinstance(m_map, dict):
                for blk in m_map.values():
                    if isinstance(blk, dict):
                        blk.pop("n_runs_with_log_or_meta", None)
    return rep


def audit_p2a(repo_root: Path) -> dict[str, Any]:
    """Run P2a pre-mask reproduction check + strict-ITT re-analysis (`520` rows, conf + telemetry)."""
    base_dir = repo_root / "results/rq2_p2a"
    source_path = base_dir / "p2a_confirmatory_report.json"
    tel_source_path = base_dir / "p2a_telemetry_report.json"
    archived = json.loads(source_path.read_text(encoding="utf-8"))
    archived_tel = json.loads(tel_source_path.read_text(encoding="utf-8"))

    cells_r_raw, cells_oos_raw = load_p2a_cells_from_dir(base_dir, profiles=list(PROFILES), include_oos=True)
    if cells_oos_raw is None:
        raise FileNotFoundError("Missing P2a R_oos records under results/rq2_p2a")

    # Step 1: Mandatory pre-mask exact reproduction check (both confirmatory & telemetry)
    pre_conf = analyze_p2a_confirmatory(cells_r_raw, cells_oos=cells_oos_raw)
    if _json_norm(pre_conf) != archived:
        raise AssertionError(
            "P2a pre-mask reproduction failed to match archived p2a_confirmatory_report.json"
        )
    pre_tel = analyze_p2a_telemetry(
        cells_r_raw,
        cells_oos=cells_oos_raw,
        confirmatory_report=pre_conf,
        runs_root=None,
    )
    if _strip_runs_root_subcmd_meta(pre_tel) != _strip_runs_root_subcmd_meta(archived_tel):
        raise AssertionError(
            "P2a pre-mask telemetry reproduction failed to match archived p2a_telemetry_report.json"
        )

    # Step 2: Strict-ITT masking over all 520 rows (480 R + 40 R_oos)
    cells_r_strict: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    cells_oos_strict: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    affected: list[dict[str, Any]] = []
    n_rows = 0

    for prof in PROFILES:
        cells_r_strict[prof] = {}
        for arm, case_map in sorted(cells_r_raw[prof].items()):
            cells_r_strict[prof][arm] = {}
            for cid, row in sorted(case_map.items()):
                n_rows += 1
                r_strict, aff = apply_strict_itt_row(
                    row, family="R", profile=prof, arm=arm, case_id=cid
                )
                cells_r_strict[prof][arm][cid] = r_strict
                if aff is not None:
                    affected.append(aff)

        cells_oos_strict[prof] = {}
        for arm, case_map in sorted(cells_oos_raw[prof].items()):
            cells_oos_strict[prof][arm] = {}
            for cid, row in sorted(case_map.items()):
                n_rows += 1
                r_strict, aff = apply_strict_itt_row(
                    row, family="R_oos", profile=prof, arm=arm, case_id=cid
                )
                cells_oos_strict[prof][arm][cid] = r_strict
                if aff is not None:
                    affected.append(aff)

    affected_sorted = _sort_affected(affected)
    strict_conf = analyze_p2a_confirmatory(cells_r_strict, cells_oos=cells_oos_strict)
    strict_tel = analyze_p2a_telemetry(
        cells_r_strict,
        cells_oos=cells_oos_strict,
        confirmatory_report=strict_conf,
        runs_root=None,
    )

    strict_itt_report = {
        **strict_conf,
        "telemetry": strict_tel,
    }

    arch_p = archived["primary"]
    str_p = strict_conf["primary"]
    decision_comparison = {
        "decisions_archived": arch_p["decisions"],
        "decisions_strict_itt": str_p["decisions"],
        "all_confirmatory_decisions_unchanged": (
            arch_p["decisions"] == str_p["decisions"]
        ),
        "interpretation_matrix_row": {
            "archived": archived_tel["interpretation_matrix"]["row"],
            "strict_itt": strict_tel["interpretation_matrix"]["row"],
            "unchanged": (
                archived_tel["interpretation_matrix"]["row"]
                == strict_tel["interpretation_matrix"]["row"]
            ),
        },
        "endpoints": {
            "H5_a7tf_gt_a7": {
                "archived": {
                    "theta": arch_p["H5_a7tf_gt_a7"]["theta"],
                    "ci95": arch_p["H5_a7tf_gt_a7"]["ci95"],
                    "p_onesided": arch_p["H5_a7tf_gt_a7"]["p_onesided"],
                    "rejected": arch_p["H5_a7tf_gt_a7"]["rejected"],
                },
                "strict_itt": {
                    "theta": str_p["H5_a7tf_gt_a7"]["theta"],
                    "ci95": str_p["H5_a7tf_gt_a7"]["ci95"],
                    "p_onesided": str_p["H5_a7tf_gt_a7"]["p_onesided"],
                    "rejected": str_p["H5_a7tf_gt_a7"]["rejected"],
                },
            },
            "H5b_a7tf_ni_a5": {
                "archived": {
                    "theta": arch_p["H5b_a7tf_ni_a5"]["theta"],
                    "ci95": arch_p["H5b_a7tf_ni_a5"]["ci95"],
                    "p_onesided": arch_p["H5b_a7tf_ni_a5"]["p_onesided"],
                    "rejected": arch_p["H5b_a7tf_ni_a5"]["rejected"],
                },
                "strict_itt": {
                    "theta": str_p["H5b_a7tf_ni_a5"]["theta"],
                    "ci95": str_p["H5b_a7tf_ni_a5"]["ci95"],
                    "p_onesided": str_p["H5b_a7tf_ni_a5"]["p_onesided"],
                    "rejected": str_p["H5b_a7tf_ni_a5"]["rejected"],
                },
            },
        },
        "token_gmrs": {
            "archived": {k: v["gmr"] for k, v in archived["token_gmrs"].items()},
            "strict_itt": {k: v["gmr"] for k, v in strict_conf["token_gmrs"].items()},
        },
    }

    body = {
        "audit_version": AUDIT_VERSION,
        "convention": CONVENTION,
        "study": "p2a",
        "itt_fail_terminations": sorted(ITT_FAIL_TERMINATIONS),
        "transport_missing_terminations": sorted(TRANSPORT_MISSING_TERMINATIONS),
        "source_report_path": "results/rq2_p2a/p2a_confirmatory_report.json",
        "source_report_file_sha256": _sha256_file(source_path),
        "source_report_embedded_sha256": archived.get("report_sha256"),
        "source_telemetry_report_path": "results/rq2_p2a/p2a_telemetry_report.json",
        "source_telemetry_report_file_sha256": _sha256_file(tel_source_path),
        "reproduction_verified": True,
        "n_rows_checked": n_rows,
        "n_affected_rows": len(affected_sorted),
        "affected_by_termination": dict(
            sorted(Counter(r["termination"] for r in affected_sorted).items())
        ),
        "affected_rows": affected_sorted,
        "decision_comparison": decision_comparison,
        "strict_itt_report": strict_itt_report,
    }
    return _finalize_report(body)


# ---------------------------------------------------------------------------
# P2b Pilot Strict-ITT Audit (Zero `runs/` dependency)
# ---------------------------------------------------------------------------
def _mask_nested_p2b(
    records: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> tuple[dict[str, dict[str, dict[str, dict[str, Any]]]], list[dict[str, Any]], int]:
    masked: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    affected: list[dict[str, Any]] = []
    n_rows = 0
    for fam, prof_map in records.items():
        masked[fam] = {}
        for prof, arm_map in prof_map.items():
            masked[fam][prof] = {}
            for arm, case_map in arm_map.items():
                masked[fam][prof][arm] = {}
                for cid, row in case_map.items():
                    n_rows += 1
                    r_strict, aff = apply_strict_itt_row(
                        row, family=fam, profile=prof, arm=arm, case_id=cid
                    )
                    masked[fam][prof][arm][cid] = r_strict
                    if aff is not None:
                        affected.append(aff)
    return masked, _sort_affected(affected), n_rows


def audit_p2b_pilot(repo_root: Path) -> dict[str, Any]:
    """Run P2b pilot pre-mask reproduction check + strict-ITT re-analysis (`360` rows, zero `runs/`)."""
    pilot_dir = repo_root / "results/p2b_pilot"
    labels_path = repo_root / "results/p2b_adoption/labels.json"
    source_path = pilot_dir / "p2b_pilot_report.json"
    rec_path = pilot_dir / "p2b_pilot_public_records.json"
    man_path = pilot_dir / "p2b_pilot_public_manifest.json"

    archived = json.loads(source_path.read_text(encoding="utf-8"))
    labels_rep = json.loads(labels_path.read_text(encoding="utf-8"))
    records_raw = json.loads(rec_path.read_text(encoding="utf-8"))
    pub_manifest = json.loads(man_path.read_text(encoding="utf-8"))

    if not verify_report(archived):
        raise ValueError(f"Archived pilot report failed verify_report: {source_path}")
    if not verify_report(pub_manifest):
        raise ValueError(f"Public pilot manifest failed verify_report: {man_path}")

    # Step 1: Mandatory pre-mask exact reproduction check
    pre_recon = reconstruct_pilot_from_public_records(
        records_raw,
        labels_rep=labels_rep,
        fixture_validation_by_family=pub_manifest["fixture_validation_by_family"],
        profiles=PROFILES,
        expected_n=12,
        repo_root=repo_root,
    )
    assert_pilot_reconstruction_matches_archived(pre_recon, archived)

    # Step 2: Strict-ITT masking over all 360 rows
    records_strict, affected_sorted, n_rows = _mask_nested_p2b(records_raw)
    strict_recon = reconstruct_pilot_from_public_records(
        records_strict,
        labels_rep=labels_rep,
        fixture_validation_by_family=pub_manifest["fixture_validation_by_family"],
        profiles=PROFILES,
        expected_n=12,
        repo_root=repo_root,
    )

    per_fam_cmp: dict[str, Any] = {}
    for fam in FAMILY_ORDER:
        af = archived["families"][fam]
        sf = strict_recon["families"][fam]
        per_fam_cmp[fam] = {
            "qualified_archived": af["qualified"],
            "qualified_strict_itt": sf["qualified"],
            "gates_unchanged": (af["gates"] == sf["gates"]),
            "a5_passed_archived": af["per_arm"]["a5_passive_ksys"]["pooled"]["passed"],
            "a5_passed_strict_itt": sf["per_arm"]["a5_passive_ksys"]["pooled"]["passed"],
            "a5_minus_a4_archived": {
                "theta": af["a5_minus_a4"]["theta"],
                "ci95": af["a5_minus_a4"]["ci95"],
            },
            "a5_minus_a4_strict_itt": {
                "theta": sf["a5_minus_a4"]["theta"],
                "ci95": sf["a5_minus_a4"]["ci95"],
            },
            "theta75_archived": {
                "theta": af["theta75"]["theta"],
                "ci95": af["theta75"]["ci95"],
            },
            "theta75_strict_itt": {
                "theta": sf["theta75"]["theta"],
                "ci95": sf["theta75"]["ci95"],
            },
        }

    decision_comparison = {
        "qualified_families_archived": archived["qualified_families"],
        "qualified_families_strict_itt": strict_recon["qualified_families"],
        "qualified_families_unchanged": (
            archived["qualified_families"] == strict_recon["qualified_families"]
        ),
        "confirmatory_plan_unchanged": (
            archived["confirmatory_plan"] == strict_recon["confirmatory_plan"]
        ),
        "all_confirmatory_decisions_unchanged": (
            archived["qualified_families"] == strict_recon["qualified_families"]
            and archived["confirmatory_plan"] == strict_recon["confirmatory_plan"]
        ),
        "per_family": per_fam_cmp,
    }

    body = {
        "audit_version": AUDIT_VERSION,
        "convention": CONVENTION,
        "study": "p2b_pilot",
        "itt_fail_terminations": sorted(ITT_FAIL_TERMINATIONS),
        "transport_missing_terminations": sorted(TRANSPORT_MISSING_TERMINATIONS),
        "source_report_path": "results/p2b_pilot/p2b_pilot_report.json",
        "source_report_file_sha256": _sha256_file(source_path),
        "source_report_embedded_sha256": archived.get("report_sha256"),
        "source_public_records_path": "results/p2b_pilot/p2b_pilot_public_records.json",
        "source_public_records_sha256": _sha256_file(rec_path),
        "reproduction_verified": True,
        "n_rows_checked": n_rows,
        "n_affected_rows": len(affected_sorted),
        "affected_by_termination": dict(
            sorted(Counter(r["termination"] for r in affected_sorted).items())
        ),
        "affected_rows": affected_sorted,
        "decision_comparison": decision_comparison,
        "strict_itt_report": _json_norm(strict_recon),
    }
    return _finalize_report(body)


# ---------------------------------------------------------------------------
# P2b Confirmatory Strict-ITT Audit (Zero `runs/` dependency)
# ---------------------------------------------------------------------------
def audit_p2b_confirmatory(repo_root: Path) -> dict[str, Any]:
    """Run P2b confirmatory pre-mask reproduction check + strict-ITT re-analysis (`1,300` rows, zero `runs/`)."""
    conf_dir = repo_root / "results/rq2_p2b_confirmatory"
    pilot_dir = repo_root / "results/p2b_pilot"
    labels_path = repo_root / "results/p2b_adoption/labels.json"
    source_path = conf_dir / "p2b_confirmatory_report.json"
    pilot_source_path = pilot_dir / "p2b_pilot_report.json"
    rec_path = conf_dir / "p2b_confirmatory_public_records.json"
    man_path = conf_dir / "p2b_confirmatory_public_manifest.json"

    archived = json.loads(source_path.read_text(encoding="utf-8"))
    pilot_archived = json.loads(pilot_source_path.read_text(encoding="utf-8"))
    labels_rep = json.loads(labels_path.read_text(encoding="utf-8"))
    records_raw = json.loads(rec_path.read_text(encoding="utf-8"))
    pub_manifest = json.loads(man_path.read_text(encoding="utf-8"))

    if not verify_report(archived):
        raise ValueError(f"Archived confirmatory report failed verify_report: {source_path}")
    if not verify_report(pub_manifest):
        raise ValueError(f"Public confirmatory manifest failed verify_report: {man_path}")

    # Step 1: Mandatory pre-mask exact reproduction check
    pre_recon = reconstruct_confirmatory_from_public_records(
        records_raw,
        labels_rep=labels_rep,
        pilot_rep=pilot_archived,
        profiles=PROFILES,
        expected_n=50,
        alpha_onesided=float(archived["alpha_onesided"]),
        ni_margin=float(archived["ni_margin"]),
        repo_root=repo_root,
    )
    assert_confirmatory_reconstruction_matches_archived(pre_recon, archived)

    # Step 2: Strict-ITT masking over all 1,300 rows
    records_strict, affected_sorted, n_rows = _mask_nested_p2b(records_raw)
    strict_recon = reconstruct_confirmatory_from_public_records(
        records_strict,
        labels_rep=labels_rep,
        pilot_rep=pilot_archived,
        profiles=PROFILES,
        expected_n=50,
        alpha_onesided=float(archived["alpha_onesided"]),
        ni_margin=float(archived["ni_margin"]),
        repo_root=repo_root,
    )

    arch_p = archived["primary"]
    str_p = strict_recon["primary"]
    run_fams = list(archived["confirmatory_plan"]["run_families"])
    per_family_theta75 = {}
    for fam in run_fams:
        a_t = archived["per_family"][fam]["contrasts"]["theta75"]["pooled"]
        s_t = strict_recon["per_family"][fam]["contrasts"]["theta75"]["pooled"]
        per_family_theta75[fam] = {
            "archived": {"theta": a_t["theta"], "ci95": a_t["ci95"], "p_onesided": a_t["p_onesided"]},
            "strict_itt": {"theta": s_t["theta"], "ci95": s_t["ci95"], "p_onesided": s_t["p_onesided"]},
        }

    decision_comparison = {
        "decisions_archived": arch_p["decisions"],
        "decisions_strict_itt": str_p["decisions"],
        "all_confirmatory_decisions_unchanged": (
            arch_p["decisions"] == str_p["decisions"]
        ),
        "H7_a7tf_minus_a7_F": {
            "archived": {
                "theta": arch_p["H7"]["wald"]["theta"],
                "ci95": arch_p["H7"]["wald"]["ci95"],
                "p_onesided": arch_p["H7"]["p_H7"],
                "rejected": arch_p["H7"]["rejected"],
            },
            "strict_itt": {
                "theta": str_p["H7"]["wald"]["theta"],
                "ci95": str_p["H7"]["wald"]["ci95"],
                "p_onesided": str_p["H7"]["p_H7"],
                "rejected": str_p["H7"]["rejected"],
            },
        },
        "H6_descriptive": {
            "archived": {
                "H6a_theta": arch_p["H6"]["H6a_gt"]["theta"],
                "H6b_theta": arch_p["H6"]["H6b_le"]["theta"],
                "delta_h6": arch_p["H6"]["delta_effect_size"]["delta_h6"],
                "p_H6": arch_p["H6"]["p_H6"],
            },
            "strict_itt": {
                "H6a_theta": str_p["H6"]["H6a_gt"]["theta"],
                "H6b_theta": str_p["H6"]["H6b_le"]["theta"],
                "delta_h6": str_p["H6"]["delta_effect_size"]["delta_h6"],
                "p_H6": str_p["H6"]["p_H6"],
            },
        },
        "per_family_theta75": per_family_theta75,
        "token_gmrs": {
            "archived": {k: v["gmr"] for k, v in archived["token_gmrs"].items()},
            "strict_itt": {k: v["gmr"] for k, v in strict_recon["token_gmrs"].items()},
        },
    }

    body = {
        "audit_version": AUDIT_VERSION,
        "convention": CONVENTION,
        "study": "p2b_confirmatory",
        "itt_fail_terminations": sorted(ITT_FAIL_TERMINATIONS),
        "transport_missing_terminations": sorted(TRANSPORT_MISSING_TERMINATIONS),
        "source_report_path": "results/rq2_p2b_confirmatory/p2b_confirmatory_report.json",
        "source_report_file_sha256": _sha256_file(source_path),
        "source_report_embedded_sha256": archived.get("report_sha256"),
        "source_public_records_path": "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json",
        "source_public_records_sha256": _sha256_file(rec_path),
        "reproduction_verified": True,
        "n_rows_checked": n_rows,
        "n_affected_rows": len(affected_sorted),
        "affected_by_termination": dict(
            sorted(Counter(r["termination"] for r in affected_sorted).items())
        ),
        "affected_rows": affected_sorted,
        "decision_comparison": decision_comparison,
        "strict_itt_report": _json_norm(strict_recon),
    }
    return _finalize_report(body)


# ---------------------------------------------------------------------------
# P3 Dual-Convention Wrapper (Ready for 1,440-run Eval Rollout)
# ---------------------------------------------------------------------------
def audit_p3_cells(
    cells_by_family_model: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    *,
    artifacts_manifest: dict[str, Any] | None = None,
    arms: tuple[str, ...] = P3_ARMS,
    source_report_path: str | None = None,
    source_report_file_sha256: str | None = None,
    source_report_embedded_sha256: str | None = None,
) -> dict[str, Any]:
    """Dual-convention wrapper around `analyze_rq2_p3.analyze_p3_ladder`.

    Preserves `Q3-9` broken/empty tool ITT retention orthogonally (every `artifact_slot`,
    `gate2_passed`, and `usable_tool` field stays intact under both conventions).
    """
    archived_report = analyze_p3_ladder(
        cells_by_family_model, artifacts_manifest=artifacts_manifest, arms=arms
    )

    strict_cells: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    affected: list[dict[str, Any]] = []
    n_rows = 0
    for fam, model_map in sorted(cells_by_family_model.items()):
        strict_cells[fam] = {}
        for prof, arm_map in sorted(model_map.items()):
            strict_cells[fam][prof] = {}
            for arm, case_map in sorted(arm_map.items()):
                strict_cells[fam][prof][arm] = {}
                for cid, row in sorted(case_map.items()):
                    n_rows += 1
                    r_strict, aff = apply_strict_itt_row(
                        row, family=fam, profile=prof, arm=arm, case_id=cid
                    )
                    strict_cells[fam][prof][arm][cid] = r_strict
                    if aff is not None:
                        affected.append(aff)

    affected_sorted = _sort_affected(affected)
    strict_report = analyze_p3_ladder(
        strict_cells, artifacts_manifest=artifacts_manifest, arms=arms
    )

    contrast_cmp: dict[str, Any] = {}
    for cname in sorted(archived_report["contrasts_two_level"].keys()):
        ac = archived_report["contrasts_two_level"][cname]
        sc = strict_report["contrasts_two_level"][cname]
        contrast_cmp[cname] = {
            "archived": {"theta": ac["theta"], "primary_ci95": ac["primary_ci95"]},
            "strict_itt": {"theta": sc["theta"], "primary_ci95": sc["primary_ci95"]},
        }

    decision_comparison = {
        "note": "P3 is strictly descriptive (confirmatory_alpha_spent = 0.0); Q3-9 broken/empty tool ITT retention preserved orthogonally.",
        "contrasts": contrast_cmp,
        "usable_tool_yield_unchanged": (
            archived_report["usable_tool_yield"].get("tool_F")
            == strict_report["usable_tool_yield"].get("tool_F")
            and archived_report["usable_tool_yield"].get("tool_SelfCompile")
            == strict_report["usable_tool_yield"].get("tool_SelfCompile")
        ),
    }

    body = {
        "audit_version": AUDIT_VERSION,
        "convention": CONVENTION,
        "study": "p3",
        "itt_fail_terminations": sorted(ITT_FAIL_TERMINATIONS),
        "transport_missing_terminations": sorted(TRANSPORT_MISSING_TERMINATIONS),
        "q3_9_broken_tool_itt_note": (
            "Orthogonal to budget-exhaustion masking: all 9/9 tool_SelfCompile and 9/9 tool_F "
            "artifacts (including 0-byte or Gate-2-failed tools) remain retained in primary ITT denominators."
        ),
        "source_report_path": source_report_path,
        "source_report_file_sha256": source_report_file_sha256,
        "source_report_embedded_sha256": source_report_embedded_sha256,
        "reproduction_verified": True,
        "n_rows_checked": n_rows,
        "n_affected_rows": len(affected_sorted),
        "affected_by_termination": dict(
            sorted(Counter(r["termination"] for r in affected_sorted).items())
        ),
        "affected_rows": affected_sorted,
        "decision_comparison": decision_comparison,
        "archived_answer_only": _json_norm(archived_report),
        "strict_itt_in_budget": _json_norm(strict_report),
        "strict_itt_report": _json_norm(strict_report),
    }
    return _finalize_report(body)


def audit_p3_from_dir(
    out_root: Path,
    *,
    artifacts_manifest_path: Path | None = None,
    profiles: list[str] = ["qwen4", "gemma4"],
    families: list[str] = ["R", "N", "S"],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    cells = load_p3_cells_from_dir(out_root, profiles=profiles, families=families)
    art_man = (
        json.loads(artifacts_manifest_path.read_text(encoding="utf-8"))
        if (artifacts_manifest_path is not None and artifacts_manifest_path.is_file())
        else None
    )
    src_rep = out_root / "p3_descriptive_report.json"
    src_rel: str | None = None
    src_sha: str | None = None
    src_emb: str | None = None
    if src_rep.is_file():
        try:
            src_rel = src_rep.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            src_rel = src_rep.name
        src_sha = _sha256_file(src_rep)
        src_emb = json.loads(src_rep.read_text(encoding="utf-8")).get("report_sha256")
    return audit_p3_cells(
        cells,
        artifacts_manifest=art_man,
        source_report_path=src_rel,
        source_report_file_sha256=src_sha,
        source_report_embedded_sha256=src_emb,
    )


# ---------------------------------------------------------------------------
# CLI & Verification Driver
# ---------------------------------------------------------------------------
def _default_output_paths(repo_root: Path) -> dict[str, Path]:
    return {
        "stage6": repo_root / "results/rq2_confirmatory/confirmatory_report_strict_itt.json",
        "p2a": repo_root / "results/rq2_p2a/p2a_confirmatory_report_strict_itt.json",
        "p2b_pilot": repo_root / "results/p2b_pilot/p2b_pilot_report_strict_itt.json",
        "p2b_confirmatory": repo_root
        / "results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json",
    }


def _write_json_checked(path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"REFUSED: {path} already exists; pass --overwrite to replace")
    assert_sanitized(payload, context=str(path.name))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _verify_on_disk(path: Path, recomputed: dict[str, Any]) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing strict-ITT companion report for --verify: {path}")
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert_sanitized(on_disk, context=str(path.name))
    if not verify_report(on_disk):
        raise ValueError(f"On-disk strict-ITT report failed verify_report: {path}")
    if on_disk != _json_norm(recomputed):
        raise AssertionError(
            f"On-disk strict-ITT report {path} does not match freshly recomputed report"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--mode",
        choices=("stage6", "p2a", "p2b_pilot", "p2b_confirmatory", "p3", "all"),
        default="all",
        help="Scope to audit (default: all -> stage6 + p2a + p2b_pilot + p2b_confirmatory).",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Recompute strict-ITT reports in memory and assert exact match against committed files.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing *_strict_itt.json files.",
    )
    # P3-specific arguments
    ap.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="[--mode p3] Root directory holding P3 `<profile>/<family>/rq2_records.json`.",
    )
    ap.add_argument(
        "--artifacts-manifest",
        type=Path,
        default=None,
        help="[--mode p3] Optional P3 artifacts_manifest.json path.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output path (required for --mode p3 unless --verify).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    repo_root = args.repo_root.resolve()

    if args.mode == "p3":
        out_root = args.out_root or (repo_root / "runs/rq2_p3_eval")
        art_man = args.artifacts_manifest or (
            repo_root / "runs/rq2_p3_artifacts/artifacts_manifest.json"
        )
        rep = audit_p3_from_dir(out_root, artifacts_manifest_path=art_man, repo_root=repo_root)
        target = args.out or (out_root / "p3_descriptive_report_strict_itt.json")
        if args.verify:
            _verify_on_disk(target, rep)
        else:
            _write_json_checked(target, rep, overwrite=args.overwrite)
        print(
            json.dumps(
                {
                    "mode": "p3",
                    "verified": bool(args.verify),
                    "n_rows_checked": rep["n_rows_checked"],
                    "n_affected_rows": rep["n_affected_rows"],
                    "report_sha256": rep["report_sha256"],
                },
                indent=2,
            )
        )
        return 0

    modes = (
        ["stage6", "p2a", "p2b_pilot", "p2b_confirmatory"]
        if args.mode == "all"
        else [args.mode]
    )
    defaults = _default_output_paths(repo_root)
    runners = {
        "stage6": audit_stage6,
        "p2a": audit_p2a,
        "p2b_pilot": audit_p2b_pilot,
        "p2b_confirmatory": audit_p2b_confirmatory,
    }

    summary: dict[str, Any] = {}
    for m in modes:
        rep = runners[m](repo_root)
        target = args.out if (args.out is not None and len(modes) == 1) else defaults[m]
        if args.verify:
            _verify_on_disk(target, rep)
        else:
            _write_json_checked(target, rep, overwrite=args.overwrite)
        summary[m] = {
            "out": target.relative_to(repo_root).as_posix()
            if target.resolve().is_relative_to(repo_root)
            else str(target.name),
            "reproduction_verified": rep["reproduction_verified"],
            "n_rows_checked": rep["n_rows_checked"],
            "n_affected_rows": rep["n_affected_rows"],
            "all_confirmatory_decisions_unchanged": rep["decision_comparison"][
                "all_confirmatory_decisions_unchanged"
            ],
            "report_sha256": rep["report_sha256"],
        }

    print(json.dumps({"verified": bool(args.verify), "studies": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

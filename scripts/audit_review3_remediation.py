#!/usr/bin/env python3
"""Zero-Compute Round-2 Review Remediation Audit & Clean-Checkout Verifier (2026-12-26).

Produces and deterministically verifies `results/review3_remediation_report.json` strictly
from tracked `results/` records (pure Python standard library, ZERO `runs/` or GIS dependency):

  - Section 1 (Post-Hoc Task-Type Sensitivity):
      * Decomposes Study 1 (`a7_active - a5_passive_ksys`, strict-ITT, 300 tasks / 600 runs per arm)
        by road turn-restriction tasks (`N-h2`, 60 tasks), transit clock-change tasks (`S-h3`, 40 tasks),
        and remaining tasks (200 tasks), keeping equal 1/3 family weights (`+18.00 -> +0.25 [-4.37, +4.87] pp`,
        output-token GMR `0.4782 -> 0.4708`, and `0.4948` across the 270 pairs where both arms pass).
      * Single-stratum exclusions (`N-h2` only: `+5.92 pp`; `S-h3` only: `+12.33 pp`).
      * Cross-study exclusion table across Study 1, P3 Reference Author (`a7_H - a5_H`),
        P3 Frontier Author (`tool_F - text_F`), and V3-Scale (`DeepSeek 1017` anchor subset).
      * Six-family equal-weight summary excluding `N-h2` & `S-h3` (`+8.29 [-8.53, +25.12] pp`, t_5 CI).
  - Section 2 (P3 Post-Hoc Author-Effect DiD & Same-Model Comparison):
      * Two-level Satterthwaite-t difference-in-differences `(a7_H - a5_H) - (tool_F - text_F)`
        paired by `(task, model, artifact_slot)`: `+13.33 [-0.53, +27.20] pp`.
      * Same-model, same-feedback comparison `tool_SelfCompile - text_SelfRefine`
        (`103/240` vs `142/240`, `-16.25 [-33.84, +1.34] pp`, GMR `0.7776 [0.5537, 1.0921]`).
  - Section 3 (Frontier Check `bare36` Strict-ITT Verification):
      * Confirms `qwen4` text rules on the 36-task subset is `30/36 (83.3%)` under strict-ITT
        (vs `31/36 = 86.1%` archived answer-only; `rq2_s_051_hel_h2` ended with `max_steps`).
  - Section 4 (Main Study Mechanism Bounds):
      * `a6_passive_kstdout` rule-prefix detection count (`510/600` runs).
      * `a7_opaque - a7_active` strict-ITT paired anchor contrast (`+4.17 [-2.10, +10.44] pp`).
  - Section 5 (V3-Depth Paired Active-Transit Failures & Shortcut Evidence):
      * `47/57` shallow active-transit failures match `local_clock` (`37`) or
        `trap_midnight_plus_offset` (`10`) wrong-method answers; `43/47` pass with the deep tool;
        of the `10`, `8` wrote "local noon minus 12 hours" without converting to UTC first and `2` used
        local midnight (same answer). None of the `320` transit runs shows code evidence of an
        equivalent-origin detour; road runs were not searched for one.

All analyses are post-hoc/descriptive and alter no frozen file or preregistered verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_review_remediation as arr  # noqa: E402

SCHEMA_VERSION = "review3-remediation-report-v1"
DEFAULT_OUT_REL = Path("results/review3_remediation_report.json")

PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
FAMILIES: tuple[str, ...] = ("R", "N", "S")
P2B_FAMILIES: tuple[str, ...] = ("P", "F", "H")
Z_95 = 1.96
T_CRIT_DF5_95 = 2.570581835636314  # Exact two-sided Student-t_{df=5, 0.975}

INPUT_RELS: tuple[str, ...] = (
    "results/rq2_confirmatory/qwen4/R/rq2_records.json",
    "results/rq2_confirmatory/qwen4/N/rq2_records.json",
    "results/rq2_confirmatory/qwen4/S/rq2_records.json",
    "results/rq2_confirmatory/gemma4/R/rq2_records.json",
    "results/rq2_confirmatory/gemma4/N/rq2_records.json",
    "results/rq2_confirmatory/gemma4/S/rq2_records.json",
    "results/rq2_confirmatory/qwen4/R/rq2_anchors_records.json",
    "results/rq2_confirmatory/qwen4/N/rq2_anchors_records.json",
    "results/rq2_confirmatory/qwen4/S/rq2_anchors_records.json",
    "results/rq2_confirmatory/gemma4/R/rq2_anchors_records.json",
    "results/rq2_confirmatory/gemma4/N/rq2_anchors_records.json",
    "results/rq2_confirmatory/gemma4/S/rq2_anchors_records.json",
    "results/rq2_gemini_ceiling/bare36_summary.json",
    "results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json",
    "results/rq2_p3/p3_public_records.json",
    "results/rq2_p3_n_v2/p3_n_v2_public_records.json",
    "results/rq2_p3_n_v2/p3_v1_2_composite_report.json",
    "results/rq2_v3_scale/records_R.json",
    "results/rq2_v3_scale/records_N.json",
    "results/rq2_v3_scale/records_S.json",
    "results/rq2_v3_depth/records.json",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _strict_pass(row: dict[str, Any]) -> int:
    return int(bool(row.get("pass")) and str(row.get("termination") or "") == "final")


def _load_tracked_inputs(repo_root: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}
    loaded: dict[str, Any] = {}
    for rel in INPUT_RELS:
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required tracked artifact: {fp}")
        hashes[rel] = _sha256_file(fp)
        loaded[rel] = json.loads(fp.read_text(encoding="utf-8"))
    loaded["_hashes"] = hashes
    return loaded


def compute_stage6_subset(
    core_by_mf: dict[tuple[str, str], dict[str, Any]],
    *,
    excluded_strata: set[tuple[str, str]],
    tool_arm: str = "a7_active",
    text_arm: str = "a5_passive_ksys",
) -> dict[str, Any]:
    """Family-equal instance-clustered Wald contrast + completion-token GMR on a Stage-6 subset."""
    fam_means: list[float] = []
    fam_vars: list[float] = []
    per_family: dict[str, dict[str, Any]] = {}
    cell_log_means: list[float] = []
    both_pass_log_means: list[float] = []
    both_pass_count = 0
    total_tasks = 0
    total_tool_pass = 0
    total_text_pass = 0

    for fam in FAMILIES:
        data = [core_by_mf[(m, fam)] for m in PROFILES]
        cids = sorted(
            cid
            for cid, row in data[0][tool_arm].items()
            if (fam, str(row.get("stratum") or "")) not in excluded_strata
        )
        pairs = [[(d[tool_arm][cid], d[text_arm][cid]) for d in data] for cid in cids]
        diffs = [statistics.mean(_strict_pass(a) - _strict_pass(b) for a, b in p) for p in pairs]
        fm = statistics.mean(diffs)
        fv = statistics.variance(diffs) / len(diffs)
        fam_means.append(fm)
        fam_vars.append(fv)

        fam_tool = sum(_strict_pass(a) for p in pairs for a, _ in p)
        fam_text = sum(_strict_pass(b) for p in pairs for _, b in p)
        total_tasks += len(cids)
        total_tool_pass += fam_tool
        total_text_pass += fam_text

        fam_cell_logs: list[float] = []
        fam_both_count = 0
        for cell in zip(*pairs):
            lrs = [
                math.log(float(a["completion_tokens"]) / float(b["completion_tokens"]))
                for a, b in cell
            ]
            cell_log_means.append(statistics.mean(lrs))
            fam_cell_logs.append(statistics.mean(lrs))
            ok_lrs = [lr for lr, (a, b) in zip(lrs, cell) if _strict_pass(a) and _strict_pass(b)]
            both_pass_count += len(ok_lrs)
            fam_both_count += len(ok_lrs)
            both_pass_log_means.append(statistics.mean(ok_lrs))

        f_half = Z_95 * 100.0 * math.sqrt(fv)
        per_family[fam] = {
            "n_tasks": len(cids),
            "n_runs_per_arm": 2 * len(cids),
            "tool_passed": fam_tool,
            "text_passed": fam_text,
            "net_passed_diff": fam_tool - fam_text,
            "delta_pp": round(100.0 * fm, 2),
            "ci95_wald_pp": [round(100.0 * fm - f_half, 2), round(100.0 * fm + f_half, 2)],
            "completion_token_gmr": round(math.exp(statistics.mean(fam_cell_logs)), 4),
            "both_pass_pairs": fam_both_count,
        }

    delta = 100.0 * statistics.mean(fam_means)
    se = 100.0 * math.sqrt(sum(fam_vars)) / len(FAMILIES)
    half = Z_95 * se
    return {
        "excluded_strata": sorted(f"{f}-{s}" for f, s in excluded_strata),
        "n_tasks": total_tasks,
        "n_runs_per_arm": 2 * total_tasks,
        "tool_passed": total_tool_pass,
        "text_passed": total_text_pass,
        "net_passed_diff": total_tool_pass - total_text_pass,
        "family_equal_delta_pp": round(delta, 2),
        "family_equal_se_pp": round(se, 2),
        "family_equal_ci95_wald_pp": [round(delta - half, 2), round(delta + half, 2)],
        "completion_token_gmr": round(math.exp(statistics.mean(cell_log_means)), 4),
        "both_pass_efficiency_check": {
            "descriptive_only": True,
            "note": "Conditioned on both arms passing; descriptive robustness check only.",
            "n_both_pass_pairs": both_pass_count,
            "completion_token_gmr_6cell_equal": round(
                math.exp(statistics.mean(both_pass_log_means)), 4
            ),
        },
        "per_family": per_family,
    }


def compute_p3_two_level_subset(
    p3_by_fam: dict[str, Any],
    *,
    arm_a: str,
    arm_b: str,
    excluded_strata: set[tuple[str, str]],
    did_sub_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Two-level Satterthwaite-t contrast (or DiD) on clean P3-v1.2 composite records."""
    per_fam_acc: dict[str, dict[str, Any]] = {}
    per_fam_log: dict[str, dict[str, Any]] = {}
    n_tasks_by_fam: dict[str, int] = {}

    for fam in FAMILIES:
        slot_acc: dict[str, list[float]] = {}
        slot_log: dict[str, list[float]] = {}
        cids = sorted(p3_by_fam[fam]["qwen4"][arm_a].keys())
        kept = 0
        for cid in cids:
            row0 = p3_by_fam[fam]["qwen4"][arm_a][cid]
            if (fam, str(row0.get("stratum") or "")) in excluded_strata:
                continue
            kept += 1
            slot = str(row0["artifact_slot"])
            acc_vals: list[float] = []
            log_vals: list[float] = []
            for prof in PROFILES:
                ra = p3_by_fam[fam][prof][arm_a][cid]
                rb = p3_by_fam[fam][prof][arm_b][cid]
                if did_sub_pair is None:
                    acc_vals.append(float(_strict_pass(ra) - _strict_pass(rb)))
                    log_vals.append(
                        math.log(float(ra["completion_tokens"]) / float(rb["completion_tokens"]))
                    )
                else:
                    rc = p3_by_fam[fam][prof][did_sub_pair[0]][cid]
                    rd = p3_by_fam[fam][prof][did_sub_pair[1]][cid]
                    acc_vals.append(
                        float(
                            (_strict_pass(ra) - _strict_pass(rb))
                            - (_strict_pass(rc) - _strict_pass(rd))
                        )
                    )
            slot_acc.setdefault(slot, []).append(statistics.mean(acc_vals))
            if log_vals:
                slot_log.setdefault(slot, []).append(statistics.mean(log_vals))
        n_tasks_by_fam[fam] = kept
        per_fam_acc[fam] = arr.two_level_contrast_from_artifact_blocks(slot_acc)
        if did_sub_pair is None:
            per_fam_log[fam] = arr.two_level_contrast_from_artifact_blocks(slot_log)

    pooled_acc = arr._pool_weighted_two_level(per_fam_acc, weighting="family_equal")
    out: dict[str, Any] = {
        "excluded_strata": sorted(f"{f}-{s}" for f, s in excluded_strata),
        "n_tasks": sum(n_tasks_by_fam.values()),
        "n_tasks_by_family": n_tasks_by_fam,
        "theta_pp": pooled_acc["theta_pp"],
        "se_two_level_pp": round(100.0 * pooled_acc["se_two_level"], 2),
        "df_satterthwaite": pooled_acc["df_satterthwaite"],
        "ci95_satterthwaite_t_pp": pooled_acc["ci95_satterthwaite_t_pp"],
        "per_family_theta_pp": {f: round(100.0 * per_fam_acc[f]["theta"], 2) for f in FAMILIES},
    }
    if did_sub_pair is None:
        pooled_log = arr._pool_weighted_two_level(per_fam_log, weighting="family_equal")
        lo_l, hi_l = pooled_log["ci95_satterthwaite_t"]
        out["completion_token_gmr"] = round(math.exp(pooled_log["theta"]), 4)
        out["completion_token_gmr_ci95_satt"] = [round(math.exp(lo_l), 4), round(math.exp(hi_l), 4)]
    return out


def compute_v3_scale_subset(
    v3s_by_fam: dict[str, dict[str, Any]],
    *,
    excluded_strata: set[tuple[str, str]],
) -> dict[str, Any]:
    """Family-equal accuracy diff and completion-token GMR for V3-Scale (DeepSeek 1017 anchor)."""
    fam_diffs: list[float] = []
    fam_logs: list[float] = []
    per_family: dict[str, dict[str, Any]] = {}
    tot_n = 0
    tot_a7 = 0
    tot_a5 = 0

    for fam in FAMILIES:
        rec = v3s_by_fam[fam]
        diffs: list[float] = []
        logs: list[float] = []
        n_f = a7_f = a5_f = 0
        for cid, r7 in sorted(rec["a7_active"].items()):
            if (fam, str(r7.get("stratum") or "")) in excluded_strata:
                continue
            r5 = rec["a5_passive_ksys"][cid]
            p7, p5 = _strict_pass(r7), _strict_pass(r5)
            n_f += 1
            a7_f += p7
            a5_f += p5
            diffs.append(float(p7 - p5))
            logs.append(math.log(float(r7["completion_tokens"]) / float(r5["completion_tokens"])))
        tot_n += n_f
        tot_a7 += a7_f
        tot_a5 += a5_f
        fam_diffs.append(statistics.mean(diffs))
        fam_logs.append(statistics.mean(logs))
        per_family[fam] = {
            "n_tasks": n_f,
            "tool_passed": a7_f,
            "text_passed": a5_f,
            "delta_pp": round(100.0 * statistics.mean(diffs), 2),
            "completion_token_gmr": round(math.exp(statistics.mean(logs)), 4),
        }

    return {
        "excluded_strata": sorted(f"{f}-{s}" for f, s in excluded_strata),
        "note": "Reuses Study 1 anchor tasks; not an independent new-task replication.",
        "n_tasks": tot_n,
        "tool_passed": tot_a7,
        "text_passed": tot_a5,
        "family_equal_delta_pp": round(100.0 * statistics.mean(fam_diffs), 2),
        "completion_token_gmr": round(math.exp(statistics.mean(fam_logs)), 4),
        "per_family": per_family,
    }


def _compute_all_sections(inputs: dict[str, Any]) -> dict[str, Any]:
    core_by_mf = {
        (m, f): inputs[f"results/rq2_confirmatory/{m}/{f}/rq2_records.json"]
        for m in PROFILES
        for f in FAMILIES
    }
    anch_by_mf = {
        (m, f): inputs[f"results/rq2_confirmatory/{m}/{f}/rq2_anchors_records.json"]
        for m in PROFILES
        for f in FAMILIES
    }

    # --- Section 1: Post-hoc task-type sensitivity ---
    # 1a. Stage 6 breakdown by N-h2, S-h3, remaining, all
    buckets: dict[str, dict[str, int]] = {
        "N_h2": {"n_tasks": 0, "n_runs_per_arm": 0, "tool_passed": 0, "text_passed": 0},
        "S_h3": {"n_tasks": 0, "n_runs_per_arm": 0, "tool_passed": 0, "text_passed": 0},
        "remaining": {"n_tasks": 0, "n_runs_per_arm": 0, "tool_passed": 0, "text_passed": 0},
    }
    for fam in FAMILIES:
        data = [core_by_mf[(m, fam)] for m in PROFILES]
        for cid, row in sorted(data[0]["a7_active"].items()):
            st = str(row.get("stratum") or "")
            key = "N_h2" if (fam, st) == ("N", "h2") else ("S_h3" if (fam, st) == ("S", "h3") else "remaining")
            buckets[key]["n_tasks"] += 1
            buckets[key]["n_runs_per_arm"] += 2
            for d in data:
                buckets[key]["tool_passed"] += _strict_pass(d["a7_active"][cid])
                buckets[key]["text_passed"] += _strict_pass(d["a5_passive_ksys"][cid])
    for b in buckets.values():
        b["net_passed_diff"] = b["tool_passed"] - b["text_passed"]
    buckets["all"] = {
        "n_tasks": sum(buckets[k]["n_tasks"] for k in ("N_h2", "S_h3", "remaining")),
        "n_runs_per_arm": sum(buckets[k]["n_runs_per_arm"] for k in ("N_h2", "S_h3", "remaining")),
        "tool_passed": sum(buckets[k]["tool_passed"] for k in ("N_h2", "S_h3", "remaining")),
        "text_passed": sum(buckets[k]["text_passed"] for k in ("N_h2", "S_h3", "remaining")),
        "net_passed_diff": sum(buckets[k]["net_passed_diff"] for k in ("N_h2", "S_h3", "remaining")),
    }

    s6_full = compute_stage6_subset(core_by_mf, excluded_strata=set())
    s6_no_nh2 = compute_stage6_subset(core_by_mf, excluded_strata={("N", "h2")})
    s6_no_sh3 = compute_stage6_subset(core_by_mf, excluded_strata={("S", "h3")})
    s6_no_both = compute_stage6_subset(core_by_mf, excluded_strata={("N", "h2"), ("S", "h3")})

    # 1b. P3-v1.2 composite (R, S from rq2_p3 + N from rq2_p3_n_v2)
    p3_rs = inputs["results/rq2_p3/p3_public_records.json"]
    p3_nv2 = inputs["results/rq2_p3_n_v2/p3_n_v2_public_records.json"]
    p3_by_fam = {"R": p3_rs["R"], "N": p3_nv2["N"], "S": p3_rs["S"]}
    p3_ref_full = compute_p3_two_level_subset(
        p3_by_fam, arm_a="a7_H", arm_b="a5_H", excluded_strata=set()
    )
    p3_ref_excl = compute_p3_two_level_subset(
        p3_by_fam, arm_a="a7_H", arm_b="a5_H", excluded_strata={("N", "h2"), ("S", "h3")}
    )
    p3_fr_full = compute_p3_two_level_subset(
        p3_by_fam, arm_a="tool_F", arm_b="text_F", excluded_strata=set()
    )
    p3_fr_excl = compute_p3_two_level_subset(
        p3_by_fam, arm_a="tool_F", arm_b="text_F", excluded_strata={("N", "h2"), ("S", "h3")}
    )

    # 1c. V3-Scale (DeepSeek 1017 anchor)
    v3s_by_fam = {f: inputs[f"results/rq2_v3_scale/records_{f}.json"] for f in FAMILIES}
    v3s_full = compute_v3_scale_subset(v3s_by_fam, excluded_strata=set())
    v3s_excl = compute_v3_scale_subset(v3s_by_fam, excluded_strata={("N", "h2"), ("S", "h3")})

    # 1d. Six-family equal-weight summary excluding N-h2 & S-h3
    p2b_rep = inputs["results/rq2_p2b_confirmatory/p2b_confirmatory_report_strict_itt.json"]
    p2b_fams = p2b_rep["strict_itt_report"]["per_family"]
    six_fam_deltas_excl = {
        "R": s6_no_both["per_family"]["R"]["delta_pp"],
        "N_excl_h2": s6_no_both["per_family"]["N"]["delta_pp"],
        "S_excl_h3": s6_no_both["per_family"]["S"]["delta_pp"],
        "P": round(100.0 * float(p2b_fams["P"]["contrasts"]["theta75"]["pooled"]["theta"]), 2),
        "F": round(100.0 * float(p2b_fams["F"]["contrasts"]["theta75"]["pooled"]["theta"]), 2),
        "H": round(100.0 * float(p2b_fams["H"]["contrasts"]["theta75"]["pooled"]["theta"]), 2),
    }
    vals6 = list(six_fam_deltas_excl.values())
    mean6 = statistics.mean(vals6)
    se6 = statistics.stdev(vals6) / math.sqrt(len(vals6))
    six_fam_excl = {
        "note": "Post-hoc equal-weight summary across 6 non-randomly sampled task families after excluding N-h2 and S-h3.",
        "per_family_delta_pp": six_fam_deltas_excl,
        "mean_pp": round(mean6, 2),
        "se_pp": round(se6, 2),
        "df": 5,
        "ci95_t_pp": [round(mean6 - T_CRIT_DF5_95 * se6, 2), round(mean6 + T_CRIT_DF5_95 * se6, 2)],
    }

    section_1 = {
        "analysis_scope": "post_hoc_sensitivity_non_causal",
        "framing_note": (
            "Stratified post hoc by the two rules later selected for V3-Depth (N-h2 turn restrictions "
            "and S-h3 clock-change days). Does not alter preregistered verdicts or identify causal contributions."
        ),
        "stage6_stratum_breakdown": buckets,
        "stage6_subsets": {
            "full_300": s6_full,
            "exclude_N_h2_only_240": s6_no_nh2,
            "exclude_S_h3_only_260": s6_no_sh3,
            "exclude_N_h2_and_S_h3_200": s6_no_both,
        },
        "cross_study_excluding_N_h2_and_S_h3": {
            "main_study": {"full": s6_full, "excluded": s6_no_both},
            "p3_reference_author": {"full": p3_ref_full, "excluded": p3_ref_excl},
            "p3_frontier_author": {"full": p3_fr_full, "excluded": p3_fr_excl},
            "v3_scale_deepseek_1017_anchor": {"full": v3s_full, "excluded": v3s_excl},
        },
        "six_family_equal_weight_excluding_N_h2_and_S_h3": six_fam_excl,
    }

    # --- Section 2: P3 post-hoc author-effect DiD & same-model comparison ---
    p3_author_did = compute_p3_two_level_subset(
        p3_by_fam,
        arm_a="a7_H",
        arm_b="a5_H",
        excluded_strata=set(),
        did_sub_pair=("tool_F", "text_F"),
    )
    p3_comp = inputs["results/rq2_p3_n_v2/p3_v1_2_composite_report.json"]["strict_itt_in_budget"]
    sc_vs_sr_c = p3_comp["contrasts_two_level"]["tool_SelfCompile_minus_text_SelfRefine"]
    sc_vs_sr_g = p3_comp["token_gmrs"]["tool_SelfCompile_over_text_SelfRefine"]
    section_2 = {
        "post_hoc_author_did_ref_minus_frontier": {
            "definition": "(a7_H - a5_H) - (tool_F - text_F), paired by (task, model, artifact_slot)",
            "ref_theta_pp": p3_ref_full["theta_pp"],
            "frontier_theta_pp": p3_fr_full["theta_pp"],
            **p3_author_did,
            "limitations": (
                "Only 9 frontier authoring sessions; differs in tool output scope and authoring order "
                "as well as author identity."
            ),
        },
        "same_model_same_feedback_self_compile_vs_self_refine": {
            "tool_SelfCompile_passed": p3_comp["pooled_per_arm"]["tool_SelfCompile"]["passed"],
            "text_SelfRefine_passed": p3_comp["pooled_per_arm"]["text_SelfRefine"]["passed"],
            "n_per_arm": p3_comp["pooled_per_arm"]["tool_SelfCompile"]["n"],
            "theta_pp": round(100.0 * float(sc_vs_sr_c["theta"]), 2),
            "ci95_satterthwaite_t_pp": [round(100.0 * float(x), 2) for x in sc_vs_sr_c["primary_ci95"]],
            "df_satterthwaite": sc_vs_sr_c["df_satterthwaite"],
            "completion_token_gmr": sc_vs_sr_g["gmr"],
            "completion_token_gmr_ci95_satt": sc_vs_sr_g["gmr_primary_ci95_t"],
        },
    }

    # --- Section 3: Frontier check (bare36) strict-ITT verification ---
    b36 = inputs["results/rq2_gemini_ceiling/bare36_summary.json"]
    b36_cases = [(str(r["family"]), str(r["case"])) for r in b36["per_case"]]
    gemini_ok_itt = sum(
        1
        for r in b36["per_case"]
        if bool(r["gemini4_neon"].get("pass"))
        and str(r["gemini4_neon"].get("termination") or "") == "final"
    )
    bare36_arms: dict[str, dict[str, Any]] = {}
    for prof in PROFILES:
        bare36_arms[prof] = {}
        for arm, src_map in (
            ("a1_bare", anch_by_mf),
            ("a5_passive_ksys", core_by_mf),
            ("a7_active", core_by_mf),
            ("a8_active_ksys", anch_by_mf),
        ):
            arch_p = sum(1 for f, c in b36_cases if bool(src_map[(prof, f)][arm][c].get("pass")))
            itt_p = sum(1 for f, c in b36_cases if _strict_pass(src_map[(prof, f)][arm][c]))
            flips = [
                {
                    "family": f,
                    "case": c,
                    "termination": str(src_map[(prof, f)][arm][c].get("termination") or ""),
                }
                for f, c in b36_cases
                if bool(src_map[(prof, f)][arm][c].get("pass"))
                and not _strict_pass(src_map[(prof, f)][arm][c])
            ]
            bare36_arms[prof][arm] = {
                "n": len(b36_cases),
                "archived_passed": arch_p,
                "archived_pct": round(100.0 * arch_p / len(b36_cases), 1),
                "strict_itt_passed": itt_p,
                "strict_itt_pct": round(100.0 * itt_p / len(b36_cases), 1),
                "flips": flips,
            }
    section_3 = {
        "n_cases": len(b36_cases),
        "gemini4_neon_a1_bare": {
            "strict_itt_passed": gemini_ok_itt,
            "strict_itt_pct": round(100.0 * gemini_ok_itt / len(b36_cases), 1),
        },
        "open_weight_models_on_same_36_cases": bare36_arms,
    }

    # --- Section 4: Main study mechanism bounds ---
    a6_total = 0
    a6_prefix_seen = 0
    a6_by_cell: dict[str, dict[str, int]] = {}
    for fam in FAMILIES:
        for prof in PROFILES:
            rows = core_by_mf[(prof, fam)]["a6_passive_kstdout"]
            seen = sum(1 for r in rows.values() if bool(r.get("read_kstdout_capsule")))
            a6_total += len(rows)
            a6_prefix_seen += seen
            a6_by_cell[f"{fam}:{prof}"] = {"prefix_detected": seen, "n": len(rows)}

    op_means: list[float] = []
    op_vars: list[float] = []
    op_pass = 0
    ac_pass = 0
    for fam in FAMILIES:
        da = [anch_by_mf[(m, fam)] for m in PROFILES]
        cids = sorted(da[0]["a7_opaque"].keys())
        diffs = [
            statistics.mean(
                _strict_pass(d["a7_opaque"][cid]) - _strict_pass(d["a7_active"][cid]) for d in da
            )
            for cid in cids
        ]
        op_pass += sum(_strict_pass(d["a7_opaque"][cid]) for d in da for cid in cids)
        ac_pass += sum(_strict_pass(d["a7_active"][cid]) for d in da for cid in cids)
        op_means.append(statistics.mean(diffs))
        op_vars.append(statistics.variance(diffs) / len(diffs))
    op_delta = 100.0 * statistics.mean(op_means)
    op_half = Z_95 * 100.0 * math.sqrt(sum(op_vars)) / len(FAMILIES)

    section_4 = {
        "a6_passive_kstdout_rule_prefix_detection": {
            "detected_runs": a6_prefix_seen,
            "total_runs": a6_total,
            "rate_pct": round(100.0 * a6_prefix_seen / a6_total, 2),
            "by_cell": a6_by_cell,
        },
        "a7_opaque_minus_a7_active_anchor_120_strict_itt": {
            "n_tasks": 120,
            "n_runs_per_arm": 240,
            "a7_opaque_passed": op_pass,
            "a7_active_passed": ac_pass,
            "delta_pp": round(op_delta, 2),
            "ci95_wald_pp": [round(op_delta - op_half, 2), round(op_delta + op_half, 2)],
            "interpretation_note": "No drop detected; not an equivalence proof.",
        },
    }

    # --- Section 5: V3-Depth paired active-transit failures & equivalent-origin evidence ---
    v3d_rows = inputs["results/rq2_v3_depth/records.json"]
    s_sh = {
        (str(r["profile"]), str(r["pair_id"])): r
        for r in v3d_rows
        if r["family"] == "S" and r["role"] == "active" and r["arm"] == "shallow"
    }
    s_dp = {
        (str(r["profile"]), str(r["pair_id"])): r
        for r in v3d_rows
        if r["family"] == "S" and r["role"] == "active" and r["arm"] == "deep"
    }
    sh_fails = [k for k, r in s_sh.items() if not bool(r["pass"])]
    local_clock = [
        k for k in sh_fails if "local_clock" in ((s_sh[k].get("failure") or {}).get("matching_methods") or [])
    ]
    midnight = [
        k
        for k in sh_fails
        if "trap_midnight_plus_offset" in ((s_sh[k].get("failure") or {}).get("matching_methods") or [])
    ]
    either_clock_or_mid = sorted(set(local_clock) | set(midnight))
    deep_pass_among_matched = sum(1 for k in either_clock_or_mid if bool(s_dp[k]["pass"]))
    midnight_by_code: dict[str, int] = {}
    for k in midnight:
        cat = str((s_sh[k].get("failure") or {}).get("category"))
        midnight_by_code[cat] = midnight_by_code.get(cat, 0) + 1
    # Only transit records carry this field: the detour concerns the GTFS time origin.
    searched = [r for r in v3d_rows if r.get("equivalent_origins") is not None]
    equiv_origin_runs = sum(1 for r in searched if r["equivalent_origins"])

    section_5 = {
        "n_total_runs": len(v3d_rows),
        "equivalent_origin_searched_transit_runs": len(searched),
        "equivalent_origin_code_evidence_runs": equiv_origin_runs,
        "transit_active_shallow_failures": len(sh_fails),
        "matched_local_clock_answer": len(local_clock),
        "matched_midnight_anchor_answer": len(midnight),
        "matched_midnight_anchor_answer_by_code_category": dict(sorted(midnight_by_code.items())),
        "matched_either_clock_or_midnight": len(either_clock_or_mid),
        "deep_passed_on_same_model_pair_among_matched": deep_pass_among_matched,
        "interpretation_note": (
            "Answer agreement with wrong-method outputs does not uniquely identify the model's code path."
        ),
    }

    return {
        "section_1_task_type_sensitivity": section_1,
        "section_2_p3_author_did_and_same_model": section_2,
        "section_3_bare36_strict_itt": section_3,
        "section_4_main_study_mechanism_bounds": section_4,
        "section_5_v3_depth_paired_failures": section_5,
    }


def build_report(repo_root: Path, out_path: Path | None = None) -> dict[str, Any]:
    inputs = _load_tracked_inputs(repo_root)
    sections = _compute_all_sections(inputs)
    body = {
        "schema_version": SCHEMA_VERSION,
        "source_artifacts_sha256": inputs["_hashes"],
        **sections,
    }
    final = arr.finalize_report(body)
    errs = arr.check_sanitized(final)
    if errs:
        raise AssertionError(f"Sanitization check failed: {errs[:5]}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return final


def verify_existing(repo_root: Path, report_path: Path) -> dict[str, Any]:
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing report: {report_path}")
    existing = json.loads(report_path.read_text(encoding="utf-8"))
    if existing.get("schema_version") != SCHEMA_VERSION:
        raise AssertionError(f"Schema mismatch: {existing.get('schema_version')!r}")
    if not arr.verify_report_sha256(existing):
        raise AssertionError("report_sha256 verification FAILED")
    errs = arr.check_sanitized(existing)
    if errs:
        raise AssertionError(f"Sanitization check FAILED: {errs[:5]}")

    inputs = _load_tracked_inputs(repo_root)
    if existing.get("source_artifacts_sha256") != inputs["_hashes"]:
        raise AssertionError("source_artifacts_sha256 mismatch")

    recomputed = _compute_all_sections(inputs)
    for key, val in recomputed.items():
        if existing.get(key) != val:
            raise AssertionError(f"Recomputation mismatch in section {key!r}")
    return existing


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build or clean-checkout verify round-2 review remediation report (results/review3_remediation_report.json)."
    )
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root directory.")
    ap.add_argument("--out", default=str(DEFAULT_OUT_REL), help="Output JSON path.")
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify committed report strictly from tracked results/ (zero runs/ or GIS dependency).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = repo_root / out_p

    if args.verify_only:
        rep = verify_existing(repo_root, out_p)
        s1 = rep["section_1_task_type_sensitivity"]["stage6_subsets"]
        s2 = rep["section_2_p3_author_did_and_same_model"]["post_hoc_author_did_ref_minus_frontier"]
        s3 = rep["section_3_bare36_strict_itt"]["open_weight_models_on_same_36_cases"]["qwen4"]["a5_passive_ksys"]
        print(
            f"VERIFY OK: {out_p.relative_to(repo_root)} | sha={rep['report_sha256'][:12]} | "
            f"s6_excl={s1['exclude_N_h2_and_S_h3_200']['family_equal_delta_pp']:+.2f}pp "
            f"(both_gmr={s1['full_300']['both_pass_efficiency_check']['completion_token_gmr_6cell_equal']:.4f}) | "
            f"p3_did={s2['theta_pp']:+.2f}pp | bare36_qwen_a5={s3['strict_itt_passed']}/{s3['n']}"
        )
        return 0

    rep = build_report(repo_root, out_p)
    print(f"WROTE {out_p.relative_to(repo_root)} | report_sha256={rep['report_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

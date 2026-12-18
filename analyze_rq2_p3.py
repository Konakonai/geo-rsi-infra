#!/usr/bin/env python3
"""Descriptive Two-Level (`artifact x task`) Statistical Analyzer for P3 (`analyze_rq2_p3.py`).

Implements the descriptive analysis plan in `docs/P3_PLAN_V1.md` (strictly descriptive —
does NOT spend confirmatory alpha from Study 1 or Study 2):
  1. **Nine Key Descriptive Contrasts (`A7`)**:
       - `tool_F_minus_text_F`                    : `tool_F - text_F`
       - `tool_F_minus_a7_H`                      : `tool_F - a7_H`
       - `tool_F_minus_tool_SelfCompile`          : `tool_F - tool_SelfCompile`
       - `text_F_minus_a5_H`                      : `text_F - a5_H`
       - `tool_SelfCompile_minus_a7_H`            : `tool_SelfCompile - a7_H`
       - `tool_SelfCompile_minus_a5_H`            : `tool_SelfCompile - a5_H` (offline compilation vs test-time implementation)
       - `tool_SelfCompile_minus_text_SelfRefine` : `tool_SelfCompile - text_SelfRefine`
       - `text_SelfRefine_minus_a5_H`             : `text_SelfRefine - a5_H`
       - `a7_H_minus_a5_H`                        : `a7_H - a5_H` (human anchor replication)
  2. **Two-Level `artifact x task` Variance Decomposition (`B5`)**:
       Combines within-artifact task variance `var_within = sum_k w_k^2 (s_{w,k}^2 / n_k)` with
       method-of-moments between-artifact variance `tau^2 = max(0, S_between^2 - mean_k(v_k))`
       yielding `var_two_level = var_within + tau^2 * sum_k w_k^2`, plus variance inflation factor
       (`VIF`), pure artifact-cluster `t_{K-1}` interval, and per-artifact (`art_0/1/2`) breakdown.
  3. **ITT Usable-Tool Yield & Conditional Diagnostics (`Q3-9`)**:
       Reports primary ITT pass rates (retaining broken tools), usable-tool yield (`k / 9` per
       model for `tool_SelfCompile`, `k / 9` for `tool_F`), and `pass | gate2_passed` vs
       `pass | gate2_failed`.
  4. **Frontier Order Balance (`Q3-6`), Completion-Token GMRs (`Q3-7`), & Authoring Cost Ledger**.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

P3_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P3_ARMS: tuple[str, ...] = (
    "a5_H",
    "a7_H",
    "tool_SelfCompile",
    "text_SelfRefine",
    "text_F",
    "tool_F",
)
P3_ARTIFACT_IDS: tuple[str, ...] = ("art_0", "art_1", "art_2")

P3_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("tool_F_minus_text_F", "tool_F", "text_F"),
    ("tool_F_minus_a7_H", "tool_F", "a7_H"),
    ("tool_F_minus_tool_SelfCompile", "tool_F", "tool_SelfCompile"),
    ("text_F_minus_a5_H", "text_F", "a5_H"),
    ("tool_SelfCompile_minus_a7_H", "tool_SelfCompile", "a7_H"),
    ("tool_SelfCompile_minus_a5_H", "tool_SelfCompile", "a5_H"),
    ("tool_SelfCompile_minus_text_SelfRefine", "tool_SelfCompile", "text_SelfRefine"),
    ("text_SelfRefine_minus_a5_H", "text_SelfRefine", "a5_H"),
    ("a7_H_minus_a5_H", "a7_H", "a5_H"),
)

Z_975 = 1.959963984540054
# Two-sided 95% Student-t critical values for small artifact degrees of freedom (df = K - 1)
_T_CRIT_95: dict[int, float] = {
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

TRANSPORT_MISSING_TERMINATIONS: frozenset[str] = frozenset({"transport_error", "infra_error"})


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    eps = 3e-13
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) in pure stdlib Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_tail_p(t_val: float, df: float) -> float:
    """Exact two-sided survival probability P(|T_df| >= t_val) = I_{df/(df + t^2)}(df/2, 1/2)."""
    x = df / (df + t_val * t_val)
    return _betainc(0.5 * df, 0.5, x)


def _t_crit_95(df: float) -> float:
    """Deterministic pure-Python exact two-sided 95% Student-t quantile (`A3`, <1e-9 err for all df >= 1).

    Guarantees bit-identical CIs across environments with or without `scipy`!
    """
    if df <= 0.0:
        return Z_975
    nu = float(df)
    if nu > 1e8:
        return Z_975
    lo = Z_975
    hi = 15.0 if nu >= 1.0 else (1.0 / max(nu, 1e-4))
    while _student_t_two_tail_p(hi, nu) > 0.05:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_two_tail_p(mid, nu) > 0.05:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    return 0.5 * (lo + hi)


def _is_transport_missing(rec: dict[str, Any]) -> bool:
    return str(rec.get("termination") or "") in TRANSPORT_MISSING_TERMINATIONS


def _sample_var(xs: list[float]) -> float:
    n = len(xs)
    if n <= 1:
        return 0.0
    m = sum(xs) / n
    return sum((x - m) ** 2 for x in xs) / (n - 1)


# ---------------------------------------------------------------------------
# 1. Two-Level `artifact x task` Variance Math
# ---------------------------------------------------------------------------
def two_level_contrast_from_artifact_blocks(
    blocks: dict[str, list[float]],
) -> dict[str, Any]:
    """Compute descriptive two-level (`artifact x task`) point estimate, SE, and 95% CI.

    Inputs:
      `blocks`: mapping `artifact_slot -> list of paired task differences D_{k,i}`.

    Estimator:
      - Within-artifact mean `d_bar_k` and within-artifact variance of the mean `v_k = s_{w,k}^2 / n_k`.
      - Task-weighted overall estimate: `theta = sum_k w_k * d_bar_k` where `w_k = n_k / N`.
      - Within-artifact (task-only) variance: `var_within = sum_k w_k^2 * v_k`.
      - Method-of-moments between-artifact variance component (K >= 2):
          `S_between^2 = sample_var([d_bar_k])`
          `tau^2 = max(0.0, S_between^2 - mean_k(v_k))`
      - Two-level combined variance:
          `var_two_level = sum_k w_k^2 * (v_k + tau^2) = var_within + tau^2 * sum_k w_k^2`
    """
    non_empty = {aid: list(vals) for aid, vals in sorted(blocks.items()) if vals}
    k_arts = len(non_empty)
    n_total = sum(len(v) for v in non_empty.values())
    if k_arts == 0 or n_total == 0:
        return {
            "n_tasks": 0,
            "n_artifacts": 0,
            "theta": 0.0,
            "se_within": 0.0,
            "se_two_level": 0.0,
            "var_within": 0.0,
            "var_two_level": 0.0,
            "tau_between": 0.0,
            "tau2_between": 0.0,
            "s_between_sq": 0.0,
            "vif": 1.0,
            "primary_ci95_method": "cluster_t",
            "primary_ci95": [0.0, 0.0],
            "ci95_cluster_t": [0.0, 0.0],
            "ci95_two_level": [0.0, 0.0],
            "diagnostic_ci95_z_two_level": [0.0, 0.0],
            "ci95_within": [0.0, 0.0],
            "per_artifact": {},
            "artifact_range": None,
        }

    per_art: dict[str, dict[str, Any]] = {}
    d_bars: list[float] = []
    v_ks: list[float] = []
    w_ks: list[float] = []

    for aid, vals in non_empty.items():
        nk = len(vals)
        mk = sum(vals) / nk
        sw2 = _sample_var(vals)
        vk = sw2 / nk
        wk = nk / n_total
        d_bars.append(mk)
        v_ks.append(vk)
        w_ks.append(wk)
        per_art[aid] = {
            "n": nk,
            "mean": round(mk, 4),
            "sd_within": round(math.sqrt(sw2), 4),
            "se_within": round(math.sqrt(vk), 4),
        }

    theta = sum(w * m for w, m in zip(w_ks, d_bars))
    var_within = sum((w * w) * v for w, v in zip(w_ks, v_ks))
    se_within = math.sqrt(max(0.0, var_within))

    if k_arts >= 2:
        s_between_sq = _sample_var(d_bars)
        mean_v_w = sum(v_ks) / k_arts
        tau2 = max(0.0, s_between_sq - mean_v_w)
        sum_w2 = sum(w * w for w in w_ks)
        var_two_level = var_within + tau2 * sum_w2
        se_cluster = math.sqrt(max(0.0, s_between_sq / k_arts))
        t_crit = _t_crit_95(k_arts - 1)
        mean_equal = sum(d_bars) / k_arts
        ci_cluster_t = [
            round(mean_equal - t_crit * se_cluster, 4),
            round(mean_equal + t_crit * se_cluster, 4),
        ]
    else:
        s_between_sq = 0.0
        tau2 = 0.0
        var_two_level = var_within
        se_cluster = se_within
        ci_cluster_t = [round(theta - Z_975 * se_within, 4), round(theta + Z_975 * se_within, 4)]

    se_two_level = math.sqrt(max(0.0, var_two_level))
    if var_within > 1e-15:
        vif: float | None = round(var_two_level / var_within, 4)
    elif var_two_level <= 1e-15:
        vif = 1.0
    else:
        vif = None

    ci95_z_two_level = [
        round(theta - Z_975 * se_two_level, 4),
        round(theta + Z_975 * se_two_level, 4),
    ]
    return {
        "n_tasks": n_total,
        "n_artifacts": k_arts,
        "theta": round(theta, 4),
        "se_within": round(se_within, 4),
        "se_two_level": round(se_two_level, 4),
        "var_within": var_within,
        "var_two_level": var_two_level,
        "tau_between": round(math.sqrt(tau2), 4),
        "tau2_between": round(tau2, 6),
        "s_between_sq": round(s_between_sq, 6),
        "vif": vif,
        "primary_ci95_method": f"cluster_t_df{max(1, k_arts - 1)}",
        "primary_ci95": ci_cluster_t,
        "ci95_cluster_t": ci_cluster_t,
        "diagnostic_ci95_z_two_level": ci95_z_two_level,
        "ci95_two_level": ci95_z_two_level,
        "ci95_within": [
            round(theta - Z_975 * se_within, 4),
            round(theta + Z_975 * se_within, 4),
        ],
        "per_artifact": per_art,
        "artifact_min": round(min(d_bars), 4),
        "artifact_max": round(max(d_bars), 4),
        "artifact_range": round(max(d_bars) - min(d_bars), 4),
    }


def _extract_cell_artifact_diffs(
    arm_map: dict[str, dict[str, dict[str, Any]]],
    arm_a: str,
    arm_b: str,
    *,
    drop_transport_missing: bool = True,
) -> tuple[dict[str, dict[str, float]], int]:
    """Return `{artifact_slot: {cid: pass_a - pass_b}}` and dropped transport count."""
    ra = arm_map[arm_a]
    rb = arm_map[arm_b]
    common = sorted(set(ra.keys()) & set(rb.keys()))
    by_slot: dict[str, dict[str, float]] = {}
    dropped = 0
    for cid in common:
        a_rec, b_rec = ra[cid], rb[cid]
        if drop_transport_missing and (_is_transport_missing(a_rec) or _is_transport_missing(b_rec)):
            dropped += 1
            continue
        pa = 0.0 if _is_transport_missing(a_rec) else (1.0 if a_rec.get("pass") else 0.0)
        pb = 0.0 if _is_transport_missing(b_rec) else (1.0 if b_rec.get("pass") else 0.0)
        slot = str(a_rec.get("artifact_slot") or b_rec.get("artifact_slot") or "art_0")
        by_slot.setdefault(slot, {})[cid] = pa - pb
    return by_slot, dropped


def pooled_two_level_contrast(
    cells_by_family_model: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    arm_a: str,
    arm_b: str,
    *,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Equal-weight multi-family two-level (`artifact x task`) contrast across `(family, model)` cells.

    Within each family `f`, averages paired differences across models on every shared instance `i`
    inside its artifact slot `k` (absorbing shared-instance and shared-frontier-artifact correlation),
    computes two-level variance within family `f`, and pools equally across the `F` independent families.
    """
    per_family: dict[str, Any] = {}
    per_cell: dict[str, Any] = {}
    dropped_by_cell: dict[str, int] = {}

    fam_thetas: list[float] = []
    fam_vars_2l: list[float] = []
    fam_vars_w: list[float] = []

    for fam in sorted(cells_by_family_model):
        model_map = cells_by_family_model[fam]
        # Per-cell two-level breakdown
        slot_case_vals: dict[str, dict[str, list[float]]] = {}
        for model in sorted(model_map):
            arm_map = model_map[model]
            if arm_a not in arm_map or arm_b not in arm_map:
                raise KeyError(f"Cell ({fam}, {model}) missing {arm_a!r} or {arm_b!r}")
            by_slot, dropped = _extract_cell_artifact_diffs(
                arm_map, arm_a, arm_b, drop_transport_missing=drop_transport_missing
            )
            dropped_by_cell[f"{fam}:{model}"] = dropped
            cell_blocks = {s: [cmap[c] for c in sorted(cmap)] for s, cmap in by_slot.items()}
            per_cell[f"{fam}:{model}"] = two_level_contrast_from_artifact_blocks(cell_blocks)
            for s, cmap in by_slot.items():
                for cid, val in cmap.items():
                    slot_case_vals.setdefault(s, {}).setdefault(cid, []).append(val)

        # Average across models on each shared instance within (family, artifact_slot)
        fam_blocks: dict[str, list[float]] = {}
        for s in sorted(slot_case_vals):
            fam_blocks[s] = [
                sum(vals) / len(vals) for cid, vals in sorted(slot_case_vals[s].items())
            ]
        fam_res = two_level_contrast_from_artifact_blocks(fam_blocks)
        per_family[fam] = fam_res
        fam_thetas.append(fam_res["theta"])
        fam_vars_2l.append(fam_res["var_two_level"])
        fam_vars_w.append(fam_res["var_within"])

    n_fam = len(fam_thetas)
    if n_fam == 0:
        return {"n_families": 0, "theta": 0.0, "se_two_level": 0.0, "ci95_two_level": [0.0, 0.0]}

    theta_pool = sum(fam_thetas) / n_fam
    var_2l_pool = sum(fam_vars_2l) / (n_fam * n_fam)
    var_w_pool = sum(fam_vars_w) / (n_fam * n_fam)
    se_2l_pool = math.sqrt(max(0.0, var_2l_pool))
    se_w_pool = math.sqrt(max(0.0, var_w_pool))
    vif_pool = round(var_2l_pool / var_w_pool, 4) if var_w_pool > 1e-15 else (1.0 if var_2l_pool <= 1e-15 else None)

    # Small-K pooled PRIMARY t-intervals (`A3`):
    #   1. Fixed pooled artifact df = sum_f (K_f - 1) (e.g. 2 + 2 + 2 = 6 -> t_6 = 2.4469).
    #   2. Welch-Satterthwaite effective df across per-family two-level variance components,
    #      ALWAYS using conservative df_f = max(1, K_f - 1) (NEVER jumping to n_f - 1 when tau^2 == 0!).
    df_pooled_artifacts = sum(max(0, int(fr.get("n_artifacts") or 0) - 1) for fr in per_family.values())
    t_pool = _t_crit_95(float(df_pooled_artifacts)) if df_pooled_artifacts > 0 else Z_975
    ci95_pooled_t = [
        round(theta_pool - t_pool * se_2l_pool, 4),
        round(theta_pool + t_pool * se_2l_pool, 4),
    ]

    satt_num = sum(fam_vars_2l) ** 2
    satt_den = 0.0
    for fam, vf in zip(sorted(per_family), fam_vars_2l):
        if vf <= 1e-18:
            continue
        fr = per_family[fam]
        df_f = max(1, int(fr.get("n_artifacts") or 1) - 1)
        satt_den += (vf * vf) / df_f
    df_satt = (satt_num / satt_den) if satt_den > 1e-30 else float(max(1, df_pooled_artifacts))
    t_satt = _t_crit_95(df_satt)
    ci95_satt_t = [
        round(theta_pool - t_satt * se_2l_pool, 4),
        round(theta_pool + t_satt * se_2l_pool, 4),
    ]
    ci95_z_two_level = [
        round(theta_pool - Z_975 * se_2l_pool, 4),
        round(theta_pool + Z_975 * se_2l_pool, 4),
    ]

    return {
        "contrast": f"{arm_a} - {arm_b}",
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_families": n_fam,
        "theta": round(theta_pool, 4),
        "se_within": round(se_w_pool, 4),
        "se_two_level": round(se_2l_pool, 4),
        "vif": vif_pool,
        "primary_ci95_method": "satterthwaite_t",
        "primary_ci95": ci95_satt_t,
        "df_satterthwaite": round(df_satt, 2),
        "ci95_satterthwaite_t": ci95_satt_t,
        "df_pooled_artifacts": df_pooled_artifacts,
        "ci95_pooled_t": ci95_pooled_t,
        "diagnostic_ci95_z_two_level": ci95_z_two_level,
        "ci95_two_level": ci95_z_two_level,
        "ci95_within": [
            round(theta_pool - Z_975 * se_w_pool, 4),
            round(theta_pool + Z_975 * se_w_pool, 4),
        ],
        "dropped_pairs_by_cell": dropped_by_cell,
        "per_family": per_family,
        "per_cell": per_cell,
    }


# ---------------------------------------------------------------------------
# 2. Completion-Token GMRs (`Q3-7` Discussion Support)
# ---------------------------------------------------------------------------
def compute_p3_token_gmr(
    cells_by_family_model: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    arm_a: str,
    arm_b: str,
) -> dict[str, Any]:
    """Compute descriptive completion-token GMR (`exp(mean(log(tok_a) - log(tok_b)))`) with two-level SE."""
    fam_thetas: list[float] = []
    fam_vars: list[float] = []
    per_family: dict[str, Any] = {}

    for fam in sorted(cells_by_family_model):
        model_map = cells_by_family_model[fam]
        slot_case_vals: dict[str, dict[str, list[float]]] = {}
        for model in sorted(model_map):
            arm_map = model_map[model]
            ra, rb = arm_map[arm_a], arm_map[arm_b]
            for cid in sorted(set(ra.keys()) & set(rb.keys())):
                a_rec, b_rec = ra[cid], rb[cid]
                if _is_transport_missing(a_rec) or _is_transport_missing(b_rec):
                    continue
                ta = int(a_rec.get("completion_tokens") or 0)
                tb = int(b_rec.get("completion_tokens") or 0)
                if ta <= 0 or tb <= 0:
                    continue
                slot = str(a_rec.get("artifact_slot") or b_rec.get("artifact_slot") or "art_0")
                slot_case_vals.setdefault(slot, {}).setdefault(cid, []).append(math.log(ta) - math.log(tb))

        fam_blocks = {
            s: [sum(v) / len(v) for _, v in sorted(cmap.items())]
            for s, cmap in sorted(slot_case_vals.items())
        }
        fres = two_level_contrast_from_artifact_blocks(fam_blocks)
        per_family[fam] = {
            "gmr": round(math.exp(fres["theta"]), 4),
            "pct_change": round((math.exp(fres["theta"]) - 1.0) * 100.0, 2),
            "gmr_primary_ci95_t": [
                round(math.exp(fres["primary_ci95"][0]), 4),
                round(math.exp(fres["primary_ci95"][1]), 4),
            ],
            "gmr_ci95_two_level": [
                round(math.exp(fres["ci95_two_level"][0]), 4),
                round(math.exp(fres["ci95_two_level"][1]), 4),
            ],
            "n_tasks": fres["n_tasks"],
            "n_artifacts": fres["n_artifacts"],
        }
        if fres["n_tasks"] > 0:
            fam_thetas.append(fres["theta"])
            fam_vars.append(fres["var_two_level"])

    if not fam_thetas:
        return {
            "gmr": None,
            "pct_change": None,
            "gmr_primary_ci95_t": None,
            "gmr_ci95_two_level": None,
            "per_family": per_family,
        }
    nf = len(fam_thetas)
    th = sum(fam_thetas) / nf
    se = math.sqrt(max(0.0, sum(fam_vars) / (nf * nf)))
    active_fams = [f for f in sorted(per_family) if per_family[f]["n_tasks"] > 0]
    satt_num = sum(fam_vars) ** 2
    satt_den = sum(
        (vf * vf) / max(1, int(per_family[f].get("n_artifacts") or 1) - 1)
        for f, vf in zip(active_fams, fam_vars)
        if vf > 1e-18
    )
    df_pool_art = sum(max(0, int(per_family[f].get("n_artifacts") or 0) - 1) for f in active_fams)
    df_satt = (satt_num / satt_den) if satt_den > 1e-30 else float(max(1, df_pool_art))
    t_satt = _t_crit_95(df_satt)
    return {
        "ratio": f"{arm_a} / {arm_b}",
        "gmr": round(math.exp(th), 4),
        "pct_change": round((math.exp(th) - 1.0) * 100.0, 2),
        "df_satterthwaite": round(df_satt, 2),
        "gmr_primary_ci95_t": [
            round(math.exp(th - t_satt * se), 4),
            round(math.exp(th + t_satt * se), 4),
        ],
        "gmr_ci95_two_level": [
            round(math.exp(th - Z_975 * se), 4),
            round(math.exp(th + Z_975 * se), 4),
        ],
        "per_family": per_family,
    }


# ---------------------------------------------------------------------------
# 3. Usable-Tool Yield Rate (`k / 9`), ITT vs Conditional, & Order Balance (`Q3-6`, `Q3-9`)
# ---------------------------------------------------------------------------
def _is_usable_tool_entry(entry: dict[str, Any]) -> bool:
    """`A5` usable-tool definition: `gate2_passed AND (examples_passed is None or examples_passed >= 1)`."""
    if "usable_tool" in entry and entry["usable_tool"] is not None:
        return bool(entry["usable_tool"])
    g2 = bool(entry.get("gate2_passed"))
    ex_p = entry.get("examples_passed")
    return g2 and (ex_p is None or int(ex_p) >= 1)


def summarize_usable_tool_yield(
    artifacts_manifest: dict[str, Any] | None,
    cells_by_family_model: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
) -> dict[str, Any]:
    """Summarize Gate-2 help yield AND `usable_tool` yield (`k / 9` per model) + ITT vs conditional pass rates (`A5`)."""
    yield_summary: dict[str, Any] = {
        "usable_tool_definition": "gate2_passed AND (examples_passed is None or examples_passed >= 1)",
        "usable_tool_comparability_note": (
            "Apples-to-apples yield across tool_F and tool_SelfCompile uses `gate2_help_yield_rate` "
            "(CLI --help + py_compile + sandbox probe). `usable_tool` additionally requires "
            "`examples_passed >= 1` on `tool_SelfCompile` (which runs 3-round 6-example 30B rollouts), "
            "whereas CLI `tool_F` uses 1-round bare trajectories + O2/Gate-2 smoke validation (`examples_passed=None`)."
        ),
        "tool_F": {},
        "tool_SelfCompile": {},
        "itt_vs_conditional": {},
    }

    if artifacts_manifest:
        # Frontier tool_F yield across 3 families x 3 artifacts = 9
        f_tot = 0
        f_help_ok = 0
        f_usable_ok = 0
        f_by_fam: dict[str, Any] = {}
        for fam, art_map in sorted((artifacts_manifest.get("frontier") or {}).items()):
            entries = [(m.get("tool_F") or {}) for m in art_map.values()]
            fam_help = sum(1 for e in entries if bool(e.get("gate2_help_passed", e.get("gate2_passed"))))
            fam_ok = sum(1 for e in entries if _is_usable_tool_entry(e))
            fam_n = len(entries)
            f_tot += fam_n
            f_help_ok += fam_help
            f_usable_ok += fam_ok
            f_by_fam[fam] = {
                "usable": fam_ok,
                "gate2_help_passed": fam_help,
                "total": fam_n,
                "rate": round(fam_ok / max(fam_n, 1), 4),
            }
        yield_summary["tool_F"] = {
            "usable": f_usable_ok,
            "gate2_help_passed": f_help_ok,
            "total": f_tot,
            "yield_rate": round(f_usable_ok / max(f_tot, 1), 4) if f_tot else None,
            "gate2_help_yield_rate": round(f_help_ok / max(f_tot, 1), 4) if f_tot else None,
            "by_family": f_by_fam,
        }

        # Self-compile yield per model across 3 families x 3 artifacts = 9
        for prof, fam_map in sorted((artifacts_manifest.get("tool_SelfCompile") or {}).items()):
            p_tot = 0
            p_help_ok = 0
            p_usable_ok = 0
            p_by_fam: dict[str, Any] = {}
            for fam, art_map in sorted(fam_map.items()):
                entries = list(art_map.values())
                fam_help = sum(1 for e in entries if bool(e.get("gate2_help_passed", e.get("gate2_passed"))))
                fam_ok = sum(1 for e in entries if _is_usable_tool_entry(e))
                fam_n = len(entries)
                p_tot += fam_n
                p_help_ok += fam_help
                p_usable_ok += fam_ok
                p_by_fam[fam] = {
                    "usable": fam_ok,
                    "gate2_help_passed": fam_help,
                    "total": fam_n,
                    "rate": round(fam_ok / max(fam_n, 1), 4),
                }
            yield_summary["tool_SelfCompile"][prof] = {
                "usable": p_usable_ok,
                "gate2_help_passed": p_help_ok,
                "total": p_tot,
                "yield_rate": round(p_usable_ok / max(p_tot, 1), 4) if p_tot else None,
                "gate2_help_yield_rate": round(p_help_ok / max(p_tot, 1), 4) if p_tot else None,
                "by_family": p_by_fam,
            }

    # ITT vs conditional pass rates directly from evaluation records
    for arm in ("tool_SelfCompile", "tool_F"):
        all_rows: list[dict[str, Any]] = []
        for fam in sorted(cells_by_family_model):
            for model in sorted(cells_by_family_model[fam]):
                arm_rows = list((cells_by_family_model[fam][model].get(arm) or {}).values())
                all_rows.extend(arm_rows)
        g2_ok_rows = [r for r in all_rows if r.get("gate2_passed") is True]
        g2_fail_rows = [r for r in all_rows if r.get("gate2_passed") is False]
        usable_ok_rows = [
            r for r in all_rows
            if (r.get("usable_tool") if r.get("usable_tool") is not None else r.get("gate2_passed")) is True
        ]
        usable_fail_rows = [
            r for r in all_rows
            if (r.get("usable_tool") if r.get("usable_tool") is not None else r.get("gate2_passed")) is False
        ]

        def _rate(rs: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(rs)
            p = sum(1 for r in rs if r.get("pass"))
            return {"passed": p, "n": n, "pass_rate": round(p / n, 4) if n else None}

        yield_summary["itt_vs_conditional"][arm] = {
            "itt_all": _rate(all_rows),
            "conditional_gate2_passed": _rate(g2_ok_rows),
            "conditional_gate2_failed": _rate(g2_fail_rows),
            "conditional_usable_tool_passed": _rate(usable_ok_rows),
            "conditional_usable_tool_failed": _rate(usable_fail_rows),
        }
    return yield_summary


def summarize_frontier_order_sensitivity(
    cells_by_family_model: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
) -> dict[str, Any]:
    """Stratify `tool_F - text_F` by counterbalanced `generation_order` (`text_first` vs `tool_first`, `Q3-6`)."""
    by_order: dict[str, list[float]] = {"text_first": [], "tool_first": []}
    for fam in sorted(cells_by_family_model):
        for model in sorted(cells_by_family_model[fam]):
            arm_map = cells_by_family_model[fam][model]
            if "tool_F" not in arm_map or "text_F" not in arm_map:
                continue
            rt, rx = arm_map["tool_F"], arm_map["text_F"]
            for cid in sorted(set(rt.keys()) & set(rx.keys())):
                a, b = rt[cid], rx[cid]
                if _is_transport_missing(a) or _is_transport_missing(b):
                    continue
                order = str(a.get("generation_order") or b.get("generation_order") or "unknown")
                if order in by_order:
                    by_order[order].append((1.0 if a.get("pass") else 0.0) - (1.0 if b.get("pass") else 0.0))

    out: dict[str, Any] = {}
    for order, diffs in by_order.items():
        n = len(diffs)
        m = sum(diffs) / n if n else None
        se = math.sqrt(_sample_var(diffs) / n) if n > 1 else None
        out[order] = {
            "n_model_task_pairs": n,
            "mean_diff": round(m, 4) if m is not None else None,
            "se_naive": round(se, 4) if se is not None else None,
        }
    return out


# ---------------------------------------------------------------------------
# 4. Authoring Cost & Budget Reporter
# ---------------------------------------------------------------------------
def summarize_authoring_budget(artifacts_manifest: dict[str, Any] | None) -> dict[str, Any]:
    """Aggregate authoring tokens, Flex USD cost, wall time, repair rounds, and word-cap compliance."""
    if not artifacts_manifest:
        return {"available": False}

    def _agg_sessions(metas: list[dict[str, Any]], *, is_frontier: bool = False) -> dict[str, Any]:
        if not metas:
            return {"n_sessions": 0}
        p_tok = sum(int((m.get("authoring_tokens") or {}).get("prompt_tokens") or 0) for m in metas)
        c_tok = sum(int((m.get("authoring_tokens") or {}).get("completion_tokens") or 0) for m in metas)
        r_tok = sum(int((m.get("authoring_tokens") or {}).get("reasoning_tokens") or 0) for m in metas)
        v_p = sum(int((m.get("verification_eval_tokens") or {}).get("prompt_tokens") or 0) for m in metas)
        v_c = sum(int((m.get("verification_eval_tokens") or {}).get("completion_tokens") or 0) for m in metas)
        usd = sum(float(m.get("est_cost_usd") or 0.0) for m in metas)
        wall = sum(float(m.get("wall_seconds") or 0.0) for m in metas)
        rnds = [int(m.get("rounds_used") or 0) for m in metas]
        if is_frontier:
            wcs = [int((m.get("text_F") or {}).get("word_count") or 0) for m in metas]
            over_cap = sum(1 for m in metas if bool((m.get("text_F") or {}).get("exceeds_soft_word_cap")))
        else:
            wcs = [int(m["word_count"]) for m in metas if m.get("word_count") is not None]
            over_cap = sum(1 for m in metas if bool(m.get("exceeds_soft_word_cap")))
        return {
            "n_sessions": len(metas),
            "authoring_prompt_tokens": p_tok,
            "authoring_completion_tokens": c_tok,
            "authoring_reasoning_tokens": r_tok,
            "verification_prompt_tokens": v_p,
            "verification_completion_tokens": v_c,
            "total_est_cost_usd": round(usd, 6),
            "total_wall_seconds": round(wall, 2),
            "avg_rounds_used": round(sum(rnds) / len(rnds), 2),
            "avg_word_count": round(sum(wcs) / len(wcs), 1) if wcs else None,
            "soft_word_cap_exceeded": over_cap,
        }

    f_metas = [
        m
        for fam_map in (artifacts_manifest.get("frontier") or {}).values()
        for m in fam_map.values()
    ]
    sc_by_prof = {
        prof: _agg_sessions(
            [m for fam_map in fams.values() for m in fam_map.values()], is_frontier=False
        )
        for prof, fams in sorted((artifacts_manifest.get("tool_SelfCompile") or {}).items())
    }
    sr_by_prof = {
        prof: _agg_sessions(
            [m for fam_map in fams.values() for m in fam_map.values()], is_frontier=False
        )
        for prof, fams in sorted((artifacts_manifest.get("text_SelfRefine") or {}).items())
    }
    return {
        "available": True,
        "frontier": _agg_sessions(f_metas, is_frontier=True),
        "tool_SelfCompile": sc_by_prof,
        "text_SelfRefine": sr_by_prof,
    }


def _summarize_arm_pass(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    passed = sum(1 for r in rows if r.get("pass"))
    inv = sum(1 for r in rows if r.get("invoked_active_tool"))
    inv_frozen = sum(1 for r in rows if r.get("invoked_active_tool_frozen"))
    inv_agnostic = sum(1 for r in rows if r.get("invoked_active_tool_agnostic"))
    rc0 = sum(1 for r in rows if r.get("active_tool_rc0"))
    strict = sum(1 for r in rows if r.get("used_tool_output_strict"))
    terms = Counter(str(r.get("termination") or "unknown") for r in rows)
    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "invoked_active_tool_rate": round(inv / n, 4),
        "invoked_active_tool_frozen_rate": round(inv_frozen / n, 4),
        "invoked_active_tool_agnostic_rate": round(inv_agnostic / n, 4),
        "active_tool_rc0_rate": round(rc0 / n, 4),
        "used_tool_output_strict_rate": round(strict / n, 4),
        "avg_turns": round(sum(int(r.get("llm_turns") or 0) for r in rows) / n, 2),
        "avg_completion_tokens": round(sum(int(r.get("completion_tokens") or 0) for r in rows) / n, 1),
        "terminations": dict(terms),
    }


def analyze_p3_ladder(
    cells_by_family_model: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    *,
    artifacts_manifest: dict[str, Any] | None = None,
    arms: tuple[str, ...] = P3_ARMS,
) -> dict[str, Any]:
    """Run full P3 descriptive two-level (`artifact x task`) analysis + ITT yield + budget ledger."""
    if not cells_by_family_model:
        raise ValueError("cells_by_family_model must be non-empty")

    contrasts: dict[str, Any] = {}
    for cname, arm_a, arm_b in P3_CONTRASTS:
        # Only compute contrasts whose arms exist across all loaded cells
        if all(
            arm_a in model_map and arm_b in model_map
            for fam_map in cells_by_family_model.values()
            for model_map in fam_map.values()
        ):
            contrasts[cname] = pooled_two_level_contrast(
                cells_by_family_model, arm_a, arm_b, drop_transport_missing=True
            )

    # Per-arm summary (pooled & per cell)
    pooled_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    per_cell_arms: dict[str, dict[str, Any]] = {}
    for fam in sorted(cells_by_family_model):
        for model in sorted(cells_by_family_model[fam]):
            ckey = f"{fam}:{model}"
            per_cell_arms[ckey] = {}
            for arm in arms:
                rows = list((cells_by_family_model[fam][model].get(arm) or {}).values())
                per_cell_arms[ckey][arm] = _summarize_arm_pass(rows)
                pooled_arm_rows[arm].extend(rows)

    token_gmrs: dict[str, Any] = {}
    for rname, arm_a, arm_b in (
        ("tool_SelfCompile_over_a5_H", "tool_SelfCompile", "a5_H"),
        ("tool_SelfCompile_over_text_SelfRefine", "tool_SelfCompile", "text_SelfRefine"),
        ("tool_F_over_text_F", "tool_F", "text_F"),
        ("a7_H_over_a5_H", "a7_H", "a5_H"),
    ):
        if all(
            arm_a in model_map and arm_b in model_map
            for fam_map in cells_by_family_model.values()
            for model_map in fam_map.values()
        ):
            token_gmrs[rname] = compute_p3_token_gmr(cells_by_family_model, arm_a, arm_b)

    return {
        "analysis_scope": "p3_descriptive_two_level_no_confirmatory_alpha",
        "confirmatory_alpha_spent": 0.0,
        "missingness_policy": {
            "pooled_per_arm_and_per_cell_arms": "strict_itt_all (retains transport_error/infra_error rows as fail)",
            "contrasts_two_level": "drops paired transport_error/infra_error rows (exact counts reported in dropped_pairs_by_cell)",
        },
        "framing_note": (
            "Primary main-text framing for tool_SelfCompile - a5_H: offline compilation vs "
            "test-time implementation (Q3-7). Cognitive-load discussion conditioned strictly on token_gmrs & avg_turns."
        ),
        "families": sorted(cells_by_family_model.keys()),
        "models": sorted({m for fam_map in cells_by_family_model.values() for m in fam_map.keys()}),
        "arms": list(arms),
        "pooled_per_arm": {arm: _summarize_arm_pass(pooled_arm_rows[arm]) for arm in arms},
        "per_cell_arms": per_cell_arms,
        "contrasts_two_level": contrasts,
        "token_gmrs": token_gmrs,
        "usable_tool_yield": summarize_usable_tool_yield(artifacts_manifest, cells_by_family_model),
        "frontier_order_sensitivity": summarize_frontier_order_sensitivity(cells_by_family_model),
        "authoring_budget": summarize_authoring_budget(artifacts_manifest),
    }


def load_p3_cells_from_dir(
    out_root: Path,
    *,
    profiles: list[str] = ["qwen4", "gemma4"],
    families: list[str] = ["R", "N", "S"],
) -> dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]]:
    cells: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    for fam in families:
        for prof in profiles:
            rp = out_root / prof / fam / "rq2_records.json"
            if not rp.is_file():
                raise FileNotFoundError(f"Missing P3 records: {rp}")
            cells.setdefault(fam, {})[prof] = json.loads(rp.read_text(encoding="utf-8"))
    return cells


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P3 Descriptive Two-Level (artifact x task) Analyzer")
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs/rq2_p3_eval")
    ap.add_argument(
        "--artifacts-manifest",
        type=Path,
        default=REPO_ROOT / "runs/rq2_p3_artifacts/artifacts_manifest.json",
    )
    ap.add_argument("--profiles", default="qwen4,gemma4")
    ap.add_argument("--families", default="R,N,S")
    args = ap.parse_args(argv)

    profs = [p.strip() for p in args.profiles.split(",") if p.strip()]
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    cells = load_p3_cells_from_dir(args.out_root, profiles=profs, families=fams)
    art_man = (
        json.loads(args.artifacts_manifest.read_text(encoding="utf-8"))
        if args.artifacts_manifest.is_file()
        else None
    )
    rep = analyze_p3_ladder(cells, artifacts_manifest=art_man)
    out_file = args.out_root / "p3_descriptive_report.json"
    out_file.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

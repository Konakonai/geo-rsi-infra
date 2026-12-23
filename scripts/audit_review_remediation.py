#!/usr/bin/env python3
"""Zero-Compute Review Remediation Analysis & Clean-Checkout Verifier (Workstream A).

Produces and deterministically verifies `results/review_remediation_report.json` covering:
  - Section 1 (M1): P3 `N-h2` prompt-convention defect & 96-task sensitivity (all 6 P3 arms,
    `a7_H` per-model, Stage 6 `N-h1`/`N-h2`, exact two-level Satterthwaite-`t` contrasts on
    all 120 vs 96 non-`N-h2` tasks under BOTH family-equal-weight & task-equal-weight and BOTH
    `archived_answer_only` & `strict_itt_in_budget`, plus completion-token GMRs and `S`-family
    `text_F - a5_H`).
  - Section 2 (M2): `tool_SelfCompile` exhaustive `N = 240` 5-bucket trajectory partition
    (`not_invoked`, `empty_0byte`, `invoked_ok_not_consumed`, `invoked_crashed`,
    `invoked_ok_consumed`) paired against same-task `a5_H` (both all 240 & non-`N-h2` 192,
    archived & strict-ITT), plus orthogonal authoring CLI-probe strata paired against `a5_H`,
    and a sanitized 240-row per-case bucket table enabling zero-`runs/` verification.
  - Section 3 (M5): 6-family (`R, N, S, P, F, H`) random-effects summary (`t_{0.975, df=5}`
    95% CI & 95% prediction interval + DerSimonian-Laird `tau^2` / `I^2`) for `a7_active - a5_passive_ksys`
    accuracy (`strict_itt_in_budget` primary & `archived_answer_only`), completion-token GMR, and
    prompt-token GMR, plus exact Stage 6 `N-h1` (`80`/arm) vs `N-h2` (`120`/arm) breakdown.
  - Section 4 (Minor-3): Deterministic paired-instance bootstrap (`B = 10000`, `seed = 20261223`,
    stratified by `(family, artifact_slot)`) for `tool_F vs text_F` accuracy gate probabilities
    (`P(delta >= 0)` parity, `P(delta >= -7.5 pp)` NI) and cost-only completion-token / wall-second
    break-even `k` point estimates + 95% percentile CIs on all 120 & 96 non-`N-h2` tasks.
  - Section 5 (Minor-2): `P2a` perturbation replay clarification (`22/214` replayable
    `raw_input_only` by model, and `a7_tf h3` `6/57` perturbation-verified vs `10/57` `v1`
    heuristic = `6 raw_input_only + 3 tool_output_only benign FPs + 1 unreplayable`, plus `/58`).

Invariants:
  - Pure Python stdlib ONLY at top level (zero scipy/numpy/third-party deps).
  - `--verify-only` requires ZERO `runs/` access and runs cleanly against a directory containing
    ONLY tracked `results/` JSONs.
  - Zero host paths (`/home/`, `/tmp/`, `/Users/`, `/nix/store/`) or truth answers in output JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMA_VERSION = "review-remediation-report-v1"
DEFAULT_OUT_REL = Path("results/review_remediation_report.json")

P3_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P3_PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
P3_ARMS: tuple[str, ...] = (
    "a5_H",
    "a7_H",
    "tool_SelfCompile",
    "text_SelfRefine",
    "text_F",
    "tool_F",
)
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

SIX_FAMILIES_ORDER: tuple[str, ...] = ("R", "N", "S", "P", "F", "H")
STAGE6_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P2B_FAMILIES: tuple[str, ...] = ("P", "F", "H")

SC_BUCKET_ORDER: tuple[str, ...] = (
    "not_invoked",
    "empty_0byte",
    "invoked_ok_not_consumed",
    "invoked_crashed",
    "invoked_ok_consumed",
)

EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

ITT_FAIL_TERMINATIONS: frozenset[str] = frozenset(
    {"context_overflow", "max_steps", "wall_timeout", "no_answer", "api_error"}
)
TRANSPORT_MISSING_TERMINATIONS: frozenset[str] = frozenset({"transport_error", "infra_error"})

Z_975 = 1.959963984540054
T_CRIT_95_DF4 = 2.7764451051977987
T_CRIT_95_DF5 = 2.5705818366147395

BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20261223

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "/home/",
    "/Users/",
    "/tmp/",
    "/nix/store/",
    "api_key",
    "secret",
)
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\")


# ---------------------------------------------------------------------------
# Pure-Stdlib Math, Hashing & Sanitization Helpers
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `report_sha256` compatible with repo report verifiers."""
    clean = {k: v for k, v in body.items() if k != "report_sha256"}
    canon = json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**clean, "report_sha256": _sha256_bytes(canon)}


def verify_report_sha256(report: dict[str, Any]) -> bool:
    expected = report.get("report_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    clean = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(clean, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon) == expected


def check_sanitized(obj: Any, path: str = "") -> list[str]:
    """Verify no host paths or secret strings leak into committed JSON."""
    errs: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            errs.extend(check_sanitized(v, cur))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(check_sanitized(v, f"{path}[{i}]"))
    elif isinstance(obj, str):
        low = obj.lower()
        for pat in _FORBIDDEN_SUBSTRINGS:
            if pat.lower() in low:
                errs.append(f"Forbidden substring {pat!r} at {path}: {obj[:120]!r}")
        if _WINDOWS_PATH_RE.search(obj):
            errs.append(f"Windows path pattern at {path}: {obj[:120]!r}")
    return errs


def _betacf(a: float, b: float, x: float) -> float:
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
    x = df / (df + t_val * t_val)
    return _betainc(0.5 * df, 0.5, x)


def _t_crit_95(df: float) -> float:
    """Exact two-sided 95% Student-t quantile matching `analyze_rq2_p3._t_crit_95`."""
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


def _sample_var(xs: list[float]) -> float:
    n = len(xs)
    if n <= 1:
        return 0.0
    m = sum(xs) / n
    return sum((x - m) ** 2 for x in xs) / (n - 1)


def _is_transport_missing(rec: dict[str, Any]) -> bool:
    return str(rec.get("termination") or "") in TRANSPORT_MISSING_TERMINATIONS


def _pass_under_convention(rec: dict[str, Any], *, strict_itt: bool) -> bool:
    ans_ok = bool(rec.get("pass"))
    if not strict_itt:
        return ans_ok
    term = str(rec.get("termination") or "")
    return bool(
        ans_ok
        and (term not in ITT_FAIL_TERMINATIONS)
        and (term not in TRANSPORT_MISSING_TERMINATIONS)
    )


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy default on sorted list."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Empty list for percentile")
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    val_lo = sorted_vals[lo]
    val_hi = sorted_vals[hi]
    if math.isinf(val_lo) or math.isinf(val_hi):
        return val_hi if pos > lo else val_lo
    return val_lo + (pos - lo) * (val_hi - val_lo)


# ---------------------------------------------------------------------------
# Exact Two-Level Satterthwaite-t Math (Matches `analyze_rq2_p3.py`)
# ---------------------------------------------------------------------------
def two_level_contrast_from_artifact_blocks(blocks: dict[str, list[float]]) -> dict[str, Any]:
    """Exact mirror of `analyze_rq2_p3.two_level_contrast_from_artifact_blocks`."""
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
            "per_artifact": {},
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
        "theta_exact": theta,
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
        "ci95_two_level": ci95_z_two_level,
        "per_artifact": per_art,
    }


def _pool_weighted_two_level(
    per_family: dict[str, dict[str, Any]],
    *,
    weighting: str,
) -> dict[str, Any]:
    """Pool per-family two-level results with either `family_equal` or `task_equal` weights.

    Note: Uses `round(theta_f, 4)` when `weighting == 'family_equal'`? No — let's check:
    `analyze_rq2_p3.pooled_two_level_contrast` appends `fam_res["theta"]` (which is rounded to 4dp)
    and `fam_res["var_two_level"]` (unrounded float). Using `fam_res["theta"]` for `family_equal`
    guarantees exact bit-for-bit reproduction of `analyze_rq2_p3.py`!
    """
    fams = sorted(f for f, fr in per_family.items() if fr["n_tasks"] > 0)
    n_fam = len(fams)
    if n_fam == 0:
        return {"n_families": 0, "n_tasks": 0, "theta": 0.0, "se_two_level": 0.0}

    n_tasks_total = sum(int(per_family[f]["n_tasks"]) for f in fams)
    if weighting == "family_equal":
        weights = {f: 1.0 / n_fam for f in fams}
        thetas = {f: float(per_family[f]["theta"]) for f in fams}
    elif weighting == "task_equal":
        weights = {f: float(per_family[f]["n_tasks"]) / n_tasks_total for f in fams}
        thetas = {f: float(per_family[f]["theta_exact"]) for f in fams}
    else:
        raise ValueError(f"Unknown weighting {weighting!r}")

    theta_pool = sum(weights[f] * thetas[f] for f in fams)
    comp_vars_2l = [weights[f] ** 2 * float(per_family[f]["var_two_level"]) for f in fams]
    comp_vars_w = [weights[f] ** 2 * float(per_family[f]["var_within"]) for f in fams]
    var_2l_pool = sum(comp_vars_2l)
    var_w_pool = sum(comp_vars_w)
    se_2l_pool = math.sqrt(max(0.0, var_2l_pool))
    se_w_pool = math.sqrt(max(0.0, var_w_pool))
    vif_pool = (
        round(var_2l_pool / var_w_pool, 4)
        if var_w_pool > 1e-15
        else (1.0 if var_2l_pool <= 1e-15 else None)
    )

    df_pooled_artifacts = sum(max(0, int(per_family[f]["n_artifacts"]) - 1) for f in fams)
    satt_num = sum(comp_vars_2l) ** 2
    satt_den = 0.0
    for f, cv in zip(fams, comp_vars_2l):
        if cv <= 1e-18:
            continue
        df_f = max(1, int(per_family[f]["n_artifacts"]) - 1)
        satt_den += (cv * cv) / df_f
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
        "weighting": weighting,
        "family_weights": {f: round(weights[f], 6) for f in fams},
        "n_families": n_fam,
        "n_tasks": n_tasks_total,
        "theta": round(theta_pool, 4),
        "theta_pp": round(theta_pool * 100.0, 2),
        "se_within": round(se_w_pool, 4),
        "se_two_level": round(se_2l_pool, 4),
        "vif": vif_pool,
        "df_satterthwaite": round(df_satt, 2),
        "ci95_satterthwaite_t": ci95_satt_t,
        "ci95_satterthwaite_t_pp": [round(ci95_satt_t[0] * 100.0, 2), round(ci95_satt_t[1] * 100.0, 2)],
        "ci95_z_two_level": ci95_z_two_level,
    }


def compute_p3_two_level_contrast(
    p3_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    arm_a: str,
    arm_b: str,
    *,
    strict_itt: bool,
    exclude_n_h2: bool,
) -> dict[str, Any]:
    """Compute exact two-level Satterthwaite-t contrast (family-equal & task-equal)."""
    per_family: dict[str, dict[str, Any]] = {}
    per_cell: dict[str, dict[str, Any]] = {}

    for fam in sorted(p3_records.keys()):
        slot_case_vals: dict[str, dict[str, list[float]]] = {}
        for prof in sorted(p3_records[fam].keys()):
            ra = p3_records[fam][prof][arm_a]
            rb = p3_records[fam][prof][arm_b]
            by_slot: dict[str, dict[str, float]] = {}
            for cid in sorted(set(ra.keys()) & set(rb.keys())):
                a_rec, b_rec = ra[cid], rb[cid]
                if exclude_n_h2 and fam == "N" and str(a_rec.get("stratum") or "") == "h2":
                    continue
                if _is_transport_missing(a_rec) or _is_transport_missing(b_rec):
                    continue
                pa = 1.0 if _pass_under_convention(a_rec, strict_itt=strict_itt) else 0.0
                pb = 1.0 if _pass_under_convention(b_rec, strict_itt=strict_itt) else 0.0
                slot = str(a_rec.get("artifact_slot") or b_rec.get("artifact_slot") or "art_0")
                by_slot.setdefault(slot, {})[cid] = pa - pb
                slot_case_vals.setdefault(slot, {}).setdefault(cid, []).append(pa - pb)
            cell_blocks = {s: [cmap[c] for c in sorted(cmap)] for s, cmap in by_slot.items()}
            c_res = two_level_contrast_from_artifact_blocks(cell_blocks)
            per_cell[f"{fam}:{prof}"] = {
                k: v for k, v in c_res.items() if k not in ("theta_exact", "var_within", "var_two_level")
            }

        fam_blocks = {
            s: [sum(vals) / len(vals) for _, vals in sorted(slot_case_vals[s].items())]
            for s in sorted(slot_case_vals)
        }
        per_family[fam] = two_level_contrast_from_artifact_blocks(fam_blocks)

    fam_eq = _pool_weighted_two_level(per_family, weighting="family_equal")
    task_eq = _pool_weighted_two_level(per_family, weighting="task_equal")

    per_family_clean = {
        f: {k: v for k, v in fr.items() if k not in ("theta_exact", "var_within", "var_two_level")}
        for f, fr in per_family.items()
    }
    return {
        "contrast": f"{arm_a} - {arm_b}",
        "arm_a": arm_a,
        "arm_b": arm_b,
        "family_equal_weight": fam_eq,
        "task_equal_weight": task_eq,
        "per_family": per_family_clean,
        "per_cell": per_cell,
    }


def compute_p3_two_level_token_gmr(
    p3_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    arm_a: str,
    arm_b: str,
    *,
    exclude_n_h2: bool,
) -> dict[str, Any]:
    """Compute exact two-level completion-token GMR (family-equal & task-equal)."""
    per_family_raw: dict[str, dict[str, Any]] = {}
    per_family_out: dict[str, dict[str, Any]] = {}

    for fam in sorted(p3_records.keys()):
        slot_case_vals: dict[str, dict[str, list[float]]] = {}
        for prof in sorted(p3_records[fam].keys()):
            ra = p3_records[fam][prof][arm_a]
            rb = p3_records[fam][prof][arm_b]
            for cid in sorted(set(ra.keys()) & set(rb.keys())):
                a_rec, b_rec = ra[cid], rb[cid]
                if exclude_n_h2 and fam == "N" and str(a_rec.get("stratum") or "") == "h2":
                    continue
                if _is_transport_missing(a_rec) or _is_transport_missing(b_rec):
                    continue
                ta = int(a_rec.get("completion_tokens") or 0)
                tb = int(b_rec.get("completion_tokens") or 0)
                if ta <= 0 or tb <= 0:
                    continue
                slot = str(a_rec.get("artifact_slot") or b_rec.get("artifact_slot") or "art_0")
                slot_case_vals.setdefault(slot, {}).setdefault(cid, []).append(
                    math.log(ta) - math.log(tb)
                )

        fam_blocks = {
            s: [sum(v) / len(v) for _, v in sorted(cmap.items())]
            for s, cmap in sorted(slot_case_vals.items())
        }
        fres = two_level_contrast_from_artifact_blocks(fam_blocks)
        per_family_raw[fam] = fres
        per_family_out[fam] = {
            "gmr": round(math.exp(fres["theta"]), 4),
            "pct_change": round((math.exp(fres["theta"]) - 1.0) * 100.0, 2),
            "gmr_primary_ci95_t": [
                round(math.exp(fres["primary_ci95"][0]), 4),
                round(math.exp(fres["primary_ci95"][1]), 4),
            ],
            "n_tasks": fres["n_tasks"],
            "n_artifacts": fres["n_artifacts"],
        }

    def _pool_gmr(weighting: str) -> dict[str, Any]:
        pooled = _pool_weighted_two_level(per_family_raw, weighting=weighting)
        th = pooled["theta"] if weighting == "family_equal" else sum(
            (float(per_family_raw[f]["n_tasks"]) / pooled["n_tasks"]) * float(per_family_raw[f]["theta_exact"])
            for f in sorted(per_family_raw)
        )
        # Recompute unrounded se and t_satt for exact match to analyze_rq2_p3.compute_p3_token_gmr
        fams = sorted(f for f, fr in per_family_raw.items() if fr["n_tasks"] > 0)
        if weighting == "family_equal":
            weights = {f: 1.0 / len(fams) for f in fams}
            th_exact = sum(weights[f] * float(per_family_raw[f]["theta"]) for f in fams)
        else:
            ntot = sum(int(per_family_raw[f]["n_tasks"]) for f in fams)
            weights = {f: float(per_family_raw[f]["n_tasks"]) / ntot for f in fams}
            th_exact = sum(weights[f] * float(per_family_raw[f]["theta_exact"]) for f in fams)
        comp_vars = [weights[f] ** 2 * float(per_family_raw[f]["var_two_level"]) for f in fams]
        se = math.sqrt(max(0.0, sum(comp_vars)))
        satt_num = sum(comp_vars) ** 2
        satt_den = sum(
            (cv * cv) / max(1, int(per_family_raw[f]["n_artifacts"]) - 1)
            for f, cv in zip(fams, comp_vars)
            if cv > 1e-18
        )
        df_pool_art = sum(max(0, int(per_family_raw[f]["n_artifacts"]) - 1) for f in fams)
        df_satt = (satt_num / satt_den) if satt_den > 1e-30 else float(max(1, df_pool_art))
        t_satt = _t_crit_95(df_satt)
        return {
            "weighting": weighting,
            "gmr": round(math.exp(th_exact), 4),
            "pct_change": round((math.exp(th_exact) - 1.0) * 100.0, 2),
            "df_satterthwaite": round(df_satt, 2),
            "gmr_primary_ci95_t": [
                round(math.exp(th_exact - t_satt * se), 4),
                round(math.exp(th_exact + t_satt * se), 4),
            ],
            "gmr_ci95_z_two_level": [
                round(math.exp(th_exact - Z_975 * se), 4),
                round(math.exp(th_exact + Z_975 * se), 4),
            ],
        }

    return {
        "ratio": f"{arm_a} / {arm_b}",
        "family_equal_weight": _pool_gmr("family_equal"),
        "task_equal_weight": _pool_gmr("task_equal"),
        "per_family": per_family_out,
    }


# ---------------------------------------------------------------------------
# Section 1 (M1): P3 N-h2 Prompt-Convention Defect & 96-Task Sensitivity
# ---------------------------------------------------------------------------
def _pass_summary(rows: list[dict[str, Any]], *, strict_itt: bool) -> dict[str, Any]:
    n = len(rows)
    p = sum(1 for r in rows if _pass_under_convention(r, strict_itt=strict_itt))
    return {
        "passed": p,
        "n": n,
        "pass_rate": round(p / n, 4) if n else None,
        "pass_rate_pct": round(100.0 * p / n, 2) if n else None,
    }


def build_stage6_n_h1_h2_breakdown(stage6_records: dict[str, dict[str, dict[str, dict[str, Any]]]]) -> dict[str, Any]:
    """Exact Stage 6 N-h1 (80 runs/arm) vs N-h2 (120 runs/arm) breakdown."""
    out: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        strata_out: dict[str, Any] = {}
        for stratum in ("h1", "h2", "all_N"):
            arm_stats: dict[str, Any] = {}
            for arm in ("a5_passive_ksys", "a7_active"):
                pooled_rows = []
                by_model: dict[str, Any] = {}
                for prof in P3_PROFILES:
                    rows = [
                        r
                        for _, r in sorted(stage6_records["N"][prof][arm].items())
                        if stratum == "all_N" or str(r.get("stratum") or "") == stratum
                    ]
                    by_model[prof] = _pass_summary(rows, strict_itt=strict_itt)
                    pooled_rows.extend(rows)
                arm_stats[arm] = {
                    "pooled": _pass_summary(pooled_rows, strict_itt=strict_itt),
                    "by_model": by_model,
                }
            # Paired a7_active - a5_passive_ksys
            paired_by_model: dict[str, Any] = {}
            inst_diffs: list[float] = []
            cids = [
                cid
                for cid, r in sorted(stage6_records["N"]["qwen4"]["a7_active"].items())
                if stratum == "all_N" or str(r.get("stratum") or "") == stratum
            ]
            for prof in P3_PROFILES:
                d_prof = [
                    (1.0 if _pass_under_convention(stage6_records["N"][prof]["a7_active"][c], strict_itt=strict_itt) else 0.0)
                    - (1.0 if _pass_under_convention(stage6_records["N"][prof]["a5_passive_ksys"][c], strict_itt=strict_itt) else 0.0)
                    for c in cids
                ]
                m_d = sum(d_prof) / len(d_prof)
                paired_by_model[prof] = {
                    "n_instances": len(d_prof),
                    "delta": round(m_d, 4),
                    "delta_pp": round(m_d * 100.0, 2),
                }
            for c in cids:
                vals = [
                    (1.0 if _pass_under_convention(stage6_records["N"][prof]["a7_active"][c], strict_itt=strict_itt) else 0.0)
                    - (1.0 if _pass_under_convention(stage6_records["N"][prof]["a5_passive_ksys"][c], strict_itt=strict_itt) else 0.0)
                    for prof in P3_PROFILES
                ]
                inst_diffs.append(sum(vals) / len(vals))
            mean_d = sum(inst_diffs) / len(inst_diffs)
            se_d = math.sqrt(_sample_var(inst_diffs) / len(inst_diffs))
            strata_out[stratum] = {
                "n_instances": len(cids),
                "n_runs_per_arm": len(cids) * len(P3_PROFILES),
                "arms": arm_stats,
                "paired_a7_minus_a5": {
                    "delta": round(mean_d, 4),
                    "delta_pp": round(mean_d * 100.0, 2),
                    "se_clustered": round(se_d, 4),
                    "ci95_wald_pp": [
                        round((mean_d - Z_975 * se_d) * 100.0, 2),
                        round((mean_d + Z_975 * se_d) * 100.0, 2),
                    ],
                    "by_model": paired_by_model,
                },
            }
        out[conv_name] = strata_out
    return out


def build_section_1_m1(
    *,
    p3_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    p3_desc_report: dict[str, Any],
    p3_strict_itt_report: dict[str, Any],
    stage6_records: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    """Build Section 1 (M1): P3 N-h2 defect & 96-task sensitivity."""
    # 1a. Exact N-h1 (16 tasks / 32 runs) vs N-h2 (24 tasks / 48 runs) pass rates across all 6 P3 arms
    n_strata_pass_rates: dict[str, Any] = {}
    for conv_name, strict_itt in (("archived_answer_only", False), ("strict_itt_in_budget", True)):
        by_stratum: dict[str, Any] = {}
        for stratum in ("h1", "h2", "all_N"):
            arms_blk: dict[str, Any] = {}
            for arm in P3_ARMS:
                pooled_rows = []
                by_model: dict[str, Any] = {}
                for prof in P3_PROFILES:
                    rows = [
                        r
                        for _, r in sorted(p3_records["N"][prof][arm].items())
                        if stratum == "all_N" or str(r.get("stratum") or "") == stratum
                    ]
                    by_model[prof] = _pass_summary(rows, strict_itt=strict_itt)
                    pooled_rows.extend(rows)
                arms_blk[arm] = {
                    "pooled": _pass_summary(pooled_rows, strict_itt=strict_itt),
                    "by_model": by_model,
                }
            n_tasks = len(
                [
                    cid
                    for cid, r in p3_records["N"]["qwen4"]["a7_H"].items()
                    if stratum == "all_N" or str(r.get("stratum") or "") == stratum
                ]
            )
            by_stratum[stratum] = {
                "n_tasks": n_tasks,
                "n_runs_per_arm": n_tasks * len(P3_PROFILES),
                "by_arm": arms_blk,
            }
        n_strata_pass_rates[conv_name] = by_stratum

    a7_h_per_model_n_h1_vs_h2 = {
        conv: {
            stratum: n_strata_pass_rates[conv][stratum]["by_arm"]["a7_H"]
            for stratum in ("h1", "h2", "all_N")
        }
        for conv in ("archived_answer_only", "strict_itt_in_budget")
    }

    # 1b. Two-level Satterthwaite-t contrasts: all_120 AND excl_n_h2_96
    contrasts_out: dict[str, Any] = {}
    for scope_name, excl_n_h2 in (("all_120", False), ("excl_n_h2_96", True)):
        contrasts_out[scope_name] = {}
        for conv_name, strict_itt in (("archived_answer_only", False), ("strict_itt_in_budget", True)):
            contrasts_out[scope_name][conv_name] = {
                cname: compute_p3_two_level_contrast(
                    p3_records, arm_a, arm_b, strict_itt=strict_itt, exclude_n_h2=excl_n_h2
                )
                for cname, arm_a, arm_b in P3_CONTRASTS
            }

    # Verify exact 4-decimal reproduction on all_120 against p3_descriptive_report.json & p3_report_strict_itt.json
    repro_checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    for conv_name, ref_contrasts in (
        ("archived_answer_only", p3_desc_report["contrasts_two_level"]),
        ("strict_itt_in_budget", p3_strict_itt_report["strict_itt_in_budget"]["contrasts_two_level"]),
    ):
        for cname, _, _ in P3_CONTRASTS:
            got = contrasts_out["all_120"][conv_name][cname]["family_equal_weight"]
            ref = ref_contrasts[cname]
            diffs = [
                abs(got["theta"] - ref["theta"]),
                abs(got["se_two_level"] - ref["se_two_level"]),
                abs(got["df_satterthwaite"] - ref["df_satterthwaite"]),
                abs(got["ci95_satterthwaite_t"][0] - ref["ci95_satterthwaite_t"][0]),
                abs(got["ci95_satterthwaite_t"][1] - ref["ci95_satterthwaite_t"][1]),
            ]
            md = max(diffs)
            max_abs_diff = max(max_abs_diff, md)
            if md > 1e-4:
                raise AssertionError(
                    f"M1 all_120 reproduction mismatch at {conv_name}/{cname}: got={got}, ref={ref}"
                )
            repro_checks.append(
                {
                    "convention": conv_name,
                    "contrast": cname,
                    "theta_got": got["theta"],
                    "theta_ref": ref["theta"],
                    "ci95_got": got["ci95_satterthwaite_t"],
                    "ci95_ref": ref["ci95_satterthwaite_t"],
                    "max_abs_diff": round(md, 6),
                }
            )

    # S-family text_F - a5_H highlight (+18.75 pp)
    s_family_text_f_minus_a5_h = {
        conv: {
            "family_S": contrasts_out["all_120"][conv]["text_F_minus_a5_H"]["per_family"]["S"],
            "S_qwen4": contrasts_out["all_120"][conv]["text_F_minus_a5_H"]["per_cell"]["S:qwen4"],
            "S_gemma4": contrasts_out["all_120"][conv]["text_F_minus_a5_H"]["per_cell"]["S:gemma4"],
        }
        for conv in ("archived_answer_only", "strict_itt_in_budget")
    }

    # 1c. Completion-token GMRs on all_120 & excl_n_h2_96
    token_gmrs_all_120 = {
        f"{arm_a}_over_{arm_b}": compute_p3_two_level_token_gmr(
            p3_records, arm_a, arm_b, exclude_n_h2=False
        )
        for _, arm_a, arm_b in P3_CONTRASTS
    }
    token_gmrs_excl_n_h2_96 = {
        f"{arm_a}_over_{arm_b}": compute_p3_two_level_token_gmr(
            p3_records, arm_a, arm_b, exclude_n_h2=True
        )
        for _, arm_a, arm_b in P3_CONTRASTS
    }

    # Cross-check token GMRs on all_120 against p3_descriptive_report.json["token_gmrs"]
    ref_gmrs = p3_desc_report.get("token_gmrs") or {}
    gmr_max_diff = 0.0
    for gkey, ref_g in ref_gmrs.items():
        if gkey in token_gmrs_all_120:
            got_g = token_gmrs_all_120[gkey]["family_equal_weight"]
            gd = max(
                abs(got_g["gmr"] - ref_g["gmr"]),
                abs(got_g["gmr_primary_ci95_t"][0] - ref_g["gmr_primary_ci95_t"][0]),
                abs(got_g["gmr_primary_ci95_t"][1] - ref_g["gmr_primary_ci95_t"][1]),
            )
            gmr_max_diff = max(gmr_max_diff, gd)
            if gd > 1e-4:
                raise AssertionError(
                    f"M1 all_120 token GMR mismatch at {gkey}: got={got_g}, ref={ref_g}"
                )

    return {
        "n_h1_vs_n_h2_pass_rates": n_strata_pass_rates,
        "a7_H_per_model_n_h1_vs_n_h2": a7_h_per_model_n_h1_vs_h2,
        "stage6_n_h1_vs_n_h2_comparison": build_stage6_n_h1_h2_breakdown(stage6_records),
        "all_120_reproduction_check": {
            "exact_4dp_match": True,
            "n_contrasts_checked": len(repro_checks),
            "max_abs_diff_contrasts": round(max_abs_diff, 6),
            "max_abs_diff_token_gmrs": round(gmr_max_diff, 6),
        },
        "contrasts_two_level": contrasts_out,
        "s_family_text_F_minus_a5_H": s_family_text_f_minus_a5_h,
        "token_gmrs_excl_n_h2_96": token_gmrs_excl_n_h2_96,
        "token_gmrs_all_120": token_gmrs_all_120,
    }


# ---------------------------------------------------------------------------
# Section 2 (M2): tool_SelfCompile Paired Same-Task a5_H Control Table
# ---------------------------------------------------------------------------
def _summarize_paired_sc_vs_a5(rows: list[dict[str, Any]], *, total_denom: int) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    sc_arch = sum(1 for r in rows if r["pass_sc_arch"])
    a5_arch = sum(1 for r in rows if r["pass_a5_arch"])
    sc_itt = sum(1 for r in rows if r["pass_sc_itt"])
    a5_itt = sum(1 for r in rows if r["pass_a5_itt"])

    wtl_arch = {
        "sc_only": sum(1 for r in rows if r["pass_sc_arch"] and not r["pass_a5_arch"]),
        "both_pass": sum(1 for r in rows if r["pass_sc_arch"] and r["pass_a5_arch"]),
        "both_fail": sum(1 for r in rows if (not r["pass_sc_arch"]) and (not r["pass_a5_arch"])),
        "a5_only": sum(1 for r in rows if (not r["pass_sc_arch"]) and r["pass_a5_arch"]),
    }
    wtl_itt = {
        "sc_only": sum(1 for r in rows if r["pass_sc_itt"] and not r["pass_a5_itt"]),
        "both_pass": sum(1 for r in rows if r["pass_sc_itt"] and r["pass_a5_itt"]),
        "both_fail": sum(1 for r in rows if (not r["pass_sc_itt"]) and (not r["pass_a5_itt"])),
        "a5_only": sum(1 for r in rows if (not r["pass_sc_itt"]) and r["pass_a5_itt"]),
    }

    nh2_rows = [r for r in rows if r["is_n_h2"]]
    diff_arch = (sc_arch - a5_arch) / n
    diff_itt = (sc_itt - a5_itt) / n
    return {
        "n": n,
        "share_of_total": round(n / total_denom, 4) if total_denom else 0.0,
        "archived_answer_only": {
            "sc_passed": sc_arch,
            "sc_pass_rate": round(sc_arch / n, 4),
            "sc_pass_rate_pct": round(100.0 * sc_arch / n, 2),
            "a5_passed": a5_arch,
            "a5_pass_rate": round(a5_arch / n, 4),
            "a5_pass_rate_pct": round(100.0 * a5_arch / n, 2),
            "paired_diff_sc_minus_a5": round(diff_arch, 4),
            "paired_diff_sc_minus_a5_pp": round(100.0 * diff_arch, 2),
            "win_tie_loss": wtl_arch,
        },
        "strict_itt_in_budget": {
            "sc_passed": sc_itt,
            "sc_pass_rate": round(sc_itt / n, 4),
            "sc_pass_rate_pct": round(100.0 * sc_itt / n, 2),
            "a5_passed": a5_itt,
            "a5_pass_rate": round(a5_itt / n, 4),
            "a5_pass_rate_pct": round(100.0 * a5_itt / n, 2),
            "paired_diff_sc_minus_a5": round(diff_itt, 4),
            "paired_diff_sc_minus_a5_pp": round(100.0 * diff_itt, 2),
            "win_tie_loss": wtl_itt,
        },
        "n_h2_breakdown": {
            "n_h2_runs": len(nh2_rows),
            "sc_failed_arch": sum(1 for r in nh2_rows if not r["pass_sc_arch"]),
            "sc_failed_itt": sum(1 for r in nh2_rows if not r["pass_sc_itt"]),
            "a5_failed_arch": sum(1 for r in nh2_rows if not r["pass_a5_arch"]),
            "a5_failed_itt": sum(1 for r in nh2_rows if not r["pass_a5_itt"]),
        },
    }


def summarize_m2_from_case_table(
    per_case_rows: list[dict[str, Any]],
    *,
    p3_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    p3_inv_v2_summary: dict[str, Any],
    p3_authoring_matrix: dict[str, Any],
) -> dict[str, Any]:
    """Compute all Section 2 (M2) tables purely from the sanitized 240-row bucket table + tracked results."""
    if len(per_case_rows) != 240:
        raise AssertionError(f"Expected 240 per-case rows in M2 table, got {len(per_case_rows)}")

    # Verify every row's pass flags, artifact_slot, and is_n_h2 match tracked p3_public_records.json
    seen_keys: set[tuple[str, str, str]] = set()
    for row in per_case_rows:
        prof = str(row["profile"])
        fam = str(row["family"])
        cid = str(row["case"])
        key = (prof, fam, cid)
        if key in seen_keys:
            raise AssertionError(f"Duplicate M2 per-case key: {key}")
        seen_keys.add(key)
        sc_rec = p3_records[fam][prof]["tool_SelfCompile"][cid]
        a5_rec = p3_records[fam][prof]["a5_H"][cid]
        if row["bucket"] not in SC_BUCKET_ORDER:
            raise AssertionError(f"Invalid bucket {row['bucket']!r} at {key}")
        if row["artifact_slot"] != str(sc_rec.get("artifact_slot") or "art_0"):
            raise AssertionError(f"artifact_slot mismatch at {key}")
        if bool(row["pass_sc_arch"]) != _pass_under_convention(sc_rec, strict_itt=False):
            raise AssertionError(f"pass_sc_arch mismatch at {key}")
        if bool(row["pass_sc_itt"]) != _pass_under_convention(sc_rec, strict_itt=True):
            raise AssertionError(f"pass_sc_itt mismatch at {key}")
        if bool(row["pass_a5_arch"]) != _pass_under_convention(a5_rec, strict_itt=False):
            raise AssertionError(f"pass_a5_arch mismatch at {key}")
        if bool(row["pass_a5_itt"]) != _pass_under_convention(a5_rec, strict_itt=True):
            raise AssertionError(f"pass_a5_itt mismatch at {key}")
        expected_nh2 = (fam == "N") and (str(sc_rec.get("stratum") or "") == "h2")
        if bool(row["is_n_h2"]) != expected_nh2:
            raise AssertionError(f"is_n_h2 mismatch at {key}")

    # Verify exact bucket counts & tool_SelfCompile pass counts match p3_invocation_v2_summary.json
    v2_b = p3_inv_v2_summary["tool_self_compile_mechanism_buckets"]
    expected_v2_buckets = {
        "empty_0byte": v2_b["bucket_1_generation_empty_failure"]["summary"],
        "not_invoked": v2_b["bucket_2_non_empty_not_invoked_or_crashed"]["sub_buckets"]["not_invoked"],
        "invoked_crashed": v2_b["bucket_2_non_empty_not_invoked_or_crashed"]["sub_buckets"]["invoked_crashed_not_ok"],
        "invoked_ok_not_consumed": v2_b["bucket_3_non_empty_invoked_ok_output_utilization_vs_silent_wrong_tool_trust"]["sub_buckets"]["invoked_ok_not_consumed"],
        "invoked_ok_consumed": v2_b["bucket_3_non_empty_invoked_ok_output_utilization_vs_silent_wrong_tool_trust"]["sub_buckets"]["downstream_consumed_all"],
    }

    by_bucket_240: dict[str, Any] = {}
    non_nh2_rows = [r for r in per_case_rows if not r["is_n_h2"]]
    if len(non_nh2_rows) != 192:
        raise AssertionError(f"Expected 192 non-N-h2 rows, got {len(non_nh2_rows)}")
    by_bucket_192: dict[str, Any] = {}

    bucket_counts: dict[str, int] = {}
    for bname in SC_BUCKET_ORDER:
        grp_240 = [r for r in per_case_rows if r["bucket"] == bname]
        bucket_counts[bname] = len(grp_240)
        exp = expected_v2_buckets[bname]
        if len(grp_240) != int(exp["n"]):
            raise AssertionError(f"Bucket {bname} count mismatch: got {len(grp_240)}, expected {exp['n']}")
        if sum(1 for r in grp_240 if r["pass_sc_arch"]) != int(exp["passed_archived"]):
            raise AssertionError(f"Bucket {bname} passed_archived mismatch vs v2 summary")
        if sum(1 for r in grp_240 if r["pass_sc_itt"]) != int(exp["passed_strict_itt"]):
            raise AssertionError(f"Bucket {bname} passed_strict_itt mismatch vs v2 summary")
        by_bucket_240[bname] = _summarize_paired_sc_vs_a5(grp_240, total_denom=240)

        grp_192 = [r for r in non_nh2_rows if r["bucket"] == bname]
        by_bucket_192[bname] = _summarize_paired_sc_vs_a5(grp_192, total_denom=192)

    if sum(bucket_counts.values()) != 240:
        raise AssertionError(f"Bucket counts do not sum to 240: {bucket_counts}")

    # Orthogonal authoring CLI-probe strata paired against same-task a5_H
    sc_art_meta: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in p3_authoring_matrix["tool_artifacts_5signal_matrix"]:
        if entry.get("arm") == "tool_SelfCompile":
            sc_art_meta[(str(entry["profile"]), str(entry["family"]), str(entry["artifact_id"]))] = entry

    def _probe_stratum(row: dict[str, Any]) -> str:
        meta = sc_art_meta[(row["profile"], row["family"], row["artifact_slot"])]
        if int(meta.get("byte_size") or 0) == 0:
            return "empty_0byte"
        return "authoring_probe_passed" if bool(meta.get("real_cli_exec_probe_ok")) else "authoring_probe_failed"

    n_art_by_stratum = {
        "empty_0byte": sum(1 for m in sc_art_meta.values() if int(m.get("byte_size") or 0) == 0),
        "authoring_probe_failed": sum(
            1 for m in sc_art_meta.values() if int(m.get("byte_size") or 0) > 0 and not bool(m.get("real_cli_exec_probe_ok"))
        ),
        "authoring_probe_passed": sum(
            1 for m in sc_art_meta.values() if int(m.get("byte_size") or 0) > 0 and bool(m.get("real_cli_exec_probe_ok"))
        ),
    }

    ortho_240: dict[str, Any] = {}
    ortho_192: dict[str, Any] = {}
    for sname in ("empty_0byte", "authoring_probe_failed", "authoring_probe_passed"):
        g240 = [r for r in per_case_rows if _probe_stratum(r) == sname]
        g192 = [r for r in non_nh2_rows if _probe_stratum(r) == sname]
        ortho_240[sname] = {
            "n_artifacts": n_art_by_stratum[sname],
            **_summarize_paired_sc_vs_a5(g240, total_denom=240),
        }
        ortho_192[sname] = {
            "n_artifacts": n_art_by_stratum[sname],
            **_summarize_paired_sc_vs_a5(g192, total_denom=192),
        }

    # Verify orthogonal stratum counts match v2 summary
    v2_ortho = v2_b["orthogonal_authoring_cli_probe_strata"]
    for local_k, v2_k in (
        ("empty_0byte", "empty_0byte_artifact"),
        ("authoring_probe_failed", "non_empty_authoring_cli_probe_failed"),
        ("authoring_probe_passed", "non_empty_authoring_cli_probe_passed"),
    ):
        if ortho_240[local_k]["n"] != int(v2_ortho[v2_k]["n"]):
            raise AssertionError(
                f"Orthogonal stratum {local_k} n mismatch: got {ortho_240[local_k]['n']}, expected {v2_ortho[v2_k]['n']}"
            )

    return {
        "n_total": 240,
        "bucket_order": list(SC_BUCKET_ORDER),
        "bucket_counts": bucket_counts,
        "bucket_sum_equals_240": (sum(bucket_counts.values()) == 240),
        "matches_p3_invocation_v2_summary": True,
        "paired_bucket_table_all_240": {
            "buckets": by_bucket_240,
            "pooled_all_240": _summarize_paired_sc_vs_a5(per_case_rows, total_denom=240),
        },
        "paired_bucket_table_non_n_h2_192": {
            "n_total": 192,
            "buckets": by_bucket_192,
            "pooled_non_n_h2_192": _summarize_paired_sc_vs_a5(non_nh2_rows, total_denom=192),
        },
        "orthogonal_authoring_cli_probe_strata": {
            "all_240": ortho_240,
            "non_n_h2_192": ortho_192,
        },
        "per_case_bucket_table": per_case_rows,
    }


def build_section_2_m2_from_runs(
    *,
    p3_eval_runs_root: Path,
    p3_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    p3_inv_v2_summary: dict[str, Any],
    p3_authoring_matrix: dict[str, Any],
) -> dict[str, Any]:
    """Scan `runs/rq2_p3_eval` with exact `audit_invocation_v2` classifier (build mode only)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if str(REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import audit_invocation_v2 as A2  # noqa: E402

    per_case_rows: list[dict[str, Any]] = []
    for prof in P3_PROFILES:
        for fam in P3_FAMILIES:
            tool_fn = A2.FAMILY_TOOL[fam]
            for cid, sc_rec in sorted(p3_records[fam][prof]["tool_SelfCompile"].items()):
                cdir = p3_eval_runs_root / prof / fam / "tool_SelfCompile" / cid
                if not cdir.is_dir():
                    raise FileNotFoundError(f"Missing P3 trajectory dir: {cdir}")
                v2 = A2.annotate_attempt_invocation_v2(
                    cdir, fam, tool_name=tool_fn, require_subcmds=False
                )
                art_sha = str(sc_rec.get("artifact_sha256") or "")
                is_empty = art_sha == EMPTY_FILE_SHA256
                if is_empty:
                    bucket = "empty_0byte"
                elif not bool(v2["command_matched"]):
                    bucket = "not_invoked"
                elif not bool(v2["tool_process_ok"]):
                    bucket = "invoked_crashed"
                elif bool(v2["downstream_consumed"]):
                    bucket = "invoked_ok_consumed"
                else:
                    bucket = "invoked_ok_not_consumed"

                a5_rec = p3_records[fam][prof]["a5_H"][cid]
                per_case_rows.append(
                    {
                        "profile": prof,
                        "family": fam,
                        "case": cid,
                        "artifact_slot": str(sc_rec.get("artifact_slot") or "art_0"),
                        "bucket": bucket,
                        "pass_sc_arch": _pass_under_convention(sc_rec, strict_itt=False),
                        "pass_sc_itt": _pass_under_convention(sc_rec, strict_itt=True),
                        "pass_a5_arch": _pass_under_convention(a5_rec, strict_itt=False),
                        "pass_a5_itt": _pass_under_convention(a5_rec, strict_itt=True),
                        "is_n_h2": bool(fam == "N" and str(sc_rec.get("stratum") or "") == "h2"),
                    }
                )

    return summarize_m2_from_case_table(
        per_case_rows,
        p3_records=p3_records,
        p3_inv_v2_summary=p3_inv_v2_summary,
        p3_authoring_matrix=p3_authoring_matrix,
    )


# ---------------------------------------------------------------------------
# Section 3 (M5): 6-Family Random-Effects Summary & Prediction Interval
# ---------------------------------------------------------------------------
def _six_family_random_effects(
    fam_effects: list[float],
    fam_vars: list[float],
    *,
    is_log_gmr: bool = False,
) -> dict[str, Any]:
    """Compute unweighted t_5 random-effects CI & PI plus DerSimonian-Laird tau^2 / I^2."""
    k = len(fam_effects)
    if k != 6 or len(fam_vars) != 6:
        raise ValueError(f"Expected 6 families, got {k}")
    df = k - 1  # 5
    mean = sum(fam_effects) / k
    sd = math.sqrt(_sample_var(fam_effects))
    se_mean = sd / math.sqrt(k)
    t5 = _t_crit_95(float(df))
    ci_lo = mean - t5 * se_mean
    ci_hi = mean + t5 * se_mean
    pi_half = t5 * sd * math.sqrt(1.0 + 1.0 / k)
    pi_lo = mean - pi_half
    pi_hi = mean + pi_half

    # DerSimonian-Laird inverse-variance meta-analysis
    ws = [1.0 / max(v, 1e-18) for v in fam_vars]
    sum_w = sum(ws)
    sum_w2 = sum(w * w for w in ws)
    mu_fe = sum(w * y for w, y in zip(ws, fam_effects)) / sum_w
    q_stat = sum(w * (y - mu_fe) ** 2 for w, y in zip(ws, fam_effects))
    c_scale = sum_w - (sum_w2 / sum_w)
    tau2 = max(0.0, (q_stat - df) / c_scale) if c_scale > 1e-18 else 0.0
    tau = math.sqrt(tau2)
    i2_frac = max(0.0, (q_stat - df) / q_stat) if q_stat > 1e-18 else 0.0

    ws_re = [1.0 / max(v + tau2, 1e-18) for v in fam_vars]
    sum_w_re = sum(ws_re)
    mu_dl = sum(w * y for w, y in zip(ws_re, fam_effects)) / sum_w_re
    se_dl = math.sqrt(1.0 / sum_w_re)
    t4 = _t_crit_95(float(k - 2))
    dl_ci_z = [mu_dl - Z_975 * se_dl, mu_dl + Z_975 * se_dl]
    dl_ci_t5 = [mu_dl - t5 * se_dl, mu_dl + t5 * se_dl]
    dl_pi_half_t4 = t4 * math.sqrt(tau2 + se_dl * se_dl)
    dl_pi_t4 = [mu_dl - dl_pi_half_t4, mu_dl + dl_pi_half_t4]

    if is_log_gmr:
        return {
            "unweighted_t5": {
                "k": k,
                "df": df,
                "t_crit_95": round(t5, 6),
                "mean_log": round(mean, 6),
                "sd_log_ddof1": round(sd, 6),
                "se_log": round(se_mean, 6),
                "ci95_log": [round(ci_lo, 6), round(ci_hi, 6)],
                "prediction_interval_95_log": [round(pi_lo, 6), round(pi_hi, 6)],
                "gmr_mean": round(math.exp(mean), 4),
                "pct_change_mean": round((math.exp(mean) - 1.0) * 100.0, 2),
                "gmr_ci95": [round(math.exp(ci_lo), 4), round(math.exp(ci_hi), 4)],
                "gmr_prediction_interval_95": [round(math.exp(pi_lo), 4), round(math.exp(pi_hi), 4)],
            },
            "dersimonian_laird": {
                "k": k,
                "df": df,
                "cochran_Q": round(q_stat, 4),
                "tau2": round(tau2, 6),
                "tau": round(tau, 6),
                "I2_frac": round(i2_frac, 4),
                "I2_pct": round(100.0 * i2_frac, 2),
                "mu_fe_log": round(mu_fe, 6),
                "mu_dl_log": round(mu_dl, 6),
                "se_dl_log": round(se_dl, 6),
                "gmr_dl": round(math.exp(mu_dl), 4),
                "gmr_ci95_dl_z": [round(math.exp(dl_ci_z[0]), 4), round(math.exp(dl_ci_z[1]), 4)],
                "gmr_ci95_dl_t5": [round(math.exp(dl_ci_t5[0]), 4), round(math.exp(dl_ci_t5[1]), 4)],
                "gmr_prediction_interval_95_dl_t4": [
                    round(math.exp(dl_pi_t4[0]), 4),
                    round(math.exp(dl_pi_t4[1]), 4),
                ],
            },
        }

    return {
        "unweighted_t5": {
            "k": k,
            "df": df,
            "t_crit_95": round(t5, 6),
            "mean": round(mean, 6),
            "mean_pp": round(100.0 * mean, 2),
            "sd_ddof1": round(sd, 6),
            "sd_pp": round(100.0 * sd, 2),
            "se_mean": round(se_mean, 6),
            "se_mean_pp": round(100.0 * se_mean, 2),
            "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
            "ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
            "prediction_interval_95": [round(pi_lo, 6), round(pi_hi, 6)],
            "prediction_interval_95_pp": [round(100.0 * pi_lo, 2), round(100.0 * pi_hi, 2)],
        },
        "dersimonian_laird": {
            "k": k,
            "df": df,
            "cochran_Q": round(q_stat, 4),
            "tau2": round(tau2, 6),
            "tau": round(tau, 6),
            "tau_pp": round(100.0 * tau, 2),
            "I2_frac": round(i2_frac, 4),
            "I2_pct": round(100.0 * i2_frac, 2),
            "mu_fe": round(mu_fe, 6),
            "mu_fe_pp": round(100.0 * mu_fe, 2),
            "mu_dl": round(mu_dl, 6),
            "mu_dl_pp": round(100.0 * mu_dl, 2),
            "se_dl": round(se_dl, 6),
            "ci95_dl_z": [round(dl_ci_z[0], 6), round(dl_ci_z[1], 6)],
            "ci95_dl_t5": [round(dl_ci_t5[0], 6), round(dl_ci_t5[1], 6)],
            "ci95_dl_t5_pp": [round(100.0 * dl_ci_t5[0], 2), round(100.0 * dl_ci_t5[1], 2)],
            "prediction_interval_95_dl_t4": [round(dl_pi_t4[0], 6), round(dl_pi_t4[1], 6)],
            "prediction_interval_95_dl_t4_pp": [
                round(100.0 * dl_pi_t4[0], 2),
                round(100.0 * dl_pi_t4[1], 2),
            ],
        },
    }


def build_section_3_m5(
    *,
    stage6_records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    p2b_records: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    """Build Section 3 (M5): 6-family random-effects accuracy + token GMRs + Stage 6 N-h1/h2."""
    all_six: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for fam in STAGE6_FAMILIES:
        all_six[fam] = stage6_records[fam]
    for fam in P2B_FAMILIES:
        all_six[fam] = p2b_records[fam]

    # 3a. Accuracy a7_active - a5_passive_ksys under strict_itt_in_budget (primary) & archived_answer_only
    acc_out: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        per_fam: dict[str, Any] = {}
        thetas: list[float] = []
        vars_f: list[float] = []
        for fam in SIX_FAMILIES_ORDER:
            cids = sorted(
                set(all_six[fam]["qwen4"]["a7_active"].keys())
                & set(all_six[fam]["qwen4"]["a5_passive_ksys"].keys())
                & set(all_six[fam]["gemma4"]["a7_active"].keys())
                & set(all_six[fam]["gemma4"]["a5_passive_ksys"].keys())
            )
            valid_cids = [
                c
                for c in cids
                if not any(
                    _is_transport_missing(all_six[fam][p][a][c])
                    for p in P3_PROFILES
                    for a in ("a7_active", "a5_passive_ksys")
                )
            ]
            cluster_d: list[float] = []
            per_mod: dict[str, float] = {}
            a7_pass_total = 0
            a5_pass_total = 0
            for prof in P3_PROFILES:
                diffs_p = []
                for c in valid_cids:
                    p7 = 1.0 if _pass_under_convention(all_six[fam][prof]["a7_active"][c], strict_itt=strict_itt) else 0.0
                    p5 = 1.0 if _pass_under_convention(all_six[fam][prof]["a5_passive_ksys"][c], strict_itt=strict_itt) else 0.0
                    a7_pass_total += int(p7)
                    a5_pass_total += int(p5)
                    diffs_p.append(p7 - p5)
                per_mod[prof] = round(sum(diffs_p) / len(diffs_p), 6)
            for c in valid_cids:
                vals = [
                    (1.0 if _pass_under_convention(all_six[fam][p]["a7_active"][c], strict_itt=strict_itt) else 0.0)
                    - (1.0 if _pass_under_convention(all_six[fam][p]["a5_passive_ksys"][c], strict_itt=strict_itt) else 0.0)
                    for p in P3_PROFILES
                ]
                cluster_d.append(sum(vals) / len(vals))
            nf = len(cluster_d)
            mf = sum(cluster_d) / nf
            vf = _sample_var(cluster_d) / nf
            sef = math.sqrt(vf)
            thetas.append(mf)
            vars_f.append(vf)
            per_fam[fam] = {
                "study": "stage6" if fam in STAGE6_FAMILIES else "p2b_confirmatory",
                "n_instances": nf,
                "n_runs_per_arm": nf * len(P3_PROFILES),
                "a7_pass_rate": round(a7_pass_total / (nf * len(P3_PROFILES)), 6),
                "a5_pass_rate": round(a5_pass_total / (nf * len(P3_PROFILES)), 6),
                "theta": round(mf, 6),
                "theta_pp": round(100.0 * mf, 2),
                "se_clustered": round(sef, 6),
                "var_clustered": round(vf, 8),
                "ci95_wald": [round(mf - Z_975 * sef, 6), round(mf + Z_975 * sef, 6)],
                "ci95_wald_pp": [
                    round(100.0 * (mf - Z_975 * sef), 2),
                    round(100.0 * (mf + Z_975 * sef), 2),
                ],
                "per_model_theta": per_mod,
            }
        acc_out[conv_name] = {
            "per_family": per_fam,
            "random_effects": _six_family_random_effects(thetas, vars_f, is_log_gmr=False),
        }

    # 3b. Completion-token & Prompt-token GMR random-effects across all 6 families
    def _token_gmr_6fam(field: str) -> dict[str, Any]:
        per_fam: dict[str, Any] = {}
        log_means: list[float] = []
        log_vars: list[float] = []
        for fam in SIX_FAMILIES_ORDER:
            cids = sorted(
                set(all_six[fam]["qwen4"]["a7_active"].keys())
                & set(all_six[fam]["qwen4"]["a5_passive_ksys"].keys())
                & set(all_six[fam]["gemma4"]["a7_active"].keys())
                & set(all_six[fam]["gemma4"]["a5_passive_ksys"].keys())
            )
            cluster_l: list[float] = []
            per_mod_gmr: dict[str, float] = {}
            mod_logs: dict[str, list[float]] = {p: [] for p in P3_PROFILES}
            for c in cids:
                if any(
                    _is_transport_missing(all_six[fam][p][a][c])
                    for p in P3_PROFILES
                    for a in ("a7_active", "a5_passive_ksys")
                ):
                    continue
                vals = []
                ok = True
                for p in P3_PROFILES:
                    t7 = int(all_six[fam][p]["a7_active"][c].get(field) or 0)
                    t5 = int(all_six[fam][p]["a5_passive_ksys"][c].get(field) or 0)
                    if t7 <= 0 or t5 <= 0:
                        ok = False
                        break
                    lr = math.log(t7) - math.log(t5)
                    vals.append(lr)
                if not ok:
                    continue
                for p, lr in zip(P3_PROFILES, vals):
                    mod_logs[p].append(lr)
                cluster_l.append(sum(vals) / len(vals))
            for p in P3_PROFILES:
                per_mod_gmr[p] = round(math.exp(sum(mod_logs[p]) / len(mod_logs[p])), 4)
            nf = len(cluster_l)
            mf = sum(cluster_l) / nf
            vf = _sample_var(cluster_l) / nf
            sef = math.sqrt(vf)
            log_means.append(mf)
            log_vars.append(vf)
            per_fam[fam] = {
                "study": "stage6" if fam in STAGE6_FAMILIES else "p2b_confirmatory",
                "n_instances": nf,
                "log_gmr": round(mf, 6),
                "se_log_gmr": round(sef, 6),
                "var_log_gmr": round(vf, 8),
                "gmr": round(math.exp(mf), 4),
                "pct_change": round((math.exp(mf) - 1.0) * 100.0, 2),
                "gmr_ci95_wald": [
                    round(math.exp(mf - Z_975 * sef), 4),
                    round(math.exp(mf + Z_975 * sef), 4),
                ],
                "per_model_gmr": per_mod_gmr,
            }
        return {
            "field": field,
            "available_in_all_6_families": True,
            "per_family": per_fam,
            "random_effects": _six_family_random_effects(log_means, log_vars, is_log_gmr=True),
        }

    return {
        "families_order": list(SIX_FAMILIES_ORDER),
        "primary_convention": "strict_itt_in_budget",
        "accuracy_a7_minus_a5": acc_out,
        "completion_token_gmr_a7_over_a5": _token_gmr_6fam("completion_tokens"),
        "prompt_token_gmr_a7_over_a5": _token_gmr_6fam("prompt_tokens"),
        "stage6_n_h1_vs_n_h2_breakdown": build_stage6_n_h1_h2_breakdown(stage6_records),
    }


# ---------------------------------------------------------------------------
# Section 4 (Minor-3): tool_F vs text_F Break-Even k Bootstrap Uncertainty
# ---------------------------------------------------------------------------
def build_section_4_minor3_bootstrap(
    *,
    p3_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    p3_authoring_matrix: dict[str, Any],
    p3_desc_report: dict[str, Any],
    p3_public_manifest: dict[str, Any],
    B: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Deterministic stratified paired-instance bootstrap for tool_F vs text_F break-even k."""
    tools = p3_authoring_matrix["tool_artifacts_5signal_matrix"]
    f_entries = [r for r in tools if r["arm"] == "tool_F"]

    offline_costs: dict[str, dict[str, float]] = {}
    for scope_name, fams in (("pooled", P3_FAMILIES), ("R", ("R",)), ("N", ("N",)), ("S", ("S",))):
        sub = [r for r in f_entries if r["family"] in fams]
        comp = float(sum(int((r.get("authoring_tokens") or {}).get("completion_tokens") or 0) for r in sub))
        wall = round(sum(float(r.get("wall_seconds") or 0.0) for r in sub), 2)
        offline_costs[scope_name] = {"completion_tokens": comp, "wall_seconds": wall}

    # Cross-check pooled Frontier authoring totals against p3_descriptive_report.json["authoring_budget"]
    desc_fb = p3_desc_report["authoring_budget"]["frontier"]
    if int(offline_costs["pooled"]["completion_tokens"]) != int(desc_fb["authoring_completion_tokens"]):
        raise AssertionError("Frontier authoring_completion_tokens mismatch vs p3_descriptive_report.json")
    if abs(offline_costs["pooled"]["wall_seconds"] - float(desc_fb["total_wall_seconds"])) > 1e-2:
        raise AssertionError("Frontier total_wall_seconds mismatch vs p3_descriptive_report.json")

    def _run_dataset_bootstrap(exclude_n_h2: bool) -> dict[str, Any]:
        # Build strata keyed by (family, artifact_slot) containing per-instance 2-model tuples:
        #   (d_arch_sum, d_itt_sum, comp_saving_sum, wall_saving_sum)
        # where each sum is over the 2 models (qwen4 + gemma4) for that task instance.
        strata: dict[tuple[str, str], list[tuple[float, float, float, float]]] = {}
        fam_counts: dict[str, int] = {}
        for fam in P3_FAMILIES:
            cids = sorted(p3_records[fam]["qwen4"]["tool_F"].keys())
            kept = 0
            for cid in cids:
                q_tf = p3_records[fam]["qwen4"]["tool_F"][cid]
                if exclude_n_h2 and fam == "N" and str(q_tf.get("stratum") or "") == "h2":
                    continue
                kept += 1
                slot = str(q_tf.get("artifact_slot") or "art_0")
                d_arch = 0.0
                d_itt = 0.0
                d_comp = 0.0
                d_wall = 0.0
                for prof in P3_PROFILES:
                    tf = p3_records[fam][prof]["tool_F"][cid]
                    xf = p3_records[fam][prof]["text_F"][cid]
                    d_arch += (1.0 if _pass_under_convention(tf, strict_itt=False) else 0.0) - (
                        1.0 if _pass_under_convention(xf, strict_itt=False) else 0.0
                    )
                    d_itt += (1.0 if _pass_under_convention(tf, strict_itt=True) else 0.0) - (
                        1.0 if _pass_under_convention(xf, strict_itt=True) else 0.0
                    )
                    d_comp += float(xf.get("completion_tokens") or 0) - float(tf.get("completion_tokens") or 0)
                    d_wall += float(xf.get("seconds") or 0.0) - float(tf.get("seconds") or 0.0)
                strata.setdefault((fam, slot), []).append((d_arch, d_itt, d_comp, d_wall))
            fam_counts[fam] = kept

        total_tasks = sum(fam_counts.values())
        ordered_strata_keys = sorted(strata.keys())

        # Point estimates from original dataset
        fam_point: dict[str, tuple[float, float, float, float]] = {}
        for fam in P3_FAMILIES:
            items = [x for (f, _), lst in strata.items() if f == fam for x in lst]
            fam_point[fam] = (
                sum(x[0] for x in items),
                sum(x[1] for x in items),
                sum(x[2] for x in items),
                sum(x[3] for x in items),
            )

        # Deterministic paired-instance bootstrap stratified by (family, artifact_slot)
        rng = random.Random(seed)
        scopes = ("pooled", "N", "S", "R")
        boot_delta_arch_task: dict[str, list[float]] = {s: [] for s in scopes}
        boot_delta_itt_task: dict[str, list[float]] = {s: [] for s in scopes}
        boot_delta_arch_fam: dict[str, list[float]] = {s: [] for s in scopes}
        boot_delta_itt_fam: dict[str, list[float]] = {s: [] for s in scopes}
        boot_k_comp: dict[str, list[float]] = {s: [] for s in scopes}
        boot_k_wall: dict[str, list[float]] = {s: [] for s in scopes}

        n_models = float(len(P3_PROFILES))
        fam_list_by_fam: dict[str, list[list[tuple[float, float, float, float]]]] = {
            fam: [strata[(f, s)] for (f, s) in ordered_strata_keys if f == fam]
            for fam in P3_FAMILIES
        }

        for _ in range(B):
            fam_sums: dict[str, tuple[float, float, float, float]] = {}
            for fam in P3_FAMILIES:
                sa = 0.0
                si = 0.0
                sc = 0.0
                sw = 0.0
                for lst in fam_list_by_fam[fam]:
                    m_len = len(lst)
                    for _j in range(m_len):
                        a, i, c, w = lst[rng.randrange(m_len)]
                        sa += a
                        si += i
                        sc += c
                        sw += w
                fam_sums[fam] = (sa, si, sc, sw)

            for sc_name in scopes:
                fams = P3_FAMILIES if sc_name == "pooled" else (sc_name,)
                n_t = sum(fam_counts[f] for f in fams)
                denom_runs = n_models * n_t
                s_a = sum(fam_sums[f][0] for f in fams)
                s_i = sum(fam_sums[f][1] for f in fams)
                s_c = sum(fam_sums[f][2] for f in fams)
                s_w = sum(fam_sums[f][3] for f in fams)

                boot_delta_arch_task[sc_name].append(s_a / denom_runs)
                boot_delta_itt_task[sc_name].append(s_i / denom_runs)
                boot_delta_arch_fam[sc_name].append(
                    sum(fam_sums[f][0] / (n_models * fam_counts[f]) for f in fams) / len(fams)
                )
                boot_delta_itt_fam[sc_name].append(
                    sum(fam_sums[f][1] / (n_models * fam_counts[f]) for f in fams) / len(fams)
                )

                mean_sav_c = s_c / denom_runs
                mean_sav_w = s_w / denom_runs
                off_c = offline_costs[sc_name]["completion_tokens"]
                off_w = offline_costs[sc_name]["wall_seconds"]
                boot_k_comp[sc_name].append(
                    float(math.ceil(off_c / mean_sav_c)) if mean_sav_c > 0.0 else math.inf
                )
                boot_k_wall[sc_name].append(
                    float(math.ceil(off_w / mean_sav_w)) if mean_sav_w > 0.0 else math.inf
                )

        def _summarize_k(point_saving: float, off_cost: float, draws: list[float]) -> dict[str, Any]:
            point_k: int | None = int(math.ceil(off_cost / point_saving)) if point_saving > 0.0 else None
            sd = sorted(draws)
            q025 = _percentile(sd, 0.025)
            q50 = _percentile(sd, 0.5)
            q975 = _percentile(sd, 0.975)
            n_fin = sum(1 for x in sd if not math.isinf(x))
            return {
                "offline_cost": round(off_cost, 2),
                "point_per_task_saving": round(point_saving, 4),
                "point_k": point_k,
                "boot_median_k": None if math.isinf(q50) else int(round(q50)),
                "boot_ci95_percentile": [
                    None if math.isinf(q025) else int(round(q025)),
                    None if math.isinf(q975) else int(round(q975)),
                ],
                "ci95_upper_is_inf": bool(math.isinf(q975)),
                "p_positive_saving": round(n_fin / len(sd), 4),
            }

        def _summarize_acc(
            pt_task: float,
            pt_fam: float,
            draws_task: list[float],
            draws_fam: list[float],
        ) -> dict[str, Any]:
            st = sorted(draws_task)
            sf = sorted(draws_fam)
            return {
                "point_delta_task_wt": round(pt_task, 6),
                "point_delta_task_wt_pp": round(100.0 * pt_task, 2),
                "point_delta_family_wt": round(pt_fam, 6),
                "point_delta_family_wt_pp": round(100.0 * pt_fam, 2),
                "p_delta_ge_0_task_wt": round(sum(1 for x in st if x >= -1e-12) / len(st), 4),
                "p_delta_ge_neg7p5pp_task_wt": round(
                    sum(1 for x in st if x >= -0.075 - 1e-12) / len(st), 4
                ),
                "p_delta_ge_0_family_wt": round(sum(1 for x in sf if x >= -1e-12) / len(sf), 4),
                "p_delta_ge_neg7p5pp_family_wt": round(
                    sum(1 for x in sf if x >= -0.075 - 1e-12) / len(sf), 4
                ),
                "delta_task_wt_ci95_pp": [
                    round(100.0 * _percentile(st, 0.025), 2),
                    round(100.0 * _percentile(st, 0.975), 2),
                ],
                "delta_family_wt_ci95_pp": [
                    round(100.0 * _percentile(sf, 0.025), 2),
                    round(100.0 * _percentile(sf, 0.975), 2),
                ],
            }

        scopes_out: dict[str, Any] = {}
        for sc_name in scopes:
            fams = P3_FAMILIES if sc_name == "pooled" else (sc_name,)
            n_t = sum(fam_counts[f] for f in fams)
            denom_runs = n_models * n_t
            pt_arch_task = sum(fam_point[f][0] for f in fams) / denom_runs
            pt_itt_task = sum(fam_point[f][1] for f in fams) / denom_runs
            pt_arch_fam = sum(fam_point[f][0] / (n_models * fam_counts[f]) for f in fams) / len(fams)
            pt_itt_fam = sum(fam_point[f][1] / (n_models * fam_counts[f]) for f in fams) / len(fams)
            pt_sav_c = sum(fam_point[f][2] for f in fams) / denom_runs
            pt_sav_w = sum(fam_point[f][3] for f in fams) / denom_runs

            comp_k_res = _summarize_k(
                pt_sav_c, offline_costs[sc_name]["completion_tokens"], boot_k_comp[sc_name]
            )
            wall_k_res = _summarize_k(
                pt_sav_w, offline_costs[sc_name]["wall_seconds"], boot_k_wall[sc_name]
            )
            scopes_out[sc_name] = {
                "n_tasks": n_t,
                "n_model_task_runs_per_arm": int(denom_runs),
                "strict_itt_in_budget": {
                    "accuracy_gates": _summarize_acc(
                        pt_itt_task,
                        pt_itt_fam,
                        boot_delta_itt_task[sc_name],
                        boot_delta_itt_fam[sc_name],
                    ),
                    "completion_tokens_cost_only_k": comp_k_res,
                    "wall_seconds_cost_only_k": wall_k_res,
                },
                "archived_answer_only": {
                    "accuracy_gates": _summarize_acc(
                        pt_arch_task,
                        pt_arch_fam,
                        boot_delta_arch_task[sc_name],
                        boot_delta_arch_fam[sc_name],
                    ),
                    "completion_tokens_cost_only_k": comp_k_res,
                    "wall_seconds_cost_only_k": wall_k_res,
                },
            }

        return {
            "n_tasks_total": total_tasks,
            "family_task_counts": fam_counts,
            "strata_counts": {f"{f}:{s}": len(v) for (f, s), v in sorted(strata.items())},
            "scopes": scopes_out,
        }

    ds_all_120 = _run_dataset_bootstrap(exclude_n_h2=False)
    ds_excl_96 = _run_dataset_bootstrap(exclude_n_h2=True)

    # Verify exact point-estimate match against p3_public_manifest.json on all_120
    ref_be = p3_public_manifest["p3_breakeven_reuse_analysis"]["scopes"]
    for sc_name in ("pooled", "N", "S", "R"):
        ref_pair = ref_be[sc_name]["comparisons"]["tool_F_vs_text_F_conservative_full_frontier_premium"][
            "counterfactual_cost_only_ignoring_accuracy"
        ]
        got_c = ds_all_120["scopes"][sc_name]["strict_itt_in_budget"]["completion_tokens_cost_only_k"]["point_k"]
        got_w = ds_all_120["scopes"][sc_name]["strict_itt_in_budget"]["wall_seconds_cost_only_k"]["point_k"]
        if got_c != ref_pair["completion_tokens"]["breakeven_k"]:
            raise AssertionError(
                f"Minor-3 {sc_name} completion_tokens point k mismatch: {got_c} vs {ref_pair['completion_tokens']['breakeven_k']}"
            )
        if got_w != ref_pair["wall_seconds"]["breakeven_k"]:
            raise AssertionError(
                f"Minor-3 {sc_name} wall_seconds point k mismatch: {got_w} vs {ref_pair['wall_seconds']['breakeven_k']}"
            )

    return {
        "bootstrap_config": {
            "B": B,
            "seed": seed,
            "resampling_unit": "paired_task_instance_preserving_both_models_and_arms",
            "stratified_by": ["family", "artifact_slot"],
            "preserves_exact_design_counts": True,
        },
        "offline_frontier_costs_conservative_100pct": offline_costs,
        "all_120_point_match_vs_manifest_verified": True,
        "datasets": {
            "all_120": ds_all_120,
            "excl_n_h2_96": ds_excl_96,
        },
    }


# ---------------------------------------------------------------------------
# Section 5 (Minor-2): P2a Perturbation Replay Clarification
# ---------------------------------------------------------------------------
def build_section_5_minor2_p2a(p2a_replay: dict[str, Any]) -> dict[str, Any]:
    """Recompute P2a raw_input_only by model & a7_tf h3 6/57 vs 10/57 breakdown."""
    trajs = p2a_replay["trajectories"]
    if len(trajs) != 223:
        raise AssertionError(f"Expected 223 P2a caller trajectories, got {len(trajs)}")

    def _is_replayable(t: dict[str, Any]) -> bool:
        return not str(t.get("classification") or "").startswith("unreplayable")

    replayable = [t for t in trajs if _is_replayable(t)]
    if len(replayable) != 214:
        raise AssertionError(f"Expected 214 replayable P2a trajectories, got {len(replayable)}")

    by_model: dict[str, Any] = {}
    for mod in P3_PROFILES:
        m_all = [t for t in trajs if t["model"] == mod]
        m_rep = [t for t in m_all if _is_replayable(t)]
        raw_only = sum(1 for t in m_rep if t["classification"] == "raw_input_only")
        by_model[mod] = {
            "n_callers_v1_union_v2": len(m_all),
            "n_replayable": len(m_rep),
            "raw_input_only": raw_only,
            "raw_input_only_rate_of_replayable": round(raw_only / len(m_rep), 4),
            "raw_input_only_pct_of_replayable": round(100.0 * raw_only / len(m_rep), 2),
            "classification_counts": dict(sorted(Counter(t["classification"] for t in m_all).items())),
        }

    total_raw_only = sum(1 for t in replayable if t["classification"] == "raw_input_only")

    # a7_tf h3 breakdown
    h3_all = [t for t in trajs if t["arm"] == "a7_tf" and t["stratum"] == "h3"]
    h3_v1_rc0 = [t for t in h3_all if bool(t.get("v1_active_tool_rc0"))]
    h3_replayable = [t for t in h3_all if _is_replayable(t)]

    if len(h3_all) != 58 or len(h3_v1_rc0) != 57:
        raise AssertionError(
            f"Unexpected a7_tf h3 counts: v1_union_v2={len(h3_all)}, v1_rc0={len(h3_v1_rc0)}"
        )

    h3_pert_raw = sorted(
        f"{t['model']}:{t['case']}" for t in h3_v1_rc0 if t["classification"] == "raw_input_only"
    )
    h3_v1_raw_rows = [t for t in h3_v1_rc0 if bool(t.get("v1_read_raw_after_tool"))]
    h3_v1_raw_by_cls: dict[str, list[str]] = {}
    for t in h3_v1_raw_rows:
        h3_v1_raw_by_cls.setdefault(str(t["classification"]), []).append(f"{t['model']}:{t['case']}")
    h3_v1_raw_by_cls = {k: sorted(v) for k, v in sorted(h3_v1_raw_by_cls.items())}

    extra_v2_only = [
        {
            "model": t["model"],
            "case": t["case"],
            "v1_active_tool_rc0": bool(t.get("v1_active_tool_rc0")),
            "v1_read_raw_after_tool": bool(t.get("v1_read_raw_after_tool")),
            "classification": t["classification"],
        }
        for t in h3_all
        if not bool(t.get("v1_active_tool_rc0"))
    ]

    return {
        "overall_replayable_214": {
            "n_callers_v1_union_v2": len(trajs),
            "n_replayable": len(replayable),
            "raw_input_only": total_raw_only,
            "raw_input_only_rate_of_replayable": round(total_raw_only / len(replayable), 4),
            "raw_input_only_pct_of_replayable": round(100.0 * total_raw_only / len(replayable), 2),
            "classification_counts": dict(sorted(Counter(t["classification"] for t in trajs).items())),
            "by_model": by_model,
        },
        "a7_tf_h3_clarification": {
            "v1_active_tool_rc0_denominator_57": {
                "n_denominator": len(h3_v1_rc0),
                "perturbation_verified_raw_input_only": len(h3_pert_raw),
                "perturbation_verified_raw_input_only_pct": round(100.0 * len(h3_pert_raw) / len(h3_v1_rc0), 2),
                "perturbation_verified_raw_input_only_cases": h3_pert_raw,
                "v1_heuristic_read_raw_after_tool": len(h3_v1_raw_rows),
                "v1_heuristic_read_raw_after_tool_pct": round(100.0 * len(h3_v1_raw_rows) / len(h3_v1_rc0), 2),
                "v1_heuristic_decomposition_counts": {k: len(v) for k, v in h3_v1_raw_by_cls.items()},
                "v1_heuristic_decomposition_cases": h3_v1_raw_by_cls,
                "all_57_classification_counts": dict(
                    sorted(Counter(t["classification"] for t in h3_v1_rc0).items())
                ),
            },
            "v1_union_v2_denominator_58": {
                "n_denominator": len(h3_all),
                "perturbation_verified_raw_input_only": sum(
                    1 for t in h3_all if t["classification"] == "raw_input_only"
                ),
                "perturbation_verified_raw_input_only_pct": round(
                    100.0 * sum(1 for t in h3_all if t["classification"] == "raw_input_only") / len(h3_all),
                    2,
                ),
                "v1_heuristic_read_raw_after_tool": sum(
                    1 for t in h3_all if bool(t.get("v1_read_raw_after_tool"))
                ),
                "v1_heuristic_read_raw_after_tool_pct": round(
                    100.0 * sum(1 for t in h3_all if bool(t.get("v1_read_raw_after_tool"))) / len(h3_all),
                    2,
                ),
                "extra_v2_only_cases": extra_v2_only,
                "all_58_classification_counts": dict(
                    sorted(Counter(t["classification"] for t in h3_all).items())
                ),
            },
            "replayable_denominator_56": {
                "n_denominator": len(h3_replayable),
                "perturbation_verified_raw_input_only": sum(
                    1 for t in h3_replayable if t["classification"] == "raw_input_only"
                ),
                "perturbation_verified_raw_input_only_pct": round(
                    100.0
                    * sum(1 for t in h3_replayable if t["classification"] == "raw_input_only")
                    / len(h3_replayable),
                    2,
                ),
            },
        },
    }


# ---------------------------------------------------------------------------
# Input Loaders, Build & Clean-Checkout Verify Drivers
# ---------------------------------------------------------------------------
def load_tracked_inputs(repo_root: Path) -> dict[str, Any]:
    """Load ONLY tracked JSON files under `<repo_root>/results/` (zero `runs/` access)."""
    res_dir = repo_root / "results"
    p3_dir = res_dir / "rq2_p3"
    s6_dir = res_dir / "rq2_confirmatory"
    p2b_dir = res_dir / "rq2_p2b_confirmatory"
    p2a_dir = res_dir / "rq2_p2a"

    stage6_records: dict[str, dict[str, dict[str, dict[str, Any]]]] = {f: {} for f in STAGE6_FAMILIES}
    for prof in P3_PROFILES:
        for fam in STAGE6_FAMILIES:
            stage6_records[fam][prof] = json.loads(
                (s6_dir / prof / fam / "rq2_records.json").read_text(encoding="utf-8")
            )

    return {
        "p3_records": json.loads((p3_dir / "p3_public_records.json").read_text(encoding="utf-8")),
        "p3_desc_report": json.loads((p3_dir / "p3_descriptive_report.json").read_text(encoding="utf-8")),
        "p3_strict_itt_report": json.loads((p3_dir / "p3_report_strict_itt.json").read_text(encoding="utf-8")),
        "p3_inv_v2_summary": json.loads((p3_dir / "p3_invocation_v2_summary.json").read_text(encoding="utf-8")),
        "p3_authoring_matrix": json.loads(
            (p3_dir / "p3_self_authoring_matrix_final.json").read_text(encoding="utf-8")
        ),
        "p3_public_manifest": json.loads((p3_dir / "p3_public_manifest.json").read_text(encoding="utf-8")),
        "stage6_records": stage6_records,
        "p2b_records": json.loads(
            (p2b_dir / "p2b_confirmatory_public_records.json").read_text(encoding="utf-8")
        ),
        "p2a_replay": json.loads(
            (p2a_dir / "p2a_q2_1_perturbation_replay.json").read_text(encoding="utf-8")
        ),
    }


def build_report(
    *,
    repo_root: Path,
    runs_root: Path,
    B: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build complete `review_remediation_report.json` (uses `runs/rq2_p3_eval` only for M2 v2 scan)."""
    inp = load_tracked_inputs(repo_root)
    p3_eval_runs_root = runs_root / "rq2_p3_eval"
    if not p3_eval_runs_root.is_dir():
        raise FileNotFoundError(f"Missing P3 eval runs directory: {p3_eval_runs_root}")

    sec1 = build_section_1_m1(
        p3_records=inp["p3_records"],
        p3_desc_report=inp["p3_desc_report"],
        p3_strict_itt_report=inp["p3_strict_itt_report"],
        stage6_records=inp["stage6_records"],
    )
    sec2 = build_section_2_m2_from_runs(
        p3_eval_runs_root=p3_eval_runs_root,
        p3_records=inp["p3_records"],
        p3_inv_v2_summary=inp["p3_inv_v2_summary"],
        p3_authoring_matrix=inp["p3_authoring_matrix"],
    )
    sec3 = build_section_3_m5(
        stage6_records=inp["stage6_records"],
        p2b_records=inp["p2b_records"],
    )
    sec4 = build_section_4_minor3_bootstrap(
        p3_records=inp["p3_records"],
        p3_authoring_matrix=inp["p3_authoring_matrix"],
        p3_desc_report=inp["p3_desc_report"],
        p3_public_manifest=inp["p3_public_manifest"],
        B=B,
        seed=seed,
    )
    sec5 = build_section_5_minor2_p2a(inp["p2a_replay"])

    body = {
        "schema_version": SCHEMA_VERSION,
        "source_artifacts": {
            "p3_public_records": "results/rq2_p3/p3_public_records.json",
            "p3_descriptive_report": "results/rq2_p3/p3_descriptive_report.json",
            "p3_report_strict_itt": "results/rq2_p3/p3_report_strict_itt.json",
            "p3_invocation_v2_summary": "results/rq2_p3/p3_invocation_v2_summary.json",
            "p3_self_authoring_matrix_final": "results/rq2_p3/p3_self_authoring_matrix_final.json",
            "p3_public_manifest": "results/rq2_p3/p3_public_manifest.json",
            "stage6_records_glob": "results/rq2_confirmatory/{qwen4,gemma4}/{R,N,S}/rq2_records.json",
            "p2b_confirmatory_public_records": "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json",
            "p2a_q2_1_perturbation_replay": "results/rq2_p2a/p2a_q2_1_perturbation_replay.json",
        },
        "section_1_m1_p3_n_h2_sensitivity": sec1,
        "section_2_m2_self_compile_paired_control": sec2,
        "section_3_m5_six_family_random_effects": sec3,
        "section_4_minor3_breakeven_k_bootstrap": sec4,
        "section_5_minor2_p2a_perturbation_clarification": sec5,
    }
    report = finalize_report(body)
    hygiene = check_sanitized(report)
    if hygiene:
        raise RuntimeError("Sanitization check failed:\n  " + "\n  ".join(hygiene[:20]))
    return report


def verify_existing_report(repo_root: Path, report_path: Path | None = None) -> list[str]:
    """Deterministically verify all 5 sections strictly from tracked `results/` (ZERO `runs/` access)."""
    rpath = report_path if report_path is not None else (repo_root / DEFAULT_OUT_REL)
    errs: list[str] = []
    if not rpath.is_file():
        return [f"Report not found: {rpath}"]
    try:
        stored = json.loads(rpath.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON: {exc}"]

    if stored.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"Unexpected schema_version: {stored.get('schema_version')!r}")
    if not verify_report_sha256(stored):
        errs.append("report_sha256 verification failed")
    errs.extend(check_sanitized(stored))

    inp = load_tracked_inputs(repo_root)

    # Recompute Section 1, 3, 4, 5 purely from tracked results/, and Section 2 from stored 240-row table + tracked results/
    try:
        sec1_recomp = build_section_1_m1(
            p3_records=inp["p3_records"],
            p3_desc_report=inp["p3_desc_report"],
            p3_strict_itt_report=inp["p3_strict_itt_report"],
            stage6_records=inp["stage6_records"],
        )
        if sec1_recomp != stored.get("section_1_m1_p3_n_h2_sensitivity"):
            errs.append("Section 1 (M1) mismatch vs clean-checkout recomputation")
    except Exception as exc:
        errs.append(f"Section 1 (M1) recomputation error: {exc}")

    try:
        stored_rows = (stored.get("section_2_m2_self_compile_paired_control") or {}).get(
            "per_case_bucket_table"
        )
        if not isinstance(stored_rows, list):
            errs.append("Section 2 (M2) missing per_case_bucket_table list")
        else:
            sec2_recomp = summarize_m2_from_case_table(
                stored_rows,
                p3_records=inp["p3_records"],
                p3_inv_v2_summary=inp["p3_inv_v2_summary"],
                p3_authoring_matrix=inp["p3_authoring_matrix"],
            )
            if sec2_recomp != stored.get("section_2_m2_self_compile_paired_control"):
                errs.append("Section 2 (M2) mismatch vs clean-checkout recomputation")
    except Exception as exc:
        errs.append(f"Section 2 (M2) verification error: {exc}")

    try:
        sec3_recomp = build_section_3_m5(
            stage6_records=inp["stage6_records"],
            p2b_records=inp["p2b_records"],
        )
        if sec3_recomp != stored.get("section_3_m5_six_family_random_effects"):
            errs.append("Section 3 (M5) mismatch vs clean-checkout recomputation")
    except Exception as exc:
        errs.append(f"Section 3 (M5) recomputation error: {exc}")

    try:
        cfg = (stored.get("section_4_minor3_breakeven_k_bootstrap") or {}).get("bootstrap_config") or {}
        sec4_recomp = build_section_4_minor3_bootstrap(
            p3_records=inp["p3_records"],
            p3_authoring_matrix=inp["p3_authoring_matrix"],
            p3_desc_report=inp["p3_desc_report"],
            p3_public_manifest=inp["p3_public_manifest"],
            B=int(cfg.get("B", BOOTSTRAP_B)),
            seed=int(cfg.get("seed", BOOTSTRAP_SEED)),
        )
        if sec4_recomp != stored.get("section_4_minor3_breakeven_k_bootstrap"):
            errs.append("Section 4 (Minor-3) mismatch vs clean-checkout recomputation")
    except Exception as exc:
        errs.append(f"Section 4 (Minor-3) recomputation error: {exc}")

    try:
        sec5_recomp = build_section_5_minor2_p2a(inp["p2a_replay"])
        if sec5_recomp != stored.get("section_5_minor2_p2a_perturbation_clarification"):
            errs.append("Section 5 (Minor-2) mismatch vs clean-checkout recomputation")
    except Exception as exc:
        errs.append(f"Section 5 (Minor-2) recomputation error: {exc}")

    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or verify zero-compute review remediation report (M1, M2, M5, Minor-3, Minor-2)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root containing tracked results/ directory.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Read-only path to untracked runs/ directory (required only in build mode).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output report JSON path (default: <repo-root>/results/review_remediation_report.json).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify committed report strictly from tracked results/ with ZERO runs/ dependency.",
    )
    parser.add_argument(
        "--bootstrap-b",
        type=int,
        default=BOOTSTRAP_B,
        help=f"Number of paired-instance bootstrap replicates (default: {BOOTSTRAP_B}).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help=f"Seed for deterministic bootstrap (default: {BOOTSTRAP_SEED}).",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_path = args.out.resolve() if args.out is not None else (repo_root / DEFAULT_OUT_REL)

    if args.verify_only:
        errs = verify_existing_report(repo_root, out_path)
        if errs:
            print("FAIL:", "\n".join(errs), file=sys.stderr)
            return 1
        print(f"PASS: verified {out_path} cleanly against tracked results/ (zero runs/ dependency)")
        return 0

    runs_root = args.runs_root.resolve() if args.runs_root is not None else (repo_root / "runs")
    report = build_report(
        repo_root=repo_root,
        runs_root=runs_root,
        B=args.bootstrap_b,
        seed=args.bootstrap_seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "schema_version": report["schema_version"],
                "out": str(out_path.relative_to(repo_root))
                if out_path.is_relative_to(repo_root)
                else out_path.name,
                "report_sha256": report["report_sha256"],
                "m1_all_120_repro": report["section_1_m1_p3_n_h2_sensitivity"]["all_120_reproduction_check"],
                "m2_bucket_counts": report["section_2_m2_self_compile_paired_control"]["bucket_counts"],
                "m5_acc_strict_itt_re": report["section_3_m5_six_family_random_effects"]["accuracy_a7_minus_a5"][
                    "strict_itt_in_budget"
                ]["random_effects"]["unweighted_t5"],
                "minor3_all120_pooled_comp_k": report["section_4_minor3_breakeven_k_bootstrap"]["datasets"][
                    "all_120"
                ]["scopes"]["pooled"]["strict_itt_in_budget"]["completion_tokens_cost_only_k"],
                "minor2_p2a_h3_57": report["section_5_minor2_p2a_perturbation_clarification"][
                    "a7_tf_h3_clarification"
                ]["v1_active_tool_rc0_denominator_57"]["v1_heuristic_decomposition_counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

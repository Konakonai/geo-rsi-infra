"""Frozen Confirmatory RQ2 Statistical Analyzer & Pilot Gate Evaluator (`analyze_rq2_confirmatory.py`).

Implements the pre-registered confirmatory RQ2 statistical plan (`docs/gemini-review/03-rq2-prereg.md`
§5.1–5.3 & `docs/gemini-review/review.md` #4/#10):

  1. **Equal-Weight 6-Cell Instance-Clustered Wald Estimator**:
     For cells c = (family f ∈ {R, N, S}, model m ∈ {m1, m2}), paired difference
     `D_{i,c} = Y_{i,c}(A) - Y_{i,c}(B)`:
       - Within each family f, average paired differences across models per instance i:
         `d_bar_{f,i} = mean_m D_{i,(f,m)}`
       - Overall equal-weight point estimate: `theta = (1/F) * sum_f mean_i(d_bar_{f,i})`
       - Instance-clustered SE (automatically absorbs within-instance cross-model correlation):
         `SE(theta) = (1/F) * sqrt(sum_f s_f^2 / N_f)`
  2. **Confirmatory Hypotheses (One-Sided Directional)**:
     - **H1 (sole primary)**: `a7` vs `a5` pass-rate non-inferiority (`theta_75 > -delta`, `delta = 7.5 pp`).
       *Assay sensitivity guard (M2)*: H1 non-inferiority is interpreted ONLY if confirmatory H3 rejects!
       *CPMP superiority switch*: If H1 rejects AND CI lower bound at H1's rejected local alpha > 0,
       declare superiority without extra alpha penalty.
       *Sensitivity analyses*: CI at `delta = 5.0 pp` AND Pigeot et al. (2003) 3-arm retention ratio
       `rho = (a7 - a4) / (a5 - a4)` with instance-clustered bootstrap 95% CI.
     - **H2 (gated strictly after H1)**: `a7 / a5` geometric-mean ratio of `completion_tokens` < 1
       (`theta_L = mean(log(tok_a7) - log(tok_a5)) < 0`). `H1 ∧ H2` establishes Pareto dominance.
     - **H3 (manipulation check)**: Knowledge effect `a5 - a4 > 0`.
     - **H4 (channel mechanism)**: Executable vs same-channel stdout prose `a7 - a6 > 0`.
  3. **Bretz et al. (2009) Graphical Weighted Holm Multiple Testing Procedure**:
     - Initial weights: `w = {H1: 0.5, H2: 0.0, H3: 0.2, H4: 0.3}`
     - Transition matrix `G`:
         H1 -> H2 (1.0)
         H2 -> H3 (0.5), H4 (0.5)
         H3 -> H1 (0.5), H4 (0.5)
         H4 -> H1 (0.5), H3 (0.5)
     - Default one-sided total alpha = `0.025` (Plan A, equivalent to two-sided `0.05`);
       configurable via `--alpha-onesided` (e.g., `0.0125` under Plan B if split 0.025/0.025).
  4. **Pilot Gate Evaluator (G1–G5, `16 instances/family × 4 arms × 2 models`)**:
     - G1: per-model `a1 ∈ [0.10, 0.65]` and `a5 ∈ [0.25, 0.85]`
     - G2: pooled across models, `a1` failures falling in knowledge traps >= 50%
     - G3: `a7` active-tool invocation rate >= 70% AND exit-code-0 success >= 95%
     - G4: pooled `a5 - a4 >= +10 pp` (point estimate)
     - G5: unmatched failure fraction <= 40%
  5. **FPS (First Passing Step) & Regression Rate Helper**:
     Computes FPS from `answer_snapshots.jsonl` + `hidden/truth.json` without touching runner logic.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.score import score_answer  # noqa: E402

DEFAULT_WEIGHTS: dict[str, float] = {"H1": 0.5, "H2": 0.0, "H3": 0.2, "H4": 0.3}
DEFAULT_TRANSITIONS: dict[str, dict[str, float]] = {
    "H1": {"H2": 1.0},
    "H2": {"H3": 0.5, "H4": 0.5},
    "H3": {"H1": 0.5, "H4": 0.5},
    "H4": {"H1": 0.5, "H3": 0.5},
}


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _norm_isf(p: float) -> float:
    """Inverse standard normal survival function (Acklam rational approximation, accurate < 1e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    q = 1.0 - p
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if q < plow:
        r = math.sqrt(-2.0 * math.log(q))
        return (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0)
    if q <= phigh:
        r = q - 0.5
        s = r * r
        return (((((a[0] * s + a[1]) * s + a[2]) * s + a[3]) * s + a[4]) * s + a[5]) * r / (((((b[0] * s + b[1]) * s + b[2]) * s + b[3]) * s + b[4]) * s + 1.0)
    r = math.sqrt(-2.0 * math.log(1.0 - q))
    return -(((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0)


def bretz_graphical_holm(
    p_values: dict[str, float],
    *,
    alpha: float = 0.025,
    weights: dict[str, float] | None = None,
    transitions: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Exact sequential rejection algorithm of Bretz, Maurer, Brannath, Posch (2009)."""
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    g: dict[str, dict[str, float]] = {
        h: dict((DEFAULT_TRANSITIONS if transitions is None else transitions).get(h, {}))
        for h in w
    }
    remaining = set(w.keys())
    rejected: list[str] = []
    steps: list[dict[str, Any]] = []
    rejected_local_alpha: dict[str, float] = {}

    while remaining:
        # Find rejectable hypothesis with smallest adjusted ratio p_i / w_i
        best_h = None
        best_ratio = float("inf")
        for h in sorted(remaining):
            wh = w[h]
            if wh <= 0.0:
                continue
            local_a = alpha * wh
            ph = p_values[h]
            if ph <= local_a + 1e-15:
                ratio = ph / wh
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_h = h
        if best_h is None:
            break

        # Reject best_h and propagate weights & graph edges per Bretz et al. (2009) Algorithm 1
        local_a = alpha * w[best_h]
        rejected.append(best_h)
        rejected_local_alpha[best_h] = round(local_a, 8)
        remaining.remove(best_h)

        w_rej = w[best_h]
        w[best_h] = 0.0
        for j in remaining:
            w[j] += w_rej * g[best_h].get(j, 0.0)

        new_g: dict[str, dict[str, float]] = {h: {} for h in remaining}
        for i in remaining:
            g_ib = g[i].get(best_h, 0.0)
            g_bi = g[best_h].get(i, 0.0)
            denom = 1.0 - g_ib * g_bi
            for j in remaining:
                if i == j:
                    continue
                g_ij = g[i].get(j, 0.0)
                g_bj = g[best_h].get(j, 0.0)
                val = (g_ij + g_ib * g_bj) / denom if denom > 1e-12 else 0.0
                if val > 1e-12:
                    new_g[i][j] = val
        g = new_g
        steps.append({
            "rejected": best_h,
            "p_value": round(p_values[best_h], 6),
            "local_alpha": round(local_a, 6),
            "updated_weights": {k: round(w[k], 6) for k in sorted(remaining)},
        })

    return {
        "alpha_total": alpha,
        "rejected": rejected,
        "rejected_set": {h: (h in rejected) for h in sorted(DEFAULT_WEIGHTS if weights is None else weights)},
        "rejected_local_alpha": rejected_local_alpha,
        "steps": steps,
    }


def clustered_wald_from_cells(
    cell_diffs: dict[tuple[str, str], dict[str, float]],
    *,
    margin: float = 0.0,
    direction: str = "greater",
    ci_alpha_onesided: float = 0.025,
) -> dict[str, Any]:
    """Instance-clustered equal-weight Wald estimator across (family, model) cells.

    `cell_diffs[(family, model)][instance_id] = D_{i, (f,m)}`.
    direction == 'greater': H1: theta + margin > 0 (e.g. NI with margin=+0.075, or superiority with margin=0).
    direction == 'less':    H1: theta < 0 (e.g. H2 log completion-token ratio).
    """
    families = sorted({f for f, _ in cell_diffs})
    models = sorted({m for _, m in cell_diffs})
    F = len(families)
    if F == 0:
        raise ValueError("No cells provided")

    fam_means: dict[str, float] = {}
    fam_vars: dict[str, float] = {}
    fam_ns: dict[str, int] = {}
    fam_cluster_vals: dict[str, list[float]] = {}
    cell_means: dict[str, float] = {}

    for f in families:
        f_models = [m for m in models if (f, m) in cell_diffs]
        common_ids = sorted(set.intersection(*(set(cell_diffs[(f, m)].keys()) for m in f_models)))
        if len(common_ids) < 2:
            raise ValueError(f"Family {f!r} has < 2 complete paired instances across models {f_models}")
        for m in f_models:
            vals = [cell_diffs[(f, m)][i] for i in common_ids]
            cell_means[f"{f}:{m}"] = round(sum(vals) / len(vals), 5)
        # Instance-level cluster average across models in family f
        cluster_d = [
            sum(cell_diffs[(f, m)][i] for m in f_models) / len(f_models)
            for i in common_ids
        ]
        nf = len(cluster_d)
        mf = sum(cluster_d) / nf
        vf = sum((x - mf) ** 2 for x in cluster_d) / (nf - 1)
        fam_means[f] = mf
        fam_vars[f] = vf
        fam_ns[f] = nf
        fam_cluster_vals[f] = cluster_d

    theta = sum(fam_means.values()) / F
    se = math.sqrt(sum(fam_vars[f] / fam_ns[f] for f in families)) / F

    if se <= 1e-12:
        z_stat = None
        p_val = None
    elif direction == "greater":
        z_stat = (theta + margin) / se
        p_val = _norm_sf(z_stat)
    elif direction == "less":
        z_stat = -(theta - margin) / se
        p_val = _norm_sf(z_stat)
    else:
        raise ValueError(f"Invalid direction: {direction!r}")

    z_crit = _norm_isf(ci_alpha_onesided)
    ci_lo = theta - z_crit * se
    ci_hi = theta + z_crit * se

    return {
        "n_families": F,
        "n_models": len(models),
        "n_instances_by_family": fam_ns,
        "theta": round(theta, 6),
        "se": round(se, 6),
        "margin": margin,
        "z": round(z_stat, 4) if z_stat is not None else None,
        "p_onesided": round(p_val, 8) if p_val is not None else None,
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "cell_means": cell_means,
        "family_means": {f: round(v, 5) for f, v in fam_means.items()},
        "_fam_clusters": fam_cluster_vals,
    }


def pigeot_retention_ci(
    diff_74: dict[tuple[str, str], dict[str, float]],
    diff_54: dict[tuple[str, str], dict[str, float]],
    *,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Pigeot et al. (2003) 3-arm retention ratio rho = (a7 - a4) / (a5 - a4) with clustered bootstrap CI."""
    w74 = clustered_wald_from_cells(diff_74)
    w54 = clustered_wald_from_cells(diff_54)
    denom = w54["theta"]
    rho = (w74["theta"] / denom) if abs(denom) > 1e-9 else None

    families = sorted(w74["_fam_clusters"].keys())
    rng = random.Random(seed)
    boot_rhos: list[float] = []
    for _ in range(n_boot):
        s74 = 0.0
        s54 = 0.0
        for f in families:
            c74 = w74["_fam_clusters"][f]
            c54 = w54["_fam_clusters"][f]
            n = len(c74)
            idxs = [rng.randrange(n) for _ in range(n)]
            s74 += sum(c74[k] for k in idxs) / n
            s54 += sum(c54[k] for k in idxs) / n
        if s54 > 1e-6:
            boot_rhos.append(s74 / s54)
    boot_rhos.sort()
    ci = (
        [round(boot_rhos[int(0.025 * len(boot_rhos))], 4), round(boot_rhos[int(0.975 * len(boot_rhos))], 4)]
        if len(boot_rhos) >= 100
        else None
    )
    return {
        "theta_a7_minus_a4": w74["theta"],
        "theta_a5_minus_a4": w54["theta"],
        "retention_ratio": round(rho, 4) if rho is not None else None,
        "retention_ci95": ci,
        "retains_ge_50pct": bool(ci is not None and ci[0] >= 0.50),
    }


def analyze_confirmatory_rq2(
    cell_records: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    *,
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    sensitivity_ni_margin: float = 0.05,
) -> dict[str, Any]:
    """Run full confirmatory graphical weighted Holm analysis across all (family, model) cells.

    `cell_records[(family, model)][arm][instance_id] = record_dict` containing at least
    `pass` (bool) and `completion_tokens` (int >= 1).
    """
    d_75: dict[tuple[str, str], dict[str, float]] = {}
    d_54: dict[tuple[str, str], dict[str, float]] = {}
    d_76: dict[tuple[str, str], dict[str, float]] = {}
    d_74: dict[tuple[str, str], dict[str, float]] = {}
    d_logtok_75: dict[tuple[str, str], dict[str, float]] = {}

    for cell, arm_map in cell_records.items():
        # Support both short ('a4'..'a7') and full ('a4_passive'..'a7_active' / 'a4_tool'..'a7_active_calib_tool') arm keys
        def _pick(prefix: str) -> dict[str, dict[str, Any]]:
            for k in arm_map:
                if k == prefix or k.startswith(prefix + "_"):
                    return arm_map[k]
            raise KeyError(f"Cell {cell} missing arm matching prefix {prefix!r}; keys={list(arm_map)}")

        r4, r5, r6, r7 = _pick("a4"), _pick("a5"), _pick("a6"), _pick("a7")
        ids = sorted(set(r4) & set(r5) & set(r6) & set(r7))
        d_75[cell] = {i: (1.0 if r7[i]["pass"] else 0.0) - (1.0 if r5[i]["pass"] else 0.0) for i in ids}
        d_54[cell] = {i: (1.0 if r5[i]["pass"] else 0.0) - (1.0 if r4[i]["pass"] else 0.0) for i in ids}
        d_76[cell] = {i: (1.0 if r7[i]["pass"] else 0.0) - (1.0 if r6[i]["pass"] else 0.0) for i in ids}
        d_74[cell] = {i: (1.0 if r7[i]["pass"] else 0.0) - (1.0 if r4[i]["pass"] else 0.0) for i in ids}
        d_logtok_75[cell] = {
            i: math.log(max(int(r7[i].get("completion_tokens", 1)), 1))
            - math.log(max(int(r5[i].get("completion_tokens", 1)), 1))
            for i in ids
        }

    res_h1 = clustered_wald_from_cells(d_75, margin=ni_margin, direction="greater")
    res_h1_sens5 = clustered_wald_from_cells(d_75, margin=sensitivity_ni_margin, direction="greater")
    res_h2 = clustered_wald_from_cells(d_logtok_75, margin=0.0, direction="less")
    res_h3 = clustered_wald_from_cells(d_54, margin=0.0, direction="greater")
    res_h4 = clustered_wald_from_cells(d_76, margin=0.0, direction="greater")

    p_map = {
        "H1": res_h1["p_onesided"] if res_h1["p_onesided"] is not None else 1.0,
        "H2": res_h2["p_onesided"] if res_h2["p_onesided"] is not None else 1.0,
        "H3": res_h3["p_onesided"] if res_h3["p_onesided"] is not None else 1.0,
        "H4": res_h4["p_onesided"] if res_h4["p_onesided"] is not None else 1.0,
    }
    holm = bretz_graphical_holm(p_map, alpha=alpha_onesided)

    # Assay sensitivity guard (M2): interpret H1 ONLY if H3 rejects!
    h3_rej = holm["rejected_set"]["H3"]
    h1_rej = holm["rejected_set"]["H1"] and h3_rej
    h2_rej = holm["rejected_set"]["H2"] and h1_rej
    h4_rej = holm["rejected_set"]["H4"]

    # CPMP superiority switch: if H1 rejects, check CI lower bound at H1's rejected local alpha > 0
    h1_superiority = False
    if h1_rej and res_h1["se"] > 0:
        loc_a = holm["rejected_local_alpha"]["H1"]
        lb = res_h1["theta"] - _norm_isf(loc_a) * res_h1["se"]
        h1_superiority = lb > 0.0

    # Pigeot (2003) 3-arm retention ratio sensitivity
    pigeot = pigeot_retention_ci(d_74, d_54)

    # Strip internal bootstrap cluster arrays before serializing
    for blk in (res_h1, res_h1_sens5, res_h2, res_h3, res_h4):
        blk.pop("_fam_clusters", None)

    res_h2["geom_mean_ratio"] = round(math.exp(res_h2["theta"]), 4)
    res_h2["geom_mean_ratio_ci95"] = [round(math.exp(res_h2["ci95"][0]), 4), round(math.exp(res_h2["ci95"][1]), 4)]

    return {
        "alpha_onesided": alpha_onesided,
        "ni_margin": ni_margin,
        "graphical_holm": holm,
        "decisions": {
            "H3_knowledge_manipulation": h3_rej,
            "H1_non_inferiority_guarded_by_H3": h1_rej,
            "H1_cpmp_superiority_switch": h1_superiority,
            "H2_completion_tokens_less": h2_rej,
            "pareto_dominance_H1_and_H2": h1_rej and h2_rej,
            "H4_executable_over_stdout_prose": h4_rej,
        },
        "endpoints": {
            "H1_a7_vs_a5_ni_7p5pp": res_h1,
            "H1_sensitivity_ni_5p0pp": res_h1_sens5,
            "H2_a7_vs_a5_log_completion_tokens": res_h2,
            "H3_a5_vs_a4_knowledge": res_h3,
            "H4_a7_vs_a6_channel": res_h4,
        },
        "pigeot_3arm_retention": pigeot,
    }


def evaluate_pilot_gates(
    family: str,
    model_records: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    """Evaluate pre-registered RQ2 pilot gates G1–G5 for a single family across 2 models (16 instances each)."""
    g1_ok = True
    g1_details: dict[str, Any] = {}
    a1_fails = 0
    a1_ktraps = 0
    a7_total = 0
    a7_invoked = 0
    a7_rc0 = 0
    all_fails = 0
    all_unmatched = 0
    d54_vals: list[float] = []

    for model, arm_map in model_records.items():
        def _pick(prefix: str) -> dict[str, dict[str, Any]]:
            for k in arm_map:
                if k == prefix or k.startswith(prefix + "_"):
                    return arm_map[k]
            raise KeyError(f"Model {model} missing arm {prefix!r}")

        r1, r4, r5, r7 = _pick("a1"), _pick("a4"), _pick("a5"), _pick("a7")
        ids = sorted(set(r1) & set(r4) & set(r5) & set(r7))
        n = max(len(ids), 1)
        p1 = sum(1 for i in ids if r1[i]["pass"]) / n
        p5 = sum(1 for i in ids if r5[i]["pass"]) / n
        m_ok = (0.10 <= p1 <= 0.65) and (0.25 <= p5 <= 0.85)
        g1_ok = g1_ok and m_ok
        g1_details[model] = {"n": len(ids), "a1_pass": round(p1, 4), "a5_pass": round(p5, 4), "ok": m_ok}

        for i in ids:
            d54_vals.append((1.0 if r5[i]["pass"] else 0.0) - (1.0 if r4[i]["pass"] else 0.0))
            if not r1[i]["pass"]:
                a1_fails += 1
                if r1[i].get("diagnosis_state") == "trap":
                    a1_ktraps += 1
            a7_total += 1
            if r7[i].get("invoked_active_tool") or r7[i].get("invoked_active_calib"):
                a7_invoked += 1
                if r7[i].get("active_tool_rc0", True):
                    a7_rc0 += 1
            for rm in (r1, r4, r5, r7):
                if not rm[i]["pass"]:
                    all_fails += 1
                    if rm[i].get("diagnosis_state") == "unmatched":
                        all_unmatched += 1

    ktrap_frac = a1_ktraps / max(a1_fails, 1)
    inv_rate = a7_invoked / max(a7_total, 1)
    rc0_rate = a7_rc0 / max(a7_invoked, 1) if a7_invoked else 0.0
    d54_mean = sum(d54_vals) / max(len(d54_vals), 1)
    unm_frac = all_unmatched / max(all_fails, 1)

    gates = {
        "G1_range_a1_a5": g1_ok,
        "G2_knowledge_traps_ge_50pct": ktrap_frac >= 0.50,
        "G3_active_tool_use_70_rc0_95": (inv_rate >= 0.70) and (rc0_rate >= 0.95),
        "G4_knowledge_effect_ge_10pp": d54_mean >= 0.10,
        "G5_unmatched_le_40pct": unm_frac <= 0.40,
    }
    return {
        "family": family,
        "all_gates_pass": all(gates.values()),
        "gates": gates,
        "metrics": {
            "g1_by_model": g1_details,
            "a1_knowledge_trap_frac": round(ktrap_frac, 4),
            "a7_invoke_rate": round(inv_rate, 4),
            "a7_rc0_given_invoke": round(rc0_rate, 4),
            "pooled_a5_minus_a4": round(d54_mean, 4),
            "unmatched_fail_frac": round(unm_frac, 4),
        },
    }


def compute_fps_from_snapshots(attempt_dir: Path, truth: dict[str, Any]) -> dict[str, Any]:
    """Compute First Passing Step (FPS) and regression flag from `answer_snapshots.jsonl`."""
    sp = attempt_dir / "answer_snapshots.jsonl"
    if not sp.exists():
        return {"fps": None, "regressed": False, "n_snapshots": 0}
    first_pass: int | None = None
    last_pass = False
    n_snap = 0
    for line in sp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        n_snap += 1
        try:
            ans = json.loads(rec["content"])
            ok = isinstance(ans, dict) and score_answer(truth, ans)["pass"]
        except (ValueError, TypeError):
            ok = False
        if ok and first_pass is None:
            first_pass = int(rec["step"])
        last_pass = ok
    return {
        "fps": first_pass,
        "regressed": bool(first_pass is not None and not last_pass),
        "n_snapshots": n_snap,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Confirmatory RQ2 Graphical Weighted Holm Analyzer")
    ap.add_argument(
        "--cell",
        action="append",
        required=True,
        help="Cell specification as FAMILY:MODEL:PATH_TO_RQ2_RECORDS_JSON (repeatable)",
    )
    ap.add_argument("--alpha-onesided", type=float, default=0.025, help="Total one-sided alpha (0.025 Plan A, 0.0125 Plan B)")
    ap.add_argument("--ni-margin", type=float, default=0.075)
    ap.add_argument("--pilot-gates", action="store_true", help="Evaluate G1-G5 pilot gates per family instead of confirmatory Holm")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    for spec in args.cell:
        fam, mod, pstr = spec.split(":", 2)
        cells[(fam, mod)] = json.loads(Path(pstr).read_text(encoding="utf-8"))

    if args.pilot_gates:
        by_fam: dict[str, dict[str, Any]] = {}
        for f in sorted({f for f, _ in cells}):
            by_fam[f] = evaluate_pilot_gates(f, {m: cells[(f, m)] for ff, m in cells if ff == f})
        report: Any = {"mode": "pilot_gates", "by_family": by_fam}
    else:
        report = analyze_confirmatory_rq2(cells, alpha_onesided=args.alpha_onesided, ni_margin=args.ni_margin)

    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

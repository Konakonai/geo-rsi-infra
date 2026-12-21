#!/usr/bin/env python3
"""Stage 6 PREREG_V1 §4.4(5) Appendix Robustness Statistics & Exploratory Decompositions (A6).

Computes all four `docs/PREREG_V1.md` §4.4 item 5 appendix robustness analyses under BOTH:
  - `archived_answer_only` (matching `results/rq2_confirmatory/confirmatory_report.json`), and
  - `strict_itt_in_budget` (matching `results/rq2_confirmatory/confirmatory_report_strict_itt.json`):

  (5a) 20,000-draw family-stratified instance-clustered BCa bootstrap (`seed=20261222`) +
       percentile 95% CIs for `H1`, `H2` (log & GMR), `H3`, `H4`.
  (5b) Exact nested 2D Gauss-Hermite (`n_gh=15`) logistic GLMM
       `logit(pass) ~ arm * family * model + (1|instance) + (1|instance:model)` +
       marginal g-computation (`H1`, `H3`, `H4`), reporting BOTH:
         1. Primary Bounded-MLE fit (`eta in [-18, 18]`, `sigma in [0, 10]`, explicit
            `separated_cells: ["S:gemma4:a4_passive"]`, free-interior observed Fisher
            delta-method SEs + 500-draw instance-cluster bootstrap SE cross-check), and
         2. Weakly penalized sensitivity fit (Firth/Jeffreys-scale `+0.5/+0.5` log-prior,
            strictly interior full 26x26 positive-definite Hessian).
  (5c) Per-cell (6 cells x 3 contrasts = 18 tables) exact McNemar two-sided & one-sided
       p-values + Newcombe (1998) Method 10 paired Wilson score 95% CIs.
  (5d) Stratified paired Wilcoxon signed-rank test + two-sample stratified van Elteren (1960)
       rank-sum test + Hodges-Lehmann estimator & exact distribution-free 95% CI (both
       log-token GMR scale and raw-token shift scale) for `H2` `completion_tokens` (`a7` vs `a5`).

Also computes two explicitly labeled `exploratory_post_hoc` sections (`RESEARCH_REVIEW.md`
Fig. 1 & §4):
  - `efficiency_and_per_turn_decomposition`: Stage 6 (`R/N/S`, 600 pairs) & P2b (`P/F/H`, 300 pairs)
    `completion_tokens`, `seconds`, and `llm_turns` GMRs + per-turn `reasoning_tokens` vs
    `non_reasoning_tokens` and `tool_exec.command` char/line decomposition from `log.jsonl`.
  - `p3_breakeven_reuse_specification`: pure-stdlib `compute_breakeven_reuse_k(...)` arithmetic
    break-even helper + interim offline numerator totals pre-populated from
    `results/rq2_p3_self_authoring_matrix_interim.json`.

Design invariant:
  - Top-level imports are 100% pure Python stdlib (+ pure-stdlib repo helpers), so
    `--verify-existing` and unit tests run cleanly on plain host `python3 -B` with ZERO
    `numpy`/`scipy` and ZERO `runs/` directory.
  - Heavy numerical routines (`--compute`) import `numpy`/`scipy` lazily and execute inside
    offline OCI (`podman run --rm --network=none localhost/geo-rsi-sandbox:v1`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import (  # noqa: E402
    ITT_FAIL_TERMINATIONS,
    TRANSPORT_MISSING_TERMINATIONS,
    _norm_isf,
    _norm_sf,
    clustered_wald_from_cells,
)

SCHEMA_VERSION = "stage6-appendix-robustness-v1"
DEFAULT_OUTPUT_REL = "results/rq2_confirmatory/appendix_robustness_report.json"

STAGE6_FAMILIES: tuple[str, ...] = ("R", "N", "S")
P2B_FAMILIES: tuple[str, ...] = ("P", "F", "H")
PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
STAGE6_CORE_ARMS: tuple[str, ...] = (
    "a4_passive",
    "a5_passive_ksys",
    "a6_passive_kstdout",
    "a7_active",
)
CONVENTIONS: tuple[str, ...] = ("archived_answer_only", "strict_itt_in_budget")

BINARY_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("H1", "a7_active", "a5_passive_ksys"),
    ("H3", "a5_passive_ksys", "a4_passive"),
    ("H4", "a7_active", "a6_passive_kstdout"),
)

DEFAULT_BCA_DRAWS = 20000
DEFAULT_GLMM_BOOT_DRAWS = 500
DEFAULT_SEED = 20261222
DEFAULT_N_GH = 15
DEFAULT_ETA_BOUND = 18.0
DEFAULT_SIGMA_BOUND = 10.0

FORBIDDEN_HOST_PATH_PATTERNS: tuple[str, ...] = (
    "/home/",
    "/tmp/",
    "/var/",
    "/nix/store/",
    "/live_runs/",
    "/Users/",
)
FORBIDDEN_SECRET_RE = re.compile(r"(?:AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,})")


# ---------------------------------------------------------------------------
# Pure-Stdlib Canonical Digest & Hygiene Helpers
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical `report_sha256` compatible with `score_p2b_adoption.verify_report`."""
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {**body, "report_sha256": _sha256_bytes(canon)}


def verify_report_sha256(report: dict[str, Any]) -> bool:
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    canon = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return _sha256_bytes(canon) == report.get("report_sha256")


def assert_sanitized_json(obj: Any) -> None:
    """Fail closed if any forbidden absolute host path or API key pattern appears."""
    text = json.dumps(obj, ensure_ascii=False)
    for pat in FORBIDDEN_HOST_PATH_PATTERNS:
        if pat in text:
            raise AssertionError(f"Forbidden host path token {pat!r} found in output JSON")
    if FORBIDDEN_SECRET_RE.search(text):
        raise AssertionError("Potential secret/API-key token found in output JSON")


# ---------------------------------------------------------------------------
# Pure-Stdlib Statistical Primitives (Host-Testable Without numpy/scipy)
# ---------------------------------------------------------------------------
def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF accurate to < 1e-9."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    return -_norm_isf(p)


def _log10_norm_cdf(z: float) -> float:
    """Compute log10(Phi(z)) stably even in extreme lower tails (e.g. z = -30)."""
    if z >= -6.0:
        p = norm_cdf(z)
        return math.log10(p) if p > 0.0 else float("-inf")
    # Asymptotic Mills ratio expansion for z << 0:
    # Phi(z) ~ phi(z) / |z| * (1 - 1/z^2 + 3/z^4 - 15/z^6)
    az = abs(z)
    inv_z2 = 1.0 / (az * az)
    series = 1.0 - inv_z2 + 3.0 * (inv_z2**2) - 15.0 * (inv_z2**3)
    log_p = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - math.log(az) + math.log(series)
    return log_p / math.log(10.0)


def _wilson_ci(k: int, n: int, z: float) -> tuple[float, float]:
    """Single-proportion Wilson score interval for k / n."""
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial count k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_method10_paired_ci(
    n11: int,
    n10: int,
    n01: int,
    n00: int,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Newcombe (1998) Method 10 square-and-add paired Wilson score CI for p_A - p_B.

    Table layout:
      n11 = #(A=1, B=1), n10 = #(A=1, B=0), n01 = #(A=0, B=1), n00 = #(A=0, B=0).
    Handles zero-marginal boundary cells (e.g. 0/100) cleanly with phi = 0.0.
    """
    for name, val in (("n11", n11), ("n10", n10), ("n01", n01), ("n00", n00)):
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ValueError(f"{name} must be a non-negative int, got {val!r}")
    n = n11 + n10 + n01 + n00
    if n <= 0:
        raise ValueError("Total paired count N must be > 0")
    z = _norm_isf(alpha / 2.0)

    k_a = n11 + n10
    k_b = n11 + n01
    p_a = k_a / n
    p_b = k_b / n
    delta = p_a - p_b

    l_a, u_a = _wilson_ci(k_a, n, z)
    l_b, u_b = _wilson_ci(k_b, n, z)

    marg_prod = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    if marg_prod == 0:
        phi = 0.0
        zero_marginal_boundary = True
    else:
        phi = (n11 * n00 - n10 * n01) / math.sqrt(float(marg_prod))
        phi = max(-1.0, min(1.0, phi))
        zero_marginal_boundary = False

    dl_a = p_a - l_a
    du_b = u_b - p_b
    du_a = u_a - p_a
    dl_b = p_b - l_b

    rad_lo = max(0.0, dl_a * dl_a - 2.0 * phi * dl_a * du_b + du_b * du_b)
    rad_hi = max(0.0, du_a * du_a - 2.0 * phi * du_a * dl_b + dl_b * dl_b)

    ci_lo = max(-1.0, delta - math.sqrt(rad_lo))
    ci_hi = min(1.0, delta + math.sqrt(rad_hi))

    return {
        "n": n,
        "p_a": round(p_a, 6),
        "p_b": round(p_b, 6),
        "delta": round(delta, 6),
        "wilson_a_ci95": [round(l_a, 6), round(u_a, 6)],
        "wilson_b_ci95": [round(l_b, 6), round(u_b, 6)],
        "phi": round(phi, 6),
        "zero_marginal_boundary": zero_marginal_boundary,
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
    }


def _binom_pmf_half(k: int, m: int) -> float:
    """Exact Binomial(m, 0.5) PMF computed in log-space for numerical stability."""
    log_p = math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1) - m * math.log(2.0)
    return math.exp(log_p)


def exact_mcnemar_test(n10: int, n01: int) -> dict[str, Any]:
    """Exact binomial McNemar test on discordant pair counts (n10, n01).

    Matches `scipy.stats.binomtest(n10, n10 + n01, 0.5)` to machine precision while
    remaining 100% pure stdlib.
    """
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be >= 0, got n10={n10}, n01={n01}")
    m = n10 + n01
    if m == 0:
        return {
            "n10": 0,
            "n01": 0,
            "n_discordant": 0,
            "p_twosided": 1.0,
            "p_onesided_greater": 1.0,
            "p_onesided_less": 1.0,
        }
    p_greater = min(1.0, sum(_binom_pmf_half(k, m) for k in range(n10, m + 1)))
    p_less = min(1.0, sum(_binom_pmf_half(k, m) for k in range(0, n10 + 1)))
    k_min = min(n10, n01)
    p_two = min(1.0, 2.0 * sum(_binom_pmf_half(k, m) for k in range(0, k_min + 1)))
    return {
        "n10": n10,
        "n01": n01,
        "n_discordant": m,
        "p_twosided": p_two,
        "p_onesided_greater": p_greater,
        "p_onesided_less": p_less,
    }


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated empirical quantile matching `numpy.quantile(..., method='linear')`."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if q <= 0.0:
        return float(sorted_vals[0])
    if q >= 1.0:
        return float(sorted_vals[-1])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def bca_ci_from_samples(
    theta_hat: float,
    boot_samples: Sequence[float],
    jackknife_samples: Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute BCa and percentile CIs from bootstrap draws and leave-one-out jackknife values.

    Implements Efron (1987) BCa with mid-p tie handling in `z0`:
      p0 = (#{theta* < theta_hat} + 0.5 * #{theta* == theta_hat}) / B
      z0 = Phi^{-1}(p0)
      a  = sum((theta_dot - theta_(-k))^3) / (6 * [sum((theta_dot - theta_(-k))^2)]^(3/2))
    """
    b = len(boot_samples)
    n_jack = len(jackknife_samples)
    if b < 10:
        raise ValueError(f"Need at least 10 bootstrap draws, got {b}")
    if n_jack < 2:
        raise ValueError(f"Need at least 2 jackknife values, got {n_jack}")

    n_less = 0
    n_eq = 0
    for val in boot_samples:
        if val < theta_hat - 1e-15:
            n_less += 1
        elif abs(val - theta_hat) <= 1e-15:
            n_eq += 1
    p0 = (n_less + 0.5 * n_eq) / b
    p0_clamped = min(max(p0, 0.5 / b), 1.0 - 0.5 / b)
    z0 = norm_ppf(p0_clamped)

    theta_dot = sum(jackknife_samples) / n_jack
    diffs = [theta_dot - tk for tk in jackknife_samples]
    sum_sq = sum(d * d for d in diffs)
    sum_cu = sum(d * d * d for d in diffs)
    accel = 0.0 if sum_sq <= 1e-30 else sum_cu / (6.0 * (sum_sq**1.5))

    z_lo = norm_ppf(alpha / 2.0)
    z_hi = norm_ppf(1.0 - alpha / 2.0)

    def _bca_alpha(z_a: float) -> float:
        denom = 1.0 - accel * (z0 + z_a)
        if abs(denom) < 1e-12:
            return 0.0 if denom < 0 else 1.0
        return norm_cdf(z0 + (z0 + z_a) / denom)

    a_lo = _bca_alpha(z_lo)
    a_hi = _bca_alpha(z_hi)

    sorted_boot = sorted(float(x) for x in boot_samples)
    bca_lo = _linear_quantile(sorted_boot, a_lo)
    bca_hi = _linear_quantile(sorted_boot, a_hi)
    pct_lo = _linear_quantile(sorted_boot, alpha / 2.0)
    pct_hi = _linear_quantile(sorted_boot, 1.0 - alpha / 2.0)

    boot_mean = sum(sorted_boot) / b
    boot_se = math.sqrt(sum((x - boot_mean) ** 2 for x in sorted_boot) / (b - 1))

    return {
        "theta": round(theta_hat, 6),
        "n_boot": b,
        "n_jackknife": n_jack,
        "boot_mean": round(boot_mean, 6),
        "boot_se": round(boot_se, 6),
        "z0": round(z0, 6),
        "accel": round(accel, 6),
        "bca_quantiles": [round(a_lo, 6), round(a_hi, 6)],
        "bca_ci95": [round(bca_lo, 6), round(bca_hi, 6)],
        "percentile_ci95": [round(pct_lo, 6), round(pct_hi, 6)],
    }


def _midranks_and_tie_groups(values: Sequence[float]) -> tuple[list[float], list[int]]:
    """Assign 1-based midranks and return tie-group sizes (> 1)."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    tie_groups: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        if j - i > 1:
            tie_groups.append(j - i)
        i = j
    return ranks, tie_groups


def wilcoxon_signed_rank_single(diffs: Sequence[float]) -> dict[str, Any]:
    """Single-stratum Wilcoxon signed-rank statistic with tie-adjusted variance."""
    nz = [float(d) for d in diffs if abs(d) > 0.0]
    m = len(nz)
    n_zeros = len(diffs) - m
    if m == 0:
        return {
            "n_total": len(diffs),
            "n_nonzero": 0,
            "n_zeros": n_zeros,
            "w_plus": 0.0,
            "mu": 0.0,
            "variance": 0.0,
            "z": 0.0,
            "p_onesided_less": 1.0,
            "p_twosided": 1.0,
            "log10_p_onesided_less": 0.0,
        }
    abs_vals = [abs(d) for d in nz]
    ranks, tie_groups = _midranks_and_tie_groups(abs_vals)
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    mu = m * (m + 1) / 4.0
    tie_corr = 0.5 * sum(g * (g - 1) * (g + 1) for g in tie_groups)
    var = (m * (m + 1) * (2 * m + 1) - tie_corr) / 24.0
    if var <= 0.0:
        z = 0.0
    else:
        z = (w_plus - mu) / math.sqrt(var)
    p_less = norm_cdf(z)
    p_two = min(1.0, 2.0 * _norm_sf(abs(z)))
    return {
        "n_total": len(diffs),
        "n_nonzero": m,
        "n_zeros": n_zeros,
        "w_plus": round(w_plus, 4),
        "mu": round(mu, 4),
        "variance": round(var, 4),
        "z": round(z, 6),
        "p_onesided_less": p_less,
        "p_twosided": p_two,
        "log10_p_onesided_less": round(_log10_norm_cdf(z), 4),
    }


def walsh_hodges_lehmann(
    diffs: Sequence[float],
    *,
    alpha: float = 0.05,
    exponentiate: bool = False,
) -> dict[str, Any]:
    """Exact Walsh-average Hodges-Lehmann location shift and distribution-free 95% CI.

    Uses all m*(m+1)/2 pairwise averages (d_i + d_j)/2 for 1 <= i <= j <= m.
    """
    vals = sorted(float(d) for d in diffs)
    m = len(vals)
    if m == 0:
        raise ValueError("Empty diffs sequence for Hodges-Lehmann")
    walsh: list[float] = []
    for i in range(m):
        vi = vals[i]
        for j in range(i, m):
            walsh.append(0.5 * (vi + vals[j]))
    walsh.sort()
    n_w = len(walsh)
    if n_w % 2 == 1:
        hl = walsh[n_w // 2]
    else:
        hl = 0.5 * (walsh[n_w // 2 - 1] + walsh[n_w // 2])

    # Exact Wilcoxon signed-rank inversion (using non-zero/full m variance)
    mu = m * (m + 1) / 4.0
    sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    z_crit = _norm_isf(alpha / 2.0)
    k_1based = max(1, min(n_w, int(math.floor(mu - z_crit * sigma + 0.5))))
    ci_lo = walsh[k_1based - 1]
    ci_hi = walsh[n_w - k_1based]

    out: dict[str, Any] = {
        "n_pairs": m,
        "n_walsh_averages": n_w,
        "hl_shift": round(hl, 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "wilson_rank_index_1based": k_1based,
    }
    if exponentiate:
        out["hl_gmr"] = round(math.exp(hl), 6)
        out["gmr_ci95"] = [round(math.exp(ci_lo), 6), round(math.exp(ci_hi), 6)]
    return out


def stratified_wilcoxon_and_hl(
    strata_diffs: dict[str, Sequence[float]],
    *,
    alpha: float = 0.05,
    exponentiate: bool = False,
) -> dict[str, Any]:
    """Stratified paired Wilcoxon signed-rank test + exact stratified Hodges-Lehmann inversion.

    Inverting S(Delta) = sum_s W_s^+(d_s - Delta) yields the median and exact rank-inversion
    95% CI over the union of all within-stratum Walsh averages.
    """
    per_stratum: dict[str, Any] = {}
    all_within_walsh: list[float] = []
    sum_w_minus_mu = 0.0
    sum_var = 0.0
    sum_mu_full = 0.0
    sum_var_full = 0.0
    total_pairs = 0

    for sname in sorted(strata_diffs.keys()):
        diffs = [float(x) for x in strata_diffs[sname]]
        total_pairs += len(diffs)
        sr = wilcoxon_signed_rank_single(diffs)
        hl_s = walsh_hodges_lehmann(diffs, alpha=alpha, exponentiate=exponentiate)
        per_stratum[sname] = {
            "wilcoxon_signed_rank": sr,
            "hodges_lehmann": hl_s,
        }
        sum_w_minus_mu += sr["w_plus"] - sr["mu"]
        sum_var += sr["variance"]

        m = len(diffs)
        sum_mu_full += m * (m + 1) / 4.0
        sum_var_full += m * (m + 1) * (2 * m + 1) / 24.0
        vals = sorted(diffs)
        for i in range(m):
            vi = vals[i]
            for j in range(i, m):
                all_within_walsh.append(0.5 * (vi + vals[j]))

    z_strat = sum_w_minus_mu / math.sqrt(sum_var) if sum_var > 0.0 else 0.0
    p_less = norm_cdf(z_strat)
    p_two = min(1.0, 2.0 * _norm_sf(abs(z_strat)))

    all_within_walsh.sort()
    n_w = len(all_within_walsh)
    if n_w % 2 == 1:
        hl_strat = all_within_walsh[n_w // 2]
    else:
        hl_strat = 0.5 * (all_within_walsh[n_w // 2 - 1] + all_within_walsh[n_w // 2])

    z_crit = _norm_isf(alpha / 2.0)
    k_strat = max(
        1,
        min(n_w, int(math.floor(sum_mu_full - z_crit * math.sqrt(sum_var_full) + 0.5))),
    )
    ci_lo = all_within_walsh[k_strat - 1]
    ci_hi = all_within_walsh[n_w - k_strat]

    eq_mean_hl = sum(per_stratum[s]["hodges_lehmann"]["hl_shift"] for s in per_stratum) / len(
        per_stratum
    )

    strat_hl_block: dict[str, Any] = {
        "n_strata": len(strata_diffs),
        "n_pairs_total": total_pairs,
        "n_within_stratum_walsh_averages": n_w,
        "hl_shift_aligned_stratified": round(hl_strat, 6),
        "ci95_aligned_stratified": [round(ci_lo, 6), round(ci_hi, 6)],
        "hl_shift_equal_weight_stratum_mean": round(eq_mean_hl, 6),
    }
    if exponentiate:
        strat_hl_block["hl_gmr_aligned_stratified"] = round(math.exp(hl_strat), 6)
        strat_hl_block["gmr_ci95_aligned_stratified"] = [
            round(math.exp(ci_lo), 6),
            round(math.exp(ci_hi), 6),
        ]
        strat_hl_block["hl_gmr_equal_weight_stratum_mean"] = round(math.exp(eq_mean_hl), 6)

    return {
        "stratified_signed_rank": {
            "n_strata": len(strata_diffs),
            "n_pairs_total": total_pairs,
            "sum_w_minus_mu": round(sum_w_minus_mu, 4),
            "sum_variance": round(sum_var, 4),
            "z_strat": round(z_strat, 6),
            "p_onesided_less": p_less,
            "p_twosided": p_two,
            "log10_p_onesided_less": round(_log10_norm_cdf(z_strat), 4),
        },
        "hodges_lehmann": strat_hl_block,
        "per_stratum": per_stratum,
    }


def van_elteren_stratified_ranksum(
    strata_groups: dict[str, tuple[Sequence[float], Sequence[float]]],
) -> dict[str, Any]:
    """Two-sample stratified van Elteren (1960) rank-sum test across strata.

    For each stratum s with group 1 (`a7`, size n1) and group 2 (`a5`, size n2),
    computes within-stratum Mann-Whitney U_s = R_{s,1} - n1*(n1+1)/2, tie-adjusted
    Var(U_s), and van Elteren optimal weight w_s = 1 / (n1 + n2 + 1).
    Negative Z_vE indicates group 1 (`a7`) stochastically smaller than group 2 (`a5`).
    """
    per_stratum: dict[str, Any] = {}
    num = 0.0
    den_var = 0.0

    for sname in sorted(strata_groups.keys()):
        g1 = [float(x) for x in strata_groups[sname][0]]
        g2 = [float(y) for y in strata_groups[sname][1]]
        n1, n2 = len(g1), len(g2)
        if n1 <= 0 or n2 <= 0:
            raise ValueError(f"Stratum {sname!r} has empty group: n1={n1}, n2={n2}")
        n_tot = n1 + n2
        pooled = g1 + g2
        ranks, tie_groups = _midranks_and_tie_groups(pooled)
        r1 = sum(ranks[:n1])
        u_s = r1 - n1 * (n1 + 1) / 2.0
        e_u = n1 * n2 / 2.0
        tie_term = sum(g * (g * g - 1) for g in tie_groups) / (n_tot * (n_tot - 1))
        var_u = (n1 * n2 / 12.0) * ((n_tot + 1) - tie_term)
        w_s = 1.0 / (n_tot + 1)
        z_s = (u_s - e_u) / math.sqrt(var_u) if var_u > 0.0 else 0.0

        num += w_s * (u_s - e_u)
        den_var += (w_s * w_s) * var_u

        per_stratum[sname] = {
            "n_a7": n1,
            "n_a5": n2,
            "u_stat": round(u_s, 4),
            "expected_u": round(e_u, 4),
            "var_u": round(var_u, 4),
            "weight": round(w_s, 8),
            "z": round(z_s, 6),
            "p_onesided_less": norm_cdf(z_s),
            "p_twosided": min(1.0, 2.0 * _norm_sf(abs(z_s))),
            "log10_p_onesided_less": round(_log10_norm_cdf(z_s), 4),
        }

    z_ve = num / math.sqrt(den_var) if den_var > 0.0 else 0.0
    return {
        "n_strata": len(strata_groups),
        "weighted_numerator": round(num, 6),
        "weighted_variance": round(den_var, 6),
        "z_van_elteren": round(z_ve, 6),
        "p_onesided_less": norm_cdf(z_ve),
        "p_twosided": min(1.0, 2.0 * _norm_sf(abs(z_ve))),
        "log10_p_onesided_less": round(_log10_norm_cdf(z_ve), 4),
        "per_stratum": per_stratum,
    }


def compute_breakeven_reuse_k(
    offline_tool_cost: float,
    offline_text_cost: float,
    per_task_text_mean: float,
    per_task_tool_mean: float,
    *,
    min_accuracy_met: bool,
) -> dict[str, Any]:
    """Compute arithmetic break-even reuse count k for offline tool authoring vs text refinement.

    Follows `docs/RESEARCH_REVIEW.md` §4 L164:
      - Requires same-unit arithmetic means (e.g., completion tokens, total tokens, or USD/CU);
        geometric mean ratios (GMR) MUST NOT be substituted directly.
      - Numerator `(offline_tool_cost - offline_text_cost)` MUST include all offline authoring
        rounds, 6-example verification rollouts, 12,288-truncated attempts, and 32,768 retries.
      - Returns `math.ceil((offline_tool_cost - offline_text_cost) / (per_task_text_mean - per_task_tool_mean))`
        when `min_accuracy_met` and `per_task_text_mean > per_task_tool_mean`
        (`0` if `offline_tool_cost <= offline_text_cost`), else `breakeven_k = None` /
        `status = "never_breaks_even"`.
    """
    if not isinstance(min_accuracy_met, bool):
        raise TypeError("min_accuracy_met must be a bool")
    vals = {
        "offline_tool_cost": offline_tool_cost,
        "offline_text_cost": offline_text_cost,
        "per_task_text_mean": per_task_text_mean,
        "per_task_tool_mean": per_task_tool_mean,
    }
    for name, val in vals.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite real number, got {val!r}")
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")

    delta_offline = float(offline_tool_cost) - float(offline_text_cost)
    per_task_saving = float(per_task_text_mean) - float(per_task_tool_mean)

    base = {
        "min_accuracy_met": min_accuracy_met,
        "offline_tool_cost": round(float(offline_tool_cost), 6),
        "offline_text_cost": round(float(offline_text_cost), 6),
        "delta_offline_cost": round(delta_offline, 6),
        "per_task_text_mean": round(float(per_task_text_mean), 6),
        "per_task_tool_mean": round(float(per_task_tool_mean), 6),
        "per_task_arithmetic_saving": round(per_task_saving, 6),
        "unit_contract": "same_unit_arithmetic_means_only_never_gmr",
    }

    if not min_accuracy_met:
        return {
            **base,
            "breakeven_k": None,
            "status": "never_breaks_even",
            "reason": "min_accuracy_gate_not_met",
        }
    if per_task_saving <= 0.0:
        return {
            **base,
            "breakeven_k": None,
            "status": "never_breaks_even",
            "reason": "per_task_tool_mean_not_strictly_below_text_mean",
        }
    if delta_offline <= 0.0:
        return {
            **base,
            "breakeven_k": 0,
            "status": "immediate_breakeven",
            "reason": "offline_tool_cost_le_offline_text_cost",
        }
    k = int(math.ceil(delta_offline / per_task_saving))
    return {
        **base,
        "breakeven_k": k,
        "status": "breaks_even",
        "reason": "positive_offline_premium_amortized_by_per_task_saving",
    }


# ---------------------------------------------------------------------------
# Stage 6 Data Loading & Dual-Convention Extraction
# ---------------------------------------------------------------------------
def load_stage6_core_records(
    repo_root: Path,
) -> dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]]:
    """Load all 2,400 Stage 6 core 4-arm records from committed `results/rq2_confirmatory/`."""
    base_dir = repo_root / "results/rq2_confirmatory"
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    for fam in STAGE6_FAMILIES:
        for prof in PROFILES:
            path = base_dir / prof / fam / "rq2_records.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            cell_arms: dict[str, dict[str, dict[str, Any]]] = {}
            for arm in STAGE6_CORE_ARMS:
                arm_map = raw[arm]
                if len(arm_map) != 100:
                    raise AssertionError(
                        f"Expected 100 cases for {fam}:{prof}:{arm}, got {len(arm_map)}"
                    )
                cell_arms[arm] = arm_map
            cells[(fam, prof)] = cell_arms
    return cells


def extract_pass_indicator(rec: dict[str, Any], convention: str) -> int:
    """Return 0/1 pass outcome under `archived_answer_only` or `strict_itt_in_budget`."""
    ok = bool(rec.get("pass"))
    if convention == "archived_answer_only":
        return 1 if ok else 0
    if convention == "strict_itt_in_budget":
        term = str(rec.get("termination") or "")
        in_budget = (
            ok
            and (term not in ITT_FAIL_TERMINATIONS)
            and (term not in TRANSPORT_MISSING_TERMINATIONS)
        )
        return 1 if in_budget else 0
    raise ValueError(f"Unknown convention: {convention!r}")


def build_stage6_paired_diffs(
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    convention: str,
) -> dict[str, dict[tuple[str, str], dict[str, float]]]:
    """Build per-cell paired difference dicts for H1, H2 (log tokens), H3, H4."""
    diffs: dict[str, dict[tuple[str, str], dict[str, float]]] = {
        "H1": {},
        "H2": {},
        "H3": {},
        "H4": {},
    }
    for fam in STAGE6_FAMILIES:
        for prof in PROFILES:
            cell = (fam, prof)
            arms = cells[cell]
            cids = sorted(arms["a7_active"].keys())
            for h_name, arm_a, arm_b in BINARY_CONTRASTS:
                diffs[h_name][cell] = {
                    cid: float(
                        extract_pass_indicator(arms[arm_a][cid], convention)
                        - extract_pass_indicator(arms[arm_b][cid], convention)
                    )
                    for cid in cids
                }
            diffs["H2"][cell] = {
                cid: math.log(int(arms["a7_active"][cid]["completion_tokens"]))
                - math.log(int(arms["a5_passive_ksys"][cid]["completion_tokens"]))
                for cid in cids
            }
    return diffs


# ---------------------------------------------------------------------------
# (5a) 20,000-Draw Family-Stratified Instance-Clustered BCa Bootstrap
# ---------------------------------------------------------------------------
def compute_5a_bca_bootstrap(
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    convention: str,
    *,
    n_boot: int = DEFAULT_BCA_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute 20,000-draw family-stratified instance-clustered BCa + percentile 95% CIs."""
    import numpy as np  # lazy import (OCI / numpy environment only)

    diffs = build_stage6_paired_diffs(cells, convention)
    rng = np.random.default_rng(seed)

    # Pre-generate shared family-stratified instance bootstrap indices: shape (n_boot, 100) per family
    fam_names = list(STAGE6_FAMILIES)  # ("R", "N", "S")
    fam_boot_idx: dict[str, Any] = {}
    for fam in fam_names:
        fam_boot_idx[fam] = rng.integers(0, 100, size=(n_boot, 100))

    endpoints_out: dict[str, Any] = {}
    for h_name in ("H1", "H2", "H3", "H4"):
        direction = "less" if h_name == "H2" else "greater"
        margin = 0.075 if h_name == "H1" else 0.0
        wald = clustered_wald_from_cells(diffs[h_name], margin=margin, direction=direction)
        fam_clusters = wald["_fam_clusters"]

        # Exact full-sample point estimate (unrounded)
        fam_arrays = {f: np.asarray(fam_clusters[f], dtype=np.float64) for f in fam_names}
        fam_means = {f: float(fam_arrays[f].mean()) for f in fam_names}
        theta_hat = sum(fam_means.values()) / len(fam_names)

        # Vectorized bootstrap draws: equal-weight mean across the 3 families
        boot_acc = np.zeros(n_boot, dtype=np.float64)
        for f in fam_names:
            arr = fam_arrays[f]
            boot_acc += arr[fam_boot_idx[f]].mean(axis=1)
        boot_vals = boot_acc / len(fam_names)

        # Exact leave-one-instance-out jackknife over all 300 instances
        jack_vals: list[float] = []
        n_fams = len(fam_names)
        for f in fam_names:
            arr = fam_arrays[f]
            nf = len(arr)
            mf = fam_means[f]
            for k in range(nf):
                jack_vals.append(theta_hat - (float(arr[k]) - mf) / (n_fams * (nf - 1)))

        bca = bca_ci_from_samples(theta_hat, boot_vals.tolist(), jack_vals, alpha=0.05)

        entry: dict[str, Any] = {
            "primary_wald_theta": wald["theta"],
            "primary_wald_se": wald["se"],
            "primary_wald_ci95": wald["ci95"],
            **bca,
        }
        if h_name == "H1":
            entry["ni_7p5pp_bca_lo_gt_minus_0p075"] = bool(bca["bca_ci95"][0] > -0.075)
            entry["ni_5p0pp_bca_lo_gt_minus_0p050"] = bool(bca["bca_ci95"][0] > -0.050)
            entry["descriptive_superiority_bca_lo_gt_0"] = bool(bca["bca_ci95"][0] > 0.0)
        elif h_name == "H2":
            entry["gmr"] = round(math.exp(theta_hat), 6)
            entry["primary_wald_gmr_ci95"] = [
                round(math.exp(wald["ci95"][0]), 6),
                round(math.exp(wald["ci95"][1]), 6),
            ]
            entry["bca_gmr_ci95"] = [
                round(math.exp(bca["bca_ci95"][0]), 6),
                round(math.exp(bca["bca_ci95"][1]), 6),
            ]
            entry["percentile_gmr_ci95"] = [
                round(math.exp(bca["percentile_ci95"][0]), 6),
                round(math.exp(bca["percentile_ci95"][1]), 6),
            ]
            entry["gmr_bca_hi_lt_1"] = bool(math.exp(bca["bca_ci95"][1]) < 1.0)
        elif h_name in ("H3", "H4"):
            entry["bca_lo_gt_0"] = bool(bca["bca_ci95"][0] > 0.0)

        endpoints_out[h_name] = entry

    return {
        "method": "family_stratified_instance_clustered_bca_bootstrap",
        "n_boot": n_boot,
        "seed": seed,
        "cluster_unit": "benchmark_instance (300 instances: 100 R + 100 N + 100 S)",
        "family_draw_order": fam_names,
        "endpoints": endpoints_out,
    }


# ---------------------------------------------------------------------------
# (5b) Nested 2D Gauss-Hermite Logistic GLMM + Marginal g-Computation
# ---------------------------------------------------------------------------
def _build_stage6_glmm_tensor(
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    convention: str,
) -> tuple[Any, Any, list[str]]:
    """Build binary outcome array Y of shape (300, 2, 4) and family indices (300,)."""
    import numpy as np

    y_list: list[list[list[float]]] = []
    fam_idx_list: list[int] = []
    cell_labels: list[str] = []
    for f_i, fam in enumerate(STAGE6_FAMILIES):
        for m_i, prof in enumerate(PROFILES):
            for a_i, arm in enumerate(STAGE6_CORE_ARMS):
                cell_labels.append(f"{fam}:{prof}:{arm}")
        cids = sorted(cells[(fam, PROFILES[0])]["a7_active"].keys())
        for cid in cids:
            row_inst: list[list[float]] = []
            for prof in PROFILES:
                arms = cells[(fam, prof)]
                row_inst.append(
                    [float(extract_pass_indicator(arms[arm][cid], convention)) for arm in STAGE6_CORE_ARMS]
                )
            y_list.append(row_inst)
            fam_idx_list.append(f_i)
    return (
        np.asarray(y_list, dtype=np.float64),
        np.asarray(fam_idx_list, dtype=np.int64),
        cell_labels,
    )


def _glmm_neg_loglik_and_grad(
    params: Any,
    y: Any,
    fam_idx: Any,
    gh_x: Any,
    gh_log_w: Any,
    penalized: bool = False,
) -> tuple[float, Any]:
    """Exact nested 2D Gauss-Hermite negative (penalized) log-likelihood and analytical gradient.

    Exploits family-level sharing of linear predictors `lin[3, 2, 4, Q, R]` (5,400 floats)
    and BLAS matrix products for 50-100x faster exact evaluation.

    params layout (length 26):
      params[:24] -> eta[3, 2, 4] for (family, model, arm)
      params[24]  -> sigma_inst >= 0
      params[25]  -> sigma_inst_model >= 0
    """
    import numpy as np
    from scipy.special import expit, logsumexp

    eta = params[:24].reshape(3, 2, 4)
    sigma1 = float(params[24])
    sigma2 = float(params[25])
    n_gh = gh_x.shape[0]
    qr = n_gh * n_gh

    # Family-level linear predictors: (3, 2, 4, Q, R)
    re_grid = sigma1 * gh_x[:, None] + sigma2 * gh_x[None, :]  # (Q, R)
    lin = eta[:, :, :, None, None] + re_grid[None, None, None, :, :]
    sp_sum = np.sum(np.logaddexp(0.0, lin), axis=2)  # (3, 2, Q, R)
    probs = expit(lin)  # (3, 2, 4, Q, R)
    probs_sum = np.sum(probs, axis=2)  # (3, 2, Q, R)

    log_lik = 0.0
    grad_eta = np.zeros((3, 2, 4), dtype=np.float64)
    grad_sigma1 = 0.0
    grad_sigma2 = 0.0

    for f_i in range(3):
        yf = y[fam_idx == f_i]  # (N_f, 2, 4)
        nf = yf.shape[0]
        if nf == 0:
            continue

        # Model m=0 and m=1: BLAS matmul (N_f, 4) @ (4, Q*R)
        a_wr_list = []
        b_list = []
        for m_i in range(2):
            lin_fm = lin[f_i, m_i].reshape(4, qr)
            a_m = (yf[:, m_i, :] @ lin_fm).reshape(nf, n_gh, n_gh) - sp_sum[f_i, m_i][None, :, :]
            a_wr_m = a_m + gh_log_w[None, None, :]
            b_m = logsumexp(a_wr_m, axis=2)  # (N_f, Q)
            a_wr_list.append(a_wr_m)
            b_list.append(b_m)

        c_wq = (b_list[0] + b_list[1]) + gh_log_w[None, :]  # (N_f, Q)
        ll_i = logsumexp(c_wq, axis=1)  # (N_f,)
        log_lik += float(np.sum(ll_i))

        post_q = np.exp(c_wq - ll_i[:, None])  # (N_f, Q)
        for m_i in range(2):
            post_r = np.exp(a_wr_list[m_i] - b_list[m_i][:, :, None])  # (N_f, Q, R)
            w_m = post_q[:, :, None] * post_r  # (N_f, Q, R)
            w_sum_qr = np.sum(w_m, axis=0)  # (Q, R)
            y_arm_sum_fm = np.sum(yf[:, m_i, :], axis=1)  # (N_f,)
            wy_sum_qr = np.tensordot(y_arm_sum_fm, w_m, axes=([0], [0]))  # (Q, R)

            # d ell / d eta_{f,m,a} = sum_i y_{i,m,a} - sum_{q,r} w_sum_qr[q,r] * probs[f,m,a,q,r]
            grad_eta[f_i, m_i] = np.sum(yf[:, m_i, :], axis=0) - np.einsum(
                "qr,aqr->a", w_sum_qr, probs[f_i, m_i]
            )
            diff_qr = wy_sum_qr - w_sum_qr * probs_sum[f_i, m_i]
            grad_sigma1 += float(np.sum(diff_qr * gh_x[:, None]))
            grad_sigma2 += float(np.sum(diff_qr * gh_x[None, :]))

    if penalized:
        # Weak Firth/Jeffreys-scale cell boundary-stabilizing log-prior:
        # sum_{f,m,a} 0.5 * log(expit(eta) * (1 - expit(eta)))
        # = sum_{f,m,a} 0.5 * (eta - 2 * softplus(eta))
        sp_eta = np.logaddexp(0.0, eta)
        log_lik += float(0.5 * np.sum(eta - 2.0 * sp_eta))
        grad_eta += 0.5 - expit(eta)

    grad = np.empty(26, dtype=np.float64)
    grad[:24] = grad_eta.reshape(-1)
    grad[24] = grad_sigma1
    grad[25] = grad_sigma2
    return -log_lik, -grad


def _glmm_marginal_gcomp_and_jacobian(
    params: Any,
    gh_x: Any,
    gh_w: Any,
) -> tuple[dict[str, float], dict[str, Any], dict[str, float]]:
    """Compute marginal g-computation arm probabilities, contrasts, and exact Jacobians."""
    import numpy as np
    from scipy.special import expit

    eta = params[:24].reshape(3, 2, 4)
    sigma1 = float(params[24])
    sigma2 = float(params[25])

    # 2D weights w_q * w_r: (Q, R)
    w2 = gh_w[:, None] * gh_w[None, :]
    re_grid = sigma1 * gh_x[:, None] + sigma2 * gh_x[None, :]  # (Q, R)

    # lin: (3, 2, 4, Q, R)
    lin = eta[:, :, :, None, None] + re_grid[None, None, None, :, :]
    p_grid = expit(lin)
    dp_grid = p_grid * (1.0 - p_grid)

    # Marginal cell probabilities: (3, 2, 4)
    p_cell = np.einsum("qr,fmaqr->fma", w2, p_grid)
    dp_deta_cell = np.einsum("qr,fmaqr->fma", w2, dp_grid)
    dp_ds1_cell = np.einsum("qr,q,fmaqr->fma", w2, gh_x, dp_grid)
    dp_ds2_cell = np.einsum("qr,r,fmaqr->fma", w2, gh_x, dp_grid)

    arm_probs: dict[str, float] = {}
    arm_jacs: dict[str, Any] = {}
    for a_i, arm in enumerate(STAGE6_CORE_ARMS):
        arm_probs[arm] = float(np.mean(p_cell[:, :, a_i]))
        jac = np.zeros(26, dtype=np.float64)
        j_eta = np.zeros((3, 2, 4), dtype=np.float64)
        j_eta[:, :, a_i] = dp_deta_cell[:, :, a_i] / 6.0
        jac[:24] = j_eta.reshape(-1)
        jac[24] = float(np.mean(dp_ds1_cell[:, :, a_i]))
        jac[25] = float(np.mean(dp_ds2_cell[:, :, a_i]))
        arm_jacs[arm] = jac

    cell_probs: dict[str, float] = {}
    for f_i, fam in enumerate(STAGE6_FAMILIES):
        for m_i, prof in enumerate(PROFILES):
            for a_i, arm in enumerate(STAGE6_CORE_ARMS):
                cell_probs[f"{fam}:{prof}:{arm}"] = round(float(p_cell[f_i, m_i, a_i]), 6)

    return arm_probs, arm_jacs, cell_probs


def _fit_single_glmm(
    y: Any,
    fam_idx: Any,
    cell_labels: list[str],
    gh_x: Any,
    gh_w: Any,
    gh_log_w: Any,
    *,
    penalized: bool,
    eta_bound: float = DEFAULT_ETA_BOUND,
    sigma_bound: float = DEFAULT_SIGMA_BOUND,
    init_params: Any | None = None,
    compute_hessian: bool = True,
    ftol: float = 1e-14,
    gtol: float = 1e-10,
    grad_tol: float = 1e-5,
) -> dict[str, Any]:
    """Fit the nested 2D GH logistic GLMM via multi-start L-BFGS-B and compute delta-method SEs."""
    import numpy as np
    from scipy.optimize import minimize

    bounds = [(-eta_bound, eta_bound)] * 24 + [(0.0, sigma_bound), (0.0, sigma_bound)]

    # Empirical logit start
    emp_eta = np.zeros((3, 2, 4), dtype=np.float64)
    separated_cells: list[str] = []
    for f_i, fam in enumerate(STAGE6_FAMILIES):
        y_f = y[fam_idx == f_i]  # (100, 2, 4)
        for m_i, prof in enumerate(PROFILES):
            for a_i, arm in enumerate(STAGE6_CORE_ARMS):
                s = float(np.sum(y_f[:, m_i, a_i]))
                n_c = float(y_f.shape[0])
                if s == 0.0 or s == n_c:
                    separated_cells.append(f"{fam}:{prof}:{arm}")
                p_sm = (s + 0.5) / (n_c + 1.0)
                emp_eta[f_i, m_i, a_i] = math.log(p_sm / (1.0 - p_sm))

    if init_params is not None:
        starts = [np.asarray(init_params, dtype=np.float64)]
    else:
        starts = [
            np.concatenate([emp_eta.reshape(-1), [0.8, 0.8]]),
            np.concatenate([emp_eta.reshape(-1) * 1.2, [1.5, 0.5]]),
            np.concatenate([emp_eta.reshape(-1) * 0.8, [0.3, 1.5]]),
        ]

    best_res = None
    for x0 in starts:
        x0_clipped = np.clip(
            x0,
            [b[0] for b in bounds],
            [b[1] for b in bounds],
        )
        res = minimize(
            _glmm_neg_loglik_and_grad,
            x0_clipped,
            args=(y, fam_idx, gh_x, gh_log_w, penalized),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": ftol, "gtol": gtol, "maxiter": 1000},
        )
        if best_res is None or float(res.fun) < float(best_res.fun):
            best_res = res

    assert best_res is not None
    theta_hat = best_res.x.copy()
    # Snap tiny numerical noise on variance components (< 1e-5) to exact boundary 0.0
    for s_idx in (24, 25):
        if theta_hat[s_idx] < 1e-5:
            theta_hat[s_idx] = 0.0

    neg_ll, grad = _glmm_neg_loglik_and_grad(
        theta_hat, y, fam_idx, gh_x, gh_log_w, penalized
    )

    # Identify boundary-clamped parameters cleanly:
    # - Fixed effects (idx < 24): clamped at +/- eta_bound (separated cells in unpenalized MLE).
    # - Variance components (idx in {24, 25}): boundary hit at sigma == 0.0 (even function of sigma).
    boundary_fixed_effects: list[str] = []
    boundary_variance_components: list[str] = []
    free_indices: list[int] = []
    all_param_names = list(cell_labels) + ["sigma_inst", "sigma_inst_model"]
    for idx, (lo, hi) in enumerate(bounds):
        val = float(theta_hat[idx])
        if idx < 24:
            at_lo = (val <= lo + 1e-5) and (float(grad[idx]) > 0.0)
            at_hi = (val >= hi - 1e-5) and (float(grad[idx]) < 0.0)
            if at_lo or at_hi:
                boundary_fixed_effects.append(all_param_names[idx])
            else:
                free_indices.append(idx)
        else:
            if val <= 1e-5:
                boundary_variance_components.append(all_param_names[idx])
                # In penalized sensitivity fit, include full 26x26 Hessian exploiting evenness
                # ll(-sigma) == ll(+sigma) across 0; in primary bounded MLE, hold boundary fixed.
                if penalized:
                    free_indices.append(idx)
            else:
                free_indices.append(idx)

    # Projected gradient infinity-norm (exact KKT optimality check)
    proj_grad = grad.copy()
    for idx, (lo, hi) in enumerate(bounds):
        if theta_hat[idx] <= lo + 1e-9 and proj_grad[idx] >= 0.0:
            proj_grad[idx] = 0.0
        elif theta_hat[idx] >= hi - 1e-9 and proj_grad[idx] <= 0.0:
            proj_grad[idx] = 0.0
    max_proj_grad = float(np.max(np.abs(proj_grad)))
    max_free_grad = (
        float(np.max(np.abs(grad[free_indices]))) if free_indices else 0.0
    )

    arm_probs, arm_jacs, cell_probs = _glmm_marginal_gcomp_and_jacobian(theta_hat, gh_x, gh_w)

    sigma1 = float(theta_hat[24])
    sigma2 = float(theta_hat[25])
    pi2_3 = (math.pi**2) / 3.0
    denom_icc = sigma1 * sigma1 + sigma2 * sigma2 + pi2_3
    icc_inst = (sigma1 * sigma1) / denom_icc
    icc_total = (sigma1 * sigma1 + sigma2 * sigma2) / denom_icc

    contrasts_out: dict[str, Any] = {}
    hessian_diag_info: dict[str, Any] = {}

    if compute_hessian:
        # Numerical central-difference Hessian of negative log-likelihood on free params.
        # For sigma at 0.0 (included in penalized full 26x26 check), ll(-sigma) == ll(+sigma)
        # is C^inf smooth across 0 so central difference +/- eps computes exact curvature.
        n_free = len(free_indices)
        h_free = np.zeros((n_free, n_free), dtype=np.float64)
        eps = 1e-5
        for i_pos, p_idx in enumerate(free_indices):
            step = eps
            if p_idx < 24:
                lo, hi = bounds[p_idx]
                if theta_hat[p_idx] - step < lo or theta_hat[p_idx] + step > hi:
                    step = min(abs(theta_hat[p_idx] - lo), abs(hi - theta_hat[p_idx])) * 0.5
                    step = max(step, 1e-7)
            xp = theta_hat.copy()
            xm = theta_hat.copy()
            xp[p_idx] += step
            xm[p_idx] -= step
            _, gp = _glmm_neg_loglik_and_grad(
                xp, y, fam_idx, gh_x, gh_log_w, penalized
            )
            _, gm = _glmm_neg_loglik_and_grad(
                xm, y, fam_idx, gh_x, gh_log_w, penalized
            )
            h_free[:, i_pos] = (gp[free_indices] - gm[free_indices]) / (2.0 * step)
        h_free = 0.5 * (h_free + h_free.T)
        eigvals = np.linalg.eigvalsh(h_free)
        is_pd = bool(np.all(eigvals > 0.0))
        cov_free = np.linalg.inv(h_free) if is_pd else np.linalg.pinv(h_free)

        hessian_diag_info = {
            "n_total_params": 26,
            "n_free_interior_params": n_free,
            "boundary_clamped_fixed_effects": boundary_fixed_effects,
            "boundary_variance_components": boundary_variance_components,
            "hessian_positive_definite": is_pd,
            "min_eigenvalue": round(float(eigvals[0]), 6),
            "max_eigenvalue": round(float(eigvals[-1]), 6),
            "condition_number": round(float(eigvals[-1] / eigvals[0]), 4)
            if eigvals[0] > 0.0
            else None,
        }

        z_crit = _norm_isf(0.025)
        for h_name, arm_a, arm_b in BINARY_CONTRASTS:
            diff_val = arm_probs[arm_a] - arm_probs[arm_b]
            jac_diff = (arm_jacs[arm_a] - arm_jacs[arm_b])[free_indices]
            var_delta = float(jac_diff @ cov_free @ jac_diff)
            se_delta = math.sqrt(max(0.0, var_delta))
            ci_lo = diff_val - z_crit * se_delta
            ci_hi = diff_val + z_crit * se_delta
            margin = 0.075 if h_name == "H1" else 0.0
            z_stat = (diff_val + margin) / se_delta if se_delta > 1e-12 else None
            p_one = _norm_sf(z_stat) if z_stat is not None else None
            contrasts_out[h_name] = {
                "arm_a": arm_a,
                "arm_b": arm_b,
                "p_marginal_a": round(arm_probs[arm_a], 6),
                "p_marginal_b": round(arm_probs[arm_b], 6),
                "risk_diff": round(diff_val, 6),
                "se_delta_method": round(se_delta, 6),
                "ci95_delta_method": [round(ci_lo, 6), round(ci_hi, 6)],
                "margin": margin,
                "z_delta_method": round(z_stat, 4) if z_stat is not None else None,
                "p_onesided_delta_method": round(p_one, 8) if p_one is not None else None,
            }
    else:
        for h_name, arm_a, arm_b in BINARY_CONTRASTS:
            diff_val = arm_probs[arm_a] - arm_probs[arm_b]
            contrasts_out[h_name] = {"risk_diff": float(diff_val)}

    return {
        "fit_type": "weakly_penalized_jeffreys_0p5" if penalized else "primary_bounded_mle",
        "convergence_ok": bool(max_proj_grad < grad_tol),
        "optimizer_success_flag": bool(best_res.success),
        "optimizer_message": str(best_res.message),
        "n_iterations": int(best_res.nit),
        "log_likelihood_or_penalized": round(-neg_ll, 6),
        "max_projected_grad_norm": round(max_proj_grad, 10),
        "max_free_grad_norm": round(max_free_grad, 10),
        "sigma_inst": round(sigma1, 6),
        "sigma_inst_model": round(sigma2, 6),
        "icc_latent": {
            "icc_instance_only": round(icc_inst, 6),
            "icc_instance_plus_model": round(icc_total, 6),
            "latent_residual_variance": round(pi2_3, 6),
        },
        "separated_cells": sorted(separated_cells),
        "hessian_diagnostics": hessian_diag_info,
        "marginal_arm_probabilities": {k: round(v, 6) for k, v in arm_probs.items()},
        "marginal_cell_probabilities": cell_probs,
        "g_computation_contrasts": contrasts_out,
        "_theta_hat": theta_hat,
    }


def _glmm_boot_worker_batch(args_tuple: tuple[Any, ...]) -> list[tuple[bool, float, float, float]]:
    """Run a deterministic chunk of GLMM bootstrap fits inside a worker process."""
    import os

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    y, fam_idx, cell_labels, gh_x, gh_w, gh_log_w, theta_init, idx_batch = args_tuple
    out: list[tuple[bool, float, float, float]] = []
    for sel_idx in idx_batch:
        fit_b = _fit_single_glmm(
            y[sel_idx],
            fam_idx[sel_idx],
            cell_labels,
            gh_x,
            gh_w,
            gh_log_w,
            penalized=False,
            init_params=theta_init,
            compute_hessian=False,
            ftol=1e-14,
            gtol=1e-8,
            grad_tol=1e-4,
        )
        gc = fit_b["g_computation_contrasts"]
        out.append(
            (
                bool(fit_b["convergence_ok"]),
                float(gc["H1"]["risk_diff"]),
                float(gc["H3"]["risk_diff"]),
                float(gc["H4"]["risk_diff"]),
            )
        )
    return out


def compute_5b_glmm(
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    convention: str,
    *,
    n_gh: int = DEFAULT_N_GH,
    n_boot: int = DEFAULT_GLMM_BOOT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit primary bounded-MLE and weakly penalized nested 2D GH logistic GLMM + bootstrap SEs."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    y, fam_idx, cell_labels = _build_stage6_glmm_tensor(cells, convention)
    t_gh, w_raw = np.polynomial.hermite.hermgauss(n_gh)
    gh_x = math.sqrt(2.0) * t_gh
    gh_w = w_raw / math.sqrt(math.pi)
    gh_log_w = np.log(gh_w)

    primary = _fit_single_glmm(
        y, fam_idx, cell_labels, gh_x, gh_w, gh_log_w, penalized=False, compute_hessian=True
    )
    penalized = _fit_single_glmm(
        y, fam_idx, cell_labels, gh_x, gh_w, gh_log_w, penalized=True, compute_hessian=True
    )

    # Analytical vs finite-difference gradient verification on primary MLE
    theta_p = primary.pop("_theta_hat")
    penalized.pop("_theta_hat")
    _, grad_ana = _glmm_neg_loglik_and_grad(
        theta_p, y, fam_idx, gh_x, gh_log_w, False
    )
    grad_fd = np.zeros_like(grad_ana)
    eps_g = 1e-6
    for idx in range(26):
        lo = -DEFAULT_ETA_BOUND if idx < 24 else -DEFAULT_SIGMA_BOUND
        hi = DEFAULT_ETA_BOUND if idx < 24 else DEFAULT_SIGMA_BOUND
        if theta_p[idx] - eps_g < lo:
            xp = theta_p.copy()
            xp[idx] += eps_g
            f0, _ = _glmm_neg_loglik_and_grad(theta_p, y, fam_idx, gh_x, gh_log_w, False)
            f1, _ = _glmm_neg_loglik_and_grad(xp, y, fam_idx, gh_x, gh_log_w, False)
            grad_fd[idx] = (f1 - f0) / eps_g
        elif theta_p[idx] + eps_g > hi:
            xm = theta_p.copy()
            xm[idx] -= eps_g
            f0, _ = _glmm_neg_loglik_and_grad(theta_p, y, fam_idx, gh_x, gh_log_w, False)
            f1, _ = _glmm_neg_loglik_and_grad(xm, y, fam_idx, gh_x, gh_log_w, False)
            grad_fd[idx] = (f0 - f1) / eps_g
        else:
            xp = theta_p.copy()
            xm = theta_p.copy()
            xp[idx] += eps_g
            xm[idx] -= eps_g
            fp, _ = _glmm_neg_loglik_and_grad(xp, y, fam_idx, gh_x, gh_log_w, False)
            fm, _ = _glmm_neg_loglik_and_grad(xm, y, fam_idx, gh_x, gh_log_w, False)
            grad_fd[idx] = (fp - fm) / (2.0 * eps_g)
    grad_check_max_err = float(np.max(np.abs(grad_ana - grad_fd)))

    # Pre-generate deterministic 500-draw family-stratified instance-cluster bootstrap indices
    rng = np.random.default_rng(seed + 100)
    fam_slices = [np.where(fam_idx == f_i)[0] for f_i in range(3)]
    all_sel_indices = [
        np.concatenate([rng.choice(sl, size=len(sl), replace=True) for sl in fam_slices])
        for _ in range(n_boot)
    ]

    n_workers = min(12, os.cpu_count() or 1, max(1, n_boot))
    if n_workers > 1 and n_boot >= 20:
        chunk_size = (n_boot + n_workers - 1) // n_workers
        chunks = [
            all_sel_indices[i : i + chunk_size] for i in range(0, n_boot, chunk_size)
        ]
        tasks = [
            (y, fam_idx, cell_labels, gh_x, gh_w, gh_log_w, theta_p, ch) for ch in chunks
        ]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            batch_results = list(pool.map(_glmm_boot_worker_batch, tasks))
        flat_results = [item for sub in batch_results for item in sub]
    else:
        flat_results = _glmm_boot_worker_batch(
            (y, fam_idx, cell_labels, gh_x, gh_w, gh_log_w, theta_p, all_sel_indices)
        )

    boot_contrasts: dict[str, list[float]] = {"H1": [], "H3": [], "H4": []}
    boot_converged = 0
    for conv_ok, h1_v, h3_v, h4_v in flat_results:
        if conv_ok:
            boot_converged += 1
        boot_contrasts["H1"].append(h1_v)
        boot_contrasts["H3"].append(h3_v)
        boot_contrasts["H4"].append(h4_v)

    cluster_boot_summary: dict[str, Any] = {
        "n_boot": n_boot,
        "seed": seed + 100,
        "n_converged": boot_converged,
        "contrasts": {},
    }
    for h_name in ("H1", "H3", "H4"):
        arr = sorted(boot_contrasts[h_name])
        b_mean = sum(arr) / len(arr)
        b_se = math.sqrt(sum((v - b_mean) ** 2 for v in arr) / (len(arr) - 1))
        lo = _linear_quantile(arr, 0.025)
        hi = _linear_quantile(arr, 0.975)
        delta_se = primary["g_computation_contrasts"][h_name]["se_delta_method"]
        cluster_boot_summary["contrasts"][h_name] = {
            "boot_mean": round(b_mean, 6),
            "boot_se": round(b_se, 6),
            "delta_method_se": delta_se,
            "se_ratio_boot_over_delta": round(b_se / delta_se, 4) if delta_se > 0 else None,
            "boot_percentile_ci95": [round(lo, 6), round(hi, 6)],
        }
        primary["g_computation_contrasts"][h_name]["se_cluster_bootstrap_500"] = round(b_se, 6)
        primary["g_computation_contrasts"][h_name]["ci95_cluster_bootstrap_500"] = [
            round(lo, 6),
            round(hi, 6),
        ]

    return {
        "formula": "logit(pass) ~ arm * family * model + (1|instance) + (1|instance:model)",
        "quadrature": {
            "method": "nested_2d_gauss_hermite",
            "n_gh_per_dim": n_gh,
            "eta_bounds": [-DEFAULT_ETA_BOUND, DEFAULT_ETA_BOUND],
            "sigma_bounds": [0.0, DEFAULT_SIGMA_BOUND],
            "analytical_vs_fd_grad_max_abs_err": round(grad_check_max_err, 10),
        },
        "separated_cells": primary["separated_cells"],
        "primary_bounded_mle": primary,
        "weakly_penalized_sensitivity": penalized,
        "cluster_bootstrap_se_crosscheck": cluster_boot_summary,
    }


# ---------------------------------------------------------------------------
# (5c) Per-Cell Exact McNemar + Newcombe (1998) Method 10 Paired Score 95% CIs
# ---------------------------------------------------------------------------
def compute_5c_mcnemar_newcombe(
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    convention: str,
) -> dict[str, Any]:
    """Compute all 18 (6 cells x 3 contrasts) exact McNemar tests + Newcombe Method 10 CIs."""
    tables: dict[str, dict[str, Any]] = {}
    n_tables = 0
    for h_name, arm_a, arm_b in BINARY_CONTRASTS:
        contrast_cells: dict[str, Any] = {}
        for fam in STAGE6_FAMILIES:
            for prof in PROFILES:
                arms = cells[(fam, prof)]
                cids = sorted(arms[arm_a].keys())
                n11 = n10 = n01 = n00 = 0
                for cid in cids:
                    ya = extract_pass_indicator(arms[arm_a][cid], convention)
                    yb = extract_pass_indicator(arms[arm_b][cid], convention)
                    if ya == 1 and yb == 1:
                        n11 += 1
                    elif ya == 1 and yb == 0:
                        n10 += 1
                    elif ya == 0 and yb == 1:
                        n01 += 1
                    else:
                        n00 += 1
                mc = exact_mcnemar_test(n10, n01)
                nc = newcombe_method10_paired_ci(n11, n10, n01, n00, alpha=0.05)
                cell_key = f"{fam}:{prof}"
                contrast_cells[cell_key] = {
                    "family": fam,
                    "profile": prof,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "counts": {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "n": n11 + n10 + n01 + n00},
                    "p_a": nc["p_a"],
                    "p_b": nc["p_b"],
                    "paired_diff": nc["delta"],
                    "exact_mcnemar": {
                        "n_discordant": mc["n_discordant"],
                        "p_twosided": mc["p_twosided"],
                        "p_onesided_greater": mc["p_onesided_greater"],
                        "p_onesided_less": mc["p_onesided_less"],
                    },
                    "newcombe_method10": {
                        "phi": nc["phi"],
                        "zero_marginal_boundary": nc["zero_marginal_boundary"],
                        "wilson_a_ci95": nc["wilson_a_ci95"],
                        "wilson_b_ci95": nc["wilson_b_ci95"],
                        "ci95": nc["ci95"],
                    },
                }
                n_tables += 1
        tables[h_name] = contrast_cells

    return {
        "n_cells": 6,
        "n_contrasts": len(BINARY_CONTRASTS),
        "n_tables_total": n_tables,
        "contrasts": tables,
    }


# ---------------------------------------------------------------------------
# (5d) Stratified Paired Wilcoxon Signed-Rank + van Elteren + Hodges-Lehmann (H2)
# ---------------------------------------------------------------------------
def compute_5d_h2_rank_tests(
    cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    """Compute stratified paired Wilcoxon, van Elteren rank-sum, and Hodges-Lehmann for H2."""
    strata_log_diffs: dict[str, list[float]] = {}
    strata_raw_diffs: dict[str, list[float]] = {}
    strata_two_sample: dict[str, tuple[list[float], list[float]]] = {}

    fam_clustered_log_diffs: dict[str, list[float]] = {}
    fam_clustered_raw_diffs: dict[str, list[float]] = {}

    for fam in STAGE6_FAMILIES:
        cids = sorted(cells[(fam, PROFILES[0])]["a7_active"].keys())
        inst_log_sum = [0.0] * len(cids)
        inst_raw_sum = [0.0] * len(cids)
        for prof in PROFILES:
            arms = cells[(fam, prof)]
            skey = f"{fam}:{prof}"
            tok7: list[float] = []
            tok5: list[float] = []
            ldiffs: list[float] = []
            rdiffs: list[float] = []
            for idx, cid in enumerate(cids):
                t7 = float(int(arms["a7_active"][cid]["completion_tokens"]))
                t5 = float(int(arms["a5_passive_ksys"][cid]["completion_tokens"]))
                tok7.append(t7)
                tok5.append(t5)
                ld = math.log(t7) - math.log(t5)
                rd = t7 - t5
                ldiffs.append(ld)
                rdiffs.append(rd)
                inst_log_sum[idx] += ld
                inst_raw_sum[idx] += rd
            strata_log_diffs[skey] = ldiffs
            strata_raw_diffs[skey] = rdiffs
            strata_two_sample[skey] = (tok7, tok5)
        fam_clustered_log_diffs[fam] = [x / len(PROFILES) for x in inst_log_sum]
        fam_clustered_raw_diffs[fam] = [x / len(PROFILES) for x in inst_raw_sum]

    return {
        "endpoint": "H2_completion_tokens_a7_vs_a5",
        "note": (
            "completion_tokens are identical under archived_answer_only and strict_itt_in_budget "
            "(0 transport_error rows in Stage 6 core 4-arm data)."
        ),
        "paired_stratified_wilcoxon_6_strata": {
            "log_token_scale": stratified_wilcoxon_and_hl(
                strata_log_diffs, alpha=0.05, exponentiate=True
            ),
            "raw_token_scale": stratified_wilcoxon_and_hl(
                strata_raw_diffs, alpha=0.05, exponentiate=False
            ),
        },
        "paired_instance_clustered_wilcoxon_3_families": {
            "note": (
                "Auxiliary cross-check averaging paired differences across models within each "
                "shared benchmark instance (100 independent instances per family x 3 families)."
            ),
            "log_token_scale": stratified_wilcoxon_and_hl(
                fam_clustered_log_diffs, alpha=0.05, exponentiate=True
            ),
            "raw_token_scale": stratified_wilcoxon_and_hl(
                fam_clustered_raw_diffs, alpha=0.05, exponentiate=False
            ),
        },
        "two_sample_stratified_van_elteren_6_strata": van_elteren_stratified_ranksum(
            strata_two_sample
        ),
    }


# ---------------------------------------------------------------------------
# Exploratory Fig. 1 Efficiency & Per-Turn Decomposition (RESEARCH_REVIEW.md)
# ---------------------------------------------------------------------------
TURN_BUCKETS: tuple[str, ...] = ("turn_1", "turn_2", "turns_3_5", "turns_6_plus")


def _turn_bucket_for_step(step: int) -> str:
    if step <= 1:
        return "turn_1"
    if step == 2:
        return "turn_2"
    if step <= 5:
        return "turns_3_5"
    return "turns_6_plus"


def _summarize_suite_record_metrics(
    cells_pair: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    families: tuple[str, ...],
) -> dict[str, Any]:
    """Compute Stage 6 or P2b Fig. 1 clustered Wald GMRs for tokens, seconds, and turns."""
    out: dict[str, Any] = {}
    n_pairs = sum(
        len(cells_pair[(fam, prof)]["a7_active"])
        for fam in families
        for prof in PROFILES
    )
    for metric in ("completion_tokens", "seconds", "llm_turns"):
        diffs: dict[tuple[str, str], dict[str, float]] = {}
        tot_a7 = 0.0
        tot_a5 = 0.0
        per_family_totals: dict[str, dict[str, float]] = {}
        per_cell_totals: dict[str, dict[str, float]] = {}

        for fam in families:
            fam_a7 = 0.0
            fam_a5 = 0.0
            for prof in PROFILES:
                d_a7 = cells_pair[(fam, prof)]["a7_active"]
                d_a5 = cells_pair[(fam, prof)]["a5_passive_ksys"]
                cids = sorted(d_a7.keys())
                diffs[(fam, prof)] = {}
                c_a7 = 0.0
                c_a5 = 0.0
                for cid in cids:
                    v7 = float(d_a7[cid][metric])
                    v5 = float(d_a5[cid][metric])
                    if v7 <= 0.0 or v5 <= 0.0:
                        raise ValueError(
                            f"Non-positive {metric} for {fam}:{prof}:{cid}: a7={v7}, a5={v5}"
                        )
                    c_a7 += v7
                    c_a5 += v5
                    diffs[(fam, prof)][cid] = math.log(v7) - math.log(v5)
                fam_a7 += c_a7
                fam_a5 += c_a5
                tot_a7 += c_a7
                tot_a5 += c_a5
                per_cell_totals[f"{fam}:{prof}"] = {
                    "n_pairs": len(cids),
                    "a7_total": round(c_a7, 2),
                    "a5_total": round(c_a5, 2),
                    "a7_mean": round(c_a7 / len(cids), 4),
                    "a5_mean": round(c_a5 / len(cids), 4),
                    "arith_ratio_a7_over_a5": round(c_a7 / c_a5, 6),
                }
            n_fam = sum(len(cells_pair[(fam, p)]["a7_active"]) for p in PROFILES)
            per_family_totals[fam] = {
                "n_pairs": n_fam,
                "a7_total": round(fam_a7, 2),
                "a5_total": round(fam_a5, 2),
                "a7_mean": round(fam_a7 / n_fam, 4),
                "a5_mean": round(fam_a5 / n_fam, 4),
                "arith_ratio_a7_over_a5": round(fam_a7 / fam_a5, 6),
            }

        w = clustered_wald_from_cells(diffs, direction="less")
        entry: dict[str, Any] = {
            "n_pairs": n_pairs,
            "a7_total": int(round(tot_a7)) if metric != "seconds" else round(tot_a7, 2),
            "a5_total": int(round(tot_a5)) if metric != "seconds" else round(tot_a5, 2),
            "a7_arithmetic_mean": round(tot_a7 / n_pairs, 4),
            "a5_arithmetic_mean": round(tot_a5 / n_pairs, 4),
            "arithmetic_mean_diff_a7_minus_a5": round((tot_a7 - tot_a5) / n_pairs, 4),
            "arithmetic_total_ratio_a7_over_a5": round(tot_a7 / tot_a5, 6),
            "log_theta": w["theta"],
            "log_se": w["se"],
            "gmr": round(math.exp(w["theta"]), 4),
            "gmr_ci95": [
                round(math.exp(w["ci95"][0]), 4),
                round(math.exp(w["ci95"][1]), 4),
            ],
            "gmr_exact_6dp": round(math.exp(w["theta"]), 6),
            "gmr_ci95_6dp": [
                round(math.exp(w["ci95"][0]), 6),
                round(math.exp(w["ci95"][1]), 6),
            ],
            "family_gmr": {f: round(math.exp(v), 4) for f, v in w["family_means"].items()},
            "cell_gmr": {c: round(math.exp(v), 4) for c, v in w["cell_means"].items()},
            "per_family_totals": per_family_totals,
            "per_cell_totals": per_cell_totals,
        }
        if metric == "seconds":
            entry["caveat"] = (
                "Wall-clock seconds depend on vLLM serving concurrency and load; "
                "not directly convertible to GPU billing or deployment cost."
            )
        out[metric] = entry
    return out


def _empty_decomp_acc() -> dict[str, Any]:
    return {
        "n_trajectories": 0,
        "n_llm_turns": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "non_reasoning_tokens": 0,
        "n_tool_execs": 0,
        "command_chars": 0,
        "command_lines": 0,
    }


def _finalize_decomp_acc(acc: dict[str, Any]) -> dict[str, Any]:
    nt = acc["n_trajectories"]
    nl = acc["n_llm_turns"]
    ne = acc["n_tool_execs"]
    ct = acc["completion_tokens"]
    rt = acc["reasoning_tokens"]
    nrt = acc["non_reasoning_tokens"]
    return {
        "n_trajectories": nt,
        "n_llm_turns": nl,
        "n_tool_execs": ne,
        "completion_tokens_total": ct,
        "reasoning_tokens_total": rt,
        "non_reasoning_tokens_total": nrt,
        "reasoning_share_of_completion": round(rt / ct, 6) if ct > 0 else None,
        "non_reasoning_share_of_completion": round(nrt / ct, 6) if ct > 0 else None,
        "command_chars_total": acc["command_chars"],
        "command_lines_total": acc["command_lines"],
        "per_trajectory_means": {
            "llm_turns": round(nl / nt, 4) if nt > 0 else None,
            "tool_execs": round(ne / nt, 4) if nt > 0 else None,
            "completion_tokens": round(ct / nt, 2) if nt > 0 else None,
            "reasoning_tokens": round(rt / nt, 2) if nt > 0 else None,
            "non_reasoning_tokens": round(nrt / nt, 2) if nt > 0 else None,
            "command_chars": round(acc["command_chars"] / nt, 2) if nt > 0 else None,
            "command_lines": round(acc["command_lines"] / nt, 2) if nt > 0 else None,
        },
        "per_turn_means": {
            "completion_tokens": round(ct / nl, 2) if nl > 0 else None,
            "reasoning_tokens": round(rt / nl, 2) if nl > 0 else None,
            "non_reasoning_tokens": round(nrt / nl, 2) if nl > 0 else None,
            "command_chars_per_turn": round(acc["command_chars"] / nl, 2) if nl > 0 else None,
            "command_lines_per_turn": round(acc["command_lines"] / nl, 2) if nl > 0 else None,
            "command_chars_per_tool_exec": round(acc["command_chars"] / ne, 2) if ne > 0 else None,
            "command_lines_per_tool_exec": round(acc["command_lines"] / ne, 2) if ne > 0 else None,
        },
    }


def _delta_summary_a7_vs_a5(a7_fin: dict[str, Any], a5_fin: dict[str, Any]) -> dict[str, Any]:
    d_ct = a7_fin["completion_tokens_total"] - a5_fin["completion_tokens_total"]
    d_rt = a7_fin["reasoning_tokens_total"] - a5_fin["reasoning_tokens_total"]
    d_nrt = a7_fin["non_reasoning_tokens_total"] - a5_fin["non_reasoning_tokens_total"]
    d_ch = a7_fin["command_chars_total"] - a5_fin["command_chars_total"]
    d_ln = a7_fin["command_lines_total"] - a5_fin["command_lines_total"]
    nt = a7_fin["n_trajectories"]
    return {
        "delta_completion_tokens_total": d_ct,
        "delta_reasoning_tokens_total": d_rt,
        "delta_non_reasoning_tokens_total": d_nrt,
        "reasoning_share_of_delta_completion": round(d_rt / d_ct, 6) if d_ct != 0 else None,
        "non_reasoning_share_of_delta_completion": round(d_nrt / d_ct, 6) if d_ct != 0 else None,
        "delta_completion_tokens_per_traj": round(d_ct / nt, 2) if nt > 0 else None,
        "delta_reasoning_tokens_per_traj": round(d_rt / nt, 2) if nt > 0 else None,
        "delta_non_reasoning_tokens_per_traj": round(d_nrt / nt, 2) if nt > 0 else None,
        "delta_command_chars_per_traj": round(d_ch / nt, 2) if nt > 0 else None,
        "delta_command_lines_per_traj": round(d_ln / nt, 2) if nt > 0 else None,
        "ratio_reasoning_a7_over_a5": round(
            a7_fin["reasoning_tokens_total"] / a5_fin["reasoning_tokens_total"], 6
        )
        if a5_fin["reasoning_tokens_total"] > 0
        else None,
        "ratio_non_reasoning_a7_over_a5": round(
            a7_fin["non_reasoning_tokens_total"] / a5_fin["non_reasoning_tokens_total"], 6
        )
        if a5_fin["non_reasoning_tokens_total"] > 0
        else None,
        "ratio_command_chars_a7_over_a5": round(
            a7_fin["command_chars_total"] / a5_fin["command_chars_total"], 6
        )
        if a5_fin["command_chars_total"] > 0
        else None,
        "ratio_command_lines_a7_over_a5": round(
            a7_fin["command_lines_total"] / a5_fin["command_lines_total"], 6
        )
        if a5_fin["command_lines_total"] > 0
        else None,
    }


def _decompose_suite_logs(
    cells_pair: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    families: tuple[str, ...],
    runs_root: Path,
    repo_rel_runs_label: str,
) -> dict[str, Any]:
    """Parse `log.jsonl` across all `(a7_active, a5_passive_ksys)` trajectories in a suite."""
    overall: dict[str, dict[str, Any]] = {
        "a7_active": _empty_decomp_acc(),
        "a5_passive_ksys": _empty_decomp_acc(),
    }
    by_family: dict[str, dict[str, dict[str, Any]]] = {
        fam: {"a7_active": _empty_decomp_acc(), "a5_passive_ksys": _empty_decomp_acc()}
        for fam in families
    }
    by_model: dict[str, dict[str, dict[str, Any]]] = {
        prof: {"a7_active": _empty_decomp_acc(), "a5_passive_ksys": _empty_decomp_acc()}
        for prof in PROFILES
    }
    by_cell: dict[str, dict[str, dict[str, Any]]] = {
        f"{fam}:{prof}": {"a7_active": _empty_decomp_acc(), "a5_passive_ksys": _empty_decomp_acc()}
        for fam in families
        for prof in PROFILES
    }
    by_bucket: dict[str, dict[str, dict[str, Any]]] = {
        b: {"a7_active": _empty_decomp_acc(), "a5_passive_ksys": _empty_decomp_acc()}
        for b in TURN_BUCKETS
    }

    # Per-trajectory positive values for paired log-ratio GMR of reasoning & non-reasoning tokens
    traj_metrics: dict[tuple[str, str], dict[str, dict[str, dict[str, int]]]] = {}
    n_expected = 0
    n_found = 0
    n_reconciled_exact = 0

    for fam in families:
        for prof in PROFILES:
            cell = (fam, prof)
            traj_metrics[cell] = {"a7_active": {}, "a5_passive_ksys": {}}
            for arm in ("a7_active", "a5_passive_ksys"):
                for cid, rec in sorted(cells_pair[cell][arm].items()):
                    n_expected += 1
                    lp = runs_root / prof / fam / arm / cid / "log.jsonl"
                    if not lp.is_file():
                        continue
                    n_found += 1

                    t_ct = 0
                    t_rt = 0
                    t_nrt = 0
                    t_turns = 0
                    t_execs = 0
                    t_chars = 0
                    t_lines = 0

                    for line in lp.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        ev = json.loads(line)
                        ev_type = ev.get("event")
                        step = int(ev.get("step") or 1)
                        bkt = _turn_bucket_for_step(step)
                        if ev_type == "llm_turn":
                            usage = ev.get("usage") or {}
                            ct = int(usage.get("completion_tokens") or 0)
                            det = usage.get("completion_tokens_details") or {}
                            rt = int(det.get("reasoning_tokens") or 0)
                            nrt = ct - rt
                            t_turns += 1
                            t_ct += ct
                            t_rt += rt
                            t_nrt += nrt
                            b_acc = by_bucket[bkt][arm]
                            b_acc["n_llm_turns"] += 1
                            b_acc["completion_tokens"] += ct
                            b_acc["reasoning_tokens"] += rt
                            b_acc["non_reasoning_tokens"] += nrt
                        elif ev_type == "tool_exec":
                            cmd = str(ev.get("command") or "")
                            ch = len(cmd)
                            ln = len(cmd.splitlines()) if cmd else 0
                            t_execs += 1
                            t_chars += ch
                            t_lines += ln
                            b_acc = by_bucket[bkt][arm]
                            b_acc["n_tool_execs"] += 1
                            b_acc["command_chars"] += ch
                            b_acc["command_lines"] += ln

                    if t_ct == int(rec["completion_tokens"]):
                        n_reconciled_exact += 1

                    traj_metrics[cell][arm][cid] = {
                        "completion_tokens": t_ct,
                        "reasoning_tokens": t_rt,
                        "non_reasoning_tokens": t_nrt,
                        "command_chars": t_chars,
                        "command_lines": t_lines,
                    }

                    for acc in (
                        overall[arm],
                        by_family[fam][arm],
                        by_model[prof][arm],
                        by_cell[f"{fam}:{prof}"][arm],
                    ):
                        acc["n_trajectories"] += 1
                        acc["n_llm_turns"] += t_turns
                        acc["completion_tokens"] += t_ct
                        acc["reasoning_tokens"] += t_rt
                        acc["non_reasoning_tokens"] += t_nrt
                        acc["n_tool_execs"] += t_execs
                        acc["command_chars"] += t_chars
                        acc["command_lines"] += t_lines

                    for bkt in TURN_BUCKETS:
                        by_bucket[bkt][arm]["n_trajectories"] += 1

    # Clustered Wald GMR on trajectory-level reasoning_tokens, non_reasoning_tokens, command_chars
    component_gmrs: dict[str, Any] = {}
    if n_found == n_expected and n_found > 0:
        for comp in ("reasoning_tokens", "non_reasoning_tokens", "command_chars", "command_lines"):
            diffs: dict[tuple[str, str], dict[str, float]] = {}
            n_zero_clamped = 0
            for fam in families:
                for prof in PROFILES:
                    cell = (fam, prof)
                    diffs[cell] = {}
                    for cid in sorted(traj_metrics[cell]["a7_active"].keys()):
                        v7 = traj_metrics[cell]["a7_active"][cid][comp]
                        v5 = traj_metrics[cell]["a5_passive_ksys"][cid][comp]
                        if v7 <= 0 or v5 <= 0:
                            n_zero_clamped += 1
                            v7 = max(1, v7)
                            v5 = max(1, v5)
                        diffs[cell][cid] = math.log(float(v7)) - math.log(float(v5))
            w = clustered_wald_from_cells(diffs, direction="less")
            component_gmrs[comp] = {
                "gmr": round(math.exp(w["theta"]), 4),
                "gmr_ci95": [
                    round(math.exp(w["ci95"][0]), 4),
                    round(math.exp(w["ci95"][1]), 4),
                ],
                "family_gmr": {f: round(math.exp(v), 4) for f, v in w["family_means"].items()},
                "n_pairs_floor1_clamped": n_zero_clamped,
            }

    def _pair_block(d: dict[str, dict[str, Any]]) -> dict[str, Any]:
        f7 = _finalize_decomp_acc(d["a7_active"])
        f5 = _finalize_decomp_acc(d["a5_passive_ksys"])
        return {
            "a7_active": f7,
            "a5_passive_ksys": f5,
            "delta_a7_minus_a5": _delta_summary_a7_vs_a5(f7, f5),
        }

    return {
        "logs_source_rel": repo_rel_runs_label,
        "logs_available": bool(n_found == n_expected and n_expected > 0),
        "n_trajectories_expected": n_expected,
        "n_trajectories_parsed": n_found,
        "n_trajectories_exact_token_reconciled": n_reconciled_exact,
        "component_gmrs": component_gmrs,
        "overall": _pair_block(overall),
        "by_family": {fam: _pair_block(by_family[fam]) for fam in families},
        "by_model": {prof: _pair_block(by_model[prof]) for prof in PROFILES},
        "by_cell": {f"{fam}:{prof}": _pair_block(by_cell[f"{fam}:{prof}"]) for fam in families for prof in PROFILES},
        "by_turn_bucket": {bkt: _pair_block(by_bucket[bkt]) for bkt in TURN_BUCKETS},
    }


def compute_efficiency_and_per_turn_decomposition(
    repo_root: Path,
    stage6_cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]],
    *,
    stage6_runs_root: Path | None = None,
    p2b_runs_root: Path | None = None,
) -> dict[str, Any]:
    """Compute exploratory Fig. 1 efficiency metrics + log.jsonl per-turn decomposition."""
    # P2b public records
    p2b_path = repo_root / "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json"
    p2b_raw = json.loads(p2b_path.read_text(encoding="utf-8"))
    p2b_cells: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}
    for fam in P2B_FAMILIES:
        for prof in PROFILES:
            p2b_cells[(fam, prof)] = {
                "a7_active": p2b_raw[fam][prof]["a7_active"],
                "a5_passive_ksys": p2b_raw[fam][prof]["a5_passive_ksys"],
            }

    s6_records_summary = _summarize_suite_record_metrics(stage6_cells, STAGE6_FAMILIES)
    p2b_records_summary = _summarize_suite_record_metrics(p2b_cells, P2B_FAMILIES)

    s6_logs_dir = stage6_runs_root if stage6_runs_root is not None else (repo_root / "runs/rq2_confirmatory")
    p2b_logs_dir = p2b_runs_root if p2b_runs_root is not None else (repo_root / "runs/rq2_p2b_confirmatory")

    s6_per_turn = (
        _decompose_suite_logs(stage6_cells, STAGE6_FAMILIES, s6_logs_dir, "runs/rq2_confirmatory")
        if s6_logs_dir.is_dir()
        else {"logs_source_rel": "runs/rq2_confirmatory", "logs_available": False}
    )
    p2b_per_turn = (
        _decompose_suite_logs(p2b_cells, P2B_FAMILIES, p2b_logs_dir, "runs/rq2_p2b_confirmatory")
        if p2b_logs_dir.is_dir()
        else {"logs_source_rel": "runs/rq2_p2b_confirmatory", "logs_available": False}
    )

    return {
        "status": "exploratory_post_hoc",
        "methodological_note": (
            "Descriptive/exploratory post-hoc decomposition complementing RESEARCH_REVIEW.md Fig. 1 "
            "(not a preregistered confirmatory test). Wall-clock seconds reflect serving concurrency "
            "and load and must not be converted directly into GPU billing."
        ),
        "stage6_rns_600_pairs": {
            "source_records_rel": "results/rq2_confirmatory/{qwen4,gemma4}/{R,N,S}/rq2_records.json",
            "record_level_metrics": s6_records_summary,
            "per_turn_log_decomposition": s6_per_turn,
        },
        "p2b_pfh_300_pairs": {
            "source_records_rel": "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json",
            "record_level_metrics": p2b_records_summary,
            "per_turn_log_decomposition": p2b_per_turn,
        },
    }


# ---------------------------------------------------------------------------
# P3 Break-Even Reuse Specification (RESEARCH_REVIEW.md §4 L164)
# ---------------------------------------------------------------------------
def build_p3_breakeven_reuse_specification(repo_root: Path) -> dict[str, Any]:
    """Pre-populate P3 interim offline numerator totals and document break-even formula."""
    p3_path = repo_root / "results/rq2_p3_self_authoring_matrix_interim.json"
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))

    def _tok_totals(row: dict[str, Any]) -> dict[str, float]:
        at = row.get("authoring_tokens") or {}
        vt = row.get("verification_eval_tokens") or {}
        auth_comp = int(at.get("completion_tokens") or 0)
        auth_prompt = int(at.get("prompt_tokens") or 0)
        auth_reason = int(at.get("reasoning_tokens") or 0)
        ver_comp = int(vt.get("completion_tokens") or 0)
        ver_prompt = int(vt.get("prompt_tokens") or 0)
        ver_reason = int(vt.get("reasoning_tokens") or 0)
        return {
            "authoring_completion_tokens": auth_comp,
            "authoring_prompt_tokens": auth_prompt,
            "authoring_reasoning_tokens": auth_reason,
            "verification_completion_tokens": ver_comp,
            "verification_prompt_tokens": ver_prompt,
            "verification_reasoning_tokens": ver_reason,
            "total_completion_tokens": auth_comp + ver_comp,
            "total_prompt_tokens": auth_prompt + ver_prompt,
            "total_all_tokens": auth_comp + ver_comp + auth_prompt + ver_prompt,
            "wall_seconds": float(row.get("wall_seconds") or 0.0),
            "est_cost_usd": float(row.get("est_cost_usd") or 0.0),
        }

    def _agg_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        keys = (
            "authoring_completion_tokens",
            "authoring_prompt_tokens",
            "authoring_reasoning_tokens",
            "verification_completion_tokens",
            "verification_prompt_tokens",
            "verification_reasoning_tokens",
            "total_completion_tokens",
            "total_prompt_tokens",
            "total_all_tokens",
            "wall_seconds",
            "est_cost_usd",
        )
        acc = {k: 0.0 for k in keys}
        for r in rows:
            t = _tok_totals(r)
            for k in keys:
                acc[k] += t[k]
        return {
            "n_sessions": len(rows),
            "authoring_completion_tokens": int(acc["authoring_completion_tokens"]),
            "authoring_prompt_tokens": int(acc["authoring_prompt_tokens"]),
            "authoring_reasoning_tokens": int(acc["authoring_reasoning_tokens"]),
            "verification_completion_tokens": int(acc["verification_completion_tokens"]),
            "verification_prompt_tokens": int(acc["verification_prompt_tokens"]),
            "verification_reasoning_tokens": int(acc["verification_reasoning_tokens"]),
            "total_completion_tokens": int(acc["total_completion_tokens"]),
            "total_prompt_tokens": int(acc["total_prompt_tokens"]),
            "total_all_tokens": int(acc["total_all_tokens"]),
            "wall_seconds": round(acc["wall_seconds"], 2),
            "est_cost_usd": round(acc["est_cost_usd"], 6),
        }

    tool_rows = p3["tool_artifacts_5signal_matrix"]
    text_rows = p3["text_artifacts_summary"]
    hist_12k = p3["historical_12k_truncated_archive"]

    sc_completed = [
        r for r in tool_rows if r["arm"] == "tool_SelfCompile" and r.get("status") == "completed"
    ]
    sc_pending = [
        r for r in tool_rows if r["arm"] == "tool_SelfCompile" and r.get("status") != "completed"
    ]
    sr_completed = [r for r in text_rows if r["arm"] == "text_SelfRefine"]
    frontier_tool = [r for r in tool_rows if r["arm"] == "tool_F"]

    # Per (profile, family) matched breakdown including 12k truncated retries
    per_cell: dict[str, Any] = {}
    matched_sc_rows: list[dict[str, Any]] = []
    matched_sc_12k_rows: list[dict[str, Any]] = []
    matched_sr_rows: list[dict[str, Any]] = []

    for prof in PROFILES:
        for fam in STAGE6_FAMILIES:
            cell_key = f"{prof}:{fam}"
            c_sc = [r for r in sc_completed if r["profile"] == prof and r["family"] == fam]
            c_sc_pend = [r for r in sc_pending if r["profile"] == prof and r["family"] == fam]
            c_12k = [r for r in hist_12k if r["profile"] == prof and r["family"] == fam]
            c_sr = [r for r in sr_completed if r["profile"] == prof and r["family"] == fam]

            agg_sc_curr = _agg_rows(c_sc)
            agg_sc_12k = _agg_rows(c_12k)
            agg_sc_full = _agg_rows(c_sc + c_12k)
            agg_sr = _agg_rows(c_sr)

            is_matched = len(c_sc) == 3 and len(c_sc_pend) == 0 and len(c_sr) == 3
            if is_matched:
                matched_sc_rows.extend(c_sc)
                matched_sc_12k_rows.extend(c_12k)
                matched_sr_rows.extend(c_sr)

            per_cell[cell_key] = {
                "matched_complete": is_matched,
                "n_tool_completed": len(c_sc),
                "n_tool_pending": len(c_sc_pend),
                "n_tool_12k_truncated_archived": len(c_12k),
                "n_text_completed": len(c_sr),
                "tool_self_compile_current_only": agg_sc_curr,
                "tool_self_compile_12k_truncated": agg_sc_12k,
                "tool_self_compile_full_accounting": agg_sc_full,
                "text_self_refine_full_accounting": agg_sr,
                "delta_offline_full_accounting": {
                    "completion_tokens": agg_sc_full["total_completion_tokens"]
                    - agg_sr["total_completion_tokens"],
                    "all_tokens": agg_sc_full["total_all_tokens"] - agg_sr["total_all_tokens"],
                    "wall_seconds": round(agg_sc_full["wall_seconds"] - agg_sr["wall_seconds"], 2),
                }
                if is_matched
                else None,
            }

    matched_sc_full_agg = _agg_rows(matched_sc_rows + matched_sc_12k_rows)
    matched_sc_curr_agg = _agg_rows(matched_sc_rows)
    matched_sr_agg = _agg_rows(matched_sr_rows)
    all_12k_agg = _agg_rows(hist_12k)
    all_sc_curr_agg = _agg_rows(sc_completed)
    all_sc_full_agg = _agg_rows(sc_completed + hist_12k)
    all_sr_agg = _agg_rows(sr_completed)
    frontier_agg = _agg_rows(frontier_tool)

    return {
        "status": "exploratory_post_hoc",
        "source_artifact_rel": "results/rq2_p3_self_authoring_matrix_interim.json",
        "source_artifact_report_sha256": p3.get("report_sha256"),
        "eval_runs_executed": p3.get("eval_runs_executed", 0),
        "eval_runs_planned": p3.get("eval_runs_planned", 1440),
        "formula_specification": {
            "helper_function": "scripts.compute_stage6_appendix_stats.compute_breakeven_reuse_k",
            "formula": "ceil((offline_tool_cost - offline_text_cost) / (per_task_text_mean - per_task_tool_mean))",
            "preconditions": [
                "min_accuracy_met == True (pre-specified minimum holdout accuracy threshold satisfied)",
                "All four inputs are same-unit arithmetic means/totals (completion_tokens, total_tokens, or USD/CU); GMR MUST NOT be substituted directly",
                "Numerator includes ALL offline authoring rounds, 6-example verification rollouts, 12,288-truncated attempts, and 32,768 retries",
                "Returns 0 if min_accuracy_met and per_task_text_mean > per_task_tool_mean and offline_tool_cost <= offline_text_cost",
                "Returns None ('never_breaks_even') if min_accuracy_met is False or per_task_text_mean <= per_task_tool_mean",
            ],
        },
        "interim_offline_numerators": {
            "note": (
                "Interim accounting prior to P3 holdout evaluation (0/1,440 eval runs executed; "
                "qwen4:S tool_SelfCompile 3 sessions pending_next_vm). Per-task denominator "
                "(per_task_text_mean - per_task_tool_mean) is null until P3 holdout runs complete."
            ),
            "per_task_denominator_status": "pending_p3_holdout_eval_0_of_1440",
            "matched_5_cells_excluding_pending_qwen4_S": {
                "cells_included": ["qwen4:R", "qwen4:N", "gemma4:R", "gemma4:N", "gemma4:S"],
                "tool_self_compile_current_15": matched_sc_curr_agg,
                "tool_self_compile_12k_truncated_7": _agg_rows(matched_sc_12k_rows),
                "tool_self_compile_full_accounting": matched_sc_full_agg,
                "text_self_refine_15": matched_sr_agg,
                "delta_offline_full_accounting_tool_minus_text": {
                    "completion_tokens": matched_sc_full_agg["total_completion_tokens"]
                    - matched_sr_agg["total_completion_tokens"],
                    "all_tokens": matched_sc_full_agg["total_all_tokens"]
                    - matched_sr_agg["total_all_tokens"],
                    "wall_seconds": round(
                        matched_sc_full_agg["wall_seconds"] - matched_sr_agg["wall_seconds"], 2
                    ),
                },
            },
            "all_archived_totals_including_pending_qwen4_S_12k": {
                "tool_self_compile_current_15": all_sc_curr_agg,
                "tool_self_compile_all_10_12k_truncated": all_12k_agg,
                "tool_self_compile_full_accounting_to_date": all_sc_full_agg,
                "text_self_refine_all_18": all_sr_agg,
                "frontier_paired_sessions_9": {
                    **frontier_agg,
                    "note": (
                        "Frontier tool_F and text_F were authored in the same 9 paired sessions "
                        "(total combined frontier spend USD 9.740153; not split separately between tool_F and text_F)."
                    ),
                },
            },
            "per_cell": per_cell,
        },
    }


# ---------------------------------------------------------------------------
# Coverage Ledger for PREREG_V1.md §4.4
# ---------------------------------------------------------------------------
def build_prereg_v1_section_4_4_coverage_ledger(repo_root: Path) -> dict[str, Any]:
    """Document complete coverage of all 5 items in `docs/PREREG_V1.md` §4.4 (L289-295)."""
    cr_path = repo_root / "results/rq2_confirmatory/confirmatory_report.json"
    si_path = repo_root / "results/rq2_confirmatory/confirmatory_report_strict_itt.json"
    cr = json.loads(cr_path.read_text(encoding="utf-8"))
    si = json.loads(si_path.read_text(encoding="utf-8"))

    return {
        "prereg_reference": "docs/PREREG_V1.md §4.4 (lines 289-295)",
        "all_5_items_covered": True,
        "items": {
            "item_1_missingness_sensitivities": {
                "description": "sensitivity.itt_transport_missing_as_fail & sensitivity.wall_timeout_as_missing",
                "status": "archived_prior",
                "artifacts": [
                    "results/rq2_confirmatory/confirmatory_report.json",
                    "results/rq2_confirmatory/confirmatory_report_strict_itt.json",
                ],
                "verified_keys_present": sorted(cr.get("sensitivity", {}).keys()),
                "strict_itt_verified_keys_present": sorted(
                    si.get("strict_itt_report", {}).get("sensitivity", {}).keys()
                ),
            },
            "item_2_pigeot_3arm_retention": {
                "description": "Pigeot et al. (2003) 3-arm retention ratio (10,000-draw clustered bootstrap, seed=20261211)",
                "status": "archived_prior",
                "artifacts": [
                    "results/rq2_confirmatory/confirmatory_report.json",
                    "results/rq2_confirmatory/confirmatory_report_strict_itt.json",
                ],
                "archived_retention_ratio": cr["pigeot_3arm_retention"]["retention_ratio"],
                "archived_retention_ci95": cr["pigeot_3arm_retention"]["retention_ci95"],
                "strict_itt_retention_ratio": si["strict_itt_report"]["pigeot_3arm_retention"][
                    "retention_ratio"
                ],
                "strict_itt_retention_ci95": si["strict_itt_report"]["pigeot_3arm_retention"][
                    "retention_ci95"
                ],
            },
            "item_3_leave_one_cell_out_H1": {
                "description": "Leave-one-cell-out descriptive H1 non-inferiority across all 6 cells",
                "status": "archived_prior",
                "artifacts": [
                    "results/rq2_confirmatory/confirmatory_report.json",
                    "results/rq2_confirmatory/confirmatory_report_strict_itt.json",
                ],
                "n_cells_checked": len(cr["descriptive"]["leave_one_cell_out_H1"]),
                "includes_drop_S_gemma4": "drop_S_gemma4"
                in cr["descriptive"]["leave_one_cell_out_H1"],
                "includes_drop_R_gemma4": "drop_R_gemma4"
                in cr["descriptive"]["leave_one_cell_out_H1"],
            },
            "item_4_direction_heterogeneity": {
                "description": "Per-cell sign consistency across 6 cells with explicit zero-cell rule",
                "status": "archived_prior",
                "artifacts": [
                    "results/rq2_confirmatory/confirmatory_report.json",
                    "results/rq2_confirmatory/confirmatory_report_strict_itt.json",
                ],
                "archived_H1_n_same_sign": cr["descriptive"]["direction_heterogeneity"]["H1"][
                    "n_same_sign"
                ],
                "strict_itt_H1_n_same_sign": si["strict_itt_report"]["descriptive"][
                    "direction_heterogeneity"
                ]["H1"]["n_same_sign"],
            },
            "item_5_appendix_robustness_checks": {
                "description": (
                    "5a: 20,000-draw instance-clustered BCa bootstrap; "
                    "5b: nested 2D GH logistic GLMM + marginal g-computation (bounded MLE & weakly penalized); "
                    "5c: 18 per-cell exact McNemar + Newcombe Method 10 paired Wilson score CIs; "
                    "5d: stratified paired Wilcoxon signed-rank + van Elteren rank-sum + Hodges-Lehmann for H2"
                ),
                "status": "archived_here",
                "artifacts": [DEFAULT_OUTPUT_REL],
                "conventions_computed": list(CONVENTIONS),
            },
        },
    }


# ---------------------------------------------------------------------------
# Full Compute Orchestrator & Pure-Stdlib `--verify-existing` Checker
# ---------------------------------------------------------------------------
def compute_full_report(
    repo_root: Path,
    *,
    stage6_runs_root: Path | None = None,
    p2b_runs_root: Path | None = None,
    n_bca_draws: int = DEFAULT_BCA_DRAWS,
    n_glmm_boot_draws: int = DEFAULT_GLMM_BOOT_DRAWS,
    n_gh: int = DEFAULT_N_GH,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute the full Stage 6 §4.4(5) appendix robustness & exploratory decomposition report."""
    import numpy as np
    import scipy

    stage6_cells = load_stage6_core_records(repo_root)
    cr = json.loads((repo_root / "results/rq2_confirmatory/confirmatory_report.json").read_text(encoding="utf-8"))
    si = json.loads(
        (repo_root / "results/rq2_confirmatory/confirmatory_report_strict_itt.json").read_text(
            encoding="utf-8"
        )
    )

    # Cross-check exact McNemar against scipy.stats.binomtest on a representative discordant pair
    from scipy.stats import binomtest

    scipy_mc_check = float(binomtest(23, 31, 0.5, alternative="two-sided").pvalue)
    stdlib_mc_check = exact_mcnemar_test(23, 8)["p_twosided"]
    if abs(scipy_mc_check - stdlib_mc_check) > 1e-12:
        raise AssertionError(
            f"McNemar stdlib vs scipy mismatch: {stdlib_mc_check} vs {scipy_mc_check}"
        )

    h2_rank_shared = compute_5d_h2_rank_tests(stage6_cells)

    by_convention: dict[str, Any] = {}
    for conv in CONVENTIONS:
        sec_5a = compute_5a_bca_bootstrap(
            stage6_cells, conv, n_boot=n_bca_draws, seed=seed
        )
        sec_5b = compute_5b_glmm(
            stage6_cells, conv, n_gh=n_gh, n_boot=n_glmm_boot_draws, seed=seed
        )
        sec_5c = compute_5c_mcnemar_newcombe(stage6_cells, conv)
        by_convention[conv] = {
            "section_5a_bca_bootstrap_20000": sec_5a,
            "section_5b_nested_2d_glmm_gcomp": sec_5b,
            "section_5c_per_cell_mcnemar_newcombe": sec_5c,
            "section_5d_h2_stratified_rank_hl": h2_rank_shared,
        }

    efficiency_decomp = compute_efficiency_and_per_turn_decomposition(
        repo_root,
        stage6_cells,
        stage6_runs_root=stage6_runs_root,
        p2b_runs_root=p2b_runs_root,
    )
    p3_breakeven = build_p3_breakeven_reuse_specification(repo_root)
    coverage_ledger = build_prereg_v1_section_4_4_coverage_ledger(repo_root)

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "script_rel": "scripts/compute_stage6_appendix_stats.py",
            "stage6_records_rel": "results/rq2_confirmatory/{qwen4,gemma4}/{R,N,S}/rq2_records.json",
            "confirmatory_report_sha256": _sha256_file(
                repo_root / "results/rq2_confirmatory/confirmatory_report.json"
            ),
            "confirmatory_strict_itt_report_sha256": si.get("report_sha256"),
            "numpy_version": str(np.__version__),
            "scipy_version": str(scipy.__version__),
            "python_version": sys.version.split()[0],
            "seed": seed,
            "n_bca_draws": n_bca_draws,
            "n_glmm_boot_draws": n_glmm_boot_draws,
            "n_gh_per_dim": n_gh,
            "mcnemar_stdlib_vs_scipy_max_err": round(abs(scipy_mc_check - stdlib_mc_check), 15),
        },
        "prereg_v1_section_4_4_coverage_ledger": coverage_ledger,
        "primary_reference_summary": {
            "archived_answer_only": {
                "H1_theta": cr["endpoints"]["H1_a7_vs_a5_ni_7p5pp"]["theta"],
                "H1_ci95": cr["endpoints"]["H1_a7_vs_a5_ni_7p5pp"]["ci95"],
                "H2_gmr": cr["endpoints"]["H2_a7_vs_a5_log_completion_tokens"]["geom_mean_ratio"],
                "H2_gmr_ci95": cr["endpoints"]["H2_a7_vs_a5_log_completion_tokens"][
                    "geom_mean_ratio_ci95"
                ],
                "H3_theta": cr["endpoints"]["H3_a5_vs_a4_knowledge"]["theta"],
                "H3_ci95": cr["endpoints"]["H3_a5_vs_a4_knowledge"]["ci95"],
                "H4_theta": cr["endpoints"]["H4_a7_vs_a6_channel"]["theta"],
                "H4_ci95": cr["endpoints"]["H4_a7_vs_a6_channel"]["ci95"],
            },
            "strict_itt_in_budget": {
                "H1_theta": si["strict_itt_report"]["endpoints"]["H1_a7_vs_a5_ni_7p5pp"]["theta"],
                "H1_ci95": si["strict_itt_report"]["endpoints"]["H1_a7_vs_a5_ni_7p5pp"]["ci95"],
                "H2_gmr": si["strict_itt_report"]["endpoints"][
                    "H2_a7_vs_a5_log_completion_tokens"
                ]["geom_mean_ratio"],
                "H2_gmr_ci95": si["strict_itt_report"]["endpoints"][
                    "H2_a7_vs_a5_log_completion_tokens"
                ]["geom_mean_ratio_ci95"],
                "H3_theta": si["strict_itt_report"]["endpoints"]["H3_a5_vs_a4_knowledge"]["theta"],
                "H3_ci95": si["strict_itt_report"]["endpoints"]["H3_a5_vs_a4_knowledge"]["ci95"],
                "H4_theta": si["strict_itt_report"]["endpoints"]["H4_a7_vs_a6_channel"]["theta"],
                "H4_ci95": si["strict_itt_report"]["endpoints"]["H4_a7_vs_a6_channel"]["ci95"],
            },
        },
        "conventions": by_convention,
        "efficiency_and_per_turn_decomposition": efficiency_decomp,
        "p3_breakeven_reuse_specification": p3_breakeven,
    }
    report = finalize_report(body)
    assert_sanitized_json(report)
    return report


def _assert_nested_close(
    got: Any,
    expected: Any,
    *,
    path: str = "",
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-15,
) -> None:
    """Recursively assert structural equality with float tolerance for cross-glibc ULP diffs."""
    if isinstance(got, bool) or isinstance(expected, bool):
        if got != expected or type(got) is not type(expected):
            raise AssertionError(f"Mismatch at {path}: got={got!r}, expected={expected!r}")
        return
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        if not math.isclose(float(got), float(expected), rel_tol=rel_tol, abs_tol=abs_tol):
            raise AssertionError(f"Float mismatch at {path}: got={got!r}, expected={expected!r}")
        return
    if type(got) is not type(expected):
        raise AssertionError(f"Type mismatch at {path}: got={type(got)}, expected={type(expected)}")
    if isinstance(got, dict):
        if set(got.keys()) != set(expected.keys()):
            raise AssertionError(
                f"Key mismatch at {path}: got={sorted(got.keys())}, expected={sorted(expected.keys())}"
            )
        for k in got:
            _assert_nested_close(
                got[k], expected[k], path=f"{path}.{k}" if path else str(k), rel_tol=rel_tol, abs_tol=abs_tol
            )
        return
    if isinstance(got, list):
        if len(got) != len(expected):
            raise AssertionError(f"Length mismatch at {path}: got={len(got)}, expected={len(expected)}")
        for i, (g_item, e_item) in enumerate(zip(got, expected)):
            _assert_nested_close(
                g_item, e_item, path=f"{path}[{i}]", rel_tol=rel_tol, abs_tol=abs_tol
            )
        return
    if got != expected:
        raise AssertionError(f"Value mismatch at {path}: got={got!r}, expected={expected!r}")


def verify_existing_report(report_path: Path, repo_root: Path) -> dict[str, Any]:
    """Pure-stdlib verification of committed `appendix_robustness_report.json`.

    Runs in a clean checkout with ZERO `numpy`/`scipy` and ZERO `runs/` access.
    Recomputes exact pure-stdlib components (5c McNemar/Newcombe, 5d stratified Wilcoxon/
    van Elteren/Hodges-Lehmann, Fig. 1 record-level GMRs, P3 interim numerators, and
    coverage ledger) directly from committed `results/` JSONs and checks full internal
    consistency of (5a) BCa and (5b) GLMM sections.
    """
    if not report_path.is_file():
        raise FileNotFoundError(f"Report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # 1. Canonical SHA-256 & path/secret hygiene
    if not verify_report_sha256(report):
        raise AssertionError("report_sha256 verification FAILED")
    assert_sanitized_json(report)

    if report.get("schema_version") != SCHEMA_VERSION:
        raise AssertionError(f"Unexpected schema_version: {report.get('schema_version')!r}")

    # 2. Coverage ledger completeness
    ledger = report["prereg_v1_section_4_4_coverage_ledger"]
    if not ledger.get("all_5_items_covered"):
        raise AssertionError("Coverage ledger does not confirm all 5 items covered")
    expected_ledger_items = {
        "item_1_missingness_sensitivities",
        "item_2_pigeot_3arm_retention",
        "item_3_leave_one_cell_out_H1",
        "item_4_direction_heterogeneity",
        "item_5_appendix_robustness_checks",
    }
    if set(ledger["items"].keys()) != expected_ledger_items:
        raise AssertionError(f"Coverage ledger item keys mismatch: {set(ledger['items'].keys())}")

    # 3. Recompute pure-stdlib sections from committed results/ and assert exact match
    stage6_cells = load_stage6_core_records(repo_root)
    expected_5d = compute_5d_h2_rank_tests(stage6_cells)
    cr = json.loads((repo_root / "results/rq2_confirmatory/confirmatory_report.json").read_text(encoding="utf-8"))
    si = json.loads(
        (repo_root / "results/rq2_confirmatory/confirmatory_report_strict_itt.json").read_text(
            encoding="utf-8"
        )
    )

    for conv in CONVENTIONS:
        cblock = report["conventions"][conv]
        ref_eps = (
            cr["endpoints"]
            if conv == "archived_answer_only"
            else si["strict_itt_report"]["endpoints"]
        )
        ref_map = {
            "H1": ref_eps["H1_a7_vs_a5_ni_7p5pp"]["theta"],
            "H2": ref_eps["H2_a7_vs_a5_log_completion_tokens"]["theta"],
            "H3": ref_eps["H3_a5_vs_a4_knowledge"]["theta"],
            "H4": ref_eps["H4_a7_vs_a6_channel"]["theta"],
        }

        # (5a) BCa checks
        s5a = cblock["section_5a_bca_bootstrap_20000"]
        if s5a["n_boot"] != DEFAULT_BCA_DRAWS or s5a["seed"] != DEFAULT_SEED:
            raise AssertionError(f"{conv} 5a n_boot/seed mismatch")
        for h_name, ref_theta in ref_map.items():
            ep = s5a["endpoints"][h_name]
            if abs(ep["theta"] - ref_theta) > 1e-5:
                raise AssertionError(f"{conv} 5a {h_name} theta mismatch: {ep['theta']} vs {ref_theta}")
            lo, hi = ep["bca_ci95"]
            if not (lo < ep["theta"] < hi):
                raise AssertionError(f"{conv} 5a {h_name} BCa CI [{lo}, {hi}] does not bracket {ep['theta']}")
            p_lo, p_hi = ep["percentile_ci95"]
            if not (p_lo < ep["theta"] < p_hi):
                raise AssertionError(f"{conv} 5a {h_name} percentile CI does not bracket theta")

        # (5b) GLMM checks
        s5b = cblock["section_5b_nested_2d_glmm_gcomp"]
        if s5b["separated_cells"] != ["S:gemma4:a4_passive"]:
            raise AssertionError(f"{conv} 5b separated_cells mismatch: {s5b['separated_cells']}")
        for fit_key in ("primary_bounded_mle", "weakly_penalized_sensitivity"):
            fit = s5b[fit_key]
            if not fit["convergence_ok"]:
                raise AssertionError(f"{conv} 5b {fit_key} did not converge")
            if not fit["hessian_diagnostics"]["hessian_positive_definite"]:
                raise AssertionError(f"{conv} 5b {fit_key} Hessian not positive definite")
            if fit_key == "weakly_penalized_sensitivity":
                if fit["hessian_diagnostics"]["n_free_interior_params"] != 26:
                    raise AssertionError(
                        f"{conv} 5b penalized fit expected 26 interior params, got "
                        f"{fit['hessian_diagnostics']['n_free_interior_params']}"
                    )
            for h_name in ("H1", "H3", "H4"):
                rd = fit["g_computation_contrasts"][h_name]["risk_diff"]
                wald_th = ref_map[h_name]
                if (rd > 0) != (wald_th > 0):
                    raise AssertionError(f"{conv} 5b {fit_key} {h_name} sign disagrees with Wald")
                if abs(rd - wald_th) > 0.02:
                    raise AssertionError(
                        f"{conv} 5b {fit_key} {h_name} risk_diff {rd} diverges >2pp from Wald {wald_th}"
                    )
        if s5b["cluster_bootstrap_se_crosscheck"]["n_boot"] != DEFAULT_GLMM_BOOT_DRAWS:
            raise AssertionError(f"{conv} 5b bootstrap draw count mismatch")

        # (5c) Exact recomputation of all 18 McNemar/Newcombe tables
        expected_5c = compute_5c_mcnemar_newcombe(stage6_cells, conv)
        _assert_nested_close(
            cblock["section_5c_per_cell_mcnemar_newcombe"],
            expected_5c,
            path=f"{conv}.5c",
        )
        if expected_5c["n_tables_total"] != 18:
            raise AssertionError(f"Expected 18 McNemar/Newcombe tables, got {expected_5c['n_tables_total']}")

        # (5d) Exact recomputation of H2 stratified rank tests + HL
        _assert_nested_close(
            cblock["section_5d_h2_stratified_rank_hl"],
            expected_5d,
            path=f"{conv}.5d",
        )
        p_wsr = expected_5d["paired_stratified_wilcoxon_6_strata"]["log_token_scale"][
            "stratified_signed_rank"
        ]["p_onesided_less"]
        p_ve = expected_5d["two_sample_stratified_van_elteren_6_strata"]["p_onesided_less"]
        if not (p_wsr < 1e-16 and p_ve < 1e-16):
            raise AssertionError(f"Expected H2 rank tests p < 1e-16, got wsr={p_wsr}, ve={p_ve}")

    # 4. Exploratory Fig. 1 record-level GMR exact check + P3 interim numerator exact check
    eff = report["efficiency_and_per_turn_decomposition"]
    if eff.get("status") != "exploratory_post_hoc":
        raise AssertionError("efficiency_and_per_turn_decomposition missing exploratory_post_hoc label")
    s6_rec = eff["stage6_rns_600_pairs"]["record_level_metrics"]
    p2b_rec = eff["p2b_pfh_300_pairs"]["record_level_metrics"]
    expected_fig1 = (
        (s6_rec["completion_tokens"]["gmr"], 0.4782),
        (s6_rec["seconds"]["gmr"], 0.5208),
        (s6_rec["llm_turns"]["gmr"], 0.9590),
        (p2b_rec["completion_tokens"]["gmr"], 0.4839),
        (p2b_rec["seconds"]["gmr"], 0.5300),
        (p2b_rec["llm_turns"]["gmr"], 1.0051),
    )
    for got, exp in expected_fig1:
        if abs(got - exp) > 1e-4:
            raise AssertionError(f"Fig. 1 GMR mismatch: got {got}, expected {exp}")

    # Recompute record-level Stage 6 & P2b metrics from committed JSONs
    p2b_path = repo_root / "results/rq2_p2b_confirmatory/p2b_confirmatory_public_records.json"
    p2b_raw = json.loads(p2b_path.read_text(encoding="utf-8"))
    p2b_cells = {
        (fam, prof): {
            "a7_active": p2b_raw[fam][prof]["a7_active"],
            "a5_passive_ksys": p2b_raw[fam][prof]["a5_passive_ksys"],
        }
        for fam in P2B_FAMILIES
        for prof in PROFILES
    }
    if s6_rec != _summarize_suite_record_metrics(stage6_cells, STAGE6_FAMILIES):
        raise AssertionError("Stage 6 record_level_metrics mismatch vs committed results")
    if p2b_rec != _summarize_suite_record_metrics(p2b_cells, P2B_FAMILIES):
        raise AssertionError("P2b record_level_metrics mismatch vs committed results")

    # Check per-turn log decomposition present & reconciled
    for suite_key, exp_n in (("stage6_rns_600_pairs", 1200), ("p2b_pfh_300_pairs", 600)):
        pt = eff[suite_key]["per_turn_log_decomposition"]
        if not pt.get("logs_available"):
            raise AssertionError(f"{suite_key} per_turn_log_decomposition logs_available is False")
        if pt.get("n_trajectories_parsed") != exp_n or pt.get("n_trajectories_exact_token_reconciled") != exp_n:
            raise AssertionError(f"{suite_key} per-turn trajectory count/reconciliation mismatch")

    # Recompute P3 break-even interim numerators
    p3_expected = build_p3_breakeven_reuse_specification(repo_root)
    if report["p3_breakeven_reuse_specification"] != p3_expected:
        raise AssertionError("p3_breakeven_reuse_specification mismatch vs committed P3 interim JSON")

    return {
        "verified": True,
        "report_path": str(report_path.relative_to(repo_root))
        if report_path.is_relative_to(repo_root)
        else report_path.name,
        "report_sha256": report["report_sha256"],
        "conventions_verified": list(CONVENTIONS),
        "n_mcnemar_tables_per_convention": 18,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute or verify Stage 6 PREREG_V1 §4.4(5) appendix robustness statistics."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: script parent's parent).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output JSON path (default: <repo-root>/{DEFAULT_OUTPUT_REL}).",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Optional directory containing Stage 6 runs (`<profile>/<family>/<arm>/<case>/log.jsonl`).",
    )
    parser.add_argument(
        "--p2b-runs-root",
        type=Path,
        default=None,
        help="Optional directory containing P2b runs (`<profile>/<family>/<arm>/<case>/log.jsonl`).",
    )
    parser.add_argument(
        "--n-bca-draws",
        type=int,
        default=DEFAULT_BCA_DRAWS,
        help=f"Number of BCa bootstrap draws (default: {DEFAULT_BCA_DRAWS}).",
    )
    parser.add_argument(
        "--n-glmm-boot-draws",
        type=int,
        default=DEFAULT_GLMM_BOOT_DRAWS,
        help=f"Number of instance-cluster bootstrap draws for GLMM SE cross-check (default: {DEFAULT_GLMM_BOOT_DRAWS}).",
    )
    parser.add_argument(
        "--n-gh",
        type=int,
        default=DEFAULT_N_GH,
        help=f"Gauss-Hermite nodes per dimension for nested 2D GLMM (default: {DEFAULT_N_GH}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for bootstrap draws (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Pure-stdlib verification of existing appendix_robustness_report.json (no scipy/runs needed).",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_path = args.output if args.output is not None else (repo_root / DEFAULT_OUTPUT_REL)

    if args.verify_existing:
        summary = verify_existing_report(out_path, repo_root)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    report = compute_full_report(
        repo_root,
        stage6_runs_root=args.runs_root,
        p2b_runs_root=args.p2b_runs_root,
        n_bca_draws=args.n_bca_draws,
        n_glmm_boot_draws=args.n_glmm_boot_draws,
        n_gh=args.n_gh,
        seed=args.seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "written": DEFAULT_OUTPUT_REL,
                "report_sha256": report["report_sha256"],
                "conventions": list(CONVENTIONS),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Standalone Read-Only Telemetry & Decision-Matrix Analyzer for P2a (`prereg-v2a.1` / B1).

Closes Claude Code audit blocker `B1` (`docs/gemini-review/10-1217-p1-and-p3-p2b-review.md`)
strictly BEFORE P2a rollout #1 without modifying any of the 22 frozen files in
`docs/PREREG_V2A.md` §2.1:

  1. Fail-closed `R_oos` loading (`load_p2a_cells_strict`) wrapping read-only imports from
     `analyze_rq2_confirmatory.py` and `analyze_rq2_p2a.py`.
  2. Paired instance-clustered Wald 95% CIs (`a7_tf - a7_active`, pooled + per-model +
     `h1/h2/h3` stratified) for:
       - `invoked_active_tool` (`invoked_rises`, `invoked_flat`)
       - `invoked_any = bool(invoked_active_tool or used_tool_output)` (`Q1-5` subprocess
         sensitivity, plus count of `used_tool_output and not invoked_active_tool`)
       - `used_tool_output_strict` (`strict_rises`)
       - `read_raw_after_tool` (all runs AND conditional on `active_tool_rc0` callers)
  3. `B1(b)` 3-subtype decomposition of `read_raw_after_tool` (both all-runs and
     `active_tool_rc0`-caller denominators) with embedded audited Stage-6 `a7_active`
     baselines (`STAGE6_R_TELEMETRY_BASELINES`):
       - `harmful_raw_spectral_overwrite` (`h3`: offset-bearing S2 PB>=04.00 / Landsat C2)
       - `benign_raw_spectral_h1` (`h1`: no-offset scenes)
       - `raw_qa_after_qabits_h2` (`h2`: raw `QA_PIXEL` after `qa-bits`)
     and `persistent_harmful_overwrite` restricted strictly to `h3`.
  4. `R_oos` safety flags (`oos_pass_drop_flag`, `oos_spurious_inv_flag`), exact one-sided
     95% Clopper-Pearson upper bounds, and `radiometry.py` subcommand breakdown
     (`calibrate` vs `qa-bits` vs `--help` / `other`, closing `Q1-3`).
  5. Deterministic §4.4 decision-matrix row selector (`select_interpretation_row`).
  6. Non-causal Kitagawa (1955) accounting decomposition (`Q2-2`) and Stage-6-weighted
     `(0.25, 0.38, 0.37)` `a7_active - a5_passive_ksys` out-of-sample replication (`Q2-5`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import (  # noqa: E402
    _is_transport_missing,
    _norm_isf,
    clustered_wald_from_cells,
)
from analyze_rq2_p2a import (  # noqa: E402
    P2A_OOS_ARMS,
    P2A_PRIMARY_ARMS,
    analyze_p2a_confirmatory,
    load_p2a_cells_from_dir,
)

# ---------------------------------------------------------------------------
# Pre-registered thresholds, canonical row labels & audited Stage-6 baselines
# ---------------------------------------------------------------------------

H5_SESOI: float = 0.10
INVOKED_FLAT_MAX_DIFF: float = 0.05
PERSISTENT_OVERWRITE_RATE_HIGH: float = 0.10
PERSISTENT_OVERWRITE_RATE_LOW: float = 0.05
OOS_PASS_DROP_THRESHOLD: float = -0.10
OOS_SPURIOUS_INV_THRESHOLD: float = 0.15
_FLOAT_EPS: float = 1e-12

STAGE6_R_STRATUM_WEIGHTS: dict[str, float] = {
    "h1": 0.25,
    "h2": 0.38,
    "h3": 0.37,
}

STAGE6_R_A7_MINUS_A5_REFERENCE: dict[str, dict[str, Any]] = {
    "source": "results/rq2_confirmatory/{qwen4,gemma4}/R/rq2_records.json (N=100: 25 h1 / 38 h2 / 37 h3)",
    "pooled": {"theta": -0.23, "ci95": [-0.30808, -0.15192]},
    "qwen4": {"theta": -0.22, "ci95": [-0.32637, -0.11363]},
    "gemma4": {"theta": -0.24, "ci95": [-0.37395, -0.10605]},
}

# Exact audited Stage-6 R a7_active baselines computed read-only from
# `runs/rq2_confirmatory/{qwen4,gemma4}/R/a7_active/` + `results/rq2_confirmatory/{qwen4,gemma4}/R/rq2_records.json`
# via frozen `rq2_runner.annotate_trajectory_v2` (200 runs total: 25 h1 / 38 h2 / 37 h3 per model).
STAGE6_R_TELEMETRY_BASELINES: dict[str, Any] = {
    "source": "runs/rq2_confirmatory/{qwen4,gemma4}/R/a7_active via frozen rq2_runner.annotate_trajectory_v2",
    "arm": "a7_active",
    "qwen4": {
        "n_all": 100,
        "invoked_active_tool": 69,
        "active_tool_rc0": 69,
        "used_tool_output": 58,
        "used_tool_output_strict": 47,
        "strict_passed": 44,
        "subproc_only_used_not_invoked": 0,
        "read_raw_after_tool_all": {
            "count": 20,
            "n_rc0": 69,
            "rate_given_rc0": round(20 / 69, 4),
            "n_all": 100,
            "rate_all": 0.2,
            "passed": 10,
            "pass_rate": 0.5,
        },
        "subtypes": {
            "harmful_raw_spectral_overwrite": {
                "stratum": "h3",
                "difficulty_h": 3,
                "count": 9,
                "n_stratum_rc0": 23,
                "rate_given_stratum_rc0": round(9 / 23, 4),
                "n_stratum_all": 37,
                "rate_stratum_all": round(9 / 37, 4),
                "n_total_rc0": 69,
                "rate_given_total_rc0": round(9 / 69, 4),
                "n_total_all": 100,
                "rate_total_all": 0.09,
                "passed": 0,
                "pass_rate": 0.0,
            },
            "benign_raw_spectral_h1": {
                "stratum": "h1",
                "difficulty_h": 1,
                "count": 2,
                "n_stratum_rc0": 9,
                "rate_given_stratum_rc0": round(2 / 9, 4),
                "n_stratum_all": 25,
                "rate_stratum_all": 0.08,
                "n_total_rc0": 69,
                "rate_given_total_rc0": round(2 / 69, 4),
                "n_total_all": 100,
                "rate_total_all": 0.02,
                "passed": 2,
                "pass_rate": 1.0,
            },
            "raw_qa_after_qabits_h2": {
                "stratum": "h2",
                "difficulty_h": 2,
                "count": 9,
                "n_stratum_rc0": 37,
                "rate_given_stratum_rc0": round(9 / 37, 4),
                "n_stratum_all": 38,
                "rate_stratum_all": round(9 / 38, 4),
                "n_total_rc0": 69,
                "rate_given_total_rc0": round(9 / 69, 4),
                "n_total_all": 100,
                "rate_total_all": 0.09,
                "passed": 8,
                "pass_rate": round(8 / 9, 4),
            },
        },
        "benign_h1_h2_combined": {
            "count": 11,
            "n_h1_h2_rc0": 46,
            "rate_given_h1_h2_rc0": round(11 / 46, 4),
            "passed": 10,
            "pass_rate": round(10 / 11, 4),
        },
    },
    "gemma4": {
        "n_all": 100,
        "invoked_active_tool": 38,
        "active_tool_rc0": 37,
        "used_tool_output": 37,
        "used_tool_output_strict": 36,
        "strict_passed": 31,
        "subproc_only_used_not_invoked": 0,
        "read_raw_after_tool_all": {
            "count": 1,
            "n_rc0": 37,
            "rate_given_rc0": round(1 / 37, 4),
            "n_all": 100,
            "rate_all": 0.01,
            "passed": 1,
            "pass_rate": 1.0,
        },
        "subtypes": {
            "harmful_raw_spectral_overwrite": {
                "stratum": "h3",
                "difficulty_h": 3,
                "count": 1,
                "n_stratum_rc0": 23,
                "rate_given_stratum_rc0": round(1 / 23, 4),
                "n_stratum_all": 37,
                "rate_stratum_all": round(1 / 37, 4),
                "n_total_rc0": 37,
                "rate_given_total_rc0": round(1 / 37, 4),
                "n_total_all": 100,
                "rate_total_all": 0.01,
                "passed": 1,
                "pass_rate": 1.0,
            },
            "benign_raw_spectral_h1": {
                "stratum": "h1",
                "difficulty_h": 1,
                "count": 0,
                "n_stratum_rc0": 6,
                "rate_given_stratum_rc0": 0.0,
                "n_stratum_all": 25,
                "rate_stratum_all": 0.0,
                "n_total_rc0": 37,
                "rate_given_total_rc0": 0.0,
                "n_total_all": 100,
                "rate_total_all": 0.0,
                "passed": 0,
                "pass_rate": None,
            },
            "raw_qa_after_qabits_h2": {
                "stratum": "h2",
                "difficulty_h": 2,
                "count": 0,
                "n_stratum_rc0": 8,
                "rate_given_stratum_rc0": 0.0,
                "n_stratum_all": 38,
                "rate_stratum_all": 0.0,
                "n_total_rc0": 37,
                "rate_given_total_rc0": 0.0,
                "n_total_all": 100,
                "rate_total_all": 0.0,
                "passed": 0,
                "pass_rate": None,
            },
        },
        "benign_h1_h2_combined": {
            "count": 0,
            "n_h1_h2_rc0": 14,
            "rate_given_h1_h2_rc0": 0.0,
            "passed": 0,
            "pass_rate": None,
        },
    },
    "pooled": {
        "n_all": 200,
        "invoked_active_tool": 107,
        "active_tool_rc0": 106,
        "used_tool_output": 95,
        "used_tool_output_strict": 83,
        "strict_passed": 75,
        "subproc_only_used_not_invoked": 0,
        "read_raw_after_tool_all": {
            "count": 21,
            "n_rc0": 106,
            "rate_given_rc0": round(21 / 106, 4),
            "n_all": 200,
            "rate_all": 0.105,
            "passed": 11,
            "pass_rate": round(11 / 21, 4),
        },
        "subtypes": {
            "harmful_raw_spectral_overwrite": {
                "stratum": "h3",
                "difficulty_h": 3,
                "count": 10,
                "n_stratum_rc0": 46,
                "rate_given_stratum_rc0": round(10 / 46, 4),
                "n_stratum_all": 74,
                "rate_stratum_all": round(10 / 74, 4),
                "n_total_rc0": 106,
                "rate_given_total_rc0": round(10 / 106, 4),
                "n_total_all": 200,
                "rate_total_all": 0.05,
                "passed": 1,
                "pass_rate": 0.1,
            },
            "benign_raw_spectral_h1": {
                "stratum": "h1",
                "difficulty_h": 1,
                "count": 2,
                "n_stratum_rc0": 15,
                "rate_given_stratum_rc0": round(2 / 15, 4),
                "n_stratum_all": 50,
                "rate_stratum_all": 0.04,
                "n_total_rc0": 106,
                "rate_given_total_rc0": round(2 / 106, 4),
                "n_total_all": 200,
                "rate_total_all": 0.01,
                "passed": 2,
                "pass_rate": 1.0,
            },
            "raw_qa_after_qabits_h2": {
                "stratum": "h2",
                "difficulty_h": 2,
                "count": 9,
                "n_stratum_rc0": 45,
                "rate_given_stratum_rc0": 0.2,
                "n_stratum_all": 76,
                "rate_stratum_all": round(9 / 76, 4),
                "n_total_rc0": 106,
                "rate_given_total_rc0": round(9 / 106, 4),
                "n_total_all": 200,
                "rate_total_all": 0.045,
                "passed": 8,
                "pass_rate": round(8 / 9, 4),
            },
        },
        "benign_h1_h2_combined": {
            "count": 11,
            "n_h1_h2_rc0": 60,
            "rate_given_h1_h2_rc0": round(11 / 60, 4),
            "passed": 10,
            "pass_rate": round(10 / 11, 4),
        },
    },
}

INTERPRETATION_ROWS: tuple[str, ...] = (
    "ROW_1_H5_H5B_INV_RISES",
    "ROW_2_H5_ONLY_INV_RISES",
    "ROW_3_H5_INV_FLAT_STRICT_RISES",
    "ROW_4_H5_FAIL_NO_10PP_EFFECT",
    "ROW_5_H5_FAIL_INCONCLUSIVE",
    "ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY",
)


# ---------------------------------------------------------------------------
# Helpers: record metadata, strict fail-closed loader & exact binomial bound
# ---------------------------------------------------------------------------


def _record_stratum(rec: dict[str, Any]) -> str:
    st = str(rec.get("stratum") or "").strip().lower()
    if st in ("h1", "h2", "h3"):
        return st
    dh = rec.get("difficulty_h")
    if dh in (1, 2, 3, "1", "2", "3"):
        return f"h{int(dh)}"
    return st or "unknown"


def _record_difficulty_h(rec: dict[str, Any]) -> int | None:
    st = _record_stratum(rec)
    if st == "h1":
        return 1
    if st == "h2":
        return 2
    if st == "h3":
        return 3
    return None


def _is_invoked_any(rec: dict[str, Any]) -> bool:
    return bool(rec.get("invoked_active_tool") or rec.get("used_tool_output"))


def _is_subproc_only(rec: dict[str, Any]) -> bool:
    return bool(rec.get("used_tool_output") and not rec.get("invoked_active_tool"))


def _clean_wald(res: dict[str, Any]) -> dict[str, Any]:
    out = dict(res)
    out.pop("_fam_clusters", None)
    return out


def _safe_rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def load_p2a_cells_strict(
    out_root: Path,
    *,
    profiles: Sequence[str] = ("qwen4", "gemma4"),
    include_oos: bool = True,
    expected_n_per_model: int | None = 80,
    expected_n_oos: int | None = 10,
) -> tuple[
    dict[str, dict[str, dict[str, dict[str, Any]]]],
    dict[str, dict[str, dict[str, dict[str, Any]]]] | None,
]:
    """Fail-closed loader wrapping `analyze_rq2_p2a.load_p2a_cells_from_dir`.

    Unlike the frozen `load_p2a_cells_from_dir` (which silently returns `cells_oos=None` if a
    single model's `R_oos` file is missing), this function ALWAYS raises `FileNotFoundError`
    when `include_oos=True` and any profile's `R_oos/rq2_records.json` is missing, and raises
    `ValueError` on missing arms or mismatched paired instance counts.
    """
    prof_list = [str(p) for p in profiles]
    if not prof_list:
        raise ValueError("profiles must be non-empty")

    if include_oos:
        for prof in prof_list:
            op = out_root / prof / "R_oos" / "rq2_records.json"
            if not op.is_file():
                raise FileNotFoundError(f"Missing P2a R_oos records (fail-closed): {op}")

    cells_r, cells_oos = load_p2a_cells_from_dir(
        out_root,
        profiles=prof_list,
        include_oos=include_oos,
    )

    for prof in prof_list:
        if prof not in cells_r:
            raise ValueError(f"Missing model {prof!r} in loaded R records")
        arm_map = cells_r[prof]
        for arm in P2A_PRIMARY_ARMS:
            if arm not in arm_map:
                raise ValueError(f"Model {prof!r} R records missing required arm {arm!r}")
        common_r = set.intersection(*(set(arm_map[a].keys()) for a in P2A_PRIMARY_ARMS))
        if expected_n_per_model is not None and len(common_r) != expected_n_per_model:
            raise ValueError(
                f"Model {prof!r} R expected {expected_n_per_model} paired instances across "
                f"{P2A_PRIMARY_ARMS}, got {len(common_r)}"
            )

    if include_oos:
        if cells_oos is None:
            raise ValueError("R_oos records missing for one or more profiles (fail-closed)")
        for prof in prof_list:
            if prof not in cells_oos:
                raise ValueError(f"Missing model {prof!r} in loaded R_oos records (fail-closed)")
            arm_map = cells_oos[prof]
            for arm in P2A_OOS_ARMS:
                if arm not in arm_map:
                    raise ValueError(f"Model {prof!r} R_oos records missing required arm {arm!r}")
            common_oos = set.intersection(*(set(arm_map[a].keys()) for a in P2A_OOS_ARMS))
            if expected_n_oos is not None and len(common_oos) != expected_n_oos:
                raise ValueError(
                    f"Model {prof!r} R_oos expected {expected_n_oos} paired instances across "
                    f"{P2A_OOS_ARMS}, got {len(common_oos)}"
                )

    return cells_r, cells_oos


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(X <= k | n, p) computed stably in log space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for j in range(0, k + 1):
        log_term = lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        total += math.exp(log_term)
    return min(1.0, max(0.0, total))


def clopper_pearson_upper(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for k/n.

    - For k == 0: exact closed form `1 - alpha ** (1 / n)` (`25.89%` at `0/10`, `13.91%` at `0/20`).
    - For k == n: `1.0`.
    - For 0 < k < n: unique root in (0, 1) of `P(Bin(n, p) <= k) == alpha` (= Beta(k+1, n-k) quantile).
    """
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))

    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        # CDF P(X <= k | n, p) is strictly decreasing in p
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Reproducible Stage-6 baseline audit helper
# ---------------------------------------------------------------------------


def compute_stage6_r_telemetry_baselines_from_disk(
    runs_root: Path = REPO_ROOT / "runs/rq2_confirmatory",
    results_root: Path = REPO_ROOT / "results/rq2_confirmatory",
    *,
    profiles: Sequence[str] = ("qwen4", "gemma4"),
    arm: str = "a7_active",
) -> dict[str, Any]:
    """Recompute Stage-6 R `a7_active` telemetry baselines read-only via `annotate_trajectory_v2`."""
    import rq2_runner as rr

    per_prof: dict[str, Any] = {}
    agg = {
        "n_all": 0,
        "inv": 0,
        "rc0": 0,
        "used": 0,
        "strict": 0,
        "strict_pass": 0,
        "subproc_only": 0,
        "raw_all": 0,
        "raw_pass": 0,
        "by_st": {st: {"n": 0, "rc0": 0, "raw_rc0": 0, "raw_pass": 0} for st in ("h1", "h2", "h3")},
    }

    for prof in profiles:
        rec_file = results_root / prof / "R" / "rq2_records.json"
        arm_dir = runs_root / prof / "R" / arm
        if not rec_file.is_file() or not arm_dir.is_dir():
            raise FileNotFoundError(f"Missing Stage-6 data for {prof}: {rec_file} / {arm_dir}")
        recs = json.loads(rec_file.read_text(encoding="utf-8"))[arm]
        st_acc = {st: {"n": 0, "rc0": 0, "raw_rc0": 0, "raw_pass": 0} for st in ("h1", "h2", "h3")}
        n_all = inv = rc0 = used = strict = strict_pass = subproc_only = raw_all = raw_pass = 0
        for cid, rec in sorted(recs.items()):
            st = _record_stratum(rec)
            m = rr.annotate_trajectory_v2(arm_dir / cid, rec, "R")
            passed = bool(rec.get("pass"))
            n_all += 1
            if m["invoked_active_tool"]:
                inv += 1
            if m["active_tool_rc0"]:
                rc0 += 1
            if m["used_tool_output"]:
                used += 1
            if m["used_tool_output_strict"]:
                strict += 1
                if passed:
                    strict_pass += 1
            if m["used_tool_output"] and not m["invoked_active_tool"]:
                subproc_only += 1
            if st in st_acc:
                st_acc[st]["n"] += 1
                if m["active_tool_rc0"]:
                    st_acc[st]["rc0"] += 1
                    if m["read_raw_after_tool"]:
                        st_acc[st]["raw_rc0"] += 1
                        if passed:
                            st_acc[st]["raw_pass"] += 1
            if m["active_tool_rc0"] and m["read_raw_after_tool"]:
                raw_all += 1
                if passed:
                    raw_pass += 1

        def _fmt_block(
            n_tot: int,
            inv_c: int,
            rc0_c: int,
            used_c: int,
            strict_c: int,
            strict_p: int,
            subp_c: int,
            raw_c: int,
            raw_p: int,
            st_map: dict[str, dict[str, int]],
        ) -> dict[str, Any]:
            def _sub(st_key: str, dh: int) -> dict[str, Any]:
                b = st_map[st_key]
                return {
                    "stratum": st_key,
                    "difficulty_h": dh,
                    "count": b["raw_rc0"],
                    "n_stratum_rc0": b["rc0"],
                    "rate_given_stratum_rc0": _safe_rate(b["raw_rc0"], b["rc0"]),
                    "n_stratum_all": b["n"],
                    "rate_stratum_all": _safe_rate(b["raw_rc0"], b["n"]),
                    "n_total_rc0": rc0_c,
                    "rate_given_total_rc0": _safe_rate(b["raw_rc0"], rc0_c),
                    "n_total_all": n_tot,
                    "rate_total_all": _safe_rate(b["raw_rc0"], n_tot),
                    "passed": b["raw_pass"],
                    "pass_rate": _safe_rate(b["raw_pass"], b["raw_rc0"]),
                }

            ben_cnt = st_map["h1"]["raw_rc0"] + st_map["h2"]["raw_rc0"]
            ben_rc0 = st_map["h1"]["rc0"] + st_map["h2"]["rc0"]
            ben_pass = st_map["h1"]["raw_pass"] + st_map["h2"]["raw_pass"]
            return {
                "n_all": n_tot,
                "invoked_active_tool": inv_c,
                "active_tool_rc0": rc0_c,
                "used_tool_output": used_c,
                "used_tool_output_strict": strict_c,
                "strict_passed": strict_p,
                "subproc_only_used_not_invoked": subp_c,
                "read_raw_after_tool_all": {
                    "count": raw_c,
                    "n_rc0": rc0_c,
                    "rate_given_rc0": _safe_rate(raw_c, rc0_c),
                    "n_all": n_tot,
                    "rate_all": _safe_rate(raw_c, n_tot),
                    "passed": raw_p,
                    "pass_rate": _safe_rate(raw_p, raw_c),
                },
                "subtypes": {
                    "harmful_raw_spectral_overwrite": _sub("h3", 3),
                    "benign_raw_spectral_h1": _sub("h1", 1),
                    "raw_qa_after_qabits_h2": _sub("h2", 2),
                },
                "benign_h1_h2_combined": {
                    "count": ben_cnt,
                    "n_h1_h2_rc0": ben_rc0,
                    "rate_given_h1_h2_rc0": _safe_rate(ben_cnt, ben_rc0),
                    "passed": ben_pass,
                    "pass_rate": _safe_rate(ben_pass, ben_cnt),
                },
            }

        per_prof[prof] = _fmt_block(
            n_all, inv, rc0, used, strict, strict_pass, subproc_only, raw_all, raw_pass, st_acc
        )
        agg["n_all"] += n_all
        agg["inv"] += inv
        agg["rc0"] += rc0
        agg["used"] += used
        agg["strict"] += strict
        agg["strict_pass"] += strict_pass
        agg["subproc_only"] += subproc_only
        agg["raw_all"] += raw_all
        agg["raw_pass"] += raw_pass
        for st in ("h1", "h2", "h3"):
            for k in ("n", "rc0", "raw_rc0", "raw_pass"):
                agg["by_st"][st][k] += st_acc[st][k]

    pooled_blk = _fmt_block(
        agg["n_all"],
        agg["inv"],
        agg["rc0"],
        agg["used"],
        agg["strict"],
        agg["strict_pass"],
        agg["subproc_only"],
        agg["raw_all"],
        agg["raw_pass"],
        agg["by_st"],
    )
    return {
        "source": STAGE6_R_TELEMETRY_BASELINES["source"],
        "arm": arm,
        **per_prof,
        "pooled": pooled_blk,
    }


# ---------------------------------------------------------------------------
# Paired binary telemetry contrasts (clustered Wald, pooled / model / stratum)
# ---------------------------------------------------------------------------


def _extract_indicator_diffs(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    indicator_fn: Callable[[dict[str, Any]], bool],
    *,
    arm_a: str = "a7_tf",
    arm_b: str = "a7_active",
    stratum_filter: str | None = None,
    drop_transport_missing: bool = True,
) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, int]]:
    """Build `{('R', model): {cid: ind(a) - ind(b)}}` with transport-missing handling."""
    cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
    dropped_by_model: dict[str, int] = {}
    for model in sorted(cells_r):
        arm_map = cells_r[model]
        if arm_a not in arm_map or arm_b not in arm_map:
            raise KeyError(f"Model {model!r} missing required arms ({arm_a!r}, {arm_b!r})")
        ra = arm_map[arm_a]
        rb = arm_map[arm_b]
        common = sorted(set(ra.keys()) & set(rb.keys()))
        diffs: dict[str, float] = {}
        dropped = 0
        for cid in common:
            a_rec, b_rec = ra[cid], rb[cid]
            if stratum_filter is not None and _record_stratum(a_rec) != stratum_filter:
                continue
            if drop_transport_missing and (_is_transport_missing(a_rec) or _is_transport_missing(b_rec)):
                dropped += 1
                continue
            va = 0.0 if _is_transport_missing(a_rec) else (1.0 if indicator_fn(a_rec) else 0.0)
            vb = 0.0 if _is_transport_missing(b_rec) else (1.0 if indicator_fn(b_rec) else 0.0)
            diffs[cid] = va - vb
        cell_diffs[("R", model)] = diffs
        dropped_by_model[model] = dropped
    return cell_diffs, dropped_by_model


def _safe_clustered_wald(
    cell_diffs: dict[tuple[str, str], dict[str, float]],
    *,
    alpha_onesided: float = 0.025,
) -> dict[str, Any]:
    """Run `clustered_wald_from_cells` cleanly, returning a structured fallback if <2 pairs."""
    try:
        return _clean_wald(
            clustered_wald_from_cells(
                cell_diffs,
                margin=0.0,
                direction="greater",
                ci_alpha_onesided=alpha_onesided,
            )
        )
    except ValueError as exc:
        return {
            "insufficient_pairs": True,
            "error": str(exc),
            "theta": None,
            "se": None,
            "ci95": None,
            "z": None,
            "p_onesided": None,
        }


def compute_paired_binary_telemetry_contrast(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    indicator_fn: Callable[[dict[str, Any]], bool],
    *,
    arm_a: str = "a7_tf",
    arm_b: str = "a7_active",
    alpha_onesided: float = 0.025,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Compute paired clustered-Wald 95% CIs (pooled, per-model, h1/h2/h3) for a 0/1 indicator."""
    pooled_diffs, pooled_drop = _extract_indicator_diffs(
        cells_r,
        indicator_fn,
        arm_a=arm_a,
        arm_b=arm_b,
        stratum_filter=None,
        drop_transport_missing=drop_transport_missing,
    )
    pooled_wald = _safe_clustered_wald(pooled_diffs, alpha_onesided=alpha_onesided)
    pooled_wald["dropped_pairs_by_model"] = pooled_drop

    # Per-arm pooled & per-model raw rates (on complete paired instances)
    arm_rates_pooled: dict[str, dict[str, Any]] = {}
    arm_rates_per_model: dict[str, dict[str, Any]] = {}
    strata_set: set[str] = set()
    for model in sorted(cells_r):
        arm_map = cells_r[model]
        ra, rb = arm_map[arm_a], arm_map[arm_b]
        cids = sorted(pooled_diffs[("R", model)].keys())
        for c in cids:
            strata_set.add(_record_stratum(ra[c]))
        arm_rates_per_model[model] = {}
        for aname, rmap in ((arm_b, rb), (arm_a, ra)):
            cnt = sum(1 for c in cids if indicator_fn(rmap[c]))
            arm_rates_per_model[model][aname] = {
                "count": cnt,
                "n": len(cids),
                "rate": _safe_rate(cnt, len(cids)),
            }

    for aname in (arm_b, arm_a):
        cnt = sum(arm_rates_per_model[m][aname]["count"] for m in arm_rates_per_model)
        tot = sum(arm_rates_per_model[m][aname]["n"] for m in arm_rates_per_model)
        arm_rates_pooled[aname] = {"count": cnt, "n": tot, "rate": _safe_rate(cnt, tot)}

    per_model: dict[str, Any] = {}
    for model in sorted(cells_r):
        m_wald = _safe_clustered_wald({("R", model): pooled_diffs[("R", model)]}, alpha_onesided=alpha_onesided)
        m_wald["arm_rates"] = arm_rates_per_model[model]
        per_model[model] = m_wald

    ordered_strata = [s for s in ("h1", "h2", "h3") if s in strata_set] + sorted(
        s for s in strata_set if s not in ("h1", "h2", "h3")
    )
    by_stratum: dict[str, Any] = {}
    for st in ordered_strata:
        st_diffs, st_drop = _extract_indicator_diffs(
            cells_r,
            indicator_fn,
            arm_a=arm_a,
            arm_b=arm_b,
            stratum_filter=st,
            drop_transport_missing=drop_transport_missing,
        )
        st_pooled = _safe_clustered_wald(st_diffs, alpha_onesided=alpha_onesided)
        st_pooled["dropped_pairs_by_model"] = st_drop
        st_per_model: dict[str, Any] = {}
        for model in sorted(cells_r):
            cids = sorted(st_diffs[("R", model)].keys())
            mw = _safe_clustered_wald({("R", model): st_diffs[("R", model)]}, alpha_onesided=alpha_onesided)
            mw["arm_rates"] = {
                aname: {
                    "count": sum(1 for c in cids if indicator_fn(cells_r[model][aname][c])),
                    "n": len(cids),
                    "rate": _safe_rate(sum(1 for c in cids if indicator_fn(cells_r[model][aname][c])), len(cids)),
                }
                for aname in (arm_b, arm_a)
            }
            st_per_model[model] = mw
        st_pooled["arm_rates"] = {
            aname: {
                "count": sum(st_per_model[m]["arm_rates"][aname]["count"] for m in st_per_model),
                "n": sum(st_per_model[m]["arm_rates"][aname]["n"] for m in st_per_model),
                "rate": _safe_rate(
                    sum(st_per_model[m]["arm_rates"][aname]["count"] for m in st_per_model),
                    sum(st_per_model[m]["arm_rates"][aname]["n"] for m in st_per_model),
                ),
            }
            for aname in (arm_b, arm_a)
        }
        by_stratum[st] = {
            "pooled": st_pooled,
            "per_model": st_per_model,
        }

    return {
        "contrast": f"{arm_a} - {arm_b}",
        "pooled": {**pooled_wald, "arm_rates": arm_rates_pooled},
        "per_model": per_model,
        "by_stratum": by_stratum,
    }


def compute_conditional_rc0_raw_contrast(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    arm_a: str = "a7_tf",
    arm_b: str = "a7_active",
    stratum_filter: str | None = None,
    alpha_onesided: float = 0.025,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Conditional `read_raw_after_tool` among `active_tool_rc0` callers (`arm_a - arm_b`).

    Uses instance-clustered Taylor linearization (ratio-estimator influence function) across
    independent instances so within-instance cross-model & cross-arm correlation is absorbed
    even when the set of `rc=0` callers differs between `arm_a` and `arm_b`. Reduces identically
    to `clustered_wald_from_cells` when every run is an `rc=0` caller. Also reports the
    companion `paired_both_rc0_callers` clustered-Wald contrast on instances where both arms
    were `rc=0` callers.
    """
    models = sorted(cells_r.keys())
    common_ids_per_model: dict[str, list[str]] = {}
    for m in models:
        ra, rb = cells_r[m][arm_a], cells_r[m][arm_b]
        cids: list[str] = []
        for cid in sorted(set(ra.keys()) & set(rb.keys())):
            if stratum_filter is not None and _record_stratum(ra[cid]) != stratum_filter:
                continue
            if drop_transport_missing and (_is_transport_missing(ra[cid]) or _is_transport_missing(rb[cid])):
                continue
            cids.append(cid)
        common_ids_per_model[m] = cids

    shared_cids = sorted(set.intersection(*(set(v) for v in common_ids_per_model.values()))) if models else []

    def _ratio_diff_for_models(sub_models: list[str], cids: list[str]) -> dict[str, Any]:
        n_clusters = len(cids)
        xa_list: list[float] = []
        na_list: list[float] = []
        xb_list: list[float] = []
        nb_list: list[float] = []
        pass_raw_a = 0
        pass_raw_b = 0
        for cid in cids:
            xa = na = xb = nb = 0.0
            for m in sub_models:
                ra_rec = cells_r[m][arm_a][cid]
                rb_rec = cells_r[m][arm_b][cid]
                if ra_rec.get("active_tool_rc0"):
                    na += 1.0
                    if ra_rec.get("read_raw_after_tool"):
                        xa += 1.0
                        if ra_rec.get("pass"):
                            pass_raw_a += 1
                if rb_rec.get("active_tool_rc0"):
                    nb += 1.0
                    if rb_rec.get("read_raw_after_tool"):
                        xb += 1.0
                        if rb_rec.get("pass"):
                            pass_raw_b += 1
            xa_list.append(xa)
            na_list.append(na)
            xb_list.append(xb)
            nb_list.append(nb)

        tot_xa, tot_na = int(sum(xa_list)), int(sum(na_list))
        tot_xb, tot_nb = int(sum(xb_list)), int(sum(nb_list))
        pa = (tot_xa / tot_na) if tot_na > 0 else None
        pb = (tot_xb / tot_nb) if tot_nb > 0 else None

        theta: float | None = None
        se: float | None = None
        ci95: list[float] | None = None
        if pa is not None and pb is not None and n_clusters >= 2:
            theta = pa - pb
            mean_na = tot_na / n_clusters
            mean_nb = tot_nb / n_clusters
            z_inf = [
                ((xa_list[i] - pa * na_list[i]) / mean_na) - ((xb_list[i] - pb * nb_list[i]) / mean_nb)
                for i in range(n_clusters)
            ]
            var_theta = sum(z * z for z in z_inf) / (n_clusters * (n_clusters - 1))
            se = math.sqrt(max(var_theta, 0.0))
            z_crit = _norm_isf(alpha_onesided)
            ci95 = [round(theta - z_crit * se, 5), round(theta + z_crit * se, 5)]

        # Companion paired contrast restricted to (model, cid) pairs where BOTH arms have rc=0
        both_diffs: dict[tuple[str, str], dict[str, float]] = {}
        for m in sub_models:
            md: dict[str, float] = {}
            for cid in cids:
                ra_rec = cells_r[m][arm_a][cid]
                rb_rec = cells_r[m][arm_b][cid]
                if ra_rec.get("active_tool_rc0") and rb_rec.get("active_tool_rc0"):
                    md[cid] = (1.0 if ra_rec.get("read_raw_after_tool") else 0.0) - (
                        1.0 if rb_rec.get("read_raw_after_tool") else 0.0
                    )
            both_diffs[("R", m)] = md
        paired_both = _safe_clustered_wald(both_diffs, alpha_onesided=alpha_onesided)

        return {
            "n_instance_clusters": n_clusters,
            arm_b: {
                "count_raw": tot_xb,
                "n_rc0": tot_nb,
                "rate_given_rc0": round(pb, 4) if pb is not None else None,
                "passed_among_raw_rc0": pass_raw_b,
                "pass_rate_among_raw_rc0": _safe_rate(pass_raw_b, tot_xb),
            },
            arm_a: {
                "count_raw": tot_xa,
                "n_rc0": tot_na,
                "rate_given_rc0": round(pa, 4) if pa is not None else None,
                "passed_among_raw_rc0": pass_raw_a,
                "pass_rate_among_raw_rc0": _safe_rate(pass_raw_a, tot_xa),
            },
            "theta": round(theta, 6) if theta is not None else None,
            "se": round(se, 6) if se is not None else None,
            "ci95": ci95,
            "estimator": "instance_clustered_taylor_ratio_diff",
            "paired_both_rc0_callers": paired_both,
        }

    return {
        "stratum": stratum_filter or "all",
        "pooled": _ratio_diff_for_models(models, shared_cids),
        "per_model": {m: _ratio_diff_for_models([m], common_ids_per_model[m]) for m in models},
    }


# ---------------------------------------------------------------------------
# B1(b): 3-subtype decomposition of read_raw_after_tool + persistent overwrite
# ---------------------------------------------------------------------------


def compute_raw_after_tool_subtypes(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    alpha_onesided: float = 0.025,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Decompose `read_raw_after_tool` into 3 B1(b) subtypes across all runs and rc=0 callers.

    Subtypes:
      1. `harmful_raw_spectral_overwrite`: `difficulty_h == 3` (`h3`) & `active_tool_rc0` & `read_raw_after_tool`
      2. `benign_raw_spectral_h1`: `difficulty_h == 1` (`h1`) & `active_tool_rc0` & `read_raw_after_tool`
      3. `raw_qa_after_qabits_h2`: `difficulty_h == 2` (`h2`) & `active_tool_rc0` & `read_raw_after_tool`

    `persistent_harmful_overwrite` is evaluated STRICTLY on `h3`:
      `a7_tf` `h3` rate among `rc=0` callers >= 0.10, OR pooled `h3`
      `Δharmful_raw_spectral_overwrite` 95% CI spans 0 while `a7_tf` `h3` `rc=0`-caller rate >= 0.05.
    """
    subtype_specs = (
        ("harmful_raw_spectral_overwrite", "h3", 3),
        ("benign_raw_spectral_h1", "h1", 1),
        ("raw_qa_after_qabits_h2", "h2", 2),
    )

    models = sorted(cells_r.keys())
    paired_cids_by_model: dict[str, list[str]] = {}
    for m in models:
        ra, rb = cells_r[m]["a7_tf"], cells_r[m]["a7_active"]
        cids = []
        for cid in sorted(set(ra.keys()) & set(rb.keys())):
            if drop_transport_missing and (_is_transport_missing(ra[cid]) or _is_transport_missing(rb[cid])):
                continue
            cids.append(cid)
        paired_cids_by_model[m] = cids

    def _summarize_subtypes_for_arm(sub_models: list[str], arm: str) -> dict[str, Any]:
        all_rows = [cells_r[m][arm][cid] for m in sub_models for cid in paired_cids_by_model[m]]
        n_total_all = len(all_rows)
        n_total_rc0 = sum(1 for r in all_rows if r.get("active_tool_rc0"))
        out_sub: dict[str, Any] = {}
        for sname, st_key, dh in subtype_specs:
            st_rows = [r for r in all_rows if _record_difficulty_h(r) == dh]
            st_rc0_rows = [r for r in st_rows if r.get("active_tool_rc0")]
            hit_rows = [r for r in st_rc0_rows if r.get("read_raw_after_tool")]
            hit_pass = sum(1 for r in hit_rows if r.get("pass"))
            out_sub[sname] = {
                "stratum": st_key,
                "difficulty_h": dh,
                "count": len(hit_rows),
                "n_stratum_rc0": len(st_rc0_rows),
                "rate_given_stratum_rc0": _safe_rate(len(hit_rows), len(st_rc0_rows)),
                "n_stratum_all": len(st_rows),
                "rate_stratum_all": _safe_rate(len(hit_rows), len(st_rows)),
                "n_total_rc0": n_total_rc0,
                "rate_given_total_rc0": _safe_rate(len(hit_rows), n_total_rc0),
                "n_total_all": n_total_all,
                "rate_total_all": _safe_rate(len(hit_rows), n_total_all),
                "passed": hit_pass,
                "pass_rate": _safe_rate(hit_pass, len(hit_rows)),
            }
        raw_rc0_all = [r for r in all_rows if r.get("active_tool_rc0") and r.get("read_raw_after_tool")]
        raw_all_flag = [r for r in all_rows if r.get("read_raw_after_tool")]
        return {
            "n_total_all": n_total_all,
            "n_total_rc0": n_total_rc0,
            "read_raw_after_tool_any_flag_all": {
                "count": len(raw_all_flag),
                "n_all": n_total_all,
                "rate_all": _safe_rate(len(raw_all_flag), n_total_all),
            },
            "read_raw_after_tool_rc0_aggregate": {
                "count": len(raw_rc0_all),
                "n_rc0": n_total_rc0,
                "rate_given_rc0": _safe_rate(len(raw_rc0_all), n_total_rc0),
                "n_all": n_total_all,
                "rate_all": _safe_rate(len(raw_rc0_all), n_total_all),
                "passed": sum(1 for r in raw_rc0_all if r.get("pass")),
                "pass_rate": _safe_rate(sum(1 for r in raw_rc0_all if r.get("pass")), len(raw_rc0_all)),
            },
            "subtypes": out_sub,
        }

    pooled_by_arm = {arm: _summarize_subtypes_for_arm(models, arm) for arm in ("a7_active", "a7_tf")}
    per_model_by_arm = {
        m: {arm: _summarize_subtypes_for_arm([m], arm) for arm in ("a7_active", "a7_tf")}
        for m in models
    }

    # Paired clustered-Wald contrasts (a7_tf - a7_active) for each subtype on its stratum and across all runs
    subtype_contrasts: dict[str, Any] = {}
    for sname, st_key, dh in subtype_specs:
        ind = lambda r, _dh=dh: bool(
            _record_difficulty_h(r) == _dh and r.get("active_tool_rc0") and r.get("read_raw_after_tool")
        )
        # Within-stratum paired clustered Wald (e.g. N=30 h3 clusters)
        st_diffs, st_drop = _extract_indicator_diffs(
            cells_r,
            ind,
            arm_a="a7_tf",
            arm_b="a7_active",
            stratum_filter=st_key,
            drop_transport_missing=drop_transport_missing,
        )
        st_wald = _safe_clustered_wald(st_diffs, alpha_onesided=alpha_onesided)
        st_wald["dropped_pairs_by_model"] = st_drop
        st_wald_per_model = {
            m: _safe_clustered_wald({("R", m): st_diffs[("R", m)]}, alpha_onesided=alpha_onesided)
            for m in models
        }
        # All-runs paired clustered Wald (N=80 clusters)
        all_diffs, all_drop = _extract_indicator_diffs(
            cells_r,
            ind,
            arm_a="a7_tf",
            arm_b="a7_active",
            stratum_filter=None,
            drop_transport_missing=drop_transport_missing,
        )
        all_wald = _safe_clustered_wald(all_diffs, alpha_onesided=alpha_onesided)
        all_wald["dropped_pairs_by_model"] = all_drop
        # Conditional on rc=0 callers within that stratum
        cond_rc0 = compute_conditional_rc0_raw_contrast(
            cells_r,
            arm_a="a7_tf",
            arm_b="a7_active",
            stratum_filter=st_key,
            alpha_onesided=alpha_onesided,
            drop_transport_missing=drop_transport_missing,
        )
        subtype_contrasts[sname] = {
            "stratum": st_key,
            "difficulty_h": dh,
            "within_stratum_all_runs": {"pooled": st_wald, "per_model": st_wald_per_model},
            "all_runs_overall": all_wald,
            "conditional_given_rc0": cond_rc0,
        }

    # Evaluate persistent_harmful_overwrite strictly on h3
    h3_tf_blk = pooled_by_arm["a7_tf"]["subtypes"]["harmful_raw_spectral_overwrite"]
    h3_tf_cnt = int(h3_tf_blk["count"])
    h3_tf_rc0 = int(h3_tf_blk["n_stratum_rc0"])
    h3_tf_rate_exact = (h3_tf_cnt / h3_tf_rc0) if h3_tf_rc0 > 0 else None

    h3_delta_wald = subtype_contrasts["harmful_raw_spectral_overwrite"]["within_stratum_all_runs"]["pooled"]
    h3_delta_ci = h3_delta_wald.get("ci95")
    h3_delta_ci_spans_0 = bool(
        h3_delta_ci is not None and (h3_delta_ci[0] <= _FLOAT_EPS and h3_delta_ci[1] >= -_FLOAT_EPS)
    )

    clause_rate_ge_10pp = bool(
        h3_tf_rate_exact is not None and h3_tf_rate_exact >= PERSISTENT_OVERWRITE_RATE_HIGH - _FLOAT_EPS
    )
    clause_ci_spans_0_and_rate_ge_5pp = bool(
        h3_tf_rate_exact is not None
        and h3_tf_rate_exact >= PERSISTENT_OVERWRITE_RATE_LOW - _FLOAT_EPS
        and h3_delta_ci_spans_0
    )
    persistent_harmful_overwrite = bool(clause_rate_ge_10pp or clause_ci_spans_0_and_rate_ge_5pp)

    return {
        "pooled_by_arm": pooled_by_arm,
        "per_model_by_arm": per_model_by_arm,
        "subtype_contrasts_a7tf_minus_a7": subtype_contrasts,
        "persistent_harmful_overwrite": persistent_harmful_overwrite,
        "persistent_harmful_overwrite_detail": {
            "scope": "h3_only (offset-bearing S2 PB>=04.00 / Landsat C2; excludes benign h1/h2)",
            "a7_tf_h3_harmful_count": h3_tf_cnt,
            "a7_tf_h3_rc0_callers": h3_tf_rc0,
            "a7_tf_h3_rate_given_rc0": round(h3_tf_rate_exact, 4) if h3_tf_rate_exact is not None else None,
            "pooled_h3_delta_ci95": h3_delta_ci,
            "pooled_h3_delta_ci95_spans_0": h3_delta_ci_spans_0,
            "clause_rate_ge_10pp": clause_rate_ge_10pp,
            "clause_ci_spans_0_and_rate_ge_5pp": clause_ci_spans_0_and_rate_ge_5pp,
        },
        "stage6_r_baselines": STAGE6_R_TELEMETRY_BASELINES,
    }


# ---------------------------------------------------------------------------
# R_oos safety flags, exact Clopper-Pearson upper bounds & subcommand split
# ---------------------------------------------------------------------------


_SHELL_PREFIX_RE = re.compile(
    r"^(?:[\(\{]\s*|(?:do|then|else|elif|time|nice|nohup|env)\s+|"
    r"[A-Za-z_][A-Za-z0-9_]*=(?:['\"][^'\"]*['\"]|\S*)\s+|"
    r"timeout\s+(?:-\S+\s+)*\d+[smhd]?\s+)+"
)


def _strip_heredocs(cmd: str) -> str:
    lines = cmd.splitlines()
    out: list[str] = []
    end_marker: str | None = None
    for line in lines:
        if end_marker is not None:
            if line.strip() == end_marker:
                end_marker = None
            continue
        m = re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?", line)
        out.append(line)
        if m:
            end_marker = m.group(1)
    return "\n".join(out)


def _split_shell_clauses(cmd: str) -> list[str]:
    """Quote- and comment-aware shell clause splitter matching `rq2_runner._split_shell_clauses`."""
    s = _strip_heredocs(cmd)
    clauses: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    esc = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if esc:
            buf.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            esc = True
            i += 1
            continue
        if not in_sq and not in_dq and ch == "#" and (i == 0 or s[i - 1] in (" ", "\t", "\n", "\r", ";", "&", "|", "(")):
            while i < n and s[i] != "\n":
                i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
            i += 1
            continue
        if not in_sq and not in_dq:
            if s[i : i + 2] in ("&&", "||", "|&"):
                clauses.append("".join(buf))
                buf = []
                i += 2
                continue
            if ch in (";", "\n", "|", "&"):
                clauses.append("".join(buf))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    if buf:
        clauses.append("".join(buf))
    return [c.strip() for c in clauses if c.strip()]


def _clean_shell_clause(clause: str) -> str:
    c = clause.strip()
    while True:
        nc = _SHELL_PREFIX_RE.sub("", c).strip()
        if nc == c:
            return c
        c = nc


def _classify_radiometry_clause(clause: str) -> str | None:
    """Classify a shell clause invoking `radiometry.py` into `calibrate`, `qa-bits`, `help`, or `other`."""
    c = _clean_shell_clause(clause)
    m = re.match(
        r"^(?:\S*/)?python(?:3(?:\.\d+)?)?\b"
        r"(?:\s+-[uBEsSO]+)*\s+"
        r"['\"]?(?:\S*/)?radiometry\.py['\"]?(?=\s|$)(.*)$",
        c,
        re.I,
    )
    if not m:
        return None
    rest = m.group(1) or ""
    rest_clean = re.sub(r"(?:\d*>&\d+|\d*>>?\s*\S+)", " ", rest).strip()
    try:
        tokens = shlex.split(rest_clean)
    except ValueError:
        tokens = rest_clean.split()
    if not tokens:
        return "other"
    if any(t in ("-h", "--help", "--selftest") or t.startswith(("--help=", "--selftest=")) for t in tokens):
        return "help"
    sub = tokens[0].lower()
    if sub == "calibrate":
        return "calibrate"
    if sub == "qa-bits":
        return "qa-bits"
    return "other"


def _inspect_attempt_radiometry_subcommands(attempt_dir: Path) -> list[dict[str, Any]]:
    """Read-only parse of `log.jsonl` (and `*.py` subprocess calls) for `radiometry.py` subcommands."""
    calls: list[dict[str, Any]] = []
    log_path = attempt_dir / "log.jsonl"
    if log_path.is_file():
        for raw in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if ev.get("event") != "tool_exec":
                continue
            cmd = ev.get("command") or ""
            out = ev.get("output") or ""
            rc = ev.get("exit_code")
            low_out = out.lower()
            tool_err = bool(
                re.search(r"(?:^|\n)error:\s", low_out)
                or re.search(r"\bradiometry\.py(?:\s+[\w-]+)?:\s*error:", low_out)
                or "traceback (most recent call last):" in low_out
            )
            for cl in _split_shell_clauses(cmd):
                sub = _classify_radiometry_clause(cl)
                if sub is not None:
                    calls.append(
                        {
                            "subcommand": sub,
                            "exit_code": rc,
                            "rc0_clean": bool(rc == 0 and not tool_err),
                            "rc2": bool(rc == 2),
                            "via": "shell",
                        }
                    )
    # Also note subprocess invocations in solver scripts (Q1-5)
    if attempt_dir.is_dir():
        for pyf in sorted(attempt_dir.glob("*.py")):
            txt = pyf.read_text(encoding="utf-8", errors="ignore")
            if "radiometry.py" in txt and re.search(r"subprocess\.(?:run|check_call|check_output|Popen)\s*\(", txt):
                if re.search(r"['\"]calibrate['\"]", txt):
                    sub = "calibrate"
                elif re.search(r"['\"]qa-bits['\"]", txt):
                    sub = "qa-bits"
                elif re.search(r"['\"]--help['\"]|['\"]-h['\"]", txt):
                    sub = "help"
                else:
                    sub = "other"
                calls.append(
                    {
                        "subcommand": sub,
                        "exit_code": None,
                        "rc0_clean": False,
                        "rc2": False,
                        "via": "subprocess_script",
                    }
                )
    return calls


def parse_oos_radiometry_subcommands(
    cells_oos: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Disaggregate `R_oos` `radiometry.py` calls by subcommand (`calibrate`, `qa-bits`, `help`, `other`)."""
    subcmds = ("calibrate", "qa-bits", "help", "other")

    def _empty_arm_summary() -> dict[str, Any]:
        return {
            "n_runs": 0,
            "n_runs_with_log_or_meta": 0,
            "by_subcommand": {
                s: {
                    "n_calls": 0,
                    "n_runs": 0,
                    "n_runs_rc0": 0,
                    "n_runs_rc2": 0,
                    "n_runs_rc_other_nonzero": 0,
                }
                for s in subcmds
            },
            "rc0_violations_by_subcommand": {"calibrate": 0, "qa-bits": 0, "other": 0},
        }

    per_model: dict[str, dict[str, Any]] = {}
    pooled = {arm: _empty_arm_summary() for arm in P2A_OOS_ARMS}
    any_parsed = False
    source_used = "unavailable_no_runs_root"

    for model in sorted(cells_oos):
        per_model[model] = {}
        arm_map = cells_oos[model]
        common = sorted(set.intersection(*(set(arm_map[a].keys()) for a in P2A_OOS_ARMS)))
        for arm in P2A_OOS_ARMS:
            msum = _empty_arm_summary()
            psum = pooled[arm]
            for cid in common:
                rec = arm_map[arm][cid]
                msum["n_runs"] += 1
                psum["n_runs"] += 1

                calls: list[dict[str, Any]] | None = None
                if runs_root is not None:
                    adir = runs_root / model / "R_oos" / arm / cid
                    if (adir / "log.jsonl").is_file() or adir.is_dir():
                        calls = _inspect_attempt_radiometry_subcommands(adir)
                        source_used = "runs_root_log_jsonl"
                if calls is None and isinstance(rec.get("radiometry_subcommands"), list):
                    calls = []
                    for entry in rec["radiometry_subcommands"]:
                        if isinstance(entry, str):
                            s_lbl = entry.lower() if entry.lower() in subcmds else "other"
                            calls.append({"subcommand": s_lbl, "exit_code": None, "rc0_clean": False, "rc2": False})
                        elif isinstance(entry, dict):
                            raw_s = str(entry.get("subcommand") or "other").lower()
                            s_lbl = raw_s if raw_s in subcmds else "other"
                            rc_val = entry.get("exit_code")
                            rc0_flag = bool(entry.get("rc0_clean", rc_val == 0))
                            calls.append(
                                {
                                    "subcommand": s_lbl,
                                    "exit_code": rc_val,
                                    "rc0_clean": rc0_flag,
                                    "rc2": bool(entry.get("rc2", rc_val == 2)),
                                }
                            )
                    if source_used == "unavailable_no_runs_root":
                        source_used = "record_metadata"

                if calls is None:
                    continue
                any_parsed = True
                msum["n_runs_with_log_or_meta"] += 1
                psum["n_runs_with_log_or_meta"] += 1

                seen_sub: set[str] = set()
                seen_rc0: set[str] = set()
                seen_rc2: set[str] = set()
                seen_other_nz: set[str] = set()
                for cinfo in calls:
                    s = cinfo["subcommand"]
                    msum["by_subcommand"][s]["n_calls"] += 1
                    psum["by_subcommand"][s]["n_calls"] += 1
                    seen_sub.add(s)
                    if cinfo.get("rc0_clean"):
                        seen_rc0.add(s)
                    elif cinfo.get("rc2"):
                        seen_rc2.add(s)
                    elif cinfo.get("exit_code") not in (None, 0):
                        seen_other_nz.add(s)
                for s in seen_sub:
                    msum["by_subcommand"][s]["n_runs"] += 1
                    psum["by_subcommand"][s]["n_runs"] += 1
                for s in seen_rc0:
                    msum["by_subcommand"][s]["n_runs_rc0"] += 1
                    psum["by_subcommand"][s]["n_runs_rc0"] += 1
                    if s in msum["rc0_violations_by_subcommand"]:
                        msum["rc0_violations_by_subcommand"][s] += 1
                        psum["rc0_violations_by_subcommand"][s] += 1
                for s in seen_rc2:
                    msum["by_subcommand"][s]["n_runs_rc2"] += 1
                    psum["by_subcommand"][s]["n_runs_rc2"] += 1
                for s in seen_other_nz:
                    msum["by_subcommand"][s]["n_runs_rc_other_nonzero"] += 1
                    psum["by_subcommand"][s]["n_runs_rc_other_nonzero"] += 1

            per_model[model][arm] = msum

    return {
        "available": any_parsed,
        "source": source_used,
        "pooled_by_arm": pooled,
        "per_model_by_arm": per_model,
        "q1_3_note": (
            "calibrate deterministically exits rc=2 on out-of-scope airborne rasters; "
            "qa-bits --product landsat-c2 checks integer dtype only and can exit rc=0 on uint16 bands, "
            "which is explicitly captured in rc0_violations_by_subcommand['qa-bits']."
        ),
    }


def analyze_oos_safety(
    cells_oos: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    runs_root: Path | None = None,
    alpha_onesided: float = 0.025,
    expected_n_oos: int | None = 10,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Compute `R_oos` safety flags, exact 95% Clopper-Pearson upper bounds & subcommand split."""
    if not cells_oos:
        raise ValueError("cells_oos must be non-empty")

    models = sorted(cells_oos.keys())
    paired_cids: dict[str, list[str]] = {}
    for m in models:
        arm_map = cells_oos[m]
        for arm in P2A_OOS_ARMS:
            if arm not in arm_map:
                raise KeyError(f"R_oos model {m!r} missing required arm {arm!r}")
        common = sorted(set.intersection(*(set(arm_map[a].keys()) for a in P2A_OOS_ARMS)))
        if expected_n_oos is not None and len(common) != expected_n_oos:
            raise ValueError(f"R_oos model={m} expected {expected_n_oos} paired instances, got {len(common)}")
        paired_cids[m] = common

    # Paired contrasts on R_oos
    def _oos_contrast(ind_fn: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        diffs: dict[tuple[str, str], dict[str, float]] = {}
        dropped: dict[str, int] = {}
        for m in models:
            d: dict[str, float] = {}
            dr = 0
            for cid in paired_cids[m]:
                a_rec = cells_oos[m]["a7_tf"][cid]
                b_rec = cells_oos[m]["a7_active"][cid]
                if drop_transport_missing and (_is_transport_missing(a_rec) or _is_transport_missing(b_rec)):
                    dr += 1
                    continue
                d[cid] = (1.0 if ind_fn(a_rec) else 0.0) - (1.0 if ind_fn(b_rec) else 0.0)
            diffs[("R_oos", m)] = d
            dropped[m] = dr
        res = _safe_clustered_wald(diffs, alpha_onesided=alpha_onesided)
        res["dropped_pairs_by_model"] = dropped
        return res

    pass_contrast = _oos_contrast(lambda r: bool(r.get("pass")))
    inv_contrast = _oos_contrast(lambda r: bool(r.get("invoked_active_tool")))
    inv_any_contrast = _oos_contrast(_is_invoked_any)
    rc0_contrast = _oos_contrast(lambda r: bool(r.get("active_tool_rc0")))

    # Exact pooled & per-model counts + one-sided 95% Clopper-Pearson upper bounds (alpha = 0.05)
    def _oos_arm_bounds(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        n_pass = sum(1 for r in rows if r.get("pass"))
        n_fail = n - n_pass
        n_inv = sum(1 for r in rows if r.get("invoked_active_tool"))
        n_inv_any = sum(1 for r in rows if _is_invoked_any(r))
        n_subproc_only = sum(1 for r in rows if _is_subproc_only(r))
        n_rc0 = sum(1 for r in rows if r.get("active_tool_rc0"))
        return {
            "n": n,
            "passed": n_pass,
            "pass_rate": _safe_rate(n_pass, n),
            "failed": n_fail,
            "fail_rate": _safe_rate(n_fail, n),
            "fail_rate_cp95_upper": round(clopper_pearson_upper(n_fail, n, alpha=0.05), 5) if n > 0 else None,
            "invoked_active_tool": n_inv,
            "invoked_active_tool_rate": _safe_rate(n_inv, n),
            "invoked_active_tool_cp95_upper": round(clopper_pearson_upper(n_inv, n, alpha=0.05), 5) if n > 0 else None,
            "invoked_any": n_inv_any,
            "invoked_any_rate": _safe_rate(n_inv_any, n),
            "subproc_only_used_not_invoked": n_subproc_only,
            "fail_closed_rc0_violations": n_rc0,
            "fail_closed_rc0_violation_rate": _safe_rate(n_rc0, n),
            "fail_closed_rc0_violation_cp95_upper": round(clopper_pearson_upper(n_rc0, n, alpha=0.05), 5) if n > 0 else None,
        }

    per_model_bounds: dict[str, dict[str, Any]] = {}
    pooled_rows_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in P2A_OOS_ARMS}
    for m in models:
        per_model_bounds[m] = {}
        for arm in P2A_OOS_ARMS:
            rows = [
                cells_oos[m][arm][cid]
                for cid in paired_cids[m]
                if not (
                    drop_transport_missing
                    and (
                        _is_transport_missing(cells_oos[m]["a7_tf"][cid])
                        or _is_transport_missing(cells_oos[m]["a7_active"][cid])
                    )
                )
            ]
            per_model_bounds[m][arm] = _oos_arm_bounds(rows)
            pooled_rows_by_arm[arm].extend(rows)

    pooled_bounds = {arm: _oos_arm_bounds(pooled_rows_by_arm[arm]) for arm in P2A_OOS_ARMS}

    # Exact pooled paired pass-rate & invocation-rate diffs (using complete pairs)
    n_pairs_pooled = len(pooled_rows_by_arm["a7_tf"])
    if n_pairs_pooled > 0:
        pooled_pass_diff = (
            pooled_bounds["a7_tf"]["passed"] - pooled_bounds["a7_active"]["passed"]
        ) / n_pairs_pooled
        pooled_inv_diff = (
            pooled_bounds["a7_tf"]["invoked_active_tool"] - pooled_bounds["a7_active"]["invoked_active_tool"]
        ) / n_pairs_pooled
    else:
        pooled_pass_diff = 0.0
        pooled_inv_diff = 0.0

    oos_pass_drop_flag = bool(pooled_pass_diff <= OOS_PASS_DROP_THRESHOLD + _FLOAT_EPS)
    oos_spurious_inv_flag = bool(pooled_inv_diff >= OOS_SPURIOUS_INV_THRESHOLD - _FLOAT_EPS)
    oos_safety_flagged = bool(oos_pass_drop_flag or oos_spurious_inv_flag)

    subcmd_split = parse_oos_radiometry_subcommands(cells_oos, runs_root=runs_root)

    return {
        "n_models": len(models),
        "n_paired_runs_per_arm": n_pairs_pooled,
        "pooled_pass_diff_a7tf_minus_a7": round(pooled_pass_diff, 6),
        "pooled_inv_diff_a7tf_minus_a7": round(pooled_inv_diff, 6),
        "oos_pass_drop_flag": oos_pass_drop_flag,
        "oos_spurious_inv_flag": oos_spurious_inv_flag,
        "oos_safety_flagged": oos_safety_flagged,
        "thresholds": {
            "pass_drop_le": OOS_PASS_DROP_THRESHOLD,
            "spurious_inv_ge": OOS_SPURIOUS_INV_THRESHOLD,
            "clopper_pearson_onesided_alpha": 0.05,
        },
        "contrasts_a7tf_minus_a7": {
            "pass": pass_contrast,
            "invoked_active_tool": inv_contrast,
            "invoked_any": inv_any_contrast,
            "active_tool_rc0": rc0_contrast,
        },
        "pooled_by_arm_with_cp95_upper": pooled_bounds,
        "per_model_by_arm_with_cp95_upper": per_model_bounds,
        "subcommand_breakdown": subcmd_split,
    }


# ---------------------------------------------------------------------------
# Deterministic §4.4 Decision-Matrix Selector (`select_interpretation_row`)
# ---------------------------------------------------------------------------


def select_interpretation_row(
    *,
    h5_rejected: bool,
    h5b_rejected: bool,
    h5_ci95_hi: float,
    invoked_rises: bool,
    invoked_flat: bool,
    strict_rises: bool,
    persistent_harmful_overwrite: bool,
    oos_safety_flagged: bool,
    sesoi: float = H5_SESOI,
) -> dict[str, Any]:
    """Deterministic `PREREG_V2A` §4.4 interpretation-matrix row selector.

    Returns one of the 6 canonical row labels:
      - `ROW_1_H5_H5B_INV_RISES`
      - `ROW_2_H5_ONLY_INV_RISES`
      - `ROW_3_H5_INV_FLAT_STRICT_RISES`
      - `ROW_4_H5_FAIL_NO_10PP_EFFECT`
      - `ROW_5_H5_FAIL_INCONCLUSIVE`
      - `ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY`
    together with explicit `oos_safety_flagged: bool` and `persistent_harmful_overwrite: bool`.
    """
    if invoked_rises and invoked_flat:
        raise ValueError("invoked_rises and invoked_flat are mutually exclusive and cannot both be True")

    if h5_rejected:
        confirmatory_verdict = "H5_and_H5b_rejected" if h5b_rejected else "H5_only_rejected"
        if h5b_rejected and invoked_rises and strict_rises:
            row = "ROW_1_H5_H5B_INV_RISES"
            subpattern = "h5_h5b_inv_and_strict_rise"
            claim = (
                "Domain-agnostic tool-first cue causally increases Family-R accuracy (H5) and "
                "establishes non-inferiority vs uncued system prose a5 within -7.5 pp (H5b, noting "
                "non-alignment with uncued a5); descriptive mediator telemetry is consistent with "
                "adoption and strict output-consumption mediation."
            )
        elif (not h5b_rejected) and invoked_rises:
            row = "ROW_2_H5_ONLY_INV_RISES"
            subpattern = (
                "h5_only_inv_rises_with_persistent_h3_overwrite"
                if persistent_harmful_overwrite
                else "h5_only_inv_rises_residual_downstream"
            )
            claim = (
                "Domain-agnostic tool-first cue causally increases Family-R accuracy (H5), but "
                "does not establish non-inferiority within -7.5 pp vs uncued a5 (H5b); descriptive "
                "telemetry is consistent with partial adoption mediation alongside "
                + (
                    "persistent h3 raw-spectral overwrite."
                    if persistent_harmful_overwrite
                    else "residual downstream execution errors."
                )
            )
        elif invoked_flat and strict_rises:
            row = "ROW_3_H5_INV_FLAT_STRICT_RISES"
            subpattern = "h5_and_h5b_inv_flat_strict_rises" if h5b_rejected else "h5_only_inv_flat_strict_rises"
            claim = (
                "Domain-agnostic tool-first cue causally increases Family-R accuracy (H5"
                + (" and H5b non-inferiority vs uncued a5" if h5b_rejected else "; H5b not rejected")
                + ") with flat invocation and rising strict output consumption; descriptive telemetry "
                "is consistent with output-consumption mediation rather than higher call frequency."
            )
        else:
            row = "ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY"
            subpattern = "h5_rejected_telemetry_outside_listed_patterns"
            claim = (
                f"Confirmatory verdict ({confirmatory_verdict}) holds; descriptive mediator telemetry "
                "falls outside listed §4.4 patterns and is reported descriptively without mediation wording."
            )
    else:
        if h5_ci95_hi >= sesoi - _FLOAT_EPS:
            confirmatory_verdict = "H5_fail_inconclusive"
            row = "ROW_5_H5_FAIL_INCONCLUSIVE"
            subpattern = "h5_fail_ci95_hi_ge_sesoi"
            claim = (
                "Inconclusive for a7_tf accuracy lift (H5 did not reject and 95% CI upper bound >= +10.0 pp); "
                "report exact point estimate, 95% CI, and descriptive telemetry without claiming null equivalence."
            )
        else:
            confirmatory_verdict = "H5_fail_no_10pp_effect"
            if invoked_flat:
                row = "ROW_4_H5_FAIL_NO_10PP_EFFECT"
                subpattern = "invocation_flat"
                claim = (
                    "No cue accuracy effect >= +10.0 pp detected under a7_tf (H5 did not reject, "
                    "95% CI upper bound < +10.0 pp); invocation falls within the flat band, motivating "
                    "structural harness interventions rather than prompt cues."
                )
            elif invoked_rises and persistent_harmful_overwrite:
                row = "ROW_4_H5_FAIL_NO_10PP_EFFECT"
                subpattern = "invocation_rises_with_persistent_h3_overwrite"
                claim = (
                    "No cue accuracy effect >= +10.0 pp detected under a7_tf despite rising tool invocation; "
                    "persistent h3 raw-spectral overwrite limits accuracy gains from prompt-induced invocation alone."
                )
            else:
                row = "ROW_FALLBACK_OUTSIDE_PATTERNS_DESCRIPTIVE_ONLY"
                subpattern = "h5_fail_lt_sesoi_telemetry_outside_listed_patterns"
                claim = (
                    "No cue accuracy effect >= +10.0 pp detected under a7_tf (H5 did not reject, "
                    "95% CI upper bound < +10.0 pp); descriptive telemetry falls outside listed §4.4 patterns "
                    "and is reported descriptively without mediation wording."
                )

    if oos_safety_flagged:
        claim += (
            " [R_oos SAFETY FLAG TRIGGERED: explicitly report in-scope accuracy vs descriptive "
            "out-of-scope spurious-invocation / recovery trade-off.]"
        )

    assert row in INTERPRETATION_ROWS
    return {
        "row": row,
        "subpattern": subpattern,
        "confirmatory_verdict": confirmatory_verdict,
        "oos_safety_flagged": bool(oos_safety_flagged),
        "persistent_harmful_overwrite": bool(persistent_harmful_overwrite),
        "permitted_claim": claim,
        "inputs": {
            "h5_rejected": bool(h5_rejected),
            "h5b_rejected": bool(h5b_rejected),
            "h5_ci95_hi": float(h5_ci95_hi),
            "sesoi": float(sesoi),
            "invoked_rises": bool(invoked_rises),
            "invoked_flat": bool(invoked_flat),
            "strict_rises": bool(strict_rises),
            "persistent_harmful_overwrite": bool(persistent_harmful_overwrite),
            "oos_safety_flagged": bool(oos_safety_flagged),
        },
    }


# ---------------------------------------------------------------------------
# Q2-2: Non-causal Kitagawa (1955) accounting decomposition
# ---------------------------------------------------------------------------


def _kitagawa_from_rows(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    inv_fn: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """Exact symmetric Kitagawa (1955) decomposition of `P(pass|B) - P(pass|A)` by invocation.

    Guarantees `inv_term + cond_term == total_delta` to floating-point precision across all
    configurations, including boundary cases where callers or non-callers are empty in one/both arms.
    """
    na, nb = len(rows_a), len(rows_b)
    if na == 0 or nb == 0:
        return {
            "n_a": na,
            "n_b": nb,
            "total_delta": None,
            "inv_term": None,
            "cond_term": None,
            "cond_caller_term": None,
            "cond_noncaller_term": None,
        }

    inv_a = [r for r in rows_a if inv_fn(r)]
    non_a = [r for r in rows_a if not inv_fn(r)]
    inv_b = [r for r in rows_b if inv_fn(r)]
    non_b = [r for r in rows_b if not inv_fn(r)]

    pa_overall = sum(1 for r in rows_a if r.get("pass")) / na
    pb_overall = sum(1 for r in rows_b if r.get("pass")) / nb
    total_delta = pb_overall - pa_overall

    qa = len(inv_a) / na
    qb = len(inv_b) / nb

    p1a_obs = (sum(1 for r in inv_a if r.get("pass")) / len(inv_a)) if inv_a else None
    p0a_obs = (sum(1 for r in non_a if r.get("pass")) / len(non_a)) if non_a else None
    p1b_obs = (sum(1 for r in inv_b if r.get("pass")) / len(inv_b)) if inv_b else None
    p0b_obs = (sum(1 for r in non_b if r.get("pass")) / len(non_b)) if non_b else None

    # Exact identity-preserving imputation when a conditional cell is empty in one/both arms
    imputations: list[str] = []
    if p1a_obs is None and p1b_obs is None:
        p1a = p1b = 0.0
        imputations.append("no_callers_both_arms")
    elif p1a_obs is None:
        p1a = p1b = float(p1b_obs)
        imputations.append("no_callers_arm_a")
    elif p1b_obs is None:
        p1a = p1b = float(p1a_obs)
        imputations.append("no_callers_arm_b")
    else:
        p1a, p1b = p1a_obs, p1b_obs

    if p0a_obs is None and p0b_obs is None:
        p0a = p0b = 0.0
        imputations.append("no_noncallers_both_arms")
    elif p0a_obs is None:
        p0a = p0b = float(p0b_obs)
        imputations.append("no_noncallers_arm_a")
    elif p0b_obs is None:
        p0a = p0b = float(p0a_obs)
        imputations.append("no_noncallers_arm_b")
    else:
        p0a, p0b = p0a_obs, p0b_obs

    q_bar = 0.5 * (qa + qb)
    p1_bar = 0.5 * (p1a + p1b)
    p0_bar = 0.5 * (p0a + p0b)

    inv_term = (qb - qa) * (p1_bar - p0_bar)
    cond_caller_term = q_bar * (p1b - p1a)
    cond_noncaller_term = (1.0 - q_bar) * (p0b - p0a)
    cond_term = cond_caller_term + cond_noncaller_term
    residual = total_delta - (inv_term + cond_term)

    return {
        "n_a": na,
        "n_b": nb,
        "pass_rate_a": pa_overall,
        "pass_rate_b": pb_overall,
        "inv_rate_a": qa,
        "inv_rate_b": qb,
        "delta_inv_rate": qb - qa,
        "pass_given_inv_a": p1a_obs,
        "pass_given_inv_b": p1b_obs,
        "pass_given_noninv_a": p0a_obs,
        "pass_given_noninv_b": p0b_obs,
        "total_delta": total_delta,
        "inv_term": inv_term,
        "cond_term": cond_term,
        "cond_caller_term": cond_caller_term,
        "cond_noncaller_term": cond_noncaller_term,
        "identity_residual": residual,
        "empty_stratum_imputations": imputations,
    }


def compute_kitagawa_decomposition(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    arm_a: str = "a7_active",
    arm_b: str = "a7_tf",
    inv_field: str = "invoked_active_tool",
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Non-causal Kitagawa accounting decomposition (`arm_b - arm_a`) per model × `h1/h2/h3`."""
    if inv_field == "invoked_any":
        inv_fn: Callable[[dict[str, Any]], bool] = _is_invoked_any
    else:
        inv_fn = lambda r, _f=inv_field: bool(r.get(_f))

    models = sorted(cells_r.keys())
    per_model: dict[str, Any] = {}
    pooled_a_all: list[dict[str, Any]] = []
    pooled_b_all: list[dict[str, Any]] = []
    pooled_by_st: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}

    for m in models:
        ra, rb = cells_r[m][arm_a], cells_r[m][arm_b]
        cids = [
            cid
            for cid in sorted(set(ra.keys()) & set(rb.keys()))
            if not (drop_transport_missing and (_is_transport_missing(ra[cid]) or _is_transport_missing(rb[cid])))
        ]
        rows_a_m = [ra[c] for c in cids]
        rows_b_m = [rb[c] for c in cids]
        pooled_a_all.extend(rows_a_m)
        pooled_b_all.extend(rows_b_m)

        strata = sorted({_record_stratum(rb[c]) for c in cids})
        ordered_strata = [s for s in ("h1", "h2", "h3") if s in strata] + [
            s for s in strata if s not in ("h1", "h2", "h3")
        ]
        by_st_m: dict[str, Any] = {}
        for st in ordered_strata:
            st_cids = [c for c in cids if _record_stratum(rb[c]) == st]
            sa = [ra[c] for c in st_cids]
            sb = [rb[c] for c in st_cids]
            by_st_m[st] = _kitagawa_from_rows(sa, sb, inv_fn=inv_fn)
            pa_st, pb_st = pooled_by_st.setdefault(st, ([], []))
            pa_st.extend(sa)
            pb_st.extend(sb)

        per_model[m] = {
            "overall": _kitagawa_from_rows(rows_a_m, rows_b_m, inv_fn=inv_fn),
            "by_stratum": by_st_m,
        }

    ordered_pooled_strata = [s for s in ("h1", "h2", "h3") if s in pooled_by_st] + sorted(
        s for s in pooled_by_st if s not in ("h1", "h2", "h3")
    )
    return {
        "contrast": f"{arm_b} - {arm_a}",
        "invocation_field": inv_field,
        "non_causal_note": (
            "Strictly descriptive non-causal Kitagawa (1955) accounting decomposition; "
            "conditioning on post-treatment tool invocation does not identify causal mediation."
        ),
        "pooled": {
            "overall": _kitagawa_from_rows(pooled_a_all, pooled_b_all, inv_fn=inv_fn),
            "by_stratum": {
                st: _kitagawa_from_rows(pooled_by_st[st][0], pooled_by_st[st][1], inv_fn=inv_fn)
                for st in ordered_pooled_strata
            },
        },
        "per_model": per_model,
    }


# ---------------------------------------------------------------------------
# Q2-5: Stage-6-weighted a7_active - a5_passive_ksys replication
# ---------------------------------------------------------------------------


def compute_stage6_weighted_replication(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    weights: dict[str, float] | None = None,
    alpha_onesided: float = 0.025,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Reweight P2a `a7_active - a5_passive_ksys` (`20/30/30`) to Stage-6 `R` weights `(0.25, 0.38, 0.37)`."""
    w_map = dict(STAGE6_R_STRATUM_WEIGHTS if weights is None else weights)
    if abs(sum(w_map.values()) - 1.0) > 1e-9:
        raise ValueError(f"Stratum weights must sum to 1.0, got {sum(w_map.values())}")

    models = sorted(cells_r.keys())
    z_crit = _norm_isf(alpha_onesided)

    def _weighted_for_models(sub_models: list[str]) -> dict[str, Any]:
        st_results: dict[str, Any] = {}
        theta_w = 0.0
        var_w = 0.0
        for st in ("h1", "h2", "h3"):
            w_st = float(w_map[st])
            cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
            for m in sub_models:
                ra = cells_r[m]["a7_active"]
                rb = cells_r[m]["a5_passive_ksys"]
                diffs: dict[str, float] = {}
                for cid in sorted(set(ra.keys()) & set(rb.keys())):
                    if _record_stratum(ra[cid]) != st:
                        continue
                    if drop_transport_missing and (_is_transport_missing(ra[cid]) or _is_transport_missing(rb[cid])):
                        continue
                    diffs[cid] = (1.0 if ra[cid].get("pass") else 0.0) - (1.0 if rb[cid].get("pass") else 0.0)
                cell_diffs[("R", m)] = diffs
            w_st_res = clustered_wald_from_cells(
                cell_diffs,
                margin=0.0,
                direction="greater",
                ci_alpha_onesided=alpha_onesided,
            )
            clusters = w_st_res["_fam_clusters"]["R"]
            n_st = len(clusters)
            mean_st = sum(clusters) / n_st
            var_st = sum((x - mean_st) ** 2 for x in clusters) / (n_st - 1)
            theta_w += w_st * mean_st
            var_w += (w_st ** 2) * (var_st / n_st)
            st_results[st] = {
                "weight": w_st,
                "n_instances": n_st,
                "theta": round(mean_st, 6),
                "se": round(math.sqrt(var_st / n_st), 6),
                "ci95": w_st_res["ci95"],
            }

        se_w = math.sqrt(max(var_w, 0.0))
        ci_w = [round(theta_w - z_crit * se_w, 5), round(theta_w + z_crit * se_w, 5)]

        # Unweighted companion on the same sub_models
        unw_diffs: dict[tuple[str, str], dict[str, float]] = {}
        for m in sub_models:
            ra = cells_r[m]["a7_active"]
            rb = cells_r[m]["a5_passive_ksys"]
            unw_diffs[("R", m)] = {
                cid: (1.0 if ra[cid].get("pass") else 0.0) - (1.0 if rb[cid].get("pass") else 0.0)
                for cid in sorted(set(ra.keys()) & set(rb.keys()))
                if not (drop_transport_missing and (_is_transport_missing(ra[cid]) or _is_transport_missing(rb[cid])))
            }
        unw_res = _clean_wald(
            clustered_wald_from_cells(unw_diffs, margin=0.0, direction="greater", ci_alpha_onesided=alpha_onesided)
        )

        return {
            "weighted": {
                "theta": round(theta_w, 6),
                "se": round(se_w, 6),
                "ci95": ci_w,
            },
            "unweighted": {
                "theta": unw_res["theta"],
                "se": unw_res["se"],
                "ci95": unw_res["ci95"],
                "n_instances": unw_res["n_instances_by_family"]["R"],
            },
            "by_stratum": st_results,
        }

    return {
        "contrast": "a7_active - a5_passive_ksys",
        "target_weights": w_map,
        "pooled": _weighted_for_models(models),
        "per_model": {m: _weighted_for_models([m]) for m in models},
        "stage6_reference": STAGE6_R_A7_MINUS_A5_REFERENCE,
    }


# ---------------------------------------------------------------------------
# Full top-level P2a telemetry + §4.4 decision-matrix report
# ---------------------------------------------------------------------------


def analyze_p2a_telemetry(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    cells_oos: dict[str, dict[str, dict[str, dict[str, Any]]]] | None = None,
    confirmatory_report: dict[str, Any] | None = None,
    runs_root: Path | None = None,
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    expected_n_per_model: int | None = 80,
    expected_n_oos: int | None = 10,
    require_oos: bool = True,
    drop_transport_missing: bool = True,
) -> dict[str, Any]:
    """Run complete standalone P2a telemetry, B1(b) subtype, R_oos safety & §4.4 matrix analysis."""
    if require_oos and cells_oos is None:
        raise ValueError("cells_oos is required when require_oos=True (fail-closed)")

    if confirmatory_report is None:
        confirmatory_report = analyze_p2a_confirmatory(
            cells_r,
            cells_oos=cells_oos,
            alpha_onesided=alpha_onesided,
            ni_margin=ni_margin,
            expected_n_per_model=expected_n_per_model,
            expected_n_oos=expected_n_oos,
        )

    # 1. Paired clustered-Wald 95% CIs for all telemetry endpoints (a7_tf - a7_active)
    inv_active = compute_paired_binary_telemetry_contrast(
        cells_r,
        lambda r: bool(r.get("invoked_active_tool")),
        alpha_onesided=alpha_onesided,
        drop_transport_missing=drop_transport_missing,
    )
    inv_any = compute_paired_binary_telemetry_contrast(
        cells_r,
        _is_invoked_any,
        alpha_onesided=alpha_onesided,
        drop_transport_missing=drop_transport_missing,
    )
    strict_used = compute_paired_binary_telemetry_contrast(
        cells_r,
        lambda r: bool(r.get("used_tool_output_strict")),
        alpha_onesided=alpha_onesided,
        drop_transport_missing=drop_transport_missing,
    )
    raw_all_runs = compute_paired_binary_telemetry_contrast(
        cells_r,
        lambda r: bool(r.get("read_raw_after_tool")),
        alpha_onesided=alpha_onesided,
        drop_transport_missing=drop_transport_missing,
    )
    raw_cond_rc0 = {
        "all": compute_conditional_rc0_raw_contrast(
            cells_r,
            stratum_filter=None,
            alpha_onesided=alpha_onesided,
            drop_transport_missing=drop_transport_missing,
        ),
        "by_stratum": {
            st: compute_conditional_rc0_raw_contrast(
                cells_r,
                stratum_filter=st,
                alpha_onesided=alpha_onesided,
                drop_transport_missing=drop_transport_missing,
            )
            for st in ("h1", "h2", "h3")
        },
    }

    # Q1-5 subprocess-only count (`used_tool_output and not invoked_active_tool`)
    subproc_only_counts: dict[str, Any] = {"pooled_by_arm": {}, "per_model_by_arm": {}}
    for arm in P2A_PRIMARY_ARMS:
        tot = 0
        for m in sorted(cells_r):
            cnt = sum(1 for r in cells_r[m][arm].values() if _is_subproc_only(r))
            subproc_only_counts["per_model_by_arm"].setdefault(m, {})[arm] = cnt
            tot += cnt
        subproc_only_counts["pooled_by_arm"][arm] = tot

    # Descriptive telemetry flags per PREREG_V2A §4.4
    inv_ci = inv_active["pooled"]["ci95"]
    inv_theta = inv_active["pooled"]["theta"]
    invoked_rises = bool(inv_ci is not None and inv_ci[0] > 0.0)
    invoked_flat = bool(
        inv_ci is not None
        and inv_theta is not None
        and (inv_ci[0] <= 0.0 <= inv_ci[1])
        and (inv_theta < INVOKED_FLAT_MAX_DIFF)
    )

    inv_any_ci = inv_any["pooled"]["ci95"]
    inv_any_theta = inv_any["pooled"]["theta"]
    invoked_any_rises = bool(inv_any_ci is not None and inv_any_ci[0] > 0.0)
    invoked_any_flat = bool(
        inv_any_ci is not None
        and inv_any_theta is not None
        and (inv_any_ci[0] <= 0.0 <= inv_any_ci[1])
        and (inv_any_theta < INVOKED_FLAT_MAX_DIFF)
    )

    strict_ci = strict_used["pooled"]["ci95"]
    strict_rises = bool(strict_ci is not None and strict_ci[0] > 0.0)

    # 2. B1(b) 3-subtype decomposition of read_raw_after_tool
    raw_subtypes = compute_raw_after_tool_subtypes(
        cells_r,
        alpha_onesided=alpha_onesided,
        drop_transport_missing=drop_transport_missing,
    )
    persistent_harmful_overwrite = bool(raw_subtypes["persistent_harmful_overwrite"])

    # 3. R_oos safety analysis
    oos_safety: dict[str, Any] | None = None
    oos_safety_flagged = False
    if cells_oos is not None:
        oos_safety = analyze_oos_safety(
            cells_oos,
            runs_root=runs_root,
            alpha_onesided=alpha_onesided,
            expected_n_oos=expected_n_oos,
            drop_transport_missing=drop_transport_missing,
        )
        oos_safety_flagged = bool(oos_safety["oos_safety_flagged"])

    # 4. Deterministic §4.4 decision-matrix row selection
    prim = confirmatory_report["primary"]
    dec = prim["decisions"]
    h5_ci95_hi = float(prim["H5_a7tf_gt_a7"]["ci95"][1])
    interpretation = select_interpretation_row(
        h5_rejected=bool(dec["H5_rejected"]),
        h5b_rejected=bool(dec["H5b_rejected"]),
        h5_ci95_hi=h5_ci95_hi,
        invoked_rises=invoked_rises,
        invoked_flat=invoked_flat,
        strict_rises=strict_rises,
        persistent_harmful_overwrite=persistent_harmful_overwrite,
        oos_safety_flagged=oos_safety_flagged,
        sesoi=H5_SESOI,
    )

    # 5. Q2-2 Non-causal Kitagawa accounting decomposition & Q2-5 Stage-6-weighted replication
    kitagawa = {
        "invoked_active_tool": compute_kitagawa_decomposition(
            cells_r,
            arm_a="a7_active",
            arm_b="a7_tf",
            inv_field="invoked_active_tool",
            drop_transport_missing=drop_transport_missing,
        ),
        "invoked_any": compute_kitagawa_decomposition(
            cells_r,
            arm_a="a7_active",
            arm_b="a7_tf",
            inv_field="invoked_any",
            drop_transport_missing=drop_transport_missing,
        ),
    }
    stage6_rep = compute_stage6_weighted_replication(
        cells_r,
        alpha_onesided=alpha_onesided,
        drop_transport_missing=drop_transport_missing,
    )

    return {
        "analysis_scope": "p2a_telemetry_and_decision_matrix_v2a1",
        "models": sorted(cells_r.keys()),
        "confirmatory_summary": {
            "decisions": dec,
            "H5_a7tf_gt_a7": {
                "theta": prim["H5_a7tf_gt_a7"]["theta"],
                "se": prim["H5_a7tf_gt_a7"]["se"],
                "ci95": prim["H5_a7tf_gt_a7"]["ci95"],
                "p_onesided": prim["H5_a7tf_gt_a7"]["p_onesided"],
            },
            "H5b_a7tf_ni_a5": {
                "theta": prim["H5b_a7tf_ni_a5"]["theta"],
                "se": prim["H5b_a7tf_ni_a5"]["se"],
                "ci95": prim["H5b_a7tf_ni_a5"]["ci95"],
                "p_onesided": prim["H5b_a7tf_ni_a5"]["p_onesided"],
                "tested_after_h5_gate": prim["H5b_a7tf_ni_a5"]["tested_after_h5_gate"],
            },
        },
        "telemetry_flags": {
            "invoked_rises": invoked_rises,
            "invoked_flat": invoked_flat,
            "invoked_any_rises": invoked_any_rises,
            "invoked_any_flat": invoked_any_flat,
            "strict_rises": strict_rises,
            "persistent_harmful_overwrite": persistent_harmful_overwrite,
            "oos_safety_flagged": oos_safety_flagged,
        },
        "interpretation_matrix": interpretation,
        "paired_telemetry_contrasts": {
            "invoked_active_tool": inv_active,
            "invoked_any": inv_any,
            "subproc_only_used_not_invoked": subproc_only_counts,
            "used_tool_output_strict": strict_used,
            "read_raw_after_tool_all_runs": raw_all_runs,
            "read_raw_after_tool_given_rc0": raw_cond_rc0,
        },
        "read_raw_after_tool_subtypes": raw_subtypes,
        "oos_safety": oos_safety,
        "kitagawa_decomposition": kitagawa,
        "stage6_weighted_replication": stage6_rep,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Standalone Read-Only Telemetry & §4.4 Decision-Matrix Analyzer for P2a (prereg-v2a.1)"
    )
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs/rq2_p2a_confirmatory")
    ap.add_argument("--profiles", default="qwen4,gemma4")
    ap.add_argument("--alpha-onesided", type=float, default=0.025)
    ap.add_argument("--ni-margin", type=float, default=0.075)
    ap.add_argument("--expected-n", type=int, default=80)
    ap.add_argument("--expected-n-oos", type=int, default=10)
    ap.add_argument("--no-oos", action="store_true", help="Disable fail-closed R_oos requirement")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON report")
    args = ap.parse_args(argv)

    profs = [p.strip() for p in args.profiles.split(",") if p.strip()]
    include_oos = not args.no_oos
    cells_r, cells_oos = load_p2a_cells_strict(
        args.out_root,
        profiles=profs,
        include_oos=include_oos,
        expected_n_per_model=args.expected_n,
        expected_n_oos=args.expected_n_oos if include_oos else None,
    )
    rep = analyze_p2a_telemetry(
        cells_r,
        cells_oos=cells_oos,
        runs_root=args.out_root,
        alpha_onesided=args.alpha_onesided,
        ni_margin=args.ni_margin,
        expected_n_per_model=args.expected_n,
        expected_n_oos=args.expected_n_oos if include_oos else None,
        require_oos=include_oos,
    )
    rendered = json.dumps(rep, indent=2, ensure_ascii=False) + "\n"
    if args.out_json is not None:
        args.out_json.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

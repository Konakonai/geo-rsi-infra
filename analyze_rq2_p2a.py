#!/usr/bin/env python3
"""Confirmatory Statistical Analyzer for P2a Tool-First Cue Experiment (`PREREG_V2A`).

Implements the pre-registered P2a Statistical Analysis Plan (`docs/PREREG_V2A.md`):
  1. Primary dataset: Family `R` (`80` sealed instances `7300..7379`: `20 h1 / 30 h2 / 30 h3`,
     balanced across `ber/hel/mel/vie`) × 2 models (`qwen4`, `gemma4`) × 3 arms
     (`a5_passive_ksys`, `a7_active`, `a7_tf`) = `480` rollouts.
  2. Exact Fixed-Sequence Gatekeeper at one-sided `alpha = 0.025` (exact FWER <= 0.025):
     - **H5 (Step 1, Primary)**: `a7_tf - a7_active > 0` pooled across both models via
       instance-clustered Wald (`analyze_rq2_confirmatory.clustered_wald_from_cells`).
     - **H5b (Step 2, Strictly Gated on H5)**: Tested iff `H5` rejects; non-inferiority
       `a7_tf - a5_passive_ksys > -delta` (`delta = 7.5 pp`, plus `delta = 5.0 pp` sensitivity
       and descriptive superiority check strictly outside FWER).
  3. Telemetry & Mechanism Stratification:
     - Per-model and per-stratum (`h1/h2/h3`) breakdown of pass rates and
       `invoked_active_tool`, `active_tool_rc0`, `used_tool_output`,
       `read_raw_after_tool`, `used_tool_output_strict`, `inspected_tool_source`.
     - Conditional pass rates (`pass | strict_tool_user`, `pass | caller_raw_overwrite`,
       `pass | non_caller`).
  4. Completion-Token GMRs (`a7_tf / a5_passive_ksys`, `a7_tf / a7_active`), plus
     `itt_transport_missing_as_fail` and `wall_timeout_as_missing` sensitivities.
  5. Secondary Negative Control (`R_oos`, `10` instances `7380..7389` × 2 models ×
     `a7_active` vs `a7_tf` = `40` rollouts): fail-closed verification and paired contrast.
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
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import (  # noqa: E402
    _cell_direction_heterogeneity,
    _is_transport_missing,
    _strict_completion_tokens,
    clustered_wald_from_cells,
)

P2A_PRIMARY_ARMS: tuple[str, ...] = ("a5_passive_ksys", "a7_active", "a7_tf")
P2A_OOS_ARMS: tuple[str, ...] = ("a7_active", "a7_tf")


def _extract_pass_diffs(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    arm_a: str,
    arm_b: str,
    *,
    drop_transport_missing: bool = True,
    drop_wall_timeout: bool = False,
) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, int]]:
    """Build `{('R', model): {cid: pass_a - pass_b}}` and dropped counts."""
    cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
    dropped_by_model: dict[str, int] = {}
    for model in sorted(cells_r):
        arm_map = cells_r[model]
        if arm_a not in arm_map or arm_b not in arm_map:
            raise KeyError(f"Model {model!r} missing required arm ({arm_a!r} or {arm_b!r}); present={sorted(arm_map)}")
        ra = arm_map[arm_a]
        rb = arm_map[arm_b]
        common = sorted(set(ra.keys()) & set(rb.keys()))
        diffs: dict[str, float] = {}
        dropped = 0
        for cid in common:
            a_rec, b_rec = ra[cid], rb[cid]
            if drop_transport_missing and (_is_transport_missing(a_rec) or _is_transport_missing(b_rec)):
                dropped += 1
                continue
            if drop_wall_timeout and (
                str(a_rec.get("termination") or "") == "wall_timeout"
                or str(b_rec.get("termination") or "") == "wall_timeout"
            ):
                dropped += 1
                continue
            pa = 0.0 if _is_transport_missing(a_rec) else (1.0 if a_rec.get("pass") else 0.0)
            pb = 0.0 if _is_transport_missing(b_rec) else (1.0 if b_rec.get("pass") else 0.0)
            diffs[cid] = pa - pb
        cell_diffs[("R", model)] = diffs
        dropped_by_model[model] = dropped
    return cell_diffs, dropped_by_model


def _extract_log_token_diffs(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    arm_a: str,
    arm_b: str,
    *,
    drop_wall_timeout: bool = False,
) -> dict[tuple[str, str], dict[str, float]]:
    """Build `{('R', model): {cid: log(tok_a) - log(tok_b)}}` with fail-closed token validation."""
    cell_diffs: dict[tuple[str, str], dict[str, float]] = {}
    for model in sorted(cells_r):
        arm_map = cells_r[model]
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
            ta = _strict_completion_tokens(a_rec, cell=("R", model), arm=arm_a, cid=cid)
            tb = _strict_completion_tokens(b_rec, cell=("R", model), arm=arm_b, cid=cid)
            diffs[cid] = math.log(ta) - math.log(tb)
        cell_diffs[("R", model)] = diffs
    return cell_diffs


def _run_fixed_sequence(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    drop_transport_missing: bool = True,
    drop_wall_timeout: bool = False,
) -> dict[str, Any]:
    """Execute exact fixed-sequence gatekeeper: H5 (`a7_tf > a7_active`) -> gated H5b (`a7_tf - a5 > -delta`)."""
    h5_diffs, h5_drop = _extract_pass_diffs(
        cells_r,
        "a7_tf",
        "a7_active",
        drop_transport_missing=drop_transport_missing,
        drop_wall_timeout=drop_wall_timeout,
    )
    h5_res = clustered_wald_from_cells(
        h5_diffs,
        margin=0.0,
        direction="greater",
        ci_alpha_onesided=alpha_onesided,
    )
    h5_p = h5_res["p_onesided"]
    h5_rejected = bool(h5_p is not None and h5_p <= alpha_onesided + 1e-15)
    h5_res["alpha_onesided"] = alpha_onesided
    h5_res["rejected"] = h5_rejected
    h5_res["dropped_pairs_by_model"] = h5_drop
    h5_res["direction_heterogeneity"] = _cell_direction_heterogeneity(h5_res["cell_means"], h5_res["theta"])

    h5b_diffs, h5b_drop = _extract_pass_diffs(
        cells_r,
        "a7_tf",
        "a5_passive_ksys",
        drop_transport_missing=drop_transport_missing,
        drop_wall_timeout=drop_wall_timeout,
    )
    h5b_res = clustered_wald_from_cells(
        h5b_diffs,
        margin=ni_margin,
        direction="greater",
        ci_alpha_onesided=alpha_onesided,
    )
    h5b_p = h5b_res["p_onesided"]
    h5b_tested = h5_rejected
    h5b_rejected = bool(h5b_tested and h5b_p is not None and h5b_p <= alpha_onesided + 1e-15)
    h5b_res["alpha_onesided"] = alpha_onesided
    h5b_res["tested_after_h5_gate"] = h5b_tested
    h5b_res["rejected"] = h5b_rejected
    h5b_res["blocked_by_h5_gate"] = not h5b_tested
    h5b_res["dropped_pairs_by_model"] = h5b_drop
    h5b_res["direction_heterogeneity"] = _cell_direction_heterogeneity(h5b_res["cell_means"], h5b_res["theta"])

    # Stricter delta = 5.0 pp sensitivity + descriptive superiority (strictly outside FWER)
    h5b_5pp = clustered_wald_from_cells(
        h5b_diffs,
        margin=0.050,
        direction="greater",
        ci_alpha_onesided=alpha_onesided,
    )
    h5b_5pp["tested_after_h5_gate"] = h5b_tested
    h5b_5pp["rejected_at_5pp"] = bool(
        h5b_tested and h5b_5pp["p_onesided"] is not None and h5b_5pp["p_onesided"] <= alpha_onesided + 1e-15
    )

    ci_lo = h5b_res["ci95"][0]
    return {
        "alpha_onesided": alpha_onesided,
        "fwer_control": "exact_fixed_sequence_gatekeeper (H5 -> H5b, FWER <= alpha_onesided)",
        "ni_margin": ni_margin,
        "H5_a7tf_gt_a7": h5_res,
        "H5b_a7tf_ni_a5": h5b_res,
        "H5b_sensitivity_5pp": h5b_5pp,
        "decisions": {
            "H5_rejected": h5_rejected,
            "H5b_tested": h5b_tested,
            "H5b_rejected": h5b_rejected,
        },
        "descriptive_h5b_superiority_ci95_gt_0": bool(ci_lo > 0.0),
    }


def _summarize_arm_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    n_pass = sum(1 for r in rows if r.get("pass"))
    inv = [r for r in rows if r.get("invoked_active_tool")]
    rc0 = [r for r in rows if r.get("active_tool_rc0")]
    used = [r for r in rows if r.get("used_tool_output")]
    raw_after = [r for r in rows if r.get("read_raw_after_tool")]
    strict = [r for r in rows if r.get("used_tool_output_strict")]
    peek = [r for r in rows if r.get("inspected_tool_source")]
    non_callers = [r for r in rows if not r.get("invoked_active_tool")]
    raw_callers = [r for r in rows if r.get("active_tool_rc0") and r.get("read_raw_after_tool")]
    terms = Counter(str(r.get("termination") or "unknown") for r in rows)
    states = Counter(str(r.get("diagnosis_state") or "unknown") for r in rows)
    return {
        "n": n,
        "passed": n_pass,
        "pass_rate": round(n_pass / n, 4),
        "invoked_active_tool_rate": round(len(inv) / n, 4),
        "active_tool_rc0_rate": round(len(rc0) / n, 4),
        "active_tool_rc0_given_inv": round(len(rc0) / len(inv), 4) if inv else None,
        "used_tool_output_rate": round(len(used) / n, 4),
        "read_raw_after_tool_rate": round(len(raw_after) / n, 4),
        "used_tool_output_strict_rate": round(len(strict) / n, 4),
        "inspected_tool_source_rate": round(len(peek) / n, 4),
        "pass_given_strict_tool_user": {
            "passed": sum(1 for r in strict if r.get("pass")),
            "n": len(strict),
            "rate": round(sum(1 for r in strict if r.get("pass")) / len(strict), 4) if strict else None,
        },
        "pass_given_caller_raw_overwrite": {
            "passed": sum(1 for r in raw_callers if r.get("pass")),
            "n": len(raw_callers),
            "rate": round(sum(1 for r in raw_callers if r.get("pass")) / len(raw_callers), 4) if raw_callers else None,
        },
        "pass_given_non_caller": {
            "passed": sum(1 for r in non_callers if r.get("pass")),
            "n": len(non_callers),
            "rate": round(sum(1 for r in non_callers if r.get("pass")) / len(non_callers), 4) if non_callers else None,
        },
        "terminations": dict(terms),
        "states": dict(states),
        "avg_turns": round(sum(int(r.get("llm_turns") or 0) for r in rows) / n, 2),
        "avg_completion_tokens": round(sum(int(r.get("completion_tokens") or 0) for r in rows) / n, 1),
    }


def _token_gmr_summary(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    arm_a: str,
    arm_b: str,
    *,
    alpha_onesided: float = 0.025,
    drop_wall_timeout: bool = False,
) -> dict[str, Any]:
    diffs = _extract_log_token_diffs(cells_r, arm_a, arm_b, drop_wall_timeout=drop_wall_timeout)
    w = clustered_wald_from_cells(diffs, margin=0.0, direction="less", ci_alpha_onesided=alpha_onesided)
    w["gmr"] = round(math.exp(w["theta"]), 4)
    w["gmr_ci95"] = [round(math.exp(w["ci95"][0]), 4), round(math.exp(w["ci95"][1]), 4)]
    w["pct_change"] = round((math.exp(w["theta"]) - 1.0) * 100.0, 2)
    return w


def analyze_p2a_oos(
    cells_oos: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    alpha_onesided: float = 0.025,
    expected_n_oos: int | None = None,
) -> dict[str, Any]:
    """Analyze secondary R_oos negative control (a7_tf vs a7_active)."""
    per_model: dict[str, Any] = {}
    all_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in P2A_OOS_ARMS}
    for model in sorted(cells_oos):
        arm_map = cells_oos[model]
        common = sorted(set.intersection(*(set(arm_map[a].keys()) for a in P2A_OOS_ARMS)))
        if expected_n_oos is not None and len(common) != expected_n_oos:
            raise ValueError(f"R_oos model={model} expected {expected_n_oos} paired instances, got {len(common)}")
        per_model[model] = {}
        for arm in P2A_OOS_ARMS:
            rows = [arm_map[arm][c] for c in common]
            per_model[model][arm] = _summarize_arm_records(rows)
            all_by_arm[arm].extend(rows)

    pooled_by_arm = {arm: _summarize_arm_records(all_by_arm[arm]) for arm in P2A_OOS_ARMS}
    # Paired contrast a7_tf - a7_active on R_oos
    diffs, dropped = _extract_pass_diffs(cells_oos, "a7_tf", "a7_active", drop_transport_missing=True)
    contrast = clustered_wald_from_cells(diffs, margin=0.0, direction="greater", ci_alpha_onesided=alpha_onesided)
    contrast["dropped_pairs_by_model"] = dropped

    # Fail-closed check: radiometry.py should exit non-zero (active_tool_rc0 == 0) on OOS uncalibrated rasters
    fail_closed_violations = {
        arm: sum(1 for r in all_by_arm[arm] if r.get("active_tool_rc0"))
        for arm in P2A_OOS_ARMS
    }
    return {
        "n_models": len(cells_oos),
        "arms": list(P2A_OOS_ARMS),
        "per_model": per_model,
        "pooled_by_arm": pooled_by_arm,
        "contrast_a7tf_minus_a7": contrast,
        "fail_closed_rc0_violations": fail_closed_violations,
        "fail_closed_ok": all(v == 0 for v in fail_closed_violations.values()),
    }


def analyze_p2a_confirmatory(
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]],
    *,
    cells_oos: dict[str, dict[str, dict[str, dict[str, Any]]]] | None = None,
    alpha_onesided: float = 0.025,
    ni_margin: float = 0.075,
    expected_n_per_model: int | None = 80,
    expected_n_oos: int | None = 10,
) -> dict[str, Any]:
    """Run full pre-registered P2a confirmatory analysis (`PREREG_V2A`)."""
    if not cells_r:
        raise ValueError("cells_r must contain at least one model")

    # Validate completeness across required P2a arms
    common_by_model: dict[str, list[str]] = {}
    for model in sorted(cells_r):
        arm_map = cells_r[model]
        for arm in P2A_PRIMARY_ARMS:
            if arm not in arm_map:
                raise KeyError(f"Model {model!r} missing P2a primary arm {arm!r}")
        common = sorted(set.intersection(*(set(arm_map[a].keys()) for a in P2A_PRIMARY_ARMS)))
        if expected_n_per_model is not None and len(common) != expected_n_per_model:
            raise ValueError(
                f"Model {model!r} expected {expected_n_per_model} paired R instances across {P2A_PRIMARY_ARMS}, "
                f"got {len(common)}"
            )
        common_by_model[model] = common

    primary = _run_fixed_sequence(
        cells_r,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        drop_transport_missing=True,
        drop_wall_timeout=False,
    )
    sens_itt = _run_fixed_sequence(
        cells_r,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        drop_transport_missing=False,
        drop_wall_timeout=False,
    )
    sens_wt = _run_fixed_sequence(
        cells_r,
        alpha_onesided=alpha_onesided,
        ni_margin=ni_margin,
        drop_transport_missing=True,
        drop_wall_timeout=True,
    )

    # Token GMRs (primary & wall_timeout_as_missing)
    token_gmrs = {
        "a7tf_over_a5": _token_gmr_summary(cells_r, "a7_tf", "a5_passive_ksys", alpha_onesided=alpha_onesided),
        "a7tf_over_a7": _token_gmr_summary(cells_r, "a7_tf", "a7_active", alpha_onesided=alpha_onesided),
        "a7_over_a5": _token_gmr_summary(cells_r, "a7_active", "a5_passive_ksys", alpha_onesided=alpha_onesided),
    }
    token_gmrs_wt = {
        "a7tf_over_a5": _token_gmr_summary(
            cells_r, "a7_tf", "a5_passive_ksys", alpha_onesided=alpha_onesided, drop_wall_timeout=True
        ),
        "a7tf_over_a7": _token_gmr_summary(
            cells_r, "a7_tf", "a7_active", alpha_onesided=alpha_onesided, drop_wall_timeout=True
        ),
    }

    # Per-model and per-stratum (h1/h2/h3) breakdown + telemetry
    per_model: dict[str, Any] = {}
    pooled_arms: dict[str, list[dict[str, Any]]] = {a: [] for a in P2A_PRIMARY_ARMS}
    pooled_strata: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for model in sorted(cells_r):
        arm_map = cells_r[model]
        cids = common_by_model[model]
        strata = sorted({str(arm_map["a7_tf"][c].get("stratum") or "unknown") for c in cids})
        m_arms: dict[str, Any] = {}
        m_strata: dict[str, dict[str, Any]] = {}
        for arm in P2A_PRIMARY_ARMS:
            rows = [arm_map[arm][c] for c in cids]
            m_arms[arm] = _summarize_arm_records(rows)
            pooled_arms[arm].extend(rows)
        for st in strata:
            st_cids = [c for c in cids if str(arm_map["a7_tf"][c].get("stratum") or "unknown") == st]
            m_strata[st] = {}
            pooled_strata.setdefault(st, {a: [] for a in P2A_PRIMARY_ARMS})
            for arm in P2A_PRIMARY_ARMS:
                rows = [arm_map[arm][c] for c in st_cids]
                m_strata[st][arm] = _summarize_arm_records(rows)
                pooled_strata[st][arm].extend(rows)

        # Single-model clustered Wald (F=1, M=1) for descriptive per-model CIs
        single_h5 = clustered_wald_from_cells(
            _extract_pass_diffs({model: arm_map}, "a7_tf", "a7_active")[0],
            margin=0.0,
            direction="greater",
            ci_alpha_onesided=alpha_onesided,
        )
        single_h5b = clustered_wald_from_cells(
            _extract_pass_diffs({model: arm_map}, "a7_tf", "a5_passive_ksys")[0],
            margin=ni_margin,
            direction="greater",
            ci_alpha_onesided=alpha_onesided,
        )
        per_model[model] = {
            "n_instances": len(cids),
            "per_arm": m_arms,
            "by_stratum": m_strata,
            "contrasts": {
                "a7tf_minus_a7": single_h5,
                "a7tf_minus_a5": single_h5b,
            },
        }

    pooled_summary = {
        "per_arm": {arm: _summarize_arm_records(pooled_arms[arm]) for arm in P2A_PRIMARY_ARMS},
        "by_stratum": {
            st: {arm: _summarize_arm_records(pooled_strata[st][arm]) for arm in P2A_PRIMARY_ARMS}
            for st in sorted(pooled_strata)
        },
    }

    report: dict[str, Any] = {
        "analysis_scope": "p2a_confirmatory_fixed_sequence",
        "models": sorted(cells_r.keys()),
        "expected_n_per_model": expected_n_per_model,
        "primary": primary,
        "token_gmrs": token_gmrs,
        "sensitivities": {
            "itt_transport_missing_as_fail": sens_itt,
            "wall_timeout_as_missing": {
                **sens_wt,
                "token_gmrs": token_gmrs_wt,
            },
        },
        "pooled_R": pooled_summary,
        "per_model_R": per_model,
    }
    if cells_oos is not None:
        report["negative_control_R_oos"] = analyze_p2a_oos(
            cells_oos,
            alpha_onesided=alpha_onesided,
            expected_n_oos=expected_n_oos,
        )
    return report


def load_p2a_cells_from_dir(
    out_root: Path,
    *,
    profiles: list[str] = ["qwen4", "gemma4"],
    include_oos: bool = True,
) -> tuple[
    dict[str, dict[str, dict[str, dict[str, Any]]]],
    dict[str, dict[str, dict[str, dict[str, Any]]]] | None,
]:
    cells_r: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    cells_oos: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in profiles:
        rp = out_root / prof / "R" / "rq2_records.json"
        if not rp.is_file():
            raise FileNotFoundError(f"Missing P2a R records: {rp}")
        cells_r[prof] = json.loads(rp.read_text(encoding="utf-8"))
        if include_oos:
            op = out_root / prof / "R_oos" / "rq2_records.json"
            if op.is_file():
                cells_oos[prof] = json.loads(op.read_text(encoding="utf-8"))
    return cells_r, (cells_oos if (include_oos and len(cells_oos) == len(profiles)) else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Confirmatory Statistical Analyzer for P2a (PREREG_V2A)")
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs/rq2_p2a_confirmatory")
    ap.add_argument("--profiles", default="qwen4,gemma4")
    ap.add_argument("--alpha-onesided", type=float, default=0.025)
    ap.add_argument("--ni-margin", type=float, default=0.075)
    ap.add_argument("--expected-n", type=int, default=80)
    ap.add_argument("--expected-n-oos", type=int, default=10)
    ap.add_argument("--no-oos", action="store_true")
    args = ap.parse_args(argv)

    profs = [p.strip() for p in args.profiles.split(",") if p.strip()]
    cells_r, cells_oos = load_p2a_cells_from_dir(args.out_root, profiles=profs, include_oos=not args.no_oos)
    rep = analyze_p2a_confirmatory(
        cells_r,
        cells_oos=cells_oos,
        alpha_onesided=args.alpha_onesided,
        ni_margin=args.ni_margin,
        expected_n_per_model=args.expected_n,
        expected_n_oos=args.expected_n_oos,
    )
    out_file = args.out_root / "p2a_confirmatory_report.json"
    out_file.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

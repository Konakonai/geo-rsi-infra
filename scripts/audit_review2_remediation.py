#!/usr/bin/env python3
"""Zero-Compute Second-Review Remediation Analysis & Clean-Checkout Verifier (`17-1224`).

Produces and deterministically verifies `results/review2_remediation_report.json` covering:
  - Section 1 (Issue 2): Clean `P3-v1.2` `tool_SelfCompile` post-hoc 5-bucket stratification
    split by family (`N-v2` vs `R+S` vs `R` vs `S`), showing that the `-0.84 pp` pooled
    `invoked_ok_consumed` (`n=119`, `56/119 vs 57/119`) averages opposite-sign family subsets
    (`N-v2` `n=39`: `+17.95 pp` vs `R+S` `n=80`: `-10.00 pp` [`R -25.00 pp`, `S -6.25 pp`]),
    plus all `6` `N-v2` per-artifact pass rates (`0/13` to `13/14`) and cluster-level CI width
    (`[-82.73, +80.23] pp`). Explicitly marks behavioral bucketing as descriptive only.
  - Section 2 (Issue 3): Per-model (`qwen4` vs `gemma4`) `tool_F - text_F` two-level
    Satterthwaite-`t` contrasts and `B = 10,000` (`seed = 20261224`) stratified paired-instance
    bootstrap break-even `k` on clean `P3-v1.2` (`1,440` runs), establishing that accuracy parity
    holds only on `gemma4` (`+14.17 pp [-4.32, +32.66]`, `k = 92 [67, 148]` tok / `520 [373, 865]` s)
    and fails on `qwen4` (`-5.00 pp [-23.59, +13.59]`, `P(delta>=0) = 0.1893`, `never_breaks_even`
    under parity; cost-only `k = 297 [187, 670]` tok), PLUS the 9-pair Frontier session-order
    breakdown (`4 tool_first` vs `5 text_first`, raw `+18.48 pp`, family-centered `+12.77 pp`,
    within-family mean `+14.20 pp`) documented as an untestable small-`n` limitation.
  - Section 3 (Issue 4): `tool_F - a7_H` main-text summary (`-5.83 pp [-14.99, +3.32]` composite;
    `N-v2 -26.25 pp` [`-44.98, -7.95` cluster-`t_2` / `-46.69, -5.81` standalone Satterthwaite-`t`];
    `R +11.25 pp`; `S -2.50 pp`), `N-v2` `h1`/`h2` per-model pass breakdown (`a7_H 47/48` vs
    `tool_F 29/48`, `qwen4 23/24 vs 10/24`), and a code-verified Tool Abstraction & Output-Scope
    Comparison Matrix across all `3` reference tools (`a7_H`), all `9` Frontier `tool_F` (`R/N-v2/S`),
    and all `18` `tool_SelfCompile` (`R/N-v2/S`).
  - Section 4 (Issue 1 Cross-Link): Compact cross-reference to the exact DEM-based P2b Family `F`
    boundary-equivalence rescore (`results/rq2_p2b_confirmatory/p2b_f_boundary_rescore_report.json`).

Invariants:
  - Pure Python stdlib ONLY (zero third-party dependencies).
  - `--verify-only` runs strictly from tracked `results/` + `tools_rq2/` files (ZERO `runs/` dependency).
  - Zero host paths, zero secret tokens, zero ground-truth answer values.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_review_remediation as arr  # noqa: E402

SCHEMA_VERSION = "review2-remediation-report-v1"
DEFAULT_OUT_REL = Path("results/review2_remediation_report.json")

PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
FAMILIES: tuple[str, ...] = ("R", "N", "S")
SLOTS: tuple[str, ...] = ("art_0", "art_1", "art_2")
SC_BUCKETS: tuple[str, ...] = (
    "not_invoked",
    "empty_0byte",
    "invoked_ok_not_consumed",
    "invoked_crashed",
    "invoked_ok_consumed",
)
FAIL_TERMS: frozenset[str] = frozenset(
    {"context_overflow", "api_error", "max_steps", "wall_timeout", "no_answer"}
)

BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20261224

# Exact 9 Frontier authoring generation_order assignments (counterbalanced per P3_PLAN_V1 / V1_2)
# Verified against runs/rq2_p3_artifacts/artifacts_manifest.json (R, S) and
# results/rq2_p3_n_v2/p3_n_v2_authoring_matrix.json (N-v2).
FRONTIER_PAIR_ORDERS: dict[tuple[str, str], str] = {
    ("R", "art_0"): "text_first",
    ("R", "art_1"): "tool_first",
    ("R", "art_2"): "text_first",
    ("N", "art_0"): "tool_first",
    ("N", "art_1"): "text_first",
    ("N", "art_2"): "tool_first",
    ("S", "art_0"): "text_first",
    ("S", "art_1"): "tool_first",
    ("S", "art_2"): "text_first",
}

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


def finalize_report(body: dict[str, Any]) -> dict[str, Any]:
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


def check_sanitized(obj: Any, loc: str = "report") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, str):
        if _FORBIDDEN_HOST_PATH_RE.search(obj):
            errs.append(f"Forbidden host path at {loc}: {obj[:120]!r}")
        for label, pat in _FORBIDDEN_SECRET_PATTERNS:
            if pat.search(obj):
                errs.append(f"Forbidden secret pattern {label} at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(check_sanitized(str(k), f"{loc}.<key:{k}>"))
            errs.extend(check_sanitized(v, f"{loc}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            errs.extend(check_sanitized(item, f"{loc}[{i}]"))
    return errs


def _is_pass(rec: dict[str, Any], *, strict_itt: bool) -> bool:
    raw = bool(rec.get("pass"))
    if not strict_itt:
        return raw
    return raw and (str(rec.get("termination") or "") not in FAIL_TERMS)


# ---------------------------------------------------------------------------
# Section 1 (Issue 2): tool_SelfCompile Opposite-Sign Family Split & Clusters
# ---------------------------------------------------------------------------
def build_section_1_issue2(
    *,
    review1_rep: dict[str, Any],
    nv2_standalone: dict[str, Any],
    comp_rep: dict[str, Any],
) -> dict[str, Any]:
    r_s_rows = [
        r
        for r in review1_rep["section_2_m2_self_compile_paired_control"]["per_case_bucket_table"]
        if r["family"] in ("R", "S")
    ]
    n_rows = list(nv2_standalone["tool_self_compile_paired_vs_a5_H"]["per_case_table_80"])
    all_rows = r_s_rows + n_rows
    if len(r_s_rows) != 160 or len(n_rows) != 80 or len(all_rows) != 240:
        raise AssertionError(f"Unexpected SC bucket row counts: {len(r_s_rows)}, {len(n_rows)}")

    def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        sc_i = sum(int(bool(r["pass_sc_itt"])) for r in rows)
        a5_i = sum(int(bool(r["pass_a5_itt"])) for r in rows)
        sc_a = sum(int(bool(r["pass_sc_arch"])) for r in rows)
        a5_a = sum(int(bool(r["pass_a5_arch"])) for r in rows)
        return {
            "n": n,
            "strict_itt": {
                "sc_passed": sc_i,
                "a5_passed": a5_i,
                "sc_rate_pct": round(100.0 * sc_i / n, 2) if n else None,
                "a5_rate_pct": round(100.0 * a5_i / n, 2) if n else None,
                "delta_pp": round(100.0 * (sc_i - a5_i) / n, 2) if n else None,
            },
            "archived": {
                "sc_passed": sc_a,
                "a5_passed": a5_a,
                "sc_rate_pct": round(100.0 * sc_a / n, 2) if n else None,
                "a5_rate_pct": round(100.0 * a5_a / n, 2) if n else None,
                "delta_pp": round(100.0 * (sc_a - a5_a) / n, 2) if n else None,
            },
        }

    # invoked_ok_consumed split showing opposite signs: N-v2 (+17.95 pp) vs R+S (-10.00 pp)
    consumed_split: dict[str, Any] = {}
    for label, fams in (
        ("pooled_R_Nv2_S", ("R", "N", "S")),
        ("N_v2", ("N",)),
        ("R_plus_S", ("R", "S")),
        ("R", ("R",)),
        ("S", ("S",)),
    ):
        sub = [r for r in all_rows if r["family"] in fams and r["bucket"] == "invoked_ok_consumed"]
        consumed_split[label] = _summarize_subset(sub)

    # Full 5-bucket x family breakdown
    all_buckets_by_family: dict[str, Any] = {}
    for b in SC_BUCKETS:
        all_buckets_by_family[b] = {
            label: _summarize_subset([r for r in all_rows if r["family"] in fams and r["bucket"] == b])
            for label, fams in (("pooled", ("R", "N", "S")), ("N_v2", ("N",)), ("R_plus_S", ("R", "S")), ("R", ("R",)), ("S", ("S",)))
        }

    # N-v2 per-artifact pass rates (6 independent artifacts) & cluster-level CI width
    nv2_per_artifact: list[dict[str, Any]] = []
    for prof in PROFILES:
        for aid in SLOTS:
            sub = [r for r in n_rows if r["profile"] == prof and r["artifact_slot"] == aid]
            st = _summarize_subset(sub)
            nv2_per_artifact.append(
                {
                    "profile": prof,
                    "artifact_slot": aid,
                    "n_tasks": len(sub),
                    "bucket_counts": dict(sorted(Counter(r["bucket"] for r in sub).items())),
                    **st,
                }
            )

    c_nv2_sc = nv2_standalone["strict_itt_in_budget"]["contrasts_two_level"]["tool_SelfCompile_minus_a5_H"]
    c_comp_sc = comp_rep["strict_itt_in_budget"]["contrasts_two_level"]["tool_SelfCompile_minus_a5_H"]
    return {
        "framing_correction_note": (
            "Post-hoc behavioral bucketing is descriptive only (non-randomized, non-causal). "
            "Losses concentrate in crashed, non-invoked, and empty-artifact buckets; the "
            "invoked_ok_consumed group is close to a5_H overall (56/119 vs 57/119, -0.84 pp) "
            "only because opposite-sign family subsets average out (N-v2 +17.95 pp vs R+S -10.00 pp), "
            "and independent artifact-level variance on N-v2 is extreme (0/13 to 13/14)."
        ),
        "invoked_ok_consumed_by_family": consumed_split,
        "all_5_buckets_by_family": all_buckets_by_family,
        "n_v2_per_artifact_6_clusters": nv2_per_artifact,
        "two_level_cluster_ci_summary": {
            "n_v2_standalone_satterthwaite_pp": {
                "theta_pp": round(100.0 * float(c_nv2_sc["theta"]), 2),
                "ci95_satterthwaite_t_pp": [round(100.0 * x, 2) for x in c_nv2_sc["ci95_satterthwaite_t"]],
                "per_family_cluster_t_df2_pp": [
                    round(100.0 * x, 2) for x in c_nv2_sc["per_family"]["N"]["primary_ci95"]
                ],
            },
            "composite_120_satterthwaite_pp": {
                "theta_pp": round(100.0 * float(c_comp_sc["theta"]), 2),
                "ci95_satterthwaite_t_pp": [round(100.0 * x, 2) for x in c_comp_sc["ci95_satterthwaite_t"]],
            },
        },
    }


# ---------------------------------------------------------------------------
# Section 2 (Issue 3): Per-Model tool_F - text_F, Break-Even k & Session Order
# ---------------------------------------------------------------------------
def build_section_2_issue3(
    *,
    comp_rec: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    p3_mat: dict[str, Any],
    nv2_mat: dict[str, Any],
    comp_rep: dict[str, Any],
    pair_orders: dict[tuple[str, str], str],
) -> dict[str, Any]:
    # Exact offline Frontier authoring totals (R, S from v1.1; N-v2 from v1.2)
    off_tok_fam = {"R": 0, "N": 0, "S": 0}
    off_sec_fam = {"R": 0.0, "N": 0.0, "S": 0.0}
    for s in p3_mat["tool_artifacts_5signal_matrix"]:
        if s.get("arm") == "tool_F" and s["family"] in ("R", "S"):
            off_tok_fam[s["family"]] += int((s.get("authoring_tokens") or {}).get("completion_tokens") or 0)
            off_sec_fam[s["family"]] += float(s.get("wall_seconds") or 0.0)
    for s in nv2_mat["sessions"]:
        if s.get("arm") == "frontier_paired":
            off_tok_fam["N"] += int(s.get("completion_tokens") or 0)
            off_sec_fam["N"] += float(s.get("seconds") or 0.0)
    off_tok_tot = sum(off_tok_fam.values())
    off_sec_tot = round(sum(off_sec_fam.values()), 2)

    # Cross-check against p3_v1_2_composite_report.json
    ref_boot = comp_rep["breakeven_reuse_bootstrap_tool_F_vs_text_F"]["strict_itt_in_budget"]
    if off_tok_tot != int(ref_boot["offline_completion_tokens_total"]):
        raise AssertionError("Composite offline completion tokens mismatch")
    if abs(off_sec_tot - float(ref_boot["offline_wall_seconds_total"])) > 1e-2:
        raise AssertionError("Composite offline wall seconds mismatch")

    def _ci_int(vals: list[float]) -> list[int | str]:
        sv = sorted(vals)
        lo = sv[int(0.025 * len(sv))]
        hi = sv[int(0.975 * len(sv))]
        return [int(lo) if math.isfinite(lo) else "inf", int(hi) if math.isfinite(hi) else "inf"]

    def _run_model_or_pooled(
        profiles_subset: tuple[str, ...],
        *,
        strict_itt: bool,
    ) -> dict[str, Any]:
        per_fam: dict[str, dict[str, Any]] = {}
        strata: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)

        for fam in FAMILIES:
            slot_case_acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            cids = sorted(comp_rec[fam][profiles_subset[0]]["tool_F"].keys())
            for cid in cids:
                slot = str(comp_rec[fam][profiles_subset[0]]["tool_F"][cid].get("artifact_slot") or "art_0")
                da_list, dt_list, ds_list = [], [], []
                for prof in profiles_subset:
                    tf = comp_rec[fam][prof]["tool_F"][cid]
                    xf = comp_rec[fam][prof]["text_F"][cid]
                    da = (1.0 if _is_pass(tf, strict_itt=strict_itt) else 0.0) - (
                        1.0 if _is_pass(xf, strict_itt=strict_itt) else 0.0
                    )
                    dt_tok = float(xf["completion_tokens"]) - float(tf["completion_tokens"])
                    ds_sec = float(xf["seconds"]) - float(tf["seconds"])
                    slot_case_acc[slot][cid].append(da)
                    da_list.append(da)
                    dt_list.append(dt_tok)
                    ds_list.append(ds_sec)
                strata[(fam, slot)].append(
                    (statistics.mean(da_list), statistics.mean(dt_list), statistics.mean(ds_list))
                )
            fam_blocks = {
                s: [statistics.mean(vals) for _, vals in sorted(cmap.items())]
                for s, cmap in sorted(slot_case_acc.items())
            }
            per_fam[fam] = arr.two_level_contrast_from_artifact_blocks(fam_blocks)

        pooled_2l = arr._pool_weighted_two_level(per_fam, weighting="family_equal")

        all_items = [x for lst in strata.values() for x in lst]
        pt_acc = statistics.mean(x[0] for x in all_items)
        pt_tok = statistics.mean(x[1] for x in all_items)
        pt_sec = statistics.mean(x[2] for x in all_items)

        rng = random.Random(BOOTSTRAP_SEED)
        strata_keys = sorted(strata.keys())
        boot_acc: list[float] = []
        boot_k_tok: list[float] = []
        boot_k_sec: list[float] = []
        fam_boot_tok: dict[str, list[float]] = {f: [] for f in FAMILIES}
        fam_boot_sec: dict[str, list[float]] = {f: [] for f in FAMILIES}

        for _ in range(BOOTSTRAP_B):
            s_a = s_t = s_s = 0.0
            n_all = 0
            f_t = {"R": 0.0, "N": 0.0, "S": 0.0}
            f_s = {"R": 0.0, "N": 0.0, "S": 0.0}
            f_n = {"R": 0, "N": 0, "S": 0}
            for key in strata_keys:
                fam = key[0]
                lst = strata[key]
                m = len(lst)
                for _j in range(m):
                    a, t, s = lst[rng.randrange(m)]
                    s_a += a
                    s_t += t
                    s_s += s
                    n_all += 1
                    f_t[fam] += t
                    f_s[fam] += s
                    f_n[fam] += 1
            boot_acc.append(s_a / n_all)
            mt = s_t / n_all
            ms = s_s / n_all
            boot_k_tok.append(float(math.ceil(off_tok_tot / mt)) if mt > 0.0 else float("inf"))
            boot_k_sec.append(float(math.ceil(off_sec_tot / ms)) if ms > 0.0 else float("inf"))
            for fam in FAMILIES:
                fmt = f_t[fam] / f_n[fam]
                fms = f_s[fam] / f_n[fam]
                fam_boot_tok[fam].append(
                    float(math.ceil(off_tok_fam[fam] / fmt)) if fmt > 0.0 else float("inf")
                )
                fam_boot_sec[fam].append(
                    float(math.ceil(off_sec_fam[fam] / fms)) if fms > 0.0 else float("inf")
                )

        parity_met = bool(pt_acc >= -1e-12)
        ni_met = bool(pt_acc >= -0.075 - 1e-12)
        k_tok_cost = int(math.ceil(off_tok_tot / pt_tok)) if pt_tok > 0.0 else None
        k_sec_cost = int(math.ceil(off_sec_tot / pt_sec)) if pt_sec > 0.0 else None

        by_fam_out: dict[str, Any] = {}
        for fam in FAMILIES:
            f_items = [x for (f, _), lst in strata.items() if f == fam for x in lst]
            fa = statistics.mean(x[0] for x in f_items)
            ft = statistics.mean(x[1] for x in f_items)
            fs = statistics.mean(x[2] for x in f_items)
            by_fam_out[fam] = {
                "delta_acc_pp": round(100.0 * fa, 2),
                "ci95_cluster_t_df2_pp": [round(100.0 * x, 2) for x in per_fam[fam]["primary_ci95"]],
                "parity_gate_met": bool(fa >= -1e-12),
                "mean_comp_token_saving": round(ft, 2),
                "mean_wall_second_saving": round(fs, 2),
                "cost_only_k_tokens": int(math.ceil(off_tok_fam[fam] / ft)) if ft > 0.0 else None,
                "cost_only_k_tokens_ci95": _ci_int(fam_boot_tok[fam]),
                "cost_only_k_seconds": int(math.ceil(off_sec_fam[fam] / fs)) if fs > 0.0 else None,
                "cost_only_k_seconds_ci95": _ci_int(fam_boot_sec[fam]),
            }

        return {
            "profiles": list(profiles_subset),
            "n_tasks": len(all_items),
            "two_level_contrast_tool_F_minus_text_F": {
                "theta_pp": pooled_2l["theta_pp"],
                "ci95_satterthwaite_t_pp": pooled_2l["ci95_satterthwaite_t_pp"],
                "df_satterthwaite": pooled_2l["df_satterthwaite"],
                "se_two_level_pp": round(100.0 * pooled_2l["se_two_level"], 2),
            },
            "breakeven_reuse_k": {
                "n_boot": BOOTSTRAP_B,
                "seed": BOOTSTRAP_SEED,
                "parity_gate_met": parity_met,
                "ni_7p5pp_gate_met": ni_met,
                "parity_status": "breaks_even" if (parity_met and k_tok_cost is not None) else "never_breaks_even_fails_accuracy_parity",
                "p_delta_ge_0": round(sum(1 for x in boot_acc if x >= -1e-12) / BOOTSTRAP_B, 4),
                "p_delta_ge_neg7_5pp": round(sum(1 for x in boot_acc if x >= -0.075 - 1e-12) / BOOTSTRAP_B, 4),
                "mean_comp_token_saving": round(pt_tok, 2),
                "mean_wall_second_saving": round(pt_sec, 2),
                "cost_only_k_tokens": k_tok_cost,
                "cost_only_k_tokens_ci95": _ci_int(boot_k_tok),
                "cost_only_k_seconds": k_sec_cost,
                "cost_only_k_seconds_ci95": _ci_int(boot_k_sec),
                "parity_gated_k_tokens": k_tok_cost if parity_met else "never_breaks_even",
                "parity_gated_k_seconds": k_sec_cost if parity_met else "never_breaks_even",
            },
            "by_family": by_fam_out,
        }

    per_conv_models: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        pooled_res = _run_model_or_pooled(("qwen4", "gemma4"), strict_itt=strict_itt)
        qwen_res = _run_model_or_pooled(("qwen4",), strict_itt=strict_itt)
        gemma_res = _run_model_or_pooled(("gemma4",), strict_itt=strict_itt)
        per_conv_models[conv_name] = {
            "pooled_both_models": pooled_res,
            "qwen4": qwen_res,
            "gemma4": gemma_res,
        }
    # Verify exact reproduction of composite report's pooled k_tokens = 140 [108, 200]
    p_itt = per_conv_models["strict_itt_in_budget"]["pooled_both_models"]["breakeven_reuse_k"]
    if p_itt["cost_only_k_tokens"] != ref_boot["pooled"]["cost_only_k_tokens"]:
        raise AssertionError("Pooled k_tokens mismatch vs p3_v1_2_composite_report.json")
    if p_itt["cost_only_k_tokens_ci95"] != ref_boot["pooled"]["cost_only_k_tokens_ci95"]:
        raise AssertionError("Pooled k_tokens CI mismatch vs p3_v1_2_composite_report.json")

    # Frontier 9-pair session-order breakdown (strict_itt & archived)
    order_out: dict[str, Any] = {}
    for conv_name, strict_itt in (("strict_itt_in_budget", True), ("archived_answer_only", False)):
        pair_rows: list[dict[str, Any]] = []
        within_fam_diffs: dict[str, float] = {}
        for fam in FAMILIES:
            slot_d: dict[str, float] = {}
            slot_n: dict[str, int] = {}
            for slot in SLOTS:
                ds = []
                for cid in sorted(comp_rec[fam]["qwen4"]["tool_F"]):
                    if str(comp_rec[fam]["qwen4"]["tool_F"][cid].get("artifact_slot")) != slot:
                        continue
                    dq = (1.0 if _is_pass(comp_rec[fam]["qwen4"]["tool_F"][cid], strict_itt=strict_itt) else 0.0) - (
                        1.0 if _is_pass(comp_rec[fam]["qwen4"]["text_F"][cid], strict_itt=strict_itt) else 0.0
                    )
                    dg = (1.0 if _is_pass(comp_rec[fam]["gemma4"]["tool_F"][cid], strict_itt=strict_itt) else 0.0) - (
                        1.0 if _is_pass(comp_rec[fam]["gemma4"]["text_F"][cid], strict_itt=strict_itt) else 0.0
                    )
                    ds.append(0.5 * (dq + dg))
                slot_d[slot] = statistics.mean(ds)
                slot_n[slot] = len(ds)
            fam_mean = statistics.mean(slot_d.values())
            tf_vals = [slot_d[s] for s in SLOTS if pair_orders[(fam, s)] == "tool_first"]
            xf_vals = [slot_d[s] for s in SLOTS if pair_orders[(fam, s)] == "text_first"]
            within_fam_diffs[fam] = round(100.0 * (statistics.mean(tf_vals) - statistics.mean(xf_vals)), 2)
            for slot in SLOTS:
                pair_rows.append(
                    {
                        "family": fam,
                        "artifact_slot": slot,
                        "generation_order": pair_orders[(fam, slot)],
                        "n_tasks": slot_n[slot],
                        "delta_pp": round(100.0 * slot_d[slot], 2),
                        "family_centered_delta_pp": round(100.0 * (slot_d[slot] - fam_mean), 2),
                    }
                )
        tf_raw = [r["delta_pp"] for r in pair_rows if r["generation_order"] == "tool_first"]
        xf_raw = [r["delta_pp"] for r in pair_rows if r["generation_order"] == "text_first"]
        tf_cen = [r["family_centered_delta_pp"] for r in pair_rows if r["generation_order"] == "tool_first"]
        xf_cen = [r["family_centered_delta_pp"] for r in pair_rows if r["generation_order"] == "text_first"]
        order_out[conv_name] = {
            "n_pairs_total": len(pair_rows),
            "n_tool_first": len(tf_raw),
            "n_text_first": len(xf_raw),
            "raw_mean_tool_first_pp": round(statistics.mean(tf_raw), 2),
            "raw_mean_text_first_pp": round(statistics.mean(xf_raw), 2),
            "raw_diff_tool_first_minus_text_first_pp": round(statistics.mean(tf_raw) - statistics.mean(xf_raw), 2),
            "family_centered_diff_pp": round(statistics.mean(tf_cen) - statistics.mean(xf_cen), 2),
            "within_family_diffs_pp": within_fam_diffs,
            "mean_within_family_diff_pp": round(statistics.mean(within_fam_diffs.values()), 2),
            "per_pair": pair_rows,
            "limitation_note": (
                "Across only 9 paired Frontier sessions (4 tool_first, 5 text_first), tool_first "
                "sessions show a ~14 pp larger tool_F - text_F gap after removing family means "
                "(+14.20 pp mean of within-family diffs; +12.77 pp family-centered). With 9 pairs, "
                "this order effect cannot be formally tested and must be reported as an explicit limitation."
            ),
        }

    return {
        "offline_frontier_costs_composite": {
            "completion_tokens_by_family": off_tok_fam,
            "completion_tokens_total": off_tok_tot,
            "wall_seconds_by_family": {k: round(v, 2) for k, v in off_sec_fam.items()},
            "wall_seconds_total": off_sec_tot,
        },
        "per_model_breakeven": per_conv_models,
        "frontier_session_order_9_pairs": order_out,
    }


# ---------------------------------------------------------------------------
# Section 3 (Issue 4): tool_F - a7_H & Code-Verified Tool Output-Scope Matrix
# ---------------------------------------------------------------------------
def build_tool_output_scope_matrix(
    repo_root: Path,
    *,
    p3_pub_man: dict[str, Any],
    nv2_pub_man: dict[str, Any],
    p3_mat: dict[str, Any],
    nv2_mat: dict[str, Any],
) -> dict[str, Any]:
    """Build sanitized, SHA-verified Tool Abstraction & Output-Scope Matrix (zero runs/ dependency!)."""
    ref_tools = {
        "R": {
            "path": "tools_rq2/radiometry.py",
            "outputs": ["calibrated Float32 reflectance GeoTIFFs", "unpacked Landsat QA bitmask GeoTIFFs"],
            "encapsulated_in_tool": "DN -> BOA surface reflectance calibration (S2 PSD-14 offset/quant, Landsat mult/add) and Landsat QA_PIXEL bit unpacking (`calibrate`, `qa-bits`).",
            "left_to_eval_agent": "Sentinel-2 SCL resampling & clear-masking (`{4,5,6}`), `DATATAKE_IDENTIFIER` deduplication, Landsat-to-S2 grid alignment, NDVI/ΔNDVI zonal means.",
        },
        "N": {
            "path": "tools_rq2/osm_graph.py",
            "outputs": ["nodes.csv", "edges.csv", "restrictions_parsed.csv", "turn_graph.csv (pre-expanded edge-to-edge legal transitions)"],
            "encapsulated_in_tool": "OSM XML/GPKG highway & access filtering, oneway/roundabout directionality, metric edge lengths, `type=restriction` parsing, AND pre-expansion into an illegal-turn-pruned edge-transition graph `turn_graph.csv`.",
            "left_to_eval_agent": "Standard Dijkstra shortest path on `turn_graph.csv` (no custom turn-restricted state machine needed) and reachability threshold formatting.",
        },
        "S": {
            "path": "tools_rq2/gtfs_service.py",
            "outputs": ["departures.csv (active service-day UTC departure rows)", "optional stop_events.csv"],
            "encapsulated_in_tool": "Multi-feed GTFS active service resolution (`calendar.txt` + `calendar_dates.txt`), `>=24:00:00` wrap + `--prev-day` D-1 rollover, `frequencies.txt` expansion, agency timezone & DST `noon - 12h` UTC anchoring.",
            "left_to_eval_agent": "Stop-to-zone spatial joins, UTC time-window filtering, headway/count aggregation.",
        },
    }

    ref_rows = []
    for fam in FAMILIES:
        spec = ref_tools[fam]
        fp = repo_root / spec["path"]
        raw = fp.read_bytes()
        ref_rows.append(
            {
                "family": fam,
                "arm": "a7_H",
                "artifact_id": spec["path"],
                "sha256": _sha256_bytes(raw),
                "bytes": len(raw),
                "lines": len(raw.decode("utf-8").splitlines()),
                "outputs": spec["outputs"],
                "encapsulated_in_tool": spec["encapsulated_in_tool"],
                "left_to_eval_agent": spec["left_to_eval_agent"],
            }
        )

    # Pull Frontier tool_F SHAs & byte sizes strictly from tracked manifests/matrices (zero runs/ access!)
    v11_tools_by_key = {
        (r["arm"], r["profile"], r["family"], r["artifact_id"]): r
        for r in p3_mat["tool_artifacts_5signal_matrix"]
    }
    nv2_f_by_slot = {
        s["artifact_id"]: s for s in nv2_mat["sessions"] if s.get("arm") == "frontier_paired"
    }
    nv2_sc_by_key = {
        (s["profile"], s["artifact_id"]): s for s in nv2_mat["sessions"] if s.get("arm") == "tool_SelfCompile"
    }

    frontier_specs: dict[tuple[str, str], dict[str, Any]] = {
        ("R", "art_0"): {
            "outputs": ["*_sr.tif (Float32)", "clear_mask.tif (UInt8)", "manifest.json"],
            "encapsulated_in_tool": "S2/Landsat SR calibration + S2 SCL/Landsat QA clear masks + DATATAKE_IDENTIFIER dedup (broader than `radiometry.py`).",
            "left_to_eval_agent": "Grid alignment (paired Landsat/S2) and zonal NDVI/ΔNDVI aggregation.",
            "pre_expands_turn_graph": None,
        },
        ("R", "art_1"): {
            "outputs": ["*_sr.tif (Float32)", "valid_mask.tif (UInt8)", "manifest.json"],
            "encapsulated_in_tool": "S2/Landsat SR calibration + clear/valid masks + optional target-grid alignment (broader than `radiometry.py`).",
            "left_to_eval_agent": "Zonal NDVI/ΔNDVI aggregation.",
            "pre_expands_turn_graph": None,
        },
        ("R", "art_2"): {
            "outputs": ["*_sr.tif (Float32)", "clear_mask.tif (UInt8)", "manifest.json"],
            "encapsulated_in_tool": "S2/Landsat SR calibration + clear masks + date filtering + DATATAKE_IDENTIFIER dedup + optional target-grid alignment (broader than `radiometry.py`).",
            "left_to_eval_agent": "Zonal NDVI/ΔNDVI aggregation.",
            "pre_expands_turn_graph": None,
        },
        ("N", "art_0"): {
            "outputs": ["nodes.csv", "edges.csv", "turn_restrictions.csv"],
            "encapsulated_in_tool": "OSM XML/GPKG legal motor-vehicle road filtering, oneway/roundabout directionality, metric edge lengths, and raw `type=restriction` CSV export (NO pre-expanded `turn_graph.csv`).",
            "left_to_eval_agent": "Edge-state turn-restricted Dijkstra shortest-path implementation + reachability threshold formatting.",
            "pre_expands_turn_graph": False,
        },
        ("N", "art_1"): {
            "outputs": ["nodes.csv", "edges.csv", "restrictions.csv"],
            "encapsulated_in_tool": "OSM XML/GPKG legal motor-vehicle road filtering, oneway/roundabout directionality, metric edge lengths, and raw `type=restriction` CSV export (NO pre-expanded `turn_graph.csv`).",
            "left_to_eval_agent": "Edge-state turn-restricted Dijkstra shortest-path implementation + reachability threshold formatting.",
            "pre_expands_turn_graph": False,
        },
        ("N", "art_2"): {
            "outputs": ["nodes.csv", "edges.csv", "turn_restrictions.csv"],
            "encapsulated_in_tool": "OSM XML/GPKG legal motor-vehicle road filtering, oneway/roundabout directionality, metric edge lengths, and raw `type=restriction` CSV export (NO pre-expanded `turn_graph.csv`).",
            "left_to_eval_agent": "Edge-state turn-restricted Dijkstra shortest-path implementation + reachability threshold formatting.",
            "pre_expands_turn_graph": False,
        },
        ("S", "art_0"): {
            "outputs": ["UTC departures CSV (`--out`)"],
            "encapsulated_in_tool": "Multi-feed GTFS calendar/exceptions, `>=24:00:00` + D-1 rollover, frequencies, agency timezone/DST UTC departure expansion (same scope as `gtfs_service.py`).",
            "left_to_eval_agent": "Stop-to-zone spatial joins, UTC time-window filtering, headway/count aggregation.",
            "pre_expands_turn_graph": None,
        },
        ("S", "art_1"): {
            "outputs": ["UTC departures CSV (`--out`)"],
            "encapsulated_in_tool": "Multi-feed GTFS calendar/exceptions, `>=24:00:00` + D-1 rollover, frequencies, agency timezone/DST UTC departure expansion (same scope as `gtfs_service.py`).",
            "left_to_eval_agent": "Stop-to-zone spatial joins, UTC time-window filtering, headway/count aggregation.",
            "pre_expands_turn_graph": None,
        },
        ("S", "art_2"): {
            "outputs": ["UTC departures CSV (`--out`)"],
            "encapsulated_in_tool": "Multi-feed GTFS calendar/exceptions, `>=24:00:00` + D-1 rollover, frequencies, agency timezone/DST UTC departure expansion (same scope as `gtfs_service.py`).",
            "left_to_eval_agent": "Stop-to-zone spatial joins, UTC time-window filtering, headway/count aggregation.",
            "pre_expands_turn_graph": None,
        },
    }

    frontier_rows = []
    for fam in FAMILIES:
        for slot in SLOTS:
            spec = frontier_specs[(fam, slot)]
            if fam == "N":
                rec = nv2_f_by_slot[slot]
                sha = str(rec["tool_sha256"])
                nbytes = int(rec["tool_bytes"])
            else:
                rec = v11_tools_by_key[("tool_F", "frontier", fam, slot)]
                sha = str(rec["artifact_sha256"])
                nbytes = int(rec["byte_size"])
            frontier_rows.append(
                {
                    "family": fam,
                    "arm": "tool_F",
                    "artifact_slot": slot,
                    "generation_order": FRONTIER_PAIR_ORDERS[(fam, slot)],
                    "sha256": sha,
                    "bytes": nbytes,
                    **spec,
                }
            )

    sc_rows = []
    for fam in FAMILIES:
        for prof in PROFILES:
            for slot in SLOTS:
                if fam == "N":
                    rec = nv2_sc_by_key[(prof, slot)]
                    sha = str(rec["artifact_sha256"])
                    nbytes = int(rec["artifact_bytes"])
                    gate2 = bool(rec["gate2_passed"])
                    usable = bool(rec["usable_tool"])
                    scope_note = (
                        "Empty 0-byte `<think>` truncation"
                        if nbytes == 0
                        else "Outputs raw `nodes.csv` + `edges.csv` + `turn_restrictions.csv`/`restrictions.csv` (no pre-expanded `turn_graph.csv`)"
                    )
                else:
                    rec = v11_tools_by_key[("tool_SelfCompile", prof, fam, slot)]
                    sha = str(rec["artifact_sha256"])
                    nbytes = int(rec["byte_size"])
                    gate2 = bool(rec["gate2_import_probe_ok"])
                    usable = bool(rec["usable_tool"])
                    if nbytes == 0:
                        scope_note = "Empty 0-byte `<think>` truncation"
                    elif fam == "R":
                        scope_note = "Radiometric SR calibration + optional QA/SCL mask GeoTIFFs (qwen4 art_1/art_2 PEP 563 dataclass Gate-2 FN; gemma4 art_0 emits 0 files)"
                    else:
                        scope_note = "GTFS UTC departures CSV expansion (varying D-1 / DST / frequency fidelity)"
                sc_rows.append(
                    {
                        "family": fam,
                        "arm": "tool_SelfCompile",
                        "profile": prof,
                        "artifact_slot": slot,
                        "sha256": sha,
                        "bytes": nbytes,
                        "gate2_passed": gate2,
                        "usable_tool": usable,
                        "output_scope_summary": scope_note,
                    }
                )

    return {
        "abstraction_scope_finding": (
            "Across the 3 P3 families, the sign of `tool_F - a7_H` tracks tool abstraction/encapsulation "
            "scope rather than author identity alone: on `R` (+11.25 pp), all 3 Frontier tools encapsulate "
            "clear-masking and dedup/alignment beyond `radiometry.py`; on `S` (-2.50 pp), both output "
            "matched UTC departure CSVs; on `N-v2` (-26.25 pp), reference `osm_graph.py` pre-expands "
            "illegal-turn-pruned `turn_graph.csv` (enabling plain Dijkstra -> 47/48 `N-h2`), whereas "
            "all 3 Frontier `N-v2` tools stop at raw `nodes.csv` + `edges.csv` + `turn_restrictions.csv` / "
            "`restrictions.csv`, leaving edge-state turn-restricted Dijkstra to the 30B agent "
            "(29/48 `N-h2`; `qwen4` 10/24 vs 23/24)."
        ),
        "reference_a7_H_3_tools": ref_rows,
        "frontier_tool_F_9_tools": frontier_rows,
        "self_compile_18_tools": sc_rows,
    }


def build_section_3_issue4(
    repo_root: Path,
    *,
    comp_rep: dict[str, Any],
    nv2_standalone: dict[str, Any],
    p3_pub_man: dict[str, Any],
    nv2_pub_man: dict[str, Any],
    p3_mat: dict[str, Any],
    nv2_mat: dict[str, Any],
) -> dict[str, Any]:
    c_comp = comp_rep["strict_itt_in_budget"]["contrasts_two_level"]["tool_F_minus_a7_H"]
    c_comp_arch = comp_rep["archived_answer_only"]["contrasts_two_level"]["tool_F_minus_a7_H"]
    c_nv2 = nv2_standalone["strict_itt_in_budget"]["contrasts_two_level"]["tool_F_minus_a7_H"]
    c_nv2_arch = nv2_standalone["archived_answer_only"]["contrasts_two_level"]["tool_F_minus_a7_H"]

    return {
        "tool_F_minus_a7_H_summary": {
            "strict_itt_in_budget": {
                "composite_120_pp": round(100.0 * float(c_comp["theta"]), 2),
                "composite_120_ci95_satt_pp": [round(100.0 * x, 2) for x in c_comp["ci95_satterthwaite_t"]],
                "per_family_composite_cluster_t_df2_pp": {
                    f: {
                        "theta_pp": round(100.0 * float(c_comp["per_family"][f]["theta"]), 2),
                        "ci95_cluster_t_df2_pp": [
                            round(100.0 * x, 2) for x in c_comp["per_family"][f]["primary_ci95"]
                        ],
                    }
                    for f in FAMILIES
                },
                "n_v2_standalone_satterthwaite_pp": {
                    "theta_pp": round(100.0 * float(c_nv2["theta"]), 2),
                    "ci95_satterthwaite_t_pp": [round(100.0 * x, 2) for x in c_nv2["ci95_satterthwaite_t"]],
                },
            },
            "archived_answer_only": {
                "composite_120_pp": round(100.0 * float(c_comp_arch["theta"]), 2),
                "composite_120_ci95_satt_pp": [round(100.0 * x, 2) for x in c_comp_arch["ci95_satterthwaite_t"]],
                "n_v2_standalone_satterthwaite_pp": {
                    "theta_pp": round(100.0 * float(c_nv2_arch["theta"]), 2),
                    "ci95_satterthwaite_t_pp": [round(100.0 * x, 2) for x in c_nv2_arch["ci95_satterthwaite_t"]],
                },
            },
        },
        "n_v2_h1_vs_h2_a7_H_vs_tool_F": {
            "a7_H": nv2_standalone["n_h1_vs_n_h2_breakdown"]["a7_H"],
            "tool_F": nv2_standalone["n_h1_vs_n_h2_breakdown"]["tool_F"],
        },
        "tool_abstraction_output_scope_matrix": build_tool_output_scope_matrix(
            repo_root,
            p3_pub_man=p3_pub_man,
            nv2_pub_man=nv2_pub_man,
            p3_mat=p3_mat,
            nv2_mat=nv2_mat,
        ),
    }


def _load_tracked_inputs(repo_root: Path) -> dict[str, Any]:
    paths = {
        "p3_rec": repo_root / "results/rq2_p3/p3_public_records.json",
        "nv2_rec": repo_root / "results/rq2_p3_n_v2/p3_n_v2_public_records.json",
        "p3_pub_man": repo_root / "results/rq2_p3/p3_public_manifest.json",
        "nv2_pub_man": repo_root / "results/rq2_p3_n_v2/p3_n_v2_public_manifest.json",
        "p3_mat": repo_root / "results/rq2_p3/p3_self_authoring_matrix_final.json",
        "nv2_mat": repo_root / "results/rq2_p3_n_v2/p3_n_v2_authoring_matrix.json",
        "nv2_standalone": repo_root / "results/rq2_p3_n_v2/p3_n_v2_standalone_report.json",
        "comp_rep": repo_root / "results/rq2_p3_n_v2/p3_v1_2_composite_report.json",
        "review1_rep": repo_root / "results/review_remediation_report.json",
        "f_rescore_rep": repo_root / "results/rq2_p2b_confirmatory/p2b_f_boundary_rescore_report.json",
    }
    loaded: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for k, p in paths.items():
        if not p.is_file():
            raise FileNotFoundError(f"Missing required tracked file: {p}")
        hashes[p.relative_to(repo_root).as_posix()] = _sha256_file(p)
        loaded[k] = json.loads(p.read_text(encoding="utf-8"))
    for rel in ("tools_rq2/radiometry.py", "tools_rq2/osm_graph.py", "tools_rq2/gtfs_service.py"):
        fp = repo_root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required reference tool: {fp}")
        hashes[rel] = _sha256_file(fp)
    loaded["_hashes"] = hashes
    return loaded


def _compute_all_sections(repo_root: Path, inputs: dict[str, Any]) -> dict[str, Any]:
    # Verify all 9 Frontier generation_order entries directly from tracked p3_mat & nv2_mat
    pair_orders = dict(FRONTIER_PAIR_ORDERS)
    for s in inputs["p3_mat"]["tool_artifacts_5signal_matrix"]:
        if s.get("arm") == "tool_F" and s["family"] in ("R", "S"):
            g_ord = str(s.get("generation_order") or "")
            if g_ord != pair_orders[(s["family"], s["artifact_id"])]:
                raise AssertionError(f"v1.1 generation_order mismatch for {s['family']}/{s['artifact_id']}: {g_ord!r}")
    for s in inputs["nv2_mat"]["sessions"]:
        if s.get("arm") == "frontier_paired":
            aid = str(s["artifact_id"])
            g_ord = str(s.get("generation_order") or "")
            if g_ord != pair_orders[("N", aid)]:
                raise AssertionError(f"N-v2 generation_order mismatch for {aid}: {g_ord!r}")

    comp_rec = {
        "R": inputs["p3_rec"]["R"],
        "N": inputs["nv2_rec"]["N"],
        "S": inputs["p3_rec"]["S"],
    }
    s1 = build_section_1_issue2(
        review1_rep=inputs["review1_rep"],
        nv2_standalone=inputs["nv2_standalone"],
        comp_rep=inputs["comp_rep"],
    )
    s2 = build_section_2_issue3(
        comp_rec=comp_rec,
        p3_mat=inputs["p3_mat"],
        nv2_mat=inputs["nv2_mat"],
        comp_rep=inputs["comp_rep"],
        pair_orders=pair_orders,
    )
    s3 = build_section_3_issue4(
        repo_root,
        comp_rep=inputs["comp_rep"],
        nv2_standalone=inputs["nv2_standalone"],
        p3_pub_man=inputs["p3_pub_man"],
        nv2_pub_man=inputs["nv2_pub_man"],
        p3_mat=inputs["p3_mat"],
        nv2_mat=inputs["nv2_mat"],
    )

    f_rep = inputs["f_rescore_rep"]
    f_conf_itt = f_rep["confirmatory_family_f_rescore"]["strict_itt_in_budget"]
    f_re_itt = f_rep["six_family_random_effects_comparison"]["strict_itt_in_budget"]
    s4 = {
        "report_path": "results/rq2_p2b_confirmatory/p2b_f_boundary_rescore_report.json",
        "report_sha256": f_rep["report_sha256"],
        "summary_strict_itt": {
            rule: {
                "F_a5_passed": f_conf_itt[rule]["arm_counts"]["a5_passive_ksys"]["passed"],
                "F_a7_passed": f_conf_itt[rule]["arm_counts"]["a7_active"]["passed"],
                "F_a7_placebo_passed": f_conf_itt[rule]["arm_counts"]["a7_placebo"]["passed"],
                "F_a7_tf_passed": f_conf_itt[rule]["arm_counts"]["a7_tf"]["passed"],
                "F_a7_minus_a5_pp": f_conf_itt[rule]["F_a7_minus_a5"]["theta_pp"],
                "F_a7_minus_a5_ci95_pp": f_conf_itt[rule]["F_a7_minus_a5"]["ci95_pp"],
                "H7_pp": f_conf_itt[rule]["H7_a7_tf_minus_a7"]["theta_pp"],
                "H7_ci95_pp": f_conf_itt[rule]["H7_a7_tf_minus_a7"]["ci95_pp"],
                "H7_p_onesided": f_conf_itt[rule]["H7_a7_tf_minus_a7"]["p_onesided"],
                "six_family_mean_pp": f_re_itt[rule]["random_effects"]["unweighted_t5"]["mean_pp"],
                "six_family_t5_ci95_pp": f_re_itt[rule]["random_effects"]["unweighted_t5"]["ci95_pp"],
                "six_family_pi95_pp": f_re_itt[rule]["random_effects"]["unweighted_t5"]["prediction_interval_95_pp"],
            }
            for rule in ("orig_frozen", "global_3way", "disjoint_5way", "inclusive_8way")
        },
    }

    return {
        "section_1_issue2_self_compile_descriptive_split": s1,
        "section_2_issue3_per_model_breakeven_and_order": s2,
        "section_3_issue4_tool_F_vs_a7_H_and_output_scope": s3,
        "section_4_issue1_p2b_f_boundary_crosslink": s4,
    }


def build_report(repo_root: Path, out_path: Path) -> dict[str, Any]:
    inputs = _load_tracked_inputs(repo_root)
    sections = _compute_all_sections(repo_root, inputs)
    body = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_artifacts_sha256": inputs["_hashes"],
        **sections,
    }
    report = finalize_report(body)
    errs = check_sanitized(report)
    if errs:
        raise ValueError(f"Sanitization check failed ({len(errs)}): {errs[:5]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def verify_existing(repo_root: Path, report_path: Path) -> dict[str, Any]:
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing report: {report_path}")
    existing = json.loads(report_path.read_text(encoding="utf-8"))
    if existing.get("schema_version") != SCHEMA_VERSION:
        raise AssertionError(f"Schema mismatch: {existing.get('schema_version')!r}")
    if not verify_report_sha256(existing):
        raise AssertionError("report_sha256 verification FAILED")
    errs = check_sanitized(existing)
    if errs:
        raise AssertionError(f"Sanitization check FAILED: {errs[:5]}")

    inputs = _load_tracked_inputs(repo_root)
    if existing.get("source_artifacts_sha256") != inputs["_hashes"]:
        raise AssertionError("source_artifacts_sha256 mismatch")

    recomputed = _compute_all_sections(repo_root, inputs)
    for key, val in recomputed.items():
        if existing.get(key) != val:
            raise AssertionError(f"Recomputation mismatch in section {key!r}")
    return existing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build or clean-checkout verify second-review remediation report (`results/review2_remediation_report.json`)."
    )
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root directory.")
    ap.add_argument("--out", default=str(DEFAULT_OUT_REL), help="Output JSON path.")
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify committed report strictly from tracked results/ + tools_rq2/ (zero runs/ access).",
    )
    args = ap.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = repo_root / out_p

    if args.verify_only:
        rep = verify_existing(repo_root, out_p)
        s2 = rep["section_2_issue3_per_model_breakeven_and_order"]["per_model_breakeven"]["strict_itt_in_budget"]
        print(
            f"VERIFY OK: {out_p.relative_to(repo_root)} | sha={rep['report_sha256'][:12]} | "
            f"qwen4={s2['qwen4']['two_level_contrast_tool_F_minus_text_F']['theta_pp']:+.2f}pp ({s2['qwen4']['breakeven_reuse_k']['parity_status']}) | "
            f"gemma4={s2['gemma4']['two_level_contrast_tool_F_minus_text_F']['theta_pp']:+.2f}pp (k={s2['gemma4']['breakeven_reuse_k']['cost_only_k_tokens']})"
        )
        return 0

    rep = build_report(repo_root, out_p)
    print(f"WROTE {out_p} | report_sha256={rep['report_sha256']}")
    s1 = rep["section_1_issue2_self_compile_descriptive_split"]["invoked_ok_consumed_by_family"]
    s2 = rep["section_2_issue3_per_model_breakeven_and_order"]
    s3 = rep["section_3_issue4_tool_F_vs_a7_H_and_output_scope"]["tool_F_minus_a7_H_summary"]["strict_itt_in_budget"]
    print(
        f"  Issue2 consumed: pooled={s1['pooled_R_Nv2_S']['strict_itt']['delta_pp']:+.2f}pp | "
        f"N-v2={s1['N_v2']['strict_itt']['delta_pp']:+.2f}pp | R+S={s1['R_plus_S']['strict_itt']['delta_pp']:+.2f}pp"
    )
    pm = s2["per_model_breakeven"]["strict_itt_in_budget"]
    print(
        f"  Issue3 qwen4={pm['qwen4']['two_level_contrast_tool_F_minus_text_F']['theta_pp']:+.2f} "
        f"{pm['qwen4']['two_level_contrast_tool_F_minus_text_F']['ci95_satterthwaite_t_pp']} "
        f"({pm['qwen4']['breakeven_reuse_k']['parity_status']}, cost-only k={pm['qwen4']['breakeven_reuse_k']['cost_only_k_tokens']}) | "
        f"gemma4={pm['gemma4']['two_level_contrast_tool_F_minus_text_F']['theta_pp']:+.2f} "
        f"{pm['gemma4']['two_level_contrast_tool_F_minus_text_F']['ci95_satterthwaite_t_pp']} "
        f"(k={pm['gemma4']['breakeven_reuse_k']['cost_only_k_tokens']} {pm['gemma4']['breakeven_reuse_k']['cost_only_k_tokens_ci95']})"
    )
    ord_itt = s2["frontier_session_order_9_pairs"]["strict_itt_in_budget"]
    print(
        f"  Issue3 order: raw={ord_itt['raw_diff_tool_first_minus_text_first_pp']:+.2f}pp | "
        f"fam-centered={ord_itt['family_centered_diff_pp']:+.2f}pp | "
        f"mean-within-fam={ord_itt['mean_within_family_diff_pp']:+.2f}pp ({ord_itt['within_family_diffs_pp']})"
    )
    print(
        f"  Issue4 tool_F-a7_H: comp={s3['composite_120_pp']:+.2f} {s3['composite_120_ci95_satt_pp']} | "
        f"N-v2={s3['n_v2_standalone_satterthwaite_pp']['theta_pp']:+.2f} {s3['n_v2_standalone_satterthwaite_pp']['ci95_satterthwaite_t_pp']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Scorer for P2a R Blinded 40-Caller Telemetry Audit (A4 / M4 provenance cleanup).

Joins:
  1. Blinded LLM-agent ratings (`.work/p2a_manual_audit_40_ratings.json`),
  2. Sealed sampler keyfile (`.work/p2a_manual_audit_40_key.json`), and
  3. Isolated OCI Q2-1 perturbation replay results
     (`results/rq2_p2a/p2a_q2_1_perturbation_replay.json`),
to produce `results/rq2_p2a/p2a_manual_telemetry_audit_40.json` with:
  - Explicit top-level `rater_provenance` declaring blinded LLM-agent rater metadata
    (`is_human_annotation: false`, primary ground truth = deterministic OCI perturbation replay);
  - Per-flag (`used_tool_output`, `read_raw_after_tool`, `used_tool_output_strict`)
    confusion matrix (`TP, FP, TN, FN`), precision, recall, F1, exact agreement,
    and Cohen's kappa against BOTH frozen `v1` telemetry (`v1_vs_blinded_llm_rater`) and
    `A2` `v2` telemetry (`v2_vs_blinded_llm_rater`), overall (`N=40`), by model (`20/20`),
    and by arm (`20/20`);
  - Complete discrepancy ledger (`FP` / `FN` cases with blinded LLM rater rationale vs heuristic);
  - Blinded self-report x perturbation functional dependency cross-tabulation;
  - Full 40-item de-blinded audit ledger;
  - Pure-stdlib `--verify-existing` clean-checkout validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_invocation_v2 import (
    check_sanitized,
    finalize_report,
    verify_report,
)
from scripts.sample_p2a_manual_audit import (
    ARMS,
    MODELS,
    SELF_REPORT_CLAIMS,
)

SCHEMA_VERSION = "p2a-blinded-llm-telemetry-audit-40-v2"
DEFAULT_OUT = REPO_ROOT / "results" / "rq2_p2a" / "p2a_manual_telemetry_audit_40.json"
DEFAULT_REPLAY = REPO_ROOT / "results" / "rq2_p2a" / "p2a_q2_1_perturbation_replay.json"

DEFAULT_RATER_PROVENANCE: dict[str, Any] = {
    "rater_type": "llm_agent",
    "rater_model": "gemini-4-carbon-high",
    "rater_role": "blinded_planner_agent",
    "is_human_annotation": False,
    "primary_ground_truth_method": "deterministic_offline_oci_bidirectional_perturbation_replay",
}

FLAGS: tuple[str, ...] = (
    "used_tool_output",
    "read_raw_after_tool",
    "used_tool_output_strict",
)

METRIC_KEY_BY_VER: dict[str, str] = {
    "v1": "v1_vs_blinded_llm_rater",
    "v2": "v2_vs_blinded_llm_rater",
}


def compute_binary_agreement_metrics(
    rater_labels: list[bool],
    pred_labels: list[bool],
) -> dict[str, Any]:
    """Compute confusion matrix, precision, recall, F1, exact agreement, and Cohen's kappa.

    `rater_labels` is the blinded LLM rater label; `pred_labels` is the automated heuristic prediction.
    """
    if len(rater_labels) != len(pred_labels):
        raise ValueError(
            f"Length mismatch: {len(rater_labels)} vs {len(pred_labels)}"
        )
    n = len(rater_labels)
    if n == 0:
        raise ValueError("Cannot compute agreement metrics on empty list")

    tp = sum(1 for h, p in zip(rater_labels, pred_labels) if h and p)
    fp = sum(1 for h, p in zip(rater_labels, pred_labels) if (not h) and p)
    tn = sum(1 for h, p in zip(rater_labels, pred_labels) if (not h) and (not p))
    fn = sum(1 for h, p in zip(rater_labels, pred_labels) if h and (not p))

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    elif (tp + fp) == 0 and (tp + fn) == 0:
        f1 = None
    else:
        f1 = 0.0

    p_o = (tp + tn) / n
    p_e = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / (n * n)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
        kappa_degenerate = True
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
        kappa_degenerate = False

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "blinded_llm_rater_positives": tp + fn,
        "pred_positives": tp + fp,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "exact_agreement": round(p_o, 4),
        "exact_agreement_pct": round(100.0 * p_o, 2),
        "expected_agreement_chance": round(p_e, 4),
        "cohen_kappa": round(kappa, 4),
        "kappa_degenerate_marginal": kappa_degenerate,
    }


def _extract_ratings_list(raw: Any) -> list[dict[str, Any]]:
    """Accept top-level list, `{'items': [...]}`, `{'ratings': [...]}`, or `{'items': {bid: ...}}`."""
    if isinstance(raw, list):
        return list(raw)
    if isinstance(raw, dict):
        for k in ("items", "ratings"):
            val = raw.get(k)
            if isinstance(val, list):
                return list(val)
            if isinstance(val, dict):
                out = []
                for bid, entry in sorted(val.items()):
                    item = dict(entry)
                    item.setdefault("blind_id", bid)
                    out.append(item)
                return out
    raise ValueError("Unrecognized ratings JSON format; expected list or dict with 'items'/'ratings'.")


def _extract_v1_flags(v1: dict[str, Any]) -> dict[str, bool]:
    return {
        "used_tool_output": bool(v1.get("used_tool_output", False)),
        "read_raw_after_tool": bool(v1.get("read_raw_after_tool", False)),
        "used_tool_output_strict": bool(v1.get("used_tool_output_strict", False)),
    }


def _extract_v2_flags(v2: dict[str, Any]) -> dict[str, bool]:
    return {
        "used_tool_output": bool(v2.get("downstream_consumed", False)),
        "read_raw_after_tool": bool(v2.get("read_raw_after_tool_v2", False)),
        "used_tool_output_strict": bool(v2.get("used_tool_output_strict_v2", False)),
    }


def _get_rating_field(entry: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in entry:
            return entry[key]
    return default


def _find_misleading_human_keys(obj: Any, path: str = "") -> list[str]:
    """Return any JSON object key containing 'human' other than 'is_human_annotation'."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            cur = f"{path}.{k_str}" if path else k_str
            if "human" in k_str.lower() and k_str != "is_human_annotation":
                bad.append(cur)
            bad.extend(_find_misleading_human_keys(v, cur))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            bad.extend(_find_misleading_human_keys(v, f"{path}[{idx}]"))
    return bad


def score_manual_audit(
    ratings_raw: Any,
    keyfile: dict[str, Any],
    replay_report: dict[str, Any] | None = None,
    *,
    rater_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Join blinded ratings, sealed keyfile, and perturbation replay into final audit report."""
    ratings_list = _extract_ratings_list(ratings_raw)
    key_items: dict[str, dict[str, Any]] = keyfile["items"]

    ratings_by_id: dict[str, dict[str, Any]] = {}
    for entry in ratings_list:
        bid = str(entry.get("blind_id", ""))
        if not bid:
            raise ValueError("Rating entry missing blind_id")
        if bid in ratings_by_id:
            raise ValueError(f"Duplicate blind_id in ratings: {bid}")
        ratings_by_id[bid] = entry

    expected_ids = set(key_items.keys())
    got_ids = set(ratings_by_id.keys())
    if expected_ids != got_ids:
        raise ValueError(
            f"Ratings blind_id set mismatch: missing={sorted(expected_ids - got_ids)[:5]}, "
            f"extra={sorted(got_ids - expected_ids)[:5]}"
        )

    replay_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if replay_report is not None:
        for row in replay_report.get("trajectories", []):
            replay_by_key[(row["model"], row["arm"], row["case"])] = row

    ledger: list[dict[str, Any]] = []
    discrepancies: dict[str, list[dict[str, Any]]] = {
        "v1_vs_blinded_llm_rater": [],
        "v2_vs_blinded_llm_rater": [],
    }

    for bid in sorted(key_items.keys()):
        k = key_items[bid]
        r = ratings_by_id[bid]

        used_raw = _get_rating_field(
            r, "used_tool_output_blinded_llm", "used_tool_output_human"
        )
        raw_raw = _get_rating_field(
            r, "read_raw_after_tool_blinded_llm", "read_raw_after_tool_human"
        )
        if used_raw is None or raw_raw is None:
            raise ValueError(f"{bid}: missing used_tool_output or read_raw_after_tool rating")
        used_r = bool(used_raw)
        raw_r = bool(raw_raw)
        strict_expected = used_r and (not raw_r)
        strict_raw = _get_rating_field(
            r,
            "used_tool_output_strict_blinded_llm",
            "used_tool_output_strict_human",
            default=strict_expected,
        )
        strict_r = bool(strict_raw)
        if strict_r != strict_expected:
            raise ValueError(
                f"{bid}: used_tool_output_strict ({strict_r}) != "
                f"used_tool_output ({used_r}) and not read_raw_after_tool ({raw_r})"
            )
        claim = str(r.get("self_report_claim", ""))
        if claim not in SELF_REPORT_CLAIMS:
            raise ValueError(f"{bid}: invalid self_report_claim {claim!r}")
        raw_subtype = str(
            _get_rating_field(
                r,
                "raw_read_subtype_blinded_llm",
                "raw_read_subtype_human",
                default="none",
            )
        )
        rationale = str(r.get("rationale", "")).strip()

        rater_flags = {
            "used_tool_output": used_r,
            "read_raw_after_tool": raw_r,
            "used_tool_output_strict": strict_r,
        }
        v1_flags = _extract_v1_flags(k["v1_telemetry"])
        v2_flags = _extract_v2_flags(k["v2_telemetry"])

        rep_row = replay_by_key.get((k["model"], k["arm"], k["case"]))
        pert_cls = rep_row["classification"] if rep_row is not None else None
        pert_both_sub = rep_row.get("both_subtype") if rep_row is not None else None

        ledger.append(
            {
                "blind_id": bid,
                "model": k["model"],
                "arm": k["arm"],
                "case": k["case"],
                "stratum": k["stratum"],
                "termination": k.get("termination"),
                "pass_archived": bool(k["pass_archived"]),
                "pass_strict_itt": bool(k["pass_strict_itt"]),
                "blinded_llm_rater_labels": {
                    **rater_flags,
                    "raw_read_subtype_blinded_llm": raw_subtype,
                },
                "v1_labels": v1_flags,
                "v2_labels": v2_flags,
                "self_report_claim": claim,
                "perturbation_classification": pert_cls,
                "perturbation_both_subtype": pert_both_sub,
                "rationale": rationale,
            }
        )

        for ver, pred_flags in (("v1", v1_flags), ("v2", v2_flags)):
            mkey = METRIC_KEY_BY_VER[ver]
            for flag in FLAGS:
                rv = rater_flags[flag]
                pv = pred_flags[flag]
                if rv != pv:
                    discrepancies[mkey].append(
                        {
                            "blind_id": bid,
                            "model": k["model"],
                            "arm": k["arm"],
                            "case": k["case"],
                            "stratum": k["stratum"],
                            "flag": flag,
                            "version": ver,
                            "error_type": "FP" if (pv and not rv) else "FN",
                            "blinded_llm_rater_value": rv,
                            "heuristic_value": pv,
                            "raw_read_subtype_blinded_llm": raw_subtype,
                            "perturbation_classification": pert_cls,
                            "pass_archived": bool(k["pass_archived"]),
                            "rationale": rationale,
                        }
                    )

    def _eval_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out_ver: dict[str, Any] = {}
        for ver in ("v1", "v2"):
            mkey = METRIC_KEY_BY_VER[ver]
            key_lbl = f"{ver}_labels"
            out_ver[mkey] = {
                flag: compute_binary_agreement_metrics(
                    [row["blinded_llm_rater_labels"][flag] for row in rows],
                    [row[key_lbl][flag] for row in rows],
                )
                for flag in FLAGS
            }
        return {"n": len(rows), "metrics": out_ver}

    metrics_overall = _eval_slice(ledger)
    metrics_by_model = {
        m: _eval_slice([row for row in ledger if row["model"] == m]) for m in MODELS
    }
    metrics_by_arm = {
        a: _eval_slice([row for row in ledger if row["arm"] == a]) for a in ARMS
    }

    # Blinded self-report x perturbation functional dependency cross-tabulation
    dep_cols = sorted(
        {
            str(row["perturbation_classification"])
            for row in ledger
            if row["perturbation_classification"] is not None
        }
    )
    sr_x_dep: dict[str, dict[str, int]] = {
        claim: {col: 0 for col in dep_cols} for claim in SELF_REPORT_CLAIMS
    }
    for row in ledger:
        col = row["perturbation_classification"]
        if col is not None:
            sr_x_dep[row["self_report_claim"]][str(col)] += 1

    # Also cross-tabulate blinded LLM rater labels x perturbation classification
    rater_vs_pert: dict[str, dict[str, int]] = {}
    for row in ledger:
        col = str(row["perturbation_classification"] or "not_joined")
        rkey = (
            f"used={int(row['blinded_llm_rater_labels']['used_tool_output'])}"
            f"_raw={int(row['blinded_llm_rater_labels']['read_raw_after_tool'])}"
        )
        rater_vs_pert.setdefault(rkey, Counter())
        rater_vs_pert[rkey][col] += 1
    rater_vs_pert_clean = {k: dict(sorted(v.items())) for k, v in sorted(rater_vs_pert.items())}

    prov = dict(DEFAULT_RATER_PROVENANCE if rater_provenance is None else rater_provenance)

    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rater_provenance": prov,
        "audit_seed": keyfile["audit_seed"],
        "n_eligible_pool": keyfile["n_eligible_pool"],
        "n_audited": len(ledger),
        "blinded_packet_sha256": keyfile.get("blinded_packet_sha256"),
        "perturbation_replay_report_sha256": (
            replay_report.get("report_sha256") if replay_report is not None else None
        ),
        "sampling_design": {
            "eligible_pool_counts": keyfile["eligible_pool_counts"],
            "sampled_counts": keyfile["sampled_counts"],
            "sampled_model_counts": keyfile["sampled_model_counts"],
            "sampled_arm_counts": keyfile["sampled_arm_counts"],
            "sampled_stratum_counts": keyfile["sampled_stratum_counts"],
        },
        "agreement_overall": metrics_overall,
        "agreement_by_model": metrics_by_model,
        "agreement_by_arm": metrics_by_arm,
        "discrepancies": {
            "v1_vs_blinded_llm_rater_total": len(discrepancies["v1_vs_blinded_llm_rater"]),
            "v2_vs_blinded_llm_rater_total": len(discrepancies["v2_vs_blinded_llm_rater"]),
            "v1_vs_blinded_llm_rater": discrepancies["v1_vs_blinded_llm_rater"],
            "v2_vs_blinded_llm_rater": discrepancies["v2_vs_blinded_llm_rater"],
        },
        "blinded_self_report_summary": {
            "counts": {
                c: sum(1 for row in ledger if row["self_report_claim"] == c)
                for c in SELF_REPORT_CLAIMS
            },
            "crosstab_with_perturbation_dependency": sr_x_dep,
            "blinded_llm_rater_labels_vs_perturbation_dependency": rater_vs_pert_clean,
        },
        "raw_read_subtype_blinded_llm_counts": dict(
            sorted(
                Counter(
                    row["blinded_llm_rater_labels"]["raw_read_subtype_blinded_llm"]
                    for row in ledger
                ).items()
            )
        ),
        "ledger": ledger,
    }
    return finalize_report(body)


def verify_existing_report(report_path: Path) -> list[str]:
    """Pure-stdlib validation of committed `p2a_manual_telemetry_audit_40.json`."""
    errs: list[str] = []
    if not report_path.exists():
        return [f"Report not found: {report_path}"]
    try:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"Invalid JSON: {exc}"]

    if rep.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"Unexpected schema_version: {rep.get('schema_version')!r}")
    if not verify_report(rep):
        errs.append("report_sha256 mismatch")
    errs.extend(check_sanitized(rep))

    prov = rep.get("rater_provenance")
    if not isinstance(prov, dict):
        errs.append("Missing rater_provenance block")
    else:
        for k, expected in DEFAULT_RATER_PROVENANCE.items():
            if prov.get(k) != expected:
                errs.append(f"rater_provenance.{k} mismatch: got {prov.get(k)!r}, expected {expected!r}")

    bad_human_keys = _find_misleading_human_keys(rep)
    if bad_human_keys:
        errs.append(f"Misleading human key(s) still present: {bad_human_keys[:10]}")

    if rep.get("audit_seed") != 20261222:
        errs.append(f"Unexpected audit_seed: {rep.get('audit_seed')!r}")
    if rep.get("n_eligible_pool") != 223:
        errs.append(f"Expected n_eligible_pool=223, got {rep.get('n_eligible_pool')}")
    ledger = rep.get("ledger")
    if not isinstance(ledger, list) or len(ledger) != 40:
        errs.append(f"Expected 40 ledger items, got {len(ledger) if isinstance(ledger, list) else type(ledger)}")
        return errs

    model_counts = Counter(row.get("model") for row in ledger)
    arm_counts = Counter(row.get("arm") for row in ledger)
    cell_counts = Counter((row.get("model"), row.get("arm")) for row in ledger)
    if dict(model_counts) != {"qwen4": 20, "gemma4": 20}:
        errs.append(f"Model balance mismatch: {dict(model_counts)}")
    if dict(arm_counts) != {"a7_active": 20, "a7_tf": 20}:
        errs.append(f"Arm balance mismatch: {dict(arm_counts)}")
    if any(v != 10 for v in cell_counts.values()) or len(cell_counts) != 4:
        errs.append(f"Cell balance mismatch: {dict(cell_counts)}")

    # Recompute overall v1/v2 metrics from ledger and verify exact match
    overall = (rep.get("agreement_overall") or {}).get("metrics") or {}
    for ver in ("v1", "v2"):
        mkey = METRIC_KEY_BY_VER[ver]
        for flag in FLAGS:
            recomp = compute_binary_agreement_metrics(
                [bool(row["blinded_llm_rater_labels"][flag]) for row in ledger],
                [bool(row[f"{ver}_labels"][flag]) for row in ledger],
            )
            stored = (overall.get(mkey) or {}).get(flag)
            if stored != recomp:
                errs.append(f"Stored overall {mkey}.{flag} metrics do not match ledger recomputation")

    expected_subtypes = dict(
        sorted(
            Counter(
                row["blinded_llm_rater_labels"]["raw_read_subtype_blinded_llm"]
                for row in ledger
            ).items()
        )
    )
    if rep.get("raw_read_subtype_blinded_llm_counts") != expected_subtypes:
        errs.append("Stored raw_read_subtype_blinded_llm_counts does not match ledger")

    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score blinded 40-caller P2a R LLM-rater telemetry audit ratings."
    )
    parser.add_argument(
        "--ratings",
        type=Path,
        default=REPO_ROOT / ".work" / "p2a_manual_audit_40_ratings.json",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=REPO_ROOT / ".work" / "p2a_manual_audit_40_key.json",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=DEFAULT_REPLAY,
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify committed audit JSON in pure stdlib without .work/ or runs/.",
    )
    args = parser.parse_args(argv)

    if args.verify_existing:
        errs = verify_existing_report(args.out)
        if errs:
            print("FAIL:", "\n".join(errs), file=sys.stderr)
            return 1
        print(f"PASS: verified {args.out}")
        return 0

    ratings_raw = json.loads(args.ratings.read_text(encoding="utf-8"))
    keyfile = json.loads(args.key.read_text(encoding="utf-8"))
    replay_report = (
        json.loads(args.replay.read_text(encoding="utf-8"))
        if args.replay is not None and args.replay.exists()
        else None
    )

    report = score_manual_audit(ratings_raw, keyfile, replay_report)
    hygiene_errs = check_sanitized(report)
    if hygiene_errs:
        raise RuntimeError(
            "Hygiene violation in telemetry audit report:\n  "
            + "\n  ".join(hygiene_errs[:20])
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "schema_version": report["schema_version"],
                "out": str(args.out),
                "report_sha256": report["report_sha256"],
                "n_audited": report["n_audited"],
                "rater_provenance": report["rater_provenance"],
                "v1_discrepancies": report["discrepancies"]["v1_vs_blinded_llm_rater_total"],
                "v2_discrepancies": report["discrepancies"]["v2_vs_blinded_llm_rater_total"],
                "overall_v1": report["agreement_overall"]["metrics"]["v1_vs_blinded_llm_rater"],
                "overall_v2": report["agreement_overall"]["metrics"]["v2_vs_blinded_llm_rater"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

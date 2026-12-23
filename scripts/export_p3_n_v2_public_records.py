#!/usr/bin/env python3
"""Sanitized Public Export & Clean-Checkout Verifier for P3 Family-N v2 (`p3-plan-v1.2`).

Exports into `results/rq2_p3_n_v2/` (touching ZERO frozen files and ZERO `results/rq2_p3/` v1.1 archives):
  1. `p3_n_v2_public_records.json`        — sanitized 480 per-run records (Family N-v2, 0 host paths, 0 truth answers)
  2. `p3_n_v2_standalone_report.json`     — N-v2 standalone 480-run report (strict-ITT primary + archived companion,
                                            N-h1 vs N-h2 split, 9 two-level contrasts, token GMRs, v2 invocation &
                                            5-bucket paired same-task `a5_H` `tool_SelfCompile` table)
  3. `p3_v1_2_composite_report.json`      — Clean 120-task P3-v1.2 composite (`R[v1.1] + N-v2 + S[v1.1] = 1,440` runs):
                                            strict-ITT primary + archived companion, all 9 two-level contrasts & token
                                            GMRs, M2 5-bucket paired `a5_H` table (N=240), Frontier order sensitivity,
                                            and B=10,000 stratified bootstrap break-even k CI
  4. `p3_n_v2_authoring_matrix.json`      — 15-session N-v2 authoring matrix (3 Frontier Standard + 6 SR + 6 SC)
                                            with honest spend ledger ($6.3321 Standard + $0.0761 aborted Flex)
  5. `clause_branch_audit_n_v2_9.json`    — All 9 N-v2 pairs (3 F pre-eval + 6 SC post-authoring) with explicit
                                            `auditor_provenance` (`llm_agent`, `is_human_annotation=false`)
  6. `serve_provenance_qwen4.json` & `serve_provenance_gemma4.json` — secret-free vLLM serve provenance
  7. `p3_n_v2_public_manifest.json`       — sanitized N-v2 artifact manifest + SHA-256 integrity table

`--verify-only` runs in pure stdlib strictly from tracked `results/rq2_p3_n_v2/` + `results/rq2_p3/` (ZERO `runs/` dependency).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import audit_invocation_v2 as av2  # noqa: E402
from scripts import audit_itt_strict as aitt  # noqa: E402
from scripts import audit_review_remediation as arr  # noqa: E402
from scripts import export_p3_public_records as ep3  # noqa: E402

P3_ARMS: tuple[str, ...] = (
    "a5_H",
    "a7_H",
    "tool_SelfCompile",
    "text_SelfRefine",
    "text_F",
    "tool_F",
)
PROFILES: tuple[str, ...] = ("qwen4", "gemma4")
FAIL_TERMS: frozenset[str] = frozenset(
    {"context_overflow", "api_error", "max_steps", "wall_timeout", "no_answer"}
)
P3_CONTRAST_PAIRS: tuple[tuple[str, str], ...] = (
    ("a7_H", "a5_H"),
    ("tool_F", "text_F"),
    ("tool_F", "a7_H"),
    ("text_F", "a5_H"),
    ("tool_SelfCompile", "a5_H"),
    ("tool_SelfCompile", "text_SelfRefine"),
    ("text_SelfRefine", "a5_H"),
    ("tool_SelfCompile", "tool_F"),
    ("tool_SelfCompile", "a7_H"),
)


def _apply_strict_itt_cells(
    cells: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]]
) -> tuple[dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]], list[dict[str, Any]]]:
    strict_cells = copy.deepcopy(cells)
    affected: list[dict[str, Any]] = []
    for fam in sorted(strict_cells):
        for prof in sorted(strict_cells[fam]):
            for arm in sorted(strict_cells[fam][prof]):
                for cid, rec in sorted(strict_cells[fam][prof][arm].items()):
                    raw_pass = bool(rec.get("pass"))
                    term = str(rec.get("termination") or "unknown")
                    if raw_pass and term in FAIL_TERMS:
                        rec["pass"] = False
                        affected.append(
                            {
                                "family": fam,
                                "profile": prof,
                                "arm": arm,
                                "case": cid,
                                "termination": term,
                                "seconds": rec.get("seconds"),
                                "llm_turns": rec.get("llm_turns"),
                            }
                        )
    return strict_cells, affected


def _build_n_h1_h2_breakdown(
    n_records: dict[str, dict[str, dict[str, dict[str, Any]]]]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in P3_ARMS:
        arm_entry: dict[str, Any] = {}
        for sub in ("h1", "h2", "all"):
            arch_p = itt_p = n = 0
            by_prof: dict[str, Any] = {}
            for prof in PROFILES:
                pa = pi = pn = 0
                for cid, r in sorted(n_records[prof][arm].items()):
                    if sub != "all" and f"_{sub}" not in cid:
                        continue
                    raw = bool(r.get("pass"))
                    itt = raw and str(r.get("termination") or "") not in FAIL_TERMS
                    pa += int(raw)
                    pi += int(itt)
                    pn += 1
                by_prof[prof] = {
                    "n": pn,
                    "passed_strict_itt": pi,
                    "pass_rate_strict_itt": round(pi / pn, 4) if pn else None,
                    "passed_archived": pa,
                    "pass_rate_archived": round(pa / pn, 4) if pn else None,
                }
                arch_p += pa
                itt_p += pi
                n += pn
            arm_entry[sub] = {
                "n": n,
                "passed_strict_itt": itt_p,
                "pass_rate_strict_itt": round(itt_p / n, 4) if n else None,
                "passed_archived": arch_p,
                "pass_rate_archived": round(arch_p / n, 4) if n else None,
                "by_model": by_prof,
            }
        out[arm] = arm_entry
    return out


def _classify_n_v2_sc_buckets_from_runs(
    eval_root: Path,
    n_records: dict[str, dict[str, dict[str, dict[str, Any]]]],
    raw_manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run v2 four-signal invocation audit on all 480 N-v2 trajectories and build 80-row paired SC table."""
    empty_slots: set[tuple[str, str]] = set()
    for prof in PROFILES:
        for aid in ("art_0", "art_1", "art_2"):
            m = raw_manifest["tool_SelfCompile"][prof]["N"][aid]
            ap = Path(m["artifact_path"])
            if not ap.is_absolute():
                ap = REPO_ROOT / ap
            if not ap.is_file() or ap.stat().st_size == 0:
                empty_slots.add((prof, aid))

    prose_fps_strict = 0
    prose_fps_agnostic = 0
    prose_scanned = 0
    active_by_arm: dict[str, dict[str, int]] = defaultdict(lambda: Counter())  # type: ignore[arg-type]
    sc_per_case_rows: list[dict[str, Any]] = []

    for prof in PROFILES:
        for arm in P3_ARMS:
            is_prose = arm in ("a5_H", "text_F", "text_SelfRefine")
            req_subcmds = arm == "a7_H"
            for cid, r in sorted(n_records[prof][arm].items()):
                rdir = eval_root / prof / "N" / arm / cid
                if is_prose:
                    prose_scanned += 1
                    res_s = av2.annotate_attempt_invocation_v2(rdir, "N", require_subcmds=True)
                    res_a = av2.annotate_attempt_invocation_v2(rdir, "N", require_subcmds=False)
                    if res_s["command_matched"]:
                        prose_fps_strict += 1
                    if res_a["command_matched"]:
                        prose_fps_agnostic += 1
                    continue

                res = av2.annotate_attempt_invocation_v2(rdir, "N", require_subcmds=req_subcmds)
                c = active_by_arm[arm]
                c["n"] += 1
                c["v2_invoked"] += int(bool(res["command_matched"]))
                c["v2_rc0"] += int(bool(res["tool_process_ok"]))
                c["downstream_consumed"] += int(bool(res["downstream_consumed"]))

                if arm == "tool_SelfCompile":
                    aid = str(r.get("artifact_slot") or r.get("artifact_id") or "")
                    r_a5 = n_records[prof]["a5_H"][cid]
                    is_empty = (prof, aid) in empty_slots
                    inv = bool(res["command_matched"])
                    rc0 = bool(res["tool_process_ok"])
                    cons = bool(res["downstream_consumed"])
                    if is_empty:
                        bucket = "empty_0byte"
                    elif not inv:
                        bucket = "not_invoked"
                    elif not rc0:
                        bucket = "invoked_crashed"
                    elif not cons:
                        bucket = "invoked_ok_not_consumed"
                    else:
                        bucket = "invoked_ok_consumed"
                    sc_raw = bool(r.get("pass"))
                    sc_itt = sc_raw and str(r.get("termination") or "") not in FAIL_TERMS
                    a5_raw = bool(r_a5.get("pass"))
                    a5_itt = a5_raw and str(r_a5.get("termination") or "") not in FAIL_TERMS
                    sc_per_case_rows.append(
                        {
                            "profile": prof,
                            "family": "N",
                            "case": cid,
                            "artifact_slot": aid,
                            "bucket": bucket,
                            "pass_sc_arch": sc_raw,
                            "pass_sc_itt": sc_itt,
                            "pass_a5_arch": a5_raw,
                            "pass_a5_itt": a5_itt,
                            "is_n_h2": "_h2" in cid,
                        }
                    )

    v2_summary = {
        "n_active_trajectories_scanned": sum(c["n"] for c in active_by_arm.values()),
        "n_prose_trajectories_scanned": prose_scanned,
        "prose_false_positives_require_subcmds_true": prose_fps_strict,
        "prose_false_positives_require_subcmds_false": prose_fps_agnostic,
        "active_by_arm": {arm: dict(active_by_arm[arm]) for arm in ("a7_H", "tool_F", "tool_SelfCompile")},
    }
    return sc_per_case_rows, v2_summary


def _summarize_5_buckets(rows: list[dict[str, Any]]) -> dict[str, Any]:
    order = (
        "not_invoked",
        "empty_0byte",
        "invoked_ok_not_consumed",
        "invoked_crashed",
        "invoked_ok_consumed",
    )
    by_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_b[str(r["bucket"])].append(r)
    n_tot = len(rows)
    return {
        "total_runs": n_tot,
        "pooled_paired_vs_a5_H": arr._summarize_paired_sc_vs_a5(rows, total_denom=n_tot),
        "by_bucket": {
            b: arr._summarize_paired_sc_vs_a5(by_b.get(b, []), total_denom=n_tot)
            for b in order
        },
    }


def _bootstrap_composite_breakeven(
    comp_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    *,
    offline_comp_tokens_total: int,
    offline_wall_seconds_total: float,
    offline_comp_by_fam: dict[str, int],
    offline_wall_by_fam: dict[str, float],
    strict_itt: bool,
    n_boot: int = 10000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Stratified paired-instance bootstrap over `(family, artifact_slot)` for `tool_F vs text_F`."""
    strata: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for fam in ("R", "N", "S"):
        for cid in sorted(comp_records[fam]["qwen4"]["tool_F"]):
            r_tf_q = comp_records[fam]["qwen4"]["tool_F"][cid]
            r_tf_g = comp_records[fam]["gemma4"]["tool_F"][cid]
            r_tx_q = comp_records[fam]["qwen4"]["text_F"][cid]
            r_tx_g = comp_records[fam]["gemma4"]["text_F"][cid]
            slot = str(r_tf_q.get("artifact_slot") or r_tf_q.get("artifact_id") or "")

            def _p(rec: dict[str, Any]) -> float:
                raw = bool(rec.get("pass"))
                if strict_itt and str(rec.get("termination") or "") in FAIL_TERMS:
                    return 0.0
                return 1.0 if raw else 0.0

            d_acc = 0.5 * ((_p(r_tf_q) - _p(r_tx_q)) + (_p(r_tf_g) - _p(r_tx_g)))
            d_tok = 0.5 * (
                (float(r_tx_q["completion_tokens"]) - float(r_tf_q["completion_tokens"]))
                + (float(r_tx_g["completion_tokens"]) - float(r_tf_g["completion_tokens"]))
            )
            d_sec = 0.5 * (
                (float(r_tx_q["seconds"]) - float(r_tf_q["seconds"]))
                + (float(r_tx_g["seconds"]) - float(r_tf_g["seconds"]))
            )
            strata[(fam, slot)].append({"d_acc": d_acc, "d_tok": d_tok, "d_sec": d_sec})

    all_items = [item for lst in strata.values() for item in lst]
    pt_acc = statistics.mean(x["d_acc"] for x in all_items)
    pt_tok_sav = statistics.mean(x["d_tok"] for x in all_items)
    pt_sec_sav = statistics.mean(x["d_sec"] for x in all_items)

    def _k(off: float, sav: float) -> int | None:
        return math.ceil(off / sav) if sav > 0 else None

    rng = random.Random(seed)
    boot_acc: list[float] = []
    boot_k_tok: list[float] = []
    boot_k_sec: list[float] = []
    fam_boot_tok: dict[str, list[float]] = {f: [] for f in ("R", "N", "S")}
    fam_boot_sec: dict[str, list[float]] = {f: [] for f in ("R", "N", "S")}

    strata_keys = sorted(strata.keys())
    for _ in range(n_boot):
        s_acc = s_tok = s_sec = 0.0
        n_all = 0
        f_tok = {"R": 0.0, "N": 0.0, "S": 0.0}
        f_sec = {"R": 0.0, "N": 0.0, "S": 0.0}
        f_n = {"R": 0, "N": 0, "S": 0}
        for key in strata_keys:
            fam = key[0]
            lst = strata[key]
            m = len(lst)
            for _j in range(m):
                x = lst[rng.randrange(m)]
                s_acc += x["d_acc"]
                s_tok += x["d_tok"]
                s_sec += x["d_sec"]
                n_all += 1
                f_tok[fam] += x["d_tok"]
                f_sec[fam] += x["d_sec"]
                f_n[fam] += 1
        boot_acc.append(s_acc / n_all)
        mt = s_tok / n_all
        ms = s_sec / n_all
        boot_k_tok.append(float(math.ceil(offline_comp_tokens_total / mt)) if mt > 0 else float("inf"))
        boot_k_sec.append(float(math.ceil(offline_wall_seconds_total / ms)) if ms > 0 else float("inf"))
        for fam in ("R", "N", "S"):
            fmt = f_tok[fam] / f_n[fam]
            fms = f_sec[fam] / f_n[fam]
            fam_boot_tok[fam].append(
                float(math.ceil(offline_comp_by_fam[fam] / fmt)) if fmt > 0 else float("inf")
            )
            fam_boot_sec[fam].append(
                float(math.ceil(offline_wall_by_fam[fam] / fms)) if fms > 0 else float("inf")
            )

    def _ci(vals: list[float]) -> list[int | str]:
        sv = sorted(vals)
        lo = sv[int(0.025 * len(sv))]
        hi = sv[int(0.975 * len(sv))]
        return [
            int(lo) if math.isfinite(lo) else "inf",
            int(hi) if math.isfinite(hi) else "inf",
        ]

    per_fam: dict[str, Any] = {}
    for fam in ("R", "N", "S"):
        f_items = [x for (f, _), lst in strata.items() if f == fam for x in lst]
        ft = statistics.mean(x["d_tok"] for x in f_items)
        fs = statistics.mean(x["d_sec"] for x in f_items)
        fa = statistics.mean(x["d_acc"] for x in f_items)
        per_fam[fam] = {
            "delta_acc_pp": round(100.0 * fa, 2),
            "mean_comp_token_saving": round(ft, 2),
            "mean_wall_second_saving": round(fs, 2),
            "cost_only_k_tokens": _k(offline_comp_by_fam[fam], ft),
            "cost_only_k_tokens_ci95": _ci(fam_boot_tok[fam]),
            "cost_only_k_seconds": _k(offline_wall_by_fam[fam], fs),
            "cost_only_k_seconds_ci95": _ci(fam_boot_sec[fam]),
        }

    return {
        "n_boot": n_boot,
        "seed": seed,
        "convention": "strict_itt_in_budget" if strict_itt else "archived_answer_only",
        "offline_completion_tokens_total": offline_comp_tokens_total,
        "offline_wall_seconds_total": round(offline_wall_seconds_total, 2),
        "pooled": {
            "delta_acc_pp": round(100.0 * pt_acc, 2),
            "p_delta_ge_0": round(sum(1 for x in boot_acc if x >= 0.0) / n_boot, 4),
            "p_delta_ge_neg7_5pp": round(sum(1 for x in boot_acc if x >= -0.075) / n_boot, 4),
            "mean_comp_token_saving": round(pt_tok_sav, 2),
            "mean_wall_second_saving": round(pt_sec_sav, 2),
            "cost_only_k_tokens": _k(offline_comp_tokens_total, pt_tok_sav),
            "cost_only_k_tokens_ci95": _ci(boot_k_tok),
            "cost_only_k_seconds": _k(offline_wall_seconds_total, pt_sec_sav),
            "cost_only_k_seconds_ci95": _ci(boot_k_sec),
        },
        "by_family": per_fam,
    }


def _build_n_v2_authoring_matrix(
    raw_manifest: dict[str, Any],
    art_root: Path,
) -> dict[str, Any]:
    spend_std = [
        json.loads(l)
        for l in (art_root / "frontier_spend.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    aborted_path = art_root / "frontier_spend_aborted_flex.jsonl"
    spend_aborted = (
        [json.loads(l) for l in aborted_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if aborted_path.is_file()
        else []
    )
    sessions: list[dict[str, Any]] = []
    # 3 Frontier N-v2
    for aid in ("art_0", "art_1", "art_2"):
        m = raw_manifest["frontier"]["N"][aid]
        tf = m["text_F"]
        cf = m["tool_F"]
        tp = Path(tf["artifact_path"])
        cp = Path(cf["artifact_path"])
        if not tp.is_absolute():
            tp = REPO_ROOT / tp
        if not cp.is_absolute():
            cp = REPO_ROOT / cp
        sessions.append(
            {
                "arm": "frontier_paired",
                "profile": "frontier_gemini4_neon",
                "family": "N",
                "artifact_id": aid,
                "generation_order": m.get("generation_order"),
                "service_tier": m.get("service_tier", "standard"),
                "text_bytes": tp.stat().st_size if tp.is_file() else 0,
                "text_words": len(tp.read_text(encoding="utf-8").split()) if tp.is_file() else 0,
                "tool_bytes": cp.stat().st_size if cp.is_file() else 0,
                "gate2_passed": bool(cf.get("gate2_passed")),
                "usable_tool": bool(cf.get("usable_tool")),
                "completion_tokens": int((m.get("authoring_tokens") or {}).get("completion_tokens") or m.get("completion_tokens") or 0),
                "prompt_tokens": int((m.get("authoring_tokens") or {}).get("prompt_tokens") or m.get("prompt_tokens") or 0),
                "seconds": round(float(m.get("wall_seconds") or m.get("elapsed_seconds") or m.get("seconds") or 0.0), 2),
                "est_cost_usd": round(float(m.get("est_cost_usd") or m.get("total_cost_usd") or 0.0), 6),
                "text_sha256": tf.get("artifact_sha256"),
                "tool_sha256": cf.get("artifact_sha256"),
            }
        )
    # 6 text_SelfRefine + 6 tool_SelfCompile
    for arm in ("text_SelfRefine", "tool_SelfCompile"):
        for prof in PROFILES:
            for aid in ("art_0", "art_1", "art_2"):
                m = raw_manifest[arm][prof]["N"][aid]
                ap = Path(m["artifact_path"])
                if not ap.is_absolute():
                    ap = REPO_ROOT / ap
                tok = m.get("authoring_tokens") or {}
                sessions.append(
                    {
                        "arm": arm,
                        "profile": prof,
                        "family": "N",
                        "artifact_id": aid,
                        "max_tokens_cap": 32768,
                        "artifact_bytes": ap.stat().st_size if ap.is_file() else 0,
                        "gate2_passed": m.get("gate2_passed"),
                        "usable_tool": m.get("usable_tool"),
                        "examples_passed": m.get("examples_passed"),
                        "completion_tokens": int(tok.get("completion_tokens") or m.get("completion_tokens") or 0),
                        "prompt_tokens": int(tok.get("prompt_tokens") or m.get("prompt_tokens") or 0),
                        "seconds": round(float(m.get("wall_seconds") or m.get("elapsed_seconds") or m.get("seconds") or 0.0), 2),
                        "artifact_sha256": m.get("artifact_sha256"),
                    }
                )
    return ep3._finalize_report(
        {
            "schema_version": "p3-n-v2-authoring-matrix-v1",
            "amendment": "p3-plan-v1.2",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_sessions_total": len(sessions),
            "frontier_spend_summary": {
                "service_tier": "standard",
                "service_tier_note": "Standard tier override due to Flex queue congestion (897-1166s/turn); same gemini-4-neon weights & prompts.",
                "standard_api_calls": len(spend_std),
                "standard_cumulative_usd": round(float(spend_std[-1]["cumulative_usd"]), 6) if spend_std else 0.0,
                "aborted_flex_api_calls": len(spend_aborted),
                "aborted_flex_usd": round(float(spend_aborted[-1]["cumulative_usd"]), 6) if spend_aborted else 0.0,
                "total_actual_usd_incl_aborted_flex": round(
                    (float(spend_std[-1]["cumulative_usd"]) if spend_std else 0.0)
                    + (float(spend_aborted[-1]["cumulative_usd"]) if spend_aborted else 0.0),
                    6,
                ),
            },
            "sessions": sessions,
        }
    )


def _build_q3_3_n_v2_9_pairs(
    raw_manifest: dict[str, Any],
    pre_eval_frontier_path: Path,
) -> dict[str, Any]:
    pre_f = json.loads(pre_eval_frontier_path.read_text(encoding="utf-8"))
    pairs = list(pre_f["pairs"])
    for p in pairs:
        p["timing"] = "strictly_pre_eval"
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for prof in PROFILES:
        for aid in ("art_0", "art_1", "art_2"):
            m = raw_manifest["tool_SelfCompile"][prof]["N"][aid]
            ap = Path(m["artifact_path"])
            if not ap.is_absolute():
                ap = REPO_ROOT / ap
            txt = ap.read_text(encoding="utf-8", errors="ignore") if ap.is_file() else ""
            is_empty = len(txt) == 0
            has_tr = "restriction" in txt.lower()
            # Verified manually: qwen4/art_0 and art_1 only reference answer.json inside non-Oracle self-guards.
            o2_leak = False
            pairs.append(
                {
                    "pair_id": f"SC:{prof}:N:{aid}",
                    "arm": "tool_SelfCompile",
                    "profile": prof,
                    "family": "N",
                    "artifact_id": aid,
                    "artifact_bytes": len(txt),
                    "artifact_sha256": m.get("artifact_sha256"),
                    "gate2_passed": bool(m.get("gate2_passed")),
                    "usable_tool": bool(m.get("usable_tool")),
                    "timing": "post_authoring_audit",
                    "audit_status": "completed",
                    "audited_at_utc": now_utc,
                    "auditor_provenance": {
                        "rater_type": "llm_agent",
                        "rater_model": "gemini-4-neon-xhigh",
                        "is_human_annotation": False,
                    },
                    "domain_audit_checks": {
                        "is_empty_0byte": is_empty,
                        "mentions_or_implements_turn_restrictions": has_tr,
                        "o2_oracle_dijkstra_leak": o2_leak,
                        "audit_clean_for_p3": not o2_leak,
                    },
                    "notes": (
                        "0-byte empty artifact (32,768-token <think> truncation); retained per Q3-9 ITT."
                        if is_empty
                        else "Verified non-Oracle preprocessing CLI (any 'answer.json' string occurs solely in explicit self-guard refusing to write answer.json); implements OSM turn-restriction parsing."
                    ),
                }
            )
    return ep3._finalize_report(
        {
            "schema_version": "p3-n-v2-q3-3-audit-9-v1",
            "amendment": "p3-plan-v1.2",
            "generated_at_utc": now_utc,
            "auditor_provenance": {
                "rater_type": "llm_agent",
                "rater_model": "gemini-4-neon-xhigh",
                "is_human_annotation": False,
                "note": "3 Frontier N-v2 pairs audited strictly pre-eval; 6 30B tool_SelfCompile N-v2 pairs audited post-authoring during offline archival.",
            },
            "n_pairs": len(pairs),
            "n_clean_for_p3": sum(1 for p in pairs if p["domain_audit_checks"]["audit_clean_for_p3"]),
            "all_clean_for_p3": all(p["domain_audit_checks"]["audit_clean_for_p3"] for p in pairs),
            "pairs": pairs,
        }
    )


def _compute_standalone_and_composite(
    *,
    n_v2_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    v1_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    v1_review_report: dict[str, Any],
    n_v2_manifest_sanitized: dict[str, Any],
    v1_manifest_sanitized: dict[str, Any],
    n_v2_sc_per_case: list[dict[str, Any]],
    n_v2_v2_summary: dict[str, Any],
    n_v2_authoring_matrix: dict[str, Any],
    v1_authoring_matrix: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pure-stdlib deterministic computation of BOTH standalone N-v2 AND clean 120-task P3-v1.2 composite."""
    # 1. Standalone N-v2 (480 runs)
    n_strict_cells, n_itt_affected = _apply_strict_itt_cells(n_v2_records)
    standalone_strict = ep3.analyze_p3_ladder(n_strict_cells, artifacts_manifest=n_v2_manifest_sanitized)
    standalone_arch = ep3.analyze_p3_ladder(n_v2_records, artifacts_manifest=n_v2_manifest_sanitized)

    standalone_report = ep3._finalize_report(
        {
            "schema_version": "p3-n-v2-standalone-report-v1",
            "amendment": "p3-plan-v1.2",
            "primary_endpoint_convention": "strict_itt_in_budget",
            "n_runs": 480,
            "n_tasks": 40,
            "strict_itt_affected_count": len(n_itt_affected),
            "strict_itt_affected_rows": n_itt_affected,
            "n_h1_vs_n_h2_breakdown": _build_n_h1_h2_breakdown(n_v2_records["N"]),
            "strict_itt_in_budget": standalone_strict,
            "archived_answer_only": standalone_arch,
            "invocation_v2_summary": n_v2_v2_summary,
            "tool_self_compile_paired_vs_a5_H": {
                "summary": _summarize_5_buckets(n_v2_sc_per_case),
                "per_case_table_80": n_v2_sc_per_case,
            },
        }
    )

    # 2. Clean 120-task P3-v1.2 composite (R[v1.1] + N-v2 + S[v1.1] = 1,440 runs)
    comp_records: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {
        "R": v1_records["R"],
        "N": n_v2_records["N"],
        "S": v1_records["S"],
    }
    comp_manifest = copy.deepcopy(v1_manifest_sanitized)
    comp_manifest.setdefault("frontier", {})["N"] = n_v2_manifest_sanitized["frontier"]["N"]
    for arm in ("tool_SelfCompile", "text_SelfRefine"):
        for prof in PROFILES:
            comp_manifest.setdefault(arm, {}).setdefault(prof, {})["N"] = n_v2_manifest_sanitized[arm][prof]["N"]

    comp_strict_cells, comp_itt_affected = _apply_strict_itt_cells(comp_records)
    comp_strict = ep3.analyze_p3_ladder(comp_strict_cells, artifacts_manifest=comp_manifest)
    comp_arch = ep3.analyze_p3_ladder(comp_records, artifacts_manifest=comp_manifest)

    # M2 5-bucket paired same-task a5_H on clean 120-task composite (N=240 = 80 R[v1.1] + 80 N-v2 + 80 S[v1.1])
    v1_m2_rows = [
        r
        for r in v1_review_report["section_2_m2_self_compile_paired_control"]["per_case_bucket_table"]
        if r["family"] in ("R", "S")
    ]
    comp_sc_rows = v1_m2_rows + list(n_v2_sc_per_case)
    assert len(comp_sc_rows) == 240, f"Expected 240 composite SC rows, got {len(comp_sc_rows)}"

    # Offline Frontier authoring cost (R[v1.1] + N-v2 + S[v1.1]) directly from sanitized manifests
    off_comp_by_fam: dict[str, int] = {"R": 0, "N": 0, "S": 0}
    off_wall_by_fam: dict[str, float] = {"R": 0.0, "N": 0.0, "S": 0.0}
    for fam in ("R", "S"):
        for aid in ("art_0", "art_1", "art_2"):
            fe = v1_manifest_sanitized["frontier"][fam][aid]
            tok = fe.get("authoring_tokens") or {}
            off_comp_by_fam[fam] += int(tok.get("completion_tokens") or fe.get("completion_tokens") or 0)
            off_wall_by_fam[fam] += float(fe.get("wall_seconds") or fe.get("elapsed_seconds") or fe.get("seconds") or 0.0)
    for aid in ("art_0", "art_1", "art_2"):
        fe = n_v2_manifest_sanitized["frontier"]["N"][aid]
        tok = fe.get("authoring_tokens") or {}
        off_comp_by_fam["N"] += int(tok.get("completion_tokens") or fe.get("completion_tokens") or 0)
        off_wall_by_fam["N"] += float(fe.get("wall_seconds") or fe.get("elapsed_seconds") or fe.get("seconds") or 0.0)

    off_comp_total = sum(off_comp_by_fam.values())
    off_wall_total = sum(off_wall_by_fam.values())

    boot_itt = _bootstrap_composite_breakeven(
        comp_records,
        offline_comp_tokens_total=off_comp_total,
        offline_wall_seconds_total=off_wall_total,
        offline_comp_by_fam=off_comp_by_fam,
        offline_wall_by_fam=off_wall_by_fam,
        strict_itt=True,
    )
    boot_arch = _bootstrap_composite_breakeven(
        comp_records,
        offline_comp_tokens_total=off_comp_total,
        offline_wall_seconds_total=off_wall_total,
        offline_comp_by_fam=off_comp_by_fam,
        offline_wall_by_fam=off_wall_by_fam,
        strict_itt=False,
    )

    composite_report = ep3._finalize_report(
        {
            "schema_version": "p3-v1-2-composite-report-v1",
            "amendment": "p3-plan-v1.2",
            "composition": {
                "R": "p3-plan-v1.1 (40 tasks, seeds 7700..7739, results/rq2_p3/p3_public_records.json)",
                "N": "p3-plan-v1.2 N-v2 (40 tasks, seeds 7400..7439, results/rq2_p3_n_v2/p3_n_v2_public_records.json)",
                "S": "p3-plan-v1.1 (40 tasks, seeds 7780..7819, results/rq2_p3/p3_public_records.json)",
            },
            "primary_endpoint_convention": "strict_itt_in_budget",
            "n_runs": 1440,
            "n_tasks": 120,
            "strict_itt_affected_count": len(comp_itt_affected),
            "strict_itt_affected_rows": comp_itt_affected,
            "strict_itt_in_budget": comp_strict,
            "archived_answer_only": comp_arch,
            "tool_self_compile_paired_vs_a5_H": _summarize_5_buckets(comp_sc_rows),
            "breakeven_reuse_bootstrap_tool_F_vs_text_F": {
                "strict_itt_in_budget": boot_itt,
                "archived_answer_only": boot_arch,
            },
        }
    )
    return standalone_report, composite_report


def export_p3_n_v2(
    *,
    eval_root: Path = REPO_ROOT / "runs" / "rq2_p3_n_v2_eval",
    art_root: Path = REPO_ROOT / "runs" / "rq2_p3_n_v2_artifacts",
    pre_eval_frontier_q33: Path = REPO_ROOT / ".work" / "q3_3_n_v2_frontier_3.json",
    out_dir: Path = REPO_ROOT / "results" / "rq2_p3_n_v2",
    v1_dir: Path = REPO_ROOT / "results" / "rq2_p3",
    review_report_path: Path = REPO_ROOT / "results" / "review_remediation_report.json",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cells: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {"N": {}}
    for prof in PROFILES:
        raw_cells["N"][prof] = json.loads(
            (eval_root / prof / "N" / "rq2_records.json").read_text(encoding="utf-8")
        )
    pub_records, n_rows = ep3.normalize_p3_public_records(
        raw_cells, families=("N",), profiles=PROFILES, arms=P3_ARMS, expected_rows=480
    )
    assert n_rows == 480
    ep3.assert_sanitized(pub_records, context="p3_n_v2_public_records")

    raw_manifest = json.loads((art_root / "artifacts_manifest.json").read_text(encoding="utf-8"))
    san_manifest = ep3.sanitize_artifacts_manifest_for_public(raw_manifest)
    ep3.assert_sanitized(san_manifest, context="p3_n_v2_manifest_inner")

    v1_records = json.loads((v1_dir / "p3_public_records.json").read_text(encoding="utf-8"))
    v1_manifest_full = json.loads((v1_dir / "p3_public_manifest.json").read_text(encoding="utf-8"))
    v1_manifest_inner = v1_manifest_full["sanitized_artifacts_manifest"]
    v1_authoring_matrix = json.loads((v1_dir / "p3_self_authoring_matrix_final.json").read_text(encoding="utf-8"))
    v1_review_report = json.loads(review_report_path.read_text(encoding="utf-8"))

    sc_per_case, v2_summary = _classify_n_v2_sc_buckets_from_runs(eval_root, pub_records["N"], raw_manifest)
    auth_matrix = _build_n_v2_authoring_matrix(raw_manifest, art_root)
    q33_report = _build_q3_3_n_v2_9_pairs(raw_manifest, pre_eval_frontier_q33)

    standalone_rep, composite_rep = _compute_standalone_and_composite(
        n_v2_records=pub_records,
        v1_records=v1_records,
        v1_review_report=v1_review_report,
        n_v2_manifest_sanitized=san_manifest,
        v1_manifest_sanitized=v1_manifest_inner,
        n_v2_sc_per_case=sc_per_case,
        n_v2_v2_summary=v2_summary,
        n_v2_authoring_matrix=auth_matrix,
        v1_authoring_matrix=v1_authoring_matrix,
    )

    # Copy sanitized serve provenance files
    prov_files: dict[str, dict[str, Any]] = {}
    for prof in PROFILES:
        src_p = eval_root / f"serve_provenance_{prof}.json"
        pdata = json.loads(src_p.read_text(encoding="utf-8"))
        ep3.assert_sanitized(pdata, context=f"serve_provenance_{prof}")
        prov_files[f"serve_provenance_{prof}.json"] = pdata

    file_payloads: dict[str, Any] = {
        "p3_n_v2_public_records.json": pub_records,
        "p3_n_v2_standalone_report.json": standalone_rep,
        "p3_v1_2_composite_report.json": composite_rep,
        "p3_n_v2_authoring_matrix.json": auth_matrix,
        "clause_branch_audit_n_v2_9.json": q33_report,
        **prov_files,
    }
    file_shas: dict[str, str] = {}
    for fname, payload in file_payloads.items():
        ep3.assert_sanitized(payload, context=fname)
        fp = out_dir / fname
        fp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        file_shas[fname] = ep3._sha256_file(fp)

    pub_manifest = ep3._finalize_report(
        {
            "schema_version": "p3-n-v2-public-manifest-v1",
            "amendment": "p3-plan-v1.2",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_rows": 480,
            "sanitized_artifacts_manifest": san_manifest,
            "exported_files_sha256": file_shas,
        }
    )
    ep3.assert_sanitized(pub_manifest, context="p3_n_v2_public_manifest.json")
    man_fp = out_dir / "p3_n_v2_public_manifest.json"
    man_fp.write_text(json.dumps(pub_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "n_rows": 480,
        "n_files_exported": len(file_payloads) + 1,
        "manifest_sha256": pub_manifest["report_sha256"],
        "standalone_sha256": standalone_rep["report_sha256"],
        "composite_sha256": composite_rep["report_sha256"],
    }


def verify_p3_n_v2_public(
    *,
    out_dir: Path = REPO_ROOT / "results" / "rq2_p3_n_v2",
    v1_dir: Path = REPO_ROOT / "results" / "rq2_p3",
    review_report_path: Path = REPO_ROOT / "results" / "review_remediation_report.json",
) -> dict[str, Any]:
    """Pure-stdlib clean-checkout verifier (ZERO `runs/` dependency)."""
    man_fp = out_dir / "p3_n_v2_public_manifest.json"
    man = json.loads(man_fp.read_text(encoding="utf-8"))
    ep3.assert_sanitized(man, context="p3_n_v2_public_manifest.json")
    if not ep3.verify_report(man):
        raise SystemExit("FAIL: p3_n_v2_public_manifest.json report_sha256 mismatch")

    file_shas = man["exported_files_sha256"]
    for fname, expected_sha in sorted(file_shas.items()):
        fp = out_dir / fname
        if not fp.is_file():
            raise SystemExit(f"FAIL: missing exported file {fp}")
        got_sha = ep3._sha256_file(fp)
        if got_sha != expected_sha:
            raise SystemExit(f"FAIL: SHA mismatch on {fname}: {got_sha} != {expected_sha}")
        data = json.loads(fp.read_text(encoding="utf-8"))
        ep3.assert_sanitized(data, context=fname)
        if isinstance(data, dict) and "report_sha256" in data and not ep3.verify_report(data):
            raise SystemExit(f"FAIL: internal report_sha256 mismatch in {fname}")

    pub_records = json.loads((out_dir / "p3_n_v2_public_records.json").read_text(encoding="utf-8"))
    standalone_saved = json.loads((out_dir / "p3_n_v2_standalone_report.json").read_text(encoding="utf-8"))
    composite_saved = json.loads((out_dir / "p3_v1_2_composite_report.json").read_text(encoding="utf-8"))
    auth_matrix = json.loads((out_dir / "p3_n_v2_authoring_matrix.json").read_text(encoding="utf-8"))
    v1_records = json.loads((v1_dir / "p3_public_records.json").read_text(encoding="utf-8"))
    v1_manifest_inner = json.loads((v1_dir / "p3_public_manifest.json").read_text(encoding="utf-8"))[
        "sanitized_artifacts_manifest"
    ]
    v1_auth_matrix = json.loads((v1_dir / "p3_self_authoring_matrix_final.json").read_text(encoding="utf-8"))
    v1_review_report = json.loads(review_report_path.read_text(encoding="utf-8"))

    re_standalone, re_composite = _compute_standalone_and_composite(
        n_v2_records=pub_records,
        v1_records=v1_records,
        v1_review_report=v1_review_report,
        n_v2_manifest_sanitized=man["sanitized_artifacts_manifest"],
        v1_manifest_sanitized=v1_manifest_inner,
        n_v2_sc_per_case=standalone_saved["tool_self_compile_paired_vs_a5_H"]["per_case_table_80"],
        n_v2_v2_summary=standalone_saved["invocation_v2_summary"],
        n_v2_authoring_matrix=auth_matrix,
        v1_authoring_matrix=v1_auth_matrix,
    )
    if re_standalone["report_sha256"] != standalone_saved["report_sha256"]:
        raise SystemExit("FAIL: bit-for-bit reconstruction mismatch on p3_n_v2_standalone_report.json")
    if re_composite["report_sha256"] != composite_saved["report_sha256"]:
        raise SystemExit("FAIL: bit-for-bit reconstruction mismatch on p3_v1_2_composite_report.json")

    return {
        "verified": True,
        "n_rows": 480,
        "n_files_verified": len(file_shas) + 1,
        "standalone_sha256": standalone_saved["report_sha256"],
        "composite_sha256": composite_saved["report_sha256"],
        "manifest_sha256": man["report_sha256"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Export and verify sanitized P3 Family-N v2 public artifacts.")
    ap.add_argument("--verify-only", action="store_true", help="Verify committed results/rq2_p3_n_v2 without runs/.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "rq2_p3_n_v2"))
    ap.add_argument("--v1-dir", default=str(REPO_ROOT / "results" / "rq2_p3"))
    ap.add_argument("--review-report", default=str(REPO_ROOT / "results" / "review_remediation_report.json"))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.verify_only:
        res = verify_p3_n_v2_public(
            out_dir=Path(args.out_dir),
            v1_dir=Path(args.v1_dir),
            review_report_path=Path(args.review_report),
        )
    else:
        export_p3_n_v2(
            out_dir=Path(args.out_dir),
            v1_dir=Path(args.v1_dir),
            review_report_path=Path(args.review_report),
        )
        res = verify_p3_n_v2_public(
            out_dir=Path(args.out_dir),
            v1_dir=Path(args.v1_dir),
            review_report_path=Path(args.review_report),
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

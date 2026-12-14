#!/usr/bin/env python3
"""Resumable Stage-3 RQ2 Pilot-Retry & Model-2 Acceptance Runner (`run_rq2_pilot_retry.py`).

Supports frozen model profiles (`qwen4`, `muse30b`, `gemma4`) matching #8/#11 specs and
4 resumable phases:
  - `accept-smoke`: 24 burned `a1_bare` runs (8 R + 8 N + 8 S from `benchmarks/rq2_rns_pilot`),
                    checking >=98% valid tool-call JSON/bash execution and >=60 rollouts/hr.
  - `main`:         R/N/S (16 x 5 arms) + R_oos (6 x 4 arms) = 264 rollouts on pilot-retry pool,
                    followed by single-model & combined 2-model G1-G5 pilot gate analysis.
  - `anchor-smoke`: 4 cases/family (1/city) x 3 families x 2 arms (`a7_opaque`, `a4_decoy`) = 24
                    rollouts stored strictly outside G1-G5 gate math.
  - `all`:          Runs `accept-smoke` -> `main` -> `anchor-smoke` in order.

Also supports `--analyze-only` to recompute single-model and combined multi-model G1-G5 pilot
gates plus `read_kstdout_capsule`, `invoked_active_tool`, `inspected_tool_source`, and `a7/a5`
completion-token geometric mean ratios.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import evaluate_pilot_gates  # noqa: E402
from rq2_runner import analyze_rq2, run_rq2  # noqa: E402

CITIES_ORDER = ("vienna", "berlin", "helsinki", "melbourne")
MAIN_FAMILIES = ("R", "N", "S")
MAIN_ARMS = ["a1_bare", "a4_passive", "a5_passive_ksys", "a6_passive_kstdout", "a7_active"]
OOS_ARMS = ["a1_bare", "a4_passive", "a5_passive_ksys", "a7_active"]
ANCHOR_SMOKE_ARMS = ["a7_opaque", "a4_decoy"]
R_SANITY_ARMS = ["a1_bare", "a6_passive_kstdout", "a7_active"]

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "model": "qwen4-35b-a3b",
        "repo": "Qwen/Qwen4-35B-A3B-FP8",
        "revision": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
        "temperature": 0.2,
        "top_p": None,
        "top_k": None,
        "system_suffix": "",
    },
    "muse30b": {
        "model": "muse-glimmer-30b-fp8",
        "repo": "RedHatAI/Muse-Glimmer-30B-FP8-block",
        "revision": "982206fc1cded1d2347d400c26149f51e9ab098e",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "system_suffix": "Reasoning strength: high",
    },
    "gemma4": {
        "model": "gemma4-26b-a4b-fp8",
        "repo": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic",
        "revision": "24225d6fc3613bb4367d1b48953d2c35722c9135",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "system_suffix": "",
    },
}


def select_city_balanced_cases(
    manifest: dict[str, Any],
    family: str,
    per_city: int,
    *,
    prefer_hard: bool = False,
) -> list[str]:
    """Deterministically pick `per_city` instances per city for `family`.

    When `prefer_hard=True`, prioritizes higher `difficulty_h` strata (so anchor smoke
    exercises full multi-product/turn-restriction/DST paths rather than only `h1`).
    """
    key_fn = (
        (lambda x: (-int(x.get("difficulty_h", 0)), str(x.get("case", ""))))
        if prefer_hard
        else (lambda x: str(x.get("case", "")))
    )
    by_city: dict[str, list[str]] = {c: [] for c in CITIES_ORDER}
    for inst in sorted(manifest.get("instances", []), key=key_fn):
        if str(inst.get("rq2_family", "")) != family:
            continue
        city = str(inst.get("city", "")).lower()
        if city in by_city and len(by_city[city]) < per_city:
            by_city[city].append(str(inst["case"]))
    picked: list[str] = []
    for c in CITIES_ORDER:
        picked.extend(by_city[c])
    expected = per_city * len(CITIES_ORDER)
    if len(picked) != expected:
        raise ValueError(
            f"Expected {expected} city-balanced cases ({per_city}/city) for family={family}, "
            f"got {len(picked)}: {by_city}"
        )
    return picked


def select_accept_smoke_cases(manifest: dict[str, Any]) -> dict[str, list[str]]:
    """Select 24 burned instances (8 R + 8 N + 8 S, 2/city) for §4.4 Model-2 acceptance smoke."""
    return {fam: select_city_balanced_cases(manifest, fam, per_city=2) for fam in MAIN_FAMILIES}


def select_anchor_smoke_cases(
    manifest: dict[str, Any],
    families: list[str] | tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Select hard city-balanced instances (4/family, 1/city) for `a7_opaque` & `a4_decoy` smoke."""
    target_fams = [f for f in (families or MAIN_FAMILIES) if f in MAIN_FAMILIES]
    return {fam: select_city_balanced_cases(manifest, fam, per_city=1, prefer_hard=True) for fam in target_fams}


def select_r_sanity_cases(manifest: dict[str, Any]) -> list[str]:
    """Select 4 diverse R cases (2 h1 [PB03] + 1 h2 + 1 h3) for the 12-rollout R-G3 sanity gate."""
    r_insts = sorted(
        (inst for inst in manifest.get("instances", []) if str(inst.get("rq2_family", "")) == "R"),
        key=lambda x: str(x.get("case", "")),
    )
    by_h: dict[int, list[str]] = {1: [], 2: [], 3: []}
    for inst in r_insts:
        dh = int(inst.get("difficulty_h", 0))
        if dh in by_h:
            by_h[dh].append(str(inst["case"]))
    picked = by_h[1][:2] + by_h[2][:1] + by_h[3][:1]
    if len(picked) != 4:
        raise ValueError(f"Expected 4 diverse R sanity cases (2 h1 + 1 h2 + 1 h3), got {picked} from {by_h}")
    return picked


def _geom_mean_token_ratio(
    recs_a: dict[str, dict[str, Any]],
    recs_b: dict[str, dict[str, Any]],
) -> float | None:
    common = sorted(set(recs_a) & set(recs_b))
    if not common:
        return None
    logs = [
        math.log(max(int(recs_a[cid].get("completion_tokens", 1)), 1))
        - math.log(max(int(recs_b[cid].get("completion_tokens", 1)), 1))
        for cid in common
    ]
    return round(math.exp(sum(logs) / len(logs)), 4)


def evaluate_accept_smoke(
    out_dir: Path,
    cases_by_family: dict[str, list[str]],
    *,
    wall_seconds: float | None = None,
    workers: int = 12,
) -> dict[str, Any]:
    """Audit §4.4 acceptance criteria across the 24 `a1_bare` smoke rollouts."""
    n_runs = 0
    n_pass = 0
    n_has_ans = 0
    n_api_err = 0
    total_tc = 0
    invalid_tc = 0
    sum_run_seconds = 0.0
    by_family: dict[str, dict[str, Any]] = {}

    for fam, cids in cases_by_family.items():
        fam_dir = out_dir / fam
        rec_path = fam_dir / "rq2_records.json"
        rec_map = (
            json.loads(rec_path.read_text(encoding="utf-8")).get("a1_bare", {})
            if rec_path.exists()
            else {}
        )
        f_runs = 0
        f_pass = 0
        f_tc = 0
        f_inv = 0
        for cid in cids:
            adir = fam_dir / "a1_bare" / cid
            rf = adir / "result.json"
            if not rf.exists():
                continue
            res = json.loads(rf.read_text(encoding="utf-8"))
            n_runs += 1
            f_runs += 1
            sum_run_seconds += float(res.get("seconds", 0.0))
            if res.get("has_answer"):
                n_has_ans += 1
            if res.get("termination") == "api_error":
                n_api_err += 1
            if rec_map.get(cid, {}).get("pass"):
                n_pass += 1
                f_pass += 1

            lp = adir / "log.jsonl"
            if lp.exists():
                for raw in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    try:
                        ev = json.loads(raw)
                    except ValueError:
                        continue
                    if ev.get("event") != "tool_exec":
                        continue
                    total_tc += 1
                    f_tc += 1
                    if "Error: invalid tool call " in (ev.get("output") or ""):
                        invalid_tc += 1
                        f_inv += 1
        by_family[fam] = {
            "n_runs": f_runs,
            "passed": f_pass,
            "tool_calls": f_tc,
            "invalid_tool_calls": f_inv,
        }

    valid_rate = (total_tc - invalid_tc) / max(total_tc, 1) if total_tc > 0 else 0.0
    est_wall_s = sum_run_seconds / max(min(workers, max(n_runs, 1)), 1)
    eff_wall_s = wall_seconds if (wall_seconds is not None and wall_seconds > 1.0) else est_wall_s
    rollouts_per_hr = (n_runs / (eff_wall_s / 3600.0)) if (n_runs > 0 and eff_wall_s > 0.0) else 0.0
    est_rollouts_per_hr = (n_runs / (est_wall_s / 3600.0)) if (n_runs > 0 and est_wall_s > 0.0) else 0.0

    checks = {
        "complete_24_runs": n_runs == sum(len(v) for v in cases_by_family.values()),
        "zero_api_errors": n_api_err == 0,
        "valid_tool_call_ge_98pct": (total_tc > 0) and (valid_rate >= 0.98),
        "throughput_ge_60_per_hr": rollouts_per_hr >= 60.0,
    }
    return {
        "n_runs": n_runs,
        "passed": n_pass,
        "pass_rate": round(n_pass / max(n_runs, 1), 4),
        "has_answer_rate": round(n_has_ans / max(n_runs, 1), 4),
        "api_error_runs": n_api_err,
        "total_tool_calls": total_tc,
        "invalid_tool_calls": invalid_tc,
        "valid_tool_call_rate": round(valid_rate, 5),
        "effective_wall_seconds": round(eff_wall_s, 1),
        "rollouts_per_hour": round(rollouts_per_hr, 1),
        "est_rollouts_per_hour_from_run_seconds": round(est_rollouts_per_hr, 1),
        "checks": checks,
        "accept_smoke_pass": all(checks.values()),
        "by_family": by_family,
    }


def _family_diagnostics(records: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    per_arm_pass: dict[str, float] = {}
    for arm, rmap in records.items():
        n = len(rmap)
        per_arm_pass[arm] = round(sum(1 for r in rmap.values() if r.get("pass")) / max(n, 1), 4)

    a6 = records.get("a6_passive_kstdout", {})
    a7 = records.get("a7_active", {})
    a5 = records.get("a5_passive_ksys", {})
    n6 = max(len(a6), 1)
    n7 = max(len(a7), 1)
    return {
        "per_arm_pass_rate": per_arm_pass,
        "a6_read_kstdout_capsule_rate": (
            round(sum(1 for r in a6.values() if r.get("read_kstdout_capsule")) / n6, 4) if a6 else None
        ),
        "a6_invoked_tool_rate": (
            round(sum(1 for r in a6.values() if r.get("invoked_tool")) / n6, 4) if a6 else None
        ),
        "a7_invoked_active_tool_rate": (
            round(sum(1 for r in a7.values() if r.get("invoked_active_tool")) / n7, 4) if a7 else None
        ),
        "a7_active_tool_rc0_rate": (
            round(sum(1 for r in a7.values() if r.get("active_tool_rc0")) / n7, 4) if a7 else None
        ),
        "a7_inspected_tool_source_rate": (
            round(sum(1 for r in a7.values() if r.get("inspected_tool_source")) / n7, 4) if a7 else None
        ),
        "a7_vs_a5_completion_token_geom_ratio": (
            _geom_mean_token_ratio(a7, a5) if (a7 and a5) else None
        ),
    }


def summarize_profile_main(
    profile: str,
    instances_dir: Path,
    profile_dir: Path,
    *,
    reanalyze: bool = True,
    n_override_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, dict[str, Any]]]]]:
    """Compute single-model G1-G5 gates + rich mechanism diagnostics for one profile.

    When `n_override_root` is provided, Family N records are loaded from
    `<n_override_root>/<profile>/N/rq2_records.json` (read-only) so targeted R+S retries
    produce a complete 3-family (R, N, S) gate report without re-running locked Family N.
    """
    fam_records: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    gates_by_family: dict[str, Any] = {}
    diag_by_family: dict[str, Any] = {}

    for fam in (*MAIN_FAMILIES, "R_oos"):
        if fam == "N" and n_override_root is not None:
            ov_rp = n_override_root / profile / "N" / "rq2_records.json"
            if ov_rp.exists():
                recs = json.loads(ov_rp.read_text(encoding="utf-8"))
                fam_records[fam] = recs
                diag_by_family[fam] = _family_diagnostics(recs)
                if all(a in recs and recs[a] for a in ("a1_bare", "a4_passive", "a5_passive_ksys", "a7_active")):
                    gates_by_family[fam] = evaluate_pilot_gates(fam, {profile: recs})
                continue

        fdir = profile_dir / fam
        if not fdir.exists():
            continue
        arms = OOS_ARMS if fam == "R_oos" else MAIN_ARMS
        if reanalyze:
            analyze_rq2(instances_dir, fdir, arms, family=fam)
        rp = fdir / "rq2_records.json"
        if not rp.exists():
            continue
        recs = json.loads(rp.read_text(encoding="utf-8"))
        fam_records[fam] = recs
        diag_by_family[fam] = _family_diagnostics(recs)
        if fam in MAIN_FAMILIES and all(a in recs and recs[a] for a in ("a1_bare", "a4_passive", "a5_passive_ksys", "a7_active")):
            gates_by_family[fam] = evaluate_pilot_gates(fam, {profile: recs})

    summary = {
        "profile": profile,
        "model_spec": MODEL_PROFILES[profile],
        "instances_dir": str(instances_dir),
        "n_override_root": str(n_override_root) if n_override_root else None,
        "all_main_families_pass": bool(gates_by_family) and all(g["all_gates_pass"] for g in gates_by_family.values()),
        "gates_by_family": gates_by_family,
        "diagnostics_by_family": diag_by_family,
    }
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "pilot_retry_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary, fam_records


def summarize_combined_gates(
    out_root: Path,
    profiles: list[str],
    records_by_profile: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]],
    *,
    n_override_root: Path | None = None,
) -> dict[str, Any]:
    """Compute combined multi-model G1-G5 pilot gates across profiles."""
    combined_by_fam: dict[str, Any] = {}
    for fam in MAIN_FAMILIES:
        model_map = {
            p: records_by_profile[p][fam]
            for p in profiles
            if p in records_by_profile and fam in records_by_profile[p]
            and all(records_by_profile[p][fam].get(a) for a in ("a1_bare", "a4_passive", "a5_passive_ksys", "a7_active"))
        }
        if model_map:
            combined_by_fam[fam] = evaluate_pilot_gates(fam, model_map)

    combined = {
        "profiles": profiles,
        "n_override_root": str(n_override_root) if n_override_root else None,
        "all_families_pass": bool(combined_by_fam) and all(g["all_gates_pass"] for g in combined_by_fam.values()),
        "gates_by_family": combined_by_fam,
    }
    (out_root / "pilot_retry_combined_gates.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return combined


def summarize_anchor_smoke(
    profile: str,
    instances_dir: Path,
    profile_dir: Path,
    *,
    reanalyze: bool = True,
) -> dict[str, Any]:
    """Summarize isolated `a7_opaque` & `a4_decoy` smoke runs (strictly outside G1-G5)."""
    smoke_root = profile_dir / "anchor_smoke"
    by_family: dict[str, Any] = {}
    for fam in MAIN_FAMILIES:
        fdir = smoke_root / fam
        if not fdir.exists():
            continue
        if reanalyze:
            analyze_rq2(instances_dir, fdir, ANCHOR_SMOKE_ARMS, family=fam)
        rp = fdir / "rq2_records.json"
        if not rp.exists():
            continue
        recs = json.loads(rp.read_text(encoding="utf-8"))
        op = recs.get("a7_opaque", {})
        dc = recs.get("a4_decoy", {})
        n_op = max(len(op), 1)
        n_dc = max(len(dc), 1)

        # Optional paired reference vs main a4_passive / a7_active on the exact same 4 cases
        main_rp = profile_dir / fam / "rq2_records.json"
        paired_ref: dict[str, Any] = {}
        if main_rp.exists():
            mrecs = json.loads(main_rp.read_text(encoding="utf-8"))
            cids = sorted(set(dc) & set(mrecs.get("a4_passive", {})))
            if cids:
                paired_ref["n_paired_a4"] = len(cids)
                paired_ref["a4_passive_pass_on_smoke_cases"] = round(
                    sum(1 for c in cids if mrecs["a4_passive"][c].get("pass")) / len(cids), 4
                )
            cids7 = sorted(set(op) & set(mrecs.get("a7_active", {})))
            if cids7:
                paired_ref["n_paired_a7"] = len(cids7)
                paired_ref["a7_active_pass_on_smoke_cases"] = round(
                    sum(1 for c in cids7 if mrecs["a7_active"][c].get("pass")) / len(cids7), 4
                )

        by_family[fam] = {
            "n_cases": len(op),
            "a7_opaque_pass_rate": round(sum(1 for r in op.values() if r.get("pass")) / n_op, 4),
            "a7_opaque_invoked_active_tool_rate": round(
                sum(1 for r in op.values() if r.get("invoked_active_tool")) / n_op, 4
            ),
            "a7_opaque_rc0_rate": round(sum(1 for r in op.values() if r.get("active_tool_rc0")) / n_op, 4),
            "a7_opaque_inspected_tool_source_rate": round(
                sum(1 for r in op.values() if r.get("inspected_tool_source")) / n_op, 4
            ),
            "a4_decoy_pass_rate": round(sum(1 for r in dc.values() if r.get("pass")) / n_dc, 4),
            "a4_decoy_invoked_tool_rate": round(sum(1 for r in dc.values() if r.get("invoked_tool")) / n_dc, 4),
            **paired_ref,
        }

    out = {
        "profile": profile,
        "scope": "anchor_smoke_outside_G1_G5",
        "arms": ANCHOR_SMOKE_ARMS,
        "by_family": by_family,
    }
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "anchor_smoke_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out


def run_phase_accept_smoke(args: argparse.Namespace, spec: dict[str, Any], profile_dir: Path) -> dict[str, Any]:
    accept_dir = Path(args.accept_instances_dir)
    manifest = json.loads((accept_dir / "manifest.json").read_text(encoding="utf-8"))
    cases_by_fam = select_accept_smoke_cases(manifest)
    out_dir = profile_dir / "accept_smoke"
    preexisting = sum(
        1
        for fam, cids in cases_by_fam.items()
        for cid in cids
        if (out_dir / fam / "a1_bare" / cid / "result.json").exists()
    )
    t0 = time.time()
    for fam, cids in cases_by_fam.items():
        run_rq2(
            accept_dir,
            out_dir / fam,
            arms=["a1_bare"],
            family=fam,
            model=args.model or spec["model"],
            workers=args.workers,
            max_steps=args.max_steps,
            limit=None,
            cases_filter=cids,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            memory_max=args.memory_max,
            temperature=spec["temperature"],
            top_p=spec["top_p"],
            top_k=spec["top_k"],
            seed=args.seed,
            system_suffix=spec["system_suffix"],
            schedule_seed=args.schedule_seed,
        )
    # Only use measured wall time when all 24 runs executed fresh (prevents cache-resumed inflation)
    wall_s = (time.time() - t0) if preexisting == 0 else None
    rep = evaluate_accept_smoke(out_dir, cases_by_fam, wall_seconds=wall_s, workers=args.workers)
    (profile_dir / "accept_smoke_summary.json").write_text(
        json.dumps({"profile": args.profile, "accept_instances_dir": str(accept_dir), **rep}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n=== ACCEPTANCE SMOKE SUMMARY ===", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return rep


def evaluate_r_sanity(
    profile: str,
    sanity_r_dir: Path,
    cases: list[str],
) -> dict[str, Any]:
    """Compute 12-rollout R sanity gate metrics (`a7_invoke_rate >= 0.75` required)."""
    rp = sanity_r_dir / "rq2_records.json"
    recs = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    a1 = {c: recs.get("a1_bare", {})[c] for c in cases if c in recs.get("a1_bare", {})}
    a6 = {c: recs.get("a6_passive_kstdout", {})[c] for c in cases if c in recs.get("a6_passive_kstdout", {})}
    a7 = {c: recs.get("a7_active", {})[c] for c in cases if c in recs.get("a7_active", {})}
    n1, n6, n7 = max(len(a1), 1), max(len(a6), 1), max(len(a7), 1)
    a7_inv = sum(1 for r in a7.values() if r.get("invoked_active_tool")) / n7 if a7 else 0.0
    a7_rc0 = sum(1 for r in a7.values() if r.get("active_tool_rc0")) / n7 if a7 else 0.0
    a6_read = sum(1 for r in a6.values() if r.get("read_kstdout_capsule")) / n6 if a6 else 0.0
    a1_pass = sum(1 for r in a1.values() if r.get("pass")) / n1 if a1 else 0.0
    a6_pass = sum(1 for r in a6.values() if r.get("pass")) / n6 if a6 else 0.0
    a7_pass = sum(1 for r in a7.values() if r.get("pass")) / n7 if a7 else 0.0
    return {
        "profile": profile,
        "cases": cases,
        "n_cases": len(cases),
        "a7_invoke_rate": round(a7_inv, 4),
        "a7_rc0_rate": round(a7_rc0, 4),
        "a6_read_rate": round(a6_read, 4),
        "a1_pass_rate": round(a1_pass, 4),
        "a6_pass_rate": round(a6_pass, 4),
        "a7_pass_rate": round(a7_pass, 4),
        "r_sanity_pass": bool(len(a7) == len(cases) and a7_inv >= 0.75),
    }


def run_phase_r_sanity(args: argparse.Namespace, spec: dict[str, Any], profile_dir: Path) -> dict[str, Any]:
    inst_dir = Path(args.instances_dir)
    manifest = json.loads((inst_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = select_r_sanity_cases(manifest)
    out_r_dir = profile_dir / "r_sanity" / "R"
    run_rq2(
        inst_dir,
        out_r_dir,
        arms=R_SANITY_ARMS,
        family="R",
        model=args.model or spec["model"],
        workers=args.workers,
        max_steps=args.max_steps,
        limit=None,
        cases_filter=cases,
        api_base_url=args.api_base_url,
        api_style=args.api_style,
        memory_max=args.memory_max,
        temperature=spec["temperature"],
        top_p=spec["top_p"],
        top_k=spec["top_k"],
        seed=args.seed,
        system_suffix=spec["system_suffix"],
        schedule_seed=args.schedule_seed,
    )
    rep = evaluate_r_sanity(args.profile, out_r_dir, cases)
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "r_sanity_summary.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n=== R-SANITY GATE SUMMARY (12 ROLLOUTS) ===", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return rep


def run_phase_main(args: argparse.Namespace, spec: dict[str, Any], profile_dir: Path) -> None:
    inst_dir = Path(args.instances_dir)
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    if args.skip_roos:
        fams = [f for f in fams if f != "R_oos"]
    for fam in fams:
        arms = OOS_ARMS if fam == "R_oos" else MAIN_ARMS
        run_rq2(
            inst_dir,
            profile_dir / fam,
            arms=arms,
            family=fam,
            model=args.model or spec["model"],
            workers=args.workers,
            max_steps=args.max_steps,
            limit=None,
            cases_filter=None,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            memory_max=args.memory_max,
            temperature=spec["temperature"],
            top_p=spec["top_p"],
            top_k=spec["top_k"],
            seed=args.seed,
            system_suffix=spec["system_suffix"],
            schedule_seed=args.schedule_seed,
        )


def run_phase_anchor_smoke(args: argparse.Namespace, spec: dict[str, Any], profile_dir: Path) -> dict[str, Any]:
    inst_dir = Path(args.instances_dir)
    manifest = json.loads((inst_dir / "manifest.json").read_text(encoding="utf-8"))
    fams = [f.strip() for f in args.families.split(",") if f.strip() in MAIN_FAMILIES]
    cases_by_fam = select_anchor_smoke_cases(manifest, families=fams)
    smoke_root = profile_dir / "anchor_smoke"
    for fam, cids in cases_by_fam.items():
        run_rq2(
            inst_dir,
            smoke_root / fam,
            arms=ANCHOR_SMOKE_ARMS,
            family=fam,
            model=args.model or spec["model"],
            workers=args.workers,
            max_steps=args.max_steps,
            limit=None,
            cases_filter=cids,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            memory_max=args.memory_max,
            temperature=spec["temperature"],
            top_p=spec["top_p"],
            top_k=spec["top_k"],
            seed=args.seed,
            system_suffix=spec["system_suffix"],
            schedule_seed=args.schedule_seed,
        )
    rep = summarize_anchor_smoke(args.profile, inst_dir, profile_dir, reanalyze=False)
    print("\n=== ANCHOR SMOKE SUMMARY (OUTSIDE G1-G5) ===", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return rep


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Resumable Stage-3/4 RQ2 Pilot-Retry & Model-2 Acceptance Runner")
    ap.add_argument("--profile", required=True, choices=sorted(MODEL_PROFILES))
    ap.add_argument("--phase", default="main", choices=["accept-smoke", "r-sanity", "main", "anchor-smoke", "all"])
    ap.add_argument("--instances-dir", default=str(REPO_ROOT / "benchmarks/rq2_rns_pilot_retry"))
    ap.add_argument("--accept-instances-dir", default=str(REPO_ROOT / "benchmarks/rq2_rns_pilot"))
    ap.add_argument("--out-root", default=str(REPO_ROOT / "runs/rq2_pilot_retry"))
    ap.add_argument("--families", default="R,N,S", help="Comma-separated families for --phase main (e.g. R,S or R,N,S,R_oos)")
    ap.add_argument("--skip-roos", action="store_true", help="Skip R_oos in --phase main")
    ap.add_argument(
        "--n-override-root",
        default=None,
        help="Optional root containing locked Family N records (e.g. runs/rq2_pilot_retry) for combined 3-family gates",
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--memory-max", default="4G")
    ap.add_argument("--seed", type=int, default=8100)
    ap.add_argument("--schedule-seed", type=int, default=20261214)
    ap.add_argument("--model", default=None, help="Optional served model-name override")
    ap.add_argument("--api-base-url", default="http://127.0.0.1:18000/v1/chat/completions")
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument("--combine-profiles", default=None, help="Comma-separated profiles for combined 2-model G1-G5 gates")
    ap.add_argument("--analyze-only", action="store_true", help="Skip rollouts and recompute gates & diagnostics")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    spec = MODEL_PROFILES[args.profile]
    out_root = Path(args.out_root)
    profile_dir = out_root / args.profile
    inst_dir = Path(args.instances_dir)
    n_override_root = Path(args.n_override_root) if args.n_override_root else None

    if not args.analyze_only:
        if args.phase in ("accept-smoke", "all"):
            run_phase_accept_smoke(args, spec, profile_dir)
        if args.phase == "r-sanity":
            rep_rs = run_phase_r_sanity(args, spec, profile_dir)
            if not rep_rs["r_sanity_pass"]:
                print(
                    f"R-SANITY FAILED: a7_invoke_rate={rep_rs['a7_invoke_rate']:.4f} < 0.75",
                    file=sys.stderr,
                    flush=True,
                )
                sys.exit(2)
            return
        if args.phase in ("main", "all"):
            run_phase_main(args, spec, profile_dir)
        if args.phase in ("anchor-smoke", "all"):
            run_phase_anchor_smoke(args, spec, profile_dir)

    if args.analyze_only and args.phase in ("accept-smoke", "all") and (profile_dir / "accept_smoke").exists():
        accept_dir = Path(args.accept_instances_dir)
        manifest = json.loads((accept_dir / "manifest.json").read_text(encoding="utf-8"))
        cases_by_fam = select_accept_smoke_cases(manifest)
        rep = evaluate_accept_smoke(profile_dir / "accept_smoke", cases_by_fam, wall_seconds=None, workers=args.workers)
        (profile_dir / "accept_smoke_summary.json").write_text(
            json.dumps({"profile": args.profile, "accept_instances_dir": str(accept_dir), **rep}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("\n=== ACCEPTANCE SMOKE SUMMARY (ANALYZE-ONLY) ===", flush=True)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)

    if args.analyze_only and args.phase == "r-sanity" and (profile_dir / "r_sanity" / "R").exists():
        manifest = json.loads((inst_dir / "manifest.json").read_text(encoding="utf-8"))
        cases = select_r_sanity_cases(manifest)
        analyze_rq2(inst_dir, profile_dir / "r_sanity" / "R", R_SANITY_ARMS, family="R")
        rep_rs = evaluate_r_sanity(args.profile, profile_dir / "r_sanity" / "R", cases)
        (profile_dir / "r_sanity_summary.json").write_text(
            json.dumps(rep_rs, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("\n=== R-SANITY GATE SUMMARY (ANALYZE-ONLY) ===", flush=True)
        print(json.dumps(rep_rs, indent=2, ensure_ascii=False), flush=True)
        if not rep_rs["r_sanity_pass"]:
            sys.exit(2)
        return

    if args.analyze_only or args.phase in ("main", "all"):
        if args.combine_profiles:
            profiles_to_eval = [p.strip() for p in args.combine_profiles.split(",") if p.strip()]
        else:
            profiles_to_eval = sorted(
                p for p in MODEL_PROFILES if (out_root / p).is_dir() and any((out_root / p / f).exists() for f in MAIN_FAMILIES)
            )
            if args.profile not in profiles_to_eval and profile_dir.exists():
                profiles_to_eval.append(args.profile)

        records_by_profile: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
        for p in profiles_to_eval:
            summary, fam_recs = summarize_profile_main(
                p,
                inst_dir,
                out_root / p,
                reanalyze=args.analyze_only or (p != args.profile),
                n_override_root=n_override_root,
            )
            records_by_profile[p] = fam_recs
            if p == args.profile:
                print(f"\n=== PILOT RETRY SUMMARY ({p}) ===", flush=True)
                print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
            if (out_root / p / "anchor_smoke").exists():
                summarize_anchor_smoke(p, inst_dir, out_root / p, reanalyze=args.analyze_only)

        if len(profiles_to_eval) >= 2:
            combined = summarize_combined_gates(
                out_root,
                profiles_to_eval,
                records_by_profile,
                n_override_root=n_override_root,
            )
            print("\n=== COMBINED MULTI-MODEL PILOT GATES ===", flush=True)
            print(json.dumps(combined, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

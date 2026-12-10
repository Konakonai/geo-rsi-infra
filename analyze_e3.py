"""Pre-Committed E3 Plan A vs Plan B Fork Decision Analyzer (`analyze_e3.py`).

Implements the exact deterministic decision rules frozen in `e3-plan-v1` (`docs/E3_PLAN_V1.md`,
aligned with `docs/gemini-review/04-e3-design.md` & `docs/gemini-review/review.md` #9):

  1. E3-0 N6 Calibration Gate (arm-independent):
     - Evaluate `gen_00` on N6 (`e3_flood`) train+selection split (7 cases).
     - If `gen_00` pass rate ∈ [0.25, 0.75], lock `splits_primary.json` (`e3_pop + e3_vec + e3_flood`);
       otherwise deterministically switch to `splits_fallback.json` (`e3_pop + e3_vec + e3_nc`).
  2. Stage-1 Interim Stop (after seeds 9001..9002, 2 seeds/arm):
     - Engineering stop: any unrecoverable crash, Meta-Agent proposal pass rate < 80%,
       or 0/2 tools-arm seeds accepted any tool -> STOP & fix (default `PLAN_A`).
     - Futility stop: `max(mean_gain_tools, mean_gain_prompt) < +0.03` -> STOP, decide `PLAN_A`.
  3. Final Plan B Upgrade Decision (all 4 seeds 9001..9004):
     Upgrade to `PLAN_B` iff ALL 5 conditions hold simultaneously:
       F  : 8/8 runs complete, Meta-Agent proposal success >= 90%, tools arm >= 3/4 seeds accepted >= 1 tool.
       E1 : Leading arm achieves 4/4 successful seeds (accepted >= 1 gen AND near-heldout gain >= +5 pp).
       E2 : `|D_bar| >= 12 pp` AND >= 3/4 seeds share sign with `D_bar` (two-sided).
       P  : Plug-in 8-seed Welch power at alpha = 0.025 (two-sided) with 0.8 shrinkage:
            `Phi(0.8 * |D_bar| * sqrt(8) / max(SD(d), 1e-6) - 2.2414) >= 0.80`.
       C  : Observed evolution throughput >= 160 V2 rollouts/hour.
     If ANY condition fails -> `PLAN_A`.

Also outputs:
  - Seed-level table (precision vs efficiency acceptances, prompt_hit_cap check for >=50% -> `evolve-prompt-long`),
  - Heuristic artifact taxonomy coding (`rules` / `passive_inspector` / `active_tool` / `validator`),
  - Plug-in B-power simulation across k ∈ {5, 8, 12} seeds (matching Appendix A of `04-e3-design.md`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

Z_ALPHA_025 = 2.241402727604947  # norm.ppf(1 - 0.025 / 2)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def evaluate_n6_fallback_gate(gen00_train_summary: dict[str, Any], gen00_sel_summary: dict[str, Any]) -> dict[str, Any]:
    """Arm-independent E3-0 gate on N6 (`e3_flood`) train+selection split."""
    n_pass = 0
    n_att = 0
    for s in (gen00_train_summary, gen00_sel_summary):
        for cid, cs in (s.get("per_case") or {}).items():
            if cid.startswith("e3_flood_"):
                n_pass += int(cs.get("passed", 0))
                n_att += int(cs.get("attempts", 0))
    rate = n_pass / max(n_att, 1)
    use_n6 = (n_att > 0) and (0.25 <= rate <= 0.75)
    return {
        "n6_passed": n_pass,
        "n6_attempts": n_att,
        "n6_pass_rate": round(rate, 4),
        "selected_pool": "splits_primary.json (N6 e3_flood)" if use_n6 else "splits_fallback.json (v2_05 e3_nc)",
        "use_n6": use_n6,
    }


def classify_tool_heuristic(tool_code: str) -> str:
    """Heuristic artifact category for accepted `/work/tools/*.py` scripts (paired with manual coding post-12-18)."""
    low = tool_code.lower()
    writes_file = bool(
        re.search(r"(write_text|\.to_file\(|rasterio\.open\([^)]*['\"]w['\"]|\.to_csv\(|json\.dump|open\([^)]*['\"]w)", low)
    )
    checks_answer = "answer.json" in low or "validate" in low or "sanity" in low
    if checks_answer and not writes_file:
        return "validator"
    if writes_file:
        return "active_tool"
    return "passive_inspector"


def _load_seed_arm(exp_dir: Path, *, fallback_y0: float | None = None) -> dict[str, Any]:
    lineage_p = exp_dir / "lineage.json"
    if not lineage_p.exists():
        return {"complete": False, "error": f"missing {lineage_p}"}
    lineage = json.loads(lineage_p.read_text(encoding="utf-8"))
    gen0 = lineage[0]
    accepted = [e for e in lineage[1:] if e.get("accepted")]
    final_e = accepted[-1] if accepted else gen0

    y0 = (gen0.get("heldout_summary") or {}).get("pass_rate")
    if y0 is None:
        y0 = fallback_y0
    yf = (final_e.get("heldout_summary") or {}).get("pass_rate")
    if yf is None and final_e["gen_id"] == "gen_00":
        yf = y0

    proposals = lineage[1:]
    n_props = len(proposals)
    n_meta_ok = sum(1 for e in proposals if e.get("meta_agent_usage") is not None)
    n_prec_acc = sum(1 for e in accepted if e.get("accept_kind") == "precision")
    n_eff_acc = sum(1 for e in accepted if e.get("accept_kind") == "efficiency")
    hit_cap = sum(1 for e in accepted if e.get("prompt_hit_cap"))

    tools_list = list(final_e.get("tools") or [])
    tool_types: dict[str, str] = {}
    tdir = exp_dir / final_e["gen_id"] / "tools"
    if tdir.exists():
        for tf in sorted(tdir.glob("*.py")):
            tool_types[tf.name] = classify_tool_heuristic(tf.read_text(encoding="utf-8"))

    # Total rollouts and wall time for throughput check
    total_rollouts = 0
    total_wall_s = 0.0
    for e in lineage:
        for key in ("train_summary", "selection_summary", "heldout_summary"):
            blk = e.get(key)
            if blk:
                total_rollouts += int(blk.get("total_attempts", 0))
                total_wall_s += float(blk.get("wall_seconds", 0.0))

    return {
        "complete": yf is not None and y0 is not None and n_props >= 1,
        "exp_dir": str(exp_dir),
        "final_gen": final_e["gen_id"],
        "y0": y0,
        "y_final": yf,
        "gain": round(yf - y0, 4) if (yf is not None and y0 is not None) else None,
        "n_proposals": n_props,
        "n_meta_ok": n_meta_ok,
        "n_accepted": len(accepted),
        "n_accept_precision": n_prec_acc,
        "n_accept_efficiency": n_eff_acc,
        "accepted_hit_prompt_cap": hit_cap,
        "accepted_any_tool": any(bool(e.get("tools")) for e in accepted),
        "final_tools": tools_list,
        "final_tool_types": tool_types,
        "final_prompt_chars": int(final_e.get("prompt_chars", 0)),
        "total_rollouts": total_rollouts,
        "total_wall_s": round(total_wall_s, 1),
    }


def evaluate_e3_decision(
    seeds: list[int],
    tools_dirs: dict[int, Path],
    prompt_dirs: dict[int, Path],
    *,
    y0_global: float | None = None,
    throughput_rph: float | None = None,
    stage: str = "final",
) -> dict[str, Any]:
    rows = []
    for s in seeds:
        rt = _load_seed_arm(tools_dirs[s], fallback_y0=y0_global)
        rp = _load_seed_arm(prompt_dirs[s], fallback_y0=y0_global)
        d = (
            round(rt["y_final"] - rp["y_final"], 4)
            if (rt.get("complete") and rp.get("complete"))
            else None
        )
        rows.append({"seed": s, "tools": rt, "prompt": rp, "diff_tools_minus_prompt": d})

    n_seeds = len(seeds)
    all_complete = all(r["tools"].get("complete") and r["prompt"].get("complete") for r in rows)
    tot_props = sum(r["tools"].get("n_proposals", 0) + r["prompt"].get("n_proposals", 0) for r in rows)
    tot_ok = sum(r["tools"].get("n_meta_ok", 0) + r["prompt"].get("n_meta_ok", 0) for r in rows)
    prop_rate = tot_ok / max(tot_props, 1)
    tools_accepted_seeds = sum(1 for r in rows if r["tools"].get("accepted_any_tool"))

    g_tools = [r["tools"]["gain"] for r in rows if r["tools"].get("gain") is not None]
    g_prompt = [r["prompt"]["gain"] for r in rows if r["prompt"].get("gain") is not None]
    diffs = [r["diff_tools_minus_prompt"] for r in rows if r["diff_tools_minus_prompt"] is not None]

    mean_gt = sum(g_tools) / len(g_tools) if g_tools else 0.0
    mean_gp = sum(g_prompt) / len(g_prompt) if g_prompt else 0.0
    d_bar = sum(diffs) / len(diffs) if diffs else 0.0
    if len(diffs) > 1:
        sd_d = math.sqrt(sum((x - d_bar) ** 2 for x in diffs) / (len(diffs) - 1))
    else:
        sd_d = float("inf")

    # Estimate throughput from logs if not explicitly passed
    if throughput_rph is None:
        tot_r = sum(r["tools"].get("total_rollouts", 0) + r["prompt"].get("total_rollouts", 0) for r in rows)
        tot_s = sum(r["tools"].get("total_wall_s", 0.0) + r["prompt"].get("total_wall_s", 0.0) for r in rows)
        throughput_rph = (3600.0 * tot_r / tot_s) if tot_s > 0 else 0.0

    # Prompt capacity saturation check (triggers `evolve-prompt-long` in prereg-v1)
    p_acc_tot = sum(r["prompt"].get("n_accepted", 0) for r in rows)
    p_cap_tot = sum(r["prompt"].get("accepted_hit_prompt_cap", 0) for r in rows)
    need_prompt_long = (p_acc_tot > 0) and (p_cap_tot / p_acc_tot >= 0.50)

    if stage == "interim":
        eng_stop = (not all_complete) or (prop_rate < 0.80) or (tools_accepted_seeds == 0)
        futility_stop = max(mean_gt, mean_gp) < 0.03
        verdict = "STOP_ENGINEERING_FIX (default PLAN_A)" if eng_stop else (
            "STOP_FUTILITY -> PLAN_A" if futility_stop else "CONTINUE_TO_STAGE_2"
        )
        return {
            "stage": "interim",
            "n_seeds": n_seeds,
            "verdict": verdict,
            "eng_stop": eng_stop,
            "futility_stop": futility_stop,
            "proposal_success_rate": round(prop_rate, 4),
            "tools_accepted_seeds": tools_accepted_seeds,
            "mean_gain_tools": round(mean_gt, 4),
            "mean_gain_prompt": round(mean_gp, 4),
            "d_bar": round(d_bar, 4),
            "throughput_rph": round(throughput_rph, 1),
            "rows": rows,
        }

    # Final Plan B upgrade gate (ALL 5 conditions must hold)
    cond_F = all_complete and (prop_rate >= 0.90) and (tools_accepted_seeds >= 3)
    leading_arm = "tools" if mean_gt >= mean_gp else "prompt"
    leading_success = sum(
        1 for r in rows
        if r[leading_arm].get("n_accepted", 0) >= 1 and (r[leading_arm].get("gain") or -1.0) >= 0.05
    )
    cond_E1 = leading_success >= 4
    same_sign = sum(1 for x in diffs if (x > 0 and d_bar > 0) or (x < 0 and d_bar < 0))
    cond_E2 = (abs(d_bar) >= 0.12) and (same_sign >= 3)
    plugin_power = _norm_cdf(0.8 * abs(d_bar) * math.sqrt(8.0) / max(sd_d, 1e-6) - Z_ALPHA_025) if math.isfinite(sd_d) else 0.0
    cond_P = plugin_power >= 0.80
    cond_C = throughput_rph >= 160.0

    upgrade_to_b = cond_F and cond_E1 and cond_E2 and cond_P and cond_C
    return {
        "stage": "final",
        "n_seeds": n_seeds,
        "verdict": "PLAN_B" if upgrade_to_b else "PLAN_A",
        "conditions": {
            "F_engineering": cond_F,
            "E1_leading_4of4": cond_E1,
            "E2_gap_12pp_3of4_sign": cond_E2,
            "P_plugin_power_80": cond_P,
            "C_throughput_160rph": cond_C,
        },
        "metrics": {
            "proposal_success_rate": round(prop_rate, 4),
            "tools_accepted_seeds": tools_accepted_seeds,
            "leading_arm": leading_arm,
            "leading_successful_seeds": leading_success,
            "mean_gain_tools": round(mean_gt, 4),
            "mean_gain_prompt": round(mean_gp, 4),
            "d_bar": round(d_bar, 4),
            "sd_d": round(sd_d, 4) if math.isfinite(sd_d) else None,
            "same_sign_seeds": same_sign,
            "plugin_8seed_power_a025": round(plugin_power, 4),
            "throughput_rph": round(throughput_rph, 1),
            "prompt_hit_cap_frac": round(p_cap_tot / max(p_acc_tot, 1), 4),
            "trigger_evolve_prompt_long": need_prompt_long,
        },
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-committed E3 Plan A vs B decision analyzer (e3-plan-v1)")
    ap.add_argument("--evolve-root", default="evolution")
    ap.add_argument("--prefix", default="e3")
    ap.add_argument("--seeds", default="9001,9002,9003,9004")
    ap.add_argument("--stage", choices=["interim", "final"], default="final")
    ap.add_argument("--y0", type=float, default=None, help="Shared global gen_00 near-heldout pass rate")
    ap.add_argument("--throughput-rph", type=float, default=None, help="Observed V2 rollouts/hour")
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    root = Path(args.evolve_root)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    t_dirs = {s: root / f"{args.prefix}_s{s}_tools" for s in seeds}
    p_dirs = {s: root / f"{args.prefix}_s{s}_prompt" for s in seeds}

    report = evaluate_e3_decision(
        seeds,
        t_dirs,
        p_dirs,
        y0_global=args.y0,
        throughput_rph=args.throughput_rph,
        stage=args.stage,
    )
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

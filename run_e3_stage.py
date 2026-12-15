"""Orchestrate E3 Conservative Plan A vs Plan B Fork (`e3-plan-v1`).

Follows `docs/E3_PLAN_V1.md` verbatim:
  - Evaluates shared global `gen_00` baseline ONCE on `near_heldout` (18 x 4 = 72)
    and `far_heldout` (6 x 4 = 24).
  - For each seed in Stage 1 (`9001, 9002`) or Stage 2 (`9003, 9004`):
      1. Runs `evolve-tools` (`evolution/e3_s{seed}_tools`, 5 rounds, max_steps=40, T=0.2)
         using the shared `gen_00/heldout` so gen_00 held-out is never re-billed.
      2. Runs `evolve-prompt` (`evolution/e3_s{seed}_prompt`, 5 rounds) with
         `--gen00-from evolution/e3_s{seed}_tools/gen_00` so both arms see the
         EXACT same Round-1 failure digest and paired selection baseline.
      3. Evaluates each arm's final accepted snapshot (if != gen_00) on the 6
         read-only `far_heldout` burned singletons (6 x 2 = 12).
  - Computes honest uncached throughput (V2 rollouts/hour) and runs `analyze_e3.py`
    for the Stage-1 interim stop gate or Stage-2 final Plan A vs Plan B verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from analyze_e3 import evaluate_e3_decision  # noqa: E402
from evolve import (  # noqa: E402
    EVOLVE_ROOT,
    HarnessGenome,
    TaskSpec,
    check_llm_endpoint_health,
    evaluate_genome_on_cases,
    load_registry_from_dir,
    run_evolution,
)

FAR_HELDOUT_SPECS: list[tuple[str, str]] = [
    ("v2_hard8", "v2_02_multisensor_ls_s2"),
    ("v2_hard8", "v2_03_directed_drive_oneway"),
    ("v2_hard8", "v2_07_gtfs_full_freq_exc"),
    ("week2_proto15", "p05_t2t3_ber_ndvi_buf"),
    ("week2_proto15", "p08_t4_walk15_vienna"),
    ("week2_proto15", "p09_t4_walk10_vienna"),
]


def load_far_heldout_registry() -> tuple[dict[str, TaskSpec], list[str]]:
    reg: dict[str, TaskSpec] = {}
    names: list[str] = []
    for suite, cname in FAR_HELDOUT_SPECS:
        cdir = REPO_ROOT / "benchmarks" / suite / cname
        if not (cdir / "input" / "prompt.md").exists():
            raise FileNotFoundError(f"Missing far-heldout case: {cdir}")
        reg[cname] = TaskSpec(
            name=cname,
            family=suite,
            split="far_heldout",
            instance_dir=cdir,
            prompt_path=cdir / "input" / "prompt.md",
            input_data_dir=cdir / "input" / "data",
        )
        names.append(cname)
    return reg, names


def load_genome(gen_dir: Path) -> HarnessGenome:
    meta = json.loads((gen_dir / "genome.json").read_text(encoding="utf-8"))
    tools: dict[str, str] = {}
    tdir = gen_dir / "tools"
    if tdir.exists():
        for tf in sorted(tdir.glob("*.py")):
            tools[tf.name] = tf.read_text(encoding="utf-8")
    return HarnessGenome(
        gen_id=str(meta["gen_id"]),
        parent_id=meta.get("parent_id"),
        prompt_rules=str(meta.get("prompt_rules") or ""),
        tools=tools,
        rationale=str(meta.get("rationale") or ""),
    )


def count_result_files(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for _ in root.rglob("result.json"))


def is_arm_complete(exp_dir: Path, rounds: int) -> bool:
    lp = exp_dir / "lineage.json"
    if not lp.exists():
        return False
    lineage = json.loads(lp.read_text(encoding="utf-8"))
    if len(lineage) < rounds + 1:
        return False
    accepted = [e for e in lineage[1:] if e.get("accepted")]
    final_e = accepted[-1] if accepted else lineage[0]
    return final_e.get("heldout_summary") is not None


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E3 Stage 1 or Stage 2 paired evolution (e3-plan-v1)")
    ap.add_argument("--splits", required=True, help="Path to splits_primary.json or splits_fallback.json")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--seeds", default=None, help="Override comma-separated seeds (default: 9001,9002 for stage 1; 9003,9004 for stage 2)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--api-base-url", default="http://127.0.0.1:18000/v1/chat/completions")
    ap.add_argument("--api-style", default="vllm")
    ap.add_argument("--se-mult", type=float, default=1.0, help="Selection acceptance gate multiplier (e.g., 1.0, 1.645, 1.96)")
    ap.add_argument("--disable-efficiency-tiebreak", action="store_true", help="Disable Gate 3 efficiency tie-breaker")
    ap.add_argument("--same-city-heldout-cases", default=None, help="Optional comma-separated same-city blind held-out cases")
    ap.add_argument("--no-health-check", action="store_true", help="Skip pre-round /v1/models health checks")
    ap.add_argument("--max-infra-retries", type=int, default=2, help="Per-attempt retries on transport_error / zero-turn api_error")
    args = ap.parse_args()

    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    train_cases: list[str] = list(splits["train"])
    sel_cases: list[str] = list(splits["selection"])
    near_ho_cases: list[str] = list(splits["near_heldout"])
    same_city_ho_cases: list[str] | None = (
        [c.strip() for c in args.same_city_heldout_cases.split(",") if c.strip()]
        if args.same_city_heldout_cases
        else (list(splits["same_city_heldout"]) if splits.get("same_city_heldout") else None)
    )
    do_health_check = not args.no_health_check
    cases_dir = REPO_ROOT / "benchmarks" / "e3_pool"
    e3_reg = load_registry_from_dir(cases_dir)
    far_reg, far_cases = load_far_heldout_registry()

    if args.seeds:
        stage_seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    else:
        stage_seeds = [9001, 9002] if args.stage == 1 else [9003, 9004]

    print(f"=== E3 STAGE {args.stage} | pool={splits['pool_mode']} | seeds={stage_seeds} | workers={args.workers} ===", flush=True)
    if do_health_check:
        h = check_llm_endpoint_health(args.api_base_url, model=args.model)
        print(f"  [health pre-stage] {h['models_url']} HTTP {h['status_code']} (model_present={h['model_present']})", flush=True)

    # Track exact uncached rollouts and active GPU wall time for honest Condition C throughput
    new_rollouts_total = 0
    active_wall_s = 0.0

    # 1. Shared global gen_00 baseline: near_heldout (18 x 4 = 72) + far_heldout (6 x 4 = 24)
    g0_root = EVOLVE_ROOT / "e3_global_gen00"
    g0_root.mkdir(parents=True, exist_ok=True)
    gen0 = HarnessGenome(gen_id="gen_00", parent_id=None)
    gen0.save(g0_root)

    for label, sub, clist, reg_use in (
        ("GLOBAL gen_00 NEAR-HELDOUT (18x4=72)", "heldout", near_ho_cases, e3_reg),
        ("GLOBAL gen_00 FAR-HELDOUT (6x4=24)", "far_heldout", far_cases, far_reg),
    ):
        eval_d = g0_root / sub
        before = count_result_files(eval_d)
        t0 = time.time()
        print(f"\n--- {label} ---", flush=True)
        sm = evaluate_genome_on_cases(
            gen0,
            clist,
            eval_d,
            attempts_per_case=4,
            workers=args.workers,
            model=args.model,
            max_steps=40,
            thinking_budget=6144,
            max_tokens=12288,
            temperature=0.2,
            seed=9000,
            api_base_url=args.api_base_url,
            api_style=args.api_style,
            task_registry=reg_use,
            pre_check_health=do_health_check,
            max_infra_retries=args.max_infra_retries,
        )
        dt = time.time() - t0
        after = count_result_files(eval_d)
        if after > before:
            new_rollouts_total += (after - before)
            active_wall_s += dt
        print(
            f"  => {label}: {sm['total_passed']}/{sm['total_attempts']} ({sm['pass_rate']*100:.1f}%) "
            f"| new={after-before} in {dt:.1f}s",
            flush=True,
        )

    g0_near_sum = json.loads((g0_root / "heldout" / "summary.json").read_text(encoding="utf-8"))
    g0_far_sum = json.loads((g0_root / "far_heldout" / "summary.json").read_text(encoding="utf-8"))
    y0_global = float(g0_near_sum["pass_rate"])

    # 2. Paired seed runs: evolve-tools first, then evolve-prompt copying its exact gen_00
    for seed in stage_seeds:
        t_exp = f"e3_s{seed}_tools"
        p_exp = f"e3_s{seed}_prompt"
        t_dir = EVOLVE_ROOT / t_exp
        p_dir = EVOLVE_ROOT / p_exp

        # Pre-seed gen_00/heldout from global baseline so gen_00 heldout is reused (0 wasted rollouts)
        if not is_arm_complete(t_dir, args.rounds):
            t_g0_ho = t_dir / "gen_00" / "heldout"
            if not t_g0_ho.exists():
                t_g0_ho.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(g0_root / "heldout", t_g0_ho)
            before = count_result_files(t_dir)
            t0 = time.time()
            print(f"\n==================== SEED {seed} | ARM: evolve-tools ====================", flush=True)
            run_evolution(
                t_exp,
                mode="tools",
                rounds=args.rounds,
                cases_dir=cases_dir,
                train_cases=train_cases,
                selection_cases=sel_cases,
                heldout_cases=near_ho_cases,
                same_city_heldout_cases=same_city_ho_cases,
                train_attempts=2,
                selection_attempts=2,
                heldout_attempts=2,
                se_mult=args.se_mult,
                disable_efficiency_tiebreak=args.disable_efficiency_tiebreak,
                workers=args.workers,
                model=args.model,
                max_steps=40,
                thinking_budget=6144,
                max_tokens=12288,
                temperature=0.2,
                seed=seed,
                api_base_url=args.api_base_url,
                api_style=args.api_style,
                health_check=do_health_check,
                max_infra_retries=args.max_infra_retries,
            )
            dt = time.time() - t0
            after = count_result_files(t_dir)
            if after > before:
                new_rollouts_total += (after - before)
                active_wall_s += dt
        else:
            print(f"[SKIP] {t_exp} already complete.", flush=True)

        if not is_arm_complete(p_dir, args.rounds):
            before = count_result_files(p_dir)
            t0 = time.time()
            print(f"\n==================== SEED {seed} | ARM: evolve-prompt (paired gen_00) ====================", flush=True)
            run_evolution(
                p_exp,
                mode="prompt",
                rounds=args.rounds,
                cases_dir=cases_dir,
                train_cases=train_cases,
                selection_cases=sel_cases,
                heldout_cases=near_ho_cases,
                same_city_heldout_cases=same_city_ho_cases,
                train_attempts=2,
                selection_attempts=2,
                heldout_attempts=2,
                se_mult=args.se_mult,
                disable_efficiency_tiebreak=args.disable_efficiency_tiebreak,
                workers=args.workers,
                model=args.model,
                max_steps=40,
                thinking_budget=6144,
                max_tokens=12288,
                temperature=0.2,
                seed=seed,
                gen00_from=t_dir / "gen_00",
                api_base_url=args.api_base_url,
                api_style=args.api_style,
                health_check=do_health_check,
                max_infra_retries=args.max_infra_retries,
            )
            dt = time.time() - t0
            after = count_result_files(p_dir)
            if after > before:
                new_rollouts_total += (after - before)
                active_wall_s += dt
        else:
            print(f"[SKIP] {p_exp} already complete.", flush=True)

        # Evaluate final snapshot on 6 far-transfer singletons (6 x 2 = 12, skipped if final == gen_00)
        for arm_dir in (t_dir, p_dir):
            lineage = json.loads((arm_dir / "lineage.json").read_text(encoding="utf-8"))
            acc = [e for e in lineage[1:] if e.get("accepted")]
            if not acc:
                continue
            final_gid = acc[-1]["gen_id"]
            f_dir = arm_dir / final_gid / "far_heldout"
            if (f_dir / "summary.json").exists():
                continue
            g = load_genome(arm_dir / final_gid)
            before = count_result_files(f_dir)
            t0 = time.time()
            print(f"\n--- Far-transfer eval: {arm_dir.name}/{final_gid} (6x2=12) ---", flush=True)
            fsm = evaluate_genome_on_cases(
                g,
                far_cases,
                f_dir,
                attempts_per_case=2,
                workers=min(args.workers, 6),
                model=args.model,
                max_steps=40,
                thinking_budget=6144,
                max_tokens=12288,
                temperature=0.2,
                seed=seed,
                api_base_url=args.api_base_url,
                api_style=args.api_style,
                task_registry=far_reg,
                pre_check_health=do_health_check,
                max_infra_retries=args.max_infra_retries,
            )
            dt = time.time() - t0
            after = count_result_files(f_dir)
            if after > before:
                new_rollouts_total += (after - before)
                active_wall_s += dt
            print(
                f"  => Far-transfer {arm_dir.name}/{final_gid}: "
                f"{fsm['total_passed']}/{fsm['total_attempts']} ({fsm['pass_rate']*100:.1f}%) "
                f"(gen_00 far={g0_far_sum['pass_rate']*100:.1f}%)",
                flush=True,
            )

    # 3. Run pre-committed decision gate (interim for Stage 1, final for Stage 2 across all 4 seeds)
    eval_seeds = [9001, 9002] if args.stage == 1 else [9001, 9002, 9003, 9004]
    t_dirs = {s: EVOLVE_ROOT / f"e3_s{s}_tools" for s in eval_seeds}
    p_dirs = {s: EVOLVE_ROOT / f"e3_s{s}_prompt" for s in eval_seeds}
    obs_rph = (3600.0 * new_rollouts_total / active_wall_s) if active_wall_s > 0 else None

    rep = evaluate_e3_decision(
        eval_seeds,
        t_dirs,
        p_dirs,
        y0_global=y0_global,
        throughput_rph=obs_rph,
        stage="interim" if args.stage == 1 else "final",
    )
    rep["pool_mode"] = splits["pool_mode"]
    rep["global_gen00_near_pass_rate"] = y0_global
    rep["global_gen00_far_pass_rate"] = float(g0_far_sum["pass_rate"])
    rep["new_rollouts_executed"] = new_rollouts_total
    rep["active_wall_seconds"] = round(active_wall_s, 1)

    out_p = EVOLVE_ROOT / f"e3_stage{args.stage}_report.json"
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n==================== E3 STAGE {args.stage} DECISION REPORT ====================", flush=True)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Phase-3 Result Archiver & Publication Markdown Analyzer (`analyze_phase3.py`).

Generates compact, reproducible result archives under `results/` and formatted
Markdown tables for:
  1. RQ2 5-arm within-instance paired mechanism test (`rq2_runner.py` outputs)
     including exact McNemar p-values, 10k paired bootstrap CIs, mediation
     metrics, city x stratum splits, and pre-registered stopping-rule verdict.
  2. Multi-model benchmark & Week-2 saturation pre-check (`eval_models.py` outputs)
     with transfer-tier, family, and five-state diagnostic breakdowns.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def format_rq2_markdown(analysis: dict[str, Any], records: list[dict[str, Any]], config: dict[str, Any]) -> str:
    lines: list[str] = []
    model = config.get("model", "unknown")
    n_inst = config.get("n_instances", 0)
    sha = str(config.get("manifest_sha256", ""))[:12]
    lines.append(f"### RQ2 5-Arm Within-Instance Paired Mechanism Test (`{model}`, N={n_inst} × 5 = {n_inst*5} runs)")
    lines.append("")
    lines.append(f"- **Manifest SHA-256**: `{sha}` | **Cities**: Vienna, Berlin, Helsinki, Melbourne (20 each)")
    lines.append("- **Primary pre-registered contrast**: `a4_tool - a2_rules` (exact McNemar two-sided `α = 0.015`, Holm/fallback)")
    lines.append("")

    arms = ["a1_none", "a2_rules", "a3_rules_notrunc", "a4_tool", "a5_rules_tool"]
    lines.append("#### 1. Overall 5-Arm Results & Mediation Metrics (N = 80 paired instances)")
    lines.append("")
    lines.append("| Arm | Pass (n/80) | Native PB05 (n/40) | Metamorphic (n/40) | `obs_in_ctx` | `self_trunc` | `used_fact` | Avg Turns | Cost (¥) | `trap_no_offset` | `trap_prior_mem` | `near_miss` | `unmatched` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    overall = analysis.get("overall", {})
    by_stratum = analysis.get("by_stratum", {})
    nat_arms = by_stratum.get("native_pb05", {})
    prb_arms = by_stratum.get("metamorphic_probe", {})
    for arm in arms:
        o = overall.get(arm, {})
        na = nat_arms.get(arm, {})
        pr = prb_arms.get(arm, {})
        lbls = o.get("labels", {})
        lines.append(
            f"| `{arm}` | **{o.get('passed', 0)}/{o.get('n', 0)} ({_pct(o.get('pass_rate', 0.0))})** "
            f"| {na.get('passed', 0)}/{na.get('n', 0)} ({_pct(na.get('pass_rate', 0.0))}) "
            f"| {pr.get('passed', 0)}/{pr.get('n', 0)} ({_pct(pr.get('pass_rate', 0.0))}) "
            f"| {_pct(o.get('obs_rate', 0.0))} "
            f"| {_pct(o.get('self_trunc_rate', 0.0))} "
            f"| {_pct(o.get('used_fact_rate', 0.0))} "
            f"| {o.get('avg_turns', 0.0):.2f} "
            f"| ¥{o.get('total_cost_rmb', 0.0):.2f} "
            f"| {lbls.get('trap_no_offset', 0)} "
            f"| {lbls.get('trap_prior_memorization', 0)} "
            f"| {lbls.get('near_miss', 0)} "
            f"| {lbls.get('unmatched', 0)} |"
        )
    lines.append("")

    lines.append("#### 2. Paired Contrasts (Exact McNemar + 10,000-Resample Paired Bootstrap 95% CI)")
    lines.append("")
    lines.append("| Contrast | Stratum | Δ Pass Rate | 95% Bootstrap CI | Discordant (b: A-only, c: B-only) | Exact McNemar p |")
    lines.append("|---|---|---:|---|---:|---:|")
    for label, block in [
        ("Overall (N=80)", analysis.get("paired_contrasts", {})),
        ("Native PB05 (N=40)", analysis.get("paired_contrasts_native", {})),
        ("Metamorphic Probe (N=40)", analysis.get("paired_contrasts_metamorphic", {})),
    ]:
        for cname, c in block.items():
            ci = c.get("ci95", [0.0, 0.0])
            lines.append(
                f"| `{cname}` | {label} | {100.0*c.get('delta', 0.0):+.1f} pp "
                f"| [{100.0*ci[0]:+.1f}, {100.0*ci[1]:+.1f}] pp "
                f"| b={c.get('b_only_a', 0)}, c={c.get('c_only_b', 0)} "
                f"| `{c.get('mcnemar_exact_p', 1.0):.4g}` |"
            )
    lines.append("")

    # Stopping rule & fork verdict
    prim = analysis.get("paired_contrasts", {}).get("a4_tool_vs_a2_rules", {})
    delta_pp = 100.0 * prim.get("delta", 0.0)
    p_val = prim.get("mcnemar_exact_p", 1.0)
    if p_val < 0.015 and delta_pp > 0:
        verdict = f"**CONFIRMED (Tools > Rules at α = 0.015)**: `a4_tool - a2_rules = {delta_pp:+.1f} pp`, exact McNemar `p = {p_val:.4g}`."
    elif abs(delta_pp) < 5.0 and p_val >= 0.015:
        verdict = f"**STOPPING-RULE FORK TRIGGERED (|Δ| < 5 pp, p ≥ 0.015)**: `a4_tool - a2_rules = {delta_pp:+.1f} pp`, exact McNemar `p = {p_val:.4g}`. Pivot paper framing to benchmark + honest mechanism decomposition rather than claiming tool-only supremacy on T1."
    else:
        verdict = f"**INCONCLUSIVE / DIRECTIONAL (`p = {p_val:.4g}` vs α = 0.015)**: `a4_tool - a2_rules = {delta_pp:+.1f} pp`."
    lines.append(f"- **Pre-Registered Fork Verdict**: {verdict}")
    lines.append("")

    # By-city summary
    by_city = analysis.get("by_city", {})
    if by_city:
        lines.append("#### 3. 4-City Breakdown (20 paired instances per city)")
        lines.append("")
        lines.append("| City | `a1_none` | `a2_rules` | `a3_rules_notrunc` | `a4_tool` | `a5_rules_tool` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for city in sorted(by_city):
            row_cells = []
            for arm in arms:
                s = by_city[city].get(arm, {})
                row_cells.append(f"{s.get('passed', 0)}/{s.get('n', 0)} ({_pct(s.get('pass_rate', 0.0))})")
            lines.append(f"| `{city}` | " + " | ".join(row_cells) + " |")
        lines.append("")

    # Prior memorization check across metamorphic probes
    pm_by_arm = {
        arm: sum(1 for r in records if r.get("arm") == arm and r.get("label") == "trap_prior_memorization")
        for arm in arms
    }
    lines.append(f"- **Metamorphic `trap_prior_memorization` counts by arm**: `{json.dumps(pm_by_arm)}`")
    return "\n".join(lines) + "\n"


def format_eval_markdown(summary: dict[str, Any], records: list[dict[str, Any]], title: str = "Model Evaluation") -> str:
    lines: list[str] = []
    ov = summary["overall"]
    model = summary.get("model", "unknown")
    pr = ov["pass_rate"]
    gate = "PASS (< 85% non-saturated)" if pr < 0.85 else "WARNING (>= 85% saturated — harden tasks!)"
    lines.append(f"### {title}: `{model}`")
    lines.append("")
    lines.append(
        f"- **Overall**: **{ov['passed']}/{ov['n']} ({_pct(pr)})** | **Saturation Gate**: `{gate}` "
        f"| **Avg Turns**: {ov['avg_turns']:.2f} | **Avg Wall**: {ov['avg_seconds']:.1f}s"
    )
    lines.append(f"- **Diagnosis States**: `{json.dumps(ov.get('states', {}))}`")
    lines.append("")

    by_tier = summary.get("by_transfer_tier") or {}
    if by_tier and set(by_tier.keys()) != {"unknown"}:
        lines.append("| Transfer Tier | Pass | Avg Turns | States |")
        lines.append("|---|---:|---:|---|")
        for tier, s in by_tier.items():
            lines.append(
                f"| `{tier}` | {s['passed']}/{s['n']} ({_pct(s['pass_rate'])}) "
                f"| {s['avg_turns']:.1f} | `{json.dumps(s.get('states', {}))}` |"
            )
        lines.append("")

    lines.append("| Case | Family | Tier | City | Pass | Turns | Sec | Diagnosis Label |")
    lines.append("|---|---|---|---|---|---:|---:|---|")
    for r in sorted(records, key=lambda x: (x["case"], x.get("attempt", ""))):
        lines.append(
            f"| `{r['case']}` | `{r.get('family', '-')}` | `{r.get('transfer_tier', '-')}` "
            f"| `{r.get('city', '-')}` | {'✅' if r['pass'] else '❌'} "
            f"| {r.get('llm_turns', 0)} | {r.get('seconds', 0.0):.1f}s | `{r.get('label', '?')}` |"
        )
    return "\n".join(lines) + "\n"


def archive_rq2(run_dir: Path, instances_dir: Path, archive_dir: Path) -> str:
    archive_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "rq2_analysis.json", "rq2_records.json"):
        src = run_dir / fn
        if src.exists():
            shutil.copy2(src, archive_dir / fn)
    man = instances_dir / "manifest.json"
    if man.exists():
        shutil.copy2(man, archive_dir / "manifest.json")

    analysis = json.loads((run_dir / "rq2_analysis.json").read_text(encoding="utf-8"))
    records = json.loads((run_dir / "rq2_records.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    md = format_rq2_markdown(analysis, records, config)
    (archive_dir / "SUMMARY.md").write_text(md, encoding="utf-8")
    return md


def archive_eval(run_dir: Path, instances_dir: Path, archive_dir: Path, title: str) -> str:
    archive_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "summary.json", "records.json"):
        src = run_dir / fn
        if src.exists():
            shutil.copy2(src, archive_dir / fn)
    man = instances_dir / "manifest.json"
    if man.exists():
        shutil.copy2(man, archive_dir / "manifest.json")

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    records = json.loads((run_dir / "records.json").read_text(encoding="utf-8"))
    md = format_eval_markdown(summary, records, title=title)
    (archive_dir / "SUMMARY.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rq2 = sub.add_parser("rq2")
    p_rq2.add_argument("--run-dir", required=True)
    p_rq2.add_argument("--instances-dir", required=True)
    p_rq2.add_argument("--archive-dir", required=True)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--run-dir", required=True)
    p_ev.add_argument("--instances-dir", required=True)
    p_ev.add_argument("--archive-dir", required=True)
    p_ev.add_argument("--title", default="Model Evaluation")

    args = ap.parse_args()
    if args.cmd == "rq2":
        print(archive_rq2(Path(args.run_dir), Path(args.instances_dir), Path(args.archive_dir)))
    elif args.cmd == "eval":
        print(archive_eval(Path(args.run_dir), Path(args.instances_dir), Path(args.archive_dir), title=args.title))


if __name__ == "__main__":
    main()

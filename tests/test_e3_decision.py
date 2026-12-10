"""Unit tests for pre-committed E3 decision analyzer (`analyze_e3.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analyze_e3 import classify_tool_heuristic, evaluate_e3_decision, evaluate_n6_fallback_gate


def test_n6_fallback_gate():
    # Pass rate = 5/14 = 35.7% -> inside [25%, 75%] -> use N6 primary!
    tr = {"per_case": {"e3_flood_01": {"passed": 2, "attempts": 6}, "e3_pop_01": {"passed": 6, "attempts": 6}}}
    sel = {"per_case": {"e3_flood_04": {"passed": 3, "attempts": 8}}}
    g1 = evaluate_n6_fallback_gate(tr, sel)
    assert g1["use_n6"] is True and abs(g1["n6_pass_rate"] - 5 / 14) < 1e-4

    # Pass rate = 1/14 = 7.1% (floor collapse) -> deterministic fallback to e3_nc!
    tr_low = {"per_case": {"e3_flood_01": {"passed": 0, "attempts": 6}}}
    sel_low = {"per_case": {"e3_flood_04": {"passed": 1, "attempts": 8}}}
    g2 = evaluate_n6_fallback_gate(tr_low, sel_low)
    assert g2["use_n6"] is False and "fallback" in g2["selected_pool"].lower()

    # Pass rate = 12/14 = 85.7% (ceiling saturation) -> deterministic fallback to e3_nc!
    tr_hi = {"per_case": {"e3_flood_01": {"passed": 6, "attempts": 6}}}
    sel_hi = {"per_case": {"e3_flood_04": {"passed": 6, "attempts": 8}}}
    g3 = evaluate_n6_fallback_gate(tr_hi, sel_hi)
    assert g3["use_n6"] is False


def _mk_exp(
    d: Path,
    *,
    y0: float,
    yf: float,
    accepted_tool: bool,
    hit_cap: bool = False,
    n_props: int = 5,
    n_ok: int = 5,
    rollouts: int = 250,
    wall_s: float = 4500.0,
) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    lineage = [
        {
            "gen_id": "gen_00",
            "accepted": True,
            "tools": [],
            "prompt_chars": 0,
            "heldout_summary": {"pass_rate": y0, "total_attempts": 24, "wall_seconds": 300.0},
            "train_summary": {"total_attempts": 18, "wall_seconds": 200.0},
            "selection_summary": {"total_attempts": 24, "wall_seconds": 250.0},
        }
    ]
    for r in range(1, n_props + 1):
        is_acc = r == 1
        tools = ["active_helper.py"] if (is_acc and accepted_tool) else []
        lineage.append({
            "gen_id": f"gen_{r:02d}",
            "accepted": is_acc,
            "accept_kind": "precision" if is_acc else "rejected",
            "tools": tools,
            "prompt_chars": 1595 if hit_cap else 800,
            "prompt_hit_cap": hit_cap,
            "meta_agent_usage": {"calls": 1} if r <= n_ok else None,
            "train_summary": {"total_attempts": rollouts // n_props, "wall_seconds": wall_s / n_props},
            "selection_summary": None,
            "heldout_summary": {"pass_rate": yf, "total_attempts": 48, "wall_seconds": 600.0} if is_acc else None,
        })
    (d / "lineage.json").write_text(json.dumps(lineage), encoding="utf-8")
    if accepted_tool:
        td = d / "gen_01" / "tools"
        td.mkdir(parents=True, exist_ok=True)
        (td / "active_helper.py").write_text("open('out.tif', 'w').write('x')\n", encoding="utf-8")
    return d


def test_decision_rules():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        seeds = [9001, 9002, 9003, 9004]

        # 1. All 5 conditions satisfied (tools +24pp, prompt +4pp, tight SD, 200 rph) -> PLAN_B!
        t_dirs, p_dirs = {}, {}
        for i, s in enumerate(seeds):
            t_dirs[s] = _mk_exp(root / f"pass_t_{s}", y0=0.45, yf=0.68 + 0.01 * (i % 2), accepted_tool=True)
            p_dirs[s] = _mk_exp(root / f"pass_p_{s}", y0=0.45, yf=0.49 + 0.01 * (i % 2), accepted_tool=False, hit_cap=True)
        rep_b = evaluate_e3_decision(seeds, t_dirs, p_dirs, throughput_rph=200.0, stage="final")
        assert rep_b["verdict"] == "PLAN_B", f"Expected PLAN_B, got {rep_b}"
        assert rep_b["metrics"]["trigger_evolve_prompt_long"] is True

        # 2. Throughput < 160 rph -> PLAN_A even if accuracy gap huge!
        rep_slow = evaluate_e3_decision(seeds, t_dirs, p_dirs, throughput_rph=145.0, stage="final")
        assert rep_slow["verdict"] == "PLAN_A" and rep_slow["conditions"]["C_throughput_160rph"] is False

        # 3. Reverse direction (prompt > tools by 20pp, all 4/4 prompt seeds succeed) -> STILL PLAN_B (two-sided)!
        t_rev, p_rev = {}, {}
        for i, s in enumerate(seeds):
            t_rev[s] = _mk_exp(root / f"rev_t_{s}", y0=0.45, yf=0.48 + 0.01 * (i % 2), accepted_tool=True)
            p_rev[s] = _mk_exp(root / f"rev_p_{s}", y0=0.45, yf=0.69 + 0.01 * (i % 2), accepted_tool=False)
        rep_rev = evaluate_e3_decision(seeds, t_rev, p_rev, throughput_rph=190.0, stage="final")
        assert rep_rev["verdict"] == "PLAN_B" and rep_rev["metrics"]["leading_arm"] == "prompt"

        # 4. Stage-1 interim futility stop (both arms gain < +3pp)
        t_fut = {9001: _mk_exp(root / "ft1", y0=0.45, yf=0.47, accepted_tool=True), 9002: _mk_exp(root / "ft2", y0=0.45, yf=0.46, accepted_tool=True)}
        p_fut = {9001: _mk_exp(root / "fp1", y0=0.45, yf=0.46, accepted_tool=False), 9002: _mk_exp(root / "fp2", y0=0.45, yf=0.47, accepted_tool=False)}
        rep_int = evaluate_e3_decision([9001, 9002], t_fut, p_fut, stage="interim")
        assert "STOP_FUTILITY" in rep_int["verdict"]

    assert classify_tool_heuristic("print('meta')") == "passive_inspector"
    assert classify_tool_heuristic("out.to_file('x.gpkg')") == "active_tool"
    assert classify_tool_heuristic("validate('answer.json')") == "validator"
    print("ALL E3 DECISION TESTS PASSED!")


def test_e3_pool_manifest_and_splits():
    man_p = REPO_ROOT / "benchmarks" / "e3_pool" / "manifest.json"
    if not man_p.exists():
        return
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["n_instances"] == 52
    for m in man["instances"]:
        assert 9000 <= int(m["seed"]) <= 9099
        assert m["quality_ok"] is True
        assert int(m["n_valid_variants"]) >= 2
        assert m.get("source_id") and m.get("window")
    for sfn in ("splits_primary.json", "splits_fallback.json"):
        sp = json.loads((REPO_ROOT / "benchmarks" / "e3_pool" / sfn).read_text(encoding="utf-8"))
        tr, se, ho = set(sp["train"]), set(sp["selection"]), set(sp["near_heldout"])
        assert len(tr) == 9 and len(se) == 12 and len(ho) == 18 and len(sp["far_heldout_burned_refs"]) == 6
        assert tr.isdisjoint(se) and tr.isdisjoint(ho) and se.isdisjoint(ho)
    print("E3 pool manifest & splits integrity PASSED (52 instances, 9/12/18+6 disjoint)!")


if __name__ == "__main__":
    test_n6_fallback_gate()
    test_decision_rules()
    test_e3_pool_manifest_and_splits()

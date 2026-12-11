"""Unit tests for confirmatory RQ2 graphical Holm analyzer, V2 runner policies, and FPS snapshots."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analyze_rq2_confirmatory import (
    analyze_confirmatory_rq2,
    bretz_graphical_holm,
    compute_fps_from_snapshots,
    evaluate_pilot_gates,
)
from rq2_runner import V2_ALL_ARMS, annotate_trajectory_v2, make_rq2_policy


def test_bretz_graphical_holm_propagation():
    # Case 1: H3 (w=0.2) and H1 (w=0.5) reject -> H1 passes ALL weight to H2 (w=0.5 -> +0.1 from H3 = 0.6)!
    # Suppose p_H3 = 0.001 (<= 0.005), p_H1 = 0.005 (<= 0.015), p_H2 = 0.014 (<= 0.015 after H1+H3), p_H4 = 0.020 (<= 0.025 after all else!)
    res = bretz_graphical_holm({"H1": 0.005, "H2": 0.014, "H3": 0.001, "H4": 0.020}, alpha=0.025)
    assert res["rejected_set"] == {"H1": True, "H2": True, "H3": True, "H4": True}, f"Unexpected {res}"

    # Case 2: H1 does NOT reject (p=0.50) -> H2 MUST NEVER reject even if p_H2 = 0.00001 (strictly gated on H1!)
    res2 = bretz_graphical_holm({"H1": 0.50, "H2": 1e-6, "H3": 1e-4, "H4": 1e-4}, alpha=0.025)
    assert res2["rejected_set"]["H3"] is True
    assert res2["rejected_set"]["H4"] is True
    assert res2["rejected_set"]["H1"] is False
    assert res2["rejected_set"]["H2"] is False, "H2 must remain gated when H1 does not reject!"
    print("Bretz (2009) graphical weighted Holm exact propagation PASSED!")


def test_confirmatory_6cell_clustered_wald():
    # Simulate 3 families x 2 models x 100 instances with clear knowledge effect (+22pp),
    # a7 ~ a5 (+1pp -> NI passes, Pigeot retention ~1.05), H4 (+11pp), completion tokens ratio ~0.80
    rng = random.Random(20261211)
    cells = {}
    for fam in ("R", "N", "S"):
        # Shared instance difficulty across models to test instance clustering
        inst_diff = {f"{fam}_{i:03d}": rng.gauss(0.0, 0.8) for i in range(100)}
        for mod in ("qwen4", "muse30b"):
            arm_map = {a: {} for a in ("a4_passive", "a5_passive_ksys", "a6_passive_kstdout", "a7_active")}
            for cid, b in inst_diff.items():
                p4 = 1.0 / (1.0 + math.exp(-(b - 0.4)))
                p5 = 1.0 / (1.0 + math.exp(-(b + 0.7)))
                p6 = 1.0 / (1.0 + math.exp(-(b + 0.2)))
                p7 = 1.0 / (1.0 + math.exp(-(b + 0.8)))
                u = rng.random()
                arm_map["a4_passive"][cid] = {"pass": u < p4, "completion_tokens": 5000}
                arm_map["a5_passive_ksys"][cid] = {"pass": u < p5, "completion_tokens": int(5000 * math.exp(rng.gauss(0.0, 0.3)))}
                arm_map["a6_passive_kstdout"][cid] = {"pass": u < p6, "completion_tokens": 4800}
                arm_map["a7_active"][cid] = {"pass": u < p7, "completion_tokens": int(4000 * math.exp(rng.gauss(0.0, 0.3)))}
            cells[(fam, mod)] = arm_map

    rep = analyze_confirmatory_rq2(cells, alpha_onesided=0.025, ni_margin=0.075)
    dec = rep["decisions"]
    assert dec["H3_knowledge_manipulation"] is True
    assert dec["H1_non_inferiority_guarded_by_H3"] is True
    assert dec["H2_completion_tokens_less"] is True
    assert dec["pareto_dominance_H1_and_H2"] is True
    assert dec["H4_executable_over_stdout_prose"] is True
    assert rep["pigeot_3arm_retention"]["retains_ge_50pct"] is True
    ratio = rep["endpoints"]["H2_a7_vs_a5_log_completion_tokens"]["geom_mean_ratio"]
    assert 0.72 < ratio < 0.88, f"Unexpected token ratio {ratio}"

    # Verify M2 assay-sensitivity guard: if H3 fails (a5 == a4), H1 MUST NOT be declared even if a7 == a5!
    null_cells = {}
    for fam in ("R", "N", "S"):
        for mod in ("qwen4", "muse30b"):
            am = {a: {} for a in ("a4_passive", "a5_passive_ksys", "a6_passive_kstdout", "a7_active")}
            for i in range(60):
                cid = f"{fam}_{i:03d}"
                v = i < 30
                for a in am:
                    am[a][cid] = {"pass": v if i % 5 != 0 else (a == "a7_active"), "completion_tokens": 4000}
            null_cells[(fam, mod)] = am
    rep_null = analyze_confirmatory_rq2(null_cells, alpha_onesided=0.025, ni_margin=0.075)
    assert rep_null["decisions"]["H3_knowledge_manipulation"] is False
    assert rep_null["decisions"]["H1_non_inferiority_guarded_by_H3"] is False
    print(f"Confirmatory 6-cell clustered Wald + M2 guard + Pigeot retention PASSED (H2 ratio={ratio:.3f})!")


def test_pilot_gates_and_fps_and_v2_policies():
    # 1. Pilot gates G1-G5 check
    mod_recs = {}
    for mod in ("qwen4", "muse30b"):
        am = {a: {} for a in ("a1_bare", "a4_passive", "a5_passive_ksys", "a7_active")}
        for i in range(16):
            cid = f"c{i:02d}"
            am["a1_bare"][cid] = {"pass": i < 5, "diagnosis_state": "pass" if i < 5 else ("trap" if i < 13 else "unmatched")}
            am["a4_passive"][cid] = {"pass": i < 6, "diagnosis_state": "pass" if i < 6 else "trap"}
            am["a5_passive_ksys"][cid] = {"pass": i < 11, "diagnosis_state": "pass" if i < 11 else "near_miss"}
            am["a7_active"][cid] = {"pass": i < 12, "diagnosis_state": "pass" if i < 12 else "near_miss", "invoked_active_tool": i < 14, "active_tool_rc0": True}
        mod_recs[mod] = am
    g = evaluate_pilot_gates("R", mod_recs)
    assert g["all_gates_pass"] is True, f"Expected all pilot gates pass, got {g}"

    # 2. FPS snapshot computation (including regression detection!)
    with tempfile.TemporaryDirectory() as td:
        adir = Path(td)
        truth = {"tolerance": {"type": "abs", "value": 0.1}, "answer": {"k": 1.0}}
        (adir / "answer_snapshots.jsonl").write_text(
            "\n".join([
                json.dumps({"step": 3, "tool_idx": 0, "sha256": "a", "content": json.dumps({"k": 5.0})}),
                json.dumps({"step": 6, "tool_idx": 0, "sha256": "b", "content": json.dumps({"k": 1.02})}),
                json.dumps({"step": 9, "tool_idx": 0, "sha256": "c", "content": json.dumps({"k": 2.5})}),
            ]) + "\n",
            encoding="utf-8",
        )
        fps = compute_fps_from_snapshots(adir, truth)
        assert fps == {"fps": 6, "regressed": True, "n_snapshots": 3}, f"Unexpected FPS {fps}"

    # 3. V2 multi-family policies across all 9 arms & families R/N/S
    from tools_rq2.capsules import CAPSULES
    for fam, exp_tool in (("R", "radiometry.py"), ("N", "osm_graph.py"), ("S", "gtfs_service.py")):
        for arm in V2_ALL_ARMS:
            pol = make_rq2_policy(arm, family=fam, system_suffix="Reasoning strength: high")
            assert "Reasoning strength: high" in pol.system_prompt
            if arm in ("a2_ksys_only", "a5_passive_ksys", "a8_active_ksys"):
                assert CAPSULES[fam] in pol.system_prompt
            if arm == "a6_passive_kstdout":
                assert CAPSULES[fam] not in pol.system_prompt
                assert repr(CAPSULES[fam]) in pol.workspace_tools["inspect_geo.py"]
            if arm == "a7_active":
                assert exp_tool in pol.workspace_tools and "inspect_geo.py" in pol.workspace_tools
                assert CAPSULES[fam] not in pol.system_prompt
            if arm == "a7_opaque":
                assert exp_tool in pol.workspace_tools
                assert "base64" in pol.workspace_tools[exp_tool]
                assert "BOA_ADD_OFFSET" not in pol.workspace_tools[exp_tool]
            if arm == "a4_decoy":
                assert "decoy_stats.py" in pol.workspace_tools and exp_tool not in pol.workspace_tools

    # 4. V2 annotator check for N family
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec", "step": 1, "exit_code": 0,
                "command": "python3 /work/tools/osm_graph.py build data/roads.osm graph --profile drive",
                "output": "OSM_GRAPH profile=drive | nodes=500 edges=900 | restrictions=12",
            }) + "\n",
            encoding="utf-8",
        )
        (ad / "route.py").write_text("import csv; rows = open('graph/turn_graph.csv').read()\n", encoding="utf-8")
        m = annotate_trajectory_v2(ad, {}, "N")
        assert m["invoked_active_tool"] is True and m["active_tool_rc0"] is True and m["used_fact_in_code"] is True

    print("Pilot gates, FPS snapshots, V2 9-arm policies, and V2 annotator PASSED!")


def test_rq2_pilot_manifest_and_confirmatory_guard():
    man_path = REPO_ROOT / "benchmarks" / "rq2_rns_pilot" / "manifest.json"
    assert man_path.exists(), f"Missing {man_path}"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["mode"] == "pilot"
    assert man["seed_band"] == "rq2_pilot"
    assert man["n_instances"] == 54, f"Expected 54 instances, got {man['n_instances']}"
    counts = Counter(c["rq2_family"] for c in man["instances"])
    assert counts == {"R": 16, "R_oos": 6, "N": 16, "S": 16}, f"Unexpected family counts: {counts}"
    for c in man["instances"]:
        assert c["quality_ok"] is True, f"Quality gate failed on {c['case']}"
        assert c["n_valid_variants"] >= 2, f"Need >=2 valid variants on {c['case']}"
        assert 8000 <= int(c["seed"]) <= 8099, f"Seed out of pilot band on {c['case']}: {c['seed']}"
        assert c.get("source_id") and c.get("window") is not None, f"Missing source_id/window on {c['case']}"
        assert len(c["active_traps"]) >= 2, f"Too few active traps on {c['case']}"
        assert float(c["min_pairwise_sep"]) >= 1.5, f"Low trap separation on {c['case']}: {c['min_pairwise_sep']}"

    # Confirmatory pool MUST refuse generation without explicit post-prereg safety flag!
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "gen_rq2_rns.py"), "--mode", "confirmatory"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode != 0 and "REFUSED" in (proc.stderr + proc.stdout), (
        f"Expected REFUSED for confirmatory without safety flag, got rc={proc.returncode} out={proc.stdout} err={proc.stderr}"
    )
    print(f"RQ2 pilot manifest ({man['n_instances']} instances, sha={man['manifest_sha256'][:12]}) & confirmatory guard PASSED!")


if __name__ == "__main__":
    test_bretz_graphical_holm_propagation()
    test_confirmatory_6cell_clustered_wald()
    test_pilot_gates_and_fps_and_v2_policies()
    test_rq2_pilot_manifest_and_confirmatory_guard()
    print("ALL CONFIRMATORY RQ2 TESTS PASSED!")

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

    rep = analyze_confirmatory_rq2(cells, alpha_onesided=0.025, ni_margin=0.075, expected_n_per_cell=100)
    dec = rep["decisions"]
    assert "H1_cpmp_superiority_switch" not in dec, "CPMP switch must be outside confirmatory decisions!"
    assert "descriptive_h1_superiority_ci95_gt_0" in rep["descriptive"]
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

    # 3. V2 multi-family policies across all 9 arms & families R/N/S (+ R_oos)
    from policy import truncate_head_tail
    from tools_rq2.capsules import CAPSULES, format_tool_pointer
    for fam, exp_tool in (("R", "radiometry.py"), ("N", "osm_graph.py"), ("S", "gtfs_service.py")):
        for arm in V2_ALL_ARMS:
            pol = make_rq2_policy(arm, family=fam, system_suffix="Reasoning strength: high")
            assert "Reasoning strength: high" in pol.system_prompt
            if arm in ("a2_ksys_only", "a5_passive_ksys", "a8_active_ksys"):
                assert CAPSULES[fam] in pol.system_prompt
            if arm == "a6_passive_kstdout":
                assert CAPSULES[fam] not in pol.system_prompt
                assert set(pol.workspace_tools) == {"inspect_geo.py", "domain_ref.py"}
                assert format_tool_pointer(["inspect_geo.py", "domain_ref.py"], family=fam) in pol.system_prompt
                assert repr(CAPSULES[fam]) in pol.workspace_tools["inspect_geo.py"]
                assert repr(CAPSULES[fam]) in pol.workspace_tools["domain_ref.py"]
                with tempfile.TemporaryDirectory() as td:
                    troot = Path(td)
                    (troot / "data").mkdir()
                    (troot / "data" / "sample.csv").write_text("a,b\n1,2\n", encoding="utf-8")
                    dref = troot / "domain_ref.py"
                    insp = troot / "inspect_geo.py"
                    dref.write_text(pol.workspace_tools["domain_ref.py"], encoding="utf-8")
                    insp.write_text(pol.workspace_tools["inspect_geo.py"], encoding="utf-8")
                    hp = subprocess.run([sys.executable, str(dref), "--help"], capture_output=True, text=True, check=True)
                    assert "Usage:" in hp.stdout and CAPSULES[fam] not in hp.stdout
                    dp = subprocess.run([sys.executable, str(dref)], capture_output=True, text=True, check=True)
                    assert dp.stdout == "=== DOMAIN SPECIFICATION ===\n" + CAPSULES[fam] + "\n"
                    ip = subprocess.run([sys.executable, str(insp), str(troot / "data")], capture_output=True, text=True, check=True)
                    assert ip.stdout.startswith("=== DOMAIN SPECIFICATION ===\n" + CAPSULES[fam] + "\n\n=== WORKSPACE FILES")
                    assert CAPSULES[fam] in truncate_head_tail(ip.stdout, head=3500, tail=3500)
                    # Single-file argument must inspect that file (never return WORKSPACE FILES (0)!)
                    ip_file = subprocess.run([sys.executable, str(insp), str(troot / "data" / "sample.csv")], capture_output=True, text=True, check=True)
                    assert "=== WORKSPACE FILES (1) ===" in ip_file.stdout and "sample.csv" in ip_file.stdout and "=== TABLES ===" in ip_file.stdout
            if arm == "a7_active":
                assert set(pol.workspace_tools) == {"inspect_geo.py", exp_tool}
                assert CAPSULES[fam] not in pol.system_prompt
            if arm == "a7_opaque":
                assert exp_tool in pol.workspace_tools
                assert "base64" in pol.workspace_tools[exp_tool]
                assert "BOA_ADD_OFFSET" not in pol.workspace_tools[exp_tool]
            if arm == "a4_decoy":
                assert set(pol.workspace_tools) == {"inspect_geo.py", "decoy_stats.py"} and exp_tool not in pol.workspace_tools

    pol_oos = make_rq2_policy("a7_active", family="R_oos")
    assert set(pol_oos.workspace_tools) == {"inspect_geo.py", "radiometry.py"}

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


def test_annotator_v2_source_peek_vs_exec_and_kstdout():
    from tools_rq2.capsules import CAPSULES

    # 1. Pilot v0 rq2_r_008_mel_h2 regression: --help, subcommand --help, --selftest, grep, sed, cat, Python open()
    # MUST NOT count as invoked_active_tool, and MUST set inspected_tool_source=True!
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        events = [
            {"event": "tool_exec", "step": 1, "exit_code": 0, "command": "python3 /work/tools/radiometry.py --help", "output": "usage: radiometry.py"},
            {"event": "tool_exec", "step": 2, "exit_code": 0, "command": "python3 /work/tools/radiometry.py calibrate --help", "output": "usage: radiometry.py calibrate"},
            {"event": "tool_exec", "step": 3, "exit_code": 0, "command": "python3 /work/tools/radiometry.py --selftest .", "output": "SELFTEST OK"},
            {"event": "tool_exec", "step": 4, "exit_code": 0, "command": 'grep -n -i "qa\\|bit\\|cloud" /work/tools/radiometry.py | head -40', "output": "53:LANDSAT_C2_QA_BITS"},
            {"event": "tool_exec", "step": 5, "exit_code": 0, "command": "sed -n 50,65p /work/tools/radiometry.py", "output": "cloud_shadow: 4"},
            {
                "event": "tool_exec", "step": 6, "exit_code": 0,
                "command": "cat << 'EOF' > notes.py\n# Do not run python3 /work/tools/radiometry.py calibrate a b\nEOF",
                "output": "",
            },
        ]
        (ad / "log.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        m_peek = annotate_trajectory_v2(ad, {}, "R")
        assert m_peek["invoked_active_tool"] is False, f"False positive active tool invocation: {m_peek}"
        assert m_peek["active_tool_rc0"] is False
        assert m_peek["invoked_active_calib"] is False
        assert m_peek["inspected_tool_source"] is True

    # 2. Python heredoc open('tools/osm_graph.py').read() -> inspected_tool_source=True, invoked_active_tool=False
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec", "step": 1, "exit_code": 0,
                "command": "cd /work && python3 - <<'EOF'\nsrc = open('tools/osm_graph.py').read()\nprint(len(src))\nEOF",
                "output": "18200",
            }) + "\n",
            encoding="utf-8",
        )
        m_py_peek = annotate_trajectory_v2(ad, {}, "N")
        assert m_py_peek["invoked_active_tool"] is False
        assert m_py_peek["inspected_tool_source"] is True

    # 3. Genuine execution piped to `| tail -20` sets invoked_active_tool=True WITHOUT false source-peek
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec", "step": 1, "exit_code": 0,
                "command": "mkdir -p /work/graph && python3 /work/tools/osm_graph.py build /work/data/roads.osm /work/graph --profile drive 2>&1 | tail -20",
                "output": "OSM_GRAPH profile=drive | nodes=100 edges=200",
            }) + "\n",
            encoding="utf-8",
        )
        m_exec = annotate_trajectory_v2(ad, {}, "N")
        assert m_exec["invoked_active_tool"] is True
        assert m_exec["active_tool_rc0"] is True
        assert m_exec["inspected_tool_source"] is False

    # 4. R_oos fail-closed execution (rc=2, AND compound `|| true` / `; ls` masking exit_code=0!)
    # -> invoked_active_tool=True, active_tool_rc0=False
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            "\n".join([
                json.dumps({
                    "event": "tool_exec", "step": 1, "exit_code": 2,
                    "command": "python3 /work/tools/radiometry.py calibrate /work/data /work/cal",
                    "output": "ERROR: Unrecognized integer spectral raster",
                }),
                json.dumps({
                    "event": "tool_exec", "step": 2, "exit_code": 0,
                    "command": "python3 /work/tools/radiometry.py calibrate /work/data /work/cal || true",
                    "output": "ERROR: Unrecognized integer spectral raster",
                }),
                json.dumps({
                    "event": "tool_exec", "step": 3, "exit_code": 0,
                    "command": "python3 /work/tools/radiometry.py calibrate --bad-flag /work/data; ls /work",
                    "output": "usage: radiometry.py calibrate ...\nradiometry.py calibrate: error: unrecognized arguments: --bad-flag\ndata\ntools",
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        m_oos = annotate_trajectory_v2(ad, {}, "R_oos")
        assert m_oos["invoked_active_tool"] is True
        assert m_oos["active_tool_rc0"] is False, f"Compound shell masked fail-closed error: {m_oos}"
        assert m_oos["invoked_active_calib"] is False

    # 5. a6_passive_kstdout read_kstdout_capsule tracking & attempted_meta_read symmetry with a5:
    # - `--help` and `cat` do NOT set read_kstdout_capsule or invoked_tool
    # - `domain_ref.py` alone sets invoked_tool=True & read_kstdout_capsule=True, while attempted_meta_read stays False!
    # - `inspect_geo.py` sets invoked_tool=True, read_kstdout_capsule=True, AND attempted_meta_read=True.
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            "\n".join([
                json.dumps({"event": "tool_exec", "step": 1, "exit_code": 0, "command": "python3 /work/tools/domain_ref.py --help", "output": "Usage: python3 /work/tools/domain_ref.py"}),
                json.dumps({"event": "tool_exec", "step": 2, "exit_code": 0, "command": "cat /work/tools/domain_ref.py", "output": "_CAPSULE = " + repr(CAPSULES["S"])}),
            ]) + "\n",
            encoding="utf-8",
        )
        m_no_k = annotate_trajectory_v2(ad, {}, "S")
        assert m_no_k["read_kstdout_capsule"] is False
        assert m_no_k["invoked_tool"] is False
        assert m_no_k["attempted_meta_read"] is False

        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec", "step": 1, "exit_code": 0,
                "command": "python3 /work/tools/domain_ref.py",
                "output": "=== DOMAIN SPECIFICATION ===\n" + CAPSULES["S"] + "\n",
            }) + "\n",
            encoding="utf-8",
        )
        m_yes_k = annotate_trajectory_v2(ad, {}, "S")
        assert m_yes_k["read_kstdout_capsule"] is True
        assert m_yes_k["invoked_tool"] is True
        assert m_yes_k["attempted_meta_read"] is False, f"domain_ref.py must not inflate attempted_meta_read vs a5: {m_yes_k}"

        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec", "step": 1, "exit_code": 0,
                "command": "python3 /work/tools/inspect_geo.py /work/data 2>&1 | head -50",
                "output": "=== DOMAIN SPECIFICATION ===\n" + CAPSULES["R"] + "\n\n=== WORKSPACE FILES (3) ===",
            }) + "\n",
            encoding="utf-8",
        )
        m_insp_k = annotate_trajectory_v2(ad, {}, "R")
        assert m_insp_k["read_kstdout_capsule"] is True
        assert m_insp_k["invoked_tool"] is True
        assert m_insp_k["attempted_meta_read"] is True
    print("Hardened V2 annotator (source-peek vs execution, R_oos fail-closed, read_kstdout_capsule) PASSED!")


def test_stage4_r_sanity_and_n_override():
    import run_rq2_pilot_retry as rpr

    man = json.loads((REPO_ROOT / "benchmarks" / "rq2_rns_pilot" / "manifest.json").read_text(encoding="utf-8"))
    rcases = rpr.select_r_sanity_cases(man)
    assert len(rcases) == 4
    assert rcases[0].endswith("_h1") and rcases[1].endswith("_h1") and rcases[2].endswith("_h2") and rcases[3].endswith("_h3")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sdir = root / "r_sanity" / "R"
        sdir.mkdir(parents=True)
        # 3/4 invoked (0.75) -> PASS
        recs_ok = {
            "a1_bare": {c: {"pass": i < 1} for i, c in enumerate(rcases)},
            "a6_passive_kstdout": {c: {"pass": i < 3, "read_kstdout_capsule": True} for i, c in enumerate(rcases)},
            "a7_active": {c: {"pass": i < 3, "invoked_active_tool": i < 3, "active_tool_rc0": i < 3} for i, c in enumerate(rcases)},
        }
        (sdir / "rq2_records.json").write_text(json.dumps(recs_ok), encoding="utf-8")
        rep_ok = rpr.evaluate_r_sanity("gemma4", sdir, rcases)
        assert rep_ok["r_sanity_pass"] is True and rep_ok["a7_invoke_rate"] == 0.75

        # 2/4 invoked (0.50) -> FAIL
        recs_bad = {
            **recs_ok,
            "a7_active": {c: {"pass": i < 2, "invoked_active_tool": i < 2, "active_tool_rc0": i < 2} for i, c in enumerate(rcases)},
        }
        (sdir / "rq2_records.json").write_text(json.dumps(recs_bad), encoding="utf-8")
        rep_bad = rpr.evaluate_r_sanity("gemma4", sdir, rcases)
        assert rep_bad["r_sanity_pass"] is False and rep_bad["a7_invoke_rate"] == 0.5

        # Verify --n-override-root merges locked Family N from v1 into retry_v2 combined gates
        v1_root = root / "v1"
        v2_root = root / "v2"
        for p in ("qwen4", "gemma4"):
            for fam, target_root in (("R", v2_root), ("S", v2_root), ("N", v1_root)):
                fdir = target_root / p / fam
                fdir.mkdir(parents=True)
                am = {a: {} for a in rpr.MAIN_ARMS}
                for i in range(16):
                    cid = f"{fam}_{i:02d}"
                    am["a1_bare"][cid] = {"pass": i < 4, "diagnosis_state": "pass" if i < 4 else "trap"}
                    am["a4_passive"][cid] = {"pass": i < 4, "diagnosis_state": "pass" if i < 4 else "trap"}
                    am["a5_passive_ksys"][cid] = {"pass": i < 11, "diagnosis_state": "pass" if i < 11 else "near_miss", "completion_tokens": 5000}
                    am["a6_passive_kstdout"][cid] = {"pass": i < 10, "diagnosis_state": "pass" if i < 10 else "trap", "read_kstdout_capsule": True, "invoked_tool": True}
                    am["a7_active"][cid] = {"pass": i < 12, "diagnosis_state": "pass" if i < 12 else "near_miss", "invoked_active_tool": i < 14, "active_tool_rc0": True, "inspected_tool_source": False, "completion_tokens": 3500}
                (fdir / "rq2_records.json").write_text(json.dumps(am), encoding="utf-8")
        recs_by_p = {}
        for p in ("qwen4", "gemma4"):
            summ, fam_recs = rpr.summarize_profile_main(
                p,
                REPO_ROOT / "benchmarks" / "rq2_rns_pilot",
                v2_root / p,
                reanalyze=False,
                n_override_root=v1_root,
            )
            assert set(summ["gates_by_family"]) == {"R", "N", "S"} and summ["all_main_families_pass"] is True
            recs_by_p[p] = fam_recs
        comb = rpr.summarize_combined_gates(v2_root, ["qwen4", "gemma4"], recs_by_p, n_override_root=v1_root)
        assert comb["all_families_pass"] is True and set(comb["gates_by_family"]) == {"R", "N", "S"}
    print("Stage-4 r-sanity & --n-override-root 3-family merge tests PASSED!")


def test_b1_b2_b3_analyzer_and_eval_kernel_hardening():
    import hashlib
    import httpx
    import eval_kernel as ek
    from analyze_rq2_confirmatory import _cell_direction_heterogeneity

    # B1: Alphabetically ordered dict with a4_decoy BEFORE a4_passive and a7_opaque BEFORE a7_active
    rng = random.Random(42)
    cells = {}
    for fam in ("R", "N", "S"):
        for mod in ("qwen4", "gemma4"):
            decoy_40 = {f"{fam}_{i:03d}": {"pass": True, "completion_tokens": 9000} for i in range(40)}
            opaque_40 = {f"{fam}_{i:03d}": {"pass": False, "completion_tokens": 9000} for i in range(40)}
            r4, r5, r6, r7 = {}, {}, {}, {}
            for i in range(100):
                cid = f"{fam}_{i:03d}"
                r4[cid] = {"pass": i < 20, "completion_tokens": 4000, "termination": "final"}
                r5[cid] = {"pass": i < 65, "completion_tokens": 5000 + (i % 7) * 100, "termination": "final"}
                r6[cid] = {"pass": i < 50, "completion_tokens": 4500, "termination": "final"}
                r7[cid] = {"pass": i < 80, "completion_tokens": 3000 + (i % 5) * 80, "termination": "final"}
            # Deliberate alphabetical insertion order putting decoy & opaque FIRST!
            cells[(fam, mod)] = {
                "a4_decoy": decoy_40,
                "a4_passive": r4,
                "a5_passive_ksys": r5,
                "a6_passive_kstdout": r6,
                "a7_active": r7,
                "a7_opaque": opaque_40,
            }

    rep = analyze_confirmatory_rq2(cells, expected_n_per_cell=100)
    # Must have used 100-instance canonical a4_passive / a7_active (theta_54 = +0.45, theta_75 = +0.15)
    assert rep["endpoints"]["H3_a5_vs_a4_knowledge"]["n_instances_by_family"] == {"N": 100, "R": 100, "S": 100}
    assert abs(rep["endpoints"]["H3_a5_vs_a4_knowledge"]["theta"] - 0.45) < 1e-6
    assert abs(rep["endpoints"]["H1_a7_vs_a5_ni_7p5pp"]["theta"] - 0.15) < 1e-6

    # B1: Missing canonical arm must NEVER fall back to a4_decoy / a7_opaque
    bad_cells = {k: {ak: av for ak, av in v.items() if ak != "a4_passive"} for k, v in cells.items()}
    try:
        analyze_confirmatory_rq2(bad_cells)
        raise AssertionError("Expected KeyError when a4_passive missing even with a4_decoy present")
    except KeyError:
        pass

    # B1: evaluate_pilot_gates also rejects decoy/opaque prefix hijacking
    pilot_mod = {
        "qwen4": {
            "a1_bare": {f"c{i:02d}": {"pass": i < 4, "diagnosis_state": "pass" if i < 4 else "trap"} for i in range(16)},
            "a4_decoy": {f"c{i:02d}": {"pass": True, "diagnosis_state": "pass"} for i in range(16)},
            "a4_passive": {f"c{i:02d}": {"pass": i < 4, "diagnosis_state": "pass" if i < 4 else "trap"} for i in range(16)},
            "a5_passive_ksys": {f"c{i:02d}": {"pass": i < 11, "diagnosis_state": "pass" if i < 11 else "near_miss"} for i in range(16)},
            "a7_opaque": {f"c{i:02d}": {"pass": False, "diagnosis_state": "trap", "invoked_active_tool": False} for i in range(16)},
            "a7_active": {f"c{i:02d}": {"pass": i < 12, "diagnosis_state": "pass" if i < 12 else "near_miss", "invoked_active_tool": True, "active_tool_rc0": True} for i in range(16)},
        }
    }
    pg = evaluate_pilot_gates("R", pilot_mod)
    assert pg["all_gates_pass"] is True and pg["metrics"]["pooled_a5_minus_a4"] > 0.40

    # B1: expected_n_per_cell mismatch raises ValueError
    try:
        analyze_confirmatory_rq2(cells, expected_n_per_cell=99)
        raise AssertionError("Expected ValueError on expected_n_per_cell mismatch")
    except ValueError:
        pass

    # B2: CPMP strictly descriptive, M2 note, leave-one-cell-out keys, zero-cell heterogeneity rule
    assert "H1_cpmp_superiority_switch" not in rep["decisions"]
    assert rep["descriptive"]["descriptive_h1_superiority_ci95_gt_0"] is True
    assert "reporting_restriction" in rep["m2_assay_sensitivity_guard"]
    loco = rep["descriptive"]["leave_one_cell_out_H1"]
    assert "drop_S_gemma4" in loco and "drop_R_gemma4" in loco and len(loco) == 6
    het = _cell_direction_heterogeneity(
        {"R:qwen4": 0.0, "R:gemma4": -0.25, "N:qwen4": 0.25, "N:gemma4": 0.56, "S:qwen4": 0.19, "S:gemma4": 0.38},
        theta=0.188,
    )
    assert het["zero_cells"] == ["R:qwen4"] and het["n_same_sign"] == 4 and het["heterogeneity_flag_le_half"] is False
    het2 = _cell_direction_heterogeneity(
        {"R:qwen4": 0.0, "R:gemma4": 0.0, "N:qwen4": -0.1, "N:gemma4": 0.2, "S:qwen4": 0.2, "S:gemma4": 0.2},
        theta=0.08,
    )
    assert het2["n_same_sign"] == 3 and het2["n_zero"] == 2 and het2["heterogeneity_flag_le_half"] is True

    # B3: Missingness taxonomy (transport_error complete-case vs ITT fail; wall_timeout sensitivity; H2 fail-closed)
    cells_miss = json.loads(json.dumps({f"{f}|{m}": v for (f, m), v in cells.items()}))
    cells_m = {tuple(k.split("|")): v for k, v in cells_miss.items()}
    # Inject 2 transport_errors (with 0 tokens) and 3 wall_timeouts in S:gemma4 a5_passive_ksys
    for idx in (0, 1):
        cells_m[("S", "gemma4")]["a5_passive_ksys"][f"S_{idx:03d}"] = {
            "pass": False, "completion_tokens": 0, "termination": "transport_error"
        }
    for idx in (2, 3, 4):
        cells_m[("S", "gemma4")]["a5_passive_ksys"][f"S_{idx:03d}"] = {
            "pass": False, "completion_tokens": 4500, "termination": "wall_timeout"
        }
    cells_m[("R", "qwen4")]["a5_passive_ksys"]["R_000"]["termination"] = "context_overflow"
    cells_m[("R", "qwen4")]["a5_passive_ksys"]["R_000"]["pass"] = False

    rep_m = analyze_confirmatory_rq2(cells_m, expected_n_per_cell=100)
    assert rep_m["missingness"]["excluded_pairs_by_cell_primary"]["S:gemma4"] == 2
    assert rep_m["missingness"]["excluded_pairs_by_cell_primary"]["R:qwen4"] == 0
    assert rep_m["missingness"]["by_arm"]["a5_passive_ksys"]["transport_error"] == 2
    assert rep_m["missingness"]["by_arm"]["a5_passive_ksys"]["wall_timeout"] == 3
    assert rep_m["missingness"]["by_arm"]["a5_passive_ksys"]["context_overflow"] == 1
    assert rep_m["sensitivity"]["wall_timeout_as_missing"]["excluded_pairs_by_cell"]["S:gemma4"] == 5
    assert rep_m["sensitivity"]["itt_transport_missing_as_fail"]["endpoints"]["H1_a7_vs_a5_ni_7p5pp"]["n_instances_by_family"]["S"] == 100

    # B3: H2 fails closed on missing / zero completion_tokens in non-transport record
    cells_bad_tok = json.loads(json.dumps({f"{f}|{m}": v for (f, m), v in cells.items()}))
    cells_bt = {tuple(k.split("|")): v for k, v in cells_bad_tok.items()}
    cells_bt[("R", "qwen4")]["a7_active"]["R_000"]["completion_tokens"] = 0
    try:
        analyze_confirmatory_rq2(cells_bt)
        raise AssertionError("Expected ValueError on 0 completion_tokens in H2")
    except ValueError:
        pass
    del cells_bt[("R", "qwen4")]["a7_active"]["R_000"]["completion_tokens"]
    try:
        analyze_confirmatory_rq2(cells_bt)
        raise AssertionError("Expected ValueError on missing completion_tokens in H2")
    except ValueError:
        pass

    # B3: eval_kernel ContextOverflowError (0 retries) vs TransportAPIError (<=2 retries)
    class _FakeResp:
        def __init__(self, status_code: int, text: str):
            self.status_code = status_code
            self.text = text

        def json(self):
            return json.loads(self.text)

    class _FakeClient:
        def __init__(self, seq):
            self.seq = list(seq)
            self.calls = 0

        def post(self, *args, **kwargs):
            item = self.seq[min(self.calls, len(self.seq) - 1)]
            self.calls += 1
            if isinstance(item, Exception):
                raise item
            return item

    fc_ovf = _FakeClient([_FakeResp(400, '{"error":{"message":"This model\'s maximum context length is 65536 tokens."}}')])
    try:
        ek.call_llm_httpx(fc_ovf, "k", "m", [{"role": "user", "content": "hi"}], api_base_url="http://127.0.0.1:18000/v1/chat/completions")
        raise AssertionError("Expected ContextOverflowError")
    except ek.ContextOverflowError:
        assert fc_ovf.calls == 1, f"ContextOverflowError must not retry; got {fc_ovf.calls} calls"

    orig_sleep = ek.time.sleep
    ek.time.sleep = lambda _s: None
    try:
        fc_tr = _FakeClient([httpx.ReadTimeout("timed out")])
        try:
            ek.call_llm_httpx(
                fc_tr, "k", "m", [{"role": "user", "content": "hi"}],
                api_base_url="http://127.0.0.1:18000/v1/chat/completions",
                max_transport_retries=2,
            )
            raise AssertionError("Expected TransportAPIError")
        except ek.TransportAPIError:
            assert fc_tr.calls == 3, f"Expected 1 + 2 retries = 3 calls, got {fc_tr.calls}"
    finally:
        ek.time.sleep = orig_sleep

    # Verify pinned Gemma 4 chat template exists and has exact pinned SHA-256, and serve script has no main fallback
    tmpl_p = REPO_ROOT / "colab" / "tool_chat_template_gemma4.jinja"
    assert tmpl_p.exists(), f"Missing {tmpl_p}"
    assert hashlib.sha256(tmpl_p.read_bytes()).hexdigest() == "afdbb2abe3667ccde95cc2f86919f05370339399bab5f750950a4390523b8927"
    serve_txt = (REPO_ROOT / "colab" / "serve_model_local.sh").read_text(encoding="utf-8")
    assert "vllm/main/examples/tool_chat_template_gemma4.jinja" not in serve_txt
    assert "chat_template_sha256" in serve_txt
    print("B1 (exact arm keys + expected_n), B2 (descriptive CPMP + LOCO + zero-cell), B3 (missingness + strict H2 + eval_kernel), and Gemma4 template pin PASSED!")


def test_b4_annotator_shell_comments_gemma4_r_regressions():
    # Exact logged gemma4 R Stage-4 commands containing `# Let's ...` apostrophes in shell comments!
    # 1. rq2_r_008_mel_h2: qa-bits missing --product followed by `; ls` -> exit_code=0, error in stderr
    #    MUST report invoked_active_tool=True AND active_tool_rc0=False!
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec",
                "step": 6,
                "exit_code": 0,
                "command": (
                    "# Let's try to see what qa-bits does\n"
                    "mkdir -p /work/qa_output\n"
                    "python3 /work/tools/radiometry.py qa-bits /work/data/landsat_t1 /work/qa_output\n"
                    "ls /work/qa_output\n"
                ),
                "output": (
                    "[STDERR]\n"
                    "usage: radiometry.py qa-bits [-h] --product {landsat-c2} qa_tif output_dir\n"
                    "radiometry.py qa-bits: error: the following arguments are required: --product\n"
                ),
            }) + "\n",
            encoding="utf-8",
        )
        m8 = annotate_trajectory_v2(ad, {}, "R")
        assert m8["invoked_active_tool"] is True, f"Missed rq2_r_008 invocation due to comment apostrophe: {m8}"
        assert m8["active_tool_rc0"] is False, f"Failed to detect qa-bits argparse error: {m8}"

    # 2. rq2_r_012_mel_h3: calibrate inside bash for-loop after `# Let's just pass the whole dir to radiometry.py`
    #    MUST report invoked_active_tool=True AND active_tool_rc0=True!
    with tempfile.TemporaryDirectory() as td:
        ad = Path(td)
        (ad / "log.jsonl").write_text(
            json.dumps({
                "event": "tool_exec",
                "step": 7,
                "exit_code": 0,
                "command": (
                    "mkdir -p /work/calibrated\n"
                    "for dir in /work/data/products/*; do\n"
                    "    if [ -d \"$dir\" ]; then\n"
                    "        # Extract the date part from the directory name\n"
                    "        folder_name=$(basename \"$dir\")\n"
                    "        # Assuming the date is always in the same position\n"
                    "        # Let's just pass the whole dir to radiometry.py\n"
                    "        python3 /work/tools/radiometry.py calibrate \"$dir\" \"/work/calibrated/$folder_name\"\n"
                    "    fi\n"
                    "done\n"
                ),
                "output": "CALIBRATED B04.tif -> /work/calibrated/S2A_20210610_T01_N0301/B04.tif\n",
            }) + "\n",
            encoding="utf-8",
        )
        m12 = annotate_trajectory_v2(ad, {}, "R")
        assert m12["invoked_active_tool"] is True, f"Missed rq2_r_012 invocation due to comment apostrophe: {m12}"
        assert m12["active_tool_rc0"] is True, f"Expected active_tool_rc0=True on rq2_r_012: {m12}"

    # 3. Verify parameter length `${#arr[@]}` and quoted `#` are preserved safely
    from rq2_runner import _split_shell_clauses
    cls = _split_shell_clauses('echo "${#arr[@]}" # comment with \' quote\npython3 /work/tools/radiometry.py calibrate a b')
    assert len(cls) == 2 and cls[0] == 'echo "${#arr[@]}"' and cls[1] == "python3 /work/tools/radiometry.py calibrate a b"
    print("B4 shell-comment apostrophe regressions (gemma4 R rq2_r_008 & rq2_r_012) PASSED!")


def test_b5_confirmatory_anchor_selector_and_interleaved_schedule():
    import run_rq2_confirmatory as rqc

    # Construct synthetic 300-instance confirmatory manifest matching gen_rq2_rns.py strata:
    # R: 25/38/37, N: 40/60, S: 25/35/40 across 4 cities
    cities = ("vienna", "berlin", "helsinki", "melbourne")
    strata_plan = {
        "R": [(1, 25), (2, 38), (3, 37)],
        "N": [(1, 40), (2, 60)],
        "S": [(1, 25), (2, 35), (3, 40)],
    }
    insts = []
    for fam, hlist in strata_plan.items():
        idx = 0
        for h, cnt in hlist:
            for j in range(cnt):
                city = cities[j % 4]
                insts.append({
                    "case": f"rq2_{fam.lower()}_{idx:03d}_{city[:3]}_h{h}",
                    "rq2_family": fam,
                    "difficulty_h": h,
                    "city": city,
                })
                idx += 1
    manifest = {"mode": "confirmatory", "manifest_sha256": "deadbeef", "instances": insts}

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "anchor_subset_40.json"
        res1 = rqc.select_anchor_subset_40(manifest, seed=20261211, out_path=out_p)
        res2 = rqc.select_anchor_subset_40(manifest, seed=20261211)
        assert out_p.exists()
        assert res1["anchor_subset_sha256"] == res2["anchor_subset_sha256"]
        assert res1["by_family"] == res2["by_family"]
        assert res1["total_anchor_cases"] == 120
        assert res1["stratum_counts_by_family"] == {
            "R": {"h1": 10, "h2": 15, "h3": 15},
            "N": {"h1": 16, "h2": 24},
            "S": {"h1": 10, "h2": 14, "h3": 16},
        }
        for fam in ("R", "N", "S"):
            assert res1["city_counts_by_family"][fam] == {"vienna": 10, "berlin": 10, "helsinki": 10, "melbourne": 10}

    # Verify interleaved schedule: 600 jobs/fam, anchor blocks run all 9 arms together
    s_cases = [m["case"] for m in insts if m["rq2_family"] == "S"]
    s_anchors = set(res1["by_family"]["S"])
    sched = rqc.build_interleaved_confirmatory_schedule(s_cases, s_anchors, schedule_seed=20261211)
    assert len(sched) == 100 * 4 + 40 * 5 == 600
    # Verify consecutive grouping per instance block (zero temporal separation between core and anchor arms)
    seen_cids = set()
    i = 0
    while i < len(sched):
        cid = sched[i][1]
        assert cid not in seen_cids, f"Instance {cid} split across non-contiguous blocks!"
        seen_cids.add(cid)
        block_arms = []
        while i < len(sched) and sched[i][1] == cid:
            block_arms.append(sched[i][0])
            i += 1
        exp_arms = set(rqc.V2_CORE_ARMS) | (set(rqc.V2_ANCHOR_ARMS) if cid in s_anchors else set())
        assert set(block_arms) == exp_arms and len(block_arms) == len(exp_arms)

    # Verify code-integrity provenance helper, all 18 frozen file SHAs, dirty-tree refusal, and --emit-anchor-subset CLI
    import inspect
    import eval_kernel as ek
    import rq2_runner as rr

    assert rqc.PINNED_HTTP_TIMEOUT_S == 360.0, f"Expected PINNED_HTTP_TIMEOUT_S=360.0, got {rqc.PINNED_HTTP_TIMEOUT_S}"
    assert rqc.PINNED_CMD_TIMEOUT_S == 180, f"Expected PINNED_CMD_TIMEOUT_S=180, got {rqc.PINNED_CMD_TIMEOUT_S}"
    assert rqc.PINNED_MAX_ATTEMPT_SECONDS == 900.0
    assert rqc.PINNED_MAX_STEPS == 40
    assert rqc.PINNED_MAX_TRANSPORT_RETRIES == 2
    assert inspect.signature(ek.evaluate_attempt).parameters["http_timeout_s"].default == 360.0
    assert inspect.signature(ek.evaluate_attempt).parameters["cmd_timeout_s"].default == 180
    assert inspect.signature(rr.run_rq2).parameters["http_timeout_s"].default == 360.0
    assert inspect.signature(rr.run_rq2).parameters["cmd_timeout_s"].default == 180

    prov = rqc.collect_code_integrity_provenance(REPO_ROOT)
    assert isinstance(prov["git_head"], str) and len(prov["git_head"]) == 40
    assert isinstance(prov["git_dirty"], bool)
    assert set(prov["frozen_file_shas"]) == set(rqc.FROZEN_PROVENANCE_FILES)
    for rel, dig in prov["frozen_file_shas"].items():
        assert len(dig) == 64 and all(ch in "0123456789abcdef" for ch in dig), f"Bad sha for {rel}: {dig}"
    # Verify dirty-tree guard refuses live execution unless allow_dirty=True
    orig_prov_fn = rqc.collect_code_integrity_provenance
    rqc.collect_code_integrity_provenance = lambda _root=REPO_ROOT: {
        **prov,
        "git_dirty": True,
        "git_dirty_files": ["M rq2_runner.py"],
    }
    try:
        try:
            rqc.run_confirmatory_family(
                Path("/nonexistent"),
                Path("/nonexistent"),
                family="R",
                profile="qwen4",
                anchor_case_ids=[],
                anchor_subset_sha256="0" * 64,
                allow_dirty=False,
            )
            raise AssertionError("Expected RuntimeError refusing dirty git tree")
        except RuntimeError as exc:
            assert "REFUSED" in str(exc) and "--allow-dirty" in str(exc)
    finally:
        rqc.collect_code_integrity_provenance = orig_prov_fn

    # Verify --emit-anchor-subset CLI flag writes anchor_subset_40.json cleanly
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        out_r = td_p / "out"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "run_rq2_confirmatory.py"),
                "--instances-dir",
                str(td_p),
                "--out-root",
                str(out_r),
                "--emit-anchor-subset",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        emitted = json.loads((out_r / "anchor_subset_40.json").read_text(encoding="utf-8"))
        assert emitted["anchor_subset_sha256"] == res1["anchor_subset_sha256"]
        assert emitted["total_anchor_cases"] == 120 and "anchor_subset_sha256" in proc.stdout

    print(f"B5 confirmatory anchor selector (sha={res1['anchor_subset_sha256'][:12]}, S 10/14/16, 10/10/10/10), interleaved schedule & code-integrity guard PASSED!")


if __name__ == "__main__":
    test_bretz_graphical_holm_propagation()
    test_confirmatory_6cell_clustered_wald()
    test_pilot_gates_and_fps_and_v2_policies()
    test_annotator_v2_source_peek_vs_exec_and_kstdout()
    test_stage4_r_sanity_and_n_override()
    test_b1_b2_b3_analyzer_and_eval_kernel_hardening()
    test_b4_annotator_shell_comments_gemma4_r_regressions()
    test_b5_confirmatory_anchor_selector_and_interleaved_schedule()
    test_rq2_pilot_manifest_and_confirmatory_guard()
    print("ALL CONFIRMATORY RQ2 TESTS PASSED!")

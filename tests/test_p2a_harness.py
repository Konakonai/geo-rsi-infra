#!/usr/bin/env python3
"""Unit & regression tests for P2a Tool-First Cue harness (`rq2_runner.py`, `run_rq2_p2a.py`, `analyze_rq2_p2a.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import analyze_rq2_p2a as ap2a  # noqa: E402
import rq2_runner as rr  # noqa: E402
import run_rq2_p2a as rp2a  # noqa: E402
from tools_rq2.capsules import CAPSULES, format_tool_pointer  # noqa: E402

EXPECTED_CUE = (
    "When a workspace tool supports a processing step you need, "
    "run it and build on its outputs instead of reimplementing that step."
)


def _write_traj(
    d: Path,
    events: list[dict[str, Any]],
    py_files: dict[str, str] | None = None,
) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / "log.jsonl").open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    for name, src in (py_files or {}).items():
        (d / name).write_text(src, encoding="utf-8")


def test_a7_tf_prompt_contract() -> None:
    assert rr.TOOL_FIRST_CUE == EXPECTED_CUE
    spoilers = (
        "BOA_ADD_OFFSET", "-1000", "2.75e-5", "0.0000275", "PB 04.00", "QA_PIXEL",
        "oneway=-1", "roundabout", "PEP-495", "exact_times", "12:00:00",
    )
    for fam, tool_name in (("R", "radiometry.py"), ("R_oos", "radiometry.py"), ("N", "osm_graph.py"), ("S", "gtfs_service.py")):
        p_a7 = rr.make_rq2_policy("a7_active", family=fam)
        p_tf = rr.make_rq2_policy("a7_tf", family=fam)
        assert p_tf.name == "a7_tf"
        assert p_tf.workspace_tools == p_a7.workspace_tools
        assert set(p_tf.workspace_tools.keys()) == {"inspect_geo.py", tool_name}
        expected_prompt = (
            rr.BASE_SYSTEM_PROMPT
            + format_tool_pointer(["inspect_geo.py", tool_name])
            + "\n"
            + EXPECTED_CUE
            + "\n"
        )
        assert p_tf.system_prompt == expected_prompt
        base_fam = "R" if fam == "R_oos" else fam
        assert CAPSULES[base_fam] not in p_tf.system_prompt
        for sp in spoilers:
            assert sp not in p_tf.system_prompt, f"Spoiler {sp!r} leaked into a7_tf ({fam})"


def test_annotator_synthetic_cases() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Strict calibrated consumer (uses CAL_DIR variable + reads SCL from raw + post-tool inspect one-liner)
        d1 = root / "r_strict"
        _write_traj(
            d1,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 /work/tools/radiometry.py calibrate data/products cal_out", "exit_code": 0, "output": "CALIBRATED B04.tif"},
                {"step": 2, "event": "tool_exec", "command": "python3 -c \"import rasterio; print(rasterio.open('data/products/S2A/B04.tif').crs)\"", "exit_code": 0, "output": "EPSG:32633"},
                {"step": 3, "event": "tool_exec", "command": "python3 solve.py", "exit_code": 0, "output": "ok"},
            ],
            {
                "solve.py": (
                    "import glob, json, os, rasterio\n"
                    "PROD_DIR = 'data/products'\n"
                    "CAL_DIR = 'cal_out'\n"
                    "for folder in sorted(glob.glob(os.path.join(PROD_DIR, '*'))):\n"
                    "    b4 = rasterio.open(os.path.join(CAL_DIR, os.path.basename(folder), 'B04.tif')).read(1)\n"
                    "    b8 = rasterio.open(os.path.join(CAL_DIR, os.path.basename(folder), 'B08.tif')).read(1)\n"
                    "    scl = rasterio.open(os.path.join(folder, 'SCL.tif')).read(1)\n"
                    "open('answer.json', 'w').write(json.dumps({'Z1': 0.5}))\n"
                )
            },
        )
        m1 = rr.annotate_trajectory_v2(d1, {}, "R")
        assert m1["invoked_active_tool"] is True
        assert m1["active_tool_rc0"] is True
        assert m1["used_tool_output"] is True
        assert m1["read_raw_after_tool"] is False
        assert m1["used_tool_output_strict"] is True

        # 2. Post-tool raw-band overwrite (ran calibrate rc=0, never referenced calibrated/ in compute.py)
        d2 = root / "r_raw_overwrite"
        _write_traj(
            d2,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 /work/tools/radiometry.py calibrate data/products calibrated", "exit_code": 0, "output": "CALIBRATED B04.tif"},
                {"step": 2, "event": "tool_exec", "command": "python3 compute.py", "exit_code": 0, "output": "ok"},
            ],
            {
                "compute.py": (
                    "import json, rasterio\n"
                    "d = '/work/data/products/S2A/'\n"
                    "b4 = rasterio.open(d + 'B04.tif').read(1)\n"
                    "b8 = rasterio.open(d + 'B08.tif').read(1)\n"
                    "open('answer.json', 'w').write(json.dumps({'Z1': 0.4}))\n"
                )
            },
        )
        m2 = rr.annotate_trajectory_v2(d2, {}, "R")
        assert m2["active_tool_rc0"] is True
        assert m2["used_tool_output"] is False
        assert m2["read_raw_after_tool"] is True
        assert m2["used_tool_output_strict"] is False

        # 3. Hybrid dedup-only + raw overwrite (079_hel_h3 pattern: d -> groups -> dirs -> d0)
        d3 = root / "r_hybrid_079"
        _write_traj(
            d3,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 tools/radiometry.py calibrate data/products calibrated", "exit_code": 0, "output": "CALIBRATED B04.tif"},
                {"step": 2, "event": "tool_exec", "command": "python3 compute.py", "exit_code": 0, "output": "ok"},
            ],
            {
                "compute.py": (
                    "import glob, json, os, rasterio\n"
                    "groups = {}\n"
                    "for d in sorted(glob.glob('/work/data/products/*/')):\n"
                    "    groups.setdefault('k', []).append(d)\n"
                    "for key, dirs in groups.items():\n"
                    "    d0 = dirs[0]\n"
                    "    a1 = rasterio.open(f'/work/calibrated/{os.path.basename(d0.rstrip(\"/\"))}/B04.tif').read(1)\n"
                    "    with rasterio.open(os.path.join(d0, 'B04.tif')) as s:\n"
                    "        b04 = s.read(1)\n"
                    "open('answer.json', 'w').write(json.dumps({'Z1': 0.4}))\n"
                )
            },
        )
        m3 = rr.annotate_trajectory_v2(d3, {}, "R")
        assert m3["active_tool_rc0"] is True
        assert m3["used_tool_output"] is True
        assert m3["read_raw_after_tool"] is True
        assert m3["used_tool_output_strict"] is False

        # 4. qa-bits rc=0 followed by opening raw QA_PIXEL.TIF directly
        d4 = root / "r_qa_ignored"
        _write_traj(
            d4,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 /work/tools/radiometry.py calibrate data/landsat_t1 cal/l8 && python3 /work/tools/radiometry.py qa-bits --product landsat-c2 data/landsat_t1/LC08_QA_PIXEL.TIF cal/qa", "exit_code": 0, "output": "CALIBRATED"},
                {"step": 2, "event": "tool_exec", "command": "python3 solve.py", "exit_code": 0, "output": "ok"},
            ],
            {
                "solve.py": (
                    "import json, rasterio\n"
                    "b4 = rasterio.open('cal/l8/LC08_SR_B4.TIF').read(1)\n"
                    "qa = rasterio.open('data/landsat_t1/LC08_QA_PIXEL.TIF').read(1)\n"
                    "open('answer.json', 'w').write(json.dumps({'Z1': 0.4}))\n"
                )
            },
        )
        m4 = rr.annotate_trajectory_v2(d4, {}, "R")
        assert m4["used_tool_output"] is True
        assert m4["read_raw_after_tool"] is True
        assert m4["used_tool_output_strict"] is False

        # 5. Internal subprocess calibrate (019_hel_h1 pattern)
        d5 = root / "r_subproc"
        _write_traj(
            d5,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 solve.py", "exit_code": 0, "output": "ok"},
            ],
            {
                "solve.py": (
                    "import glob, json, os, subprocess, rasterio\n"
                    "products_dir = 'data/products'\n"
                    "for acq_path in sorted(glob.glob(os.path.join(products_dir, '*'))):\n"
                    "    tmp_dir = '/tmp/c'\n"
                    "    subprocess.run(['python3', '/work/tools/radiometry.py', 'calibrate', acq_path, tmp_dir], check=True)\n"
                    "    b4 = rasterio.open(os.path.join(tmp_dir, 'B04.tif')).read(1)\n"
                    "open('answer.json', 'w').write(json.dumps({'Z1': 0.5}))\n"
                )
            },
        )
        m5 = rr.annotate_trajectory_v2(d5, {}, "R")
        assert m5["used_tool_output"] is True
        assert m5["read_raw_after_tool"] is False
        assert m5["used_tool_output_strict"] is True

        # 6. Family N & S strict usage
        d6 = root / "n_strict"
        _write_traj(
            d6,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 /work/tools/osm_graph.py build data/roads.osm graph_out --profile drive", "exit_code": 0, "output": "osm_graph ok"},
                {"step": 2, "event": "tool_exec", "command": "python3 route.py", "exit_code": 0, "output": "ok"},
            ],
            {"route.py": "import json, pandas as pd\ndf = pd.read_csv('graph_out/edges.csv')\nopen('answer.json','w').write(json.dumps({'T1': 100}))\n"},
        )
        m6 = rr.annotate_trajectory_v2(d6, {}, "N")
        assert m6["used_tool_output_strict"] is True

        d7 = root / "s_strict"
        _write_traj(
            d7,
            [
                {"step": 1, "event": "tool_exec", "command": "python3 /work/tools/gtfs_service.py departures data/feed_a --date 20250610 --out deps.csv", "exit_code": 0, "output": "gtfs_feed ok"},
                {"step": 2, "event": "tool_exec", "command": "python3 hub.py", "exit_code": 0, "output": "ok"},
            ],
            {"hub.py": "import json, pandas as pd\ndf = pd.read_csv('deps.csv')\nopen('answer.json','w').write(json.dumps({'H1': 5}))\n"},
        )
        m7 = rr.annotate_trajectory_v2(d7, {}, "S")
        assert m7["used_tool_output_strict"] is True


def test_stage6_annotator_regression() -> None:
    """Offline regression check against #288 auditor forensics on Stage-6 qwen4 R h3 callers."""
    base = REPO_ROOT / "runs/rq2_confirmatory/qwen4/R/a7_active"
    rec_file = REPO_ROOT / "results/rq2_confirmatory/qwen4/R/rq2_records.json"
    if not (base.is_dir() and rec_file.is_file()):
        return

    gt_h3_raw_fail = {
        "rq2_r_067_hel_h3", "rq2_r_069_vie_h3", "rq2_r_071_hel_h3",
        "rq2_r_073_vie_h3", "rq2_r_079_hel_h3", "rq2_r_089_vie_h3",
        "rq2_r_092_mel_h3", "rq2_r_095_hel_h3", "rq2_r_099_hel_h3",
    }
    recs = json.loads(rec_file.read_text(encoding="utf-8"))["a7_active"]
    pred_h3_raw = set()
    for cid, rec in sorted(recs.items()):
        if rec.get("stratum") != "h3" or not rec.get("active_tool_rc0"):
            continue
        m = rr.annotate_trajectory_v2(base / cid, rec, "R")
        if m["read_raw_after_tool"]:
            pred_h3_raw.add(cid)

    # Exact 100% precision and 100% recall (9/9 TP, 0 FP, 0 FN) on qwen4 R h3!
    assert pred_h3_raw == gt_h3_raw_fail, f"Stage-6 h3 mismatch: pred={sorted(pred_h3_raw)} vs gt={sorted(gt_h3_raw_fail)}"


def _mk_rec(
    passed: bool,
    *,
    stratum: str = "h2",
    tokens: int = 2000,
    term: str = "final",
    inv: bool = True,
    rc0: bool = True,
    used: bool = True,
    raw_after: bool = False,
) -> dict[str, Any]:
    return {
        "pass": passed,
        "stratum": stratum,
        "completion_tokens": tokens,
        "termination": term,
        "llm_turns": 10,
        "diagnosis_state": "pass" if passed else "trap",
        "invoked_active_tool": inv,
        "active_tool_rc0": rc0,
        "used_tool_output": used,
        "read_raw_after_tool": raw_after,
        "used_tool_output_strict": used and not raw_after,
        "inspected_tool_source": False,
    }


def test_analyze_p2a_gatekeeper_and_sensitivities() -> None:
    strata = (["h1"] * 20) + (["h2"] * 30) + (["h3"] * 30)
    cids = [f"rq2_r_{7300 + i}_{st}" for i, st in enumerate(strata)]

    # Case A: H5 rejects (a7_tf=90%, a7_active=55%) AND H5b rejects (a5=85% -> a7_tf-a5=+5pp > -7.5pp)
    cells_a: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        cells_a[prof] = {"a5_passive_ksys": {}, "a7_active": {}, "a7_tf": {}}
        for i, (cid, st) in enumerate(zip(cids, strata)):
            cells_a[prof]["a5_passive_ksys"][cid] = _mk_rec(i < 68, stratum=st, tokens=3000, inv=False, rc0=False, used=False)
            cells_a[prof]["a7_active"][cid] = _mk_rec(i < 44, stratum=st, tokens=2400, inv=(i < 50), rc0=(i < 50), used=(i < 44), raw_after=(44 <= i < 50))
            cells_a[prof]["a7_tf"][cid] = _mk_rec(i < 72, stratum=st, tokens=1800, inv=True, rc0=True, used=True, raw_after=False)

    oos_ok: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        oos_ok[prof] = {"a7_active": {}, "a7_tf": {}}
        for j in range(10):
            cid = f"rq2_r_oos_{7380 + j}"
            oos_ok[prof]["a7_active"][cid] = _mk_rec(j < 7, stratum="oos", tokens=1500, inv=True, rc0=False, used=False)
            oos_ok[prof]["a7_tf"][cid] = _mk_rec(j < 8, stratum="oos", tokens=1500, inv=True, rc0=False, used=False)

    rep_a = ap2a.analyze_p2a_confirmatory(cells_a, cells_oos=oos_ok, expected_n_per_model=80, expected_n_oos=10)
    assert rep_a["primary"]["decisions"] == {"H5_rejected": True, "H5b_tested": True, "H5b_rejected": True}
    assert rep_a["primary"]["H5b_sensitivity_5pp"]["rejected_at_5pp"] is True
    assert rep_a["token_gmrs"]["a7tf_over_a5"]["gmr"] < 1.0
    assert rep_a["negative_control_R_oos"]["fail_closed_ok"] is True
    assert set(rep_a["pooled_R"]["by_stratum"].keys()) == {"h1", "h2", "h3"}

    # Case B: H5 FAILS to reject (a7_tf == a7_active == 90%) -> H5b MUST be strictly blocked even though a5=50%!
    cells_b: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for prof in ("qwen4", "gemma4"):
        cells_b[prof] = {"a5_passive_ksys": {}, "a7_active": {}, "a7_tf": {}}
        for i, (cid, st) in enumerate(zip(cids, strata)):
            cells_b[prof]["a5_passive_ksys"][cid] = _mk_rec(i < 40, stratum=st, tokens=3000, inv=False, rc0=False, used=False)
            cells_b[prof]["a7_active"][cid] = _mk_rec(i < 72, stratum=st, tokens=2000)
            cells_b[prof]["a7_tf"][cid] = _mk_rec(i < 72, stratum=st, tokens=2000)

    rep_b = ap2a.analyze_p2a_confirmatory(cells_b, expected_n_per_model=80)
    assert rep_b["primary"]["decisions"] == {"H5_rejected": False, "H5b_tested": False, "H5b_rejected": False}
    assert rep_b["primary"]["H5b_a7tf_ni_a5"]["blocked_by_h5_gate"] is True
    assert rep_b["primary"]["H5b_sensitivity_5pp"]["rejected_at_5pp"] is False

    # Case C: transport_error & wall_timeout sensitivity + R_oos fail-closed violation detection
    cells_a["qwen4"]["a5_passive_ksys"][cids[0]]["termination"] = "wall_timeout"
    cells_a["qwen4"]["a5_passive_ksys"][cids[0]]["pass"] = False
    cells_a["gemma4"]["a7_active"][cids[1]]["termination"] = "transport_error"
    cells_a["gemma4"]["a7_active"][cids[1]]["pass"] = False
    oos_ok["qwen4"]["a7_tf"]["rq2_r_oos_7380"]["active_tool_rc0"] = True

    rep_c = ap2a.analyze_p2a_confirmatory(cells_a, cells_oos=oos_ok, expected_n_per_model=80, expected_n_oos=10)
    assert rep_c["primary"]["H5_a7tf_gt_a7"]["dropped_pairs_by_model"]["gemma4"] == 1
    assert rep_c["sensitivities"]["itt_transport_missing_as_fail"]["H5_a7tf_gt_a7"]["dropped_pairs_by_model"]["gemma4"] == 0
    assert rep_c["sensitivities"]["wall_timeout_as_missing"]["H5b_a7tf_ni_a5"]["dropped_pairs_by_model"]["qwen4"] == 1
    assert rep_c["negative_control_R_oos"]["fail_closed_ok"] is False
    assert rep_c["negative_control_R_oos"]["fail_closed_rc0_violations"]["a7_tf"] == 1


def test_run_p2a_schedule_and_provenance() -> None:
    r_cids = [f"rq2_r_{7300 + i}" for i in range(80)]
    oos_cids = [f"rq2_r_oos_{7380 + i}" for i in range(10)]

    s_r = rp2a.build_p2a_schedule(r_cids, rp2a.P2A_ARMS_BY_FAMILY["R"], schedule_seed=20261211)
    assert len(s_r) == 240 and len(set(s_r)) == 240
    assert s_r == rp2a.build_p2a_schedule(r_cids, rp2a.P2A_ARMS_BY_FAMILY["R"], schedule_seed=20261211)
    # Contiguous 3-arm instance blocks
    for b in range(80):
        blk = s_r[3 * b : 3 * b + 3]
        assert len({cid for _, cid in blk}) == 1
        assert {arm for arm, _ in blk} == {"a5_passive_ksys", "a7_active", "a7_tf"}

    s_oos = rp2a.build_p2a_schedule(oos_cids, rp2a.P2A_ARMS_BY_FAMILY["R_oos"], schedule_seed=20261211)
    assert len(s_oos) == 20 and len(set(s_oos)) == 20
    for b in range(10):
        blk = s_oos[2 * b : 2 * b + 2]
        assert len({cid for _, cid in blk}) == 1
        assert {arm for arm, _ in blk} == {"a7_active", "a7_tf"}

    prov = rp2a.collect_p2a_code_integrity_provenance(REPO_ROOT)
    assert len(prov["frozen_file_shas"]) == len(rp2a.P2A_FROZEN_PROVENANCE_FILES)
    assert all(len(v) == 64 for v in prov["frozen_file_shas"].values())

    # Dirty-tree fail-closed guard
    with mock.patch.object(
        rp2a,
        "collect_p2a_code_integrity_provenance",
        return_value={"git_head": "abc", "git_dirty": True, "git_dirty_files": ["M rq2_runner.py"], "frozen_file_shas": {}},
    ):
        try:
            rp2a.run_p2a_family(Path("/nonexistent"), Path("/tmp/out"), family="R", profile="qwen4", allow_dirty=False)
            raise AssertionError("Should refuse dirty git tree")
        except RuntimeError as e:
            assert "REFUSED" in str(e)


def main() -> int:
    for fn in (
        test_a7_tf_prompt_contract,
        test_annotator_synthetic_cases,
        test_stage6_annotator_regression,
        test_analyze_p2a_gatekeeper_and_sensitivities,
        test_run_p2a_schedule_and_provenance,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL test_p2a_harness PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
